"""Multilingual semantic-WER judge (plan item 7). The vendored Pipecat judge stays
verbatim and keeps judging English; this one judges the other languages.

Same output contract as judge/semantic_wer.py:
    aevaluate(reference, hypothesis, lang) -> {"ref_words", "errors", "wer", "trace", "judge_id"}
so scoring and the report treat both judges alike.

    one request per pair:  language-agnostic system prompt (cached) + a user
                           message naming the language and holding the pair
    output:                strict JSON {"errors": [{type, reference, hypothesis, reason}]},
                           enforced by the provider's JSON-schema mode and re-validated
                           here; an unparsable or invalid reply is retried with a
                           correction message (parse_retries in configs/judge.yaml)
    errors:                weighted per reference word (error_weight below), so a
                           deleted three-word phrase counts 3, a split compound 0
    ref_words:             written words of the reference, language-neutral: a number
                           as written ("6,5", "1.000") is one word, "%" is none,
                           "l'entrepôt" is one word. Not the ml-1 normalizer tokens:
                           those expand digits into several words, which would make the
                           denominator depend on how the reference writes numbers.

Sampling follows the vendored Pipecat judge: adaptive thinking at effort=medium and no
temperature (claude-sonnet-5-5 rejects a non-default one). A provider that accepts
temperature 0 can set it in the config. judge_id records exactly what was sent.

Any change to the prompt, schema or counting functions changes PROMPT_FINGERPRINT,
hence the judge_id, hence every language needs a fresh gate pass (gate.py).
"""
from __future__ import annotations

import asyncio
import hashlib
import inspect
import json
import os
from collections import Counter

from .semantic_wer import JudgeUnavailable, item_cost, load_judge_config

LANG_NAMES = {
    "en": "English", "de": "German", "fr": "French", "es": "Spanish", "it": "Italian",
    "pt": "Portuguese", "nl": "Dutch", "pl": "Polish", "cs": "Czech", "da": "Danish",
    "sv": "Swedish", "no": "Norwegian (Bokmål)", "fi": "Finnish", "ro": "Romanian",
    "hu": "Hungarian", "el": "Greek",
}

ERROR_TYPES = ("substitution", "deletion", "insertion")

SYSTEM_PROMPT = """\
You evaluate speech-to-text transcripts in many languages. You receive a REFERENCE \
(what was said) and a HYPOTHESIS (what a speech recognizer wrote), and the language. \
List every difference that changes what a listener would understand, and nothing else.

These are NOT errors. Never list them:
1. Numbers written as digits or as words, in any grammatical form of the language: \
"23" = "vingt-trois" = "dreiundzwanzig" = "dwadzieścia trzy". The same value is never an error.
2. Decimal comma vs decimal point, thousands separators, "%" vs the word for percent, \
a currency symbol vs its word: "6,5 %" = "6.5%" = "sechs Komma fünf Prozent" = "seis coma cinco por ciento".
3. Upper or lower case. Punctuation, including commas, full stops, hyphens and apostrophes.
4. A compound word written joined, split or hyphenated: "Kundenservice" = "Kunden Service" = \
"Kunden-Service"; "klantenservice" = "klanten service".
5. Hesitations and fillers: äh, ähm, euh, eh, ehm, yyy, öö, øh, ăă, εε, um, uh.
6. Elision or contraction written differently: "l'entrepôt" = "l entrepôt".
7. A missing or different diacritic, or a spelling variant, when it is clearly the same word.

These ARE errors. Always list them:
- A different number or value: "47" vs "57", "6,5 %" vs "8,5 %", "siebenundvierzig" vs "57".
- A different name or proper noun: "Anna" vs "Maria".
- A content word that is missing (deletion), added (insertion), or replaced by a different \
word (substitution), including a missing noun after a number.
- Negation added or removed: "not", "nicht", "kein", "ne ... pas", "no", "non", "não", "niet", \
"geen", "nie", "ne-" prefixes (Czech "neobjedná"), "ikke", "inte", "ei", "nu", "nem", "nincs", "δεν".
- Any other change of a word that changes the meaning.

How to list errors:
- One entry per error. "reference" holds the reference words involved (empty string for an \
insertion); "hypothesis" holds the hypothesis words involved (empty string for a deletion).
- A deleted or inserted phrase may be one entry holding all its words; it counts once per word.
- A wrong number is one substitution, however many words it is written with.
- Do not list a pair that is equivalent under the NOT-errors rules above.
- "reason" is a few words in English.
- If the two transcripts mean the same thing, return {"errors": []}.

Examples:
German. REFERENCE: Morgen kommen 23 Kunden zum Kundenservice. \
HYPOTHESIS: morgen kommen dreiundzwanzig kunden zum kunden service
{"errors": []}

French. REFERENCE: Il a payé 3,5 % de plus. HYPOTHESIS: euh il a payé trois virgule cinq pour cent de plus
{"errors": []}

Spanish. REFERENCE: Llegaron 47 cajas a Sevilla. HYPOTHESIS: llegaron 57 cajas a Sevilla
{"errors": [{"type": "substitution", "reference": "47", "hypothesis": "57", "reason": "different number"}]}

Polish. REFERENCE: Piotr nie kupił samochodu. HYPOTHESIS: Piotr kupił samochodu.
{"errors": [{"type": "deletion", "reference": "nie", "hypothesis": "", "reason": "negation removed"}]}

Italian. REFERENCE: Marco ha venduto la casa al mare. HYPOTHESIS: Luca ha venduto la casa.
{"errors": [{"type": "substitution", "reference": "Marco", "hypothesis": "Luca", "reason": "different name"}, \
{"type": "deletion", "reference": "al mare", "hypothesis": "", "reason": "place dropped"}]}

Reply with the JSON object only."""

USER_TEMPLATE = """\
Language: {lang_name} ({lang})

REFERENCE:
<reference>{reference}</reference>

HYPOTHESIS:
<hypothesis>{hypothesis}</hypothesis>"""

OUTPUT_SCHEMA = {
    "type": "object",
    "properties": {
        "errors": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "type": {"type": "string", "enum": list(ERROR_TYPES)},
                    "reference": {"type": "string"},
                    "hypothesis": {"type": "string"},
                    "reason": {"type": "string"},
                },
                "required": ["type", "reference", "hypothesis", "reason"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["errors"],
    "additionalProperties": False,
}

_PUNCT = ".,!?;:\"'()[]{}…«»„“”‚‘’-–—/"


def count_words(text: str) -> int:
    """Written words, any language: whitespace tokens with a letter or digit in them."""
    return sum(1 for t in (text or "").split() if any(ch.isalnum() for ch in t.strip(_PUNCT)))


def error_weight(error: dict) -> int:
    """How many errors one entry counts for (Pipecat's rule, language-neutral counting)."""
    r = count_words(error.get("reference") or "")
    h = count_words(error.get("hypothesis") or "")
    if error["type"] == "deletion":
        return max(r, 1)
    if error["type"] == "insertion":
        return max(h, 1)
    if min(r, h) <= 1:
        return 1
    return r


PROMPT_FINGERPRINT = hashlib.sha256(
    (SYSTEM_PROMPT + USER_TEMPLATE + json.dumps(OUTPUT_SCHEMA, sort_keys=True)
     + inspect.getsource(count_words) + inspect.getsource(error_weight) + _PUNCT).encode()
).hexdigest()[:8]


class JudgeParseError(ValueError):
    """The reply was not the JSON object the schema asks for."""


def parse_reply(text: str) -> list[dict]:
    """Strict: one JSON object matching OUTPUT_SCHEMA (a ```json fence is tolerated)."""
    s = (text or "").strip()
    if s.startswith("```"):
        s = s.strip("`")
        s = s[4:] if s.lower().startswith("json") else s
        s = s.strip()
    try:
        obj = json.loads(s)
    except json.JSONDecodeError as e:
        raise JudgeParseError(f"not JSON: {e.msg}") from e
    if not isinstance(obj, dict) or set(obj) != {"errors"} or not isinstance(obj["errors"], list):
        raise JudgeParseError('expected exactly {"errors": [...]}')
    out = []
    for i, e in enumerate(obj["errors"]):
        if not isinstance(e, dict):
            raise JudgeParseError(f"errors[{i}] is not an object")
        if e.get("type") not in ERROR_TYPES:
            raise JudgeParseError(f"errors[{i}].type must be one of {ERROR_TYPES}")
        for k in ("reference", "hypothesis", "reason"):
            if not isinstance(e.get(k), str):
                raise JudgeParseError(f"errors[{i}].{k} must be a string")
        if not (e["reference"].strip() or e["hypothesis"].strip()):
            raise JudgeParseError(f"errors[{i}] names no words on either side")
        out.append({k: e[k] for k in ("type", "reference", "hypothesis", "reason")})
    return out


# ---------------------------------------------------------------- providers

class AnthropicBackend:
    """Claude Messages API with JSON-schema structured output."""

    def __init__(self, model: str, max_tokens: int, temperature, extra: dict, client=None):
        if client is None:
            if not os.environ.get("ANTHROPIC_API_KEY"):
                raise JudgeUnavailable("ANTHROPIC_API_KEY is not set: add it to .env (needed for the judge).")
            import anthropic
            client = anthropic.AsyncAnthropic(max_retries=5)
        self.client, self.model, self.max_tokens = client, model, max_tokens
        self.temperature, self.extra = temperature, dict(extra or {})

    def _payload(self, system: str, messages: list[dict], max_tokens: int, schema: dict | None) -> dict:
        p = {"model": self.model, "max_tokens": max_tokens,
             "system": [{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
             "messages": messages, **self.extra}
        if self.temperature is not None:
            p["temperature"] = self.temperature
        if schema is not None:
            p["output_config"] = {**p.get("output_config", {}),
                                  "format": {"type": "json_schema", "schema": schema}}
        return p

    async def complete(self, system: str, messages: list[dict], schema: dict) -> tuple[str, dict, str]:
        r = await self.client.messages.create(**self._payload(system, messages, self.max_tokens, schema))
        u = r.usage
        usage = {"input_tokens": u.input_tokens, "output_tokens": u.output_tokens,
                 "cache_read_input_tokens": getattr(u, "cache_read_input_tokens", 0) or 0,
                 "cache_creation_input_tokens": getattr(u, "cache_creation_input_tokens", 0) or 0}
        text = "".join(b.text for b in r.content if getattr(b, "type", "") == "text")
        return text, usage, r.stop_reason or ""

    async def preflight(self, system: str) -> dict:
        """max_tokens=0, same system prompt and settings: proves key, credits and model,
        and writes the prompt cache. Maps API failures to plain messages."""
        import anthropic
        try:
            r = await self.client.messages.create(
                **self._payload(system, [{"role": "user", "content": "."}], 0, None))
        except anthropic.AuthenticationError as e:
            raise JudgeUnavailable("Anthropic rejected the API key (401). Check ANTHROPIC_API_KEY.") from e
        except anthropic.PermissionDeniedError as e:
            raise JudgeUnavailable(f"The API key may not use {self.model} (403).") from e
        except anthropic.NotFoundError as e:
            raise JudgeUnavailable(f"Judge model {self.model} not found (404).") from e
        except anthropic.BadRequestError as e:
            msg = str(getattr(e, "message", e))
            if "credit balance" in msg.lower():
                raise JudgeUnavailable(
                    "The Anthropic account has no credits. Add credits at console.anthropic.com "
                    "(Plans & Billing), then re-run. Plain WER does not need the judge.") from e
            raise JudgeUnavailable(f"Anthropic rejected the judge request (400): {msg}") from e
        except anthropic.APIConnectionError as e:
            raise JudgeUnavailable("Cannot reach the Anthropic API (network).") from e
        u = r.usage
        return {"input_tokens": u.input_tokens, "output_tokens": u.output_tokens,
                "cache_read_input_tokens": getattr(u, "cache_read_input_tokens", 0) or 0,
                "cache_creation_input_tokens": getattr(u, "cache_creation_input_tokens", 0) or 0}


class OpenAICompatBackend:
    """Any OpenAI-compatible chat endpoint with json_schema response_format."""

    def __init__(self, model: str, max_tokens: int, temperature, extra: dict,
                 base_url: str | None = None, api_key_env: str = "OPENAI_API_KEY", client=None):
        if client is None:
            key = os.environ.get(api_key_env)
            if not key:
                raise JudgeUnavailable(f"{api_key_env} is not set: add it to .env (needed for the judge).")
            import openai
            client = openai.AsyncOpenAI(api_key=key, base_url=base_url, max_retries=5)
        self.client, self.model, self.max_tokens = client, model, max_tokens
        self.temperature, self.extra = temperature, dict(extra or {})

    async def complete(self, system: str, messages: list[dict], schema: dict) -> tuple[str, dict, str]:
        p = {"model": self.model, "max_tokens": self.max_tokens,
             "messages": [{"role": "system", "content": system}, *messages],
             "response_format": {"type": "json_schema",
                                 "json_schema": {"name": "judgement", "schema": schema, "strict": True}},
             **self.extra}
        if self.temperature is not None:
            p["temperature"] = self.temperature
        r = await self.client.chat.completions.create(**p)
        u = r.usage
        cached = getattr(getattr(u, "prompt_tokens_details", None), "cached_tokens", 0) or 0
        usage = {"input_tokens": u.prompt_tokens - cached, "output_tokens": u.completion_tokens,
                 "cache_read_input_tokens": cached, "cache_creation_input_tokens": 0}
        ch = r.choices[0]
        return ch.message.content or "", usage, ch.finish_reason or ""

    async def preflight(self, system: str) -> dict:
        try:
            r = await self.client.chat.completions.create(
                model=self.model, max_tokens=1,
                messages=[{"role": "system", "content": system}, {"role": "user", "content": "."}])
        except Exception as e:      # provider-specific classes vary; keep the message
            raise JudgeUnavailable(f"The judge endpoint refused the preflight: {type(e).__name__}: {e}") from e
        u = r.usage
        return {"input_tokens": u.prompt_tokens, "output_tokens": u.completion_tokens}


def load_ml_config() -> dict:
    cfg = load_judge_config()
    ml = cfg.get("multilingual")
    if not ml:
        raise JudgeUnavailable("configs/judge.yaml has no 'multilingual' section.")
    ml = {**ml, "_prices": cfg["prices"]}
    if ml.get("models") and not ml.get("model"):
        ml["model"] = ml["models"][0]
    return ml


def ladder(ml: dict) -> list[str]:
    """Judge models to try, cheapest first: `models`, or the single `model` of older configs."""
    return list(ml.get("models") or [ml["model"]])


def for_model(ml: dict, model: str) -> dict:
    """The multilingual config with one model of the ladder selected."""
    return {**ml, "model": model}


def estimate_ml_per_item_usd(measured_path=None, price_factor: float = 1.0,
                             model: str | None = None) -> tuple[float, str]:
    """(USD per judged pair, where the number came from) for the multilingual judge.
    price_factor 0.5 = Batch API. model: a ladder model (default: the first)."""
    from .semantic_wer import measured_for
    ml = load_ml_config()
    if model:
        ml = for_model(ml, model)
    key = cost_key(ml)
    tag = " at the Batch API price" if price_factor != 1.0 else ""
    if measured_path is not None and measured_path.exists():
        hit = measured_for(json.loads(measured_path.read_text(encoding="utf-8")), key)
        if hit:
            return hit[0] / hit[1] * price_factor, hit[2] + tag
    e = ml["estimate_per_item"]
    usage = {"input_tokens": e["input_tokens"], "cache_read_input_tokens": e.get("cache_read_tokens", 0),
             "output_tokens": e["output_tokens"]}
    return (item_cost(usage, ml["_prices"][ml["model"]]) * price_factor,
            f"estimate from configs/judge.yaml (not yet measured){tag}")


def cost_key(ml: dict) -> str:
    """Label for judge-cost.json, distinct from the vendored judge's plain model name."""
    return f"ml:{ml['provider']}:{ml['model']}"


# ---------------------------------------------------------------- the judge

def judge_identity(ml: dict) -> str:
    """Judge id from config alone (no client, no API key): used to check the gate for free."""
    temp, extra = ml.get("temperature"), ml.get("request_extra") or {}
    sampling = f"temperature={temp}" if temp is not None else "temperature=default"
    if extra:
        sampling += " " + json.dumps(extra, sort_keys=True, separators=(",", ":"))
    return f"ml {ml['provider']}:{ml['model']} {sampling} rev={PROMPT_FINGERPRINT}"


class MultilingualJudge:
    def __init__(self, client=None, cfg: dict | None = None):
        ml = cfg or load_ml_config()
        prices = ml.get("_prices") or load_judge_config()["prices"]
        if ml["model"] not in prices:
            raise JudgeUnavailable(f"No price for judge model {ml['model']} in configs/judge.yaml.")
        self.cfg, self.price = ml, prices[ml["model"]]
        self.provider, self.llm_model = ml["provider"], ml["model"]
        self.languages = tuple(ml.get("languages") or ())
        self.parse_retries = int(ml.get("parse_retries", 2))
        temp, extra = ml.get("temperature"), ml.get("request_extra") or {}
        if self.provider == "anthropic":
            self.backend = AnthropicBackend(self.llm_model, int(ml.get("max_tokens", 2048)), temp, extra,
                                            client=client)
        elif self.provider == "openai_compatible":
            self.backend = OpenAICompatBackend(self.llm_model, int(ml.get("max_tokens", 2048)), temp, extra,
                                               base_url=ml.get("base_url"),
                                               api_key_env=ml.get("api_key_env", "OPENAI_API_KEY"),
                                               client=client)
        else:
            raise JudgeUnavailable(f"Unknown judge provider {self.provider!r} in configs/judge.yaml.")
        self.judge_id = judge_identity(ml)
        self.model = cost_key(ml)
        self._usage: Counter[str] = Counter()
        self.price_factor = 1.0          # 0.5 once judge.batch.enable_batch() switches it
        self.batch = False

    async def preflight(self) -> None:
        self._usage.update(await self.backend.preflight(SYSTEM_PROMPT))

    def usage(self) -> dict:
        return dict(self._usage)

    def cost_usd(self) -> float:
        return item_cost(self.usage(), self.price) * self.price_factor

    async def aevaluate(self, reference: str, hypothesis: str, lang: str) -> dict:
        ref_words = count_words(reference)
        trace = {"lang": lang, "judge": self.judge_id, "attempts": []}
        if not count_words(hypothesis) or not ref_words:
            # nothing to compare: every reference word deleted, or every hypothesis word inserted
            errs = ([{"type": "deletion", "reference": reference, "hypothesis": "", "reason": "empty hypothesis"}]
                    if ref_words else
                    [{"type": "insertion", "reference": "", "hypothesis": hypothesis, "reason": "empty reference"}]
                    if count_words(hypothesis) else [])
            trace["note"] = "decided without the model"
            return self._result(ref_words, errs, trace)
        user = USER_TEMPLATE.format(lang_name=LANG_NAMES.get(lang, lang), lang=lang,
                                    reference=reference, hypothesis=hypothesis)
        messages = [{"role": "user", "content": user}]
        last = None
        for attempt in range(self.parse_retries + 1):
            text, usage, stop = await self._complete(messages)
            self._usage.update(usage)
            trace["attempts"].append({"raw": text, "stop_reason": stop})
            if stop == "refusal":
                raise RuntimeError("judge refused the request")
            try:
                errs = parse_reply(text)
            except JudgeParseError as e:
                last = e
                trace["attempts"][-1]["parse_error"] = str(e)
                messages = messages + [
                    {"role": "assistant", "content": text or "(empty)"},
                    {"role": "user", "content": f"That reply was not valid ({e}). Reply with only the "
                                                'JSON object {"errors": [...]} described in the instructions.'}]
                continue
            return self._result(ref_words, errs, trace)
        raise RuntimeError(f"judge reply unparsable after {self.parse_retries + 1} attempts: {last}")

    async def _complete(self, messages: list[dict]):
        """One judge call. In batch mode a request that ends errored or expired is sent
        once more in the next batch before the item counts as failed."""
        if not self.batch:
            return await self.backend.complete(SYSTEM_PROMPT, messages, OUTPUT_SCHEMA)
        from .batch import BatchItemFailed
        try:
            return await self.backend.complete(SYSTEM_PROMPT, messages, OUTPUT_SCHEMA)
        except BatchItemFailed:
            return await self.backend.complete(SYSTEM_PROMPT, messages, OUTPUT_SCHEMA)

    def _result(self, ref_words: int, errs: list[dict], trace: dict) -> dict:
        n = sum(error_weight(e) for e in errs)
        wer = (n / ref_words) if ref_words else (0.0 if n == 0 else float("inf"))
        trace["errors"] = errs
        return {"ref_words": ref_words, "errors": n, "wer": wer, "trace": trace, "judge_id": self.judge_id}


class JudgeRouter:
    """One judge per language: the vendored Pipecat judge for English (`en`), a multilingual
    judge for every other language. `by_lang` pins a language to its own judge (the model the
    judge gate picked for it); other languages use `ml`."""

    routes_by_lang = True

    def __init__(self, ml=None, en=None, by_lang: dict | None = None):
        self.ml, self.en, self.by_lang = ml, en, dict(by_lang or {})
        js = self.judges()
        self.judge_id = " | ".join(j.judge_id for j in js)
        self.model = "+".join(j.model for j in js)
        self.items: Counter[str] = Counter()     # judged items per judge model

    def judges(self) -> list:
        """Every distinct judge, English first."""
        out = []
        for j in (self.en, self.ml, *self.by_lang.values()):
            if j is not None and all(j is not o for o in out):
                out.append(j)
        return out

    def judge_for(self, lang: str):
        if lang == "en" and self.en is not None:
            return self.en
        return self.by_lang.get(lang, self.ml)

    async def preflight(self) -> None:
        await asyncio.gather(*(j.preflight() for j in self.judges()))

    def usage(self) -> dict:
        c = Counter()
        for j in self.judges():
            c.update(j.usage())
        return dict(c)

    def cost_usd(self) -> float:
        return sum(j.cost_usd() for j in self.judges())

    def parts(self) -> dict:
        """Per-judge spend for judge-cost.json, so each judge's projection uses its own cost."""
        return {j.model: {"items": self.items[j.model], "usd": j.cost_usd(), "usage": j.usage()}
                for j in self.judges() if self.items[j.model]}

    async def aevaluate(self, reference: str, hypothesis: str, lang: str) -> dict:
        j = self.judge_for(lang)
        if j is None:
            raise RuntimeError(f"no judge for language {lang!r}")
        if hasattr(j, "_ev"):                    # vendored Pipecat judge: no language argument
            res = {**(await j.aevaluate(reference, hypothesis)), "judge_id": j.judge_id}
        else:
            res = await j.aevaluate(reference, hypothesis, lang)
        self.items[j.model] += 1
        return res
