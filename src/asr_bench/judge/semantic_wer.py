"""Semantic WER via Pipecat's judge, vendored verbatim [D9].

Our wrapper adds nothing to the judgement: it calls the vendored
`evaluate_repeated`, returns errors / reference words, and the full trace.
`judge_id` = Pipecat's own label (model, effort, repeats, prompt fingerprint);
results with different judge_ids are never aggregated together.

Around the judgement it adds two guards:
  preflight()  one max_tokens=0 request (the vendored cache warm-up): proves the
               key, the credit balance and model access before anything is written
  cost_usd()   spend so far, from the vendored per-call token counters
               (x price_factor: 0.5 when the judge runs through the Batch API)

Batch API (judge/batch.py): the vendored judge keeps its own logic; only its client
is swapped. Its evaluate_with_retry() caps one judgment at 5 minutes, which a batch
round can exceed, so in batch mode aevaluate() runs the same retry rule (3 attempts,
retry on a failed or unfinished judgment) without that timeout.
"""
from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[3]


class JudgeUnavailable(RuntimeError):
    """The judge cannot run (no key, no credits, no model access). Nothing was written."""


def load_judge_config() -> dict:
    return yaml.safe_load((ROOT / "configs" / "judge.yaml").read_text(encoding="utf-8"))


def item_cost(usage: dict, price: dict) -> float:
    per = 1e6
    return (usage.get("input_tokens", 0) * price["input"]
            + usage.get("output_tokens", 0) * price["output"]
            + usage.get("cache_creation_input_tokens", 0) * price["cache_write"]
            + usage.get("cache_read_input_tokens", 0) * price["cache_read"]) / per


def measured_list_usd(m: dict) -> float:
    """judge-cost.json records what was paid; divide out the batch discount it ran with."""
    return m["usd"] / (m.get("price_factor") or 1.0)


def measured_for(m: dict, key: str) -> tuple[float, int, str] | None:
    """(list USD, items, label) measured for one judge `key` in a judge-cost.json record.

    A mixed run (English + other languages) records the router's combined model
    ("<en>+ml:<provider>:<model>"). Newer records carry per-judge `parts`; an older combined
    record without them gives the blended per-item cost of the whole run for each part."""
    if not m.get("items"):
        return None
    sid = m.get("score_id", "gate")
    if m.get("model") == key:
        return measured_list_usd(m), m["items"], f"measured on {m['items']} items ({sid})"
    part = (m.get("parts") or {}).get(key)
    if part and part.get("items"):
        return (part["usd"] / (m.get("price_factor") or 1.0), part["items"],
                f"measured on {part['items']} items ({sid})")
    if key in str(m.get("model", "")).split("+"):
        return (measured_list_usd(m), m["items"],
                f"measured on {m['items']} items, blended across judges ({sid})")
    return None


def estimate_per_item_usd(model: str, measured_path: Path | None = None,
                          price_factor: float = 1.0) -> tuple[float, str]:
    """(USD per judged transcript, where the number came from). price_factor 0.5 = Batch API."""
    cfg = load_judge_config()
    price = cfg["prices"][model]
    tag = " at the Batch API price" if price_factor != 1.0 else ""
    if measured_path and measured_path.exists():
        hit = measured_for(json.loads(measured_path.read_text(encoding="utf-8")), model)
        if hit:
            return hit[0] / hit[1] * price_factor, hit[2] + tag
    e = cfg["estimate_per_item"]
    usage = {"input_tokens": e["input_tokens"], "cache_read_input_tokens": e["cache_read_tokens"],
             "output_tokens": e["output_tokens"]}
    return item_cost(usage, price) * price_factor, f"estimate from configs/judge.yaml (not yet measured){tag}"


def english_ladder(cfg: dict | None = None) -> list[str]:
    """English judge models to try, cheapest first (configs/judge.yaml `english.models`).
    Without that section: the vendored default model alone."""
    from .vendor.semantic_wer import DEFAULT_JUDGE_MODEL
    cfg = cfg if cfg is not None else load_judge_config()
    return list((cfg.get("english") or {}).get("models") or [DEFAULT_JUDGE_MODEL])


def english_judge_identity(model: str, effort: str | None = "medium") -> str:
    """The vendored judge's label for `model`, without a client or key (free gate checks).
    Same format as vendor SemanticWEREvaluator.judge."""
    from .vendor import semantic_wer as V
    sampling = f"effort={effort}" if effort else "temperature=0"
    return f"{model} {sampling} repeats={V.DEFAULT_JUDGE_REPEATS} rev={V.JUDGE_FINGERPRINT}"


class SemanticWEREvaluator:
    def __init__(self, client=None, model: str | None = None, effort: str | None = "medium"):
        if client is None and not os.environ.get("ANTHROPIC_API_KEY"):
            raise JudgeUnavailable("ANTHROPIC_API_KEY is not set: add it to .env (needed for --judge).")
        if client is not None:
            os.environ.setdefault("ANTHROPIC_API_KEY", "injected-client")
        from .vendor import semantic_wer as V
        kw = {"effort": effort}
        if model:
            kw["model"] = model
        self._ev = V.SemanticWEREvaluator(**kw)
        if client is not None:
            self._ev.client = client
        self.judge_id = self._ev.judge
        self.model = self._ev.model
        prices = load_judge_config()["prices"]
        if self.model not in prices:
            raise JudgeUnavailable(f"No price for judge model {self.model} in configs/judge.yaml.")
        self.price = prices[self.model]
        self.price_factor = 1.0          # 0.5 once judge.batch.enable_batch() switches it
        self.batch = False

    async def preflight(self) -> None:
        """One max_tokens=0 request; maps API failures to plain messages."""
        import anthropic
        try:
            await self._ev.warm_cache()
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

    def usage(self) -> dict:
        return dict(self._ev.usage)

    def cost_usd(self) -> float:
        return item_cost(self.usage(), self.price) * self.price_factor

    async def _evaluate_batch(self, reference: str, hypothesis: str):
        """evaluate_repeated() + evaluate_with_retry() of the vendored judge, minus the
        5-minute timeout: same 3 attempts, same median over `repeats` judgments."""
        from .vendor.semantic_wer import JudgeError

        async def once():
            for _ in range(3):
                try:
                    return await self._ev.evaluate(reference, hypothesis)
                except JudgeError:
                    continue
                except Exception:          # a failed batch request: retry like a failed judgment
                    continue
            return None

        pairs = await asyncio.gather(*(once() for _ in range(self._ev.repeats)))
        if any(p is None for p in pairs):
            return None
        pairs.sort(key=lambda p: p[0]["wer"])
        return pairs[len(pairs) // 2]

    async def aevaluate(self, reference: str, hypothesis: str) -> dict:
        if self.batch:
            pair = await self._evaluate_batch(reference, hypothesis)
        else:
            pair = await self._ev.evaluate_repeated(reference, hypothesis)
        if pair is None:
            raise RuntimeError("judge failed after retries")
        res, trace = pair
        return {"ref_words": res["reference_words"], "errors": res["total_errors"],
                "wer": res["wer"], "trace": trace.model_dump(mode="json")}
