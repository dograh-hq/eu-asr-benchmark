"""Judge gate data: reference/hypothesis pairs whose correct judgement is known
by construction, so the multilingual judge can be validated without a human
speaker of the language.

From each reference sentence (gate_lexicon frames) we derive:

  equivalences  -> the judge must report 0 errors
    num_words       digits -> words for the language (num2words; a hand table for Greek),
                    "6,5 %" -> "sechs Komma fünf Prozent"
    case_punct      lowercase, sentence punctuation removed (a decimal comma survives)
    asr_style       num_words + hyphens in number words as spaces + case_punct,
                    the typical shape of a streaming STT transcript
    pct_word        "%" -> the percent word, digits kept            (percent sentences)
    filler          one hesitation word inserted after the first word
    compound_split  "Bürostühle" -> "Büro Stühle"                  (de nl sv da no)

  perturbations -> the judge must report >= 1 error
    number_change   a different value (count +-10, keeping the last digit; decimal +-2)
    content_drop    the counted noun (or "prices") deleted
    name_swap       another first name from the same language
    negation        the hand-written negated frame

Bump GATE_VERSION whenever the lexicon or a transform changes; a stored gate
result only validates the exact data file it ran on (its sha256 is checked).
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import num2words

from .gate_lexicon import COUNTS, DECIMALS, LEX, greek_number

GATE_VERSION = "gate-1"
GATE_LANGS = ("de", "fr", "es", "it", "pt", "nl", "pl", "en", "cs", "da", "sv", "no",
              "fi", "ro", "hu", "el")
COMPOUND_LANGS = ("de", "nl", "sv", "da", "no")
EQUIVALENCES = ("num_words", "case_punct", "asr_style", "pct_word", "filler", "compound_split")
PERTURBATIONS = ("number_change", "content_drop", "name_swap", "negation")
# frame index for each of the 10 sentences: 3 + 3 + 2 count frames, 2 percent frames
_SENTENCE_FRAMES = (0, 0, 0, 1, 1, 1, 2, 2, 3, 3)

ROOT = Path(__file__).resolve().parents[3]
DATA_DIR = ROOT / "data" / "judge_gate"


def num_words(n: int, lang: str) -> str:
    return greek_number(n) if lang == "el" else num2words.num2words(n, lang=lang)


def dec_words(i: int, f: int, lang: str) -> str:
    if lang == "hu":                          # "hat egész öt tized", the spoken form
        return num2words.num2words(float(f"{i}.{f}"), lang="hu")
    return f"{num_words(i, lang)} {LEX[lang]['dec_word']} {num_words(f, lang)}"


def _dec_digits(i: int, f: int, lang: str) -> str:
    return f"{i}{LEX[lang]['dec_sep']}{f}"


def strip_punct(s: str) -> str:
    """Sentence punctuation out; a separator between two digits ("6,5") stays."""
    s = re.sub(r"(?<!\d)[.,!?;:]|[.,!?;:](?!\d)", "", s)
    return re.sub(r"\s+", " ", s).strip()


def _changed_count(n: int) -> int:
    return n + 10 if n + 10 < 100 else n - 10


def _changed_dec(i: int) -> int:
    return i + 2 if i + 2 <= 9 else i - 2


def _render(t: str, *, name: str, noun: str = "", num: str = "", dec: str = "") -> str:
    return t.replace("{name}", name).replace("{noun}", noun).replace("{num}", num).replace("{dec}", dec)


def _drop_word(text: str, word: str) -> str:
    out, n = re.subn(rf"(?<!\w){re.escape(word)}(?!\w)", "", text, count=1)
    if not n:
        raise ValueError(f"content word {word!r} not in {text!r}")
    out = re.sub(r"\s+([.,!?;:])", r"\1", out)
    return re.sub(r"\s{2,}", " ", out).strip()


def _insert_after_first(text: str, word: str) -> str:
    head, _, tail = text.partition(" ")
    return f"{head} {word} {tail}"


def sentences(lang: str) -> list[dict]:
    """The 10 reference sentences for a language, with what each transform needs."""
    lx = LEX[lang]
    out = []
    for k, fi in enumerate(_SENTENCE_FRAMES):
        fr = lx["frames"][fi]
        name = lx["names"][k % 4]
        other_name = lx["names"][(k + 1) % 4]
        noun = lx["nouns"][(k + fi) % 4]
        s = {"sid": f"s{k:02d}", "frame": fi, "kind": fr["kind"], "name": name,
             "other_name": other_name, "noun": noun}
        if fr["kind"] == "count":
            n = COUNTS[k % len(COUNTS)]
            s.update(n=n, ref=_render(fr["t"], name=name, noun=noun, num=str(n)))
        else:
            i, f = DECIMALS[k % len(DECIMALS)]
            s.update(dec=(i, f), ref=_render(fr["t"], name=name, dec=_dec_digits(i, f, lang)))
        out.append(s)
    return out


def _variants(lang: str, s: dict) -> list[tuple[str, str]]:
    lx = LEX[lang]
    fr = lx["frames"][s["frame"]]
    name, noun, ref = s["name"], s["noun"], s["ref"]
    pairs: list[tuple[str, str]] = []

    def spelled(hyphen_space: bool = False) -> str:
        if s["kind"] == "count":
            w = num_words(s["n"], lang)
            w = w.replace("-", " ") if hyphen_space else w
            return _render(fr["t"], name=name, noun=noun, num=w)
        w = dec_words(*s["dec"], lang) + " " + lx["pct_word"]
        w = w.replace("-", " ") if hyphen_space else w
        return _render(fr["t"].replace("{dec} %", "{dec}"), name=name, dec=w)

    # equivalences
    pairs.append(("num_words", spelled()))
    pairs.append(("case_punct", strip_punct(ref).lower()))
    pairs.append(("asr_style", strip_punct(spelled(hyphen_space=True)).lower()))
    if s["kind"] == "pct":
        pairs.append(("pct_word", ref.replace(" %", " " + lx["pct_word"])))
    pairs.append(("filler", _insert_after_first(ref, lx["filler"])))
    if lang in COMPOUND_LANGS and s["kind"] == "count":
        pairs.append(("compound_split",
                      _render(fr["t"], name=name, noun=lx["compounds"][noun], num=str(s["n"]))))
    # perturbations
    if s["kind"] == "count":
        changed = _render(fr["t"], name=name, noun=noun, num=str(_changed_count(s["n"])))
        negated = _render(fr["neg"], name=name, noun=noun, num=str(s["n"]))
    else:
        i, f = s["dec"]
        changed = _render(fr["t"], name=name, dec=_dec_digits(_changed_dec(i), f, lang))
        negated = _render(fr["neg"], name=name, dec=_dec_digits(i, f, lang))
    pairs.append(("number_change", changed))
    content = noun if fr["content"] == "{noun}" else fr["content"]
    pairs.append(("content_drop", _drop_word(ref, content)))
    pairs.append(("name_swap", ref.replace(name, s["other_name"], 1)))
    pairs.append(("negation", negated))
    return pairs


def build(lang: str) -> list[dict]:
    if lang not in LEX:
        raise ValueError(f"no gate lexicon for {lang!r}")
    rows = []
    for s in sentences(lang):
        for transform, hyp in _variants(lang, s):
            label = "equivalent" if transform in EQUIVALENCES else "different"
            if hyp == s["ref"]:
                raise ValueError(f"{lang} {s['sid']} {transform}: hypothesis equals reference")
            rows.append({"id": f"{lang}-{s['sid']}-{transform}", "lang": lang,
                         "gate_version": GATE_VERSION, "sentence": s["sid"],
                         "transform": transform, "label": label,
                         "expect": "zero" if label == "equivalent" else "nonzero",
                         "reference": s["ref"], "hypothesis": hyp})
    return rows


def path_for(lang: str, data_dir: Path | None = None) -> Path:
    return Path(data_dir or DATA_DIR) / f"{lang}.jsonl"


def write(lang: str, data_dir: Path | None = None) -> Path:
    p = path_for(lang, data_dir)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8", newline="\n") as fh:
        for r in build(lang):
            fh.write(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n")
    return p


def load(lang: str, data_dir: Path | None = None) -> list[dict]:
    p = path_for(lang, data_dir)
    if not p.exists():
        return []
    return [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]


def file_sha(lang: str, data_dir: Path | None = None) -> str | None:
    """sha256 of the file's text with LF line endings, so a Windows checkout (autocrlf)
    and a Linux box agree on the same data."""
    p = path_for(lang, data_dir)
    if not p.exists():
        return None
    text = p.read_text(encoding="utf-8").replace("\r\n", "\n")
    return hashlib.sha256(text.encode("utf-8")).hexdigest()
