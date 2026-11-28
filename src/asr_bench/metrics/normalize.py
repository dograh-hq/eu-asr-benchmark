"""Plain-WER text normalization, versioned.

    text ─► Whisper EnglishTextNormalizer      (case, punctuation, fillers, US spelling,
                                                number words -> digits, currency)
         ─► split alnum   "h2o" -> h 2 o       ┐ ported from dograh-experiments
         ─► merge digit runs "5 5 5" -> 555    │ benchmarks/tts-verbalization/canonicalize.py
         ─► collapse spelled letters u s a -> usa ┘ @ cd2ed09 [D10]

Changes from the source, per review [D22]:
  * non-Latin characters are kept, not deleted (the source regex removed them);
  * no stopword removal ("and" was dropped there; it is a real word for WER);
  * applied identically to reference and hypothesis.
Bump NORMALIZER_VERSION on any change: scores carry it and never mix versions.
"""
from __future__ import annotations

import re
from functools import lru_cache

NORMALIZER_VERSION = "en-1"

_ORDINAL_DIGIT = re.compile(r"^\d+(st|nd|rd|th)$")
_MIXED = re.compile(r"^(?=[a-z0-9]*[a-z])(?=[a-z0-9]*\d)[a-z0-9]+$")


@lru_cache(maxsize=1)
def _whisper():
    from whisper_normalizer.english import EnglishTextNormalizer
    return EnglishTextNormalizer()


def split_alnum(tok: str) -> list[str]:
    """'h2o' -> ['h','2','o']; ordinals ('20th') and long words ('covid19') kept."""
    if _ORDINAL_DIGIT.match(tok) or not _MIXED.match(tok):
        return [tok]
    out: list[str] = []
    for part in re.findall(r"\d+|[a-z]+", tok):
        if part.isalpha() and len(part) <= 4:
            out.extend(part)
        else:
            out.append(part)
    return out


def merge_digit_runs(toks: list[str]) -> list[str]:
    """'5 5 5 1 2' -> '55512': a phone number read digit by digit vs written."""
    out, run = [], []
    for t in toks:
        if t.isdigit():
            run.append(t)
            continue
        if run:
            out.append("".join(run))
            run = []
        out.append(t)
    if run:
        out.append("".join(run))
    return out


def collapse_letters(toks: list[str]) -> list[str]:
    """'u s a' -> 'usa' so spelled initialisms match written ones."""
    out, run = [], []

    def close():
        if len(run) >= 2:
            out.append("".join(run))
        elif run:
            out.append(run[0])
        run.clear()
    for t in toks:
        if len(t) == 1 and t.isalpha() and t.isascii():
            run.append(t)
        else:
            close()
            out.append(t)
    close()
    return out


def normalize_tokens(text: str) -> list[str]:
    if not text:
        return []
    base = _whisper()(text)
    toks: list[str] = []
    for t in base.split():
        toks.extend(split_alnum(t))
    return collapse_letters(merge_digit_runs(toks))


def normalize(text: str) -> str:
    return " ".join(normalize_tokens(text))
