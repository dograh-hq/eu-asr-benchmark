"""Plain WER on normalized tokens: per-utterance S/D/I, pooled and mean.

English uses `en-1` (unchanged). Other languages use `ml-1` tokens, with split vs
joined compounds merged first (OLB's normalize_compound_pairs), so "Kunden
Service" vs "Kundenservice" is not an error. `variant_counts` adds the extra
per-utterance scores stored in `wer_variants`: OLB-compatible WER and CER.
"""
from __future__ import annotations

from dataclasses import dataclass

from .normalize import normalize_tokens
from .normalize_ml import normalize_ml_tokens


@dataclass
class WerResult:
    ref_words: int
    sub: int
    dele: int
    ins: int
    hyp_norm: str
    ref_norm: str

    @property
    def errors(self) -> int:
        return self.sub + self.dele + self.ins

    @property
    def wer(self) -> float:
        if self.ref_words == 0:
            return 0.0 if self.ins == 0 else 1.0
        return self.errors / self.ref_words


def align_counts(ref: list[str], hyp: list[str]) -> tuple[int, int, int]:
    """Levenshtein alignment -> (substitutions, deletions, insertions).

    Ties broken toward substitutions, matching jiwer/sclite counting.
    """
    n, m = len(ref), len(hyp)
    # dp[i][j] = (cost, S, D, I)
    prev = [(j, 0, 0, j) for j in range(m + 1)]
    for i in range(1, n + 1):
        cur = [(i, 0, i, 0)] + [None] * m
        for j in range(1, m + 1):
            if ref[i - 1] == hyp[j - 1]:
                cur[j] = prev[j - 1]
                continue
            s, d, ins = prev[j - 1], prev[j], cur[j - 1]
            cand = [(s[0] + 1, s[1] + 1, s[2], s[3]),
                    (d[0] + 1, d[1], d[2] + 1, d[3]),
                    (ins[0] + 1, ins[1], ins[2], ins[3] + 1)]
            cur[j] = min(cand, key=lambda c: (c[0], -c[1]))
        prev = cur
    _, s, d, i = prev[m]
    return s, d, i


def tokens(text: str, lang: str = "en") -> list[str]:
    return normalize_tokens(text) if lang == "en" else normalize_ml_tokens(text, lang)


def merge_compounds(ref: list[str], hyp: list[str]) -> tuple[list[str], list[str]]:
    from .olb.multilingual import normalize_compound_pairs
    (r,), (h,) = normalize_compound_pairs([" ".join(ref)], [" ".join(hyp)])
    return r.split(), h.split()


def utterance_wer(reference: str, hypothesis: str,
                  alternatives: list[str] | None = None, lang: str = "en") -> WerResult:
    """WER against the reference, or the best alternative reference if given."""
    hyp_toks = tokens(hypothesis, lang)
    best = None
    for ref_text in [reference, *(alternatives or [])]:
        ref, hyp = tokens(ref_text, lang), hyp_toks
        if lang != "en":
            ref, hyp = merge_compounds(ref, hyp)
        s, d, i = align_counts(ref, hyp)
        r = WerResult(len(ref), s, d, i, " ".join(hyp), " ".join(ref))
        if best is None or r.wer < best.wer:
            best = r
    return best


def variant_counts(reference: str, hypothesis: str, lang: str) -> dict[str, tuple[int, int, int, int]]:
    """Extra scores for non-English rows: variant -> (ref_units, sub, del, ins).

    olb-1  word errors exactly as the Open ASR Leaderboard counts them
    cer    character errors on ml-1 text (spaces kept as one character)
    """
    from .olb.multilingual import OLB_VERSION, olb_counts
    o = olb_counts(reference, hypothesis, lang)
    ref = " ".join(normalize_ml_tokens(reference, lang))
    hyp = " ".join(normalize_ml_tokens(hypothesis, lang))
    s, d, i = align_counts(list(ref), list(hyp))
    return {OLB_VERSION: (o["ref_len"], o["sub"], o["del"], o["ins"]), "cer": (len(ref), s, d, i)}


def pooled(results: list[WerResult]) -> float | None:
    n = sum(r.ref_words for r in results)
    return None if n == 0 else sum(r.errors for r in results) / n


def mean(results: list[WerResult]) -> float | None:
    return None if not results else sum(r.wer for r in results) / len(results)
