"""Dograh plain-WER normalizer for European languages (`ml-1`).

    text ─► NFKC, lowercase, drop OLB non-speech tags ("[noise]", "(inaudible)")
         ─► symbols with a spoken form: % € & -> words
         ─► numbers -> words BEFORE punctuation is removed:
               thousands groups "10.000" / "10 000"  -> one number
               decimal comma "3,5"                    -> "drei komma fünf"
               leading zero or >= 7 digits            -> digit by digit (phone, IBAN)
               1100-1999 in de/nl                     -> year reading
         ─► punctuation, hyphens and apostrophes -> space (French/Italian elision
            "l'homme" -> "l homme" on both sides), diacritics KEPT
         ─► filler words dropped (short, conservative list per language)
         ─► spelled letters "b m w" -> "bmw", skipping real one-letter words
    Compounds (de "Kunden Service" vs "Kundenservice") are merged at alignment
    time, in wer.py, using OLB's normalize_compound_pairs.

Why not OLB's normalizer: it strips punctuation, THEN num2words adds hyphens, so
"vingt-trois" vs "23" scores 2 errors; "3,5" becomes "drei fünf"; 1987 in German
becomes "eintausendneunhundert...". OLB-compatible scores are still computed
separately (olb/multilingual.py) to reproduce published numbers.

Known limits, left to the semantic judge: German ordinals ("3. Mai"), times
("14:30"), inflected Polish numerals, currency before the number in speech.
Bump ML_VERSION on any change.
"""
from __future__ import annotations

import re
import unicodedata

import num2words
import regex

from .olb.normalizer import remove_non_speech_annotations

ML_VERSION = "ml-1"
SUPPORTED = ("de", "fr", "es", "it", "pt", "nl", "pl", "sv", "da", "fi", "no", "cs", "ro", "hu")

# decimal word, percent, "and", euro; which langs read decimals digit by digit
LANG = {
    "de": {"dec": "komma", "pct": "prozent", "and": "und", "eur": "euro", "dec_digits": True},
    "fr": {"dec": "virgule", "pct": "pour cent", "and": "et", "eur": "euros", "dec_digits": False},
    "es": {"dec": "coma", "pct": "por ciento", "and": "y", "eur": "euros", "dec_digits": False},
    "it": {"dec": "virgola", "pct": "per cento", "and": "e", "eur": "euro", "dec_digits": False},
    "pt": {"dec": "vírgula", "pct": "por cento", "and": "e", "eur": "euros", "dec_digits": False},
    "nl": {"dec": "komma", "pct": "procent", "and": "en", "eur": "euro", "dec_digits": True},
    "pl": {"dec": "przecinek", "pct": "procent", "and": "i", "eur": "euro", "dec_digits": True},
    "sv": {"dec": "komma", "pct": "procent", "and": "och", "eur": "euro", "dec_digits": True},
    "da": {"dec": "komma", "pct": "procent", "and": "og", "eur": "euro", "dec_digits": True},
    "no": {"dec": "komma", "pct": "prosent", "and": "og", "eur": "euro", "dec_digits": True},
    "fi": {"dec": "pilkku", "pct": "prosenttia", "and": "ja", "eur": "euroa", "dec_digits": True},
    "cs": {"dec": "celá", "pct": "procent", "and": "a", "eur": "eur", "dec_digits": False},
    "ro": {"dec": "virgulă", "pct": "la sută", "and": "și", "eur": "euro", "dec_digits": False},
    "hu": {"dec": "egész", "pct": "százalék", "and": "és", "eur": "euró", "dec_digits": False},
}
YEAR_LANGS = {"de", "nl"}          # "1987" is read "neunzehnhundert..." / "negentienhonderd..."
N2W_LANG = {"no": "no", "pt": "pt"}

# hesitations only; nothing that is also a real word in that language
FILLERS = {
    "de": {"äh", "ähm", "öh", "öhm", "hm", "hmm", "mhm", "ehm"},
    "fr": {"euh", "heu", "hum", "hmm", "mhm", "bah"},
    "es": {"eh", "ehm", "em", "mm", "mmm", "hmm", "mhm"},
    "it": {"ehm", "uhm", "mm", "mmm", "hmm", "mhm"},
    "pt": {"hum", "hmm", "ahn", "éh", "mhm"},
    "nl": {"eh", "uh", "uhm", "ehm", "hmm", "mhm"},
    "pl": {"yyy", "eee", "hmm", "mhm", "yhm"},
}
# one-letter real words: never glued into a spelled-letter run
SINGLE_WORDS = {
    "fr": {"a", "y"}, "es": {"a", "e", "o", "u", "y"}, "it": {"a", "e", "i", "o"},
    "pt": {"a", "e", "o"}, "pl": {"a", "i", "o", "u", "w", "z"}, "cs": {"a", "i", "k", "o", "s", "u", "v", "z"},
    "ro": {"a", "o", "e"}, "hu": {"a"}, "sv": {"i", "å", "ö"}, "da": {"i", "å"}, "no": {"i", "å"},
}

_SEP = r"[.   ]"
_NUM = re.compile(rf"(?<![\w,.])(\d{{1,3}}(?:{_SEP}\d{{3}})+|\d+)(?:([,.])(\d+))?(?![\w])")


def _n2w(n: int, lang: str, to: str = "cardinal") -> str:
    try:
        return num2words.num2words(n, lang=N2W_LANG.get(lang, lang), to=to)
    except (NotImplementedError, OverflowError):
        return str(n)


def _digits(s: str, lang: str) -> str:
    return " ".join(_n2w(int(c), lang) for c in s)


def _number(m: re.Match, lang: str) -> str:
    whole, sep, frac = m.group(1), m.group(2), m.group(3)
    grouped = bool(re.search(_SEP, whole))
    digits = re.sub(_SEP, "", whole)
    if sep == "." and frac is not None and len(frac) == 3 and not grouped:
        digits, sep, frac = digits + frac, None, None      # "10.000" thousands, not 10.0
    if (digits.startswith("0") and len(digits) > 1) or (len(digits) >= 7 and not grouped):
        out = _digits(digits, lang)
    elif lang in YEAR_LANGS and len(digits) == 4 and 1100 <= int(digits) <= 1999 and not grouped:
        out = _n2w(int(digits), lang, "year")
    else:
        out = _n2w(int(digits), lang)
    if frac is not None:
        conf = LANG.get(lang, {})
        dec_word = conf.get("dec", "")
        tail = _digits(frac, lang) if conf.get("dec_digits", True) or frac.startswith("0") \
            else _n2w(int(frac), lang)
        out = f"{out} {dec_word} {tail}"
    return f" {out} "


def _letters(toks: list[str], lang: str) -> list[str]:
    keep = SINGLE_WORDS.get(lang, set())
    out, run = [], []

    def close():
        out.append("".join(run)) if len(run) >= 2 else out.extend(run)
        run.clear()
    for t in toks:
        if len(t) == 1 and t.isalpha() and t not in keep:
            run.append(t)
        else:
            close()
            out.append(t)
    close()
    return out


def normalize_ml_tokens(text: str, lang: str) -> list[str]:
    if not text:
        return []
    conf = LANG.get(lang, {})
    s = unicodedata.normalize("NFKC", text).lower()
    s = remove_non_speech_annotations(s)
    s = re.sub(r"(\d)\s*%", rf"\1 {conf.get('pct', '')} ", s)
    s = re.sub(r"€\s*([\d.,   ]*\d)", rf"\1 {conf.get('eur', 'euro')} ", s)
    s = s.replace("€", f" {conf.get('eur', 'euro')} ")
    s = s.replace("&", f" {conf.get('and', '')} ")
    s = _NUM.sub(lambda m: _number(m, lang), s)
    s = "".join(" " if unicodedata.category(c)[0] in "SP" else c for c in s)
    s = regex.sub(r"[^\w\s]", " ", s)
    fill = FILLERS.get(lang, set())
    toks = [t for t in s.split() if t not in fill]
    return _letters(toks, lang)


def normalize_ml(text: str, lang: str) -> str:
    return " ".join(normalize_ml_tokens(text, lang))
