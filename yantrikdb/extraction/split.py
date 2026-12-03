"""Sentence splitting that works without a model and without a language list.

Two jobs, both cheap:

* split a turn into sentences (regex plus a guard for the abbreviations that
  actually occur in chat messages: ``z.B.``, ``Dr.``, ``e.g.``, decimals);
* flag sentences that mix scripts, so a German sentence inside an English turn
  is not handed to the English pack.

The splitter is deliberately not a trained segmenter. :mod:`wtpsplit` (SaT,
85 languages) or ``pysbd`` are better at hard cases; both pull a model or a
large rule base into a hot path that must stay under a millisecond. The
trade-off is documented, and the pack API accepts a different splitter.
"""
from __future__ import annotations

import re

# Abbreviations that end with a dot but do not end a sentence. Kept short on
# purpose: an over-long list swallows real sentence ends.
_ABBREVIATIONS: dict[str, frozenset[str]] = {
    "de": frozenset({
        "z.b", "z. b", "u.a", "u. a", "d.h", "d. h", "bzw", "ca", "nr", "dr",
        "prof", "abs", "art", "sog", "evtl", "ggf", "inkl", "max", "min",
        "mrd", "mio", "str", "tel", "vgl", "zzt", "allg",
    }),
    "en": frozenset({
        "e.g", "i.e", "etc", "vs", "mr", "mrs", "ms", "dr", "prof", "approx",
        "dept", "est", "fig", "no", "inc", "ltd", "co", "jr", "sr", "st",
    }),
    "fr": frozenset({"m", "mme", "dr", "cf", "ex", "p.ex", "env", "av"}),
}

_SENTENCE_END = re.compile(r"(?<=[.!?…])\s+|\n+")
_TRAILING_WORD = re.compile(r"([A-Za-zÀ-ÿ.\-]+)\.$")
_NEXT_START = re.compile(r"^[\"'(\[]?([A-ZÀ-Ý0-9ÄÖÜ])")


def _is_abbreviation(chunk: str, language: str) -> bool:
    m = _TRAILING_WORD.search(chunk)
    if not m:
        return False
    token = m.group(1).lower().strip(".")
    if token in _ABBREVIATIONS.get(language, frozenset()):
        return True
    # German ordinals ("am 3.") and single initials ("J. R. R.") do not end a
    # sentence either.
    if token.isdigit() and len(token) <= 2:
        return True
    return len(token) == 1 and token.isalpha()


def split_sentences(text: str, *, language: str = "und") -> list[tuple[str, int]]:
    """Return ``(sentence, offset)`` pairs; offsets index into ``text``.

    Concatenating the sentences with their separators reproduces the input, so
    a caller can map a span back to the original turn.
    """
    if not text or not text.strip():
        return []
    out: list[tuple[str, int]] = []
    start = 0
    for sep in _SENTENCE_END.finditer(text):
        chunk = text[start:sep.start()]
        nxt = text[sep.end(): sep.end() + 2]
        if not chunk.strip():
            start = sep.end()
            continue
        if _is_abbreviation(chunk, language) or not _NEXT_START.match(nxt):
            continue
        # Keep the terminal punctuation with the sentence: every pattern in a
        # pack anchors on it, and a sentence without its period is a different
        # string than the one the patterns were written for.
        if sep.group(0)[0] in ".!?…":
            chunk = text[start:sep.start() + 1]
        out.append((chunk, start))
        start = sep.end()
    tail = text[start:]
    if tail.strip():
        out.append((tail, start))
    return out


def script_of(text: str) -> str:
    """Coarse script label — enough to route a sentence, not to identify it."""
    counts = {"latin": 0, "cyrillic": 0, "greek": 0, "arabic": 0, "han": 0, "other": 0}
    for ch in text:
        if not ch.isalpha():
            continue
        cp = ord(ch)
        if cp < 0x250 or 0x1E00 <= cp <= 0x1EFF:
            counts["latin"] += 1
        elif 0x0400 <= cp <= 0x04FF:
            counts["cyrillic"] += 1
        elif 0x0370 <= cp <= 0x03FF:
            counts["greek"] += 1
        elif 0x0600 <= cp <= 0x06FF:
            counts["arabic"] += 1
        elif 0x4E00 <= cp <= 0x9FFF or 0x3040 <= cp <= 0x30FF:
            counts["han"] += 1
        else:
            counts["other"] += 1
    if not any(counts.values()):
        return "und"
    return max(counts, key=lambda label: counts[label])
