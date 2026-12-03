"""Language identification for the cheap tier: script + function-word profile.

No model, no download, no dependency. The decision is per *sentence*, because a
turn can be mixed ("ok, aber ich wohne in Berlin") and a whole-turn vote would
route the German half to the English pack.

Two stages:

1. **Script.** Cyrillic, Greek, Arabic or CJK text cannot be any of the shipped
   Latin-script packs; it returns ``"und"`` and only the generic (URL/e-mail)
   patterns apply. This is a *routing* decision, not a linguistic one.
2. **Function-word vote.** Each pack contributes its stopword set; the pack with
   the most hits wins, provided it has at least two hits and at least twice the
   runner-up. Otherwise the sentence stays ``"und"``.

The thresholds are deliberately conservative: a wrong language routes a sentence
to the wrong patterns, and a false positive is worse than a miss here — the
missed sentence is still stored verbatim by the caller.
"""
from __future__ import annotations

import re

from .registry import language_packs
from .split import script_of

_WORD = re.compile(r"[^\W\d_]+", re.UNICODE)

#: Minimum function-word hits before a language may be chosen.
MIN_HITS = 2
#: The winner must beat the runner-up by this factor.
MIN_MARGIN = 2.0


def identify(sentence: str) -> tuple[str, float]:
    """Return ``(iso, confidence)``; ``"und"`` when the vote is not decisive."""
    if not sentence or not sentence.strip():
        return "und", 0.0
    if script_of(sentence) not in ("latin", "und"):
        return "und", 0.0
    words = [w.casefold() for w in _WORD.findall(sentence)]
    if not words:
        return "und", 0.0
    scores: dict[str, int] = {}
    for pack in language_packs():
        hits = sum(1 for w in words if w in pack.stopwords)
        if hits:
            scores[pack.iso] = hits
    if not scores:
        return "und", 0.0
    ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
    best_iso, best = ranked[0]
    runner = ranked[1][1] if len(ranked) > 1 else 0
    if best < MIN_HITS:
        return "und", 0.0
    if runner and best < runner * MIN_MARGIN:
        return "und", 0.0
    return best_iso, round(best / (best + runner), 2) if runner else 1.0
