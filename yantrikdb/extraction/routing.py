"""Which pack(s) run on one sentence.

Three revisions were needed, and each one is a measurement, not a preference:

1. A **single-winner vote** misroutes mixed sentences. "I live in Berlin und
   arbeite bei SAP" is one sentence with two languages; whichever pack wins,
   half the sentence is invisible.
2. A **margin rule** (winner must beat the runner-up by 2×) turns short factual
   sentences into ``und``, which means **no pack runs at all**. "Ich bevorzuge
   Kaffee." has exactly one German stopword — and it is the sentence class this
   module exists for.
3. ``MIN_HITS = 2`` alone had the same effect: the short declarative sentences
   that carry facts have the fewest function words.

So the rule is a ladder, cheapest evidence first:

* every pack with at least two function-word hits (at most two packs);
* else the single pack with one hit;
* else **all** full-coverage packs — the patterns are precise, and a sentence
  with no function words at all ("Call me Alex.") gives routing nothing to go on.

A wrong route costs a missed candidate; it cannot fabricate one, because the
patterns still have to match. The expensive mistake is running nothing.
"""
from __future__ import annotations

import re

from . import registry
from .packs.base import LanguagePack

MIN_HITS = 2
MAX_PACKS = 2
_WORD = re.compile(r"[^\W\d_]+", re.UNICODE)


def pack_scores(sentence: str) -> list[tuple[LanguagePack, int]]:
    words = [w.casefold() for w in _WORD.findall(sentence)]
    if not words:
        return []
    scored = []
    for pack in registry.language_packs():
        hits = sum(1 for w in words if w in pack.stopwords)
        if hits:
            scored.append((pack, hits))
    scored.sort(key=lambda ph: ph[1], reverse=True)
    return scored


def select(sentence: str, forced: tuple[str, ...] | None) -> list[LanguagePack]:
    if forced:
        return [p for p in (registry.get(iso) for iso in forced) if p is not None]
    scored = pack_scores(sentence)
    strong = [p for p, hits in scored if hits >= MIN_HITS][:MAX_PACKS]
    if strong:
        return strong
    if scored:
        return [scored[0][0]]
    return [p for p in registry.language_packs() if p.coverage == "full"]
