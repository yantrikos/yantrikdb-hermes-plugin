"""Write-time fact identity: what is a duplicate, what is a confirmation, what
is a correction — and what this module deliberately does not decide.

The engine already has the primitives (claims with polarity/modality/validity,
``correct``/``supersedes``, conflicts, consolidation). What it does not have is a
check *before* a write: "is this fact already stored?". This module supplies the
decision, not a storage layer.

Three answers, and only three:

* ``NEW`` — the fact is not in the ledger.
* ``CONFIRM`` — the same fact (slot + normalized value + polarity) was seen
  before, in a **different** session: an independent confirmation, not a
  duplicate. Writing a second row would make the learner count one fact twice.
* ``SUPERSEDE`` — the same slot carries a *different* value and the sentence
  marks a correction ("nein, …", "actually, …"): a revision, which must never be
  treated as a duplicate.

If the slot has a different value and the sentence is **not** marked as a
correction, the answer is ``NEW``: the user may have moved, changed jobs or
changed their mind, and the engine's conflict scanner is the right place to
surface that, not a text-level dedup rule.

**What the ledger is not.** It is process-local, bounded and lost on restart. It
is an optimisation and a confirmation counter, not a durable dedup index; after a
restart a repeated fact can be written again. The durable answer is the engine's
claim identity or an idempotency key on a host-minted ``message_uid``, both of
which need a carrier this plugin does not own.
"""
from __future__ import annotations

import re
import threading
import time
from dataclasses import dataclass, field
from typing import Literal

Decision = Literal["new", "confirm", "supersede", "repeat"]

_ARTICLES = {
    "der", "die", "das", "den", "dem", "des", "ein", "eine", "einen", "einem",
    "the", "a", "an", "le", "la", "les", "un", "une",
}
_WS = re.compile(r"\s+")


def normalize_value(value: str) -> str:
    """Case-fold, collapse whitespace, drop a leading article and outer quotes.

    Normalisation is intentionally shallow: it must not turn "Berlin" and
    "Berlín" into one value, because that is a language decision, not a
    formatting one.
    """
    v = (value or "").strip().strip("\"'„“”").casefold()
    v = _WS.sub(" ", v)
    parts = v.split(" ")
    if len(parts) > 1 and parts[0] in _ARTICLES:
        v = " ".join(parts[1:])
    return v


@dataclass(frozen=True)
class FactKey:
    slot: str
    value: str
    polarity: int

    @classmethod
    def of(cls, *, slot: str, value: str, polarity: int = 1) -> "FactKey":
        return cls(slot=slot, value=normalize_value(value), polarity=polarity)


@dataclass
class _Entry:
    rid: str | None
    count: int = 1
    first_seen: float = field(default_factory=time.time)
    last_seen: float = field(default_factory=time.time)
    sessions: list[str] = field(default_factory=list)   # bounded, newest last


class ConfirmationCache:
    """Bounded, thread-safe, process-local **cache** of recently written facts.

    Named "cache" and not "ledger" on purpose: nothing here is durable, nothing
    is queryable later, and no caller may treat a miss as "this fact is new in
    the store". A miss after a restart is exactly what will happen.
    """

    def __init__(self, max_entries: int = 4096, max_sessions: int = 8) -> None:
        self._max = max_entries
        self._max_sessions = max_sessions
        self._entries: dict[FactKey, _Entry] = {}
        self._by_slot: dict[tuple[str, int], set[str]] = {}
        self._lock = threading.Lock()

    # -- queries ---------------------------------------------------------
    def decide(self, key: FactKey, *, session_id: str | None, correction: bool) -> Decision:
        with self._lock:
            entry = self._entries.get(key)
            if entry is not None:
                if session_id and session_id in entry.sessions:
                    return "repeat"
                return "confirm"
            known_values = self._by_slot.get((key.slot, key.polarity), set())
            if known_values and key.value not in known_values and correction:
                return "supersede"
            return "new"

    def get(self, key: FactKey) -> _Entry | None:
        with self._lock:
            return self._entries.get(key)

    # -- mutations -------------------------------------------------------
    def remember(self, key: FactKey, *, rid: str | None, session_id: str | None) -> None:
        with self._lock:
            entry = self._entries.get(key)
            if entry is None:
                if len(self._entries) >= self._max:
                    self._evict_one()
                entry = _Entry(rid=rid)
                self._entries[key] = entry
            else:
                entry.count += 1
                entry.rid = entry.rid or rid
            entry.last_seen = time.time()
            if session_id and session_id not in entry.sessions:
                entry.sessions.append(session_id)
                if len(entry.sessions) > self._max_sessions:
                    entry.sessions.pop(0)
            self._by_slot.setdefault((key.slot, key.polarity), set()).add(key.value)

    def _evict_one(self) -> None:
        oldest = min(self._entries.items(), key=lambda kv: kv[1].last_seen)
        del self._entries[oldest[0]]

    def stats(self) -> dict[str, int]:
        with self._lock:
            return {
                "entries": len(self._entries),
                "slots": len(self._by_slot),
                "confirmations": sum(e.count - 1 for e in self._entries.values()),
            }

    def reset(self) -> None:
        with self._lock:
            self._entries.clear()
            self._by_slot.clear()



#: Backwards-compatible alias for the prototype name.
FactLedger = ConfirmationCache

__all__ = ["ConfirmationCache", "Decision", "FactKey", "FactLedger", "normalize_value"]
