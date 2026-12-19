"""Derived memories point back to their source turn (#162).

Every memory the plugin derives from the conversation (an explicit ``yantrikdb_remember``
made mid-session, an extraction candidate, a MEMORY.md mirror, a delegation result) is
written with::

    metadata.src = {session_id, seq, rid}

where ``rid`` is the ledger record of the source turn (#161) and ``seq`` its position in
the session. Only when a ledger exists (``capture`` is ``conversation`` or ``full``). At
``user`` there is no ledger, and no ``src`` is written at all: a ``seq`` there would be
an in-process count with no record behind it, and the day the store moves to
``conversation`` the ledger numbers the same session from 0 again, so an old
``{session_id, seq}`` would resolve to a different turn. ``session_id`` is already in
every write's top-level metadata.

Explicit writes happen *during* a turn, before ``sync_turn`` puts that turn into the
ledger. They are written with ``src = {session_id}`` (enough for the forget cascade) and
bound once the turn is captured: :class:`SourceBinder` holds them per turn, and the
pointer is merged in with ``correct(metadata_merge=...)``, which keeps the rid.

Resolution is a lookup, not a search: one ``get_memory`` on the ledger.

The self-check needs no model. The identifiers and numbers of a derived memory must
occur in its source turn; one that is missing makes the memory ``ungrounded``.
"""

from __future__ import annotations

import re
import threading
from datetime import UTC, datetime
from typing import Any

SRC_KEY = "src"

# Check outcomes.
GROUNDED = "grounded"
UNGROUNDED = "ungrounded"
UNCHECKED = "unchecked"     # the memory holds no identifier or number to check
CLIPPED = "clipped"         # something is missing, but the source turn was clipped

# A token starts and ends with a word character; inside it may hold the punctuation of
# identifiers (paths, refs, versions, URLs, emails).
_TOKEN = re.compile(r"\w(?:[\w.#/@:+\-]*\w)?")
_DIGITS = re.compile(r"\d+")
_CAMEL = re.compile(r"[a-z][A-Z]")
_DOTTED = re.compile(r"\w{2,}\.\w{2,}")
_PARTS = re.compile(r"[#/@]+")

# Bound turns kept per session for writes that finish after their turn was captured.
_KEEP_TURNS = 8


def make_src(session_id: str, pointer: dict[str, Any] | None = None) -> dict[str, Any]:
    """``{session_id}`` alone (pending), or ``{session_id, seq, rid}``."""
    src: dict[str, Any] = {"session_id": session_id}
    if pointer and pointer.get("rid"):
        src["seq"] = pointer.get("seq")
        src["rid"] = pointer["rid"]
    return src


# ---------------------------------------------------------------------------
# Self-check
# ---------------------------------------------------------------------------

def anchors(text: str) -> list[str]:
    """The identifiers and numbers of ``text``, in order, without repeats.

    An anchor is a token that holds a digit, or ``_ / # @``, or a camelCase join, or a
    dot between two words (``file.py``, ``example.com``). Plain words are not anchors:
    a derived memory rephrases ("User prefers ...") and that is not a fault.
    """
    out: list[str] = []
    seen: set[str] = set()
    for m in _TOKEN.finditer(text or ""):
        tok = m.group(0)
        if not (any(ch.isdigit() for ch in tok) or any(ch in tok for ch in "_/#@")
                or _CAMEL.search(tok) or _DOTTED.search(tok)):
            continue
        key = tok.lower()
        if key not in seen:
            seen.add(key)
            out.append(tok)
    return out


def _occurs(anchor: str, source_lower: str, source_tokens: set[str], source_digits: set[str]) -> bool:
    a = anchor.lower()
    if a in source_tokens:
        return True
    # A boundary match inside a longer token ("412" in "#412", "repo#412" in "x/repo#412").
    if re.search(r"(?<![\w])" + re.escape(a) + r"(?![\w])", source_lower):
        return True
    parts = [x for x in _PARTS.split(a) if x]
    if len(parts) > 1:
        # A joined reference written apart in the source ("example/repo#412" against
        # "PR #412 in example/repo"): every part must occur on its own. A changed
        # part ("example/other-repo", ".../runbook/413") still fails.
        return all(_occurs(x, source_lower, source_tokens, source_digits) for x in parts)
    runs = _DIGITS.findall(a)
    if runs and not re.sub(r"[\d\W_]", "", a):
        # A number written with other separators ("2026-05-29" against "2026/05/29",
        # "3.30" against "3:30"): every digit run must occur as a run of its own.
        return all(r in source_digits for r in runs)
    return False


def self_check(memory_text: str, source_text: str, *, source_clipped: bool = False) -> dict[str, Any]:
    """Is every identifier and number of the memory in its source turn? No model.

    Returns ``{"status", "anchors", "missing"}``; ``status`` is ``grounded``,
    ``ungrounded``, ``unchecked`` (no anchors to check) or ``clipped`` (something is
    missing, but the source turn was clipped, so its absence proves nothing).
    """
    found = anchors(memory_text)
    if not found:
        return {"status": UNCHECKED, "anchors": 0, "missing": []}
    src = source_text or ""
    lower = src.lower()
    tokens = {t.lower() for t in _TOKEN.findall(src)}
    digits = set(_DIGITS.findall(src))
    missing = [a for a in found if not _occurs(a, lower, tokens, digits)]
    if not missing:
        status = GROUNDED
    elif source_clipped:
        status = CLIPPED
    else:
        status = UNGROUNDED
    return {"status": status, "anchors": len(found), "missing": missing}


# ---------------------------------------------------------------------------
# Resolution
# ---------------------------------------------------------------------------

def _iso(ts: Any) -> str | None:
    if not isinstance(ts, int | float) or isinstance(ts, bool):
        return None
    return datetime.fromtimestamp(float(ts), tz=UTC).isoformat().replace("+00:00", "Z")


def src_of(record: dict[str, Any]) -> dict[str, Any] | None:
    """The record's ``metadata.src``, when it has one."""
    src = (record.get("metadata") or {}).get(SRC_KEY)
    return src if isinstance(src, dict) and src.get("session_id") is not None else None


def resolve(ledger: Any, record: dict[str, Any], *, check: bool = True) -> dict[str, Any] | None:
    """The source turn of a derived record, by one point read on the ledger.

    None when the record has no ``src``. Otherwise a dict with ``status``:

    * ``ok``         the source turn, verbatim, with ``turn`` and (``check``) the self-check
    * ``unbound``    written mid-turn and never bound (the turn was not captured)
    * ``missing``    the source turn is gone (forgotten) or unreadable
    * ``no-ledger``  this process has no ledger to resolve against
    """
    src = src_of(record)
    if src is None:
        return None
    out: dict[str, Any] = {
        "session_id": src.get("session_id"),
        "seq": src.get("seq"),
        "rid": src.get("rid"),
    }
    if ledger is None:
        out["status"] = "no-ledger"
        return out
    rid = src.get("rid")
    if not rid:
        out["status"] = "unbound"
        return out
    turn = ledger.get_turn(str(rid))
    if turn is None:
        out["status"] = "missing"
        return out
    md = turn.get("metadata") or {}
    out["status"] = "ok"
    out["turn"] = {
        "rid": turn.get("rid"),
        "session_id": md.get("session_id"),
        "seq": md.get("seq"),
        "role": md.get("role"),
        "created_at": turn.get("created_at"),
        "created_at_iso": _iso(turn.get("created_at")),
        "text": turn.get("text"),
        **({"clipped": md["clipped"]} if md.get("clipped") else {}),
    }
    if check:
        out["check"] = self_check(
            str(record.get("text") or ""), str(turn.get("text") or ""),
            source_clipped=bool(md.get("clipped")),
        )
    return out


# ---------------------------------------------------------------------------
# Binding writes made during a turn to that turn
# ---------------------------------------------------------------------------

class SourceBinder:
    """Pairs writes made during a turn with the ledger record of that turn.

    A turn has a token per session. A write made during the turn takes the open token
    (:meth:`open_token`). ``sync_turn`` closes it on the caller's thread
    (:meth:`close_turn`); its worker captures the turn and calls :meth:`settle` with the
    pointer, which returns every write registered so far for binding. A write that
    finishes later finds the pointer already settled (:meth:`pointer`) or gets it back
    from :meth:`register`. Either order binds once.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._open: dict[str, int] = {}
        self._pending: dict[tuple[str, int], list[tuple[str, str]]] = {}
        self._settled: dict[tuple[str, int], dict[str, Any] | None] = {}
        self.counts: dict[str, int] = {}

    def count(self, key: str, n: int = 1) -> None:
        with self._lock:
            self.counts[key] = self.counts.get(key, 0) + n

    def open_token(self, session_id: str) -> int:
        with self._lock:
            return self._open.get(session_id, 0)

    def close_turn(self, session_id: str) -> int:
        """The token of the turn ``sync_turn`` is closing; later writes get the next."""
        with self._lock:
            tok = self._open.get(session_id, 0)
            self._open[session_id] = tok + 1
            return tok

    def pointer(self, session_id: str, token: int) -> tuple[bool, dict[str, Any] | None]:
        """``(settled, pointer)`` for a turn token."""
        with self._lock:
            key = (session_id, token)
            return key in self._settled, self._settled.get(key)

    def register(self, session_id: str, token: int, rid: str, namespace: str) -> tuple[bool, dict[str, Any] | None]:
        """Hold ``rid`` for binding. Returns ``(settled, pointer)``: if the turn has already
        settled, nothing is held and the caller binds (or gives up) now."""
        with self._lock:
            key = (session_id, token)
            if key in self._settled:
                return True, self._settled[key]
            self._pending.setdefault(key, []).append((rid, namespace))
            return False, None

    def settle(self, session_id: str, token: int, pointer: dict[str, Any] | None) -> list[tuple[str, str]]:
        """Record the turn's pointer (None: the turn has no ledger record) and return the
        writes waiting for it."""
        with self._lock:
            key = (session_id, token)
            self._settled[key] = pointer
            stale = sorted(t for (s, t) in self._settled if s == session_id)[:-_KEEP_TURNS]
            for t in stale:
                self._settled.pop((session_id, t), None)
            return self._pending.pop(key, [])

    def forget_session(self, session_id: str) -> None:
        with self._lock:
            for key in [k for k in self._pending if k[0] == session_id]:
                self._pending.pop(key, None)
            for key in [k for k in self._settled if k[0] == session_id]:
                self._settled.pop(key, None)

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                "counts": dict(sorted(self.counts.items())),
                "pending": sum(len(v) for v in self._pending.values()),
            }


__all__ = [
    "CLIPPED",
    "GROUNDED",
    "SRC_KEY",
    "UNCHECKED",
    "UNGROUNDED",
    "SourceBinder",
    "anchors",
    "make_src",
    "resolve",
    "self_check",
    "src_of",
]
