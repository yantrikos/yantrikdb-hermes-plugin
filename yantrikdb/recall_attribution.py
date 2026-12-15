"""Internal attribution registry for memories the automatic recall path provided (#118).

The provider can observe two stages without guessing:

- **retrieved**: the engine returned a hit (after the provider's score and
  candidate filters);
- **provided**: the rendered block was returned to the host by ``prefetch()``.
  This does **not** prove the host placed it in the final LLM context — the
  provider never sees the final rendered prompt or whether the host dropped
  the block.

A memory provided is never counted or labelled as **injected into the final
context**, **used**, or **useful**. Those are host/outcome facts the provider
cannot observe. Only an explicit host/tool label (``yantrikdb_recall``
reinforce/demote, ``yantrikdb_reject_recalled``) may mark an episode
**named**; a successful provision itself never creates a label. No
host-final-context confirmation hook exists in the current provider contract,
so no "injected" level is recorded here.

Fail-closed rules:
- no session key -> no record (a block that cannot be attributed is still
  returned to the host, it just cannot be labelled later);
- labels only match episodes already present in the current in-memory
  session; after a restart/re-initialize the registry is empty, so an old
  label is discarded rather than guessed;
- episodes are keyed by (session, rid), so the same record provided on two
  turns maps to one episode and one label.
"""

from __future__ import annotations

import hashlib
import threading
import time
from typing import Any
from uuid import uuid4


def _episode_id(session_key: str, rid: str) -> str:
    raw = f"{session_key}\0{rid}".encode("utf-8", "surrogatepass")
    return hashlib.sha256(raw).hexdigest()[:16]


class RecallAttributionRegistry:
    """In-memory, per-session registry of recall hits the provider provided."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._sessions: dict[str, dict[str, Any]] = {}

    def _session(self, session_key: str) -> dict[str, Any]:
        return self._sessions.setdefault(
            session_key, {"provided_blocks": [], "episodes": {}}
        )

    def record_provided(
        self,
        session_key: str,
        retrieved_count: int,
        items: list[dict[str, Any]],
        *,
        turn_number: int,
    ) -> str:
        """Record one block the provider returned to the host. Returns its id."""
        if not session_key:
            return ""
        clean: list[dict[str, Any]] = []
        for rank, r in enumerate(items or []):
            rid = str(r.get("rid") or "")
            if not rid:
                continue
            clean.append({
                "rid": rid,
                "episode_id": _episode_id(session_key, rid),
                "rank": rank,
                "score": r.get("score"),
                "namespace": r.get("namespace"),
                "why_retrieved": list(r.get("why_retrieved") or []),
            })
        if not clean:
            return ""
        provision_id = uuid4().hex
        now = time.time()
        with self._lock:
            session = self._session(session_key)
            episodes: dict[str, dict[str, Any]] = session["episodes"]
            for item in clean:
                ep = episodes.setdefault(
                    item["episode_id"],
                    {
                        "rid": item["rid"],
                        "first_turn": turn_number,
                        "last_turn": turn_number,
                        "provided_count": 0,
                        "named": False,
                        "label_sources": [],
                    },
                )
                ep["provided_count"] += 1
                ep["last_turn"] = turn_number
            session["provided_blocks"].append({
                "provision_id": provision_id,
                "turn": turn_number,
                "at": now,
                "retrieved": int(retrieved_count),
                "items": clean,
            })
        return provision_id

    def mark_named(
        self, session_key: str, rids: list[str], label_source: str
    ) -> int:
        """Mark episodes named by an explicit host/tool label. Returns matches."""
        if not session_key:
            return 0
        wanted = {str(r) for r in rids if r}
        if not wanted:
            return 0
        matched = 0
        with self._lock:
            session = self._sessions.get(session_key)
            if not session:
                return 0
            for ep in session["episodes"].values():
                if ep["rid"] in wanted:
                    ep["named"] = True
                    if label_source not in ep["label_sources"]:
                        ep["label_sources"].append(label_source)
                    matched += 1
        return matched

    @staticmethod
    def _audit_session(session: dict[str, Any] | None) -> dict[str, int]:
        if not session:
            return {
                "retrieved": 0,
                "provided_blocks": 0,
                "provided_items": 0,
                "episodes": 0,
                "named_episodes": 0,
            }
        blocks = session["provided_blocks"]
        episodes = session["episodes"]
        return {
            "retrieved": sum(int(i.get("retrieved") or 0) for i in blocks),
            "provided_blocks": len(blocks),
            "provided_items": sum(len(i.get("items") or []) for i in blocks),
            "episodes": len(episodes),
            "named_episodes": sum(1 for e in episodes.values() if e["named"]),
        }

    def audit(self, session_key: str) -> dict[str, int]:
        """Session counts: retrieved, provided, episodes, named."""
        with self._lock:
            return self._audit_session(self._sessions.get(session_key))

    def snapshot(self, session_key: str) -> dict[str, Any]:
        """JSON-safe view for diagnostics/tests (includes the provided records)."""
        with self._lock:
            session = self._sessions.get(session_key)
            if not session:
                return {"session": session_key, "audit": self._audit_session(None)}
            return {
                "session": session_key,
                "audit": self._audit_session(session),
                "provided_blocks": [dict(i) for i in session["provided_blocks"]],
                "episodes": {
                    ep_id: dict(ep) for ep_id, ep in session["episodes"].items()
                },
            }

    def audit_and_clear(self, session_key: str) -> dict[str, int]:
        """Return the audit and drop the session atomically."""
        with self._lock:
            session = self._sessions.pop(session_key, None)
            return self._audit_session(session)

    def clear(self, session_key: str) -> None:
        with self._lock:
            self._sessions.pop(session_key, None)

    def clear_all(self) -> None:
        with self._lock:
            self._sessions.clear()
