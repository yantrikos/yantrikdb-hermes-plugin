"""Lifecycle guarantees at the Hermes ↔ YantrikDB seam.

Two properties are pinned here, both measured as broken on v0.30.0 (issues #120, #121):

* a prefetched block belongs to a **request**, not to a session slot — a worker that
  finishes late is not served, an older worker cannot overwrite a newer turn's block,
  and a late write cannot resurrect a block that a session switch cleared;
* maintenance runs under **one** lock across all entry points, a failed pass releases
  the cadence slot, and a write that has not started is dropped after shutdown.

Each test states the old behaviour where it differs, so the change is visible in CI.

#163 replaced one contract on purpose: the memory block is no longer the previous
turn's look-ahead. `prefetch()` recalls for the query it is serving, on one bounded
worker under a deadline; `queue_prefetch()` still computes the skill block for the next
turn. The request-identity guarantees therefore apply to the skill block (queued) and
to the auto-recall worker (late results are discarded); tests marked "#163" were
rewritten for that and say what they pinned before.
"""
from __future__ import annotations

import threading
import time
from unittest.mock import MagicMock, patch

import pytest


class BlockingClient(MagicMock):
    """A client whose recall/skill_search/think block on Events (deterministic ordering)."""

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.gates: dict[str, threading.Event] = {}
        self.entered: dict[str, threading.Event] = {}
        self.think_calls = 0
        self.think_max = 0
        self.think_active = 0
        self.think_gate = threading.Event()
        self.think_entered = threading.Event()
        self.think_gate.set()
        self.think_fail = False
        self.remembered: list[str] = []
        self._lock = threading.Lock()

    def gate(self, name: str, *, open_now: bool = True) -> threading.Event:
        if name not in self.gates:
            self.gates[name] = threading.Event()
            if open_now:
                self.gates[name].set()
        self.entered.setdefault(name, threading.Event())
        return self.gates[name]

    def recall(self, query, *, namespace=None, top_k=None, domain=None):
        self.entered.setdefault(query, threading.Event()).set()
        self.gate(query).wait(10)
        return {"results": [{"rid": f"rid-{query}", "text": f"memory about {query}",
                             "score": 0.9, "namespace": namespace or "ns",
                             "created_at": time.time(), "metadata": {"source": "hermes"}}]}

    def skill_search(self, query, top_k=None):
        self.entered.setdefault("skill:" + query, threading.Event()).set()
        self.gate("skill:" + query).wait(10)
        return {"skills": [{"skill_id": f"skill-{query}", "skill_type": "procedure",
                            "score": 0.9, "body": "b"}]}

    def conflicts(self, namespace=None):
        return {"conflicts": []}

    def remember(self, text, **kwargs):
        self.remembered.append(text)
        return {"rid": "x"}

    def think(self, **kwargs):
        with self._lock:
            self.think_calls += 1
            self.think_active += 1
            self.think_max = max(self.think_max, self.think_active)
        self.think_entered.set()
        self.think_gate.wait(10)
        with self._lock:
            self.think_active -= 1
        if self.think_fail:
            import sys as _sys
            err = _sys.modules["yantrikdb_plugin_under_test"].YantrikDBError
            raise err("transient")
        return {"consolidation_count": 1, "conflicts_found": 0, "duration_ms": 1}


@pytest.fixture
def provider_of(provider_module):

    def make(client=None):
        client = client or BlockingClient()
        p = provider_module.YantrikDBMemoryProvider()
        with patch.object(provider_module, "make_backend", return_value=client):
            p.initialize("S1", agent_workspace="ws", agent_identity="coder", platform="cli")
        return p, client

    return make


def _wait(p, attr="_prefetch_thread", timeout=10):
    t = getattr(p, attr, None)
    if t is not None:
        t.join(timeout=timeout)


# --------------------------------------------------------------- prefetch identity

def test_next_turn_gets_its_own_query_not_the_look_ahead(provider_of):
    """#163, contract replaced. Before: the block computed at the end of turn N (for
    qN) was served at the start of N+1. Now N+1 gets a block for its own query only."""
    p, _ = provider_of()
    p.queue_prefetch("qN", session_id="S1")
    _wait(p)
    served = p.prefetch("qN+1", session_id="S1")
    assert "memory about qN+1 " in served
    assert "memory about qN " not in served


def test_late_worker_is_not_served_two_turns_later(provider_of):
    """Old behaviour: turn N+2 was served the block for turn N (issue #120, case 1).

    #163: the late worker is now the auto-recall worker that overran its deadline
    (before, the queued look-ahead worker). Its result must reach no later turn."""
    p, c = provider_of()
    p._config.auto_recall_deadline_ms = 50
    c.gate("qLate", open_now=False)
    assert p.prefetch("qLate", session_id="S1") == ""     # overran: nothing to serve
    c.entered["qLate"].wait(5)
    assert p.prefetch("qN+1", session_id="S1") == ""      # slot still held: no second worker
    c.gates["qLate"].set()
    _wait(p, "_auto_recall_worker")
    served = p.prefetch("qN+2", session_id="S1")
    assert "memory about qN+2" in served
    assert "qLate" not in served                          # discarded, never served


def test_older_worker_cannot_overwrite_the_newer_turn(provider_of):
    """Old behaviour: the later-finishing older worker replaced the newer block.

    #163: queued workers now carry the skill block only, so the property is pinned on
    it (before: on the memory block, which is no longer queued)."""
    p, c = provider_of()
    p._config.auto_skill_attach = True
    p._config.skills_enabled = True
    c.gate("skill:qOld", open_now=False)
    p.queue_prefetch("qOld", session_id="S1")
    c.entered["skill:qOld"].wait(5)
    p.queue_prefetch("qNew", session_id="S1")
    _wait(p)
    c.gates["skill:qOld"].set()
    time.sleep(0.3)
    skills = p._format_auto_skill_block()
    assert "skill-qNew" in skills
    assert "qOld" not in skills
    served = p.prefetch("qNext", session_id="S1")
    assert "memory about qNext" in served and "qOld" not in served


def test_late_write_cannot_resurrect_a_cleared_session(provider_of):
    """Old behaviour: the block reappeared under the old session after the switch."""
    p, c = provider_of()
    c.gate("skill:qSkill", open_now=False)
    p.queue_prefetch("qSkill", session_id="S1")
    c.entered.setdefault("qSkill", threading.Event()).set()
    time.sleep(0.1)
    p.on_session_switch("S2")
    c.gates["skill:qSkill"].set()
    time.sleep(0.4)
    assert p._prefetch_pending is None
    p.on_session_switch("S1")
    assert p._format_auto_skill_block() == ""


def test_memory_and_skill_share_one_request(provider_of):
    """#163, contract replaced. Before: the queued request carried the memory block AND
    the skills, served together or not at all. Now the request carries the skills only;
    the memory block is recalled for the serving turn's own query, and serving it still
    closes the request's window without dropping that turn's skills."""
    p, c = provider_of()
    p._config.auto_skill_attach = True
    p._config.skills_enabled = True
    p.queue_prefetch("qBoth", session_id="S1")
    _wait(p)
    entry = p._prefetch_pending
    assert entry is not None and entry["request"] == p._prefetch_generation
    assert not entry.get("block")                   # no memory is queued any more
    assert entry["skills"] and entry["skills"][0]["skill_id"] == "skill-qBoth"
    served = p.prefetch("qBoth+1", session_id="S1")
    assert "memory about qBoth+1" in served
    assert p._prefetch_closed_request == entry["request"]
    assert p._prefetch_pending is not None          # skills still belong to THIS turn
    p._format_auto_skill_block()
    assert p._prefetch_pending is None


def test_no_default_key_hands_a_block_to_another_session(provider_of):
    """Old behaviour: a provider without a session id served its block to the next session.

    #163: S2 now gets a block recalled for its own query (before: ""); what must never
    reach it is anything computed for the anonymous request."""
    p, _ = provider_of()
    p._session_id = ""
    p.queue_prefetch("qAnonymous", session_id="")
    _wait(p)
    p._session_id = "S2"
    served = p.prefetch("qOther", session_id="S2")
    assert "memory about qOther" in served
    assert "qAnonymous" not in served


# --------------------------------------------------------------- maintenance locking

def test_session_end_cannot_overlap_the_periodic_pass(provider_of):
    """Old behaviour: two think() calls ran concurrently (issue #121, finding 1)."""
    p, c = provider_of()
    p._config.maintenance_cadence_turns = 1
    p._config.maintenance_min_interval_seconds = 0
    p._config.auto_think_on_session_end = True
    c.think_gate.clear()
    p._turn_number, p._last_maintenance_turn, p._last_maintenance_at = 5, -100, 0.0
    p.on_turn_start(5, "hello")
    assert c.think_entered.wait(10)                # it runs in its own thread
    assert c.think_calls == 1
    p.on_session_end([])
    assert c.think_max == 1                        # the second pass was skipped, not queued
    c.think_gate.set()
    _wait(p, "_maintenance_thread")


def test_explicit_think_does_not_overlap_maintenance(provider_of):
    p, c = provider_of()
    p._config.maintenance_cadence_turns = 1
    p._config.maintenance_min_interval_seconds = 0
    c.think_gate.clear()
    p._turn_number, p._last_maintenance_turn, p._last_maintenance_at = 5, -100, 0.0
    p.on_turn_start(5, "hello")
    assert c.think_entered.wait(10)                # the periodic pass holds the lock now
    out = p._do_think({})
    assert "another maintenance pass" in out
    assert c.think_max == 1
    c.think_gate.set()
    _wait(p, "_maintenance_thread")


def test_failed_pass_releases_the_cadence_slot(provider_of):
    """Old behaviour: a transient failure consumed the slot for a whole cadence."""
    p, c = provider_of()
    p._config.maintenance_cadence_turns = 40
    p._config.maintenance_min_interval_seconds = 0
    c.think_fail = True
    c.think_gate.set()
    p._turn_number, p._last_maintenance_turn, p._last_maintenance_at = 5, -100, 0.0
    p.on_turn_start(5, "hello")
    _wait(p, "_maintenance_thread")
    assert p._maintenance_failures >= 1
    assert p._last_maintenance_turn == -100        # slot given back
    p._turn_number = 6
    c.think_fail = False
    p.on_turn_start(6, "retry is allowed")
    _wait(p, "_maintenance_thread")
    assert p._last_maintenance_ok_at > 0


def test_shutdown_refuses_a_new_pass_and_drops_unstarted_writes(provider_of):
    p, c = provider_of()
    p.shutdown()
    assert p._maintenance_shutdown is True
    assert p._run_maintenance(reason="after-shutdown") is False
    # a sync queued before shutdown must not write afterwards
    p.sync_turn("late user text", "late answer")
    _wait(p, "_sync_thread")
    assert c.remembered == []
