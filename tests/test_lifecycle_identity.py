"""Lifecycle guarantees at the Hermes ↔ YantrikDB seam.

Two properties are pinned here, both measured as broken on v0.30.0 (issues #120, #121):

* a prefetched block belongs to a **request**, not to a session slot — a worker that
  finishes late is not served, an older worker cannot overwrite a newer turn's block,
  and a late write cannot resurrect a block that a session switch cleared;
* maintenance runs under **one** lock across all entry points, a failed pass releases
  the cadence slot, and a write that has not started is dropped after shutdown.

Each test states the old behaviour where it differs, so the change is visible in CI.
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
        self.think_gate.wait(10)
        with self._lock:
            self.think_active -= 1
        if self.think_fail:
            import sys as _sys
            err = _sys.modules["yantrikdb_plugin_under_test"].YantrikDBError
            raise err("transient")
        return {"consolidation_count": 1, "conflicts_found": 0, "duration_ms": 1}


@pytest.fixture
def provider_of(provider_module, monkeypatch):
    monkeypatch.setattr(provider_module, "_MAINTENANCE_RETRY_DELAYS", (0.0, 0.0, 0.0))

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

def test_look_ahead_is_served_at_the_next_turn(provider_of):
    """Intended: a block computed at the end of turn N is served at the start of N+1."""
    p, _ = provider_of()
    p.queue_prefetch("qN", session_id="S1")
    _wait(p)
    assert "memory about qN" in p.prefetch("qN+1", session_id="S1")


def test_late_worker_is_not_served_two_turns_later(provider_of):
    """Old behaviour: turn N+2 was served the block for turn N (issue #120, case 1)."""
    p, c = provider_of()
    c.gate("qLate", open_now=False)
    p.queue_prefetch("qLate", session_id="S1")
    c.entered["qLate"].wait(5)
    assert p.prefetch("qN+1", session_id="S1") == ""      # worker not finished: nothing to serve
    c.gates["qLate"].set()
    _wait(p)
    assert p.prefetch("qN+2", session_id="S1") == ""      # superseded, must not be served


def test_older_worker_cannot_overwrite_the_newer_turn(provider_of):
    """Old behaviour: the later-finishing older worker replaced the newer block."""
    p, c = provider_of()
    c.gate("qOld", open_now=False)
    p.queue_prefetch("qOld", session_id="S1")
    c.entered["qOld"].wait(5)
    p.queue_prefetch("qNew", session_id="S1")
    _wait(p)
    c.gates["qOld"].set()
    time.sleep(0.3)
    served = p.prefetch("qNext", session_id="S1")
    assert "memory about qNew" in served
    assert "qOld" not in served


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
    """The block and the skill block must come from the same request, or neither is served."""
    p, c = provider_of()
    # The skill block is part of the same request, so this test needs the skill
    # path enabled regardless of the ambient config.
    p._config.auto_skill_attach = True
    p._config.skills_enabled = True
    p.queue_prefetch("qBoth", session_id="S1")
    _wait(p)
    entry = p._prefetch_pending
    assert entry is not None and entry["request"] == p._prefetch_generation
    assert "memory about qBoth" in entry["block"]
    assert entry["skills"] and entry["skills"][0]["skill_id"] == "skill-qBoth"
    # serving the memory block must not leave the skills behind for a later turn
    p.prefetch("qBoth+1", session_id="S1")
    assert p._prefetch_pending is not None          # skills still belong to THIS turn
    p._format_auto_skill_block()
    assert p._prefetch_pending is None


def test_no_default_key_hands_a_block_to_another_session(provider_of):
    """Old behaviour: a provider without a session id served its block to the next session."""
    p, _ = provider_of()
    p._session_id = ""
    p.queue_prefetch("qAnonymous", session_id="")
    _wait(p)
    p._session_id = "S2"
    assert p.prefetch("qOther", session_id="S2") == ""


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
