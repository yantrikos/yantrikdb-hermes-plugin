"""Hardening of the lifecycle fix itself (#122 review round 2).

Each test attacks the correction rather than the original bug: a permanent engine
error that must not be retried, the lock's coverage of the whole cycle, per-stage
write guards, a bounded teardown, the worker cap, and whether memory and skills are
really taken from the same request under the host's hook order.

#163: `queue_prefetch()` no longer recalls (the memory block is recalled by `prefetch()`
for its own query), so the tests that held a queued worker open by blocking `recall`
now block `skill_search`, the call the queued worker still makes. Those tests and the
one that read the look-ahead memory block say so where they changed.
"""
from __future__ import annotations

import json
import sys as _sys
import threading
import time
from unittest.mock import MagicMock, patch

import pytest


def _err(provider, name: str) -> type:
    """The error class from the module that defines this provider (no hard-coded package name)."""
    return getattr(_sys.modules[type(provider).__module__], name)


class Client(MagicMock):
    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.think_calls = 0
        self.think_gate = threading.Event()
        self.think_gate.set()
        self.think_error: type | None = None
        self.writes: list[str] = []
        self.recall_gate = threading.Event()
        self.recall_gate.set()
        self.recall_entered = threading.Event()
        self.skill_gate = threading.Event()
        self.skill_gate.set()
        self.skill_entered = threading.Event()

    def recall(self, query, *, namespace=None, top_k=None, domain=None):
        self.recall_entered.set()
        self.recall_gate.wait(10)
        return {"results": [{"rid": f"rid-{query}", "text": f"memory about {query}",
                             "score": 0.9, "namespace": namespace or "ns",
                             "created_at": time.time(), "metadata": {"source": "hermes"}}]}

    def skill_search(self, query, top_k=None):
        self.skill_entered.set()
        self.skill_gate.wait(10)
        return {"skills": [{"skill_id": f"skill-{query}", "skill_type": "procedure",
                            "score": 0.9, "body": "b"}]}

    def think(self, **kwargs):
        self.think_calls += 1
        self.think_gate.wait(10)
        if self.think_error is not None:
            raise self.think_error("boom")
        return {"consolidation_count": 1, "conflicts_found": 0, "duration_ms": 1}

    def remember(self, text, **kwargs):
        self.writes.append("remember")
        return {"rid": "x"}

    def record_turn(self, **kwargs):
        self.writes.append("record_turn")
        return {}


@pytest.fixture
def make(provider_module):
    def build(client=None):
        c = client or Client()
        p = provider_module.YantrikDBMemoryProvider()
        with patch.object(provider_module, "make_backend", return_value=c):
            p.initialize("S1", agent_workspace="ws", agent_identity="coder", platform="cli")
        return p, c
    return build


def _pass_is_due(p):
    p._config.maintenance_cadence_turns = 1
    p._config.maintenance_min_interval_seconds = 0
    p._turn_number, p._last_maintenance_turn, p._last_maintenance_at = 5, -100, 0.0


def test_permanent_error_is_not_retried(make):
    p, c = make()
    c.think_error = _err(p, "YantrikDBClientError")   # permanent: retrying cannot help
    assert p._run_maintenance(reason="probe") is False
    assert c.think_calls == 1


def test_transient_error_is_not_retried(make):
    """`think()` is a POST with unknown commit state: an immediate replay could duplicate
    consolidation. The next cadence attempt is the retry."""
    p, c = make()
    c.think_error = _err(p, "YantrikDBTransientError")
    assert p._run_maintenance(reason="probe") is False
    assert c.think_calls == 1
    assert p._maintenance_failures == 1


def test_lock_covers_the_trigger_drain_and_gap_tasks(make, monkeypatch):
    p, c = make()
    p._config.auto_acknowledge_triggers = True
    p._config.auto_gap_tasks = True
    seen = {}

    def drain():
        seen["ack"] = p._maintenance_lock.locked()

    def gaps():
        seen["gaps"] = p._maintenance_lock.locked()

    monkeypatch.setattr(p, "_auto_acknowledge_pending_triggers", drain)
    monkeypatch.setattr(p, "_auto_gap_tasks", gaps)
    assert p._run_maintenance(reason="probe") is True
    assert seen == {"ack": True, "gaps": True}


def test_teardown_wait_is_bounded(make, provider_module, monkeypatch):
    monkeypatch.setattr(provider_module, "_MAINTENANCE_SHUTDOWN_WAIT", 0.3)
    p, c = make()
    c.think_gate.clear()                     # a pass that never finishes
    _pass_is_due(p)
    p.on_turn_start(5, "hello")
    c.think_calls or time.sleep(0.1)
    t0 = time.time()
    p.shutdown()
    took = time.time() - t0
    assert took < 3.0, f"teardown waited {took:.1f}s despite a stuck pass"
    c.think_gate.set()


def test_explicit_think_refuses_when_a_teardown_starts_while_waiting(make, provider_module):
    p, c = make()
    c.think_gate.clear()
    _pass_is_due(p)
    p.on_turn_start(5, "hello")              # periodic pass owns the lock
    calls_before = c.think_calls

    def stop_soon():
        time.sleep(0.2)
        p._maintenance_shutdown = True

    threading.Thread(target=stop_soon, daemon=True).start()
    out = p._do_think({})
    assert "maintenance is stopping" in out.lower()
    assert c.think_calls == calls_before          # the tool did not start a pass
    c.think_gate.set()


def test_sync_stage_guard_drops_later_stages_after_teardown(make):
    """Barrier test: the worker EXISTS before teardown, not after it."""
    p, c = make()
    p._config.sync_user_messages = True
    p._config.extraction_enabled = True
    p._config.extraction_tier = "cheap"
    p._config.conversation_buffer_enabled = True
    gate = threading.Event()
    orig = c.remember

    def blocking_remember(text, **kw):
        gate.wait(10)
        return orig(text, **kw)

    c.remember = blocking_remember
    p._extract_and_record = lambda *a, **k: c.writes.append("extract")
    p._record_conversation_turns = lambda *a, **k: c.writes.append("record_turn")
    p.sync_turn("a user message", "an answer")
    time.sleep(0.2)                            # worker is inside remember()
    p.shutdown()                               # generation moves while it runs
    gate.set()
    p._sync_thread.join(10)
    assert "remember" in c.writes             # the in-flight write completed
    assert "record_turn" not in c.writes      # no later stage started


def test_prefetch_workers_are_bounded_without_queueing(make):
    # #163: the queued worker is held open in skill_search (before: in recall).
    p, c = make()
    p._config.auto_skill_attach = True
    p._config.skills_enabled = True
    c.skill_gate.clear()
    for q in ("q1", "q2"):
        p.queue_prefetch(q, session_id="S1")
        assert c.skill_entered.wait(5)
        c.skill_entered.clear()
    live = {w for w in p._prefetch_workers if w.is_alive()}
    assert len(live) == 2
    p.queue_prefetch("q3", session_id="S1")   # at capacity: skipped, not queued
    assert len({w for w in p._prefetch_workers if w.is_alive()}) == 2
    c.skill_gate.set()


def test_memory_and_skills_come_from_the_same_request(make):
    p, c = make()
    p._config.auto_skill_attach = True
    p._config.skills_enabled = True
    p.queue_prefetch("qSame", session_id="S1")
    p._prefetch_thread.join(10)
    entry = p._prefetch_pending
    assert entry is not None
    request = entry["request"]
    # Host order: system_prompt_block() (skills) runs before prefetch() (memory block).
    skills_block = p._format_auto_skill_block()
    assert "skill-qSame" in skills_block
    assert entry["request"] == request        # same record, same request id
    # #163: the memory block is for the serving turn's own query (before: the queued
    # "memory about qSame" was asserted here).
    served = p.prefetch("qSame+1", session_id="S1")
    assert "memory about qSame+1" in served
    assert "memory about qSame " not in served


def test_guard_is_checked_before_each_write_inside_a_stage(make):
    """`_extract_and_record` writes once PER CANDIDATE; a stage-level check is not enough."""
    p, c = make()
    p._config.sync_user_messages = False
    p._config.extraction_enabled = True
    p._config.extraction_tier = "cheap"
    calls = {"n": 0}

    def one_candidate(text, *, speaker, namespace, snapshot_sid, guard=None, **kw):
        # emulate the real loop: three candidates, each a write, guard before each
        for i in range(3):
            if guard is not None and not guard():
                return
            calls["n"] += 1
            if i == 0:
                p._shutting_down = True      # the teardown lands after the first write

    p._extract_and_record = one_candidate
    p.sync_turn("text", "answer")
    p._sync_thread.join(10)
    assert calls["n"] == 1, f"{calls['n']} writes after the teardown began"


def test_worker_cap_holds_under_concurrent_queue_calls(make):
    """Capacity check, registration and creation must be one critical section.

    #163: workers are held open in skill_search; blocking recall (as before) no longer
    holds a queued worker, and the test would pass without exercising the cap."""
    p, c = make()
    p._config.auto_skill_attach = True
    p._config.skills_enabled = True
    c.skill_gate.clear()
    barrier = threading.Barrier(4)

    def caller(i):
        barrier.wait()
        p.queue_prefetch(f"q{i}", session_id="S1")

    threads = [threading.Thread(target=caller, args=(i,)) for i in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(10)
    live = [t for t in threading.enumerate() if t.name == "yantrikdb-prefetch"]
    assert len(live) <= 2, f"{len(live)} real worker threads started despite the cap"
    assert len(live) >= 1                     # the gate really held workers open
    c.skill_gate.set()


def test_no_drain_or_gap_tasks_once_a_teardown_has_begun(make, monkeypatch):
    p, c = make()
    p._config.auto_acknowledge_triggers = True
    p._config.auto_gap_tasks = True
    ran = {"ack": 0, "gaps": 0}
    monkeypatch.setattr(p, "_auto_acknowledge_pending_triggers", lambda: ran.__setitem__("ack", ran["ack"] + 1))
    monkeypatch.setattr(p, "_auto_gap_tasks", lambda: ran.__setitem__("gaps", ran["gaps"] + 1))
    c.think_gate.clear()

    def stop_during_pass():
        import time as _t
        _t.sleep(0.2)
        p._maintenance_shutdown = True

    threading.Thread(target=stop_during_pass, daemon=True).start()
    import time as _t
    threading.Timer(0.6, c.think_gate.set).start()
    p._run_maintenance(reason="probe")
    _t.sleep(0.3)
    assert ran == {"ack": 0, "gaps": 0}, ran


def test_skill_block_is_refused_in_a_later_turn(make):
    """The turn number is the identity: a request may serve both surfaces, but only in
    the turn that touched it first (review defect 3: skill surfaced one turn late)."""
    p, c = make()
    p._config.auto_skill_attach = True
    p._config.skills_enabled = True
    p._turn_number = 5
    p.queue_prefetch("qSkill", session_id="S1")
    p._prefetch_thread.join(10)
    assert "skill-qSkill" in p._format_auto_skill_block()
    # the same request also publishes a memory block; a LATER turn must not see the skills
    p._turn_number = 6
    assert p._format_auto_skill_block() == ""


def test_hygiene_consolidation_respects_the_maintenance_lock(make):
    """`yantrikdb_hygiene(consolidate=True)` used to call think() outside the lock."""
    p, c = make()
    p._maintenance_lock.acquire()
    try:
        out = p._do_hygiene({"action": "apply", "consolidate": True})
        assert "another maintenance pass" in out
        assert c.think_calls == 0
    finally:
        p._maintenance_lock.release()


def test_hygiene_consolidation_settles_state_on_unexpected_error(make):
    """Review finding 1: a non-YantrikDBError must not leave the state at running."""
    p, c = make()

    def boom(**_kwargs):
        raise TypeError("signature changed")

    c.think = boom
    out = p._do_hygiene({"action": "apply", "consolidate": True})
    data = json.loads(out)
    assert p._maintenance_state == "failed"
    assert "TypeError" in data["consolidate_error"]
    assert data["consolidated"] == 0


def test_publish_rejects_a_stale_session_key(make):
    p, c = make()
    p._session_id = "S2"
    p._prefetch_active_session = "S2"
    assert p._publish_prefetch(1, "S1", p._session_generation, "block", []) is False


def test_skill_block_follows_the_queued_session_not_the_initialize_field(make):
    """Review finding C4: queue_prefetch(session_id=B) while initialize() said A."""
    p, c = make()
    p._config.auto_skill_attach = True
    p._config.skills_enabled = True
    p._turn_number = 3
    p._session_id = "initialize-sess"
    p.queue_prefetch("qSkill", session_id="conversation-42")
    p._prefetch_thread.join(10)
    block = p._format_auto_skill_block()
    assert "skill-qSkill" in block, "skill block was drained under the wrong session key"


def test_reinitialize_after_shutdown_resumes_writes_and_maintenance(make, provider_module):
    p, c = make()
    p.shutdown()
    with patch.object(provider_module, "make_backend", return_value=c):
        p.initialize("S2", agent_workspace="ws", agent_identity="coder", platform="cli")
    p._config.sync_user_messages = True
    p._config.extraction_enabled = False
    p._config.conversation_buffer_enabled = False
    p.sync_turn("post-reinitialize message", "", session_id="S2")
    p._sync_thread.join(5)
    assert c.writes == ["remember"]
    assert p._run_maintenance(reason="reinitialized") is True
    assert c.think_calls == 1


def test_session_switch_does_not_wait_for_prefetch(make):
    """#163: the queued worker is held in skill_search (before: recall). S2 now gets a
    block recalled for its own query (before: ""); nothing from S1's request reaches it."""
    p, c = make()
    p._config.auto_skill_attach = True
    p._config.skills_enabled = True
    c.skill_gate.clear()
    p.queue_prefetch("slow", session_id="S1")
    assert c.skill_entered.wait(2)
    try:
        start = time.monotonic()
        p.on_session_switch("S2")
        assert time.monotonic() - start < 0.5
    finally:
        c.skill_gate.set()
        p._prefetch_thread.join(5)
    assert "memory about fresh" in p.prefetch("fresh", session_id="S2")
    assert p._prefetch_pending is None
    assert p._format_auto_skill_block() == ""
