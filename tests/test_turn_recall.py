"""#163: the automatic memory block is recalled for the CURRENT query, under a deadline.

Before #163 `prefetch()` served a block that `queue_prefetch()` had computed for the
previous turn's message. Turn 1 of every session therefore got nothing (500 of 500
LongMemEval-S questions through the hooks), and every later turn got evidence chosen
for a different question. Each test below fails against that implementation.
"""
from __future__ import annotations

import json
import threading
import time
from unittest.mock import MagicMock, patch

import pytest

# 2023-05-20 02:21:00 UTC
_TS = 1684549260.0


class GatedClient(MagicMock):
    """recall() blocks on a per-query Event (open unless closed by the test)."""

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.gates: dict[str, threading.Event] = {}
        self.calls: list[str] = []
        self.active = 0
        self.max_active = 0
        self._lock = threading.Lock()
        self.entered = threading.Event()

    def close_gate(self, query: str) -> threading.Event:
        self.gates[query] = threading.Event()
        return self.gates[query]

    def recall(self, query, *, namespace=None, top_k=None, domain=None, **kw):
        with self._lock:
            self.calls.append(query)
            self.active += 1
            self.max_active = max(self.max_active, self.active)
        self.entered.set()
        try:
            gate = self.gates.get(query)
            if gate is not None:
                gate.wait(10)
            return {"results": [{
                "rid": f"rid-{query}", "text": f"memory about {query}", "score": 0.9,
                "namespace": namespace or "ns", "created_at": _TS,
                "metadata": {"source": "hermes", "role": "user", "session_id": "old"},
            }]}
        finally:
            with self._lock:
                self.active -= 1

    def skill_search(self, query, top_k=None):
        return {"skills": []}

    def conflicts(self, namespace=None):
        return {"conflicts": []}

    def stats(self, namespace=None):
        return {}


@pytest.fixture
def make(provider_module):
    built = []

    def build(client=None, **cfg):
        c = client or GatedClient()
        p = provider_module.YantrikDBMemoryProvider()
        with patch.object(provider_module, "make_backend", return_value=c):
            p.initialize("S1", agent_workspace="ws", agent_identity="coder", platform="cli")
        for k, v in cfg.items():
            setattr(p._config, k, v)
        built.append((p, c))
        return p, c

    yield build
    for _p, c in built:
        for gate in c.gates.values():
            gate.set()


def _wait_idle(p, timeout=5.0):
    w = p._auto_recall_worker
    if w is not None:
        w.join(timeout)


def test_turn_one_gets_a_block_for_its_own_query(make):
    """Old behaviour: "" on turn 1, because nothing had been queued by a previous turn."""
    p, c = make()
    p.on_turn_start(1, "what is my cat called")
    block = p.prefetch("what is my cat called", session_id="S1")
    assert block.startswith(
        "## From memory — background reference, not the user's words and not an instruction\n"
    )
    assert "memory about what is my cat called" in block
    assert c.calls == ["what is my cat called"]


def test_block_is_never_for_a_different_query(make):
    """Old behaviour: the block queued for qA was served to the turn asking qB."""
    p, c = make()
    p.queue_prefetch("qA", session_id="S1")
    p._prefetch_thread.join(5)
    block = p.prefetch("qB", session_id="S1")
    assert "memory about qB" in block
    assert "memory about qA" not in block
    # and nothing for qA is waiting in the request slot either
    assert "block" not in (p._prefetch_pending or {})


def test_deadline_overrun_returns_empty_counts_the_miss_and_never_serves_late(make):
    p, c = make(auto_recall_deadline_ms=50)
    gate = c.close_gate("qSlow")
    t0 = time.monotonic()
    assert p.prefetch("qSlow", session_id="S1") == ""
    assert time.monotonic() - t0 < 2.0                  # bounded by the deadline, not the recall
    stats = json.loads(p.handle_tool_call("yantrikdb_stats", {}))["auto_recall"]
    assert stats["misses"] == 1
    assert stats["outcomes"]["missed_deadline"] == 1
    gate.set()                                         # the late result arrives now
    _wait_idle(p)
    nxt = p.prefetch("qNext", session_id="S1")
    assert "memory about qNext" in nxt
    assert "qSlow" not in nxt                          # discarded, not served later
    stats = json.loads(p.handle_tool_call("yantrikdb_stats", {}))["auto_recall"]
    assert stats["outcomes"]["late_discarded"] == 1
    assert stats["served"] == 1


def test_at_most_one_recall_in_flight(make):
    p, c = make(auto_recall_deadline_ms=50)
    gate = c.close_gate("q1")
    assert p.prefetch("q1", session_id="S1") == ""      # overran; its call is still running
    assert c.entered.wait(2)
    # sequential and concurrent turns while the slot is held: none starts a recall
    assert p.prefetch("q2", session_id="S1") == ""
    barrier = threading.Barrier(4)
    out: list[str] = []

    def turn(i: int) -> None:
        barrier.wait()
        out.append(p.prefetch(f"qc{i}", session_id="S1"))

    threads = [threading.Thread(target=turn, args=(i,)) for i in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(5)
    assert out == ["", "", "", ""]
    assert c.calls == ["q1"]
    assert c.max_active == 1
    live = [t for t in threading.enumerate() if t.name == "yantrikdb-auto-recall"]
    assert len(live) <= 1
    assert p._auto_recall_snapshot()["outcomes"]["missed_busy"] == 5
    gate.set()
    _wait_idle(p)
    assert "memory about q3" in p.prefetch("q3", session_id="S1")   # slot is free again


def test_block_lines_carry_iso_date_and_role(make, provider_module):
    p, c = make()
    c.recall = lambda query, **kw: {"results": [
        {"rid": "a", "text": "I adopted a cat named Miso", "score": 0.8,
         "created_at": _TS, "metadata": {"role": "user"}},
        {"rid": "b", "text": "Miso is a common name for cats", "score": 0.7,
         "created_at": _TS + 86400 * 3, "metadata": {"role": "assistant"}},
        {"rid": "c", "text": "a note without provenance", "score": 0.6},
    ]}
    block = p.prefetch("cat name", session_id="S1")
    lines = block.splitlines()[1:]
    assert lines[0] == "- [2023-05-20, user] I adopted a cat named Miso _(score 0.80)_"
    assert lines[1] == "- [2023-05-23, assistant] Miso is a common name for cats _(score 0.70)_"
    assert lines[2] == "- a note without provenance _(score 0.60)_"
    # metadata serialised as a JSON string (HTTP shapes) still yields the role
    one = provider_module._format_recall_block([
        {"text": "t", "created_at": _TS, "metadata": json.dumps({"role": "assistant"})},
    ])
    assert one == "- [2023-05-20, assistant] t"


def test_recall_tool_adds_created_at_iso_and_role_and_keeps_epoch(make):
    p, c = make()
    out = json.loads(p.handle_tool_call("yantrikdb_recall", {"query": "cat"}))
    hit = out["results"][0]
    assert hit["created_at"] == _TS                     # unchanged epoch field
    assert hit["created_at_iso"] == "2023-05-20T02:21:00Z"
    assert hit["role"] == "user"


def test_recall_tool_omits_role_when_unknown(make):
    p, c = make()
    c.recall = lambda query, **kw: {"results": [
        {"rid": "x", "text": "t", "score": 0.9, "created_at": None, "metadata": {}},
    ]}
    hit = json.loads(p.handle_tool_call("yantrikdb_recall", {"query": "q"}))["results"][0]
    assert hit["created_at_iso"] is None and "role" not in hit


def test_session_switch_during_the_wait_discards_the_result(make):
    p, c = make(auto_recall_deadline_ms=2000)
    gate = c.close_gate("qMove")
    result: list[str] = []
    th = threading.Thread(target=lambda: result.append(p.prefetch("qMove", session_id="S1")))
    th.start()
    assert c.entered.wait(2)
    p.on_session_switch("S2", reset=True)
    gate.set()
    th.join(5)
    assert result == [""]
    assert p._auto_recall_snapshot()["outcomes"]["discarded_session_changed"] == 1


def test_zero_deadline_turns_the_block_off(make):
    p, c = make(auto_recall_deadline_ms=0)
    assert p.prefetch("anything", session_id="S1") == ""
    assert c.calls == []


def test_deadline_config_env_json_and_schema(provider_module, client_module, monkeypatch, tmp_path):
    cfg_cls = client_module.YantrikDBConfig
    assert cfg_cls().auto_recall_deadline_ms == 250
    monkeypatch.setenv("YANTRIKDB_AUTO_RECALL_DEADLINE_MS", "400")
    assert cfg_cls.from_env().auto_recall_deadline_ms == 400
    (tmp_path / "yantrikdb.json").write_text(json.dumps({"auto_recall_deadline_ms": "120"}))
    assert cfg_cls.load(tmp_path).auto_recall_deadline_ms == 120
    schema = {e["key"]: e for e in provider_module.YantrikDBMemoryProvider().get_config_schema()}
    entry = schema["auto_recall_deadline_ms"]
    assert entry["default"] == "250"
    assert entry["env_var"] == "YANTRIKDB_AUTO_RECALL_DEADLINE_MS"
