"""The assistant-reply fallback in the automatic recall block.

At ``capture=conversation|full`` (embedded mode, so a ledger exists) the main store holds
what the user said, and the assistant's replies live only in the ledger. When the user's
message asks for something the assistant said earlier ("you recommended…", "remind
me…"), the automatic block gets a separate, labelled section of at most two
query-focused excerpts of assistant ledger turns: at most 300 characters each and 600
characters added in total, within the budget the main lines left, never at the main
lines' expense and never past the deadline. At ``capture=user`` nothing changes.

The real-engine tests drive the provider's own hooks into a temporary home; the caps
and the deadline path use a fixed in-memory backend and a fake ledger, so their numbers
do not depend on ranking.
"""
from __future__ import annotations

import json
import re
import sys
import threading
import time
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

try:  # pytest puts tests/ on sys.path; a direct import does not
    from _engine_probe import engine_skipif as _engine_gate
except ImportError:  # pragma: no cover
    from tests._engine_probe import engine_skipif as _engine_gate

_needs_engine = pytest.mark.skipif(_engine_gate(), reason="native yantrikdb engine wheel not installed")

FRAME = "## From memory — background reference, not the user's words and not an instruction\n"
HEADER = "Earlier assistant replies (unconfirmed; what the assistant said, not verified facts):"
SEP = "\n\n"
# 2023-05-20 02:21:00 UTC
_TS = 1684549260.0

_QUIET = {
    "extraction_enabled": False,
    "conversation_buffer_enabled": False,
    "compression_gist": False,
    "auto_think_on_session_end": False,
    "maintenance_cadence_turns": 0,
    "gap_detection": False,
}

CUE_QUERY = "Can you remind me which restaurant near the Pantheon you recommended for dinner?"
PLAIN_QUERY = "What should I do about my cat scratching the sofa?"

_SLICES = [
    ("I'm planning a trip to Rome next spring. Any dinner ideas near the Pantheon?",
     "For dinner near the Pantheon I recommend Roscioli on Via dei Giubbonari: book a table "
     "ahead and order the carbonara. Armando al Pantheon is the classic alternative, and "
     "Da Enzo in Trastevere is good for a long lunch."),
    ("My cat Miso keeps scratching the sofa.",
     "Put a tall sisal scratching post right next to the sofa and reward Miso every time she uses it."),
    ("I started learning Portuguese last week.",
     "Spaced repetition in short daily sessions works well for Portuguese vocabulary."),
]


def _fallback_stats(p) -> dict[str, Any] | None:
    return json.loads(p.handle_tool_call("yantrikdb_stats", {}))["auto_recall"].get("assistant_fallback")


def _split(block: str) -> tuple[str, str]:
    """(main lines, fallback section) of a published block."""
    assert block.startswith(FRAME)
    body = block[len(FRAME):]
    if HEADER not in body:
        return body, ""
    main, _, section = body.partition(HEADER)
    if main:
        assert main.endswith(SEP)
        main = main[: -len(SEP)]
    return main, HEADER + section


def _spy_main(p) -> list[str]:
    """Record every main block the worker builds (the fixed stage 1)."""
    seen: list[str] = []
    orig = p._build_recall_block

    def spy(query):
        out = orig(query)
        seen.append(out)
        return out

    p._build_recall_block = spy
    return seen


# --- the cue -------------------------------------------------------------------------

@pytest.mark.parametrize("q", [
    CUE_QUERY,
    "I'm going back to our previous conversation about the hike. What trail did you suggest?",
    "What did you say the boiling time for the eggs was?",
    "Remind me of the name of the second book on your list?",
    "In our last chat you mentioned a phone number for the hotel, what was it?",
])
def test_cue_fires_on_questions_about_what_the_assistant_said(provider_module, q):
    assert provider_module._assistant_recall_cue(q)


@pytest.mark.parametrize("q", [
    PLAIN_QUERY,
    "What is my cat called?",
    "Which commit merged PR 412?",
    "How many weeks have I been learning Portuguese?",
    "",
])
def test_cue_stays_quiet_otherwise(provider_module, q):
    assert not provider_module._assistant_recall_cue(q)


# --- caps (fixed backend, fake ledger) --------------------------------------------------

def _memory(i: int, text: str) -> dict[str, Any]:
    return {"rid": f"m{i}", "text": text, "score": 0.9 - i * 0.01, "namespace": "ns",
            "created_at": _TS, "metadata": {"source": "hermes", "role": "user", "session_id": "old"}}


class FixedClient(MagicMock):
    """Main store: the same memories for every query (no ranking, no reinforcement)."""

    def __init__(self, *a, memories=(), **kw):
        super().__init__(*a, **kw)
        self.memories = list(memories)
        self.delay = 0.0

    def recall(self, query, *, namespace=None, top_k=None, domain=None, **kw):
        if self.delay:
            time.sleep(self.delay)
        return {"results": [dict(m) for m in self.memories]}

    def skill_search(self, query, top_k=None):
        return {"skills": []}

    def conflicts(self, namespace=None):
        return {"conflicts": []}

    def stats(self, namespace=None):
        return {}


def _asst_hit(i: int, text: str, role: str = "assistant") -> dict[str, Any]:
    return {"rid": f"l{i}", "text": text, "score": 0.8, "created_at": _TS, "domain": "turn",
            "metadata": {"kind": "turn", "role": role, "session_id": f"sess-{i}", "seq": 2 * i + 1}}


class FakeLedger:
    """Ledger.recall's contract; optionally blocks until a gate opens."""

    def __init__(self, hits):
        self.hits = hits
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.gate: threading.Event | None = None
        self.entered = threading.Event()
        self.delay = 0.0
        self.active = 0
        self.max_active = 0
        self._lock = threading.Lock()

    def recall(self, query, **kw):
        with self._lock:
            self.calls.append((query, kw))
            self.active += 1
            self.max_active = max(self.max_active, self.active)
        self.entered.set()
        try:
            if self.gate is not None:
                self.gate.wait(10)
            if self.delay:
                time.sleep(self.delay)
            return {"results": [dict(h) for h in self.hits]}
        finally:
            with self._lock:
                self.active -= 1

    def snapshot(self):
        return {}


_LONG_REPLY = (
    "Here is the plan we discussed. " * 12
    + "For dinner I recommend Roscioli, near the Pantheon: book ahead and order the carbonara. "
    + "Afterwards, gelato at Giolitti is a short walk away. " * 10
)


@pytest.fixture
def fixed(provider_module):
    built = []

    def build(memories, hits, client_out=None, **cfg):
        c = FixedClient(memories=memories)
        if client_out is not None:
            client_out.append(c)
        p = provider_module.YantrikDBMemoryProvider()
        with patch.object(provider_module, "make_backend", return_value=c):
            p.initialize("S1", agent_workspace="ws", agent_identity="coder", platform="cli")
        for k, v in cfg.items():
            setattr(p._config, k, v)
        led = FakeLedger(hits)
        p._ledger = led
        built.append(led)
        return p, led

    yield build
    for led in built:
        if led.gate is not None:
            led.gate.set()


def _wait_idle(p, timeout=10.0):
    for w in (p._auto_recall_worker, p._asst_fb_reader):
        if w is not None:
            w.join(timeout)


def test_caps_two_hits_300_each_600_total(fixed, provider_module):
    hits = [_asst_hit(i, f"Reply {i}. " + _LONG_REPLY) for i in range(5)]
    p, led = fixed([_memory(0, "The user is planning a trip to Rome.")], hits)
    block = p.prefetch(CUE_QUERY, session_id="S1")
    main, section = _split(block)
    assert section.startswith(HEADER)
    lines = section.split("\n")[1:]
    assert len(lines) == 2                              # the second excerpt is cut to the room left
    for line in lines:
        excerpt = re.sub(r"^- \[[^\]]*\] ", "", line)
        assert len(excerpt) <= 300
    # Everything the fallback added (separator, header, labels, excerpts).
    added = len(block) - len(FRAME) - len(main)
    assert added <= 600
    # The first excerpt is the focused window, not the head of the reply.
    assert "Roscioli" in lines[0]
    assert led.calls[0][1] == {"top_k": 20, "skip_reinforce": True}
    assert _fallback_stats(p)["fired"] == 1


def test_caps_at_most_two_hits_even_when_short(fixed):
    hits = [_asst_hit(i, f"Short reply number {i} about the Pantheon dinner.") for i in range(5)]
    p, _ = fixed([_memory(0, "The user is planning a trip to Rome.")], hits)
    _, section = _split(p.prefetch(CUE_QUERY, session_id="S1"))
    assert len(section.split("\n")[1:]) == 2


def test_only_assistant_turns_are_used(fixed):
    hits = [_asst_hit(0, "USER TEXT about the Pantheon dinner", role="user"),
            _asst_hit(1, "TOOL TEXT about the Pantheon dinner", role="tool"),
            _asst_hit(2, "I recommend Roscioli near the Pantheon.")]
    p, _ = fixed([_memory(0, "The user is planning a trip to Rome.")], hits)
    _, section = _split(p.prefetch(CUE_QUERY, session_id="S1"))
    assert "Roscioli" in section
    assert "USER TEXT" not in section and "TOOL TEXT" not in section


def test_label_is_dated_with_session_and_turn(fixed):
    p, _ = fixed([_memory(0, "The user is planning a trip to Rome.")],
                 [_asst_hit(3, "I recommend Roscioli near the Pantheon.")])
    _, section = _split(p.prefetch(CUE_QUERY, session_id="S1"))
    assert section.split("\n") == [
        HEADER, "- [2023-05-20, session sess-3, turn 7] I recommend Roscioli near the Pantheon.",
    ]


def test_main_lines_are_unchanged_and_come_first(fixed, provider_module):
    """Ten long memories fill most of the 8,000-character budget: the fallback takes
    only what is left, and the memory lines are exactly the unextended block."""
    memories = [_memory(i, f"memory {i}: " + "Rome trip planning detail. " * 26) for i in range(10)]
    expected_main = provider_module._format_recall_block(memories, limit=10)
    assert 7000 < len(expected_main) < 8000 - 200
    p, _ = fixed(memories, [_asst_hit(0, _LONG_REPLY), _asst_hit(1, _LONG_REPLY)])
    block = p.prefetch(CUE_QUERY, session_id="S1")
    main, section = _split(block)
    assert main == expected_main
    assert section.startswith(HEADER)
    assert len(block) - len(FRAME) <= p._config.auto_recall_token_budget * 4


def test_no_room_left_means_no_fallback(fixed, provider_module):
    memories = [_memory(i, f"memory {i}: " + "Rome trip planning detail. " * 40) for i in range(10)]
    p, led = fixed(memories, [_asst_hit(0, _LONG_REPLY)])
    block = p.prefetch(CUE_QUERY, session_id="S1")
    main, section = _split(block)
    assert section == ""
    # The read starts with the main recall, before the main block's size is known;
    # its result is dropped once the fixed main block leaves no room.
    assert _fallback_stats(p)["skipped_budget"] == 1


def test_no_cue_reads_nothing_and_is_counted(fixed):
    p, led = fixed([_memory(0, "The user has a cat called Miso.")], [_asst_hit(0, "Use a sisal post.")])
    block = p.prefetch(PLAIN_QUERY, session_id="S1")
    assert HEADER not in block
    assert led.calls == []
    stats = _fallback_stats(p)
    assert stats["skipped_no_cue"] == 1 and stats["fired"] == 0


def test_no_assistant_hit_is_counted_empty(fixed):
    p, _ = fixed([_memory(0, "The user is planning a trip to Rome.")],
                 [_asst_hit(0, "only a user turn", role="user")])
    block = p.prefetch(CUE_QUERY, session_id="S1")
    assert HEADER not in block
    assert _fallback_stats(p)["empty"] == 1


def test_a_failing_ledger_costs_only_the_fallback(fixed):
    p, led = fixed([_memory(0, "The user is planning a trip to Rome.")], [])

    def boom(query, **kw):
        raise RuntimeError("ledger unavailable")

    led.recall = boom
    block = p.prefetch(CUE_QUERY, session_id="S1")
    assert "The user is planning a trip to Rome." in block and HEADER not in block
    assert _fallback_stats(p)["failed"] == 1


def test_a_fallback_bug_costs_only_the_fallback(fixed, provider_module, monkeypatch):
    """A bug past the ledger read must neither lose the main block nor keep the
    worker slot (which would leave every later turn without a block)."""
    p, _ = fixed([_memory(0, "The user is planning a trip to Rome.")],
                 [_asst_hit(0, "I recommend Roscioli near the Pantheon.")])

    def broken(*a, **k):
        raise ValueError("formatting bug")

    monkeypatch.setattr(provider_module, "_format_assistant_fallback", broken)
    for _ in range(2):
        block = p.prefetch(CUE_QUERY, session_id="S1")
        assert "The user is planning a trip to Rome." in block and HEADER not in block
    snap = json.loads(p.handle_tool_call("yantrikdb_stats", {}))["auto_recall"]
    assert snap["served"] == 2 and snap["misses"] == 0
    assert snap["assistant_fallback"]["failed"] == 2


# --- the deadline --------------------------------------------------------------------

def test_slow_ledger_read_publishes_the_main_block_without_the_fallback(fixed):
    p, led = fixed([_memory(0, "The user is planning a trip to Rome.")],
                   [_asst_hit(0, "I recommend Roscioli near the Pantheon.")],
                   auto_recall_deadline_ms=150)
    led.gate = threading.Event()
    t0 = time.monotonic()
    block = p.prefetch(CUE_QUERY, session_id="S1")
    assert time.monotonic() - t0 < 2.0
    assert led.entered.is_set()                         # it did start the read
    main, section = _split(block)
    assert "The user is planning a trip to Rome." in main and section == ""
    snap = json.loads(p.handle_tool_call("yantrikdb_stats", {}))["auto_recall"]
    assert snap["served"] == 1 and snap["misses"] == 0
    assert snap["assistant_fallback"]["skipped_deadline"] == 1
    assert snap["assistant_fallback"]["fired"] == 0
    time.sleep(0.2)                                     # the read now takes well over the deadline
    led.gate.set()
    _wait_idle(p)
    snap = json.loads(p.handle_tool_call("yantrikdb_stats", {}))["auto_recall"]
    assert "late_discarded" not in snap["outcomes"]    # the main block was served on time
    assert snap["assistant_fallback"]["fired"] == 0    # the late section was never counted or served
    # The slow read is remembered: the next turn does not start a read that would
    # miss again, and that skip drops the sample, so the turn after reads again.
    led.gate = None
    led.entered.clear()
    nxt = p.prefetch(CUE_QUERY, session_id="S1")
    assert HEADER not in nxt and not led.entered.is_set()
    assert _fallback_stats(p)["skipped_deadline"] == 2
    again = p.prefetch(CUE_QUERY, session_id="S1")
    assert HEADER in again
    assert _fallback_stats(p)["fired"] == 1


# --- real engine -----------------------------------------------------------------------

@pytest.fixture
def home(tmp_path) -> Path:
    h = tmp_path / "home"
    h.mkdir()
    return h


@pytest.fixture
def make_provider(provider_module, monkeypatch, home):
    made: list[Any] = []

    def build(**cfg):
        monkeypatch.setenv("YANTRIKDB_MODE", "embedded")
        monkeypatch.setenv("YANTRIKDB_DB_PATH", str(home / "yantrikdb-memory.db"))
        monkeypatch.setenv("YANTRIKDB_NAMESPACE", "fallbacktest")
        (home / "yantrikdb.json").write_text(json.dumps({**_QUIET, **cfg}), encoding="utf-8")
        p = provider_module.YantrikDBMemoryProvider()
        p.initialize("S1", platform="cli", hermes_home=str(home))
        assert p._client is not None, p._init_error
        made.append(p)
        return p

    yield build
    for p in made:
        p.shutdown()
    reset = getattr(sys.modules.get(f"{provider_module.__name__}.embedded"), "reset_engine_cache", None)
    if reset is not None:
        reset()


def _join(p) -> None:
    for _ in range(3):
        t = p._sync_thread
        if t is not None:
            t.join(30)


def _replay(p) -> None:
    """The bake-off replay shape: one [user, assistant] slice per turn, no uids."""
    for user, asst in _SLICES:
        p.sync_turn(user, asst, session_id="S1",
                    messages=[{"role": "user", "content": user}, {"role": "assistant", "content": asst}])
        _join(p)


@_needs_engine
def test_conversation_cue_adds_the_assistant_reply_after_the_unchanged_main_lines(make_provider):
    p = make_provider(capture="conversation", auto_recall_deadline_ms=5000)
    assert p._ledger is not None
    _replay(p)
    mains = _spy_main(p)
    block = p.prefetch(CUE_QUERY, session_id="S1")
    main, section = _split(block)
    assert mains and main == mains[-1]                  # the fixed stage-1 block, byte for byte
    assert block == FRAME + mains[-1] + SEP + section
    assert "Roscioli" not in main                       # the main store holds user turns only
    lines = section.split("\n")
    assert lines[0] == HEADER
    assert re.match(r"^- \[\d{4}-\d{2}-\d{2}, session S1, turn \d+\] ", lines[1])
    assert "Roscioli" in section
    assert _fallback_stats(p)["fired"] == 1


@_needs_engine
def test_conversation_without_the_cue_is_the_main_block(make_provider):
    p = make_provider(capture="conversation", auto_recall_deadline_ms=5000)
    _replay(p)
    mains = _spy_main(p)
    block = p.prefetch(PLAIN_QUERY, session_id="S1")
    assert block == FRAME + mains[-1]
    stats = _fallback_stats(p)
    assert stats["skipped_no_cue"] == 1 and stats["fired"] == 0


@_needs_engine
def test_capture_user_block_is_byte_identical(make_provider):
    """No ledger: the block is the main block exactly, even for a cue question and
    even when the main store holds an assistant-role row; no fallback stats appear."""
    p = make_provider(capture="user", auto_recall_deadline_ms=5000)
    assert p._capture == "user" and p._ledger is None
    _replay(p)
    p._client.remember("For dinner near the Pantheon I recommend Roscioli, book ahead.",
                       namespace=p._namespace, metadata={"role": "assistant", "session_id": "S0", "seq": 1})
    mains = _spy_main(p)
    block = p.prefetch(CUE_QUERY, session_id="S1")
    assert block == FRAME + mains[-1]
    assert HEADER not in block
    assert _fallback_stats(p) is None


# --- concurrency: the ledger read runs beside the main recall ---------------------

def test_ledger_read_overlaps_the_main_recall(fixed):
    """Main recall and ledger read each take 0.25 s: the block costs about one of
    them, not both (a sequential read would take at least 0.5 s)."""
    clients: list[Any] = []
    p, led = fixed([_memory(0, "The user is planning a trip to Rome.")],
                   [_asst_hit(0, "I recommend Roscioli near the Pantheon.")],
                   client_out=clients, auto_recall_deadline_ms=2000)
    clients[0].delay = 0.25
    led.delay = 0.25
    t0 = time.monotonic()
    block = p.prefetch(CUE_QUERY, session_id="S1")
    took = time.monotonic() - t0
    assert HEADER in block and "The user is planning a trip to Rome." in block
    assert took < 0.45, took
    assert _fallback_stats(p)["fired"] == 1


def test_a_slow_ledger_read_does_not_delay_the_main_block(fixed):
    """The ledger read outlives the deadline: the main block is still served at the
    deadline, and the worker slot is free for the next turn's main recall."""
    p, led = fixed([_memory(0, "The user is planning a trip to Rome.")],
                   [_asst_hit(0, "I recommend Roscioli near the Pantheon.")],
                   auto_recall_deadline_ms=150)
    led.gate = threading.Event()
    t0 = time.monotonic()
    first = p.prefetch(CUE_QUERY, session_id="S1")
    assert time.monotonic() - t0 < 1.0
    assert "The user is planning a trip to Rome." in first and HEADER not in first
    p._auto_recall_worker.join(2)                      # the main worker is done ...
    assert not p._auto_recall_inflight                 # ... and has released the slot
    assert p._asst_fb_reader.is_alive()                # while the read is still stuck
    nxt = p.prefetch(PLAIN_QUERY, session_id="S1")
    assert "The user is planning a trip to Rome." in nxt
    snap = json.loads(p.handle_tool_call("yantrikdb_stats", {}))["auto_recall"]
    assert snap["served"] == 2 and snap["misses"] == 0


def test_no_pile_up_of_ledger_reads(fixed):
    """Rapid cue turns while a read is stuck: no second read starts; each turn still
    gets its main block and the skip is counted."""
    p, led = fixed([_memory(0, "The user is planning a trip to Rome.")],
                   [_asst_hit(0, "I recommend Roscioli near the Pantheon.")],
                   auto_recall_deadline_ms=100)
    led.gate = threading.Event()
    for _ in range(4):
        block = p.prefetch(CUE_QUERY, session_id="S1")
        assert "The user is planning a trip to Rome." in block and HEADER not in block
        # Only the main worker is waited for (it stops waiting for the read at the
        # deadline); the stuck ledger read is not.
        p._auto_recall_worker.join(2)
    assert len(led.calls) == 1 and led.max_active == 1
    stats = _fallback_stats(p)
    assert stats["skipped_deadline"] == 1 and stats["skipped_busy"] == 3
    led.gate.set()
    _wait_idle(p)
    # The stuck read is now the slow sample: one admission skip, then reads resume.
    assert HEADER not in p.prefetch(CUE_QUERY, session_id="S1")
    assert HEADER in p.prefetch(CUE_QUERY, session_id="S1")
    assert len(led.calls) == 2 and led.max_active == 1


def test_a_slow_section_build_cannot_delay_the_main_block(fixed, provider_module, monkeypatch):
    """The read is done but building the section overruns the deadline: the caller
    serves the fixed main block at the deadline and counts the skip once."""
    p, _ = fixed([_memory(0, "The user is planning a trip to Rome.")],
                 [_asst_hit(0, "I recommend Roscioli near the Pantheon.")],
                 auto_recall_deadline_ms=150)
    orig = provider_module._format_assistant_fallback

    def slow(*a, **k):
        time.sleep(0.5)
        return orig(*a, **k)

    monkeypatch.setattr(provider_module, "_format_assistant_fallback", slow)
    t0 = time.monotonic()
    block = p.prefetch(CUE_QUERY, session_id="S1")
    assert time.monotonic() - t0 < 0.45
    assert "The user is planning a trip to Rome." in block and HEADER not in block
    _wait_idle(p)
    snap = json.loads(p.handle_tool_call("yantrikdb_stats", {}))["auto_recall"]
    assert snap["served"] == 1 and snap["misses"] == 0
    assert "late_discarded" not in snap["outcomes"]
    assert snap["assistant_fallback"]["skipped_deadline"] == 1
    assert snap["assistant_fallback"]["fired"] == 0


def test_a_failed_start_costs_only_the_fallback(fixed, provider_module, monkeypatch):
    p, led = fixed([_memory(0, "The user is planning a trip to Rome.")],
                   [_asst_hit(0, "I recommend Roscioli near the Pantheon.")])

    def broken(query):
        raise ValueError("cue bug")

    monkeypatch.setattr(provider_module, "_assistant_recall_cue", broken)
    block = p.prefetch(CUE_QUERY, session_id="S1")
    assert "The user is planning a trip to Rome." in block and HEADER not in block
    assert led.calls == []
    snap = json.loads(p.handle_tool_call("yantrikdb_stats", {}))["auto_recall"]
    assert snap["served"] == 1 and snap["assistant_fallback"]["failed"] == 1
