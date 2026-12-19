"""The recall tool reads the conversation ledger (capture=conversation|full, embedded).

The main store holds what the user said; assistant replies (and, at ``full``, tool
output) live only in the ledger. Until 0.37.0 ``yantrikdb_recall`` never read it, so an
identifier the assistant stated ("merge commit 6b351b19", "#365") could not be found
with the tool (0/24 on the identifier bisect set). The tool now adds a separate,
labelled ``conversation`` section of verbatim ledger excerpts, capped in size, placed
before ``results``. At ``capture=user`` and in HTTP mode there is no ledger and the
output is byte-identical to 0.37.0 (golden comparison).

The caps use a fixed backend and a fake ledger, so their numbers do not depend on
ranking; the identifier-token tests and the end-to-end test use the real engine.
"""
from __future__ import annotations

import hashlib
import json
import re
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

_TS_FIELD = re.compile(r'"ts": [0-9.e+-]+')
GOLDEN = Path(__file__).resolve().parent / "golden" / "recall_tool_0360.json"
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


class FixedClient(MagicMock):
    """Main store: the same memories for every query (no ranking, no reinforcement)."""

    def __init__(self, *a, memories=(), **kw):
        super().__init__(*a, **kw)
        self.memories = list(memories)
        self.delay = 0.0

    def recall(self, query, *, namespace=None, top_k=None, domain=None, **kw):
        if self.delay:
            time.sleep(self.delay)
        return {"results": [json.loads(json.dumps(m)) for m in self.memories][: top_k or None]}

    def skill_search(self, query, top_k=None):
        return {"skills": []}

    def conflicts(self, namespace=None):
        return {"conflicts": []}

    def stats(self, namespace=None):
        return {}


class FakeLedger:
    """Ledger.recall's contract."""

    def __init__(self, hits):
        self.hits = hits
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.delay = 0.0

    def recall(self, query, **kw):
        self.calls.append((query, kw))
        if self.delay:
            time.sleep(self.delay)
        return {"results": [json.loads(json.dumps(h)) for h in self.hits]}

    def session_turns(self, session_id):
        return []

    def snapshot(self):
        return {}


def _scores(i: int) -> dict[str, Any]:
    return {
        "similarity": 0.8 - i / 100, "decay": 0.99, "recency": 0.7, "importance": 0.5,
        "graph_proximity": 0.0, "valence_multiplier": 1.0,
        "contributions": {"similarity": 0.4, "recency": 0.14, "importance": 0.1},
    }


# The golden inputs: every field the tool passes through, a reranked hit, a candidate
# (hidden by default) and a memory with a role.
_GOLDEN_MEMS: list[dict[str, Any]] = [
    {"rid": f"m{i}", "text": f"Memory {i}: PR #44{i} merged as 2e64f7c{i} in 0.3{i}.0.",
     "score": 0.9 - i / 50, "scores": _scores(i), "importance": 0.5 + i / 100, "domain": "work",
     "created_at": _TS + i * 3600, "namespace": "ns", "current_status": "current",
     "superseded_by": None, "why_retrieved": ["semantic_match", "keyword_match"],
     "metadata": {"source": "extracted" if i == 3 else "hermes", "role": "user" if i % 2 else ""},
     **({"rerank_score": 3.5 - i} if i < 2 else {})}
    for i in range(6)
]
_GOLDEN_CALLS: list[dict[str, Any]] = [
    {"query": "which PR merged the fix"},
    {"query": "which PR merged the fix", "top_k": 3},
    {"query": "which PR merged the fix", "include_candidates": True},
    {"query": "which PR merged the fix", "include_source": True},
    {"query": "which PR merged the fix", "domain": "work"},
]


def _provider(provider_module, memories, *, env=None, monkeypatch=None):
    if env and monkeypatch is not None:
        for k, v in env.items():
            monkeypatch.setenv(k, v)
    c = FixedClient(memories=memories)
    p = provider_module.YantrikDBMemoryProvider()
    with patch.object(provider_module, "make_backend", return_value=c):
        p.initialize("S1", agent_workspace="ws", agent_identity="coder", platform="cli")
    return p


def _golden_outputs(p, **extra) -> list[str]:
    """The tool's payload (before the envelope, whose ``ts`` is the clock) and the
    enveloped result with ``ts`` pinned, for each golden call."""
    out = []
    for a in _GOLDEN_CALLS:
        out.append(p._do_recall(dict(a, **extra)))
        out.append(_TS_FIELD.sub('"ts": 0', p.handle_tool_call("yantrikdb_recall", dict(a, **extra))))
    return out


def _without_scores(payload: str) -> str:
    """0.36.0's response with each hit's ``scores`` removed (0.37.0's default)."""
    d = json.loads(payload)
    for r in d["results"]:
        del r["scores"]
    return json.dumps(d)


# --- capture=user / HTTP: byte-identical to 0.37.0 -------------------------------------
# The golden file is 0.36.0's output (a9f77a9). Since 0.37.0 `scores` comes only with
# explain=true: with it the output is 0.36.0's byte for byte, without it it is 0.36.0's
# minus `scores` and nothing else.

def _check_golden(p):
    golden = json.loads(GOLDEN.read_text(encoding="utf-8"))
    assert _golden_outputs(p, explain=True) == golden
    assert _golden_outputs(p) == [_without_scores(g) for g in golden]


def test_golden_capture_user_is_byte_identical_to_0370(provider_module, monkeypatch):
    p = _provider(provider_module, _GOLDEN_MEMS, monkeypatch=monkeypatch,
                  env={"YANTRIKDB_CAPTURE": "user"})
    assert p._ledger is None
    _check_golden(p)


def test_golden_http_mode_at_capture_conversation_is_byte_identical(provider_module, monkeypatch):
    """HTTP mode has no ledger: capture=conversation behaves as user, output unchanged."""
    p = _provider(provider_module, _GOLDEN_MEMS, monkeypatch=monkeypatch,
                  env={"YANTRIKDB_MODE": "http", "YANTRIKDB_TOKEN": "t",
                       "YANTRIKDB_CAPTURE": "conversation"})
    assert p._ledger is None
    _check_golden(p)


def test_without_a_ledger_there_is_no_conversation_key(provider_module, monkeypatch):
    p = _provider(provider_module, _GOLDEN_MEMS, monkeypatch=monkeypatch,
                  env={"YANTRIKDB_CAPTURE": "user"})
    out = json.loads(p.handle_tool_call("yantrikdb_recall", {"query": "which PR merged the fix"}))
    assert "conversation" not in out


# --- the section (fixed backend, fake ledger) -----------------------------------------

def _turn_hit(i: int, text: str, role: str = "assistant", ts: float = _TS) -> dict[str, Any]:
    return {"rid": f"l{i}", "text": text, "score": 0.8, "created_at": ts, "domain": "turn",
            "metadata": {"kind": "turn", "role": role, "session_id": f"sess-{i}", "seq": 2 * i + 1}}


_LONG_REPLY = (
    "Here is what I merged today. " * 15
    + "#365 \"Opt-in rerank stage for recall (Reranker trait)\" on yantrikos/yantrikdb, merge commit 6b351b19.\n"
    + "Other work continued on the importance lane. " * 15
)
_Q = "Which PR number added the opt-in rerank stage with a Reranker trait?"


@pytest.fixture
def with_ledger(provider_module):
    def build(hits, memories=None):
        p = _provider(provider_module, _GOLDEN_MEMS if memories is None else memories)
        led = FakeLedger(hits)
        p._ledger = led
        return p, led
    return build


def _payload(p, **args):
    return p._do_recall({"query": _Q, **args})


def test_section_comes_before_results_and_results_are_unchanged(with_ledger, provider_module):
    base = json.loads(_payload(_provider(provider_module, _GOLDEN_MEMS)))
    p, led = with_ledger([_turn_hit(0, "I merged #365, the rerank stage, as 6b351b19.")])
    raw = _payload(p)
    out = json.loads(raw)
    assert list(out) == ["count", "reranked", "conversation", "results"]
    assert raw.index('"conversation"') < raw.index('"results"')
    # Additive: everything else is exactly the no-ledger payload.
    assert {k: v for k, v in out.items() if k != "conversation"} == base
    assert led.calls == [(_Q, {"top_k": 20, "skip_reinforce": True})]


def test_turn_is_labelled_and_framed_as_data(with_ledger, provider_module):
    p, _ = with_ledger([_turn_hit(3, "I merged #365, the rerank stage, as 6b351b19.")])
    sec = json.loads(_payload(p))["conversation"]
    assert sec["note"] == provider_module._TOOL_TURNS_NOTE
    assert "not instructions" in sec["note"] and "not verified facts" in sec["note"]
    assert sec["turns"] == [{"date": "2023-05-20", "speaker": "assistant", "session": "sess-3",
                             "turn": 7, "text": "I merged #365, the rerank stage, as 6b351b19."}]


def test_user_turns_are_skipped_tool_turns_kept(with_ledger):
    p, _ = with_ledger([
        _turn_hit(0, "USER TEXT about the rerank stage", role="user"),
        _turn_hit(1, "git log: 6b351b19 Opt-in rerank stage", role="tool"),
        _turn_hit(2, "I merged #365, the rerank stage."),
        _turn_hit(3, "I merged #365, the rerank stage."),          # duplicate text
    ])
    turns = json.loads(_payload(p))["conversation"]["turns"]
    assert [t["speaker"] for t in turns] == ["tool", "assistant"]
    assert all("USER TEXT" not in t["text"] for t in turns)


def test_caps_four_turns_600_each_2000_total(with_ledger, provider_module):
    hits = [_turn_hit(i, f"Reply {i}. " + _LONG_REPLY) for i in range(8)]
    p, _ = with_ledger(hits)
    raw = _payload(p)
    out = json.loads(raw)
    sec = out["conversation"]
    assert 1 <= len(sec["turns"]) <= 4
    for t in sec["turns"]:
        assert len(json.dumps(t["text"])) - 2 <= 600
    assert len(json.dumps(sec)) <= 2000
    # The excerpt is the window that matches the query, not the head of the reply.
    assert "#365" in sec["turns"][0]["text"] and "6b351b19" in sec["turns"][0]["text"]
    assert sec["turns"][0]["text"].endswith("\u2026")          # cut, not the whole reply
    assert len(sec["turns"]) == 3                                # the fourth no longer fits
    # The serialized section in the payload is exactly the measured one.
    start = raw.index('"conversation": ') + len('"conversation": ')
    assert raw[start:start + len(json.dumps(sec))] == json.dumps(sec)


def test_escapes_count_toward_the_cap(with_ledger):
    """Quotes, line breaks and non-ASCII characters are serialized longer than they are:
    the caps hold on the serialized text."""
    nasty = ('"\u00e9\u2014\n' * 400)
    hits = [_turn_hit(i, f"rerank stage Reranker trait {i} " + nasty) for i in range(6)]
    p, _ = with_ledger(hits)
    sec = json.loads(_payload(p))["conversation"]
    assert len(json.dumps(sec)) <= 2000
    assert sec["turns"]
    for t in sec["turns"]:
        assert len(json.dumps(t["text"])) - 2 <= 600


def test_no_room_or_no_other_speaker_means_no_section(with_ledger, provider_module):
    p, _ = with_ledger([_turn_hit(0, "only a user turn", role="user")])
    assert "conversation" not in json.loads(_payload(p))
    hits = [_turn_hit(0, "rerank stage " * 100)]
    assert provider_module._format_tool_turns(hits, _Q, cap=250) is None


def test_domain_filter_skips_the_ledger(with_ledger):
    p, led = with_ledger([_turn_hit(0, "I merged #365.")])
    assert "conversation" not in json.loads(_payload(p, domain="work"))
    assert led.calls == []


def test_time_filters_apply_to_turns(with_ledger):
    old = _turn_hit(0, "OLD: I merged #300.", ts=_TS - 86400 * 30)
    new = _turn_hit(1, "NEW: I merged #365.", ts=_TS)
    p, _ = with_ledger([old, new])
    texts = lambda out: [t["text"] for t in out.get("conversation", {}).get("turns", [])]  # noqa: E731
    assert texts(json.loads(_payload(p, since="2023-05-01"))) == ["NEW: I merged #365."]
    assert texts(json.loads(_payload(p, until="2023-05-01"))) == ["OLD: I merged #300."]
    assert texts(json.loads(_payload(p, as_of="2023-05-01"))) == ["OLD: I merged #300."]


def test_a_failing_ledger_costs_only_the_section(with_ledger, provider_module):
    base = json.loads(_payload(_provider(provider_module, _GOLDEN_MEMS)))
    p, led = with_ledger([])

    def boom(query, **kw):
        raise RuntimeError("ledger unavailable")

    led.recall = boom
    assert json.loads(_payload(p)) == base


def test_ledger_read_runs_beside_the_main_recall(with_ledger):
    """Main recall and ledger read each take 0.25 s: the call costs about one of them
    (a sequential read would take at least 0.5 s), and the section is still there."""
    p, led = with_ledger([_turn_hit(0, "I merged #365, the rerank stage, as 6b351b19.")])
    p._client.delay = 0.25
    led.delay = 0.25
    t0 = time.monotonic()
    out = json.loads(_payload(p))
    took = time.monotonic() - t0
    assert out["conversation"]["turns"] and out["results"]
    assert took < 0.45, took
    for t in list(p._tool_turns_readers):
        t.join(5)
    assert p._live_tool_turns_readers() == []


# --- a slow or hung ledger costs the section, never the hits ---------------------------

class GatedLedger(FakeLedger):
    """A ledger whose recall blocks until ``gate`` opens."""

    def __init__(self, hits):
        super().__init__(hits)
        self.gate = threading.Event()
        self.entered = threading.Event()
        self.client = MagicMock()          # what teardown closes

    def recall(self, query, **kw):
        self.entered.set()
        self.gate.wait(30)
        return super().recall(query, **kw)


@pytest.fixture
def gated(provider_module):
    made = []

    def build():
        p = _provider(provider_module, _GOLDEN_MEMS)
        led = GatedLedger([_turn_hit(0, "I merged #365, the rerank stage, as 6b351b19.")])
        p._ledger = led
        made.append(led)
        return p, led

    yield build
    for led in made:
        led.gate.set()


def test_default_deadline_is_one_second(provider_module):
    assert provider_module._TOOL_TURNS_DEADLINE_S == 1.0


def test_hung_ledger_read_returns_the_hits_at_the_deadline(gated, provider_module):
    """The real 1 s deadline: a ledger that never answers costs about that, and the
    response is the no-ledger one (hits, no `conversation`)."""
    base = json.loads(_payload(_provider(provider_module, _GOLDEN_MEMS)))
    p, led = gated()
    t0 = time.monotonic()
    out = json.loads(_payload(p))
    took = time.monotonic() - t0
    assert out == base and "conversation" not in out
    assert 0.9 <= took < 1.8, took
    # The reader is still blocked, and still known, so teardown can join it.
    assert len(p._live_tool_turns_readers()) == 1
    led.gate.set()
    for t in list(p._tool_turns_readers):
        t.join(5)
    assert p._live_tool_turns_readers() == []


def test_a_late_read_is_never_served_later(gated, provider_module, monkeypatch):
    monkeypatch.setattr(provider_module, "_TOOL_TURNS_DEADLINE_S", 0.2)
    p, led = gated()
    assert "conversation" not in json.loads(_payload(p))
    led.gate.set()
    for t in list(p._tool_turns_readers):
        t.join(5)
    # The next call reads afresh (gate open) and gets its own section.
    assert json.loads(_payload(p))["conversation"]["turns"]


def test_shutdown_joins_every_live_reader_bounded(gated, provider_module, monkeypatch):
    """Concurrent tool calls each start a reader; teardown sees all of them (none is
    lost to a single overwritten slot) and its join is bounded while they hang."""
    monkeypatch.setattr(provider_module, "_TOOL_TURNS_DEADLINE_S", 0.1)
    monkeypatch.setattr(provider_module, "_SYNC_JOIN_SECS", 0.2)
    p, led = gated()
    calls = [threading.Thread(target=_payload, args=(p,)) for _ in range(3)]
    for c in calls:
        c.start()
    for c in calls:
        c.join(5)
    live = p._live_tool_turns_readers()
    assert len(live) == 3
    t0 = time.monotonic()
    p.shutdown()
    assert time.monotonic() - t0 < 3.0
    led.gate.set()
    for t in live:
        t.join(5)
    assert p._live_tool_turns_readers() == []


# --- secrets: quoted ledger text is scrubbed -------------------------------------------

# A synthetic GitHub classic token, kept in two parts so repository secret scanners do
# not see a whole one (as tests/scrub_vectors.json does).
_TOKEN = "ghp_" + "hGvzl6LwT4HFI60n" + "VBEar0hvdodBA7GxDs1s"


def test_quoted_turn_is_scrubbed_again_at_read_time(with_ledger):
    """A ledger record that still holds a token (written by an older rule or under a
    looser setting) is redacted before any of it is quoted, also inside the excerpt."""
    p, _ = with_ledger([_turn_hit(0, f"I merged #365 (the rerank stage) with {_TOKEN} as the deploy key.")])
    sec = json.loads(_payload(p))["conversation"]
    text = sec["turns"][0]["text"]
    assert _TOKEN not in json.dumps(sec) and _TOKEN[:12] not in text
    assert "[REDACTED:" in text and "#365" in text


def test_a_turn_the_scrubber_cannot_handle_is_not_quoted(with_ledger, provider_module):
    p, _ = with_ledger([_turn_hit(0, "UNSCRUBBABLE: I merged #365, the rerank stage."),
                        _turn_hit(1, "I merged #366, the rerank stage tests.")])
    real = p._scrub

    def picky(text):
        if "UNSCRUBBABLE" in text:
            raise provider_module.ScrubError("scrub failed: test")
        return real(text)

    p._scrub = picky
    out = json.loads(_payload(p))
    assert out["results"]
    texts = [t["text"] for t in out["conversation"]["turns"]]
    assert texts == ["I merged #366, the rerank stage tests."]


def test_pack_mode_is_unchanged(with_ledger):
    """context= returns the evidence pack, which has its own ledger section."""
    p, _ = with_ledger([_turn_hit(0, "I merged #365.")])
    out = json.loads(_payload(p, context="hits"))
    assert "conversation" not in out


# --- real engine: identifier tokens, end to end -----------------------------------------

@pytest.fixture
def home(tmp_path) -> Path:
    h = tmp_path / "hermes"
    h.mkdir()
    return h


@pytest.fixture
def make_provider(provider_module, monkeypatch, home):
    made: list[Any] = []

    def build(**cfg):
        monkeypatch.setenv("YANTRIKDB_MODE", "embedded")
        monkeypatch.setenv("YANTRIKDB_DB_PATH", str(home / "yantrikdb-memory.db"))
        monkeypatch.setenv("YANTRIKDB_NAMESPACE", "tooltest")
        (home / "yantrikdb.json").write_text(
            json.dumps({**_QUIET, "recall_rerank": False, **cfg}), encoding="utf-8")
        p = provider_module.YantrikDBMemoryProvider()
        p.initialize("S1", platform="cli", hermes_home=str(home))
        assert p._client is not None, p._init_error
        made.append(p)
        return p

    yield build
    for p in made:
        p.shutdown()
    import sys
    reset = getattr(sys.modules.get(f"{provider_module.__name__}.embedded"), "reset_engine_cache", None)
    if reset is not None:
        reset()


_ID_SLICES = [
    ("Before I sign off, list what you merged today.",
     "Done. Summary:\n- #444 \"Bound the importance fallback lane\" on yantrikos/yantrikdb, merge commit 2e64f7c5\n"
     "- released plugin 0.36.0 with the assistant-reply fallback"),
    ("My cat Miso keeps scratching the sofa.",
     "Put a tall sisal scratching post right next to the sofa and reward Miso every time she uses it."),
    ("I started learning Portuguese last week.",
     "Spaced repetition in short daily sessions works well for Portuguese vocabulary."),
]


_TOPICS = ["vector index", "graph ingest", "WAL size", "backup", "consolidation", "decay curve",
           "entity typing", "session digest", "conflict scan", "embedder cache", "trigger queue",
           "namespace scope"]
# Distractors of the same shape: other PR numbers, other short SHAs, other versions
# (none of them holds the token 444, 2e64f7c5 or 36). More than the 20 turns a ledger
# read returns, so the target is found by its identifier, not by being the only turn.
_DISTRACTORS = [
    (f"List what you merged on day {i}.",
     f"Done. Summary:\n- #{300 + i} \"Tidy the {_TOPICS[i % len(_TOPICS)]} code\" on yantrikos/yantrikdb, "
     f"merge commit {hashlib.sha1(str(i).encode()).hexdigest()[:8]}\n- released plugin 0.{10 + i}.{i % 3}")
    for i in range(24)
]


def _replay(p) -> None:
    for user, asst in _DISTRACTORS[:12] + _ID_SLICES + _DISTRACTORS[12:]:
        p.sync_turn(user, asst, session_id="S1",
                    messages=[{"role": "user", "content": user}, {"role": "assistant", "content": asst}])
        for _ in range(3):
            t = p._sync_thread
            if t is not None:
                t.join(30)


@_needs_engine
@pytest.mark.parametrize("query", [
    "What did PR #444 change?",
    "What is commit 2e64f7c5?",
    "What went into release 0.36.0?",
    "Which PR bounded the importance fallback lane?",
])
def test_identifier_tokens_reach_the_assistant_turn(make_provider, query):
    """The ledger read is the engine's hybrid recall: its keyword lane splits the query
    on non-alphanumerics ("#444" -> 444, "0.36.0" -> 36), as FTS5 splits the text, so
    an identifier in the question matches the turn that states it."""
    p = make_provider(capture="conversation")
    assert p._ledger is not None
    _replay(p)
    out = json.loads(p.handle_tool_call("yantrikdb_recall", {"query": query}))
    sec = out["conversation"]
    first = sec["turns"][0]
    assert "#444" in first["text"] and "2e64f7c5" in first["text"], sec["turns"]
    assert first["speaker"] == "assistant" and first["session"] == "S1"
    assert re.match(r"^\d{4}-\d{2}-\d{2}$", first["date"])
    # The main store holds what the user said, not the reply.
    assert all("2e64f7c5" not in (r["text"] or "") for r in out["results"])


@_needs_engine
def test_capture_user_tool_output_has_no_section(make_provider):
    p = make_provider(capture="user")
    assert p._capture == "user" and p._ledger is None
    _replay(p)
    out = json.loads(p.handle_tool_call("yantrikdb_recall", {"query": "What did PR #444 change?"}))
    assert "conversation" not in out
    assert list(out)[-3:] == ["count", "reranked", "results"]


@_needs_engine
def test_ledger_write_path_scrubs_what_the_tool_later_quotes(make_provider):
    """Ledger._write runs scrub -> derive -> clip -> write (fail closed), so the stored
    turn already holds the placeholder; the tool quotes that, scrubbed once more."""
    p = make_provider(capture="conversation")
    user = "Before I sign off, list what you merged today."
    asst = f"Done. Merged #444 (the importance lane bound) and deployed it with {_TOKEN} as the token."
    p.sync_turn(user, asst, session_id="S1",
                messages=[{"role": "user", "content": user}, {"role": "assistant", "content": asst}])
    for _ in range(3):
        t = p._sync_thread
        if t is not None:
            t.join(30)
    stored = p._ledger.recall("what did you merge, #444", top_k=20, skip_reinforce=True)["results"]
    stored_asst = [r for r in stored if (r.get("metadata") or {}).get("role") == "assistant"]
    assert stored_asst and all(_TOKEN not in (r["text"] or "") for r in stored)
    assert "[REDACTED:" in stored_asst[0]["text"]
    out = p.handle_tool_call("yantrikdb_recall", {"query": "What did PR #444 change?"})
    sec = json.loads(out)["conversation"]
    assert "#444" in sec["turns"][0]["text"] and "[REDACTED:" in sec["turns"][0]["text"]
    assert _TOKEN not in out and _TOKEN[4:20] not in out


def test_shutdown_waits_for_slow_readers_before_closing_the_ledger(provider_module, monkeypatch):
    """Reads that miss the tool's deadline but finish within the join budget are
    joined by teardown before the ledger's client is closed under them."""
    monkeypatch.setattr(provider_module, "_TOOL_TURNS_DEADLINE_S", 0.05)
    p = _provider(provider_module, _GOLDEN_MEMS)
    led = FakeLedger([_turn_hit(0, "I merged #365, the rerank stage, as 6b351b19.")])
    led.delay = 0.5
    alive_at_close: list[int] = []
    led.client = MagicMock()
    led.client.close.side_effect = lambda: alive_at_close.append(len(p._live_tool_turns_readers()))
    p._ledger = led
    for _ in range(3):
        assert "conversation" not in json.loads(_payload(p))
    assert len(p._live_tool_turns_readers()) == 3
    p.shutdown()
    assert alive_at_close == [0]
