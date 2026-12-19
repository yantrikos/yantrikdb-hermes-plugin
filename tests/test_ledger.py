"""#161: the conversation ledger.

Real-engine tests drive the provider's own hooks (``sync_turn``, ``on_pre_compress``,
``on_session_end``, ``on_delegation``) into a temporary home, then read the ledger back
through its manifest. The HTTP fallback and the settings parsers run without an engine.
"""
from __future__ import annotations

import importlib
import json
import logging
import secrets
import string
import sys
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

try:  # pytest puts tests/ on sys.path; a direct import does not
    from _engine_probe import engine_skipif as _engine_gate
except ImportError:  # pragma: no cover
    from tests._engine_probe import engine_skipif as _engine_gate

_needs_engine = pytest.mark.skipif(_engine_gate(), reason="native yantrikdb engine wheel not installed")

_AN = string.ascii_letters + string.digits

# Only the paths under test write: no extraction, buffer, gist or maintenance.
_QUIET = {
    "extraction_enabled": False,
    "conversation_buffer_enabled": False,
    "compression_gist": False,
    "auto_think_on_session_end": False,
    "maintenance_cadence_turns": 0,
    "gap_detection": False,
}


def _tok(prefix: str = "ghp_", n: int = 36) -> str:
    body = [secrets.choice(string.ascii_lowercase), secrets.choice(string.ascii_uppercase),
            secrets.choice(string.digits)] + [secrets.choice(_AN) for _ in range(n - 3)]
    secrets.SystemRandom().shuffle(body)
    return prefix + "".join(body)


def _sub(provider_module, name: str):
    return importlib.import_module(f"{provider_module.__name__}.{name}")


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
        monkeypatch.setenv("YANTRIKDB_NAMESPACE", "ledgertest")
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


def _outcomes(p) -> dict[str, int]:
    with p._outcome_lock:
        return dict(p._write_outcomes)


def _turn(p, messages, session_id="S1"):
    """Host turn: the last user and assistant text plus the whole slice."""
    user = next((m["content"] for m in reversed(messages) if m["role"] == "user"), "")
    asst = next((m.get("content") or "" for m in reversed(messages) if m["role"] == "assistant"), "")
    p.sync_turn(user, asst, session_id=session_id, messages=[dict(m) for m in messages])
    _join(p)


def _ledger_files(home: Path) -> list[str]:
    return sorted(f.name for f in home.iterdir() if f.name.startswith("yantrikdb-ledger"))


def _conversation(tool_out: str = "PR #412 merged at commit 3f2a9c1") -> list[dict[str, Any]]:
    return [
        {"role": "user", "content": "please merge PR 412", "message_uid": "u1"},
        {"role": "assistant", "content": "", "message_uid": "a1",
         "tool_calls": [{"id": "call_1", "type": "function",
                         "function": {"name": "terminal",
                                      "arguments": json.dumps({"command": "gh pr merge 412 --squash"})}}]},
        {"role": "tool", "tool_call_id": "call_1", "message_uid": "t1",
         "content": json.dumps({"output": tool_out, "exit_code": 0})},
        {"role": "assistant", "content": "Merged PR #412.", "message_uid": "a2"},
    ]


def _main_user_rows(p) -> list[dict[str, Any]]:
    rows = p._client.recall("merge PR 412", namespace=p._namespace, top_k=20,
                            skip_reinforce=True).get("results") or []
    return [r for r in rows if (r.get("metadata") or {}).get("role") == "user"]


# --- capture=user: nothing changes --------------------------------------------------

@_needs_engine
def test_capture_user_touches_no_ledger(make_provider, provider_module, home,
                                                          monkeypatch, client_module):
    assert client_module.YantrikDBConfig().capture == "conversation"

    def _refuse(*a, **k):  # any ledger activity at `user` is a failure
        raise AssertionError("ledger opened at capture=user")

    monkeypatch.setattr(provider_module.YantrikDBMemoryProvider, "_open_ledger", _refuse)
    p = make_provider(capture="user")
    assert p._capture == "user" and p._ledger is None
    msgs = _conversation()
    _turn(p, msgs)
    p.on_pre_compress(msgs)
    _join(p)
    p.on_session_end(msgs)
    assert _ledger_files(home) == []
    out = _outcomes(p)
    assert out.get("sync.user|persisted") == 1
    assert not [k for k in out if k.startswith("ledger")]
    assert len(_main_user_rows(p)) == 1


# --- capture=conversation ---------------------------------------------------------

@_needs_engine
@pytest.mark.parametrize("settings", [{}, {"capture": "conversation"}])
def test_conversation_keeps_user_and_assistant_skips_tool_and_keeps_main_user_writes(make_provider, home, settings):
    p = make_provider(**settings)
    assert p._capture == "conversation" and p._ledger is not None
    msgs = _conversation()
    _turn(p, msgs)
    _turn(p, msgs)  # the same slice again: nothing new, and the skip is counted once
    turns = p._ledger.session_turns("S1")
    assert [t["metadata"]["role"] for t in turns] == ["user", "assistant", "assistant"]
    assert turns[0]["text"] == "please merge PR 412"
    # the assistant's tool call is part of its own record
    assert "[tool call: terminal] gh pr merge 412 --squash" in turns[1]["text"]
    assert turns[1]["metadata"]["tool_calls"] == [{"id": "call_1", "name": "terminal"}]
    assert turns[0]["source"] == "user" and turns[0]["certainty"] == pytest.approx(0.8)
    assert turns[2]["source"] == "inference" and turns[2]["certainty"] == pytest.approx(0.5)
    assert all(t["domain"] == "turn" for t in turns)
    out = _outcomes(p)
    assert out.get("ledger.tool|discarded|conversation-level") == 1
    # 0.35.1: the user turn stays in the main store as well, because the automatic
    # recall block and the plain recall tool read only the main store. It points at
    # its ledger record.
    assert out.get("sync.user|persisted") == 1
    main_users = _main_user_rows(p)
    assert len(main_users) == 1
    src = (main_users[0].get("metadata") or {}).get("src") or {}
    assert src.get("session_id") == "S1" and src.get("rid") == turns[0]["rid"]
    assert src.get("seq") == turns[0]["metadata"]["seq"]
    assert "yantrikdb-ledger.db" in _ledger_files(home)


@_needs_engine
def test_full_stores_scrubbed_clipped_tool_output(make_provider):
    p = make_provider(capture="full", capture_limits="tool:400")
    secret = _tok()
    long_out = "line of build output\n" * 60 + f"export GITHUB_TOKEN={secret}\n" + "tail line\n" * 20
    msgs = _conversation(tool_out=long_out)
    msgs[1]["tool_calls"][0]["function"]["arguments"] = json.dumps(
        {"command": f"GH_TOKEN={secret} gh pr merge 412"})
    _turn(p, msgs)
    turns = p._ledger.session_turns("S1")
    tool = [t for t in turns if t["metadata"]["role"] == "tool"]
    assert len(tool) == 1
    rec = tool[0]
    md = rec["metadata"]
    assert secret not in rec["text"] and secret not in json.dumps(md)
    assert md["redactions"] >= 2
    assert md["clipped"]["orig_len"] > 400
    assert f"clipped: {md['clipped']['orig_len']} characters originally" in rec["text"]
    assert rec["text"].startswith('{"output": "line of build output')
    assert md["tool"]["name"] == "terminal" and md["tool"]["exit_code"] == 0
    assert "gh pr merge 412" in md["tool"]["command"]
    assert rec["source"] == "document" and rec["certainty"] == pytest.approx(0.7)
    assert secret not in "\n".join(t["text"] for t in turns)


# --- clipping and scrub order (unit, real scrubber) ----------------------------------

def test_clip_keeps_head_and_tail_around_a_marker(provider_module):
    L = _sub(provider_module, "ledger")
    text = "H" * 600 + "M" * 1000 + "T" * 400
    out, orig = L.clip(text, 1000)
    assert orig == 2000
    head, _, rest = out.partition("\n[... clipped: 2000 characters originally, 1000 omitted ...]\n")
    assert head == "H" * 600 and rest == "T" * 400
    assert L.clip("short", 1000) == ("short", None)


class _RecordingClient:
    """Enough of the client surface for the ledger, in memory."""

    def __init__(self):
        self.records: dict[str, dict[str, Any]] = {}
        self.links: list[tuple[str, str, str]] = []

    def remember(self, text, **kw):
        rid = f"r{len(self.records) + 1}"
        self.records[rid] = {"rid": rid, "text": text, **kw}
        return {"rid": rid}

    def link(self, src, dst, kind):
        self.links.append((src, dst, kind))
        return {"link_id": len(self.links)}

    def fact_key_heads(self, key, *, namespace=None):
        return [r for r, v in self.records.items() if (v.get("metadata") or {}).get("fact_key") == key]

    def get_memory(self, rid):
        return self.records.get(rid)

    def linked_records(self, rid, *, link_type=None, direction="both"):
        return {"links": [{"rid": s} for s, d, _ in self.links if d == rid]}


def _ledger(provider_module, client, level="full", **kw):
    L = _sub(provider_module, "ledger")
    scrub = _sub(provider_module, "scrub")

    def do_scrub(text):
        clean, findings = scrub.scrub_or_raise(text, hex_mode="cue")
        return clean, len(findings)

    return L.Ledger(client, namespace="t", level=level, scrub=do_scrub, **kw)


def test_scrub_runs_before_the_clip(provider_module):
    """A secret straddling the clip point is redacted whole, not cut into a fragment."""
    c = _RecordingClient()
    led = _ledger(provider_module, c, limits={"user": 100, "assistant": 100, "tool": 100})
    secret = _tok()
    # The head keeps 60 characters. The secret starts at 36 and runs to 76, so the cut
    # falls inside it; its placeholder (23 characters) ends at 59, inside the head.
    text = "x" * 29 + " token " + secret + " " + "y" * 200
    led.capture("S", [{"role": "user", "content": text, "message_uid": "m"}])
    stored = [v for v in c.records.values() if v.get("domain") == "turn"]
    assert len(stored) == 1
    assert secret[:8] not in stored[0]["text"]
    assert "[REDACTED:" in stored[0]["text"]
    assert stored[0]["metadata"]["redactions"] == 1


def test_scrub_error_fails_closed_and_is_counted(provider_module):
    c = _RecordingClient()
    scrub = _sub(provider_module, "scrub")
    L = _sub(provider_module, "ledger")

    def broken(text):
        raise scrub.ScrubError("boom")

    led = L.Ledger(c, namespace="t", level="full", scrub=broken)
    led.capture("S", [{"role": "user", "content": "hello", "message_uid": "m"}])
    led.capture("S", [{"role": "user", "content": "hello", "message_uid": "m"}])
    assert [v for v in c.records.values() if v.get("domain") == "turn"] == []
    assert led.counts.get("ledger.user|failed|scrub-error") == 1


def test_python_embedder_without_engine_keys_still_writes_once(provider_module, client_module):
    """A python-side embedder refuses engine idempotency keys; the seen set still dedupes."""
    class NoKeys(_RecordingClient):
        def remember(self, text, **kw):
            if kw.get("idempotency_key"):
                raise client_module.YantrikDBClientError(
                    "idempotency keys require the engine embedder (bundled potion-2M)")
            return super().remember(text, **kw)

    c = NoKeys()
    led = _ledger(provider_module, c, level="conversation")
    msgs = [{"role": "user", "content": "hello there"}, {"role": "assistant", "content": "hi"}]
    assert led.capture("S", msgs) == 2
    assert led.capture("S", msgs) == 0
    assert len([v for v in c.records.values() if v.get("domain") == "turn"]) == 2
    assert led._engine_keys is False


# --- idempotence, reconcile, manifest ------------------------------------------------

def _active_count(p) -> int:
    return len(p._ledger.client.list_records(namespace=p._namespace, limit=500)["records"])


@_needs_engine
def test_replay_writes_nothing_new(make_provider, provider_module, home):
    p = make_provider(capture="full")
    msgs = _conversation()
    msgs_no_uid = [{k: v for k, v in m.items() if k != "message_uid"} for m in msgs]
    _turn(p, msgs)
    p.on_session_end(msgs)
    p.on_session_switch("S2")
    _turn(p, msgs_no_uid, session_id="S2")  # fallback key: (session, position, role)
    p.on_session_end(msgs_no_uid)
    before = _active_count(p)
    assert before == 2 * (4 + 1)  # four messages and a manifest per session
    for _ in range(2):
        _turn(p, msgs_no_uid, session_id="S2")
        p.on_pre_compress(msgs_no_uid)
        _join(p)
        p._ledger.reconcile("S1", msgs, reason="compress")
    assert _active_count(p) == before
    # A new process: state comes back from the manifest, not from memory.
    p.shutdown()
    p2 = make_provider(capture="full")
    _turn(p2, msgs)
    p2._ledger.reconcile("S2", msgs_no_uid)
    assert _active_count(p2) == before


@_needs_engine
def test_reconcile_writes_what_the_turn_path_missed(make_provider):
    p = make_provider(capture="conversation")
    msgs = _conversation()
    msgs += [{"role": "user", "content": "and close issue 77", "message_uid": "u2"},
             {"role": "assistant", "content": "Closed issue #77.", "message_uid": "a3"}]
    _turn(p, msgs[:1])          # only the first message went through sync_turn
    p.on_pre_compress(msgs)     # compression is about to drop the rest
    _join(p)
    roles = [t["metadata"]["role"] for t in p._ledger.session_turns("S1")]
    assert roles == ["user", "assistant", "assistant", "user", "assistant"]
    led = p._ledger
    man = led.manifest("S1")
    assert man["metadata"]["compressed_at_seq"] == 4
    assert "finalized_at" not in man["metadata"]
    p.on_session_end(msgs)
    man = led.manifest("S1")
    assert man["metadata"]["finalized_at"] > 0
    assert man["metadata"]["counts"]["stored"] == 5
    assert man["metadata"]["counts"]["tool_skipped"] == 1
    assert "first user: please merge PR 412" in man["text"]


@_needs_engine
def test_manifest_lookup_and_ordered_read_back(make_provider):
    p = make_provider(capture="conversation")
    ids = ["Chat:42 Alpha", "chat:42 alpha"]  # differ only by case: two sessions
    for sid in ids:
        p.on_session_switch(sid)
        msgs = []
        for i in range(6):
            msgs.append({"role": "user", "content": f"{sid} question {i}"})
            msgs.append({"role": "assistant", "content": f"{sid} answer {i}"})
            _turn(p, msgs, session_id=sid)
    for sid in ids:
        turns = p._ledger.session_turns(sid)
        assert [t["text"] for t in turns] == [
            f"{sid} {kind} {i}" for i in range(6) for kind in ("question", "answer")]
        assert [t["metadata"]["seq"] for t in turns] == list(range(12))
        assert {t["metadata"]["session_id"] for t in turns} == {sid}


@_needs_engine
def test_forget_session_removes_its_records(make_provider):
    p = make_provider(capture="conversation")
    seen: list[tuple[str, list[str]]] = []
    p._ledger.on_forget.append(lambda sid, rids: seen.append((sid, rids)))
    keep = [{"role": "user", "content": "the staging host is called kestrel", "message_uid": "k1"}]
    p.on_session_switch("keep")
    _turn(p, keep, session_id="keep")
    p.on_session_switch("S1")
    msgs = _conversation()
    _turn(p, msgs)
    assert len(p._ledger.session_turns("S1")) == 3
    res = p.forget_session("S1")
    assert res["forgotten"] == 4  # three turns and the manifest
    assert seen and seen[0][0] == "S1" and len(seen[0][1]) == 4
    assert p._ledger.session_turns("S1") == []
    hits = p._ledger.recall("merge PR 412", top_k=10, skip_reinforce=True)["results"]
    assert all((h.get("metadata") or {}).get("session_id") != "S1" for h in hits)
    assert len(p._ledger.session_turns("keep")) == 1
    # The host still holds the transcript: the next turn must not capture it again.
    _turn(p, msgs)
    assert p._ledger.session_turns("S1") == []


@_needs_engine
def test_tool_calls_pair_with_their_results(make_provider):
    p = make_provider(capture="full")
    call = {"role": "assistant", "content": "checking both", "message_uid": "a1", "tool_calls": [
        {"id": "c_a", "function": {"name": "terminal", "arguments": json.dumps({"command": "git log -1"})}},
        {"id": "c_b", "function": {"name": "web_fetch", "arguments": json.dumps({"url": "https://x.test"})}},
    ]}
    msgs = [{"role": "user", "content": "check", "message_uid": "u1"}, call]
    _turn(p, msgs)  # the calls arrive in one turn ...
    msgs += [  # ... the results in the next, in the other order
        {"role": "tool", "tool_call_id": "c_b", "content": "page body", "message_uid": "t2"},
        {"role": "tool", "tool_call_id": "c_a", "content": "commit 3f2a9c1 fix", "message_uid": "t1"},
    ]
    _turn(p, msgs)
    tools = {t["text"]: t["metadata"]["tool"] for t in p._ledger.session_turns("S1")
             if t["metadata"]["role"] == "tool"}
    assert tools["page body"]["name"] == "web_fetch" and tools["page body"]["call_id"] == "c_b"
    assert '"url": "https://x.test"' in tools["page body"]["command"]
    assert tools["commit 3f2a9c1 fix"]["name"] == "terminal"
    assert tools["commit 3f2a9c1 fix"]["command"] == "git log -1"


@_needs_engine
def test_delegation_writes_a_delegate_record(make_provider):
    p = make_provider(capture="conversation", capture_delegations=True)
    p.on_delegation("find the flaky test", "test_sync_race is flaky on Windows",
                    child_session_id="child-1")
    for t in [t for t in __import__("threading").enumerate() if t.name == "yantrikdb-delegation"]:
        t.join(30)
    turns = p._ledger.session_turns("S1")
    assert [t["metadata"]["role"] for t in turns] == ["delegate"]
    assert turns[0]["metadata"]["child_session_id"] == "child-1"
    assert "test_sync_race is flaky" in turns[0]["text"]


# --- HTTP fallback and settings -------------------------------------------------------

@pytest.mark.parametrize("level", ["off", "user", "conversation", "full"])
def test_explicit_capture_config(client_module, monkeypatch, tmp_path, level):
    monkeypatch.setenv("YANTRIKDB_MODE", "embedded")
    monkeypatch.setenv("YANTRIKDB_CAPTURE", level)
    config = client_module.YantrikDBConfig
    assert config.load(tmp_path).capture == level
    monkeypatch.setenv("YANTRIKDB_CAPTURE", "off" if level != "off" else "user")
    (tmp_path / "yantrikdb.json").write_text('{"capture":"' + level + '"}', encoding="utf-8")
    assert config.load(tmp_path).capture == level


def test_json_mode_sets_implicit_capture(client_module, monkeypatch, tmp_path):
    monkeypatch.delenv("YANTRIKDB_CAPTURE", raising=False)
    monkeypatch.setenv("YANTRIKDB_MODE", "embedded")
    (tmp_path / "yantrikdb.json").write_text('{"mode":"http"}', encoding="utf-8")
    assert client_module.YantrikDBConfig.load(tmp_path).capture == "user"


@pytest.mark.parametrize("requested", [None, "conversation"])
def test_http_mode_user_default_and_explicit_fallback(provider_module, monkeypatch, caplog, requested):
    monkeypatch.setenv("YANTRIKDB_MODE", "http")
    monkeypatch.setenv("YANTRIKDB_TOKEN", "t")
    if requested:
        monkeypatch.setenv("YANTRIKDB_CAPTURE", requested)
    else:
        monkeypatch.delenv("YANTRIKDB_CAPTURE", raising=False)
    remembered: list[tuple[str, dict]] = []

    class Client:
        def remember(self, text, **kw):
            remembered.append((text, kw))
            return {"rid": "r1"}

        def __getattr__(self, name):
            return lambda *a, **k: {}

    def _refuse(*a, **k):
        raise AssertionError("ledger opened in http mode")

    monkeypatch.setattr(provider_module.YantrikDBMemoryProvider, "_open_ledger", _refuse)
    p = provider_module.YantrikDBMemoryProvider()
    with caplog.at_level(logging.WARNING), patch.object(provider_module, "make_backend",
                                                        return_value=Client()):
        p.initialize("S1", platform="cli")
    assert p._config.capture == (requested or "user")
    assert p._capture == "user" and p._ledger is None
    warnings = [r for r in caplog.records if "capture=conversation needs embedded mode" in r.getMessage()]
    assert len(warnings) == int(requested is not None)
    p._config.extraction_enabled = False
    p._config.conversation_buffer_enabled = False
    p.sync_turn("remember the deploy runs on fridays", "ok", session_id="S1")
    p._sync_thread.join(10)
    assert [kw["metadata"]["role"] for _, kw in remembered] == ["user"]


def test_capture_settings_parse(provider_module, client_module):
    L = _sub(provider_module, "ledger")
    parse = client_module._parse_capture
    assert [parse(v) for v in ("", None, "FULL", " conversation ", "off", "everything")] == [
        "user", "user", "full", "conversation", "off", "user"]
    limits = L.parse_capture_limits("user:100, tool:7,bogus,assistant:-3")
    assert limits == {"user": 100, "assistant": 12000, "tool": 7, "delegate": 12000}
    assert L.parse_capture_limits({"assistant": 50})["delegate"] == 50
    assert L.default_ledger_path("/data/yantrikdb-memory.db").replace("\\", "/") == "/data/yantrikdb-ledger.db"


# --- hosts that pass one turn per call, without message_uid (0.35.1) --------------

_SLICES = [
    ("which database does the billing service use", "Billing runs on Postgres 16."),
    ("who approved PR 418", "PR 418 was approved by Dana."),
    ("what is the staging host", "Staging is kestrel-7 in rack 4."),
]


def _slice(user: str, asst: str) -> list[dict[str, Any]]:
    return [{"role": "user", "content": user}, {"role": "assistant", "content": asst}]


@_needs_engine
def test_uidless_one_turn_slices_all_reach_the_ledger_and_the_main_store(make_provider):
    """The bake-off replay shape: each turn its own [user, assistant] slice, no uids.

    0.35.0 keyed a uid-less message by (session, position, role), so every user turn
    sat at position 0 under one key and only the first exchange reached the ledger;
    a 0.35.1 candidate that skipped "replayed" user turns by that key then kept only
    the first user turn in the main store (the replay harness found 0/73 later turns).
    """
    p = make_provider(capture="conversation", extraction_enabled=False)
    for user, asst in _SLICES:
        _turn(p, _slice(user, asst))
    turns = p._ledger.session_turns("S1")
    assert [t["text"] for t in turns if t["metadata"]["role"] == "user"] == [u for u, _ in _SLICES]
    assert [t["text"] for t in turns if t["metadata"]["role"] == "assistant"] == [a for _, a in _SLICES]
    rows = p._client.recall("database approved staging host", namespace=p._namespace, top_k=20,
                            skip_reinforce=True).get("results") or []
    main_users = {r["text"] for r in rows if (r.get("metadata") or {}).get("role") == "user"}
    assert main_users == {u for u, _ in _SLICES}
    # Every main-store user row points at its own ledger turn.
    by_text = {t["text"]: t["rid"] for t in turns}
    for r in rows:
        md = r.get("metadata") or {}
        if md.get("role") == "user":
            assert (md.get("src") or {}).get("rid") == by_text[r["text"]]


@_needs_engine
def test_a_replayed_uidless_slice_is_not_captured_twice(make_provider):
    p = make_provider(capture="conversation", extraction_enabled=False)
    user, asst = _SLICES[0]
    _turn(p, _slice(user, asst))
    _turn(p, _slice(user, asst))
    assert [t["metadata"]["role"] for t in p._ledger.session_turns("S1")] == ["user", "assistant"]


@_needs_engine
def test_identical_uidless_user_turns_each_reach_the_main_store(make_provider):
    """Two separate "yes" turns sent as one-turn slices without uids share a ledger key
    (only a uid tells them apart), but the main store still gets both: a turn is
    skipped there only when the ledger holds it under the host's message_uid."""
    p = make_provider(capture="conversation", extraction_enabled=False)
    _turn(p, _slice("yes", "Deploying the parser fix now."))
    _turn(p, _slice("yes", "Rolling back the cache change now."))
    rows = p._client.list_records(namespace=p._namespace, limit=50).get("records") or []
    yes_rows = [r for r in rows if (r.get("metadata") or {}).get("role") == "user" and r.get("text") == "yes"]
    assert len(yes_rows) == 2


@_needs_engine
def test_session_end_full_list_does_not_recapture_uidless_slices(make_provider):
    """One-turn slices during the session, then the whole list at session end: the
    same messages at new positions must not be captured again (a position-keyed
    candidate went from 6 records to 16 on a 3-turn session)."""
    p = make_provider(capture="conversation", extraction_enabled=False)
    full: list[dict[str, Any]] = []
    for user, asst in _SLICES:
        _turn(p, _slice(user, asst))
        full += _slice(user, asst)
    assert len(p._ledger.session_turns("S1")) == 2 * len(_SLICES)
    p.on_session_end(full)
    _join(p)
    turns = p._ledger.session_turns("S1")
    assert len(turns) == 2 * len(_SLICES), [t["text"][:30] for t in turns]


@_needs_engine
def test_uidless_tool_call_only_turns_are_told_apart(make_provider):
    """Assistant turns that only call a tool have empty content; their tool calls
    are part of their identity, so two different calls are two records."""
    p = make_provider(capture="conversation", extraction_enabled=False)

    def call(cid: str, cmd: str) -> dict[str, Any]:
        return {"role": "assistant", "content": "",
                "tool_calls": [{"id": cid, "type": "function",
                                "function": {"name": "terminal", "arguments": json.dumps({"command": cmd})}}]}

    _turn(p, [{"role": "user", "content": "run the tests"}, call("c1", "pytest -q")])
    _turn(p, [{"role": "user", "content": "now lint"}, call("c2", "ruff check .")])
    asst = [t for t in p._ledger.session_turns("S1") if t["metadata"]["role"] == "assistant"]
    assert len(asst) == 2
    assert "pytest -q" in asst[0]["text"] and "ruff check ." in asst[1]["text"]


# Host-generated user-role messages must not become personal evidence (#455).
@pytest.mark.parametrize("fields", [
    {"display_kind": "process_complete"}, {"display_kind": "internal_notification"},
    {"display_kind": "async_delegation_complete"}, {"display_kind": "unknown"},
    {"platform_message_id": '["heartbeat","job","1"]'},
    {"platform_message_id": '["completion","job","2"]'},
    {"platform_message_id": '["async_delegation","job","3"]'},
    {"platform_message_id": '["plugin","heartbeat","session","0123456789abcdef0123456789abcdef"]'},
    {"platform_message_id": '["hook_wake","job","event"]'},
    {"platform_message_id": '["loop-tick","route","run"]'},
    {"platform_message_id": "task-0123456789abcdef"},
    {"message_id": "task-fedcba9876543210"},
    {"turn_provenance": {"turn_origin": "compression_summary"}},
    {"turn_origin": "plugin_injection"}, {"internal": True}, {"a2a_peer": "helper"},
    {"author_is_bot": True}, {"turn_author": {"is_bot": "true"}},
])
def test_host_metadata_without_marker(provider_module, fields):
    classify = _sub(provider_module, "host_turns").host_user
    assert classify({"role": "user", "content": "ordinary text", **fields})
    assert not classify({"role": "assistant", "content": "ordinary text", **fields})
    assert not classify({"role": "user", "content": "human", **fields, "turn_origin": "user_statement"})


@pytest.mark.parametrize("message_id", [
    "task-123", "task-0123456789abcdef0", "task-0123456789abcdeg", "channel:task-0123456789abcdef",
    "task:123", "plugin:thread", "completion:42", "heartbeat:chat", "async_delegation:reply",
    '["plugin","heartbeat","session"]', '["heartbeat","job","event","extra"]',
    '["plugin","heartbeat","session","other"]', '["completion",{},1]', '["unknown","a","b"]',
    '["plugin",', '["process_complete","thread",1]',
])
def test_unrelated_platform_ids_are_not_origin_evidence(provider_module, message_id):
    classify = _sub(provider_module, "host_turns").host_user
    assert not classify({"role": "user", "content": "human", "platform_message_id": message_id})


@pytest.mark.parametrize("prefix", [
    "[IMPORTANT: Background process job42 completed]", "[compression-summary, 12 turns]",
    "[ASYNC DELEGATION complete]", "[A2A inbound from peer]", "HeartBeat wake", "⟦pulse⟧",
])
def test_host_markers_only_at_start_without_origin(provider_module, prefix):
    classify = _sub(provider_module, "host_turns").host_user
    msg = {"role": "user", "content": [{"text": "  " + prefix + " details"}]}
    assert classify(msg)
    assert not classify({**msg, "content": "I saw " + prefix})
    assert not classify({**msg, "turn_origin": "user_statement"})
    assert not classify({**msg, "display_kind": "steer"})
    assert not classify({**msg, "turn_author": {"is_bot": False, "id": "person"}})


@_needs_engine
@pytest.mark.parametrize("capture", ["user", "conversation", "full"])
def test_host_does_not_sync_extract_buffer_or_confirm(make_provider, capture):
    p = make_provider(capture=capture, extraction_enabled=True, conversation_buffer_enabled=True)
    with (patch.object(p._client, "remember", wraps=p._client.remember) as remember,
          patch.object(p, "_extract_and_record") as extract,
          patch.object(p, "_record_conversation_turns") as buffer):
        p._prior_assistant_by_session["S1"] = "Not confirmed"
        _turn(p, [{"role": "user", "message_uid": "bot", "content": "yes", "internal": True}])
        p.sync_turn("[A2A inbound from peer] https://example.org", "")
        _join(p)
        assert not remember.called and not extract.called and not buffer.called
        p.sync_turn("please merge PR 412", "OK")
        _join(p)
        assert extract.call_count == buffer.call_count == 1
        assert len(_main_user_rows(p)) == 1


@_needs_engine
def test_host_mixed_slices_reconcile_without_borrowing_source(make_provider):
    p = make_provider(capture="conversation", compression_gist=True)
    human = {"role": "user", "message_uid": "u1", "turn_origin": "user_statement",
             "content": "[compression-summary, 8 turns] please merge PR 412"}
    host = {"role": "user", "message_uid": "h1", "content": "Machine-only detail",
            "display_kind": "internal_notification"}
    reply = {"role": "assistant", "content": "Answer", "message_uid": "a"}
    _turn(p, [human, host, reply])
    assert p._ledger.last_key("S1", [human, host, reply], "user") is None
    assert not _main_user_rows(p)
    tail = [{"role": "assistant", "content": "tail"}] * 5
    late = dict(host, message_uid="h2")
    msgs = [host, human, reply, *tail, late]
    with (patch.object(p._client, "remember", wraps=p._client.remember) as remember,
          patch.object(p._client, "recall", wraps=p._client.recall) as recall):
        p.on_pre_compress(msgs)
        _join(p)
        assert remember.called and recall.called
        assert "Machine-only" not in str(remember.call_args_list) + str(recall.call_args_list)
        assert "merge PR 412" in str(remember.call_args_list)
    p.on_session_end([*msgs, dict(host, message_uid="h3")])
    users = [t["text"] for t in p._ledger.session_turns("S1") if t["source"] == "user"]
    assert users == [human["content"]]


@_needs_engine
def test_sync_author_only_applies_to_current_event(make_provider):
    p = make_provider(capture="conversation")
    human = {"role": "user", "content": "human", "message_uid": "first"}
    bot = {"role": "user", "content": "machine", "message_uid": "second"}
    p.sync_turn("machine", "", messages=[human, bot], turn_author={"is_bot": True})
    _join(p)
    assert "turn_author" not in bot
    p.on_session_end([human, bot])
    assert [t["text"] for t in p._ledger.session_turns("S1")] == ["human"]
    assert not _main_user_rows(p)


@_needs_engine
@pytest.mark.parametrize("capture", ["user", "conversation", "full"])
def test_host_reply_only_reaches_the_assistant_ledger(make_provider, capture):
    p = make_provider(capture=capture, extraction_enabled=True, conversation_buffer_enabled=True)
    notice = {"role": "user", "message_uid": "notice", "content": "Job completed",
              "display_kind": "async_delegation_complete"}
    reply = {"role": "assistant", "message_uid": "reply", "content": "The report is ready."}
    with (patch.object(p, "_extract_and_record") as extract,
          patch.object(p, "_record_conversation_turns") as buffer):
        _turn(p, [notice, reply])
        assert not extract.called and not buffer.called
        if capture == "user":
            assert p._ledger is None
        else:
            turn, = p._ledger.session_turns("S1")
            assert turn["metadata"]["role"] == "assistant"
            assert turn["source"] == "inference" and turn["text"] == reply["content"]

        # A later confirmation must never promote this reply to a user fact.
        _turn(p, [{"role": "user", "message_uid": "confirm", "content": "yes"}])
        assert extract.call_count == 1 and extract.call_args.kwargs["speaker"] == "user"
        assert buffer.call_count == 1 and buffer.call_args.kwargs["user_content"] == "yes"


@_needs_engine
@pytest.mark.parametrize("host_first", [True, False])
def test_opening_prompt_keeps_its_own_origin_when_another_user_row_follows(make_provider, host_first):
    p = make_provider(capture="conversation")
    opening = {"role": "user", "content": "please merge PR 412", "message_uid": "open",
               "display_kind": "process_complete" if host_first else "steer"}
    later = {"role": "user", "content": "later", "message_uid": "after",
             "display_kind": "steer" if host_first else "process_complete"}
    p.sync_turn(opening["content"], "", messages=[opening, later])
    _join(p)
    turn, = p._ledger.session_turns("S1")
    assert turn["text"] == (later if host_first else opening)["content"]
    if host_first:
        assert not _main_user_rows(p)
    else:
        row, = _main_user_rows(p)
        assert row["metadata"]["message_uid"] == "open"
        assert row["metadata"]["src"]["rid"] == turn["rid"]
