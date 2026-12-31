"""#162: derived memories point back to their source turn.

Real-engine tests drive the provider's own write paths (the recall/remember tools,
``sync_turn``, ``on_memory_write``, ``on_delegation``) at ``capture=conversation`` and
read the main store and the ledger back. The self-check and the binder are pure and run
without an engine.
"""
from __future__ import annotations

import importlib
import json
import sys
import threading
from pathlib import Path
from typing import Any

import pytest

try:  # pytest puts tests/ on sys.path; a direct import does not
    from _engine_probe import engine_skipif as _engine_gate
except ImportError:  # pragma: no cover
    from tests._engine_probe import engine_skipif as _engine_gate

_needs_engine = pytest.mark.skipif(_engine_gate(), reason="native yantrikdb engine wheel not installed")

# Only the paths under test write. Extraction stays on: it is one of them.
_QUIET = {
    "conversation_buffer_enabled": False,
    "compression_gist": False,
    "auto_think_on_session_end": False,
    "maintenance_cadence_turns": 0,
    "gap_detection": False,
    "recall_rerank": False,
}


def _prov(provider_module):
    return importlib.import_module(f"{provider_module.__name__}.provenance")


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
        monkeypatch.setenv("YANTRIKDB_NAMESPACE", "provtest")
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
    for t in threading.enumerate():
        if t.name in ("yantrikdb-memwrite", "yantrikdb-delegation"):
            t.join(30)


def _turn(p, messages, session_id="S1"):
    user = next((m["content"] for m in reversed(messages) if m["role"] == "user"), "")
    asst = next((m.get("content") or "" for m in reversed(messages) if m["role"] == "assistant"), "")
    p.sync_turn(user, asst, session_id=session_id, messages=[dict(m) for m in messages])
    _join(p)


def _main_records(p, namespace=None) -> list[dict[str, Any]]:
    return p._client.list_records(namespace=namespace or p._namespace, limit=500).get("records") or []


def _by_text(p, needle: str) -> dict[str, Any]:
    rows = [r for r in _main_records(p) if needle in (r.get("text") or "")]
    assert len(rows) == 1, [r.get("text") for r in _main_records(p)]
    return rows[0]


def _turn_rid(p, session_id: str, role: str, needle: str) -> tuple[str, int]:
    for t in p._ledger.session_turns(session_id):
        if t["metadata"]["role"] == role and needle in t["text"]:
            return t["rid"], t["metadata"]["seq"]
    raise AssertionError(f"no {role} turn holding {needle!r}")


def _remember(p, text: str) -> str:
    out = json.loads(p.handle_tool_call("yantrikdb_remember", {"text": text}))
    assert out.get("stored") is True, out
    return str(out["rid"])


_USER = "please merge PR 412 on build host kestrel-7; the runbook is at https://docs.example.test/runbook/412"
_ASST = "Merged PR #412 at commit 3f2a9c1."


def _exchange(uid: str = "u1") -> list[dict[str, Any]]:
    return [
        {"role": "user", "content": _USER, "message_uid": uid},
        {"role": "assistant", "content": _ASST, "message_uid": uid + "-a"},
    ]


# --- src on every write path ------------------------------------------------------

@_needs_engine
def test_extraction_candidates_point_at_their_user_turn(make_provider):
    p = make_provider(capture="conversation")
    _turn(p, _exchange())
    user_rid, user_seq = _turn_rid(p, "S1", "user", "kestrel-7")
    cands = [r for r in _main_records(p) if (r.get("metadata") or {}).get("source") == "extracted"]
    assert cands, "the fixture turn must produce an extraction candidate"
    for c in cands:
        assert c["metadata"]["src"] == {"session_id": "S1", "seq": user_seq, "rid": user_rid}
    counts = p._src_binder.snapshot()["counts"]
    assert counts.get("src.attached") == len(cands)
    assert counts.get("check.ungrounded", 0) == 0


@_needs_engine
def test_explicit_remember_mid_turn_is_bound_to_the_turn_it_was_made_in(make_provider):
    p = make_provider(capture="conversation", extraction_enabled=False)
    _turn(p, _exchange("u0"))  # an earlier turn: the write must not bind to it
    rid = _remember(p, "PR 412 merged at commit 3f2a9c1")
    pending = p._client.get_memory(rid)["metadata"]["src"]
    assert pending == {"session_id": "S1"}  # the turn is not in the ledger yet
    msgs = _exchange("u0") + [
        {"role": "user", "content": "merge PR 412 now, the commit is 3f2a9c1", "message_uid": "u1"},
        {"role": "assistant", "content": "Done.", "message_uid": "u1-a"},
    ]
    _turn(p, msgs)
    user_rid, user_seq = _turn_rid(p, "S1", "user", "the commit is 3f2a9c1")
    assert p._client.get_memory(rid)["metadata"]["src"] == {
        "session_id": "S1", "seq": user_seq, "rid": user_rid}
    counts = p._src_binder.snapshot()["counts"]
    assert counts.get("src.bound") == 1 and counts.get("check.grounded") == 1


@_needs_engine
def test_memory_md_mirror_is_bound_to_its_turn(make_provider):
    p = make_provider(capture="conversation", extraction_enabled=False)
    p.on_memory_write("add", "memory", "The build host is kestrel-7")
    _join(p)
    _turn(p, _exchange())
    user_rid, user_seq = _turn_rid(p, "S1", "user", "kestrel-7")
    row = _by_text(p, "The build host is kestrel-7")
    assert row["metadata"]["source"] == "hermes_memory_md"
    assert row["metadata"]["src"] == {"session_id": "S1", "seq": user_seq, "rid": user_rid}


@_needs_engine
def test_delegation_result_points_at_its_delegate_record(make_provider):
    p = make_provider(capture="conversation", capture_delegations=True)
    p.on_delegation("find the flaky test", "test_sync_race fails 1 in 7 on Windows",
                    child_session_id="child-1")
    _join(p)
    (turn,) = [t for t in p._ledger.session_turns("S1") if t["metadata"]["role"] == "delegate"]
    row = _by_text(p, "test_sync_race fails 1 in 7")
    assert row["metadata"]["src"] == {
        "session_id": "S1", "seq": turn["metadata"]["seq"], "rid": turn["rid"]}
    assert p._src_binder.snapshot()["counts"].get("check.grounded") == 1


@_needs_engine
def test_capture_user_writes_no_src_on_any_path(make_provider):
    p = make_provider(capture="user", capture_delegations=True)
    assert p._ledger is None
    _remember(p, "PR 412 merged at commit 3f2a9c1")
    p.on_memory_write("add", "memory", "The build host is kestrel-7")
    p.on_delegation("find the flaky test", "test_sync_race is flaky", child_session_id="c")
    _turn(p, _exchange())
    rows = _main_records(p)
    assert len(rows) >= 5  # remember, mirror, delegation, user turn, candidates
    assert all("src" not in (r.get("metadata") or {}) for r in rows)
    assert "provenance" not in json.loads(p.handle_tool_call("yantrikdb_stats", {}))


@_needs_engine
def test_shared_brain_mirror_carries_src_too(make_provider):
    p = make_provider(capture="conversation", extraction_enabled=False,
                      shared_brain_namespace="provtest-shared")
    rid = _remember(p, "PR 412 merged at commit 3f2a9c1")
    _turn(p, _exchange())
    user_rid, _ = _turn_rid(p, "S1", "user", "kestrel-7")
    mirror = [r for r in _main_records(p, "provtest-shared") if "3f2a9c1" in r["text"]]
    assert len(mirror) == 1 and mirror[0]["metadata"]["src"]["rid"] == user_rid
    assert p._client.get_memory(rid)["metadata"]["src"]["rid"] == user_rid


# --- resolution --------------------------------------------------------------------

@_needs_engine
def test_recall_resolves_a_memory_to_its_exact_source_turn(make_provider):
    p = make_provider(capture="conversation", extraction_enabled=False)
    _remember(p, "PR 412 builds on host kestrel-7")
    _turn(p, _exchange())
    user_rid, user_seq = _turn_rid(p, "S1", "user", "kestrel-7")
    plain = json.loads(p.handle_tool_call("yantrikdb_recall", {"query": "PR 412 build host"}))
    assert all("source" not in r for r in plain["results"])  # opt-in only
    out = json.loads(p.handle_tool_call(
        "yantrikdb_recall", {"query": "PR 412 build host", "include_source": True}))
    hit = next(r for r in out["results"] if r["text"] == "PR 412 builds on host kestrel-7")
    src = hit["source"]
    assert src["status"] == "ok" and src["rid"] == user_rid and src["seq"] == user_seq
    turn = src["turn"]
    assert turn["text"] == _USER  # verbatim, the whole message
    assert (turn["role"], turn["seq"], turn["session_id"]) == ("user", user_seq, "S1")
    assert turn["created_at_iso"].endswith("Z")
    assert src["check"]["status"] == "grounded"


@_needs_engine
def test_resolution_reports_unbound_and_missing(make_provider, provider_module):
    p = make_provider(capture="conversation", extraction_enabled=False)
    prov = _prov(provider_module)
    rid = _remember(p, "PR 412 merged at commit 3f2a9c1")
    rec = p._client.get_memory(rid)
    assert prov.resolve(p._ledger, rec)["status"] == "unbound"
    assert prov.resolve(None, rec)["status"] == "no-ledger"
    assert prov.resolve(p._ledger, {"text": "x", "metadata": {}}) is None
    _turn(p, _exchange())
    bound = p._client.get_memory(rid)
    p._ledger.client.forget(bound["metadata"]["src"]["rid"])
    assert prov.resolve(p._ledger, bound)["status"] == "missing"


# --- the forget cascade ------------------------------------------------------------

@_needs_engine
def test_forget_session_cascades_to_derived_records(make_provider):
    p = make_provider(capture="conversation", capture_delegations=True)
    # Session "keep": its derived records must survive.
    p.on_session_switch("keep")
    keep_rid = _remember(p, "The staging host is kestrel-9")
    _turn(p, [{"role": "user", "content": "the staging host is kestrel-9", "message_uid": "k1"}],
          session_id="keep")
    # Session S1: an explicit memory, extraction candidates, a mirror, a delegation.
    p.on_session_switch("S1")
    s1_rid = _remember(p, "PR 412 merged at commit 3f2a9c1")
    p.on_memory_write("add", "memory", "The build host is kestrel-7")
    p.on_delegation("find the flaky test", "test_sync_race fails 1 in 7", child_session_id="c1")
    _join(p)
    _turn(p, _exchange())
    pending_rid = _remember(p, "Release 0.29 is planned after PR 412")  # never bound
    derived = [r for r in _main_records(p)
               if ((r.get("metadata") or {}).get("src") or {}).get("session_id") == "S1"]
    assert len(derived) >= 5
    unrelated = p._client.remember("an unrelated memory without a source", namespace=p._namespace)

    res = p.forget_session("S1")
    assert res["derived_forgotten"] == len(derived)
    left = {r["rid"] for r in _main_records(p)}
    assert not left & {r["rid"] for r in derived}
    assert s1_rid not in left and pending_rid not in left
    assert keep_rid in left and unrelated["rid"] in left
    assert p._client.get_memory(keep_rid)["metadata"]["src"]["session_id"] == "keep"
    assert p._src_binder.snapshot()["counts"]["cascade.forgotten"] == len(derived)
    assert res["derived_failed"] == 0 and res["derived_complete"] is True


@_needs_engine
def test_cascade_reports_a_failed_scan_as_incomplete(make_provider, monkeypatch, provider_module):
    p = make_provider(capture="conversation", extraction_enabled=False)
    _remember(p, "PR 412 merged at commit 3f2a9c1")
    _turn(p, _exchange())

    def broken(**_kw):
        raise provider_module.YantrikDBError("scan failed")

    monkeypatch.setattr(p._client, "list_records", broken)
    res = p.forget_session("S1")
    assert res["derived_complete"] is False
    assert res["derived_forgotten"] == 0


@_needs_engine
def test_cascade_reports_a_record_it_could_not_forget(make_provider, monkeypatch, provider_module):
    p = make_provider(capture="conversation", extraction_enabled=False)
    rid = _remember(p, "PR 412 merged at commit 3f2a9c1")
    _turn(p, _exchange())
    real_forget = p._client.forget

    def forget(r, *a, **kw):
        if r == rid:
            raise provider_module.YantrikDBError("locked")
        return real_forget(r, *a, **kw)

    monkeypatch.setattr(p._client, "forget", forget)
    res = p.forget_session("S1")
    assert res["derived_failed"] == 1
    assert res["derived_complete"] is False
    assert p._src_binder.snapshot()["counts"]["cascade.failed"] == 1


@_needs_engine
def test_cascade_leaves_other_agents_shared_brain_records(make_provider):
    p = make_provider(capture="conversation", extraction_enabled=False,
                      shared_brain_namespace="provtest-shared")
    _remember(p, "PR 412 merged at commit 3f2a9c1")
    _turn(p, _exchange())
    other = p._client.remember(
        "another agent's note from its own session S1", namespace="provtest-shared",
        metadata={"src": {"session_id": "S1"}, "shared_brain_origin_namespace": "someone-else"})
    p.forget_session("S1")
    shared = {r["rid"] for r in _main_records(p, "provtest-shared")}
    assert shared == {other["rid"]}


# --- the self-check -----------------------------------------------------------------

_SOURCE = "please merge PR #412 in example/repo; the fix is commit 3f2a9c1, released as v0.28.0 on 2026-05-29"


@pytest.mark.parametrize("memory", [
    "PR 412 was merged",
    "example/repo#412 merged; fix in 3f2a9c1",
    "v0.28.0 shipped on 2026/05/29",
    "The user wants the merge done",  # nothing to check
])
def test_self_check_passes_faithful_memories(provider_module, memory):
    out = _prov(provider_module).self_check(memory, _SOURCE)
    assert out["status"] in ("grounded", "unchecked") and out["missing"] == []


@pytest.mark.parametrize("memory, missing", [
    ("PR 413 was merged", ["413"]),
    ("the fix is commit 3f2a9c2", ["3f2a9c2"]),
    ("released as v0.29.0", ["v0.29.0"]),
    ("merged in example/other-repo", ["example/other-repo"]),
])
def test_self_check_flags_corrupted_memories(provider_module, memory, missing):
    prov = _prov(provider_module)
    out = prov.self_check(memory, _SOURCE)
    assert out["status"] == "ungrounded" and out["missing"] == missing
    assert prov.self_check(memory, _SOURCE, source_clipped=True)["status"] == "clipped"


def test_self_check_reports_memories_without_anchors_as_unchecked(provider_module):
    out = _prov(provider_module).self_check("User prefers dark mode", "I prefer dark mode")
    assert out == {"status": "unchecked", "anchors": 0, "missing": []}


@_needs_engine
def test_recall_flags_a_corrupted_derived_memory_and_passes_a_faithful_one(make_provider):
    p = make_provider(capture="conversation", extraction_enabled=False)
    good = _remember(p, "PR 412 builds on host kestrel-7")
    bad = _remember(p, "Build host kestrel-7 rebuilt PR 412")
    _turn(p, _exchange())
    # Corrupt one after it was bound: a number its source turn never held.
    p._client.correct(bad, "corrupt", new_text="Build host kestrel-8 rebuilt PR 412")
    out = json.loads(p.handle_tool_call(
        "yantrikdb_recall", {"query": "PR 412 build host commit", "include_source": True}))
    checks = {r["rid"]: r["source"]["check"] for r in out["results"] if r.get("source")}
    assert checks[good]["status"] == "grounded"
    assert checks[bad] == {"status": "ungrounded", "anchors": 2, "missing": ["kestrel-8"]}
    stats = json.loads(p.handle_tool_call("yantrikdb_stats", {}))
    assert stats["provenance"]["counts"]["check.ungrounded"] == 1


# --- the binder ---------------------------------------------------------------------

def test_binder_binds_once_in_either_order(provider_module):
    b = _prov(provider_module).SourceBinder()
    ptr = {"session_id": "S", "seq": 4, "rid": "r4"}
    # Write first, then the turn settles: the write is handed back for binding.
    tok = b.open_token("S")
    assert b.register("S", tok, "m1", "ns") == (False, None)
    assert b.close_turn("S") == tok
    assert b.settle("S", tok, ptr) == [("m1", "ns")]
    # Turn settles first, then a slow write for that turn finishes: it binds itself.
    assert b.register("S", tok, "m2", "ns") == (True, ptr)
    assert b.settle("S", tok, ptr) == []
    # A write in the next turn waits for the next turn, not the settled one.
    nxt = b.open_token("S")
    assert nxt == tok + 1 and b.pointer("S", nxt) == (False, None)
    b.forget_session("S")
    assert b.pointer("S", tok) == (False, None) and b.snapshot()["pending"] == 0
