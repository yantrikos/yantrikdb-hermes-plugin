"""`yantrikdb_resolve_conflict` must be able to carry out what it advertises (#131).

Measured on engines 0.25.0 and 0.26.0, embedded: the tool advertised
`keep_winner` / `merge` / `keep_both` / `dismiss`, the engine knows
`keep_a` / `keep_b` / `keep_both` / `merge`, and the name was passed through
untouched. Two advertised strategies failed, two working ones were
undiscoverable, a false positive could not be closed, and a wrong name came
back as "YantrikDB unavailable" and counted toward the circuit breaker.

Every behavioural test runs twice: against `FakeEngine`, which is always
available, and against the real engine when it is installed (CI:
engine-contract job). The fake reproduces what was measured on the real one,
including the parts that make this bug dangerous — it rejects unknown names,
`dismiss_conflict` is silent, and `winner_rid` is trusted blindly. The real
run is what keeps the fake honest.
"""
from __future__ import annotations

import itertools
import json
import sys
from unittest.mock import MagicMock, patch

import pytest

TOOL = "yantrikdb_resolve_conflict"

# Stated here rather than read back off the plugin, on purpose (see
# test_engine_contract.py): a test that derives its expectations from the
# thing it validates enforces nothing.
TOOL_STRATEGIES = ("keep_winner", "keep_a", "keep_b", "merge", "keep_both", "dismiss")
ENGINE_STRATEGIES = ("keep_a", "keep_b", "keep_both", "merge")
NAMESPACE = "strategies"


class FakeEngine:
    """The engine's conflict surface, as measured on 0.26.0. One conflict."""

    def __init__(self):
        self.conflict = {
            "conflict_id": "c1", "status": "open",
            "memory_a": "rid-a", "memory_b": "rid-b",
        }
        self.records = {"rid-a": "active", "rid-b": "active", "rid-other": "active"}
        self.calls = []

    def has_embedder(self):
        return True

    def get_conflict(self, conflict_id):
        return dict(self.conflict) if conflict_id == "c1" else None

    def get(self, rid):
        return {"rid": rid, "consolidation_status": self.records[rid]}

    def resolve_conflict(
        self, conflict_id, strategy, winner_rid=None, new_text=None, resolution_note=None,
    ):
        self.calls.append(("resolve_conflict", strategy))
        # The engine's own order: existence, then state, then the name.
        if conflict_id != "c1":
            raise RuntimeError(f"memory not found: conflict: {conflict_id}")
        if self.conflict["status"] != "open":
            raise RuntimeError(
                f"sync error: conflict {conflict_id} is already {self.conflict['status']}"
            )
        if strategy not in ENGINE_STRATEGIES:
            raise RuntimeError(f"sync error: unknown resolution strategy: {strategy}")
        if strategy == "merge":
            self.records["rid-a"] = self.records["rid-b"] = "tombstoned"
        elif strategy != "keep_both":
            # winner_rid outranks the strategy name, and ANY rid is accepted:
            # whatever is not the winner out of (a, then b) is tombstoned.
            winner = winner_rid or ("rid-b" if strategy == "keep_b" else "rid-a")
            self.records["rid-b" if winner == "rid-a" else "rid-a"] = "tombstoned"
        self.conflict["status"] = "resolved"
        return {"conflict_id": conflict_id, "strategy": strategy}

    def dismiss_conflict(self, conflict_id, note=None):
        self.calls.append(("dismiss_conflict", note))
        # Silent on an unknown or already-closed conflict; returns nothing.
        if conflict_id == "c1" and self.conflict["status"] == "open":
            self.conflict.update(status="dismissed", resolution_note=note)


class Store:
    """One fresh open conflict, reached through the real tool path."""

    def __init__(self, provider_module, client, conflict_id="c1", rid_other="rid-other"):
        self.db = client._db
        self.conflict_id = conflict_id
        self.rid_other = rid_other
        self.provider = provider_module.YantrikDBMemoryProvider()
        with patch.object(provider_module, "make_backend", return_value=client):
            self.provider.initialize(
                "s1", agent_workspace="ws", agent_identity="coder", platform="cli",
            )
        conflict = self.db.get_conflict(conflict_id)
        self.rid_a, self.rid_b = conflict["memory_a"], conflict["memory_b"]

    def resolve(self, strategy, **args):
        return json.loads(self.provider.handle_tool_call(
            TOOL, {"conflict_id": self.conflict_id, "strategy": strategy, **args},
        ))

    def status(self):
        return self.db.get_conflict(self.conflict_id)["status"]

    def records(self):
        return tuple(
            self.db.get(rid)["consolidation_status"] for rid in (self.rid_a, self.rid_b)
        )


@pytest.fixture
def embedded_module(plugin):
    return sys.modules[plugin[0].__name__ + ".embedded"]


def _fake_client(embedded_module):
    client = embedded_module.EmbeddedYantrikDBClient.__new__(
        embedded_module.EmbeddedYantrikDBClient
    )
    client._db = FakeEngine()
    return client


@pytest.fixture(scope="module")
def real_client(plugin, tmp_path_factory):
    """One real store for the whole module, or None without the engine.

    Opening the engine is the slow part (seconds, when its model cache is cold
    and there is no network), so it happens once; every case then seeds its
    own conflict under a subject no other case uses.
    """
    embedded = sys.modules[plugin[0].__name__ + ".embedded"]
    if embedded.find_engine_ext_path() is None:
        return None
    with pytest.MonkeyPatch.context() as patcher:
        # Undo any module stub an earlier test installed (see test_engine_contract.py).
        for name in ("yantrikdb", "yantrikdb._yantrikdb_rust"):
            patcher.delitem(sys.modules, name, raising=False)
        return embedded.EmbeddedYantrikDBClient(plugin[1].YantrikDBConfig(
            mode="embedded",
            db_path=str(tmp_path_factory.mktemp("strategies") / "store.db"),
            namespace=NAMESPACE,
        ))


_subjects = (f"Ada{n}" for n in itertools.count())


@pytest.fixture(params=["fake-engine", "real-engine"])
def fresh(request, provider_module, embedded_module):
    """Factory for a fresh `Store`. A strategy must never be tried against a
    conflict that an earlier strategy already closed."""
    if request.param == "fake-engine":
        return lambda: Store(provider_module, _fake_client(embedded_module))

    client = request.getfixturevalue("real_client")
    if client is None:
        pytest.skip("real yantrikdb engine not installed (CI: engine-contract job)")
    db = client._db
    if not hasattr(db, "attach_claims"):
        pytest.skip("this engine is too old to seed a conflict from claims")

    def _real():
        subject = next(_subjects)
        rids = [
            db.record_text(text, namespace=NAMESPACE, domain="work")
            for text in (
                f"{subject} prefers Vim as her editor.",
                f"{subject} prefers Emacs as her editor now.",
                f"{subject} deploys on Fridays.",
            )
        ]
        for rid, editor in zip(rids, ("Vim", "Emacs")):
            db.attach_claims(rid, [{
                "subject": subject, "relation": "prefers", "object": editor, "polarity": 1,
            }])
        db.scan_conflicts()
        open_now = db.get_conflicts(entity=subject, status="open")
        assert len(open_now) == 1, open_now
        return Store(provider_module, client, open_now[0]["conflict_id"], rids[2])

    return _real


# ---------------------------------------------------------------------------
# What the tool advertises
# ---------------------------------------------------------------------------

def test_schema_advertises_exactly_the_strategies_the_tool_accepts(provider_module):
    schema = provider_module.RESOLVE_CONFLICT_SCHEMA
    strategy = schema["parameters"]["properties"]["strategy"]

    assert sorted(strategy.get("enum") or []) == sorted(TOOL_STRATEGIES)
    for name in TOOL_STRATEGIES:
        assert f"'{name}'" in schema["description"], f"{name} is not described"
        assert name in strategy["description"]


# ---------------------------------------------------------------------------
# Every advertised strategy works
# ---------------------------------------------------------------------------

def test_every_advertised_strategy_closes_a_fresh_conflict(fresh):
    """The matrix from the issue: one fresh open conflict per strategy."""
    failed = {}
    for strategy in TOOL_STRATEGIES:
        store = fresh()
        args = {"resolution_note": "matrix"}
        if strategy == "keep_winner":
            args["winner_rid"] = store.rid_a
        if strategy == "merge":
            args["new_text"] = "She prefers Emacs."
        out = store.resolve(strategy, **args)
        if not out["ok"] or out.get("strategy") != strategy or store.status() == "open":
            failed[strategy] = (out.get("error") or out, store.status())

    assert failed == {}


@pytest.mark.parametrize("winner", ["memory_a", "memory_b"])
def test_keep_winner_keeps_the_named_memory_and_tombstones_the_other(fresh, winner):
    store = fresh()
    winner_rid = store.rid_a if winner == "memory_a" else store.rid_b

    out = store.resolve("keep_winner", winner_rid=winner_rid)

    assert out["ok"] is True, out
    expected = ("active", "tombstoned") if winner == "memory_a" else ("tombstoned", "active")
    assert store.records() == expected
    assert store.status() == "resolved"


def test_the_losing_side_of_a_resolved_conflict_is_no_longer_readable(fresh):
    """The trade-off of hiding tombstoned records: the engine tombstones a
    conflict's loser, so after keep_winner its text is gone from get_memory too.
    Before resolution both sides are active and readable. Read through the
    embedded client with the records' own namespace: this fixture's provider is
    scoped to its derived namespace, not to where the conflict was seeded."""
    store = fresh()
    if not hasattr(store.db, "get_memory"):
        pytest.skip("the fake engine has no rid point-read")
    client = store.provider._client
    get = lambda rid: client.get_memory(rid, allowed={NAMESPACE})  # noqa: E731
    assert "text" in get(store.rid_b)
    assert store.resolve("keep_winner", winner_rid=store.rid_a)["ok"] is True
    assert get(store.rid_b) == {"rid": store.rid_b, "consolidation_status": "tombstoned"}
    assert "text" in get(store.rid_a)


def test_keep_winner_refuses_a_rid_that_is_not_part_of_the_conflict(fresh):
    """Handed to the engine, a foreign winner_rid tombstones memory_a."""
    store = fresh()

    out = store.resolve("keep_winner", winner_rid=store.rid_other)

    assert out["ok"] is False
    assert "rejected the request" in out["error"], out["error"]
    assert store.rid_a in out["error"] and store.rid_b in out["error"]
    assert store.records() == ("active", "active")
    assert store.status() == "open"
    assert store.provider._failure_count == 0


def test_dismiss_closes_a_false_positive_and_touches_neither_memory(fresh):
    store = fresh()

    out = store.resolve("dismiss", resolution_note="not a contradiction")

    assert out["ok"] is True, out
    conflict = store.db.get_conflict(store.conflict_id)
    assert conflict["status"] == "dismissed"
    assert conflict["resolution_note"] == "not a contradiction"
    assert store.records() == ("active", "active")


def test_dismiss_does_not_report_success_when_nothing_was_dismissed(fresh):
    """The engine's dismiss_conflict returns nothing and is silent about a
    conflict that is already closed or does not exist; the tool must not be."""
    store = fresh()
    assert store.resolve("keep_both")["ok"] is True

    closed = store.resolve("dismiss")

    assert closed["ok"] is False
    assert "already resolved" in closed["error"], closed["error"]
    assert store.status() == "resolved"
    assert store.provider._failure_count == 0

    store.conflict_id = "no-such-conflict"
    missing = store.resolve("dismiss")

    assert missing["ok"] is False
    assert "not found" in missing["error"], missing["error"]
    assert store.provider._failure_count == 0


# ---------------------------------------------------------------------------
# A wrong name is the caller's mistake, not the backend's
# ---------------------------------------------------------------------------

def test_unknown_strategy_is_a_shaped_error_naming_the_tool_and_the_accepted_values(fresh):
    """`correct` is in the engine's own schema comment and rejected at runtime."""
    store = fresh()

    out = store.resolve("correct")

    assert out["ok"] is False and out["status"] == "failed"
    assert out["tool"] == TOOL
    assert "rejected the request" in out["error"], out["error"]
    assert "'correct'" in out["error"]
    for name in TOOL_STRATEGIES:
        assert name in out["error"], f"{name} missing from: {out['error']}"
    assert store.status() == "open"


def test_unknown_strategy_never_feeds_the_circuit_breaker(fresh):
    store = fresh()

    for _ in range(10):
        store.resolve("keep_winer", winner_rid=store.rid_a)

    assert store.provider._failure_count == 0
    assert store.provider._breaker_open() is False
    assert store.resolve("keep_both")["ok"] is True


def test_unknown_strategy_never_reaches_a_backend(provider_module):
    """Either backend: the name is checked before a client is called."""
    client = MagicMock()
    client.resolve_conflict.return_value = {"conflict_id": "c1", "strategy": "correct"}
    provider = provider_module.YantrikDBMemoryProvider()
    with patch.object(provider_module, "make_backend", return_value=client):
        provider.initialize("s1", agent_workspace="ws", agent_identity="coder", platform="cli")

    out = json.loads(provider.handle_tool_call(TOOL, {"conflict_id": "c1", "strategy": "correct"}))

    client.resolve_conflict.assert_not_called()
    assert out["ok"] is False and out["tool"] == TOOL


# ---------------------------------------------------------------------------
# The embedded client itself, without the provider in front
# ---------------------------------------------------------------------------

def _attempt(call):
    try:
        return call(), None
    except Exception as exc:  # the assertion is on what was raised
        return None, exc


def test_embedded_client_only_ever_sends_the_engine_its_own_vocabulary(embedded_module):
    sent = {}
    for strategy in TOOL_STRATEGIES:
        client = _fake_client(embedded_module)
        _attempt(lambda c=client, s=strategy: c.resolve_conflict(
            "c1", strategy=s, winner_rid="rid-b", new_text="merged", resolution_note="why",
        ))
        sent[strategy] = client._db.calls

    assert sent == {
        "keep_winner": [("resolve_conflict", "keep_b")],
        "keep_a": [("resolve_conflict", "keep_a")],
        "keep_b": [("resolve_conflict", "keep_b")],
        "merge": [("resolve_conflict", "merge")],
        "keep_both": [("resolve_conflict", "keep_both")],
        "dismiss": [("dismiss_conflict", "why")],
    }


def test_embedded_client_answers_in_the_callers_vocabulary(embedded_module):
    client = _fake_client(embedded_module)

    out, error = _attempt(
        lambda: client.resolve_conflict("c1", strategy="keep_winner", winner_rid="rid-a")
    )

    assert error is None, error
    assert out == {"conflict_id": "c1", "strategy": "keep_winner"}


def test_embedded_client_raises_a_typed_client_error_before_calling_the_engine(
    embedded_module, client_module,
):
    client = _fake_client(embedded_module)

    _, error = _attempt(lambda: client.resolve_conflict("c1", strategy="correct"))

    assert isinstance(error, client_module.YantrikDBClientError), repr(error)
    for name in TOOL_STRATEGIES:
        assert name in str(error)
    assert client._db.calls == []
