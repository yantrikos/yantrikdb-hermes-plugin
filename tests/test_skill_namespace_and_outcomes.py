"""Skill namespace and outcome-aware ordering (PR #115).

Two contracts are pinned here, both about *reachability*:

1. **Where a skill lives.** A skill written to a namespace the host never
   queries is a skill that does not exist for that host. The default stays
   ``skill_substrate``; a configured namespace must be used for writing *and*
   searching, and it must not leak into another client's read path.

2. **What recorded outcomes are allowed to change.** Outcomes may decide a
   near-tie; they may not lift an unsuitable skill over a clearly better match.
   Phases are not additive — one success recorded as ``execution``,
   ``outcome`` and ``later_confirmation`` is still one success.

Run against a mocked engine class (see ``mock_engine_class``); the real
engine's own behaviour is covered by the contract job.
"""

from __future__ import annotations

import sys
import types
from unittest.mock import MagicMock

import pytest

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(autouse=True)
def _no_embedder_file(monkeypatch):
    """Production sets YANTRIKDB_EMBEDDER_FILE; the suite must not inherit it."""
    monkeypatch.delenv("YANTRIKDB_EMBEDDER_FILE", raising=False)


@pytest.fixture
def embedded_module(plugin):
    return sys.modules[plugin[0].__name__ + ".embedded"]


@pytest.fixture
def mock_engine_class(embedded_module, monkeypatch):
    """A MagicMock standing in for ``yantrikdb._yantrikdb_rust.YantrikDB``."""
    fake_engine_module = types.ModuleType("yantrikdb")
    fake_rust_module = types.ModuleType("yantrikdb._yantrikdb_rust")
    cls = MagicMock(name="YantrikDB")
    cls.return_value.has_embedder.return_value = True
    cls.with_default.return_value.has_embedder.return_value = True
    fake_rust_module.YantrikDB = cls
    monkeypatch.setitem(sys.modules, "yantrikdb", fake_engine_module)
    monkeypatch.setitem(sys.modules, "yantrikdb._yantrikdb_rust", fake_rust_module)
    return cls


@pytest.fixture
def make_config(client_module):
    def _build(**overrides):
        defaults = dict(
            mode="embedded",
            db_path="/tmp/test-skill-ns.db",
            namespace="hermes-test",
            embedder_name="",
            embedder_class="",
            embedder_model2vec="",
            embedder_huggingface="",
            embedding_dim=0,
        )
        defaults.update(overrides)
        return client_module.YantrikDBConfig(**defaults)
    return _build


BODY = (
    "When a conflict report contradicts a stored preference, check the claims "
    "table before believing the detector. A conflict without claims is a "
    "statement about the fixture, not about the engine."
)


class _FakeStore:
    """One engine, many clients: the store remembers the namespace of each row.

    Used for the isolation cases, where the question is not "was the argument
    passed" but "can a client actually see another namespace's record".
    """

    def __init__(self) -> None:
        self.rows: list[dict] = []
        self.calls: list[tuple[str, dict]] = []

    def has_embedder(self) -> bool:
        return True

    def record_text(self, body, *, namespace=None, metadata=None, **kw):
        self.calls.append(("record_text", {"namespace": namespace}))
        self.rows.append({
            "rid": f"rid-{len(self.rows) + 1}",
            "text": body,
            "score": 0.5,
            "namespace": namespace,
            "metadata": metadata or {},
        })
        return f"rid-{len(self.rows)}"

    def recall_text(self, query, *, top_k=10, namespace=None, **kw):
        self.calls.append(("recall_text", {"namespace": namespace}))
        return [dict(r) for r in self.rows if r["namespace"] == namespace][:top_k]

    def recall(self, query=None, *, top_k=10, namespace=None, **kw):
        self.calls.append(("recall", {"namespace": namespace, "query": query}))
        if namespace == "outcome_substrate":
            return []
        return [dict(r) for r in self.rows if r["namespace"] == namespace][:top_k]


def _client(embedded_module, mock_engine_class, make_config, **cfg):
    """Build a real EmbeddedYantrikDBClient against the mocked engine class."""
    client = embedded_module.EmbeddedYantrikDBClient(make_config(**cfg))
    return client, mock_engine_class.with_default.return_value


def _hit(skill_id: str, score: float, ns: str = "skill_substrate") -> dict:
    return {
        "rid": f"rid-{skill_id}",
        "text": f"body of {skill_id}",
        "score": score,
        "_ns": ns,
        "metadata": {"record_type": "skill", "skill_id": skill_id},
    }


def _wire_hits(engine, hits: list[dict]) -> None:
    """recall_text answers with the hits whose _ns matches the requested namespace."""
    rows = [{k: v for k, v in h.items() if k != "_ns"} for h in hits]
    by_ns: dict[str, list[dict]] = {}
    for h, row in zip(hits, rows):
        by_ns.setdefault(h["_ns"], []).append(row)
    engine.recall_text.side_effect = lambda query, top_k=10, namespace=None, **kw: list(
        by_ns.get(namespace, [])
    )


def _wire_outcomes(engine, outcomes: dict[str, list[dict]], *, exact: bool = True) -> None:
    """Answer the outcome aggregate's query.

    ``exact=True`` wires the engine's structural query (`list_records`), the
    preferred path. ``exact=False`` removes it, leaving the per-skill recall
    fallback that an older engine forces.
    """
    rows = [
        {"rid": f"o-{sid}-{i}", "metadata": {"record_type": "skill_outcome", "skill_id": sid, **ev}}
        for sid, events in outcomes.items()
        for i, ev in enumerate(events)
    ]
    if exact:
        engine.list_records.side_effect = lambda **kw: {"records": list(rows), "next_cursor": None}
    else:
        engine.list_records.side_effect = AttributeError("engine has no list_records")

        def _recall(query=None, top_k=10, namespace=None, **kw):
            if namespace != "outcome_substrate":
                return []
            return [r for r in rows if r["metadata"]["skill_id"] == query]

        engine.recall.side_effect = _recall



# ---------------------------------------------------------------------------
# 1. Where a skill lives
# ---------------------------------------------------------------------------

class TestSkillNamespace:
    def test_default_writes_skills_to_the_shared_substrate(
        self, embedded_module, mock_engine_class, make_config,
    ):
        client, engine = _client(embedded_module, mock_engine_class, make_config)
        client.skill_define(
            skill_id="memory.conflict_check", body=BODY,
            skill_type="procedure", applies_to=["memory"],
            on_conflict="replace",
        )
        assert engine.record_text.call_args.kwargs["namespace"] == "skill_substrate"

    def test_configured_namespace_is_used_for_both_write_and_search(
        self, embedded_module, mock_engine_class, make_config,
    ):
        client, engine = _client(
            embedded_module, mock_engine_class, make_config,
            skill_namespace="vela:skills",
        )
        client.skill_define(
            skill_id="memory.conflict_check", body=BODY,
            skill_type="procedure", applies_to=["memory"],
            on_conflict="replace",
        )
        assert engine.record_text.call_args.kwargs["namespace"] == "vela:skills"

        engine.recall_text.return_value = [_hit("memory.conflict_check", 0.9, ns="vela:skills")]
        client.skill_search("conflict report")
        assert engine.recall_text.call_args.kwargs["namespace"] == "vela:skills"

    def test_a_foreign_namespace_does_not_see_the_skill(
        self, embedded_module, mock_engine_class, make_config, monkeypatch,
    ):
        """Two clients on one store: what A writes, B must not find.

        The engine mock is replaced by a shared store so the assertion is about
        visibility, not about the argument that was passed.
        """
        store = _FakeStore()
        cls = mock_engine_class
        cls.with_default.return_value = store

        writer, _ = _client(
            embedded_module, cls, make_config, skill_namespace="vela:skills",
        )
        writer.skill_define(
            skill_id="memory.conflict_check", body=BODY,
            skill_type="procedure", applies_to=["memory"],
            on_conflict="replace",
        )

        reader, _ = _client(
            embedded_module, cls, make_config, skill_namespace="other:skills",
        )
        out = reader.skill_search("conflict report")

        assert out["total"] == 0, "a skill in another namespace must not be visible"

        same, _ = _client(
            embedded_module, cls, make_config, skill_namespace="vela:skills",
        )
        out = same.skill_search("conflict report")
        assert out["total"] == 1

    def test_on_conflict_reject_looks_in_the_configured_namespace(
        self, embedded_module, mock_engine_class, make_config,
    ):
        client, engine = _client(
            embedded_module, mock_engine_class, make_config,
            skill_namespace="vela:skills",
        )
        engine.recall.return_value = []
        client.skill_define(
            skill_id="memory.conflict_check", body=BODY,
            skill_type="procedure", applies_to=["memory"],
            on_conflict="reject",
        )
        assert engine.recall.call_args.kwargs["namespace"] == "vela:skills"


# ---------------------------------------------------------------------------
# 2. What outcomes may change
# ---------------------------------------------------------------------------

class TestOutcomeStats:
    def test_the_strongest_phase_decides_not_the_sum(
        self, embedded_module, mock_engine_class, make_config,
    ):
        """One success recorded in three phases is one success, not three."""
        client, engine = _client(embedded_module, mock_engine_class, make_config)
        _wire_outcomes(engine, {"skill.a": [
            {"phase": "execution", "succeeded": False},
            {"phase": "execution", "succeeded": False},
            {"phase": "outcome", "succeeded": True},
            {"phase": "outcome", "succeeded": True},
            {"phase": "outcome", "succeeded": True},
        ]})

        stats, _ = client._skill_outcome_stats({"skill.a"})

        assert stats["skill.a"]["phase"] == "outcome"
        assert stats["skill.a"]["n"] == 3
        assert stats["skill.a"]["success_rate"] == 1.0
        # Every phase stays visible for audit.
        assert stats["skill.a"]["by_phase"]["execution"] == {"n": 2, "ok": 0}

    def test_later_confirmation_outranks_outcome(
        self, embedded_module, mock_engine_class, make_config,
    ):
        client, engine = _client(embedded_module, mock_engine_class, make_config)
        _wire_outcomes(engine, {"skill.a": [
            {"phase": "outcome", "succeeded": False},
            {"phase": "later_confirmation", "succeeded": True},
        ]})

        stats, _ = client._skill_outcome_stats({"skill.a"})

        assert stats["skill.a"]["phase"] == "later_confirmation"
        assert stats["skill.a"]["success_rate"] == 1.0


class TestOutcomeReRank:
    def test_weight_zero_restores_relevance_order(
        self, embedded_module, mock_engine_class, make_config,
    ):
        client, engine = _client(
            embedded_module, mock_engine_class, make_config, skill_outcome_weight=0.0,
        )
        _wire_hits(engine, [_hit("skill.a", 0.900), _hit("skill.b", 0.899)])
        _wire_outcomes(engine, {"skill.b": [{"phase": "outcome", "succeeded": True}] * 3})

        out = client.skill_search("deploy")

        assert [s["rid"] for s in out["skills"]] == ["rid-skill.a", "rid-skill.b"]

    def test_a_near_tie_is_decided_by_history(
        self, embedded_module, mock_engine_class, make_config,
    ):
        client, engine = _client(embedded_module, mock_engine_class, make_config)
        _wire_hits(engine, [_hit("skill.a", 0.900), _hit("skill.b", 0.899)])
        _wire_outcomes(engine, {"skill.b": [{"phase": "outcome", "succeeded": True}] * 3})

        out = client.skill_search("deploy")

        assert [s["rid"] for s in out["skills"]] == ["rid-skill.b", "rid-skill.a"]

    def test_a_clear_gap_is_not_overturned(
        self, embedded_module, mock_engine_class, make_config,
    ):
        """0.33 relevance gap vs. the maximum swing (2 * weight = 0.30)."""
        client, engine = _client(embedded_module, mock_engine_class, make_config)
        _wire_hits(engine, [_hit("skill.a", 0.900), _hit("skill.b", 0.570)])
        _wire_outcomes(engine, {"skill.b": [{"phase": "outcome", "succeeded": True}] * 3})

        out = client.skill_search("deploy")

        assert [s["rid"] for s in out["skills"]] == ["rid-skill.a", "rid-skill.b"]

    def test_the_weight_is_bounded_even_with_a_long_history(
        self, embedded_module, mock_engine_class, make_config,
    ):
        """Confidence saturates at n=3, so a 100-run history cannot swing further."""
        client, engine = _client(embedded_module, mock_engine_class, make_config)
        _wire_hits(engine, [_hit("skill.a", 0.900), _hit("skill.b", 0.749)])
        _wire_outcomes(engine, {"skill.b": [{"phase": "outcome", "succeeded": True}] * 100})

        out = client.skill_search("deploy")

        assert [s["rid"] for s in out["skills"]] == ["rid-skill.a", "rid-skill.b"]

    def test_outcomes_are_reported_per_skill(
        self, embedded_module, mock_engine_class, make_config,
    ):
        client, engine = _client(embedded_module, mock_engine_class, make_config)
        _wire_hits(engine, [_hit("skill.a", 0.900)])
        _wire_outcomes(engine, {"skill.a": [{"phase": "outcome", "succeeded": True}]})

        out = client.skill_search("deploy")

        assert out["skills"][0]["outcomes"]["n"] == 1
        assert out["skills"][0]["outcomes"]["success_rate"] == 1.0


# ---------------------------------------------------------------------------
# 3. The cost of the re-rank
# ---------------------------------------------------------------------------

class TestOutcomeQueryCost:
    def test_outcomes_are_enumerated_once_not_once_per_skill(
        self, embedded_module, mock_engine_class, make_config,
    ):
        """Three skills, one structural query — the N+1 is gone, not moved.

        A shared semantic recall would still return a ranked sample; the
        structural query is exact and its cost does not grow with the result
        count of the search.
        """
        client, engine = _client(embedded_module, mock_engine_class, make_config)
        _wire_hits(engine, [
            _hit("skill.a", 0.9), _hit("skill.b", 0.8), _hit("skill.c", 0.7),
        ])
        _wire_outcomes(engine, {})

        client.skill_search("deploy")

        assert engine.list_records.call_count == 1
        outcome_recalls = [
            c for c in engine.recall.call_args_list
            if c.kwargs.get("namespace") == "outcome_substrate"
        ]
        assert outcome_recalls == []

    def test_the_enumeration_is_scoped_by_domain_and_namespace(
        self, embedded_module, mock_engine_class, make_config,
    ):
        client, engine = _client(embedded_module, mock_engine_class, make_config)
        _wire_hits(engine, [_hit("skill.a", 0.9)])
        _wire_outcomes(engine, {})

        client.skill_search("deploy")

        kwargs = engine.list_records.call_args.kwargs
        assert kwargs["namespace"] == "outcome_substrate"
        assert kwargs["domain"] == "skill_outcome"

    def test_pagination_follows_the_cursor(
        self, embedded_module, mock_engine_class, make_config,
    ):
        client, engine = _client(embedded_module, mock_engine_class, make_config)
        _wire_hits(engine, [_hit("skill.a", 0.9)])
        pages = [
            {"records": [{"metadata": {"record_type": "skill_outcome",
                                      "skill_id": "skill.a",
                                      "phase": "outcome", "succeeded": True}}],
             "next_cursor": "rid-page-1"},
            {"records": [], "next_cursor": None},
        ]
        engine.list_records.side_effect = lambda **kw: pages.pop(0)

        stats, _ = client._skill_outcome_stats({"skill.a"})

        assert stats["skill.a"]["n"] == 1
        assert engine.list_records.call_count == 2
        assert engine.list_records.call_args_list[1].kwargs["since_rid"] == "rid-page-1"

    def test_the_scan_is_capped_at_ten_pages(
        self, embedded_module, mock_engine_class, make_config,
    ):
        """A cursor that never ends must not make the aggregate unbounded."""
        client, engine = _client(embedded_module, mock_engine_class, make_config)
        _wire_hits(engine, [_hit("skill.a", 0.9)])
        engine.list_records.side_effect = lambda **kw: {
            "records": [{"metadata": {"record_type": "skill_outcome",
                                      "skill_id": "skill.a", "succeeded": True}}],
            "next_cursor": "always-more",
        }

        client.skill_search("deploy")

        assert engine.list_records.call_count == 10

    def test_the_fallback_stays_per_skill_and_sampled(
        self, embedded_module, mock_engine_class, make_config,
    ):
        """On an engine without list_records the cost and the sampling are named."""
        client, engine = _client(embedded_module, mock_engine_class, make_config)
        _wire_hits(engine, [
            _hit("skill.a", 0.9), _hit("skill.b", 0.8), _hit("skill.c", 0.7),
        ])
        _wire_outcomes(engine, {}, exact=False)

        client.skill_search("deploy")

        outcome_calls = [
            c for c in engine.recall.call_args_list
            if c.kwargs.get("namespace") == "outcome_substrate"
        ]
        assert len(outcome_calls) == 3
        assert all(c.kwargs["top_k"] == 25 for c in outcome_calls)



# ---------------------------------------------------------------------------
# 4. Both settings are reachable from a Hermes operator's environment
# ---------------------------------------------------------------------------

class TestFromEnv:
    def test_skill_namespace_is_read(self, client_module, monkeypatch):
        monkeypatch.setenv("YANTRIKDB_SKILL_NAMESPACE", "vela:skills")
        assert client_module.YantrikDBConfig.from_env().skill_namespace == "vela:skills"

    def test_skill_namespace_defaults_to_none(self, client_module, monkeypatch):
        monkeypatch.delenv("YANTRIKDB_SKILL_NAMESPACE", raising=False)
        assert client_module.YantrikDBConfig.from_env().skill_namespace is None

    def test_a_namespace_with_whitespace_is_treated_as_a_typo(
        self, client_module, monkeypatch,
    ):
        monkeypatch.setenv("YANTRIKDB_SKILL_NAMESPACE", "vela skills")
        assert client_module.YantrikDBConfig.from_env().skill_namespace is None

    def test_outcome_weight_is_read(self, client_module, monkeypatch):
        monkeypatch.setenv("YANTRIKDB_SKILL_OUTCOME_WEIGHT", "0.0")
        assert client_module.YantrikDBConfig.from_env().skill_outcome_weight == 0.0

    def test_outcome_weight_defaults_to_0_15(self, client_module, monkeypatch):
        monkeypatch.delenv("YANTRIKDB_SKILL_OUTCOME_WEIGHT", raising=False)
        assert client_module.YantrikDBConfig.from_env().skill_outcome_weight == 0.15

    def test_an_out_of_range_weight_falls_back(self, client_module, monkeypatch):
        monkeypatch.setenv("YANTRIKDB_SKILL_OUTCOME_WEIGHT", "5")
        assert client_module.YantrikDBConfig.from_env().skill_outcome_weight == 0.15

    def test_a_non_numeric_weight_falls_back(self, client_module, monkeypatch):
        monkeypatch.setenv("YANTRIKDB_SKILL_OUTCOME_WEIGHT", "high")
        assert client_module.YantrikDBConfig.from_env().skill_outcome_weight == 0.15

    def test_direct_construction_is_validated_too(self, client_module):
        """The rule lives in __post_init__, so code-built configs obey it as well."""
        assert client_module.YantrikDBConfig(skill_outcome_weight=5).skill_outcome_weight == 0.15
        assert client_module.YantrikDBConfig(skill_outcome_weight=-1).skill_outcome_weight == 0.15
        assert client_module.YantrikDBConfig(skill_outcome_weight="0.3").skill_outcome_weight == 0.3
        assert client_module.YantrikDBConfig(skill_namespace="  ").skill_namespace is None
        assert client_module.YantrikDBConfig(skill_namespace="v1 ").skill_namespace == "v1"


# ---------------------------------------------------------------------------
# 5. A partial read must be visible, not inferred
# ---------------------------------------------------------------------------

def _out_row(skill_id: str, phase: str = "outcome", ok: bool = True) -> dict:
    return {"metadata": {"record_type": "skill_outcome", "skill_id": skill_id,
                         "phase": phase, "succeeded": ok}}


def _wire_ordered_window(engine, rows: list[dict]) -> None:
    """list_records honouring limit + keyset cursor over a fixed order.

    `rows` is the order the engine would return: newest first for the plugin's
    `order="desc"`.
    """
    def _list_records(limit=50, order="desc", since_rid=None, **kw):
        start = 0 if not since_rid else int(str(since_rid).rsplit("-", 1)[-1])
        page = list(rows[start:start + limit])
        nxt = f"c-{start + limit}" if start + limit < len(rows) else None
        return {"records": page, "next_cursor": nxt}

    engine.list_records.side_effect = _list_records


class TestIncompleteScan:
    def test_a_busy_skill_can_push_another_out_of_the_window(
        self, embedded_module, mock_engine_class, make_config,
    ):
        """Reproducer for the >2000 displacement.

        2,000 records for a noisy skill and 100 for a quiet one, newest first:
        the 10-page window holds exactly the noisy history, so the quiet skill
        arrives at the ranking with no outcomes at all — indistinguishable from
        a skill nobody ever applied. Before this change that was silent.
        """
        client, engine = _client(embedded_module, mock_engine_class, make_config)
        _wire_hits(engine, [_hit("noisy", 0.900), _hit("quiet", 0.899)])
        _wire_ordered_window(engine, [_out_row("noisy")] * 2_000 + [_out_row("quiet")] * 100)

        out = client.skill_search("deploy")

        by_rid = {s["rid"]: s for s in out["skills"]}
        assert by_rid["rid-noisy"]["outcomes"]["n"] >= 1
        assert by_rid["rid-quiet"].get("outcomes") is None, (
            "the quiet skill's history fell outside the window"
        )
        # ... and the caller can see why.
        assert out["outcome_scan"]["capped"] is True
        assert out["outcome_scan"]["complete"] is False

    def test_the_scan_reports_what_it_actually_read(
        self, embedded_module, mock_engine_class, make_config,
    ):
        client, engine = _client(embedded_module, mock_engine_class, make_config)
        _wire_hits(engine, [_hit("skill.a", 0.9)])
        _wire_ordered_window(engine, [_out_row("skill.a")] * 2_001)

        out = client.skill_search("deploy")

        scan = out["outcome_scan"]
        assert scan["mode"] == "structural"
        assert scan["scanned"] == 2_000
        assert scan["capped"] is True

    def test_a_complete_read_is_reported_as_complete(
        self, embedded_module, mock_engine_class, make_config,
    ):
        client, engine = _client(embedded_module, mock_engine_class, make_config)
        _wire_hits(engine, [_hit("skill.a", 0.9)])
        _wire_ordered_window(engine, [_out_row("skill.a")] * 5)

        scan = client.skill_search("deploy")["outcome_scan"]

        assert scan["complete"] is True
        assert scan["capped"] is False
        assert scan["scanned"] == 5

    def test_a_runtime_error_does_not_fall_back_silently(
        self, embedded_module, mock_engine_class, make_config,
    ):
        """A broken read is not a missing API, and it is not an empty history.

        It must not be papered over with the sampled recall: the caller keeps
        relevance order and sees why.
        """
        client, engine = _client(embedded_module, mock_engine_class, make_config)
        _wire_hits(engine, [_hit("skill.a", 0.900), _hit("skill.b", 0.899)])
        engine.list_records.side_effect = RuntimeError("database is locked")

        out = client.skill_search("deploy")

        assert out["outcome_scan"]["mode"] == "unavailable"
        assert "database is locked" in out["outcome_scan"]["error"]
        assert out["outcome_scan"]["complete"] is False
        # No re-rank on an unreadable aggregate.
        assert [s["rid"] for s in out["skills"]] == ["rid-skill.a", "rid-skill.b"]
        assert "outcomes" not in out["skills"][0]

    def test_a_missing_api_is_distinguishable_from_a_failure(
        self, embedded_module, mock_engine_class, make_config,
    ):
        client, engine = _client(embedded_module, mock_engine_class, make_config)
        _wire_hits(engine, [_hit("skill.a", 0.9)])
        _wire_outcomes(engine, {"skill.a": [{"phase": "outcome", "succeeded": True}]},
                       exact=False)

        scan = client.skill_search("deploy")["outcome_scan"]

        assert scan["mode"] == "per_skill_recall"
        assert scan["error"] is not None  # the TypeError that led here, named
        assert scan["complete"] is False


