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

import json
import sys
import types
from unittest.mock import MagicMock, patch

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

    def record_text(self, body, *, namespace=None, metadata=None, domain=None, **kw):
        self.calls.append(("record_text", {"namespace": namespace}))
        self.rows.append({
            "rid": f"rid-{len(self.rows) + 1:04d}",
            "text": body,
            "score": 0.5,
            "namespace": namespace,
            "domain": domain,
            "metadata": metadata or {},
        })
        return f"rid-{len(self.rows):04d}"

    def list_records(self, *, namespace=None, domain=None, limit=50, order="desc",
                     since_rid=None, **kw):
        """The engine's structural query, over the same rows."""
        self.calls.append(("list_records", {"namespace": namespace, "domain": domain}))
        matched = [r for r in self.rows
                   if r["namespace"] == namespace
                   and (domain is None or r.get("domain") == domain)]
        if order == "desc":
            matched = list(reversed(matched))
        if since_rid:
            ids = [r["rid"] for r in matched]
            matched = matched[ids.index(since_rid) + 1:] if since_rid in ids else matched
        page = matched[:limit]
        return {"records": [dict(r) for r in page],
                "next_cursor": page[-1]["rid"] if len(page) == limit else None,
                "limit": limit}

    def recall_text(self, query, *, top_k=10, namespace=None, **kw):
        self.calls.append(("recall_text", {"namespace": namespace}))
        return [dict(r) for r in self.rows if r["namespace"] == namespace][:top_k]

    def recall(self, query=None, *, top_k=10, namespace=None, **kw):
        self.calls.append(("recall", {"namespace": namespace, "query": query}))
        if namespace == "outcome_substrate":
            # Deliberately unfiltered by skill namespace: that is the store's
            # shape today, and the point of the isolation test.
            return [dict(r) for r in self.rows
                    if r["namespace"] == "outcome_substrate"
                    and r.get("metadata", {}).get("skill_id") == query][:top_k]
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
        # A genuinely absent method, not one that raises: the plugin decides
        # "missing API" from `getattr`, never from an exception.
        engine.list_records = None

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

        # 10 pages plus the one-row probe that decides whether more exists.
        assert engine.list_records.call_count == 11

    def test_a_disabled_rank_does_not_pay_for_the_scan(
        self, embedded_module, mock_engine_class, make_config,
    ):
        """weight 0.0 means the enumeration is never started.

        The scan is the expensive part of a search; a rank that is switched off
        cannot use it, so paying for it every turn would be pure cost.
        """
        client, engine = _client(
            embedded_module, mock_engine_class, make_config, skill_outcome_weight=0.0,
        )
        _wire_hits(engine, [_hit("skill.a", 0.9), _hit("skill.b", 0.8)])

        out = client.skill_search("deploy")

        assert engine.list_records.call_count == 0
        assert out["outcome_scan"] == {"mode": "disabled", "complete": True,
                                       "scanned": 0, "capped": False, "error": None}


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
        # The engine hands back a cursor whenever the page is FULL, not only
        # when more exists — that is why "exactly 2,000" needs a probe.
        nxt = f"c-{start + limit}" if len(page) == limit else None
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

    def test_a_backend_without_list_records_is_unavailable_not_sampled(
        self, embedded_module, mock_engine_class, make_config,
    ):
        """No exact read means no aggregate — never a sample standing in for it."""
        client, engine = _client(embedded_module, mock_engine_class, make_config)
        _wire_hits(engine, [_hit("skill.a", 0.900), _hit("skill.b", 0.899)])
        engine.list_records = None

        out = client.skill_search("deploy")

        assert out["outcome_scan"]["mode"] == "unavailable"
        assert out["outcome_scan"]["complete"] is False
        assert "list_records" in out["outcome_scan"]["error"]
        assert [s["rid"] for s in out["skills"]] == ["rid-skill.a", "rid-skill.b"]




# ---------------------------------------------------------------------------
# 6. The four invariants the maintainer named
# ---------------------------------------------------------------------------

class TestConfigOverlay:
    """A JSON override must not reach a value the constructor would reject."""

    def test_a_json_override_cannot_bypass_the_bound(self, client_module, tmp_path):
        (tmp_path / "yantrikdb.json").write_text('{"skill_outcome_weight": 5.0}', encoding="utf-8")
        cfg = client_module.YantrikDBConfig.load(hermes_home=tmp_path)
        assert cfg.skill_outcome_weight == 0.15

    def test_a_json_override_of_zero_still_disables(self, client_module, tmp_path):
        (tmp_path / "yantrikdb.json").write_text('{"skill_outcome_weight": 0.0}', encoding="utf-8")
        cfg = client_module.YantrikDBConfig.load(hermes_home=tmp_path)
        assert cfg.skill_outcome_weight == 0.0

    def test_a_json_namespace_with_whitespace_is_rejected_too(self, client_module, tmp_path):
        (tmp_path / "yantrikdb.json").write_text('{"skill_namespace": "vela skills"}', encoding="utf-8")
        assert client_module.YantrikDBConfig.load(hermes_home=tmp_path).skill_namespace is None


class TestErrorClassification:
    def test_a_type_error_from_a_present_method_is_a_failure(
        self, embedded_module, mock_engine_class, make_config,
    ):
        """A wrong call shape is this plugin's bug, not an old engine.

        Treating it as "missing API" sent the caller to a sampled answer that
        looked authoritative.
        """
        client, engine = _client(embedded_module, mock_engine_class, make_config)
        _wire_hits(engine, [_hit("skill.a", 0.9)])
        engine.list_records.side_effect = TypeError(
            "list_records() got an unexpected keyword argument 'domain'"
        )

        scan = client.skill_search("deploy")["outcome_scan"]

        assert scan["mode"] == "unavailable"
        assert "unexpected keyword" in scan["error"]

    def test_an_attribute_error_from_a_present_method_is_a_failure_too(
        self, embedded_module, mock_engine_class, make_config,
    ):
        client, engine = _client(embedded_module, mock_engine_class, make_config)
        _wire_hits(engine, [_hit("skill.a", 0.9)])
        engine.list_records.side_effect = AttributeError("'YantrikDB' object has no attribute 'records'")

        assert client.skill_search("deploy")["outcome_scan"]["mode"] == "unavailable"


class TestCappedRanking:
    def test_a_capped_read_does_not_reorder(
        self, embedded_module, mock_engine_class, make_config,
    ):
        """A decisive outcome inside the window, a capped scan, no reorder.

        The point is that the guard has teeth: skill.b's three successes *are*
        visible (rows 0-2), so without the cap guard the near-tie would flip.
        Removing the guard must therefore turn this test red.
        """
        client, engine = _client(embedded_module, mock_engine_class, make_config)
        _wire_hits(engine, [_hit("skill.a", 0.900), _hit("skill.b", 0.899)])
        rows = [_out_row("skill.b")] * 3 + [_out_row("noisy")] * 1_998
        _wire_ordered_window(engine, rows)

        out = client.skill_search("deploy")

        assert out["outcome_scan"]["capped"] is True
        by_rid = {s["rid"]: s for s in out["skills"]}
        assert by_rid["rid-skill.b"]["outcomes"]["n"] == 3, "the evidence is inside the window"
        assert [s["rid"] for s in out["skills"]] == ["rid-skill.a", "rid-skill.b"]

    def test_a_capped_read_still_reports_but_does_not_rank(
        self, embedded_module, mock_engine_class, make_config,
    ):
        client, engine = _client(embedded_module, mock_engine_class, make_config)
        _wire_hits(engine, [_hit("skill.a", 0.900), _hit("skill.b", 0.899)])
        _wire_ordered_window(engine, [_out_row("skill.b")] * 3 + [_out_row("noisy")] * 1_998)

        out = client.skill_search("deploy")

        assert out["outcome_scan"]["complete"] is False
        assert out["skills"][1]["outcomes"]["success_rate"] == 1.0


class TestConfidenceDamping:
    """The boost is `weight * (rate - 0.5) * 2 * min(n/3, 1)` — n matters."""

    def _run(self, embedded_module, mock_engine_class, make_config, successes: int):
        client, engine = _client(embedded_module, mock_engine_class, make_config)
        _wire_hits(engine, [_hit("skill.a", 0.900), _hit("skill.b", 0.780)])
        _wire_ordered_window(engine, [_out_row("skill.b")] * successes)
        out = client.skill_search("deploy")
        return [s["rid"] for s in out["skills"]]

    def test_one_success_cannot_overturn_a_0_12_gap(
        self, embedded_module, mock_engine_class, make_config,
    ):
        # +0.05 at n=1: 0.780 -> 0.830, still behind 0.900.
        assert self._run(embedded_module, mock_engine_class, make_config, 1) == \
            ["rid-skill.a", "rid-skill.b"]

    def test_two_successes_cannot_overturn_it_either(
        self, embedded_module, mock_engine_class, make_config,
    ):
        # +0.10 at n=2: 0.880, still behind.
        assert self._run(embedded_module, mock_engine_class, make_config, 2) == \
            ["rid-skill.a", "rid-skill.b"]

    def test_three_successes_reach_full_weight(
        self, embedded_module, mock_engine_class, make_config,
    ):
        # +0.15 at n>=3: 0.930, ahead.
        assert self._run(embedded_module, mock_engine_class, make_config, 3) == \
            ["rid-skill.b", "rid-skill.a"]


class TestExactlyFullWindow:
    def test_exactly_2000_is_complete_not_capped(
        self, embedded_module, mock_engine_class, make_config,
    ):
        """A full last page with a cursor is not yet evidence of more."""
        client, engine = _client(embedded_module, mock_engine_class, make_config)
        _wire_hits(engine, [_hit("skill.a", 0.9)])
        _wire_ordered_window(engine, [_out_row("skill.a")] * 2_000)

        scan = client.skill_search("deploy")["outcome_scan"]

        assert scan["scanned"] == 2_000
        assert scan["capped"] is False
        assert scan["complete"] is True

    def test_2001_is_capped(
        self, embedded_module, mock_engine_class, make_config,
    ):
        client, engine = _client(embedded_module, mock_engine_class, make_config)
        _wire_hits(engine, [_hit("skill.a", 0.9)])
        _wire_ordered_window(engine, [_out_row("skill.a")] * 2_001)

        scan = client.skill_search("deploy")["outcome_scan"]

        assert scan["scanned"] == 2_000
        assert scan["capped"] is True
        assert scan["complete"] is False

    def test_the_cap_is_logged_once_per_process(
        self, embedded_module, mock_engine_class, make_config, caplog,
    ):
        client, engine = _client(embedded_module, mock_engine_class, make_config)
        _wire_hits(engine, [_hit("skill.a", 0.9)])
        _wire_ordered_window(engine, [_out_row("skill.a")] * 2_001)

        with caplog.at_level("WARNING"):
            client.skill_search("deploy")
            client.skill_search("deploy")
            client.skill_search("deploy")

        cap_logs = [r for r in caplog.records if "page cap reached" in r.getMessage()]
        assert len(cap_logs) == 1, f"expected one cap warning across three searches, got {len(cap_logs)}"


class TestLegacyOutcomeAttribution:
    def test_a_default_client_ignores_outcomes_from_a_configured_namespace(
        self, embedded_module, mock_engine_class, make_config,
    ):
        """The legacy rule (no namespace field -> count) must not swallow
        records that *do* carry one. This separates the two branches of the
        filter: dropping the explicit-namespace comparison keeps this test red.
        """
        client, engine = _client(embedded_module, mock_engine_class, make_config)
        _wire_hits(engine, [_hit("skill.a", 0.899)])
        foreign = {"metadata": {"record_type": "skill_outcome", "skill_id": "skill.a",
                                "skill_namespace": "vela:skills",
                                "phase": "outcome", "succeeded": True}}
        _wire_ordered_window(engine, [foreign] * 3)

        out = client.skill_search("deploy")

        assert "outcomes" not in out["skills"][0], (
            "a record that names another skill namespace was counted as this host's"
        )

    def test_a_default_client_counts_legacy_records_without_a_namespace(
        self, embedded_module, mock_engine_class, make_config,
    ):
        """Records written before the field existed stay attributable on the
        default namespace — otherwise every existing store would lose its history."""
        client, engine = _client(embedded_module, mock_engine_class, make_config)
        _wire_hits(engine, [_hit("skill.a", 0.899)])
        _wire_ordered_window(engine, [_out_row("skill.a")] * 3)

        out = client.skill_search("deploy")

        assert out["skills"][0]["outcomes"]["n"] == 3


class TestOutcomeWriteCarriesTheNamespace:
    def test_an_outcome_is_visible_inside_its_namespace_and_nowhere_else(
        self, embedded_module, mock_engine_class, make_config,
    ):
        """Round-trip: what a host writes, the same host (and its peers) read.

        Without this, dropping the field from `skill_outcome` stays green —
        the legacy rule would keep attributing records that no longer say
        where they came from.
        """
        store = _FakeStore()
        mock_engine_class.with_default.return_value = store

        a1, _ = _client(embedded_module, mock_engine_class, make_config,
                        skill_namespace="vela:skills")
        a2, _ = _client(embedded_module, mock_engine_class, make_config,
                        skill_namespace="vela:skills")
        b, _ = _client(embedded_module, mock_engine_class, make_config,
                       skill_namespace="other:skills")
        body = "Deploy checklist: verify the lock file before restarting the gateway."
        for c in (a1, a2, b):
            c.skill_define(skill_id="ops.deploy", body=body, skill_type="procedure",
                           applies_to=["ops"], on_conflict="replace")

        a1.skill_outcome("ops.deploy", True, note="worked")

        same = a2.skill_search("deploy checklist")["skills"][0]
        assert same.get("outcomes") and same["outcomes"]["n"] == 1, (
            "a peer on the same skill namespace must see the experience"
        )
        other = b.skill_search("deploy checklist")["skills"][0]
        assert other.get("outcomes") is None or other["outcomes"]["n"] == 0, (
            "a host on another skill namespace must not see it"
        )


class TestOutcomeIdentity:
    """Isolation: two namespaces on one store must not share a skill's history."""

    def test_a_foreign_skill_namespace_does_not_contribute_outcomes(
        self, embedded_module, mock_engine_class, make_config,
    ):
        store = _FakeStore()
        mock_engine_class.with_default.return_value = store

        a, _ = _client(embedded_module, mock_engine_class, make_config,
                       skill_namespace="vela:skills")
        b, _ = _client(embedded_module, mock_engine_class, make_config,
                       skill_namespace="other:skills")

        body = "Deploy checklist: verify the lock file before restarting the gateway."
        a.skill_define(skill_id="ops.deploy", body=body, skill_type="procedure",
                       applies_to=["ops"], on_conflict="replace")
        b.skill_define(skill_id="ops.deploy", body=body, skill_type="procedure",
                       applies_to=["ops"], on_conflict="replace")

        # Only A's host ever applied it. B's host never saw it run.
        a.skill_outcome("ops.deploy", True, note="worked")

        out_b = b.skill_search("deploy checklist")
        assert out_b["total"] == 1
        outcomes_b = out_b["skills"][0].get("outcomes")
        assert outcomes_b is None or outcomes_b["n"] == 0, (
            "B's ranking used A's experience of a same-named skill in another namespace"
        )


# ---------------------------------------------------------------------------
# 7. The aggregate has to reach the agent, not stop at the client
# ---------------------------------------------------------------------------

class TestToolOutput:
    def test_outcome_scan_and_outcomes_reach_the_tool_result(self, provider_module, monkeypatch):
        """A scan the agent cannot see is a scan that does not exist.

        `_do_skill_search` used to rebuild a fixed dict and drop both fields.
        """
        monkeypatch.setenv("YANTRIKDB_SKILLS_ENABLED", "true")
        p = provider_module.YantrikDBMemoryProvider()
        client = MagicMock()
        client.skill_search.return_value = {
            "skills": [{
                "rid": "r1", "text": "body", "score": 0.9,
                "metadata": {"skill_id": "ops.deploy"},
                "outcomes": {"n": 3, "success_rate": 1.0, "phase": "outcome",
                             "by_phase": {"outcome": {"n": 3, "ok": 3}}, "complete": True},
            }],
            "total": 1,
            "outcome_scan": {"mode": "structural", "complete": True,
                             "scanned": 3, "capped": False, "error": None},
        }
        with patch.object(provider_module, "make_backend", return_value=client):
            p.initialize("s1", agent_workspace="ws", agent_identity="coder", platform="cli")

        out = json.loads(p.handle_tool_call("yantrikdb_skill_search", {"query": "deploy"}))

        assert out["outcome_scan"]["mode"] == "structural"
        assert out["outcome_scan"]["scanned"] == 3
        assert out["skills"][0]["outcomes"]["n"] == 3

    def test_a_capped_scan_is_visible_in_the_tool_result(self, provider_module, monkeypatch):
        monkeypatch.setenv("YANTRIKDB_SKILLS_ENABLED", "true")
        p = provider_module.YantrikDBMemoryProvider()
        client = MagicMock()
        client.skill_search.return_value = {
            "skills": [{"rid": "r1", "text": "body", "score": 0.9,
                        "metadata": {"skill_id": "ops.deploy"}}],
            "total": 1,
            "outcome_scan": {"mode": "structural", "complete": False,
                             "scanned": 2000, "capped": True, "error": None},
        }
        with patch.object(provider_module, "make_backend", return_value=client):
            p.initialize("s1", agent_workspace="ws", agent_identity="coder", platform="cli")

        out = json.loads(p.handle_tool_call("yantrikdb_skill_search", {"query": "deploy"}))

        assert out["outcome_scan"]["capped"] is True
        assert "outcomes" not in out["skills"][0]
