"""#118: recall attribution — retrieved vs provided to the host, never "injected".

A block returned by prefetch() is provider-provided; the provider does not see
whether the host put it in the final LLM context. Only explicit labels name.
"""
from __future__ import annotations

import logging
import sys
from unittest.mock import MagicMock, patch


def _registry(provider_module):
    mod = sys.modules.get(provider_module.__name__ + ".recall_attribution")
    return mod.RecallAttributionRegistry()


def _items():
    return [
        {"rid": "r1", "score": 0.9, "namespace": "ns", "why_retrieved": ["semantic_match"]},
        {"rid": "r2", "score": 0.8, "namespace": "ns", "why_retrieved": ["keyword_match"]},
    ]


def test_registry_records_retrieved_and_provided_without_labels(provider_module):
    reg = _registry(provider_module)
    prov = reg.record_provided("s1", 3, _items(), turn_number=2)
    assert prov
    audit = reg.audit("s1")
    assert audit == {"retrieved": 3, "provided_blocks": 1, "provided_items": 2,
                     "episodes": 2, "named_episodes": 0}
    assert not any("inject" in k for k in audit)
    snap = reg.snapshot("s1")
    assert {i["rid"] for i in snap["provided_blocks"][0]["items"]} == {"r1", "r2"}
    assert snap["provided_blocks"][0]["items"][0]["namespace"] == "ns"
    assert snap["provided_blocks"][0]["items"][0]["why_retrieved"] == ["semantic_match"]


def test_episode_id_is_stable_across_turns_for_the_same_record(provider_module):
    reg = _registry(provider_module)
    reg.record_provided("s1", 2, _items(), turn_number=1)
    reg.record_provided("s1", 2, _items(), turn_number=2)
    audit = reg.audit("s1")
    assert audit["provided_items"] == 4
    assert audit["episodes"] == 2  # two records, not four provisions
    snap = reg.snapshot("s1")
    ids = {ep["rid"]: ep_id for ep_id, ep in snap["episodes"].items()}
    assert len(ids) == 2
    assert snap["episodes"][ids["r1"]]["provided_count"] == 2


def test_blank_session_records_nothing_and_named_never_matches_unknown(provider_module):
    reg = _registry(provider_module)
    assert reg.record_provided("", 2, _items(), turn_number=1) == ""
    assert reg.audit("")["provided_items"] == 0
    reg.record_provided("s1", 2, _items(), turn_number=1)
    assert reg.mark_named("other", ["r1"], "explicit_recall_feedback") == 0
    assert reg.mark_named("s1", ["missing"], "explicit_recall_feedback") == 0
    assert reg.mark_named("s1", ["r1"], "explicit_recall_feedback") == 1
    ep = [e for e in reg.snapshot("s1")["episodes"].values() if e["rid"] == "r1"][0]
    assert ep["named"] is True and ep["label_sources"] == ["explicit_recall_feedback"]
    assert reg.audit("s1")["named_episodes"] == 1


def test_clear_all_is_fail_closed(provider_module):
    reg = _registry(provider_module)
    reg.record_provided("s1", 1, [{"rid": "r1"}], turn_number=1)
    reg.clear_all()
    assert reg.audit("s1")["episodes"] == 0
    assert reg.mark_named("s1", ["r1"], "explicit_recall_feedback") == 0


# ---- provider integration -------------------------------------------------------

def _mock_client(client_module):
    c = MagicMock(spec=client_module.YantrikDBClient)
    c.health.return_value = {"status": "ok"}
    c.recall.return_value = {
        "results": [
            {"rid": "r1", "text": "Alpha memory", "score": 0.9,
             "namespace": "ns", "why_retrieved": ["semantic_match"]},
            {"rid": "r2", "text": "Beta memory", "score": 0.8,
             "namespace": "ns", "why_retrieved": ["keyword_match"]},
        ],
        "total": 2,
    }
    return c


def _provider(provider_module, client, monkeypatch, home):
    monkeypatch.setenv("YANTRIKDB_MODE", "http")
    monkeypatch.setenv("YANTRIKDB_TOKEN", "ydb_test")
    p = provider_module.YantrikDBMemoryProvider()
    with patch.object(provider_module, "make_backend", return_value=client):
        p.initialize("s1", agent_workspace="ws", agent_identity="coder",
                     platform="cli", hermes_home=str(home))
    return p


def test_prefetch_records_identity_and_never_labels_by_provision(
    provider_module, client_module, monkeypatch, tmp_path
):
    client = _mock_client(client_module)
    p = _provider(provider_module, client, monkeypatch, tmp_path)
    block = p.prefetch("what do I know", session_id="s1")
    assert "Alpha memory" in block and "r1" not in block
    audit = p._recall_attribution.audit("s1")
    assert audit["retrieved"] == 2 and audit["provided_items"] == 2
    assert audit["episodes"] == 2 and audit["named_episodes"] == 0
    client.recall_feedback.assert_not_called()
    item = p._recall_attribution.snapshot("s1")["provided_blocks"][0]["items"][0]
    assert item["rid"] == "r1" and item["namespace"] == "ns"
    assert item["why_retrieved"] == ["semantic_match"]


def test_explicit_feedback_names_the_episode(
    provider_module, client_module, monkeypatch, tmp_path
):
    client = _mock_client(client_module)
    p = _provider(provider_module, client, monkeypatch, tmp_path)
    p.prefetch("what do I know", session_id="s1")
    p.handle_tool_call("yantrikdb_recall", {"query": "x", "reinforce": ["r1"]})
    assert p._recall_attribution.audit("s1")["named_episodes"] == 1
    ep = [e for e in p._recall_attribution.snapshot("s1")["episodes"].values()
          if e["rid"] == "r1"][0]
    assert ep["named"] and "explicit_recall_feedback" in ep["label_sources"]


def test_session_end_logs_audit_and_clears(
    provider_module, client_module, monkeypatch, tmp_path, caplog
):
    client = _mock_client(client_module)
    p = _provider(provider_module, client, monkeypatch, tmp_path)
    p.prefetch("what do I know", session_id="s1")
    with caplog.at_level(logging.INFO):
        p.on_session_end([])
    assert any("recall attribution audit: retrieved=2 provided=2 episodes=2 named=0"
               in r.getMessage() for r in caplog.records)
    assert p._recall_attribution.audit("s1")["provided_items"] == 0


def test_host_session_id_is_used_consistently_for_record_and_named(
    provider_module, client_module, monkeypatch, tmp_path
):
    client = _mock_client(client_module)
    p = _provider(provider_module, client, monkeypatch, tmp_path)  # _session_id = s1
    p.prefetch("what do I know", session_id="host-session")
    assert p._recall_attribution.audit("host-session")["provided_items"] == 2
    p.handle_tool_call("yantrikdb_recall", {"query": "x", "reinforce": ["r1"]})
    assert p._recall_attribution.audit("host-session")["named_episodes"] == 1
    assert p._recall_attribution.audit("s1")["provided_items"] == 0


def test_demote_and_reject_recalled_mark_named(
    provider_module, client_module, monkeypatch, tmp_path
):
    client = _mock_client(client_module)
    client.reject_recalled.return_value = {"rejected": ["r1"]}
    p = _provider(provider_module, client, monkeypatch, tmp_path)
    p.prefetch("what do I know", session_id="s1")
    p.handle_tool_call("yantrikdb_recall", {"query": "x", "demote": ["r2"]})
    p.handle_tool_call("yantrikdb_reject_recalled", {"rids": ["r1"]})
    audit = p._recall_attribution.audit("s1")
    assert audit["named_episodes"] == 2
    sources = sorted(src for ep in p._recall_attribution.snapshot("s1")["episodes"].values()
                     for src in ep["label_sources"])
    assert sources == ["explicit_recall_feedback", "reject_recalled"]


def test_char_cap_counts_entries_not_physical_lines(
    provider_module, client_module, monkeypatch, tmp_path
):
    client = _mock_client(client_module)
    client.recall.return_value = {"results": [
        {"rid": "r1", "text": "aaaa\nbbbb", "score": 0.9},
        {"rid": "r2", "text": "cccc\ndddd", "score": 0.8},
    ]}
    p = _provider(provider_module, client, monkeypatch, tmp_path)
    p._config.auto_recall_min_score = 0.0
    p._config.auto_recall_token_budget = 8  # 32 chars: room for one 2-line entry + marker
    block, shown, found = p._build_recall_block("q")
    assert found == 2
    assert "…" in block
    assert len(shown) == 1 and shown[0]["rid"] == "r1"
    assert "aaaa" in block and "cccc" not in block


def test_sessions_are_isolated_and_restart_is_fail_closed(
    provider_module, client_module, monkeypatch, tmp_path
):
    client = _mock_client(client_module)
    p = _provider(provider_module, client, monkeypatch, tmp_path)
    p.prefetch("q", session_id="sA")
    p.prefetch("q", session_id="sB")
    assert p._recall_attribution.audit("sA")["episodes"] == 2
    assert p._recall_attribution.audit("sB")["episodes"] == 2
    assert p._recall_attribution.mark_named("sA", ["r1"], "explicit_recall_feedback") == 1
    assert p._recall_attribution.audit("sB")["named_episodes"] == 0
    # a fresh provider has no episodes to match a label against
    p2 = _provider(provider_module, client, monkeypatch, tmp_path)
    assert p2._mark_recalled_named(["r1"], "explicit_recall_feedback") == 0
