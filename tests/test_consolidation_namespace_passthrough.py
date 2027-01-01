"""`consolidation_namespace` pass-through (engine >= 0.32.0).

The plugin sends the key only when a caller sets it. An unset value leaves
think() byte-identical to before — engines before 0.32.0 reject unknown
think() keys (since 0.15.0), and a final think() must not fail there.
"""

from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest


@pytest.fixture
def embedded_module(plugin):
    return sys.modules[plugin[0].__name__ + ".embedded"]


def test_embedded_think_forwards_consolidation_namespace(embedded_module):
    captured: dict = {}

    class FakeDb:
        def think(self, cfg):
            captured.clear()
            captured.update(cfg)
            return {"consolidation_count": 0}

    c = embedded_module.EmbeddedYantrikDBClient.__new__(
        embedded_module.EmbeddedYantrikDBClient
    )
    c._db = FakeDb()

    c.think(run_consolidation=True, consolidation_namespace="tenant:a")
    assert captured["consolidation_namespace"] == "tenant:a"
    assert captured["run_consolidation"] is True

    c.think(run_consolidation=True)
    assert "consolidation_namespace" not in captured


def test_http_think_forwards_consolidation_namespace(client_module):
    sent: dict = {}

    c = client_module.YantrikDBClient.__new__(client_module.YantrikDBClient)
    c._request = lambda method, path, body: (sent.clear(), sent.update(body), {})[2]

    c.think(run_consolidation=True, consolidation_namespace="tenant:a")
    assert sent["consolidation_namespace"] == "tenant:a"

    c.think(run_consolidation=True)
    assert "consolidation_namespace" not in sent


def test_config_reads_consolidation_namespace_from_env(client_module, monkeypatch, tmp_path):
    monkeypatch.setenv("YANTRIKDB_MODE", "embedded")
    monkeypatch.setenv("YANTRIKDB_DB_PATH", str(tmp_path / "mem.db"))
    monkeypatch.setenv("YANTRIKDB_CONSOLIDATION_NAMESPACE", " tenant:a ")
    cfg = client_module.YantrikDBConfig.from_env()
    assert cfg.consolidation_namespace == "tenant:a"

    monkeypatch.delenv("YANTRIKDB_CONSOLIDATION_NAMESPACE", raising=False)
    assert client_module.YantrikDBConfig.from_env().consolidation_namespace == ""


def test_maintenance_passes_consolidation_namespace_to_think(
    provider_module, client_module, monkeypatch, tmp_path
):
    mock_client = MagicMock(spec=client_module.YantrikDBClient)
    mock_client.health.return_value = {"status": "ok"}
    mock_client.think.return_value = {"consolidation_count": 0, "conflicts_found": 0}
    monkeypatch.setenv("YANTRIKDB_MODE", "http")
    monkeypatch.setenv("YANTRIKDB_TOKEN", "ydb_test")
    monkeypatch.setenv("YANTRIKDB_AUTO_CONSOLIDATE", "true")
    monkeypatch.setenv("YANTRIKDB_CONSOLIDATION_NAMESPACE", "tenant:a")
    p = provider_module.YantrikDBMemoryProvider()
    with patch.object(provider_module, "make_backend", return_value=mock_client):
        p.initialize(
            "s1", agent_workspace="ws", agent_identity="coder",
            platform="cli", hermes_home=str(tmp_path),
        )
    assert p._run_maintenance(reason="manual") is True
    kw = mock_client.think.call_args.kwargs
    assert kw.get("consolidation_namespace") == "tenant:a"
    assert kw.get("run_consolidation") is True
    assert kw.get("run_pattern_mining") is False
    assert kw.get("run_personality") is False
