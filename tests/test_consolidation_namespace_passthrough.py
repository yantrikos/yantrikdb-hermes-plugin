"""`consolidation_namespace` pass-through (engine >= 0.32.0), fail-closed.

The plugin sends the key only when a caller sets it AND the merge will run.
A backend that cannot limit a merge to one namespace must refuse the merged
call instead of running a store-wide merge:

- the HTTP server parses only the keys it knows and drops the rest silently,
  so a scoped merge would merge every tenant's memories;
- an embedded engine before 0.32.0 rejects the key as unknown (since 0.15.0),
  which would make every maintenance pass fail.

Automatic maintenance therefore warns once and runs the pass with
``run_consolidation=False`` so the conflict scan and triggers still happen.
An unset namespace leaves think() byte-identical to before.
"""

from __future__ import annotations

import json
import logging
import sys
from unittest.mock import MagicMock, patch

import pytest


@pytest.fixture
def embedded_module(plugin):
    return sys.modules[plugin[0].__name__ + ".embedded"]


def _fake_db(captured: dict, calls: list | None = None):
    class FakeDb:
        def think(self, cfg):
            captured.clear()
            captured.update(cfg)
            if calls is not None:
                calls.append(dict(cfg))
            return {"consolidation_count": 0}

    return FakeDb()


def _embedded_client(embedded_module, db):
    c = embedded_module.EmbeddedYantrikDBClient.__new__(
        embedded_module.EmbeddedYantrikDBClient
    )
    c._db = db
    return c


def test_embedded_think_forwards_consolidation_namespace(embedded_module, monkeypatch):
    monkeypatch.setattr(
        embedded_module, "engine_supports_consolidation_namespace", lambda: True
    )
    captured: dict = {}
    c = _embedded_client(embedded_module, _fake_db(captured))

    c.think(run_consolidation=True, consolidation_namespace="tenant:a")
    assert captured["consolidation_namespace"] == "tenant:a"
    assert captured["run_consolidation"] is True

    c.think(run_consolidation=True)
    assert "consolidation_namespace" not in captured

    # No merge requested: the key is irrelevant and is not sent at all (an
    # older engine would reject it as unknown).
    c.think(run_consolidation=False, consolidation_namespace="tenant:a")
    assert "consolidation_namespace" not in captured
    assert captured["run_consolidation"] is False


def test_embedded_think_refuses_scoped_merge_on_old_engine(embedded_module, monkeypatch):
    monkeypatch.setattr(
        embedded_module, "engine_supports_consolidation_namespace", lambda: False
    )
    calls: list = []
    captured: dict = {}
    c = _embedded_client(embedded_module, _fake_db(captured, calls))

    with pytest.raises(embedded_module.YantrikDBClientError) as exc:
        c.think(run_consolidation=True, consolidation_namespace="tenant:a")
    assert "nothing was merged" in str(exc.value)
    assert calls == [], "a refused scoped merge must not reach the engine"

    c.think(run_consolidation=False, consolidation_namespace="tenant:a")
    assert calls and "consolidation_namespace" not in calls[-1]


def test_http_think_refuses_scoped_merge(client_module):
    sent: list = []
    c = client_module.YantrikDBClient.__new__(client_module.YantrikDBClient)
    c._request = lambda method, path, body: (sent.append(body), {})[1]

    with pytest.raises(client_module.YantrikDBClientError) as exc:
        c.think(run_consolidation=True, consolidation_namespace="tenant:a")
    message = str(exc.value)
    assert "can't limit a merge to one namespace" in message
    assert "nothing was merged" in message
    assert sent == [], "a refused scoped merge must not be sent to the server"


def test_http_think_without_merge_sends_no_namespace_key(client_module):
    sent: dict = {}
    c = client_module.YantrikDBClient.__new__(client_module.YantrikDBClient)
    c._request = lambda method, path, body: (sent.clear(), sent.update(body), {})[2]

    c.think(run_consolidation=False, consolidation_namespace="tenant:a")
    assert "consolidation_namespace" not in sent
    assert sent["run_consolidation"] is False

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


@pytest.fixture
def make_provider(provider_module, client_module, monkeypatch, tmp_path):
    def _make(*, mode="embedded", supports=True, **env):
        monkeypatch.setenv("YANTRIKDB_MODE", mode)
        if mode == "http":
            monkeypatch.setenv("YANTRIKDB_TOKEN", "ydb_test")
        else:
            monkeypatch.setenv("YANTRIKDB_DB_PATH", str(tmp_path / "mem.db"))
        for key, value in env.items():
            monkeypatch.setenv(key, value)
        client = MagicMock(spec=client_module.YantrikDBClient)
        client.health.return_value = {"status": "ok"}
        client.think.return_value = {"consolidation_count": 0, "conflicts_found": 0}
        client.supports_consolidation_namespace = supports
        p = provider_module.YantrikDBMemoryProvider()
        with patch.object(provider_module, "make_backend", return_value=client):
            p.initialize(
                "s1", agent_workspace="ws", agent_identity="coder",
                platform="cli", hermes_home=str(tmp_path),
            )
        return p, client

    return _make


def test_maintenance_passes_consolidation_namespace_to_think(make_provider):
    """Embedded engine >= 0.32.0: the scoped merge is forwarded."""
    p, client = make_provider(
        mode="embedded", supports=True,
        YANTRIKDB_AUTO_CONSOLIDATE="true",
        YANTRIKDB_CONSOLIDATION_NAMESPACE="tenant:a",
    )
    assert p._run_maintenance(reason="manual") is True
    kw = client.think.call_args.kwargs
    assert kw.get("consolidation_namespace") == "tenant:a"
    assert kw.get("run_consolidation") is True
    assert kw.get("run_pattern_mining") is False
    assert kw.get("run_personality") is False


def test_maintenance_http_warns_once_and_skips_the_scoped_merge(make_provider, caplog):
    p, client = make_provider(
        mode="http", supports=False,
        YANTRIKDB_AUTO_CONSOLIDATE="true",
        YANTRIKDB_CONSOLIDATION_NAMESPACE="tenant:a",
    )
    with caplog.at_level(logging.WARNING):
        assert p._run_maintenance(reason="manual") is True
        assert p._run_maintenance(reason="session-end") is True
    calls = client.think.call_args_list
    assert len(calls) == 2, "conflict scan and triggers still run"
    for call in calls:
        assert call.kwargs["run_consolidation"] is False
        assert call.kwargs["consolidation_namespace"] is None
    warnings = [
        r for r in caplog.records
        if r.levelno >= logging.WARNING
        and "YANTRIKDB_CONSOLIDATION_NAMESPACE" in r.getMessage()
    ]
    assert len(warnings) == 1


def test_maintenance_old_engine_warns_once_and_skips_the_scoped_merge(
    make_provider, caplog
):
    p, client = make_provider(
        mode="embedded", supports=False,
        YANTRIKDB_AUTO_CONSOLIDATE="true",
        YANTRIKDB_CONSOLIDATION_NAMESPACE="tenant:a",
    )
    with caplog.at_level(logging.WARNING):
        assert p._run_maintenance(reason="manual") is True
        assert p._run_maintenance(reason="session-end") is True
    calls = client.think.call_args_list
    assert len(calls) == 2
    for call in calls:
        assert call.kwargs["run_consolidation"] is False
        assert call.kwargs["consolidation_namespace"] is None
    warnings = [
        r for r in caplog.records
        if r.levelno >= logging.WARNING
        and "YANTRIKDB_CONSOLIDATION_NAMESPACE" in r.getMessage()
    ]
    assert len(warnings) == 1


def test_http_tool_call_returns_clear_error_for_scoped_merge(
    provider_module, client_module, monkeypatch, tmp_path
):
    """The tool call surfaces the refusal instead of a store-wide merge."""

    class HttpStub:
        supports_consolidation_namespace = False

        def health(self):
            return {"status": "ok"}

        def _request(self, *args, **kwargs):
            raise AssertionError("a refused scoped merge must not be sent")

        think = client_module.YantrikDBClient.think

    monkeypatch.setenv("YANTRIKDB_MODE", "http")
    monkeypatch.setenv("YANTRIKDB_TOKEN", "ydb_test")
    p = provider_module.YantrikDBMemoryProvider()
    with patch.object(provider_module, "make_backend", return_value=HttpStub()):
        p.initialize(
            "s1", agent_workspace="ws", agent_identity="coder",
            platform="cli", hermes_home=str(tmp_path),
        )
    raw = p.handle_tool_call(
        "yantrikdb_think",
        {"consolidate": True, "consolidation_namespace": "tenant:a"},
    )
    payload = json.loads(raw)
    assert "can't limit a merge to one namespace" in payload["error"]
    assert "nothing was merged" in payload["error"]
