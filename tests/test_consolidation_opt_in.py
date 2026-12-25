"""Merging similar memories happens only when someone asks for it."""

from __future__ import annotations

import json
from unittest.mock import MagicMock, patch

import pytest


@pytest.fixture
def make(provider_module, client_module, monkeypatch, tmp_path):
    def _make(**env):
        monkeypatch.setenv("YANTRIKDB_MODE", "http")
        monkeypatch.setenv("YANTRIKDB_TOKEN", "ydb_test")
        for key, value in env.items():
            monkeypatch.setenv(key, value)
        client = MagicMock(spec=client_module.YantrikDBClient)
        client.health.return_value = {"status": "ok"}
        client.think.return_value = {"consolidation_count": 0, "conflicts_found": 0}
        p = provider_module.YantrikDBMemoryProvider()
        with patch.object(provider_module, "make_backend", return_value=client):
            p.initialize("s1", agent_workspace="ws", agent_identity="coder",
                         platform="cli", hermes_home=str(tmp_path))
        return p, client

    return _make


def _merging(client):
    return [c.kwargs.get("run_consolidation") for c in client.think.call_args_list]


def test_the_automatic_pass_does_not_merge(make):
    p, client = make()
    p.on_session_end([])
    assert _merging(client) == [False]


def test_the_automatic_pass_merges_when_configured(make):
    p, client = make(YANTRIKDB_AUTO_CONSOLIDATE="true")
    p.on_session_end([])
    assert _merging(client) == [True]


def test_the_think_tool_merges_only_when_asked(make):
    p, client = make()
    p.handle_tool_call("yantrikdb_think", {})
    p.handle_tool_call("yantrikdb_think", {"consolidate": True})
    assert _merging(client) == [False, True]


def test_hygiene_consolidate_still_merges(make):
    p, client = make()
    out = json.loads(p._do_hygiene({"action": "apply", "consolidate": True}))
    assert "consolidate_error" not in out
    assert _merging(client) == [True]


def test_the_prompt_does_not_promise_merging(make):
    p, _ = make()
    block = p.system_prompt_block().lower()
    assert "consolidat" not in block and "duplicates" not in block
