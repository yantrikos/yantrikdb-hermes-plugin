"""Deferral registration for provider tools.

``register()`` also registers the provider's defer-listed tools in the
host's tool registry, so Hermes's tool_search bridge can defer them like
any other registry tool. Everywhere deferral is unavailable or
unconfigured, registration must fail open: the provider registers, no
tools are registered, and nothing raises.
"""

from __future__ import annotations

import sys
import types


class _Collector:
    """Minimal PluginContext stand-in recording registrations."""

    def __init__(self) -> None:
        self.provider = None
        self.tools: list[dict] = []

    def register_memory_provider(self, provider) -> None:
        self.provider = provider

    def register_tool(self, **kwargs) -> None:
        self.tools.append(kwargs)


def _install_active_provider(monkeypatch, name="yantrikdb") -> None:
    """Pretend the host's config names ``name`` as its memory provider."""
    pkg = types.ModuleType("hermes_cli")
    pkg.__path__ = []
    cfg_mod = types.ModuleType("hermes_cli.config")
    cfg_mod.load_config = lambda: {"memory": {"provider": name}}  # noqa: E731
    pkg.config = cfg_mod
    monkeypatch.setitem(sys.modules, "hermes_cli", pkg)
    monkeypatch.setitem(sys.modules, "hermes_cli.config", cfg_mod)


def _install_defer_set(monkeypatch, names) -> None:
    """Pretend the host's tool_search config defers ``names``."""
    ts_mod = types.ModuleType("tools.tool_search")

    class _Cfg:
        effective_defer_tools = frozenset(names)

    ts_mod.load_config = lambda: _Cfg()  # noqa: E731
    monkeypatch.setitem(sys.modules, "tools.tool_search", ts_mod)
    monkeypatch.setattr(sys.modules["tools"], "tool_search", ts_mod, raising=False)
    _install_active_provider(monkeypatch)


def _block_defer_sources(monkeypatch) -> None:
    """Make both defer-config sources unavailable (no Hermes runtime)."""
    monkeypatch.setitem(sys.modules, "tools.tool_search", None)
    monkeypatch.setitem(sys.modules, "hermes_cli", None)
    monkeypatch.setitem(sys.modules, "hermes_cli.config", None)


def test_register_defers_listed_tools(provider_module, monkeypatch):
    monkeypatch.setenv("YANTRIKDB_TOOL_PROFILE", "full")
    _install_defer_set(
        monkeypatch,
        {"yantrikdb_stats", "yantrikdb_recall", "yantrikdb_not_a_tool"},
    )
    collector = _Collector()
    provider_module.register(collector)

    assert collector.provider is not None
    # Exactly the defer-listed names the provider actually exposes.
    assert sorted(t["name"] for t in collector.tools) == [
        "yantrikdb_recall",
        "yantrikdb_stats",
    ]
    schemas = {s["name"]: s for s in collector.provider.get_tool_schemas()}
    for tool in collector.tools:
        assert tool["toolset"] == "memory"
        # The provider's own schema, unrewritten.
        assert tool["schema"] == schemas[tool["name"]]
        assert tool["description"] == schemas[tool["name"]]["description"]

    # The registry handler forwards to the provider under its own name.
    seen: list[tuple] = []

    def _fake_handle(name, args):
        seen.append((name, args))
        return "handled"

    monkeypatch.setattr(collector.provider, "handle_tool_call", _fake_handle)
    stats = next(t for t in collector.tools if t["name"] == "yantrikdb_stats")
    assert stats["handler"]({"verbose": True}) == "handled"
    assert stats["handler"](None) == "handled"
    assert seen == [
        ("yantrikdb_stats", {"verbose": True}),
        ("yantrikdb_stats", {}),
    ]


def test_register_without_defer_config_registers_no_tools(
    provider_module, monkeypatch
):
    _block_defer_sources(monkeypatch)
    assert provider_module._deferred_tool_names() == frozenset()
    collector = _Collector()
    provider_module.register(collector)
    assert collector.provider is not None
    assert collector.tools == []


def test_register_with_empty_defer_set_registers_no_tools(
    provider_module, monkeypatch
):
    _install_defer_set(monkeypatch, set())
    collector = _Collector()
    provider_module.register(collector)
    assert collector.provider is not None
    assert collector.tools == []


def test_register_falls_back_to_plain_config_read(provider_module, monkeypatch):
    monkeypatch.setenv("YANTRIKDB_TOOL_PROFILE", "full")
    monkeypatch.setitem(sys.modules, "tools.tool_search", None)
    pkg = types.ModuleType("hermes_cli")
    pkg.__path__ = []
    cfg_mod = types.ModuleType("hermes_cli.config")
    cfg_mod.load_config = lambda: {  # noqa: E731
        "memory": {"provider": "yantrikdb"},
        "tools": {"tool_search": {"defer": ["yantrikdb_recall", " yantrikdb_stats "]}},
    }
    pkg.config = cfg_mod
    monkeypatch.setitem(sys.modules, "hermes_cli", pkg)
    monkeypatch.setitem(sys.modules, "hermes_cli.config", cfg_mod)

    collector = _Collector()
    provider_module.register(collector)
    assert collector.provider is not None
    assert sorted(t["name"] for t in collector.tools) == [
        "yantrikdb_recall",
        "yantrikdb_stats",
    ]


def test_register_tolerates_ctx_without_register_tool(provider_module, monkeypatch):
    _install_defer_set(monkeypatch, {"yantrikdb_recall"})

    class _BareCollector:
        def __init__(self) -> None:
            self.provider = None

        def register_memory_provider(self, provider) -> None:
            self.provider = provider

    collector = _BareCollector()
    provider_module.register(collector)  # must not raise
    assert collector.provider is not None


def test_register_with_another_provider_configured_registers_no_tools(
    provider_module, monkeypatch
):
    """register() also runs when yantrikdb is only being probed.

    Discovery, `hermes memory setup`, and the web providers panel all
    load every provider in processes where another provider is the
    configured one. The collector holds back an inactive provider's
    skills but not register_tool, so the gate is here: with another
    provider configured, the provider itself still registers and no
    tools do.
    """
    monkeypatch.setenv("YANTRIKDB_TOOL_PROFILE", "full")
    _install_defer_set(monkeypatch, {"yantrikdb_recall", "yantrikdb_stats"})
    _install_active_provider(monkeypatch, "some-other-provider")
    collector = _Collector()
    provider_module.register(collector)
    assert collector.provider is not None
    assert collector.tools == []


def test_register_with_unreadable_provider_config_registers_no_tools(
    provider_module, monkeypatch
):
    """A defer set alone is not proof that yantrikdb is active.

    The tool_search config can name defer-listed tools while the
    config that carries memory.provider is unreadable. Registration
    then fails closed: the provider registers, no tools do, and the
    tools keep the pre-deferral path rather than entering a registry
    that may belong to another provider's process.
    """
    monkeypatch.setenv("YANTRIKDB_TOOL_PROFILE", "full")
    _install_defer_set(monkeypatch, {"yantrikdb_recall", "yantrikdb_stats"})
    monkeypatch.setitem(sys.modules, "hermes_cli", None)
    monkeypatch.setitem(sys.modules, "hermes_cli.config", None)
    assert provider_module._configured_memory_provider() is None
    collector = _Collector()
    provider_module.register(collector)
    assert collector.provider is not None
    assert collector.tools == []


def test_cron_session_handler_answers_not_active(provider_module, monkeypatch):
    """Pin what a deferred tool_call returns in a cron session.

    The registry copies are registered before initialize() runs, so
    they exist in cron sessions even though get_tool_schemas() then
    returns []. The handler forwards to handle_tool_call, which must
    answer with the standard not-active tool error and touch nothing:
    a cron initialize builds no client at all.

    The other side matters just as much. initialize() clears
    _cron_skipped for a non-cron session, so the same provider
    instance, reused after a cron session, must serve the same
    registry copy normally instead of refusing it forever.
    """
    import json
    from unittest.mock import MagicMock, patch

    monkeypatch.setenv("YANTRIKDB_TOOL_PROFILE", "full")
    monkeypatch.setenv("YANTRIKDB_MODE", "http")
    monkeypatch.setenv("YANTRIKDB_TOKEN", "ydb_test")
    _install_defer_set(monkeypatch, {"yantrikdb_stats"})
    collector = _Collector()
    provider_module.register(collector)
    assert len(collector.tools) == 1
    handler = collector.tools[0]["handler"]
    provider = collector.provider

    with patch.object(provider_module, "make_backend") as mock_factory:
        provider.initialize("cron-session", agent_context="cron", platform="cron")
    assert provider._cron_skipped is True
    assert provider._client is None
    mock_factory.assert_not_called()
    assert provider.get_tool_schemas() == []

    payload = json.loads(handler({}))
    assert payload["ok"] is False
    assert payload["error"] == "YantrikDB is not active for this session."
    assert payload["tool"] == "yantrikdb_stats"

    client = MagicMock()
    client.health.return_value = {"status": "ok"}
    client.stats.return_value = {"active_memories": 42}
    with patch.object(provider_module, "make_backend", return_value=client):
        provider.initialize("real-session", agent_workspace="w", agent_identity="i")
    assert provider._cron_skipped is False
    assert provider.get_tool_schemas() != []

    payload = json.loads(handler({}))
    assert payload["ok"] is True
    assert payload["active_memories"] == 42
    assert "error" not in payload


def test_register_tool_failure_is_fail_open(provider_module, monkeypatch):
    _install_defer_set(monkeypatch, {"yantrikdb_recall"})

    class _RaisingCollector(_Collector):
        def register_tool(self, **kwargs) -> None:
            raise RuntimeError("registry unavailable")

    collector = _RaisingCollector()
    provider_module.register(collector)  # must not raise
    assert collector.provider is not None
