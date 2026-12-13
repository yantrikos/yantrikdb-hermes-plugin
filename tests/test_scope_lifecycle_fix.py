"""Regression tests for the namespace-scope lifecycle (YDB-05 / patch 4).

Three reproduced defects, one per test:
  1. a transient probe failure latched `_scope_checked=True` and never retried;
  2. a base namespace filled after the first check never produced a hint;
  3. a hint stayed after the own namespace was populated.

Plus: session switch resets the diagnostic (without changing the write target),
and the probe stays bounded by the TTL.
"""
from __future__ import annotations

import time
from unittest.mock import MagicMock, patch


def _client():
    c = MagicMock()
    c.health.return_value = {"status": "ok"}
    c.by_ns = {}
    c.fail_with = None
    c.calls = 0

    def _list_records(*, namespace=None, limit=50, **kw):
        c.calls += 1
        if c.fail_with is not None:
            raise c.fail_with
        return {"records": c.by_ns.get(namespace, []), "next_cursor": None}

    c.list_records.side_effect = _list_records
    return c


def _provider(provider_module, client):
    p = provider_module.YantrikDBMemoryProvider()
    with patch.object(provider_module, "make_backend", return_value=client):
        p.initialize(
            "s1", agent_workspace="ws", agent_identity="coder", platform="cli",
        )
    client.by_ns[p._namespace] = []
    client.by_ns[p._config.namespace] = []
    return p


def test_transient_probe_failure_is_retried(provider_module):
    client = _client()
    p = _provider(provider_module, client)
    client.fail_with = provider_module.YantrikDBError("transient")

    assert p._scope_state == "unknown"
    p.system_prompt_block()  # first attempt fails
    assert p._scope_state == "unknown"
    assert p._scope_checked_at == 0.0
    assert p._scope_retry_after_turn > p._turn_number

    # Recovery, but still inside the backoff window: no new probe.
    client.fail_with = None
    client.by_ns[p._config.namespace] = [{"rid": "base-1"}]
    calls_before = client.calls
    p.system_prompt_block()
    assert client.calls == calls_before

    p._turn_number = p._scope_retry_after_turn
    block = p.system_prompt_block()
    assert p._scope_state == "hinted"
    assert "Memory scope" in block


def test_base_filled_after_first_check_gets_a_hint(provider_module, monkeypatch):
    client = _client()
    p = _provider(provider_module, client)
    assert p._scope_state == "unknown"
    p.system_prompt_block()
    assert p._scope_state == "clean"
    assert p._namespace_hint is None

    client.by_ns[p._config.namespace] = [{"rid": "base-1"}]
    # Within the TTL: still clean, no hint (bounded probing).
    p.system_prompt_block()
    assert p._scope_state == "clean"

    # TTL elapsed: re-check and hint.
    monkeypatch.setattr(p, "_scope_checked_at", time.monotonic() - 601.0)
    block = p.system_prompt_block()
    assert p._scope_state == "hinted"
    assert p._namespace_hint
    assert "Memory scope" in block


def test_stale_hint_disappears_after_own_write(provider_module):
    client = _client()
    p = _provider(provider_module, client)
    client.by_ns[p._config.namespace] = [{"rid": "base-1"}]
    p.system_prompt_block()
    assert p._scope_state == "hinted"

    # A write into the own namespace invalidates immediately (no TTL wait)…
    p._note_write("sync", "persisted")
    assert p._scope_state == "unknown"
    assert p._namespace_hint is None

    # …but the recheck is still bounded by the minimum interval.
    calls = client.calls
    p.system_prompt_block()
    assert client.calls == calls

    client.by_ns[p._namespace] = [{"rid": "own-1"}]
    p._scope_checked_at = time.monotonic() - 31.0
    p.system_prompt_block()
    assert p._scope_state == "clean"
    assert p._namespace_hint is None
    assert "Memory scope" not in p.system_prompt_block()


def test_writes_while_clean_do_not_trigger_rechecks(provider_module):
    client = _client()
    p = _provider(provider_module, client)
    p.system_prompt_block()
    assert p._scope_state == "clean"
    baseline = client.calls

    for _ in range(5):
        p._note_write("sync", "persisted")
        p.system_prompt_block()

    assert p._scope_state == "clean"
    assert client.calls == baseline  # clean cannot become false by writing


def test_failed_recheck_drops_the_stale_hint(provider_module):
    client = _client()
    p = _provider(provider_module, client)
    client.by_ns[p._config.namespace] = [{"rid": "base-1"}]
    p.system_prompt_block()
    assert p._scope_state == "hinted"

    client.fail_with = provider_module.YantrikDBError("backend down")
    p._scope_checked_at = time.monotonic() - 601.0
    block = p.system_prompt_block()

    assert p._scope_state == "unknown"
    assert p._namespace_hint is None
    assert "Memory scope" not in block


def test_session_switch_resets_diagnostics_not_namespace(provider_module):
    client = _client()
    p = _provider(provider_module, client)
    client.by_ns[p._config.namespace] = [{"rid": "base-1"}]
    p.system_prompt_block()
    assert p._scope_state == "hinted"
    ns_before = p._namespace

    p.on_session_switch("s2", reset=True)

    assert p._namespace == ns_before  # write target unchanged by design
    assert p._scope_state == "unknown"
    assert p._namespace_hint is None


def test_probe_is_bounded_by_ttl(provider_module):
    client = _client()
    p = _provider(provider_module, client)
    p.system_prompt_block()  # one probe (2 list_records calls)
    baseline = client.calls
    for _ in range(5):
        p.system_prompt_block()
    assert client.calls == baseline  # nothing within the TTL
    assert baseline == 2
