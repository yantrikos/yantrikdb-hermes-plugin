"""Five write-outcome states, per path and cause — and the durable message_uid.

The counters exist to answer "what happened to this write" without a debug log. They are
observability only: they live in the process and claim nothing about crash recovery.
"""
from __future__ import annotations

import json
from unittest.mock import patch


class Client:
    def __init__(self, error=None):
        self.error = error
        self.writes = []

    def remember(self, text, **kw):
        self.writes.append(("remember", kw.get("metadata", {})))
        if self.error is not None:
            raise self.error
        return {"rid": "r"}

    def record_turn(self, role, content, **kw):
        self.writes.append(("record_turn", role))
        if self.error is not None:
            raise self.error
        return {}

    def stats(self, namespace=None):
        return {"active_memories": 1}

    def __getattr__(self, name):
        return lambda *a, **k: {}


def _provider(provider_module, client, **init):
    kwargs = {"session_id": "S1", "agent_workspace": "ws",
              "agent_identity": "coder", "platform": "cli"}
    kwargs.update(init)
    p = provider_module.YantrikDBMemoryProvider()
    with patch.object(provider_module, "make_backend", return_value=client):
        p.initialize(**kwargs)
    return p


def _sync(p, **kw):
    p.sync_turn("a user message worth keeping", "an answer", **kw)
    if p._sync_thread is not None:
        p._sync_thread.join(10)


def _outcomes(p):
    with p._outcome_lock:
        return dict(p._write_outcomes)


def test_persisted_paths_are_counted(provider_module):
    p = _provider(provider_module, Client())
    _sync(p)
    out = _outcomes(p)
    assert out.get("sync.user|started") == 1
    assert out.get("sync.user|persisted") == 1
    assert out.get("sync.buffer|persisted") == 2      # user + assistant


def test_inflight_is_a_gauge_not_a_counter(provider_module):
    """'started' counts, 'inflight' measures what is still open — and returns to zero."""
    import threading
    gate = threading.Event()

    class Slow(Client):
        def remember(self, text, **kw):
            gate.wait(5)
            return {"rid": "r"}

    p = _provider(provider_module, Slow())
    p.sync_turn("a user message worth keeping", "an answer")
    import time as _t
    for _ in range(50):
        with p._outcome_lock:
            if p._write_inflight.get("sync.user"):
                break
        _t.sleep(0.01)
    with p._outcome_lock:
        assert p._write_inflight.get("sync.user") == 1, "an open write is not visible"
    gate.set()
    p._sync_thread.join(10)
    with p._outcome_lock:
        assert p._write_inflight.get("sync.user") == 0, "the gauge did not settle"


def test_cron_context_is_a_discard_with_reason(provider_module):
    p = _provider(provider_module, Client(), platform="cron")
    _sync(p)
    assert _outcomes(p).get("sync|discarded|cron-context") == 1


def test_empty_text_is_a_discard_with_reason(provider_module, monkeypatch):
    monkeypatch.setenv("YANTRIKDB_CAPTURE", "user")  # a ledger still accepts the reply
    p = _provider(provider_module, Client())
    p.sync_turn("   ", "answer")
    assert _outcomes(p).get("sync|discarded|empty") == 1


def test_breaker_open_is_a_discard_with_reason(provider_module):
    p = _provider(provider_module, Client())
    p._failure_count = 10
    import time as _t
    p._breaker_open_until = _t.monotonic() + 60
    _sync(p)
    assert _outcomes(p).get("sync|discarded|breaker-open") == 1


def test_client_error_is_failed_with_status(provider_module):
    err = provider_module.YantrikDBClientError("400: bad")
    err.status = 400
    p = _provider(provider_module, Client(error=err))
    _sync(p)
    out = _outcomes(p)
    assert out.get("sync.user|failed|http400") == 1


def test_server_error_is_unknown_not_failed(provider_module):
    """A 5xx may have committed: that is Unknown, not Failed."""
    err = provider_module.YantrikDBServerError("500: boom")
    err.status = 500
    p = _provider(provider_module, Client(error=err))
    _sync(p)
    assert _outcomes(p).get("sync.user|unknown|server") == 1


def test_older_uid_is_never_adopted_for_the_current_message(provider_module):
    """The last message of a role is the current event; without a uid it has none."""
    client = Client()
    p = _provider(provider_module, client)
    _sync(p, messages=[
        {"role": "user", "content": "old", "message_uid": "uid-old"},
        {"role": "user", "content": "current, no uid"},
    ])
    remember_calls = [c for c in client.writes if c[0] == "remember"]
    assert "message_uid" not in remember_calls[0][1], "an older uid leaked onto this write"


def test_stats_remains_readable_without_an_engine(provider_module):
    client = Client(error=None)
    p = _provider(provider_module, client)
    _sync(p)
    p._client = None                      # engine gone, counters stay
    payload = json.loads(p._do_stats())
    assert payload["engine"].startswith("unavailable")
    # An unreachable store is not an empty one: unknown is null, not zero.
    assert payload["active_memories"] is None
    assert all(payload[name] is None for name in engine_counter_fields(payload))
    assert payload["write_outcomes"].get("sync.user|persisted") == 1


def engine_counter_fields(payload):
    return [k for k in payload if k.endswith("_memories") or k in
            ("edges", "entities", "operations", "open_conflicts", "pending_triggers")]


def test_message_uid_from_the_transcript_reaches_the_write(provider_module):
    client = Client()
    p = _provider(provider_module, client)
    _sync(p, messages=[
        {"role": "user", "content": "x", "message_uid": "uid-user-1"},
        {"role": "assistant", "content": "y", "message_uid": "uid-assistant-1"},
    ])
    remember_calls = [c for c in client.writes if c[0] == "remember"]
    assert remember_calls, "no user write happened"
    assert remember_calls[0][1].get("message_uid") == "uid-user-1"


def test_stats_exposes_the_counters(provider_module):
    p = _provider(provider_module, Client())
    _sync(p)
    payload = json.loads(p._do_stats())
    assert payload["write_outcomes"].get("sync.user|persisted") == 1
    assert payload["active_memories"] == 1


def test_delegation_write_is_counted(provider_module):
    p = _provider(provider_module, Client())
    p._config.capture_delegations = True
    p.on_delegation("investigate X", "X works like this", child_session_id="child-1")
    import time as _t
    for _ in range(50):
        if any(k.startswith("delegation|") for k in _outcomes(p)):
            break
        _t.sleep(0.01)
    out = _outcomes(p)
    assert out.get("delegation|started") == 1
    assert out.get("delegation|persisted") == 1


def test_delegation_discard_reasons(provider_module):
    p = _provider(provider_module, Client())
    p._config.capture_delegations = False
    p.on_delegation("task", "result")
    assert _outcomes(p).get("delegation|discarded|disabled") == 1


def test_keyed_write_conflict_is_failed_not_persisted(provider_module):
    """A conflict returns the *existing* row: the requested write did not happen.

    Counting it as persisted would make "the store accepted my text" and "the
    store refused my text and handed me an older row" the same number.
    """
    class Keyed(Client):
        def remember(self, text, **kw):
            self.writes.append(("remember", kw.get("metadata", {})))
            return {"rid": "r", "idempotency_conflict": True}

    p = _provider(provider_module, Keyed())
    _sync(p)
    assert _outcomes(p).get("sync.user|failed|conflict") == 1
    assert "sync.user|persisted|reused-conflict" not in _outcomes(p)


def test_keyed_write_without_conflict_is_persisted_reuse_unknown(provider_module):
    """`idempotent: True` says a key was used, not whether the row is new."""
    class Keyed(Client):
        def remember(self, text, **kw):
            self.writes.append(("remember", kw.get("metadata", {})))
            return {"rid": "r", "idempotent": True}

    p = _provider(provider_module, Keyed())
    _sync(p)
    assert _outcomes(p).get("sync.user|persisted|keyed-reuse-unknown") == 1


def test_delegation_uid_is_stored_when_the_host_provides_one(provider_module):
    client = Client()
    p = _provider(provider_module, client)
    p._config.capture_delegations = True
    p.on_delegation("task", "result", child_session_id="c1", child_message_uid="uid-child")
    import time as _t
    for _ in range(50):
        if any(c[0] == "remember" for c in client.writes):
            break
        _t.sleep(0.01)
    meta = [c for c in client.writes if c[0] == "remember"][-1][1]
    assert meta.get("child_message_uid") == "uid-child"
