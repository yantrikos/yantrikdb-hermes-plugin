"""Review round on #127: the counters must name the cause, and the gauge must settle.

Four findings from the maintainer review, plus the two nits, each with the
measured failure it replaces:

1. Embedded rejections were counted ``failed|httpNone`` because the embedded
   backend maps engine errors without a status.
2. A 401/403 was counted ``unknown|server`` — "may have committed" for a request
   the server definitely refused.
3. A gate discard on the delegation path decremented the in-flight gauge of a
   write that was still running (they share the path key).
4. An exception outside ``YantrikDBError`` left the gauge stuck at 1 forever.
"""
from __future__ import annotations

import threading

import pytest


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
    from unittest.mock import patch
    kwargs = {"session_id": "S1", "agent_workspace": "ws",
              "agent_identity": "coder", "platform": "cli"}
    kwargs.update(init)
    p = provider_module.YantrikDBMemoryProvider()
    with patch.object(provider_module, "make_backend", return_value=client):
        p.initialize(**kwargs)
    return p


def _sync(p):
    p.sync_turn("a user message worth keeping", "an answer")
    if p._sync_thread is not None:
        p._sync_thread.join(10)


def _outcomes(p):
    with p._outcome_lock:
        return dict(p._write_outcomes)


def _inflight(p):
    with p._outcome_lock:
        return dict(p._write_inflight)


def test_embedded_rejection_says_rejected_not_httpNone(provider_module):
    """`_map_engine_error` builds a client error without a status.

    The counter used to read ``sync.user|failed|httpNone`` — a cause that does
    not exist, on the backend most deployments run.
    """
    p = _provider(provider_module, Client(error=provider_module.YantrikDBClientError("rejected")))
    _sync(p)
    out = _outcomes(p)
    assert "sync.user|failed|rejected" in out, out
    assert not [k for k in out if "httpNone" in k], out


def test_auth_rejection_is_failed_not_may_have_committed(provider_module):
    """A 401/403 created no row, so ``unknown`` overstates the risk."""
    err = provider_module.YantrikDBAuthError("401: no", status=401)
    p = _provider(provider_module, Client(error=err))
    _sync(p)
    out = _outcomes(p)
    assert "sync.user|failed|http401" in out, out
    assert "sync.user|unknown|server" not in out, out


def test_gate_discard_does_not_drain_a_running_delegation(provider_module):
    """The delegation gate shares its path key with the delegation write."""
    gate = threading.Event()

    class Slow(Client):
        def remember(self, text, **kw):
            gate.wait(5)
            return {"rid": "r"}

    p = _provider(provider_module, Slow())
    p.on_delegation("a task", "a result", child_session_id="c1")
    for _ in range(200):
        if _inflight(p).get("delegation"):
            break
        threading.Event().wait(0.01)
    assert _inflight(p).get("delegation") == 1
    p.on_delegation("", "")                      # discarded at the gate
    assert _inflight(p).get("delegation") == 1, "a discard settled another write's gauge"
    gate.set()
    for _ in range(200):
        if not _inflight(p).get("delegation"):
            break
        threading.Event().wait(0.01)
    assert _inflight(p).get("delegation") == 0


@pytest.mark.filterwarnings("ignore::pytest.PytestUnhandledThreadExceptionWarning")
def test_exception_outside_yantrikdberror_settles_the_gauge(provider_module):
    """A TypeError from a wrong engine signature is not a YantrikDBError.

    Before, ``{'sync.user|started': 1}`` and ``inflight {'sync.user': 1}`` stayed
    in the counters permanently.
    """
    p = _provider(provider_module, Client(error=TypeError("unexpected keyword")))
    _sync(p)
    assert _inflight(p).get("sync.user") == 0, _inflight(p)
    assert "sync.user|unknown|error" in _outcomes(p), _outcomes(p)


def test_extract_uses_the_result_classifier(provider_module):
    """The extract path must not report a rejected keyed write as persisted."""

    class Conflicting(Client):
        def remember(self, text, **kw):
            self.writes.append(("remember", kw.get("metadata", {})))
            return {"rid": "existing", "idempotent": True, "idempotency_conflict": True}

    p = _provider(provider_module, Conflicting())
    p._config.extraction_enabled = True
    p._config.extraction_tier = "cheap"
    p._extract_and_record("My name is Alice and I live in Berlin.",
                          speaker="user", namespace="ns", snapshot_sid="S1")
    out = _outcomes(p)
    if "sync.extract|started" in out:            # the extractor produced candidates
        assert "sync.extract|failed|conflict" in out, out


def test_delegation_without_a_client_is_counted(provider_module):
    p = _provider(provider_module, Client())
    p._client = None
    p.on_delegation("a task", "a result", child_session_id="c1")
    assert "delegation|discarded|no-client" in _outcomes(p), _outcomes(p)
