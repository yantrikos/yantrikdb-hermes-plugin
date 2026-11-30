"""Recall parameters and candidate visibility — two paths that disagreed.

H1: `_recall_with_base_fallback()` applied `as_of`/`include_superseded` to the own
namespace only. A time-travel recall then mixed historical hits with CURRENT hits from
every fallback namespace (base, shared owner, packs, cross-agent): a complete-looking
answer that is not complete.

H3: the automatic prefetch path did not apply the candidate filter the recall tool
applies, so unconfirmed extracted candidates reached the prompt while the tool hid them.

Both were reproduced with a recording fake client before the fix.
"""
from __future__ import annotations

from unittest.mock import MagicMock, patch


class Recorder:
    def __init__(self, results=None):
        self.calls = []
        self._results = results or [{"rid": "r1", "text": "t", "score": 0.9,
                                     "metadata": {"source": "hermes"}}]

    def recall(self, query, *, namespace=None, top_k=None, domain=None, **kw):
        self.calls.append({"namespace": namespace, "kwargs": kw, "top_k": top_k})
        return {"results": list(self._results)[: (top_k or len(self._results))]}

    def __getattr__(self, name):
        return lambda *a, **k: {}


def _provider(provider_module, client):
    p = provider_module.YantrikDBMemoryProvider()
    with patch.object(provider_module, "make_backend", return_value=client):
        p.initialize("s1", agent_workspace="ws", agent_identity="coder", platform="cli")
    p._fallback_recall_namespaces = lambda: ["fallback-ns"]
    return p


def test_time_window_reaches_every_namespace(provider_module):
    client = Recorder()
    p = _provider(provider_module, client)

    p._recall_with_base_fallback("q", top_k=3, include_superseded=True, as_of=1700000000.0)

    by_ns = {c["namespace"]: c["kwargs"] for c in client.calls}
    assert by_ns[p._namespace]["as_of"] == 1700000000.0
    assert by_ns[p._namespace]["include_superseded"] is True
    assert by_ns["fallback-ns"]["as_of"] == 1700000000.0, "fallback lost the time window"
    assert by_ns["fallback-ns"]["include_superseded"] is True


def test_plain_recall_sends_no_extra_parameters(provider_module):
    """The fix must not add kwargs the engine does not need when nothing is set."""
    client = Recorder()
    p = _provider(provider_module, client)

    p._recall_with_base_fallback("q", top_k=3)

    assert all(c["kwargs"] == {} for c in client.calls)


def test_prefetch_hides_unconfirmed_candidates_by_default(provider_module):
    candidate = {"rid": "x1", "text": "unconfirmed extracted claim", "score": 0.95,
                 "metadata": {"source": "extracted"}}
    client = Recorder(results=[candidate, {"rid": "r1", "text": "canonical memory",
                                           "score": 0.9, "metadata": {"source": "hermes"}}])
    p = _provider(provider_module, client)
    p._config.recall_includes_candidates = False

    p.queue_prefetch("q", session_id="s1")
    p._prefetch_thread.join(10)
    block = p.prefetch("q", session_id="s1")

    assert "canonical memory" in block
    assert "unconfirmed extracted claim" not in block


def test_prefetch_can_opt_into_candidates(provider_module):
    candidate = {"rid": "x1", "text": "unconfirmed extracted claim", "score": 0.95,
                 "metadata": {"source": "extracted"}}
    client = Recorder(results=[candidate])
    p = _provider(provider_module, client)
    p._config.recall_includes_candidates = True

    p.queue_prefetch("q", session_id="s1")
    p._prefetch_thread.join(10)
    block = p.prefetch("q", session_id="s1")

    assert "unconfirmed extracted claim" in block


def test_tool_and_prefetch_agree_on_candidates(provider_module):
    """The two surfaces must not disagree about the same record."""
    candidate = {"rid": "x1", "text": "unconfirmed extracted claim", "score": 0.95,
                 "metadata": {"source": "extracted"}}
    client = Recorder(results=[candidate])
    p = _provider(provider_module, client)
    p._config.recall_includes_candidates = False

    tool_out = p.handle_tool_call("yantrikdb_recall", {"query": "q"})
    p.queue_prefetch("q", session_id="s1")
    p._prefetch_thread.join(10)
    block = p.prefetch("q", session_id="s1")

    assert "unconfirmed extracted claim" not in tool_out
    assert "unconfirmed extracted claim" not in block
