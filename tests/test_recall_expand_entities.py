"""Opt-in entity-graph expansion: embedded and HTTP backend contracts.

Embedded defaults `expand_entities` to false; the HTTP gateway currently
defaults it to true (RFC 009). The plugin's flag can therefore enable expansion
on both, but cannot disable it over HTTP. Aligning that per-backend difference is
a maintainer decision; these tests pin the current contract on both sides.
"""
from __future__ import annotations

import json
import sys
from unittest.mock import MagicMock

import pytest


@pytest.fixture
def embedded(plugin):
    return sys.modules[plugin[0].__name__ + ".embedded"]


def _embedded_client(embedded):
    cfg = MagicMock()
    cfg.db_path = "/tmp/x.db"
    cfg.namespace = "ns"
    cfg.top_k = 5
    client = object.__new__(embedded.EmbeddedYantrikDBClient)
    client.config = cfg
    client._db = MagicMock()
    client._db.recall.return_value = []
    return client


def test_embedded_expand_entities_reaches_the_engine(embedded):
    c = _embedded_client(embedded)
    c.recall("q", expand_entities=True)
    assert c._db.recall.call_args.kwargs["expand_entities"] is True


def test_plain_embedded_recall_does_not_send_expand_entities(embedded):
    """Absence, not False, is the compatibility contract for older engines."""
    c = _embedded_client(embedded)
    c.recall("q")
    assert "expand_entities" not in c._db.recall.call_args.kwargs


def test_as_of_refuses_expand_entities(embedded):
    c = _embedded_client(embedded)
    with pytest.raises(embedded.YantrikDBClientError):
        c.recall("q", as_of=1.0, expand_entities=True)


def test_as_of_refuses_include_superseded_too(embedded):
    c = _embedded_client(embedded)
    with pytest.raises(embedded.YantrikDBClientError):
        c.recall("q", as_of=1.0, include_superseded=True)


def _provider(provider_module):
    p = object.__new__(provider_module.YantrikDBMemoryProvider)
    p._cron_skipped = False
    p._client = MagicMock()
    p._client.recall.return_value = {"results": []}
    p._config = MagicMock()
    p._config.top_k = 5
    p._config.recall_includes_candidates = False
    p._namespace = "ns"
    p._breaker_open = lambda: False
    p._record_success = lambda: None
    p._record_failure = lambda: None
    p._record_recall_feedback = lambda *a, **k: None
    p._recall_feedback_path = None
    p._fallback_recall_namespaces = lambda: ["base"]
    return p


def test_provider_recall_forwards_expand_to_scoped_and_fallback(provider_module):
    p = _provider(provider_module)
    out = json.loads(p.handle_tool_call(
        "yantrikdb_recall", {"query": "q", "expand_entities": True}
    ))
    assert "error" not in out
    calls = p._client.recall.call_args_list
    assert {c.kwargs["namespace"] for c in calls} == {"ns", "base"}
    assert all(c.kwargs["expand_entities"] is True for c in calls)


def test_provider_as_of_plus_expand_is_refused_before_the_client(provider_module):
    p = _provider(provider_module)
    out = json.loads(p.handle_tool_call(
        "yantrikdb_recall",
        {"query": "q", "as_of": 1797000000, "expand_entities": True},
    ))
    assert "as_of and expand_entities" in json.dumps(out)
    assert p._client.recall.call_count == 0


def test_provider_as_of_plus_include_superseded_is_refused(provider_module):
    p = _provider(provider_module)
    out = json.loads(p.handle_tool_call(
        "yantrikdb_recall",
        {"query": "q", "as_of": 1797000000, "include_superseded": True},
    ))
    assert "as_of and include_superseded" in json.dumps(out)
    assert p._client.recall.call_count == 0


def _http_client(client_module):
    cfg = MagicMock()
    cfg.namespace = "ns"
    cfg.top_k = 5
    client = object.__new__(client_module.YantrikDBClient)
    client.config = cfg
    captured: dict = {}
    client._request = lambda method, path, body=None, params=None: (
        captured.update(body or {}) or {"results": []}
    )
    return client, captured


def test_http_client_sends_expand_entities_only_when_true(client_module):
    """The gateway defaults to true; the flag can enable, never disable.

    Sending false by default would change existing HTTP recall behavior; that is
    the maintainer's decision. This pins today's contract.
    """
    c, captured = _http_client(client_module)
    c.recall("q")
    assert "expand_entities" not in captured
    c.recall("q", expand_entities=True)
    assert captured["expand_entities"] is True
