"""The two read knobs the engine has and the client did not expose.

Found while investigating an incident where a measurement harness could not ask
for a read-only recall: every `recall()` reinforces the hits it returns
(`access_count`, `last_access`, `half_life`). 14,710 reinforcements landed on a
production store from what was meant to be a read.

The second knob matters for the opposite reason: the engine admits
`consolidation_status = 'consolidated'` rows only when `include_consolidated` is
set, so without it consolidation silently removes sources from recall.

These tests pin the forwarding and the HTTP refusal; the engine itself is mocked
(its own suite covers behaviour).
"""
from __future__ import annotations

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


def test_embedded_skip_reinforce_reaches_the_engine(embedded):
    c = _embedded_client(embedded)
    c.recall("q", skip_reinforce=True)
    assert c._db.recall.call_args.kwargs["skip_reinforce"] is True


def test_embedded_include_consolidated_reaches_the_engine(embedded):
    c = _embedded_client(embedded)
    c.recall("q", include_consolidated=True)
    assert c._db.recall.call_args.kwargs["include_consolidated"] is True


def test_embedded_defaults_stay_false(embedded):
    c = _embedded_client(embedded)
    c.recall("q")
    kw = c._db.recall.call_args.kwargs
    assert kw["skip_reinforce"] is False
    assert kw["include_consolidated"] is False


def test_http_refuses_skip_reinforce_instead_of_ignoring_it(client_module):
    """Silently dropping it would give a writing recall to a caller who asked
    for a read-only one — the failure mode this knob exists to prevent."""
    cfg = MagicMock()
    cfg.namespace = "ns"
    cfg.top_k = 5
    c = object.__new__(client_module.YantrikDBClient)
    c.config = cfg
    with pytest.raises(Exception) as exc:
        c.recall("q", skip_reinforce=True)
    assert "embedded" in str(exc.value)


def test_http_sends_include_consolidated_only_when_asked(client_module):
    cfg = MagicMock()
    cfg.namespace = "ns"
    cfg.top_k = 5
    c = object.__new__(client_module.YantrikDBClient)
    c.config = cfg
    c._request = MagicMock(return_value={"results": []})
    c.recall("q")
    assert "include_consolidated" not in c._request.call_args.args[2]
    c.recall("q", include_consolidated=True)
    assert c._request.call_args.args[2]["include_consolidated"] is True
