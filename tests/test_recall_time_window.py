"""Native time-window vs post-filter recall: provider, clients, boundary.

Embedded applies the window before top-k (`time_window`); the HTTP server has
no such field, so HTTP keeps the post-filter and may return fewer than top_k.
"""
from __future__ import annotations

import datetime as dt
import json
import math
import sys
from unittest.mock import MagicMock

import pytest

UTC = dt.UTC
SINCE = dt.datetime(2026, 8, 25, tzinfo=UTC).timestamp()
UNTIL = dt.datetime(2026, 8, 27, tzinfo=UTC).timestamp()
SINCE_ISO = "2026-08-25T00:00:00Z"
UNTIL_ISO = "2026-08-27T00:00:00Z"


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


def _provider(provider_module, *, supports_time_window: bool):
    p = object.__new__(provider_module.YantrikDBMemoryProvider)
    p._cron_skipped = False
    p._client = MagicMock()
    p._client.supports_time_window = supports_time_window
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


def test_embedded_provider_forwards_native_window_scoped_and_fallback(provider_module):
    p = _provider(provider_module, supports_time_window=True)
    p.handle_tool_call(
        "yantrikdb_recall",
        {"query": "q", "since": SINCE_ISO, "until": UNTIL_ISO},
    )
    calls = p._client.recall.call_args_list
    assert {c.kwargs["namespace"] for c in calls} == {"ns", "base"}
    end = math.nextafter(UNTIL, -math.inf)
    for c in calls:
        assert c.kwargs["time_window"] == (SINCE, end)
        assert c.kwargs["time_window"][1] < UNTIL


def test_one_sided_windows_map_to_open_ends(provider_module):
    p = _provider(provider_module, supports_time_window=True)
    p.handle_tool_call("yantrikdb_recall", {"query": "q", "since": SINCE_ISO})
    assert p._client.recall.call_args_list[0].kwargs["time_window"] == (SINCE, math.inf)

    p2 = _provider(provider_module, supports_time_window=True)
    p2.handle_tool_call("yantrikdb_recall", {"query": "q", "until": UNTIL_ISO})
    tw = p2._client.recall.call_args_list[0].kwargs["time_window"]
    assert tw[0] == 0.0
    assert tw[1] == math.nextafter(UNTIL, -math.inf)


def test_http_provider_keeps_post_filter_and_does_not_send_time_window(provider_module):
    p = _provider(provider_module, supports_time_window=False)
    p._client.recall.return_value = {
        "results": [
            {"rid": "before", "created_at": SINCE + 10},
            {"rid": "at_until", "created_at": UNTIL},
            {"rid": "after", "created_at": UNTIL + 10},
        ]
    }
    out = json.loads(p.handle_tool_call(
        "yantrikdb_recall",
        {"query": "q", "since": SINCE_ISO, "until": UNTIL_ISO},
    ))
    assert "time_window" not in p._client.recall.call_args.kwargs
    assert [r["rid"] for r in out["results"]] == ["before"]


def test_as_of_plus_time_window_uses_post_filter(provider_module):
    """as_of (belief axis) + since/until (creation axis) stays a valid query.

    recall_as_of takes no native window, so the provider recalls at the instant
    and post-filters created_at; it must not refuse the combination.
    """
    p = _provider(provider_module, supports_time_window=True)
    p._client.recall.return_value = {
        "results": [
            {"rid": "inside", "created_at": SINCE + 10},
            {"rid": "outside", "created_at": UNTIL + 10},
        ]
    }
    out = json.loads(p.handle_tool_call(
        "yantrikdb_recall",
        {"query": "q", "as_of": 1797000000, "since": SINCE_ISO, "until": UNTIL_ISO},
    ))
    kw = p._client.recall.call_args.kwargs
    assert "time_window" not in kw
    assert kw["as_of"] == 1797000000
    assert [r["rid"] for r in out["results"]] == ["inside"]


def test_embedded_client_forwards_time_window(embedded):
    c = _embedded_client(embedded)
    c.recall("q", time_window=(SINCE, UNTIL))
    assert c._db.recall.call_args.kwargs["time_window"] == (SINCE, UNTIL)


def test_embedded_client_refuses_time_window_with_as_of(embedded):
    c = _embedded_client(embedded)
    with pytest.raises(embedded.YantrikDBClientError):
        c.recall("q", as_of=1.0, time_window=(SINCE, UNTIL))


def test_real_engine_excludes_a_record_stamped_exactly_at_until(embedded):
    """The provider maps until to nextafter(until, -inf); the engine then drops
    a row whose created_at equals until (engine window is inclusive on both
    ends). This is the boundary the plugin contract is built on."""
    if embedded.find_engine_ext_path() is None:
        pytest.skip("real yantrikdb engine not installed (CI: engine-contract job)")
    Engine = embedded.load_engine_yantrikdb_class()
    db = Engine(":memory:", 8)
    vec = [0.1] * 8
    db.record("before", embedding=vec, namespace="ns", created_at=SINCE)
    db.record("at_until", embedding=vec, namespace="ns", created_at=UNTIL)
    db.record("after", embedding=vec, namespace="ns", created_at=UNTIL + 10)
    rs = db.recall(
        query_embedding=vec, top_k=10, namespace="ns", skip_reinforce=True,
        time_window=(SINCE, math.nextafter(UNTIL, -math.inf)),
    )
    texts = [r.get("text") for r in rs]
    assert "before" in texts
    assert "at_until" not in texts
    assert "after" not in texts
    db.close()
