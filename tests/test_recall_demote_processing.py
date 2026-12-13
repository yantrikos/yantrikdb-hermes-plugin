"""`demote` must be *processed*, not just offered.

The engine binds a label to the record's most recent impression and forms a pair
only between opposite polarities of the SAME query. Both facts live in the call
arguments the plugin sends, so these tests assert the calls -- the schema tests
next door only assert the text.

Measured on engine 0.28.0 (wheel): with impressions present, 24 queries each
carrying one positive and one negative label produce 24 episodes and a fit; with
positives only there is no pair at all.
"""
from __future__ import annotations

from unittest.mock import MagicMock


def _provider(module):
    """A provider whose client is a mock: enough to observe the label calls."""
    # Real constructor (cheap, no I/O) so every attribute the recall path reads
    # exists; only the client and the config are swapped for test doubles.
    p = module.YantrikDBMemoryProvider()
    p._client = MagicMock()
    p._client.recall.return_value = {"results": [{"rid": "01aa"}, {"rid": "01bb"}]}
    p._cron_skipped = False
    p._breaker_open = lambda: False  # type: ignore[method-assign]
    p._config = MagicMock()
    p._config.self_tuning_recall = False
    p._config.recall_includes_consolidated = False
    p._config.top_k = 10
    p._config.max_text_len = 4000
    p._recall_feedback_path = None
    p._recall_feedback_lock = None
    p._namespace = "default"
    p._metrics = None
    return p


def _labels(p) -> list[tuple[str, str, str]]:
    return [(c.args[0], c.args[1], c.kwargs.get("query_text", ""))
            for c in p._client.recall_feedback.call_args_list]


def test_demote_sends_an_irrelevant_label_bound_to_the_query(provider_module):
    p = _provider(provider_module)
    p.handle_tool_call("yantrikdb_recall", {"query": "deploy zielraum", "demote": ["01bb"]})
    assert _labels(p) == [("01bb", "irrelevant", "deploy zielraum")], _labels(p)


def test_a_rid_on_both_sides_is_only_positive(provider_module):
    """One record cannot be both sides of one pair -- the engine would skip the
    pair silently, so the call is not made at all."""
    p = _provider(provider_module)
    p.handle_tool_call(
        "yantrikdb_recall",
        {"query": "q", "reinforce": ["01aa"], "demote": ["01aa", "01bb"]},
    )
    labels = _labels(p)
    assert ("01aa", "relevant", "q") in labels
    assert ("01aa", "irrelevant", "q") not in labels, labels
    assert ("01bb", "irrelevant", "q") in labels


def test_a_failing_label_does_not_break_the_recall(provider_module):
    p = _provider(provider_module)
    p._client.recall_feedback.side_effect = RuntimeError("label store down")
    out = p.handle_tool_call("yantrikdb_recall", {"query": "q", "demote": ["01bb"]})
    # The recall's own result must survive a broken label write.
    assert isinstance(out, str) and "01aa" in out, out[:200]
    assert p._client.recall.called
