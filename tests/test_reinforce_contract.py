"""The `reinforce` description must name the learning loop, not deny it.

The tool description used to read: "Only takes effect when self-tuning recall is
enabled (YANTRIKDB_SELF_TUNING_RECALL=true); otherwise ignored."

The code disagrees. `handle_tool_call` sends the engine label
(`client.recall_feedback`) unconditionally and gates only the *local* re-rank
boost on self-tuning -- because `run_learning()` counts exactly those label rows.
Measured on a production store: 58,432 recall impressions, 63 ranking labels,
**0** recall_feedback rows, and a learning report reading
"0 preference-bearing episodes < 50 required".

A description that calls the argument "ignored" discourages the one action that
feeds the loop explicit labels. (The engine also counts implicit `caller_used` and
`rejected_refine` labels, but explicit ones carry full weight and lower the
learning gate from 50 episodes to 20.) This test pins the text to the behaviour so it cannot drift back.
"""
from __future__ import annotations


def _recall_tool(provider_module) -> dict:
    provider = provider_module.YantrikDBMemoryProvider()
    for tool in provider.get_tool_schemas():
        if tool.get("name", "").endswith("recall"):
            return tool
    raise AssertionError("no recall tool in the schema")


def test_reinforce_description_names_the_learning_loop(provider_module):
    props = _recall_tool(provider_module)["parameters"]["properties"]
    desc = props["reinforce"]["description"].lower()
    assert "learning" in desc, desc
    assert "label" in desc, desc


def test_reinforce_description_does_not_call_the_argument_ignored(provider_module):
    """It is not ignored: the engine label goes out regardless of self-tuning."""
    props = _recall_tool(provider_module)["parameters"]["properties"]
    desc = props["reinforce"]["description"].lower()
    assert "ignored" not in desc, desc
    # The local boost IS gated; the text must still say so.
    assert "self-tuning" in desc or "self_tuning" in desc, desc
