"""`demote` is the negative half of a preference pair.

The engine forms a pair only between a positive and a negative label of the SAME
query (engine/learning.rs, `load_preference_episodes`), and a label binds only to
a record that has a recent impression (`record_ranking_label` ->
`latest_impression_episode`). The recall tool could express "these proved useful"
and nothing else, so half of every pair was missing by construction.

Measured on engine 0.28.0 through a built wheel: 24 queries, each one positive and
one negative label, `skip_reinforce=False` -> 24 episodes, 48 explicit labels, a
fit, a validation pass and a swap decision. With positives only, the same harness
yields no pair at all.
"""
from __future__ import annotations

import pytest


def _schema(provider_module) -> dict:
    provider = provider_module.YantrikDBMemoryProvider()
    for tool in provider.get_tool_schemas():
        if tool.get("name", "").endswith("recall"):
            return tool["parameters"]["properties"]
    raise AssertionError("no recall tool")


def test_demote_is_offered_with_the_pair_requirement_in_its_text(provider_module):
    desc = _schema(provider_module)["demote"]["description"].lower()
    assert "negative" in desc, desc
    assert "pair" in desc, desc
    assert "impression" in desc, desc


def test_demote_is_an_array_of_rids(provider_module):
    prop = _schema(provider_module)["demote"]
    assert prop["type"] == "array"
    assert prop["items"]["type"] == "string"
