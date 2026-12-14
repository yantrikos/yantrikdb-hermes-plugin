"""Smoke test for benchmarks/longmemeval_retrieval.py on a two-session synthetic haystack.

The harness drives a real provider through the host hooks, so the end-to-end case
needs the native engine and runs in a subprocess: the harness installs its own
``hermes_constants`` stub, which must not leak into this test process. The pure
helpers are tested in-process.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

try:
    from _engine_probe import engine_skipif as _engine_gate
except ImportError:  # pragma: no cover
    from tests._engine_probe import engine_skipif as _engine_gate

_BENCH = Path(__file__).resolve().parent.parent / "benchmarks"
_SCRIPT = _BENCH / "longmemeval_retrieval.py"

_DATA = [
    {
        "question_id": "smoke_q1",
        "question_type": "single-session-user",
        "question": "What breed is my dog Biscuit?",
        "answer": "golden retriever",
        "answer_session_ids": ["sess_dog"],
        "haystack_session_ids": ["sess_bike", "sess_dog"],
        "haystack_dates": ["2023/05/20 (Sat) 02:21", "2023/05/22 (Mon) 10:05"],
        "haystack_sessions": [
            [
                {"role": "user", "content": "I just bought a carbon road bike for commuting."},
                {"role": "assistant", "content": "Nice. Do you want tips on bike maintenance?"},
                {"role": "user", "content": "Yes, how often should I oil the chain?"},
                {"role": "assistant", "content": "Every few hundred kilometres is typical."},
            ],
            [
                {"role": "user", "content": "My dog Biscuit is a golden retriever and loves swimming."},
                {"role": "assistant", "content": "Golden retrievers usually love water."},
            ],
        ],
    },
]


def _helpers():
    sys.path.insert(0, str(_BENCH))
    import longmemeval_retrieval as harness  # noqa: E402

    return harness


def test_exchanges_pair_user_with_following_assistant_turns():
    h = _helpers()
    sess = [
        {"role": "assistant", "content": "leading greeting"},
        {"role": "user", "content": "u1"},
        {"role": "assistant", "content": "a1"},
        {"role": "assistant", "content": "a1b"},
        {"role": "user", "content": "u2"},
    ]
    assert h.exchanges(sess) == [(1, "u1", "a1\n\na1b"), (4, "u2", "")]


def test_block_sessions_maps_bullets_in_block_order():
    h = _helpers()
    block = "## From memory\n- second fact _(score 0.50)_\n- first fact _(score 0.45)_"
    records = [("first fact", "s1"), ("second fact", "s2"), ("absent", "s3")]
    assert h._block_sessions(block, records) == ["s2", "s1"]
    assert h._block_sessions("", records) == []


def test_block_sessions_reads_dated_bullets():
    """#163 bullets lead with ``[YYYY-MM-DD, role]``; the mapping must still find them."""
    h = _helpers()
    block = ("## From memory\n- [2023-05-22, user] second fact _(score 0.50)_\n"
             "- [2023-05-20] first fact _(score 0.45)_")
    records = [("first fact", "s1"), ("second fact", "s2")]
    assert h._block_sessions(block, records) == ["s2", "s1"]


@pytest.mark.skipif(_engine_gate(), reason="native yantrikdb engine wheel not installed")
def test_harness_end_to_end_on_synthetic_sessions(tmp_path):
    data = tmp_path / "data.json"
    data.write_text(json.dumps(_DATA), encoding="utf-8")
    out = tmp_path / "out.jsonl"
    env = {k: v for k, v in os.environ.items()
           if not k.startswith("YANTRIKDB_") and k != "PYTHONPATH"}
    cmd = [sys.executable, str(_SCRIPT), str(data), str(out)]

    proc = subprocess.run(cmd, cwd=tmp_path, env=env, capture_output=True, text=True,
                          timeout=300)
    assert proc.returncode == 0, proc.stderr[-4000:]
    rows = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 1
    row = rows[0]
    for key in ("qid", "type", "ranked", "gold", "n_sessions", "ingest_s", "recall_ms",
                "prefetch_nonempty", "prefetch_ranked", "timestamps"):
        assert key in row
    assert row["qid"] == "smoke_q1"
    assert row["n_sessions"] == 2
    assert row["timestamps"] == "live"
    assert row["top_hit_created_at"] > 1.7e9  # stamped now, not on the session date
    # Every user turn went through sync_turn and was persisted before recall.
    assert row["user_turns"] == 3
    assert row["sync_persisted"] == 3
    # Hits map back to the haystack's own session ids, gold first.
    assert set(row["ranked"]) <= {"sess_bike", "sess_dog"}
    assert row["ranked"][0] == "sess_dog"
    assert row["unmapped_hits"] == 0
    assert isinstance(row["prefetch_nonempty"], bool)

    # Resumable: a second run skips the qid already written.
    proc = subprocess.run(cmd + ["--backdate"], cwd=tmp_path, env=env, capture_output=True,
                          text=True, timeout=300)
    assert proc.returncode == 0, proc.stderr[-4000:]
    assert len(out.read_text(encoding="utf-8").splitlines()) == 1

    # Backdating shim: a fresh output with --backdate is labelled as such.
    out2 = tmp_path / "out2.jsonl"
    proc = subprocess.run(
        [sys.executable, str(_SCRIPT), str(data), str(out2), "--backdate"],
        cwd=tmp_path, env=env, capture_output=True, text=True, timeout=300,
    )
    assert proc.returncode == 0, proc.stderr[-4000:]
    row2 = json.loads(out2.read_text(encoding="utf-8").splitlines()[0])
    assert row2["timestamps"] == "backdated"
    # 2023/05/22 10:05 UTC + message index 0: the shim reached the engine write.
    assert row2["top_hit_created_at"] == pytest.approx(1684749900.0, abs=1.0)
    assert row2["ranked"][0] == "sess_dog"


def test_pack_coverage_counts_whole_evidence_turns_only():
    h = _helpers()
    entry = json.loads(json.dumps(_DATA[0]))
    entry["haystack_sessions"][1][0]["has_answer"] = True
    entry["haystack_sessions"][0][0]["has_answer"] = True  # not an answer session: ignored
    ev = h.evidence_turns(entry)
    assert ev == ["My dog Biscuit is a golden retriever and loves swimming."]
    pack = "[2023-05-22 10:05 · user · turn 0]\nMy dog Biscuit is a golden\nretriever and loves swimming.\n"
    assert h.pack_coverage(pack, ev) == {"all": True, "n_ev": 1, "n_in": 1}
    clipped = "My dog Biscuit is a golden retriever"
    assert h.pack_coverage(clipped, ev) == {"all": False, "n_ev": 1, "n_in": 0}
    assert h.pack_coverage(pack, [])["all"] is False


@pytest.mark.skipif(_engine_gate(), reason="native yantrikdb engine wheel not installed")
def test_harness_scores_evidence_packs(tmp_path):
    entry = json.loads(json.dumps(_DATA[0]))
    entry["haystack_sessions"][1][0]["has_answer"] = True
    data = tmp_path / "data.json"
    data.write_text(json.dumps([entry]), encoding="utf-8")
    out = tmp_path / "out.jsonl"
    env = {k: v for k, v in os.environ.items()
           if not k.startswith("YANTRIKDB_") and k != "PYTHONPATH"}
    proc = subprocess.run(
        [sys.executable, str(_SCRIPT), str(data), str(out), "--config", "capture=conversation",
         "--config", "recall_rerank=false",
         "--pack-modes", "hits,mixed,sessions", "--pack-budgets", "1000,8000"],
        cwd=tmp_path, env=env, capture_output=True, text=True, timeout=300)
    assert proc.returncode == 0, proc.stderr[-4000:]
    row = json.loads(out.read_text(encoding="utf-8").splitlines()[0])
    assert set(row["pack"]) == {f"{m}@{b}" for m in ("hits", "mixed", "sessions") for b in (1000, 8000)}
    for key, cell in row["pack"].items():
        assert cell["n_ev"] == 1 and cell["chars"] <= int(key.split("@")[1])
    assert row["pack"]["hits@8000"]["all"] is True
