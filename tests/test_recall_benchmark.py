"""Regression guard for recall quality + self-tuning lift.

Runs the real recall benchmark against an embedded YantrikDB and asserts a
conservative floor so a ranking regression (or a broken self-tuning re-rank)
fails CI. Skips cleanly when the native engine wheel isn't installed — CI's
unit lane mocks the engine, so this only runs where a real ``yantrikdb``
wheel is present (local dev, the e2e lane).
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

try:
    from _engine_probe import engine_available
except ImportError:  # pragma: no cover
    from tests._engine_probe import engine_available

# The benchmark needs the REAL native engine, not the mocked one the rest of
# the suite uses. Skip when it's absent or when `import yantrikdb` would
# resolve to the plugin dir (no native submodule) instead of the wheel.
_REPO = Path(__file__).resolve().parent.parent
_BENCH = _REPO / "benchmarks"


# Die Verfuegbarkeitsprobe liegt zentral: eine prozessweite Antwort,
# unabhaengig davon, welches Paket schon importiert ist.
_engine_available = engine_available



# A skip is honest in a unit lane and dishonest in a lane that claims to test the
# engine: `YANTRIKDB_REQUIRE_NATIVE_ENGINE=1` turns it into a collection error
# instead of hundred silent absences (see tests/_engine_probe.py).
try:  # pytest puts tests/ on sys.path; a direct import does not
    from _engine_probe import engine_skipif as _engine_gate
except ImportError:  # pragma: no cover
    from tests._engine_probe import engine_skipif as _engine_gate

pytestmark = pytest.mark.skipif(
    _engine_gate(), reason="native yantrikdb engine wheel not installed",
)


@pytest.fixture(scope="module")
def bench():
    sys.path.insert(0, str(_BENCH))
    import _bootstrap  # noqa: E402
    import run_recall_bench as runner  # noqa: E402

    dataset = json.loads((_BENCH / "dataset.json").read_text(encoding="utf-8"))
    return _bootstrap, runner, dataset


def test_baseline_recall_floor(bench):
    _bootstrap, runner, dataset = bench
    provider = _bootstrap.make_provider(
        env={"YANTRIKDB_SELF_TUNING_RECALL": "false"},
    )
    id_to_rid = runner._ingest(provider, dataset["corpus"])
    assert len(id_to_rid) == len(dataset["corpus"])  # every memory stored
    report = runner.evaluate(provider, dataset, id_to_rid)

    # Conservative floors — current run is recall@3≈1.0, MRR≈0.93. A drop
    # below these means a real ranking regression, not noise.
    assert report["recall_at_k"][3] >= 0.85
    assert report["recall_at_k"][5] >= 0.90
    assert report["mrr"] >= 0.75


def test_self_tuning_lift_is_nonnegative(bench):
    _bootstrap, runner, dataset = bench
    provider = _bootstrap.make_provider(
        env={"YANTRIKDB_SELF_TUNING_RECALL": "true"},
    )
    id_to_rid = runner._ingest(provider, dataset["corpus"])
    before = runner.evaluate(provider, dataset, id_to_rid, reinforce_after=True)
    after = runner.evaluate(provider, dataset, id_to_rid)

    # Reinforcing the gold memory of each query must never HURT ranking, and
    # should not lower recall@1. (We assert non-negativity rather than a
    # fixed lift so the test is robust to embedder/engine version drift.)
    assert after["mrr"] >= before["mrr"] - 1e-9
    assert after["recall_at_k"][1] >= before["recall_at_k"][1] - 1e-9
