"""A test run must not depend on the machine it runs on.

The autouse `_clean_yantrikdb_env` fixture clears every `YANTRIKDB_*` variable
before each test. This module proves it from the outside, in a subprocess, so the
proof cannot be satisfied by the fixture under test.
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]

# A variable the fixture's old enumeration never listed, and that changes what a
# prefetch test sees: with it set, the prefetch filters everything away.
LEAK = ("YANTRIKDB_AUTO_RECALL_MIN_SCORE", "0.99")
TARGET = "tests/test_recall_params_and_candidates.py::test_prefetch_overfetches_before_filtering"


def _run(extra_env: dict[str, str]) -> subprocess.CompletedProcess[str]:
    env = {k: v for k, v in os.environ.items() if not k.startswith("YANTRIKDB_")}
    env.update(extra_env)
    env["PYTHONPATH"] = str(REPO)
    return subprocess.run(
        [sys.executable, "-m", "pytest", TARGET, "-q", "-p", "no:cacheprovider"],
        cwd=REPO, env=env, capture_output=True, text=True, timeout=300,
    )


def test_a_leaked_setting_cannot_change_the_outcome():
    clean = _run({})
    assert clean.returncode == 0, clean.stdout[-2000:]

    leaked = _run({LEAK[0]: LEAK[1]})
    assert leaked.returncode == 0, (
        f"{LEAK[0]} leaked from the environment into the test run:\n"
        f"{leaked.stdout[-2000:]}"
    )
