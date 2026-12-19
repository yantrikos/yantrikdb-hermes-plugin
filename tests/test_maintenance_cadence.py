"""Periodic maintenance cadence: a session-scoped counter against a process-scoped marker.

The cadence compares ``self._turn_number`` (per session — Hermes passes
``agent._user_turn_count``, which starts again at 1 in a new session) with
``self._last_maintenance_turn``. That marker is written in exactly two places:
``__init__`` (0) and the successful path of ``_maybe_run_periodic_maintenance``.

``initialize()`` — called once per session on the same provider instance — never
resets it. So after one long session pushes the marker to N, every later session
in the same process starts at turn 1 and satisfies ``turn - N < cadence`` for its
whole lifetime: periodic maintenance is dead until the process restarts.

These tests drive the real ``_maybe_run_periodic_maintenance`` with a mock backend
(no engine, no store, no sleeps).
"""

from __future__ import annotations

import time
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

CADENCE = 40
MIN_INTERVAL = 1800


@pytest.fixture
def mock_client(client_module) -> MagicMock:
    c = MagicMock(spec=client_module.YantrikDBClient)
    c.health.return_value = {"status": "ok"}
    c.think.return_value = {"consolidation_count": 0, "conflicts_found": 0}
    return c


def _provider(provider_module, mock_client, monkeypatch, home: Path, session_id="s1"):
    monkeypatch.setenv("YANTRIKDB_MODE", "http")
    monkeypatch.setenv("YANTRIKDB_TOKEN", "ydb_test")
    monkeypatch.setenv("YANTRIKDB_MAINTENANCE_CADENCE_TURNS", str(CADENCE))
    monkeypatch.setenv("YANTRIKDB_MAINTENANCE_MIN_INTERVAL_SECONDS", str(MIN_INTERVAL))
    p = provider_module.YantrikDBMemoryProvider()
    with patch.object(provider_module, "make_backend", return_value=mock_client):
        p.initialize(session_id, agent_workspace="ws", agent_identity="coder",
                     platform="cli", hermes_home=str(home))
    return p


def _session(provider_module, mock_client, monkeypatch, home: Path, session_id: str, p=None):
    """Re-initialize the *same* provider for a new session, like the gateway does."""
    p = p or provider_module.YantrikDBMemoryProvider()
    with patch.object(provider_module, "make_backend", return_value=mock_client):
        p.initialize(session_id, agent_workspace="ws", agent_identity="coder",
                     platform="cli", hermes_home=str(home))
    return p


def _open_floor(p) -> None:
    """Make the wall-clock gate deterministic.

    The gate compares ``time.monotonic()`` with ``_last_maintenance_at``, which
    starts at 0.0. On a freshly booted CI runner ``monotonic()`` is smaller than
    the minimum interval, so "no pass has happened yet" reads as "a pass just
    happened" — the test would measure the host's uptime, not the code.
    """
    p._last_maintenance_at = time.monotonic() - (MIN_INTERVAL + 60)


def _drive(p, first_turn: int, last_turn: int, runs: list[str]):
    """Call the cadence hook once per turn, the way on_turn_start does."""
    fired = []
    for turn in range(first_turn, last_turn + 1):
        before = len(runs)
        p._turn_number = turn
        p._maybe_run_periodic_maintenance()
        thread = p._maintenance_thread
        if thread is not None:
            thread.join(timeout=2)
        if len(runs) > before:
            fired.append(turn)
    return fired


def _record_runs(p, runs: list[str]) -> None:
    def fake_run(reason: str, **kwargs) -> bool:
        runs.append(reason)
        return True

    p._run_maintenance = fake_run


def test_initialize_resets_turn_marker(provider_module, mock_client, monkeypatch, tmp_path):
    """A new session must not inherit the previous session's turn marker."""
    p = _provider(provider_module, mock_client, monkeypatch, tmp_path, session_id="long")
    p._last_maintenance_turn = 150  # a long session has already claimed the slot

    _session(provider_module, mock_client, monkeypatch, tmp_path, "short", p=p)

    assert p._last_maintenance_turn == 0, (
        "initialize() kept the previous session's marker; the next session can "
        "never reach the cadence threshold"
    )


def test_short_session_after_long_session_still_runs(provider_module, mock_client, monkeypatch, tmp_path):
    """The reported failure: 78 turns in a session that follows a long one."""
    runs: list[str] = []
    p = _provider(provider_module, mock_client, monkeypatch, tmp_path, session_id="long")
    _record_runs(p, runs)
    _open_floor(p)

    assert _drive(p, 150, 150, runs) == [150], "the long session should have run once"
    assert p._last_maintenance_turn == 150

    # A session boundary an hour later: same instance, new turn counter.
    p._last_maintenance_at = time.monotonic() - (MIN_INTERVAL + 60)
    p = _session(provider_module, mock_client, monkeypatch, tmp_path, "short", p=p)
    _record_runs(p, runs)

    fired = _drive(p, 1, 78, runs)
    assert fired == [CADENCE], (
        f"expected one pass at turn {CADENCE} in the new session, got {fired or 'none'} — "
        "the process-scoped marker starved the session-scoped counter"
    )


def test_min_interval_holds_across_sessions(provider_module, mock_client, monkeypatch, tmp_path):
    """Resetting the turn marker must not defeat the wall-clock floor."""
    runs: list[str] = []
    p = _provider(provider_module, mock_client, monkeypatch, tmp_path, session_id="a")
    _record_runs(p, runs)
    _open_floor(p)
    assert _drive(p, 40, 40, runs) == [40]

    # New session immediately after: the interval has not elapsed.
    p = _session(provider_module, mock_client, monkeypatch, tmp_path, "b", p=p)
    _record_runs(p, runs)
    assert _drive(p, 1, 50, runs) == [], "the min-interval floor must still suppress the pass"


def test_resumed_session_runs_when_the_interval_has_passed(provider_module, mock_client, monkeypatch, tmp_path):
    """Re-initializing the same session is a session start too."""
    runs: list[str] = []
    p = _provider(provider_module, mock_client, monkeypatch, tmp_path, session_id="resumed")
    _record_runs(p, runs)
    _open_floor(p)
    assert _drive(p, 45, 45, runs) == [45]
    assert p._last_maintenance_turn == 45

    p._last_maintenance_at = time.monotonic() - (MIN_INTERVAL + 60)
    p = _session(provider_module, mock_client, monkeypatch, tmp_path, "resumed", p=p)
    _record_runs(p, runs)
    assert _drive(p, 46, 60, runs) == [46], "a resumed session must be able to run again"
