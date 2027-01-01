"""Periodic maintenance must say why it did not run, and how it ended.

Before this change every gate in `_maybe_run_periodic_maintenance` returned
silently, and the caller claimed the cadence slot *before* starting the pass.
A skipped pass, a failed pass and an idle feature all looked the same from the
outside — the same blind spot issue #87 fixed one layer lower (a failed think()
logged at DEBUG for a month).

The state machine is deliberately small: idle | skipped | running | completed |
failed, plus `_maintenance_skip_reason` naming the gate.
"""

from __future__ import annotations

import logging
import threading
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


def _provider(provider_module, mock_client, monkeypatch, home: Path):
    monkeypatch.setenv("YANTRIKDB_MODE", "http")
    monkeypatch.setenv("YANTRIKDB_TOKEN", "ydb_test")
    monkeypatch.setenv("YANTRIKDB_MAINTENANCE_CADENCE_TURNS", str(CADENCE))
    monkeypatch.setenv("YANTRIKDB_MAINTENANCE_MIN_INTERVAL_SECONDS", str(MIN_INTERVAL))
    p = provider_module.YantrikDBMemoryProvider()
    with patch.object(provider_module, "make_backend", return_value=mock_client):
        p.initialize("s1", agent_workspace="ws", agent_identity="coder",
                     platform="cli", hermes_home=str(home))
    return p


def _open_floor(p) -> None:
    """Make the wall-clock gate deterministic.

    ``_last_maintenance_at`` starts at 0.0 and the gate compares it with
    ``time.monotonic()``. On a freshly booted CI runner the uptime is smaller
    than the minimum interval, so "no pass yet" reads as "a pass just
    happened" — the test would measure the host, not the code.
    """
    p._last_maintenance_at = time.monotonic() - (MIN_INTERVAL + 60)


def _tick(p, turn: int):
    p._turn_number = turn
    p._maybe_run_periodic_maintenance()
    thread = p._maintenance_thread
    if thread is not None:
        thread.join(timeout=2)


def test_below_cadence_names_its_gate(provider_module, mock_client, monkeypatch, tmp_path):
    p = _provider(provider_module, mock_client, monkeypatch, tmp_path)
    _tick(p, 1)
    assert p._maintenance_state == "skipped"
    assert p._maintenance_skip_reason == "below_cadence"


def test_skip_reason_is_logged_once_per_session(provider_module, mock_client, monkeypatch, tmp_path, caplog):
    p = _provider(provider_module, mock_client, monkeypatch, tmp_path)
    with caplog.at_level(logging.INFO):
        for turn in range(1, 11):
            _tick(p, turn)

    lines = [r for r in caplog.records if "periodic maintenance skipped: below_cadence" in r.getMessage()]
    assert len(lines) == 1, f"expected one INFO line per session, got {len(lines)}"
    assert lines[0].levelno == logging.INFO


def test_cron_session_names_its_gate(provider_module, mock_client, monkeypatch, tmp_path):
    p = _provider(provider_module, mock_client, monkeypatch, tmp_path)
    p._cron_skipped = True
    _tick(p, 100)
    assert p._maintenance_skip_reason == "cron_session"


def test_open_breaker_names_its_gate(provider_module, mock_client, monkeypatch, tmp_path):
    p = _provider(provider_module, mock_client, monkeypatch, tmp_path)
    p._breaker_open = lambda: True
    _open_floor(p)
    _tick(p, CADENCE)
    assert p._maintenance_skip_reason == "breaker_open"


def test_completed_pass_is_recorded(provider_module, mock_client, monkeypatch, tmp_path):
    p = _provider(provider_module, mock_client, monkeypatch, tmp_path)
    p._run_maintenance = lambda reason, **kw: True
    _open_floor(p)
    _tick(p, CADENCE)
    assert p._maintenance_state == "completed"
    assert p._maintenance_skip_reason == ""
    assert p._last_maintenance_turn == CADENCE


def test_skipped_caller_does_not_mask_a_running_pass(provider_module, mock_client, monkeypatch, tmp_path):
    """A lock-busy caller reports its own skip, but not as the running state."""
    p = _provider(provider_module, mock_client, monkeypatch, tmp_path)
    p._maintenance_state = "running"
    p._maintenance_lock.acquire()
    try:
        outcome: list[str] = []
        ok = p._run_maintenance(reason="probe", outcome=outcome)
        assert ok is False
        assert outcome == ["skipped"]
        assert p._maintenance_state == "running", \
            "a skipped caller overwrote the state of the pass that holds the lock"
    finally:
        p._maintenance_lock.release()


def test_every_skip_in_run_maintenance_names_its_gate(provider_module, mock_client, monkeypatch, tmp_path):
    """A skip that becomes the shown state carries a reason, never a stale one."""
    p = _provider(provider_module, mock_client, monkeypatch, tmp_path)
    p._maintenance_skip_reason = "stale-from-an-earlier-pass"

    p._breaker_open = lambda: True
    assert p._run_maintenance(reason="probe") is False
    assert (p._maintenance_state, p._maintenance_skip_reason) == ("skipped", "breaker_open")

    p._breaker_open = lambda: False
    p._maintenance_shutdown = True
    assert p._run_maintenance(reason="probe") is False
    assert p._maintenance_skip_reason == "stopping"

    p._maintenance_shutdown = False
    p._maintenance_state = "completed"
    p._maintenance_lock.acquire()
    try:
        assert p._run_maintenance(reason="probe") is False
        assert (p._maintenance_state, p._maintenance_skip_reason) == ("skipped", "pass_running")
    finally:
        p._maintenance_lock.release()


def test_failed_pass_releases_the_turn_slot(provider_module, mock_client, monkeypatch, tmp_path):
    """The slot is claimed before the pass starts; a failure must give it back."""
    p = _provider(provider_module, mock_client, monkeypatch, tmp_path)
    p._run_maintenance = lambda reason, **kw: False
    _open_floor(p)
    before_at = p._last_maintenance_at

    _tick(p, CADENCE)

    assert p._maintenance_state == "failed"
    assert p._last_maintenance_turn == 0, "a failed pass must not consume the cadence slot"
    assert p._last_maintenance_at > before_at, "the wall-clock floor must still advance, or retries would spin"


def test_failure_state_survives_into_the_next_turn(provider_module, mock_client, monkeypatch, tmp_path):
    """A failed pass is not overwritten by 'below cadence' until the next gate run."""
    p = _provider(provider_module, mock_client, monkeypatch, tmp_path)
    p._run_maintenance = lambda reason, **kw: False
    _open_floor(p)
    _tick(p, CADENCE)
    assert p._maintenance_state == "failed"

    # The next turn is throttled by the interval, and says so.
    _tick(p, CADENCE + 1)
    assert p._maintenance_state == "skipped"
    assert p._maintenance_skip_reason == "min_interval"


def _blocked_failing_pass(p, turn: int = CADENCE):
    """Start a pass that fails only once the test lets it finish."""
    started = threading.Event()
    release = threading.Event()

    def slow_failure(reason, **kwargs):
        started.set()
        assert release.wait(5), "the test never released the pass"
        return False

    p._run_maintenance = slow_failure
    # A previous pass that succeeded: without one, `prev_turn` is 0 and a stale
    # restore is indistinguishable from the reset it overwrites.
    p._last_maintenance_turn = turn - CADENCE
    p._turn_number = turn
    p._maybe_run_periodic_maintenance()
    assert started.wait(2), "the pass never started"
    return release


def _new_session(p, provider_module, mock_client, home):
    with patch.object(provider_module, "make_backend", return_value=mock_client):
        p.initialize(
            "s2", agent_workspace="ws", agent_identity="coder",
            platform="cli", hermes_home=str(home),
        )


def test_a_failed_pass_does_not_restore_a_reset_marker(provider_module, mock_client, monkeypatch, tmp_path):
    """The pass can outlive its session; the new session's reset must win.

    `initialize()` resets `_last_maintenance_turn` to 0 (#134). A pass from the
    previous session that fails afterwards used to write `prev_turn` back, so
    the new session started at a stale cadence position and its periodic pass
    stayed blocked for the rest of the process — exactly the symptom #134 fixed.
    Measured on the seven-PR merge: the marker read 110 after the reset to 0.
    """
    p = _provider(provider_module, mock_client, monkeypatch, tmp_path)
    _open_floor(p)
    release = _blocked_failing_pass(p, turn=2 * CADENCE)

    _new_session(p, provider_module, mock_client, tmp_path)
    assert p._last_maintenance_turn == 0, "initialize() did not reset the marker"

    release.set()
    p._maintenance_thread.join(timeout=2)

    assert p._maintenance_state == "failed"
    assert p._last_maintenance_turn == 0, "a stale marker was written back over the reset"


def test_the_guard_does_not_trust_the_turn_number_alone(provider_module, mock_client, monkeypatch, tmp_path):
    """After a few turns the new session holds the same number again.

    A value comparison alone would then conclude "still mine" and write the old
    session's marker back. The generation counter is what distinguishes them.
    """
    p = _provider(provider_module, mock_client, monkeypatch, tmp_path)
    _open_floor(p)
    release = _blocked_failing_pass(p, turn=2 * CADENCE)

    _new_session(p, provider_module, mock_client, tmp_path)
    # The new session reaches the very number the old pass claimed.
    p._last_maintenance_turn = 2 * CADENCE

    release.set()
    p._maintenance_thread.join(timeout=2)

    assert p._maintenance_state == "failed"
    assert p._last_maintenance_turn == 2 * CADENCE, "the old generation overwrote the new session's marker"


# ---- #111: the agent sees one line when the last maintenance pass failed ----

FAILURE_LINE = "the last maintenance pass failed"


def _prompt_line_count(p) -> int:
    return sum(1 for line in p.system_prompt_block().splitlines()
               if FAILURE_LINE in line)


def test_clean_maintenance_shows_no_failure_line(provider_module, mock_client, monkeypatch, tmp_path):
    p = _provider(provider_module, mock_client, monkeypatch, tmp_path)
    p._maintenance_state = "completed"
    p._maintenance_failures = 0
    p._last_maintenance_failed = False
    assert FAILURE_LINE not in p.system_prompt_block()


def test_failed_maintenance_shows_exactly_one_line(provider_module, mock_client, monkeypatch, tmp_path):
    p = _provider(provider_module, mock_client, monkeypatch, tmp_path)
    p._maintenance_state = "failed"
    p._maintenance_failures = 1
    p._last_maintenance_failed = True
    assert _prompt_line_count(p) == 1
    block = p.system_prompt_block()
    assert "1 consecutive failure" in block
    assert "may be incomplete" in block


def test_failure_line_persists_across_a_skipped_cadence(provider_module, mock_client, monkeypatch, tmp_path):
    p = _provider(provider_module, mock_client, monkeypatch, tmp_path)
    p._maintenance_state = "skipped"
    p._maintenance_failures = 2
    p._last_maintenance_failed = True
    assert _prompt_line_count(p) == 1
    assert "2 consecutive failures" in p.system_prompt_block()


def test_failure_line_is_cleared_by_a_completed_pass(provider_module, mock_client, monkeypatch, tmp_path):
    p = _provider(provider_module, mock_client, monkeypatch, tmp_path)
    p._maintenance_state = "failed"
    p._maintenance_failures = 3
    p._last_maintenance_failed = True
    assert _prompt_line_count(p) == 1
    p._maintenance_state = "completed"
    p._maintenance_failures = 0
    p._last_maintenance_failed = False
    assert FAILURE_LINE not in p.system_prompt_block()


def test_failed_pass_sets_the_flag_and_skip_does_not_clear_it(provider_module, mock_client, monkeypatch, tmp_path):
    p = _provider(provider_module, mock_client, monkeypatch, tmp_path)
    mock_client.think.side_effect = provider_module.YantrikDBClientError("boom")
    assert p._run_maintenance(reason="test") is False
    assert p._last_maintenance_failed is True
    p._maintenance_state = "skipped"
    assert _prompt_line_count(p) == 1
    # a completed pass clears the flag (even if state was skipped before)
    mock_client.think.side_effect = None
    mock_client.think.return_value = {"consolidation_count": 0, "conflicts_found": 0,
                                      "duration_ms": 1}
    assert p._run_maintenance(reason="test") is True
    assert p._last_maintenance_failed is False
    assert FAILURE_LINE not in p.system_prompt_block()


def test_explicit_think_success_clears_stale_failure(provider_module, mock_client, monkeypatch, tmp_path):
    p = _provider(provider_module, mock_client, monkeypatch, tmp_path)
    p._last_maintenance_failed = True
    p._maintenance_failures = 2
    mock_client.think.return_value = {"consolidation_count": 0, "conflicts_found": 0,
                                      "duration_ms": 1}
    p._do_think({})
    assert p._last_maintenance_failed is False
    assert FAILURE_LINE not in p.system_prompt_block()
