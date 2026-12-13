"""The maintenance gate must measure elapsed time, not the clock's origin.

``_last_maintenance_at`` starts as "no pass has happened yet". The interval
check compares it with ``time.monotonic()``, whose reference point the Python
documentation leaves undefined: *"only the difference between the results of
two calls is valid."* On Linux it is the host's uptime, so on a host booted
less than ``maintenance_min_interval_seconds`` ago — a CI runner, a fresh VM, a
container with its own clock origin — ``now - 0.0 < interval`` read "never ran"
as "ran seconds ago", and the first pass never ran.

These tests drive the real ``_maybe_run_periodic_maintenance`` with a mock
backend (no engine, no store, no sleeps). The only variable between the arms is
the absolute value of ``time.monotonic()``.
"""

from __future__ import annotations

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
        p.initialize(
            "s1", agent_workspace="ws", agent_identity="coder",
            platform="cli", hermes_home=str(home),
        )
    return p


def _tick(provider_module, p, clock: float, runs: list[str]) -> None:
    """One turn at ``clock``; the pass runs on a thread, so join it."""

    def fake_run(*, reason: str, **kwargs) -> bool:
        runs.append(reason)
        return True

    p._run_maintenance = fake_run
    with patch.object(provider_module.time, "monotonic", return_value=clock):
        p._maybe_run_periodic_maintenance()
        thread = p._maintenance_thread
        if thread is not None:
            thread.join(timeout=2)


@pytest.mark.parametrize("clock", [100.0, 1_000_000.0])
def test_first_pass_does_not_depend_on_the_clock_origin(
    provider_module, mock_client, monkeypatch, tmp_path, clock,
):
    """Same state, same turn, different absolute clock — same decision."""
    runs: list[str] = []
    p = _provider(provider_module, mock_client, monkeypatch, tmp_path)

    assert p._last_maintenance_turn == 0

    p._turn_number = CADENCE
    _tick(provider_module, p, clock, runs)

    assert runs == ["periodic"], (
        f"the cadence was reached and no pass had ever run, yet nothing ran at "
        f"time.monotonic()={clock}: the gate compared the clock's absolute value "
        f"against a 'never' placeholder instead of measuring elapsed time"
    )


def test_no_pass_yet_is_not_a_timestamp(
    provider_module, mock_client, monkeypatch, tmp_path,
):
    """'Never ran' needs a value outside the clock's domain, not 0.0."""
    p = _provider(provider_module, mock_client, monkeypatch, tmp_path)

    assert p._last_maintenance_at is None, (
        "a fresh provider must not carry a fake monotonic timestamp; 0.0 is a "
        "real instant in a clock whose origin is undefined"
    )


def test_min_interval_still_holds_between_passes(
    provider_module, mock_client, monkeypatch, tmp_path,
):
    """Raising the sentinel must not switch the throttle off."""
    runs: list[str] = []
    p = _provider(provider_module, mock_client, monkeypatch, tmp_path)
    base = 1_000_000.0

    p._turn_number = CADENCE
    _tick(provider_module, p, base, runs)
    assert runs == ["periodic"]
    assert p._last_maintenance_at == base

    # One minute later, cadence reached again: the interval suppresses.
    p._turn_number = 2 * CADENCE
    _tick(provider_module, p, base + 60, runs)
    assert runs == ["periodic"], "the minimum interval must still throttle between passes"

    # The interval has elapsed: it runs again.
    p._turn_number = 3 * CADENCE
    _tick(provider_module, p, base + MIN_INTERVAL + 1, runs)
    assert runs == ["periodic", "periodic"]


def test_the_gap_is_measured_from_the_pass_not_from_process_start(
    provider_module, mock_client, monkeypatch, tmp_path,
):
    """A real monotonic value must survive re-initialization (new session)."""
    runs: list[str] = []
    p = _provider(provider_module, mock_client, monkeypatch, tmp_path)
    base = 1_000_000.0

    p._turn_number = CADENCE
    _tick(provider_module, p, base, runs)

    with patch.object(provider_module, "make_backend", return_value=mock_client):
        p.initialize(
            "s2", agent_workspace="ws", agent_identity="coder",
            platform="cli", hermes_home=str(tmp_path),
        )
    assert p._last_maintenance_at == base, "a new session must not forget when the last pass ran"

    p._turn_number = 2 * CADENCE
    _tick(provider_module, p, base + 120, runs)
    assert runs == ["periodic"], "the interval carried across the session boundary must still hold"
