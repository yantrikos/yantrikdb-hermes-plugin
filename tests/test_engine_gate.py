"""The skip gate must not be able to hide a missing engine in a lane that promises one."""
from __future__ import annotations

import pytest

try:
    import _engine_probe as probe
except ImportError:  # pragma: no cover
    from tests import _engine_probe as probe


def test_a_lane_without_the_flag_still_skips(monkeypatch):
    monkeypatch.setattr(probe, "engine_available", lambda: False)
    monkeypatch.delenv("YANTRIKDB_REQUIRE_NATIVE_ENGINE", raising=False)
    assert probe.engine_skipif() is True, "a unit lane keeps its honest skip"


def test_a_lane_that_promises_the_engine_gets_an_error(monkeypatch):
    monkeypatch.setattr(probe, "engine_available", lambda: False)
    monkeypatch.setenv("YANTRIKDB_REQUIRE_NATIVE_ENGINE", "1")
    with pytest.raises(RuntimeError, match="promises the engine"):
        probe.engine_skipif()


def test_the_gate_is_silent_when_the_engine_is_there(monkeypatch):
    monkeypatch.setattr(probe, "engine_available", lambda: True)
    monkeypatch.setenv("YANTRIKDB_REQUIRE_NATIVE_ENGINE", "1")
    assert probe.engine_skipif() is False
