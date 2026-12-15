"""Tests for issue #139: forget() must not drop the tombstone reason.

The engine has written `memories.tombstone_reason` all along, but no
plugin path could supply one: the embedded client's forget took only a
rid, the HTTP client never sent the field the server already accepts,
and the tool had no argument for it. These tests pin the reason's path
end to end — tool argument, provider dispatch, both clients — and pin
the failure mode when the embedded engine is too old to record one:
loud, never a silent drop.
"""

from __future__ import annotations

import json
import sys
from unittest.mock import MagicMock, call, patch

import pytest
import requests


@pytest.fixture
def embedded_module(plugin):
    """The plugin's embedded submodule, loaded via conftest (mirrors
    the fixture of the same name in test_embedded.py)."""
    return sys.modules[plugin[0].__name__ + ".embedded"]


# ---------------------------------------------------------------------------
# Embedded client: stub engines
# ---------------------------------------------------------------------------


class _ReasonAwareEngine:
    """Binding double WITH forget_with_reason (the new capability)."""

    def __init__(self, found: bool = True) -> None:
        self._found = found
        self.forget_calls: list[str] = []
        self.reason_calls: list[tuple[str, str]] = []

    def forget(self, rid: str) -> bool:
        self.forget_calls.append(rid)
        return self._found

    def forget_with_reason(self, rid: str, reason: str) -> bool:
        self.reason_calls.append((rid, reason))
        return self._found


class _LegacyEngine:
    """Binding double WITHOUT forget_with_reason (pre-capability)."""

    def __init__(self) -> None:
        self.forget_calls: list[str] = []

    def forget(self, rid: str) -> bool:
        self.forget_calls.append(rid)
        return True


def _embedded_client(embedded_module, db):
    client = embedded_module.EmbeddedYantrikDBClient.__new__(
        embedded_module.EmbeddedYantrikDBClient
    )
    client._db = db
    return client


class TestEmbeddedForgetReason:
    def test_reason_is_forwarded_to_forget_with_reason(self, embedded_module):
        db = _ReasonAwareEngine()
        client = _embedded_client(embedded_module, db)
        out = client.forget("r1", "user_request")
        assert out == {"rid": "r1", "found": True}
        assert db.reason_calls == [("r1", "user_request")]
        assert db.forget_calls == []

    def test_reason_not_found_is_reported(self, embedded_module):
        db = _ReasonAwareEngine(found=False)
        client = _embedded_client(embedded_module, db)
        out = client.forget("missing", "consolidation")
        assert out == {"rid": "missing", "found": False}
        assert db.reason_calls == [("missing", "consolidation")]

    def test_reason_on_legacy_engine_fails_loudly(self, embedded_module):
        """The whole point of #139: never drop the reason silently."""
        db = _LegacyEngine()
        client = _embedded_client(embedded_module, db)
        # A specific subclass, so internal callers (hygiene) can degrade on
        # exactly this condition without swallowing real engine errors.
        with pytest.raises(embedded_module.ForgetReasonUnsupported) as exc:
            client.forget("r1", "user_request")
        assert "forget_with_reason" in str(exc.value)
        assert isinstance(exc.value, embedded_module.YantrikDBClientError)
        assert db.forget_calls == [], "must not fall back to a reason-less forget"

    def test_plain_forget_unchanged(self, embedded_module):
        db = _ReasonAwareEngine()
        client = _embedded_client(embedded_module, db)
        out = client.forget("r1")
        assert out == {"rid": "r1", "found": True}
        assert db.forget_calls == ["r1"]
        assert db.reason_calls == []

    def test_blank_reason_is_no_reason(self, embedded_module):
        db = _ReasonAwareEngine()
        client = _embedded_client(embedded_module, db)
        client.forget("r1", "   ")
        assert db.forget_calls == ["r1"]
        assert db.reason_calls == []

    def test_engine_error_on_reason_path_is_mapped(self, embedded_module):
        db = _ReasonAwareEngine()

        def boom(rid: str, reason: str) -> bool:
            raise RuntimeError("bad rid format")

        db.forget_with_reason = boom  # type: ignore[method-assign]
        client = _embedded_client(embedded_module, db)
        with pytest.raises(embedded_module.YantrikDBClientError):
            client.forget("r1", "user_request")


# ---------------------------------------------------------------------------
# HTTP client: the server accepts reason already; send it when present
# ---------------------------------------------------------------------------


@pytest.fixture
def mock_session() -> MagicMock:
    return MagicMock(spec=requests.Session)


@pytest.fixture
def http_client(client_module, mock_session):
    cfg = client_module.YantrikDBConfig(
        url="http://test:7438",
        token="ydb_test",
        namespace="hermes",
        top_k=5,
    )
    return client_module.YantrikDBClient(cfg, session=mock_session)


def _ok_response(body: dict) -> MagicMock:
    resp = MagicMock()
    resp.status_code = 200
    payload = json.dumps(body)
    resp.json.return_value = body
    resp.content = payload.encode()
    resp.text = payload
    return resp


class TestHttpForgetReason:
    def test_reason_is_sent_in_body(self, http_client, mock_session):
        mock_session.request.return_value = _ok_response(
            {"rid": "r1", "found": True}
        )
        http_client.forget("r1", "conflict_burndown")
        assert mock_session.request.call_args.kwargs["json"] == {
            "rid": "r1",
            "reason": "conflict_burndown",
        }

    def test_plain_forget_wire_shape_unchanged(self, http_client, mock_session):
        mock_session.request.return_value = _ok_response(
            {"rid": "r1", "found": True}
        )
        http_client.forget("r1")
        assert mock_session.request.call_args.kwargs["json"] == {"rid": "r1"}

    def test_blank_reason_is_not_sent(self, http_client, mock_session):
        mock_session.request.return_value = _ok_response(
            {"rid": "r1", "found": True}
        )
        http_client.forget("r1", "  ")
        assert mock_session.request.call_args.kwargs["json"] == {"rid": "r1"}


# ---------------------------------------------------------------------------
# Provider: the tool argument and the hygiene caller
# ---------------------------------------------------------------------------


@pytest.fixture
def mock_client(client_module) -> MagicMock:
    c = MagicMock(spec=client_module.YantrikDBClient)
    c.forget.return_value = {"rid": "r-x", "found": True}
    return c


@pytest.fixture
def provider(provider_module, mock_client, monkeypatch):
    monkeypatch.setenv("YANTRIKDB_MODE", "http")
    monkeypatch.setenv("YANTRIKDB_TOKEN", "ydb_test")
    p = provider_module.YantrikDBMemoryProvider()
    with patch.object(provider_module, "make_backend", return_value=mock_client):
        p.initialize("sess-1", agent_workspace="workspace")
    return p


class TestProviderForgetReason:
    def test_tool_reason_is_dispatched(self, provider, mock_client):
        out = provider.handle_tool_call(
            "yantrikdb_forget", {"rid": "r1", "reason": "user_request"}
        )
        mock_client.forget.assert_called_once_with("r1", "user_request")
        assert json.loads(out)["status"] == "ok"

    def test_tool_without_reason_keeps_old_call_shape(self, provider, mock_client):
        provider.handle_tool_call("yantrikdb_forget", {"rid": "r1"})
        mock_client.forget.assert_called_once_with("r1")

    def test_hygiene_apply_tags_its_forgets(self, provider, provider_module, mock_client):
        out = provider.handle_tool_call(
            "yantrikdb_hygiene",
            {"action": "apply", "forget_rids": ["r1", "r2"]},
        )
        assert mock_client.forget.call_args_list == [
            call("r1", provider_module.HYGIENE_FORGET_REASON),
            call("r2", provider_module.HYGIENE_FORGET_REASON),
        ]
        payload = json.loads(out)
        assert payload["forgotten_count"] == 2


# ---------------------------------------------------------------------------
# Hygiene against a real embedded client + binding double
#
# The mocked-client tests above cannot see the regression this pins: hygiene
# always passed "hygiene_cleanup", the embedded client raised because no
# released engine has forget_with_reason, and the pass recorded an error per
# rid and forgot nothing. These run the same code path a user's install does.
# ---------------------------------------------------------------------------


def _provider_on(provider_module, client):
    p = provider_module.YantrikDBMemoryProvider()
    p._client = client
    return p


class TestHygieneDegradesOnLegacyEngine:
    def test_rids_are_forgotten_without_reason_support(
        self, embedded_module, provider_module
    ):
        db = _LegacyEngine()
        provider = _provider_on(
            provider_module, _embedded_client(embedded_module, db)
        )
        out = provider.handle_tool_call(
            "yantrikdb_hygiene",
            {"action": "apply", "forget_rids": ["r1", "r2"]},
        )
        payload = json.loads(out)
        assert payload["forgotten"] == [
            {"rid": "r1", "found": True},
            {"rid": "r2", "found": True},
        ]
        assert payload["forgotten_count"] == 2
        assert db.forget_calls == ["r1", "r2"]

    def test_reason_is_used_when_the_engine_can_record_it(
        self, embedded_module, provider_module
    ):
        db = _ReasonAwareEngine()
        provider = _provider_on(
            provider_module, _embedded_client(embedded_module, db)
        )
        provider.handle_tool_call(
            "yantrikdb_hygiene",
            {"action": "apply", "forget_rids": ["r1"]},
        )
        assert db.reason_calls == [("r1", provider_module.HYGIENE_FORGET_REASON)]
        assert db.forget_calls == []

    def test_a_real_engine_error_is_not_hidden_by_the_degrade(
        self, embedded_module, provider_module
    ):
        db = _LegacyEngine()

        def boom(rid: str) -> bool:
            raise RuntimeError("bad rid format")

        db.forget = boom  # type: ignore[method-assign]
        provider = _provider_on(
            provider_module, _embedded_client(embedded_module, db)
        )
        payload = json.loads(
            provider.handle_tool_call(
                "yantrikdb_hygiene",
                {"action": "apply", "forget_rids": ["r1"]},
            )
        )
        assert payload["forgotten_count"] == 0
        assert "error" in payload["forgotten"][0]


# ---------------------------------------------------------------------------
# The forget TOOL against a real embedded client + binding double
#
# The client above still fails loudly on a legacy engine — that is its
# contract, and callers choose whether to degrade. The tool is one such
# caller (PR #152 review round 3): a record a user asked to forget must
# still be forgotten on an engine that cannot store the reason, with the
# result saying so instead of failing and forgetting nothing.
# ---------------------------------------------------------------------------


class TestToolForgetDegradesOnLegacyEngine:
    def test_tool_forgets_and_reports_reason_not_stored(
        self, embedded_module, provider_module
    ):
        db = _LegacyEngine()
        provider = _provider_on(
            provider_module, _embedded_client(embedded_module, db)
        )
        out = provider.handle_tool_call(
            "yantrikdb_forget", {"rid": "r1", "reason": "user_request"}
        )
        payload = json.loads(out)
        assert payload["found"] is True
        assert payload["reason_stored"] is False
        assert "cannot store tombstone reasons" in payload["note"]
        assert db.forget_calls == ["r1"]

    def test_tool_reports_reason_stored_when_engine_records_it(
        self, embedded_module, provider_module
    ):
        db = _ReasonAwareEngine()
        provider = _provider_on(
            provider_module, _embedded_client(embedded_module, db)
        )
        out = provider.handle_tool_call(
            "yantrikdb_forget", {"rid": "r1", "reason": "user_request"}
        )
        payload = json.loads(out)
        assert payload["found"] is True
        assert payload["reason_stored"] is True
        assert db.reason_calls == [("r1", "user_request")]
        assert db.forget_calls == []
