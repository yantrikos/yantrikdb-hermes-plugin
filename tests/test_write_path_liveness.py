"""Write-path liveness: a transient server error must not silence the buffer for good.

Measured on v0.30.0: one `YantrikDBServerError` from `record_turn` set
`_conversation_buffer_unavailable = True`, and every later turn skipped the buffer until the
process restarted. A missing method or endpoint (AttributeError / 404) still latches, because
that capability will not appear during the same process.
"""
from __future__ import annotations

from unittest.mock import patch


class Client:
    def __init__(self, error=None):
        self.error = error
        self.turns = []

    def record_turn(self, role, content, **kw):
        self.turns.append(role)
        if self.error is not None:
            raise self.error
        return {}

    def remember(self, text, **kw):
        return {"rid": "r"}

    def __getattr__(self, name):
        return lambda *a, **k: {}


def _provider(provider_module, client):
    p = provider_module.YantrikDBMemoryProvider()
    with patch.object(provider_module, "make_backend", return_value=client):
        p.initialize("s1", agent_workspace="ws", agent_identity="coder", platform="cli")
    p._config.conversation_buffer_enabled = True
    p._config.extraction_enabled = False
    return p


def _sync(p):
    p.sync_turn("a user message", "an answer")
    if p._sync_thread is not None:
        p._sync_thread.join(10)


def test_server_error_does_not_latch_the_buffer(provider_module):
    client = Client(error=provider_module.YantrikDBServerError("500: boom"))
    p = _provider(provider_module, client)

    _sync(p)
    assert p._conversation_buffer_unavailable is False, "a 5xx latched the buffer off"

    client.error = None                       # the server recovers
    client.turns.clear()
    _sync(p)
    assert client.turns == ["user", "assistant"], "the buffer did not resume"


def test_transient_error_does_not_latch_the_buffer(provider_module):
    client = Client(error=provider_module.YantrikDBTransientError("503: later"))
    p = _provider(provider_module, client)
    _sync(p)
    assert p._conversation_buffer_unavailable is False


def test_missing_method_still_latches(provider_module):
    class NoBuffer:
        """A client that genuinely has no record_turn (old engine).

        No __getattr__ fallback: that would fabricate the very attribute we are testing for.
        """

        def remember(self, text, **kw):
            return {"rid": "r"}

        def health(self):
            return {"ok": True}

    p = _provider(provider_module, NoBuffer())
    _sync(p)
    assert p._conversation_buffer_unavailable is True


def test_attribute_error_inside_the_method_does_not_latch(provider_module):
    """A bug inside record_turn is not a missing capability (review note)."""
    class Buggy(Client):
        def record_turn(self, *a, **k):
            raise AttributeError("'NoneType' object has no attribute 'get'")

    p = _provider(provider_module, Buggy())
    _sync(p)
    assert p._conversation_buffer_unavailable is False


def test_missing_endpoint_still_latches(provider_module):
    client = Client(error=provider_module.YantrikDBClientError("404: no such route", status=404))
    p = _provider(provider_module, client)
    _sync(p)
    assert p._conversation_buffer_unavailable is True


def test_message_text_mentioning_404_does_not_latch(provider_module):
    """Branching on the message text was the review's objection: a body can quote a 404."""
    client = Client(error=provider_module.YantrikDBClientError("400: query rejected, see 404 doc"))
    p = _provider(provider_module, client)
    _sync(p)
    assert p._conversation_buffer_unavailable is False
