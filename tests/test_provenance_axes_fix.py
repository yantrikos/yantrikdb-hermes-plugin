"""Provenance axes (patch 2): author / mechanism / basis / certainty kept apart.

The regression: every automatic write reached the engine without `source`, so the
DDL default `'user'` labelled delegated subagent findings as user statements.
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
import types
from unittest.mock import MagicMock

import pytest

try:
    from _engine_probe import engine_available
except ImportError:  # pragma: no cover
    from tests._engine_probe import engine_available


@pytest.fixture
def embedded_module(plugin):
    return sys.modules[plugin[0].__name__ + ".embedded"]


def _client(embedded_module):
    db = MagicMock()
    db.record_text.return_value = "rid-1"
    client = embedded_module.EmbeddedYantrikDBClient.__new__(
        embedded_module.EmbeddedYantrikDBClient
    )
    client._db = db
    client.config = MagicMock(max_text_len=25000, namespace="hermes")
    return client, db


def test_delegation_is_a_subagent_inference_not_a_user_statement(embedded_module):
    client, db = _client(embedded_module)

    client.remember(
        "Delegated task: x\nResult: y",
        namespace="hermes", importance=0.65, domain="work", memory_type="episodic",
        source="system", author="subagent", mechanism="hermes_delegation",
        basis="inference",
        metadata={"source": "hermes_delegation", "child_session_id": "c1"},
    )

    kwargs = db.record_text.call_args.kwargs
    assert kwargs["source"] == "system"
    assert kwargs["metadata"]["author"] == "subagent"
    assert kwargs["metadata"]["source"] == "hermes_delegation"
    assert kwargs["metadata"]["confidence_basis"] == "inference"
    assert "certainty" not in kwargs, "certainty must stay an explicit decision"


def test_user_turn_is_user_asserted(embedded_module):
    client, db = _client(embedded_module)
    client.remember("hello", source="user", author="user",
                    mechanism="user_turn", basis="asserted")
    kwargs = db.record_text.call_args.kwargs
    assert kwargs["source"] == "user"
    assert kwargs["metadata"]["author"] == "user"
    assert kwargs["metadata"]["confidence_basis"] == "asserted"


def test_confirmed_assistant_text_stays_authored_by_the_assistant(embedded_module):
    client, db = _client(embedded_module)
    client.remember(
        "The migration is safe.", source="system", author="assistant",
        mechanism="extracted", basis="verification",
    )
    kwargs = db.record_text.call_args.kwargs
    assert kwargs["source"] == "system"
    assert kwargs["metadata"]["author"] == "assistant"
    assert kwargs["metadata"]["confidence_basis"] == "verification"


def test_skill_definition_is_system_authored(embedded_module):
    client, db = _client(embedded_module)
    client.skill_define(
        "git.commit",
        "Run git commit with a message that states the why, not the what. Keep it short.",
        "procedure", ["git"],
    )
    kwargs = db.record_text.call_args.kwargs
    assert kwargs["source"] == "system"
    assert kwargs["metadata"]["author"] == "system"
    assert kwargs["metadata"]["source"] == "skill_define"


#: Reads the newest row with stdlib sqlite3 in its OWN process. Opening a foreign
#: connection while the embedded engine holds the store is the case the engine
#: guards against (yantrikos/yantrikdb#225): a short-lived connection's close can
#: unlink the `-shm`/`-wal` under the engine, and a tainted engine alive in the
#: pytest process makes later tests die with a bus error — which is what the one
#: SIGBUS-then-pass run was.
READER = r'''
import json, sqlite3, sys

con = sqlite3.connect(f"file:{sys.argv[1]}?mode=ro", uri=True)
try:
    rows = con.execute(
        "SELECT source, certainty, metadata FROM memories ORDER BY created_at DESC LIMIT 1"
    ).fetchall()
except sqlite3.OperationalError:
    rows = []
finally:
    con.close()
print(json.dumps(rows))
'''


@pytest.mark.skipif(
    not engine_available(), reason="native yantrikdb engine wheel not installed"
)
def test_delegation_lands_in_a_real_synthetic_database(provider_module, tmp_path):
    """End-to-end: the real embedded client writes; the DB column must say system."""
    client_mod = sys.modules[provider_module.__name__ + ".client"]
    embedded_mod = sys.modules[provider_module.__name__ + ".embedded"]

    cfg = client_mod.YantrikDBConfig()
    cfg.mode = "embedded"
    cfg.db_path = str(tmp_path / "prov.yantrik")
    cfg.namespace = "prov"
    cfg.extraction_enabled = False
    client = embedded_mod.EmbeddedYantrikDBClient(cfg)
    try:
        p = provider_module.YantrikDBMemoryProvider.__new__(provider_module.YantrikDBMemoryProvider)
        p._cron_skipped = False
        p._config = types.SimpleNamespace(capture_delegations=True, delegation_max_len=4000, scrub_hex_mode="cue")
        p._client = client
        p._namespace = "prov"
        p._session_id = "s1"
        p._ledger = None
        p._breaker_open = lambda: False
        p._note_write = lambda *a, **k: None
        p._warn_write_dropped = lambda *a, **k: None
        p._record_success = lambda *a, **k: None
        p._record_failure = lambda *a, **k: None
        p._write_scope_metadata = lambda: {}
        import contextlib
        @contextlib.contextmanager
        def span(name):
            yield lambda *a, **k: None
        p._write_span = span

        p.on_delegation("probe task", "probe result", child_session_id="child-1")
        deadline = time.time() + 30
        rows = []
        while time.time() < deadline:
            out = subprocess.run(
                [sys.executable, "-I", "-c", READER, cfg.db_path],
                capture_output=True, text=True, timeout=120,
            )
            if out.returncode != 0:
                pytest.fail(f"reader failed: {out.stderr.strip()[:400]}")
            rows = json.loads(out.stdout.strip().splitlines()[-1] or "[]")
            if rows:
                break
            time.sleep(0.05)
        assert rows, "delegation write never landed"
        source, certainty, metadata = rows[0]
        meta = json.loads(metadata or "{}")
        assert source == "system", f"author column wrong: {source!r}"
        assert meta.get("author") == "subagent"
        assert meta.get("confidence_basis") == "inference"
        assert certainty == 0.8  # unchanged DDL default; patch 2 does not set it
    finally:
        client.close()


def test_a_stated_delegation_basis_wins_over_the_default(provider_module):
    """Mechanism must not overwrite a basis the caller actually knows."""
    captured = {}

    class FakeClient:
        def remember(self, *a, **kw):
            captured.update(kw)
            return {"rid": "rid-1"}

    p = provider_module.YantrikDBMemoryProvider.__new__(provider_module.YantrikDBMemoryProvider)
    p._cron_skipped = False
    p._config = types.SimpleNamespace(capture_delegations=True, delegation_max_len=4000, scrub_hex_mode="cue")
    p._client = FakeClient()
    p._namespace = "prov"
    p._session_id = "s1"
    p._ledger = None
    p._breaker_open = lambda: False
    p._note_write = lambda *a, **k: None
    p._warn_write_dropped = lambda *a, **k: None
    p._record_success = lambda *a, **k: None
    p._record_failure = lambda *a, **k: None
    p._write_scope_metadata = lambda: {}
    import contextlib

    @contextlib.contextmanager
    def span(name):
        yield lambda *a, **k: None

    p._write_span = span
    p.on_delegation("task", "result", child_session_id="c1", basis="verification")

    deadline = time.time() + 10
    while not captured and time.time() < deadline:
        time.sleep(0.02)

    assert captured.get("basis") == "verification"
    assert captured.get("author") == "subagent"
    assert captured.get("mechanism") == "hermes_delegation"
