"""quick_check guard at open for the embedded backend.

A store can be damaged outside the engine's control (an outside VACUUM
rebuilding a live store under its holders is the shape that produced
this guard). Before this guard the embedded path ran no integrity check
at open, so a damaged store was trusted silently and kept accepting
writes. Now the client runs PRAGMA quick_check in a subprocess before
the engine is constructed; a failed verdict leaves reads available but
makes every mutating method raise YantrikDBStoreIntegrityError.

These tests use a stub engine class (no native wheel needed, same
pattern as test_engine_cache.py) over REAL SQLite files on disk: a
healthy store, a deliberately corrupted store, and a not-yet-created
store.
"""

from __future__ import annotations

import importlib
import sqlite3
from pathlib import Path
from unittest.mock import patch

import pytest


@pytest.fixture
def emb(provider_module):
    m = importlib.import_module(provider_module.__name__ + ".embedded")
    m.reset_engine_cache()
    yield m
    m.reset_engine_cache()


class _StubEngine:
    """Stands in for the native YantrikDB handle."""

    instances = 0
    record_text_calls = 0

    def __init__(self, *args, **kwargs):
        type(self).instances += 1

    @classmethod
    def with_default(cls, db_path):
        return cls(db_path)

    def has_embedder(self):
        return True

    def set_embedder(self, instance):
        self.embedder = instance

    def set_embedder_named(self, name):
        self.embedder = name

    def record_text(self, text, **kwargs):
        type(self).record_text_calls += 1
        return "rid-stub-1"


@pytest.fixture
def stub(emb):
    _StubEngine.instances = 0
    _StubEngine.record_text_calls = 0
    with patch.object(emb, "load_engine_yantrikdb_class", return_value=_StubEngine):
        yield _StubEngine


def _cfg(client_module, db_path: Path):
    return client_module.YantrikDBConfig(
        mode="embedded", db_path=str(db_path),
    )


def _make_healthy_store(path: Path) -> None:
    conn = sqlite3.connect(str(path))
    conn.execute("CREATE TABLE t (id INTEGER PRIMARY KEY, body TEXT)")
    conn.executemany(
        "INSERT INTO t (body) VALUES (?)",
        [(f"row-{i}-" + "x" * 80,) for i in range(400)],
    )
    conn.commit()
    conn.close()


def _make_corrupt_store(path: Path) -> None:
    """A real store with two interior pages zeroed: quick_check fails."""
    _make_healthy_store(path)
    data = bytearray(path.read_bytes())
    assert len(data) > 16384
    for off in (8192, 12288):
        data[off : off + 4096] = b"\x00" * 4096
    path.write_bytes(bytes(data))


class TestQuickCheckVerdicts:
    def test_healthy_store_passes(self, emb, tmp_path):
        db = tmp_path / "memory.db"
        _make_healthy_store(db)
        assert emb._run_quickcheck_subprocess(str(db)) is True
        assert emb._store_quickcheck_ok(str(db)) is True

    def test_corrupt_store_fails(self, emb, tmp_path):
        db = tmp_path / "memory.db"
        _make_corrupt_store(db)
        assert emb._run_quickcheck_subprocess(str(db)) is False
        assert emb._store_quickcheck_ok(str(db)) is False

    def test_missing_store_passes(self, emb, tmp_path):
        db = tmp_path / "not-created-yet.db"
        assert not db.exists()
        assert emb._store_quickcheck_ok(str(db)) is True


class TestQuickCheckGuard:
    def test_error_is_typed_in_the_server_error_family(self, emb):
        assert issubclass(
            emb.YantrikDBStoreIntegrityError, emb.YantrikDBServerError,
        )

    def test_healthy_store_opens_clean_and_writes(
        self, emb, stub, client_module, tmp_path,
    ):
        db = tmp_path / "memory.db"
        _make_healthy_store(db)
        client = emb.EmbeddedYantrikDBClient(_cfg(client_module, db))
        assert client._store_ok is True
        assert client.health()["store_quickcheck_ok"] is True
        out = client.remember("a memory worth keeping")
        assert out == {"rid": "rid-stub-1"}
        assert stub.record_text_calls == 1

    def test_corrupt_store_opens_read_only_and_refuses_writes(
        self, emb, stub, client_module, tmp_path,
    ):
        db = tmp_path / "memory.db"
        _make_corrupt_store(db)
        client = emb.EmbeddedYantrikDBClient(_cfg(client_module, db))
        # The open itself is not blocked: reads remain available and
        # health() reports the failed verdict instead of hiding it.
        assert client._store_ok is False
        assert client.health()["store_quickcheck_ok"] is False
        # Writes fail closed with the typed error, before the engine
        # is ever touched.
        with pytest.raises(emb.YantrikDBStoreIntegrityError):
            client.remember("must not land")
        with pytest.raises(emb.YantrikDBStoreIntegrityError):
            client.forget("rid-stub-1")
        with pytest.raises(emb.YantrikDBStoreIntegrityError):
            client.task_add("must not land")
        assert stub.record_text_calls == 0

    def test_missing_store_opens_clean(
        self, emb, stub, client_module, tmp_path,
    ):
        db = tmp_path / "memory.db"
        client = emb.EmbeddedYantrikDBClient(_cfg(client_module, db))
        assert client._store_ok is True
        assert client.health()["store_quickcheck_ok"] is True

    def test_verdict_recovers_after_repair_and_reset(
        self, emb, stub, client_module, tmp_path,
    ):
        db = tmp_path / "memory.db"
        _make_corrupt_store(db)
        first = emb.EmbeddedYantrikDBClient(_cfg(client_module, db))
        assert first._store_ok is False
        # Repair the store in place and reset the open-time state:
        # the next client must re-check and pass.
        db.unlink()
        _make_healthy_store(db)
        emb.reset_engine_cache()
        second = emb.EmbeddedYantrikDBClient(_cfg(client_module, db))
        assert second._store_ok is True
