"""quick_check guard at open for the embedded backend.

A store can be damaged outside the engine's control (an outside VACUUM
rebuilding a live store under its holders is the shape that produced
this guard). Before this guard the embedded path ran no integrity check
at open, so a damaged store was trusted silently and kept accepting
writes.

The guard refuses the open outright on a damaged store, because neither
engine open nor recall is a read: engine open runs migrations and can
VACUUM plus wal_checkpoint(TRUNCATE), and recall reinforces every hit.
A probe that could not run at all is a different fact from a store that
failed, so it logs loudly as unchecked and blocks nothing. Both sides
have tests here, because a guard that only proves the refusal would not
notice itself turning a broken interpreter into a dead agent.

Most tests use a stub engine class (no native wheel needed, same pattern
as test_engine_cache.py) over real SQLite files on disk. The last class
uses the real engine, since a stub cannot prove that a refused open
leaves the file's bytes alone.
"""

from __future__ import annotations

import gc
import hashlib
import importlib
import logging
import shutil
import sqlite3
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

try:
    from _engine_probe import require_engine_or_skip
except ImportError:  # pragma: no cover
    from tests._engine_probe import require_engine_or_skip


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


def _corrupt(path: Path) -> None:
    """Zero two interior pages. SQLite then calls the image malformed."""
    data = bytearray(path.read_bytes())
    assert len(data) > 16384, f"store too small to corrupt this way: {len(data)}"
    for off in (8192, 12288):
        data[off : off + 4096] = b"\x00" * 4096
    path.write_bytes(bytes(data))


def _make_corrupt_store(path: Path) -> None:
    _make_healthy_store(path)
    _corrupt(path)


class TestQuickCheckVerdicts:
    def test_healthy_store_is_ok(self, emb, tmp_path):
        db = tmp_path / "memory.db"
        _make_healthy_store(db)
        assert emb._run_quickcheck_subprocess(str(db)) == ("ok", "")
        assert emb._store_quickcheck(str(db))[0] == "ok"

    def test_corrupt_store_is_damaged(self, emb, tmp_path):
        # Real corruption does not come back as a non-"ok" row. SQLite
        # raises DatabaseError ("database disk image is malformed") from
        # inside quick_check, so a probe that only read rows, or that let
        # the exception become a nonzero exit, would call this store
        # unchecked and open it.
        db = tmp_path / "memory.db"
        _make_corrupt_store(db)
        status, detail = emb._run_quickcheck_subprocess(str(db))
        assert status == "damaged"
        assert "malformed" in detail
        assert emb._store_quickcheck(str(db))[0] == "damaged"

    def test_a_file_that_is_not_a_database_is_damaged(self, emb, tmp_path):
        db = tmp_path / "memory.db"
        db.write_text("this is not a sqlite store " * 200)
        status, detail = emb._run_quickcheck_subprocess(str(db))
        assert status == "damaged"
        assert "not a database" in detail

    def test_non_ok_rows_are_damaged(self, emb, tmp_path):
        # The other damaged shape, pinned at the parser: quick_check
        # completes and reports problems as rows.
        db = tmp_path / "memory.db"
        _make_healthy_store(db)
        done = subprocess.CompletedProcess(
            args=[], returncode=0,
            stdout="BAD row 7 missing from index idx_t; wrong # of entries\n",
            stderr="",
        )
        with patch("subprocess.run", return_value=done):
            status, detail = emb._run_quickcheck_subprocess(str(db))
        assert status == "damaged"
        assert "missing from index" in detail

    def test_missing_store_is_ok(self, emb, tmp_path):
        db = tmp_path / "not-created-yet.db"
        assert not db.exists()
        assert emb._store_quickcheck(str(db)) == ("ok", "")

    def test_a_probe_that_times_out_is_unchecked(self, emb, tmp_path):
        db = tmp_path / "memory.db"
        _make_healthy_store(db)
        with patch(
            "subprocess.run",
            side_effect=subprocess.TimeoutExpired(cmd="probe", timeout=180),
        ):
            status, detail = emb._run_quickcheck_subprocess(str(db))
        assert status == "unchecked"
        assert "timed out" in detail

    def test_a_probe_that_will_not_start_is_unchecked(self, emb, tmp_path, monkeypatch):
        db = tmp_path / "memory.db"
        _make_healthy_store(db)
        monkeypatch.setattr(sys, "executable", str(tmp_path / "no-such-python"))
        status, detail = emb._run_quickcheck_subprocess(str(db))
        assert status == "unchecked"
        assert "would not start" in detail

    def test_an_executable_that_is_not_python_is_unchecked(
        self, emb, tmp_path, monkeypatch,
    ):
        true = shutil.which("true")
        if true is None:
            pytest.skip("no `true` on PATH to stand in for a wrong interpreter")
        db = tmp_path / "memory.db"
        _make_healthy_store(db)
        # `true -c <prog> <path>` exits 0 and prints nothing. Silence from
        # the probe must not read as either health or damage.
        monkeypatch.setattr(sys, "executable", true)
        status, detail = emb._run_quickcheck_subprocess(str(db))
        assert status == "unchecked"
        assert "no verdict" in detail

    def test_a_store_sqlite_cannot_open_is_unchecked(self, emb, tmp_path):
        # OperationalError: SQLite never got to look at the contents, so
        # it has said nothing about whether they are damaged.
        status, detail = emb._run_quickcheck_subprocess(str(tmp_path))
        assert status == "unchecked"
        assert "could not open" in detail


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
        assert client._quickcheck_status == "ok"
        assert client.health()["store_quickcheck_ok"] is True
        assert client.health()["store_quickcheck_status"] == "ok"
        out = client.remember("a memory worth keeping")
        assert out == {"rid": "rid-stub-1"}
        assert stub.record_text_calls == 1

    def test_damaged_store_refuses_the_open_and_builds_no_engine(
        self, emb, stub, client_module, tmp_path,
    ):
        db = tmp_path / "memory.db"
        _make_corrupt_store(db)
        before = db.read_bytes()
        with pytest.raises(emb.YantrikDBStoreIntegrityError) as excinfo:
            emb.EmbeddedYantrikDBClient(_cfg(client_module, db))
        # The point of the refusal: engine open runs migrations and can
        # VACUUM, so no engine may be constructed on this path. With no
        # client in hand there is also nothing to call recall,
        # recall_as_of, or any mutating method on.
        assert stub.instances == 0
        assert stub.record_text_calls == 0
        assert db.read_bytes() == before
        message = str(excinfo.value)
        assert str(db) in message
        assert "malformed" in message
        assert "no automatic restore" in message

    def test_the_refusal_comes_before_the_engine_cache(
        self, emb, stub, client_module, tmp_path,
    ):
        # An engine sitting in the cache must not hand a client back for a
        # store this process has since found damaged.
        db = tmp_path / "memory.db"
        _make_corrupt_store(db)
        cfg = _cfg(client_module, db)
        emb._ENGINE_CACHE[emb._engine_cache_key(str(db), cfg)] = _StubEngine()
        instances = stub.instances
        with pytest.raises(emb.YantrikDBStoreIntegrityError):
            emb.EmbeddedYantrikDBClient(cfg)
        assert stub.instances == instances

    def test_an_unchecked_store_opens_writes_and_says_so(
        self, emb, stub, client_module, tmp_path, monkeypatch, caplog,
    ):
        db = tmp_path / "memory.db"
        _make_healthy_store(db)
        monkeypatch.setattr(sys, "executable", str(tmp_path / "no-such-python"))
        with caplog.at_level(logging.ERROR):
            client = emb.EmbeddedYantrikDBClient(_cfg(client_module, db))
        # A broken probe is not evidence about the store. The agent keeps
        # its memory, writes included, and the log says plainly that
        # nobody checked.
        assert client._quickcheck_status == "unchecked"
        assert client.health()["store_quickcheck_ok"] is False
        assert client.health()["store_quickcheck_status"] == "unchecked"
        assert client.remember("a memory worth keeping") == {"rid": "rid-stub-1"}
        assert stub.record_text_calls == 1
        assert "NOT CHECKED" in caplog.text

    def test_missing_store_opens_clean(
        self, emb, stub, client_module, tmp_path,
    ):
        db = tmp_path / "memory.db"
        client = emb.EmbeddedYantrikDBClient(_cfg(client_module, db))
        assert client._quickcheck_status == "ok"
        assert client.health()["store_quickcheck_ok"] is True

    def test_the_verdict_is_taken_once_per_process(
        self, emb, stub, client_module, tmp_path,
    ):
        db = tmp_path / "memory.db"
        _make_healthy_store(db)
        emb.EmbeddedYantrikDBClient(_cfg(client_module, db))
        with patch.object(emb, "_run_quickcheck_subprocess") as probe:
            emb.EmbeddedYantrikDBClient(_cfg(client_module, db))
        probe.assert_not_called()

    def test_a_repaired_store_opens_after_a_reset(
        self, emb, stub, client_module, tmp_path,
    ):
        db = tmp_path / "memory.db"
        _make_corrupt_store(db)
        with pytest.raises(emb.YantrikDBStoreIntegrityError):
            emb.EmbeddedYantrikDBClient(_cfg(client_module, db))
        # The verdict is cached for the process, so repairing the file
        # underneath a running process is not enough on its own. The
        # error message says to restart; reset_engine_cache is the same
        # thing for a test.
        db.unlink()
        _make_healthy_store(db)
        with pytest.raises(emb.YantrikDBStoreIntegrityError):
            emb.EmbeddedYantrikDBClient(_cfg(client_module, db))
        emb.reset_engine_cache()
        client = emb.EmbeddedYantrikDBClient(_cfg(client_module, db))
        assert client._quickcheck_status == "ok"

    def test_the_provider_surfaces_a_damaged_store_instead_of_going_quiet(
        self, emb, stub, provider_module, tmp_path, monkeypatch,
    ):
        # Refusing the open is only acceptable if the operator hears about
        # it. initialize() already turns a YantrikDBError from
        # make_backend into _init_error, and the system prompt block
        # renders that as memory NOT AVAILABLE.
        db = tmp_path / "memory.db"
        _make_corrupt_store(db)
        monkeypatch.setenv("YANTRIKDB_MODE", "embedded")
        monkeypatch.setenv("YANTRIKDB_DB_PATH", str(db))
        p = provider_module.YantrikDBMemoryProvider()
        p.initialize(session_id="test-quickcheck")
        assert p._client is None
        assert p._init_error is not None
        assert "quick_check" in p._init_error
        assert stub.instances == 0
        block = p.system_prompt_block()
        assert "NOT AVAILABLE" in block
        assert "quick_check" in block


class TestAgainstTheRealEngine:
    """The claim a stub cannot make: the file's bytes do not move."""

    def test_a_refused_open_leaves_a_corrupted_real_store_untouched(
        self, emb, client_module, tmp_path, monkeypatch,
    ):
        require_engine_or_skip()
        # Undo any module stub an earlier test installed, so the loader
        # reaches the real engine rather than a leftover mock.
        for name in ("yantrikdb", "yantrikdb._yantrikdb_rust"):
            monkeypatch.delitem(sys.modules, name, raising=False)

        source = tmp_path / "real.db"
        client = emb.EmbeddedYantrikDBClient(_cfg(client_module, source))
        for i in range(60):
            client.remember(
                f"memory {i}: the deploy window for service {i % 7} opens "
                f"at hour {i % 24} and the rollback note lives in runbook {i}",
            )
        assert client.recall("deploy window rollback runbook")["results"]
        client.close()
        del client
        emb.reset_engine_cache()
        gc.collect()

        # Checkpoint through a subprocess, then corrupt a copy. The copy
        # matters: no engine from the setup holds it, so a background
        # materializer thread cannot touch the bytes under assertion and
        # turn this into a flake.
        subprocess.run(
            [
                sys.executable, "-c",
                "import sqlite3, sys; "
                "c = sqlite3.connect(sys.argv[1]); "
                "c.execute('PRAGMA wal_checkpoint(TRUNCATE)'); c.close()",
                str(source),
            ],
            check=True, capture_output=True, timeout=60,
        )
        damaged = tmp_path / "damaged.db"
        shutil.copyfile(source, damaged)
        _corrupt(damaged)
        status, detail = emb._run_quickcheck_subprocess(str(damaged))
        assert status == "damaged", f"setup did not damage the store: {status} {detail}"
        emb.reset_engine_cache()

        def snapshot() -> dict[str, str]:
            return {
                p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                for p in sorted(tmp_path.iterdir())
                if p.name.startswith("damaged.db")
            }

        # The setup probe above has already run, and a read-only open of
        # a WAL store recreates an empty -wal plus its -shm index when
        # they are missing. The store's own bytes do not move. Taking
        # the snapshot here means the assertion below covers all three
        # files across the refused open, rather than pretending the
        # sidecars were never there.
        before = snapshot()
        assert "damaged.db" in before
        with pytest.raises(emb.YantrikDBStoreIntegrityError):
            emb.EmbeddedYantrikDBClient(_cfg(client_module, damaged))
        # No client came back, so recall, recall_as_of and close have no
        # receiver. That is the strongest form of "recall did not write":
        # the engine that would have migrated, vacuumed and reinforced
        # was never constructed. The snapshot covers the -wal and -shm
        # beside it as well as the store itself.
        assert snapshot() == before
