"""The recall-feedback sidecar must not lose counts silently.

Three failure modes were reproduced against 7fcdb7e with a real file:

A) two provider instances in one process (each with its own threading.Lock) read the
   same document, and the later writer drops the earlier one's increments
B) a torn write (crash between truncate and flush) left invalid JSON, which the loader
   turned into an empty sidecar — total loss, silently
C) the write was a plain `write_text`, so a reader could observe a partial document

The fix is a temp file + `os.replace` (atomic) and a file lock for the cross-instance
and cross-process read-modify-write.
"""
from __future__ import annotations

import json
import threading


def _provider(provider_module, path):
    p = provider_module.YantrikDBMemoryProvider()
    p._recall_feedback_path = path
    p._recall_feedback_lock = threading.Lock()
    return p


def test_torn_file_is_not_silently_discarded(provider_module, tmp_path):
    path = tmp_path / "yantrikdb-recall-feedback.json"
    path.write_text('{"rid-1": {"surfaced": 3, "reinfor')
    p = _provider(provider_module, path)

    assert p._load_recall_feedback() == {}
    assert path.exists(), "the damaged file must stay for inspection"


def test_save_is_atomic(provider_module, tmp_path):
    path = tmp_path / "yantrikdb-recall-feedback.json"
    p = _provider(provider_module, path)
    p._bump_recall_feedback(["rid-1"], "surfaced")

    assert not list(tmp_path.glob("*.tmp")), "a temp file was left behind"
    assert json.loads(path.read_text())["rid-1"]["surfaced"] == 1


def test_two_instances_do_not_lose_increments(provider_module, tmp_path):
    """The reproduced loss: 40 expected increments, 20 survived."""
    path = tmp_path / "yantrikdb-recall-feedback.json"
    a = _provider(provider_module, path)
    b = _provider(provider_module, path)

    def bump(prov, prefix):
        for i in range(20):
            prov._bump_recall_feedback([f"{prefix}{i}"], "surfaced")

    t1 = threading.Thread(target=bump, args=(a, "a"))
    t2 = threading.Thread(target=bump, args=(b, "b"))
    t1.start()
    t2.start()
    t1.join(20)
    t2.join(20)

    data = json.loads(path.read_text())
    assert len(data) == 40, f"{len(data)} of 40 rids survived"


def test_second_process_view_sees_a_complete_document(provider_module, tmp_path):
    """A reader must never observe a half-written file (atomic replace)."""
    path = tmp_path / "yantrikdb-recall-feedback.json"
    p = _provider(provider_module, path)
    errors = []
    stop = threading.Event()

    def reader():
        while not stop.is_set():
            try:
                json.loads(path.read_text())
            except FileNotFoundError:
                pass
            except PermissionError:
                # Windows: opening during the writer's os.replace is a transient
                # sharing violation, not a torn read; keep reading.
                pass
            except json.JSONDecodeError as exc:  # pragma: no cover - the bug
                errors.append(exc)

    t = threading.Thread(target=reader, daemon=True)
    t.start()
    for i in range(50):
        p._bump_recall_feedback([f"rid-{i}"], "surfaced")
    stop.set()
    t.join(5)
    assert not errors, f"reader saw invalid JSON {len(errors)}×"


def test_a_damaged_file_is_not_overwritten_by_the_next_write(provider_module, tmp_path):
    """Loading a damaged sidecar reports it; the next bump must keep the evidence."""
    path = tmp_path / "yantrikdb-recall-feedback.json"
    path.write_text('{"rid-1": {"surfaced": 3, "reinfor')
    p = _provider(provider_module, path)

    assert p._load_recall_feedback() == {}          # reported, empty result
    p._bump_recall_feedback(["rid-2"], "surfaced")  # now write

    backups = list(tmp_path.glob("*.corrupt-*"))
    assert backups, "the damaged file was overwritten instead of set aside"
    assert "rid-1" in backups[0].read_text(), "backup lost the damaged bytes"
    written = json.loads(path.read_text())
    assert written["rid-2"]["surfaced"] == 1


def test_purge_uses_the_file_lock_and_keeps_the_document_valid(provider_module, tmp_path):
    path = tmp_path / "yantrikdb-recall-feedback.json"
    a = _provider(provider_module, path)
    b = _provider(provider_module, path)
    a._bump_recall_feedback(["keep", "drop"], "surfaced")
    b._purge_recall_feedback("drop")
    data = json.loads(path.read_text())
    assert "drop" not in data and "keep" in data


def test_a_repaired_file_receives_the_increment(provider_module, tmp_path):
    """Read and write are one critical section: a file repaired in between is loaded,
    keeps its contents, and the increment lands on top."""
    path = tmp_path / "yantrikdb-recall-feedback.json"
    path.write_text('{"broken": ')
    p = _provider(provider_module, path)
    assert p._load_recall_feedback() == {}                 # an earlier read saw damage
    path.write_text(json.dumps({"repaired": {"surfaced": 7}}))   # another writer fixes it
    p._bump_recall_feedback(["new"], "surfaced")
    data = json.loads(path.read_text())
    assert data["repaired"]["surfaced"] == 7, "the repaired entry was lost"
    assert data["new"]["surfaced"] == 1, "the increment was dropped"
    assert not list(tmp_path.glob("*.corrupt-*")), "a valid file was quarantined"


def test_damaged_file_is_kept_when_it_cannot_be_moved(provider_module, tmp_path, monkeypatch):
    """If the filesystem refuses the move, the damaged file wins: nothing is overwritten."""
    path = tmp_path / "yantrikdb-recall-feedback.json"
    path.write_text('{"broken": ')
    p = _provider(provider_module, path)
    p._load_recall_feedback()

    import os as _os
    real_replace = _os.replace

    def refuse_backup(src, dst, *a, **kw):
        if ".corrupt-" in str(dst):
            raise OSError("read-only filesystem")
        return real_replace(src, dst, *a, **kw)

    monkeypatch.setattr(_os, "replace", refuse_backup)
    p._bump_recall_feedback(["new"], "surfaced")

    monkeypatch.setattr(_os, "replace", real_replace)
    assert path.read_text() == '{"broken": ', "the damaged file was overwritten"
    assert not list(tmp_path.glob("*.corrupt-*"))


CHILD = r'''
import importlib.util, pathlib, sys, threading
repo, path, n, prefix = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
pkg = pathlib.Path(repo) / "yantrikdb"
spec = importlib.util.spec_from_file_location("ydbp", str(pkg / "__init__.py"),
                                              submodule_search_locations=[str(pkg)])
m = importlib.util.module_from_spec(spec)
sys.modules["ydbp"] = m
spec.loader.exec_module(m)
p = m.YantrikDBMemoryProvider()
p._recall_feedback_path = pathlib.Path(path)
p._recall_feedback_lock = threading.Lock()
for i in range(n):
    p._bump_recall_feedback([f"{prefix}-{i}"], "surfaced")
'''


def test_competing_processes_do_not_lose_increments(provider_module, tmp_path):
    """Two real OS processes, 15 increments each: all 30 keys must survive.

    This is the platform-critical case: on Windows the previous implementation had no
    lock at all and kept 2 of 40 entries.
    """
    import subprocess
    import sys
    from pathlib import Path

    path = tmp_path / "yantrikdb-recall-feedback.json"
    repo = str(Path(provider_module.__file__).parent.parent)
    procs = [
        subprocess.Popen([sys.executable, "-c", CHILD, repo, str(path), "15", f"p{i}"])
        for i in (0, 1)
    ]
    for proc in procs:
        assert proc.wait(120) == 0, "child process failed"

    data = json.loads(path.read_text())
    assert len(data) == 30, f"{len(data)} of 30 keys survived two competing processes"


def test_lock_timeout_skips_the_write_instead_of_racing(provider_module, tmp_path):
    """When the lock cannot be taken, the write is skipped — never performed unprotected."""
    path = tmp_path / "yantrikdb-recall-feedback.json"
    path.write_text(json.dumps({"existing": {"surfaced": 1}}))
    p = _provider(provider_module, path)

    try:
        import fcntl
    except ImportError:  # pragma: no cover - Windows
        import msvcrt

        holder = path.with_name(path.name + ".lock").open("a+b")
        holder.seek(0)
        msvcrt.locking(holder.fileno(), msvcrt.LK_NBLCK, 1)
        try:
            with p._recall_feedback_file_lock(timeout=0.05) as locked:
                assert locked is False
            p._bump_recall_feedback(["blocked"], "surfaced")
        finally:
            holder.seek(0)
            msvcrt.locking(holder.fileno(), msvcrt.LK_UNLCK, 1)
            holder.close()
    else:
        holder = path.with_name(path.name + ".lock").open("a+b")
        fcntl.flock(holder.fileno(), fcntl.LOCK_EX)
        try:
            with p._recall_feedback_file_lock(timeout=0.05) as locked:
                assert locked is False
            p._bump_recall_feedback(["blocked"], "surfaced")
        finally:
            fcntl.flock(holder.fileno(), fcntl.LOCK_UN)
            holder.close()

    data = json.loads(path.read_text())
    assert "blocked" not in data, "a write slipped through without the lock"
    assert data["existing"]["surfaced"] == 1
