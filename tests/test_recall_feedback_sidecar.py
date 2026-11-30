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
