"""Windows reach: a reader holding the file must not cost an increment, and an
unreadable file is not a corrupt one.

Both were measured on Windows 11 / Python 3.13 against `5fa4c97`:

1. `os.replace` fails with PermissionError while any handle has the file open.
   `_save_recall_feedback` swallowed that at debug level, so with a reader in a
   tight loop 200 bumps kept 196 — and with two readers, 9 to 13. The same test
   with a bounded retry kept 200 of 200.
2. `_read_recall_feedback_raw` returned "corrupt" for any OSError, so the bump
   path would quarantine a valid sidecar whose only problem was being replaced
   at that instant — resetting every count, which is the failure this code
   exists to prevent.

The Linux runs of these tests cannot reproduce (1) — POSIX replaces an open file
happily — so the assertion is on the outcome, which holds on both platforms.
"""
from __future__ import annotations

import json
import threading
import time


def _provider(provider_module, path):
    p = provider_module.YantrikDBMemoryProvider()
    p._recall_feedback_path = path
    p._recall_feedback_lock = threading.Lock()
    return p


def test_concurrent_reader_does_not_cost_increments(provider_module, tmp_path):
    path = tmp_path / "yantrikdb-recall-feedback.json"
    p = _provider(provider_module, path)
    stop = threading.Event()

    def reader():
        while not stop.is_set():
            try:
                json.loads(path.read_text())
            except (FileNotFoundError, PermissionError, json.JSONDecodeError):
                pass
            stop.wait(0.002)

    t = threading.Thread(target=reader, daemon=True)
    t.start()
    try:
        for i in range(200):
            p._bump_recall_feedback([f"rid-{i}"], "surfaced")
    finally:
        stop.set()
        t.join(5)
    assert len(json.loads(path.read_text())) == 200


def test_unreadable_sidecar_is_skipped_not_quarantined(provider_module, tmp_path, monkeypatch):
    """A sharing violation is not corruption: the counts must survive."""
    path = tmp_path / "yantrikdb-recall-feedback.json"
    path.write_text(json.dumps({"rid-1": {"surfaced": 7, "reinforced": 3}}))
    p = _provider(provider_module, path)

    real_read_text = type(path).read_text

    def flaky(self, *a, **kw):
        if self == path:
            raise PermissionError("file is being replaced")
        return real_read_text(self, *a, **kw)

    monkeypatch.setattr(type(path), "read_text", flaky)
    p._bump_recall_feedback(["rid-2"], "surfaced")

    quarantined = list(tmp_path.glob("*.corrupt-*"))
    assert quarantined == [], f"a valid sidecar was quarantined: {quarantined}"
    monkeypatch.undo()
    kept = json.loads(path.read_text())
    assert kept["rid-1"]["surfaced"] == 7, kept


def test_a_good_read_still_writes(provider_module, tmp_path):
    """The retry path must not turn a healthy file into a skipped write."""
    path = tmp_path / "yantrikdb-recall-feedback.json"
    path.write_text(json.dumps({"rid-1": {"surfaced": 1}}))
    p = _provider(provider_module, path)
    p._bump_recall_feedback(["rid-1"], "surfaced")
    assert json.loads(path.read_text())["rid-1"]["surfaced"] == 2


def test_quarantine_names_do_not_collide(provider_module, tmp_path):
    """Two quarantines in the same second used to overwrite the first backup."""
    path = tmp_path / "yantrikdb-recall-feedback.json"
    p = _provider(provider_module, path)
    for _ in range(3):
        path.write_text("{not json")
        assert p._read_recall_feedback_raw()[1] == "corrupt"
        assert p._quarantine_damaged_sidecar() is True
        time.sleep(0.001)
    names = sorted(q.name for q in tmp_path.glob("*.corrupt-*"))
    assert len(names) == 3, names
