"""Engine contract: what does `skip_reinforce` actually suppress?

Mock-based tests only prove that a keyword is forwarded. The claim is about the
*engine's* behaviour, so this module runs the real embedded engine in a separate
`-I` interpreter (the plugin tree is also called `yantrikdb` and would shadow the
engine in-process) and measures what changes on a throwaway store.

**Two processes, never two SQLite libraries in one.** The probe process imports
`yantrikdb` and nothing else: every read of the store happens in a short-lived
child that imports `sqlite3` only. Opening a foreign connection alongside the
embedded engine is the case the engine guards against (yantrikos/yantrikdb#225):
a closing foreign connection can unlink the store's `-shm`/`-wal` under the engine,
and a tainted engine alive in the same process dies with a bus error later
(engine `tests/test_foreign_sqlite_short_lived.py`, #345). That is what the one
SIGBUS-then-pass run looked like from outside.

Two things are distinguished, because they are not the same:

  * **suppressed reinforcement** — `access_count`, `last_access` and `half_life`
    of the hits stay untouched and no `reinforce` operation is appended;
  * **fully write-free recall** — nothing at all is appended to the oplog.

A recall may still record an impression or a label even when it does not
reinforce; if it does, the result must not be called "read-only".
"""
from __future__ import annotations

import json
import subprocess
import sys

import pytest

#: Exit code the probe uses to say "the engine is not importable here".
#: Anything else non-zero is a real failure, not a reason to skip.
NO_ENGINE = 42

#: Reads the store with stdlib sqlite3 only. Runs as its own process, so the
#: probe process never holds two SQLite libraries at once.
READER = r'''
import json, sqlite3, sys

path, mode = sys.argv[1], sys.argv[2]
con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
try:
    if mode == "state":
        out = {
            "rows": con.execute(
                "select rid, access_count, last_access, half_life from memories order by rid"
            ).fetchall(),
            "ops": con.execute("select count(*) from oplog").fetchone()[0],
        }
    elif mode == "tables":
        names = [r[0] for r in con.execute(
            "select name from sqlite_master where type='table' "
            "and name not like 'sqlite_%' and name not like '%_fts%'"
        ).fetchall()]
        out = {n: con.execute(f'select count(*) from "{n}"').fetchone()[0] for n in names}
    elif mode == "ops":
        limit = int(sys.argv[3])
        out = [r[0] for r in con.execute(
            "select op_type from oplog order by rowid desc limit ?", (limit,)
        )]
    else:
        raise SystemExit(f"unknown reader mode {mode}")
finally:
    con.close()
print(json.dumps(out))
'''

PROBE = r'''
import json, subprocess, sys, tempfile
try:
    from yantrikdb import YantrikDB
except ModuleNotFoundError as e:
    # Only a missing engine is a skip; any other import failure is a failure.
    if e.name == "yantrikdb":
        sys.exit(42)
    raise

DIM = 8
VEC = [1.0] + [0.0] * (DIM - 1)
READER = sys.argv[1]


class Stub:
    def encode(self, text):
        return VEC


def read(path, mode, extra=None):
    """Read through a separate process: never a second SQLite library here."""
    cmd = [sys.executable, "-I", "-c", READER, path, mode]
    if extra is not None:
        cmd.append(str(extra))
    out = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
    if out.returncode != 0:
        raise SystemExit("reader failed: " + out.stderr.strip()[:300])
    return json.loads(out.stdout.strip().splitlines()[-1])


out = {}
with tempfile.TemporaryDirectory() as td:
    path = td + "/t.db"
    db = YantrikDB(path, embedding_dim=DIM)
    db.set_embedder(Stub())
    for i in range(3):
        db.record(f"Der Deploy-Zielraum ist eu-central-1, Notiz {i}.",
                  memory_type="episodic", importance=0.5, valence=0.0,
                  half_life=604800.0, metadata={}, embedding=VEC, namespace="default",
                  certainty=0.8, domain="general", source="user")

    before = read(path, "state")
    tables_before = read(path, "tables")
    res_quiet = db.recall(query="Deploy-Zielraum eu-central-1", top_k=3,
                          namespace="default", skip_reinforce=True)
    after = read(path, "state")
    tables_after = read(path, "tables")
    out["quiet"] = {
        "hits": len(res_quiet),
        "state_unchanged": after["rows"] == before["rows"],
        "new_ops": read(path, "ops", after["ops"] - before["ops"]) if after["ops"] > before["ops"] else [],
        # "write-free" means more than "no oplog row": impressions, labels or
        # counters could grow too. This is the honest measurement.
        "table_diff": {k: (tables_before.get(k, 0), tables_after.get(k, 0))
                       for k in set(tables_before) | set(tables_after)
                       if tables_before.get(k, 0) != tables_after.get(k, 0)},
    }

    res_loud = db.recall(query="Deploy-Zielraum eu-central-1", top_k=3, namespace="default")
    after2 = read(path, "state")
    out["loud"] = {
        "hits": len(res_loud),
        "state_changed": after2["rows"] != after["rows"],
        "new_ops": read(path, "ops", after2["ops"] - after["ops"]) if after2["ops"] > after["ops"] else [],
    }

    # Close before the temporary directory is removed: on Windows an open store
    # makes TemporaryDirectory cleanup fail with PermissionError, which skipped
    # all three tests there.
    db.close()
print(json.dumps(out))
'''


def _run_probe() -> dict:
    p = subprocess.run([sys.executable, "-I", "-c", PROBE, READER],
                       capture_output=True, text=True, timeout=600)
    if p.returncode == NO_ENGINE:
        pytest.skip(f"native engine not importable: {p.stderr.strip()[:200]}")
    if p.returncode != 0:
        pytest.fail(f"engine probe failed (rc={p.returncode}):\n{p.stderr.strip()[-1200:]}")
    return json.loads(p.stdout.strip().splitlines()[-1])


@pytest.fixture(scope="module")
def probe() -> dict:
    return _run_probe()


def test_skip_reinforce_leaves_the_counters_alone(probe):
    assert probe["quiet"]["hits"] > 0, "the query must return hits, otherwise this tests nothing"
    assert probe["quiet"]["state_unchanged"], (
        "access_count/last_access/half_life must not change under skip_reinforce"
    )
    assert "reinforce" not in probe["quiet"]["new_ops"], (
        f"reinforce happened despite skip_reinforce: {probe['quiet']['new_ops']}"
    )


def test_the_control_arm_moves_the_counters(probe):
    """Without the switch the reinforcement must be visible — otherwise the
    first test measures nothing specific."""
    assert probe["loud"]["state_changed"]
    assert "reinforce" in probe["loud"]["new_ops"]


def test_record_what_still_writes(probe):
    """Documents whether `skip_reinforce` is also write-free.

    The test does not fail when other operations are appended — it records which.
    Only then is "read-only" a measured property rather than a claimed one.
    """
    extra = [op for op in probe["quiet"]["new_ops"] if op != "reinforce"]
    print(f"skip_reinforce: additional ops = {sorted(set(extra)) or 'none'}")
    print(f"skip_reinforce: table changes  = {probe['quiet']['table_diff'] or 'none'}")
    assert isinstance(extra, list)
