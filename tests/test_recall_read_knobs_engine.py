"""Engine contract: what does `skip_reinforce` actually suppress?

Mock-based tests only prove that a keyword is forwarded. The claim is about the
*engine's* behaviour, so this module runs the real embedded engine in a separate
`-I` interpreter (the plugin tree is also called `yantrikdb` and would shadow the
engine in-process) and measures what changes on a throwaway store.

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

PROBE = r'''
import json, sqlite3, tempfile, sys
from yantrikdb import YantrikDB
DIM = 8
VEC = [1.0] + [0.0] * (DIM - 1)

class Stub:
    def encode(self, text):
        return VEC

def state(path):
    con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    rows = con.execute("select rid, access_count, last_access, half_life "
                       "from memories order by rid").fetchall()
    ops = con.execute("select count(*) from oplog").fetchone()[0]
    con.close()
    return rows, ops

def table_counts(path):
    con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    names = [r[0] for r in con.execute(
        "select name from sqlite_master where type='table' "
        "and name not like 'sqlite_%' and name not like '%_fts%'").fetchall()]
    counts = {n: con.execute(f'select count(*) from "{n}"').fetchone()[0] for n in names}
    con.close()
    return counts

def diff_counts(a, b):
    return {k: (a.get(k, 0), b.get(k, 0)) for k in set(a) | set(b) if a.get(k, 0) != b.get(k, 0)}

def new_ops(path, before, after_n):
    if after_n <= before:
        return []
    con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    rows = [r[0] for r in con.execute(
        "select op_type from oplog order by rowid desc limit ?", (after_n - before,))]
    con.close()
    return rows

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

    before, ops_before = state(path)
    tables_before = table_counts(path)
    res_quiet = db.recall(query="Deploy-Zielraum eu-central-1", top_k=3,
                          namespace="default", skip_reinforce=True)
    after, ops_after = state(path)
    tables_after = table_counts(path)
    out["quiet"] = {
        "hits": len(res_quiet),
        "state_unchanged": after == before,
        "new_ops": new_ops(path, ops_before, ops_after),
        # „Schreibfrei" heisst mehr als „kein Oplog": auch Impressionen, Labels
        # oder Zaehler koennten wachsen. Das ist die ehrliche Messung.
        "table_diff": diff_counts(tables_before, tables_after),
    }

    ops_mid = ops_after
    res_loud = db.recall(query="Deploy-Zielraum eu-central-1", top_k=3, namespace="default")
    after2, ops_after2 = state(path)
    out["loud"] = {
        "hits": len(res_loud),
        "state_changed": after2 != after,
        "new_ops": new_ops(path, ops_mid, ops_after2),
    }
print(json.dumps(out))
'''


def _run_probe() -> dict:
    p = subprocess.run([sys.executable, "-I", "-c", PROBE],
                       capture_output=True, text=True, timeout=300)
    if p.returncode != 0:
        pytest.skip(f"engine probe unavailable: {p.stderr.strip()[:300]}")
    return json.loads(p.stdout.strip().splitlines()[-1])


@pytest.fixture(scope="module")
def probe() -> dict:
    return _run_probe()


def test_skip_reinforce_leaves_the_counters_alone(probe):
    assert probe["quiet"]["hits"] > 0, "die Abfrage muss Treffer liefern, sonst prueft der Test nichts"
    assert probe["quiet"]["state_unchanged"], (
        "access_count/last_access/half_life dürfen sich mit skip_reinforce nicht ändern"
    )
    assert "reinforce" not in probe["quiet"]["new_ops"], (
        f"reinforce trotz skip_reinforce: {probe['quiet']['new_ops']}"
    )


def test_the_control_arm_moves_the_counters(probe):
    """Ohne den Schalter muss die Verstärkung sichtbar sein — sonst misst der
    erste Test nichts Besonderes."""
    assert probe["loud"]["state_changed"]
    assert "reinforce" in probe["loud"]["new_ops"]


def test_record_what_still_writes(probe):
    """Dokumentiert, ob `skip_reinforce` auch schreibfrei ist.

    Der Test schlaegt nicht fehl, wenn andere Operationen anhaengen — er haelt
    fest, welche. Nur so ist „read-only" eine belegte und keine behauptete
    Eigenschaft.
    """
    extra = [op for op in probe["quiet"]["new_ops"] if op != "reinforce"]
    print(f"skip_reinforce: zusaetzliche Ops = {sorted(set(extra)) or 'keine'}")
    print(f"skip_reinforce: Tabellen-Aenderungen = {probe['quiet']['table_diff'] or 'keine'}")
    assert isinstance(extra, list)
