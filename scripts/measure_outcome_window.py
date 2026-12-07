"""Measure the outcome window: does a busy skill push another one out?

Not part of CI (it writes 2,050 records). Run it where an engine is installed,
from a directory that is NOT the repo root, so `yantrikdb` resolves to the
installed engine rather than this checkout's plugin package:

    cd /tmp && python /path/to/yantrikdb-hermes-plugin/scripts/measure_outcome_window.py

Prints the full enumeration, the capped one (10 pages, the plugin's default),
and which skill histories the cap dropped.
"""
from __future__ import annotations

import os
import sys
import time

from yantrikdb._yantrikdb_rust import YantrikDB

DB = "/tmp/ydb-contract-2000.db"
NS = "outcome_substrate"
DOMAIN = "skill_outcome"

for suffix in ("", "-wal", "-shm"):
    p = DB + suffix
    if os.path.exists(p):
        os.unlink(p)


class Dim256:
    def encode(self, text: str):
        h = sum(ord(c) * (i + 1) for i, c in enumerate(text)) or 1
        return [((h >> (i * 5)) & 0xFF) / 255.0 for i in range(256)]


db = YantrikDB.with_default(DB)
db.set_embedder(Dim256(), allow_unverified_embedder=True)
print("embedder ready:", db.has_embedder())

NOW = int(time.time())

# 150 old records for a quiet skill, then 1_900 newer ones for a noisy skill.
# 2_050 outcome records total — 50 more than the plugin's 10-page cap of 2_000.
BATCH = []
for i in range(150):
    BATCH.append(("quiet", 0, NOW - 10_000 + i))
for i in range(1_900):
    BATCH.append(("noisy", 0, NOW - 1_000 + i))

t0 = time.time()
for n, (sid, _, created) in enumerate(BATCH, 1):
    db.record(
        text=f"outcome {sid} {n}",
        memory_type="episodic",
        namespace=NS,
        domain=DOMAIN,
        metadata={"record_type": "skill_outcome", "skill_id": sid,
                  "phase": "outcome", "succeeded": True},
        created_at=created,
    )
    if n % 500 == 0:
        print(f"  written {n}/{len(BATCH)}  {time.time()-t0:.1f}s", flush=True)

total = db.count(namespace=NS) if hasattr(db, "count") else None
print("count(namespace):", total)

# --- full keyset pagination, exactly as the plugin does it ---
def enumerate_all(page_size=200, max_pages=None):
    out, cursor, pages = [], None, 0
    while True:
        if max_pages is not None and pages >= max_pages:
            break
        kw = dict(namespace=NS, domain=DOMAIN, limit=page_size, order="desc")
        if cursor:
            kw["since_rid"] = cursor
        page = db.list_records(**kw)
        rows = page["records"]
        out.extend(rows)
        cursor = page["next_cursor"]
        pages += 1
        if not cursor or not rows:
            break
    return out, pages


full, pages_full = enumerate_all()
print(f"\nFULL: {len(full)} rows in {pages_full} pages")
ids = {r["metadata"]["skill_id"] for r in full}
print("  distinct skill_ids:", ids)
rids = [r["rid"] for r in full]
print("  duplicate rids:", len(rids) - len(set(rids)))

capped, pages_capped = enumerate_all(max_pages=10)
print(f"\nCAPPED (10 pages = 2_000): {len(capped)} rows in {pages_capped} pages")
ids_capped = {r["metadata"]["skill_id"] for r in capped}
print("  distinct skill_ids:", ids_capped)
print("  MISSING:", ids - ids_capped)

# The plugin filters by skill_id *after* the capped scan.
for sid in ("quiet", "noisy"):
    print(f"  {sid}: {sum(1 for r in capped if r['metadata']['skill_id'] == sid)} rows visible"
          f" of {sum(1 for r in full if r['metadata']['skill_id'] == sid)} total")

# --- cursor semantics: is since_rid exclusive? ---
first = db.list_records(namespace=NS, domain=DOMAIN, limit=3, order="desc")
first_ids = [r["rid"] for r in first["records"]]
print("\ncursor check: first page rids =", first_ids, "next_cursor =", first["next_cursor"])
second = db.list_records(namespace=NS, domain=DOMAIN, limit=3, order="desc",
                         since_rid=first["next_cursor"])
second_ids = [r["rid"] for r in second["records"]]
print("  second page rids =", second_ids)
print("  overlap (must be 0):", len(set(first_ids) & set(second_ids)))

# --- order semantics ---
asc = db.list_records(namespace=NS, domain=DOMAIN, limit=2, order="asc")
desc = db.list_records(namespace=NS, domain=DOMAIN, limit=2, order="desc")
print("\norder asc first:", [r["rid"] for r in asc["records"]])
print("order desc first:", [r["rid"] for r in desc["records"]])
