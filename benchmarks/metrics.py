"""recall_any/all@k on the non-abstention questions (official convention), overall and per type.

  python -I metrics.py out1.jsonl [out2.jsonl ...]
"""
import json
import sys
from collections import defaultdict

KS = (1, 5, 10)


def load(paths):
    rows = {}
    for p in paths:
        with open(p, encoding="utf-8") as fh:
            lines = fh.read().splitlines()
        for line in lines:
            if line.strip():
                r = json.loads(line)
                rows[r["qid"]] = r
    return list(rows.values())


def score(rows):
    acc = defaultdict(float)
    for r in rows:
        gold = set(r["gold"])
        for k in KS:
            top = set(r["ranked"][:k])
            acc[f"any@{k}"] += bool(gold & top)
            acc[f"all@{k}"] += gold <= top
    return {m: round(100 * v / len(rows), 1) for m, v in acc.items()} if rows else {}


def main():
    rows = [r for r in load(sys.argv[1:]) if not r["qid"].endswith("_abs")]
    print(f"n={len(rows)} (non-abstention)")
    print("overall", score(rows))
    by = defaultdict(list)
    for r in rows:
        by[r["type"]].append(r)
    for t, rs in sorted(by.items()):
        s = score(rs)
        print(f"{t:28s} n={len(rs):3d} any@1={s['any@1']:5.1f} any@5={s['any@5']:5.1f} "
              f"all@5={s['all@5']:5.1f} all@10={s['all@10']:5.1f}")
    lat = sorted(r["recall_ms"] for r in rows)
    print("recall ms median", lat[len(lat) // 2], "p95", lat[int(len(lat) * .95)])


if __name__ == "__main__":
    main()
