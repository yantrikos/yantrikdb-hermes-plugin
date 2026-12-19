"""recall_any/all@k on the non-abstention questions (official convention), overall and per type.

  python -I metrics.py out1.jsonl [out2.jsonl ...]
  python -I metrics.py --block prefetch_ranked_rid out*.jsonl   # one prefetch block column
  python -I metrics.py --sweep out*.jsonl                       # rows written with --sweep-*
  python -I metrics.py --ranked ledger_ranked out*.jsonl        # another ranked column
  python -I metrics.py --packs out*.jsonl                       # evidence-pack coverage

A block is scored as a set, not a ranking: non-empty share over every question (memory
always exists), and the share of non-abstention questions whose block holds any / all
of the gold sessions.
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


def block_score(rows, column, nonempty=None):
    """(non-empty %, any-gold %, all-gold %) of a block column."""
    if not rows:
        return {}
    answerable = [r for r in rows if not r["qid"].endswith("_abs")]
    nonempty = nonempty or (lambda r: bool(r[column]))
    out = {"n": len(rows), "nonempty": 100 * sum(map(nonempty, rows)) / len(rows)}
    if answerable:
        out["any_gold"] = 100 * sum(bool(set(r["gold"]) & set(r[column])) for r in answerable) / len(answerable)
        out["all_gold"] = 100 * sum(set(r["gold"]) <= set(r[column]) for r in answerable) / len(answerable)
    return {k: round(v, 1) if isinstance(v, float) else v for k, v in out.items()}


def pack_main(rows):
    """All-evidence % per pack (mode@budget), answerable questions with evidence turns."""
    rows = [r for r in rows if not r["qid"].endswith("_abs") and r.get("pack")]
    keys = sorted({k for r in rows for k in r["pack"]},
                  key=lambda k: (int(k.split("@")[1]), k.split("@")[0]))
    by_type = sorted({r["type"] for r in rows})
    for key in keys:
        cells = [r for r in rows if key in r["pack"] and r["pack"][key]["n_ev"] > 0]
        if not cells:
            continue
        all_ev = 100 * sum(r["pack"][key]["all"] for r in cells) / len(cells)
        mean = 100 * sum(r["pack"][key]["n_in"] / r["pack"][key]["n_ev"] for r in cells) / len(cells)
        chars = sorted(r["pack"][key]["chars"] for r in cells)
        types = " ".join(
            f"{t[:12]}:{100 * sum(r['pack'][key]['all'] for r in cells if r['type'] == t) / max(1, sum(r['type'] == t for r in cells)):.1f}"
            for t in by_type)
        print(f"{key:16s} n={len(cells)} all-evidence {all_ev:5.1f}%  mean turns {mean:5.1f}%  "
              f"chars p50 {chars[len(chars) // 2]}  || {types}")


def _pct(values, q):
    values = sorted(values)
    return values[min(len(values) - 1, int(len(values) * q))] if values else 0


def block_main(rows, column):
    flag = {"prefetch_ranked": "prefetch_nonempty", "prefetch_ranked_rid": "prefetch_nonempty",
            "prefetch_warm_ranked": "prefetch_warm_nonempty"}.get(column)
    nonempty = (lambda r: bool(r[flag])) if flag else None
    print(f"{column}: overall", block_score(rows, column, nonempty))
    by = defaultdict(list)
    for r in rows:
        by[r["type"]].append(r)
    for t, rs in sorted(by.items()):
        print(f"  {t:28s}", block_score(rs, column, nonempty))
    if rows and "prefetch_ms" in rows[0]:
        ms = [r["prefetch_ms"] for r in rows]
        chars = [r.get("prefetch_chars", 0) for r in rows]
        print(f"prefetch ms median {_pct(ms, .5)} p95 {_pct(ms, .95)} max {max(ms)}; "
              f"block chars median {_pct(chars, .5)} p95 {_pct(chars, .95)}")


def sweep_main(rows):
    cells = defaultdict(list)
    for r in rows:
        for c in r.get("sweep") or []:
            cells[(c["floor"], c["budget"], c["items"])].append(
                {"qid": r["qid"], "gold": r["gold"], "ranked": c["ranked_rid"],
                 "nonempty": c["nonempty"], "chars": c["chars"], "truncated": c["truncated"]})
    print(f"{'floor':>5} {'budget':>6} {'items':>5} {'n':>4} {'nonempty':>8} {'any_gold':>8} "
          f"{'all_gold':>8} {'chars_p50':>9} {'chars_p95':>9} {'trunc%':>6}")
    for (floor, budget, items), cs in sorted(cells.items()):
        s = block_score(cs, "ranked", lambda c: c["nonempty"])
        chars = [c["chars"] for c in cs]
        trunc = 100 * sum(c["truncated"] for c in cs) / len(cs)
        print(f"{floor:5.2f} {budget:6d} {items:5d} {s['n']:4d} {s['nonempty']:8.1f} "
              f"{s.get('any_gold', 0):8.1f} {s.get('all_gold', 0):8.1f} {_pct(chars, .5):9d} "
              f"{_pct(chars, .95):9d} {trunc:6.1f}")


def main():
    args = sys.argv[1:]
    if args and args[0] == "--sweep":
        sweep_main(load(args[1:]))
        return
    if args and args[0] == "--block":
        block_main(load(args[2:]), args[1])
        return
    if args and args[0] == "--packs":
        pack_main(load(args[1:]))
        return
    col = "ranked"
    if args and args[0] == "--ranked":  # e.g. --ranked ledger_ranked (#161 ledger lane)
        col, args = args[1], args[2:]
    rows = [r for r in load(args) if not r["qid"].endswith("_abs")]
    for r in rows:
        r["ranked"] = r.get(col) or []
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
