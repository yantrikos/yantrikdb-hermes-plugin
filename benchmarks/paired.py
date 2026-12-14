"""Paired comparison of two arms on the same questions: wins/losses and exact two-sided McNemar p.

  python -I paired.py <armA_glob_prefix> <armB_glob_prefix>     e.g. out/full_both out/full_vault
  python -I paired.py A B --b-col ledger_ranked     score arm B from another ranked column
"""
import glob
import json
import sys
from collections import defaultdict
from math import comb


def load(prefix, col="ranked"):
    rows = {}
    for p in glob.glob(prefix + "_*.jsonl"):
        with open(p, encoding="utf-8") as fh:
            lines = fh.read().splitlines()
        for line in lines:
            if line.strip():
                r = json.loads(line)
                if not r["qid"].endswith("_abs"):
                    r["ranked"] = r.get(col) or []
                    rows[r["qid"]] = r
    return rows


def hit(r, metric, k):
    gold, top = set(r["gold"]), set(r["ranked"][:k])
    return bool(gold & top) if metric == "any" else gold <= top


def mcnemar(b, c):
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(comb(n, i) for i in range(0, min(b, c) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def main():
    args = sys.argv[1:]
    cols = {"--a-col": "ranked", "--b-col": "ranked"}
    for flag in cols:
        if flag in args:
            i = args.index(flag)
            cols[flag] = args[i + 1]
            del args[i:i + 2]
    sys.argv[1:] = args
    a, b = load(sys.argv[1], cols["--a-col"]), load(sys.argv[2], cols["--b-col"])
    qids = sorted(set(a) & set(b))
    groups = defaultdict(list)
    for q in qids:
        groups["overall"].append(q)
        groups[a[q]["type"]].append(q)
    print(f"A={sys.argv[1]}  B={sys.argv[2]}  n={len(qids)}")
    for metric, k in (("any", 1), ("any", 5), ("any", 10), ("all", 5), ("all", 10)):
        for g in ("overall", "multi-session", "temporal-reasoning", "knowledge-update", "single-session-preference"):
            qs = groups[g]
            wa = sum(hit(a[q], metric, k) and not hit(b[q], metric, k) for q in qs)
            wb = sum(hit(b[q], metric, k) and not hit(a[q], metric, k) for q in qs)
            pa = 100 * sum(hit(a[q], metric, k) for q in qs) / len(qs)
            pb = 100 * sum(hit(b[q], metric, k) for q in qs) / len(qs)
            print(f"{metric}@{k:<2} {g:26s} n={len(qs):3d} A={pa:5.1f} B={pb:5.1f} "
                  f"A-only={wa:3d} B-only={wb:3d} p={mcnemar(wa, wb):.4f}")


if __name__ == "__main__":
    main()
