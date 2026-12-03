"""Reproducible extraction benchmark: legacy English extractor vs language packs.

Usage::

    python benchmarks/extraction/build_dataset.py > benchmarks/extraction/dataset.jsonl
    python benchmarks/extraction/run.py --pipeline legacy --json out-legacy.json
    python benchmarks/extraction/run.py --pipeline packs  --json out-packs.json

Scoring, fixed before the first run:

* a candidate matches an expectation when ``slot`` is equal and the values are
  equal after case-folding, whitespace collapsing and stripping outer
  punctuation — or when one value contains the other (a place captured with a
  trailing city district is not a different place);
* polarity must match; a negated fact counted as positive is a false positive
  **and** a missed expectation;
* an expectation without a candidate is a false negative; a candidate without an
  expectation is a false positive;
* latency is measured per sentence over the whole set, p50/p95, wall clock, in
  this process — not a simulation.

The legacy pipeline has no slots; ``_legacy_slot`` maps its patterns onto the
same vocabulary so the two arms are comparable. That mapping is part of the
measurement, and it is deliberately generous: the legacy extractor is given
every benefit of the doubt.
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT))

SLOT_FOR_LEGACY = {
    "preference": "preference",
    "identity": "identity.name",
    "possession": None,          # attribute.<attr>, resolved from metadata
    "location": None,            # resolved from the canonical text's relation
    "url": "reference.url",
    "email": "reference.email",
}


_ARTICLES = ("der ", "die ", "das ", "dem ", "den ", "the ", "le ", "la ", "les ")


def _norm(value: str) -> str:
    """Normalise both the annotation and the candidate identically.

    The extractor strips one leading article from place and organisation values
    by design (documented in ``packs/base.py``); the annotation keeps the
    sentence's wording. Normalising both sides is the fair comparison — it is
    not a tolerance for a different value.
    """
    v = " ".join(str(value).casefold().split()).strip(" .,;:!?\"'„“”")
    for art in _ARTICLES:
        if v.startswith(art):
            return v[len(art):]
    return v


#: Slots where a *documented* tolerance is allowed, and only in relaxed mode.
#: A place captured with an administrative suffix ("Berlin Mitte") or an
#: organisation with a legal form ("SAP SE") is the same value for a fact store,
#: but the strict number is reported next to the relaxed one, never instead.
TOLERANCE_SLOTS = {
    "location.residence", "location.origin", "work.employer",
}
TOLERANCE_SUFFIXES = {"mitte", "nord", "sued", "süd", "west", "ost", "se", "ag",
                      "gmbh", "ltd", "inc", "corp", "co", "kg", "e.v.", "e.v"}


def _values_match(expected: str, got: str, slot: str, *, relaxed: bool) -> bool:
    """Strict: normalised equality. Relaxed: a labelled tolerance for names."""
    e, g = _norm(expected), _norm(got)
    if e == g:
        return True
    if not relaxed or slot not in TOLERANCE_SLOTS:
        return False
    if not (len(e) >= 3 and len(g) >= 3):
        return False
    short, long = (e, g) if len(e) <= len(g) else (g, e)
    if not long.startswith(short) and not long.endswith(short):
        return False
    extra = long.replace(short, " ", 1).split()
    return bool(extra) and all(tok.strip(".,") in TOLERANCE_SUFFIXES for tok in extra)


def _legacy_slot(candidate) -> str | None:
    # Pattern names carry a language prefix in the earlier German extractor
    # ("de_location"); the legacy plugin module has none.
    pattern = candidate.pattern
    for pref in ("de_", "en_"):
        if pattern.startswith(pref):
            pattern = pattern[len(pref):]
    if pattern == "possession":
        attr = (candidate.metadata or {}).get("attribute", "")
        return f"attribute.{attr.split()[-1]}" if attr else None
    if pattern == "location":
        text = candidate.text
        if " works at " in text:
            return "work.employer"
        if " is from " in text:
            return "location.origin"
        if " lives in " in text:
            return "location.residence"
        return None
    return SLOT_FOR_LEGACY.get(pattern)


def _legacy_value(candidate) -> str:
    meta = candidate.metadata or {}
    for key in ("value", "name", "place", "url", "email"):
        if meta.get(key):
            return str(meta[key])
    return candidate.text


def run_legacy(text: str) -> list[dict]:
    from yantrikdb import extractor
    out = []
    for c in extractor.extract_candidates(text):
        slot = _legacy_slot(c)
        if not slot:
            continue
        out.append({"slot": slot, "value": _legacy_value(c), "polarity": 1,
                    "pattern": c.pattern})
    return out


def run_packs(text: str) -> list[dict]:
    from yantrikdb.extraction import extract
    return [
        {"slot": c.slot, "value": c.value, "polarity": c.polarity,
         "pattern": c.pattern, "modality": c.modality, "tense": c.tense,
         "correction": c.correction, "subject": c.subject}
        for c in extract(text)
    ]



# -- third arm: the earlier German extractor (Huy3ko/vela, branch
# yantrik-extractor-de). Same candidate shape, so the legacy adapter maps it.
VELA_DE_PATH = os.environ.get(
    "VELA_DE_EXTRACTOR", "/tmp/vela-de/code/yantrik-extractor/extractor_de.py")


def _load_vela():
    import importlib.util
    spec = importlib.util.spec_from_file_location("vela_extractor_de", VELA_DE_PATH)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["vela_extractor_de"] = mod
    spec.loader.exec_module(mod)
    return mod


_VELA = None


def init_vela() -> float:
    """Load the module once; return the initialisation time in ms."""
    global _VELA
    if _VELA is not None:
        return 0.0
    import time as _t
    t0 = _t.perf_counter()
    _VELA = _load_vela()
    return (_t.perf_counter() - t0) * 1000.0


def run_vela(text: str) -> list[dict]:
    mod = _VELA or _load_vela()
    out = []
    for c in mod.extract_candidates(text):
        slot = _legacy_slot(c)
        if not slot:
            continue
        out.append({"slot": slot, "value": _legacy_value(c), "polarity": 1,
                    "pattern": c.pattern})
    return out


ATTR_DIMS = ("modality", "tense", "correction", "subject")


def score(cases: list[dict], runner) -> dict:
    per_lang: dict[str, dict] = {}
    dims = {d: {"n": 0, "ok": 0} for d in ATTR_DIMS}
    relaxed_tp = relaxed_fp = 0
    latencies: list[float] = []
    errors: list[dict] = []
    for case in cases:
        t0 = time.perf_counter()
        got = runner(case["text"])
        latencies.append((time.perf_counter() - t0) * 1000.0)

        bucket = per_lang.setdefault(case["lang"], {
            "tp": 0, "fp": 0, "fn": 0, "cases": 0, "negatives": 0,
            "false_positives": [],
        })
        bucket["cases"] += 1
        if case["negative"]:
            bucket["negatives"] += 1

        expect = case["expect"]
        used = [False] * len(expect)
        for cand in got:
            hit = False
            for i, exp in enumerate(expect):
                if used[i] or exp["slot"] != cand["slot"]:
                    continue
                if exp.get("polarity", 1) != cand["polarity"]:
                    continue
                if _values_match(exp["value"], cand["value"], exp["slot"], relaxed=False):
                    used[i] = True
                    hit = True
                    bucket["tp"] += 1
                    if _values_match(exp["value"], cand["value"], exp["slot"], relaxed=True):
                        relaxed_tp += 1
                    else:
                        relaxed_tp += 0
                    # dimension accuracy, only where the case annotates it
                    for dim in ATTR_DIMS:
                        want = exp.get(dim, case.get(dim))
                        if want is None:
                            continue
                        dims[dim]["n"] += 1
                        got = cand.get(dim)
                        if dim == "correction":
                            ok = bool(got) == bool(want)
                        elif dim == "subject":
                            ok = str(got) == str(want)
                        else:
                            ok = str(got) == str(want)
                        dims[dim]["ok"] += 1 if ok else 0
                    break
            if not hit:
                bucket["fp"] += 1
                relaxed_fp += 1
                bucket["false_positives"].append({
                    "id": case["id"], "text": case["text"],
                    "slot": cand["slot"], "value": cand["value"],
                    "pattern": cand["pattern"],
                })
                errors.append({"kind": "fp", "id": case["id"],
                               "slot": cand["slot"], "value": cand["value"]})
        for i, exp in enumerate(expect):
            if not used[i]:
                bucket["fn"] += 1
                errors.append({"kind": "fn", "id": case["id"],
                               "slot": exp["slot"], "value": exp["value"]})

    summary = {}
    for lang, b in per_lang.items():
        tp, fp, fn = b["tp"], b["fp"], b["fn"]
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        summary[lang] = {
            "cases": b["cases"], "negatives": b["negatives"],
            "tp": tp, "fp": fp, "fn": fn,
            "precision": round(precision, 3),
            "recall": round(recall, 3),
            "f1": round(f1, 3),
            "false_positives": b["false_positives"],
        }
    lat = sorted(latencies)
    overall_tp = sum(v["tp"] for v in summary.values())
    overall_fp = sum(v["fp"] for v in summary.values())
    overall_fn = sum(v["fn"] for v in summary.values())
    return {
        "overall": {
            "tp": overall_tp, "fp": overall_fp, "fn": overall_fn,
            "precision": round(overall_tp / (overall_tp + overall_fp), 3) if overall_tp + overall_fp else 0.0,
            "recall": round(overall_tp / (overall_tp + overall_fn), 3) if overall_tp + overall_fn else 0.0,
        },
        "per_language": summary,
        "dimensions": {
            d: {"n": v["n"], "ok": v["ok"],
                "acc": round(v["ok"] / v["n"], 3) if v["n"] else None}
            for d, v in dims.items()
        },
        "relaxed": {
            "tp": relaxed_tp, "fp": relaxed_fp,
            "note": "subset of strict TP that names also match under the "
                    "documented suffix tolerance; strict is the reported number",
        },
        "latency_ms": {
            "p50": round(statistics.median(latencies), 3),
            "p95": round(lat[int(len(lat) * 0.95) - 1], 3) if lat else 0.0,
            "max": round(lat[-1], 3) if lat else 0.0,
            "sentences": len(lat),
        },
        "errors": errors,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default=str(HERE / "dataset.jsonl"))
    ap.add_argument("--pipeline", choices=["legacy", "packs", "vela", "all", "both"], default="both")
    ap.add_argument("--json", default="")
    args = ap.parse_args()

    cases = [json.loads(line) for line in Path(args.dataset).read_text().splitlines() if line.strip()]
    result: dict[str, dict] = {}
    if args.pipeline in ("legacy", "both", "all"):
        result["legacy"] = score(cases, run_legacy)
    if args.pipeline in ("packs", "both", "all"):
        result["packs"] = score(cases, run_packs)
    if args.pipeline in ("vela", "all"):
        init_ms = init_vela()
        result["vela-de"] = score(cases, run_vela)
        result["vela-de"]["latency_ms"]["init"] = round(init_ms, 2)
        result["vela-de"]["latency_ms"]["note"] = (
            "init measured separately; per-sentence numbers exclude it")

    for name, res in result.items():
        print(f"== {name}")
        print(f"   overall: {res['overall']}")
        for lang, s in res["per_language"].items():
            print(f"   {lang:5s} n={s['cases']:3d} neg={s['negatives']:2d} "
                  f"P={s['precision']:.3f} R={s['recall']:.3f} F1={s['f1']:.3f} "
                  f"(tp={s['tp']} fp={s['fp']} fn={s['fn']})")
        print(f"   latency ms: {res['latency_ms']}")
    if args.json:
        Path(args.json).write_text(json.dumps(result, indent=2, ensure_ascii=False))
        print(f"written: {args.json}")


if __name__ == "__main__":
    main()
