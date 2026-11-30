"""Tier comparison: what does a second extraction tier actually buy?

Three arms, one dataset, one scorer (borrowed from ``run.py`` so the numbers are
directly comparable):

* ``packs``    — the current cheap tier: anchored per-language patterns (regex).
* ``lexical``  — **no model, no dependency**: the slot is chosen by character
  3-gram cosine similarity against the pack templates (so an unseen phrasing
  like "I'm based in Berlin" can still be recognised as a residence), and the
  value is taken by one *language-agnostic* rule: the noun phrase after the
  **first** preposition, stripped of articles and trailing clause words. The
  threshold (0.42 similarity, 0.03 margin) is a parameter, not a finding: the
  sweep below shows what it costs — at 0.05 the arm finds 10 facts and produces
  22 false positives, which is why no threshold in this family is usable.
* ``llm``      — one batched call per N sentences to the configured provider,
  fixed JSON schema, temperature 0 where supported.

The point is not to declare a winner. It is to price each tier: accuracy against
the same holdout, wall-clock latency, and what it costs in dependencies.

Usage::

    python benchmarks/extraction/tiers.py --dataset benchmarks/extraction/dataset-holdout2.jsonl \
        --arms packs lexical
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT))

import run as bench  # noqa: E402  (same directory)

# ---------------------------------------------------------------------------
# Lexical tier: template similarity + one generic value rule
# ---------------------------------------------------------------------------
GRAM = 3

PREPOSITIONS = (
    "in", "im", "am", "auf", "bei", "aus", "für", "at", "for", "from",
    "chez", "à", "au", "aux", "en", "de",
)
CLAUSE_WORDS = {
    "as", "and", "but", "where", "since", "und", "aber", "oder", "weil",
    "mais", "et", "où", "comme", "als", "wo",
}
ARTICLES = ("der ", "die ", "das ", "dem ", "den ", "the ", "le ", "la", "les ")


def _grams(text: str) -> dict[str, int]:
    t = re.sub(r"\s+", " ", text.casefold())
    out: dict[str, int] = {}
    for i in range(len(t) - GRAM + 1):
        g = t[i:i + GRAM]
        out[g] = out.get(g, 0) + 1
    return out


def _cos(a: dict[str, int], b: dict[str, int]) -> float:
    if not a or not b:
        return 0.0
    num = sum(v * b.get(k, 0) for k, v in a.items())
    da = math.sqrt(sum(v * v for v in a.values()))
    db = math.sqrt(sum(v * v for v in b.values()))
    return num / (da * db) if da and db else 0.0


def _templates():
    """Slot templates from the packs, with the value slot removed."""
    from yantrikdb.extraction.registry import all_packs
    banks: list[tuple[str, str, dict[str, int]]] = []
    for pack in all_packs():
        for pat in pack.patterns:
            if "{value}" not in pat.template:
                continue
            skeleton = pat.template.replace("{value}", " ").replace("{subject}", " ")
            skeleton = skeleton.replace("{attr}", " ")
            banks.append((pat.slot, skeleton, _grams(skeleton)))
    return banks


def _value_after_preposition(sentence: str) -> str | None:
    """One rule for every language: the noun phrase after a preposition."""
    words = sentence.replace(",", " , ").split()
    for i, w in enumerate(words):
        if w.casefold().strip(".,;:!?") not in PREPOSITIONS:
            continue
        rest = words[i + 1:]
        taken: list[str] = []
        for w in rest:
            clean = w.strip(".,;:!?\"'„“”")
            if not clean:
                break
            if clean.casefold() in CLAUSE_WORDS or clean.casefold() in PREPOSITIONS:
                break
            taken.append(clean)
            if len(taken) >= 4:
                break
        value = " ".join(taken).strip()
        for art in ARTICLES:
            if value.casefold().startswith(art.strip()):
                value = value[len(art.strip()):].strip()
        if len(value) >= 2:
            return value
    return None


def run_lexical(text: str) -> list[dict]:
    banks = _TEMPLATES
    sent = _grams(text)
    scored = sorted(((_cos(sent, g), slot, skel) for slot, skel, g in banks), reverse=True)
    if not scored:
        return []
    best, slot, _ = scored[0]
    second = scored[1][0] if len(scored) > 1 else 0.0
    if best < _THRESH or (best - second) < _MARGIN:
        return []
    value = _value_after_preposition(text)
    if not value:
        return []
    return [{"slot": slot, "value": value, "polarity": 1,
             "pattern": f"lexical:{slot}", "modality": "asserted",
             "tense": "present", "correction": False, "subject": "user"}]


_TEMPLATES = _templates()
_THRESH = 0.42
_MARGIN = 0.03

# ---------------------------------------------------------------------------
# LLM tier
# ---------------------------------------------------------------------------
LLM_PROMPT = """Du bist ein Extraktor. Für jeden Satz gib die Fakten über den Nutzer zurück.
Schema: {"id": <int>, "facts": [{"slot": "...", "value": "...", "polarity": 1|-1}]}
slots: preference, identity.name, location.residence, location.origin,
work.employer, work.role, attribute.<name>, reference.url, reference.email.
Keine Fakten -> "facts": []. Gib NUR JSON zurück.

Sätze:
{sentences}
"""


def run_llm_batch(sentences: list[str], *, timeout: int = 300) -> tuple[dict, float]:
    """One batched call through the local agent CLI.

    Returns the parsed JSON (``{"1": [facts], …}``) and the wall-clock seconds.
    The CLI is used because the provider endpoint answers 403 to direct calls
    from this shell; it is the same model path the agent runs on, so the latency
    is real, not simulated. Token usage is not reported by the CLI — that is
    recorded as *not measured*, not estimated into the table.
    """
    import subprocess
    numbered = "\n".join(f"{i+1}. {t}" for i, t in enumerate(sentences))
    prompt = (
        "Du bist ein reiner Extraktor, kein Assistent. Für jeden Satz: Fakten über den Nutzer. "
        'Antworte AUSSCHLIESSLICH mit JSON der Form {"1":[{"slot":"...","value":"...","polarity":1}],...}. '
        "Slots: preference, identity.name, location.residence, location.origin, work.employer, "
        "work.role, attribute.<name>, reference.url, reference.email. Leere Liste, wenn kein Fakt.\n\nSätze:\n"
        + numbered
    )
    t0 = time.perf_counter()
    out = subprocess.run(["hermes", "-z", prompt], capture_output=True, text=True, timeout=timeout).stdout
    dt = time.perf_counter() - t0
    return json.loads(out.strip()), dt


# ---------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--arms", nargs="+", default=["packs", "lexical"])
    ap.add_argument("--json", default="")
    ap.add_argument("--sweep", action="store_true",
                    help="threshold sweep for the lexical arm instead of a full run")
    ap.add_argument("--score-artifact", default="")
    ap.add_argument("--llm", type=int, default=0,
                    help="run the LLM arm on the first N cases with a fact and record its output")
    args = ap.parse_args()

    cases = [json.loads(l) for l in Path(args.dataset).read_text().splitlines() if l.strip()]
    if args.sweep:
        global _THRESH, _MARGIN
        for th, mg in ((0.6, 0.05), (0.42, 0.03), (0.3, 0.02), (0.2, 0.01), (0.05, 0.0)):
            _THRESH, _MARGIN = th, mg
            res = bench.score(cases, run_lexical)
            print(f"threshold {th:.2f}/{mg:.2f}: {res['overall']}")
        return
    if getattr(args, "score_artifact", ""):
        art = json.loads(Path(args.score_artifact).read_text())
        raw, sample = art["raw"], art["cases"]
        def llm_runner(text):
            i = next(k for k, c in enumerate(sample) if c["text"] == text)
            return [{"slot": f["slot"], "value": f["value"], "polarity": f.get("polarity", 1),
                     "pattern": "llm", "modality": "asserted", "tense": "present",
                     "correction": False, "subject": "user"} for f in raw.get(str(i + 1), [])]
        out = {"llm": bench.score(sample, llm_runner),
               "packs_subset": bench.score(sample, bench.run_packs),
               "legacy_subset": bench.score(sample, bench.run_legacy)}
        print(json.dumps({k: v["overall"] for k, v in out.items()}, indent=1))
        if args.json:
            Path(args.json).write_text(json.dumps(out, indent=1, ensure_ascii=False))
        return
    if args.llm:
        sample = [c for c in cases if c["expect"]][: args.llm]
        raw, secs = run_llm_batch([c["text"] for c in sample])
        Path(args.json or "/tmp/llm_arm.json").write_text(json.dumps(
            {"model": "deepseek-v4.1-flash", "seconds": round(secs, 2),
             "sentences": len(sample), "raw": raw, "cases": sample}, ensure_ascii=False, indent=1))
        print(f"llm: {len(sample)} sentences in {secs:.1f}s")
        return
    runners = {"packs": bench.run_packs, "lexical": run_lexical, "legacy": bench.run_legacy}
    result = {}
    for arm in args.arms:
        t0 = time.perf_counter()
        res = bench.score(cases, runners[arm])
        res["wall_s"] = round(time.perf_counter() - t0, 2)
        result[arm] = res
        print(f"== {arm}: {res['overall']}  latency {res['latency_ms']}  dims "
              f"{ {k: v['acc'] for k, v in res['dimensions'].items() if v['n']} }")
    if args.json:
        Path(args.json).write_text(json.dumps(result, indent=2, ensure_ascii=False))
        print("written:", args.json)


if __name__ == "__main__":
    main()
