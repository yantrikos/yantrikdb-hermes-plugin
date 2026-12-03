# Language packs: modular multilingual fact extraction

The cheap extraction tier used to be English-only. This module makes it a
**table of languages** instead of a rule set: a slot vocabulary that is the same
everywhere, and one file per language that says how that language expresses it.

```
yantrikdb/extraction/
  model.py     FactCandidate — slot, value, polarity, modality, tense, language,
               char span, verbatim sentence, confidence
  split.py     sentence splitter (per-language abbreviations, decimal guard)
  langid.py    per-sentence language identification (script + function words)
  routing.py   which pack(s) run on a sentence, mixed-language included
  negation.py  NegEx-style cue + clause scope: polarity, modality, correction
  pipeline.py  text → candidates; pure, no I/O, no client
  claims.py    candidate → engine claim dict (attach_claims)
  packs/       base.py protocol, en.py, de.py, fr.py (partial), generic.py
  registry.py  register(pack) — the extension point
```

## The contract a pack fulfils

A pack supplies **vocabulary only**:

* `patterns` — `SlotPattern(name, slot, relation, regex, template,
  negated_template, value_kind, value_stoplist)`;
* cue tuples — `negation_cues`, `uncertainty_cues`, `reported_cues`,
  `correction_cues`, `past_cues`, `future_cues`, `clause_breaks`;
* `stopwords` for language identification, `subjects` for the canonical noun.

It supplies **no** pipeline logic. Candidate assembly, span arithmetic, polarity
scoping and rendering are language-independent, and a new
language must not require touching them.

Adding a language:

```python
# yantrikdb/extraction/packs/xx.py
XX = LanguagePack(iso="xx", name="…", coverage="partial", stopwords=frozenset({…}),
                  patterns=compile_patterns({…}), negation_cues=(…))
# yantrikdb/extraction/registry.py
register(XX)
```

## Slots

`preference`, `identity.name`, `location.residence`, `location.origin`,
`work.employer`, `work.role`, `attribute.<name>`, `reference.url`,
`reference.email`.

Slots are the language-independent identity of a fact: a German and an English
sentence that assert the same thing produce the same slot and the same value
when the value is a proper name or a number. Translated common nouns are **not**
unified (`Munich` ≠ `München`) — that needs a gazetteer or an embedding, and is
explicitly out of scope.

## Polarity, modality, tense, correction

Scoped **per hit**, not per sentence, because one sentence can carry two
assessments: *"ich wohne nicht in Berlin, sondern in Potsdam"*.

* **Negation** — cue words from the pack, scope = the clause (punctuation plus
  the pack's clause-break words). A negated hit is written as a negative fact
  (`polarity=-1`), or dropped when the pack has no negative template: inventing
  a phrasing is how a fact acquires a meaning it never had.
* **Correction** — "nein", "eigentlich", "actually", "en fait" is a *revision
  marker*, not a negation. It is scanned over the sentence prefix (it usually
  sits before a comma), removed from the negation scope, and sets
  `correction=True`, so a caller that does keep a revision policy can act on it.
* **Modality** — uncertain / reported / hypothetical. The default write policy
  is `asserted` only: a guess is not stored as a fact, and the discard is
  counted (`discarded|modality-uncertain`).
* **Tense** — coarse present/past/future from cue words. No date arithmetic.

## What this is not: no second memory

**Duplicate detection was removed from this PR.** A review of the diff found
three defects that are properties of the idea, not of the implementation:

* a session is not an event — without a stable event id, "seen in this session"
  cannot distinguish a replay from a genuine second assertion;
* a fact key without namespace and subject merges different users;
* a cache that cannot be scoped cannot be made correct by patching its callers.

The extractor stays a **pure function**: text in, candidates out, no state. What
happens with a candidate is the caller's decision, and durable identity belongs
to the engine's claims, `correct`/`supersedes` and conflict machinery.
`claims.py` is the prepared bridge: it maps a candidate onto `attach_claims`'
vocabulary and fails loudly when the object is not verbatim in the memory text.
The evidence-contract work (event identity, namespace-scoped fact identity,
claims as the carrier) is tracked separately.

## Configuration

| Key | Default | Meaning |
|---|---|---|
| `extraction_pipeline` | `legacy` | **opt-in**: `packs` enables this module |
| `extraction_languages` | `auto` | per-sentence identification, or `de,en` to force |
| `extraction_write_modality` | `asserted` | only stated-as-true facts are written |

The pipeline is **opt-in** until its contracts are measured on unseen blinded
holdouts. Duplicate detection is **not part of this module** (see below). The default
install behaves exactly as before; the legacy module is untouched.

## Measurements

Dataset: `benchmarks/extraction/dataset.jsonl` (114 sentences, annotated),
`benchmarks/extraction/dataset-holdout.jsonl` (60 sentences, written by a
**separate agent** that was not allowed to read this implementation).

Run:

```bash
python benchmarks/extraction/build_dataset.py > benchmarks/extraction/dataset.jsonl
python benchmarks/extraction/run.py --pipeline all --json out.json
python benchmarks/extraction/run.py --dataset benchmarks/extraction/dataset-holdout.jsonl --pipeline all
```

### Development set (used while building — an upper bound, not a claim)

| Arm | P | R | de F1 | en F1 | p50 |
|---|---|---|---|---|---|
| legacy `extractor.py` | 0.619 | 0.191 | 0.000 | 0.524 | 0.006 ms |
| `Huy3ko/vela` @ `yantrik-extractor-de` | 0.867 | 0.382 | 0.409 | 0.571 | 0.013 ms (init 13.0 ms) |
| this module | 1.000 | 1.000 | 1.000 | 1.000 | 0.152 ms |

### Held-out set (independent author, first untuned run)

All three arms, strict scoring (normalised equality; no substring matching):

| Arm | P | R | de F1 | en F1 | mixed F1 | fr F1 |
|---|---|---|---|---|---|---|
| plugin `extractor.py` (legacy) | 0.750 | 0.167 | 0.250 | 0.400 | 0.000 | 0.000 |
| `yantrik-extractor-de` | 1.000 | 0.278 | 0.600 | 0.444 | 0.000 | 0.000 |
| **this module** | **0.905** | **0.528** | 0.727 | 0.609 | 0.400 | 0.857 (n=6) |

A relaxed number is computed next to the strict one and is *never* the reported
figure: containment is allowed only for `location.*` and `work.employer`, and
only when the extra tokens are a known administrative or legal suffix.

### Blinded holdout v2 (independent author, disjoint from v1, first untuned run)

60 sentences with modality / correction / tense / speaker annotated:

| Arm | P | R | de F1 | en F1 | mix F1 |
|---|---|---|---|---|---|
| plugin `extractor.py` (legacy) | 1.000 | 0.171 | 0.222 | 0.400 | 0.333 |
| `yantrik-extractor-de` | 1.000 | 0.146 | 0.316 | 0.316 | 0.000 |
| this module | **0.688** | **0.268** | 0.455 | 0.364 | 0.500 |

This is the number that matters, and it is worse than v1. Diagnosis (aggregate
only, no tuning on this set):

* **all five false positives fall on positive cases** — the extractor found
  something for those sentences but not the annotated fact. Zero false positives
  on the 24 negatives: the guards hold.
* recall loss concentrates in **prepositional value boundaries**:
  `work.employer` 8 misses, `location.residence` 5, `location.origin` 5,
  `identity.name` 3. Unseen phrasings ("I'm based in", "ich bin tätig bei")
  do not match the anchored verb forms; the slot vocabulary is not the problem.

Conclusion: opt-in is the right default, and the next work is boundary recall,
validated on a *third* unseen set — not on this one.

### Dimension accuracy (dev set, only where annotated)

| Dimension | n | accuracy |
|---|---|---|
| modality (uncertain vs reported) | 4 | 0.75 |
| correction flag | 1 | 1.00 |
| tense | 0 | not annotated |
| speaker attribution | 0 | not annotated |

The two unannotated dimensions are the reason the next holdout is being written
with them in the schema: a number nobody measured is not a number.

**The gap is the finding.** Precision fell from 1.000 to 0.905 and recall from
1.000 to 0.528 between the development set and the first holdout, and further to
0.688 / 0.268 on the second: the packs recognise the shapes they were written
on and miss sentences phrased differently. That is what a development set hides,
and it is the reason this PR is a draft. Both holdouts are **frozen**.

## Review rounds and corrections (2026-11-30)

**Round 1** removed duplicate detection from this PR entirely. The gate had to
invent event identity, namespace scoping and confirmation provenance locally and
got them wrong; it now lives in #130, and the extractor is a pure function.

**Round 2** (independent review against a hash-manifested snapshot) found six
things, several of them mine:

| Finding | Correction |
|---|---|
| stale references to a `dedup.py` that no longer exists, in four files and three doc sections | removed |
| **the tier table reported a 10-sentence subset under a "same holdout" heading**, so the packs looked better (P 0.750 vs 0.688) and legacy worse (R 0.000 vs 0.171) than on the full set | table split into subset and full-60 columns, labelled |
| the LLM arm had no artifact — `NotImplementedError` in the code, numbers only in prose | real batched runner (`--llm`), raw output and scoring committed under `results/`; the earlier "1.000/1.000" is corrected to **0.909** recall |
| the lexical threshold was hardcoded and undocumented, and the docstring said "last preposition" while the code used the first | docstring fixed; threshold parameterised and swept, sweep committed |
| `claims.to_claim` checked the value against the *canonical* text — a tautology, since the text is rendered from the value | now validates the object against `source_text` at the recorded span; two constructed false-passes became regression tests |
| a missing or misspelled `extraction_pipeline` value fell back to **packs** | falls back to `legacy`; unknown values never enable the unproven path |

Development-set numbers in this document were also stale (they predate strict
scoring); they are now taken from `results/`/the run JSONs, not from memory.

## Known limits

* **French is partial and not advertised.** `supported_languages()` returns
  `["de", "en"]`; `registry.experimental()` lists `fr`. It passed a 15-sentence
  probe by its author and 3 of 4 expected French facts in the independent
  holdout — not enough to call it supported. It stays in-tree as the extension
  example until a native speaker reviews it.
* **Ellipsis is not handled** ("…, sondern in Potsdam" — no verb, no match).
* **Third person is not extracted** ("er wohnt in Berlin"), by design: the
  extractor records facts about the user, not about everyone mentioned.
* **No date arithmetic**; temporal markers are recorded, not interpreted.
* **Sentence splitting is rule-based**, not a trained segmenter. `wtpsplit`/SaT
  or `pysbd` are better on hard text and cost a model or a large rule base; the
  pack API accepts a different splitter.
* **Language identification is a function-word vote**, not a classifier. It
  routes; it does not claim to identify.

## Prior art

Duckling's *dimension × locale* split (Meta) and spaCy's one-tokenizer-per-
language model are the design references; NegEx for negation scoping; SemDeDup
for the principle that an embedding threshold is dataset-specific and must be
measured, not guessed. None is a dependency: the cheap tier stays stdlib-only.
