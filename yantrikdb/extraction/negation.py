"""Negation, modality, tense and correction — scoped per clause.

This is NegEx's idea (a cue plus a scope, not a sentiment model) with the scope
made language-neutral: a pack supplies cue words, the pipeline decides the scope
by punctuation and the pack's clause-break words ("aber", "but", "mais").

Three rules that matter more than the cue lists:

* **A correction marker is not a negation.** "Nein, ich wohne in Berlin" asserts
  a new value; treating "nein" as a negation cue would store the opposite of what
  was said. Correction cues are consumed first and removed from the scanned text.
* **A negated hit without a negative rendering is dropped, not reworded.** If a
  pack cannot say "user does not live in X" in its own language, the candidate is
  discarded — inventing a phrasing is how a fact acquires a meaning it never had.
* **Reported beats uncertain.** "Angeblich wohnt er in Berlin" is a report, not a
  guess; the modality with the stronger provenance claim wins.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from .model import (
    MODALITY_ASSERTED,
    MODALITY_HYPOTHETICAL,
    MODALITY_REPORTED,
    MODALITY_UNCERTAIN,
    POLARITY_NEGATIVE,
    POLARITY_POSITIVE,
    TENSE_FUTURE,
    TENSE_PAST,
    TENSE_PRESENT,
)
from .packs.base import LanguagePack

_PUNCT_BREAK = re.compile(r"[.!?;:,]")


@dataclass(frozen=True)
class Assessment:
    polarity: int = POLARITY_POSITIVE
    modality: str = MODALITY_ASSERTED
    tense: str = TENSE_PRESENT
    correction: bool = False


def _cue_re(cue: str) -> re.Pattern[str]:
    # Word-ish boundaries that also work for "z.B."-style cues and apostrophes.
    return re.compile(rf"(?<![\w]){re.escape(cue)}(?![\w])", re.IGNORECASE)


def _clause_bounds(sentence: str, position: int, pack: LanguagePack) -> tuple[int, int]:
    start = 0
    for m in _PUNCT_BREAK.finditer(sentence, 0, position):
        start = m.end()
    for br in pack.clause_breaks:
        for m in re.finditer(rf"(?<![\w]){re.escape(br)}(?![\w])", sentence[start:position], re.IGNORECASE):
            start += m.end()
    return start, min(len(sentence), position + 40)


def _strip(text: str, cues: tuple[str, ...]) -> tuple[str, bool]:
    """Remove cue occurrences; report whether at least one was present."""
    hit = False
    for cue in cues:
        rx = _cue_re(cue)
        if rx.search(text):
            hit = True
            text = rx.sub(" ", text)
    return text, hit


def assess(sentence: str, value_span: tuple[int, int], pack: LanguagePack) -> Assessment:
    start, end = _clause_bounds(sentence, value_span[0], pack)
    scope = sentence[start:end]

    # Correction markers precede the clause they correct ("Nein, ich wohne in
    # Potsdam") and are often separated by a comma — so they are scanned over the
    # sentence prefix, not over the clause. Anything else would miss the very
    # case the marker exists for.
    _, correction = _strip(sentence[: value_span[1]], pack.correction_cues)
    scope, _ = _strip(scope, pack.correction_cues)
    # Reported and uncertain cues overlap ("soll" vs "sollte"); strip in the
    # order of strength so a stronger cue cannot be eaten by a weaker one.
    scope, reported = _strip(scope, pack.reported_cues)
    scope, uncertain = _strip(scope, pack.uncertainty_cues)
    _, negated = _strip(scope, pack.negation_cues)

    modality = MODALITY_ASSERTED
    if reported:
        modality = MODALITY_REPORTED
    elif uncertain:
        modality = MODALITY_UNCERTAIN

    tense = TENSE_PRESENT
    full, past = _strip(sentence, pack.past_cues)
    _, future = _strip(full, pack.future_cues)
    if past and not future:
        tense = TENSE_PAST
    elif future and not past:
        tense = TENSE_FUTURE

    return Assessment(
        polarity=POLARITY_NEGATIVE if negated else POLARITY_POSITIVE,
        modality=modality,
        tense=tense,
        correction=correction,
    )


__all__ = ["Assessment", "assess", "MODALITY_UNCERTAIN", "MODALITY_HYPOTHETICAL"]
