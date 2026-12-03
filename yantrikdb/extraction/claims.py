"""Map a candidate onto the engine's claim vocabulary.

The engine already owns durable fact identity: ``attach_claims(rid, claims)``
stores ``subject / relation / object`` with polarity, modality, validity,
extractor and provenance, and ``get_claims(entity)`` reads it back. This module
exists so the extractor feeds that model instead of growing a second one — the
plugin-side ledger answers "did I write this a moment ago?", the engine answers
"is this fact in the store?".

Three rules that keep the boundary honest:

* the **object must appear verbatim in the original sentence, at the recorded
  span**. Checking the canonical text alone is a tautology — the canonical text
  is rendered *from* the value, so the check could never fail. What it has to
  catch is an object boundary that is wrong in the source: "Nutzer" is a
  substring of "Der Nutzer wohnt in Berlin", but it is not the residence;
* **polarity and modality travel with the claim** — a negated residence is a
  claim with ``polarity=-1``, not a missing claim;
* **no revision logic here**: a corrected value is a new claim plus the engine's
  ``correct``/``supersedes`` path, never a rewrite of the old one.
"""
from __future__ import annotations

from .model import FactCandidate


def to_claim(candidate: FactCandidate) -> dict:
    """Return the claim dict for ``attach_claims`` (engine schema subset).

    Raises when the value is not exactly the text at the recorded source span —
    that is the check an object boundary has to survive.
    """
    if not candidate.value:
        raise ValueError("claim without an object")
    start, end = candidate.span
    if start < 0 or end <= start or end > len(candidate.source_text):
        raise ValueError(
            f"claim span {candidate.span} does not address the source sentence "
            f"({len(candidate.source_text)} chars)"
        )
    at_span = candidate.source_text[start:end]
    if at_span != candidate.value:
        raise ValueError(
            f"claim object {candidate.value!r} is not the text at span "
            f"{candidate.span} ({at_span!r}) of {candidate.source_text!r}"
        )
    return {
        "subject": candidate.subject,
        "relation": candidate.relation,
        "object": candidate.value,
        "polarity": candidate.polarity,
        "modality": candidate.modality,
        "extractor": candidate.pattern,
        "source_text": candidate.source_text,
        "language": candidate.language,
    }


def claims_for(candidates: list[FactCandidate]) -> list[dict]:
    return [to_claim(c) for c in candidates]
