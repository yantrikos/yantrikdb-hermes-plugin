"""Map a candidate onto the engine's claim vocabulary.

The engine already owns durable fact identity: ``attach_claims(rid, claims)``
stores ``subject / relation / object`` with polarity, modality, validity,
extractor and provenance, and ``get_claims(entity)`` reads it back. This module
exists so the extractor feeds that model instead of growing a second one — the
plugin-side ledger answers "did I write this a moment ago?", the engine answers
"is this fact in the store?".

Three rules that keep the boundary honest:

* the **object must appear verbatim in the memory text**, because that is what
  the engine validates against; the canonical text is built from the same value,
  so this holds by construction, and a mismatch is a bug worth failing on;
* **polarity and modality travel with the claim** — a negated residence is a
  claim with ``polarity=-1``, not a missing claim;
* **no revision logic here**: a corrected value is a new claim plus the engine's
  ``correct``/``supersedes`` path, never a rewrite of the old one.
"""
from __future__ import annotations

from .model import FactCandidate


def to_claim(candidate: FactCandidate) -> dict:
    """Return the claim dict for ``attach_claims`` (engine schema subset)."""
    if candidate.value and candidate.value not in candidate.text:
        raise ValueError(
            f"claim object {candidate.value!r} is not verbatim in the memory text "
            f"{candidate.text!r} — the engine validates claims against the text"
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
