"""Language-independent fact model for the cheap extraction tier.

The model separates three things that the single-regex extractor conflated:

* **what was said** — a slot (``preference``, ``work.employer`` …), a value, and
  the relation a claim would use;
* **how it was said** — polarity (asserted / negated), modality (asserted /
  hypothetical / reported / uncertain), tense, and whether the sentence marks a
  correction;
* **where it came from** — the verbatim sentence, the character span, and the
  language pack that recognised it.

A language pack only produces :class:`SlotMatch` values. Everything that has to
behave identically across languages (candidate assembly, negation scoping,
canonical text, dedup keys) lives here, outside the packs.

Nothing in this module imports a model or a network client: the cheap tier must
stay dependency-free and sub-millisecond.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

# ---------------------------------------------------------------------------
# Slots
# ---------------------------------------------------------------------------
# Slots are the language-independent identity of a fact. Two sentences in two
# languages that assert the same thing produce the same slot and (when the value
# is a proper name or a number) the same value — which is what makes the dedup
# key cross-lingual for names, and explicitly *not* cross-lingual for translated
# common nouns (documented limit: "Munich" vs "München" are two values until a
# gazetteer or an embedding decides otherwise).

SLOT_PREFERENCE = "preference"
SLOT_NAME = "identity.name"
SLOT_RESIDENCE = "location.residence"
SLOT_ORIGIN = "location.origin"
SLOT_EMPLOYER = "work.employer"
SLOT_ROLE = "work.role"
SLOT_URL = "reference.url"
SLOT_EMAIL = "reference.email"
SLOT_PHONE = "contact.phone"


def attribute_slot(attribute: str) -> str:
    """``editor`` -> ``attribute.editor`` (attribute names are pack-local)."""
    return f"attribute.{attribute.strip().lower()}"


# ---------------------------------------------------------------------------
# Polarity / modality vocabulary
# ---------------------------------------------------------------------------
POLARITY_POSITIVE = 1
POLARITY_NEGATIVE = -1

MODALITY_ASSERTED = "asserted"
MODALITY_UNCERTAIN = "uncertain"
MODALITY_HYPOTHETICAL = "hypothetical"
MODALITY_REPORTED = "reported"

TENSE_PRESENT = "present"
TENSE_PAST = "past"
TENSE_FUTURE = "future"


@dataclass(frozen=True)
class SlotMatch:
    """One pattern hit inside one sentence, in the pack's own vocabulary."""

    slot: str
    relation: str          # claim relation, e.g. "prefers", "lives_in"
    value: str
    span: tuple[int, int]  # char range in the *sentence*
    pattern: str           # "<iso>:<pattern name>", for per-pattern hit rates
    domain: str = "general"
    value_kind: str = "text"   # text | place | organisation | url | email | phone
    extra: dict[str, Any] = field(default_factory=dict)
    template: str = ""         # canonical rendering, in the pack's language
    negated_template: str | None = None   # None => a negated hit is dropped


@dataclass
class FactCandidate:
    """A candidate fact, ready for the caller to write or discard."""

    text: str                    # canonical statement, in the source language
    slot: str
    relation: str
    value: str
    subject: str                 # "user" | "agent" (canonical, third person)
    polarity: int = POLARITY_POSITIVE
    modality: str = MODALITY_ASSERTED
    tense: str = TENSE_PRESENT
    language: str = "und"
    pattern: str = ""
    span: tuple[int, int] = (0, 0)
    source_text: str = ""        # the sentence, verbatim — provenance
    domain: str = "general"
    confidence: float = 0.4
    correction: bool = False     # the sentence marks a revision ("nein, …")
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def negated(self) -> bool:
        return self.polarity < 0

    def as_metadata(self) -> dict[str, Any]:
        """Flat metadata for a ``remember()`` call.

        ``original`` keeps the verbatim sentence and ``language`` keeps the
        language — a downstream reader must never have to guess whether a
        canonical statement was translated.
        """
        meta: dict[str, Any] = {
            "original": self.source_text,
            "language": self.language,
            "slot": self.slot,
            "relation": self.relation,
            "value": self.value,
            "polarity": self.polarity,
            "modality": self.modality,
            "tense": self.tense,
            "extractor": self.pattern,
        }
        if self.correction:
            meta["correction"] = True
        meta.update(self.metadata)
        return meta
