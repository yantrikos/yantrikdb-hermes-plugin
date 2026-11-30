"""Modular multilingual fact extraction for the cheap tier.

Public surface::

    from yantrikdb.extraction import extract, supported_languages
    for c in extract("Ich wohne in Frankfurt und nutze lieber Neovim."):
        print(c.language, c.slot, c.value, c.polarity, c.text)

Adding a language is one module in :mod:`yantrikdb.extraction.packs` plus one
``register()`` line in :mod:`yantrikdb.extraction.registry`. A third-party pack
may call ``register(MyPack(), replace=True)`` to override a shipped one.

Nothing here is imported by the provider unless extraction is enabled; the
package has no dependencies outside the standard library.
"""
from __future__ import annotations

from .claims import claims_for, to_claim
from .dedup import ConfirmationCache, Decision, FactKey, FactLedger, normalize_value
from .model import (
    FactCandidate,
    MODALITY_ASSERTED,
    MODALITY_HYPOTHETICAL,
    MODALITY_REPORTED,
    MODALITY_UNCERTAIN,
    POLARITY_NEGATIVE,
    POLARITY_POSITIVE,
    SlotMatch,
)
from .pipeline import extract
from .registry import all_packs, get as get_pack, register, supported

__all__ = [
    "ConfirmationCache",
    "Decision",
    "FactCandidate",
    "FactKey",
    "FactLedger",
    "SlotMatch",
    "MODALITY_ASSERTED",
    "MODALITY_HYPOTHETICAL",
    "MODALITY_REPORTED",
    "MODALITY_UNCERTAIN",
    "POLARITY_NEGATIVE",
    "POLARITY_POSITIVE",
    "all_packs",
    "claims_for",
    "to_claim",
    "extract",
    "get_pack",
    "normalize_value",
    "register",
    "supported",
]


def supported_languages() -> list[str]:
    """ISO codes of the packs that can identify text (excludes ``und``)."""
    return supported()
