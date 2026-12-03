"""Pack registry — the extension point a third party touches.

Adding a language is two lines here plus one pack module::

    from .packs.xx import XX
    register(XX)

Order matters only for ties in language identification; a pack never sees text
of another language unless it wins the vote.
"""
from __future__ import annotations

from .packs.base import LanguagePack
from .packs.de import DE
from .packs.en import EN
from .packs.fr import FR
from .packs.generic import GENERIC

_BY_ISO: dict[str, LanguagePack] = {}


def register(pack: LanguagePack, *, replace: bool = False) -> None:
    """Register a pack. Re-registering an existing ISO code needs ``replace``."""
    if pack.iso in _BY_ISO and not replace:
        raise ValueError(f"pack for {pack.iso!r} already registered")
    _BY_ISO[pack.iso] = pack


def get(iso: str) -> LanguagePack | None:
    return _BY_ISO.get((iso or "").lower())


def all_packs() -> tuple[LanguagePack, ...]:
    return tuple(_BY_ISO.values())


def language_packs() -> tuple[LanguagePack, ...]:
    """Packs that identify a language (the generic pack does not vote)."""
    return tuple(p for p in _BY_ISO.values() if p.stopwords)


def generic() -> LanguagePack:
    return GENERIC


def supported() -> list[str]:
    """Languages advertised as supported: full coverage only.

    A ``partial`` pack still runs (better than nothing for a user who writes in
    that language), but it is not "supported" until it is measured and reviewed.
    """
    return sorted(p.iso for p in _BY_ISO.values() if p.stopwords and p.coverage == "full")


def experimental() -> list[str]:
    return sorted(p.iso for p in _BY_ISO.values() if p.stopwords and p.coverage == "partial")


for _pack in (EN, DE, FR):
    register(_pack)
register(GENERIC)
