"""Language-independent patterns: URLs, e-mail addresses, handles.

These are the same in every language, so they are not duplicated per pack. They
live in the ``generic`` pack, which is always active and owns no stopwords (it
must never win a language-identification vote).
"""
from __future__ import annotations

from .base import LanguagePack, compile_patterns
from ..model import SLOT_EMAIL, SLOT_URL

_PATTERNS = compile_patterns(
    {
        "name": "url",
        "slot": SLOT_URL,
        "relation": "references",
        "regex": r"\b(?P<value>https?://[^\s)>\]\"']+)",
        "template": "The {subject} referenced URL {value}",
        "domain": "reference",
        "value_kind": "url",
    },
    {
        "name": "email",
        "slot": SLOT_EMAIL,
        "relation": "references",
        "regex": r"\b(?P<value>[a-zA-Z0-9._%+\-]+@[a-zA-Z0-9.\-]+\.[a-zA-Z]{2,})\b",
        "template": "The {subject} referenced email {value}",
        "domain": "reference",
        "value_kind": "email",
    },
)

GENERIC = LanguagePack(
    iso="und",
    name="Language-independent",
    coverage="generic",
    stopwords=frozenset(),
    patterns=_PATTERNS,
    metadata={"note": "URLs and e-mail addresses; never votes in language identification"},
)
