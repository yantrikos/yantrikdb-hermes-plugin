"""The pack protocol: what a language contributes, and nothing else.

A pack owns **vocabulary**: which phrases assert which slot, and which words
mark a negation, a doubt, a report or a correction. It owns no pipeline logic —
candidate assembly and rendering are language-independent and live in
:mod:`yantrikdb.extraction.pipeline`. The extractor keeps no state and decides
nothing about storage: duplicate detection is a separate contract, not part of
these packs.

That split is the whole point of the module. Adding a language means adding one
file that returns :class:`SlotPattern` objects and a few cue tuples; it must not
require touching the pipeline or the provider.

Prior art this follows deliberately (see ``docs/extraction-language-packs.md``):
Duckling's *dimension × locale* split (a dimension exists once, locales fill it
in), and spaCy's one-tokenizer-per-language model. Neither is a dependency here:
the cheap tier stays regex + lexicons, no model, no download.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Pattern

from ..model import SlotMatch


@dataclass(frozen=True)
class SlotPattern:
    """One phrase shape in one language."""

    name: str
    slot: str
    relation: str
    regex: Pattern[str]
    template: str                 # "{subject} prefers {value}" — in this language
    negated_template: str | None = None   # None => a negated hit is dropped
    domain: str = "general"
    value_kind: str = "text"
    group: str = "value"
    confidence: float = 0.4
    value_stoplist: frozenset[str] = frozenset()

    def find(self, sentence: str, *, iso: str) -> list[SlotMatch]:
        out: list[SlotMatch] = []
        for m in self.regex.finditer(sentence):
            raw = m.groupdict().get(self.group)
            if raw is None:
                continue
            value = raw.strip().strip("\"'„“”").rstrip(".,;:!?")
            if self.value_kind in ("place", "organisation"):
                value = _strip_article(value)
            if not _plausible(value, self.value_stoplist):
                continue
            # The span must address exactly the cleaned value in the source
            # sentence: stripping punctuation or a leading article otherwise
            # leaves the span one or two characters wider than the value, and a
            # claim built from it would not be verifiable.
            raw_start = m.start(self.group)
            shift = raw.find(value) if value in raw else 0
            span = (raw_start + shift, raw_start + shift + len(value))
            out.append(SlotMatch(
                slot=self.slot,
                relation=self.relation,
                value=value,
                span=span,
                pattern=f"{iso}:{self.name}",
                domain=self.domain,
                value_kind=self.value_kind,
                extra={k: v for k, v in m.groupdict().items() if v and k != self.group},
                template=self.template,
                negated_template=self.negated_template,
            ))
        return out


_ARTICLES = ("der ", "die ", "das ", "dem ", "den ", "the ", "le ", "la ", "les ")


def _strip_article(value: str) -> str:
    low = value.casefold()
    for art in _ARTICLES:
        if low.startswith(art):
            return value[len(art):].strip()
    return value


def _plausible(value: str, stoplist: frozenset[str]) -> bool:
    if len(value) < 2 or len(value) > 120:
        return False
    if value.casefold() in stoplist:
        return False
    return any(ch.isalnum() for ch in value)


@dataclass(frozen=True)
class LanguagePack:
    """Everything a language contributes to the cheap tier."""

    iso: str                              # ISO 639-1
    name: str                             # human label, for docs and errors
    coverage: str                         # "full" | "partial" | "generic"
    stopwords: frozenset[str]             # language identification
    patterns: tuple[SlotPattern, ...]
    subjects: dict[str, str] = field(default_factory=dict)  # user/agent noun in this language
    negation_cues: tuple[str, ...] = ()
    uncertainty_cues: tuple[str, ...] = ()
    reported_cues: tuple[str, ...] = ()
    correction_cues: tuple[str, ...] = ()
    past_cues: tuple[str, ...] = ()
    future_cues: tuple[str, ...] = ()
    clause_breaks: tuple[str, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)

    def matches(self, sentence: str) -> list[SlotMatch]:
        out: list[SlotMatch] = []
        for pattern in self.patterns:
            out.extend(pattern.find(sentence, iso=self.iso))
        return out


def compile_patterns(*specs: dict[str, Any]) -> tuple[SlotPattern, ...]:
    """Small helper so a pack file reads as a table, not as constructor calls."""
    out = []
    for spec in specs:
        spec = dict(spec)
        spec["regex"] = re.compile(spec["regex"], re.IGNORECASE | re.UNICODE)
        if "value_stoplist" in spec:
            spec["value_stoplist"] = frozenset(spec["value_stoplist"])
        out.append(SlotPattern(**spec))
    return tuple(out)
