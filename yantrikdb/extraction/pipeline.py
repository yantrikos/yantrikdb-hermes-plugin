"""The cheap-tier pipeline: turn text into candidates, language-agnostically.

Order of operations, and why:

1. **Split into sentences** — negation scope, language choice and rendering are
   all sentence-local. A turn is not a sentence, and a German sentence inside an
   English turn is not English.
2. **Identify the language per sentence** — the whole point of the pack split.
3. **Run the winning pack** plus the language-independent patterns (URL, e-mail).
4. **Assess** polarity / modality / tense / correction per *hit*, not per
   sentence: "ich wohne nicht in Berlin, sondern in Potsdam" carries two
   different assessments inside one sentence.
5. **Render** the canonical statement in the source language, keep the verbatim
   sentence, and drop what cannot be rendered truthfully (a negated hit without
   a negative template).

The function is pure: no I/O, no client, no configuration. Callers decide what to
do with the candidates.

One deliberate exception to "in the source language": URL and e-mail candidates
use a language-neutral shell ("{subject} referenced URL …"). The value is
verbatim, the source sentence keeps its language, and the shell carries no claim
beyond "this reference occurred".
"""
from __future__ import annotations

from . import registry
from .routing import select as select_packs
from .model import FactCandidate, POLARITY_NEGATIVE, SlotMatch
from .negation import assess
from .packs.base import LanguagePack
from .split import split_sentences


def _select_packs(sentence: str, forced: tuple[str, ...] | None) -> list[LanguagePack]:
    """Every pack with enough evidence runs; a single-winner vote misroutes
    mixed sentences and an undecided sentence would run no pack at all."""
    return select_packs(sentence, forced)


def _render(match: SlotMatch, *, subject: str, pack: LanguagePack, negated: bool) -> str | None:
    template = match.negated_template if negated else match.template
    if not template:
        return None
    noun = pack.subjects.get(subject, subject)
    try:
        return template.format(subject=noun, value=match.value, **match.extra).strip()
    except (KeyError, IndexError):
        return None


def extract(
    text: str,
    *,
    speaker: str = "user",
    languages: str | tuple[str, ...] | None = None,
    confidence: float = 0.4,
) -> list[FactCandidate]:
    """Extract fact candidates from ``text``.

    ``languages`` — ``None``/``"auto"`` for per-sentence identification, or an
    explicit ISO list to force routing (useful for a known user profile).
    """
    if not text or not isinstance(text, str):
        return []
    forced: tuple[str, ...] | None = None
    if isinstance(languages, str):
        cleaned = [p.strip().lower() for p in languages.split(",") if p.strip()]
        if cleaned and cleaned != ["auto"]:
            forced = tuple(cleaned)
    elif languages:
        forced = tuple(languages)

    subject = "agent" if speaker == "assistant" else "user"
    generic = registry.generic()
    candidates: list[FactCandidate] = []
    seen: set[tuple[str, str, int]] = set()

    for sentence, offset in split_sentences(text):
        packs = _select_packs(sentence, forced)
        cue_pack = packs[0] if packs else generic
        tagged: list[tuple[SlotMatch, LanguagePack, bool]] = []
        for pack in packs:
            tagged.extend((m, pack, False) for m in pack.matches(sentence))
        tagged.extend((m, generic, True) for m in generic.matches(sentence))

        for match, pack, is_generic in tagged:
            assessment = assess(sentence, match.span, cue_pack if is_generic else pack)
            negated = assessment.polarity == POLARITY_NEGATIVE
            if negated and not match.negated_template:
                continue
            rendered = _render(match, subject=subject, pack=pack, negated=negated)
            if not rendered:
                continue
            key = (match.slot, match.value.casefold(), assessment.polarity)
            if key in seen:
                continue
            seen.add(key)
            candidates.append(FactCandidate(
                text=rendered,
                slot=match.slot,
                relation=match.relation,
                value=match.value,
                subject=subject,
                polarity=assessment.polarity,
                modality=assessment.modality,
                tense=assessment.tense,
                language=pack.iso,
                pattern=match.pattern,
                # Relative to ``source_text`` (the sentence), so the claim guard
                # can re-read the exact characters. The turn-level offset is
                # kept separately.
                span=match.span,
                source_text=sentence,
                domain=match.domain,
                confidence=confidence,
                correction=assessment.correction,
                metadata={"value_kind": match.value_kind, "text_offset": offset},
            ))
    return candidates
