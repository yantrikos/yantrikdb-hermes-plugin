"""French pack — deliberately **partial**, and the proof that one file is enough.

This pack exists to keep the architecture honest: it was written as a separate
module, registered with one line, and never touched the pipeline, the negation
logic, the dedup policy or the provider. If adding a language required editing
those, this pack would not exist in this shape.

Caveats, stated because a partial pack must not pretend to be complete:

* negation is discontinuous in French ("ne … pas"); the pipeline scans the
  clause, so the post-verbal particle is seen, but "ne" alone is ambiguous;
* accented place names and elision ("j'habite à …") are handled for the listed
  shapes only;
* there is no French benchmark arm beyond the pack's own unit tests — the
  measured returns in the PR are German and English.
"""
from __future__ import annotations

from .base import LanguagePack, compile_patterns
from ..model import (
    SLOT_EMPLOYER,
    SLOT_NAME,
    SLOT_ORIGIN,
    SLOT_PREFERENCE,
    SLOT_RESIDENCE,
)

_PLACE = r"[A-ZÀ-Ý][\wÀ-ÿ'’\-]+(?:\s+[A-ZÀ-Ý][\wÀ-ÿ'’\-]+){0,3}"

_PATTERNS = compile_patterns(
    {
        "name": "preference",
        "slot": SLOT_PREFERENCE,
        "relation": "prefers",
        "regex": r"\bje\s+préfère\s+(?P<value>[^.!?\n,;]{2,80}?)(?:\s+(?:à|plutôt\s+que)\s+[^.!?\n,;]{2,80})?[.!?\n,;]",
        "template": "{subject} préfère {value}",
        "negated_template": "{subject} ne préfère pas {value}",
        "domain": "preference",
    },
    {
        "name": "name",
        "slot": SLOT_NAME,
        "relation": "named",
        "regex": r"\b(?:je\s+m'appelle|mon\s+nom\s+est)\s+(?P<value>[A-ZÀ-Ý][\wÀ-ÿ'’\-]{1,30}(?:\s+[A-ZÀ-Ý][\wÀ-ÿ'’\-]{1,30})?)",
        "template": "{subject} s'appelle {value}",
        "domain": "people",
    },
    {
        "name": "residence",
        "slot": SLOT_RESIDENCE,
        "relation": "lives_in",
        "regex": rf"\b(?:j'habite|je\s+n'habite\s+pas|je\s+vis)\s+(?:à|au|aux|en)\s+(?P<value>{_PLACE})",
        "template": "{subject} habite à {value}",
        "negated_template": "{subject} n'habite pas à {value}",
        "domain": "people",
        "value_kind": "place",
    },
    {
        "name": "origin",
        "slot": SLOT_ORIGIN,
        "relation": "is_from",
        "regex": rf"\bje\s+viens\s+de\s+(?P<value>{_PLACE})",
        "template": "{subject} vient de {value}",
        "negated_template": "{subject} ne vient pas de {value}",
        "domain": "people",
        "value_kind": "place",
    },
    {
        "name": "employer",
        "slot": SLOT_EMPLOYER,
        "relation": "works_at",
        "regex": r"\bje\s+travaille\s+(?:chez|pour)\s+(?P<value>[^.!?\n,;]{2,60}?)(?=\s+(?:comme|en|à|et|mais)\b|[.!?\n,;]|$)",
        "template": "{subject} travaille chez {value}",
        "negated_template": "{subject} ne travaille pas chez {value}",
        "domain": "work",
        "value_kind": "organisation",
    },
)

FR = LanguagePack(
    iso="fr",
    name="Français (partial)",
    coverage="partial",
    subjects={"user": "L'utilisateur", "agent": "L'agent"},
    stopwords=frozenset({
        "je", "tu", "il", "elle", "on", "nous", "vous", "ils", "elles", "ne",
        "pas", "et", "ou", "mais", "le", "la", "les", "un", "une", "des", "du",
        "de", "est", "sont", "était", "ai", "as", "a", "avons", "avez", "ont",
        "mon", "ma", "mes", "ton", "ta", "tes", "avec", "pour", "sur", "dans",
        "à", "au", "aux", "en", "que", "qui", "quoi", "comme", "plus", "moins",
        "très", "bien", "oui", "non", "merci", "si", "alors",
    }),
    patterns=_PATTERNS,
    negation_cues=("ne", "pas", "jamais", "aucun", "aucune", "nullement", "plus"),
    uncertainty_cues=("peut-être", "probablement", "sans doute", "je pense",
                      "je crois", "il se peut", "possiblement"),
    reported_cues=("paraît-il", "selon", "il paraît", "on dit", "soi-disant"),
    correction_cues=("non", "en fait", "plutôt", "correction", "je voulais dire"),
    past_cues=("avant", "auparavant", "étais", "habitais", "travaillais", "hier"),
    future_cues=("dès", "à partir", "bientôt", "prochain", "prochaine", "irai"),
    clause_breaks=("mais", "cependant", "pourtant", "toutefois"),
)
