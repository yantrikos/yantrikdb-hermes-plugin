"""German pack — full coverage for the slots the cheap tier supports.

The shapes follow how people actually write in a chat, not how a grammar
describes them: verb-second order with the subject first ("ich wohne in …"), the
possessive form ("mein Laptop ist …"), and the separable-verb preference forms
("ich mag … lieber", "am liebsten …").

German specifics that are handled here and not in the pipeline:

* compound attributes — "Lieblingseditor", "Lieblingssprache" — are a single
  token, so the attribute lexicon matches the compound rather than the head;
* place names contain lowercase connectors ("Frankfurt am Main", "Bad
  Homburg"), which a capitalized-run rule would cut in half;
* the negation particle sits between the verb and the preposition ("ich wohne
  **nicht** in Berlin"), so the pack marks the clause break and the pipeline
  scans the clause, not a fixed token window.
"""
from __future__ import annotations

from .base import LanguagePack, compile_patterns
from ..model import (
    SlotMatch,
    SLOT_EMPLOYER,
    SLOT_NAME,
    SLOT_ORIGIN,
    SLOT_PREFERENCE,
    SLOT_RESIDENCE,
    SLOT_ROLE,
    attribute_slot,
)

# Upper-case first letter, compiled case-sensitively even though the pattern is
# matched with re.IGNORECASE — otherwise "Frankfurt am Main und mag" is a place.
_CAP = r"(?-i:[A-ZÄÖÜ])"
_PLACE = (
    rf"{_CAP}[\w.'’\-]+"
    rf"(?:\s+(?:am|an|der|im|ob|bei|zu|in)\s+{_CAP}[\w.'’\-]+"
    rf"|\s+{_CAP}[\w.'’\-]+){{0,3}}"
    rf"|\b(?:der|die|das|dem|den)\s+{_CAP}[\w.'’\-]+(?:\s+{_CAP}[\w.'’\-]+){{0,2}}"
)

_PATTERNS = compile_patterns(
    # -- preference -------------------------------------------------------
    {
        "name": "preference-verb",
        "slot": SLOT_PREFERENCE,
        "relation": "prefers",
        "regex": r"\bich\s+(?:bevorzuge|präferiere)\s+(?:nicht\s+)?(?P<value>[^.!?\n,;]{2,80}?)(?:\s+(?:gegenüber|statt)\s+[^.!?\n,;]{2,80})?[.!?\n,;]",
        "template": "{subject} bevorzugt {value}",
        "negated_template": "{subject} bevorzugt {value} nicht",
        "domain": "preference",
        "value_stoplist": ["es", "das", "dies", "jenes", "alles", "nichts"],
    },
    {
        "name": "preference-lieber",
        "slot": SLOT_PREFERENCE,
        "relation": "prefers",
        "regex": r"\bich\s+(?:mag|möchte|hätte|will|nutze|nehme)\s+(?P<value>[^.!?\n,;]{2,80}?)\s+(?:lieber|am\s+liebsten)\b",
        "template": "{subject} bevorzugt {value}",
        "negated_template": "{subject} bevorzugt {value} nicht",
        "domain": "preference",
    },
    {
        "name": "preference-lieber-verb",
        "slot": SLOT_PREFERENCE,
        "relation": "prefers",
        "regex": r"\bich\s+(?:nutze|nehme|mag|möchte|hätte)\s+lieber\s+(?P<value>[^.!?\n,;]{2,80})[.!?\n,;]",
        "template": "Der {subject} bevorzugt {value}",
        "negated_template": "Der {subject} bevorzugt {value} nicht",
        "domain": "preference",
    },
    {
        "name": "preference-lieber-front",
        "slot": SLOT_PREFERENCE,
        "relation": "prefers",
        "regex": r"\b(?:am\s+liebsten|lieber)\s+(?:nutze|nehme|mag|hätte)\s+ich\s+(?P<value>[^.!?\n,;]{2,80})[.!?\n,;]",
        "template": "{subject} bevorzugt {value}",
        "negated_template": "{subject} bevorzugt {value} nicht",
        "domain": "preference",
    },
    # -- identity ---------------------------------------------------------
    {
        "name": "name-heisse",
        "slot": SLOT_NAME,
        "relation": "named",
        "regex": rf"\bich\s+heiße\s+(?P<value>{_CAP}[\w'’\-]{{1,30}}(?:\s+{_CAP}[\w'’\-]{{1,30}})?)",
        "template": "Der {subject} heißt {value}",
        "domain": "people",
        "value_stoplist": ["müde", "satt", "fertig", "dabei", "sicher", "unsicher", "krank"],
    },
    {
        "name": "name-ist",
        "slot": SLOT_NAME,
        "relation": "named",
        "regex": rf"\b(?:mein\s+name\s+ist|(?:nenn(?:en\s+sie\s+mich|e\s+mich)|nenn\s+mich))(?:\s+(?:einfach|bitte|nur))?\s+(?P<value>{_CAP}[\w'’\-]{{1,30}}(?:\s+{_CAP}[\w'’\-]{{1,30}})?)",
        "template": "Der {subject} heißt {value}",
        "domain": "people",
    },
    # -- residence / origin ----------------------------------------------
    {
        "name": "residence",
        "slot": SLOT_RESIDENCE,
        "relation": "lives_in",
        "regex": rf"\bich\s+(?:wohne|lebe)\s+(?:nicht\s+)?(?:(?:seit(?:\s+[0-9][0-9][0-9][0-9])?|jetzt|nun|inzwischen|derzeit|aktuell|momentan)\s+)?(?:in|im|am|auf)\s+(?P<value>{_PLACE})",
        "template": "Der {subject} wohnt in {value}",
        "value_stoplist": ["angst","ruhe","frieden","zukunft","vergangenheit","gefahr","panik","not","eile","zeit","urlaub","keller","bett","kino","theater","restaurant","supermarkt","zug","bus","auto","haus","büro","arbeit"],
        "value_stoplist": ["angst","ruhe","frieden","zukunft","vergangenheit","gefahr","panik","not","eile","zeit","urlaub","keller","bett","kino","theater","restaurant","supermarkt","zug","bus","auto","haus","büro","arbeit"],
        "negated_template": "Der {subject} wohnt nicht in {value}",
        "domain": "people",
        "value_kind": "place",
    },
    {
        "name": "residence-inverted",
        "slot": SLOT_RESIDENCE,
        "relation": "lives_in",
        "regex": rf"\b(?:wohne|lebe)\s+ich\s+(?:nicht\s+)?(?:(?:seit(?:\s+[0-9][0-9][0-9][0-9])?|jetzt|nun|inzwischen|derzeit|aktuell|momentan)\s+)?(?:in|im|am|auf)\s+(?P<value>{_PLACE})",
        "template": "Der {subject} wohnt in {value}",
        "negated_template": "Der {subject} wohnt nicht in {value}",
        "domain": "people",
        "value_kind": "place",
    },
    {
        "name": "origin",
        "slot": SLOT_ORIGIN,
        "relation": "is_from",
        "regex": rf"\bich\s+(?:komme|bin)\s+(?:nicht\s+)?aus\s+(?P<value>{_PLACE})\b(?!\s+dem\s+Grund)",
        "template": "Der {subject} kommt aus {value}",
        "value_stoplist": ["angst","ruhe","frieden","zukunft","vergangenheit","gefahr","panik","not","eile","zeit","urlaub","keller","bett","kino","theater","restaurant","supermarkt","zug","bus","auto","haus","büro","arbeit"],
        "negated_template": "Der {subject} kommt nicht aus {value}",
        "domain": "people",
        "value_kind": "place",
    },
    # -- work -------------------------------------------------------------
    {
        "name": "employer",
        "slot": SLOT_EMPLOYER,
        "relation": "works_at",
        "regex": r"\bich\s+arbeite\s+(?:nicht\s+)?(?:bei|für)\s+(?P<value>[^.!?\n,;]{2,60}?)(?=\s+(?:als|im|in|am|und|aber|wo|seit)\b|[.!?\n,;]|$)",
        "template": "Der {subject} arbeitet bei {value}",
        "value_stoplist": ["nacht","tag","abend","morgen","zeit","arbeit","hause","home","urlaub","krankheit"],
        "negated_template": "Der {subject} arbeitet nicht bei {value}",
        "domain": "work",
        "value_kind": "organisation",
    },
    {
        "name": "employer-inverted",
        "slot": SLOT_EMPLOYER,
        "relation": "works_at",
        "regex": r"\barbeite\s+ich\s+(?:nicht\s+)?(?:bei|für)\s+(?P<value>[^.!?\n,;]{2,60}?)(?=\s+(?:als|im|in|am|und|aber|wo|seit)\b|[.!?\n,;]|$)",
        "template": "Der {subject} arbeitet bei {value}",
        "value_stoplist": ["nacht","tag","abend","morgen","zeit","arbeit","hause","home","urlaub","krankheit"],
        "negated_template": "Der {subject} arbeitet nicht bei {value}",
        "domain": "work",
        "value_kind": "organisation",
    },
    {
        "name": "employer-via-role",
        "slot": SLOT_EMPLOYER,
        "relation": "works_at",
        "regex": r"\bich\s+arbeite\s+als\s+[^.!?\n,;]{2,40}?\s+(?:bei|für)\s+(?P<value>[^.!?\n,;]{2,60}?)(?=\s+(?:als|im|in|am|und|aber|wo|seit)\b|[.!?\n,;]|$)",
        "template": "Der {subject} arbeitet bei {value}",
        "negated_template": "Der {subject} arbeitet nicht bei {value}",
        "domain": "work",
        "value_kind": "organisation",
        "value_stoplist": ["nacht","tag","abend","morgen","zeit","arbeit","hause","home","urlaub","krankheit"],
    },
    {
        "name": "employer-possessive",
        "slot": SLOT_EMPLOYER,
        "relation": "works_at",
        "regex": r"\bmein(?:e)?\s+(?:arbeitgeber|firma|arbeitgeberin)\s+ist\s+(?P<value>[^.!?\n,;]{2,60})[.!?\n,;]",
        "template": "Der {subject} arbeitet bei {value}",
        "value_stoplist": ["nacht","tag","abend","morgen","zeit","arbeit","hause","home","urlaub","krankheit"],
        "negated_template": "Der {subject} arbeitet nicht bei {value}",
        "domain": "work",
        "value_kind": "organisation",
    },
    {
        "name": "employer-short",
        "slot": SLOT_EMPLOYER,
        "relation": "works_at",
        "regex": r"\barbeite\s+(?:nicht\s+)?(?:bei|für)\s+(?P<value>[^.!?\n,;]{2,60}?)(?=\s+(?:als|im|in|am|und|aber|wo|seit)\b|[.!?\n,;]|$)",
        "template": "Der {subject} arbeitet bei {value}",
        "negated_template": "Der {subject} arbeitet nicht bei {value}",
        "domain": "work",
        "value_kind": "organisation",
        "value_stoplist": ["nacht","tag","abend","morgen","zeit","arbeit","hause","home","urlaub","krankheit"],
    },
    {
        "name": "role",
        "slot": SLOT_ROLE,
        "relation": "has_role",
        "regex": r"\bich\s+arbeite\s+als\s+(?P<value>[^.!?\n,;]{2,60}?)(?=\s+(?:bei|für|im|in|am|und|aber)\b|[.!?\n,;]|$)",
        "template": "Der {subject} arbeitet als {value}",
        "negated_template": "Der {subject} arbeitet nicht als {value}",
        "domain": "work",
        "value_kind": "role",
    },
    # -- attributes -------------------------------------------------------
    {
        "name": "attribute-possessive",
        "slot": "attribute",
        "relation": "has_attribute",
        "regex": r"\bmein(?:e)?\s+(?P<attr>lieblings[\wäöüß\-]+|betriebssystem|editor|shell|programmiersprache|sprache|framework|werkzeug|rechner|laptop|auto|wagen|adresse|wohnung|haustier|hund|katze|telefon|handy)\s+ist\s+(?P<value>[^.!?\n,;]{1,100}?)(?=\s+(?:und|aber|oder|weil|denn)\b|[.!?\n,;]|$)",
        "template": "Der {subject}: {attr} ist {value}",
        "value_stoplist": ["müde","satt","krank","gut","schlecht","alt","jung","groß","klein","kaputt","toll","super","langsam","schnell","neu","teuer","billig","schön","fertig","da"],
        "negated_template": "Der {subject}: {attr} ist nicht {value}",
        "domain": "preference",
        "group": "value",
    },
)


def _attribute_base(attr: str) -> str:
    base = attr.strip().lower()
    if base.startswith("lieblings") and len(base) > len("lieblings"):
        base = base[len("lieblings"):]
    return base


def _attribute_slot_from_attr(attr: str) -> str:
    return attribute_slot(_attribute_base(attr))


# The attribute pattern captures the attribute in a second group; the pipeline
# needs ``attribute.<attr>`` as the slot, so the pack rewrites the slot after
# matching instead of duplicating the regex per attribute.
class GermanPack(LanguagePack):
    def matches(self, sentence: str):  # type: ignore[override]
        out = []
        for match in super().matches(sentence):
            if match.slot == "attribute" and match.extra.get("attr"):
                match = SlotMatch(
                    slot=_attribute_slot_from_attr(match.extra["attr"]),
                    relation=match.relation,
                    value=match.value,
                    span=match.span,
                    pattern=match.pattern,
                    domain=match.domain,
                    value_kind=match.value_kind,
                    extra={**match.extra, "attr": _attribute_base(match.extra["attr"])},
                    template=match.template,
                    negated_template=match.negated_template,
                )
            out.append(match)
        return out


DE = GermanPack(
    iso="de",
    name="Deutsch",
    coverage="full",
    subjects={"user": "Nutzer", "agent": "Agent"},
    stopwords=frozenset({
        "ich", "du", "er", "sie", "es", "wir", "ihr", "nicht", "kein", "keine",
        "und", "oder", "aber", "der", "die", "das", "ein", "eine", "einen", "einem",
        "ist", "sind", "war", "waren", "bin", "bist", "habe", "hat", "haben",
        "mein", "meine", "dein", "deine", "mit", "für", "auf", "aus", "bei",
        "zu", "zum", "zur", "von", "vom", "im", "in", "am", "an", "dass", "wie",
        "auch", "noch", "schon", "nur", "mal", "doch", "ja", "nein", "bitte",
        "danke", "mir", "mich", "dir", "dich", "uns", "euch", "wenn", "dann",
    }),
    patterns=_PATTERNS,
    negation_cues=("nicht", "kein", "keine", "keinen", "keinem", "keiner",
                   "nie", "niemals", "nirgends", "keinesfalls", "überhaupt nicht"),
    uncertainty_cues=("vielleicht", "eventuell", "möglicherweise", "wohl",
                      "wahrscheinlich", "vermutlich", "ich glaube", "ich denke",
                      "ich meine", "könnte", "dürfte", "sollte"),
    reported_cues=("angeblich", "laut", "soll", "sollen", "hat gesagt",
                   "habe gehört", "hab gehört", "gerüchteweise", "nach angaben"),
    correction_cues=("nein", "doch", "eigentlich", "korrektur", "richtig ist",
                     "genauer", "vielmehr", "sorry", "entschuldigung"),
    past_cues=("früher", "damals", "bis", "war", "hatte", "ehemals", "zuvor",
               "vorher", "bis vor", "bis letztes"),
    future_cues=("ab", "seit", "werde", "werden", "künftig", "nächste", "nächstes",
                 "demnächst", "bald", "ab nächstem"),
    clause_breaks=("aber", "sondern", "jedoch", "allerdings", "obwohl"),
)
