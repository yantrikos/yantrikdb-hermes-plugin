"""English pack — the shapes the legacy extractor shipped, on the new model.

Every pattern that existed in ``yantrikdb/extractor.py`` before the pack
architecture has an equivalent here, so the replacement is a parity change and
not a quiet reduction of what English users already got. The one shape that
changes is the old ``location`` rule: ``"I work at Example GmbH as an engineer"``
used to produce a *location* candidate with relation ``works at``. Here it is
``work.employer`` — the slot the sentence is actually about.

False-positive guards that the old rules lacked:

* ``I am <adjective>`` at sentence start is not a name (stoplist);
* an employer name stops before a lower-case clause word ("as", "in", "for"),
  so ``Example GmbH as an engineer`` does not become one long organisation.
"""
from __future__ import annotations

from .base import LanguagePack, compile_patterns
from ..model import (
    SlotMatch,
    SLOT_NAME,
    SLOT_EMPLOYER,
    SLOT_NAME,
    SLOT_ORIGIN,
    SLOT_PREFERENCE,
    SLOT_RESIDENCE,
    SLOT_ROLE,
    attribute_slot,
)

_CAP = r"(?-i:[A-Z])"
_PLACE = rf"{_CAP}[\w.'’\-]+(?:\s+{_CAP}[\w.'’\-]+){{0,3}}"
_NEG = r"(?:(?:do\s+not|don'?t)\s+)?"
_ORG_TAIL = r"[^.!?\n,;]{2,60}?(?=\s+(?:as|in|on|for|where|and|but|since)\b|[.!?\n,;]|$)"

_PATTERNS = compile_patterns(
    # -- preference -------------------------------------------------------
    {
        "name": "preference-prefer",
        "slot": SLOT_PREFERENCE,
        "relation": "prefers",
        "regex": r"\bI\s+(?:(?:do\s+not|don'?t)\s+)?(?:prefer|like)\s+(?:not\s+)?(?P<value>[^.!?\n,;]{2,80}?)(?:\s+(?:over|to)\s+[^.!?\n,;]{2,80})?(?:\s+(?:better|more))?[.!?\n,;]",
        "template": "{subject} prefers {value}",
        "negated_template": "{subject} does not prefer {value}",
        "domain": "preference",
        "value_stoplist": ["it", "that", "this", "them", "those", "these", "to say", "not to say", "saying"],
    },
    {
        "name": "preference-rather",
        "slot": SLOT_PREFERENCE,
        "relation": "prefers",
        "regex": r"\bI'?d\s+rather\s+(?P<value>[^.!?\n,;]{2,80}?)(?:\s+(?:than|over)\s+[^.!?\n,;]{2,80})?[.!?\n,;]",
        "template": "{subject} prefers {value}",
        "negated_template": "{subject} does not prefer {value}",
        "domain": "preference",
    },
    # -- identity ---------------------------------------------------------
    {
        "name": "name-is",
        "slot": SLOT_NAME,
        "relation": "named",
        "regex": rf"\b(?:my\s+name\s+is|call\s+me|I\s+am|I'm)\s+(?P<value>{_CAP}[a-zA-Z'’\-]{{1,30}}(?:\s+{_CAP}[a-zA-Z'’\-]{{1,30}})?)",
        "template": "The {subject}'s name is {value}",
        "domain": "people",
        "value_stoplist": [
            "sorry", "actually", "just", "wondering", "curious", "fine", "okay",
            "good", "bad", "better", "worse", "trying", "working", "looking",
            "thinking", "going", "coming", "done", "sure", "tired", "happy",
            "not", "still", "here", "there", "back", "new", "old",
        ],
    },
    # -- residence / origin ----------------------------------------------
    {
        "name": "residence",
        "slot": SLOT_RESIDENCE,
        "relation": "lives_in",
        "regex": rf"\bI\s+{_NEG}(?:live|am\s+living)\s+(?:not\s+)?in\s+(?P<value>{_PLACE})",
        "template": "The {subject} lives in {value}",
        "value_stoplist": ["limbo", "fear", "denial", "poverty", "hope", "a hurry"],
        "negated_template": "The {subject} does not live in {value}",
        "domain": "people",
        "value_kind": "place",
    },
    {
        "name": "origin",
        "slot": SLOT_ORIGIN,
        "relation": "is_from",
        "regex": rf"\bI(?:'m|\s+am)\s+(?:not\s+)?from\s+(?P<value>{_PLACE})",
        "template": "The {subject} is from {value}",
        "negated_template": "The {subject} is not from {value}",
        "domain": "people",
        "value_kind": "place",
    },
    # -- work -------------------------------------------------------------
    {
        "name": "employer",
        "slot": SLOT_EMPLOYER,
        "relation": "works_at",
        "regex": rf"\bI\s+{_NEG}work\s+(?:not\s+)?(?:at|for)\s+(?P<value>{_ORG_TAIL})",
        "template": "The {subject} works at {value}",
        "value_stoplist": ["night", "home", "work", "least", "all", "times", "the moment"],
        "negated_template": "The {subject} does not work at {value}",
        "domain": "work",
        "value_kind": "organisation",
    },
    {
        "name": "employer-possessive",
        "slot": SLOT_EMPLOYER,
        "relation": "works_at",
        "regex": r"\bmy\s+(?:employer|company)\s+is\s+(?P<value>[^.!?\n,;]{2,60})[.!?\n,;]",
        "template": "The {subject} works at {value}",
        "value_stoplist": ["night", "home", "work", "least", "all", "times", "the moment"],
        "negated_template": "The {subject} does not work at {value}",
        "domain": "work",
        "value_kind": "organisation",
    },
    {
        "name": "role",
        "slot": SLOT_ROLE,
        "relation": "has_role",
        "regex": r"\bI\s+work\s+as\s+(?P<value>[^.!?\n,;]{2,60}?)(?=\s+(?:at|for|in|on|and|but)\b|[.!?\n,;]|$)",
        "template": "The {subject} works as {value}",
        "negated_template": "The {subject} does not work as {value}",
        "domain": "work",
        "value_kind": "role",
    },
    # -- attributes -------------------------------------------------------
    {
        "name": "attribute-possessive",
        "slot": "attribute",
        "relation": "has_attribute",
        "regex": r"\bmy\s+(?:(?:favorite|preferred)\s+)?(?P<attr>email|phone|editor|os|shell|language|framework|tool|laptop|car|address|company|employer|role|title|stack|database|browser|distro)\s+is\s+(?P<value>[^.!?\n,;]{1,100})[.!?\n,;]",
        "template": "The {subject}'s {attr} is {value}",
        "negated_template": "The {subject}'s {attr} is not {value}",
        "domain": "general",
    },
)


class EnglishPack(LanguagePack):
    def matches(self, sentence: str):  # type: ignore[override]
        out = []
        for match in super().matches(sentence):
            if match.slot == "attribute" and match.extra.get("attr"):
                attr = match.extra["attr"].lower()
                if attr in ("employer", "company"):
                    from ..model import SLOT_EMPLOYER
                    slot = SLOT_EMPLOYER
                else:
                    slot = attribute_slot(attr)
                if match.extra["attr"].lower() == "name":
                    slot = SLOT_NAME
                match = SlotMatch(
                    slot=slot, relation=match.relation, value=match.value,
                    span=match.span, pattern=match.pattern, domain=match.domain,
                    value_kind=match.value_kind, extra=match.extra,
                    template=match.template, negated_template=match.negated_template,
                )
            out.append(match)
        return out


EN = EnglishPack(
    iso="en",
    name="English",
    coverage="full",
    subjects={"user": "user", "agent": "agent"},
    stopwords=frozenset({
        "i", "you", "he", "she", "it", "we", "they", "not", "no", "and", "or",
        "but", "the", "a", "an", "is", "are", "was", "were", "am", "be", "been",
        "have", "has", "had", "my", "your", "his", "her", "its", "our", "their",
        "with", "for", "on", "in", "at", "from", "to", "of", "that", "this",
        "what", "which", "when", "where", "how", "do", "does", "did", "will",
        "would", "can", "could", "should", "about", "just", "like", "so", "if",
        "then", "than", "there", "here", "as", "by", "into", "over", "after",
    }),
    patterns=_PATTERNS,
    negation_cues=("not", "no", "never", "none", "nobody", "nothing", "neither",
                   "nor", "n't", "isn't", "aren't", "wasn't", "weren't", "don't",
                   "doesn't", "didn't", "won't", "can't", "cannot", "no longer"),
    uncertainty_cues=("maybe", "perhaps", "probably", "possibly", "might",
                      "could", "i think", "i guess", "i believe", "not sure",
                      "unsure", "likely", "may"),
    reported_cues=("allegedly", "reportedly", "supposedly", "according to",
                   "i heard", "they say", "is said to", "rumor", "rumour"),
    correction_cues=("actually", "no wait", "correction", "rather", "i meant",
                     "sorry", "to be precise", "scratch that", "on second thought"),
    past_cues=("used to", "formerly", "previously", "before", "until", "was",
               "were", "had", "back then", "last year"),
    future_cues=("will", "going to", "starting", "from next", "soon", "later",
                 "next week", "next month", "from now"),
    clause_breaks=("but", "however", "although", "though", "whereas"),
)
