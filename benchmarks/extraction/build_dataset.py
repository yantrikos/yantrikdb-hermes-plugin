"""Builds the annotated extraction benchmark set (JSONL).

Annotation rule: the expected value is what a careful human reader would say the
sentence asserts about the user — written **before** looking at what either
extractor returns. Where a sentence is ambiguous, it is either removed or
annotated with the reading the sentence most plainly has, and the ambiguity is
noted. The set is not tuned to the implementation; mismatches are findings.

Run: python benchmarks/extraction/build_dataset.py > benchmarks/extraction/dataset.jsonl
"""
from __future__ import annotations

import json

# (id, lang, text, expectations, note)
# expectation: {"slot": ..., "value": ..., "polarity": 1|-1}
# Empty expectations + tag "negative" = the sentence asserts no user fact.
CASES: list[tuple] = []


def add(lang: str, text: str, expect: list[tuple[str, str]] | list[tuple[str, str, int]] = (), *,
        note: str = "", negative: bool = False, **extra) -> None:
    n = sum(1 for c in CASES if c[1] == lang) + 1
    ex = []
    for item in expect:
        slot, value = item[0], item[1]
        pol = item[2] if len(item) > 2 else 1
        ex.append({"slot": slot, "value": value, "polarity": pol})
    CASES.append((f"{lang}-{n:03d}", lang, text, ex, note, negative, extra))


# ---------------------------------------------------------------------------
# German — positives
# ---------------------------------------------------------------------------
add("de", "Ich wohne in Berlin.", [("location.residence", "Berlin")])
add("de", "Ich lebe in München.", [("location.residence", "München")])
add("de", "Ich wohne in Frankfurt am Main.", [("location.residence", "Frankfurt am Main")],
    note="lowercase connector inside a place name")
add("de", "Ich wohne seit 2020 in Leipzig.", [("location.residence", "Leipzig")])
add("de", "Ich wohne in Bad Homburg.", [("location.residence", "Bad Homburg")])
add("de", "Ich komme aus Hamburg.", [("location.origin", "Hamburg")])
add("de", "Ich bin aus Österreich.", [("location.origin", "Österreich")])
add("de", "Ich komme aus der Schweiz.", [("location.origin", "Schweiz")],
    note="article before the country name")
add("de", "Ich arbeite bei Siemens.", [("work.employer", "Siemens")])
add("de", "Ich arbeite für die Deutsche Bahn.", [("work.employer", "Deutsche Bahn")],
    note="article before the organisation")
add("de", "Ich arbeite als Datenanalystin bei BMW.",
    [("work.role", "Datenanalystin"), ("work.employer", "BMW")],
    note="role and employer in one sentence")
add("de", "Ich arbeite bei der Telekom.", [("work.employer", "Telekom")])
add("de", "Mein Name ist Katharina.", [("identity.name", "Katharina")])
add("de", "Ich heiße Jonas.", [("identity.name", "Jonas")])
add("de", "Nenn mich einfach Alex.", [("identity.name", "Alex")])
add("de", "Ich bevorzuge Kaffee.", [("preference", "Kaffee")])
add("de", "Ich mag Tee lieber.", [("preference", "Tee")])
add("de", "Am liebsten nutze ich Vim.", [("preference", "Vim")])
add("de", "Ich nutze lieber Neovim.", [("preference", "Neovim")])
add("de", "Mein Lieblingseditor ist Neovim.", [("attribute.editor", "Neovim")])
add("de", "Mein Laptop ist ein ThinkPad.", [("attribute.laptop", "ein ThinkPad")])
add("de", "Mein Betriebssystem ist Debian.", [("attribute.betriebssystem", "Debian")])
add("de", "Meine Programmiersprache ist Rust.", [("attribute.programmiersprache", "Rust")])
add("de", "Meine Lieblingssprache ist Python.", [("attribute.sprache", "Python")])
add("de", "Vielleicht wohne ich in Berlin.", [("location.residence", "Berlin")],
    note="uncertain: a candidate, but must carry modality=uncertain",
    modality="uncertain")
add("de", "Angeblich arbeite ich bei Siemens.", [("work.employer", "Siemens")],
    note="reported: modality=reported", modality="reported")

# German — negations and corrections (still facts, polarity -1 / 1)
add("de", "Ich wohne nicht in Berlin.", [("location.residence", "Berlin", -1)])
add("de", "Ich arbeite nicht bei Siemens.", [("work.employer", "Siemens", -1)])
add("de", "Ich komme nicht aus Hamburg.", [("location.origin", "Hamburg", -1)])
add("de", "Nein, ich wohne inzwischen in Potsdam.", [("location.residence", "Potsdam")],
    note="correction marker is not a negation", correction=True)

# German — negatives
add("de", "Ich bin müde.", negative=True)
add("de", "Das ist nicht mein Problem.", negative=True)
add("de", "Er wohnt in Berlin.", negative=True,
    note="third person — not a fact about the user")
add("de", "Wir arbeiten bei Siemens.", negative=True)
add("de", "Ich arbeite an einem Projekt.", negative=True)
add("de", "Ich habe in Berlin gearbeitet.", negative=True,
    note="past experience, not a residence")
add("de", "Ich fahre nach Berlin.", negative=True,
    note="movement, not residence")
add("de", "Mein Kollege heißt Peter.", negative=True)
add("de", "Ich heiße dich willkommen.", negative=True)
add("de", "Ich bin Lehrer.", negative=True,
    note="a role, but the cheap tier has no 'I am <role>' shape")
add("de", "Ich arbeite gern im Garten.", negative=True)
add("de", "Ich lebe vegan.", negative=True)
add("de", "Ich komme gleich.", negative=True)
add("de", "Kannst du mir helfen?", negative=True)
add("de", "Mein Hund ist müde.", negative=True,
    note="attribute shape, but the value is a state, not an attribute value")
add("de", "Ich habe keine Zeit.", negative=True)
add("de", "Ich mag keine Pilze.", negative=True)
add("de", "Das Wetter ist schön.", negative=True)
add("de", "Mein Rechner läuft langsam.", negative=True)
add("de", "Ich arbeite bei Nacht.", negative=True,
    note="temporal phrase that looks like an employer")
add("de", "Ich lebe in Angst.", negative=True,
    note="idiom that looks like a residence")
add("de", "Der Termin ist morgen.", negative=True)
add("de", "Ich verstehe die Frage nicht.", negative=True,
    note="negation without a fact to negate")
add("de", "Wir sehen uns später.", negative=True)
add("de", "Das ist mein Lieblingsfilm.", negative=True,
    note="possessive attribute without a value")

# ---------------------------------------------------------------------------
# English — positives
# ---------------------------------------------------------------------------
add("en", "I live in Berlin.", [("location.residence", "Berlin")])
add("en", "I live in San Francisco.", [("location.residence", "San Francisco")])
add("en", "I'm from Portugal.", [("location.origin", "Portugal")])
add("en", "I am from New York.", [("location.origin", "New York")])
add("en", "I work at Acme Corp.", [("work.employer", "Acme Corp")])
add("en", "I work for the Mozilla Foundation.", [("work.employer", "the Mozilla Foundation")])
add("en", "I work at Example GmbH as an engineer.", [("work.employer", "Example GmbH")],
    note="the legacy rule called this a location")
add("en", "I work as a data engineer at Acme.", [("work.role", "a data engineer")],
    note="role shape")
add("en", "My name is Pranab.", [("identity.name", "Pranab")])
add("en", "Call me Alex.", [("identity.name", "Alex")])
add("en", "I prefer tabs over spaces.", [("preference", "tabs")])
add("en", "I like tea better.", [("preference", "tea")])
add("en", "I'd rather use Vim.", [("preference", "use Vim")])
add("en", "My favorite editor is Neovim.", [("attribute.editor", "Neovim")])
add("en", "My laptop is a ThinkPad.", [("attribute.laptop", "a ThinkPad")])
add("en", "My OS is Debian.", [("attribute.os", "Debian")])
add("en", "My database is Postgres.", [("attribute.database", "Postgres")])
add("en", "My employer is Acme Corp.", [("work.employer", "Acme Corp")])

# English — negation / uncertainty
add("en", "I don't live in Berlin.", [("location.residence", "Berlin", -1)])
add("en", "I do not work at Acme.", [("work.employer", "Acme", -1)])
add("en", "I'm not from Portugal.", [("location.origin", "Portugal", -1)])
add("en", "I do not prefer tabs.", [("preference", "tabs", -1)])
add("en", "Maybe I live in Berlin.", [("location.residence", "Berlin")],
    note="uncertain modality", modality="uncertain")
add("en", "Apparently I work at Acme.", [("work.employer", "Acme")],
    note="reported modality", modality="reported")

# English — negatives
add("en", "I am tired.", negative=True)
add("en", "I am not sure.", negative=True)
add("en", "She lives in Berlin.", negative=True)
add("en", "We work at Acme.", negative=True)
add("en", "I work on a project.", negative=True)
add("en", "I used to live in Berlin.", negative=True,
    note="past, not current")
add("en", "I am going to Berlin.", negative=True)
add("en", "My colleague's name is Peter.", negative=True)
add("en", "My dog is tired.", negative=True)
add("en", "I have no time.", negative=True)
add("en", "I don't like mushrooms.", [("preference", "mushrooms", -1)],
    note="a negated preference is still a fact")
add("en", "The weather is nice.", negative=True)
add("en", "I think that's wrong.", negative=True)
add("en", "Can you help me?", negative=True)
add("en", "My computer runs slowly.", negative=True)
add("en", "I work at night.", negative=True,
    note="temporal phrase that looks like an employer")
add("en", "I live for the weekend.", negative=True,
    note="idiom that looks like a residence")
add("en", "I am from the marketing team.", negative=True,
    note="origin shape, but a team not a place")
add("en", "The deadline is tomorrow.", negative=True)
add("en", "I prefer not to say.", negative=True,
    note="explicit refusal, not a preference value")
add("en", "That is my favorite movie.", negative=True)
add("en", "We will see each other later.", negative=True)
add("en", "I do not understand the question.", negative=True)
add("en", "It is raining.", negative=True)
add("en", "My name is not important.", negative=True)

# ---------------------------------------------------------------------------
# Mixed-language turns
# ---------------------------------------------------------------------------
add("mixed", "ok, aber ich wohne in Berlin.", [("location.residence", "Berlin")])
add("mixed", "Sure — ich arbeite bei Siemens.", [("work.employer", "Siemens")])
add("mixed", "I live in Berlin und arbeite bei SAP.",
    [("location.residence", "Berlin"), ("work.employer", "SAP")])
add("mixed", "Let's meet. Ich bevorzuge Kaffee.", [("preference", "Kaffee")])
add("mixed", "Ich wohne in Wien. My name is Alex.",
    [("location.residence", "Wien"), ("identity.name", "Alex")])
add("mixed", "Kein Problem, I prefer tabs over spaces.", [("preference", "tabs")])
add("mixed", "ok aber mein Lieblingseditor ist Neovim.",
    [("attribute.editor", "Neovim")])
add("mixed", "Danke! I work at Acme.", [("work.employer", "Acme")])
add("mixed", "Ich komme aus Hamburg, by the way.", [("location.origin", "Hamburg")])
add("mixed", "No idea — ich wohne nicht in Berlin.", [("location.residence", "Berlin", -1)])


def main() -> None:
    for cid, lang, text, expect, note, negative, extra in CASES:
        row = {
            "id": cid, "lang": lang, "text": text, "expect": expect,
            "negative": bool(negative or not expect), "note": note,
        }
        row.update(extra)
        print(json.dumps(row, ensure_ascii=False))


if __name__ == "__main__":
    main()
