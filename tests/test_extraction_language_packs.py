"""Regression tests for the language-pack extractor and its dedup decisions.

The package under test is loaded by the harness under its own module name
(``yantrikdb_plugin_under_test``), so every import here is derived from that
module — importing ``yantrikdb`` at module scope would load a second copy next to
the sandboxed one and break unrelated tests that compare exception classes.
"""
from __future__ import annotations

import importlib

import pytest


@pytest.fixture()
def ext(provider_module):
    return importlib.import_module(provider_module.__name__ + ".extraction")


def sub(ext, name: str):
    return importlib.import_module(ext.__name__ + "." + name)


def one(ext, text, **kw):
    out = ext.extract(text, **kw)
    assert len(out) == 1, f"expected exactly one candidate from {text!r}, got {out}"
    return out[0]


# -- German ---------------------------------------------------------------
def test_german_residence_and_preference(ext):
    assert one(ext, "Ich wohne in Berlin.").slot == "location.residence"
    assert one(ext, "Ich wohne in Frankfurt am Main.").value == "Frankfurt am Main"
    assert one(ext, "Ich bevorzuge Kaffee.").value == "Kaffee"
    assert one(ext, "Mein Lieblingseditor ist Neovim.").slot == "attribute.editor"


def test_german_place_does_not_swallow_the_next_clause(ext):
    # The capitalized-run rule must stop at a lowercase conjunction; a place is
    # not "Frankfurt am Main und mag".
    assert one(ext, "Ich wohne in Frankfurt am Main und mag Neovim lieber.").value == "Frankfurt am Main"


def test_german_negation_sets_polarity_not_silence(ext):
    cand = one(ext, "Ich wohne nicht in Berlin.")
    assert cand.polarity == ext.POLARITY_NEGATIVE
    assert cand.value == "Berlin"
    assert "nicht" in cand.text


def test_correction_marker_is_not_a_negation(ext):
    cand = one(ext, "Nein, ich wohne inzwischen in Potsdam.")
    assert cand.polarity != ext.POLARITY_NEGATIVE
    assert cand.correction is True


def test_uncertainty_and_reported_modality(ext):
    assert one(ext, "Vielleicht wohne ich in Berlin.").modality == ext.MODALITY_UNCERTAIN
    assert one(ext, "Angeblich arbeite ich bei Siemens.").modality == ext.MODALITY_REPORTED


def test_german_negatives_stay_negative(ext):
    for text in ("Ich bin müde.", "Er wohnt in Berlin.", "Ich lebe vegan.",
                 "Ich arbeite bei Nacht.", "Mein Hund ist müde."):
        assert ext.extract(text) == [], text


# -- English --------------------------------------------------------------
def test_english_employer_is_an_employer_not_a_location(ext):
    cand = one(ext, "I work at Example GmbH as an engineer.")
    assert cand.slot == "work.employer"
    assert cand.value == "Example GmbH"


def test_english_negated_residence(ext):
    cand = one(ext, "I don't live in Berlin.")
    assert cand.polarity == ext.POLARITY_NEGATIVE
    assert cand.value == "Berlin"


def test_english_name_stoplist(ext):
    assert ext.extract("I am tired.") == []
    assert one(ext, "Call me Alex.").slot == "identity.name"


# -- mixed turns ----------------------------------------------------------
def test_mixed_sentence_runs_both_packs(ext):
    slots = {c.slot for c in ext.extract("I live in Berlin und arbeite bei SAP.")}
    assert slots == {"location.residence", "work.employer"}


def test_german_sentence_inside_english_turn(ext):
    cands = ext.extract("Danke! Ich wohne in Wien.")
    assert [c.slot for c in cands] == ["location.residence"]
    assert cands[0].language == "de"


# -- splitter / language ID ----------------------------------------------
def test_split_keeps_terminal_punctuation_and_guards_abbreviations(ext):
    split = sub(ext, "split")
    parts = [s for s, _ in split.split_sentences("Ich wohne in Berlin. Z.B. das hier. Ende.")]
    assert parts[0] == "Ich wohne in Berlin."
    assert len(parts) == 3


def test_script_routing(ext):
    split, langid = sub(ext, "split"), sub(ext, "langid")
    assert split.script_of("Привет") == "cyrillic"
    assert langid.identify("Ich wohne in Berlin.")[0] == "de"
    assert langid.identify("I live in Berlin.")[0] == "en"


def test_routing_never_returns_nothing_for_a_plain_sentence(ext):
    routing = sub(ext, "routing")
    assert routing.select("Call me Alex.", None), "a sentence without function words must still route"


def test_extraction_is_stateless(ext):
    """Nothing in the extractor may suppress a repeated fact.

    Duplicate detection needs a stable event id and namespace-scoped identity;
    that is a separate contract. This module must stay a pure function so the
    caller can decide, and so two identical turns produce two candidates.
    """
    a = ext.extract("Ich wohne in Berlin.")
    b = ext.extract("Ich wohne in Berlin.")
    assert [c.text for c in a] == [c.text for c in b]


# -- claims --------------------------------------------------------------
def test_claim_requires_verbatim_object(ext):
    claim = ext.to_claim(one(ext, "Ich wohne in Berlin."))
    assert claim["object"] == "Berlin"
    assert claim["relation"] == "lives_in"
    assert claim["language"] == "de"


def test_claim_rejects_object_that_is_not_in_the_text(ext):
    cand = one(ext, "Ich wohne in Berlin.")
    cand.text = "Der Nutzer wohnt woanders."
    cand.value = "woanders"
    with pytest.raises(ValueError):
        ext.to_claim(cand)


def test_claim_rejects_a_substring_object(ext):
    """The canonical text contains the value by construction — the guard must
    check the *source* span, otherwise it can never fail."""
    cand = one(ext, "Ich wohne in Berlin.")
    cand.value = "Nutzer"          # a substring of the canonical text
    with pytest.raises(ValueError):
        ext.to_claim(cand)


def test_claim_span_points_at_the_value(ext):
    cand = one(ext, "Ich wohne in Berlin.")
    start, end = cand.span
    assert cand.source_text[start:end] == cand.value == "Berlin"


# -- advertised languages ------------------------------------------------
def test_new_pipeline_is_opt_in(provider_module):
    import importlib as _il
    YantrikDBConfig = _il.import_module(provider_module.__name__ + ".client").YantrikDBConfig
    cfg = YantrikDBConfig()
    assert cfg.extraction_pipeline == "legacy"
    assert cfg.extraction_languages == "auto"
    # Duplicate suppression is out of scope for this PR: no cache, no state.
    assert not hasattr(cfg, "extraction_dedup")


def test_only_measured_languages_are_advertised(ext):
    assert ext.supported_languages() == ["de", "en"]
    assert "fr" in sub(ext, "registry").experimental()
