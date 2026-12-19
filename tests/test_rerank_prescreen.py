"""The rerank prescreen (``reranker.CascadeReranker``): a small cross-encoder
reads every candidate, the full one reads only the prescreen's ``keep`` best.

What is pinned here: which candidates the full model reads, where the others
land (below every fully scored one, in a fixed order), and that every way the
prescreen can be missing or failing falls back to the full model reading the
whole pool, which is the ranking before the prescreen existed. Quality and
latency are measured elsewhere (see reranker.py).
"""
from __future__ import annotations

import logging
import sys

import pytest


@pytest.fixture
def rr(plugin):
    mod = sys.modules[plugin[0].__name__ + ".reranker"]
    mod.reset_state()
    yield mod
    mod.reset_state()


class Model:
    """Scores a doc by the number in it; records what it was asked."""

    def __init__(self, name, sign=1.0, fail=False):
        self.name, self.sign, self.fail, self.calls = name, sign, fail, []

    def score(self, query, docs):
        self.calls.append(list(docs))
        if self.fail:
            raise RuntimeError("prescreen went away")
        return [self.sign * float(d.split()[-1]) for d in docs]


def _engine_order(scores):
    """The engine's rerank order: by score, ties in engine order (stable)."""
    return sorted(range(len(scores)), key=lambda i: -scores[i])


def test_split_keeps_the_prescreens_best_and_orders_the_rest_by_it(rr):
    pre = [0.1, 0.9, 0.5, 0.8, 0.2, 0.7]
    top, rest = rr.cascade_split(pre, 3)
    assert top == [1, 3, 5]
    assert rest == [2, 4, 0]
    assert sorted(top + rest) == list(range(len(pre)))


def test_split_ties_keep_engine_order(rr):
    top, rest = rr.cascade_split([1.0, 1.0, 1.0, 1.0], 2)
    assert (top, rest) == ([0, 1], [2, 3])


def test_split_with_fewer_candidates_than_keep(rr):
    assert rr.cascade_split([0.2, 0.9], 8) == ([1, 0], [])


def test_full_model_reads_only_the_kept_and_the_rest_rank_below(rr):
    docs = [f"doc {v}" for v in (3, 50, 7, 40, 1, 60, 2, 30)]
    pre = Model("pre")             # agrees with the numbers
    final = Model("final", sign=-1.0)  # the opposite order, so its effect is visible
    c = rr.CascadeReranker(pre, final, keep=3)
    scores = c.score("q", docs)
    assert pre.calls == [docs]
    assert sorted(final.calls[0]) == sorted(["doc 60", "doc 50", "doc 40"])
    order = _engine_order(scores)
    # The three kept come first, in the full model's order (it prefers small numbers) ...
    assert [docs[i] for i in order[:3]] == ["doc 40", "doc 50", "doc 60"]
    # ... and every other candidate scores below all of them, in the prescreen's order.
    assert max(scores[i] for i in order[3:]) < min(scores[i] for i in order[:3])
    assert [docs[i] for i in order[3:]] == ["doc 30", "doc 7", "doc 3", "doc 2", "doc 1"]
    assert len(set(scores)) == len(scores)
    assert "+pre>3" in c.name and c.name.startswith("final")


def test_few_candidates_skip_the_prescreen(rr):
    pre, final = Model("pre"), Model("final")
    c = rr.CascadeReranker(pre, final, keep=8)
    assert c.score("q", ["a 1", "b 2"]) == [1.0, 2.0]
    assert pre.calls == []


def test_a_failing_prescreen_falls_back_to_the_full_model(rr, caplog):
    docs = [f"d {i}" for i in range(12)]
    pre, final = Model("pre", fail=True), Model("final")
    c = rr.CascadeReranker(pre, final, keep=3)
    with caplog.at_level(logging.WARNING):
        assert c.score("q", docs) == [float(i) for i in range(12)]
        c.score("q", docs)
    assert final.calls == [docs, docs]
    assert sum("prescreen failed" in r.getMessage() for r in caplog.records) == 1


def test_a_prescreen_returning_the_wrong_count_falls_back(rr):
    class Short(Model):
        def score(self, query, docs):
            return [0.0]

    final = Model("final")
    docs = [f"d {i}" for i in range(10)]
    assert rr.CascadeReranker(Short("pre"), final, 3).score("q", docs) == [float(i) for i in range(10)]


# -- Loading ---------------------------------------------------------------------

@pytest.fixture
def fake_models(rr, monkeypatch):
    """OnnxCrossEncoder stand-in: the prescreen repo can be made to fail."""
    state = {"fail": set(), "built": []}

    class Fake:
        def __init__(self, repo, onnx_file=None, max_length=256, window_head=None):
            if repo in state["fail"]:
                raise OSError("offline")
            state["built"].append((repo, onnx_file, max_length, window_head))
            self.name = f"{repo.split('/')[-1]}@x-{max_length}"

        def score(self, query, docs):
            return [0.0] * len(docs)

    monkeypatch.setattr(rr, "_missing_dependency", lambda: "")
    monkeypatch.setattr(rr, "OnnxCrossEncoder", Fake)
    return state


def test_default_load_is_the_cascade(rr, fake_models):
    m = rr.load_reranker(rr.DEFAULT_MAX_TOKENS, rr.DEFAULT_KEEP)
    assert isinstance(m, rr.CascadeReranker) and m.keep == rr.DEFAULT_KEEP == 8
    # both read 128 tokens, long records windowed; prescreen: TinyBERT-L2, full precision
    assert fake_models["built"] == [
        (rr.DEFAULT_MODEL, None, 128, rr.WINDOW_HEAD),
        (rr.PRESCREEN_MODEL, rr.PRESCREEN_ONNX, rr.PRESCREEN_TOKENS, rr.WINDOW_HEAD),
    ]
    assert rr.load_reranker(128, 8) is m, "loaded once per process"


def test_window_off_is_head_truncation(rr, fake_models):
    rr.load_reranker(256, 0, window=False)
    assert fake_models["built"] == [(rr.DEFAULT_MODEL, None, 256, None)]


def test_keep_zero_is_the_full_model_alone(rr, fake_models):
    m = rr.load_reranker(256, 0)
    assert not isinstance(m, rr.CascadeReranker)
    assert m.name.startswith("ms-marco-MiniLM-L6-v2")
    assert all(b[0] != rr.PRESCREEN_MODEL for b in fake_models["built"])


def test_missing_prescreen_falls_back_to_the_full_model(rr, fake_models, caplog):
    fake_models["fail"].add(rr.PRESCREEN_MODEL)
    with caplog.at_level(logging.WARNING):
        m = rr.load_reranker(256, 8)
    assert m is not None and not isinstance(m, rr.CascadeReranker)
    assert m.name.startswith("ms-marco-MiniLM-L6-v2")
    assert any("could not load the prescreen" in r.getMessage() for r in caplog.records)


def test_missing_full_model_means_no_reranker(rr, fake_models):
    fake_models["fail"].add(rr.DEFAULT_MODEL)
    assert rr.load_reranker(256, 8) is None


def test_keep_is_clamped(rr):
    assert rr.clamp_keep(8) == 8
    assert rr.clamp_keep(0) == 0
    assert rr.clamp_keep("12") == 12
    assert rr.clamp_keep(-1) == rr.DEFAULT_KEEP
    assert rr.clamp_keep(1000) == rr.DEFAULT_KEEP
    assert rr.clamp_keep("x") == rr.DEFAULT_KEEP


def test_keep_config_env_and_schema(provider_module, client_module, monkeypatch):
    cfg_cls = client_module.YantrikDBConfig
    assert cfg_cls().rerank_keep == 8
    assert cfg_cls.from_env().rerank_keep == 8
    monkeypatch.setenv("YANTRIKDB_RERANK_KEEP", "0")
    assert cfg_cls.from_env().rerank_keep == 0
    schema = {s["key"]: s for s in provider_module.YantrikDBMemoryProvider().get_config_schema()}
    assert schema["rerank_keep"]["default"] == "8"
    assert schema["rerank_keep"]["env_var"] == "YANTRIKDB_RERANK_KEEP"


# -- Query-aware windows for long records ---------------------------------------

def _is_term(t):
    return t >= 100  # ids below 100 play stopwords / punctuation


def test_a_record_that_fits_is_kept_whole(rr):
    assert rr.choose_windows([500], [[1, 2, 3]], room=5, head=2, is_term=_is_term) == [[1, 2, 3]]


def test_the_window_brings_in_the_answer_past_the_head(rr):
    doc = [1] * 40 + [500] + [2] * 40          # the query term sits at position 40
    (cut,) = rr.choose_windows([500], [doc], room=16, head=4, is_term=_is_term)
    assert len(cut) == 16
    assert cut[:4] == doc[:4], "the head is kept"
    assert 500 in cut, "the matching part is kept"
    assert 500 not in doc[:16], "plain head truncation would have lost it"


def test_no_query_term_past_the_head_is_plain_head_truncation(rr):
    doc = [500] + [1] * 60
    assert rr.choose_windows([500], [doc], room=16, head=4, is_term=_is_term) == [doc[:16]]
    # a query with no content term at all
    doc2 = [1] * 30 + [500] + [1] * 30
    assert rr.choose_windows([3, 4], [doc2], room=16, head=4, is_term=_is_term) == [doc2[:16]]


def test_ties_go_to_the_earliest_window(rr):
    doc = [1] * 20 + [500] + [1] * 20 + [500] + [1] * 20
    (cut,) = rr.choose_windows([500], [doc], room=12, head=2, is_term=_is_term, stride=1)
    # Both matches score the same; the earliest window holding one (start 11
    # covers positions 11..20) wins over the later one at position 41.
    assert cut == doc[:2] + doc[11:21]


def test_a_rare_term_outweighs_a_common_one(rr):
    common, rare = 600, 700
    others = [[common, 1, 1] for _ in range(9)]     # the common term is in every record
    doc = [1] * 30 + [common] + [1] * 30 + [rare] + [1] * 30
    cut = rr.choose_windows([common, rare], others + [doc], room=10, head=2, is_term=_is_term)[-1]
    assert rare in cut and common not in cut


def test_real_cascade_prefers_the_relevant_record(rr):
    pytest.importorskip("onnxruntime")
    pytest.importorskip("tokenizers")
    hub = pytest.importorskip("huggingface_hub")
    try:
        for repo, f in ((rr.DEFAULT_MODEL, "tokenizer.json"), (rr.DEFAULT_MODEL, rr.default_onnx_file()),
                        (rr.PRESCREEN_MODEL, "tokenizer.json"), (rr.PRESCREEN_MODEL, rr.PRESCREEN_ONNX)):
            hub.hf_hub_download(repo, f, local_files_only=True)
    except Exception:
        pytest.skip("cross-encoders not in the local HF cache")
    model = rr.load_reranker(rr.DEFAULT_MAX_TOKENS, rr.DEFAULT_KEEP)
    assert isinstance(model, rr.CascadeReranker)
    filler = ["The quarterly tax filing is due in April.", "Dentist appointment moved to Tuesday.",
              "The router password was rotated last week.", "Buy oat milk and coffee beans.",
              "The flight to Lisbon leaves at 7:40.", "Gym membership renews in March.",
              "The car needs new tyres before winter.", "Book club meets on the first Friday.",
              "The plumber is coming on Thursday morning.", "Mum's birthday is on the 12th.",
              "Water the plants twice a week.", "The library books are due on Monday."]
    # The answer sits past the first 128 tokens of a long record: only the window reaches it.
    long = "Weekly status. " + "Nothing changed in the build pipeline this week. " * 30 + \
        "My cat is called Miso and she sleeps all day."
    docs = filler[:6] + [long] + filler[6:]
    scores = model.score("what is my cat called", docs)
    assert len(scores) == len(docs)
    assert max(range(len(docs)), key=lambda i: scores[i]) == 6
