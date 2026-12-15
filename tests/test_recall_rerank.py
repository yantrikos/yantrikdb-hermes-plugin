"""Cross-encoder rerank on the explicit recall tool, and nowhere else.

`yantrikdb_recall` asks the embedded engine to rerank (``recall(rerank=True)``)
with the cross-encoder from ``yantrikdb/reranker.py``, attached on the first
explicit recall. The automatic per-turn recall (``prefetch``, 250 ms deadline)
must never pay for a cross-encoder pass. Every way rerank can be unavailable
(setting off, missing [rerank] extra, old engine, HTTP backend, engine
fallback) answers plain recall marked ``reranked: false``, never an error.

The engine and the model are faked: these tests pin the plugin's wiring, not
the engine's rerank stage (the engine has its own tests) or the model's
quality (benchmarks/longmemeval_retrieval.py measures that).
"""
from __future__ import annotations

import json
import logging
import sys
import types
from unittest.mock import MagicMock, patch

import pytest

_TS = 1684549260.0
_ROWS = [
    {"rid": f"r{i}", "text": f"memory {i}", "score": 0.9 - i * 0.1, "created_at": _TS,
     "namespace": "ns", "metadata": {"source": "hermes"}}
    for i in range(3)
]


class FakeModel:
    name = "fake-cross-encoder"

    def score(self, query, docs):
        return [float(len(d)) for d in docs]


def _engine():
    """An engine whose reranked recall reverses plain order and stamps rerank_score."""
    eng = MagicMock(name="engine")
    eng.has_embedder.return_value = True
    state = {"reranker": None}
    eng.set_reranker.side_effect = lambda r: state.__setitem__("reranker", r)
    eng.has_reranker.side_effect = lambda: state["reranker"] is not None

    def recall(**kw):
        rows = [dict(r) for r in _ROWS]
        if kw.get("rerank"):
            assert state["reranker"] is not None, "rerank=True with no reranker attached"
            rows.reverse()
            for i, r in enumerate(rows):
                r["rerank_score"] = 5.0 - i
                r["pre_rerank_rank"] = len(rows) - 1 - i
        return rows

    eng.recall.side_effect = recall
    eng.recall_as_of.side_effect = lambda **kw: [dict(r) for r in _ROWS]
    return eng


def _rerank_calls(eng):
    return [c.kwargs for c in eng.recall.call_args_list if c.kwargs.get("rerank")]


@pytest.fixture
def rr(plugin):
    mod = sys.modules[plugin[0].__name__ + ".reranker"]
    mod.reset_state()
    yield mod
    mod.reset_state()


@pytest.fixture
def fake_engine_module(monkeypatch):
    fake_engine_module = types.ModuleType("yantrikdb")
    fake_rust_module = types.ModuleType("yantrikdb._yantrikdb_rust")
    cls = MagicMock(name="YantrikDB")
    cls.return_value.has_embedder.return_value = True
    cls.with_default.return_value.has_embedder.return_value = True
    fake_rust_module.YantrikDB = cls
    monkeypatch.setitem(sys.modules, "yantrikdb", fake_engine_module)
    monkeypatch.setitem(sys.modules, "yantrikdb._yantrikdb_rust", fake_rust_module)
    return cls


@pytest.fixture
def make(plugin, provider_module, client_module, fake_engine_module, tmp_path):
    embedded = sys.modules[plugin[0].__name__ + ".embedded"]

    def build(engine=None, **cfg):
        config = client_module.YantrikDBConfig(mode="embedded", db_path=str(tmp_path / "m.db"))
        for k, v in cfg.items():
            setattr(config, k, v)
        client = embedded.EmbeddedYantrikDBClient(config)
        client._db = engine if engine is not None else _engine()
        p = provider_module.YantrikDBMemoryProvider()
        with patch.object(provider_module, "make_backend", return_value=client):
            p.initialize("S1", agent_workspace="ws", agent_identity="coder", platform="cli")
        for k, v in cfg.items():
            setattr(p._config, k, v)
        return p, client._db

    return build


def _tool(p, query="what is my cat called"):
    return json.loads(p.handle_tool_call("yantrikdb_recall", {"query": query}))


# -- The tool reranks ----------------------------------------------------------

def test_tool_reranks_when_enabled_and_deps_present(make, rr, monkeypatch):
    loads = []
    monkeypatch.setattr(rr, "load_reranker", lambda n, *a: loads.append((n, *a)) or FakeModel())
    p, eng = make()

    out = _tool(p)

    assert out["reranked"] is True
    calls = _rerank_calls(eng)
    assert len(calls) == 1, eng.recall.call_args_list
    assert calls[0]["query"] == "what is my cat called"
    assert isinstance(eng.set_reranker.call_args.args[0], FakeModel)
    assert loads == [(128, 8, True)], "the default token cap, keep and window reach the loader"
    # The engine's reranked order is kept, and the logit that set it is shown.
    assert [r["rid"] for r in out["results"]] == ["r2", "r1", "r0"]
    assert [r["rerank_score"] for r in out["results"]] == [5.0, 4.0, 3.0]


def test_model_is_attached_once_not_per_call(make, rr, monkeypatch):
    loads = []
    monkeypatch.setattr(rr, "load_reranker", lambda n, *a: loads.append(n) or FakeModel())
    p, eng = make()
    for _ in range(3):
        assert _tool(p)["reranked"] is True
    assert eng.set_reranker.call_count == 1
    assert len(loads) == 1


def test_rerank_off_does_not_rerank(make, rr, monkeypatch):
    loads = []
    monkeypatch.setattr(rr, "load_reranker", lambda n, *a: loads.append(n) or FakeModel())
    p, eng = make(recall_rerank=False)

    out = _tool(p)

    assert out["reranked"] is False
    assert _rerank_calls(eng) == []
    assert all("rerank" not in c.kwargs for c in eng.recall.call_args_list)
    assert loads == [] and eng.set_reranker.call_count == 0
    assert [r["rid"] for r in out["results"]] == ["r0", "r1", "r2"]
    assert all("rerank_score" not in r for r in out["results"])


# -- Unavailable: plain recall, reranked=false, never an error -----------------

def test_missing_deps_fall_back_with_reranked_false_and_one_log_line(
    make, rr, monkeypatch, caplog,
):
    monkeypatch.setitem(sys.modules, "onnxruntime", None)  # import raises ImportError
    p, eng = make()

    with caplog.at_level(logging.DEBUG, logger=rr.__name__):
        first = _tool(p)
        second = _tool(p)

    for out in (first, second):
        assert out["reranked"] is False
        assert out["count"] == 3, "the tool must still answer"
    assert _rerank_calls(eng) == []
    assert eng.set_reranker.call_count == 0
    warnings = [r for r in caplog.records
                if r.levelno >= logging.WARNING and r.name == rr.__name__]
    assert len(warnings) == 1, [r.getMessage() for r in warnings]
    assert "onnxruntime" in warnings[0].getMessage()
    assert "[rerank]" in warnings[0].getMessage()


def test_model_load_failure_is_soft_and_retried_later(make, rr, monkeypatch, caplog):
    """Offline first use: no model, a logged reason, the tool still works."""
    monkeypatch.setattr(rr, "_missing_dependency", lambda: "")
    attempts = []

    def offline(*a, **k):
        attempts.append(1)
        raise OSError("hf hub unreachable")

    monkeypatch.setattr(rr, "OnnxCrossEncoder", offline)
    p, eng = make()
    with caplog.at_level(logging.WARNING, logger=rr.__name__):
        assert _tool(p)["reranked"] is False
        assert _tool(p)["reranked"] is False
    assert len(attempts) == 1, "a failed load is not retried on every call"
    assert any("hf hub unreachable" in r.getMessage() for r in caplog.records)

    monkeypatch.setattr(rr, "_RETRY_SECONDS", 0.0)
    monkeypatch.setattr(rr, "OnnxCrossEncoder", lambda *a, **k: FakeModel())
    assert _tool(p)["reranked"] is True, "rerank comes back once the model loads"


def test_engine_without_set_reranker_stays_plain(make, rr, monkeypatch):
    monkeypatch.setattr(rr, "load_reranker", lambda n, *a: FakeModel())
    old = _engine()
    del old.set_reranker
    p, eng = make(engine=old)

    out = _tool(p)

    assert out["reranked"] is False
    assert all("rerank" not in c.kwargs for c in eng.recall.call_args_list)


def test_engine_fallback_is_reported_as_not_reranked(make, rr, monkeypatch):
    """The engine falls back to plain order when the reranker fails and leaves
    rerank_score unset; the tool must not claim a rerank that did not happen."""
    monkeypatch.setattr(rr, "load_reranker", lambda n, *a: FakeModel())
    eng = _engine()
    eng.recall.side_effect = lambda **kw: [dict(r, rerank_score=None) for r in _ROWS]
    p, _ = make(engine=eng)

    assert _tool(p)["reranked"] is False


def test_as_of_recall_is_not_reranked(make, rr, monkeypatch):
    monkeypatch.setattr(rr, "load_reranker", lambda n, *a: FakeModel())
    p, eng = make()
    out = json.loads(p.handle_tool_call(
        "yantrikdb_recall", {"query": "cat", "as_of": "2023-05-20"},
    ))
    assert out["reranked"] is False
    assert eng.recall_as_of.called
    assert "rerank" not in eng.recall_as_of.call_args.kwargs


def test_http_backend_sends_no_rerank_field(provider_module, client_module):
    """yantrikdb-server's RecallRequest has no rerank field: sending one would be
    silently ignored, so nothing is sent and the tool says reranked=false."""
    cfg = client_module.YantrikDBConfig(mode="http", url="http://127.0.0.1:1", token="t")
    client = client_module.YantrikDBClient(cfg)
    bodies = []

    def request(method, path, body=None, **kw):
        bodies.append((path, dict(body or {})))
        return {"results": [dict(r) for r in _ROWS]}

    client._request = request
    p = provider_module.YantrikDBMemoryProvider()
    with patch.object(provider_module, "make_backend", return_value=client):
        p.initialize("S1", agent_workspace="ws", agent_identity="coder", platform="cli")
    assert p._config.recall_rerank is True

    out = json.loads(p.handle_tool_call("yantrikdb_recall", {"query": "cat"}))

    assert out["reranked"] is False
    recall_bodies = [b for path, b in bodies if path == "/v1/recall"]
    assert recall_bodies and all("rerank" not in b for b in recall_bodies)


# -- Automatic recall never reranks ---------------------------------------------

def test_auto_recall_never_reranks(make, rr, monkeypatch):
    loads = []
    monkeypatch.setattr(rr, "load_reranker", lambda n, *a: loads.append(n) or FakeModel())
    p, eng = make(auto_recall_deadline_ms=5000)

    block = p.prefetch("what is my cat called", session_id="S1")
    p.queue_prefetch("what is my cat called", session_id="S1")
    if p._prefetch_thread is not None:
        p._prefetch_thread.join(10)
    warm = p.prefetch("what is my cat called", session_id="S1")

    assert "memory 0" in block and "memory 0" in warm, "the automatic block did recall"
    assert eng.recall.called
    assert _rerank_calls(eng) == [], "the automatic recall asked for a rerank"
    assert loads == [] and eng.set_reranker.call_count == 0, (
        "the automatic recall loaded or attached the model"
    )

    # Same provider, explicit tool: this one does rerank, so the setup could.
    assert _tool(p)["reranked"] is True
    assert len(_rerank_calls(eng)) == 1


def test_auto_recall_stays_plain_after_the_tool_attached_the_model(make, rr, monkeypatch):
    monkeypatch.setattr(rr, "load_reranker", lambda n, *a: FakeModel())
    p, eng = make(auto_recall_deadline_ms=5000)
    assert _tool(p)["reranked"] is True
    eng.recall.reset_mock()

    p.prefetch("what is my cat called", session_id="S1")

    assert eng.recall.called
    assert _rerank_calls(eng) == []


# -- Merging namespaces keeps the cross-encoder's order ------------------------

def test_fallback_namespaces_merge_by_rerank_score(provider_module):
    class Client:
        supports_rerank = True

        def recall(self, query, *, namespace=None, top_k=None, domain=None, **kw):
            assert kw.get("rerank") is True
            if namespace == "fallback-ns":
                rows = [{"rid": "f1", "text": "f", "score": 0.99, "rerank_score": 1.0}]
            else:
                rows = [{"rid": "s1", "text": "s", "score": 0.10, "rerank_score": 7.0}]
            return {"results": rows, "reranked": True}

        def __getattr__(self, name):
            return lambda *a, **k: {}

    p = provider_module.YantrikDBMemoryProvider()
    with patch.object(provider_module, "make_backend", return_value=Client()):
        p.initialize("S1", agent_workspace="ws", agent_identity="coder", platform="cli")
    p._fallback_recall_namespaces = lambda: ["fallback-ns"]

    rows, reranked = p._recall_namespaces("q", top_k=5, rerank=True)

    assert reranked is True
    assert [r["rid"] for r in rows] == ["s1", "f1"], "merged by score, not rerank_score"


# -- Config ---------------------------------------------------------------------

def test_config_defaults_env_json_and_schema(provider_module, client_module, monkeypatch, tmp_path):
    cfg_cls = client_module.YantrikDBConfig
    d = cfg_cls()
    assert (d.recall_rerank, d.rerank_max_tokens, d.rerank_pool) == (True, 128, 50)
    e = cfg_cls.from_env()
    assert (e.recall_rerank, e.rerank_max_tokens, e.rerank_pool) == (True, 128, 50)
    assert d.rerank_window is True and e.rerank_window is True

    monkeypatch.setenv("YANTRIKDB_RECALL_RERANK", "off")
    monkeypatch.setenv("YANTRIKDB_RERANK_MAX_TOKENS", "256")
    monkeypatch.setenv("YANTRIKDB_RERANK_POOL", "20")
    monkeypatch.setenv("YANTRIKDB_RERANK_WINDOW", "off")
    e = cfg_cls.from_env()
    assert (e.recall_rerank, e.rerank_max_tokens, e.rerank_pool) == (False, 256, 20)
    assert e.rerank_window is False

    # Operators can still change it, through yantrikdb.json too.
    monkeypatch.delenv("YANTRIKDB_RERANK_MAX_TOKENS")
    monkeypatch.delenv("YANTRIKDB_RERANK_WINDOW")
    (tmp_path / "yantrikdb.json").write_text(json.dumps({"rerank_max_tokens": 256, "rerank_window": "false"}))
    assert cfg_cls.load(tmp_path).rerank_max_tokens == 256
    assert cfg_cls.load(tmp_path).rerank_window is False

    monkeypatch.delenv("YANTRIKDB_RECALL_RERANK")
    (tmp_path / "yantrikdb.json").write_text(json.dumps({"recall_rerank": "false"}))
    assert cfg_cls.load(tmp_path).recall_rerank is False

    schema = {s["key"]: s for s in provider_module.YantrikDBMemoryProvider().get_config_schema()}
    assert schema["recall_rerank"]["default"] == "true"
    assert schema["recall_rerank"]["env_var"] == "YANTRIKDB_RECALL_RERANK"
    assert schema["rerank_max_tokens"]["default"] == "128"
    assert schema["rerank_window"]["env_var"] == "YANTRIKDB_RERANK_WINDOW"
    assert schema["rerank_pool"]["env_var"] == "YANTRIKDB_RERANK_POOL"


def test_pool_reaches_the_engine_before_it_opens(make, rr, monkeypatch):
    monkeypatch.setenv("YANTRIKDB_RERANK_POOL", "50")
    make(rerank_pool=20)
    import os
    assert os.environ["YANTRIKDB_RERANK_POOL"] == "20"


def test_token_cap_is_clamped(rr):
    assert rr.clamp_tokens(256) == 256
    assert rr.DEFAULT_MAX_TOKENS == 128
    assert rr.clamp_tokens(4) == rr.DEFAULT_MAX_TOKENS
    assert rr.clamp_tokens(10_000) == rr.DEFAULT_MAX_TOKENS
    assert rr.clamp_tokens("x") == rr.DEFAULT_MAX_TOKENS


def test_int8_export_is_chosen_per_cpu(rr):
    assert rr.default_onnx_file("AMD64") == "onnx/model_quint8_avx2.onnx"
    assert rr.default_onnx_file("x86_64") == "onnx/model_quint8_avx2.onnx"
    assert rr.default_onnx_file("aarch64") == "onnx/model_qint8_arm64.onnx"
    assert rr.default_onnx_file("riscv64") == rr.FULL_PRECISION


# -- The real model, when this machine has it ----------------------------------

def test_real_cross_encoder_prefers_the_relevant_record(rr):
    pytest.importorskip("onnxruntime")
    pytest.importorskip("tokenizers")
    hub = pytest.importorskip("huggingface_hub")
    try:
        for f in ("tokenizer.json", rr.default_onnx_file()):
            hub.hf_hub_download(rr.DEFAULT_MODEL, f, local_files_only=True)
    except Exception:
        pytest.skip("cross-encoder not in the local HF cache")
    model = rr.OnnxCrossEncoder(max_length=128)
    assert model.name.endswith("@int8-128") or model.name.endswith("@fp32-128")
    good, bad = model.score("what is my cat called", [
        "My cat is called Miso and she sleeps all day.",
        "The quarterly tax filing is due in April.",
    ])
    assert good > bad
