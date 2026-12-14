"""Cross-encoder rerank for the explicit recall tool (``yantrikdb_recall``).

The engine (yantrikdb >= 0.26.0) can reorder its own candidate pool with a
reranker the host attaches (``db.set_reranker(obj)``, then
``recall(..., rerank=True)``). This module supplies one: the ONNX
cross-encoder ``cross-encoder/ms-marco-MiniLM-L6-v2`` on ONNX Runtime +
tokenizers, ported from yantrikdb-mcp's ``reranker.py`` (same model, same
per-CPU int8 export, same scoring).

Why: on LongMemEval-S (500 questions, raw engine) reranking the top 50 lifts
any@1 from 86.8 to 92.8. Each (query, record) pair is capped at 256 tokens
(``rerank_max_tokens``), the MCP server's default. On LongMemEval a 128-token
cap scored the same and ran 22-49% faster, but LongMemEval's records are
single short turns: on a copy of a real store (200 questions) 128 tokens lost
to 256 (14 losses, 4 wins, p = 0.031), all on records of about 700-1,900
characters, longer than 128 tokens and shorter than 256. The plugin's ledger
keeps long assistant turns, which look like that store, so 256 is the default;
operators can lower it.

Only the explicit recall tool reranks. The automatic per-turn recall
(``prefetch``) has a 250 ms deadline that a cross-encoder pass (0.3-1 s on a
desktop CPU) cannot meet, so it never asks for it.

Dependencies are the optional ``[rerank]`` extra (onnxruntime, tokenizers,
huggingface-hub, numpy). Without them rerank is unavailable: one log line,
and the tool returns plain recall marked ``reranked: false``.

The model is fetched from the Hugging Face Hub on first use (``tokenizer.json``
plus one ONNX file, about 23 MB for the int8 export) into the HF cache, and
read from the cache afterwards. When the download fails (offline, Hub
unreachable) recall stays plain with a logged reason, and loading is retried
after ``_RETRY_SECONDS``.
"""
from __future__ import annotations

import logging
import os
import platform
import threading
import time
from typing import Any

logger = logging.getLogger(__name__)

DEFAULT_MODEL = "cross-encoder/ms-marco-MiniLM-L6-v2"
DEFAULT_MAX_TOKENS = 256
DEFAULT_POOL = 50
# The engine reads its rerank pool from this variable, once per process.
POOL_ENV = "YANTRIKDB_RERANK_POOL"
MIN_TOKENS, MAX_TOKENS = 32, 512
INSTALL_HINT = "pip install 'yantrikdb-hermes-plugin[rerank]'"
# The query is clipped before tokenizing so truncation only ever cuts the
# document (strategy "only_second"); a query this long is not a query.
_MAX_QUERY_CHARS = 1000
FULL_PRECISION = "onnx/model.onnx"
# Per-CPU int8 exports, as sentence-transformers publishes them.
_INT8 = {
    "x86_64": "onnx/model_quint8_avx2.onnx",
    "amd64": "onnx/model_quint8_avx2.onnx",
    "arm64": "onnx/model_qint8_arm64.onnx",
    "aarch64": "onnx/model_qint8_arm64.onnx",
}
# A failed model load (no network, Hub down) is retried after this long, so a
# long-running gateway that started offline gets rerank back without a restart.
_RETRY_SECONDS = 600.0
_SYS_CPU = "/sys/devices/system/cpu"


def default_onnx_file(machine: str | None = None) -> str:
    """The int8 export for this CPU architecture, or full precision when
    there is none for it."""
    machine = (machine if machine is not None else platform.machine()).lower()
    return _INT8.get(machine, FULL_PRECISION)


def _variant(onnx_file: str) -> str:
    return "fp32" if onnx_file == FULL_PRECISION else "int8" if "int8" in onnx_file else onnx_file


def _fetch(repo: str, filename: str) -> str:
    """The HF cache first (no network), then a download."""
    from huggingface_hub import hf_hub_download

    try:
        return hf_hub_download(repo, filename, local_files_only=True)
    except Exception:  # noqa: BLE001 - any cache miss falls through to the network
        return hf_hub_download(repo, filename)


def _physical_cores(allowed: list[int], sys_cpu: str = _SYS_CPU) -> int:
    """Physical cores among the logical CPUs ``allowed``: SMT siblings share a
    core, and a second thread on a sibling slows the matmuls down. Falls back
    to the logical count when sysfs topology is unreadable."""
    cores = set()
    for cpu in allowed:
        for name in ("core_cpus_list", "thread_siblings_list"):
            try:
                with open(f"{sys_cpu}/cpu{cpu}/topology/{name}") as f:
                    cores.add(f.read().strip())
                break
            except OSError:
                continue
        else:
            return max(1, len(allowed))
    return max(1, len(cores))


def _session_options(ort: Any) -> Any:
    """ONNX Runtime's default (one pinned thread per physical core) is right
    where the process may use the whole machine (Windows, macOS). On Linux
    the process may be confined to some CPUs (LXC, cpuset, taskset), where
    the default sizes for the host and its pinning fails; there the count is
    set to the physical cores this process may run on."""
    opts = ort.SessionOptions()
    getaff = getattr(os, "sched_getaffinity", None)
    if getaff is not None:
        opts.intra_op_num_threads = _physical_cores(sorted(getaff(0)))
    opts.inter_op_num_threads = 1
    return opts


def relevance_from_logits(logits: Any) -> Any:
    """One relevance logit per row. Single-output models (ms-marco
    cross-encoders) give it directly; two-class models give
    [irrelevant, relevant], whose log-odds is the difference."""
    logits = logits.reshape(logits.shape[0], -1)
    if logits.shape[1] == 1:
        return logits[:, 0]
    if logits.shape[1] == 2:
        return logits[:, 1] - logits[:, 0]
    raise ValueError(
        f"reranker model has {logits.shape[1]} outputs per pair; "
        "expected 1 (relevance logit) or 2 (irrelevant, relevant)"
    )


class OnnxCrossEncoder:
    """``score(query, docs) -> list[float]``: one raw logit per doc (the
    engine's ``set_reranker`` contract)."""

    def __init__(self, repo: str = DEFAULT_MODEL, onnx_file: str | None = None,
                 max_length: int = DEFAULT_MAX_TOKENS, batch_size: int = 16):
        import numpy as np
        import onnxruntime as ort
        from tokenizers import Tokenizer

        self._np = np
        onnx_file = onnx_file or default_onnx_file()
        try:
            model = _fetch(repo, onnx_file)
        except Exception as e:  # the repo may not publish this export, or it is unreachable
            if onnx_file == FULL_PRECISION:
                raise
            logger.warning("YantrikDB rerank: %s: could not load %s (%s); using %s, about 2x slower",
                           repo, onnx_file, e, FULL_PRECISION)
            onnx_file = FULL_PRECISION
            model = _fetch(repo, onnx_file)
        self.onnx_file = onnx_file
        self.max_length = max_length
        # Names the variant too: the score scale and order depend on it.
        self.name = f"{repo.split('/')[-1]}@{_variant(onnx_file)}-{max_length}"
        tok = Tokenizer.from_file(_fetch(repo, "tokenizer.json"))
        tok.enable_truncation(max_length=max_length, strategy="only_second")
        tok.enable_padding()
        sess = ort.InferenceSession(model, sess_options=_session_options(ort),
                                    providers=["CPUExecutionProvider"])
        self._tok = tok
        self._sess = sess
        self._inputs = {i.name for i in sess.get_inputs()}
        self._batch = batch_size

    def score(self, query: str, docs: list[str]) -> list[float]:
        np = self._np
        query = query[:_MAX_QUERY_CHARS]
        out = np.empty(len(docs), dtype=np.float32)
        # Shortest first, so each padded batch wastes little.
        order = sorted(range(len(docs)), key=lambda i: len(docs[i]))
        for start in range(0, len(order), self._batch):
            idx = order[start:start + self._batch]
            enc = self._tok.encode_batch([(query, docs[i]) for i in idx])
            feed = {
                "input_ids": np.array([e.ids for e in enc], dtype=np.int64),
                "attention_mask": np.array([e.attention_mask for e in enc], dtype=np.int64),
            }
            if "token_type_ids" in self._inputs:
                feed["token_type_ids"] = np.array([e.type_ids for e in enc], dtype=np.int64)
            logits = np.asarray(self._sess.run(None, feed)[0])
            out[idx] = relevance_from_logits(logits)
        return out.tolist()


# -- Process-wide loading ------------------------------------------------------
#
# One model per token cap per process: engines are shared or reopened (one per
# store), and each gets the same loaded model attached. Loading happens on the
# first explicit recall, not at engine open, so startup never waits on a
# download and a host that never calls the tool never loads a model.

_LOCK = threading.Lock()
_MODELS: dict[int, Any] = {}
_FAILED: dict[int, float] = {}       # max_tokens -> monotonic time of the last failed load
_MISSING_DEPS: str | None = None     # set once; missing packages do not appear mid-process
_LOGGED: set[str] = set()


def _log_once(key: str, msg: str, *args: Any) -> None:
    if key in _LOGGED:
        logger.debug(msg, *args)
        return
    _LOGGED.add(key)
    logger.warning(msg, *args)


def reset_state() -> None:
    """Forget loaded models, failures and logged warnings (tests)."""
    global _MISSING_DEPS
    with _LOCK:
        _MODELS.clear()
        _FAILED.clear()
        _LOGGED.clear()
        _MISSING_DEPS = None


def clamp_tokens(max_tokens: Any) -> int:
    try:
        n = int(max_tokens)
    except (TypeError, ValueError):
        return DEFAULT_MAX_TOKENS
    if not MIN_TOKENS <= n <= MAX_TOKENS:
        _log_once(
            f"tokens:{n}",
            "YantrikDB rerank_max_tokens=%s is outside %d..%d; using %d",
            n, MIN_TOKENS, MAX_TOKENS, DEFAULT_MAX_TOKENS,
        )
        return DEFAULT_MAX_TOKENS
    return n


def apply_pool(pool: Any) -> None:
    """Hand the configured pool to the engine through ``YANTRIKDB_RERANK_POOL``.

    The engine reads that variable once per process, at its first tuning
    read, so this runs before the engine is opened. A process that already
    ran a recall keeps the pool it read then.
    """
    try:
        n = max(1, min(200, int(pool)))
    except (TypeError, ValueError):
        n = DEFAULT_POOL
    if (os.environ.get(POOL_ENV) or str(DEFAULT_POOL)) != str(n):
        os.environ[POOL_ENV] = str(n)


def _missing_dependency() -> str | None:
    global _MISSING_DEPS
    if _MISSING_DEPS is not None:
        return _MISSING_DEPS
    missing = []
    for mod in ("numpy", "onnxruntime", "tokenizers", "huggingface_hub"):
        try:
            __import__(mod)
        except ImportError:
            missing.append(mod)
    _MISSING_DEPS = ", ".join(missing)
    return _MISSING_DEPS


def load_reranker(max_tokens: int) -> Any | None:
    """The process's cross-encoder for this token cap, loading it on first use.

    Returns None, never raises, when the dependencies are missing or the
    model cannot be loaded; the reason is logged once.
    """
    if _missing_dependency():
        _log_once(
            "deps",
            "YantrikDB rerank is on but unavailable: missing %s. Install with: %s. "
            "The recall tool returns plain recall (reranked: false).",
            _MISSING_DEPS, INSTALL_HINT,
        )
        return None
    with _LOCK:
        model = _MODELS.get(max_tokens)
        if model is not None:
            return model
        failed_at = _FAILED.get(max_tokens)
        if failed_at is not None and time.monotonic() - failed_at < _RETRY_SECONDS:
            return None
        try:
            model = OnnxCrossEncoder(DEFAULT_MODEL, max_length=max_tokens)
        except Exception as e:  # noqa: BLE001 - an optional stage must not fail recall
            _FAILED[max_tokens] = time.monotonic()
            _log_once(
                f"load:{max_tokens}",
                "YantrikDB rerank: could not load %s (%s: %s); recall stays plain "
                "(reranked: false), retrying in %d s. The model is downloaded from "
                "the Hugging Face Hub on first use; offline, pre-fetch it into the "
                "HF cache.",
                DEFAULT_MODEL, type(e).__name__, e, int(_RETRY_SECONDS),
            )
            return None
        _MODELS[max_tokens] = model
        _FAILED.pop(max_tokens, None)
    logger.info("YantrikDB rerank: loaded %s", model.name)
    return model


def ensure_attached(db: Any, max_tokens: int) -> bool:
    """Attach the cross-encoder to ``db`` unless one is attached already.

    True when ``db`` has a reranker afterwards. Never raises.
    """
    if not callable(getattr(db, "set_reranker", None)):
        _log_once(
            "engine",
            "YantrikDB rerank is on but this engine has no set_reranker "
            "(needs yantrikdb>=0.26.0); the recall tool returns plain recall.",
        )
        return False
    if has_reranker(db):
        return True
    model = load_reranker(max_tokens)
    if model is None:
        return False
    try:
        with _LOCK:
            if not has_reranker(db):
                db.set_reranker(model)
    except Exception as e:  # noqa: BLE001
        _log_once("attach", "YantrikDB rerank: set_reranker failed (%s); recall stays plain", e)
        return False
    return has_reranker(db)


def has_reranker(db: Any) -> bool:
    has = getattr(db, "has_reranker", None)
    try:
        return bool(has()) if callable(has) else False
    except Exception:  # noqa: BLE001 - a closed store reports no reranker
        return False
