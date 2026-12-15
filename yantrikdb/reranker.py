"""Cross-encoder rerank for the explicit recall tool (``yantrikdb_recall``).

The engine (yantrikdb >= 0.26.0) can reorder its own candidate pool with a
reranker the host attaches (``db.set_reranker(obj)``, then
``recall(..., rerank=True)``). This module supplies one: the ONNX
cross-encoder ``cross-encoder/ms-marco-MiniLM-L6-v2`` on ONNX Runtime +
tokenizers, ported from yantrikdb-mcp's ``reranker.py`` (same model, same
per-CPU int8 export, same scoring).

Why: on LongMemEval-S (500 questions, raw engine) reranking the top 50 lifts
any@1 from 86.8 to 92.8.

Speed: a cross-encoder's cost is pairs x tokens, so the full model reads
fewer of both (measured 2026-12-14; scratchpad study rerank-speed):

- A prescreen, ``cross-encoder/ms-marco-TinyBERT-L2-v2`` (full precision,
  about 17x cheaper per token), reads every candidate at 128 tokens (a long
  one by its head plus its best-matching window, as below); the
  full model reads only its ``rerank_keep`` (default 8) best
  (:class:`CascadeReranker`). Keeping 5 or 6 lost 1.7-2.5 points of all@5
  on LongMemEval (p 0.01-0.10); 8 held it.
- The full model reads 128 tokens per pair (``rerank_max_tokens``). A longer
  record keeps its first 32 tokens plus the window of the rest that matches
  the query best (:func:`choose_windows`, ``rerank_window``). Plain 128-token
  heads lost to 256 on a copy of a real store (14 losses / 4 wins,
  p = 0.031: the answers sat past the first 128 tokens); windowed 128 scored
  8 wins / 5 losses against 256 there and tied on LongMemEval.

Together, against the full model over the whole pool at 256 tokens:
LongMemEval-S any@1 92.8 -> 92.6, any@5 98.1 -> 97.4, all@5 93.2 -> 92.3,
all@10 96.0 -> 95.1 (no difference with p < 0.38); the real-store holdout
62.0% -> 62.0% (7 wins / 7 losses). Rerank-stage p50 / p95 on a 16-core
desktop 213 / 402 -> 109 / 152 ms (LongMemEval pools) and 714 / 851 ->
126 / 181 ms (pools length-matched to the real store); pinned to 4 cores
272 / 465 -> 131 / 185 and 962 / 1,132 -> 167 / 230 ms; a 4-core 2013 Xeon
container without AVX2, 1,572 / 2,292 -> 494 / 692 and 4,171 / 4,503 ->
545 / 747 ms.

Only the explicit recall tool reranks. The automatic per-turn recall
(``prefetch``) has a 250 ms deadline that a cross-encoder pass cannot
reliably meet on small machines, so it never asks for it.

Dependencies are the optional ``[rerank]`` extra (onnxruntime, tokenizers,
huggingface-hub, numpy). Without them rerank is unavailable: one log line,
and the tool returns plain recall marked ``reranked: false``.

The models are fetched from the Hugging Face Hub on first use
(``tokenizer.json`` plus one ONNX file each: about 23 MB for the full model's
int8 export, 18 MB for the prescreen) into the HF cache, and read from the
cache afterwards. When the full model's download fails (offline, Hub
unreachable) recall stays plain with a logged reason, and loading is retried
after ``_RETRY_SECONDS``. When only the prescreen fails, the full model reads
every candidate (the ranking before the prescreen), logged once.
"""
from __future__ import annotations

import logging
import math
import os
import platform
import re
import threading
import time
from typing import Any

logger = logging.getLogger(__name__)

DEFAULT_MODEL = "cross-encoder/ms-marco-MiniLM-L6-v2"
DEFAULT_MAX_TOKENS = 128
DEFAULT_POOL = 50
# The engine reads its rerank pool from this variable, once per process.
POOL_ENV = "YANTRIKDB_RERANK_POOL"
MIN_TOKENS, MAX_TOKENS = 32, 512
# The prescreen (see CascadeReranker): a 2-layer cross-encoder from the same
# family reads every candidate, and the full model reads only its best `keep`.
PRESCREEN_MODEL = "cross-encoder/ms-marco-TinyBERT-L2-v2"
# Full precision: 17.6 MB, faster than its int8 export on CPUs without AVX2,
# and its scores do not depend on what else is in the batch.
PRESCREEN_ONNX = "onnx/model.onnx"
# The prescreen reads each record at this cap, long ones by their head plus
# the window that best matches the query, like the full model (measured; not
# tied to rerank_max_tokens).
PRESCREEN_TOKENS = 128
DEFAULT_KEEP = 8
MAX_KEEP = 200
# With rerank_window on (the default), a record longer than the token cap
# keeps this many head tokens plus the window that best matches the query
# (choose_windows).
WINDOW_HEAD = 32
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

    window_head: int | None = None  # class default: head truncation

    def __init__(self, repo: str = DEFAULT_MODEL, onnx_file: str | None = None,
                 max_length: int = DEFAULT_MAX_TOKENS, batch_size: int = 16,
                 window_head: int | None = None):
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
        # window_head: long records are cut by choose_windows (their head plus
        # the part that matches the query) instead of by plain head truncation.
        self.window_head = window_head
        # Names the variant too: the score scale and order depend on it.
        self.name = f"{repo.split('/')[-1]}@{_variant(onnx_file)}-{max_length}" + (
            f"w{window_head}" if window_head is not None else "")
        tok = Tokenizer.from_file(_fetch(repo, "tokenizer.json"))
        if window_head is None:
            tok.enable_truncation(max_length=max_length, strategy="only_second")
            tok.enable_padding()
        else:
            tok.no_truncation()
            tok.no_padding()
            self._cls, self._sep = tok.token_to_id("[CLS]"), tok.token_to_id("[SEP]")
            self._pad = tok.token_to_id("[PAD]") or 0
            self._terms: dict[int, bool] = {}
        sess = ort.InferenceSession(model, sess_options=_session_options(ort),
                                    providers=["CPUExecutionProvider"])
        self._tok = tok
        self._sess = sess
        self._inputs = {i.name for i in sess.get_inputs()}
        self._batch = batch_size

    def _is_term(self, i: int) -> bool:
        t = self._terms.get(i)
        if t is None:
            tok = self._tok.id_to_token(i) or ""
            core = tok[2:] if tok.startswith("##") else tok
            t = (bool(re.fullmatch(r"[0-9a-z]+", core)) and core not in _STOPWORDS
                 and len(core) >= (3 if tok.startswith("##") else 2))
            self._terms[i] = t
        return t

    def _score_windows(self, query: str, docs: list[str], head: int) -> list[float]:
        np = self._np
        q = self._tok.encode(query, add_special_tokens=False).ids[:self.max_length // 2]
        room = self.max_length - len(q) - 3
        cut = choose_windows(q, [e.ids for e in self._tok.encode_batch(docs, add_special_tokens=False)],
                             room, head, self._is_term)
        lens = [len(q) + len(d) + 3 for d in cut]
        out = np.empty(len(docs), dtype=np.float32)
        # Batched like the head path (shortest text first), so an int8 model,
        # whose activation scale is set per batch, scores a record the same way.
        order = sorted(range(len(docs)), key=lambda i: len(docs[i]))
        for start in range(0, len(order), self._batch):
            idx = order[start:start + self._batch]
            width = max(lens[i] for i in idx)
            ids = np.full((len(idx), width), self._pad, dtype=np.int64)
            types = np.zeros((len(idx), width), dtype=np.int64)
            mask = np.zeros((len(idx), width), dtype=np.int64)
            for r, i in enumerate(idx):
                row = [self._cls, *q, self._sep, *cut[i], self._sep]
                ids[r, :len(row)] = row
                types[r, len(q) + 2:len(row)] = 1
                mask[r, :len(row)] = 1
            feed = {"input_ids": ids, "attention_mask": mask}
            if "token_type_ids" in self._inputs:
                feed["token_type_ids"] = types
            out[idx] = relevance_from_logits(np.asarray(self._sess.run(None, feed)[0]))
        return out.tolist()

    def score(self, query: str, docs: list[str]) -> list[float]:
        np = self._np
        query = query[:_MAX_QUERY_CHARS]
        if self.window_head is not None:
            return self._score_windows(query, list(docs), self.window_head) if docs else []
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


# A word list reads better split from one string than as ~100 quoted literals.
_STOPWORDS = frozenset("""a an the and or but if then else of to in on at by for with from as is are was
were be been being am do does did doing have has had having i me my mine myself we us our ours you your
yours he him his she her hers it its they them their theirs what which who whom whose this that these
those there here when where why how all any both each few more most other some such no nor not only own
same so than too very s t can will just don should now could would shall may might must about above after
again against below between during into through under until up down out off over once further ever also
yet still get got please tell remember recall know""".split())  # noqa: SIM905


def choose_windows(query_ids: list[int], docs_ids: list[list[int]], room: int, head: int,
                   is_term: Any, stride: int = 8) -> list[list[int]]:
    """Cut each document's token ids to ``room`` tokens, keeping the part
    that matches the query.

    A document that fits is kept whole. A longer one keeps its first
    ``head`` tokens (they say what the record is about) and fills the rest
    with the window of its remaining tokens that holds the most distinct
    query terms, each weighted by its rarity among these documents
    (``log(1 + n / (1 + df))``). Ties go to the earliest window, so a
    document with no query term past its head is cut exactly as plain head
    truncation cuts it. ``is_term(id)`` says whether a query token counts
    (content words, not stopwords or punctuation).

    Why: heads cut at a small cap lose answers that sit past them (on a real
    store, 128-token heads lost 14 questions to 256-token heads, all on
    records whose answer lay past the first 128 tokens).
    """
    terms = {t for t in query_ids if is_term(t)}
    if not terms:
        return [d[:room] for d in docs_ids]
    n = len(docs_ids)
    df = dict.fromkeys(terms, 0)
    for d in docs_ids:
        for t in terms.intersection(d):
            df[t] += 1
    idf = {t: math.log(1.0 + n / (1.0 + df[t])) for t in terms}
    out = []
    for d in docs_ids:
        if len(d) <= room:
            out.append(d)
            continue
        h = min(head, room)
        w = room - h
        if w <= 0:
            out.append(d[:room])
            continue
        hits = [(p, t) for p, t in enumerate(d) if p >= h and t in idf]
        last = len(d) - w
        starts = list(range(h, last + 1, stride))
        if starts[-1] != last:
            starts.append(last)
        best, best_at, j0 = -1.0, h, 0
        for s in starts:
            while j0 < len(hits) and hits[j0][0] < s:
                j0 += 1
            seen = set()
            j = j0
            while j < len(hits) and hits[j][0] < s + w:
                seen.add(hits[j][1])
                j += 1
            sc = sum(idf[t] for t in seen)
            if sc > best + 1e-9:
                best, best_at = sc, s
        out.append(d[:h] + d[best_at:best_at + w])
    return out


def cascade_split(pre_scores, keep: int) -> tuple[list[int], list[int]]:
    """Which candidates the full cross-encoder reads, and the order of the rest.

    ``pre_scores`` are the prescreen's, one per candidate, in the engine's
    order. The full model reads the prescreen's ``keep`` best; the others
    follow in the prescreen's order. Ties keep the engine's order. (Ordering
    the rest by a fusion of engine and prescreen rank was measured too: no
    better, all@5 -1.1 points against -0.8 on LongMemEval-S.)
    """
    by_pre = sorted(range(len(pre_scores)), key=lambda i: (-float(pre_scores[i]), i))
    return by_pre[:keep], by_pre[keep:]


def below(scores: list[float], n: int) -> list[float]:
    """``n`` descending scores, all lower than every score in ``scores``: the
    engine sorts by score, so the rows they belong to follow the scored ones
    in the order given."""
    floor = (min(scores) if scores else 0.0) - 1.0
    return [floor - 0.01 * (r + 1) for r in range(n)]


class CascadeReranker:
    """``score(query, docs)`` in two stages: a small cross-encoder (the
    prescreen) scores every candidate, the full one scores only the
    prescreen's ``keep`` best, and the rest follow below them
    (:func:`cascade_split`). Returned scores are the full model's logits for
    the ones it read; the rest get placeholders under the lowest of those.

    Why: the full model's cost is pairs x tokens, about 40 ms per pair on a
    4-core 2013 Xeon. The prescreen (TinyBERT-L2, ~17x cheaper per token)
    reads all 50 in about 90-150 ms there, and the full model then reads 8.
    """

    def __init__(self, prescreen: Any, final: Any, keep: int):
        self.prescreen, self.final, self.keep = prescreen, final, keep
        pre = str(getattr(prescreen, "name", "prescreen")).split("@")[0]
        self.name = f"{final.name}+{pre}>{keep}"

    def score(self, query: str, docs: list[str]) -> list[float]:
        docs = list(docs)
        if len(docs) <= self.keep:
            return [float(s) for s in self.final.score(query, docs)]
        try:
            pre = self.prescreen.score(query, docs)
            if len(pre) != len(docs):
                raise ValueError(f"{len(pre)} scores for {len(docs)} documents")
        except Exception as e:  # noqa: BLE001 - the prescreen is an optimisation, not a dependency
            _log_once("prescreen-score",
                      "YantrikDB rerank: prescreen failed (%s); scoring every candidate "
                      "with the full model", e)
            return [float(s) for s in self.final.score(query, docs)]
        top, rest = cascade_split(pre, self.keep)
        top_scores = [float(s) for s in self.final.score(query, [docs[i] for i in top])]
        out = [0.0] * len(docs)
        for i, s in zip(top, top_scores, strict=True):
            out[i] = s
        for i, s in zip(rest, below(top_scores, len(rest)), strict=True):
            out[i] = s
        return out


# -- Process-wide loading ------------------------------------------------------
#
# One model per token cap per process: engines are shared or reopened (one per
# store), and each gets the same loaded model attached. Loading happens on the
# first explicit recall, not at engine open, so startup never waits on a
# download and a host that never calls the tool never loads a model.

_LOCK = threading.Lock()
_MODELS: dict[Any, Any] = {}         # (max_tokens, window[, keep]) -> reranker; "prescreen" -> model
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


def clamp_keep(keep: Any) -> int:
    """The prescreen's ``keep``: 0 (no prescreen) or 1..``MAX_KEEP``."""
    try:
        n = int(keep)
    except (TypeError, ValueError):
        return DEFAULT_KEEP
    if not 0 <= n <= MAX_KEEP:
        _log_once(f"keep:{n}", "YantrikDB rerank_keep=%s is outside 0..%d; using %d",
                  n, MAX_KEEP, DEFAULT_KEEP)
        return DEFAULT_KEEP
    return n


def _load_prescreen() -> Any | None:
    """The prescreen model, or None (logged once) when it cannot be loaded.
    Called with ``_LOCK`` held."""
    model = _MODELS.get("prescreen")
    if model is not None:
        return model
    try:
        model = OnnxCrossEncoder(PRESCREEN_MODEL, onnx_file=PRESCREEN_ONNX, max_length=PRESCREEN_TOKENS,
                                window_head=WINDOW_HEAD)
    except Exception as e:  # noqa: BLE001 - without it, the full model scores everything
        _log_once(
            "prescreen-load",
            "YantrikDB rerank: could not load the prescreen %s (%s: %s); the full "
            "model scores every candidate (slower, the ranking before the prescreen). "
            "Restart to retry.", PRESCREEN_MODEL, type(e).__name__, e,
        )
        return None
    _MODELS["prescreen"] = model
    return model


def load_reranker(max_tokens: int, keep: int = 0, window: bool = True) -> Any | None:
    """The process's reranker for this token cap and prescreen ``keep``,
    loading it on first use: the full cross-encoder, wrapped in a
    :class:`CascadeReranker` when ``keep`` > 0 and the prescreen loads.

    Returns None, never raises, when the dependencies are missing or the
    full model cannot be loaded; the reason is logged once.
    """
    final = _load_final(max_tokens, window)
    if final is None or keep <= 0:
        return final
    key = (max_tokens, window, keep)
    with _LOCK:
        model = _MODELS.get(key)
        if model is not None:
            return model
        pre = _load_prescreen()
        model = final if pre is None else CascadeReranker(pre, final, keep)
        _MODELS[key] = model
    if pre is not None and model is not final:
        logger.info("YantrikDB rerank: prescreen %s keeps %d for %s", pre.name, keep, final.name)
    return model


def _load_final(max_tokens: int, window: bool = True) -> Any | None:
    if _missing_dependency():
        _log_once(
            "deps",
            "YantrikDB rerank is on but unavailable: missing %s. Install with: %s. "
            "The recall tool returns plain recall (reranked: false).",
            _MISSING_DEPS, INSTALL_HINT,
        )
        return None
    key = (max_tokens, window)
    with _LOCK:
        model = _MODELS.get(key)
        if model is not None:
            return model
        failed_at = _FAILED.get(max_tokens)
        if failed_at is not None and time.monotonic() - failed_at < _RETRY_SECONDS:
            return None
        try:
            model = OnnxCrossEncoder(DEFAULT_MODEL, max_length=max_tokens,
                                     window_head=WINDOW_HEAD if window else None)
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
        _MODELS[key] = model
        _FAILED.pop(max_tokens, None)
    logger.info("YantrikDB rerank: loaded %s", model.name)
    return model


def ensure_attached(db: Any, max_tokens: int, keep: int = DEFAULT_KEEP, window: bool = True) -> bool:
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
    model = load_reranker(max_tokens, keep, window)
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
