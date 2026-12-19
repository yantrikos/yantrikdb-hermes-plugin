#!/usr/bin/env python3
"""LongMemEval-S retrieval benchmark driven through the plugin's own provider hooks.

The raw-engine harness calls ``YantrikDB.record_text`` / ``recall`` directly. This one
builds a real ``YantrikDBMemoryProvider`` (embedded mode, default config) for every
question and replays the haystack through the hooks a Hermes host calls, so what it
measures is what the plugin stores and returns today:

  per question
    fresh temp HERMES_HOME, fresh store
    initialize(first_session_id, hermes_home=...)          host: agent start
    per haystack session (one session id each)
      on_session_switch(session_id, reset=True)            host: new conversation
      per exchange: on_turn_start(n, user)                 host: turn begins
                    sync_turn(user, assistant,             host: turn ends
                              session_id=..., messages=[...])
      on_session_end(messages)                             host: conversation ends
    question = turn 1 of a new session
      on_session_switch(question_session, reset=True); on_turn_start(1, question)
      [--sweep-*: prefetch(question) once per floor x budget x items -> sweep]
      prefetch(question)                     -> prefetch_nonempty / prefetch_ranked*
                                                / prefetch_ms (turn-1 block, #163)
      handle_tool_call("yantrikdb_recall")   -> ranked
      queue_prefetch(question) + prefetch    -> prefetch_warm_* (the block once the host
                                                has queued a request; before #163 this
                                                was the previous turn's block)

Flushing: ``sync_turn`` writes on a background thread (``provider._sync_thread``). The
harness joins that thread, without a timeout, after every ``sync_turn``; it also joins
the periodic-maintenance thread after every ``on_turn_start``. The provider's own
write-outcome counters must then show one ``sync.user|persisted`` per non-empty user
turn; the row records both numbers (``user_turns``, ``sync_persisted``).

Timestamps: the plugin stamps every record with the wall clock at write time, so a
whole haystack lands within seconds. The raw harness backdated records to the session
date. Each row says which one it used (``timestamps``: ``live`` or ``backdated``).
``--backdate`` wraps the client's engine handle so writes carry
``created_at = session date + turn index`` (the raw harness's convention); no plugin
code changes.

Hits come back from the recall tool without metadata, so each rid is mapped to its
session through the plugin's ``yantrikdb_get_memory`` tool. Session-end ``think``
(on by default) merges near-duplicate turns into new records that carry no
``session_id``; such a hit is attributed to the sessions of its ``consolidated_from``
sources and counted in ``merged_hits``. Sessions are ranked by first appearance.

Prefetch blocks are mapped two ways. ``prefetch_ranked`` finds each stored user turn's
text in the block (it cannot see consolidation products). ``prefetch_ranked_rid`` taps
the engine handle, keeps the rows the block's recall returned, and maps every row whose
text is in the block through ``yantrikdb_get_memory`` like the recall tool's hits
(consolidation products included). Coverage of the gold sessions is scored from either.

Sweep (``--sweep-floors 0.25,0.3 --sweep-budgets 600,1200 --sweep-items 5,20``): after
ingest, the turn-1 block is rebuilt once per combination through the real ``prefetch``
with ``auto_recall_min_score``, ``auto_recall_token_budget`` and the module's
``_AUTO_RECALL_MAX_ITEMS`` set; the engine is asked once (largest fetch first) and the
same rows are replayed to every combination, so all of them see identical evidence and
recall's access bookkeeping cannot drift between them. The sweep's deadline is
``--sweep-deadline-ms`` (default 10000) so that a slow call cannot read as an empty block.
The recall tool caps ``top_k`` at 50 records (the raw harness used
200), so fewer sessions are ranked per question; ``n_ranked`` records how many.

  python benchmarks/longmemeval_retrieval.py DATA.json OUT.jsonl [--n-shards N --shard K]
         [--config key=value ...] [--backdate] [--top-k 50] [--limit N]
         [--question-timeout SECONDS]
         [--sweep-floors F,F --sweep-budgets B,B --sweep-items N,N]

Ledger lane (#161): with ``--config capture=conversation`` (or ``full``) the provider
keeps every message in its ledger store. The row then also carries ``ledger_ranked``:
sessions ranked from ``recall(domain="turn")`` on the ledger store (``--ledger-top-k``
records, default 200 like the raw harness; ``skip_reinforce``), the ledger's record
count and per-turn ingest cost (``turn_ms_*``: ``sync_turn`` plus the join of its write
thread). ``--replay N`` replays every session N more times through ``sync_turn`` and
``on_session_end`` after ingest and records how many ledger records that added
(``replay_new_records``, expected 0). Score the ledger lane with
``metrics.py --ranked ledger_ranked`` / ``paired.py --b-col ledger_ranked``.

Evidence packs (#166): ``--pack-modes hits,mixed,sessions --pack-budgets 8000,33000``
asks the recall tool for a pack (``context`` / ``budget_chars``) once per mode and
budget after ingest, and scores **evidence coverage**: a pack covers a question when
every turn the dataset labels as evidence (``has_answer``, in the answer sessions) is
in the pack text in full (whitespace-normalised substring). No reader. The row gains
``pack``: ``{"<mode>@<budget>": {all, n_ev, n_in, chars, sessions, evidence_turns}}``;
score with ``metrics.py --packs``.

Messages carry the host's ``timestamp`` (session date + message index); the plugin
reads it only for ledger records (``created_at``), so at ``capture=user`` it changes
nothing.

Output rows carry the raw harness's fields (qid, type, ranked, gold, n_sessions,
ingest_s, recall_ms) plus prefetch_nonempty / prefetch_ranked and diagnostics. The
file is appended to and resumable: qids already present are skipped. Score with
``metrics.py`` and ``paired.py`` in this directory.

Only the engine is imported in this process (no stdlib sqlite3). Hermes is not
needed and never run: the two host imports are stubbed exactly as the test suite does.
"""

from __future__ import annotations

import argparse
import faulthandler
import gc
import json
import os
import shutil
import sys
import tempfile
import threading
import time
import types
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _bootstrap import load_plugin  # noqa: E402

DEFAULT_TOP_K = 50  # the recall tool's own cap (_do_recall: min(top_k, 50))

# The host supplies `hermes_constants.get_hermes_home()`; the plugin resolves its
# default store path and yantrikdb.json through it. Pointed at each question's temp
# home so the default config is the default config, not an override.
_CURRENT_HOME: list[Path] = [Path(tempfile.gettempdir())]


def _install_hermes_constants() -> None:
    mod = types.ModuleType("hermes_constants")
    mod.get_hermes_home = lambda: _CURRENT_HOME[0]  # type: ignore[attr-defined]
    sys.modules["hermes_constants"] = mod


def session_ts(d: str) -> float:
    """'2023/05/20 (Sat) 02:21' -> UTC epoch seconds (same parse as the raw harness)."""
    return datetime.strptime(
        d.split(" (")[0] + " " + d.split(") ")[1], "%Y/%m/%d %H:%M",
    ).replace(tzinfo=UTC).timestamp()


class _BackdatingEngine:
    """Engine-handle proxy that adds ``created_at`` to writes that do not set one.

    Wraps ``client._db`` only; the provider and client code paths are unchanged.
    """

    _WRITES = ("record_text", "record")

    def __init__(self, inner: Any) -> None:
        self._inner = inner
        self.created_at: float | None = None

    def __getattr__(self, name: str) -> Any:
        attr = getattr(self._inner, name)
        if name in self._WRITES and callable(attr):
            def write(*args: Any, **kwargs: Any) -> Any:
                if self.created_at is not None and kwargs.get("created_at") is None:
                    kwargs["created_at"] = self.created_at
                return attr(*args, **kwargs)
            return write
        return attr


class _RecallTap:
    """Engine-handle proxy that keeps the rows of the last ``recall`` call.

    With ``frozen`` set it also replays them: the first call for a query goes to the
    engine, later calls for the same query with the same or a smaller ``top_k`` get
    the first rows (sliced), so a sweep compares formatting and filtering on the same
    evidence. Wraps whatever ``client._db`` is (it composes with the backdating proxy).
    """

    def __init__(self, inner: Any) -> None:
        self._inner = inner
        self.last: list[dict[str, Any]] = []
        self.frozen = False
        self._cache: dict[str, tuple[int, list[dict[str, Any]]]] = {}

    def __getattr__(self, name: str) -> Any:
        attr = getattr(self._inner, name)
        if name != "recall" or not callable(attr):
            return attr

        def recall(*args: Any, **kwargs: Any) -> Any:
            query = kwargs.get("query", args[0] if args else "")
            top_k = int(kwargs.get("top_k") or 0)
            cached = self._cache.get(query) if self.frozen else None
            if cached is not None and top_k <= cached[0]:
                rows = [dict(r) for r in cached[1][:top_k]]
            else:
                rows = list(attr(*args, **kwargs) or [])
                if self.frozen:
                    self._cache[query] = (top_k, [dict(r) for r in rows])
            self.last = rows
            return rows
        return recall


def exchanges(session: list[dict[str, Any]]) -> list[tuple[int, str, str]]:
    """Group a session into host turns: (index of user msg, user text, assistant text).

    A turn is one user message plus the assistant message(s) that follow it. Leading
    assistant messages belong to no turn (a host never syncs a turn without a user).
    """
    out: list[tuple[int, str, str]] = []
    for i, msg in enumerate(session):
        content = msg.get("content") or ""
        if msg.get("role") == "user":
            out.append((i, content, ""))
        elif out:
            idx, user, asst = out[-1]
            out[-1] = (idx, user, (asst + "\n\n" + content) if asst else content)
    return out


def _join(thread: threading.Thread | None) -> None:
    if thread is not None and thread.is_alive():
        thread.join()


def _bullet_pos(block: str, text: str) -> int:
    """Offset of the bullet that holds ``text`` in a block, or -1.

    A bullet is ``- text`` or, since #163, ``- [YYYY-MM-DD, role] text``. Token-budget
    truncation can cut a long bullet's tail, so the first 200 characters also count.
    """
    probes = [text] if len(text) <= 200 else [text, text[:200]]
    for probe in probes:
        for lead in ("- ", "] "):
            pos = block.find(lead + probe)
            if pos >= 0:
                return pos
    return -1


def _block_sessions(block: str, records: list[tuple[str, str]]) -> list[str]:
    """Sessions whose stored text appears in a prefetch block, in block order."""
    if not block:
        return []
    hits: list[tuple[int, str]] = []
    for text, sid in records:
        pos = _bullet_pos(block, text)
        if pos >= 0:
            hits.append((pos, sid))
    seen: set[str] = set()
    ranked: list[str] = []
    for _, sid in sorted(hits):
        if sid not in seen:
            seen.add(sid)
            ranked.append(sid)
    return ranked


_MERGED = object()  # leading marker: the hit is a consolidation product


def _metadata(prov: Any, rid: str | None) -> dict[str, Any]:
    if not rid:
        return {}
    got = json.loads(prov.handle_tool_call("yantrikdb_get_memory", {"rid": rid}))
    md = (got.get("memory") or {}).get("metadata") or {}
    if isinstance(md, str):
        try:
            md = json.loads(md)
        except ValueError:
            md = {}
    return md if isinstance(md, dict) else {}


def _hit_sessions(prov: Any, rid: str | None) -> list[Any]:
    """Session ids a recall hit stands for, via the plugin's get_memory tool.

    A stored turn carries ``session_id``. A record written by session-end
    consolidation (``think``) carries none; it lists its sources in
    ``consolidated_from``, and those sources (status ``consolidated``, hidden from
    recall) still carry theirs. Such a hit is attributed to its sources' sessions in
    source order and flagged with the ``_MERGED`` marker.
    """
    md = _metadata(prov, rid)
    if md.get("session_id"):
        return [md["session_id"]]
    sources = md.get("consolidated_from") or []
    sids: list[Any] = []
    for src in sources:
        sid = _metadata(prov, src).get("session_id")
        if sid and sid not in sids:
            sids.append(sid)
    return [_MERGED, *sids] if sids else []


def _block_sessions_by_rid(prov: Any, block: str, rows: list[dict[str, Any]]) -> list[str]:
    """Sessions of the recalled rows whose text is in the block, in block order.

    Unlike ``_block_sessions`` this sees consolidation products: a merged row is
    attributed to its sources' sessions (``_hit_sessions``).
    """
    if not block:
        return []
    hits: list[tuple[int, str]] = []
    for row in rows:
        text = (row.get("text") or "").strip()
        pos = _bullet_pos(block, text) if text else -1
        if pos < 0:
            continue
        for sid in _hit_sessions(prov, row.get("rid")):
            if sid is not _MERGED:
                hits.append((pos, sid))
    seen: set[str] = set()
    ranked: list[str] = []
    for _, sid in sorted(hits, key=lambda h: h[0]):
        if sid not in seen:
            seen.add(sid)
            ranked.append(sid)
    return ranked


def _sweep(
    plugin: Any, prov: Any, tap: _RecallTap, q: str, qsid: str,
    sweep: dict[str, list[Any]], deadline_ms: int,
) -> list[dict[str, Any]]:
    """Rebuild the turn-1 block per floor x budget x items on the same recalled rows."""
    cfg = prov._config
    saved = (cfg.auto_recall_min_score, cfg.auto_recall_token_budget,
             cfg.auto_recall_deadline_ms, plugin._AUTO_RECALL_MAX_ITEMS)
    out: list[dict[str, Any]] = []
    tap.frozen = True
    try:
        cfg.auto_recall_deadline_ms = deadline_ms
        for items in sorted(sweep["items"], reverse=True):  # largest fetch first
            plugin._AUTO_RECALL_MAX_ITEMS = items
            for floor in sweep["floors"]:
                for budget in sweep["budgets"]:
                    cfg.auto_recall_min_score = floor
                    cfg.auto_recall_token_budget = budget
                    block = prov.prefetch(q, session_id=qsid)
                    out.append({
                        "floor": floor, "budget": budget, "items": items,
                        "nonempty": bool(block.strip()),
                        "chars": len(block),
                        "truncated": block.endswith("\n- …"),
                        "ranked_rid": _block_sessions_by_rid(prov, block, tap.last),
                    })
    finally:
        tap.frozen = False
        (cfg.auto_recall_min_score, cfg.auto_recall_token_budget,
         cfg.auto_recall_deadline_ms, plugin._AUTO_RECALL_MAX_ITEMS) = saved
    return out


def _norm(text: str) -> str:
    return " ".join((text or "").split())


def evidence_turns(entry: dict[str, Any]) -> list[str]:
    """Normalised text of every ``has_answer`` turn in the answer sessions."""
    out: list[str] = []
    gold = set(entry.get("answer_session_ids") or [])
    for sid, sess in zip(entry["haystack_session_ids"], entry["haystack_sessions"], strict=True):
        if sid not in gold:
            continue
        for msg in sess:
            if msg.get("has_answer") and _norm(msg.get("content") or ""):
                out.append(_norm(msg["content"]))
    return out


def pack_coverage(pack_text: str, evidence: list[str]) -> dict[str, Any]:
    """How many evidence turns are in the pack in full; ``all`` when every one is."""
    text = _norm(pack_text)
    n_in = sum(1 for ev in evidence if ev in text)
    return {"all": bool(evidence) and n_in == len(evidence), "n_ev": len(evidence), "n_in": n_in}


def _packs(
    prov: Any, q: str, modes: list[str], budgets: list[int], evidence: list[str],
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for mode in modes:
        for budget in budgets:
            tp = time.perf_counter()
            resp = json.loads(prov.handle_tool_call(
                "yantrikdb_recall", {"query": q, "context": mode, "budget_chars": budget}))
            ms = (time.perf_counter() - tp) * 1000
            if not resp.get("ok", True) or "pack" not in resp:
                raise RuntimeError(f"pack recall failed: {resp}")
            out[f"{mode}@{budget}"] = {
                **pack_coverage(resp["pack"], evidence),
                "chars": resp["chars"],
                "sessions": len(resp.get("sessions") or []),
                "evidence_turns": (resp.get("sections") or {}).get("evidence", 0),
                "ms": round(ms, 1),
            }
    return out


def _ledger_count(prov: Any) -> int:
    led = prov._ledger
    return int(led.client.stats(namespace=led.namespace).get("active_memories", 0))


def run_question(
    plugin: Any, entry: dict[str, Any], *, config: dict[str, Any],
    backdate: bool, top_k: int,
    sweep: dict[str, list[Any]] | None = None, sweep_deadline_ms: int = 10000,
    ledger_top_k: int = 200, replay: int = 0,
    pack_modes: list[str] | None = None, pack_budgets: list[int] | None = None,
) -> dict[str, Any]:
    home = Path(tempfile.mkdtemp(prefix="lme_plug_"))
    _CURRENT_HOME[0] = home
    if config:
        (home / "yantrikdb.json").write_text(json.dumps(config), encoding="utf-8")

    sids = entry["haystack_session_ids"]
    prov = plugin.YantrikDBMemoryProvider()
    t0 = time.time()
    prov.initialize(sids[0] if sids else "lme", platform="cli", hermes_home=str(home))
    if prov._client is None:
        raise RuntimeError(f"provider did not initialize: {prov._init_error}")
    shim: _BackdatingEngine | None = None
    if backdate:
        shim = _BackdatingEngine(prov._client._db)
        prov._client._db = shim

    tap = _RecallTap(prov._client._db)
    prov._client._db = tap

    user_turns = 0
    stored: list[tuple[str, str]] = []  # (stored text, session id) for block mapping
    turn_ms: list[float] = []
    transcripts: list[tuple[str, list[dict[str, Any]]]] = []
    for j, (sid, date, sess) in enumerate(
        zip(sids, entry["haystack_dates"], entry["haystack_sessions"], strict=True),
    ):
        if j > 0:
            prov.on_session_switch(sid, reset=True)
        base_ts = session_ts(date)
        messages: list[dict[str, Any]] = []
        for turn, (idx, user, asst) in enumerate(exchanges(sess), start=1):
            prov.on_turn_start(turn, user)
            _join(prov._maintenance_thread)
            messages.append({"role": "user", "content": user, "message_uid": f"{sid}:{idx}",
                             "timestamp": base_ts + idx})
            if asst:
                messages.append(
                    {"role": "assistant", "content": asst, "message_uid": f"{sid}:{idx}a",
                     "timestamp": base_ts + idx + 1},
                )
            if shim is not None:
                shim.created_at = base_ts + idx
            tt = time.perf_counter()
            prov.sync_turn(user, asst, session_id=sid, messages=list(messages))
            _join(prov._sync_thread)
            turn_ms.append((time.perf_counter() - tt) * 1000)
            if user.strip():
                user_turns += 1
                stored.append((user.strip(), sid))
        prov.on_session_end(messages)
        _join(prov._maintenance_thread)
        transcripts.append((sid, messages))
    persisted = sum(
        n for key, n in prov._write_outcomes.items() if key.startswith("sync.user|persisted")
    )
    t1 = time.time()

    ledger_row: dict[str, Any] = {}
    if getattr(prov, "_ledger", None) is not None:
        before = _ledger_count(prov)
        for _ in range(replay):
            for sid, msgs in transcripts:
                prov.on_session_switch(sid, reset=True)
                prov.sync_turn("", "", session_id=sid, messages=list(msgs))
                _join(prov._sync_thread)
                prov.on_session_end(msgs)
                _join(prov._maintenance_thread)
        ledger_row = {"ledger_records": before}
        if replay:
            ledger_row["replay_rounds"] = replay
            ledger_row["replay_new_records"] = _ledger_count(prov) - before

    q = entry["question"]
    qsid = f"lme-question-{entry['question_id']}"
    prov.on_session_switch(qsid, reset=True)
    prov.on_turn_start(1, q)
    _join(prov._maintenance_thread)
    swept = _sweep(plugin, prov, tap, q, qsid, sweep, sweep_deadline_ms) if sweep else None
    tp = time.perf_counter()
    block = prov.prefetch(q, session_id=qsid)
    prefetch_ms = (time.perf_counter() - tp) * 1000
    block_rows = list(tap.last)
    auto_recall = prov._auto_recall_snapshot() if hasattr(prov, "_auto_recall_snapshot") else {}

    t2 = time.time()
    resp = json.loads(prov.handle_tool_call("yantrikdb_recall", {"query": q, "top_k": top_k}))
    t3 = time.time()
    if not resp.get("ok", True):
        raise RuntimeError(f"recall failed: {resp}")
    ranked: list[str] = []
    seen: set[str] = set()
    unmapped = merged = merged_cross = 0
    for hit in resp.get("results") or []:
        hit_sids = _hit_sessions(prov, hit.get("rid"))
        if not hit_sids:
            unmapped += 1
        elif hit_sids[0] is _MERGED:
            merged += 1
            hit_sids = hit_sids[1:]
            merged_cross += len(hit_sids) > 1
        for sid in hit_sids:
            if sid not in seen:
                seen.add(sid)
                ranked.append(sid)

    if ledger_row:
        tl = time.perf_counter()
        lhits = prov._ledger.recall(q, top_k=ledger_top_k, skip_reinforce=True).get("results") or []
        ledger_row["ledger_recall_ms"] = round((time.perf_counter() - tl) * 1000, 1)
        lranked: list[str] = []
        for hit in lhits:
            lsid = (hit.get("metadata") or {}).get("session_id")
            if lsid and lsid not in lranked:
                lranked.append(lsid)
        ledger_row["ledger_ranked"] = lranked
        ledger_row["ledger_hits"] = len(lhits)

    packs = (
        _packs(prov, q, pack_modes, pack_budgets, evidence_turns(entry))
        if pack_modes and pack_budgets else None
    )

    # What the automatic block would hold had the host queued it for this turn.
    prov.queue_prefetch(q, session_id=qsid)
    _join(prov._prefetch_thread)
    warm = prov.prefetch(q, session_id=qsid)
    prefetch_ranked_rid = _block_sessions_by_rid(prov, block, block_rows)

    prov_cfg = prov._config
    prov.shutdown()
    del prov, shim, tap
    reset = getattr(sys.modules.get(f"{plugin.__name__}.embedded"), "reset_engine_cache", None)
    if reset is not None:
        reset()
    gc.collect()
    shutil.rmtree(home, ignore_errors=True)

    return {
        "qid": entry["question_id"],
        "type": entry["question_type"],
        "ranked": ranked,
        "gold": entry["answer_session_ids"],
        "n_sessions": len(sids),
        "ingest_s": round(t1 - t0, 2),
        "recall_ms": round((t3 - t2) * 1000, 1),
        "prefetch_nonempty": bool(block.strip()),
        "prefetch_ranked": _block_sessions(block, stored),
        "prefetch_ranked_rid": prefetch_ranked_rid,
        "prefetch_ms": round(prefetch_ms, 2),
        "prefetch_chars": len(block),
        "auto_recall": auto_recall,
        "prefetch_warm_nonempty": bool(warm.strip()),
        "prefetch_warm_ranked": _block_sessions(warm, stored),
        "n_hits": len(resp.get("results") or []),
        # Whether the recall tool's cross-encoder ran (recall_rerank; None before it existed).
        "reranked": resp.get("reranked"),
        "top_hit_created_at": ((resp.get("results") or [{}])[0]).get("created_at"),
        "n_ranked": len(ranked),
        "merged_hits": merged,
        "merged_cross_session_hits": merged_cross,
        "unmapped_hits": unmapped,
        "user_turns": user_turns,
        "sync_persisted": persisted,
        "timestamps": "backdated" if backdate else "live",
        "capture": getattr(prov_cfg, "capture", "user"),
        "turns_synced": len(turn_ms),
        "turn_ms_median": round(sorted(turn_ms)[len(turn_ms) // 2], 2) if turn_ms else None,
        "turn_ms_p95": round(sorted(turn_ms)[int(len(turn_ms) * 0.95)], 2) if turn_ms else None,
        "turn_ms_mean": round(sum(turn_ms) / len(turn_ms), 2) if turn_ms else None,
        **ledger_row,
        **({"sweep": swept} if swept is not None else {}),
        **({"pack": packs} if packs is not None else {}),
    }


def _parse_config(pairs: list[str]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for pair in pairs:
        key, sep, raw = pair.partition("=")
        if not sep or not key.strip():
            raise SystemExit(f"--config expects key=value, got {pair!r}")
        try:
            out[key.strip()] = json.loads(raw)
        except ValueError:
            out[key.strip()] = raw
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("data", help="longmemeval_s_cleaned.json (or any file of the same shape)")
    ap.add_argument("out", type=Path, help="JSONL output; appended to, resumable")
    ap.add_argument("--n-shards", type=int, default=1)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--config", action="append", default=[], metavar="KEY=VALUE",
                    help="override a yantrikdb.json key (value parsed as JSON when it parses)")
    ap.add_argument("--backdate", action="store_true",
                    help="stamp writes with the session date + turn index instead of now")
    ap.add_argument("--top-k", type=int, default=DEFAULT_TOP_K)
    ap.add_argument("--limit", type=int, default=0, help="stop after N questions (0 = all)")
    ap.add_argument("--question-timeout", type=float, default=900.0,
                    help="seconds; a question that takes longer dumps every thread's stack "
                         "to stderr and exits the process (status 1). Rerun to resume. 0 = off")
    ap.add_argument("--sweep-floors", default="",
                    help="comma list of auto_recall_min_score values to sweep (turn-1 block)")
    ap.add_argument("--sweep-budgets", default="",
                    help="comma list of auto_recall_token_budget values to sweep")
    ap.add_argument("--sweep-items", default="",
                    help="comma list of _AUTO_RECALL_MAX_ITEMS values to sweep")
    ap.add_argument("--sweep-deadline-ms", type=int, default=10000,
                    help="auto_recall_deadline_ms during the sweep (content, not latency)")
    ap.add_argument("--ledger-top-k", type=int, default=200,
                    help="records recalled from the ledger lane (capture=conversation/full)")
    ap.add_argument("--pack-modes", default="",
                    help="comma list of evidence-pack modes (hits,mixed,sessions) to score")
    ap.add_argument("--pack-budgets", default="",
                    help="comma list of pack budgets in characters (e.g. 8000,33000)")
    ap.add_argument("--replay", type=int, default=0,
                    help="replay every session N more times after ingest; counts new ledger records")
    args = ap.parse_args(argv)
    if not 0 <= args.shard < args.n_shards:
        raise SystemExit("--shard must be in [0, --n-shards)")

    # Default config means no inherited deployment settings either.
    for var in [v for v in os.environ if v.startswith("YANTRIKDB_")]:
        del os.environ[var]
    _install_hermes_constants()
    plugin = load_plugin()
    config = _parse_config(args.config)
    sweep: dict[str, list[Any]] | None = None
    if args.sweep_floors or args.sweep_budgets or args.sweep_items:
        def _list(raw: str, cast: Any, current: Any) -> list[Any]:
            return [cast(x) for x in raw.split(",") if x.strip()] or [current]
        defaults = plugin.YantrikDBConfig()
        sweep = {
            "floors": _list(args.sweep_floors, float, defaults.auto_recall_min_score),
            "budgets": _list(args.sweep_budgets, int, defaults.auto_recall_token_budget),
            "items": _list(args.sweep_items, int, plugin._AUTO_RECALL_MAX_ITEMS),
        }

    data = json.loads(Path(args.data).read_text(encoding="utf-8"))
    done: set[str] = set()
    if args.out.exists():
        done = {
            json.loads(line)["qid"]
            for line in args.out.read_text(encoding="utf-8").splitlines() if line.strip()
        }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with args.out.open("a", encoding="utf-8") as fh:
        for idx, entry in enumerate(data):
            if idx % args.n_shards != args.shard or entry["question_id"] in done:
                continue
            # A call stuck inside the engine cannot be interrupted from Python; fail
            # loudly with the stacks instead of stalling the shard forever.
            if args.question_timeout > 0:
                faulthandler.dump_traceback_later(args.question_timeout, exit=True)
            row = run_question(plugin, entry, config=config, backdate=args.backdate,
                               top_k=args.top_k, sweep=sweep,
                               sweep_deadline_ms=args.sweep_deadline_ms,
                               ledger_top_k=args.ledger_top_k, replay=args.replay,
                               pack_modes=[m.strip() for m in args.pack_modes.split(",") if m.strip()],
                               pack_budgets=[int(b) for b in args.pack_budgets.split(",") if b.strip()])
            faulthandler.cancel_dump_traceback_later()
            fh.write(json.dumps(row) + "\n")
            fh.flush()
            n += 1
            if args.limit and n >= args.limit:
                break
    return 0


if __name__ == "__main__":
    sys.exit(main())
