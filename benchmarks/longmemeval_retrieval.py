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
      prefetch(question)                     -> prefetch_nonempty / prefetch_ranked (#163)
      handle_tool_call("yantrikdb_recall")   -> ranked
      queue_prefetch(question) + prefetch    -> prefetch_warm_* (what the block would
                                                hold had the host queued it)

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
The recall tool caps ``top_k`` at 50 records (the raw harness used
200), so fewer sessions are ranked per question; ``n_ranked`` records how many.

  python benchmarks/longmemeval_retrieval.py DATA.json OUT.jsonl [--n-shards N --shard K]
         [--config key=value ...] [--backdate] [--top-k 50] [--limit N]
         [--question-timeout SECONDS]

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


def _block_sessions(block: str, records: list[tuple[str, str]]) -> list[str]:
    """Sessions whose stored text appears in a prefetch block, in block order."""
    if not block:
        return []
    hits: list[tuple[int, str]] = []
    for text, sid in records:
        pos = block.find("- " + text)
        if pos < 0 and len(text) > 200:  # token-budget truncation can cut the tail
            pos = block.find("- " + text[:200])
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


def run_question(
    plugin: Any, entry: dict[str, Any], *, config: dict[str, Any],
    backdate: bool, top_k: int,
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

    user_turns = 0
    stored: list[tuple[str, str]] = []  # (stored text, session id) for block mapping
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
            messages.append({"role": "user", "content": user, "message_uid": f"{sid}:{idx}"})
            if asst:
                messages.append(
                    {"role": "assistant", "content": asst, "message_uid": f"{sid}:{idx}a"},
                )
            if shim is not None:
                shim.created_at = base_ts + idx
            prov.sync_turn(user, asst, session_id=sid, messages=list(messages))
            _join(prov._sync_thread)
            if user.strip():
                user_turns += 1
                stored.append((user.strip(), sid))
        prov.on_session_end(messages)
        _join(prov._maintenance_thread)
    persisted = sum(
        n for key, n in prov._write_outcomes.items() if key.startswith("sync.user|persisted")
    )
    t1 = time.time()

    q = entry["question"]
    qsid = f"lme-question-{entry['question_id']}"
    prov.on_session_switch(qsid, reset=True)
    prov.on_turn_start(1, q)
    _join(prov._maintenance_thread)
    block = prov.prefetch(q, session_id=qsid)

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

    # What the automatic block would hold had the host queued it for this turn.
    prov.queue_prefetch(q, session_id=qsid)
    _join(prov._prefetch_thread)
    warm = prov.prefetch(q, session_id=qsid)

    prov.shutdown()
    del prov, shim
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
        "prefetch_warm_nonempty": bool(warm.strip()),
        "prefetch_warm_ranked": _block_sessions(warm, stored),
        "n_hits": len(resp.get("results") or []),
        "top_hit_created_at": ((resp.get("results") or [{}])[0]).get("created_at"),
        "n_ranked": len(ranked),
        "merged_hits": merged,
        "merged_cross_session_hits": merged_cross,
        "unmapped_hits": unmapped,
        "user_turns": user_turns,
        "sync_persisted": persisted,
        "timestamps": "backdated" if backdate else "live",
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
    args = ap.parse_args(argv)
    if not 0 <= args.shard < args.n_shards:
        raise SystemExit("--shard must be in [0, --n-shards)")

    # Default config means no inherited deployment settings either.
    for var in [v for v in os.environ if v.startswith("YANTRIKDB_")]:
        del os.environ[var]
    _install_hermes_constants()
    plugin = load_plugin()
    config = _parse_config(args.config)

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
                               top_k=args.top_k)
            faulthandler.cancel_dump_traceback_later()
            fh.write(json.dumps(row) + "\n")
            fh.flush()
            n += 1
            if args.limit and n >= args.limit:
                break
    return 0


if __name__ == "__main__":
    sys.exit(main())
