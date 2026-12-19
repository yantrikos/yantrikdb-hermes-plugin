"""Conversation ledger (#161): every message, any role, one record each, in its own store.

The main store keeps what the user said (``capture=user``, the default and exactly the
behaviour before this module existed). From ``capture=conversation`` upward the plugin
also keeps the whole conversation here, in a **separate store file** (``ledger_path``,
default ``yantrikdb-ledger.db`` beside the main store). A separate file, not a
namespace: the vector index and the FTS table are shared by every namespace of a store,
so a large raw lane in the main store would change what the main lane ranks
(yantrikos/yantrikdb#414). Deleting the file restores the previous behaviour.

Levels:

    off           nothing is captured automatically
    user          main store, user turns (today); the ledger is never opened
    conversation  as user, plus the ledger: user and assistant messages; tool results are skipped
                  (counted) until receipts and mentions (#164) land
    full          ledger: as conversation, plus the scrubbed, clipped tool output

What one ledger record is::

    text      the scrubbed message, clipped to its role's limit
    domain    "turn"  (recall(domain="turn") addresses turns only)
    metadata  {kind: "turn", session_id, seq, pos, role, message_uid?, ikey,
               tool: {name, command, exit_code, call_id}?,       # tool results
               tool_calls: [{id, name}]?,                        # assistant calls
               clipped: {orig_len}?, redactions: n}
    created_at  the message's own timestamp when the host supplies one

Each session has one manifest record (``fact_key = session/<id>``, ``domain="session"``)
and every turn links to it with ``custom:in_session``, so ``session_turns`` reads a
session back in order from one exact lookup.

Order for every record: **scrub -> derive (#164 seam) -> clip -> write.** The scrubber
runs on the whole text, so a secret that straddles the clip point is redacted whole,
and it fails closed: a message it cannot scrub is not written and is counted
``ledger.<role>|failed|scrub-error``.

Idempotent: a message's key is the host's ``message_uid`` when present, otherwise a hash
of (session id, position, role). Keys already written are loaded from the manifest the
first time a session is touched in a process, and the engine's idempotency key is used
as well where the engine embedder supports it, so a replay writes nothing new.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import logging
import re
import threading
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .client import YantrikDBClientError, YantrikDBError
from .client import _parse_capture as parse_capture
from .scrub import ScrubError

logger = logging.getLogger(__name__)

CAPTURE_LEVELS = ("off", "user", "conversation", "full")
DEFAULT_CAPTURE = "user"
DEFAULT_CAPTURE_LIMITS: dict[str, int] = {"user": 25000, "assistant": 12000, "tool": 4000}
DEFAULT_CAPTURE_LIMITS_TEXT = "user:25000,assistant:12000,tool:4000"
DEFAULT_LEDGER_FILENAME = "yantrikdb-ledger.db"

# Head and tail shares of a clipped record.
_HEAD_SHARE = 0.6
# A tool command kept in metadata (not embedded, but stored): scrubbed, then clipped.
_COMMAND_MAX = 500
# Digest snippets on the manifest.
_DIGEST_SNIPPET = 160

_IN_SESSION = "custom:in_session"
_FACT_KEY_OK = re.compile(r"^[a-z0-9][a-z0-9._-]{0,100}$")
_SLUG_BAD = re.compile(r"[^a-z0-9._-]+")

# Provenance per role. Retrieval is role-blind (the engine's scoring reads neither
# field); these say who asserted what, for conflict authority and for the reader.
_PROVENANCE: dict[str, dict[str, Any]] = {
    "user": {"source": "user", "certainty": 0.8, "confidence_basis": "asserted"},
    "assistant": {"source": "inference", "certainty": 0.5, "confidence_basis": "inference"},
    "tool": {"source": "document", "certainty": 0.7, "confidence_basis": "asserted"},
    # A sub-agent's report is model output, like an assistant turn.
    "delegate": {"source": "inference", "certainty": 0.5, "confidence_basis": "inference"},
}


# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------

def parse_capture_limits(raw: Any) -> dict[str, int]:
    """``"user:25000,assistant:12000,tool:4000"`` (or a dict) -> per-role character limits.

    Roles not named keep their default. ``delegate`` defaults to the assistant limit.
    A value that is not a positive integer is ignored (logged), never read as "no limit".
    """
    limits = dict(DEFAULT_CAPTURE_LIMITS)
    items: list[tuple[str, Any]] = []
    if isinstance(raw, dict):
        items = [(str(k), v) for k, v in raw.items()]
    elif raw:
        for part in str(raw).split(","):
            role, sep, val = part.partition(":")
            if sep:
                items.append((role, val))
            elif part.strip():
                logger.warning("YantrikDB capture_limits entry %r is not role:chars; ignored", part)
    for role, val in items:
        role = role.strip().lower()
        try:
            n = int(str(val).strip())
        except ValueError:
            n = 0
        if not role or n <= 0:
            logger.warning("YantrikDB capture_limits entry %s:%s ignored", role, val)
            continue
        limits[role] = n
    limits.setdefault("delegate", limits["assistant"])
    return limits


def default_ledger_path(main_db_path: str) -> str:
    """``yantrikdb-ledger.db`` in the main store's directory."""
    return str(Path(main_db_path).parent / DEFAULT_LEDGER_FILENAME)


def clip(text: str, limit: int) -> tuple[str, int | None]:
    """Keep the head (60%) and tail (40%) of an over-long text around a marker.

    Returns ``(text, orig_len)``; ``orig_len`` is None when nothing was cut. The marker
    states the original length, so a reader knows the record is partial and by how much.
    """
    n = len(text)
    if limit <= 0 or n <= limit:
        return text, None
    head = int(limit * _HEAD_SHARE)
    tail = limit - head
    omitted = n - head - tail
    marker = f"\n[... clipped: {n} characters originally, {omitted} omitted ...]\n"
    return text[:head] + marker + (text[-tail:] if tail else ""), n


# ---------------------------------------------------------------------------
# Message helpers
# ---------------------------------------------------------------------------

def _content_text(content: Any) -> str:
    """Text of a message's content: a string, or the text parts of a part list."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for p in content:
            if isinstance(p, str):
                parts.append(p)
            elif isinstance(p, dict) and isinstance(p.get("text"), str):
                parts.append(p["text"])
        return "\n".join(parts)
    return "" if content is None else str(content)


def _message_time(msg: dict[str, Any]) -> float | None:
    """The message's own timestamp, epoch seconds, when the host supplied one."""
    for key in ("timestamp", "created_at", "ts", "time"):
        val = msg.get(key)
        if val is None or isinstance(val, bool):
            continue
        if isinstance(val, int | float):
            v = float(val)
            return v / 1000.0 if v > 1e12 else v  # milliseconds
        if isinstance(val, str) and val.strip():
            s = val.strip()
            try:
                v = float(s)
                return v / 1000.0 if v > 1e12 else v
            except ValueError:
                pass
            try:
                dt = datetime.fromisoformat(s.replace("Z", "+00:00"))
            except ValueError:
                continue
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=UTC)
            return dt.timestamp()
    return None


def _tool_call_fields(call: Any) -> tuple[str, str, str]:
    """(id, name, command) of one OpenAI-style tool call. Command is unscrubbed."""
    if not isinstance(call, dict):
        return "", "", ""
    raw_fn = call.get("function")
    fn: dict[str, Any] = raw_fn if isinstance(raw_fn, dict) else {}
    name = str(fn.get("name") or call.get("name") or "")
    args = fn.get("arguments", call.get("arguments"))
    command = ""
    parsed: Any = args
    if isinstance(args, str):
        try:
            parsed = json.loads(args)
        except ValueError:
            parsed = args
    if isinstance(parsed, dict):
        cmd = parsed.get("command") or parsed.get("cmd")
        command = cmd if isinstance(cmd, str) else json.dumps(parsed, sort_keys=True, default=str)
    elif parsed is not None:
        command = str(parsed)
    return str(call.get("id") or ""), name, command


def _exit_code(content: str) -> int | None:
    """An exit code reported in a JSON tool result (``exit_code``/``returncode``)."""
    s = content.lstrip()
    if not s.startswith("{"):
        return None
    try:
        obj = json.loads(s)
    except ValueError:
        return None
    if not isinstance(obj, dict):
        return None
    for key in ("exit_code", "returncode", "exitCode", "status_code"):
        val = obj.get(key)
        if isinstance(val, int) and not isinstance(val, bool):
            return val
    return None


def _session_fact_key(session_id: str) -> str:
    """``session/<id>``, or ``session/<slug>-<hash>`` when the id is outside the key grammar.

    The engine's fact keys are ``[a-z0-9][a-z0-9._/-]{2,127}`` after lowercasing. Host
    session ids may hold capitals, colons or spaces; lowercasing alone would merge
    ``S1`` with ``s1``. The exact id is also kept in the manifest's metadata.
    """
    sid = session_id or "default"
    if _FACT_KEY_OK.match(sid):
        return f"session/{sid}"
    slug = _SLUG_BAD.sub("-", sid.lower()).strip("-._")[:80] or "s"
    digest = hashlib.sha256(sid.encode("utf-8")).hexdigest()[:12]
    return f"session/{slug}-{digest}"


def message_key(session_id: str, pos: int, msg: dict[str, Any]) -> str:
    """Idempotency key: the host's ``message_uid``, else a hash of (session, role,
    content).

    Without a uid, position is not an identity. A host that passes each turn as its
    own slice puts every user message at position 0 (0.35.0 keyed them all alike, so
    only a session's first exchange reached the ledger until session end), and the
    same message sits at another position in the full list passed at session end
    (keying by position and content re-captured it there). Session, role and content
    identify it the same way in every slice. Two identical messages from the same
    role in one session (two separate "yes" turns) share a key and keep one ledger
    record; only a uid can tell those apart. ``pos`` is kept in the signature for
    callers and is not part of the key.
    """
    uid = msg.get("message_uid")
    if isinstance(uid, str) and uid:
        return f"uid:{uid}"
    # Everything that makes one message differ from another of the same role: an
    # assistant turn that only calls a tool has empty content, so its tool calls
    # (and a tool result's call id) must be part of the identity.
    body = json.dumps(
        {k: msg.get(k) for k in ("content", "tool_calls", "tool_call_id", "name")},
        sort_keys=True, ensure_ascii=False, default=str,
    )
    digest = hashlib.sha256(body.encode("utf-8")).hexdigest()
    raw = f"{session_id}\x1f{msg.get('role')}\x1f{digest}"
    return "msg:" + hashlib.sha256(raw.encode("utf-8")).hexdigest()[:32]


@dataclass
class _Session:
    session_id: str
    manifest_rid: str | None = None
    seen: dict[str, str] = field(default_factory=dict)       # ikey -> rid
    seqs: dict[str, int] = field(default_factory=dict)       # ikey -> seq (#162 pointers)
    passed: set[str] = field(default_factory=set)            # ikeys decided without a write
    next_seq: int = 0
    calls: dict[str, tuple[str, str]] = field(default_factory=dict)  # call id -> (name, command)
    counts: dict[str, int] = field(default_factory=dict)
    first_user: str = ""
    last_assistant: str = ""
    started_at: float | None = None
    dirty: bool = False


@dataclass
class DerivedInput:
    """What the #164 seam sees: the whole scrubbed text, before clipping."""

    session_id: str
    role: str
    text: str
    metadata: dict[str, Any]


Note = Callable[[str, str, str], None]


class Ledger:
    """The conversation ledger on its own store. Thread-safe; all writes are serialised."""

    def __init__(
        self,
        client: Any,
        *,
        namespace: str,
        level: str,
        limits: dict[str, int] | None = None,
        scrub: Callable[[str], tuple[str, int]],
        span: Callable[[str], contextlib.AbstractContextManager[Any]] | None = None,
        discard: Note | None = None,
        path: str = "",
    ) -> None:
        if level not in ("conversation", "full"):
            raise ValueError(f"the ledger runs at 'conversation' or 'full', not {level!r}")
        self.client = client
        self.namespace = namespace
        self.level = level
        self.limits = dict(limits or parse_capture_limits(None))
        self.path = path
        self._scrub = scrub
        self._span = span or self._local_span
        self._discard = discard
        self._lock = threading.RLock()
        self._sessions: dict[str, _Session] = {}
        self.counts: dict[str, int] = {}
        # The engine's idempotency key needs the engine embedder; a python-side
        # embedder refuses it. Latched off at the first refusal.
        self._engine_keys = True
        # #164 seam: called with the whole scrubbed text of every message, before the
        # clip. Receipts and identifier mentions will hang off this; empty for now.
        self.derivers: list[Callable[[DerivedInput, str], None]] = []
        # #162 seam: called after forget_session with (session_id, forgotten rids), so
        # records derived from the session in the main store can be forgotten too.
        self.on_forget: list[Callable[[str, list[str]], None]] = []

    # -- counters ------------------------------------------------------------

    def _count(self, key: str, n: int = 1) -> None:
        self.counts[key] = self.counts.get(key, 0) + n

    @contextlib.contextmanager
    def _local_span(self, path: str) -> Iterator[Callable[..., None]]:
        done = {"v": False}

        def note(kind: str, why: str = "", resp: Any = None) -> None:
            if not done["v"]:
                done["v"] = True
                self._count(f"{path}|{kind}" + (f"|{why}" if why else ""))

        try:
            yield note
        finally:
            note("unknown", "unterminated")

    def _skip(self, path: str, reason: str) -> None:
        self._count(f"{path}|discarded|{reason}")
        if self._discard is not None:
            self._discard(path, "discarded", reason)

    # -- sessions ------------------------------------------------------------

    def _session(self, session_id: str) -> _Session:
        """In-process state for a session, loaded from the ledger the first time."""
        st = self._sessions.get(session_id)
        if st is not None:
            return st
        st = _Session(session_id=session_id)
        manifest = self._find_manifest(session_id)
        if manifest is not None:
            st.manifest_rid = manifest["rid"]
            md = manifest.get("metadata") or {}
            st.counts = {k: int(v) for k, v in (md.get("counts") or {}).items()
                         if isinstance(v, int | float)}
            st.first_user = str(md.get("first_user") or "")
            st.last_assistant = str(md.get("last_assistant") or "")
            st.started_at = manifest.get("created_at")
            max_seq = -1
            for rec in self._linked_turns(st.manifest_rid):
                rmd = rec.get("metadata") or {}
                ikey = rmd.get("ikey")
                seq = rmd.get("seq")
                if isinstance(ikey, str):
                    st.seen[ikey] = rec["rid"]
                    if isinstance(seq, int):
                        st.seqs[ikey] = seq
                if isinstance(seq, int):
                    max_seq = max(max_seq, seq)
            st.next_seq = max_seq + 1
        self._sessions[session_id] = st
        return st

    def _find_manifest(self, session_id: str) -> dict[str, Any] | None:
        heads = self.client.fact_key_heads(_session_fact_key(session_id), namespace=self.namespace)
        for rid in heads:
            rec = self.client.get_memory(rid)
            if rec and (rec.get("metadata") or {}).get("session_id") == session_id:
                return rec
        return None

    def _linked_turns(self, manifest_rid: str) -> list[dict[str, Any]]:
        links = self.client.linked_records(manifest_rid, link_type=_IN_SESSION, direction="inbound")
        out = []
        for link in links.get("links") or []:
            rec = self.client.get_memory(link["rid"])
            if rec and rec.get("text") is not None and rec.get("consolidation_status", "active") == "active":
                out.append(rec)
        return out

    def _ensure_manifest(self, st: _Session, first_ts: float | None) -> str:
        if st.manifest_rid:
            return st.manifest_rid
        started = first_ts if first_ts is not None else time.time()
        st.started_at = started
        with self._span("ledger.manifest") as note:
            resp = self.client.remember(
                f"Session {st.session_id}, started {_day(started)}",
                namespace=self.namespace,
                importance=0.3,
                domain="session",
                memory_type="semantic",
                metadata={
                    "kind": "session",
                    "fact_key": _session_fact_key(st.session_id),
                    "session_id": st.session_id,
                    "temporal_kind": "observation",
                    "confidence_basis": "observation",
                },
                source="system",
                certainty=0.9,
                created_at=first_ts,
            )
            note("persisted")
        st.manifest_rid = resp["rid"]
        return st.manifest_rid

    # -- capture -------------------------------------------------------------

    def capture(
        self, session_id: str, messages: list[dict[str, Any]] | None, *,
        guard: Callable[[], bool] | None = None,
    ) -> int:
        """Write every message of the slice not yet in the ledger. Returns records written."""
        if not messages:
            return 0
        written = 0
        with self._lock:
            st = self._session(session_id)
            for pos, msg in enumerate(messages):
                if not isinstance(msg, dict):
                    continue
                role = msg.get("role")
                if role == "assistant":
                    for call in msg.get("tool_calls") or []:
                        cid, name, command = _tool_call_fields(call)
                        if cid:
                            st.calls[cid] = (name, command)
                if role not in ("user", "assistant", "tool"):
                    continue
                ikey = message_key(session_id, pos, msg)
                if ikey in st.seen or ikey in st.passed:
                    continue
                if guard is not None and not guard():
                    break
                if role == "tool" and self.level != "full":
                    # Not stored raw at `conversation`; receipts and mentions (#164)
                    # will be extracted from it here once they exist.
                    st.passed.add(ikey)
                    st.counts["tool_skipped"] = st.counts.get("tool_skipped", 0) + 1
                    st.dirty = True
                    self._skip("ledger.tool", "conversation-level")
                    continue
                if self._write_message(st, pos, msg, role, ikey):
                    written += 1
        return written

    def _render(self, st: _Session, msg: dict[str, Any], role: str) -> tuple[str, dict[str, Any]]:
        """Unscrubbed text and the role-specific metadata of one message."""
        text = _content_text(msg.get("content"))
        extra: dict[str, Any] = {}
        if role == "assistant" and msg.get("tool_calls"):
            calls, lines = [], []
            for call in msg.get("tool_calls") or []:
                cid, name, command = _tool_call_fields(call)
                calls.append({"id": cid, "name": name})
                lines.append(f"[tool call: {name}] {command}".rstrip())
            extra["tool_calls"] = calls
            text = "\n".join([text, *lines]) if text.strip() else "\n".join(lines)
        elif role == "tool":
            cid = str(msg.get("tool_call_id") or "")
            name, command = st.calls.get(cid, ("", ""))
            extra["tool"] = {
                "name": name or str(msg.get("name") or ""),
                "command": command,
                "exit_code": _exit_code(text),
                "call_id": cid,
            }
        return text, extra

    def _write_message(self, st: _Session, pos: int, msg: dict[str, Any], role: str, ikey: str) -> bool:
        path = f"ledger.{role}"
        raw, extra = self._render(st, msg, role)
        if not raw.strip():
            st.passed.add(ikey)
            self._skip(path, "empty")
            return False
        uid = msg.get("message_uid")
        meta: dict[str, Any] = {
            "kind": "turn",
            "session_id": st.session_id,
            "pos": pos,
            "role": role,
            "ikey": ikey,
            **({"message_uid": uid} if isinstance(uid, str) and uid else {}),
        }
        return self._write(st, path, role, raw, meta, extra, ikey, _message_time(msg))

    def _write(
        self, st: _Session, path: str, role: str, raw: str, meta: dict[str, Any],
        extra: dict[str, Any], ikey: str, ts: float | None,
    ) -> bool:
        """scrub -> derive -> clip -> write. True when a record now exists for ``ikey``."""
        with self._span(path) as note:
            # 1. Scrub the whole text first, and the command kept in metadata.
            try:
                clean, redactions = self._scrub(raw)
                tool = extra.get("tool")
                if tool and tool.get("command"):
                    cmd, n = self._scrub(tool["command"])
                    tool["command"] = cmd[:_COMMAND_MAX]
                    redactions += n
            except ScrubError as e:
                # Fail closed: nothing of this message is written. Deterministic, so
                # it is not retried on every turn either.
                st.passed.add(ikey)
                st.counts["scrub_errors"] = st.counts.get("scrub_errors", 0) + 1
                st.dirty = True
                note("failed", "scrub-error")
                logger.warning("YantrikDB %s write skipped, nothing stored: %s", path, e)
                return False
            meta.update(extra)
            meta["redactions"] = redactions
            # 2. #164 seam: receipts and mentions read the whole scrubbed text. A
            # receipt is written into this store with a `derived_from` link to the
            # turn it came from; that turn's rid is ``seen[ikey]`` once step 4 ran.
            for derive in self.derivers:
                try:
                    derive(DerivedInput(st.session_id, role, clean, dict(meta)), ikey)
                except Exception as e:  # noqa: BLE001 - a deriver never blocks the raw record
                    logger.debug("YantrikDB ledger deriver failed: %s", e)
            # 3. Clip.
            text, orig_len = clip(clean, self.limits.get(role, self.limits["assistant"]))
            if orig_len is not None:
                meta["clipped"] = {"orig_len": orig_len}
            # 4. Write, then link to the session manifest.
            try:
                manifest = self._ensure_manifest(st, ts)
                meta["seq"] = st.next_seq
                prov = _PROVENANCE.get(role, _PROVENANCE["assistant"])
                meta.setdefault("temporal_kind", "observation")
                meta["confidence_basis"] = prov["confidence_basis"]
                resp = self._remember(text, meta, prov, ts, f"{st.session_id}\x1f{ikey}")
                rid = resp.get("rid")
                if not rid:
                    note("failed", "no-rid")
                    return False
                self.client.link(rid, manifest, _IN_SESSION)
            except YantrikDBClientError as e:
                note("failed", "client")
                logger.debug("YantrikDB %s write rejected: %s", path, e)
                return False
            except YantrikDBError as e:
                note("unknown", "error")
                logger.debug("YantrikDB %s write failed: %s", path, e)
                return False
            st.seen[ikey] = rid
            st.seqs[ikey] = meta["seq"]
            st.next_seq += 1
            st.dirty = True
            c = st.counts
            c["stored"] = c.get("stored", 0) + 1
            c[role] = c.get(role, 0) + 1
            c["redactions"] = c.get("redactions", 0) + redactions
            if orig_len is not None:
                c["clipped"] = c.get("clipped", 0) + 1
            if role == "user" and not st.first_user:
                st.first_user = _snippet(clean)
            elif role == "assistant" and clean.strip():
                st.last_assistant = _snippet(clean)
            note("persisted", "conflict" if resp.get("idempotency_conflict") else "")
            return True

    def _remember(
        self, text: str, meta: dict[str, Any], prov: dict[str, Any], ts: float | None, key_src: str,
    ) -> dict[str, Any]:
        kwargs: dict[str, Any] = {
            "namespace": self.namespace,
            "importance": 0.5,
            "domain": "turn",
            "memory_type": "episodic",
            "metadata": meta,
            "source": prov["source"],
            "certainty": prov["certainty"],
            "created_at": ts,
        }
        if self._engine_keys:
            key = "ledger:" + hashlib.sha256(key_src.encode("utf-8")).hexdigest()[:40]
            try:
                return dict(self.client.remember(text, idempotency_key=key, **kwargs))
            except YantrikDBClientError as e:
                if "idempotency keys" not in str(e):
                    raise
                # A python-side embedder cannot key writes. The in-process seen set
                # (loaded from the manifest) still makes replays write nothing.
                self._engine_keys = False
                logger.info("YantrikDB ledger: engine idempotency keys unavailable (%s)", e)
        return dict(self.client.remember(text, **kwargs))

    # -- hooks ---------------------------------------------------------------

    def reconcile(
        self, session_id: str, messages: list[dict[str, Any]] | None, *,
        reason: str = "reconcile", finalize: bool = False,
    ) -> int:
        """Write whatever the per-turn path missed, then update the manifest.

        ``reason="compress"`` stamps ``compressed_at_seq``; ``finalize`` stamps the
        session's end and rewrites the manifest digest.
        """
        with self._lock:
            written = self.capture(session_id, messages)
            st = self._session(session_id)
            if st.manifest_rid is None:
                return written
            merge: dict[str, Any] = {
                "counts": dict(st.counts),
                "first_user": st.first_user,
                "last_assistant": st.last_assistant,
                "last_seq": st.next_seq - 1,
            }
            if reason == "compress":
                merge["compressed_at_seq"] = st.next_seq - 1
            if finalize:
                merge["finalized_at"] = time.time()
            if not (st.dirty or finalize or reason == "compress"):
                return written
            with self._span("ledger.manifest") as note:
                try:
                    self.client.correct(
                        st.manifest_rid, f"ledger {reason}",
                        new_text=self._digest(st) if finalize else None,
                        metadata_merge=merge,
                    )
                    st.dirty = False
                    note("persisted")
                except YantrikDBError as e:
                    note("unknown", "error")
                    logger.debug("YantrikDB ledger manifest update failed: %s", e)
            return written

    @staticmethod
    def delegation_key(
        session_id: str, task: str, result: str, *,
        child_session_id: str = "", child_message_uid: str = "",
    ) -> str:
        """The idempotency key of a ``delegate`` record (for :meth:`source`)."""
        if child_message_uid:
            return f"uid:{child_message_uid}"
        raw = f"Delegated task: {task}\nResult: {result}"
        h = hashlib.sha256(f"{session_id}\x1f{child_session_id}\x1f{raw}".encode()).hexdigest()
        return "delegate:" + h[:32]

    def record_delegation(
        self, session_id: str, task: str, result: str, *,
        child_session_id: str = "", child_message_uid: str = "",
    ) -> bool:
        """One ``delegate`` record for a sub-agent's task and result."""
        raw = f"Delegated task: {task}\nResult: {result}"
        ikey = self.delegation_key(
            session_id, task, result,
            child_session_id=child_session_id, child_message_uid=child_message_uid,
        )
        with self._lock:
            st = self._session(session_id)
            if ikey in st.seen or ikey in st.passed:
                return False
            meta: dict[str, Any] = {
                "kind": "turn",
                "session_id": session_id,
                "role": "delegate",
                "ikey": ikey,
                "child_session_id": child_session_id,
                **({"child_message_uid": child_message_uid} if child_message_uid else {}),
            }
            return self._write(st, "ledger.delegate", "delegate", raw, meta, {}, ikey, None)

    # -- read / forget -------------------------------------------------------

    def source(self, session_id: str, ikey: str) -> dict[str, Any] | None:
        """``{session_id, seq, rid}`` of the record written for ``ikey``, or None (#162).

        Exact: the key a message was captured under, never a search.
        """
        with self._lock:
            st = self._session(session_id)
            rid = st.seen.get(ikey)
            if not rid:
                return None
            return {"session_id": session_id, "seq": st.seqs.get(ikey), "rid": rid}

    @staticmethod
    def last_key(session_id: str, messages: list[dict[str, Any]], role: str) -> str | None:
        """The key :meth:`capture` gives the last ``role`` message of this slice, or None."""
        for pos in range(len(messages) - 1, -1, -1):
            msg = messages[pos]
            if isinstance(msg, dict) and msg.get("role") == role:
                return message_key(session_id, pos, msg)
        return None

    def get_turn(self, rid: str) -> dict[str, Any] | None:
        """One turn record by rid, while it is active (#162 resolution); else None."""
        try:
            rec = self.client.get_memory(rid)
        except YantrikDBError as e:
            logger.debug("YantrikDB ledger get_turn(%s) failed: %s", rid, e)
            return None
        if not rec or rec.get("text") is None or rec.get("consolidation_status", "active") != "active":
            return None
        if (rec.get("metadata") or {}).get("kind") != "turn":
            return None
        return dict(rec)

    def manifest(self, session_id: str) -> dict[str, Any] | None:
        """The session's manifest record (found by its fact key), or None."""
        return self._find_manifest(session_id)

    def session_turns(self, session_id: str) -> list[dict[str, Any]]:
        """The session's records in order (by ``seq``), read back through the manifest."""
        manifest = self._find_manifest(session_id)
        if manifest is None:
            return []
        turns = self._linked_turns(manifest["rid"])
        return sorted(turns, key=lambda r: ((r.get("metadata") or {}).get("seq", 0), r["rid"]))

    def recall(self, query: str, *, top_k: int = 10, skip_reinforce: bool = False) -> dict[str, Any]:
        """Ranked turns from the ledger (``domain="turn"``; manifests excluded)."""
        return dict(self.client.recall(
            query, namespace=self.namespace, top_k=top_k, domain="turn",
            skip_reinforce=skip_reinforce,
        ))

    def forget_session(self, session_id: str) -> dict[str, Any]:
        """Forget every record of a session and its manifest, then tell ``on_forget``.

        Keys already seen stay remembered in this process, so the messages still in the
        host's transcript are not captured again on the next turn.
        """
        with self._lock:
            st = self._session(session_id)
            forgotten: list[str] = []
            heads = self.client.fact_key_heads(_session_fact_key(session_id), namespace=self.namespace)
            for man in heads:
                rec = self.client.get_memory(man)
                if not rec or (rec.get("metadata") or {}).get("session_id") != session_id:
                    continue
                links = self.client.linked_records(man, link_type=_IN_SESSION, direction="inbound")
                for link in links.get("links") or []:
                    if self.client.forget(link["rid"]).get("found"):
                        forgotten.append(link["rid"])
                if self.client.forget(man).get("found"):
                    forgotten.append(man)
            st.passed.update(st.seen)
            st.seen.clear()
            st.seqs.clear()
            st.manifest_rid = None
            st.next_seq = 0
            st.counts = {}
            st.first_user = st.last_assistant = ""
            st.dirty = False
            self._count("ledger.forget_session|records", len(forgotten))
        for hook in list(self.on_forget):
            try:
                hook(session_id, list(forgotten))
            except Exception as e:  # noqa: BLE001 - one hook must not block another
                logger.warning("YantrikDB forget_session hook failed: %s", e)
        return {"session_id": session_id, "forgotten": len(forgotten), "rids": forgotten}

    # -- digest --------------------------------------------------------------

    def _digest(self, st: _Session) -> str:
        c = st.counts
        parts = [
            f"Session {st.session_id}, {_day(st.started_at)}",
            f"{c.get('stored', 0)} messages ({c.get('user', 0)} user, "
            f"{c.get('assistant', 0)} assistant, {c.get('tool', 0)} tool)",
        ]
        if st.first_user:
            parts.append(f"first user: {st.first_user}")
        if st.last_assistant:
            parts.append(f"last assistant: {st.last_assistant}")
        return " | ".join(parts)

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                "level": self.level,
                "path": self.path,
                "limits": dict(self.limits),
                "sessions_open": len(self._sessions),
                "counts": dict(sorted(self.counts.items())),
            }


def _snippet(text: str) -> str:
    one = " ".join(text.split())
    return one[:_DIGEST_SNIPPET]


def _day(ts: float | None) -> str:
    if ts is None:
        return "date unknown"
    return datetime.fromtimestamp(float(ts), tz=UTC).strftime("%Y-%m-%d")


__all__ = [
    "CAPTURE_LEVELS",
    "DEFAULT_CAPTURE",
    "DEFAULT_CAPTURE_LIMITS",
    "DEFAULT_CAPTURE_LIMITS_TEXT",
    "DEFAULT_LEDGER_FILENAME",
    "DerivedInput",
    "Ledger",
    "clip",
    "default_ledger_path",
    "message_key",
    "parse_capture",
    "parse_capture_limits",
]
