"""In-process YantrikDB backend via the bundled embedded engine.

Mirrors ``YantrikDBClient``'s 8-method surface so the provider can use
either backend interchangeably. The embedded path uses ``yantrikdb >=
0.7.4`` which ships a default Rust-native embedder (potion-base-2M,
~8 MB, dim=64) — users get semantic recall via ``pip install`` alone:
no separate server, no token, no GPU, no network.

Lifecycle / threading model (per yantrikdb-core guidance):
- Construct ONCE at plugin init. ``YantrikDB.with_default(...)`` opens
  SQLite, spawns internal materializer + compactor threads, and lazy-
  loads the bundled model on first encode (~tens of ms cold).
- The pyo3 wrapper holds ``Arc<YantrikDB>`` internally; concurrent
  ``record_text`` / ``recall_text`` calls from any thread are safe.
- ``set_embedder_named()`` (v0.7.5+) requires exclusive Arc access —
  call it once right after construction, before any other code takes
  a ref to the handle.
- Don't call ``close()`` unless tearing down the plugin entirely;
  let the GC handle the last drop.
"""

from __future__ import annotations

import glob
import logging
import os
import re
import sys
import threading
from pathlib import Path
from typing import Any, Literal

from . import (
    embedders as _embedders_mod,  # noqa: F401 — register submodule for test patching; heavy deps inside the loader classes remain lazy
)
from . import reranker
from .client import (
    YantrikDBClientError,
    YantrikDBConfig,
    YantrikDBError,
    YantrikDBServerError,
    YantrikDBTransientError,
    check_resolve_strategy,
    truncate_text,
    unreadable_record,
)

logger = logging.getLogger(__name__)


# Engine 0.10+ typed exceptions, identified by CLASS NAME + engine module —
# never by message text (the ecosystem contract), and deliberately WITHOUT
# ``import yantrikdb`` (this plugin package is also named ``yantrikdb``; a
# stray import in a test/CI env with no installed engine would load a second
# copy of the plugin and duplicate the exception classes). We only ever see
# these instances via ``self._db`` calls against a real engine, so name+module
# identification is exact and side-effect-free.
_TRANSIENT_EXC_NAMES = frozenset({
    "Backpressure", "RecallContended",
    "CorrectionDeferredDuringReembed", "BatchDeferredDuringReembed",
})
_CALLER_EXC_NAMES = frozenset({
    "IdempotencyConflict", "InvalidIdempotencyKey", "ProvenanceInconsistent",
})
_RID_RE = re.compile(r"[0-9a-f]{8}-[0-9a-f-]{20,}")


def _is_engine_exc(exc: Exception, names: frozenset[str]) -> bool:
    cls = type(exc)
    return (
        cls.__name__ in names
        and cls.__module__.split(".")[0] == "yantrikdb"
    )


def _idempotency_conflict_rid(exc: Exception) -> str | None:
    """If ``exc`` is the engine's IdempotencyConflict, return the existing rid
    it carries (attribute, then message). ``None`` when not a conflict."""
    if not _is_engine_exc(exc, frozenset({"IdempotencyConflict"})):
        return None
    for attr in ("existing_rid", "rid", "original_rid"):
        val = getattr(exc, attr, None)
        if val:
            return str(val)
    m = _RID_RE.search(str(exc))
    return m.group(0) if m else ""


def _is_key_capability_refusal(exc: Exception) -> bool:
    """True when a key was rejected because this backend can't honor it: the
    engine's typed ``InvalidIdempotencyKey``, or a bare ``ValueError`` from the
    python-fallback-embedder wrapper (host-capability refusal)."""
    if _is_engine_exc(exc, frozenset({"InvalidIdempotencyKey"})):
        return True
    return isinstance(exc, ValueError)


def _map_engine_error(operation: str, exc: Exception) -> YantrikDBError:
    """Map embedded-engine exceptions into the plugin's error taxonomy."""
    if isinstance(exc, YantrikDBError):
        return exc
    # Engine 0.10+ typed exceptions — branch on type (name+module), not text.
    if _is_engine_exc(exc, _TRANSIENT_EXC_NAMES):
        return YantrikDBTransientError(f"{operation} failed: {exc}")
    if _is_engine_exc(exc, _CALLER_EXC_NAMES):
        return YantrikDBClientError(f"{operation} failed: {exc}")
    msg = str(exc)
    lowered = msg.lower()
    if (
        "queue full" in lowered
        or "retry after" in lowered
        or "database is locked" in lowered
        or "database locked" in lowered
        or "busy" in lowered
        or "timeout" in lowered
    ):
        return YantrikDBTransientError(f"{operation} failed transiently: {msg}")
    if "invalid" in lowered or "bad rid" in lowered or "not found" in lowered:
        return YantrikDBClientError(f"{operation} failed: {msg}")
    return YantrikDBServerError(f"{operation} failed: {msg}")


# ---------------------------------------------------------------------------
# Skill schema validation (v0.3.0+)
#
# Reproduces yantrikdb-server's wrapper-layer checks client-side so the
# plugin can write skills in embedded mode (no server in front) without
# corrupting the shared `skill_substrate` convention. Rules per
# yantrikdb-server's RFC 022 / saga decision 2026-05-01:
#
#   skill_id     ^[a-z][a-z0-9_]*(\.[a-z0-9_]+)+$  length 4..200
#   body         length 50..5000
#   applies_to   non-empty list (<=10), each ^[a-z][a-z0-9_]*$
#   skill_type   {procedure, reference, lesson, pattern, rule}
#
# The applies_to entry regex is LOAD-BEARING per yantrikdb-server's
# May-9 review — anyone naturally writing "applies-to"-style hyphenated
# tags would corrupt the substrate convention. Hyphens MUST be rejected.
# ---------------------------------------------------------------------------

_SKILL_ID_RE = re.compile(r"^[a-z][a-z0-9_]*(\.[a-z0-9_]+)+$")
_APPLIES_TO_RE = re.compile(r"^[a-z][a-z0-9_]*$")
_SKILL_TYPES = frozenset({"procedure", "reference", "lesson", "pattern", "rule"})

_SKILL_BODY_MIN = 50
_SKILL_BODY_MAX = 5000
_SKILL_ID_MIN = 4
_SKILL_ID_MAX = 200
_APPLIES_TO_MAX = 10

SKILL_NAMESPACE = "skill_substrate"
OUTCOME_NAMESPACE = "outcome_substrate"


def validate_skill_define_args(
    skill_id: str,
    body: str,
    skill_type: str,
    applies_to: list[str],
) -> None:
    """Raise ``YantrikDBClientError`` if any field violates the wrapper schema.

    Mirrors yantrikdb-server's `/v1/skills/define` validation. Errors are
    surfaced as 4xx-equivalents (don't trip the breaker; they're
    deterministic caller mistakes).
    """
    # skill_id
    if not isinstance(skill_id, str):
        raise YantrikDBClientError("skill_id must be a string")
    if not (_SKILL_ID_MIN <= len(skill_id) <= _SKILL_ID_MAX):
        raise YantrikDBClientError(
            f"skill_id length must be {_SKILL_ID_MIN}..{_SKILL_ID_MAX} chars; got {len(skill_id)}"
        )
    if not _SKILL_ID_RE.fullmatch(skill_id):
        raise YantrikDBClientError(
            f"skill_id {skill_id!r} must match {_SKILL_ID_RE.pattern} "
            "(lowercase, dot-separated segments; e.g. 'workflow.git.commit_clean')"
        )

    # body
    if not isinstance(body, str):
        raise YantrikDBClientError("body must be a string")
    if not (_SKILL_BODY_MIN <= len(body) <= _SKILL_BODY_MAX):
        raise YantrikDBClientError(
            f"body length must be {_SKILL_BODY_MIN}..{_SKILL_BODY_MAX} chars; got {len(body)}"
        )

    # skill_type
    if skill_type not in _SKILL_TYPES:
        raise YantrikDBClientError(
            f"skill_type {skill_type!r} not in {sorted(_SKILL_TYPES)}"
        )

    # applies_to — load-bearing regex (hyphen-vs-underscore drift)
    if not isinstance(applies_to, list) or not applies_to:
        raise YantrikDBClientError(
            "applies_to must be a non-empty list of identifiers"
        )
    if len(applies_to) > _APPLIES_TO_MAX:
        raise YantrikDBClientError(
            f"applies_to may contain at most {_APPLIES_TO_MAX} entries; got {len(applies_to)}"
        )
    for entry in applies_to:
        if not isinstance(entry, str) or not _APPLIES_TO_RE.fullmatch(entry):
            raise YantrikDBClientError(
                f"applies_to entry {entry!r} must match {_APPLIES_TO_RE.pattern} "
                "(lowercase + digits + underscores ONLY — no hyphens, no dots, no spaces)"
            )


def _default_db_path() -> str:
    """Resolve where to put the SQLite file when YANTRIKDB_DB_PATH is empty.

    Prefer ``$HERMES_HOME/yantrikdb-memory.db`` if Hermes is importable,
    fall back to ``~/.yantrikdb-hermes-memory.db`` for standalone use.
    """
    try:
        from hermes_constants import get_hermes_home  # type: ignore

        return str(get_hermes_home() / "yantrikdb-memory.db")
    except ImportError:
        return str(Path.home() / ".yantrikdb-hermes-memory.db")


_ENGINE_EXT_SUFFIXES = (".so", ".pyd", ".dylib")


def find_engine_ext_path() -> str | None:
    """Absolute path to the engine's ``_yantrikdb_rust`` compiled extension,
    resolved WITHOUT importing the shadowed ``yantrikdb`` name (issue #50).

    ``None`` when the engine distribution is not installed. The engine's PyPI
    distribution is named ``yantrikdb``; this plugin's is
    ``yantrikdb-hermes-plugin`` — so ``importlib.metadata`` disambiguates them
    even though both expose a top-level package literally named ``yantrikdb``.
    """
    from importlib import metadata as _ilm

    # Preferred: read the engine distribution's own file list (no import, so
    # the plugin's shadowing ``yantrikdb`` package can't interfere).
    try:
        dist = _ilm.distribution("yantrikdb")
    except _ilm.PackageNotFoundError:
        dist = None
    if dist is not None:
        for f in (dist.files or []):
            name = os.path.basename(str(f))
            if name.startswith("_yantrikdb_rust") and name.endswith(
                _ENGINE_EXT_SUFFIXES,
            ):
                located = os.path.abspath(str(dist.locate_file(f)))
                if os.path.exists(located):
                    return located

    # Fallback: scan ``sys.path`` for a ``yantrikdb`` package dir that carries
    # the extension and is NOT this plugin's own directory (the shadow).
    our_dir = os.path.dirname(os.path.abspath(__file__))
    for entry in sys.path:
        try:
            cand = os.path.join(entry or ".", "yantrikdb")
            if not os.path.isdir(cand) or os.path.abspath(cand) == our_dir:
                continue
            for suf in _ENGINE_EXT_SUFFIXES:
                hits = glob.glob(os.path.join(cand, "_yantrikdb_rust*" + suf))
                if hits:
                    return os.path.abspath(hits[0])
        except OSError:
            continue
    return None


def engine_supports_consolidation_namespace() -> bool:
    """True when the installed engine's think() accepts ``consolidation_namespace``.

    Engine 0.32.0 added the key (``crates/yantrikdb-python/src/py_engine/
    cognition.rs``, its KNOWN list); engines before that reject unknown think()
    config keys since 0.15.0, so sending it on an older engine turns every
    maintenance pass into a hard failure. The version is read from the engine
    distribution's metadata — not by importing ``yantrikdb``, which this plugin
    package also shadows. Unknown or unparseable means unsupported: a scoped
    merge must never silently become a store-wide one.
    """
    try:
        from importlib import metadata as _ilm

        raw = _ilm.version("yantrikdb")
    except Exception:
        return False
    parts: list[int] = []
    for chunk in str(raw).split("."):
        digits = "".join(ch for ch in chunk if ch.isdigit())
        if not digits:
            break
        parts.append(int(digits))
    return tuple(parts) >= (0, 32)


def _with_default_provenance(metadata: Any, *, temporal_kind: str = "observation",
                             basis: str = "asserted", author: str | None = None,
                             mechanism: str | None = None) -> Any:
    """Give every write from this plugin a provenance claim (DD-01, 2026-11-21).

    Four independent axes, deliberately not collapsed:
      * ``author``     — who said it (user / assistant / subagent / system)
      * ``source``     — the write mechanism (user_turn / extracted / hermes_delegation)
      * ``confidence_basis`` — what the claim rests on (asserted / verification / inference)
      * engine ``certainty`` — how sure; NOT set here, it stays an explicit call-site decision.

    Records written before this cut stay unmarked **on purpose**: their origin is
    not knowable, and inventing one afterwards would be worse than the gap.
    """
    if metadata is not None and not isinstance(metadata, dict):
        # Not ours to interpret; leave an input we do not understand alone
        # rather than reshaping it. `None` is the normal case and must not
        # take this branch — a payload-free write still gets a claim.
        return metadata
    meta = dict(metadata or {})
    if author is not None:
        meta["author"] = author          # overwrite: the caller knows the actor
    if mechanism is not None:
        meta["source"] = mechanism       # mechanism, not the actor
    meta.setdefault("temporal_kind", temporal_kind)
    meta.setdefault("confidence_basis", basis)
    return meta


def load_engine_yantrikdb_class() -> Any:
    """Return the engine's ``YantrikDB`` class, resilient to the package-name
    collision of issue #50.

    This plugin package is itself named ``yantrikdb`` (to match ``plugin.yaml``
    ``name: yantrikdb`` and the ``hermes plugins install`` layout). When the
    plugin directory is ahead of the installed engine on ``sys.path`` — the
    ``hermes plugins install`` path, or any run from a source checkout — a plain
    ``from yantrikdb._yantrikdb_rust import YantrikDB`` resolves against THIS
    package (which has no ``_yantrikdb_rust``) and raises ``ImportError``, even
    though the real engine is installed and importable on its own. We recover by
    loading the engine's compiled extension directly from its installed
    distribution, and cache it so later plain imports resolve the engine too.
    """
    # Fast path — correct whenever the engine wins name resolution: the
    # pip-installed plugin imports as ``yantrikdb_hermes_plugin`` (no clash), or
    # the engine simply sits first on ``sys.path``.
    try:
        from yantrikdb._yantrikdb_rust import YantrikDB  # type: ignore
        return YantrikDB
    except ImportError:
        pass

    # Collision (or genuinely-missing) path.
    import importlib.util as _ilu

    ext_path = find_engine_ext_path()
    if ext_path is None:
        raise YantrikDBError(
            "embedded mode requires the `yantrikdb` engine, which is not "
            "installed in this environment. Install it with: "
            "pip install --upgrade yantrikdb",
        )

    try:
        spec = _ilu.spec_from_file_location("yantrikdb._yantrikdb_rust", ext_path)
        if spec is None or spec.loader is None:
            raise ImportError(f"no import spec for {ext_path}")
        module = _ilu.module_from_spec(spec)
        spec.loader.exec_module(module)
    except Exception as e:  # noqa: BLE001 — re-raised as a truthful engine error
        raise YantrikDBError(
            "the `yantrikdb` engine is installed but this plugin package "
            f"(also named `yantrikdb`) is shadowing it on sys.path, and the "
            f"engine's native extension at {ext_path} could not be loaded "
            f"directly: {e}. Installing the plugin via "
            "`pip install yantrikdb-hermes-plugin` (which imports as "
            "`yantrikdb_hermes_plugin`) avoids the collision entirely. "
            "See https://github.com/yantrikos/yantrikdb-hermes-plugin/issues/50",
        ) from e

    # Cache the loaded extension so subsequent plain imports (e.g. the
    # availability probe) resolve the engine despite the shadowing package.
    try:
        sys.modules.setdefault("yantrikdb._yantrikdb_rust", module)
        shadow = sys.modules.get("yantrikdb")
        if shadow is not None and not hasattr(shadow, "_yantrikdb_rust"):
            shadow._yantrikdb_rust = module  # type: ignore[attr-defined]
    except Exception:  # noqa: BLE001 — caching is best-effort, never fatal
        pass

    try:
        return module.YantrikDB
    except AttributeError as e:
        raise YantrikDBError(
            "the loaded `yantrikdb` native extension exposes no `YantrikDB` "
            "class; the installed engine may be too old (need >= 0.7.4).",
        ) from e


# ---------------------------------------------------------------------------
# Process-global engine cache (v0.9.3)
#
# Hermes constructs a memory provider per agent/session, and every one of them
# resolves to the SAME database ($HERMES_HOME/yantrikdb-memory.db unless
# YANTRIKDB_DB_PATH says otherwise). Before this cache each provider opened its
# own engine over that same file, and each engine spawns its own materializer
# workers + compactor — so a host running N agents paid N times for background
# work on one database, and those workers poll whether or not anything is
# happening.
#
# Measured on a 32-logical-CPU box, 4,000 records, idle (no requests):
#   1 shared engine :  52 OS threads,  3.7% of the machine
#   6 engines       : 135 OS threads, 15.3% of the machine   (4.13x)
#
# Engines are keyed by database path + the full embedder selection, because the
# embedder determines vector dimensionality — two configs that disagree must
# never share one handle. Entries are intentionally never evicted: they mirror
# process lifetime, exactly like the pre-cache behaviour where each provider
# held its engine until interpreter shutdown.
# ---------------------------------------------------------------------------

_ENGINE_CACHE: dict[tuple[Any, ...], Any] = {}
_ENGINE_CACHE_LOCK = threading.Lock()


def _engine_cache_key(db_path: str, config: YantrikDBConfig) -> tuple[Any, ...]:
    """Identity of an engine handle: same key ⇒ safe to share."""
    return (
        os.path.abspath(db_path),
        (config.embedder_class or "").strip(),
        (config.embedder_model2vec or "").strip(),
        (config.embedder_huggingface or "").strip(),
        (config.embedder_name or "").strip(),
        int(config.embedding_dim or 0),
    )


def reset_engine_cache() -> None:
    """Drop all cached engines (tests; not part of the provider surface)."""
    with _ENGINE_CACHE_LOCK:
        _ENGINE_CACHE.clear()
        _QUICKCHECK_VERDICTS.clear()


# ---------------------------------------------------------------------------
# quick_check at open
#
# A store can be damaged outside the engine's control. The shape that
# produced this guard: an outside VACUUM rebuilt a live store under its
# engine holders, a stale holder committed the pre-VACUUM page 1 into the
# rebuilt file, and the damage surfaced only when a fresh reader walked
# into it, while other holders kept writing into the broken file. The
# embedded path ran no integrity check at open, so a damaged store was
# trusted silently.
#
# __init__ runs PRAGMA quick_check once per process per store, before the
# engine cache is consulted and before any engine is constructed. The
# check runs in a short-lived subprocess with a read-only URI open, never
# an in-process stdlib connection (a second SQLite library inside the
# engine's process is a taint, and its close can unlink the store's
# -wal/-shm files). The verdict is cached per store path for the process
# lifetime, so later clients for the same store pay a dict lookup.
#
# The verdict has three states, because a failed probe and a failed
# quick_check are different facts:
#
#   ok         quick_check ran and every row read "ok". A store that
#              does not exist yet also lands here: there is nothing to
#              check, and the engine creates it fresh.
#   damaged    quick_check ran and reported damage, either as a non-"ok"
#              row or by raising sqlite3.DatabaseError ("database disk
#              image is malformed", "file is not a database"). Real
#              corruption usually takes the second shape, which is why
#              the probe classifies it inside the subprocess instead of
#              letting it look like a subprocess failure.
#   unchecked  the probe could not produce a verdict at all: it timed
#              out, the subprocess would not start, sys.executable is not
#              a Python interpreter, SQLite could not open the file
#              (OperationalError, for example permissions or a lock), or
#              the output did not parse.
#
# A damaged verdict refuses the open outright, and that refusal is the
# whole guard. Engine open is not a read: it runs the schema migration
# chain plus migrate_oplog_payload_encryption() and
# migrate_plaintext_memory_rows(), and when those find rows to fix they
# rewrite them and then run VACUUM and wal_checkpoint(TRUNCATE). Recall
# is not a read either, since the engine reinforces every hit unless
# skip_reinforce is set, and recall_as_of takes no switch to ask it not
# to. Because no client instance survives a damaged store, neither path needs a
# per-method guard, and a mutating method added later cannot forget one.
# The cost is real and worth naming: reads through this plugin are
# unavailable too, until a human repairs or restores the store.
#
# An unchecked verdict does the opposite. It logs loudly that integrity
# was not checked, then the open proceeds and writes stay allowed. A
# broken interpreter or a slow disk must not make the agent read-only,
# let alone dead, for the life of the process on a store that may be
# perfectly healthy.
#
# There is NO automatic restore in either case. An outside rewrite
# landing on a held store is exactly the shape that caused the
# corruption this guard exists to catch.
# ---------------------------------------------------------------------------

_QuickCheckStatus = Literal["ok", "damaged", "unchecked"]

_QUICKCHECK_VERDICTS: dict[str, tuple[_QuickCheckStatus, str]] = {}
_QUICKCHECK_TIMEOUT_S = 180


class YantrikDBStoreIntegrityError(YantrikDBServerError):
    """The store failed PRAGMA quick_check at open, so the open is refused."""


def _run_quickcheck_subprocess(db_path: str) -> tuple[_QuickCheckStatus, str]:
    """PRAGMA quick_check against db_path in a short-lived subprocess.

    Returns the tri-state verdict plus a short human-readable detail. Only
    evidence from SQLite itself can produce "damaged"; everything that
    stopped the probe from asking SQLite is "unchecked".
    """
    import subprocess

    # mmap is what makes this affordable at open. Without it SQLite
    # walks the btrees a 4 KiB read at a time through a 2 MB page cache,
    # and a cold 100 MB store took 12 to 51 s on a shared virtual disk
    # whose sequential read speed was 200 MB/s; a cold 1 GB store did
    # not finish inside the timeout at all. With the file mapped the
    # same stores came back cold in 1.4 s and 24 s, and warm in 0.35 s
    # and 2.8 s (medians; the disk was shared and busy). The
    # subprocess is also the right place for the risk mmap carries: if
    # another process truncates the store mid-check, the fault kills
    # the probe, which the parent reads as unchecked, and the engine's
    # own process is nowhere near it.
    #
    # The subprocess classifies SQLite's answer before it prints, because
    # the parent cannot tell the two failures apart from an exit code.
    # DatabaseError means SQLite read the file and found it malformed.
    # OperationalError (a DatabaseError subclass, so it is caught first)
    # means SQLite could not read it at all.
    prog = (
        "import sqlite3, sys\n"
        "from pathlib import Path\n"
        "uri = Path(sys.argv[1]).resolve().as_uri() + '?mode=ro'\n"
        "try:\n"
        "    conn = sqlite3.connect(uri, uri=True, timeout=30)\n"
        "    conn.execute('PRAGMA mmap_size=1073741824')\n"
        "    try:\n"
        "        rows = [r[0] for r in conn.execute('PRAGMA quick_check')]\n"
        "    finally:\n"
        "        conn.close()\n"
        "except sqlite3.OperationalError as e:\n"
        "    print('UNCHECKED sqlite could not open the store: ' + str(e))\n"
        "except sqlite3.DatabaseError as e:\n"
        "    print('BAD ' + str(e))\n"
        "else:\n"
        "    if rows and all(r == 'ok' for r in rows):\n"
        "        print('OK')\n"
        "    elif rows:\n"
        "        print('BAD ' + '; '.join(str(r) for r in rows[:5]))\n"
        "    else:\n"
        "        print('UNCHECKED quick_check returned no rows')\n"
    )
    if not sys.executable:
        return "unchecked", "sys.executable is empty, so the probe has no interpreter"
    try:
        proc = subprocess.run(
            [sys.executable, "-c", prog, db_path],
            capture_output=True, text=True, timeout=_QUICKCHECK_TIMEOUT_S,
        )
    except subprocess.TimeoutExpired:
        return "unchecked", f"the probe timed out after {_QUICKCHECK_TIMEOUT_S} s"
    except Exception as e:
        return "unchecked", f"the probe subprocess would not start: {e}"
    out = (proc.stdout or "").strip()
    if proc.returncode == 0 and out == "OK":
        return "ok", ""
    if proc.returncode == 0 and out.startswith("BAD "):
        return "damaged", out[4:][:300]
    if proc.returncode == 0 and out.startswith("UNCHECKED "):
        return "unchecked", out[10:][:300]
    # A nonzero exit, silence, or output in no known shape. The common
    # cause is sys.executable pointing at something that is not Python.
    detail = ((proc.stderr or "").strip() or out)[:300]
    return "unchecked", (
        f"the probe gave no verdict (rc={proc.returncode}, "
        f"interpreter={sys.executable}): {detail or 'no output'}"
    )


def _store_quickcheck(db_path: str) -> tuple[_QuickCheckStatus, str]:
    """Once-per-process-per-store quick_check verdict (cached, with detail)."""
    key = os.path.abspath(db_path)
    with _ENGINE_CACHE_LOCK:
        cached = _QUICKCHECK_VERDICTS.get(key)
    if cached is not None:
        return cached
    verdict: tuple[_QuickCheckStatus, str] = (
        ("ok", "") if not os.path.exists(db_path)
        else _run_quickcheck_subprocess(db_path)
    )
    with _ENGINE_CACHE_LOCK:
        _QUICKCHECK_VERDICTS[key] = verdict
    status, detail = verdict
    if status == "damaged":
        logger.error(
            "YantrikDB store FAILED quick_check at open: db=%s (%s). The "
            "open is refused and no engine will be constructed for this "
            "store in this process. No automatic restore will be attempted.",
            db_path, detail,
        )
    elif status == "unchecked":
        logger.error(
            "YantrikDB store integrity NOT CHECKED at open: db=%s (%s). "
            "This says nothing about the store itself, so the open "
            "proceeds and writes stay allowed. Fix the probe if this "
            "keeps happening; until then this process is trusting the "
            "store the way it did before the guard existed.",
            db_path, detail,
        )
    return verdict


class EmbeddedYantrikDBClient:
    """Adapter wrapping ``yantrikdb._yantrikdb_rust.YantrikDB`` to the
    same surface as ``YantrikDBClient`` (HTTP).

    Translates engine return shapes (bare strings / lists / bools) into
    the dict envelopes the provider's dispatch code expects, so
    ``handle_tool_call`` works against either backend without branching.
    """

    supports_time_window = True
    # recall(rerank=True) is accepted; whether it reranks depends on the engine
    # (set_reranker, 0.26.0+) and the [rerank] extra, and the response says so.
    supports_rerank = True

    @property
    def supports_consolidation_namespace(self) -> bool:
        """Engine >= 0.32.0 can limit the consolidation phase to one namespace."""
        return engine_supports_consolidation_namespace()

    def __init__(self, config: YantrikDBConfig) -> None:
        self.config = config

        YantrikDB = load_engine_yantrikdb_class()

        db_path = config.db_path or _default_db_path()
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self._db_path = db_path

        # The engine reads its rerank pool from the environment once per
        # process, so it is handed over before any engine of this process
        # can read it. The model itself is loaded on the first explicit
        # recall (see _rerank_ready), not here.
        if config.recall_rerank:
            reranker.apply_pool(config.rerank_pool)

        # quick_check at open, before the engine cache is consulted and
        # long before an engine is constructed. A damaged store refuses
        # the open outright, so no client for it ever exists in this
        # process: engine open would migrate and possibly VACUUM the
        # damage, recall would reinforce hits into it, and there is no
        # client left to call recall_as_of on either. An unchecked store was already logged loudly by
        # _store_quickcheck and opens normally. See the tri-state notes
        # above _store_quickcheck.
        self._quickcheck_status, _quickcheck_detail = _store_quickcheck(db_path)
        if self._quickcheck_status == "damaged":
            raise YantrikDBStoreIntegrityError(
                f"YantrikDB store at {db_path} failed PRAGMA quick_check "
                f"at open ({_quickcheck_detail}); the open is refused and "
                "no engine was constructed, so this process has not "
                "written to the store. Reads through this client are "
                "unavailable too, because engine open and recall both "
                "write. Investigate the store and repair or restore it "
                "from a backup, then restart the process: the verdict is "
                "cached for the process lifetime, and no automatic "
                "restore is attempted."
            )

        # Reuse an already-open engine for this database + embedder when one
        # exists in this process (see the cache notes above). Checked BEFORE
        # embedder materialisation so a hit also skips re-loading the model —
        # the expensive part of the model2vec / sentence-transformers paths.
        cache_key = _engine_cache_key(db_path, config)
        if config.share_engine:
            with _ENGINE_CACHE_LOCK:
                cached = _ENGINE_CACHE.get(cache_key)
            if cached is not None:
                self._db = cached
                logger.info(
                    "YantrikDB embedded backend ready (shared engine): "
                    "db=%s namespace=%s",
                    db_path, config.namespace,
                )
                return

        # Embedder selection — five paths, evaluated in order:
        #   1. YANTRIKDB_EMBEDDER_CLASS (most flexible escape hatch)
        #      → import dotted class, instantiate, set_embedder(instance).
        #        Requires YANTRIKDB_EMBEDDING_DIM (user knows their model).
        #   2. YANTRIKDB_EMBEDDER_MODEL2VEC (built-in model2vec loader, v0.4.2+)
        #      → Model2VecEmbedder(model_name); dim auto-probed.
        #        model2vec is a hard dependency (plugin.yaml pip_dependencies);
        #        installed with the plugin, survives env regeneration.
        #   3. YANTRIKDB_EMBEDDER_HF (built-in sentence-transformers loader, v0.4.2+)
        #      → SentenceTransformerEmbedder(model_name); dim auto-probed.
        #        Install: pip install 'yantrikdb-hermes-plugin[sentence-transformers]'.
        #   4. YANTRIKDB_EMBEDDER (bundled-named download via engine)
        #      → set_embedder_named(name); requires YANTRIKDB_EMBEDDING_DIM.
        #   5. Default: with_default() → bundled potion-base-2M (dim=64).
        #
        # The precedence ordering is: more-specific user intent wins. A user
        # who set _CLASS clearly wants that exact class; a user who set
        # _MODEL2VEC/_HF picked a specific HF model; _EMBEDDER is the
        # bundled-download named variant; default is for users who set
        # nothing at all.
        #
        # set_embedder* requires exclusive Arc access on the engine — call
        # ONCE immediately after construction, before _db is shared.
        custom_class = (config.embedder_class or "").strip()
        model2vec_name = (config.embedder_model2vec or "").strip()
        hf_name = (config.embedder_huggingface or "").strip()
        named = (config.embedder_name or "").strip()

        # Resolve which path to take + materialise the embedder instance
        # (where applicable) BEFORE constructing YantrikDB, so the
        # builtin-loader paths can pass the probed dim into the ctor.
        # `instance` is the embedder object for paths 1/2/3; None for
        # path 4 (named, engine handles internally) and path 5 (default).
        instance: Any = None
        path_label: str = ""           # for log lines
        resolved_dim: int = 0          # 0 means "use with_default" or "trust user-set"

        if custom_class:
            # Path 1 — custom class via dotted import.
            if config.embedding_dim <= 0:
                raise YantrikDBError(
                    "YANTRIKDB_EMBEDDING_DIM must be a positive int when "
                    "YANTRIKDB_EMBEDDER_CLASS is set. The plugin can't probe "
                    "an arbitrary class's dim ahead of construction. Use the "
                    "embedder's output dim (e.g. 384 for all-MiniLM-L6-v2, "
                    "768 for all-mpnet-base-v2)."
                )
            try:
                import importlib
                mod_path, _, cls_name = custom_class.rpartition(".")
                if not mod_path or not cls_name:
                    raise YantrikDBError(
                        f"YANTRIKDB_EMBEDDER_CLASS={custom_class!r} must be a "
                        "dotted import path 'module.submodule.ClassName'."
                    )
                # `python3 -I` (Hermes' gateway launch) ignores PYTHONPATH and the
                # bootstrap drops it as well, so a custom class living outside
                # sys.path can never be imported by name — the provider then
                # starts without a memory and reports success. YANTRIKDB_EMBEDDER_FILE
                # names the file directly; spec_from_file_location needs no
                # sys.path entry. Without the variable this branch is unchanged.
                mod_file = (os.environ.get("YANTRIKDB_EMBEDDER_FILE") or "").strip()
                if mod_file:
                    import importlib.util as _ilu

                    if not os.path.isfile(mod_file):
                        raise YantrikDBError(
                            f"YANTRIKDB_EMBEDDER_FILE='{mod_file}' does not exist"
                        )
                    _spec = _ilu.spec_from_file_location(mod_path, mod_file)
                    if _spec is None or _spec.loader is None:
                        raise YantrikDBError(
                            f"YANTRIKDB_EMBEDDER_FILE={mod_file!r} is not importable"
                        )
                    mod = _ilu.module_from_spec(_spec)
                    sys.modules[mod_path] = mod
                    _spec.loader.exec_module(mod)
                else:
                    mod = importlib.import_module(mod_path)
                cls = getattr(mod, cls_name, None)
                if cls is None:
                    raise YantrikDBError(
                        f"class {cls_name!r} not found in module {mod_path!r}"
                    )
                instance = cls()
            except YantrikDBError:
                raise
            except Exception as e:
                hint = ""
                if isinstance(e, ImportError):
                    # A bare "No module named 'x'" can't tell "not installed"
                    # from "installed in a different environment" (e.g. Hermes
                    # regenerated the plugin's uv env) or "user-site ignored
                    # under -I". Name the interpreter and where it looked.
                    hint = (
                        f" [interpreter: {sys.executable}; sys.path: "
                        f"{sys.path}. The embedder's dependencies must be "
                        "installed in this interpreter's environment; "
                        "packages added by hand to a Hermes-managed plugin "
                        "environment are dropped when Hermes regenerates it.]"
                    )
                raise YantrikDBError(
                    f"failed to import / instantiate YANTRIKDB_EMBEDDER_CLASS="
                    f"{custom_class!r}: {e}{hint}",
                ) from e
            if not callable(getattr(instance, "encode", None)):
                raise YantrikDBError(
                    f"YANTRIKDB_EMBEDDER_CLASS={custom_class!r}: instance has "
                    "no callable .encode() method. The engine expects an object "
                    "with `.encode(text: str) -> list[float]`."
                )
            resolved_dim = int(config.embedding_dim)
            path_label = f"class={custom_class}"
        elif model2vec_name:
            # Path 2 — built-in model2vec loader; dim auto-probed.
            from .embedders import Model2VecEmbedder
            instance = Model2VecEmbedder(model2vec_name)
            resolved_dim = instance.embedding_dim
            path_label = f"model2vec={model2vec_name}"
        elif hf_name:
            # Path 3 — built-in sentence-transformers loader; dim auto-probed.
            from .embedders import SentenceTransformerEmbedder
            instance = SentenceTransformerEmbedder(hf_name)
            resolved_dim = instance.embedding_dim
            path_label = f"hf={hf_name}"
        elif named:
            # Path 4 — bundled-named via engine; dim required.
            if config.embedding_dim <= 0:
                raise YantrikDBError(
                    "YANTRIKDB_EMBEDDING_DIM must be a positive int when "
                    "YANTRIKDB_EMBEDDER is set. Use the named embedder's "
                    "output dim (e.g. 256 for potion-base-8M, 512 for "
                    "potion-base-32M)."
                )
            resolved_dim = int(config.embedding_dim)
            path_label = f"named={named}"
        # else: path 5 — default, no explicit ctor

        # Construct the engine
        if not custom_class and not model2vec_name and not hf_name and not named:
            # Path 5 — default
            try:
                self._db = YantrikDB.with_default(db_path)
            except Exception as e:
                raise YantrikDBServerError(
                    f"failed to open YantrikDB at {db_path}: {e}",
                ) from e
        else:
            try:
                self._db = YantrikDB(db_path, embedding_dim=resolved_dim)
            except Exception as e:
                raise YantrikDBServerError(
                    f"failed to open YantrikDB at {db_path}: {e}",
                ) from e

        # Attach embedder (paths 1/2/3 share set_embedder; path 4 uses
        # set_embedder_named; path 5 already attached inside with_default).
        if instance is not None:
            try:
                self._db.set_embedder(instance)
                logger.info(
                    "YantrikDB embedded: attached embedder %s (dim=%d)",
                    path_label, resolved_dim,
                )
            except Exception as e:
                raise YantrikDBServerError(
                    f"set_embedder({path_label}) failed: {e}",
                ) from e
        elif named:
            try:
                self._db.set_embedder_named(named)
                logger.info(
                    "YantrikDB embedded: attached bundled embedder %s (dim=%d)",
                    named, resolved_dim,
                )
            except Exception as e:
                raise YantrikDBServerError(
                    f"set_embedder_named({named!r}) failed — most likely "
                    "the model name isn't a known bundled-download variant "
                    f"in this yantrikdb version, or the dim mismatches: {e}",
                ) from e

        if not self._db.has_embedder():
            raise YantrikDBError(
                "YantrikDB embedder not configured. The default `pip install "
                "yantrikdb` ships the bundled embedder; slim builds "
                "(--no-default-features) require an explicit embedder."
            )

        if config.share_engine:
            # Publish for reuse. Construction happens outside the lock (it can
            # load an embedding model), so two providers racing on a cold cache
            # may both build one — first writer wins and the loser adopts it,
            # so at most one engine per key survives to be used.
            with _ENGINE_CACHE_LOCK:
                winner = _ENGINE_CACHE.setdefault(cache_key, self._db)
            if winner is not self._db:
                self._db = winner

        logger.info(
            "YantrikDB embedded backend ready: db=%s namespace=%s",
            db_path, config.namespace,
        )

    # -- Operational --------------------------------------------------

    def recall_feedback(
        self,
        rid: str,
        feedback: str,
        *,
        query_text: str | None = None,
        score: float | None = None,
        rank: int | None = None,
    ) -> dict[str, Any]:
        """Explicit relevance feedback for one recall result (engine ``recall_feedback``).

        ``feedback`` is ``"relevant"`` or ``"irrelevant"``. This is the gold-label
        source the learning loop counts — without rows here, ``run_learning()``
        reports ``insufficient_evidence`` however many impressions exist.
        """
        if feedback not in ("relevant", "irrelevant"):
            raise YantrikDBError(
                f"feedback must be 'relevant' or 'irrelevant', got {feedback!r}"
            )
        try:
            self._db.recall_feedback(
                query_text=query_text,
                query_embedding=None,
                rid=rid,
                feedback=feedback,
                score_at_retrieval=score,
                rank_at_retrieval=rank,
            )
        except Exception as e:
            raise _map_engine_error("recall_feedback", e) from e
        return {"ok": True, "rid": rid, "feedback": feedback}

    def reject_recalled(self, rids: list[str]) -> dict[str, Any]:
        """Reject served results as irrelevant to the query they were served for.

        Not a deletion: the engine records the label and keeps the memory.
        """
        ids = [str(r) for r in rids if r]
        if not ids:
            raise YantrikDBError("rids must name at least one memory")
        try:
            self._db.reject_recalled(ids)
        except Exception as e:
            raise _map_engine_error("reject_recalled", e) from e
        return {"ok": True, "rejected": ids}

    def health(self) -> dict[str, Any]:
        return {
            "status": "ok",
            "engine": "embedded",
            "embedder_attached": bool(self._db.has_embedder()),
            # True only when quick_check actually ran and passed. A
            # damaged store never reaches health(), because its open was
            # refused, so False here means "unchecked" and the status
            # field beside it says which state this client is in.
            "store_quickcheck_ok": getattr(self, "_quickcheck_status", "unchecked") == "ok",
            "store_quickcheck_status": getattr(self, "_quickcheck_status", "unchecked"),
        }

    # -- Memory ops ---------------------------------------------------

    def remember(
        self,
        text: str,
        *,
        namespace: str | None = None,
        importance: float = 0.6,
        domain: str | None = None,
        memory_type: str | None = None,
        metadata: dict[str, Any] | None = None,
        idempotency_key: str | None = None,
        supersedes_rid: str | None = None,
        source: str | None = None,
        author: str | None = None,
        mechanism: str | None = None,
        basis: str = "asserted",
        certainty: float | None = None,
        created_at: float | None = None,
    ) -> dict[str, Any]:
        safe_text = truncate_text(text, self.config.max_text_len)
        ns = namespace or self.config.namespace
        mt = memory_type or "semantic"
        dom = domain or "general"
        metadata = _with_default_provenance(
            metadata, basis=basis, author=author, mechanism=mechanism,
        )
        # Provenance and observation time (#161, ledger records). Forwarded only
        # when set, so every existing caller sends the engine exactly what it did.
        prov: dict[str, Any] = {}
        if source is not None:
            prov["source"] = str(source)
        if certainty is not None:
            prov["certainty"] = float(certainty)
        if supersedes_rid:
            if idempotency_key:
                raise YantrikDBClientError(
                    "supersedes_rid and idempotency_key are mutually exclusive: "
                    "a superseding write must never collapse onto an existing rid."
                )
            if created_at is not None:
                # The engine's record_with_links takes no observation time.
                raise YantrikDBClientError(
                    "created_at is not available with supersedes_rid"
                )
            try:
                rid = self._db.record_with_links(
                    safe_text,
                    [{"target_rid": supersedes_rid, "link_type": "supersedes"}],
                    memory_type=mt, importance=float(importance),
                    namespace=ns, domain=dom, metadata=metadata, **prov,
                )
            except Exception as e:
                raise _map_engine_error("remember(supersedes)", e) from e
            return {"rid": rid, "supersedes": supersedes_rid}
        if created_at is not None:
            prov["created_at"] = float(created_at)
        if idempotency_key:
            return self._remember_idempotent(
                safe_text, key=idempotency_key, memory_type=mt,
                importance=float(importance), namespace=ns, domain=dom,
                metadata=metadata, **prov,
            )
        try:
            rid = self._db.record_text(
                safe_text, memory_type=mt, importance=float(importance),
                namespace=ns, domain=dom, metadata=metadata, **prov,
            )
        except Exception as e:
            raise _map_engine_error("remember", e) from e
        return {"rid": rid}

    def _remember_idempotent(
        self, text: str, *, key: str, memory_type: str, importance: float,
        namespace: str, domain: str, metadata: dict[str, Any] | None,
        **prov: Any,
    ) -> dict[str, Any]:
        """Keyed write via ``record(idempotency_key=)`` (engine 0.10+).

        The wrapper routes this through the drift-safe
        ``record_text_with_idempotency`` (engine vector excluded from the
        digest). Same key + same payload is a silent HIT (original rid, zero
        writes); same key + divergent payload raises ``IdempotencyConflict``
        carrying the existing rid, which we surface for claim resolution. A
        python-fallback embedder can't produce the digest → clear refusal.
        """
        try:
            rid = self._db.record(
                text=text, memory_type=memory_type, importance=importance,
                namespace=namespace, domain=domain, metadata=metadata,
                idempotency_key=key, **prov,
            )
            return {"rid": rid, "idempotent": True}
        except AttributeError:
            # engine too old to expose record()/keys — honest refusal
            raise YantrikDBClientError(
                "idempotency keys need yantrikdb>=0.10.0 (embedded)."
            ) from None
        except Exception as e:
            existing = _idempotency_conflict_rid(e)
            if existing is not None:
                return {
                    "rid": existing or None,
                    "idempotency_conflict": True,
                    "detail": str(e),
                }
            if _is_key_capability_refusal(e):
                raise YantrikDBClientError(
                    "idempotency keys require the engine embedder (bundled "
                    "potion-2M in embedded mode). This install uses a "
                    "python-side embedder (YANTRIKDB_EMBEDDER_* / model2vec / "
                    "sentence-transformers), which can't produce the "
                    "drift-safe digest. Remove the key, or use the engine "
                    "embedder."
                ) from e
            raise _map_engine_error("remember", e) from e

    def recall(
        self,
        query: str,
        *,
        namespace: str | None = None,
        top_k: int | None = None,
        memory_type: str | None = None,
        domain: str | None = None,
        include_superseded: bool = False,
        as_of: float | None = None,
        skip_reinforce: bool = False,
        include_consolidated: bool = False,
        expand_entities: bool = False,
        time_window: tuple[float, float] | None = None,
        rerank: bool = False,
    ) -> dict[str, Any]:
        # Two read knobs the engine has had for a long time and the client never
        # exposed:
        #   * `skip_reinforce` — recall normally counts as an access and bumps
        #     access_count / last_access / half_life of every hit. A caller that
        #     only wants to *look* (evaluation, debugging, a dry run) had no way
        #     to say so, so every reader wrote.
        #   * `include_consolidated` — the engine admits `consolidation_status =
        #     'consolidated'` rows only with this flag (engine default: false).
        #     Without it, consolidation silently removes sources from recall.
        # `recall_as_of` takes neither switch. Refuse the combination instead of
        # silently returning a result that ignores what was asked for — the same
        # discipline the superseded/as_of pair already follows.
        if as_of is not None and (
            include_superseded or skip_reinforce or include_consolidated
            or expand_entities or time_window is not None
        ):
            raise YantrikDBClientError(
                "include_superseded/skip_reinforce/include_consolidated/"
                "expand_entities/time_window are not available with as_of: the "
                "engine's historical recall takes none of them"
            )
        # Only forward what was asked for. Passing `skip_reinforce=False` to an
        # engine that predates the keyword would be a TypeError, and the client
        # still admits engines from 0.12.1 on.
        extra: dict[str, Any] = {}
        if skip_reinforce:
            extra["skip_reinforce"] = True
        if include_consolidated:
            extra["include_consolidated"] = True
        if expand_entities:
            extra["expand_entities"] = True
        # Rerank: the explicit recall tool asks for it, nothing else does.
        # Historical recall (`recall_as_of`) has no rerank stage, so it stays
        # plain. Every way rerank can be unavailable (old engine, no [rerank]
        # extra, model not downloadable) answers plain recall with
        # `reranked: false`, never an error.
        reranked = bool(rerank) and as_of is None and self._rerank_ready()
        if reranked:
            extra["rerank"] = True
        try:
            if as_of is not None:
                results = self._db.recall_as_of(
                    as_of=float(as_of),
                    query=query,
                    top_k=int(top_k or self.config.top_k),
                    namespace=namespace or self.config.namespace,
                    memory_type=memory_type,
                )
                if domain:
                    results = [r for r in results if r.get("domain") == domain]
            else:
                results = self._db.recall(
                    query=query,
                    top_k=int(top_k or self.config.top_k),
                    namespace=namespace or self.config.namespace,
                    domain=domain,
                    memory_type=memory_type,
                    include_superseded=bool(include_superseded),
                    time_window=time_window,
                    **extra,
                )
        except Exception as e:
            raise _map_engine_error("recall", e) from e
        items = list(results) if results else []
        if not rerank:
            return {"results": items, "total": len(items)}
        # The engine falls back to plain order when the reranker fails, and
        # then leaves `rerank_score` unset on every hit.
        if reranked and items:
            reranked = any(r.get("rerank_score") is not None for r in items)
        return {"results": items, "total": len(items), "reranked": reranked}

    def _rerank_ready(self) -> bool:
        """Attach the cross-encoder to this engine on first use.

        Lazy rather than at engine open: loading the model can mean a
        download, and a host that never calls the recall tool should neither
        wait for it nor hold it in memory.
        """
        try:
            return reranker.ensure_attached(
                self._db, reranker.clamp_tokens(self.config.rerank_max_tokens),
                reranker.clamp_keep(getattr(self.config, "rerank_keep", reranker.DEFAULT_KEEP)),
                bool(getattr(self.config, "rerank_window", True)),
            )
        except Exception as e:  # noqa: BLE001 - rerank is optional; recall is not
            logger.debug("YantrikDB rerank attach failed: %s", e)
            return False

    def forget(self, rid: str) -> dict[str, Any]:
        try:
            found = bool(self._db.forget(rid))
        except Exception as e:
            # Engine raises on bad rid format; map to client error so
            # provider's 4xx handling kicks in (no breaker trip).
            raise YantrikDBClientError(f"forget failed: {e}") from e
        return {"rid": rid, "found": found}

    def _same_namespace(
        self, record: dict[str, Any] | None, allowed: set[str] | None = None
    ) -> bool:
        """Does this record belong to the namespace this client is bound to?

        `config.namespace` is the provider's existing boundary: every read
        path passes it to the engine (`recall`, `list_memories`, `conflicts`,
        ...). The two rid-addressed calls cannot — the engine API takes a rid
        and nothing else — so the same rule is applied here rather than
        trusted to the caller's rid. A record without a namespace field is
        treated as foreign: refusing an unknown is cheaper than leaking one.
        """
        if record is None:
            return False
        scope = allowed if allowed else {self.config.namespace}
        return record.get("namespace") in scope

    def _get_memory_method(self, operation: str) -> Any:
        """The engine's rid point-read, or a client error naming the version it needs.

        The Python binding gained ``get_memory`` in 0.14.0, and the plugin still
        admits 0.12.1. Without this check the missing method surfaces as an
        AttributeError, which maps to a server error and counts toward the
        circuit breaker: five calls would pause all memory for two minutes over
        a tool the installed engine cannot serve. Only the missing METHOD is a
        capability gap; an AttributeError raised while the method runs is mapped
        like any other engine failure.
        """
        read = getattr(self._db, "get_memory", None)
        if read is None:
            raise YantrikDBClientError(
                f"{operation} needs yantrikdb>=0.14.0 (embedded); the installed "
                "engine has no get_memory. Upgrade with: "
                "pip install --upgrade 'yantrikdb>=0.14.0'"
            )
        return read

    def get_memory(
        self, rid: str, *, allowed: set[str] | None = None
    ) -> dict[str, Any] | None:
        """Fetch one memory by rid, or None.

        An active or consolidated record comes back whole. A record with any
        other status (``tombstoned``: forgotten, or the losing side of a
        resolved conflict) comes back as ``{"rid", "consolidation_status"}``
        only, so forgotten text never leaves the backend. The provider turns
        both None and that stand-in into ``found=false``, because "no such
        record" is an answer, not an error.
        """
        read = self._get_memory_method("get_memory")
        try:
            memory = read(rid)
        except Exception as e:
            raise _map_engine_error("get_memory", e) from e
        if memory is None:
            return None
        record = dict(memory)
        # A foreign record is reported exactly like a missing one: the caller
        # learns nothing about another namespace's contents or existence.
        if not self._same_namespace(record, allowed):
            return None
        # Within its own namespace the caller may learn that a record was
        # forgotten (correct() says so too), but not what it said.
        return unreadable_record(record, rid) or record

    def correct(
        self,
        rid: str,
        reason: str,
        *,
        allowed: set[str] | None = None,
        new_text: str | None = None,
        metadata_merge: dict[str, Any] | None = None,
        new_importance: float | None = None,
        new_valence: float | None = None,
    ) -> dict[str, Any]:
        """Correct a record in place; the rid survives, history records the prior state.

        A text-changing correction re-embeds, so it needs an embedder; the
        engine's NoEmbedder surfaces here as a client error rather than a
        silent half-write.
        """
        # Checked BEFORE the write: an unauthorised correction must leave the
        # row untouched and write no revision row. A missing rid and a foreign
        # one take the same path, so the refusal is not an existence oracle.
        read = self._get_memory_method("correct")
        try:
            existing = read(rid)
        except Exception as e:
            raise _map_engine_error("correct", e) from e
        if not self._same_namespace(
            dict(existing) if existing is not None else None, allowed
        ):
            raise YantrikDBClientError(
                "correct: no record with that rid in this namespace"
            )
        try:
            result = self._db.correct(
                rid,
                reason,
                new_text=new_text,
                metadata_merge=metadata_merge,
                new_importance=new_importance,
                new_valence=new_valence,
            )
        except Exception as e:
            raise _map_engine_error("correct", e) from e
        return dict(result)

    def linked_records(self, rid: str, *, link_type: str | None = None,
                       direction: str = "both") -> dict[str, Any]:
        try:
            links = self._db.linked_records(
                rid, direction=direction, link_type=link_type)
        except Exception as e:
            raise _map_engine_error("linked_records", e) from e
        return {"rid": rid, "links": [dict(x) for x in (links or [])]}

    def link(self, source_rid: str, target_rid: str, link_type: str) -> dict[str, Any]:
        """Add one record-to-record link (engine ``link``); idempotent per triple."""
        try:
            link_id = self._db.link(source_rid, target_rid, link_type)
        except Exception as e:
            raise _map_engine_error("link", e) from e
        return {"link_id": link_id}

    def fact_key_heads(self, key: str, *, namespace: str | None = None) -> list[str]:
        """Current head rid(s) of a named fact (engine ``fact_key_heads``); [] when none."""
        try:
            heads = self._db.fact_key_heads(key, namespace or self.config.namespace)
        except ValueError as e:
            raise YantrikDBClientError(f"fact_key_heads: {e}") from e
        except Exception as e:
            raise _map_engine_error("fact_key_heads", e) from e
        return [str(r) for r in (heads or [])]

    # -- Maintenance --------------------------------------------------

    def think(
        self,
        *,
        run_consolidation: bool = False,
        run_conflict_scan: bool = True,
        run_pattern_mining: bool = False,
        run_personality: bool = False,
        consolidation_limit: int | None = None,
        consolidation_namespace: str | None = None,
    ) -> dict[str, Any]:
        # NO bare `namespace` KEY HERE, and no namespace parameter — see issue
        # #87. think() is store-wide; a bare `namespace` was silently dropped
        # until engine 0.15.0 made the binding reject unknown config keys.
        #
        # What exists since engine 0.32.0 is narrower: `consolidation_namespace`
        # scopes the **consolidation phase only** (with its min_active_memories
        # gate and its own scan cursor); every other phase stays store-wide.
        # It is sent only when the caller sets it, because engines before
        # 0.32.0 reject the key as unknown and a final think() would fail.
        #
        # Namespace safety for the other phases lives BELOW think(), not in its
        # arguments: consolidation groups candidates by namespace before
        # clustering. The conflict scan and trigger checks have no namespace
        # scope on this call; see yantrikos/yantrikdb#483.
        namespace = (consolidation_namespace or "").strip()
        if namespace and run_consolidation and not self.supports_consolidation_namespace:
            # Fail closed: an engine that cannot be told the scope would merge
            # the whole store. Nothing is sent; the caller decides what next.
            raise YantrikDBClientError(
                "the installed yantrikdb engine can't limit a merge to one "
                "namespace; nothing was merged. Engine 0.32.0 or newer is "
                "required for consolidation_namespace; run the pass without "
                "consolidation instead."
            )
        cfg: dict[str, Any] = {
            "run_consolidation": run_consolidation,
            "run_conflict_scan": run_conflict_scan,
            "run_pattern_mining": run_pattern_mining,
            "run_personality": run_personality,
        }
        if consolidation_limit is not None:
            cfg["consolidation_limit"] = int(consolidation_limit)
        if namespace and run_consolidation:
            cfg["consolidation_namespace"] = namespace
        try:
            out = self._db.think(cfg)
        except Exception as e:
            raise _map_engine_error("think", e) from e
        return out if isinstance(out, dict) else {}

    def conflicts(self, *, namespace: str | None = None, status: str | None = "open") -> dict[str, Any]:
        kwargs: dict[str, Any] = {"namespace": namespace or self.config.namespace}
        if status:
            kwargs["status"] = status
        try:
            out = self._db.get_conflicts(**kwargs)
        except Exception as e:
            raise _map_engine_error("conflicts", e) from e
        items = list(out) if out else []
        return {"conflicts": items}

    def pending_triggers(self, *, limit: int = 10) -> dict[str, Any]:
        """Return triggers waiting for agent consumption.

        ``think()`` produces these as a side effect; without a consumer
        they accumulate. The agent decides whether to ``acknowledge``,
        ``dismiss``, or ``act_on`` each one.
        """
        try:
            out = self._db.get_pending_triggers(limit=int(limit))
        except Exception as e:
            raise _map_engine_error("pending_triggers", e) from e
        return {"triggers": list(out) if out else []}

    def acknowledge_trigger(self, trigger_id: str) -> dict[str, Any]:
        """Mark a trigger as seen by the agent. No action recorded.

        Auto-calls ``deliver_trigger`` first because the engine requires
        delivery before acknowledge succeeds — the deliver step is
        engine-internal bookkeeping the agent shouldn't have to know
        about.
        """
        try:
            self._db.deliver_trigger(trigger_id)
            ok = self._db.acknowledge_trigger(trigger_id)
        except Exception as e:
            raise _map_engine_error("acknowledge_trigger", e) from e
        if isinstance(ok, dict):
            return ok
        return {"trigger_id": trigger_id, "acknowledged": bool(ok)}

    def dismiss_trigger(self, trigger_id: str) -> dict[str, Any]:
        """Close a trigger without acting on it (agent declined)."""
        try:
            ok = self._db.dismiss_trigger(trigger_id)
        except Exception as e:
            raise _map_engine_error("dismiss_trigger", e) from e
        if isinstance(ok, dict):
            return ok
        return {"trigger_id": trigger_id, "dismissed": bool(ok)}

    def act_on_trigger(self, trigger_id: str) -> dict[str, Any]:
        """Record that the agent took action in response to a trigger.

        Auto-delivers first, matching the engine's lifecycle requirement.
        """
        try:
            self._db.deliver_trigger(trigger_id)
            ok = self._db.act_on_trigger(trigger_id)
        except Exception as e:
            raise _map_engine_error("act_on_trigger", e) from e
        if isinstance(ok, dict):
            return ok
        return {"trigger_id": trigger_id, "acted": bool(ok)}

    def resolve_conflict(
        self,
        conflict_id: str,
        *,
        strategy: str,
        winner_rid: str | None = None,
        new_text: str | None = None,
        resolution_note: str | None = None,
    ) -> dict[str, Any]:
        # #131: the tool's vocabulary is not the engine's. Refuse an unknown
        # name here, and translate the two the engine does not know.
        check_resolve_strategy(strategy)
        engine_strategy = strategy
        if strategy in ("keep_winner", "dismiss"):
            try:
                conflict = self._db.get_conflict(conflict_id)
            except Exception as e:
                raise _map_engine_error("resolve_conflict", e) from e
            if not conflict:
                raise YantrikDBClientError(
                    f"resolve_conflict failed: conflict not found: {conflict_id}"
                )
            if strategy == "dismiss":
                return self._dismiss_conflict(conflict_id, conflict, resolution_note)
            # keep_winner -> keep_a / keep_b by the side winner_rid is on. Left
            # to the engine, any other rid "wins" and memory_a is tombstoned.
            sides = {conflict.get("memory_a"): "keep_a", conflict.get("memory_b"): "keep_b"}
            if not winner_rid or winner_rid not in sides:
                raise YantrikDBClientError(
                    f"resolve_conflict failed: winner_rid {winner_rid!r} is not one "
                    f"of conflict {conflict_id}'s memories: {[*sides]}"
                )
            engine_strategy = sides[winner_rid]
        kwargs: dict[str, Any] = {
            "conflict_id": conflict_id,
            "strategy": engine_strategy,
        }
        if winner_rid:
            kwargs["winner_rid"] = winner_rid
        if new_text:
            kwargs["new_text"] = new_text
        if resolution_note:
            kwargs["resolution_note"] = resolution_note
        try:
            out = self._db.resolve_conflict(**kwargs)
        except Exception as e:
            raise _map_engine_error("resolve_conflict", e) from e
        if isinstance(out, dict):
            return {**out, "strategy": strategy}
        return {"conflict_id": conflict_id, "strategy": strategy}

    def _dismiss_conflict(
        self, conflict_id: str, conflict: dict[str, Any], note: str | None,
    ) -> dict[str, Any]:
        """Close a false positive; both memories stay. The engine's
        ``dismiss_conflict`` is silent on a conflict that is no longer open,
        so that is refused here instead of reported as a dismissal."""
        status = conflict.get("status") or "open"
        if status != "open":
            raise YantrikDBClientError(
                f"resolve_conflict failed: conflict {conflict_id} is already {status}"
            )
        try:
            self._db.dismiss_conflict(conflict_id, note=note or None)
        except Exception as e:
            raise _map_engine_error("resolve_conflict", e) from e
        return {"conflict_id": conflict_id, "strategy": "dismiss"}

    # -- Graph --------------------------------------------------------

    def relate(
        self,
        entity: str,
        target: str,
        relationship: str,
        *,
        weight: float | None = None,
        namespace: str | None = None,
    ) -> dict[str, Any]:
        # Conditionally pass namespace so older engines that don't accept
        # the kwarg keep working. When the provider derives a workspace-
        # scoped namespace, this routes the edge into that namespace
        # rather than the engine's constructor-time default.
        # Edges have no namespace: `link()`/`relate()` on the engine take
        # (source, target, rel_type) and nothing else, so an edge lives in the
        # store, not in a scope. Accepting the argument and dropping it made a
        # caller believe the edge was scoped — it was not, and nothing said so.
        # Refuse it instead; a silent no-op is the one outcome nobody can debug.
        if namespace is not None:
            raise YantrikDBError(
                "namespace is not supported for edges: the engine's relate()/"
                "link() take (source, target, rel_type) only and store edges "
                "store-wide. Omit the argument, or filter by namespace on the "
                "records instead of the edge."
            )
        rel_kwargs: dict[str, Any] = {
            "rel_type": relationship,
            "weight": float(weight) if weight is not None else 1.0,
        }
        try:
            edge_id = self._db.relate(entity, target, **rel_kwargs)
        except Exception as e:
            raise _map_engine_error("relate", e) from e
        return {"edge_id": edge_id}

    # -- Stats --------------------------------------------------------

    def stats(self, *, namespace: str | None = None) -> dict[str, Any]:
        try:
            out = self._db.stats(namespace=namespace or self.config.namespace)
        except Exception as e:
            raise _map_engine_error("stats", e) from e
        return out if isinstance(out, dict) else {}

    # -- Record listing (engine 0.8+/0.9+) ----------------------------

    def list_records(
        self,
        *,
        namespace: str | None = None,
        limit: int = 50,
        order: str = "asc",
        domain: str | None = None,
        since_rid: str | None = None,
    ) -> dict[str, Any]:
        """Structured scan over records (engine ``list_records``).

        ``namespace=None`` means **every namespace**, matching the HTTP
        backend, which simply omits the parameter when it is None. This used
        to substitute ``self.config.namespace`` instead, which made the two
        backends disagree about what "no namespace" means — and silently broke
        the one caller that needs a wide scan.

        The fleet scan (``_do_fleet``) asks for an unscoped enumeration and
        then filters locally by the ``{base}:{workspace}:`` prefix. Under the
        substitution it received only records whose namespace equalled the
        *un-derived* base, and since every agent's records live at
        ``{base}:{workspace}:{identity}``, nothing ever matched: the tool
        reported an empty fleet with ``ok: true`` (issue #83). Callers that
        want a scoped scan — the stale-candidate scan does — pass the
        namespace explicitly and are unaffected.

        Returns ``{"records": [...], "next_cursor": ...}``. Raises
        ``AttributeError`` on engines too old to expose ``list_records``;
        the provider catches that and falls back to its sidecar signal.
        """
        try:
            out = self._db.list_records(
                namespace=namespace,
                limit=int(limit),
                order=order,
                domain=domain,
                since_rid=since_rid,
            )
        except AttributeError:
            raise
        except Exception as e:
            raise _map_engine_error("list_records", e) from e
        if isinstance(out, dict):
            return out
        return {"records": list(out) if out else []}

    # -- Knowledge gaps (engine 0.9+) ---------------------------------

    # -- Packs (v0.11.0, engine 0.11.0+) ----------------------------------

    def pack_action(
        self,
        action: str,
        *,
        path: str | None = None,
        pack_id: str | None = None,
        allow_unverified_embedder: bool = False,
    ) -> dict[str, Any]:
        """Mount / install / unmount / inspect sealed knowledge packs.

        One method rather than nine because the provider dispatches a single
        action-based tool, and because these operations share one failure
        mode worth handling in exactly one place: an engine older than 0.11.0
        has none of them, which must read as "upgrade" and not as a crash.
        """
        db = self._db
        try:
            if action == "list":
                mounted = list(db.mounted_packs() or [])
                installed = list(db.installed_packs() or [])
                mounted_ids = {
                    (p.get("pack_id") if isinstance(p, dict) else str(p))
                    for p in mounted
                }
                # An installed pack missing from `mounted` failed to re-mount
                # this session — the engine documents this comparison as the
                # way to notice, so surface it rather than making callers
                # diff two lists themselves.
                failed = [
                    p for p in installed
                    if (p.get("pack_id") if isinstance(p, dict) else str(p))
                    not in mounted_ids
                ]
                return {
                    "mounted": mounted,
                    "installed": installed,
                    "failed_to_mount": failed,
                    "pack_dir": db.pack_dir(),
                }
            if action == "inspect":
                if not path:
                    raise YantrikDBClientError("pack inspect requires `path`")
                from yantrikdb._yantrikdb_rust import (  # noqa: PLC0415
                    YantrikDB as _Engine,
                )
                return {
                    "manifest": _Engine.read_pack_manifest(
                        self._resolve_pack_path(path),
                    ),
                }
            if action in ("mount", "install"):
                if not path:
                    raise YantrikDBClientError(f"pack {action} requires `path`")
                resolved = self._resolve_pack_path(path)
                if action == "install":
                    pid = db.install_pack(resolved)
                else:
                    pid = db.mount_pack(
                        resolved,
                        allow_unverified_embedder=allow_unverified_embedder,
                    )
                return {"pack_id": pid, "action": action, "path": resolved}
            if action in ("unmount", "uninstall"):
                if not pack_id:
                    raise YantrikDBClientError(f"pack {action} requires `pack_id`")
                fn = db.unmount_pack if action == "unmount" else db.uninstall_pack
                return {"pack_id": pack_id, "action": action, "ok": bool(fn(pack_id))}
            if action == "unmount_all":
                return {"unmounted": int(db.unmount_all_packs() or 0)}
            raise YantrikDBClientError(
                f"unknown pack action {action!r}; expected list, inspect, mount, "
                "install, unmount, uninstall, unmount_all",
            )
        except AttributeError as e:
            raise YantrikDBClientError(
                "packs need yantrikdb>=0.11.0 (embedded). "
                "Upgrade with: pip install --upgrade 'yantrikdb>=0.11.3'",
            ) from e
        except YantrikDBError:
            raise
        except Exception as e:  # noqa: BLE001 — engine typed excs vary by version
            # PackEmbedderMismatch is a REFUSAL, not a failure: the pack's
            # vectors are provably in a different embedding space, so mounting
            # it would return confidently wrong results. Keep the engine's own
            # wording, which explains why forcing it is the wrong instinct.
            if type(e).__name__ == "PackEmbedderMismatch":
                raise YantrikDBClientError(f"pack refused: {e}") from e
            raise _map_engine_error(f"pack {action}", e) from e

    def _resolve_pack_path(self, path: str) -> str:
        """Absolute path for a pack given a path or a bare filename.

        A bare name is resolved against the engine's pack directory so an
        agent can say `wordpress-expert-0.2.0.ydbpack` without knowing where
        the host keeps packs.
        """
        p = Path(path).expanduser()
        if p.is_absolute() or p.exists():
            return str(p)
        try:
            pack_dir = self._db.pack_dir()
        except AttributeError:
            pack_dir = None
        if pack_dir:
            candidate = Path(pack_dir) / path
            if candidate.exists():
                return str(candidate)
        return str(p)

    def pack_namespaces(self) -> list[str]:
        """Namespaces holding the records of currently-mounted packs.

        Mounting brings a pack's rules in via ``pack_context()``, but its
        *records* land in the namespace the author sealed them under — so an
        agent recalling within its own namespace gets the pack's constitution
        and none of its knowledge, which is the least useful half. Recall has
        to be widened to these namespaces for a mount to mean anything.

        ``mounted_packs()`` does not report the namespace, but it does report
        each pack's ``path``, and the manifest does — so resolve it there
        rather than recalling unscoped, which would also expose every other
        namespace in the database.
        """
        try:
            mounted = list(self._db.mounted_packs() or [])
        except AttributeError:
            return []
        except Exception:  # noqa: BLE001 — never break recall over a pack probe
            return []
        from yantrikdb._yantrikdb_rust import YantrikDB as _Engine  # noqa: PLC0415

        out: list[str] = []
        for entry in mounted:
            if not isinstance(entry, dict):
                continue
            path = entry.get("path")
            if not path:
                continue
            try:
                manifest = _Engine.read_pack_manifest(str(path)) or {}
            except Exception:  # noqa: BLE001
                continue
            ns = manifest.get("namespace")
            if ns and ns not in out:
                out.append(str(ns))
        return out

    def pack_context(self) -> dict[str, Any]:
        """The engine-assembled context block for all mounted packs.

        Assembled engine-side deliberately so every consumer injects the same
        text and a pack behaves identically wherever it is mounted; we pass it
        through verbatim rather than reformatting it.
        """
        try:
            return {"context": self._db.pack_context()}
        except AttributeError:
            return {"context": None}
        except Exception as e:  # noqa: BLE001
            raise _map_engine_error("pack_context", e) from e

    def knowledge_gaps(
        self,
        *,
        min_count: int = 3,
        max_avg_top_score: float = 0.4,
        limit: int = 20,
        namespace: str | None = None,
    ) -> dict[str, Any]:
        """The substrate's known unknowns (engine ``knowledge_gaps``).

        Namespace-scoped on engine 0.9.3+ (demand is recorded per namespace);
        pass ``namespace`` so gaps come from this agent's namespace. Engines
        0.9.0-0.9.2 have no ``namespace`` parameter (global demand) — we fall
        back to the unscoped call there. Raises ``AttributeError`` on engines
        without the method; the provider returns a clean "not available".
        """
        base: dict[str, Any] = {
            "min_count": int(min_count),
            "max_avg_top_score": float(max_avg_top_score),
            "limit": int(limit),
        }
        ns = namespace or self.config.namespace
        try:
            try:
                out = self._db.knowledge_gaps(namespace=ns, **base)
            except TypeError:
                # engine < 0.9.3: no namespace kwarg, demand is global.
                out = self._db.knowledge_gaps(**base)
        except AttributeError:
            raise
        except Exception as e:
            raise _map_engine_error("knowledge_gaps", e) from e
        if isinstance(out, dict):
            return out
        return {"gaps": list(out) if out else []}

    # -- Conversation buffer (engine 0.9+) ----------------------------

    def record_turn(
        self,
        role: str,
        content: str,
        *,
        namespace: str | None = None,
        max_turns: int = 10,
    ) -> dict[str, Any]:
        try:
            self._db.record_turn(
                namespace or self.config.namespace,
                role,
                content,
                max_turns=int(max_turns),
            )
        except Exception as e:
            # Includes AttributeError from inside the engine: it is mapped like
            # every other failure, not treated as a missing capability.
            raise _map_engine_error("record_turn", e) from e
        return {"recorded": True, "role": role}

    def recent_turns(
        self, *, namespace: str | None = None, limit: int = 10,
    ) -> dict[str, Any]:
        try:
            out = self._db.recent_turns(
                namespace or self.config.namespace, limit=int(limit),
            )
        except AttributeError:
            raise
        except Exception as e:
            raise _map_engine_error("recent_turns", e) from e
        return {"turns": list(out) if out else []}

    def clear_turns(self, *, namespace: str | None = None) -> dict[str, Any]:
        try:
            self._db.clear_turns(namespace or self.config.namespace)
        except AttributeError:
            raise
        except Exception as e:
            raise _map_engine_error("clear_turns", e) from e
        return {"cleared": True}

    # -- Tasks (engine 0.9+) ------------------------------------------

    def task_add(
        self,
        title: str,
        *,
        namespace: str | None = None,
        priority: str = "medium",
        parent_id: str | None = None,
    ) -> dict[str, Any]:
        try:
            tid = self._db.task_add(
                namespace or self.config.namespace,
                title,
                priority=priority,
                parent_id=parent_id,
            )
        except AttributeError:
            raise
        except Exception as e:
            raise _map_engine_error("task_add", e) from e
        return tid if isinstance(tid, dict) else {"id": tid}

    def task_list(
        self, *, namespace: str | None = None, status: str | None = None,
    ) -> dict[str, Any]:
        try:
            out = self._db.task_list(
                namespace or self.config.namespace, status=status,
            )
        except AttributeError:
            raise
        except Exception as e:
            raise _map_engine_error("task_list", e) from e
        return {"tasks": list(out) if out else []}

    def task_get(self, task_id: str) -> dict[str, Any]:
        try:
            out = self._db.task_get(task_id)
        except AttributeError:
            raise
        except Exception as e:
            raise _map_engine_error("task_get", e) from e
        return out if isinstance(out, dict) else {"task": out}

    def task_update(
        self, task_id: str, *, status: str | None = None,
        priority: str | None = None,
    ) -> dict[str, Any]:
        try:
            self._db.task_update(task_id, status=status, priority=priority)
        except AttributeError:
            raise
        except Exception as e:
            raise _map_engine_error("task_update", e) from e
        return {"id": task_id, "updated": True}

    def task_delete(self, task_id: str) -> dict[str, Any]:
        try:
            self._db.task_delete(task_id)
        except AttributeError:
            raise
        except Exception as e:
            raise _map_engine_error("task_delete", e) from e
        return {"id": task_id, "deleted": True}

    # -- Skills (v0.3.0+) ---------------------------------------------
    #
    # Skills live in the shared ``skill_substrate`` namespace alongside
    # other consumers (Lane B SDK, server handlers, WisePick). Hermes-
    # authored skills are tagged with ``metadata.source=hermes`` so any
    # downstream consumer can filter Hermes-authored skills in or out
    # of their searches. Outcomes go to ``outcome_substrate`` as an
    # append-only event log; consumers compute their own success metrics.

    def skill_search(
        self,
        query: str,
        *,
        top_k: int | None = None,
        applies_to: str | None = None,
    ) -> dict[str, Any]:
        # Prefer the keyword-only namespace filter on `recall_text` (engine
        # v0.7.7+); fall back to the lower-level `recall` for older wheels
        # so users who haven't upgraded yet still get a working read path.
        try:
            results = self._db.recall_text(
                query, top_k=int(top_k or self.config.top_k),
                namespace=SKILL_NAMESPACE,
            )
        except TypeError:
            # Pre-0.7.7 wheel: recall_text didn't accept `namespace`.
            results = self._db.recall(
                query=query,
                top_k=int(top_k or self.config.top_k),
                namespace=SKILL_NAMESPACE,
            )
        items: list[dict[str, Any]] = list(results) if results else []
        # Optional client-side post-filter on applies_to — server's
        # /v1/skills/search does the same as a post-filter pattern.
        if applies_to:
            items = [
                r for r in items
                if applies_to in (r.get("metadata", {}) or {}).get("applies_to", [])
            ]
        return {"skills": items, "total": len(items)}

    def skill_define(
        self,
        skill_id: str,
        body: str,
        skill_type: str,
        applies_to: list[str],
        *,
        triggers: list[str] | None = None,
        on_conflict: str = "reject",
        version: str | None = None,
        supersedes_skill_id: str | None = None,
    ) -> dict[str, Any]:
        # Reproduce server-side schema validation client-side. These
        # raise YantrikDBClientError so the provider's 4xx handling
        # surfaces them without tripping the breaker.
        validate_skill_define_args(skill_id, body, skill_type, applies_to)

        # Best-effort uniqueness check. In embedded mode there's a
        # TOCTOU window between this lookup and the record_text below,
        # but single-agent embedded use is non-racy in practice. The
        # constraint difference (server: 409 transactional; embedded:
        # last-write-wins) is documented in the v0.3.0 changelog.
        if on_conflict == "reject":
            existing = self._db.recall(
                query=skill_id, top_k=5, namespace=SKILL_NAMESPACE,
            )
            for hit in (existing or []):
                meta = hit.get("metadata", {}) or {}
                if meta.get("skill_id") == skill_id:
                    raise YantrikDBClientError(
                        f"skill {skill_id!r} already exists "
                        "(on_conflict='reject'); use on_conflict='replace' or pick a new skill_id"
                    )

        metadata: dict[str, Any] = {
            "record_type": "skill",
            "skill_id": skill_id,
            "skill_type": skill_type,
            "applies_to": list(applies_to),
            "source": "hermes",
        }
        if triggers:
            metadata["triggers"] = list(triggers)
        if version:
            metadata["version"] = version
        if supersedes_skill_id:
            metadata["supersedes_skill_id"] = supersedes_skill_id

        rid = self._db.record_text(
            body,
            memory_type="procedural",
            namespace=SKILL_NAMESPACE,
            domain="skill",
            metadata=_with_default_provenance(
                metadata, temporal_kind="rule", author="system",
                mechanism="skill_define", basis="asserted",
            ),
            source="system",
        )
        return {"rid": rid, "skill_id": skill_id, "stored": True}

    def skill_outcome(
        self,
        skill_id: str,
        succeeded: bool,
        *,
        note: str | None = None,
    ) -> dict[str, Any]:
        # Append-only event log. NO auto-rollup of success_count on the
        # parent skill record — agent-layer pedagogy decision per
        # yantrikdb-server's "schema not semantics" rule (matches the
        # WisePick pattern).
        body_parts = [
            f"outcome: skill={skill_id} succeeded={succeeded}",
        ]
        if note:
            body_parts.append(f"note: {note}")
        body = "\n".join(body_parts)

        metadata: dict[str, Any] = {
            "record_type": "skill_outcome",
            "skill_id": skill_id,
            "succeeded": bool(succeeded),
            "source": "hermes",
        }
        if note:
            metadata["note"] = note

        rid = self._db.record_text(
            body,
            memory_type="episodic",
            namespace=OUTCOME_NAMESPACE,
            domain="skill_outcome",
            metadata=_with_default_provenance(
                metadata, author="system", mechanism="skill_outcome", basis="asserted",
            ),
            source="system",
        )
        return {"rid": rid, "skill_id": skill_id, "recorded": True}

    # -- Lifecycle ----------------------------------------------------

    def close(self) -> None:
        # Per upstream guidance: don't close unless the plugin is being
        # torn down entirely; let GC handle the final drop. Calling
        # close() while concurrent threads still hold refs raises.
        logger.debug("EmbeddedYantrikDBClient.close() — no-op (GC manages handle)")


def make_backend(config: YantrikDBConfig) -> Any:
    """Factory: return either ``YantrikDBClient`` (HTTP) or
    ``EmbeddedYantrikDBClient`` based on ``config.mode``.

    Both expose the same 8-method surface so the provider's dispatch
    code stays unchanged.
    """
    mode = (config.mode or "embedded").strip().lower()
    if mode == "embedded":
        return EmbeddedYantrikDBClient(config)
    if mode == "http":
        from .client import YantrikDBClient
        return YantrikDBClient(config)
    raise YantrikDBError(
        f"unknown YANTRIKDB_MODE={mode!r}. Use 'embedded' or 'http'."
    )


__all__ = ["EmbeddedYantrikDBClient", "make_backend"]
