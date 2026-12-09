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
from typing import Any

from . import (
    embedders as _embedders_mod,  # noqa: F401 — register submodule for test patching; heavy deps inside the loader classes remain lazy
)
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
# Where skill records are written and searched. Default keeps the shared
# substrate so existing callers see no change; a host whose recall is scoped to
# its own namespace sets config.skill_namespace to one it actually reads.
# Setting it widens no read scope: it changes where THIS client writes and
# which single namespace its skill tools query.
SKILL_NAMESPACE_DEFAULT = SKILL_NAMESPACE
OUTCOME_NAMESPACE = "outcome_substrate"
# Exact enumeration of outcome records (engine `list_records`, schema v32):
# page size and a hard page cap. 200 rows * 10 pages bounds the scan at 2,000
# outcome records per search; the cap is named in `_skill_outcome_stats`
# because silently truncating an aggregate would silently distort a ranking.
_OUTCOME_SCAN_PAGE = 200
_OUTCOME_SCAN_MAX_PAGES = 10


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


def _with_default_provenance(metadata: Any, *, temporal_kind: str = "observation") -> Any:
    """Give every write from this plugin a provenance claim (DD-01, 2026-11-21).

    Records written before this cut stay unmarked **on purpose**: their origin is
    not knowable, and inventing one afterwards would be worse than the gap. The
    default says the honest thing about an automatic write — the user said it
    (``asserted``), it is an observation, not a decision.

    Explicit values always win: a caller who knows the basis sets it. Values come
    from the engine's own vocabulary, because ``provenance_gate_mode=enforce``
    rejects anything else.
    """
    if metadata is not None and not isinstance(metadata, dict):
        # Not ours to interpret; leave an input we do not understand alone
        # rather than reshaping it. `None` is the normal case and must not
        # take this branch — a payload-free write still gets a claim.
        return metadata
    meta = dict(metadata or {})
    meta.setdefault("temporal_kind", temporal_kind)
    meta.setdefault("confidence_basis", "asserted")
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


class EmbeddedYantrikDBClient:
    """Adapter wrapping ``yantrikdb._yantrikdb_rust.YantrikDB`` to the
    same surface as ``YantrikDBClient`` (HTTP).

    Translates engine return shapes (bare strings / lists / bools) into
    the dict envelopes the provider's dispatch code expects, so
    ``handle_tool_call`` works against either backend without branching.
    """

    def __init__(self, config: YantrikDBConfig) -> None:
        self.config = config
        # Namespace for skill records; default keeps the shared substrate.
        self._skill_ns = getattr(config, "skill_namespace", None) or SKILL_NAMESPACE

        YantrikDB = load_engine_yantrikdb_class()

        db_path = config.db_path or _default_db_path()
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)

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
    ) -> dict[str, Any]:
        safe_text = truncate_text(text, self.config.max_text_len)
        ns = namespace or self.config.namespace
        mt = memory_type or "semantic"
        dom = domain or "general"
        metadata = _with_default_provenance(metadata)
        if supersedes_rid:
            if idempotency_key:
                raise YantrikDBClientError(
                    "supersedes_rid and idempotency_key are mutually exclusive: "
                    "a superseding write must never collapse onto an existing rid."
                )
            try:
                rid = self._db.record_with_links(
                    safe_text,
                    [{"target_rid": supersedes_rid, "link_type": "supersedes"}],
                    memory_type=mt, importance=float(importance),
                    namespace=ns, domain=dom, metadata=metadata,
                )
            except Exception as e:
                raise _map_engine_error("remember(supersedes)", e) from e
            return {"rid": rid, "supersedes": supersedes_rid}
        if idempotency_key:
            return self._remember_idempotent(
                safe_text, key=idempotency_key, memory_type=mt,
                importance=float(importance), namespace=ns, domain=dom,
                metadata=metadata,
            )
        try:
            rid = self._db.record_text(
                safe_text, memory_type=mt, importance=float(importance),
                namespace=ns, domain=dom, metadata=metadata,
            )
        except Exception as e:
            raise _map_engine_error("remember", e) from e
        return {"rid": rid}

    def _remember_idempotent(
        self, text: str, *, key: str, memory_type: str, importance: float,
        namespace: str, domain: str, metadata: dict[str, Any] | None,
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
                idempotency_key=key,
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
    ) -> dict[str, Any]:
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
                )
        except Exception as e:
            raise _map_engine_error("recall", e) from e
        items = list(results) if results else []
        return {"results": items, "total": len(items)}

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

    # -- Maintenance --------------------------------------------------

    def think(
        self,
        *,
        run_consolidation: bool = True,
        run_conflict_scan: bool = True,
        run_pattern_mining: bool = False,
        run_personality: bool = False,
        consolidation_limit: int | None = None,
    ) -> dict[str, Any]:
        # NO `namespace` KEY HERE, and no namespace parameter — see issue #87.
        # `think()` is store-wide on every backend and always has been. The
        # engine's ThinkConfig has no namespace field, and the server's
        # /v1/think body parser ignores the key, so passing it never scoped
        # anything; it was silently dropped. Engine 0.15.0 then made the
        # binding reject unknown config keys, which turned that silent no-op
        # into a hard failure and took embedded self-maintenance down
        # completely — undetected, because the caller logged it at DEBUG.
        #
        # Dropping it costs no isolation. Namespace safety lives BELOW
        # think(), not in its arguments: consolidation groups candidates by
        # namespace before clustering, and the conflict scans join on equal
        # namespaces. A multi-agent store consolidates each namespace on its
        # own during one store-wide pass.
        cfg: dict[str, Any] = {
            "run_consolidation": run_consolidation,
            "run_conflict_scan": run_conflict_scan,
            "run_pattern_mining": run_pattern_mining,
            "run_personality": run_personality,
        }
        if consolidation_limit is not None:
            cfg["consolidation_limit"] = int(consolidation_limit)
        try:
            out = self._db.think(cfg)
        except Exception as e:
            raise _map_engine_error("think", e) from e
        return out if isinstance(out, dict) else {}

    def conflicts(self, *, namespace: str | None = None) -> dict[str, Any]:
        try:
            out = self._db.get_conflicts(namespace=namespace or self.config.namespace)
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

    @staticmethod
    def _record_skill_id(record: dict[str, Any]) -> str | None:
        """skill_id of a recalled row — top level first, then metadata.

        `skill_search` returns raw recall rows: the field is written into
        `metadata`, not onto the row. A consumer reading `row["skill_id"]` gets
        None and silently matches nothing.
        """
        import json as _json
        md = record.get("metadata")
        if isinstance(md, str):
            try:
                md = _json.loads(md)
            except Exception:
                md = {}
        md = md if isinstance(md, dict) else {}
        return record.get("skill_id") or md.get("skill_id")

    @staticmethod
    def _outcome_metadata(row: dict[str, Any]) -> dict[str, Any]:
        """metadata of a row, parsed if the engine returned it as JSON text."""
        import json as _json
        md = row.get("metadata")
        if isinstance(md, str):
            try:
                md = _json.loads(md)
            except Exception:
                md = {}
        return md if isinstance(md, dict) else {}

    def _outcome_records(self) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        """Every outcome record in the substrate, plus how complete the read was.

        Uses the engine's structural query (`list_records`, schema v32) with
        `domain="skill_outcome"` — an exact, keyset-paginated enumeration, the
        counterpart to what a similarity search structurally cannot do.

        The scan is global rather than per skill: the engine offers no
        `skill_id` filter, so this is one ordered read of the whole domain,
        capped at `_OUTCOME_SCAN_MAX_PAGES`. **The cap is a real limit, not a
        safeguard**: with `order="desc"` a high-volume skill can fill every page
        and push another skill's (older) history out of the window — the same
        displacement a sampled recall caused, one level up. The returned `scan`
        reports that rather than hiding it, and `skill_search` surfaces it.

        Three outcomes, deliberately distinguished:

        - engine has no `list_records` (old version): `mode="per_skill_recall"`,
          the sampled fallback, `complete=False` by construction.
        - the read raised at runtime: `mode="unavailable"`, `error` set. The
          caller must **not** re-rank on that — an aggregate we could not read
          is not an aggregate of zero. Only a genuinely missing API falls back.
        - the read finished: `mode="structural"`, `capped` says whether the page
          cap stopped it early and `complete` is `not capped`.
        """
        list_records = getattr(self._db, "list_records", None)
        if list_records is None:
            # Unreachable on an admitted engine: `list_records` exists since
            # engine v0.7.24 and the floor is v0.12.1 (both verified against
            # the binding's own docstring and the pin in pyproject.toml). A
            # stub or a foreign backend can still lack it — and then there is
            # no exact read, so this is a failure, not a licence to sample.
            return [], {"mode": "unavailable", "complete": False,
                        "scanned": 0, "capped": False,
                        "error": "backend has no list_records"}

        records: list[dict[str, Any]] = []
        cursor: str | None = None
        capped = False
        for page_no in range(_OUTCOME_SCAN_MAX_PAGES):
            kwargs: dict[str, Any] = {
                "namespace": OUTCOME_NAMESPACE,
                "domain": "skill_outcome",
                "limit": _OUTCOME_SCAN_PAGE,
                "order": "desc",
            }
            if cursor:
                kwargs["since_rid"] = cursor
            try:
                page = list_records(**kwargs)
            except Exception as exc:  # noqa: BLE001 — deliberate: surfaced, not swallowed
                # Every exception here is a real failure. It used to catch
                # AttributeError/TypeError separately and blame a missing API —
                # but those also come out of a *present* `list_records` when the
                # call shape is wrong, so a bug in this plugin could hide behind
                # "old engine" and quietly switch to a sampled answer. Whether
                # the API exists is answered by `getattr` above, not by an
                # exception.
                logger.warning(
                    "outcome enumeration failed (%s: %s) after %d records — "
                    "skill_search keeps relevance order this turn",
                    type(exc).__name__, exc, len(records),
                )
                return records, {"mode": "unavailable", "complete": False,
                                 "scanned": len(records), "capped": False,
                                 "error": f"{type(exc).__name__}: {exc}"}
            rows = page.get("records", []) if isinstance(page, dict) else list(page or [])
            records.extend(r for r in rows if isinstance(r, dict))
            cursor = page.get("next_cursor") if isinstance(page, dict) else None
            if not cursor or not rows:
                break
            if page_no == _OUTCOME_SCAN_MAX_PAGES - 1:
                # A full last page with a cursor is not yet evidence of more:
                # at exactly 2,000 records the engine still hands back one. A
                # single-row probe settles it for one row's price instead of
                # reporting a complete read as truncated.
                probe_kwargs = dict(kwargs, limit=1, since_rid=cursor)
                try:
                    probe = list_records(**probe_kwargs)
                    beyond = bool((probe or {}).get("records") or [])
                except Exception:
                    beyond = True  # cannot prove completeness -> treat as capped
                if beyond:
                    capped = True
                else:
                    cursor = None
                break
        if capped:
            self._log_outcome_cap_once(len(records))
        return records, {"mode": "structural", "complete": not capped,
                         "scanned": len(records), "capped": capped, "error": None}

    def _log_outcome_cap_once(self, scanned: int) -> None:
        """Say it once, not on every turn: past the cap the re-rank stays off.

        The prefetch calls `skill_search` every turn when skills and auto-attach
        are on, so a per-call warning would be noise. Silence is worse: the
        order would quietly stop reflecting outcomes and nothing would say why.
        """
        if getattr(self, "_outcome_cap_logged", False):
            return
        self._outcome_cap_logged = True
        logger.warning(
            "skill outcomes: %d records scanned and the page cap reached — "
            "the outcome-aware order is off for this process until the store "
            "has fewer than %d records or the exact per-skill read lands",
            scanned, _OUTCOME_SCAN_PAGE * _OUTCOME_SCAN_MAX_PAGES,
        )



    def _skill_outcome_stats(self, skill_ids: set[str]) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
        """Aggregate recorded outcomes per skill id, and report how complete the read was.

        The second return value is the `scan` from `_outcome_records`: mode,
        row count, whether the page cap truncated the read, and any error. A
        caller that re-ranks must look at it — a capped or failed read is an
        aggregate over *part* of the history, and ranking on it silently is how
        a low-volume skill looks like a skill with no outcomes.

        Phases are not additive. `execution` says the skill ran, `outcome` says
        the result was right, `later_confirmation` says it helped later —
        counting all three would reinforce one success up to three times. The
        strongest phase present decides the rate; every phase is reported so the
        aggregation stays auditable.

        Cost. One ordered read of the whole `skill_outcome` domain in
        `outcome_substrate`, 200 rows per page, capped at 10 pages (2,000
        records) — independent of how many skills the search returned, which is
        what the N+1 used to be. The cap is a real limit: the engine has no
        `skill_id` filter, so a busy skill can fill the window and push an older
        one out. `scan["capped"]` reports exactly that.

        Over HTTP the server has no structural route in this plugin, so the
        per-skill recall fallback applies; `domain` already scopes the
        enumeration exactly, which is why no shared semantic recall is used: one
        recall over all ids would still return a ranked sample, only with the
        sampling moved one level up.
        """
        precedence = ("later_confirmation", "outcome", "execution")
        stats: dict[str, dict[str, Any]] = {}
        if not skill_ids:
            return stats, {"mode": "structural", "complete": True,
                           "scanned": 0, "capped": False, "error": None}

        records, scan = self._outcome_records()

        by_skill: dict[str, list[dict[str, Any]]] = {sid: [] for sid in skill_ids if sid}
        if scan["mode"] != "structural":
            # No exact read means no aggregate. A sample standing in for the
            # history is the mistake this whole surface exists to avoid.
            return {}, scan
        for row in records:
            md = self._outcome_metadata(row)
            if md.get("record_type") != "skill_outcome":
                continue
            rec_ns = md.get("skill_namespace")
            if rec_ns is None:
                # Written before the namespace field existed. Such a record can
                # only be attributed when this host is on the shared default
                # namespace — otherwise it is some other skill space's history.
                if self._skill_ns != SKILL_NAMESPACE:
                    continue
            elif rec_ns != self._skill_ns:
                continue
            sid = md.get("skill_id")
            if sid in by_skill:
                by_skill[sid].append(md)

        for sid, events in by_skill.items():
            if not events:
                continue
            by_phase: dict[str, list[bool]] = {}
            for e in events:
                by_phase.setdefault(str(e.get("phase") or "execution"), []).append(bool(e.get("succeeded")))
            best = next((p for p in precedence if p in by_phase), None)
            vals = by_phase.get(best or "", [])
            stats[sid] = {
                "n": len(vals),
                "success_rate": (sum(1 for v in vals if v) / len(vals)) if vals else None,
                "phase": best,
                "by_phase": {p: {"n": len(v), "ok": sum(1 for x in v if x)} for p, v in by_phase.items()},
                # Per skill, so a caller can tell "no outcomes" from "not in the
                # window". Only meaningful together with the scan it came from.
                "complete": scan["complete"],
            }
        return stats, scan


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
                namespace=self._skill_ns,
            )
        except TypeError:
            # Pre-0.7.7 wheel: recall_text didn't accept `namespace`.
            results = self._db.recall(
                query=query,
                top_k=int(top_k or self.config.top_k),
                namespace=self._skill_ns,
            )
        items: list[dict[str, Any]] = list(results) if results else []
        # Optional client-side post-filter on applies_to — server's
        # /v1/skills/search does the same as a post-filter pattern.
        if applies_to:
            items = [
                r for r in items
                if applies_to in (r.get("metadata", {}) or {}).get("applies_to", [])
            ]
        # Outcome-aware re-rank: an applied skill that failed every time must
        # not rank like one that worked. Bounded by sample size so a single run
        # is not a reputation; weight 0.0 restores pure relevance order.
        ids = {sid for sid in (self._record_skill_id(r) for r in items) if sid}
        weight = float(getattr(self.config, "skill_outcome_weight", 0.15) or 0.0)
        if not weight:
            # Ranking is off for good: do not pay for the enumeration at all.
            # The scan is the expensive part of a search (a full ordered read
            # of the outcome domain), and a disabled rank cannot use it.
            stats: dict[str, dict[str, Any]] = {}
            scan: dict[str, Any] = {
                "mode": "disabled", "complete": True,
                "scanned": 0, "capped": False, "error": None,
            }
        else:
            stats, scan = self._skill_outcome_stats(ids) if ids else ({}, {"mode": "structural", "complete": True, "scanned": 0, "capped": False, "error": None})
        if stats:
            for r in items:
                r["outcomes"] = stats.get(self._record_skill_id(r) or "")
            # A capped read is an aggregate over *part* of the history: one
            # skill's events are all inside the window, another's are not, so a
            # boost computed from it separates the two skills by where their
            # records happen to sit, not by how they performed. Reported, not
            # ranked on — relevance order is the conservative default.
            if weight and scan.get("complete"):
                def _adjusted(row: dict[str, Any]) -> float:
                    base = float(row.get("score") or 0.0)
                    st = row.get("outcomes") or {}
                    rate, n = st.get("success_rate"), int(st.get("n") or 0)
                    if rate is None or n == 0:
                        return base
                    confidence = min(n / 3.0, 1.0)
                    return base + weight * (float(rate) - 0.5) * 2.0 * confidence
                items.sort(key=_adjusted, reverse=True)
        # Always reported: a capped or failed read is an aggregate over part of
        # the history, and the order above was computed from it.
        return {"skills": items, "total": len(items), "outcome_scan": scan}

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
                query=skill_id, top_k=5, namespace=self._skill_ns,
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
            namespace=self._skill_ns,
            domain="skill",
            metadata=_with_default_provenance(metadata, temporal_kind="rule"),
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
            # Which skill space this experience belongs to. `skill_id` is unique
            # within a namespace, not globally: without this field two hosts on
            # different skill namespaces but with a same-named skill share one
            # history, and one host's failures penalise the other's ranking.
            "skill_namespace": self._skill_ns,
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
            metadata=_with_default_provenance(metadata),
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
