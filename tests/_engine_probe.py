"""One place for the question "is the native engine importable?".

It appears in several test modules, and every copy had the same bug:
`importlib.util.find_spec("yantrikdb._yantrikdb_rust")` answers against the
**already imported** package. The plugin tree shares the engine's top-level name,
so the probe reported "not installed" as soon as the plugin was imported — and
that depended on collection order. On 2026-12-12 the same commit produced
754 passed / 6 skipped vs 726 passed / 34 skipped depending on the entry point.

The probe runs in its own process with `-E -P`: neither PYTHONPATH nor the
working tree is on `sys.path`, while site processing (system and user) is left
alone.
"""
from __future__ import annotations

import subprocess
import sys
from functools import lru_cache


@lru_cache(maxsize=1)
def engine_available() -> bool:
    try:
        # `-E -P`, NOT `-I`: `-I` implies `-s`, which sets
        # `site.ENABLE_USER_SITE = False` and drops user site-packages from
        # sys.path entirely. On a host whose engine wheel lives in user site
        # (e.g. `%APPDATA%\Python\Python313\site-packages` on Windows), the
        # probe then reports "no engine" for an environment where
        # `import yantrikdb._yantrikdb_rust` works everywhere else -- and 29
        # real-engine tests silently became skips.
        #
        # What the probe actually needs is only two things: no cwd on sys.path
        # (the plugin tree shares the engine's top-level name) and no inherited
        # PYTHONPATH (the test harness puts the plugin on it). `-P` strips the
        # first, `-E` the second; site processing -- system and user -- is left
        # alone by both.
        p = subprocess.run(
            [sys.executable, "-E", "-P", "-c", "import yantrikdb._yantrikdb_rust"],
            capture_output=True, timeout=60,
        )
    except (OSError, subprocess.SubprocessError):
        return False
    return p.returncode == 0


def require_engine_or_skip(reason: str = "native yantrikdb engine wheel not installed") -> None:
    """Skip without the engine — unless this lane promises it.

    A module-level `skipif(not engine_available())` is honest in a unit lane that
    deliberately mocks the engine, and dishonest in a lane that claims to test it:
    the whole module disappears and the run stays green. Three of this package's
    modules gate that way (memory integrity, the recall benchmark, the semantic
    contract), so a CI job that silently loses its engine would skip hundreds of
    assertions and report success.

    Lanes that mean to have the engine set `YANTRIKDB_REQUIRE_NATIVE_ENGINE=1`;
    the skip then becomes a failure naming the missing wheel.
    """
    import os

    import pytest

    if engine_available():
        return
    if os.environ.get("YANTRIKDB_REQUIRE_NATIVE_ENGINE", "").strip() in ("1", "yes", "true", "on"):
        raise RuntimeError(
            "YANTRIKDB_REQUIRE_NATIVE_ENGINE is set but the native engine is not "
            f"importable in a clean interpreter ({reason}). This lane promises the "
            "engine; a skip would hide that promise being broken."
        )
    pytest.skip(reason)


def engine_skipif() -> bool:
    """The boolean a module-level `skipif` wants — but loud when the lane promises the engine.

    Evaluated at import time, so raising here surfaces as a collection error: the
    module (and every test in it) cannot silently vanish.
    """
    import os

    if engine_available():
        return False
    if os.environ.get("YANTRIKDB_REQUIRE_NATIVE_ENGINE", "").strip() in ("1", "yes", "true", "on"):
        raise RuntimeError(
            "YANTRIKDB_REQUIRE_NATIVE_ENGINE is set but the native engine is not "
            "importable in a clean interpreter. This lane promises the engine; a "
            "skip would hide that promise being broken."
        )
    return True
