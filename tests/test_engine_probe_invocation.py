"""The engine probe's interpreter flags, and the user-site regression they caused.

`-I` is not a stricter version of `-P`: it implies `-s`, which sets
`site.ENABLE_USER_SITE = False` and removes user site-packages from `sys.path`.
On a host whose engine wheel is installed with `pip install --user`, the probe
then answers "no engine" for an environment where the engine imports fine
everywhere else — and every real-engine test turns into a skip (29 of them on the
reviewer's box, 690 passed -> 662 passed / 42 skipped).

The probe needs exactly two things from its interpreter: no cwd on `sys.path`
(the plugin tree shares the engine's top-level name) and no inherited
`PYTHONPATH` (the harness puts the plugin there). `-P` gives the first, `-E` the
second, and neither touches site processing.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys

import pytest

try:
    from _engine_probe import engine_available
except ImportError:  # pragma: no cover
    from tests._engine_probe import engine_available

#: The interpreter the running one was created from. A venv always disables user
#: site (`ENABLE_USER_SITE = False`), so a user-site test must run on the base.
BASE = getattr(sys, "_base_executable", sys.executable)


def _run(interp: str, flags: list[str], code: str, **kw) -> subprocess.CompletedProcess:
    return subprocess.run([interp, *flags, "-c", code], capture_output=True, text=True, **kw)


def test_minus_capital_i_is_what_dropped_user_site():
    """Documents the regression: the flag the probe used to pass disables user site."""
    code = "import site, json; print(json.dumps(site.ENABLE_USER_SITE))"
    assert json.loads(_run(BASE, ["-I"], code).stdout) is False
    assert json.loads(_run(BASE, ["-P"], code).stdout) is True


def test_user_site_install_is_visible_to_the_probe_flags(tmp_path):
    """An engine installed with --user must be found; that is the whole point.

    The stub is installed BEFORE the probe runs: `site` only appends the user site
    directory to `sys.path` when it exists, so a path check on a missing directory
    proves nothing.
    """
    enabled, user_site = json.loads(
        _run(BASE, ["-E", "-P"], "import site, json; print(json.dumps([site.ENABLE_USER_SITE, site.USER_SITE]))").stdout
    )
    if not enabled or not user_site:
        pytest.skip("this interpreter has no user site (a venv always disables it)")

    created_dir = not os.path.isdir(user_site)
    try:
        os.makedirs(user_site, exist_ok=True)
        stub = os.path.join(user_site, "probe_user_site_stub.py")
        with open(stub, "w", encoding="utf-8") as fh:
            fh.write("MARKER = 'visible'\n")
        try:
            # The probe's exact invocation must see it.
            ok = _run(BASE, ["-E", "-P"], "import probe_user_site_stub as m; print(m.MARKER)")
            assert ok.returncode == 0, ok.stderr
            assert ok.stdout.strip() == "visible"
            # ... and the user site must be on the path, now that it exists.
            path = json.loads(_run(BASE, ["-E", "-P"], "import sys, json; print(json.dumps(sys.path))").stdout)
            assert user_site in path, f"user site {user_site} missing from sys.path under -E -P"
            # The control: the old flag would not have seen it.
            assert _run(BASE, ["-I"], "import probe_user_site_stub").returncode != 0, \
                "-I unexpectedly saw a user-site install"
        finally:
            os.unlink(stub)
    except OSError as e:  # pragma: no cover - read-only user site
        pytest.skip(f"user site not writable: {e}")
    finally:
        if created_dir:
            try:
                os.rmdir(user_site)
            except OSError:
                pass


def test_the_probe_does_not_import_the_plugin_tree(monkeypatch, tmp_path):
    """No cwd on sys.path: a `yantrikdb/` directory in the working directory must
    not be mistaken for the engine."""
    fake = tmp_path / "yantrikdb"
    fake.mkdir()
    (fake / "__init__.py").write_text("RAISED = 'this is the plugin, not the engine'\n")
    out = _run(sys.executable, ["-E", "-P"],
               "import yantrikdb; print(getattr(yantrikdb, 'RAISED', 'engine'))",
               cwd=str(tmp_path))
    assert "this is the plugin" not in out.stdout, "the probe picked up a cwd-local yantrikdb"
