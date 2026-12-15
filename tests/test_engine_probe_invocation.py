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

#: The interpreter the running one was created from. A venv always disables user
#: site (`ENABLE_USER_SITE = False`), so a user-site test must run on the base.
BASE = getattr(sys, "_base_executable", sys.executable)


def _run(interp: str, flags: list[str], code: str, **kw) -> subprocess.CompletedProcess:
    return subprocess.run([interp, *flags, "-c", code], capture_output=True, text=True, **kw)


def test_minus_capital_i_is_what_dropped_user_site():
    """Documents the regression: the flag the probe used to pass disables user site."""
    code = "import site, json; print(json.dumps(site.ENABLE_USER_SITE))"
    # Without -E the interpreter reads PYTHONNOUSERSITE, which gate harnesses
    # export; the claim here is about the flags, so the variable is removed.
    env = {k: v for k, v in os.environ.items() if k != "PYTHONNOUSERSITE"}
    assert json.loads(_run(BASE, ["-I"], code, env=env).stdout) is False
    assert json.loads(_run(BASE, ["-P"], code, env=env).stdout) is True
    # The probe's actual pair keeps site processing on.
    assert json.loads(_run(BASE, ["-E", "-P"], code, env=env).stdout) is True


def test_user_site_install_is_visible_to_the_probe_flags():
    """An engine installed with --user must be visible to the probe's flags.

    This test must not write into the developer's real user site-packages: an
    import there leaves `__pycache__` behind even after the `.py` is removed, and
    `-E` ignores `PYTHONDONTWRITEBYTECODE`. Observe the interpreter's own state
    instead: `-E -P` keeps `site.ENABLE_USER_SITE` true and leaves `USER_SITE` on
    `sys.path` whenever the directory exists.
    """
    data = json.loads(
        _run(
            BASE,
            ["-E", "-P"],
            "import site, sys, json; print(json.dumps([site.ENABLE_USER_SITE, site.USER_SITE, sys.path]))",
        ).stdout
    )
    enabled, user_site, path = data
    if not enabled or not user_site:
        pytest.skip("this interpreter has no user site (a venv always disables it)")

    assert enabled is True
    if not os.path.isdir(user_site):
        pytest.skip("user site directory does not exist; nothing to observe")
    assert user_site in path, f"user site {user_site} missing from sys.path under -E -P"

    # Control: -I removes it.
    data_i = json.loads(
        _run(
            BASE,
            ["-I"],
            "import site, sys, json; print(json.dumps([site.ENABLE_USER_SITE, sys.path]))",
        ).stdout
    )
    assert data_i[0] is False
    assert user_site not in data_i[1]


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
