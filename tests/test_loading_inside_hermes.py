"""Loading the plugin must leave the host's own modules alone.

Hermes imports every ``*.py`` at the top of a plugin's folder. A pytest helper
that sat there replaced Hermes's ``agent`` package with an empty stand-in, and
``hermes memory setup yantrikdb`` then failed with "'agent' is not a package".
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# What Hermes does with a provider folder, under the name it uses for one, next to
# host packages like its own.
HOST = """
import importlib.util, sys
from pathlib import Path

root = Path(sys.argv[1])
import agent, tools
before = agent, tools

def load(name, path, **kw):
    spec = importlib.util.spec_from_file_location(name, path, **kw)
    module = sys.modules[name] = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

for path in sorted(root.glob("*.py")):
    if path.name != "__init__.py":
        load("_hermes_user_memory.yantrikdb." + path.stem, path)
load("_hermes_user_memory.yantrikdb", root / "__init__.py", submodule_search_locations=[str(root)])

assert (sys.modules["agent"], sys.modules["tools"]) == before, "a host module was replaced"
import agent.something_else
assert hasattr(sys.modules["_hermes_user_memory.yantrikdb"], "register")
print("LOADED")
"""


def test_the_hosts_modules_survive_loading_the_plugin(tmp_path):
    files = {
        "agent/__init__.py": "",
        "agent/something_else.py": "",
        "agent/memory_provider.py": "class MemoryProvider:\n    pass\n",
        "tools/__init__.py": "",
        "tools/registry.py": "def tool_error(message):\n    return message\n",
        "host.py": HOST,
    }
    for name, text in files.items():
        path = tmp_path / name
        path.parent.mkdir(exist_ok=True)
        path.write_text(text, encoding="utf-8")
    run = subprocess.run(
        [sys.executable, str(tmp_path / "host.py"), str(ROOT)],
        capture_output=True, text=True, timeout=120, check=False,
    )
    assert run.stdout.strip().endswith("LOADED"), run.stderr


def test_only_the_entry_point_is_a_python_file_at_the_top():
    assert [p.name for p in ROOT.glob("*.py")] == ["__init__.py"]
