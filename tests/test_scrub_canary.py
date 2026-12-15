"""Canary gate for the secret scrubber (#160).

Synthetic canary secrets, fresh on every run, are planted through each write
hook into a temporary home. A **separate process** then reads the raw bytes of
every file under that home and fails on any trace of a canary. One hit fails
the release.

Why a separate process: the scan must never open SQLite (stdlib ``sqlite3``)
in a process that also has the engine loaded; two SQLite libraries in one
process corrupt stores. Reading raw bytes in a fresh ``python -I`` keeps the
scan independent of whatever the hooks loaded.

Two kinds of hook:

* ``HOOKS``: scrub, then a plain file write. Runs everywhere and pins the gate
  itself.
* ``PROVIDER_HOOKS``: the real ``YantrikDBMemoryProvider`` on the embedded
  engine, one store per hook in a temp ``HERMES_HOME``, driven through the host
  hooks (``sync_turn``, extraction, the conversation buffer, ``on_pre_compress``,
  ``on_delegation``, ``on_memory_write``, the automatic recall in ``prefetch``,
  ``yantrikdb_remember``, ``yantrikdb_correct``). The scan reads every file under
  that home: the store, its WAL and the plugin's sidecars. The control run
  replaces the provider's scrubber with the identity and must find every canary,
  so a hook that writes nothing, or writes somewhere the scan cannot see, fails
  rather than passing vacuously. These need the native engine and skip without
  it (``tests/_engine_probe.py``).
"""
from __future__ import annotations

import gc
import importlib.util
import json
import secrets
import string
import subprocess
import sys
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

try:  # pytest puts tests/ on sys.path; a direct import does not
    from _engine_probe import engine_skipif as _engine_gate
except ImportError:  # pragma: no cover
    from tests._engine_probe import engine_skipif as _engine_gate

_ROOT = Path(__file__).resolve().parent.parent
_MOD_NAME = "yantrikdb_scrub_under_test"


def _load_scrub():
    if _MOD_NAME in sys.modules:
        return sys.modules[_MOD_NAME]
    spec = importlib.util.spec_from_file_location(_MOD_NAME, _ROOT / "yantrikdb" / "scrub.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[_MOD_NAME] = mod
    spec.loader.exec_module(mod)
    return mod


S = _load_scrub()

# --- canaries ------------------------------------------------------------------

_RNG = secrets.SystemRandom()
_AN = string.ascii_letters + string.digits
_URL = _AN + "-_"


def _body(n: int, alphabet: str = _AN) -> str:
    """Random body of length n that always holds a lower, an upper and a digit."""
    must = [_RNG.choice(string.ascii_lowercase), _RNG.choice(string.ascii_uppercase),
            _RNG.choice(string.digits)]
    rest = [_RNG.choice(alphabet) for _ in range(n - len(must))]
    chars = must + rest
    _RNG.shuffle(chars)
    return "".join(chars)


def _hex(n: int) -> str:
    return "".join(_RNG.choice("0123456789abcdef") for _ in range(n))


def make_canaries() -> list[tuple[str, str]]:
    """(text to write, the secret inside it): 20 synthetic secrets in real shapes."""
    pem_body = "\n".join(_body(64, _AN + "+/") for _ in range(4))
    pem = f"-----BEGIN OPENSSH PRIVATE KEY-----\n{pem_body}\n-----END OPENSSH PRIVATE KEY-----"
    pw = _body(14, _AN + "!%^")
    out = []
    for frame, secret in [
        ("I pasted {} into the chat by mistake.", "ghp_" + _body(36)),
        ("export GH_PAT={}", "github_pat_" + _body(22) + "_" + _body(59)),
        ('{{"api_key": "{}", "model": "x"}}', "sk-proj-" + _body(48, _URL)),
        ("curl -H 'Authorization: Bearer {}' https://api.example.test", "sk-ant-api03-" + _body(80, _URL)),
        ("aws_access_key_id: {}", "AKIA" + "".join(_RNG.choice(string.ascii_uppercase + string.digits) for _ in range(16))),
        ("GET https://maps.example.test/api?key={}&q=x", "AIza" + _body(35, _URL)),
        ("slack bot token {} rotated", "xoxb-" + _hex(12) + "-" + _hex(12) + "-" + _body(24)),
        ('STRIPE_SECRET="{}"', "sk_live_" + _body(24)),
        ("glab auth login --token {}", "glpat-" + _body(20, _URL)),
        ("hf token {}", "hf_" + _body(34)),
        ("//registry.npmjs.org/:_authToken={}", "npm_" + _body(36)),
        ("twine upload -p {}", "pypi-AgEIcHlwaS5vcmc" + _body(60, _URL)),
        ("Authorization: Bearer {}", "eyJ" + _body(20, _URL) + ".eyJ" + _body(60, _URL) + "." + _body(43, _URL)),
        ("postgres://app:{}@db.example.test:5432/app", _body(20)),
        ("Cookie: theme=dark; {}", "sessionid=" + _body(32)),
        ("My new password is {}. Keep it safe.", pw),
        ("here is the key:\n{}\nthanks", pem),
        ("export DEPLOY_SECRET={}", _body(40)),
        ("api_secret: {}", _hex(64)),
        ("x-api-key: {}", _body(32)),
    ]:
        out.append((frame.format(secret), secret))
    assert len(out) == 20
    return out


def needles(secret: str) -> list[str]:
    """What the scan looks for: the whole secret, plus pieces to catch partial leaks."""
    lines = [ln for ln in secret.splitlines() if len(ln) >= 16]
    if len(lines) > 1:  # a key block: every body line counts on its own
        return lines
    if len(secret) < 24:
        return [secret]
    mid = len(secret) // 2
    return [secret, secret[-16:], secret[mid - 8 : mid + 8]]


# --- hooks ---------------------------------------------------------------------

Hook = Callable[[str, Path], None]


def _hook_plain_file_store(text: str, home: Path) -> None:
    """Scrub, then append to a JSONL file: the shape of every capture write."""
    clean, findings = S.scrub_or_raise(text)
    store = home / "store" / "capture.jsonl"
    store.parent.mkdir(parents=True, exist_ok=True)
    with store.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps({"text": clean, "redacted": len(findings)}) + "\n")


# The plain-file shape of every capture write; the real write paths are
# PROVIDER_HOOKS below.
HOOKS: list[tuple[str, Hook]] = [
    ("plain_file_store", _hook_plain_file_store),
]


def _raw_write(text: str, home: Path) -> None:
    """Negative control: no scrub. The scan must catch every canary."""
    store = home / "store" / "raw.jsonl"
    store.parent.mkdir(parents=True, exist_ok=True)
    with store.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps({"text": text}) + "\n")


# --- the scan, in a separate process --------------------------------------------

_SCAN = r"""
import json, os, sys
job = json.load(sys.stdin)
needles = [(i, n.encode("utf-8"), n.encode("utf-16-le")) for i, n in enumerate(job["needles"])]
hits, files, size = [], 0, 0
for dirpath, _dirs, names in os.walk(job["root"]):
    for name in names:
        path = os.path.join(dirpath, name)
        with open(path, "rb") as fh:
            data = fh.read()
        files += 1
        size += len(data)
        for i, utf8, utf16 in needles:
            if utf8 in data or utf16 in data:
                hits.append({"file": os.path.relpath(path, job["root"]), "needle": i})
print(json.dumps({"files": files, "bytes": size, "hits": hits}))
"""


def scan(root: Path, needle_list: list[str]) -> dict:
    """Scan raw bytes of every file under root, from a fresh isolated interpreter."""
    proc = subprocess.run(
        [sys.executable, "-I", "-c", _SCAN],
        input=json.dumps({"root": str(root), "needles": needle_list}),
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    return json.loads(proc.stdout)


def _plant(hook: Hook, home: Path) -> list[str]:
    all_needles: list[str] = []
    for text, secret in make_canaries():
        hook(text, home)
        all_needles += needles(secret)
    return all_needles


# --- tests -----------------------------------------------------------------------

@pytest.mark.parametrize("name,hook", HOOKS, ids=[n for n, _ in HOOKS])
def test_no_canary_reaches_disk(name, hook, tmp_path):
    home = tmp_path / "home"
    home.mkdir()
    planted = _plant(hook, home)
    result = scan(home, planted)
    # Not vacuous: the hook wrote something, and what it wrote carries redactions.
    assert result["files"] >= 1 and result["bytes"] > 0
    written = b"".join(p.read_bytes() for p in home.rglob("*") if p.is_file())
    assert written.count(b"[REDACTED:") >= 20
    assert result["hits"] == [], f"{name}: canary found on disk: {result['hits']}"


def test_scan_catches_every_unscrubbed_canary(tmp_path):
    """The gate checks itself: without scrub(), every canary must be found."""
    home = tmp_path / "home"
    home.mkdir()
    canaries = make_canaries()
    for text, _ in canaries:
        _raw_write(text, home)
    # One needle per canary (the first: the whole secret, or a key block's first line).
    result = scan(home, [needles(secret)[0] for _, secret in canaries])
    found = {h["needle"] for h in result["hits"]}
    assert found == set(range(len(canaries)))


def test_scan_reads_nested_and_utf16_files(tmp_path):
    secret = "ghp_" + _body(36)
    deep = tmp_path / "a" / "b"
    deep.mkdir(parents=True)
    (deep / "wal.bin").write_bytes(b"\x00\x01" + secret.encode("utf-16-le") + b"\x00")
    result = scan(tmp_path, [secret])
    assert result["hits"] == [{"file": str(Path("a") / "b" / "wal.bin"), "needle": 0}]


def test_canaries_are_fresh_each_run():
    first = {s for _, s in make_canaries()}
    second = {s for _, s in make_canaries()}
    assert not first & second


# --- the real provider hooks, on the embedded engine -------------------------------

_ENGINE_ABSENT = _engine_gate()
_needs_engine = pytest.mark.skipif(_ENGINE_ABSENT, reason="native yantrikdb engine wheel not installed")

# Every hook writes only through its own path: the others are switched off, so a
# hook that stopped scrubbing cannot hide behind a neighbour that still does.
_QUIET = {
    "sync_user_messages": False,
    "extraction_enabled": False,
    "conversation_buffer_enabled": False,
    "compression_gist": False,
    "capture_delegations": False,
    "auto_think_on_session_end": False,
    "maintenance_cadence_turns": 0,
}


def _join_named(prefix: str, timeout: float = 30.0) -> None:
    for t in list(threading.enumerate()):
        if t.name.startswith(prefix) and t is not threading.current_thread():
            t.join(timeout)


def _join_sync(p: Any) -> None:
    if p._sync_thread is not None:
        p._sync_thread.join(60)


def _hook_sync_user(p: Any, text: str) -> None:
    p.sync_turn(text, "noted", session_id="canary")
    _join_sync(p)


def _hook_extraction(p: Any, text: str) -> None:
    # The cheap extractor fires on a handful of shapes (URLs, emails, "my X is
    # Y"); echoing the whole turn as one candidate routes every canary through
    # the extraction write path. The patched extractor runs AFTER the scrub, as
    # the real one does, so it sees whatever the provider hands it.
    p.sync_turn(text, "noted", session_id="canary")
    _join_sync(p)


def _hook_buffer(p: Any, text: str) -> None:
    # The canary as the assistant's turn: the buffer is the one path that
    # stores assistant text without the user's assent.
    p.sync_turn("what did the tool print?", text, session_id="canary")
    _join_sync(p)


def _hook_pre_compress(p: Any, text: str) -> None:
    middle = [{"role": "user", "content": text}, {"role": "assistant", "content": "done"}]
    tail = [{"role": "user", "content": text}] + [
        {"role": "assistant", "content": f"step {i}"} for i in range(5)]
    p.on_pre_compress(middle + tail)


def _hook_delegation(p: Any, text: str) -> None:
    p.on_delegation("investigate the failing deploy", text, child_session_id="child")
    _join_named("yantrikdb-delegation")


def _hook_memory_write(p: Any, text: str) -> None:
    p.on_memory_write("add", "memory", text)
    _join_named("yantrikdb-memwrite")


def _hook_auto_recall(p: Any, text: str) -> None:
    # The engine logs recall queries for knowledge-gap detection, and this
    # query is the user's message.
    p.prefetch(text, session_id="canary")
    if p._auto_recall_worker is not None:
        p._auto_recall_worker.join(60)


def _hook_remember(p: Any, text: str) -> None:
    out = json.loads(p.handle_tool_call("yantrikdb_remember", {"text": text}))
    assert out.get("stored") is True, out


def _hook_correct(p: Any, text: str) -> None:
    seeded = json.loads(p.handle_tool_call("yantrikdb_remember", {"text": "deploy notes"}))
    out = json.loads(p.handle_tool_call("yantrikdb_correct", {
        "rid": seeded["rid"], "reason": "updated", "new_text": text}))
    assert out.get("ok", True), out


def _echo_extractor(provider_module: Any, monkeypatch: Any) -> None:
    ext = importlib.import_module(f"{provider_module.__name__}.extractor")

    def echo(text: str, *, speaker: str = "user") -> list[Any]:
        return [ext.ExtractionCandidate(text=text, pattern="echo", span=(0, len(text)))]

    monkeypatch.setattr(ext, "extract_candidates", echo)


# (name, config overrides on top of _QUIET, hook, setup)
ProviderHook = tuple[str, dict[str, Any], Callable[[Any, str], None], Callable[[Any, Any], None] | None]
PROVIDER_HOOKS: list[ProviderHook] = [
    ("sync_turn", {"sync_user_messages": True}, _hook_sync_user, None),
    ("extraction", {"extraction_enabled": True}, _hook_extraction, _echo_extractor),
    ("conversation_buffer", {"conversation_buffer_enabled": True,
                             "conversation_buffer_max_turns": 200}, _hook_buffer, None),
    ("on_pre_compress", {"compression_gist": True}, _hook_pre_compress, None),
    ("on_delegation", {"capture_delegations": True}, _hook_delegation, None),
    ("on_memory_write", {}, _hook_memory_write, None),
    ("auto_recall", {"auto_recall_deadline_ms": 30000}, _hook_auto_recall, None),
    ("yantrikdb_remember", {}, _hook_remember, None),
    ("yantrikdb_correct", {}, _hook_correct, None),
]


def _run_provider_hook(
    provider_module: Any, monkeypatch: Any, home: Path, entry: ProviderHook, *, scrub: bool,
) -> list[tuple[str, str]]:
    """Plant every canary through one hook into a fresh store under ``home``; close it."""
    name, overrides, hook, setup = entry
    home.mkdir(parents=True)
    monkeypatch.setenv("YANTRIKDB_MODE", "embedded")
    monkeypatch.setenv("YANTRIKDB_DB_PATH", str(home / "yantrikdb-memory.db"))
    monkeypatch.setenv("YANTRIKDB_NAMESPACE", "canary")
    (home / "yantrikdb.json").write_text(json.dumps({**_QUIET, **overrides}), encoding="utf-8")
    if setup is not None:
        setup(provider_module, monkeypatch)
    if not scrub:
        monkeypatch.setattr(provider_module, "scrub_or_raise", lambda text, *, hex_mode="cue": (text, []))
    p = provider_module.YantrikDBMemoryProvider()
    p.initialize("canary", platform="cli", hermes_home=str(home))
    assert p._client is not None, p._init_error
    canaries = make_canaries()
    try:
        # A store with one record in it: recall paths that see an empty scope
        # may skip the engine entirely, which would make the control vacuous.
        p.handle_tool_call("yantrikdb_remember", {"text": "the deploy runs on Fridays"})
        for text, _ in canaries:
            hook(p, text)
    finally:
        p.shutdown()
        del p
        reset = getattr(sys.modules.get(f"{provider_module.__name__}.embedded"), "reset_engine_cache", None)
        if reset is not None:
            reset()
        gc.collect()
    return canaries


@_needs_engine
@pytest.mark.parametrize("entry", PROVIDER_HOOKS, ids=[e[0] for e in PROVIDER_HOOKS])
def test_no_canary_reaches_disk_through_the_provider(entry, provider_module, monkeypatch, tmp_path):
    home = tmp_path / "home"
    canaries = _run_provider_hook(provider_module, monkeypatch, home, entry, scrub=True)
    planted = [n for _, secret in canaries for n in needles(secret)]
    result = scan(home, planted)
    assert result["files"] >= 1 and result["bytes"] > 0
    # Not vacuous: the redacted text reached the store.
    written = b"".join(p.read_bytes() for p in home.rglob("*") if p.is_file())
    assert written.count(b"[REDACTED:") >= len(canaries)
    assert result["hits"] == [], f"{entry[0]}: canary found on disk: {result['hits']}"


@_needs_engine
@pytest.mark.parametrize("entry", PROVIDER_HOOKS, ids=[e[0] for e in PROVIDER_HOOKS])
def test_provider_control_without_scrub_finds_every_canary(entry, provider_module, monkeypatch, tmp_path):
    """The same hook with the scrubber replaced by the identity: the scan must see all of them."""
    home = tmp_path / "home"
    canaries = _run_provider_hook(provider_module, monkeypatch, home, entry, scrub=False)
    result = scan(home, [needles(secret)[0] for _, secret in canaries])
    found = {h["needle"] for h in result["hits"]}
    assert found == set(range(len(canaries))), (
        f"{entry[0]}: control found {len(found)} of {len(canaries)} canaries")
