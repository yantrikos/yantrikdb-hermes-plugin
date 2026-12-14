"""Canary gate for the secret scrubber (#160).

Synthetic canary secrets, fresh on every run, are planted through each write
hook into a temporary home. A **separate process** then reads the raw bytes of
every file under that home and fails on any trace of a canary. One hit fails
the release.

Why a separate process: the scan must never open SQLite (stdlib ``sqlite3``)
in a process that also has the engine loaded; two SQLite libraries in one
process corrupt stores. Reading raw bytes in a fresh ``python -I`` keeps the
scan independent of whatever the hooks loaded.

The scrubber is not wired into the provider yet, so ``HOOKS`` holds one hook:
scrub, then a plain file write. A wiring PR adds an entry per write path
(``sync_turn``, extraction, the conversation buffer, the compression gist,
delegations, the MEMORY.md mirror, ``yantrikdb_remember``) and every test
below runs against it unchanged.
"""
from __future__ import annotations

import importlib.util
import json
import secrets
import string
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

import pytest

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


# A wiring PR adds ("sync_turn", ...), ("extract", ...), ... here.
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
