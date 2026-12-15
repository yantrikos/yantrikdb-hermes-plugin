"""Secret scrubber (#160): shared vectors, invariants and the fail-closed contract.

The vectors live in ``tests/scrub_vectors.json`` so an engine-side port can be
held to the same cases. Every secret in them is synthetic (random bodies).
"""
from __future__ import annotations

import dataclasses
import importlib.util
import json
import re
import statistics
import sys
import time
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
    sys.modules[_MOD_NAME] = mod  # dataclasses resolve their module through sys.modules
    spec.loader.exec_module(mod)
    return mod


S = _load_scrub()
VECTORS = json.loads((Path(__file__).parent / "scrub_vectors.json").read_text(encoding="utf-8"))
MARK = VECTORS["marker"]
PLACEHOLDER = re.compile(r"\[REDACTED:[a-z0-9_]+\]")


def _build(v: dict, key: str = "template") -> tuple[str, str]:
    secret = "".join(v["secret"])
    return v[key].replace(MARK, secret), secret


def _fragments(secret: str, width: int = 12) -> list[str]:
    """Every ``width``-character slice of the secret (the whole secret if shorter)."""
    if len(secret) <= width:
        return [secret]
    return [secret[i : i + width] for i in range(len(secret) - width + 1)]


POSITIVES = VECTORS["positives"]
BENIGN = VECTORS["benign"]


# --- the vector file itself -------------------------------------------------

def test_vector_ids_are_unique_and_secrets_are_planted():
    ids = [v["id"] for v in POSITIVES] + [v["id"] for v in VECTORS["known_misses"]]
    assert len(ids) == len(set(ids))
    for v in POSITIVES + VECTORS["known_misses"]:
        text, secret = _build(v)
        assert secret and secret in text, v["id"]
    # Enough breadth to mean something: many kinds, many contexts.
    assert len({v["kind"] for v in POSITIVES}) >= 20
    assert len({v["context"] for v in POSITIVES}) >= 10


# --- positives ---------------------------------------------------------------

@pytest.mark.parametrize("v", POSITIVES, ids=[v["id"] for v in POSITIVES])
def test_positive_vector_is_removed(v):
    text, secret = _build(v)
    clean, findings = S.scrub(text)
    assert findings, "nothing was redacted"
    leaked = [f for f in _fragments(secret) if f in clean]
    assert not leaked, f"{len(leaked)} fragment(s) of the secret survived: {clean!r}"
    assert PLACEHOLDER.search(clean)


@pytest.mark.parametrize("v", POSITIVES, ids=[v["id"] for v in POSITIVES])
def test_positive_vector_is_removed_in_strict_mode_too(v):
    text, secret = _build(v)
    clean, _ = S.scrub(text, hex_mode="strict")
    assert secret not in clean


@pytest.mark.parametrize(
    "v",
    [
        pytest.param(v, marks=pytest.mark.xfail(strict=True, reason=v["why"]), id=v["id"])
        for v in VECTORS["known_misses"]
    ],
)
def test_known_miss_still_missed(v):
    """Documented gaps. If one starts passing, move it into ``positives``."""
    text, secret = _build(v)
    clean, _ = S.scrub(text)
    assert secret not in clean


@pytest.mark.parametrize("v", VECTORS["exact"], ids=[str(i) for i in range(len(VECTORS["exact"]))])
def test_exact_output_pins_the_placeholder_kind(v):
    text, _ = _build(v, key="input")
    assert S.scrub(text)[0] == v["expected"]


# --- benign ------------------------------------------------------------------

@pytest.mark.parametrize("v", BENIGN, ids=[v["id"] for v in BENIGN])
def test_benign_vector_is_unchanged(v):
    clean, findings = S.scrub(v["text"])
    assert clean == v["text"]
    assert findings == []


# --- findings ----------------------------------------------------------------

def test_finding_has_no_field_that_could_hold_the_secret():
    names = [f.name for f in dataclasses.fields(S.Finding)]
    assert names == ["rule", "start", "end", "placeholder"]
    with pytest.raises(dataclasses.FrozenInstanceError):
        S.Finding("r", 0, 1, "[REDACTED:r]").rule = "x"  # type: ignore[misc]


@pytest.mark.parametrize("v", POSITIVES, ids=[v["id"] for v in POSITIVES])
def test_findings_never_contain_the_secret(v):
    text, secret = _build(v)
    clean, findings = S.scrub(text)
    for f in findings:
        assert isinstance(f.start, int) and isinstance(f.end, int)
        assert f.placeholder == f"[REDACTED:{f.rule}]"
        for fragment in _fragments(secret):
            assert fragment not in repr(f)
            assert fragment not in f.rule and fragment not in f.placeholder


@pytest.mark.parametrize("v", POSITIVES, ids=[v["id"] for v in POSITIVES])
def test_findings_spans_rebuild_the_clean_text(v):
    """Positions refer to the original text: replacing them reproduces the output."""
    text, _ = _build(v)
    clean, findings = S.scrub(text)
    out, pos = [], 0
    for f in findings:
        assert pos <= f.start < f.end <= len(text)
        out += [text[pos : f.start], f.placeholder]
        pos = f.end
    out.append(text[pos:])
    assert "".join(out) == clean


def test_a_secret_named_once_is_redacted_where_it_is_repeated_bare():
    secret = "Qx7" + "kLm2Vb9TzR4"
    text = f"export DB_PASSWORD={secret}\nthen I typed {secret} at the prompt"
    clean, findings = S.scrub(text)
    assert secret not in clean
    assert len(findings) == 2


# --- idempotence and determinism ---------------------------------------------

_ALL_TEXTS = (
    [_build(v)[0] for v in POSITIVES]
    + [v["text"] for v in BENIGN]
    + [v["text"] for v in VECTORS["hex_cases"]]
)


@pytest.mark.parametrize("mode", ["cue", "strict"])
def test_scrub_is_idempotent(mode):
    for text in _ALL_TEXTS:
        clean, _ = S.scrub(text, hex_mode=mode)
        again, findings = S.scrub(clean, hex_mode=mode)
        assert again == clean, text
        assert findings == [], text


def test_scrub_is_deterministic():
    for text in _ALL_TEXTS:
        assert S.scrub(text) == S.scrub(text)


# --- hex: cue versus strict --------------------------------------------------

@pytest.mark.parametrize("v", VECTORS["hex_cases"], ids=[v["id"] for v in VECTORS["hex_cases"]])
def test_hex_cue_mode(v):
    clean, _ = S.scrub(v["text"], hex_mode="cue")
    if v["cue_kept"]:
        assert clean == v["text"]
    else:
        assert "[REDACTED:ambiguous_hex]" in clean


@pytest.mark.parametrize("v", VECTORS["hex_cases"], ids=[v["id"] for v in VECTORS["hex_cases"]])
def test_hex_strict_mode_redacts_every_long_hex(v):
    clean, _ = S.scrub(v["text"], hex_mode="strict")
    assert "[REDACTED:ambiguous_hex]" in clean
    assert not re.search(r"[0-9a-fA-F]{32,}", clean)


@pytest.mark.parametrize("mode", ["cue", "strict"])
def test_short_shas_are_never_touched(mode):
    for text in VECTORS["short_sha"]:
        assert S.scrub(text, hex_mode=mode) == (text, [])


def test_benign_hashes_fall_to_strict_mode():
    """The cue is what keeps them: strict mode must not inherit the benign list."""
    text = next(v["text"] for v in BENIGN if v["id"] == "git_checkout")
    assert S.scrub(text, hex_mode="cue")[0] == text
    assert "[REDACTED:ambiguous_hex]" in S.scrub(text, hex_mode="strict")[0]


def test_unknown_hex_mode_is_refused():
    with pytest.raises(ValueError):
        S.scrub("x", hex_mode="loose")


# --- fail closed --------------------------------------------------------------

def test_scrub_or_raise_returns_what_scrub_returns():
    text, _ = _build(POSITIVES[0])
    assert S.scrub_or_raise(text) == S.scrub(text)


def test_a_failing_rule_surfaces_as_scrub_error(monkeypatch):
    def boom(val, m):
        raise RuntimeError("rule bug")

    broken = S._Rule("broken", re.compile(r"t"), anchors=("t",), check=boom)
    monkeypatch.setattr(S, "_STRUCTURE_RULES", (*S._STRUCTURE_RULES, broken))
    secret = "ghp_" + "Zr8" * 12
    with pytest.raises(S.ScrubError) as exc:
        S.scrub_or_raise(f"the token {secret}")
    assert secret not in str(exc.value)
    assert isinstance(exc.value.__cause__, RuntimeError)


@pytest.mark.parametrize("bad", [None, b"bytes", 42])
def test_non_text_input_surfaces_as_scrub_error(bad):
    with pytest.raises(S.ScrubError):
        S.scrub_or_raise(bad)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        S.scrub(bad)  # type: ignore[arg-type]


def test_a_surviving_value_breaks_the_postcondition(monkeypatch):
    """A scrubber bug that reports a finding but leaves the value must not pass."""
    text = "password=Hx92kLmqZt"

    def leaky(t, *, hex_mode="cue"):
        return t, [S.Finding("secret_assignment", 9, len(t), "[REDACTED:secret_assignment]")]

    monkeypatch.setattr(S, "scrub", leaky)
    with pytest.raises(S.ScrubError) as exc:
        S.scrub_or_raise(text)
    assert "Hx92kLmqZt" not in str(exc.value)


def test_fail_closed_caller_writes_nothing(monkeypatch):
    """The contract a wiring PR must follow: on ScrubError, store nothing and count it."""
    stored: list[str] = []
    counters = {"scrub-error": 0}

    def write(text: str) -> None:
        try:
            clean, _ = S.scrub_or_raise(text)
        except S.ScrubError:
            counters["scrub-error"] += 1
            return
        stored.append(clean)

    write("plain text")
    assert stored == ["plain text"]

    def broken(t, *, hex_mode="cue"):
        raise MemoryError

    monkeypatch.setattr(S, "scrub", broken)
    write("export GITHUB_TOKEN=ghp_" + "Ab3" * 12)
    assert stored == ["plain text"]
    assert counters["scrub-error"] == 1


# --- speed and adversarial input ---------------------------------------------

def _typical_message() -> str:
    para = (
        "I looked at the failing test again. The merge commit is "
        "9fceb02d0ae598e95dc970b74767f19372d61af8 and the regression appeared after we "
        "changed crates/yantrikdb-core/src/engine/recall.rs:412. Running `pytest -q` gives "
        "==== 412 passed, 3 skipped in 58.21s ====. See "
        "https://github.com/example-org/example-repo/pull/412#issuecomment-2219988776.\n"
        "```python\ndef load(cfg):\n    token = os.environ['SERVICE_TOKEN']\n"
        "    return Client(base_url=cfg.url, timeout=30)\n```\n"
    )
    return (para * 6)[:2048]


def test_scrub_is_fast_on_a_typical_message():
    # Measured at ~0.25 ms on a dev box; the bound only catches a regression
    # by an order of magnitude, not CI noise.
    text = _typical_message()
    S.scrub(text)
    times = []
    for _ in range(30):
        t0 = time.perf_counter()
        S.scrub(text)
        times.append(time.perf_counter() - t0)
    assert statistics.median(times) < 0.005


_N = 50_000
_ADVERSARIAL = {
    "url_without_at": "x://:" * (_N // 5),
    "cookie_without_equals": "cookie: " * (_N // 8),
    "assignment_chain": "token=" * (_N // 6),
    "flag_chain": "-token=" * (_N // 7),
    "provider_prefix_chain": "sk-" * (_N // 3),
    "jwt_prefix_chain": "eyJ" * (_N // 3),
    "ampersands": "&a" * (_N // 2),
    "dashes": "- " * (_N // 2),
    "digit_colons": "123456789:" * (_N // 10),
    "base64_run": "aB3+" * (_N // 4),
    "unterminated_key": "-----BEGIN RSA PRIVATE KEY-----\n" + "A" * _N,
}


@pytest.mark.parametrize("name", list(_ADVERSARIAL))
def test_adversarial_input_stays_linear(name):
    # ~10-50 ms each on a dev box. A quadratic rule takes seconds here.
    t0 = time.perf_counter()
    S.scrub(_ADVERSARIAL[name])
    assert time.perf_counter() - t0 < 2.0
