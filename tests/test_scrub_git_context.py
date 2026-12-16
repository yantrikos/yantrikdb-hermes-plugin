"""Scrubber, 0.37.0: hex in git context is a commit id; secret words still win.

0.35.0 redacted every 32+ hex string without a hash cue directly before it, so the
merge SHAs in notes like ``PR #425 "..." (branch fix/x) -> <sha>`` were stored as
``[REDACTED:ambiguous_hex]`` (identifier bisect: no-cue SHAs 8/8 -> 0/8). In ``cue``
mode a git word earlier on the line now keeps a 40- or 64-character hex (SHA-1/SHA-256
shape), unless an assignment label sits right before it, or a secret or handling word is
near it. Both directions are pinned here: commit ids kept, secret-shaped hex in secret
context redacted. ``strict`` mode is unchanged. Every hex value below is random.
"""
from __future__ import annotations

import importlib.util
import random
import sys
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
_RND = random.Random(370)


def _hex(n: int) -> str:
    return "".join(_RND.choice("0123456789abcdef") for _ in range(n))


LENGTHS = (32, 40, 64)
SHA_LENGTHS = (40, 64)

KEPT = [
    # the bisect notes' no-cue shape, including a secret-looking word inside the branch name
    'yantrikos/yantrikdb PR #425 "perf(facts): pin fact_key_heads to the fact_key index" '
    "(branch fix/fact-key-heads-index) -> {h}",
    "#{n} landed: {h}",
    "Release 0.36.0 → {h}",
    "tag v0.36.0 points at {h}",
    "branch feat/identifier-recall is at {h}",
    "Fixes #{n}; see {h} for details",
    "squash-merged into main as {h}",
    "version 0.36.0 = {h}",
    "github.com/yantrikos/yantrikdb/commit/{h}",
    "Backport of PR {n}: {h}",
    "released 0.37.0 from {h}",
    "branch fix/api-token-refresh -> {h}",
    "Summary:\n- PR #{n} merged\n- branch release/v0.29.0 -> {h}\n- token budget unchanged",
    "tag: {h}",
]

REDACTED = [
    # secret words, as words
    "token {h}",
    "my github token is {h}",
    "api key: {h}",
    "the key at {h}",
    "secret: {h}",
    "password {h}",
    "Authorization: {h}",
    "Authorization: token {h}",
    "Authorization: Bearer {h}",
    "X-Api-Key: {h}",
    "session id {h}",
    "HMAC {h}",
    # assignments and env-var names
    "GITHUB_TOKEN={h}",
    "export API_KEY={h}",
    "DEPLOY_KEY {h}",
    "API_KEY_ID: {h}",
    '{{"token": "{h}"}}',
    "accessToken {h}",
    # 40-hex after ghp-style cues
    "ghp token {h}",
    "old ghp-style PAT {h}",
    "github_pat {h}",
    # git words AND secret words: the secret word wins
    "PR #{n} rotated the webhook secret to {h}",
    "release token {h}",
    "branch deploy key {h}",
    "fixes #{n}: leaked key was {h}",
    "release 0.36.0 signing key {h}",
    "tag v1.2 -> api token {h}",
    "{h} is the new API key for release 0.36.0",
    "version 2 credentials -> {h}",
    "PR #{n}: set GH_PAT to {h}",
    "squash: password {h}",
    # no context at all
    "{h}",
    "use {h} for it",
    # a bare arrow is not a git word
    "user42 -> {h}",
    # an assignment label right before the hex labels it as data
    "PR #{n} value: {h}",
    "PR #{n} val={h}",
    "release 0.36.0 id: {h}",
    # handling words on the line
    "release 0.36.0 -> {h}  # do not share",
    "branch prod -> {h} (don't share)",
    "tag v2 -> {h} confidential",
    "release 1.2 sensitive -> {h}",
    "PR #{n}: rotate {h} after the release",
    "fixes #{n}; rotated to {h}",
    # 0x-prefixed hex is a key or an address, not a git id
    "PR #{n} -> 0x{h}",
]


def _cases(templates, lengths=LENGTHS):
    out = []
    for t in templates:
        for n in lengths:
            out.append(pytest.param(t, _hex(n), id=f"{t[:40]}|{n}"))
    return out


@pytest.mark.parametrize("template,h", _cases(KEPT, SHA_LENGTHS))
def test_commit_ids_in_git_context_are_kept(template, h):
    text = template.format(h=h, n=_RND.randint(10, 999))
    clean, findings = S.scrub(text, hex_mode="cue")
    assert clean == text and findings == []


@pytest.mark.parametrize("template,h", _cases([t for t in KEPT if "/commit/" not in t], (32,)))
def test_32_hex_needs_a_real_hash_cue(template, h):
    """Git context keeps only SHA-1/SHA-256 shapes; a 32-hex value (MD5, a 128-bit token)
    is redacted unless a hash cue sits right before it."""
    text = template.format(h=h, n=_RND.randint(10, 999))
    clean, _ = S.scrub(text, hex_mode="cue")
    assert h not in clean


def test_other_hex_lengths_get_no_git_context():
    for n in (33, 39, 41, 48, 63, 65, 128):
        h = _hex(n)
        assert h not in S.scrub(f"PR #12 (branch fix/x) -> {h}", hex_mode="cue")[0], n


def test_git_word_labels_still_keep():
    h = _hex(40)
    for text in (f"#12 landed: {h}", f"tag: {h}", f"release 0.36.0 merged= {h}"):
        assert S.scrub(text, hex_mode="cue")[0] == text, text


@pytest.mark.parametrize("template,h", _cases(KEPT))
def test_strict_mode_still_redacts_them(template, h):
    text = template.format(h=h, n=_RND.randint(10, 999))
    clean, _ = S.scrub(text, hex_mode="strict")
    assert h not in clean
    assert "[REDACTED:ambiguous_hex]" in clean


@pytest.mark.parametrize("template,h", _cases(REDACTED))
@pytest.mark.parametrize("mode", ["cue", "strict"])
def test_secret_context_hex_is_redacted(template, h, mode):
    text = template.format(h=h, n=_RND.randint(10, 999))
    clean, findings = S.scrub_or_raise(text, hex_mode=mode)
    assert h not in clean, clean
    assert h[:12] not in clean          # no partial value either
    assert findings


def test_a_value_redacted_elsewhere_is_redacted_in_git_context_too():
    h = _hex(40)
    clean, _ = S.scrub(f"GITHUB_TOKEN={h}\nPR #12 (branch fix/ci) -> {h}", hex_mode="cue")
    assert h not in clean


def test_git_word_must_be_on_the_same_line_and_near():
    h = _hex(40)
    assert h not in S.scrub(f"PR #12 merged.\nvalue {h}", hex_mode="cue")[0]
    far = "PR #12 " + "x" * 80 + f" {h}"
    assert h not in S.scrub(far, hex_mode="cue")[0]


def test_secret_word_after_the_hex_on_the_line_vetoes():
    h = _hex(40)
    assert h not in S.scrub(f"release 0.36.0 {h} (the deploy token)", hex_mode="cue")[0]
    # ... but not on the next line
    text = f"release 0.36.0 -> {h}\ntoken budget raised"
    assert S.scrub(text, hex_mode="cue")[0] == text


def test_snake_case_code_names_do_not_veto_but_env_names_do():
    h = _hex(40)
    kept = f"PR #7 renamed cache_key to fact_key -> {h}"
    assert S.scrub(kept, hex_mode="cue")[0] == kept
    assert h not in S.scrub(f"PR #7 set CACHE_KEY {h}", hex_mode="cue")[0]


def test_the_residual_is_sha_shaped_only():
    h = _hex(32)
    assert h not in S.scrub(f"branch prod -> {h}", hex_mode="cue")[0]


@pytest.mark.parametrize("n", SHA_LENGTHS)
def test_known_false_keep_is_documented(n):
    """The trade-off, pinned so a change to it is a decision: a 40/64-hex secret written
    bare in git context with no label, secret word or handling word near it is kept in
    cue mode (6 of 306 secret-context template cases; strict redacts it)."""
    h = _hex(n)
    text = f"branch prod -> {h}"
    assert S.scrub(text, hex_mode="cue")[0] == text
    assert h not in S.scrub(text, hex_mode="strict")[0]
