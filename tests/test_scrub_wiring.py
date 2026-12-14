"""#160: every write path of the provider scrubs before it writes, and fails closed.

Each test drives one path through the provider with a recording client (no engine)
and checks the text that reached the client. The real-engine version, which scans
the bytes on disk, is ``tests/test_scrub_canary.py``.
"""
from __future__ import annotations

import json
import secrets
import string
import threading
from unittest.mock import patch

import pytest

_AN = string.ascii_letters + string.digits


def _tok(prefix: str = "ghp_", n: int = 36) -> str:
    """A fresh synthetic token in a real provider shape (always mixed case + digit)."""
    body = [secrets.choice(string.ascii_lowercase), secrets.choice(string.ascii_uppercase),
            secrets.choice(string.digits)] + [secrets.choice(_AN) for _ in range(n - 3)]
    secrets.SystemRandom().shuffle(body)
    return prefix + "".join(body)


class Client:
    """Records every text the provider hands to the store."""

    def __init__(self):
        self.remembered: list[tuple[str, dict]] = []
        self.turns: list[tuple[str, str]] = []
        self.queries: list[str] = []
        self.calls: list[tuple[str, tuple, dict]] = []
        self.gaps: list[dict] = []

    def remember(self, text, **kw):
        self.remembered.append((text, kw))
        return {"rid": f"r{len(self.remembered)}"}

    def record_turn(self, role, content, **kw):
        self.turns.append((role, content))
        return {}

    def recall(self, query, **kw):
        self.queries.append(query)
        return {"results": []}

    def recall_feedback(self, rid, label, **kw):
        self.calls.append(("recall_feedback", (rid, label), kw))
        return {}

    def correct(self, rid, reason, **kw):
        self.calls.append(("correct", (rid, reason), kw))
        return {"corrected_rid": rid, "revision_num": 2}

    def resolve_conflict(self, conflict_id, **kw):
        self.calls.append(("resolve_conflict", (conflict_id,), kw))
        return {"conflict_id": conflict_id}

    def task_add(self, title, **kw):
        self.calls.append(("task_add", (title,), kw))
        return {"id": "t1"}

    def task_list(self, **kw):
        return {"tasks": []}

    def knowledge_gaps(self, **kw):
        return {"gaps": self.gaps}

    def skill_define(self, **kw):
        self.calls.append(("skill_define", (), kw))
        return {"rid": "s1", "skill_id": kw.get("skill_id"), "stored": True}

    def stats(self, namespace=None):
        return {"active_memories": 1}

    def __getattr__(self, name):
        return lambda *a, **k: {}

    def all_text(self) -> str:
        parts = [t for t, _ in self.remembered] + [c for _, c in self.turns] + self.queries
        parts += [json.dumps([a, k], default=str) for _, a, k in self.calls]
        return "\n".join(parts)


@pytest.fixture
def make(provider_module):
    def build(**cfg):
        c = Client()
        p = provider_module.YantrikDBMemoryProvider()
        with patch.object(provider_module, "make_backend", return_value=c):
            p.initialize("S1", agent_workspace="ws", agent_identity="coder", platform="cli")
        for k, v in cfg.items():
            setattr(p._config, k, v)
        return p, c

    return build


def _join(prefix: str, timeout: float = 10.0) -> None:
    for t in list(threading.enumerate()):
        if t.name.startswith(prefix) and t is not threading.current_thread():
            t.join(timeout)


def _sync(p, user, assistant="ok"):
    p.sync_turn(user, assistant, session_id="S1")
    if p._sync_thread is not None:
        p._sync_thread.join(10)


def _outcomes(p):
    with p._outcome_lock:
        return dict(p._write_outcomes)


ONLY_USER = {"extraction_enabled": False, "conversation_buffer_enabled": False}
ONLY_EXTRACT = {"sync_user_messages": False, "conversation_buffer_enabled": False}
ONLY_BUFFER = {"sync_user_messages": False, "extraction_enabled": False}


# --- one test per wired path ---------------------------------------------------------

def test_sync_turn_user_write_is_scrubbed(make):
    p, c = make(**ONLY_USER)
    tok = _tok()
    _sync(p, f"I pasted {tok} by mistake")
    assert len(c.remembered) == 1
    text, kw = c.remembered[0]
    assert tok not in text and "[REDACTED:github_token]" in text
    assert kw["metadata"]["role"] == "user"


def test_extraction_scrubs_before_extracting(make):
    """The url pattern copies the URL verbatim: unscrubbed, the password is a candidate."""
    p, c = make(**ONLY_EXTRACT)
    pw = _tok("", 20)
    _sync(p, f"the dashboard is https://admin:{pw}@grafana.example.test/d/home now")
    extracted = [t for t, kw in c.remembered if kw["metadata"].get("source") == "extracted"]
    assert extracted, "the url extractor should have fired"
    assert all(pw not in t for t in extracted)
    assert any("[REDACTED:" in t for t in extracted)


def test_confirmed_assistant_extraction_is_scrubbed(make):
    """The §10.1 carve-out extracts from the PRIOR assistant turn: that text is scrubbed too."""
    p, c = make(**ONLY_EXTRACT)
    pw = _tok("", 20)
    _sync(p, "where is the dashboard", f"It is at https://admin:{pw}@grafana.example.test/d/home.")
    _sync(p, "yes")
    assert any(kw["metadata"].get("confirmed_by_user") for _, kw in c.remembered)
    assert pw not in c.all_text()


def test_conversation_buffer_scrubs_both_roles(make):
    p, c = make(**ONLY_BUFFER)
    t1, t2 = _tok(), _tok("sk_live_", 24)
    _sync(p, f"use {t1}", f"STRIPE_SECRET={t2} is set")
    assert [r for r, _ in c.turns] == ["user", "assistant"]
    assert t1 not in c.turns[0][1] and "[REDACTED:" in c.turns[0][1]
    assert t2 not in c.turns[1][1] and "[REDACTED:" in c.turns[1][1]


def _compress_messages(first_user, last_assistant, tail_text="tail"):
    middle = [{"role": "user", "content": first_user},
              {"role": "assistant", "content": last_assistant}]
    tail = [{"role": "user", "content": tail_text}] + [
        {"role": "assistant", "content": f"t{i}"} for i in range(5)]
    return middle + tail


def test_pre_compress_gist_and_query_are_scrubbed(make):
    p, c = make()
    t1, t2, t3 = _tok(), _tok("glpat-", 20), _tok("hf_", 34)
    p.on_pre_compress(_compress_messages(f"deploy with {t1}", f"pushed using {t2}", f"also {t3}"))
    gists = [t for t, kw in c.remembered if kw["metadata"].get("source") == "compression_summary"]
    assert len(gists) == 1
    assert t1 not in gists[0] and t2 not in gists[0] and "[REDACTED:" in gists[0]
    assert len(c.queries) == 1 and t3 not in c.queries[0] and "[REDACTED:" in c.queries[0]


def test_pre_compress_scrubs_before_the_200_char_clip(make):
    """A secret straddling the clip point must not survive as an unrecognisable fragment."""
    p, c = make()
    tok = _tok()
    first_user = "x" * 180 + " " + tok + " trailing words"
    p.on_pre_compress(_compress_messages(first_user, "done"))
    gist = c.remembered[0][0]
    assert tok[:16] not in gist  # the 19 characters before the clip
    assert "[REDACTED:" in gist


def test_delegation_is_scrubbed(make):
    p, c = make()
    t1, t2 = _tok(), _tok("xoxb-", 40)
    p.on_delegation(f"check the CI with {t1}", f"the slack token {t2} was rotated",
                    child_session_id="child")
    _join("yantrikdb-delegation")
    assert len(c.remembered) == 1
    text = c.remembered[0][0]
    assert t1 not in text and t2 not in text and text.count("[REDACTED:") == 2


def test_delegation_scrubs_before_the_cap(make):
    """The token straddles the cap: clipped first, its first 26 characters would survive.

    (truncate_text cuts mid-word here because the last space is before 80% of the
    budget.)
    """
    p, c = make(delegation_max_len=100)
    tok = _tok()
    p.on_delegation("task", "y" * 60 + " " + tok + " " + "z" * 60, child_session_id="child")
    _join("yantrikdb-delegation")
    text = c.remembered[0][0]
    assert tok[:12] not in text
    assert "[REDACTED:github_token]" in text and "…[truncated]" in text


def test_memory_md_mirror_is_scrubbed(make):
    p, c = make()
    tok = _tok("sk-proj-", 48)
    p.on_memory_write("add", "memory", f"OpenAI key for the project: {tok}")
    _join("yantrikdb-memwrite")
    assert len(c.remembered) == 1
    assert tok not in c.remembered[0][0] and "[REDACTED:" in c.remembered[0][0]


def test_auto_recall_query_is_scrubbed(make):
    """The engine keeps recall queries (knowledge-gap demand), and this one is the user's message."""
    p, c = make()
    tok = _tok()
    p.prefetch(f"why does {tok} fail", session_id="S1")
    w = p._auto_recall_worker
    if w is not None:
        w.join(5)
    assert c.queries and all(tok not in q for q in c.queries)
    assert "[REDACTED:github_token]" in c.queries[0]


def test_remember_tool_scrubs_and_reports_the_count(make):
    p, c = make(shared_brain_namespace="team:shared")
    t1, t2 = _tok(), _tok("hf_", 34)
    out = json.loads(p.handle_tool_call(
        "yantrikdb_remember", {"text": f"keys: {t1} and {t2} and {t1}"}))
    assert out["stored"] is True
    assert out["redacted"] == 3  # three occurrences, two distinct values
    assert t1 not in json.dumps(out) and t2 not in json.dumps(out)
    # the primary write AND the shared-brain mirror both carry the clean text
    assert len(c.remembered) == 2
    assert all(t1 not in t and t2 not in t for t, _ in c.remembered)


def test_remember_tool_reports_zero_when_nothing_was_redacted(make):
    p, c = make()
    out = json.loads(p.handle_tool_call("yantrikdb_remember", {"text": "I prefer tabs"}))
    assert out["redacted"] == 0
    assert c.remembered[0][0] == "I prefer tabs"


def test_recall_tool_query_and_feedback_are_scrubbed(make):
    p, c = make()
    tok = _tok()
    p.handle_tool_call("yantrikdb_recall", {"query": f"where did I use {tok}", "reinforce": ["r1"]})
    assert c.queries and tok not in c.all_text()
    assert any(name == "recall_feedback" for name, _, _ in c.calls)


def test_correct_tool_scrubs_new_text_and_reason(make):
    p, c = make()
    t1, t2 = _tok(), _tok("glpat-", 20)
    out = json.loads(p.handle_tool_call("yantrikdb_correct", {
        "rid": "r1", "new_text": f"the token is {t1}", "reason": f"rotated from {t2}"}))
    assert out["redacted"] == 2
    name, (rid, reason), kw = c.calls[-1]
    assert name == "correct" and t2 not in reason and t1 not in kw["new_text"]


def test_resolve_conflict_merge_text_is_scrubbed(make):
    p, c = make()
    tok = _tok()
    out = json.loads(p.handle_tool_call("yantrikdb_resolve_conflict", {
        "conflict_id": "c1", "strategy": "merge", "new_text": f"merged: {tok}"}))
    assert out["redacted"] == 1
    assert tok not in c.all_text()


def test_task_title_and_skill_body_are_scrubbed(make):
    p, c = make(skills_enabled=True)
    t1, t2 = _tok(), _tok("npm_", 36)
    p.handle_tool_call("yantrikdb_tasks", {"action": "add", "title": f"rotate {t1}"})
    p.handle_tool_call("yantrikdb_skill_define", {
        "skill_id": "publish_pkg", "skill_type": "procedure", "applies_to": ["release"],
        "body": f"npm config set //registry.npmjs.org/:_authToken={t2}"})
    names = [n for n, _, _ in c.calls]
    assert "task_add" in names and "skill_define" in names
    assert t1 not in c.all_text() and t2 not in c.all_text()


def test_gap_task_titles_are_scrubbed(make):
    p, c = make(gap_detection=True)
    tok = _tok()
    c.gaps = [{"query": f"what is {tok} for"}]
    p._auto_gap_tasks()
    titles = [a[0] for n, a, _ in c.calls if n == "task_add"]
    assert len(titles) == 1 and tok not in titles[0] and "[REDACTED:" in titles[0]


# --- fail closed ---------------------------------------------------------------------

@pytest.fixture
def broken_scrub(provider_module, monkeypatch):
    def boom(text, *, hex_mode="cue"):
        raise provider_module.ScrubError("scrub failed: RuntimeError")
    monkeypatch.setattr(provider_module, "scrub_or_raise", boom)


def test_scrub_error_writes_nothing_on_any_automatic_path(make, broken_scrub, caplog):
    p, c = make(gap_detection=True)
    tok = _tok()
    _sync(p, f"text with {tok}", f"answer with {tok}")
    p.on_pre_compress(_compress_messages(f"first {tok}", f"last {tok}", f"tail {tok}"))
    p.on_delegation(f"task {tok}", f"result {tok}", child_session_id="child")
    _join("yantrikdb-delegation")
    p.on_memory_write("add", "user", f"remember {tok}")
    _join("yantrikdb-memwrite")
    assert p.prefetch(f"query {tok}", session_id="S1") == ""
    c.gaps = [{"query": f"gap {tok}"}]
    p._auto_gap_tasks()

    assert c.remembered == [] and c.turns == [] and c.queries == []
    assert not [n for n, _, _ in c.calls if n == "task_add"]
    out = _outcomes(p)
    for path in ("sync.user", "sync.extract", "compress.gist", "compress.query",
                 "delegation", "memory_md", "auto_recall.query", "gap_task"):
        assert out.get(f"{path}|failed|scrub-error", 0) >= 1, (path, out)
    assert out.get("sync.buffer|failed|scrub-error") == 2  # user and assistant
    # spans settle: nothing is left in flight
    with p._outcome_lock:
        assert not any(p._write_inflight.values()), p._write_inflight
    # the miss is visible in stats, and no log line carries the text
    stats = json.loads(p.handle_tool_call("yantrikdb_stats", {}))
    assert stats["write_outcomes"]["sync.user|failed|scrub-error"] == 1
    assert tok not in caplog.text


@pytest.mark.parametrize("tool,args", [
    ("yantrikdb_remember", {"text": "secret stuff"}),
    ("yantrikdb_recall", {"query": "secret stuff"}),
    ("yantrikdb_correct", {"rid": "r1", "reason": "fix", "new_text": "secret stuff"}),
    ("yantrikdb_resolve_conflict", {"conflict_id": "c1", "strategy": "merge", "new_text": "x"}),
    ("yantrikdb_tasks", {"action": "add", "title": "secret stuff"}),
])
def test_scrub_error_fails_the_tool_and_writes_nothing(make, broken_scrub, tool, args):
    p, c = make()
    out = json.loads(p.handle_tool_call(tool, args))
    assert out["ok"] is False and "could not be checked for secrets" in out["error"]
    assert "secret stuff" not in json.dumps(out)
    assert c.remembered == [] and c.queries == [] and c.calls == []
    name = tool.removeprefix("yantrikdb_")
    assert _outcomes(p).get(f"tool.{name}|failed|scrub-error") == 1


def test_no_setting_turns_scrubbing_off(client_module):
    """The maintainer decision (#168): always on. Guard against a switch creeping in."""
    fields = {f for f in client_module.YantrikDBConfig.__dataclass_fields__}
    assert "scrub_hex_mode" in fields
    assert not [f for f in fields if "scrub" in f and f != "scrub_hex_mode"]


# --- hex mode ------------------------------------------------------------------------

_SHA = "3f786850e387550fdab836ed7e6dc881de23001b"


def test_hex_mode_defaults_to_cue_and_keeps_a_cued_sha(make):
    p, c = make(**ONLY_USER)
    assert p._config.scrub_hex_mode == "cue"
    _sync(p, f"the fix landed in commit {_SHA} yesterday")
    assert _SHA in c.remembered[0][0]


def test_hex_mode_strict_redacts_a_cued_sha(make):
    p, c = make(scrub_hex_mode="strict", **ONLY_USER)
    _sync(p, f"the fix landed in commit {_SHA} yesterday")
    assert _SHA not in c.remembered[0][0] and "[REDACTED:ambiguous_hex]" in c.remembered[0][0]


def test_hex_mode_cue_still_redacts_bare_hex(make):
    p, c = make(**ONLY_USER)
    _sync(p, f"the value is {_SHA}")
    assert _SHA not in c.remembered[0][0]


@pytest.mark.parametrize("raw,expected", [
    (None, "cue"), ("", "cue"), ("cue", "cue"), ("STRICT", "strict"), (" strict ", "strict"),
    ("off", "strict"), ("none", "strict"),
])
def test_hex_mode_from_env(client_module, monkeypatch, raw, expected):
    if raw is None:
        monkeypatch.delenv("YANTRIKDB_SCRUB_HEX_MODE", raising=False)
    else:
        monkeypatch.setenv("YANTRIKDB_SCRUB_HEX_MODE", raw)
    assert client_module.YantrikDBConfig.from_env().scrub_hex_mode == expected


@pytest.mark.parametrize("raw,expected", [("strict", "strict"), ("cue", "cue"), ("bogus", "strict")])
def test_hex_mode_from_config_file(client_module, monkeypatch, tmp_path, raw, expected):
    monkeypatch.delenv("YANTRIKDB_SCRUB_HEX_MODE", raising=False)
    (tmp_path / "yantrikdb.json").write_text(json.dumps({"scrub_hex_mode": raw}), encoding="utf-8")
    assert client_module.YantrikDBConfig.load(tmp_path).scrub_hex_mode == expected


def test_hex_mode_runtime_garbage_reads_as_strict(make):
    p, c = make(scrub_hex_mode="nonsense", **ONLY_USER)
    _sync(p, f"the fix landed in commit {_SHA} yesterday")
    assert _SHA not in c.remembered[0][0]


def test_hex_mode_is_in_the_config_schema(provider_module):
    schema = provider_module.YantrikDBMemoryProvider().get_config_schema()
    entry = next(e for e in schema if e["key"] == "scrub_hex_mode")
    assert entry["default"] == "cue" and entry["env_var"] == "YANTRIKDB_SCRUB_HEX_MODE"
