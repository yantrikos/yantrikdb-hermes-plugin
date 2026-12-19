"""Secret scrubbing for text before it reaches the memory store (issue #160).

``scrub(text)`` returns ``(clean_text, findings)``. Each secret-looking value
is replaced by a typed placeholder such as ``[REDACTED:github_token]``.
``Finding`` records the rule, the span in the *original* text and the
placeholder. It never holds the secret itself.

The provider runs it on every write path, always (no off switch; #160, #168),
with ``hex_mode`` from the ``scrub_hex_mode`` setting (default ``cue``). Callers
must **fail closed**: use ``scrub_or_raise()`` and write nothing when it raises
``ScrubError``.

Rules run in a fixed order, and where two spans tie the earlier rule names
the placeholder:

1. Structure: private key blocks, URL credentials, ``Authorization`` /
   ``Cookie`` / API-key headers, ``Bearer`` tokens, secret-named CLI flags,
   assignments to a key whose name *ends* in a secret word (env, JSON,
   escaped JSON and YAML shapes), secret query parameters, and "the password
   is X" phrases.
2. Provider formats: GitHub, GitLab, Docker, OpenAI, Anthropic, AWS key ids,
   Google, Slack, Stripe, Hugging Face, npm, PyPI, SendGrid, Telegram,
   Discord and JWTs.
3. Fallback: a 32+ character token that mixes lower case, upper case and
   digits, switches character class like a random string (paths, slugs and
   CamelCase names do not), and carries at least 4.0 bits of entropy per
   character. In a URL it applies per path segment and not to the query
   string, where only secret-named parameters are redacted.

Hex is an encoding, not a classification: a commit SHA and an old 40-hex
token look the same. In ``hex_mode="cue"`` a 32+ hex string survives next to
a hash cue (``commit``, ``sha256:``, ``digest``, ``oid``, git operations), as
a ``sha256sum``-style line, inside a URL path, or (0.37.0) in git context: a
40- or 64-character hex (a SHA-1/SHA-256 shape, no ``0x``) with a git word
earlier on its line (``#123``, ``PR``, ``branch``, ``tag``, ``release``,
``version``, ``fixes``, ``squash``, ``/commit/``), no assignment label right
before it (``value:``, ``id=``; git words such as ``landed:`` excepted), no
secret word (``token``, ``key``, ``secret``, ``password``, ``auth``,
``DEPLOY_KEY``, ...) near it and no handling word (``do not share``,
``confidential``, ``sensitive``, ``rotate``) on its line. Every other one is
redacted as ``ambiguous_hex``. ``hex_mode="strict"`` redacts all 32+ hex.
Short SHAs (under 32 characters) are never touched. A 40/64-hex secret written
bare in git context with none of those words ("branch prod -> <hex>") is kept:
that is the cost of keeping commit ids, and ``strict`` is the setting that does
not pay it.

Once a value is found anywhere, every other occurrence of it (8+ characters)
is redacted too, so a secret named once in an assignment does not survive
where it is repeated bare.

Placeholders (``<your-key>``, ``${VAR}``, ``changeme``), code expressions
(``os.environ[...]``, ``req.body.accessToken``) and file paths are not values
and are left alone.

Every pattern is bounded: a single value longer than its rule's cap (1024
characters for most) is redacted up to the cap, and adversarial input stays
linear. A typical 2 KB message takes about 0.25 ms.

Pure stdlib, deterministic, no network. The shared test vectors live in
``tests/scrub_vectors.json`` so a later engine-side port is held to the same
cases.
"""
from __future__ import annotations

import math
import re
from collections.abc import Callable
from dataclasses import dataclass

__all__ = ["HEX_MODES", "Finding", "ScrubError", "scrub", "scrub_or_raise"]

HEX_MODES = ("cue", "strict")

# Values shorter than this are not propagated to other occurrences, and the
# postcondition in scrub_or_raise() does not check them: a 3-character URL
# password would otherwise wipe every "pass" in the text.
_PROPAGATE_MIN = 8


@dataclass(frozen=True, slots=True)
class Finding:
    """One redaction. Positions refer to the original text; the value is not kept."""

    rule: str
    start: int
    end: int
    placeholder: str


class ScrubError(RuntimeError):
    """Scrubbing failed. The caller must not store the text."""


# ---------------------------------------------------------------------------
# Shared pieces
# ---------------------------------------------------------------------------

# A key is secret-named when its name ENDS in one of these words (plus a short
# tail): "tokenizedText", "token_budget" and "passwordless" are not keys. A bare
# "pass" counts only as a whole word part (DB_PASS), never inside "bypass".
_SECRET_WORD = (
    r"pass(?:word|wd|phrase|code)|(?<![A-Za-z])pass|pwd|secret|token|api[_-]?key|access[_-]?key|"
    r"private[_-]?key|(?:signing|encryption|master)[_-]?key|credentials?|dsn|"
    r"conn(?:ection)?[_-]?str(?:ing)?"
)
_KEY_TAIL = r"(?:s|[_-]?(?:id|key|value|secret|token|[0-9]{1,3}))?"

_PLACEHOLDER_CI = re.compile(
    r"^(?:<.*|\$\{?[A-Za-z_][A-Za-z0-9_]*\}?|\$\(.*|\{.*|"
    r"%[A-Za-z_]+%|x{3,}|\*{3,}|\.{3,}|none|null|nil|true|false|yes|no|required|optional|"
    r"changeme|redacted|password|passwd|pass|secret|token|api[_-]?key|your[_-].*|example.*|"
    r".*(?:\.{3}|\u2026)|\[REDACTED:[a-z0-9_]+\])$",
    re.I,
)
# An all-caps name is a metavar or an env var name (--token TOKEN), not a value.
_PLACEHOLDER_CAPS = re.compile(r"^[A-Z]+(?:_[A-Z]+)*$")
# Attribute access (req.body.token), paths (crate::graph::tokenize), calls,
# subscripts, generics and a name closing a call (os.environ[...], getenv(...),
# Option<[u8; 32]>, token})}).
_CODE_EXPR = re.compile(
    r"^(?:[A-Za-z_][A-Za-z0-9_]*(?:(?:\.|::)[A-Za-z_][A-Za-z0-9_]*)+[;,)]?"
    r"|[A-Za-z_][\w.:]*[\[(<].*|[A-Za-z_]\w*[)\]}].*)$"
)
_PATHISH = re.compile(r"^(?:\.{0,2}/|~/|[A-Za-z]:\\)[\w./\\:-]*$")
_NOT_LETTER_OR_SEP = re.compile(r"[^A-Za-z_\-]")
# camelCase / PascalCase made of real word humps (squareAccessToken) is an identifier.
_CAMEL_WORDS = re.compile(r"^(?:[a-z]{2,}|[A-Z][a-z]{2,})(?:[A-Z][a-z]{2,})+$")
_HEX = re.compile(r"^[0-9a-fA-F]+$")
_UUIDISH = re.compile(r"^[0-9a-fA-F\-]+$")
_ENTROPY_MIN = 4.0
# Random base64 switches character class (lower/upper/digit/other) at ~65% of
# positions; paths and CamelCase identifiers at ~20%.
_RANDOM_SWITCH_RATE = 0.4
_SEPARATORS = re.compile(r"[/_\-]")


def _char_class(c: str) -> int:
    if c.islower():
        return 0
    if c.isupper():
        return 1
    if c.isdigit():
        return 2
    return 3


# Per-character Python loops look at no more than this many characters, so a
# long adversarial value costs a bounded amount per match.
_INSPECT = 256


def _switches(s: str) -> int:
    s = s[:_INSPECT]
    return sum(1 for a, b in zip(s, s[1:], strict=False) if _char_class(a) != _char_class(b))


def _switch_rate(s: str) -> float:
    s = s[:_INSPECT]
    return _switches(s) / (len(s) - 1) if len(s) > 1 else 0.0


def _classes(s: str) -> int:
    return (
        any(c.islower() for c in s) + any(c.isupper() for c in s) + any(c.isdigit() for c in s)
    )


def _entropy(s: str) -> float:
    n = len(s)
    counts: dict[str, int] = {}
    for ch in s:
        counts[ch] = counts.get(ch, 0) + 1
    return -sum((c / n) * math.log2(c / n) for c in counts.values())


def _is_placeholder(val: str) -> bool:
    return bool(_PLACEHOLDER_CI.match(val) or _PLACEHOLDER_CAPS.match(val))


def _is_code_expr(val: str) -> bool:
    if not _CODE_EXPR.match(val):
        return False
    # "a.b.c" where a segment is random-looking is a token with dots (a JWT
    # without dashes), not attribute access.
    head = re.split(r"[\[(<]", val, maxsplit=1)[0]
    return not any(
        len(seg) >= 12 and _classes(seg) == 3 and _switch_rate(seg) >= _RANDOM_SWITCH_RATE
        for seg in re.split(r"\.|::", head)
    )


def _is_high_entropy_secret(tok: str) -> bool:
    if _HEX.match(tok) or _UUIDISH.match(tok):
        return False  # hex is handled by the hash-cue pass; UUIDs are identifiers
    if _classes(tok) < 3:
        return False  # snake_case identifiers, kebab-case slugs, long lowercase words
    if _switch_rate(_SEPARATORS.sub("", tok)) < _RANDOM_SWITCH_RATE:
        # paths, slugs, run ids and CamelCase names: words and numbers, not random
        # characters. (A word-shape regex does worse: it also matches runs such
        # as "YifwlgjUwjzpcv" inside random tokens.)
        return False
    return _entropy(tok) >= _ENTROPY_MIN


def _value_shaped(val: str) -> bool:
    """True when a value in a secret-named slot looks like a secret, not prose.

    "the token: expired" and "password = wrong" are prose. A value counts when
    it has a digit or a symbol, switches case like a random string (but is not
    a camelCase identifier), or is a long unbroken run of letters (a passphrase).
    """
    if _NOT_LETTER_OR_SEP.search(val):
        return True
    letters = val.replace("_", "").replace("-", "")  # profile-b-token is words, not case noise
    if _switches(letters) >= 4 and not _CAMEL_WORDS.match(letters):
        return True
    return len(val) >= 20 and "_" not in val and "-" not in val


def _not_a_value(val: str) -> bool:
    if _is_placeholder(val) or _is_code_expr(val) or val.endswith(":"):
        return True  # a placeholder, a code expression, or a nested YAML key
    # A path has at least two separators (/run/secrets/db, C:\keys\x); one
    # leading slash on a random string is base64, not a path.
    if not _PATHISH.match(val) or val.count("/") + val.count("\\") < 2:
        return False
    return not _is_high_entropy_secret(val)


# ---------------------------------------------------------------------------
# Rules
# ---------------------------------------------------------------------------

# check(value, match) -> bool decides whether a matched value is redacted.
_Check = Callable[[str, "re.Match[str]"], bool]


@dataclass(frozen=True, slots=True)
class _Rule:
    """One pattern.

    Speed: Python's ``re`` cannot skip ahead on a pattern that starts with
    ``\\b``, a lookbehind or a case-insensitive word, so trying 30 such
    patterns at every position of a 2 KB message costs milliseconds. Instead a
    rule names its ``anchors``, the literal strings a match must start with.
    ``str.find`` locates them and the pattern is tried only there. ``guard``
    replaces the leading ``\\b``: "w" means the character before the match
    must not be a word character, "w-" adds the hyphen. A rule without anchors
    is scanned with ``search`` (its pattern starts with a character class,
    which ``re`` can skip on).
    """

    name: str
    rx: re.Pattern[str]
    anchors: tuple[str, ...] = ()
    lower: bool = False  # anchors are looked up in the ASCII-lowercased text
    guard: str = ""
    check: _Check | None = None


def _ctx_value(min_len: int, shaped: bool) -> _Check:
    def check(val: str, m: re.Match[str]) -> bool:
        if len(val) < min_len or _not_a_value(val):
            return False
        return not shaped or _value_shaped(val)

    return check


_shaped_value_8 = _ctx_value(8, True)


def _assignment_check(val: str, m: re.Match[str]) -> bool:
    if m.lastgroup != "v" and (val[0].isspace() or val[0] in "+.,);"):
        return False  # "KEY=" + expr: the quote closed a string literal, it did not open a value
    if not _shaped_value_8(val, m):
        return False
    # max_tokens=128000000 is a count, not a secret.
    return not (m.group("key").lower().endswith("tokens") and val.isdigit())


def _flag_check(val: str, m: re.Match[str]) -> bool:
    if val.startswith("-") or val.isdigit():
        return False  # the next flag (--no-password --verbose), or -u 1000:1000
    return len(val) >= 3 and not _not_a_value(val)


def _url_cred_check(val: str, m: re.Match[str]) -> bool:
    s = m.start()
    if s == 0 or not m.string[s - 1].isalnum():
        return False  # no scheme before "://"
    # host:8080/path@x is a port and a path, not user:password.
    return not re.match(r"\d{1,5}(?:/|$)", val) and not _is_placeholder(val)


_DIGIT = re.compile(r"[0-9]")
_UPPER = re.compile(r"[A-Z]")


def _query_check(val: str, m: re.Match[str]) -> bool:
    if _not_a_value(val):
        return False
    return len(val) >= 16 or bool(_DIGIT.search(val))


def _raw_auth_check(val: str, m: re.Match[str]) -> bool:
    return bool(_DIGIT.search(val)) and not _not_a_value(val)


def _has_digit_and_upper(val: str, m: re.Match[str]) -> bool:
    return bool(_DIGIT.search(val) and _UPPER.search(val))


def _not_placeholder(val: str, m: re.Match[str]) -> bool:
    return not _is_placeholder(val)


# Every repeat is bounded (a value longer than the bound is redacted up to it)
# and possessive (++, *+, {m,n}+) wherever a failed match could backtrack, so
# a rule costs a bounded amount per anchor even on adversarial input.
#
# Quoted values run to the closing quote (passphrases with spaces, passwords
# with ';' or ','); unquoted values stop at whitespace, quotes and separators.
_VALUE = (
    r"(?:\\?\"(?P<vd>[^\"\\\r\n]{1,1024})|'(?P<vs>[^'\r\n]{1,1024})"
    r"|(?P<v>[^\s\"'`,;&]{1,1024}))"
)
_END = r"(?![A-Za-z0-9_\-])"
_AUTH_PREFIX = r"(?i)authorization\\?[\"']?[ \t]*[:=][ \t]*\\?[\"']?"
_API_KEY_HEADERS = (
    "x-api-key", "api-key", "x-auth-token", "x-access-token", "x-api-token",
    "private-token", "x-amz-security-token", "x-goog-api-key",
)

_STRUCTURE_RULES: tuple[_Rule, ...] = (
    _Rule(
        "private_key",
        re.compile(
            r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY(?: BLOCK)?-----.*?"
            # unterminated (a truncated paste): up to the next blank line, or the end
            r"(?:-----END [A-Z0-9 ]*PRIVATE KEY(?: BLOCK)?-----|(?=\n[ \t]*\r?\n)|\Z)",
            re.S,
        ),
        anchors=("-----BEGIN ",),
    ),
    _Rule(
        "url_credentials",
        # scheme://user:password@ -- the user may be empty (redis://:pw@host)
        re.compile(r"://[^\s:/@]{0,64}+:(?P<v>[^\s@]{3,256}+)@"),
        anchors=("://",),
        check=_url_cred_check,
    ),
    _Rule(
        "auth_header",
        re.compile(
            _AUTH_PREFIX + r"(?:bearer|basic|token|digest|apikey|api-key|sso-key)[ \t]+"
            r"(?P<v>[A-Za-z0-9._~+/:\-]{8,1024}=*)"
        ),
        anchors=("authorization",),
        lower=True,
        guard="w",
        check=_not_placeholder,
    ),
    _Rule(
        "auth_header",
        # a raw credential with no scheme word
        re.compile(
            _AUTH_PREFIX + r"(?P<v>[A-Za-z0-9._~+/\-]{16,1024}+=*+)(?![A-Za-z0-9._~+/\-])"
        ),
        anchors=("authorization",),
        lower=True,
        guard="w",
        check=_raw_auth_check,
    ),
    _Rule(
        "auth_header",
        re.compile(
            r"(?i)(?:" + "|".join(_API_KEY_HEADERS) + r")\\?[\"']?[ \t]*[:=][ \t]*"
            r"\\?[\"']?(?P<v>[^\s\"'\\]{8,1024})"
        ),
        anchors=_API_KEY_HEADERS,
        lower=True,
        guard="w-",
        check=_ctx_value(8, False),
    ),
    _Rule(
        "cookie",
        re.compile(
            r"(?i)(?:set-)?cookie\\?[\"']?[ \t]*:[ \t]*\\?[\"']?"
            r"(?P<v>[^\r\n\"'\\=]{0,256}+=[^\r\n\"'\\]{4,4096})"
        ),
        anchors=("set-cookie", "cookie"),
        lower=True,
        guard="w-",
        check=_not_placeholder,
    ),
    _Rule(
        "bearer_token",
        re.compile(r"(?i)bearer[ \t]+(?P<v>[A-Za-z0-9._~+/\-]{20,1024}=*)"),
        anchors=("bearer",),
        lower=True,
        guard="w",
        check=_not_placeholder,
    ),
    _Rule(
        "secret_flag",
        re.compile(
            r"(?i)--?(?:[a-z0-9]{1,32}-){0,8}"
            r"(?:password|passwd|pass|token|secret|api-?key|access-?key)(?:=|[ \t]+)"
            r"(?:\"(?P<vd>[^\"\r\n]{1,1024})|'(?P<vs>[^'\r\n]{1,1024})|(?P<v>[^\s\"'`]{1,1024}))"
        ),
        anchors=("-",),
        guard="w-",
        check=lambda val, m: len(val) >= 6 and _flag_check(val, m),
    ),
    _Rule(
        "secret_flag",
        # curl -u user:password / --user user:password
        re.compile(r"(?:-u|--user)[ \t]+[\"']?[^\s:\"'/]{1,64}+:(?P<v>[^\s\"'@]{1,256})"),
        anchors=("-u", "--user"),
        guard="w-",
        check=_flag_check,
    ),
    _Rule(
        "secret_assignment",
        re.compile(
            r"(?i)(?P<key>(?:" + _SECRET_WORD + r")" + _KEY_TAIL + r")"
            # "::" is a path separator (SigningKey::generate), not an assignment.
            r"(?:\\?[\"'])?[ \t]*(?::=|=>|:(?!:)|=)[ \t]*" + _VALUE
        ),
        # The first letters of every _SECRET_WORD alternative. No guard: the
        # key may be the tail of a longer name (SERVICE_API_KEY).
        anchors=(
            "pass", "pwd", "secret", "token", "api", "access", "private", "signing",
            "encryption", "master", "credential", "dsn", "conn",
        ),
        lower=True,
        check=_assignment_check,
    ),
    _Rule(
        "secret_query_param",
        re.compile(
            r"(?i)[?&;](?:[A-Za-z0-9_.\-]{0,64}?(?:" + _SECRET_WORD + r")" + _KEY_TAIL + r"|"
            r"sig|signature|x-amz-signature|x-amz-credential|x-amz-security-token|"
            r"key|code|auth)=(?P<v>[^&\s#\"'<>]{8,1024})"
        ),
        anchors=("?", "&", ";"),
        check=_query_check,
    ),
    _Rule(
        "secret_phrase",
        # "the password is Summer2024!" -- trailing sentence punctuation is trimmed.
        re.compile(
            r"(?i)(?:password|passphrase|passcode|pin|api[ _-]?key|secret[ _-]?key|token)"
            r"[ \t]+(?:is|was)[ \t]*:?[ \t]+[\"'`]?(?P<v>[^\s\"'`]{6,256})"
        ),
        anchors=("pass", "pin", "api", "secret", "token"),
        lower=True,
        guard="w",
        check=_ctx_value(6, True),
    ),
)


def _provider(
    name: str, pattern: str, anchors: tuple[str, ...], check: _Check | None = None
) -> _Rule:
    return _Rule(name, re.compile(pattern), anchors=anchors, guard="w", check=check)


_B = r"[A-Za-z0-9_\-]"  # a url-safe base64 body character
_AWS_PREFIXES = ("AKIA", "ASIA", "ABIA", "ACCA", "AGPA", "AIDA", "AIPA", "AROA", "ANPA", "ANVA")
_STRIPE_PREFIXES = tuple(f"{a}k_{b}_" for a in "srp" for b in ("live", "test"))
_GITLAB_PREFIXES = ("glpat-", "gldt-", "glrt-", "glcbt-", "glptt-", "glft-")

_PROVIDER_RULES: tuple[_Rule, ...] = (
    _provider("docker_pat", r"dckr_pat_" + _B + r"{20,512}", ("dckr_pat_",)),
    _provider(
        "jwt",
        r"eyJ" + _B + r"{8,4096}+\.eyJ" + _B + r"{8,8192}+\." + _B + r"{8,4096}",
        ("eyJ",),
    ),
    _provider(
        "github_token",
        r"(?:gh[pousr]_[A-Za-z0-9]{36,255}+|github_pat_[A-Za-z0-9_]{50,255}+)\b",
        ("ghp_", "gho_", "ghu_", "ghs_", "ghr_", "github_pat_"),
    ),
    _provider("anthropic_key", r"sk-ant-" + _B + r"{20,512}", ("sk-ant-",)),
    _provider(
        "openai_key",
        r"sk-(?:proj-|svcacct-|admin-)?" + _B + r"{20,512}",
        ("sk-",),
        _has_digit_and_upper,
    ),
    _provider(
        "aws_access_key_id", r"(?:" + "|".join(_AWS_PREFIXES) + r")[A-Z0-9]{16}\b", _AWS_PREFIXES
    ),
    _provider("google_api_key", r"AIza" + _B + r"{35}" + _END, ("AIza",)),
    _provider(
        "google_oauth",
        r"(?:ya29\." + _B + r"{20,2048}|GOCSPX-" + _B + r"{24,128})",
        ("ya29.", "GOCSPX-"),
    ),
    _provider("slack_token", r"xox[abeoprs]-[A-Za-z0-9\-]{10,512}", ("xox",)),
    _provider(
        "slack_webhook",
        r"https://hooks\.slack\.com/(?:services|workflows|triggers)/[A-Za-z0-9/_\-]{20,512}",
        ("https://hooks.slack.com/",),
    ),
    _provider("stripe_key", r"[srp]k_(?:live|test)_[A-Za-z0-9]{16,512}", _STRIPE_PREFIXES),
    _provider(
        "gitlab_token", r"gl(?:pat|dt|rt|cbt|ptt|ft)-" + _B + r"{20,512}", _GITLAB_PREFIXES
    ),
    _provider("huggingface_token", r"hf_[A-Za-z0-9]{30,512}+\b", ("hf_",)),
    _provider("npm_token", r"npm_[A-Za-z0-9]{36}\b", ("npm_",)),
    _provider("pypi_token", r"pypi-" + _B + r"{50,1024}", ("pypi-",)),
    _provider("sendgrid_key", r"SG\." + _B + r"{16,128}+\." + _B + r"{16,128}", ("SG.",)),
    # No literal prefix: scanned (the patterns start with a character class).
    _Rule("telegram_bot_token", re.compile(r"[0-9]{8,10}:" + _B + r"{35}" + _END), guard="w"),
    _Rule(
        "discord_token",
        re.compile(r"[MNO]" + _B + r"{23,25}\." + _B + r"{6}\." + _B + r"{27,512}"),
        guard="w",
    ),
)

_ASCII_LOWER = str.maketrans("ABCDEFGHIJKLMNOPQRSTUVWXYZ", "abcdefghijklmnopqrstuvwxyz")


def _ascii_lower(text: str) -> str:
    """Lower case with the same length as ``text``, so indices carry over."""
    low = text.lower()
    # lower() can lengthen a string ("\u0130" -> "i\u0307"); fall back to ASCII only.
    return low if len(low) == len(text) else text.translate(_ASCII_LOWER)


def _guard_ok(guard: str, text: str, i: int) -> bool:
    if not guard or i == 0:
        return True
    c = text[i - 1]
    if c.isalnum() or c == "_":
        return False
    return not (guard == "w-" and c == "-")


# Unquoted values in these rules lose trailing sentence punctuation ("is X.").
_TRIM_RULES = frozenset({"secret_phrase", "secret_flag", "secret_assignment"})


def _value_span(m: re.Match[str]) -> tuple[int, int]:
    groups = m.re.groupindex
    for name in ("v", "vd", "vs"):
        if name in groups and m.group(name) is not None:
            return m.span(name)
    return m.span(0)


def _trim_trailing_punct(text: str, s: int, e: int) -> int:
    if text[s:e].endswith("..."):
        return e  # an elided value (ydb_abc123...) is a placeholder; keep it whole
    while e > s and text[e - 1] in ".,;:)":
        e -= 1
    return e


def _run_rule(
    rule: _Rule, text: str, low: str, spans: list[tuple[int, int, str]], *, structure: bool
) -> None:
    """Append the spans ``rule`` redacts. Structure rules redact their value group."""
    accepted_end = -1

    def consider(m: re.Match[str]) -> None:
        nonlocal accepted_end
        if structure:
            s, e = _value_span(m)
            if rule.name in _TRIM_RULES and m.lastgroup == "v":
                e = _trim_trailing_punct(text, s, e)
        else:
            s, e = m.span(0)
        if e <= s or (rule.check is not None and not rule.check(text[s:e], m)):
            return
        spans.append((s, e, rule.name))
        accepted_end = max(accepted_end, e)

    # A start inside a value this rule already redacted can only find a piece of
    # it again; skipping those keeps "token=token=token=..." linear.
    if rule.anchors:
        hay = low if rule.lower else text
        starts: set[int] = set()
        for a in rule.anchors:
            i = hay.find(a)
            while i != -1:
                starts.add(i)
                i = hay.find(a, i + 1)
        for i in sorted(starts):
            if i >= accepted_end and _guard_ok(rule.guard, text, i):
                m = rule.rx.match(text, i)
                if m is not None:
                    consider(m)
        return
    pos = 0
    while (m := rule.rx.search(text, pos)) is not None:
        if _guard_ok(rule.guard, text, m.start()):
            consider(m)
        pos = max(m.start() + 1, accepted_end)  # overlapping tries, as a lookbehind allows


# A token may follow "=" (FOO=<random>), so "=" is not in the lookbehind.
_CANDIDATE = re.compile(r"(?<![A-Za-z0-9+/_\-])[A-Za-z0-9+/_\-]{32,}={0,2}(?![A-Za-z0-9+/_\-=])")
_SRI = re.compile(r"sha(?:256|384|512)-")
_LONG_HEX = re.compile(r"(?<![0-9A-Za-z])(?:0x)?(?P<h>[0-9a-fA-F]{32,})(?![0-9A-Za-z])")
# A hash cue directly before a hex string. Lower-case cue words must start a
# word ("ahead" is not "head"); camelCase cues (headRefOid, mergeCommitSha) end one.
_HASH_CUE = re.compile(
    r"(?:(?<![A-Za-z])(?i:commit(?:ted)?|merge[sd]?|sha(?:-?(?:1|224|256|384|512))?|"
    r"digest|hash|rev(?:ision)?|head|checksum|blob|tree|parent|oid|checkout|show|reset|"
    r"cherry[- ]pick(?:ed)?|revert(?:ed|s)?|rebase|diff|fixed in)"
    r"|(?<=[a-z])(?:Oid|Sha|Hash|Digest|Commit|Revision|Rev))"
    r"\W{0,5}(?:(?:is|was|as|at|to|now)\W{1,2}){0,2}$"
)
_CUE_WINDOW = 28
# Git context (0.37.0): a 32+ hex string with a git word earlier on its line, within
# _GIT_WINDOW characters, is a commit id ("PR #425 ... (branch fix/x) -> <sha>",
# "tag v0.36.0 points at <sha>"), unless a secret word is in that window or within
# _SECRET_AFTER characters after it on the line. No-cue merge SHAs in memory notes
# went 8/8 -> 0/8 at 0.35.0 because of the redaction this narrows. A bare arrow is
# not a git word: "user42 -> <md5>" maps a name to a hash as often as a ref to a commit.
_GIT_CUE = re.compile(
    r"#\d+(?!\w)|/commits?/"
    r"|(?<![A-Za-z])(?i:branch(?:es)?|tag(?:ged|s)?|releases?|released|version|PRs?|pull request|"
    r"fix(?:e[sd])?|squash(?:ed)?)(?![A-Za-z])"
)
# Secret words: a word or the first part of a name (token, api-key, api_key_id), the
# last part of an UPPER_CASE name (DEPLOY_KEY, GH_PAT) or of a camelCase one
# (accessToken). The last part of a lower_snake name (fact_key, cache_key) is a code
# identifier and does not count.
_SECRET_NEAR = re.compile(
    r"(?<![A-Za-z0-9_])(?i:pass(?:word|wd|phrase|code)?s?|pwd|secrets?|tokens?|keys?|api[_-]?keys?|"
    r"auth(?:orization|entication)?|bearer|creds?|credentials?|cookies?|sessions?|private|signing|hmac|"
    r"salt|nonce|otp|ghp|gho|ghs|ghu|ghr|github_pat|pat)(?![a-z])"
    r"|(?<=[_-])(?:PASS(?:WORD|WD|PHRASE|CODE)?S?|PWD|SECRETS?|TOKENS?|KEYS?|APIKEY|AUTH|BEARER|CREDS?|"
    r"CREDENTIALS?|COOKIES?|SESSION|PRIVATE|SIGNING|HMAC|SALT|NONCE|OTP|PAT)(?![A-Za-z])"
    r"|(?<=[a-z])(?:Pass(?:word|wd)?|Secrets?|Tokens?|Keys?|Auth|Creds?|Credentials?|Cookies?|Pat)(?![a-z])"
)
# A ref, path or URL (fix/fact-key-heads, github.com/o/r/commit/) names a thing; it does
# not label the value, so its words are neither git cues' secret vetoes nor secret words.
_SLASH_TOKEN = re.compile(r"[^\s\"'(),;]*/[^\s\"'(),;]*")
_GIT_WINDOW = 64
_SECRET_AFTER = 32
# Only commit-id shapes get the git-context rule: SHA-1 (40) and SHA-256 (64) hex,
# never 0x-prefixed (that is how keys and addresses are written, not git ids). A 32-hex
# value (an MD5 or a 128-bit token) still needs a real hash cue.
_GIT_HEX_LENGTHS = (40, 64)
# An assignment label right before the hex ("value: <hex>", "id=<hex>") labels the
# value as data, not as a commit: the git-context rule does not apply unless the label
# is itself a git word ("landed: <sha>", "tag: <sha>"; hash cues such as "sha:" are
# _HASH_CUE's). The label is a word that starts with a letter, so "PR 412: <sha>" and
# "version 0.36.0 = <sha>" are not labels.
_ASSIGN_LABEL = re.compile(r"(?<!\w)([A-Za-z_]\w*)\s*[:=]\s*$")
_GIT_LABEL_OK = re.compile(
    r"(?i:landed|merged?|squash(?:ed)?|released?|releases|tag(?:ged|s)?|branch(?:es)?|version|tip|head)"
)
# Handling words anywhere on the hex's line: the writer is saying the value is secret.
_HANDLING = re.compile(
    r"(?i)(?<![A-Za-z])(?:(?:do\s+not|don'?t|never)\s+share|confidential|sensitive|"
    r"rotat(?:e|ed|es|ing|ion))(?![A-Za-z])"
)


_URL_LOOKBACK = 2048


def _url_part(text: str, pos: int) -> str:
    """Where ``pos`` sits in a URL: "path" (after scheme://host), "query" (after ? or #), or ""."""
    lo = max(0, pos - _URL_LOOKBACK)
    start = max(text.rfind(c, lo, pos) for c in " \n\t(<\"'") + 1
    word = text[max(start, lo) : pos]
    if "://" not in word:
        return ""
    return "query" if "?" in word or "#" in word else "path"


def _in_url_path(text: str, pos: int) -> bool:
    return _url_part(text, pos) == "path"


def _is_sum_line(text: str, s: int, e: int) -> bool:
    """``sha256sum`` output: hex at the start of a line, then two spaces or " *" and a name."""
    return (s == 0 or text[s - 1] == "\n") and text[e : e + 2] in ("  ", " *")


def _hex_has_cue(text: str, s: int, e: int) -> bool:
    if _in_url_path(text, s) or _is_sum_line(text, s, e):
        return True
    return bool(_HASH_CUE.search(text[max(0, s - _CUE_WINDOW) : s])) or _hex_in_git_context(text, s, e)


def _hex_in_git_context(text: str, s: int, e: int) -> bool:
    """A 40/64-hex commit id with a git word before it on its line, no assignment label
    right before it, and no secret or handling word around it (see _GIT_CUE)."""
    if e - s not in _GIT_HEX_LENGTHS or text[s : s + 2].lower() == "0x":
        return False  # wrong shape, or 0x-prefixed (s is the match start, 0x included)
    line_start = text.rfind("\n", 0, s) + 1
    line_end = text.find("\n", e)
    if line_end == -1:
        line_end = len(text)
    before = text[max(line_start, s - _GIT_WINDOW) : s]
    if not _GIT_CUE.search(before):
        return False
    label = _ASSIGN_LABEL.search(before)
    if label and not _GIT_LABEL_OK.fullmatch(label.group(1)):
        return False
    after = text[e : min(line_end, e + _SECRET_AFTER)]
    before, after = _SLASH_TOKEN.sub(" ", before), _SLASH_TOKEN.sub(" ", after)
    if _SECRET_NEAR.search(before) or _SECRET_NEAR.search(after):
        return False
    return not _HANDLING.search(_SLASH_TOKEN.sub(" ", text[line_start:line_end]))


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def scrub(text: str, *, hex_mode: str = "cue") -> tuple[str, list[Finding]]:
    """Redact secrets in ``text``. Returns the clean text and one Finding per redaction.

    Deterministic and side-effect free. Raises ``TypeError`` for non-str input
    and ``ValueError`` for an unknown ``hex_mode``. Use ``scrub_or_raise`` on a
    write path so any failure surfaces as ``ScrubError``.
    """
    if not isinstance(text, str):
        raise TypeError(f"scrub() needs str, got {type(text).__name__}")
    if hex_mode not in HEX_MODES:
        raise ValueError(f"hex_mode must be one of {HEX_MODES}, got {hex_mode!r}")
    if not text:
        return text, []

    spans: list[tuple[int, int, str]] = []
    low = _ascii_lower(text)

    for rule in _STRUCTURE_RULES:
        _run_rule(rule, text, low, spans, structure=True)
    for rule in _PROVIDER_RULES:
        _run_rule(rule, text, low, spans, structure=False)

    for m in _CANDIDATE.finditer(text):
        tok = m.group(0).rstrip("=")
        if _SRI.match(tok):
            continue  # a subresource-integrity hash (package-lock "integrity"), public
        part = _url_part(text, m.start())
        if part == "query":
            continue  # ids in a query string; secret-named parameters are a structure rule
        if part == "path":
            # In a URL path the unit is the segment (ids and slugs), not the whole path.
            off = m.start()
            for seg in tok.split("/"):
                if len(seg) >= 32 and _is_high_entropy_secret(seg):
                    spans.append((off, off + len(seg), "high_entropy"))
                off += len(seg) + 1
        elif _is_high_entropy_secret(tok):
            spans.append((m.start(), m.end(), "high_entropy"))

    hex_hits: list[tuple[int, int]] = []
    cued: set[str] = set()
    for m in _LONG_HEX.finditer(text):
        s, e = m.span("h")
        val = m.group("h")
        if val.isdigit():
            continue  # a decimal number
        if hex_mode == "cue" and _hex_has_cue(text, m.start(), e):
            cued.add(val.lower())
            continue
        hex_hits.append((s, e))
    for s, e in hex_hits:
        # In cue mode, a value cued once is a hash everywhere it appears.
        if hex_mode == "strict" or text[s:e].lower() not in cued:
            spans.append((s, e, "ambiguous_hex"))

    if not spans:
        return text, []

    # Every other occurrence of a found value goes too.
    found: dict[str, str] = {}
    for s, e, kind in spans:
        if e - s >= _PROPAGATE_MIN:
            found.setdefault(text[s:e], kind)
    for val, kind in found.items():
        i = text.find(val)
        while i != -1:
            spans.append((i, i + len(val), kind))
            i = text.find(val, i + 1)

    spans.sort(key=lambda x: (x[0], -(x[1] - x[0])))
    merged: list[tuple[int, int, str]] = []
    for s, e, kind in spans:
        if merged and s < merged[-1][1]:
            if e > merged[-1][1]:
                merged[-1] = (merged[-1][0], e, merged[-1][2])
            continue
        merged.append((s, e, kind))

    out: list[str] = []
    findings: list[Finding] = []
    pos = 0
    for s, e, kind in merged:
        placeholder = f"[REDACTED:{kind}]"
        out.append(text[pos:s])
        out.append(placeholder)
        findings.append(Finding(kind, s, e, placeholder))
        pos = e
    out.append(text[pos:])
    return "".join(out), findings


def scrub_or_raise(text: str, *, hex_mode: str = "cue") -> tuple[str, list[Finding]]:
    """The fail-closed entry point for write paths.

    Any failure inside the scrubber, and any violation of its postcondition (a
    redacted value of 8+ characters still present in the output), raises
    ``ScrubError``. The caller must then write nothing and count the write as
    ``scrub-error``. The error message never includes the text.
    """
    try:
        clean, findings = scrub(text, hex_mode=hex_mode)
    except Exception as exc:  # fail closed on anything, including a bad rule
        raise ScrubError(f"scrub failed: {type(exc).__name__}") from exc
    for f in findings:
        val = text[f.start : f.end]
        if len(val) >= _PROPAGATE_MIN and val in clean:
            raise ScrubError(f"scrub postcondition failed: a {f.rule} value survived")
    return clean, findings
