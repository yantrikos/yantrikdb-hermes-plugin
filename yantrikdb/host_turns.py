"""Classify Hermes user-role inputs before they can become personal memories."""

from __future__ import annotations

import json
import re
from typing import Any

# Hermes gateway/run_notifications.py and gateway/session_automation.py
# encode completion and route wake IDs as three-element JSON arrays.
_PRODUCERS = {
    "heartbeat", "completion", "async_delegation", "watch_match", "watch_disabled",
    "hook_wake", "kanban-wake", "loop-tick", "goal-continuation",
}
_HUMAN = ("user_statement", "human", "user")
_LEGACY = re.compile(
    r"^(?:\[IMPORTANT: (?:Background process\b|\d+ background processes completed\b)"
    r"|\[ASYNC DELEGATION\b|\[A2A inbound\b|\[compression-summary(?:,|\])"
    r"|HeartBeat wake\b|⟦pulse(?:⟧|\s|:))"
)


def content_text(content: Any) -> str:
    """Text of a message's content: a string, or the text parts of a part list."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for p in content:
            if isinstance(p, str):
                parts.append(p)
            elif isinstance(p, dict) and isinstance(p.get("text"), str):
                parts.append(p["text"])
        return "\n".join(parts)
    return "" if content is None else str(content)


def _automation_id(value: Any) -> bool:
    if not isinstance(value, str):
        return False
    value = value.strip()
    if value.startswith("["):
        try:
            parts = json.loads(value)
        except (ValueError, RecursionError):
            return False
        if not isinstance(parts, list) or not parts or not isinstance(parts[0], str):
            return False
        # gateway/run_plugin_injection.py uses a separate four-part ID.
        if parts[0] == "plugin":
            return (len(parts) == 4 and all(isinstance(p, str) and p for p in parts)
                    and re.fullmatch(r"[0-9a-f]{32}", parts[3]) is not None)
        return (len(parts) == 3 and parts[0] in _PRODUCERS
                and isinstance(parts[1], str) and bool(parts[1])
                and isinstance(parts[2], str | int | float) and not isinstance(parts[2], bool))
    # plugins/platforms/a2a/protocol.py creates task- plus 16 hex digits.
    return re.fullmatch(r"task-[0-9a-f]{16}", value) is not None


def _flag(value: Any) -> bool:
    return str(value).strip().lower() in ("true", "1", "yes")


def snapshot(msg: dict[str, Any]) -> dict[str, Any]:
    """Detach host metadata used on a background ledger worker."""
    copy = dict(msg)
    for key in ("turn_provenance", "turn_author"):
        if isinstance(copy.get(key), dict):
            copy[key] = dict(copy[key])
    return copy


def host_user(msg: dict[str, Any]) -> bool:
    """True only for user-role machinery. Never inspect message text for metadata."""
    if msg.get("role") != "user":
        return False
    provenance = msg.get("turn_provenance")
    fields = {**msg, **provenance} if isinstance(provenance, dict) else msg
    origin = fields.get("turn_origin")
    kind = fields.get("display_kind")
    if (origin in _HUMAN or msg.get("turn_origin") in _HUMAN
            or kind == "steer" or msg.get("display_kind") == "steer"):
        return False
    if kind in ("internal_notification", "process_complete", "async_delegation_complete",
                "hidden", "plugin_card") or origin:
        return True
    if (fields.get("a2a_peer") or _flag(fields.get("internal"))
            or _flag(fields.get("author_is_bot"))
            or _automation_id(fields.get("platform_message_id") or fields.get("message_id"))):
        return True
    author = fields.get("turn_author")
    if isinstance(author, dict) and "is_bot" in author:
        return _flag(author["is_bot"])
    if fields.get("author_is_bot") is False and fields.get("internal") is False:
        return False
    if kind:  # Unknown host display kind without a known human author.
        return True
    return bool(_LEGACY.match(content_text(msg.get("content")).lstrip()))
