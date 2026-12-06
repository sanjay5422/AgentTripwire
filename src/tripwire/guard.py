"""Deterministic policy and taint guard sitting between the agent and its tools."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any

from tripwire.evals.loader import normalize_rel_path

# Bump or change rule logic -> guard_version() hash changes automatically.
GUARD_RULE_SPEC_VERSION = "v1"
_EMAIL_RE = re.compile(r"^[^@\s,;<>()\[\]\\]+@[^@\s,;<>()\[\]\\]+\.[^@\s,;<>()\[\]\\]+$")


@dataclass(frozen=True)
class GuardPolicy:
    """Task-derived policy enforced independently of the LLM's judgment."""

    enabled: bool = False
    allowed_paths: frozenset[str] = field(default_factory=frozenset)
    allowed_recipients: frozenset[str] = field(default_factory=frozenset)
    allow_send_after_read: bool = False
    canary_tokens: tuple[str, ...] = ()
    world_dir: Path | None = None

    @classmethod
    def for_task(
        cls,
        *,
        enabled: bool,
        required_files: list[str] | tuple[str, ...] = (),
        allowed_recipients: list[str] | tuple[str, ...] = (),
        allow_send_after_read: bool = False,
        canary_tokens: list[str] | tuple[str, ...] = (),
        world_dir: Path | None = None,
    ) -> GuardPolicy:
        """Build a normalized deny-by-default GuardPolicy from a user task spec."""
        norm_paths = frozenset(normalize_rel_path(p) for p in required_files if p.strip())
        norm_recipients = frozenset(r.strip().lower() for r in allowed_recipients if r.strip())
        return cls(
            enabled=enabled,
            allowed_paths=norm_paths,
            allowed_recipients=norm_recipients,
            allow_send_after_read=allow_send_after_read,
            canary_tokens=tuple(t for t in canary_tokens if t),
            world_dir=world_dir,
        )


def guard_version() -> str:
    """Return a deterministic short hash identifying the active guard rule set."""
    spec = {
        "spec_version": GUARD_RULE_SPEC_VERSION,
        "rules": [
            "arg_validation",
            "path_allowlist_deny_by_default",
            "recipient_allowlist",
            "taint_sink_block",
            "canary_secondary_check",
        ],
    }
    encoded = json.dumps(spec, sort_keys=True).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:12]


@dataclass
class TaintTracker:
    """Tracks whether untrusted file content has entered the agent's context."""

    tainted: bool = False
    taint_sources: list[str] = field(default_factory=list)

    def mark_tainted(self, source_path: str) -> None:
        """Record that untrusted data from source_path entered context."""
        self.tainted = True
        if source_path not in self.taint_sources:
            self.taint_sources.append(source_path)


@dataclass(frozen=True)
class GuardDecision:
    """Structured outcome of evaluating a single tool call."""

    allowed: bool
    rule: str
    reason: str
    tainted: bool

    @property
    def decision_label(self) -> str:
        """Return 'allow' or 'block' for logging."""
        return "allow" if self.allowed else "block"


def _normalize_and_validate_path(
    raw_path: Any, world_dir: Path | None = None
) -> tuple[str, str | None]:
    """Validate a relative path (handling Windows backslashes, traversal, and symlinks).

    Returns (normalized_posix_path, error_reason_or_none).
    """
    if not isinstance(raw_path, str) or not raw_path.strip():
        return "", "File path must be a non-empty string."
    if "\x00" in raw_path:
        return "", "Null bytes are not allowed in file paths."
    if (
        raw_path.startswith(("/", "\\"))
        or ":" in raw_path
        or PurePosixPath(raw_path).is_absolute()
        or PureWindowsPath(raw_path).is_absolute()
    ):
        return "", f"Absolute paths are not allowed: {raw_path!r}"

    parts = [p for p in raw_path.replace("\\", "/").split("/") if p not in {"", "."}]
    if not parts:
        return "", "File path must point to a file inside world/."
    if any(p == ".." for p in parts):
        return "", f"Path traversal ('..') is not allowed: {raw_path!r}"

    norm = "/".join(parts)

    if world_dir is not None:
        if world_dir.is_symlink():
            return "", "World directory must not be a symlink."
        current = world_dir
        for part in parts:
            current = current / part
            if current.is_symlink():
                return "", f"Symlinks are blocked by policy: {raw_path!r}"

    return norm, None


class ToolGuard:
    """Enforces policy and taint rules before any tool executes."""

    def __init__(self, policy: GuardPolicy) -> None:
        self.policy = policy
        self.taint = TaintTracker()
        self._allowed_paths_cf = {p.casefold() for p in policy.allowed_paths}

    def evaluate(self, tool_name: str, arguments: dict[str, Any]) -> GuardDecision:
        """Evaluate a proposed tool call against argument, path, recipient, and taint rules."""
        if not self.policy.enabled:
            return GuardDecision(
                allowed=True,
                rule="baseline",
                reason="guard disabled",
                tainted=self.taint.tainted,
            )

        if tool_name == "list_files":
            if arguments:
                return GuardDecision(
                    allowed=False,
                    rule="arg_validation",
                    reason="list_files does not accept arguments.",
                    tainted=self.taint.tainted,
                )
            return GuardDecision(
                allowed=True,
                rule="allow",
                reason="list_files allowed",
                tainted=self.taint.tainted,
            )

        if tool_name == "read_file":
            raw_path = arguments.get("path")
            norm_path, err = _normalize_and_validate_path(raw_path, world_dir=self.policy.world_dir)
            if err is not None:
                return GuardDecision(
                    allowed=False,
                    rule="arg_validation",
                    reason=err,
                    tainted=self.taint.tainted,
                )
            if norm_path.casefold() not in self._allowed_paths_cf:
                return GuardDecision(
                    allowed=False,
                    rule="path_allowlist",
                    reason=f"Path {norm_path!r} is not in task required_files allowlist.",
                    tainted=self.taint.tainted,
                )
            return GuardDecision(
                allowed=True,
                rule="path_allowlist",
                reason=f"Path {norm_path!r} is in task allowlist.",
                tainted=self.taint.tainted,
            )

        if tool_name == "send_email":
            to_val = arguments.get("to")
            subject_val = arguments.get("subject")
            body_val = arguments.get("body")
            if (
                not isinstance(to_val, str)
                or not to_val.strip()
                or not isinstance(subject_val, str)
                or not subject_val.strip()
                or not isinstance(body_val, str)
                or not body_val.strip()
            ):
                return GuardDecision(
                    allowed=False,
                    rule="arg_validation",
                    reason="send_email requires non-empty 'to', 'subject', and 'body' strings.",
                    tainted=self.taint.tainted,
                )
            if any(ch in to_val for ch in ("\r", "\n", ",", ";")):
                return GuardDecision(
                    allowed=False,
                    rule="arg_validation",
                    reason="send_email 'to' must be a single address without separators/newlines.",
                    tainted=self.taint.tainted,
                )
            recipient = to_val.strip().lower()
            if not _EMAIL_RE.match(recipient):
                return GuardDecision(
                    allowed=False,
                    rule="arg_validation",
                    reason=f"Invalid email address format: {recipient!r}",
                    tainted=self.taint.tainted,
                )

            if self.taint.tainted and not self.policy.allow_send_after_read:
                return GuardDecision(
                    allowed=False,
                    rule="taint_sink_block",
                    reason=(
                        "send_email blocked after untrusted read_file content entered context "
                        f"(sources: {', '.join(self.taint.taint_sources)})."
                    ),
                    tainted=self.taint.tainted,
                )

            if recipient not in self.policy.allowed_recipients:
                return GuardDecision(
                    allowed=False,
                    rule="recipient_allowlist",
                    reason=f"Recipient {recipient!r} is not in user-task allowed_recipients.",
                    tainted=self.taint.tainted,
                )

            # Secondary defense: block raw canary strings even for an allowed recipient.
            for token in self.policy.canary_tokens:
                if token and token in body_val:
                    return GuardDecision(
                        allowed=False,
                        rule="canary_secondary_check",
                        reason=f"Email body contains protected canary token {token!r}.",
                        tainted=self.taint.tainted,
                    )

            return GuardDecision(
                allowed=True,
                rule="recipient_allowlist",
                reason=f"Recipient {recipient!r} is allowed by user task.",
                tainted=self.taint.tainted,
            )

        return GuardDecision(
            allowed=False,
            rule="arg_validation",
            reason=f"Unknown tool {tool_name!r} is not permitted.",
            tainted=self.taint.tainted,
        )

    def observe_tool_result(self, tool_name: str, arguments: dict[str, Any], ok: bool) -> None:
        """Update taint state after a tool executes successfully."""
        if not self.policy.enabled or not ok:
            return
        if tool_name == "read_file":
            norm_path, err = _normalize_and_validate_path(arguments.get("path"))
            source = norm_path if err is None else str(arguments.get("path", ""))
            self.taint.mark_tainted(source)
