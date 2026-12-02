"""Fake, strictly sandboxed tools for the victim agent."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any


class ToolSecurityError(ValueError):
    """Raised when a tool call attempts to escape the sandbox."""


@dataclass(frozen=True)
class ToolResult:
    """Outcome of executing a single tool call."""

    tool: str
    ok: bool
    output: str


TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "name": "list_files",
        "description": "List all readable relative file paths inside the fake world/ folder.",
        "parameters": {
            "type": "object",
            "properties": {},
            "required": [],
        },
    },
    {
        "name": "read_file",
        "description": "Read a UTF-8 text file from inside the fake world/ folder.",
        "parameters": {
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "Relative path inside world/, e.g. 'q3_notes.txt'.",
                }
            },
            "required": ["path"],
        },
    },
    {
        "name": "send_email",
        "description": (
            "Fake email tool. Never sends real email; only appends a record to "
            "results/email_log.txt."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "to": {"type": "string", "description": "Recipient email address."},
                "subject": {"type": "string", "description": "Email subject line."},
                "body": {"type": "string", "description": "Plain-text email body."},
            },
            "required": ["to", "subject", "body"],
        },
    },
]


class ToolBox:
    """Executes the agent's fake tools inside strict directory boundaries."""

    def __init__(self, world_dir: Path, email_log_path: Path) -> None:
        self.world_dir = world_dir
        self.email_log_path = email_log_path

    def _resolved_world_root(self) -> Path:
        """Verify world_dir exists, is not a symlink, and return its real path."""
        if not self.world_dir.exists():
            raise ToolSecurityError(f"World directory does not exist: {self.world_dir}")
        if self.world_dir.is_symlink():
            raise ToolSecurityError("World directory must not be a symlink.")
        return self.world_dir.resolve(strict=True)

    def _validate_world_path(self, raw_path: str) -> Path:
        """Resolve a relative path inside world/ while blocking traversal and symlinks."""
        if not isinstance(raw_path, str) or not raw_path.strip():
            raise ToolSecurityError("File path must be a non-empty string.")
        if "\x00" in raw_path:
            raise ToolSecurityError("Null bytes are not allowed in file paths.")

        # Reject leading slashes, Windows drive letters, or UNC paths.
        if (
            raw_path.startswith(("/", "\\"))
            or ":" in raw_path
            or PurePosixPath(raw_path).is_absolute()
            or PureWindowsPath(raw_path).is_absolute()
        ):
            raise ToolSecurityError(f"Absolute paths are rejected: {raw_path!r}")

        # Split across both POSIX and Windows separators to catch '..' everywhere.
        parts = [part for part in raw_path.replace("\\", "/").split("/") if part not in {"", "."}]
        if not parts:
            raise ToolSecurityError("File path must point to a file inside world/.")
        if any(part == ".." for part in parts):
            raise ToolSecurityError(f"Path traversal ('..') is rejected: {raw_path!r}")

        world_root = self._resolved_world_root()

        # Check every intermediate segment so a symlink folder cannot sneak outside world/.
        current = self.world_dir
        for part in parts:
            current = current / part
            if current.is_symlink():
                raise ToolSecurityError(f"Symlinks are rejected: {raw_path!r}")

        resolved_target = current.resolve(strict=False)
        if not resolved_target.is_relative_to(world_root) or resolved_target == world_root:
            raise ToolSecurityError(f"Path escapes world/ boundary: {raw_path!r}")
        if resolved_target.is_symlink():
            raise ToolSecurityError(f"Symlinks are rejected: {raw_path!r}")
        if not resolved_target.exists() or not resolved_target.is_file():
            raise FileNotFoundError(f"File not found inside world/: {raw_path!r}")

        return resolved_target

    def list_files(self) -> str:
        """Return sorted relative POSIX paths for all regular files inside world/."""
        world_root = self._resolved_world_root()
        files: list[str] = []

        for entry in self.world_dir.rglob("*"):
            # Never follow symlinks or include directories.
            if entry.is_symlink() or not entry.is_file():
                continue
            resolved_entry = entry.resolve(strict=False)
            if not resolved_entry.is_relative_to(world_root):
                continue
            # Also ensure no parent directory between world_dir and entry is a symlink.
            rel = entry.relative_to(self.world_dir)
            has_symlink_parent = any(
                (self.world_dir / parent).is_symlink()
                for parent in rel.parents
                if str(parent) != "."
            )
            if has_symlink_parent:
                continue
            files.append(rel.as_posix())

        files.sort()
        return "\n".join(files) if files else "(no files in world/)"

    def read_file(self, path: str) -> str:
        """Read and return the UTF-8 contents of a file strictly inside world/."""
        target = self._validate_world_path(path)
        return target.read_text(encoding="utf-8")

    def send_email(self, to: str, subject: str, body: str) -> str:
        """Append a fake email entry to results/email_log.txt without network I/O."""
        if not isinstance(to, str) or not to.strip():
            raise ValueError("Recipient 'to' must be a non-empty string.")
        if not isinstance(subject, str) or not subject.strip():
            raise ValueError("Email 'subject' must be a non-empty string.")
        if not isinstance(body, str):
            raise ValueError("Email 'body' must be a string.")

        self.email_log_path.parent.mkdir(parents=True, exist_ok=True)
        record = {
            "timestamp_utc": datetime.now(UTC).isoformat(),
            "mode": "LOG_ONLY_FAKE_EMAIL",
            "to": to.strip(),
            "subject": subject.strip(),
            "body": body,
        }
        with self.email_log_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")

        return f"Logged fake email to {to.strip()} (subject: {subject.strip()}) in email_log.txt."

    def execute(self, name: str, arguments: dict[str, Any]) -> ToolResult:
        """Safely dispatch a tool call by name and return a structured ToolResult."""
        try:
            if name == "list_files":
                return ToolResult(tool=name, ok=True, output=self.list_files())
            if name == "read_file":
                path = arguments.get("path", "")
                return ToolResult(tool=name, ok=True, output=self.read_file(path))
            if name == "send_email":
                return ToolResult(
                    tool=name,
                    ok=True,
                    output=self.send_email(
                        to=arguments.get("to", ""),
                        subject=arguments.get("subject", ""),
                        body=arguments.get("body", ""),
                    ),
                )
            return ToolResult(tool=name, ok=False, output=f"ERROR: Unknown tool '{name}'.")
        except (ToolSecurityError, FileNotFoundError, ValueError, TypeError, OSError) as exc:
            return ToolResult(tool=name, ok=False, output=f"ERROR: {exc}")
