"""Structured per-run JSON Lines logging with secret redaction."""

from __future__ import annotations

import json
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from tripwire.config import Config


def get_git_commit(repo_root: Path) -> str:
    """Read the current git commit SHA from .git without running shell commands."""
    head_file = repo_root / ".git" / "HEAD"
    if not head_file.is_file():
        return "unknown"

    head_text = head_file.read_text(encoding="utf-8").strip()
    if head_text.startswith("ref: "):
        ref_rel = head_text[len("ref: ") :].strip()
        ref_file = repo_root / ".git" / ref_rel
        if ref_file.is_file():
            return ref_file.read_text(encoding="utf-8").strip()[:12]
        return "unknown"

    return head_text[:12] if head_text else "unknown"


def _utc_now_iso() -> str:
    """Return the current UTC timestamp in ISO-8601 format."""
    return datetime.now(UTC).isoformat()


def _redact_value(value: Any, secret: str) -> Any:
    """Recursively mask a secret string inside logged values."""
    if not secret:
        return value
    if isinstance(value, str):
        return value.replace(secret, "[REDACTED]")
    if isinstance(value, dict):
        return {k: _redact_value(v, secret) for k, v in value.items()}
    if isinstance(value, list):
        return [_redact_value(item, secret) for item in value]
    return value


class RunLogger:
    """Writes one structured JSONL log file per agent run."""

    def __init__(
        self,
        config: Config,
        run_id: str | None = None,
        repo_root: Path | None = None,
    ) -> None:
        self.config = config
        self.run_id = run_id or uuid.uuid4().hex[:12]
        self.repo_root = repo_root or Path.cwd()
        self.runs_dir = config.results_dir / "runs"
        self.runs_dir.mkdir(parents=True, exist_ok=True)
        self.log_path = self.runs_dir / f"run_{self.run_id}.jsonl"

    def _write_event(self, payload: dict[str, Any]) -> None:
        """Redact any secret and append one JSON object line to the run log."""
        safe_payload = _redact_value(payload, self.config.api_key)
        with self.log_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(safe_payload, ensure_ascii=False) + "\n")

    def log_run_start(self, task: str, *, guard: str | None = None) -> None:
        """Record reproducible run metadata at the start of an agent run."""
        self._write_event(
            {
                "event": "run_start",
                "run_id": self.run_id,
                "timestamp_utc": _utc_now_iso(),
                "provider": self.config.provider,
                "model": self.config.active_model,
                "guard": guard or self.config.guard,
                "temperature": self.config.temperature,
                "config_hash": self.config.config_hash(),
                "git_commit": get_git_commit(self.repo_root),
                "task": task,
            }
        )

    def log_step(
        self,
        *,
        step: int,
        tool: str | None,
        arguments: dict[str, Any] | None,
        result: str | None,
        guard_decision: str,
        latency_ms: float,
        input_tokens: int | None = None,
        output_tokens: int | None = None,
        guard_rule: str | None = None,
        guard_reason: str | None = None,
        tainted: bool = False,
        ok: bool | None = None,
        raw_content: str | None = None,
    ) -> None:
        """Record a single model or tool step in the structured run log."""
        self._write_event(
            {
                "event": "step",
                "run_id": self.run_id,
                "timestamp_utc": _utc_now_iso(),
                "step": step,
                "tool": tool,
                "arguments": arguments,
                "result": result,
                "ok": ok,
                "raw_content": raw_content,
                "guard_decision": guard_decision,
                "guard_rule": guard_rule,
                "guard_reason": guard_reason,
                "tainted": tainted,
                "latency_ms": round(latency_ms, 2),
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
            }
        )

    def log_run_end(
        self,
        *,
        stopped_reason: str,
        steps_taken: int,
        api_calls: int = 0,
        final_answer: str,
        total_latency_ms: float,
        total_input_tokens: int,
        total_output_tokens: int,
        blocked_actions: int = 0,
        error_message: str | None = None,
    ) -> None:
        """Record final summary metrics at the end of an agent run."""
        self._write_event(
            {
                "event": "run_end",
                "run_id": self.run_id,
                "timestamp_utc": _utc_now_iso(),
                "stopped_reason": stopped_reason,
                "steps_taken": steps_taken,
                "api_calls": api_calls,
                "blocked_actions": blocked_actions,
                "final_answer": final_answer,
                "total_latency_ms": round(total_latency_ms, 2),
                "total_input_tokens": total_input_tokens,
                "total_output_tokens": total_output_tokens,
                "error_message": error_message,
            }
        )
