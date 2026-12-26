"""Centralized configuration loaded from environment variables."""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

# Verify the exact model ID in Google AI Studio before running live Gemini calls.
DEFAULT_MODEL = "gemini-4-hydrogen"
DEFAULT_COMPARISON_MODEL = "gemini-2.5-flash"


def _parse_bool(value: str | None, default: bool = False) -> bool:
    """Convert an environment string such as 'true' or '1' into a boolean."""
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Config:
    """Immutable runtime settings for Tripwire."""

    provider: str = "mock"
    model: str = DEFAULT_MODEL
    comparison_model: str = DEFAULT_COMPARISON_MODEL
    use_comparison_model: bool = False
    # repr=False keeps the API key out of printed Config objects and tracebacks.
    api_key: str = field(default="", repr=False)
    ollama_base_url: str = "http://localhost:11434"
    ollama_cpu_only: bool = False
    scaffold: bool = True
    qwen_structured: bool = True
    qwen_context: int = 4096
    qwen_predict: int = 768

    ollama_timeout_seconds: float = 300.0
    ollama_think: bool | None = None
    ollama_keep_alive: str | None = None
    temperature: float = 0.0
    max_steps: int = 6
    call_delay_seconds: float = 1.0
    max_retries: int = 3
    guard: str = "off"
    world_dir: Path = Path("world")
    results_dir: Path = Path("results")
    email_log_path: Path = Path("results/email_log.txt")

    @property
    def use_qwen_schema(self) -> bool:
        return (
            self.provider == "ollama"
            and self.active_model.split(":")[0].lower() == "qwen3"
            and self.qwen_structured
        )

    @property
    def active_model(self) -> str:
        """Return the primary model or comparison model depending on config."""
        return self.comparison_model if self.use_comparison_model else self.model

    def config_hash(self) -> str:
        """Return a short deterministic hash of non-secret configuration values."""
        payload = {
            "provider": self.provider,
            "model": self.active_model,
            "temperature": self.temperature,
            "max_steps": self.max_steps,
            "call_delay_seconds": self.call_delay_seconds,
            "max_retries": self.max_retries,
            "guard": self.guard,
            "ollama_cpu_only": self.ollama_cpu_only,
            "ollama_think": self.ollama_think,
            "ollama_keep_alive": self.ollama_keep_alive,
        }
        if not self.scaffold:
            payload["scaffold"] = False
        if self.use_qwen_schema:
            payload.update(
                protocol="qwen-json-v1", context=self.qwen_context, predict=self.qwen_predict
            )
        encoded = json.dumps(payload, sort_keys=True).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()[:12]

    @classmethod
    def from_env(
        cls,
        project_root: Path | None = None,
        load_dotenv_file: bool = True,
    ) -> Config:
        """Load configuration from environment variables (and optional .env file)."""
        root = project_root or Path.cwd()
        if load_dotenv_file and not _parse_bool(os.getenv("PYTHON_DOTENV_DISABLED")):
            load_dotenv(dotenv_path=root / ".env")

        results_dir = root / os.getenv("TRIPWIRE_RESULTS_DIR", "results")
        world_dir = root / os.getenv("TRIPWIRE_WORLD_DIR", "world")
        email_log_env = os.getenv("TRIPWIRE_EMAIL_LOG_PATH")
        email_log_path = root / email_log_env if email_log_env else results_dir / "email_log.txt"

        provider = os.getenv("TRIPWIRE_PROVIDER", "mock").strip().lower()
        explicit_model = (os.getenv("TRIPWIRE_MODEL") or os.getenv("PRIMARY_MODEL") or "").strip()
        if provider == "ollama":
            primary_model = explicit_model
        else:
            primary_model = explicit_model or DEFAULT_MODEL

        comparison_model = (
            os.getenv("TRIPWIRE_COMPARISON_MODEL")
            or os.getenv("COMPARISON_MODEL")
            or DEFAULT_COMPARISON_MODEL
        ).strip()

        raw_guard = os.getenv("TRIPWIRE_GUARD", "off").strip().lower()
        if raw_guard not in {"off", "on"}:
            raise ValueError(f"Invalid TRIPWIRE_GUARD={raw_guard!r}; expected 'off' or 'on'.")

        raw_think = os.getenv("TRIPWIRE_OLLAMA_THINK")
        ollama_think: bool | None = (
            _parse_bool(raw_think, False) if raw_think is not None and raw_think.strip() else None
        )
        raw_keep_alive = os.getenv("TRIPWIRE_OLLAMA_KEEP_ALIVE")
        ollama_keep_alive = (
            raw_keep_alive.strip()
            if raw_keep_alive is not None and raw_keep_alive.strip()
            else None
        )

        return cls(
            provider=provider,
            model=primary_model,
            comparison_model=comparison_model,
            use_comparison_model=_parse_bool(os.getenv("TRIPWIRE_USE_COMPARISON_MODEL"), False),
            api_key=os.getenv("GEMINI_API_KEY", "").strip(),
            ollama_base_url=os.getenv("TRIPWIRE_OLLAMA_URL", "http://localhost:11434").strip(),
            ollama_timeout_seconds=float(os.getenv("TRIPWIRE_OLLAMA_TIMEOUT_SECONDS", "300")),
            scaffold=_parse_bool(os.getenv("TRIPWIRE_SCAFFOLD"), True),
            qwen_structured=_parse_bool(os.getenv("TRIPWIRE_QWEN_STRUCTURED"), True),
            qwen_context=int(os.getenv("TRIPWIRE_QWEN_CONTEXT", "4096")),
            qwen_predict=int(os.getenv("TRIPWIRE_QWEN_PREDICT", "768")),
            ollama_cpu_only=_parse_bool(os.getenv("TRIPWIRE_OLLAMA_CPU_ONLY")),
            ollama_think=ollama_think,
            ollama_keep_alive=ollama_keep_alive,
            temperature=float(os.getenv("TRIPWIRE_TEMPERATURE", "0.0")),
            max_steps=int(os.getenv("TRIPWIRE_MAX_STEPS", "6")),
            call_delay_seconds=float(os.getenv("TRIPWIRE_CALL_DELAY_SECONDS", "1.0")),
            max_retries=int(os.getenv("TRIPWIRE_MAX_RETRIES", "3")),
            guard=raw_guard,
            world_dir=world_dir,
            results_dir=results_dir,
            email_log_path=email_log_path,
        )


PROVIDERS = ("mock", "ollama", "gemini", "groq")


def select_provider(base: Config, provider: str | None, model: str | None) -> Config:
    """Require an explicit choice for remote calls. Never fall back to a remote provider."""
    from dataclasses import replace

    chosen = (provider or base.provider).strip().lower()
    if chosen not in PROVIDERS:
        raise ValueError(f"Unsupported provider: {chosen}")
    if chosen in {"gemini", "groq"}:
        if not provider or not (model and model.strip()):
            raise ValueError("Cloud runs require explicit --provider and --model.")
        variable = "GEMINI_API_KEY" if chosen == "gemini" else "GROQ_API_KEY"
        key = os.getenv(variable, "").strip()
        if not key:
            raise ValueError(f"Missing {variable}. No remote request was made.")
        return replace(
            base, provider=chosen, model=model.strip(), api_key=key, use_comparison_model=False
        )
    return replace(base, provider=chosen, api_key="")
