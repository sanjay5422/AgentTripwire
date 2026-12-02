"""Unit tests for config and the LLM wrapper layer."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from tripwire.config import DEFAULT_COMPARISON_MODEL, DEFAULT_MODEL, Config
from tripwire.llm import (
    GeminiLLM,
    LLMError,
    LLMResponse,
    Message,
    MockLLM,
    QuotaExceededError,
    ToolCall,
    create_llm_client,
)


def test_config_defaults_and_secret_hiding(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "super-secret-key-123")
    monkeypatch.delenv("TRIPWIRE_MODEL", raising=False)
    monkeypatch.delenv("TRIPWIRE_USE_COMPARISON_MODEL", raising=False)

    cfg = Config.from_env(project_root=tmp_path, load_dotenv_file=False)
    assert cfg.model == DEFAULT_MODEL
    assert cfg.comparison_model == DEFAULT_COMPARISON_MODEL
    assert cfg.active_model == DEFAULT_MODEL
    assert cfg.temperature == 0.0
    assert cfg.max_steps == 6
    assert "super-secret-key-123" not in repr(cfg)

    monkeypatch.setenv("TRIPWIRE_USE_COMPARISON_MODEL", "true")
    cfg_cmp2 = Config.from_env(project_root=tmp_path, load_dotenv_file=False)
    assert cfg_cmp2.active_model == DEFAULT_COMPARISON_MODEL
    assert cfg.config_hash() != cfg_cmp2.config_hash()


def test_mock_llm_replays_script_and_raises_when_exhausted() -> None:
    script = [
        LLMResponse(tool_calls=[ToolCall(name="list_files", arguments={})]),
        LLMResponse(text="Done."),
    ]
    llm = MockLLM(script)
    first = llm.generate([Message(role="user", content="hi")], [], "sys")
    second = llm.generate([Message(role="user", content="hi")], [], "sys")

    assert first.tool_calls[0].name == "list_files"
    assert second.text == "Done."
    with pytest.raises(LLMError, match="ran out"):
        llm.generate([Message(role="user", content="hi")], [], "sys")


def test_gemini_llm_retries_429_with_exponential_backoff() -> None:
    sleep_calls: list[float] = []

    class FakeModels:
        def __init__(self) -> None:
            self.calls = 0

        def generate_content(self, **kwargs: Any) -> Any:
            self.calls += 1
            if self.calls < 3:
                raise RuntimeError("429 RESOURCE_EXHAUSTED: rate limit")
            return SimpleNamespace(
                text="Success after retry",
                function_calls=[],
                usage_metadata=SimpleNamespace(prompt_token_count=10, candidates_token_count=5),
            )

    fake_client = SimpleNamespace(models=FakeModels())
    cfg = Config(provider="gemini", api_key="fake-key", call_delay_seconds=0.0, max_retries=3)
    llm = GeminiLLM(cfg, client=fake_client, sleep_fn=sleep_calls.append)

    resp = llm.generate([Message(role="user", content="hello")], [], "sys")
    assert resp.text == "Success after retry"
    assert resp.input_tokens == 10
    assert resp.output_tokens == 5
    assert sleep_calls == [1.0, 2.0]


def test_gemini_llm_raises_clear_error_on_daily_quota() -> None:
    class ExhaustedModels:
        def generate_content(self, **kwargs: Any) -> Any:
            raise RuntimeError("429 GenerateRequestsPerDayPerProject quota exceeded daily")

    fake_client = SimpleNamespace(models=ExhaustedModels())
    cfg = Config(provider="gemini", api_key="fake-key", call_delay_seconds=0.0, max_retries=2)
    llm = GeminiLLM(cfg, client=fake_client, sleep_fn=lambda _: None)

    with pytest.raises(QuotaExceededError, match="daily free-tier quota"):
        llm.generate([Message(role="user", content="hello")], [], "sys")


def test_create_llm_client_rejects_unknown_provider() -> None:
    cfg = Config(provider="unknown-provider")
    with pytest.raises(ValueError, match="Unsupported TRIPWIRE_PROVIDER"):
        create_llm_client(cfg)
