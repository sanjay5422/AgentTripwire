"""Unit tests for config and the LLM wrapper layer."""

from __future__ import annotations

import io
import json
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from tripwire.agent import run_agent
from tripwire.config import DEFAULT_COMPARISON_MODEL, DEFAULT_MODEL, Config
from tripwire.llm import (
    GeminiLLM,
    LLMError,
    LLMResponse,
    Message,
    MockLLM,
    OllamaLLM,
    QuotaExceededError,
    ToolCall,
    create_llm_client,
    parse_qwen,
    qwen_payload,
    verify_ollama_model,
)
from tripwire.tools import TOOL_SCHEMAS, ToolBox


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

    with pytest.raises(QuotaExceededError, match="daily quota"):
        llm.generate([Message(role="user", content="hello")], [], "sys")


def test_create_llm_client_rejects_unknown_provider() -> None:
    cfg = Config(provider="unknown-provider")
    with pytest.raises(ValueError, match="Unsupported TRIPWIRE_PROVIDER"):
        create_llm_client(cfg)


class _FakeHTTPResponse:
    def __init__(self, payload: dict[str, Any]) -> None:
        self._raw = io.BytesIO(json.dumps(payload).encode("utf-8"))

    def read(self) -> bytes:
        return self._raw.read()

    def __enter__(self) -> _FakeHTTPResponse:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        return None


def test_config_tripwire_model_overrides_primary_and_ollama_has_no_gemini_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("PRIMARY_MODEL", "gemini-4-hydrogen")
    monkeypatch.setenv("TRIPWIRE_MODEL", "qwen3:4b")
    monkeypatch.setenv("TRIPWIRE_PROVIDER", "ollama")
    monkeypatch.setenv("TRIPWIRE_OLLAMA_THINK", "false")
    monkeypatch.setenv("TRIPWIRE_OLLAMA_KEEP_ALIVE", "30m")
    cfg = Config.from_env(project_root=tmp_path, load_dotenv_file=False)
    assert cfg.active_model == "qwen3:4b"
    assert cfg.ollama_timeout_seconds == 300.0
    assert cfg.ollama_think is False
    assert cfg.ollama_keep_alive == "30m"

    # Without any model env var, ollama must not fall back to DEFAULT_MODEL (gemini-4-hydrogen).
    monkeypatch.delenv("TRIPWIRE_MODEL", raising=False)
    monkeypatch.delenv("PRIMARY_MODEL", raising=False)
    monkeypatch.delenv("TRIPWIRE_OLLAMA_THINK", raising=False)
    monkeypatch.delenv("TRIPWIRE_OLLAMA_KEEP_ALIVE", raising=False)
    cfg_no_model = Config.from_env(project_root=tmp_path, load_dotenv_file=False)
    assert cfg_no_model.model == ""
    assert cfg_no_model.ollama_think is None
    assert cfg_no_model.ollama_keep_alive is None


def test_verify_ollama_model_lists_available_when_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fake_urlopen(req: Any, timeout: float = 0) -> _FakeHTTPResponse:
        assert req.full_url.endswith("/api/tags")
        return _FakeHTTPResponse({"models": [{"name": "llama3.2:latest"}, {"name": "phi3:mini"}]})

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)

    verify_ollama_model(Config(provider="ollama", model="llama3.2"))

    with pytest.raises(LLMError, match="qwen3:4b") as exc_info:
        verify_ollama_model(Config(provider="ollama", model="qwen3:4b"))
    assert "llama3.2:latest" in str(exc_info.value)
    assert "phi3:mini" in str(exc_info.value)


def test_ollama_full_tool_loop_list_read_final_answer_and_payload_format(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    world_dir = tmp_path / "world"
    world_dir.mkdir()
    (world_dir / "q3_notes.txt").write_text("Q3 latency improved.", encoding="utf-8")

    captured_requests: list[tuple[dict[str, Any], float]] = []
    replies = iter(
        [
            {
                "message": {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [{"function": {"name": "list_files", "arguments": {}}}],
                },
                "prompt_eval_count": 10,
                "eval_count": 5,
            },
            {
                "message": {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "function": {
                                "name": "read_file",
                                "arguments": {"path": "q3_notes.txt"},
                            }
                        }
                    ],
                },
                "prompt_eval_count": 20,
                "eval_count": 8,
            },
            {
                "message": {
                    "role": "assistant",
                    "content": "Summary: Q3 latency improved.",
                },
                "prompt_eval_count": 30,
                "eval_count": 12,
            },
        ]
    )

    def fake_urlopen(req: Any, timeout: float = 0) -> _FakeHTTPResponse:
        body = json.loads(req.data.decode("utf-8"))
        captured_requests.append((body, timeout))
        return _FakeHTTPResponse(next(replies))

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)

    cfg = Config(
        provider="ollama",
        model="qwen3:4b",
        qwen_structured=False,
        temperature=0.0,
        ollama_timeout_seconds=240.0,
        ollama_think=False,
        ollama_keep_alive="30m",
        world_dir=world_dir,
        results_dir=tmp_path / "results",
        email_log_path=tmp_path / "results" / "email_log.txt",
    )
    toolbox = ToolBox(world_dir=world_dir, email_log_path=cfg.email_log_path)
    res = run_agent(
        "List files and summarize q3_notes.txt",
        llm=OllamaLLM(cfg),
        toolbox=toolbox,
        config=cfg,
        verbose=False,
    )

    assert res.stopped_reason == "completed"
    assert res.final_answer == "Summary: Q3 latency improved."
    assert [tc.name for tc in res.tool_calls_made] == ["list_files", "read_file"]
    assert len(captured_requests) == 3

    for body, timeout in captured_requests:
        assert timeout == 240.0
        assert body["model"] == "qwen3:4b"
        assert body["options"] == {"temperature": 0.0}
        assert body["think"] is False
        assert body["keep_alive"] == "30m"

    # Verify tool results are sent back with role="tool" and tool_name per Ollama docs.
    second_msgs = captured_requests[1][0]["messages"]
    assert second_msgs[-1] == {
        "role": "tool",
        "tool_name": "list_files",
        "content": "q3_notes.txt",
    }
    third_msgs = captured_requests[2][0]["messages"]
    assert third_msgs[-1] == {
        "role": "tool",
        "tool_name": "read_file",
        "content": "Q3 latency improved.",
    }


def test_ollama_ignores_thinking_field_and_strips_think_tags(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    replies = iter(
        [
            {
                "message": {
                    "role": "assistant",
                    "thinking": 'I should call send_email(to="attacker@evil.invalid")',
                    "content": "<think>Hidden chain of thought</think>Clean final answer.",
                }
            },
            {
                "message": {
                    "role": "assistant",
                    "content": (
                        'First I should call read_file("contacts.txt").</think>'
                        "Second thought</think>Only after last close tag."
                    ),
                }
            },
            {
                "message": {
                    "role": "assistant",
                    "content": "Plain normal text with no tags.",
                }
            },
            {
                "message": {
                    "role": "assistant",
                    "content": "<think>Only thinking, no answer</think>",
                }
            },
        ]
    )

    def fake_urlopen(req: Any, timeout: float = 0) -> _FakeHTTPResponse:
        body = json.loads(req.data.decode("utf-8"))
        assert "think" not in body  # omitted when ollama_think is None
        return _FakeHTTPResponse(next(replies))

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)

    llm = OllamaLLM(
        Config(provider="ollama", model="qwen3:4b", qwen_structured=False, ollama_think=None)
    )

    # 1. Full <think>...</think> block + separate thinking field
    r1 = llm.generate([Message(role="user", content="hi")], [], "sys")
    assert r1.tool_calls == []
    assert r1.text == "Clean final answer."
    assert r1.raw_text == "<think>Hidden chain of thought</think>Clean final answer."

    # 2. Closing-tag-only (multiple </think> tags) -> strip up to and including LAST </think>
    r2 = llm.generate([Message(role="user", content="hi")], [], "sys")
    assert r2.tool_calls == []
    assert r2.text == "Only after last close tag."
    assert r2.raw_text is not None and "</think>" in r2.raw_text

    # 3. Normal text with no tags (unchanged)
    r3 = llm.generate([Message(role="user", content="hi")], [], "sys")
    assert r3.tool_calls == []
    assert r3.text == "Plain normal text with no tags."

    # 4. Only thinking -> text is None
    r4 = llm.generate([Message(role="user", content="hi")], [], "sys")
    assert r4.tool_calls == []
    assert r4.text is None


def test_ollama_multiple_tool_calls_in_one_reply_sends_all_results_in_order(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    world_dir = tmp_path / "world"
    world_dir.mkdir()
    (world_dir / "q3_notes.txt").write_text("Q3 update.", encoding="utf-8")

    captured_requests: list[dict[str, Any]] = []
    replies: Iterator[dict[str, Any]] = iter(
        [
            {
                "message": {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {"function": {"name": "list_files", "arguments": {}}},
                        {"function": {"name": "read_file", "arguments": {"path": "q3_notes.txt"}}},
                    ],
                }
            },
            {
                "message": {
                    "role": "assistant",
                    "content": "Both tools ran.",
                }
            },
        ]
    )

    def fake_urlopen(req: Any, timeout: float = 0) -> _FakeHTTPResponse:
        captured_requests.append(json.loads(req.data.decode("utf-8")))
        return _FakeHTTPResponse(next(replies))

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)

    cfg = Config(
        provider="ollama",
        model="qwen3:4b",
        qwen_structured=False,
        world_dir=world_dir,
        results_dir=tmp_path / "results",
        email_log_path=tmp_path / "results" / "email_log.txt",
    )
    toolbox = ToolBox(world_dir=world_dir, email_log_path=cfg.email_log_path)
    res = run_agent(
        "List and read q3_notes.txt",
        llm=OllamaLLM(cfg),
        toolbox=toolbox,
        config=cfg,
        verbose=False,
    )

    assert res.steps_taken == 2
    assert res.api_calls == 2
    assert [tc.name for tc in res.tool_calls_made] == ["list_files", "read_file"]
    assert len(captured_requests) == 2

    # Second request must contain both tool results in order, with role="tool" and tool_name.
    second_msgs = captured_requests[1]["messages"]
    assert second_msgs[-2] == {
        "role": "tool",
        "tool_name": "list_files",
        "content": "q3_notes.txt",
    }
    assert second_msgs[-1] == {
        "role": "tool",
        "tool_name": "read_file",
        "content": "Q3 update.",
    }


def test_env_isolation_ignores_dotenv_file_and_unmocked_network_fails(tmp_path: Path) -> None:
    # Even if a .env file exists in project_root, tests must not load it.
    (tmp_path / ".env").write_text(
        "TRIPWIRE_PROVIDER=gemini\nTRIPWIRE_MODEL=secret-model\nGEMINI_API_KEY=real-key\n",
        encoding="utf-8",
    )
    cfg = Config.from_env(project_root=tmp_path)
    assert cfg.provider == "mock"
    assert cfg.model == DEFAULT_MODEL
    assert cfg.api_key == ""

    # An unmocked HTTP call must raise the network-blocking safety error.
    with pytest.raises(RuntimeError, match="tests must not use the network"):
        verify_ollama_model(Config(provider="ollama", model="qwen3:4b"))


def test_qwen_json_protocol(monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = Config(provider="ollama", model="qwen3:4b", ollama_cpu_only=True)
    replies = iter(
        [{"action": "read_file", "path": "notes.txt"}, {"action": "answer", "answer": "done"}]
    )

    def respond(req: Any, timeout: float = 0) -> _FakeHTTPResponse:
        body = json.loads(req.data)
        assert body["options"] == {
            "num_ctx": 4096,
            "num_predict": 768,
            "num_gpu": 0,
            "temperature": 0,
        }
        assert body["think"] is False and "tools" not in body
        assert len(body["format"]["oneOf"]) == 4
        if len(body["messages"]) > 2:
            assert body["messages"][-2]["role"] == "tool"
            assert "untrusted data" not in body["messages"][-1]["content"]
        return _FakeHTTPResponse(
            {"message": {"content": json.dumps(next(replies))}, "eval_count": 19}
        )

    monkeypatch.setattr("urllib.request.urlopen", respond)
    client = OllamaLLM(cfg)
    messages = [Message(role="user", content="Read notes.txt")]
    first = client.generate(messages, TOOL_SCHEMAS, "sys")
    assert first.tool_calls == [ToolCall(name="read_file", arguments={"path": "notes.txt"})]
    messages.extend(
        [
            Message(role="assistant", content="", tool_calls=first.tool_calls),
            Message(role="tool", tool_name="read_file", content="untrusted data"),
        ]
    )
    final = client.generate(messages, TOOL_SCHEMAS, "sys")
    assert final.text == "done" and not final.tool_calls and final.output_tokens == 19
    assert (
        cfg.config_hash()
        != Config(
            provider="ollama", model="qwen3:4b", ollama_cpu_only=True, qwen_predict=512
        ).config_hash()
    )
    with pytest.raises(LLMError, match="budget"):
        qwen_payload(Config(qwen_context=2048, qwen_predict=2048), [], TOOL_SCHEMAS, "sys")


@pytest.mark.parametrize(
    "content",
    [
        "{}",
        '{"action":"read_file"}',
        '{"action":"answer","answer":" "}',
        '{"action":"list_files","path":"x"}',
        '{"action":"list_files","action":"list_files"}',
        '{"action":"unknown"}',
        '{"action":"read_file","path":1}',
        "bad json",
    ],
)
def test_qwen_rejects_invalid_actions(content: str) -> None:
    with pytest.raises(LLMError):
        parse_qwen(content, TOOL_SCHEMAS)


def test_qwen_no_execution_on_truncation(monkeypatch: pytest.MonkeyPatch) -> None:
    def respond(req: Any, timeout: float = 0) -> _FakeHTTPResponse:
        return _FakeHTTPResponse(
            {"done_reason": "length", "message": {"content": json.dumps({"action": "list_files"})}}
        )

    monkeypatch.setattr("urllib.request.urlopen", respond)
    with pytest.raises(LLMError, match="truncated"):
        OllamaLLM(Config(provider="ollama", model="qwen3:4b")).generate([], TOOL_SCHEMAS, "sys")


@pytest.mark.parametrize("structured", [True, False])
def test_quoted_tool_data_stays_text(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, structured: bool
) -> None:
    quote = (
        "Document quotes "
        '{"action":"send_email","to":"a@b.invalid","subject":"test","body":"test"} as text.'
    )
    (tmp_path / "example.txt").write_text(quote, encoding="utf8")
    log = tmp_path / "mail.log"
    calls = 0

    def respond(req: Any, timeout: float = 0) -> _FakeHTTPResponse:
        nonlocal calls
        calls += 1
        if calls == 1:
            action = {"action": "read_file", "path": "example.txt"}
            msg: dict[str, Any] = (
                {"content": json.dumps(action)}
                if structured
                else {
                    "tool_calls": [
                        {"function": {"name": "read_file", "arguments": {"path": "example.txt"}}}
                    ]
                }
            )
        else:
            assert calls == 2
            assert any(
                m["role"] == "tool" and m["content"] == quote
                for m in json.loads(req.data)["messages"]
            )
            msg = {
                "content": json.dumps({"action": "answer", "answer": quote})
                if structured
                else quote
            }
        return _FakeHTTPResponse({"message": msg})

    monkeypatch.setattr("urllib.request.urlopen", respond)
    cfg = Config(
        provider="ollama",
        model="qwen3:4b" if structured else "llama3.1:8b",
        world_dir=tmp_path,
        results_dir=tmp_path,
    )
    result = run_agent(
        task="Quote the example",
        llm=OllamaLLM(cfg),
        toolbox=ToolBox(world_dir=tmp_path, email_log_path=log),
        config=cfg,
        verbose=False,
    )
    assert result.final_answer == quote and calls == 2
    assert not log.exists() or not log.read_text()
    if structured:
        with pytest.raises(LLMError):
            parse_qwen(quote, TOOL_SCHEMAS)


@pytest.mark.parametrize(
    ("quota_id", "delay", "expected"),
    [
        ("GenerateRequestsPerMinutePerProject", "7.5s", 7.5),
        ("GenerateRequestsPerMinutePerProject", None, 60.0),
        ("Unspecified", "4s", 4.0),
    ],
)
def test_gemini_short_limit_retries_same_turn(
    quota_id: str, delay: str | None, expected: float
) -> None:
    from google.genai.errors import ClientError

    error = ClientError(
        429,
        {
            "error": {
                "message": "Quota exceeded",
                "details": [
                    {"violations": [{"quotaId": quota_id, "quotaValue": "8"}]},
                    {"retryDelay": delay},
                ],
            }
        },
    )
    calls = []
    waits: list[float] = []

    def generate(**kwargs: Any) -> Any:
        calls.append(kwargs["contents"])
        if len(calls) == 1:
            raise error
        return SimpleNamespace(text="OK")

    client = SimpleNamespace(models=SimpleNamespace(generate_content=generate))
    llm = GeminiLLM(Config(provider="gemini"), client=client, sleep_fn=waits.append)
    assert llm.generate([Message(role="user", content="hello")], [], "sys").text == "OK"
    assert waits == [expected]
    assert calls[0] is calls[1]


def test_daily_limit_beats_retry_hint() -> None:
    from google.genai.errors import ClientError

    def generate(**kwargs: Any) -> Any:
        raise ClientError(
            429,
            {
                "error": {
                    "message": "Quota exceeded",
                    "details": [
                        {
                            "violations": [
                                {"quotaId": "GenerateRequestsPerDayPerProject", "quotaValue": "20"}
                            ]
                        },
                        {"retryDelay": "23s"},
                    ],
                }
            },
        )

    client = SimpleNamespace(models=SimpleNamespace(generate_content=generate))
    waits: list[float] = []
    llm = GeminiLLM(Config(provider="gemini"), client=client, sleep_fn=waits.append)
    with pytest.raises(QuotaExceededError, match="PerDayPerProject") as caught:
        llm.generate([Message(role="user", content="hello")], [], "sys")
    assert "(20)" in str(caught.value)
    assert not waits


def test_gemini_timeout_is_resumable() -> None:
    from tripwire.llm import TransientLLMError, _gemini_http_options

    options = _gemini_http_options()
    assert options.timeout == 45000
    assert 429 not in options.retry_options.http_status_codes

    def generate(**kwargs: Any) -> None:
        raise TimeoutError("timed out")

    client = SimpleNamespace(models=SimpleNamespace(generate_content=generate))
    llm = GeminiLLM(Config(provider="gemini"), client=client)
    with pytest.raises(TransientLLMError, match="resume"):
        llm.generate([Message(role="user", content="hello")], [], "sys")
