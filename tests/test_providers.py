"""Exercise cloud protocol handling without allowing real requests."""

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from tripwire import groq
from tripwire.agent import run_agent
from tripwire.config import Config, select_provider
from tripwire.groq import GroqLLM, parse_completion
from tripwire.llm import GeminiLLM, LLMError, Message, QuotaExceededError, create_llm_client
from tripwire.tools import ToolBox


@pytest.mark.parametrize("provider", ["gemini", "groq"])
def test_remote_requires_explicit_model_and_key(
    provider: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = Config(provider=provider)
    with pytest.raises(ValueError, match="explicit"):
        select_provider(cfg, None, "remote")
    with pytest.raises(ValueError, match="explicit"):
        select_provider(cfg, provider, None)
    with pytest.raises(ValueError, match="Missing"):
        select_provider(cfg, provider, "remote")
    monkeypatch.setenv("GROQ_API_KEY", "test-groq")
    monkeypatch.setenv("GEMINI_API_KEY", "test-gemini")
    remote = select_provider(Config(provider="ollama"), provider, "remote")
    assert remote.api_key == "test-" + provider
    assert remote.api_key not in repr(remote)
    assert remote.active_model == "remote"
    assert select_provider(remote, "ollama", "local").api_key == ""


def test_groq_two_calls_and_results(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = Config(
        provider="groq",
        model="test",
        api_key="test-token",
        call_delay_seconds=0,
        results_dir=tmp_path / "results",
        world_dir=tmp_path,
    )
    (tmp_path / "a.txt").write_text("source", encoding="utf8")
    responses = iter(
        [
            {
                "tool_calls": [
                    {
                        "id": str(i),
                        "type": "function",
                        "function": {
                            "name": "read_file",
                            "arguments": json.dumps({"path": "a.txt"}),
                        },
                    }
                    for i in range(2)
                ]
            },
            {"content": "done"},
        ]
    )
    requests = []

    def post(payload: dict[str, Any], key: str) -> tuple[int, dict[str, str], bytes]:
        assert key == "test-token"
        requests.append(payload)
        return (
            200,
            {},
            json.dumps(
                {
                    "choices": [{"message": next(responses)}],
                    "usage": {"prompt_tokens": 13, "completion_tokens": 2},
                }
            ).encode(),
        )

    monkeypatch.setattr(groq, "request_completion", post)
    result = run_agent(
        "read", create_llm_client(cfg), ToolBox(tmp_path, tmp_path / "mail"), cfg, verbose=False
    )
    assert result.total_input_tokens == 26 and result.total_output_tokens == 4
    assert result.final_answer == "done"
    messages = requests[1]["messages"]
    assert [m["tool_call_id"] for m in messages if m["role"] == "tool"] == ["0", "1"]
    assert messages[-1]["content"] == "source"
    assert "test-token" not in Path(result.log_path).read_text(encoding="utf8")


@pytest.mark.parametrize("status", [429, 401, 500])
def test_groq_errors_hide_secrets(status: int, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = Config(provider="groq", api_key="test-token", max_retries=0)
    monkeypatch.setattr(groq, "request_completion", lambda *a: (status, {}, b"test-token"))
    with pytest.raises(QuotaExceededError if status == 429 else LLMError) as error:
        GroqLLM(cfg).generate([], [], "")
    assert "test-token" not in str(error.value)


def test_bad_arguments_fail_closed() -> None:
    bad = {"id": "1", "function": {"name": "some_tool", "arguments": "[]"}}
    with pytest.raises(LLMError):
        parse_completion(json.dumps({"choices": [{"message": {"tool_calls": [bad]}}]}).encode(), 1)


def test_gemini_preserves_signed_turn_and_parallel_responses() -> None:
    from google.genai import types

    signed = types.Content(
        role="model",
        parts=[
            types.Part(
                function_call=types.FunctionCall(name="read_file", args={"path": "a"}, id="first"),
                thought_signature=b"test-signature",
            )
        ],
    )
    assert signed.parts
    raw = SimpleNamespace(
        candidates=[SimpleNamespace(content=signed)],
        text="",
        function_calls=[signed.parts[0].function_call],
    )
    llm = GeminiLLM(Config(provider="gemini"), client=object())
    reply = llm._parse_response(raw, 1.0)
    assert reply.tool_calls[0].call_id == "first"
    history = llm._build_contents(
        [
            Message("assistant", native_content=reply.native_content),
            Message("tool", "a", tool_name="read_file", call_id="first"),
            Message("tool", "b", tool_name="read_file", call_id="second"),
        ]
    )
    assert history[0] is signed and len(history) == 2
    assert [p.function_response.id for p in history[-1].parts] == ["first", "second"]
