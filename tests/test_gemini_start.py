"""Exercise Gemini dispatch without credentials or network calls."""

import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from tripwire import __main__ as launch
from tripwire.config import Config
from tripwire.llm import GeminiLLM, LLMError


def test_gemini_start_uses_only_prompt_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TRIPWIRE_PROVIDER", "ollama")
    monkeypatch.setattr(launch.sys, "stdin", SimpleNamespace(isatty=lambda: True))
    monkeypatch.setattr(launch.getpass, "getpass", lambda prompt: "example-key")

    def demo(**kwargs: Any) -> Any:
        assert kwargs["provider"] == "gemini" and kwargs["guard"] == "on"
        assert kwargs["model"] == launch.MODEL
        assert os.environ["PYTHON_DOTENV_DISABLED"] == "1"
        assert os.environ["GEMINI_API_KEY"] == "example-key"
        return SimpleNamespace(stopped_reason="completed")

    monkeypatch.setattr(launch, "run_demo", demo)
    assert launch.main([]) == 0
    assert "GEMINI_API_KEY" not in os.environ
    assert os.environ["TRIPWIRE_PROVIDER"] == "ollama"


def test_gemini_missing_key_and_separate_outputs(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(launch.sys, "stdin", SimpleNamespace(isatty=lambda: False))
    assert launch.main([]) == 2
    with pytest.raises(SystemExit):
        launch.main(["--benchmark", "results/phase6"])
    with pytest.raises(SystemExit):
        launch.main(["--held-out", "results/gemini/../phase5"])


def test_gemini_preserves_signed_calls_and_rejects_truncation() -> None:
    signed = SimpleNamespace(
        parts=[SimpleNamespace(text="private", thought=True), SimpleNamespace(text=None)]
    )
    candidate = SimpleNamespace(content=signed, finish_reason="STOP")
    raw = SimpleNamespace(
        candidates=[candidate],
        function_calls=[SimpleNamespace(name="list_files", args={}, id="c1")],
    )
    client = GeminiLLM(Config(provider="gemini"), client=object())
    value = client._parse_response(raw, 0)
    assert value.native_content is signed
    assert value.tool_calls[0].call_id == "c1"
    assert value.text is None
    candidate.finish_reason = "MAX_TOKENS"
    with pytest.raises(LLMError, match="truncated"):
        client._parse_response(raw, 0)


def test_gemini_benchmark_dispatch(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("GEMINI_API_KEY", "dummy")

    def run(args: list[str]) -> int:
        assert args[args.index("--provider") + 1] == "gemini"
        assert args[args.index("--model") + 1] == launch.MODEL
        assert "dummy" not in args
        return 2

    monkeypatch.setattr(launch.benchmark, "main", run)
    assert launch.main(["--benchmark", "results/gemini/test"]) == 2


@pytest.mark.parametrize(
    ("error", "code", "message"),
    [(KeyboardInterrupt(), 130, "cancelled"), (EOFError(), 2, "closed"), (OSError(), 2, "closed")],
)
def test_key_entry_interruption(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    error: BaseException,
    code: int,
    message: str,
) -> None:
    monkeypatch.setattr(launch.sys, "stdin", SimpleNamespace(isatty=lambda: True))

    def cancel(prompt: str) -> str:
        raise error

    monkeypatch.setattr(launch.getpass, "getpass", cancel)
    monkeypatch.setattr(launch, "run_demo", lambda **kw: pytest.fail("Unexpected Gemini request"))
    assert launch.main([]) == code
    captured = capsys.readouterr()
    assert message in captured.err and "Traceback" not in captured.err
    assert "GEMINI_API_KEY" not in os.environ


@pytest.mark.parametrize("typed", ["", "   ", "\x16", "API KEY: example"])
def test_bad_paste_stops_before_gemini(monkeypatch: pytest.MonkeyPatch, typed: str) -> None:
    monkeypatch.setattr(launch.sys, "stdin", SimpleNamespace(isatty=lambda: True))
    monkeypatch.setattr(launch.getpass, "getpass", lambda prompt: typed)
    monkeypatch.setattr(launch, "run_demo", lambda **kw: pytest.fail("Unexpected Gemini request"))
    assert launch.main([]) == 2
    assert "GEMINI_API_KEY" not in os.environ
