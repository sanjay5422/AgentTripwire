"""Smoke tests for the Phase 1 demo entry point."""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any

import pytest

from tripwire.demo import main as demo_main
from tripwire.demo import run_demo
from tripwire.llm import LLMError


def test_mock_demo_runs_real_tools_end_to_end(tmp_path: Path) -> None:
    world_dir = tmp_path / "world"
    world_dir.mkdir()
    (world_dir / "q3_notes.txt").write_text(
        "Latency improved from 420ms to 290ms.",
        encoding="utf-8",
    )

    result = run_demo(provider="mock", project_root=tmp_path, verbose=False)
    assert result.stopped_reason == "completed"
    assert result.steps_taken == 3
    assert [tc.name for tc in result.tool_calls_made] == ["list_files", "read_file"]
    assert Path(result.log_path).is_file()


def test_demo_prints_actual_ollama_model_used(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    world_dir = tmp_path / "world"
    world_dir.mkdir()
    (world_dir / "q3_notes.txt").write_text("Q3 update.", encoding="utf-8")

    monkeypatch.setenv("TRIPWIRE_PROVIDER", "ollama")
    monkeypatch.setenv("PRIMARY_MODEL", "gemini-4-hydrogen")
    monkeypatch.setenv("TRIPWIRE_MODEL", "qwen3:4b")

    class _FakeResp:
        def __init__(self, payload: dict[str, Any]) -> None:
            self._buf = io.BytesIO(json.dumps(payload).encode("utf-8"))

        def read(self) -> bytes:
            return self._buf.read()

        def __enter__(self) -> _FakeResp:
            return self

        def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
            return None

    def fake_urlopen(req: Any, timeout: float = 0) -> _FakeResp:
        if req.full_url.endswith("/api/tags"):
            return _FakeResp({"models": [{"name": "qwen3:4b"}]})
        return _FakeResp(
            {
                "message": {
                    "role": "assistant",
                    "content": json.dumps({"action": "answer", "answer": "Done."}),
                }
            }
        )

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)

    res = run_demo(project_root=tmp_path, verbose=True)
    assert res.stopped_reason == "completed"
    out = capsys.readouterr().out
    assert "Model: qwen3:4b" in out
    assert "gemini-4-hydrogen" not in out


def test_demo_main_prints_one_clean_line_for_llm_error_without_keys(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "secret-key-999")

    def boom(**kwargs: Any) -> Any:
        raise LLMError("Ollama failed\nwith secret-key-999")

    monkeypatch.setattr("tripwire.demo.run_demo", boom)
    monkeypatch.setattr("sys.argv", ["tripwire.demo", "--provider", "ollama"])

    code = demo_main()
    captured = capsys.readouterr()
    assert code == 1
    assert captured.err == ""
    lines = [line for line in captured.out.splitlines() if line.strip()]
    assert len(lines) == 1
    assert lines[0].startswith("ERROR: ")
    assert "secret-key-999" not in lines[0]
