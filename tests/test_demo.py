"""Smoke tests for the Phase 1 demo entry point."""

from __future__ import annotations

from pathlib import Path

from tripwire.demo import run_demo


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
