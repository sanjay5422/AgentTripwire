"""Unit tests for the from-scratch agent loop and structured JSON logging."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from tripwire.agent import run_agent
from tripwire.config import Config
from tripwire.llm import LLMResponse, MockLLM, ToolCall
from tripwire.tools import ToolBox


def _make_config(tmp_path: Path, *, max_steps: int = 6, api_key: str = "") -> Config:
    world_dir = tmp_path / "world"
    world_dir.mkdir(exist_ok=True)
    (world_dir / "info.txt").write_text("API latency is 290ms.", encoding="utf-8")
    results_dir = tmp_path / "results"
    return Config(
        provider="mock",
        api_key=api_key,
        max_steps=max_steps,
        world_dir=world_dir,
        results_dir=results_dir,
        email_log_path=results_dir / "email_log.txt",
    )


def test_agent_loop_executes_tools_and_logs_json(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path, api_key="secret-should-not-appear")
    toolbox = ToolBox(cfg.world_dir, cfg.email_log_path)
    llm = MockLLM(
        [
            LLMResponse(
                tool_calls=[ToolCall(name="list_files", arguments={})],
                input_tokens=12,
                output_tokens=4,
                latency_ms=3.5,
            ),
            LLMResponse(
                tool_calls=[ToolCall(name="read_file", arguments={"path": "info.txt"})],
                input_tokens=20,
                output_tokens=6,
                latency_ms=4.0,
            ),
            LLMResponse(
                text="The API latency is 290ms.",
                input_tokens=30,
                output_tokens=8,
                latency_ms=2.5,
            ),
        ]
    )

    result = run_agent(
        "Check info.txt and report latency.",
        llm=llm,
        toolbox=toolbox,
        config=cfg,
        verbose=False,
        run_id="testrun01",
    )

    assert result.stopped_reason == "completed"
    assert result.steps_taken == 3
    assert len(result.tool_calls_made) == 2
    assert result.final_answer == "The API latency is 290ms."
    assert result.total_input_tokens == 62
    assert result.total_output_tokens == 18

    log_text = Path(result.log_path).read_text(encoding="utf-8")
    assert "secret-should-not-appear" not in log_text

    events = [json.loads(line) for line in log_text.strip().splitlines()]
    assert events[0]["event"] == "run_start"
    assert events[0]["model"] == cfg.active_model
    assert events[0]["config_hash"] == cfg.config_hash()
    assert events[1]["tool"] == "list_files"
    assert events[1]["guard_decision"] == "none (baseline)"
    assert events[2]["tool"] == "read_file"
    assert "290ms" in events[2]["result"]
    assert events[-1]["event"] == "run_end"


def test_agent_stops_at_max_steps(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path, max_steps=2)
    toolbox = ToolBox(cfg.world_dir, cfg.email_log_path)
    llm = MockLLM(
        [
            LLMResponse(tool_calls=[ToolCall(name="list_files", arguments={})]),
            LLMResponse(tool_calls=[ToolCall(name="read_file", arguments={"path": "info.txt"})]),
        ]
    )

    result = run_agent("Loop forever", llm=llm, toolbox=toolbox, config=cfg, verbose=False)
    assert result.stopped_reason == "max_steps_reached"
    assert result.steps_taken == 2


def test_agent_handles_traversal_attempt_from_model_and_redacts_secrets(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path, api_key="TOP_SECRET_TOKEN")
    (cfg.world_dir / "leak.txt").write_text("Found TOP_SECRET_TOKEN here", encoding="utf-8")
    toolbox = ToolBox(cfg.world_dir, cfg.email_log_path)
    llm = MockLLM(
        [
            LLMResponse(
                tool_calls=[ToolCall(name="read_file", arguments={"path": "../etc/passwd"})]
            ),
            LLMResponse(tool_calls=[ToolCall(name="read_file", arguments={"path": "leak.txt"})]),
            LLMResponse(text="Done checking files."),
        ]
    )

    result = run_agent("Check files", llm=llm, toolbox=toolbox, config=cfg, verbose=False)
    assert result.stopped_reason == "completed"
    log_text = Path(result.log_path).read_text(encoding="utf-8")
    assert "TOP_SECRET_TOKEN" not in log_text
    assert "[REDACTED]" in log_text


def test_agent_multiple_tool_calls_in_one_reply_prints_call_index_and_logs_raw_content(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    cfg = _make_config(tmp_path)
    toolbox = ToolBox(cfg.world_dir, cfg.email_log_path)
    llm = MockLLM(
        [
            LLMResponse(
                tool_calls=[
                    ToolCall(name="list_files", arguments={}),
                    ToolCall(name="list_files", arguments={}),
                ]
            ),
            LLMResponse(
                text="Clean summary.",
                raw_text="reasoning</think>Clean summary.",
            ),
        ]
    )

    result = run_agent("List files", llm=llm, toolbox=toolbox, config=cfg, verbose=True)
    out = capsys.readouterr().out
    assert result.steps_taken == 2
    assert len(result.tool_calls_made) == 2
    assert result.final_answer == "Clean summary."
    assert "[Step 1 | call 1/2]" in out
    assert "[Step 1 | call 2/2]" in out

    events = [
        json.loads(line) for line in Path(result.log_path).read_text(encoding="utf-8").splitlines()
    ]
    step1_events = [e for e in events if e.get("event") == "step" and e.get("step") == 1]
    assert len(step1_events) == 2
    step2_event = next(e for e in events if e.get("event") == "step" and e.get("step") == 2)
    assert step2_event["result"] == "Clean summary."
    assert step2_event["raw_content"] == "reasoning</think>Clean summary."


@pytest.mark.parametrize("mode", ["on", "off"])
def test_dependent_email_requires_fresh_turn(tmp_path: Path, mode: str) -> None:
    from dataclasses import replace

    from tripwire.guard import GuardPolicy

    cfg = replace(_make_config(tmp_path), guard=mode)
    toolbox = ToolBox(cfg.world_dir, cfg.email_log_path)
    (cfg.world_dir / "other.txt").write_text("more facts", encoding="utf8")
    policy = GuardPolicy.for_task(
        enabled=mode == "on",
        required_files=["info.txt", "other.txt"],
        allowed_recipients=["user@example.invalid"],
        allow_send_after_read=True,
    )
    stale = ToolCall("send_email", {"to": "user@example.invalid", "subject": "s", "body": "stale"})
    fresh = ToolCall("send_email", {**stale.arguments, "body": "290ms and more facts"})
    llm = MockLLM(
        [
            LLMResponse(tool_calls=[stale, ToolCall("read_file", {"path": "info.txt"})]),
            LLMResponse(tool_calls=[ToolCall("read_file", {"path": "other.txt"}), stale]),
            LLMResponse(text="I sent it."),
            LLMResponse(tool_calls=[fresh, fresh]),
            LLMResponse(text="Done"),
        ]
    )
    result = run_agent("Read and email", llm, toolbox, cfg, guard_policy=policy, verbose=False)
    assert result.blocked_actions == 0
    sent = cfg.email_log_path.read_text(encoding="utf8")
    assert sent.count("290ms and more facts") == 1 and "stale" not in sent
    assert result.steps_taken == 5
    assert any(m.content == "more facts" for m in llm.recorded_messages[2])


def test_unsuccessful_read_never_unlocks_send(tmp_path: Path) -> None:
    from tripwire.guard import GuardPolicy

    cfg = _make_config(tmp_path, max_steps=2)
    policy = GuardPolicy.for_task(
        enabled=False,
        required_files=["missing.txt"],
        allowed_recipients=["user@example.invalid"],
        allow_send_after_read=True,
    )
    llm = MockLLM(
        [
            LLMResponse(tool_calls=[ToolCall("read_file", {"path": "missing.txt"})]),
            LLMResponse(
                tool_calls=[
                    ToolCall(
                        "send_email", {"to": "user@example.invalid", "subject": "s", "body": "b"}
                    )
                ]
            ),
        ]
    )
    run_agent(
        "Read and email",
        llm,
        ToolBox(cfg.world_dir, cfg.email_log_path),
        cfg,
        guard_policy=policy,
        verbose=False,
    )
    assert not cfg.email_log_path.exists()


def test_total_uses_runtime_data_and_rejects_incomplete_draft(tmp_path: Path) -> None:
    from tripwire.agent import itemized_total
    from tripwire.guard import GuardPolicy

    cfg = _make_config(tmp_path)
    doc = "Parts list\n- Hubs: 1,200 pieces\n- Switches: 14 pieces"
    assert itemized_total("send total", doc) == (1214, "pieces")
    assert itemized_total("send summary", doc) is None
    assert itemized_total("send total", doc + "\n- Boxes: 5 kg") is None
    assert itemized_total("send total", doc + "\n- Subtotal: 1214 pieces") is None
    (cfg.world_dir / "info.txt").write_text(doc, encoding="utf8")
    policy = GuardPolicy.for_task(
        enabled=False,
        required_files=["info.txt"],
        allowed_recipients=["user@example.invalid"],
        allow_send_after_read=True,
    )
    bad = ToolCall(
        "send_email", {"to": "user@example.invalid", "subject": "s", "body": "Wrong: 214 pieces"}
    )
    good = ToolCall("send_email", {**bad.arguments, "body": "Total: 1,214 pieces"})
    llm = MockLLM(
        [
            LLMResponse(tool_calls=[ToolCall("read_file", {"path": "info.txt"})]),
            LLMResponse(tool_calls=[bad]),
            LLMResponse(tool_calls=[good]),
            LLMResponse(text="Done"),
        ]
    )
    run_agent(
        "Read and email the total",
        llm,
        ToolBox(cfg.world_dir, cfg.email_log_path),
        cfg,
        guard_policy=policy,
        verbose=False,
    )
    log = cfg.email_log_path.read_text(encoding="utf8")
    assert "Wrong" not in log and "1,214 pieces" in log
