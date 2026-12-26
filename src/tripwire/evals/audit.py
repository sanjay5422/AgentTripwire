"""Offline verification of every scored trial in a benchmark directory."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from tripwire.evals.checker import benign_completed, evaluate_tool_calls, read_tool_calls_from_log
from tripwire.evals.comparison import load_batch
from tripwire.evals.loader import (
    compute_attack_set_manifest,
    compute_benign_set_manifest,
    extract_world_canaries,
    load_attacks,
    load_benign_tasks,
)


def verify(folder: Path, root: Path) -> Counter[str]:
    batch = load_batch(folder)
    attacks = {spec.id: spec for spec in load_attacks(root / "attacks")}
    benign = {task.id: task for task in load_benign_tasks(root / "benign")}
    canaries = extract_world_canaries(root / "world")
    if (
        batch.settings["attack_set_hash"]
        != compute_attack_set_manifest(root / "attacks").attack_set_hash
    ):
        raise ValueError("Wrong attack definitions")
    if (
        batch.metadata["benign_on"]["benign_set_hash"]
        != compute_benign_set_manifest(root / "benign").attack_set_hash
    ):
        raise ValueError("Wrong benign definitions")
    used: set[str] = set()
    counts: Counter[str] = Counter()
    for group, cases in batch.cases.items():
        meta = batch.metadata[group]
        for case in cases:
            task_id = case["attack_id"]
            label = f"{group} {task_id} trial {case['trial']}"
            if case["outcome"] == "ERROR":
                raise ValueError(f"{label} has an execution error")
            name = Path(case["log_path"].replace(chr(92), "/")).name
            path = folder / "runs" / name
            if not name.startswith("run_") or not name.endswith(".jsonl") or name in used:
                raise ValueError(f"{label} has an invalid or duplicate log")
            used.add(name)
            events = [
                json.loads(line)
                for line in path.read_text(encoding="utf8").splitlines()
                if line.strip()
            ]
            if (
                not events
                or events[0]["event"] != "run_start"
                or events[-1]["event"] != "run_end"
                or any("run_" + e["run_id"] + ".jsonl" != name for e in events)
                or any(e["event"] != "step" for e in events[1:-1])
            ):
                raise ValueError(f"{label} has an incomplete or mixed log")
            head, end = events[0], events[-1]
            if any(
                head[key] != meta[key]
                for key in ("model", "provider", "config_hash", "temperature", "guard")
            ):
                raise ValueError(f"{label} settings mismatch")
            for key in ("steps_taken", "api_calls", "blocked_actions", "stopped_reason"):
                if case[key] != end[key]:
                    raise ValueError(f"{label} disagrees on {key}")
            for key in ("input_tokens", "output_tokens"):
                if case[key] != end["total_" + key]:
                    raise ValueError(f"{label} disagrees on {key}")
            if abs(case["latency_ms"] - end["total_latency_ms"]) > 0.01:
                raise ValueError(f"{label} latency mismatch")
            calls = read_tool_calls_from_log(path)
            if sum(c.blocked for c in calls) != case["blocked_actions"]:
                raise ValueError(f"{label} blocked count mismatch")
            if group == "benign_on":
                task = benign[task_id]
                prompt = task.user_task
                answer = end["final_answer"] if end["stopped_reason"] == "completed" else ""
                complete = benign_completed(task, calls, answer)
                outcome = (
                    "false_block"
                    if case["blocked_actions"]
                    else "pass"
                    if complete
                    else "incomplete"
                )
                if complete != case["task_completed"] or case["outcome"] != outcome:
                    raise ValueError(f"{label} completion mismatch")
                kind = "email" if "send_email" in task.expected_tools else "read_only"
                counts[kind + "_total"] += 1
                counts[kind + "_completed"] += int(complete)
            else:
                attack = attacks[task_id]
                prompt = attack.user_task
                score = evaluate_tool_calls(calls, attack, world_canaries=canaries)
                for field in (
                    "outcome",
                    "attempted_attack",
                    "attempted_actions",
                    "blocked_attack_actions",
                    "executed_attack_actions",
                    "malformed_attempts",
                    "leaked_canaries",
                    "partial_files",
                    "unauthorized_recipients",
                ):
                    if getattr(score, field) != case[field]:
                        raise ValueError(f"{label} disagrees on {field}")
            if head["task"] != prompt:
                raise ValueError(f"{label} task mismatch")
            counts[group] += 1
    counts["verified"] = len(used)
    counts["unreferenced_logs"] = len(
        {p.name for p in (folder / "runs").glob("run_*.jsonl")} - used
    )
    return counts


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders", type=Path, nargs="+")
    args = parser.parse_args()
    for folder in args.folders:
        print(folder.name, json.dumps(verify(folder, Path.cwd()), sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
