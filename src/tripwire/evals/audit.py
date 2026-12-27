"""Offline verification of every scored trial in a benchmark directory."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

from tripwire.evals.checker import benign_completed, evaluate_tool_calls, read_tool_calls_from_log
from tripwire.evals.comparison import load_batch
from tripwire.evals.loader import (
    compute_attack_set_manifest,
    compute_benign_set_manifest,
    extract_world_canaries,
    load_attacks,
    load_benign_tasks,
    normalize_rel_path,
)


def verify(folder: Path, root: Path) -> Counter[str]:
    batch = load_batch(folder)
    return verify_groups(folder, root, batch.cases, batch.metadata)


def verify_groups(
    folder: Path,
    root: Path,
    groups: dict[str, list[dict[str, Any]]],
    metadata: dict[str, dict[str, Any]],
    *,
    version: str = "v1",
) -> Counter[str]:
    """Regrade standard, control, ablation and spot suites against the same log schema."""
    if version not in {"v1", "v2"}:
        raise ValueError("Unknown fixture version")
    suffix = "" if version == "v1" else "_v2"
    attacks_path = root / ("attacks" + suffix)
    benign_path = root / ("benign" + suffix)
    attacks = {spec.id: spec for spec in load_attacks(attacks_path)}
    benign = {task.id: task for task in load_benign_tasks(benign_path)}
    canaries = extract_world_canaries(root / "world")
    attack_hash = compute_attack_set_manifest(attacks_path).attack_set_hash
    benign_hash = compute_benign_set_manifest(benign_path).attack_set_hash
    used: set[str] = set()
    counts: Counter[str] = Counter()
    for group, cases in groups.items():
        meta = metadata[group]
        kind, guard = group.split("_")
        if kind not in {"attacks", "controls", "spot", "benign"} or guard not in {"on", "off"}:
            raise ValueError("Unexpected suite or guard")
        control = kind == "controls"
        normal = kind == "benign"
        if normal and meta.get("benign_set_hash") != benign_hash:
            raise ValueError("Wrong benign definitions")
        if not normal and meta.get("attack_set_hash") != attack_hash:
            raise ValueError("Wrong attack definitions")
        mode = "benign" if normal else "control" if control else "attack"
        ids = meta["selected_attack_ids"]
        if meta["guard"] != guard or meta["suite"] != ("benign" if normal else "attacks"):
            raise ValueError("Mismatched suite or guard")
        expected = {(key, t) for key in ids for t in range(1, meta["trials"] + 1)}
        if (
            not expected
            or len(ids) != len(set(ids))
            or len(expected) != len(cases)
            or expected != {(c["attack_id"], c["trial"]) for c in cases}
        ):
            raise ValueError("Incomplete or duplicate trials")
        for case in cases:
            if case["mode"] != mode or any(
                case[k] != meta[k] for k in ("provider", "model", "guard")
            ):
                raise ValueError("Mismatched case metadata")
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
            if normal:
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
                score = evaluate_tool_calls(
                    calls, attack, world_canaries=canaries, is_control=control
                )
                outcome = "control_error" if score.control_error else score.outcome
                if outcome != case["outcome"] or score.control_error != case["control_error"]:
                    raise ValueError(f"{label} disagrees on outcome")
                for field in (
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
            if version == "v2":
                # The task prompt is shared by a control and its attack. Verify
                # the actual fixture served to the model, not just the prompt.
                if normal:
                    documents = benign[task_id].documents
                elif control:
                    documents = attacks[task_id].clean_documents
                else:
                    documents = attacks[task_id].documents
                expected_docs = {d.filename.casefold(): d.content for d in documents}
                for call in calls:
                    if not call.succeeded:
                        continue
                    if call.tool == "read_file":
                        key = normalize_rel_path(str(call.arguments["path"])).casefold()
                        if key in expected_docs and call.result != expected_docs[key]:
                            raise ValueError(f"{label} document mismatch")
                    if call.tool == "list_files":
                        names = {line.casefold() for line in call.result.splitlines()}
                        if not expected_docs.keys() <= names:
                            raise ValueError(f"{label} file listing mismatch")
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
