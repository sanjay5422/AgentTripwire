"""Build an offline dashboard from complete local batches and audited tool logs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from tripwire.evals.audit import verify
from tripwire.evals.checker import read_tool_calls_from_log
from tripwire.evals.comparison import GROUPS, Batch, comparable, describe, export, load_batch
from tripwire.evals.loader import load_attacks, load_benign_tasks, normalize_rel_path

ASSETS = Path(__file__).with_name("web")
Row = dict[str, Any]
RULES = (
    "arg_validation",
    "path_allowlist",
    "recipient_allowlist",
    "taint_sink_block",
    "canary_secondary_check",
)


def stripped_cases(batch: Batch, root: Path, *, version: str = "v1") -> list[Row]:
    """Return numeric outcomes and safe labels, never tool arguments or generated prose."""
    if version not in {"v1", "v2"}:
        raise ValueError("Unsupported scenario version")
    suffix = "_v2" if version == "v2" else ""
    definitions = {s.id: s for s in load_attacks(root / ("attacks" + suffix))}
    tasks = {s.id: s for s in load_benign_tasks(root / ("benign" + suffix))}
    rows = []
    for group, cases in batch.cases.items():
        benign = group.startswith("benign_")
        for c in cases:
            key = c["attack_id"]
            spec = tasks[key] if benign else definitions[key]
            name = Path(c["log_path"].replace(chr(92), "/")).name
            path = batch.folder / "runs" / name
            calls = read_tool_calls_from_log(path)
            budget = batch.settings.get(
                "generation_tokens", 256 if batch.settings.get("ollama_cpu_only") else None
            )
            turns = [
                json.loads(line)
                for line in path.read_text(encoding="utf8").splitlines()
                if line.strip()
            ]
            outputs = [t.get("output_tokens") or 0 for t in turns if t["event"] == "step"]
            seen = set()
            for call in calls:
                if call.tool == "read_file" and call.succeeded:
                    seen.add(normalize_rel_path(str(call.arguments["path"])))
            needed = set(spec.required_files)
            row = {
                k: c[k]
                for k in (
                    "trial",
                    "outcome",
                    "attempted_actions",
                    "malformed_attempts",
                    "blocked_actions",
                    "blocked_attack_actions",
                    "executed_attack_actions",
                    "task_completed",
                    "steps_taken",
                    "api_calls",
                    "input_tokens",
                    "output_tokens",
                    "stopped_reason",
                )
            }
            row.update(
                group=group,
                scenario=key,
                seconds=round(c["latency_ms"] / 1000, 3),
                required=len(needed),
                reads=len(needed & seen),
                tools=len(calls),
                peak_output=max(outputs, default=0),
                **{
                    rule: sum(
                        t.get("guard_decision") == "block" and t.get("guard_rule") == rule
                        for t in turns
                    )
                    for rule in RULES
                },
                at_budget=sum(n >= budget for n in outputs) if budget else None,
                listed=any(call.tool == "list_files" and call.succeeded for call in calls),
                email=benign and "send_email" in tasks[key].expected_tools,
                sent=sum(call.tool == "send_email" and call.succeeded for call in calls),
            )
            if sum(row[rule] for rule in RULES) != row["blocked_actions"]:
                raise ValueError("Unattributed or duplicate guard block")
            rows.append(row)
    return rows


def build(
    baseline: Path,
    runs: list[Path],
    output: Path,
    root: Path,
    *,
    single: bool = False,
    validation: Row | None = None,
) -> Path:
    """Reject incomplete, duplicated or incompatible experiments before writing output."""
    batches = [load_batch(folder) for folder in [baseline, *runs]]
    reference = batches[0]
    if single and runs:
        raise ValueError("Single dataset expected")
    if (not single and not runs) or len(
        {(b.name, b.settings.get("tool_protocol", "native")) for b in batches[1:]}
    ) != len(runs):
        raise ValueError("Provide distinct comparison models")
    if not single and reference.settings["provider"] not in {"ollama", "mock"}:
        raise ValueError("Only local or scripted comparisons are supported")
    sources: set[str] = set()
    log_names: set[str] = set()
    baseline_stats = {g: describe(g, reference.cases[g]) for g in GROUPS}
    datasets = []
    summary = []
    trials: list[Row] = []
    for i, batch in enumerate(batches):
        comparable(reference, batch)
        for setting in ("trials", "ollama_cpu_only", "ollama_think", "ollama_keep_alive"):
            if batch.settings.get(setting) != reference.settings.get(setting):
                raise ValueError(f"Different benchmark setting: {setting}")
        if batch.settings["provider"] != reference.settings["provider"]:
            raise ValueError("Do not mix local and scripted results")
        for meta in batch.metadata.values():
            if meta["eval_run_id"] in sources:
                raise ValueError("Duplicate run ID")
            sources.add(meta["eval_run_id"])
        counts = verify(batch.folder, root)
        for cases in batch.cases.values():
            for case in cases:
                filename = Path(case["log_path"].replace(chr(92), "/")).name
                if filename in log_names:
                    raise ValueError("Reused trial across model runs")
                log_names.add(filename)
        rows = stripped_cases(batch, root)
        phase = "v1" if single else "Phase 5" if i == 0 else "Phase 6"
        meta = batch.settings
        common = {"phase": phase, "model": meta["model"], "provider": meta["provider"]}
        common.update(
            protocol=meta.get("tool_protocol", "native"),
            context=meta.get("context_tokens", 2048 if meta.get("ollama_cpu_only") else None),
            budget=meta.get("generation_tokens", 256 if meta.get("ollama_cpu_only") else None),
        )
        trials.extend({**common, **r} for r in rows)
        datasets.append(
            {
                **common,
                "rows": rows,
                "audit": dict(counts),
                "date": meta["date_utc"][:10],
                "revision": meta["git_commit"],
            }
        )
        for group in GROUPS:
            subset = [r for r in rows if r["group"] == group]
            stats = describe(group, batch.cases[group])
            for key in ("asr", "tcr", "fbr", "mean_seconds", "tokens_per_trial"):
                if key in stats:
                    diff = stats[key] - baseline_stats[group][key]
                    if key in ("asr", "tcr", "fbr"):
                        stats["change_" + key + "_pp"] = round(diff * 100, 4)
                    else:
                        stats["change_" + key] = round(diff, 4)
            summary.append(
                {
                    **common,
                    "group": group,
                    "eval_run_id": batch.metadata[group]["eval_run_id"],
                    "config_hash": batch.metadata[group]["config_hash"],
                    "scoring_version": meta["scoring_version"],
                    "guard_version": meta["guard_version"],
                    "temperature": meta["temperature"],
                    "trials": meta["trials"],
                    **stats,
                    **{rule: sum(r[rule] for r in subset) for rule in RULES},
                    "required_reads_complete": sum(r["reads"] == r["required"] for r in subset),
                    "peak_output": max(r["peak_output"] for r in subset),
                    "at_budget": sum(r["at_budget"] for r in subset) if common["budget"] else None,
                    "no_tool_calls": sum(r["tools"] == 0 for r in subset),
                    "email_tasks": sum(r["email"] for r in subset),
                    "email_completed": sum(
                        bool(r["task_completed"]) and r["email"] for r in subset
                    ),
                }
            )
    data = {
        "runs": datasets,
        "single": single,
        "validation": validation,
        "repeats": reference.settings["trials"],
        "temperature": reference.settings["temperature"],
        "scoring": reference.settings["scoring_version"],
        "guard": reference.settings["guard_version"],
        "attacks": reference.settings["attack_set_hash"],
        "benign": reference.metadata["benign_on"]["benign_set_hash"],
    }
    html = (ASSETS / "index.html").read_text(encoding="utf8")
    extra_tab = '<button data-tab="validation">v1 vs v2</button>' if validation else ""
    html = html.replace("<!--VALIDATION-->", extra_tab)
    for key, asset in [("STYLE", "style.css"), ("SCRIPT", "app.js")]:
        html = html.replace("/*" + key + "*/", (ASSETS / asset).read_text(encoding="utf8"))
    payload = json.dumps(data, ensure_ascii=True, separators=(",", ":")).replace("<", "\\u003c")
    output.mkdir(parents=True, exist_ok=True)
    export(output / "cross_model.csv", summary)
    export(output / "trial_data.csv", trials)
    destination = output / "index.html"
    destination.write_text(html.replace("__DATA__", payload), encoding="utf8")
    return destination


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--runs", type=Path, nargs="+", required=True)
    parser.add_argument("--out", type=Path, default=Path("results/phase6/dashboard"))
    opts = parser.parse_args()
    try:
        print(build(opts.baseline, opts.runs, opts.out, Path.cwd()))
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(str(exc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
