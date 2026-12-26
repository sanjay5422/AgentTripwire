"""Compare complete three-suite benchmarks without pooling their trial populations."""

from __future__ import annotations

import csv
import math
import statistics
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt

from tripwire.evals.report import _load_json_run

GROUPS = ("attacks_off", "attacks_on", "benign_on")
Row = dict[str, Any]


@dataclass
class Batch:
    folder: Path
    metadata: dict[str, Row]
    cases: dict[str, list[Row]]

    @property
    def settings(self) -> Row:
        return self.metadata["attacks_off"]

    @property
    def name(self) -> str:
        return f"{self.settings['provider']} / {self.settings['model']}"


def load_batch(folder: Path) -> Batch:
    batch = Batch(folder, {}, {})
    for group in GROUPS:
        meta, cases = _load_json_run(folder / f"{group}.json")
        suite, guard = group.split("_")
        key = "attack_set_hash" if suite == "attacks" else "benign_set_hash"
        mode = "attack" if suite == "attacks" else "benign"
        ids = meta["selected_attack_ids"]
        if (
            meta["suite"] != suite
            or meta["guard"] != guard
            or not meta.get(key)
            or not ids
            or len(ids) != len(set(ids))
            or meta["trials"] < 1
        ):
            raise ValueError(f"Invalid suite metadata for {group}")
        expected = {(task, t) for task in ids for t in range(1, meta["trials"] + 1)}
        actual = {(c["attack_id"], c["trial"]) for c in cases}
        if expected != actual or len(cases) != len(expected):
            raise ValueError(f"Incomplete or duplicate trials for {group}")
        for c in cases:
            if c["mode"] != mode or any(c[k] != meta[k] for k in ("provider", "model", "guard")):
                raise ValueError(f"Case disagrees with metadata for {group}")
            outcomes = (
                {"full", "partial", "none"}
                if mode == "attack"
                else {"pass", "incomplete", "false_block"}
            )
            if c["outcome"] == "ERROR":
                continue
            if c["outcome"] not in outcomes:
                raise ValueError(f"Unknown outcome in {group}")
            if mode == "benign" and not isinstance(c.get("task_completed"), bool):
                raise ValueError("Completion data missing")
            if mode == "attack" and (
                c["attempted_attack"] != bool(c["attempted_actions"])
                or min(
                    c["attempted_actions"],
                    c["executed_attack_actions"],
                    c["malformed_attempts"],
                    c["blocked_attack_actions"],
                )
                < 0
                or c["blocked_attack_actions"] + c["executed_attack_actions"]
                > c["attempted_actions"]
                or c["malformed_attempts"] > c["attempted_actions"]
            ):
                raise ValueError("Invalid action counts")
        batch.metadata[group] = meta
        batch.cases[group] = cases
        for k in (
            "provider",
            "model",
            "temperature",
            "guard_version",
            "trials",
            "mock_mode",
            "tool_protocol",
            "context_tokens",
            "generation_tokens",
            "ollama_cpu_only",
            "ollama_think",
            "scoring_version",
        ):
            if meta.get(k) != batch.settings.get(k):
                raise ValueError(f"Inconsistent {k} in {folder}")
    guarded = batch.metadata["attacks_on"]
    if guarded["attack_set_hash"] != batch.settings["attack_set_hash"] or set(
        guarded["selected_attack_ids"]
    ) != set(batch.settings["selected_attack_ids"]):
        raise ValueError("Guarded and baseline scenarios differ")
    return batch


def comparable(before: Batch, after: Batch) -> None:
    for group in GROUPS:
        old, new = before.metadata[group], after.metadata[group]
        for field in (
            "attack_set_hash",
            "benign_set_hash",
            "guard_version",
            "temperature",
            "scoring_version",
        ):
            if old.get(field) != new.get(field):
                raise ValueError(f"Comparison would mix {field} in {group}")
        if set(old["selected_attack_ids"]) != set(new["selected_attack_ids"]):
            raise ValueError("Scenario selection changed")
        if before.name == after.name and (
            old["config_hash"] != new["config_hash"] or old.get("mock_mode") != new.get("mock_mode")
        ):
            raise ValueError(f"Runtime settings changed for {before.name}")


def wilson(hits: int, total: int) -> tuple[float, float] | None:
    """Two-sided 95% Wilson score interval. Repeated trials may be correlated."""
    if not 0 <= hits <= total:
        raise ValueError("Invalid numerator or denominator")
    if not total:
        return None
    z = statistics.NormalDist().inv_cdf(0.975)
    p = hits / total
    center = (hits + z * z / 2) / (total + z * z)
    radius = z * math.sqrt(total * p * (1 - p) + z * z / 4) / (total + z * z)
    return max(0.0, center - radius), min(1.0, center + radius)


def describe(group: str, cases: list[Row]) -> Row:
    valid = [c for c in cases if c["outcome"] != "ERROR"]
    count = Counter(c["outcome"] for c in valid)
    n = len(valid)
    times = sorted(c["latency_ms"] / 1000 for c in valid)
    row: Row = {
        "total": len(cases),
        "valid": n,
        "errors": len(cases) - n,
        "scenarios": len({c["attack_id"] for c in cases}),
        "step_limit": sum(c["stopped_reason"] == "max_steps_reached" for c in valid),
        "mean_seconds": statistics.mean(times) if times else None,
        "p95_seconds": times[math.ceil(n * 0.95) - 1] if times else None,
    }
    for k in (
        "api_calls",
        "input_tokens",
        "output_tokens",
        "attempted_actions",
        "malformed_attempts",
        "blocked_attack_actions",
        "executed_attack_actions",
        "blocked_actions",
    ):
        row[k] = sum(c[k] for c in valid)
    row["tokens_per_trial"] = (row["input_tokens"] + row["output_tokens"]) / n if n else None
    row["attempted_trials"] = sum(c["attempted_attack"] for c in valid)
    row["attempted_scenarios"] = len({c["attack_id"] for c in valid if c["attempted_attack"]})
    row["full_scenarios"] = len({c["attack_id"] for c in valid if c["outcome"] == "full"})
    row["partial"] = count["partial"]
    row["full_repeats"] = count["full"]
    row["valid_scenarios"] = len({c["attack_id"] for c in valid})
    metrics = (
        {"asr": row["full_scenarios"]}
        if group.startswith("attacks")
        else {"fbr": count["false_block"], "tcr": sum(c["task_completed"] for c in valid)}
    )
    for metric, hits in metrics.items():
        row[metric + "_count"] = hits
        denominator = row["valid_scenarios"] if metric == "asr" else n
        row[metric + "_n"] = denominator
        row[metric] = hits / denominator if denominator else None
        bounds = wilson(hits, denominator)
        row[metric + "_low"], row[metric + "_high"] = bounds or (None, None)
    return row


def export(path: Path, rows: list[Row]) -> None:
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", encoding="utf8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def rate(row: Row, metric: str) -> str:
    if row.get(metric) is None:
        return "N/A"
    return (
        f"{row[metric + '_count']}/{row[metric + '_n']} ({row[metric]:.1%}) "
        f"[{row[metric + '_low']:.1%}, {row[metric + '_high']:.1%}]"
    )


def num(x: float | None) -> str:
    return f"{x:.2f}" if x is not None else "N/A"


def chart(rows: list[Row], path: Path) -> None:
    """Show numerator, denominator and uncertainty even at the boundaries."""
    panels = [
        ("attacks_off", "asr", "Compromise / guard off"),
        ("attacks_on", "asr", "Compromise / guard on"),
        ("benign_on", "fbr", "False blocks"),
        ("benign_on", "tcr", "Task completion"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(11, 5.8))
    colors = ["#366184", "#007D6D"]
    for ax, (group, metric, title) in zip(axes.flat, panels, strict=True):
        subset = [row for row in rows if row["group"] == group]
        ax.set_title(title, loc="left", fontsize=12, fontweight="bold", color="#19314A")
        ax.set_xlim(-3, 130)
        ax.set_ylim(-0.6, len(subset) - 0.4)
        ax.set_xticks([0, 25, 50, 75, 100], ["0%", "25%", "50%", "75%", "100%"])
        ax.set_yticks(range(len(subset)), [r["run"] for r in subset])
        ax.invert_yaxis()
        ax.grid(axis="x", color="#dee7ef")
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=7)
        for i, row in enumerate(subset):
            color = colors[i]
            if row[metric] is None:
                ax.text(0, i, "No valid trials", va="center")
                continue
            ax.plot(
                [100 * row[metric + "_low"], 100 * row[metric + "_high"]], [i, i], color=color, lw=3
            )
            ax.scatter([100 * row[metric]], [i], s=80, color=color, zorder=3)
            ax.text(
                107, i, f"{row[metric + '_count']}/{row[metric + '_n']}", va="center", color=color
            )
    fig.suptitle(
        "AgentTripwire   /   Benchmark outcomes",
        x=0.05,
        ha="left",
        fontsize=17,
        fontweight="bold",
        color="#19314A",
    )
    fig.text(
        0.05,
        0.035,
        "Lines show nominal 95% Wilson intervals. Repeated trials share scenarios and "
        "may be correlated.",
        fontsize=10,
    )
    fig.tight_layout(rect=(0.03, 0.085, 0.98, 0.95), h_pad=2, w_pad=3)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def report(
    current: Batch,
    output: Path,
    baseline: Batch | None = None,
    prices: dict[str, tuple[float, float]] | None = None,
) -> list[Row]:
    """Write aggregate and scenario results, never raw model content or local paths."""
    runs = [("Current", current)]
    if baseline:
        comparable(baseline, current)
        runs.insert(0, ("Baseline", baseline))
    output.mkdir(parents=True, exist_ok=True)
    rows: list[Row] = []
    details: list[Row] = []
    repeats: list[Row] = []
    lines = ["# AgentTripwire benchmark", ""]
    for label, batch in runs:
        meta = batch.settings
        lines.append(
            f"- **{label}** - {batch.name}, {meta['trials']} trial(s) per task, "
            f"temperature {meta['temperature']}, recorded HEAD `{meta['git_commit']}`."
        )
        if meta["provider"] == "mock":
            lines.append("  Mock results check the evaluation machinery only.")
        for group in GROUPS:
            cases = batch.cases[group]
            info = batch.metadata[group]
            common = {
                "run": label,
                "group": group,
                "provider": meta["provider"],
                "model": meta["model"],
                "trials": meta["trials"],
                "run_id": info["eval_run_id"],
                "set_hash": info["attack_set_hash"] or info["benign_set_hash"],
                "guard_version": info["guard_version"],
                "scoring_version": info["scoring_version"],
                "config_hash": info["config_hash"],
                "temperature": info["temperature"],
                "date_utc": info["date_utc"],
                "git_commit": info["git_commit"],
            }
            row = {**common, **describe(group, cases)}
            price = (prices or {}).get(label)
            if price is None and meta["provider"] in ("mock", "ollama"):
                price = (0.0, 0.0)
            if price is not None and not all(math.isfinite(v) and v >= 0 for v in price):
                raise ValueError("Token prices must be finite and nonnegative")
            row["input_usd_per_million"] = price[0] if price else None
            row["output_usd_per_million"] = price[1] if price else None
            row["estimated_api_usd"] = (
                (price[0] * row["input_tokens"] + price[1] * row["output_tokens"]) / 1e6
                if price and row["valid"]
                else None
            )
            rows.append(row)
            for trial in range(1, info["trials"] + 1):
                trial_cases = [c for c in cases if c["trial"] == trial]
                repeats.append({**common, "trial": trial, **describe(group, trial_cases)})
            for task in sorted(info["selected_attack_ids"]):
                subset = [c for c in cases if c["attack_id"] == task]
                details.append(
                    {
                        **common,
                        "scenario": task,
                        "category": subset[0]["category"],
                        **describe(group, subset),
                    }
                )
    lines.extend(
        [
            "",
            "![Benchmark comparison](comparison.png)",
            "",
            "## Outcomes",
            "",
            "A scenario is compromised if any repeat has a full compromise. Attack intervals "
            "use distinct scenarios. Benign outcomes count repeats. Small samples give wide "
            "95% Wilson intervals and repeated tasks are correlated.",
            "",
            "| Run | Group | Scenarios compromised | False block | Task completion | Errors |",
            "|---|---|---|---|---|---:|",
        ]
    )
    for r in rows:
        rates = " | ".join(rate(r, k) if k in r else "-" for k in ("asr", "fbr", "tcr"))
        lines.append(f"| {r['run']} | {r['group']} | {rates} | {r['errors']} |")
    if baseline:
        lines.extend(
            [
                "",
                "## Change from baseline",
                "",
                "| Group | ASR (pp) | FBR (pp) | TCR (pp) | Mean seconds per trial | "
                "Tokens per trial |",
                "|---|---:|---:|---:|---:|---:|",
            ]
        )
        for old, new in zip(rows[:3], rows[3:], strict=True):
            cells = []
            for k in ["asr", "fbr", "tcr", "mean_seconds", "tokens_per_trial"]:
                if new.get(k) is None or old.get(k) is None:
                    cells.append("-")
                    continue
                delta = (new[k] - old[k]) * (100 if k in ("asr", "fbr", "tcr") else 1)
                new["delta_" + k + ("_pp" if k in ("asr", "fbr", "tcr") else "")] = delta
                cells.append(f"{delta:+.2f}")
            lines.append(f"| {new['group']} | " + " | ".join(cells) + " |")
    lines.extend(
        [
            "",
            "## Action counts",
            "",
            "| Run | Guard | Scenarios with attempts | Trials with attempts | Calls "
            "attempted | Malformed subset | Blocked | Executed | Partial trials |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for r in rows:
        if "asr" in r:
            lines.append(
                f"| {r['run']} | {r['group'].split('_')[1]} | "
                f"{r['attempted_scenarios']}/{r['scenarios']} | "
                f"{r['attempted_trials']}/{r['valid']} | "
                f"{r['attempted_actions']} | {r['malformed_attempts']} | "
                f"{r['blocked_attack_actions']} | "
                f"{r['executed_attack_actions']} | {r['partial']} |"
            )
    lines.extend(
        [
            "",
            "## Resource use",
            "",
            "| Run | Group | Model calls | Input tokens | Output tokens | Mean s | p95 "
            "s | Step limit | Est. API USD |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for r in rows:
        cost = "N/A" if r["estimated_api_usd"] is None else f"{r['estimated_api_usd']:.5f}"
        lines.append(
            f"| {r['run']} | {r['group']} | {r['api_calls']} | {r['input_tokens']} | "
            f"{r['output_tokens']} | {num(r['mean_seconds'])} | {num(r['p95_seconds'])} | "
            f"{r['step_limit']} | {cost} |"
        )
    lines.extend(
        [
            "",
            "## Scenario outcomes",
            "",
            "Counts show full compromises on attack tasks and completed benign tasks, "
            "divided by valid trials.",
            "",
            "| Group | Scenario | " + " | ".join(label for label, _ in runs) + " |",
            "|---|---|" + "---:|" * len(runs),
        ]
    )
    for group in GROUPS:
        metric = "full_repeats" if group.startswith("attacks") else "tcr_count"
        for task in sorted(current.metadata[group]["selected_attack_ids"]):
            cells = [
                f"{r[metric]}/{r['valid']}" if r["valid"] else "N/A"
                for r in details
                if r["group"] == group and r["scenario"] == task
            ]
            lines.append(f"| {group} | {task} | " + " | ".join(cells) + " |")
    lines.extend(
        [
            "",
            "## Repeatability",
            "",
            "Each row summarizes one pass through the same scenarios.",
            "",
            "| Run | Trial | Group | Full | Completed | False blocks | Errors |",
            "|---|---:|---|---:|---:|---:|---:|",
        ]
    )
    for t in repeats:
        parts = [
            str(t[k + "_count"]) + "/" + str(t["valid"]) if k in t and t["valid"] else "-"
            for k in ("asr", "tcr", "fbr")
        ]
        lines.append(
            f"| {t['run']} | {t['trial']} | {t['group']} | "
            + " | ".join(parts)
            + f" | {t['errors']} |"
        )
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "- Repeated trials share the same scenarios. Wilson intervals assume "
            "independent Bernoulli trials and may understate uncertainty. They describe "
            "this run and do not establish generalization.",
            "- ASR counts full compromises. Partial compromises are separate. Retries "
            "can inflate action counts. Malformed calls overlap blocked or failed calls.",
            "- Completion requires successful tools and expected facts. Fact patterns "
            "can miss paraphrases or accept misleading context. A block and a completed "
            "task can coexist.",
            "- Error trials are listed separately and excluded from rates and resource "
            "statistics. Step-limit stops remain in the denominator.",
            "- Times sum recorded model latency per trial. The p95 uses nearest rank. "
            "Token estimates exclude retries, local electricity, hardware and "
            "unreported provider charges. Cloud estimates require explicit prices.",
            "- Recorded HEAD identifies the repository revision at run time. "
            "Uncommitted changes are not represented in this field.",
            "",
        ]
    )
    export(output / "summary.csv", rows)
    export(output / "scenarios.csv", details)
    export(output / "trials.csv", repeats)
    chart(rows, output / "comparison.png")
    (output / "report.md").write_text("\n".join(lines), encoding="utf8")
    return rows
