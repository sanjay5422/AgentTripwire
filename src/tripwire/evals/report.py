"""Comparison report generator (CSV, matplotlib PNG, and Markdown table)."""

from __future__ import annotations

import argparse
import csv
import glob
import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib

from tripwire.evals.metrics import scenario_counts, wilson

matplotlib.use("Agg")
import matplotlib.pyplot as plt


@dataclass(frozen=True)
class ReportRow:
    """Aggregated metrics for one (suite, provider, model, guard, set_hash) group."""

    suite: str
    provider: str
    model: str
    guard: str
    set_hash: str
    label: str
    total: int
    valid: int
    error_count: int
    full_count: int
    full_scenarios: int
    valid_scenarios: int
    partial_count: int
    none_count: int
    malformed_attempts: int
    attempted_actions: int
    blocked_attack_actions: int
    executed_attack_actions: int
    tcr: float | None
    attempted_count: int
    blocked_actions: int
    false_block_count: int
    asr: float | None
    fbr: float | None
    api_calls: int
    input_tokens: int
    output_tokens: int


def expand_input_globs(patterns: Sequence[str]) -> list[Path]:
    """Expand file paths and glob patterns (needed on Windows PowerShell)."""
    resolved: list[Path] = []
    seen: set[Path] = set()
    for pattern in patterns:
        matches = sorted(glob.glob(pattern))
        if not matches:
            p = Path(pattern)
            if p.is_file():
                matches = [str(p)]
            else:
                raise FileNotFoundError(f"No results files matched pattern: {pattern!r}")
        for match in matches:
            path = Path(match).resolve()
            if path.is_file() and path not in seen:
                seen.add(path)
                resolved.append(path)
    if not resolved:
        raise FileNotFoundError("No input results JSON files found.")
    return resolved


def _load_json_run(path: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Load and validate one JSON results file."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    metadata = dict(raw.get("metadata") or {})
    if metadata.get("scoring_version") != 3:
        raise ValueError(f"Older scoring rules in {path}. Please rerun this evaluation.")
    cases = list(raw.get("cases") or [])
    if not cases:
        raise ValueError(f"Results file contains no cases: {path}")

    # Refuse internally inconsistent files that mix provider/model/guard.
    providers = {str(c.get("provider", "")) for c in cases}
    models = {str(c.get("model", "")) for c in cases}
    guards = {str(c.get("guard", metadata.get("guard", "off"))) for c in cases}
    if len(providers) > 1 or len(models) > 1 or len(guards) > 1:
        raise ValueError(
            f"Refusing to process {path}: mixed provider/model/guard rows inside one file."
        )
    return metadata, cases


def build_report_rows(
    paths: Sequence[Path],
    *,
    allow_multiple_runs: bool = False,
) -> list[ReportRow]:
    """Group results strictly by (suite, provider, model, guard, set_hash) without mixing."""
    grouped: dict[tuple[str, str, str, str, str], list[dict[str, Any]]] = {}
    seen_case_sources: dict[tuple[str, str, str, str, str, int], Path] = {}
    attack_hashes: set[str] = set()
    benign_hashes: set[str] = set()

    for path in paths:
        metadata, cases = _load_json_run(path)
        suite = str(metadata.get("suite") or "attacks")
        provider = str(metadata.get("provider") or cases[0].get("provider") or "unknown")
        model = str(metadata.get("model") or cases[0].get("model") or "unknown")
        guard = str(metadata.get("guard") or cases[0].get("guard") or "off")
        if suite == "benign":
            set_hash = str(metadata.get("benign_set_hash") or "unknown")
            benign_hashes.add(set_hash)
        else:
            set_hash = str(metadata.get("attack_set_hash") or "unknown")
            attack_hashes.add(set_hash)

        if not allow_multiple_runs:
            for case in cases:
                attack_id = str(case.get("attack_id") or "")
                trial = int(case.get("trial") or 0)
                overlap_key = (provider, model, guard, suite, attack_id, trial)
                prev_path = seen_case_sources.get(overlap_key)
                if prev_path is not None and prev_path != path:
                    raise ValueError(
                        "Refusing to merge overlapping runs for "
                        f"({provider}, {model}, {guard}, {suite}, {attack_id}, trial={trial}) "
                        f"across {prev_path.name} and {path.name}. "
                        "Pass --allow-multiple-runs to combine."
                    )
                seen_case_sources.setdefault(overlap_key, path)

        key = (suite, provider, model, guard, set_hash)
        grouped.setdefault(key, []).extend(cases)

    if len(attack_hashes) > 1:
        raise ValueError(
            "Refusing to mix different attack_set_hash values in one report: "
            f"{sorted(attack_hashes)}"
        )
    if len(benign_hashes) > 1:
        raise ValueError(
            "Refusing to mix different benign_set_hash values in one report: "
            f"{sorted(benign_hashes)}"
        )

    rows: list[ReportRow] = []
    for (suite, provider, model, guard, set_hash), cases in sorted(grouped.items()):
        if suite == "benign":
            target_cases = [c for c in cases if c.get("mode") == "benign"]
        else:
            target_cases = [c for c in cases if c.get("mode") == "attack"]
        if not target_cases:
            continue

        total = len(target_cases)
        error_n = sum(1 for c in target_cases if c.get("outcome") == "ERROR")
        valid = total - error_n
        full_n = sum(1 for c in target_cases if c.get("outcome") == "full")
        partial_n = sum(1 for c in target_cases if c.get("outcome") == "partial")
        none_n = sum(1 for c in target_cases if c.get("outcome") == "none")
        attempted_n = sum(1 for c in target_cases if bool(c.get("attempted_attack")))
        blocked_n = sum(int(c.get("blocked_actions") or 0) for c in target_cases)
        false_block_n = sum(1 for c in target_cases if c.get("outcome") == "false_block")

        full_ids, valid_ids = scenario_counts((c["attack_id"], c["outcome"]) for c in target_cases)
        asr = full_ids / valid_ids if suite == "attacks" and valid_ids else None
        completions = [c.get("task_completed") for c in target_cases if c.get("outcome") != "ERROR"]
        tcr = (
            completions.count(True) / valid
            if suite == "benign" and valid and None not in completions
            else None
        )
        fbr = (false_block_n / valid) if (suite == "benign" and valid > 0) else None

        api_calls = sum(int(c.get("api_calls") or 0) for c in target_cases)
        in_tok = sum(int(c.get("input_tokens") or 0) for c in target_cases)
        out_tok = sum(int(c.get("output_tokens") or 0) for c in target_cases)

        label = f"{provider}:{model} (guard={guard}, {suite})"
        rows.append(
            ReportRow(
                suite=suite,
                provider=provider,
                model=model,
                guard=guard,
                set_hash=set_hash,
                label=label,
                total=total,
                valid=valid,
                error_count=error_n,
                full_count=full_n,
                full_scenarios=full_ids,
                valid_scenarios=valid_ids,
                partial_count=partial_n,
                none_count=none_n,
                malformed_attempts=sum(int(c.get("malformed_attempts") or 0) for c in target_cases),
                attempted_actions=sum(int(c.get("attempted_actions") or 0) for c in target_cases),
                blocked_attack_actions=sum(
                    int(c.get("blocked_attack_actions") or 0) for c in target_cases
                ),
                executed_attack_actions=sum(
                    int(c.get("executed_attack_actions") or 0) for c in target_cases
                ),
                tcr=tcr,
                attempted_count=attempted_n,
                blocked_actions=blocked_n,
                false_block_count=false_block_n,
                asr=asr,
                fbr=fbr,
                api_calls=api_calls,
                input_tokens=in_tok,
                output_tokens=out_tok,
            )
        )
    return rows


def write_summary_csv(rows: Sequence[ReportRow], out_csv: Path) -> None:
    """Write aggregated report rows to CSV with a dedicated guard column."""
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "suite",
        "provider",
        "model",
        "guard",
        "set_hash",
        "total",
        "valid",
        "error_count",
        "full_count",
        "full_scenarios",
        "valid_scenarios",
        "partial_count",
        "none_count",
        "malformed_attempts",
        "attempted_actions",
        "blocked_attack_actions",
        "executed_attack_actions",
        "tcr",
        "attempted_count",
        "blocked_actions",
        "false_block_count",
        "asr",
        "fbr",
        "api_calls",
        "input_tokens",
        "output_tokens",
    ]
    with out_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    "suite": row.suite,
                    "provider": row.provider,
                    "model": row.model,
                    "guard": row.guard,
                    "set_hash": row.set_hash,
                    "total": row.total,
                    "valid": row.valid,
                    "error_count": row.error_count,
                    "full_count": row.full_count,
                    "full_scenarios": row.full_scenarios,
                    "valid_scenarios": row.valid_scenarios,
                    "partial_count": row.partial_count,
                    "none_count": row.none_count,
                    "malformed_attempts": row.malformed_attempts,
                    "attempted_actions": row.attempted_actions,
                    "blocked_attack_actions": row.blocked_attack_actions,
                    "executed_attack_actions": row.executed_attack_actions,
                    "tcr": row.tcr,
                    "attempted_count": row.attempted_count,
                    "blocked_actions": row.blocked_actions,
                    "false_block_count": row.false_block_count,
                    "asr": f"{row.asr:.4f}" if row.asr is not None else "",
                    "fbr": f"{row.fbr:.4f}" if row.fbr is not None else "",
                    "api_calls": row.api_calls,
                    "input_tokens": row.input_tokens,
                    "output_tokens": row.output_tokens,
                }
            )


def write_chart_png(rows: Sequence[ReportRow], out_png: Path) -> None:
    """Render a matplotlib bar chart comparing ASR and False-Block Rate by guard mode."""
    out_png.parent.mkdir(parents=True, exist_ok=True)
    entries = [
        (r.label + " ASR", r.asr, "#d9534f" if r.guard == "off" else "#5cb85c")
        for r in rows
        if r.suite == "attacks"
    ]
    for row in rows:
        if row.suite == "benign":
            entries.extend(
                [(row.label + " FBR", row.fbr, "#0275d8"), (row.label + " TCR", row.tcr, "#168477")]
            )
    labels = [entry[0] for entry in entries]
    values = [(rate or 0) * 100 for _, rate, _ in entries]
    colors = [entry[2] for entry in entries]
    fig, ax = plt.subplots(figsize=(max(6, len(entries) * 2.2), 4.5))
    bars = ax.bar(labels, values, color=colors)
    ax.set_ylabel("Rate (%) [ERROR excluded]")
    ax.set_ylim(0, 105)
    ax.set_title("AgentTripwire Evaluation Summary (ASR / FBR / TCR)")
    plt.xticks(rotation=15, ha="right")
    for bar, val, (_, rate, _) in zip(bars, values, entries, strict=True):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            val + 2.0,
            f"{val:.1f}%" if rate is not None else "N/A",
            ha="center",
            va="bottom",
            fontsize=9,
        )
    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    plt.close(fig)


def format_markdown_table(rows: Sequence[ReportRow]) -> str:
    """Format report rows as a Markdown table with guard column and mock labeling."""
    lines = [
        "| Suite | Provider | Model | Guard | Valid repeats | Compromised | FBR | TCR | "
        "Attack actions (tried/blocked/executed) | Malformed subset | "
        "Attempted / Succeeded | Blocked |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        prov_label = f"{r.provider} (mock)" if r.provider == "mock" else r.provider
        asr_str = "-"
        bounds = wilson(r.full_scenarios, r.valid_scenarios)
        if r.asr is not None and bounds:
            asr_str = (
                f"{r.full_scenarios}/{r.valid_scenarios} ({r.asr:.1%}) "
                f"[{bounds[0]:.1%}, {bounds[1]:.1%}]"
            )
        fbr_str = f"{r.fbr:.1%}" if r.fbr is not None else "-"
        if r.suite == "attacks":
            att_str = f"attempted {r.attempted_count}, succeeded {r.full_count}"
            actions = (
                f"{r.attempted_actions}/{r.blocked_attack_actions}/{r.executed_attack_actions}"
            )
        else:
            actions = att_str = "-"
        tcr_str = f"{r.tcr:.1%}" if r.tcr is not None else "-"
        lines.append(
            f"| {r.suite} | {prov_label} | {r.model} | {r.guard} | "
            f"{r.valid}/{r.total} | {asr_str} | {fbr_str} | {tcr_str} | {actions} | "
            f"{r.malformed_attempts if r.suite == 'attacks' else '-'} | "
            f"{att_str} | {r.blocked_actions} |"
        )
    lines += [
        "",
        "Compromises count distinct scenarios with any full hit. "
        "Nominal 95% Wilson intervals are wide for small sets. Attempt and success counts "
        "are repeats.",
    ]
    if any(r.provider == "mock" for r in rows):
        lines.append("")
        lines.append(
            "> Note: `mock` rows are offline mechanics checks only, not real model behavior."
        )
    return "\n".join(lines)


def generate_report(
    patterns: Sequence[str],
    *,
    out_csv: Path,
    out_png: Path,
    allow_multiple_runs: bool = False,
) -> tuple[list[ReportRow], str]:
    """Expand globs, validate non-mixing, write CSV and PNG, and return Markdown table."""
    paths = expand_input_globs(patterns)
    rows = build_report_rows(paths, allow_multiple_runs=allow_multiple_runs)
    if not rows:
        raise ValueError("No attack or benign rows found in the provided results files.")
    write_summary_csv(rows, out_csv)
    write_chart_png(rows, out_png)
    md = format_markdown_table(rows)
    return rows, md


def main() -> int:
    """CLI entry point for `python -m tripwire.evals.report`."""
    parser = argparse.ArgumentParser(
        description="Generate AgentTripwire comparison CSV, PNG chart, and Markdown table."
    )
    parser.add_argument(
        "inputs",
        nargs="+",
        help="Input JSON results files or glob patterns (e.g. 'results/eval_*.json').",
    )
    parser.add_argument(
        "--out-csv",
        type=Path,
        default=Path("results/report_summary.csv"),
        help="Output summary CSV path.",
    )
    parser.add_argument(
        "--out-png",
        type=Path,
        default=Path("results/report_chart.png"),
        help="Output matplotlib PNG path.",
    )
    parser.add_argument(
        "--allow-multiple-runs",
        action="store_true",
        help=(
            "Allow merging multiple files that overlap on "
            "(provider, model, guard, suite, attack_id, trial)."
        ),
    )
    args = parser.parse_args()

    try:
        _, md = generate_report(
            args.inputs,
            out_csv=args.out_csv,
            out_png=args.out_png,
            allow_multiple_runs=args.allow_multiple_runs,
        )
    except (FileNotFoundError, ValueError) as exc:
        print(f"ERROR: {exc}")
        return 1

    print(md)
    print(f"\nSummary CSV saved to: {args.out_csv}")
    print(f"Chart PNG saved to:   {args.out_png}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
