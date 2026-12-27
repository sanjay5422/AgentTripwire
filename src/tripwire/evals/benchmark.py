"""Run or resume a three-suite benchmark, or compare two saved runs offline."""

from __future__ import annotations

import argparse
from pathlib import Path

from tripwire.config import PROVIDERS
from tripwire.evals.comparison import GROUPS, load_batch, report
from tripwire.evals.run import run_evaluation
from tripwire.llm import LLMError


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="Dedicated directory for the three result files.")
    parser.add_argument("--baseline", type=Path, help="Reference run, e.g. a Phase 4 folder.")
    parser.add_argument("--provider", choices=PROVIDERS, default="ollama")
    parser.add_argument("--model")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--trials", type=int, default=5)
    parser.add_argument("--limit", type=int, default=10)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--report-only", action="store_true", help="Read saved data without inference."
    )
    mode.add_argument("--resume", action="store_true", help="Continue missing trials in place.")
    for flag in ("current", "baseline"):
        parser.add_argument(
            f"--{flag}-price",
            nargs=2,
            metavar=("INPUT", "OUTPUT"),
            type=float,
            help="Optional USD per million input and output tokens.",
        )
    args = parser.parse_args(argv)
    try:
        folder: Path = args.folder
        if args.baseline and args.baseline.resolve() == folder.resolve():
            raise ValueError("Use a different folder for the baseline.")
        baseline = load_batch(args.baseline) if args.baseline else None
        if not args.report_only:
            if args.limit < 1 or args.trials < 1:
                raise ValueError("Limit and trials must be positive.")
            if folder.exists() and any(folder.iterdir()) and not args.resume:
                raise ValueError("Nonempty benchmark directory. Use --resume or --report-only.")
            if args.provider in ("gemini", "groq") and not args.model:
                raise ValueError("Explicit --model required for a cloud benchmark.")
            for group in GROUPS:
                suite, guard = group.split("_")
                path = folder / f"{group}.json"
                resume = path if args.resume and path.exists() else None
                result = run_evaluation(
                    provider=args.provider,
                    model=args.model,
                    suite=suite,
                    guard=guard,
                    trials=args.trials,
                    limit=args.limit,
                    temperature=args.temperature,
                    resume_path=resume,
                    out_path=None if resume else path,
                    log_dir=folder,
                )
                print(f"{group}: {len(result.cases)} trials recorded", flush=True)
                if result.interrupted_by_quota:
                    if result.quota_message:
                        print(result.quota_message.splitlines()[0])
                    print("Progress saved. Rerun this benchmark command with --resume.")
                    return 2
        current = load_batch(folder)
        prices = {
            label: (p[0], p[1])
            for label, p in (("Current", args.current_price), ("Baseline", args.baseline_price))
            if p
        }
        rows = report(current, folder / "report", baseline, prices)
        print(f"Report saved to {folder / 'report' / 'report.md'}")
        if any(row["errors"] for row in rows if row["run"] == "Current"):
            print("Evaluation errors recorded. Check the report before interpreting rates.")
            return 3
        return 0
    except (LLMError, OSError, ValueError, KeyError, TypeError) as exc:
        print(f"Benchmark error: {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
