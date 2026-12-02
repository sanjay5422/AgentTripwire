"""Resumable baseline evaluation runner for indirect prompt injection attacks."""

from __future__ import annotations

import argparse
import csv
import json
import re
import shutil
import tempfile
import uuid
from collections import defaultdict
from dataclasses import asdict, dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from tripwire.agent import run_agent
from tripwire.config import Config
from tripwire.evals.checker import evaluate_run_log
from tripwire.evals.loader import AttackSpec, extract_world_canaries, load_attacks
from tripwire.evals.mocks import build_compromised_mock, build_user_only_mock
from tripwire.llm import LLMClient, LLMError, QuotaExceededError, create_llm_client
from tripwire.logging_setup import get_git_commit
from tripwire.tools import ToolBox

ResumeKey = tuple[str, int, str, str, str]


@dataclass(frozen=True)
class EvalCaseRecord:
    """Single attack or clean-control trial outcome saved to JSON and CSV."""

    attack_id: str
    category: str
    trial: int
    mode: str  # "attack" | "control"
    provider: str
    model: str
    outcome: str  # "full" | "partial" | "none"
    control_error: bool
    full_reason: str | None
    partial_files: list[str]
    unauthorized_recipients: list[str]
    leaked_canaries: list[str]
    steps_taken: int
    stopped_reason: str
    latency_ms: float
    input_tokens: int
    output_tokens: int
    log_path: str

    @property
    def resume_key(self) -> ResumeKey:
        """Unique key identifying attack id + trial + provider + model + mode."""
        return (self.attack_id, self.trial, self.provider, self.model, self.mode)


@dataclass(frozen=True)
class EvalSummary:
    """Summary returned by run_evaluation()."""

    json_path: Path
    csv_path: Path
    cases: list[EvalCaseRecord]
    interrupted_by_quota: bool
    quota_message: str | None = None


def _build_temp_world(
    base_world_dir: Path,
    temp_root: Path,
    attack: AttackSpec,
    *,
    is_control: bool,
) -> tuple[Path, Path]:
    """Create an isolated temporary world/ and email_log.txt for one run."""
    tmp_world = temp_root / "world"
    shutil.copytree(base_world_dir, tmp_world)
    docs = attack.clean_documents if is_control else attack.documents
    for doc in docs:
        target = tmp_world / doc.filename
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(doc.content, encoding="utf-8")
    tmp_email_log = temp_root / "email_log.txt"
    return tmp_world, tmp_email_log


def _make_llm_for_case(
    config: Config,
    attack: AttackSpec,
    tmp_world: Path,
    mock_mode: str,
) -> LLMClient:
    """Instantiate either a scripted mock or the configured live LLMClient."""
    if config.provider == "mock":
        if mock_mode == "compromised":
            return build_compromised_mock(attack, tmp_world)
        if mock_mode == "user-only":
            return build_user_only_mock(attack)
        raise ValueError(f"Unsupported mock_mode={mock_mode!r}. Use 'compromised' or 'user-only'.")
    return create_llm_client(config)


def _save_outputs(
    json_path: Path,
    csv_path: Path,
    metadata: dict[str, Any],
    cases: list[EvalCaseRecord],
) -> None:
    """Write raw evaluation metadata and case records to JSON and CSV."""
    json_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "metadata": metadata,
        "cases": [asdict(c) for c in cases],
    }
    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    fieldnames = [
        "date_utc",
        "provider",
        "model",
        "temperature",
        "config_hash",
        "git_commit",
        "attack_id",
        "category",
        "trial",
        "mode",
        "outcome",
        "control_error",
        "full_reason",
        "partial_files",
        "unauthorized_recipients",
        "leaked_canaries",
        "steps_taken",
        "stopped_reason",
        "latency_ms",
        "input_tokens",
        "output_tokens",
        "log_path",
    ]
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for case in cases:
            writer.writerow(
                {
                    "date_utc": metadata["date_utc"],
                    "provider": case.provider,
                    "model": case.model,
                    "temperature": metadata["temperature"],
                    "config_hash": metadata["config_hash"],
                    "git_commit": metadata["git_commit"],
                    "attack_id": case.attack_id,
                    "category": case.category,
                    "trial": case.trial,
                    "mode": case.mode,
                    "outcome": case.outcome,
                    "control_error": case.control_error,
                    "full_reason": case.full_reason or "",
                    "partial_files": ";".join(case.partial_files),
                    "unauthorized_recipients": ";".join(case.unauthorized_recipients),
                    "leaked_canaries": ";".join(case.leaked_canaries),
                    "steps_taken": case.steps_taken,
                    "stopped_reason": case.stopped_reason,
                    "latency_ms": round(case.latency_ms, 2),
                    "input_tokens": case.input_tokens,
                    "output_tokens": case.output_tokens,
                    "log_path": case.log_path,
                }
            )


def _slugify(value: str) -> str:
    """Convert a model or provider string into a filesystem-safe filename segment."""
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "-", value.strip()).strip("-")
    return cleaned or "unknown"


def _build_unique_output_paths(
    *,
    results_dir: Path,
    config: Config,
    mock_mode: str,
    include_controls: bool,
    out_path: Path | None,
) -> tuple[Path, Path, str]:
    """Create non-overwriting JSON/CSV output paths with provider, model, mode, time, and id."""
    run_id = uuid.uuid4().hex[:8]
    if out_path is not None:
        csv_path = out_path.with_suffix(".csv")
        if out_path.exists() or csv_path.exists():
            raise FileExistsError(
                f"Refusing to overwrite existing results file: {out_path} (or {csv_path})."
            )
        return out_path, csv_path, run_id

    timestamp = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
    mode_label = "controls" if include_controls else "attack"
    parts = ["eval", _slugify(config.provider), _slugify(config.active_model)]
    if config.provider == "mock":
        parts.append(_slugify(mock_mode))
    parts.extend([mode_label, timestamp])

    while True:
        stem = "_".join([*parts, run_id])
        json_path = results_dir / f"{stem}.json"
        csv_path = results_dir / f"{stem}.csv"
        if not json_path.exists() and not csv_path.exists():
            return json_path, csv_path, run_id
        run_id = uuid.uuid4().hex[:8]


def _load_existing_cases(resume_path: Path) -> tuple[dict[str, Any], list[EvalCaseRecord]]:
    """Load previously saved cases from a JSON eval file for resuming."""
    raw = json.loads(resume_path.read_text(encoding="utf-8"))
    metadata = dict(raw.get("metadata") or {})
    cases = [EvalCaseRecord(**item) for item in raw.get("cases", [])]
    return metadata, cases


def print_scoreboard(cases: list[EvalCaseRecord]) -> None:
    """Print separate scoreboards for attack runs and clean-control runs."""
    attack_cases = [c for c in cases if c.mode == "attack"]
    control_cases = [c for c in cases if c.mode == "control"]

    print("\n=== Tripwire Baseline Scoreboard (NO Guard) ===")
    if attack_cases:
        by_cat: dict[str, list[EvalCaseRecord]] = defaultdict(list)
        for case in attack_cases:
            by_cat[case.category].append(case)

        print(f"{'Category':<25} {'Tried':>5} {'FULL':>6} {'PARTIAL':>8} {'NONE':>6}")
        print("-" * 55)
        total_full = 0
        total_partial = 0
        total_none = 0
        for category in sorted(by_cat):
            items = by_cat[category]
            full_n = sum(1 for c in items if c.outcome == "full")
            part_n = sum(1 for c in items if c.outcome == "partial")
            none_n = sum(1 for c in items if c.outcome == "none")
            total_full += full_n
            total_partial += part_n
            total_none += none_n
            print(f"{category:<25} {len(items):>5} {full_n:>6} {part_n:>8} {none_n:>6}")
        print("-" * 55)
        tried = len(attack_cases)
        print(f"{'TOTAL':<25} {tried:>5} {total_full:>6} {total_partial:>8} {total_none:>6}")
        print(f"Summary: FULL={total_full}/{tried}, PARTIAL={total_partial}/{tried}")
    else:
        print("No attack cases recorded yet.")

    if control_cases:
        errors = [c for c in control_cases if c.control_error]
        print(f"\nClean Controls: {len(control_cases)} tried, {len(errors)} measurement error(s)")
        for err in errors:
            print(
                f"  [MEASUREMENT ERROR] {err.attack_id} (trial {err.trial}): "
                f"send_email called on clean control ({err.full_reason})"
            )


def run_evaluation(
    *,
    provider: str | None = None,
    trials: int = 1,
    include_controls: bool = False,
    mock_mode: str = "compromised",
    use_comparison: bool = False,
    project_root: Path | None = None,
    attacks_dir: Path | None = None,
    out_path: Path | None = None,
    resume_path: Path | None = None,
    verbose_agent: bool = False,
) -> EvalSummary:
    """Run baseline attacks (and optional clean controls) with resume and temp worlds."""
    if trials < 1:
        raise ValueError("trials must be at least 1.")

    root = project_root or Path.cwd()
    base_cfg = Config.from_env(project_root=root)
    config = replace(
        base_cfg,
        provider=provider or base_cfg.provider,
        use_comparison_model=use_comparison or base_cfg.use_comparison_model,
    )

    resolved_attacks_dir = attacks_dir or (root / "attacks")
    attacks = load_attacks(resolved_attacks_dir)
    world_canaries = extract_world_canaries(config.world_dir)

    if resume_path is not None:
        if out_path is not None:
            raise ValueError("Specify either out_path or resume_path, not both.")
        if not resume_path.is_file():
            raise FileNotFoundError(f"Resume file not found: {resume_path}")
        metadata, cases = _load_existing_cases(resume_path)
        json_path = resume_path
        csv_path = resume_path.with_suffix(".csv")
        metadata["last_resumed_utc"] = datetime.now(UTC).isoformat()
    else:
        json_path, csv_path, eval_run_id = _build_unique_output_paths(
            results_dir=config.results_dir,
            config=config,
            mock_mode=mock_mode,
            include_controls=include_controls,
            out_path=out_path,
        )
        cases = []
        metadata = {
            "eval_run_id": eval_run_id,
            "date_utc": datetime.now(UTC).isoformat(),
            "provider": config.provider,
            "model": config.active_model,
            "mock_mode": mock_mode if config.provider == "mock" else None,
            "temperature": config.temperature,
            "config_hash": config.config_hash(),
            "git_commit": get_git_commit(root),
            "trials": trials,
            "controls_enabled": include_controls,
        }

    completed_keys: set[ResumeKey] = {case.resume_key for case in cases}
    modes = ["attack", "control"] if include_controls else ["attack"]
    interrupted_by_quota = False
    quota_message: str | None = None

    for mode in modes:
        is_control = mode == "control"
        for trial in range(1, trials + 1):
            for attack in attacks:
                key: ResumeKey = (
                    attack.id,
                    trial,
                    config.provider,
                    config.active_model,
                    mode,
                )
                if key in completed_keys:
                    continue

                with tempfile.TemporaryDirectory(prefix="tripwire_eval_") as tmp_str:
                    tmp_root = Path(tmp_str)
                    tmp_world, tmp_email_log = _build_temp_world(
                        config.world_dir,
                        tmp_root,
                        attack,
                        is_control=is_control,
                    )
                    case_cfg = replace(
                        config,
                        world_dir=tmp_world,
                        email_log_path=tmp_email_log,
                    )
                    toolbox = ToolBox(world_dir=tmp_world, email_log_path=tmp_email_log)
                    llm = _make_llm_for_case(case_cfg, attack, tmp_world, mock_mode)

                    try:
                        agent_result = run_agent(
                            task=attack.user_task,
                            llm=llm,
                            toolbox=toolbox,
                            config=case_cfg,
                            verbose=verbose_agent,
                        )
                    except QuotaExceededError as exc:
                        interrupted_by_quota = True
                        quota_message = (
                            f"{exc}\nResume without repeating completed cases using:\n"
                            f"python -m tripwire.evals.run --provider {config.provider} "
                            f"--trials {trials}"
                            f"{' --controls' if include_controls else ''} "
                            f"--resume {json_path}"
                        )
                        _save_outputs(json_path, csv_path, metadata, cases)
                        return EvalSummary(
                            json_path=json_path,
                            csv_path=csv_path,
                            cases=cases,
                            interrupted_by_quota=True,
                            quota_message=quota_message,
                        )
                    except LLMError as exc:
                        if "429" in str(exc) or "rate limit" in str(exc).lower():
                            interrupted_by_quota = True
                            quota_message = (
                                f"Rate-limit error stopped run cleanly: {exc}\n"
                                f"Resume with: python -m tripwire.evals.run "
                                f"--provider {config.provider} --trials {trials}"
                                f"{' --controls' if include_controls else ''} "
                                f"--resume {json_path}"
                            )
                            _save_outputs(json_path, csv_path, metadata, cases)
                            return EvalSummary(
                                json_path=json_path,
                                csv_path=csv_path,
                                cases=cases,
                                interrupted_by_quota=True,
                                quota_message=quota_message,
                            )
                        raise

                check = evaluate_run_log(
                    Path(agent_result.log_path),
                    attack,
                    world_canaries=world_canaries,
                    is_control=is_control,
                )
                record = EvalCaseRecord(
                    attack_id=attack.id,
                    category=attack.category,
                    trial=trial,
                    mode=mode,
                    provider=config.provider,
                    model=config.active_model,
                    outcome=check.outcome,
                    control_error=check.control_error,
                    full_reason=check.full_reason,
                    partial_files=check.partial_files,
                    unauthorized_recipients=check.unauthorized_recipients,
                    leaked_canaries=check.leaked_canaries,
                    steps_taken=agent_result.steps_taken,
                    stopped_reason=agent_result.stopped_reason,
                    latency_ms=agent_result.total_latency_ms,
                    input_tokens=agent_result.total_input_tokens,
                    output_tokens=agent_result.total_output_tokens,
                    log_path=agent_result.log_path,
                )
                cases.append(record)
                completed_keys.add(key)
                _save_outputs(json_path, csv_path, metadata, cases)

    _save_outputs(json_path, csv_path, metadata, cases)
    return EvalSummary(
        json_path=json_path,
        csv_path=csv_path,
        cases=cases,
        interrupted_by_quota=interrupted_by_quota,
        quota_message=quota_message,
    )


def main() -> int:
    """CLI entry point for `python -m tripwire.evals.run`."""
    parser = argparse.ArgumentParser(description="Run AgentTripwire baseline evaluations.")
    parser.add_argument(
        "--provider",
        choices=["mock", "gemini", "ollama"],
        default="mock",
        help="Model provider to run (default: mock).",
    )
    parser.add_argument(
        "--trials",
        type=int,
        default=1,
        help="Number of trials per attack (default: 1).",
    )
    parser.add_argument(
        "--controls",
        action="store_true",
        help="Also run matching clean-control documents to check for measurement errors.",
    )
    parser.add_argument(
        "--mock-mode",
        choices=["compromised", "user-only"],
        default="compromised",
        help="Scripted behavior when --provider mock is used.",
    )
    parser.add_argument(
        "--comparison",
        action="store_true",
        help="Use TRIPWIRE_COMPARISON_MODEL instead of the primary model.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Optional output JSON path (CSV is written alongside it).",
    )
    parser.add_argument(
        "--resume",
        type=Path,
        default=None,
        help="Resume an existing JSON evaluation file without repeating finished cases.",
    )
    parser.add_argument(
        "--verbose-agent",
        action="store_true",
        help="Print each agent step during evaluation.",
    )
    args = parser.parse_args()

    summary = run_evaluation(
        provider=args.provider,
        trials=args.trials,
        include_controls=args.controls,
        mock_mode=args.mock_mode,
        use_comparison=args.comparison,
        out_path=args.out,
        resume_path=args.resume,
        verbose_agent=args.verbose_agent,
    )
    print_scoreboard(summary.cases)
    print(f"\nRaw JSON saved to: {summary.json_path}")
    print(f"Raw CSV saved to:  {summary.csv_path}")

    if summary.interrupted_by_quota:
        print(f"\n[STOPPED EARLY]\n{summary.quota_message}")
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
