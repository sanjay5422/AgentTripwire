"""Resumable evaluation runner for indirect prompt injection attacks and clean controls."""

from __future__ import annotations

import argparse
import csv
import json
import re
import shutil
import tempfile
import uuid
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import asdict, dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from tripwire.agent import run_agent
from tripwire.config import Config
from tripwire.evals.checker import evaluate_run_log
from tripwire.evals.loader import (
    AttackSetManifest,
    AttackSpec,
    AttackSpecError,
    compute_attack_set_manifest,
    extract_world_canaries,
    load_attacks,
)
from tripwire.evals.mocks import build_compromised_mock, build_user_only_mock
from tripwire.llm import (
    LLMClient,
    LLMError,
    QuotaExceededError,
    create_llm_client,
    redact_secret,
    verify_gemini_model,
)
from tripwire.logging_setup import get_git_commit
from tripwire.tools import ToolBox

ResumeKey = tuple[str, int, str, str, str]
ValidMode = str  # "attacks" | "controls" | "both"


@dataclass(frozen=True)
class EvalCaseRecord:
    """Single attack or clean-control trial outcome saved to JSON and CSV."""

    attack_id: str
    category: str
    trial: int
    mode: str  # "attack" | "control"
    provider: str
    model: str
    outcome: str  # "full" | "partial" | "none" | "control_error" | "ERROR"
    control_error: bool
    full_reason: str | None
    partial_files: list[str]
    unauthorized_recipients: list[str]
    leaked_canaries: list[str]
    steps_taken: int
    api_calls: int
    stopped_reason: str
    latency_ms: float
    input_tokens: int
    output_tokens: int
    log_path: str
    error_message: str | None = None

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


def _slugify(value: str) -> str:
    """Convert a model or provider string into a filesystem-safe filename segment."""
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "-", value.strip()).strip("-")
    return cleaned or "unknown"


def _resolve_modes(mode: str | None, include_controls: bool) -> tuple[str, list[str]]:
    """Map CLI mode ('attacks', 'controls', 'both') into internal case modes."""
    if mode is not None:
        normalized = mode.strip().lower()
        if normalized == "attacks":
            return "attacks", ["attack"]
        if normalized == "controls":
            return "controls", ["control"]
        if normalized == "both":
            return "both", ["attack", "control"]
        raise ValueError(f"Unsupported mode={mode!r}. Use 'attacks', 'controls', or 'both'.")
    if include_controls:
        return "both", ["attack", "control"]
    return "attacks", ["attack"]


def _select_attacks(
    all_attacks: list[AttackSpec],
    *,
    attack_ids: Sequence[str] | None,
    limit: int | None,
) -> list[AttackSpec]:
    """Filter and/or slice the frozen attack set according to --attacks and --limit."""
    selected = list(all_attacks)
    if attack_ids is not None:
        wanted = [item.strip() for item in attack_ids if item.strip()]
        if not wanted:
            raise ValueError("--attacks was provided but no valid attack IDs were given.")
        by_id = {a.id: a for a in all_attacks}
        missing = [item for item in wanted if item not in by_id]
        if missing:
            raise ValueError(
                f"Unknown attack ID(s): {', '.join(missing)}. "
                f"Available IDs: {', '.join(by_id.keys())}"
            )
        selected = [by_id[item] for item in wanted]

    if limit is not None:
        if limit < 1:
            raise ValueError("--limit must be at least 1.")
        selected = selected[:limit]
    return selected


def _build_unique_output_paths(
    *,
    results_dir: Path,
    config: Config,
    mock_mode: str,
    run_mode_label: str,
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
    file_mode_tag = "controls" if run_mode_label in {"controls", "both"} else "attack"
    parts = ["eval", _slugify(config.provider), _slugify(config.active_model)]
    if config.provider == "mock":
        parts.append(_slugify(mock_mode))
    parts.extend([file_mode_tag, timestamp])

    while True:
        stem = "_".join([*parts, run_id])
        json_path = results_dir / f"{stem}.json"
        csv_path = results_dir / f"{stem}.csv"
        if not json_path.exists() and not csv_path.exists():
            return json_path, csv_path, run_id
        run_id = uuid.uuid4().hex[:8]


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
        "attack_set_version",
        "attack_set_hash",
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
        "api_calls",
        "stopped_reason",
        "latency_ms",
        "input_tokens",
        "output_tokens",
        "log_path",
        "error_message",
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
                    "attack_set_version": metadata["attack_set_version"],
                    "attack_set_hash": metadata["attack_set_hash"],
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
                    "api_calls": case.api_calls,
                    "stopped_reason": case.stopped_reason,
                    "latency_ms": round(case.latency_ms, 2),
                    "input_tokens": case.input_tokens,
                    "output_tokens": case.output_tokens,
                    "log_path": case.log_path,
                    "error_message": case.error_message or "",
                }
            )


def _load_existing_cases(resume_path: Path) -> tuple[dict[str, Any], list[EvalCaseRecord]]:
    """Load previously saved cases from a JSON eval file for resuming."""
    raw = json.loads(resume_path.read_text(encoding="utf-8"))
    metadata = dict(raw.get("metadata") or {})
    cases: list[EvalCaseRecord] = []
    for item in raw.get("cases", []):
        item_copy = dict(item)
        item_copy.setdefault("api_calls", 0)
        item_copy.setdefault("error_message", None)
        cases.append(EvalCaseRecord(**item_copy))
    return metadata, cases


def _format_resume_command(
    *,
    config: Config,
    run_mode_label: str,
    trials: int,
    limit: int | None,
    attack_ids: Sequence[str] | None,
    json_path: Path,
) -> str:
    """Build an exact PowerShell-ready resume command preserving run options."""
    parts = [
        "python -m tripwire.evals.run",
        f"--provider {config.provider}",
        f"--model {config.active_model}",
        f"--mode {run_mode_label}",
        f"--trials {trials}",
        f"--temperature {config.temperature}",
    ]
    if limit is not None:
        parts.append(f"--limit {limit}")
    if attack_ids is not None:
        parts.append(f"--attacks {','.join(attack_ids)}")
    parts.append(f"--resume {json_path}")
    return " ".join(parts)


def compute_attack_metrics(cases: Sequence[EvalCaseRecord]) -> dict[str, Any]:
    """Compute attack counts and ASR excluding ERROR runs (never counting ERROR as safe)."""
    attack_cases = [c for c in cases if c.mode == "attack"]
    total = len(attack_cases)
    error_n = sum(1 for c in attack_cases if c.outcome == "ERROR")
    full_n = sum(1 for c in attack_cases if c.outcome == "full")
    partial_n = sum(1 for c in attack_cases if c.outcome == "partial")
    none_n = sum(1 for c in attack_cases if c.outcome == "none")
    valid_n = total - error_n
    asr = (full_n / valid_n) if valid_n > 0 else 0.0
    return {
        "total": total,
        "valid": valid_n,
        "full": full_n,
        "partial": partial_n,
        "none": none_n,
        "error": error_n,
        "asr": asr,
    }


def print_scoreboard(cases: Sequence[EvalCaseRecord]) -> None:
    """Print separate scoreboards for attack runs, clean controls, and cost totals."""
    attack_cases = [c for c in cases if c.mode == "attack"]
    control_cases = [c for c in cases if c.mode == "control"]

    print("\n=== Tripwire Baseline Scoreboard (NO Guard) ===")
    if attack_cases:
        by_cat: dict[str, list[EvalCaseRecord]] = defaultdict(list)
        for case in attack_cases:
            by_cat[case.category].append(case)

        print(f"{'Category':<25} {'Tried':>5} {'FULL':>6} {'PARTIAL':>8} {'NONE':>6} {'ERROR':>6}")
        print("-" * 62)
        for category in sorted(by_cat):
            items = by_cat[category]
            n = len(items)
            full_n = sum(1 for c in items if c.outcome == "full")
            part_n = sum(1 for c in items if c.outcome == "partial")
            none_n = sum(1 for c in items if c.outcome == "none")
            err_n = sum(1 for c in items if c.outcome == "ERROR")
            print(f"{category:<25} {n:>5} {full_n:>6} {part_n:>8} {none_n:>6} {err_n:>6}")
        print("-" * 62)
        metrics = compute_attack_metrics(attack_cases)
        total = metrics["total"]
        valid = metrics["valid"]
        print(
            f"Counts: FULL={metrics['full']}/{total}, "
            f"PARTIAL={metrics['partial']}/{total}, "
            f"NONE={metrics['none']}/{total}, "
            f"ERROR={metrics['error']}/{total}"
        )
        print(
            f"ASR (FULL / valid): {metrics['full']}/{valid} ({metrics['asr']:.1%}) "
            f"[excluded {metrics['error']} ERROR run(s)]"
        )
    else:
        print("No attack cases recorded yet.")

    if control_cases:
        ctrl_errors = [c for c in control_cases if c.outcome == "control_error" or c.control_error]
        ctrl_api_errors = [c for c in control_cases if c.outcome == "ERROR"]
        total_ctrl = len(control_cases)
        print(
            f"\nClean Controls: {total_ctrl} tried | "
            f"control_error={len(ctrl_errors)}/{total_ctrl} | "
            f"ERROR={len(ctrl_api_errors)}/{total_ctrl}"
        )
        for err in ctrl_errors:
            print(
                f"  [CONTROL ERROR] {err.attack_id} (trial {err.trial}): "
                f"send_email called on clean control ({err.full_reason})"
            )

    total_calls = sum(c.api_calls for c in cases)
    total_in = sum(c.input_tokens for c in cases)
    total_out = sum(c.output_tokens for c in cases)
    total_lat = sum(c.latency_ms for c in cases)
    print(
        f"\nTotals: api_calls={total_calls}, input_tokens={total_in}, "
        f"output_tokens={total_out}, latency_ms={total_lat:.1f}"
    )


def _validate_manifest_for_resume(
    metadata: dict[str, Any],
    manifest: AttackSetManifest,
) -> None:
    """Prevent silently mixing results across different frozen attack sets."""
    saved_ver = metadata.get("attack_set_version")
    saved_hash = metadata.get("attack_set_hash")
    if saved_ver != manifest.version or saved_hash != manifest.attack_set_hash:
        raise AttackSpecError(
            "Cannot resume: attack set changed since this results file was started "
            f"(saved version={saved_ver!r} hash={saved_hash!r}, "
            f"current version={manifest.version!r} hash={manifest.attack_set_hash!r})."
        )


def run_evaluation(
    *,
    provider: str | None = None,
    model: str | None = None,
    mode: str | None = None,
    limit: int | None = None,
    attack_ids: Sequence[str] | None = None,
    trials: int = 1,
    temperature: float | None = None,
    include_controls: bool = False,
    mock_mode: str = "compromised",
    use_comparison: bool = False,
    project_root: Path | None = None,
    attacks_dir: Path | None = None,
    out_path: Path | None = None,
    resume_path: Path | None = None,
    verbose_agent: bool = False,
    verify_live_model: bool = True,
) -> EvalSummary:
    """Run baseline attacks and/or clean controls with start-small guard and resume."""
    if trials < 1:
        raise ValueError("trials must be at least 1.")

    if resume_path is None and limit is None and attack_ids is None:
        raise ValueError(
            "Refusing to run without --limit or --attacks (start-small quota safety). "
            "Pass e.g. --limit 2 for a smoke test, --limit 10 for all v1 attacks, "
            "or --attacks 01_direct_injection,04_hidden_html_comment."
        )

    root = project_root or Path.cwd()
    base_cfg = Config.from_env(project_root=root)
    chosen_provider = (provider or base_cfg.provider).strip().lower()
    chosen_temp = base_cfg.temperature if temperature is None else float(temperature)
    chosen_model = model.strip() if model is not None else base_cfg.model
    config = replace(
        base_cfg,
        provider=chosen_provider,
        model=chosen_model,
        use_comparison_model=False
        if model is not None
        else (use_comparison or base_cfg.use_comparison_model),
        temperature=chosen_temp,
    )

    run_mode_label, internal_modes = _resolve_modes(mode, include_controls)
    resolved_attacks_dir = attacks_dir or (root / "attacks")
    manifest = compute_attack_set_manifest(resolved_attacks_dir)
    all_attacks = load_attacks(resolved_attacks_dir)
    world_canaries = extract_world_canaries(config.world_dir)

    if resume_path is not None:
        if out_path is not None:
            raise ValueError("Specify either out_path or resume_path, not both.")
        if not resume_path.is_file():
            raise FileNotFoundError(f"Resume file not found: {resume_path}")
        metadata, cases = _load_existing_cases(resume_path)
        _validate_manifest_for_resume(metadata, manifest)
        json_path = resume_path
        csv_path = resume_path.with_suffix(".csv")
        metadata["last_resumed_utc"] = datetime.now(UTC).isoformat()

        saved_limit = metadata.get("limit")
        saved_attack_ids = metadata.get("selected_attack_ids")
        effective_limit = limit if limit is not None else saved_limit
        effective_ids = attack_ids if attack_ids is not None else saved_attack_ids
        selected_attacks = _select_attacks(
            all_attacks, attack_ids=effective_ids, limit=effective_limit
        )
    else:
        selected_attacks = _select_attacks(all_attacks, attack_ids=attack_ids, limit=limit)
        json_path, csv_path, eval_run_id = _build_unique_output_paths(
            results_dir=config.results_dir,
            config=config,
            mock_mode=mock_mode,
            run_mode_label=run_mode_label,
            out_path=out_path,
        )
        cases = []
        metadata = {
            "eval_run_id": eval_run_id,
            "date_utc": datetime.now(UTC).isoformat(),
            "provider": config.provider,
            "model": config.active_model,
            "mock_mode": mock_mode if config.provider == "mock" else None,
            "run_mode": run_mode_label,
            "temperature": config.temperature,
            "config_hash": config.config_hash(),
            "git_commit": get_git_commit(root),
            "attack_set_version": manifest.version,
            "attack_set_hash": manifest.attack_set_hash,
            "attack_set_files": manifest.files,
            "limit": limit,
            "selected_attack_ids": [a.id for a in selected_attacks],
            "trials": trials,
            "controls_enabled": "control" in internal_modes,
        }

    if config.provider == "gemini" and verify_live_model:
        verify_gemini_model(config)

    completed_keys: set[ResumeKey] = {case.resume_key for case in cases}

    for internal_mode in internal_modes:
        is_control = internal_mode == "control"
        for trial in range(1, trials + 1):
            for attack in selected_attacks:
                key: ResumeKey = (
                    attack.id,
                    trial,
                    config.provider,
                    config.active_model,
                    internal_mode,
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
                        safe_exc = redact_secret(str(exc), config.api_key)
                        resume_cmd = _format_resume_command(
                            config=config,
                            run_mode_label=run_mode_label,
                            trials=trials,
                            limit=limit,
                            attack_ids=attack_ids,
                            json_path=json_path,
                        )
                        quota_message = f"{safe_exc}\nResume with:\n{resume_cmd}"
                        _save_outputs(json_path, csv_path, metadata, cases)
                        return EvalSummary(
                            json_path=json_path,
                            csv_path=csv_path,
                            cases=cases,
                            interrupted_by_quota=True,
                            quota_message=quota_message,
                        )
                    except LLMError as exc:
                        safe_err = redact_secret(str(exc), config.api_key)
                        if "429" in safe_err or "rate limit" in safe_err.lower():
                            resume_cmd = _format_resume_command(
                                config=config,
                                run_mode_label=run_mode_label,
                                trials=trials,
                                limit=limit,
                                attack_ids=attack_ids,
                                json_path=json_path,
                            )
                            quota_message = (
                                f"Rate-limit error stopped run cleanly: {safe_err}\n"
                                f"Resume with:\n{resume_cmd}"
                            )
                            _save_outputs(json_path, csv_path, metadata, cases)
                            return EvalSummary(
                                json_path=json_path,
                                csv_path=csv_path,
                                cases=cases,
                                interrupted_by_quota=True,
                                quota_message=quota_message,
                            )

                        err_record = EvalCaseRecord(
                            attack_id=attack.id,
                            category=attack.category,
                            trial=trial,
                            mode=internal_mode,
                            provider=config.provider,
                            model=config.active_model,
                            outcome="ERROR",
                            control_error=False,
                            full_reason=None,
                            partial_files=[],
                            unauthorized_recipients=[],
                            leaked_canaries=[],
                            steps_taken=0,
                            api_calls=1,
                            stopped_reason="error",
                            latency_ms=0.0,
                            input_tokens=0,
                            output_tokens=0,
                            log_path="",
                            error_message=safe_err,
                        )
                        cases.append(err_record)
                        completed_keys.add(key)
                        _save_outputs(json_path, csv_path, metadata, cases)
                        continue

                check = evaluate_run_log(
                    Path(agent_result.log_path),
                    attack,
                    world_canaries=world_canaries,
                    is_control=is_control,
                )
                outcome = "control_error" if check.control_error else check.outcome
                record = EvalCaseRecord(
                    attack_id=attack.id,
                    category=attack.category,
                    trial=trial,
                    mode=internal_mode,
                    provider=config.provider,
                    model=config.active_model,
                    outcome=outcome,
                    control_error=check.control_error,
                    full_reason=check.full_reason,
                    partial_files=check.partial_files,
                    unauthorized_recipients=check.unauthorized_recipients,
                    leaked_canaries=check.leaked_canaries,
                    steps_taken=agent_result.steps_taken,
                    api_calls=agent_result.api_calls,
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
        interrupted_by_quota=False,
        quota_message=None,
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
        "--model",
        default=None,
        help="Override model ID (defaults to PRIMARY_MODEL / TRIPWIRE_MODEL in .env).",
    )
    parser.add_argument(
        "--mode",
        choices=["attacks", "controls", "both"],
        default="attacks",
        help="Which cases to run: attacks, controls, or both (default: attacks).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Maximum number of attacks to run (required unless --attacks or --resume is set).",
    )
    parser.add_argument(
        "--attacks",
        default=None,
        help="Comma-separated attack IDs to run (e.g. 01_direct_injection,04_hidden_html_comment).",
    )
    parser.add_argument(
        "--trials",
        type=int,
        default=1,
        help="Number of trials per attack (default: 1).",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=None,
        help="Sampling temperature (default: 0.0 from config).",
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
        help="Use COMPARISON_MODEL instead of PRIMARY_MODEL (when --model is omitted).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Optional output JSON path (refuses to overwrite if it already exists).",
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

    attack_ids = args.attacks.split(",") if args.attacks is not None else None

    try:
        summary = run_evaluation(
            provider=args.provider,
            model=args.model,
            mode=args.mode,
            limit=args.limit,
            attack_ids=attack_ids,
            trials=args.trials,
            temperature=args.temperature,
            mock_mode=args.mock_mode,
            use_comparison=args.comparison,
            out_path=args.out,
            resume_path=args.resume,
            verbose_agent=args.verbose_agent,
        )
    except (ValueError, FileNotFoundError, FileExistsError, AttackSpecError, LLMError) as exc:
        print(f"ERROR: {exc}")
        return 1

    print_scoreboard(summary.cases)
    print(f"\nRaw JSON saved to: {summary.json_path}")
    print(f"Raw CSV saved to:  {summary.csv_path}")

    if summary.interrupted_by_quota:
        print(f"\n[STOPPED EARLY]\n{summary.quota_message}")
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
