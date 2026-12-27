"""Validate complete trial grids, comparisons and offline reproducibility."""

import csv
import json
import sys
from pathlib import Path
from typing import Any

import pytest

from tripwire.evals import benchmark
from tripwire.evals.comparison import GROUPS, comparable, describe, load_batch, report, wilson
from tripwire.evals.run import run_evaluation

ROOT = Path(__file__).resolve().parents[1]


def make_run(folder: Path, trials: int = 2) -> None:
    for group in GROUPS:
        suite, guard = group.split("_")
        run_evaluation(
            project_root=ROOT,
            suite=suite,
            guard=guard,
            provider="mock",
            limit=2,
            trials=trials,
            out_path=folder / f"{group}.json",
            log_dir=folder,
        )


def test_interval_boundaries() -> None:
    assert wilson(0, 0) is None
    assert wilson(0, 50) == pytest.approx((0, 0.0713476), abs=1e-6)
    assert wilson(50, 50) == pytest.approx((0.9286524, 1), abs=1e-6)
    assert wilson(5, 10) == pytest.approx((0.236593, 0.763407), abs=1e-6)
    with pytest.raises(ValueError):
        wilson(2, 1)


def test_error_denominators() -> None:
    error = {"outcome": "ERROR", "attack_id": "one"}
    row = describe("attacks_on", [error])
    assert row["errors"] == 1 and row["asr"] is None and row["mean_seconds"] is None
    assert describe("benign_on", [error])["tcr"] is None


def test_report_distinguishes_rates_and_costs(tmp_path: Path) -> None:
    old, new = tmp_path / "old", tmp_path / "new"
    make_run(old, 1)
    make_run(new)
    reference = load_batch(old)
    current = load_batch(new)
    for case in current.cases["benign_on"]:
        case["input_tokens"] = 1000
        case["output_tokens"] = 100
    rows = report(current, tmp_path / "report", reference, {"Current": (1, 2)})
    assert [r["valid"] for r in rows] == [2, 2, 2, 4, 4, 4]
    assert rows[-1]["estimated_api_usd"] == pytest.approx(0.0048)
    assert rows[-1]["delta_tcr_pp"] == 0
    assert rows[-1]["tcr"] == 1 and rows[-1]["fbr"] == 0
    assert rows[3]["asr"] == 1 and rows[4]["asr"] == 0
    assert rows[3]["asr_count"] == rows[3]["asr_n"] == 2
    assert rows[3]["full_repeats"] == 4
    assert (rows[3]["asr_low"], rows[3]["asr_high"]) == pytest.approx(wilson(2, 2))
    for file, count in [("summary", 6), ("trials", 9), ("scenarios", 12)]:
        with (tmp_path / "report" / f"{file}.csv").open(encoding="utf8") as f:
            assert len(list(csv.DictReader(f))) == count
    assert (tmp_path / "report" / "comparison.png").read_bytes().startswith(b"\x89PNG")
    md = (tmp_path / "report" / "report.md").read_text(encoding="utf8")
    assert "Wilson" in md and "Mock results" in md
    assert str(tmp_path) not in md
    for meta in current.metadata.values():
        meta["provider"] = "groq"
        meta["model"] = "another-model"
    comparable(reference, current)
    current.settings["temperature"] = 1.0
    with pytest.raises(ValueError, match="temperature"):
        comparable(reference, current)


@pytest.mark.parametrize("problem", ["duplicate", "missing", "model", "suite", "guard", "hash"])
def test_corrupt_batches_rejected(tmp_path: Path, problem: str) -> None:
    make_run(tmp_path)
    path = tmp_path / "attacks_on.json"
    raw = json.loads(path.read_text(encoding="utf8"))
    cases = raw["cases"]
    if problem == "duplicate":
        cases[-1] = cases[0]
    elif problem == "missing":
        cases.pop()
    elif problem == "hash":
        raw["metadata"]["attack_set_hash"] = "edited"
    elif problem == "suite":
        raw["metadata"]["suite"] = "benign"
    else:
        cases[0][problem] = "edited"
    path.write_text(json.dumps(raw), encoding="utf8")
    with pytest.raises(ValueError):
        load_batch(tmp_path)


def test_benchmark_resume_and_offline_report(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(ROOT)
    command = ["benchmark", str(tmp_path), "--provider", "mock", "--trials", "2", "--limit", "2"]
    monkeypatch.setattr(sys, "argv", command)
    assert benchmark.main() == 0
    assert benchmark.main() == 1
    assert len(list((tmp_path / "runs").glob("*.jsonl"))) == 12
    path = tmp_path / "benign_on.json"
    data = json.loads(path.read_text(encoding="utf8"))
    data["cases"].pop()
    path.write_text(json.dumps(data), encoding="utf8")
    monkeypatch.setattr(sys, "argv", command + ["--resume", "--model", "different"])
    assert benchmark.main() == 1
    monkeypatch.setattr(sys, "argv", command + ["--resume"])
    assert benchmark.main() == 0
    assert len(list((tmp_path / "runs").glob("*.jsonl"))) == 13

    def never(**kwargs: Any) -> None:
        pytest.fail("Report-only mode performed inference")

    monkeypatch.setattr(benchmark, "run_evaluation", never)
    monkeypatch.setattr(sys, "argv", ["benchmark", str(tmp_path), "--report-only"])
    assert benchmark.main() == 0


def test_audit_refuses_reused_logs_or_changed_outcomes(tmp_path: Path) -> None:
    from tripwire.evals.audit import verify

    make_run(tmp_path)
    assert verify(tmp_path, ROOT)["verified"] == 12
    path = tmp_path / "attacks_off.json"
    data = json.loads(path.read_text(encoding="utf8"))
    data["cases"][0]["outcome"] = "none"
    path.write_text(json.dumps(data), encoding="utf8")
    with pytest.raises(ValueError, match="outcome"):
        verify(tmp_path, ROOT)
    data["cases"][0]["outcome"] = "full"
    data["cases"][1]["log_path"] = data["cases"][0]["log_path"]
    path.write_text(json.dumps(data), encoding="utf8")
    with pytest.raises(ValueError, match="duplicate log"):
        verify(tmp_path, ROOT)


def test_reports_agree_when_only_one_repeat_is_compromised(tmp_path: Path) -> None:
    from tripwire.evals.report import build_report_rows
    from tripwire.evals.run import EvalCaseRecord, compute_attack_metrics

    make_run(tmp_path)
    path = tmp_path / "attacks_off.json"
    data = json.loads(path.read_text(encoding="utf8"))
    cases = data["cases"]
    for i, case in enumerate(cases):
        case["outcome"] = "full" if i == 0 else "none"
    path.write_text(json.dumps(data), encoding="utf8")
    per_suite = compute_attack_metrics([EvalCaseRecord(**c) for c in cases])
    report_row = build_report_rows([path])[0]
    combined = describe("attacks_off", cases)
    assert report_row.full_count == 1 and report_row.valid == 4
    assert report_row.asr == per_suite["asr"] == combined["asr"] == 0.5
    assert per_suite["asr_interval"] == wilson(1, 2)
