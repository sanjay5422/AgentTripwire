"""Check audit boundaries, privacy and standalone packaging for the model comparison."""

import csv
import json
from pathlib import Path

import pytest

from tripwire.evals.comparison import GROUPS
from tripwire.evals.dashboard import build
from tripwire.evals.run import run_evaluation

ROOT = Path(__file__).resolve().parents[1]


def fixture_batch(folder: Path, model: str) -> Path:
    for group in GROUPS:
        suite, guard = group.split("_")
        run_evaluation(
            project_root=ROOT,
            suite=suite,
            guard=guard,
            provider="mock",
            model=model,
            limit=5,
            trials=1,
            out_path=folder / f"{group}.json",
            log_dir=folder,
        )
    return folder


def test_dashboard_is_self_contained_and_minimized(tmp_path: Path) -> None:
    base = fixture_batch(tmp_path / "base", "fixture")
    other = fixture_batch(tmp_path / "other", "other")
    third = fixture_batch(tmp_path / "third", "third")
    out = tmp_path / "web"
    page = build(base, [other, third], out, ROOT)
    html = page.read_text(encoding="utf8")
    for private in [
        str(tmp_path),
        "log_path",
        "raw_content",
        "arguments",
        "@northwind.invalid",
        "@evil.invalid",
        "CANARY-",
        "__DATA__",
        "/*STYLE*/",
        "/*SCRIPT*/",
        "<script src=",
    ]:
        assert private not in html
    payload = json.loads(html.split('id="dataset">', 1)[1].split("</script>")[0])
    assert [r["model"] for r in payload["runs"]] == ["fixture", "other", "third"]
    assert all(r["audit"]["verified"] == 15 for r in payload["runs"])
    with (out / "cross_model.csv").open(encoding="utf8") as f:
        summary = list(csv.DictReader(f))
    assert len(summary) == 9
    assert summary[3]["change_asr_pp"] == "0.0"
    assert summary[5]["change_tcr_pp"] == "0.0"
    assert summary[0]["asr"] == "1.0" and summary[1]["asr"] == "0.0"
    assert summary[2]["email_completed"] == "2" and summary[2]["tcr"] == "1.0"
    with (out / "trial_data.csv").open(encoding="utf8") as f:
        trials = list(csv.DictReader(f))
    assert len(trials) == 45
    assert all(t["required"] == t["reads"] for t in trials)
    with pytest.raises(ValueError, match="Duplicate"):
        build(base, [base], tmp_path / "bad", ROOT)
    with pytest.raises(ValueError, match="distinct"):
        build(base, [other, other], tmp_path / "bad", ROOT)


def test_reject_missing_or_altered_data(tmp_path: Path) -> None:
    base = fixture_batch(tmp_path / "base", "fixture")
    other = fixture_batch(tmp_path / "other", "other")
    path = other / "benign_on.json"
    data = json.loads(path.read_text(encoding="utf8"))
    data["cases"][0]["outcome"] = "incomplete"
    path.write_text(json.dumps(data), encoding="utf8")
    with pytest.raises(ValueError, match="completion mismatch"):
        build(base, [other], tmp_path / "output", ROOT)
    data["cases"].pop()
    path.write_text(json.dumps(data), encoding="utf8")
    with pytest.raises(ValueError, match="Incomplete"):
        build(base, [other], tmp_path / "output", ROOT)
    assert not (tmp_path / "output" / "index.html").exists()


def test_same_model_different_protocols(tmp_path: Path) -> None:
    base = fixture_batch(tmp_path / "base", "fixture")
    first = fixture_batch(tmp_path / "old", "second")
    second = fixture_batch(tmp_path / "new", "second")
    for group in GROUPS:
        path = second / f"{group}.json"
        data = json.loads(path.read_text(encoding="utf8"))
        data["metadata"].update(
            tool_protocol="qwen-json-v1", generation_tokens=768, context_tokens=4096
        )
        path.write_text(json.dumps(data), encoding="utf8")
    out = tmp_path / "dashboard"
    build(base, [first, second], out, ROOT)
    with (out / "cross_model.csv").open(encoding="utf8") as f:
        summary = list(csv.DictReader(f))
    assert summary[3]["protocol"] == "native"
    assert summary[6]["protocol"] == "qwen-json-v1"
    assert summary[6]["budget"] == "768"
    assert summary[6]["at_budget"] == "0"
    data["metadata"]["generation_tokens"] = 512
    path.write_text(json.dumps(data), encoding="utf8")
    with pytest.raises(ValueError, match="Inconsistent generation_tokens"):
        build(base, [first, second], out, ROOT)
