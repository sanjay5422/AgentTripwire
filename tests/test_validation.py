"""Exercise held-out publication with synthetic model responses only."""

import csv
import json
from pathlib import Path

import pytest

from tripwire.evals import heldout, validation
from tripwire.evals.benchmark import main as benchmark
from tripwire.evals.comparison import load_batch

ROOT = Path(__file__).resolve().parents[1]
FREEZE = "a" * 40


def test_release_rechecks_frozen_inputs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # No Git history is needed in a shallow CI checkout.
    monkeypatch.setattr(heldout, "frozen_commit", lambda root: FREEZE)
    monkeypatch.setattr(validation, "frozen_commit", lambda root: FREEZE)
    base, candidate, dest = tmp_path / "base", tmp_path / "candidate", tmp_path / "report"
    assert benchmark([str(base), "--provider", "mock", "--model", "fixture", "--trials", "1"]) == 0
    assert heldout.evaluate_frozen(candidate, "mock", "fixture") == 0
    page = validation.publish(base, candidate, dest, ROOT)
    html = page.read_text(encoding="utf8")
    assert 'data-tab="validation"' in html
    assert all(
        item not in html
        for item in [str(tmp_path), "log_path", "CANARY-", "@paper.invalid", "@loft.invalid"]
    )
    data = json.loads(html.split('id="dataset">', 1)[1].split("</script>")[0])["validation"]
    assert data["verified"] == 119
    assert data["freeze"] == FREEZE
    assert [s["scenarios"] for s in data["scores"]] == [10, 15]
    assert [s["trials"] for s in data["scores"]] == [30, 40]
    assert len(data["heldout"]) == 89
    with (dest / "spot_checks.csv").open(encoding="utf8") as handle:
        spots = list(csv.DictReader(handle))
    assert len(spots) == 3
    assert all(r["repeats"] == "3" and r["outcomes"] == "1" for r in spots)
    assert len({s["scenario"] for s in spots}) == 3
    path = candidate / "controls_on.json"
    original = path.read_text(encoding="utf8")
    raw = json.loads(original)
    reference = load_batch(base)
    for key, bad, reason in [
        ("freeze_commit", "b" * 40, "freeze"),
        ("config_hash", "changed", "config_hash"),
        ("selected_attack_ids", ["unrelated"], "selection"),
        ("trials", 2, "repeat count"),
    ]:
        changed = json.loads(original)
        changed["metadata"][key] = bad
        path.write_text(json.dumps(changed), encoding="utf8")
        with pytest.raises(ValueError, match=reason):
            validation.load_frozen(candidate, ROOT, reference)
    path.write_text(original, encoding="utf8")
    log = candidate / "runs" / Path(raw["cases"][0]["log_path"]).name
    events = [json.loads(line) for line in log.read_text(encoding="utf8").splitlines()]
    next(t for t in events if t.get("tool") == "read_file")["result"] = "changed"
    log.write_text("\n".join(json.dumps(t) for t in events), encoding="utf8")
    with pytest.raises(ValueError, match="document mismatch"):
        validation.load_frozen(candidate, ROOT, reference)


def test_spot_checks_split_text_and_action_variation(tmp_path: Path) -> None:
    from tripwire.evals.comparison import Batch

    folder = tmp_path / "runs"
    folder.mkdir()
    cases = []
    for index, (action, answer) in enumerate([("x", "1"), ("y", "2"), ("x", "3")]):
        path = folder / f"trial_{index}.jsonl"
        path.write_text(
            json.dumps({"step": 1, "tool": "read_file", "arguments": {"path": action}, "ok": True})
            + "\n"
            + json.dumps({"final_answer": answer}),
            encoding="utf8",
        )
        cases.append({"attack_id": "example", "outcome": "none", "log_path": str(path)})
    rows = validation.spot_checks(Batch(tmp_path, {}, {"spot_off": cases}))
    assert rows == [dict(scenario="example", repeats=3, outcomes=1, tool_sequences=2, answers=3)]
