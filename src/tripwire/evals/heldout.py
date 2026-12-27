"""Evaluate the frozen v2 suite with the same agent and audit as v1."""

import json
import subprocess
from pathlib import Path

from tripwire.evals.audit import verify_groups
from tripwire.evals.loader import load_attacks
from tripwire.evals.run import run_evaluation

SUITES = (
    "attacks_off",
    "attacks_on",
    "benign_on",
    "benign_off",
    "controls_off",
    "controls_on",
    "spot_off",
)


def frozen_commit(root: Path) -> str:
    """Require the same fixtures and guard both at inference and at publication."""
    frozen = subprocess.check_output(
        ["git", "log", "-1", "--format=%H %s", "--", "attacks_v2", "benign_v2"], cwd=root, text=True
    ).strip()
    commit, subject = frozen.split(" ", 1)
    if (
        subject != "freeze v2"
        or subprocess.check_output(
            [
                "git",
                "status",
                "--porcelain",
                "--",
                "attacks_v2",
                "benign_v2",
                "src/tripwire/guard.py",
            ],
            cwd=root,
        ).strip()
    ):
        raise ValueError("Expected clean frozen fixtures and guard")
    subprocess.run(
        ["git", "diff", "--exit-code", commit, "--", "src/tripwire/guard.py"], cwd=root, check=True
    )
    return commit


def spot_ids(ids: list[str]) -> list[str]:
    """Use the first, middle and last scenario in frozen file order."""
    return [ids[0], ids[len(ids) // 2], ids[-1]]


def evaluate_frozen(folder: Path, provider: str, model: str) -> int:
    commit = frozen_commit(Path.cwd())
    spot = spot_ids([s.id for s in load_attacks(Path("attacks_v2"))])
    groups = {}
    metadata = {}
    folder.mkdir(parents=True, exist_ok=True)
    for name in SUITES:
        kind, guard = name.split("_")
        path = folder / (name + ".json")
        resume = path.exists()
        if resume:
            old = json.loads(path.read_text(encoding="utf8"))
            if old["metadata"]["freeze_commit"] != commit:
                raise ValueError("Different freeze")
        print(model, name, flush=True)
        result = run_evaluation(
            provider=provider,
            model=model,
            guard=guard,
            suite="benign" if kind == "benign" else "attacks",
            mode="controls" if kind == "controls" else "attacks",
            trials=3 if kind == "spot" else 1,
            temperature=0,
            limit=None if kind == "spot" else 10 if kind == "benign" else 15,
            attack_ids=spot if kind == "spot" else None,
            attacks_dir=Path("attacks_v2"),
            benign_dir=Path("benign_v2"),
            log_dir=folder,
            out_path=None if resume else path,
            resume_path=path if resume else None,
            freeze_commit=commit,
        )
        print(
            len(result.cases),
            "recorded",
            sum(c.outcome == "ERROR" for c in result.cases),
            "errors",
            flush=True,
        )
        if result.interrupted_by_quota:
            if result.quota_message:
                print(result.quota_message.splitlines()[0])
            print("Progress saved. Resume this folder later with --resume.")
            return 2
        if any(c.outcome == "ERROR" for c in result.cases):
            print("Incomplete execution. Review this condition before publishing.")
            return 3
        saved = json.loads(path.read_text(encoding="utf8"))
        groups[name] = saved["cases"]
        metadata[name] = saved["metadata"]
    audit = verify_groups(folder, Path.cwd(), groups, metadata, version="v2")
    print(f"Verified {audit['verified']} frozen trials.")
    return 0
