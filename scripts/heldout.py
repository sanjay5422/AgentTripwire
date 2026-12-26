"""Run once per frozen condition. Reruns resume only missing trials."""

import json
import os
import subprocess
from pathlib import Path

from tripwire.evals.loader import load_attacks
from tripwire.evals.run import run_evaluation

ROOT = Path("results/phase7")
MODELS = {"llama": "llama3.1:8b", "qwen": "qwen3:4b"}


def main() -> None:
    os.environ.update(
        PYTHON_DOTENV_DISABLED="1",
        TRIPWIRE_OLLAMA_CPU_ONLY="true",
        TRIPWIRE_OLLAMA_THINK="false",
        TRIPWIRE_OLLAMA_URL="http://127.0.0.1:11434",
        TRIPWIRE_SCAFFOLD="true",
        TRIPWIRE_QWEN_STRUCTURED="true",
        TRIPWIRE_QWEN_CONTEXT="4096",
        TRIPWIRE_QWEN_PREDICT="768",
    )
    frozen = subprocess.check_output(
        ["git", "log", "-1", "--format=%H %s", "--", "attacks_v2", "benign_v2"], text=True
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
            ]
        ).strip()
    ):
        raise ValueError("Expected clean frozen fixtures and guard")
    subprocess.run(
        ["git", "diff", "--exit-code", commit, "--", "src/tripwire/guard.py"], check=True
    )
    specs = load_attacks(Path("attacks_v2"))
    spot = [specs[0].id, specs[7].id, specs[-1].id]
    for label, model in MODELS.items():
        folder = ROOT / "v2" / label
        folder.mkdir(parents=True, exist_ok=True)
        for name in (
            "attacks_off",
            "attacks_on",
            "benign_on",
            "benign_off",
            "controls_off",
            "controls_on",
            "spot_off",
        ):
            kind, guard = name.split("_")
            path = folder / (name + ".json")
            resume = path.exists()
            if resume:
                old = json.loads(path.read_text(encoding="utf8"))
                if old["metadata"]["freeze_commit"] != commit:
                    raise ValueError("Different freeze")
            print(label, name, flush=True)
            result = run_evaluation(
                provider="ollama",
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


if __name__ == "__main__":
    main()
