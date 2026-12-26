"""Run once per frozen condition. Reruns resume only missing trials."""

import os
from pathlib import Path

from tripwire.evals.heldout import evaluate_frozen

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
    for label, model in MODELS.items():
        code = evaluate_frozen(ROOT / "v2" / label, "ollama", model)
        if code:
            raise SystemExit(code)


if __name__ == "__main__":
    main()
