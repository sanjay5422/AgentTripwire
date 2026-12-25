"""CLI helper for installed local Ollama models."""

from __future__ import annotations

import argparse

from tripwire.config import Config
from tripwire.llm import LLMError, list_ollama_models, verify_ollama_model


def main() -> int:
    """List installed local models."""
    parser = argparse.ArgumentParser(description="Check local Ollama models")
    parser.add_argument("--list-only", action="store_true")
    args = parser.parse_args()
    config = Config.from_env()
    try:
        print("\n".join(list_ollama_models(config)))
        if not args.list_only:
            verify_ollama_model(config)
            print(f"Selected local model: {config.active_model}")
    except LLMError as exc:
        print(exc)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
