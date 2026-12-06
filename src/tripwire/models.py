"""CLI helper to discover Gemini models available to your configured API key."""

from __future__ import annotations

import argparse
from typing import Any

from tripwire.config import Config
from tripwire.llm import LLMError, list_gemini_models, verify_gemini_model


def check_and_print_models(
    config: Config,
    *,
    list_only: bool = False,
    client: Any | None = None,
) -> bool:
    """Print available Gemini models and verify configured PRIMARY/COMPARISON models."""
    models = list_gemini_models(config, client=client)
    print(f"Available Gemini models ({len(models)} total):")
    for info in models:
        flag = "[generateContent]" if info.supports_generate_content else "[other]"
        print(f"  {flag:<18} {info.name} ({info.display_name})")

    if list_only:
        return True

    print("\nConfigured model checks:")
    all_ok = True
    for label, model_id in (
        ("PRIMARY_MODEL", config.model),
        ("COMPARISON_MODEL", config.comparison_model),
    ):
        try:
            verify_gemini_model(config, model_name=model_id, client=client)
            print(f"  [OK] {label}: {model_id} supports generateContent")
        except LLMError as exc:
            all_ok = False
            print(f"  [UNAVAILABLE] {label}: {exc}")

    return all_ok


def main() -> int:
    """CLI entry point for `python -m tripwire.models`."""
    parser = argparse.ArgumentParser(
        description="List available Gemini models and verify configured model IDs."
    )
    parser.add_argument(
        "--list-only",
        action="store_true",
        help="Only list models without checking PRIMARY_MODEL and COMPARISON_MODEL.",
    )
    args = parser.parse_args()

    config = Config.from_env()
    try:
        ok = check_and_print_models(config, list_only=args.list_only)
    except LLMError as exc:
        print(f"ERROR: {exc}")
        return 1
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
