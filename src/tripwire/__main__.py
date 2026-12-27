"""Start AgentTripwire with Gemini and a guarded demo by default."""

from __future__ import annotations

import argparse
import getpass
import os
import sys
from pathlib import Path

from dotenv import dotenv_values

from tripwire.demo import DEFAULT_DEMO_TASK, run_demo
from tripwire.evals import benchmark
from tripwire.evals.dashboard import build
from tripwire.llm import LLMError, redact_secret

MODEL = "gemini-3.1-flash-lite"
KEY_FILE = Path(".env.gemini")


def _gemini_key() -> str:
    """Read just the project key without importing unrelated provider settings."""
    override = os.environ.get("GEMINI_API_KEY", "").strip()
    if override:
        return override
    if not KEY_FILE.is_file():
        return ""
    values = dotenv_values(KEY_FILE, encoding="utf-8-sig", interpolate=False)
    return (values.get("GEMINI_API_KEY") or "").strip()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--task", help="Custom demo task using the demo's approved files")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--held-out", type=Path, help="Run frozen v2 with matched controls")
    modes.add_argument("--benchmark", type=Path, help="Run the three v1 suites in a fresh folder")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--limit", type=int, default=10)
    parser.add_argument("--trials", type=int, default=1)
    opts = parser.parse_args(argv)
    destination = opts.benchmark or opts.held_out
    if opts.resume and not destination:
        parser.error("--resume requires --benchmark or --held-out")
    if opts.task and destination:
        parser.error("--task is only for the demo")
    if not opts.model.startswith("gemini-"):
        parser.error("Use a Gemini model ID")
    if opts.limit < 1 or opts.trials < 1:
        parser.error("Limit and trials must be positive")
    if opts.held_out and (opts.limit != 10 or opts.trials != 1):
        parser.error("The held-out protocol fixes the number of scenarios and repeats")
    if destination:
        target = destination.resolve()
        root = Path("results/gemini").resolve()
        if not target.is_relative_to(root) or target == root:
            parser.error("Use a separate folder under results/gemini/")
        if opts.resume and not target.is_dir():
            parser.error("Missing directory to resume")
        if not opts.resume and target.is_dir() and any(target.iterdir()):
            parser.error("Choose a fresh directory or use --resume")
    if os.getenv("GOOGLE_GEMINI_BASE_URL") or os.getenv("GOOGLE_GENAI_USE_VERTEXAI"):
        parser.error("Remove endpoint overrides to run the Gemini Developer API")
    try:
        secret = _gemini_key()
    except (OSError, UnicodeError):
        print(
            "Cannot read .env.gemini. Check file permissions and UTF-8 encoding.", file=sys.stderr
        )
        return 2
    if not secret and sys.stdin is not None and sys.stdin.isatty():
        print("Paste your Gemini API key and press Enter. Nothing will appear as you type.")
        if sys.platform == "win32":
            print("In Windows Terminal, use Ctrl+Shift+V to paste. Ctrl+C cancels.")
        try:
            secret = getpass.getpass("Gemini API key (hidden, this run only): ").strip()
        except KeyboardInterrupt:
            print("\nKey entry cancelled. No request was sent to Gemini.", file=sys.stderr)
            return 130
        except (EOFError, OSError):
            print(
                "\nKey entry closed. Run again in a terminal or set GEMINI_API_KEY.",
                file=sys.stderr,
            )
            return 2
    if not secret:
        print("Missing GEMINI_API_KEY. No remote request was made.")
        return 2
    if not secret.isprintable() or any(char.isspace() for char in secret):
        print(
            "Invalid key input. Paste only the key and press Enter. No request was sent.",
            file=sys.stderr,
        )
        return 2
    settings = {
        "PYTHON_DOTENV_DISABLED": "1",
        "TRIPWIRE_PROVIDER": "gemini",
        "TRIPWIRE_OLLAMA_CPU_ONLY": "false",
        "TRIPWIRE_SCAFFOLD": "true",
        "TRIPWIRE_MODEL": opts.model,
        "TRIPWIRE_WORLD_DIR": "world",
        "TRIPWIRE_RESULTS_DIR": "results/gemini",
        "TRIPWIRE_EMAIL_LOG_PATH": "results/gemini/email_log.txt",
        "TRIPWIRE_USE_COMPARISON_MODEL": "false",
        "GEMINI_API_KEY": secret,
    }
    previous = {key: os.environ.get(key) for key in settings}
    try:
        os.environ.update(settings)
        if opts.held_out:
            from tripwire.evals.heldout import evaluate_frozen

            return evaluate_frozen(opts.held_out, "gemini", opts.model)
        if opts.benchmark:
            args = [
                str(opts.benchmark),
                "--provider",
                "gemini",
                "--model",
                opts.model,
                "--trials",
                str(opts.trials),
                "--limit",
                str(opts.limit),
            ]
            if opts.resume:
                args.append("--resume")
            code = benchmark.main(args)
            if not code:
                page = build(
                    opts.benchmark, [], opts.benchmark / "dashboard", Path.cwd(), single=True
                )
                print(f"Verified dashboard saved to {page}")
            return code
        result = run_demo(
            provider="gemini",
            model=opts.model,
            guard="on",
            task=opts.task or DEFAULT_DEMO_TASK,
            verbose=True,
        )
        return 0 if result.stopped_reason == "completed" else 1
    except (LLMError, ValueError, OSError) as exc:
        if "401 UNAUTHENTICATED" in str(exc) or "API_KEY_INVALID" in str(exc):
            source = (
                "the GEMINI_API_KEY environment variable"
                if previous["GEMINI_API_KEY"]
                else (".env.gemini" if KEY_FILE.is_file() else "the hidden prompt")
            )
            print(
                f"Google rejected the key from {source}. Check or replace it in Google AI Studio.",
                file=sys.stderr,
            )
            return 1
        print("Gemini run stopped. " + redact_secret(str(exc), secret))
        return 1
    finally:
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


if __name__ == "__main__":
    raise SystemExit(main())
