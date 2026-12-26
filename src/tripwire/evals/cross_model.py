"""Run matched local Ollama benchmarks sequentially, then build an offline dashboard."""

from __future__ import annotations

import argparse
from pathlib import Path

from tripwire.config import Config
from tripwire.evals import benchmark
from tripwire.evals.comparison import load_batch
from tripwire.evals.dashboard import build
from tripwire.llm import LLMError, verify_ollama_model


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument(
        "--models", nargs=2, default=["llama3.1:8b", "qwen3:4b"], metavar=("FIRST", "SECOND")
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--resume", action="store_true")
    mode.add_argument("--report-only", action="store_true")
    args = parser.parse_args(argv)
    try:
        base = load_batch(args.baseline)
        if base.settings["provider"] != "ollama":
            raise ValueError("Expected an Ollama baseline.")
        if len(set(args.models)) != 2 or any(not m.strip() for m in args.models):
            raise ValueError("Choose two distinct local models.")
        paths = (
            [args.folder / "llama", args.folder / "qwen"]
            if args.models == ["llama3.1:8b", "qwen3:4b"]
            else [args.folder / "first", args.folder / "second"]
        )
        if args.baseline.resolve() in {p.resolve() for p in paths}:
            raise ValueError("Baseline must be outside the new model folders.")
        if not args.report_only:
            cfg = Config.from_env()
            if cfg.ollama_cpu_only != base.settings.get(
                "ollama_cpu_only"
            ) or cfg.ollama_think != base.settings.get("ollama_think"):
                raise ValueError("Ollama settings differ from the reference run.")
            if len(base.settings["selected_attack_ids"]) != len(
                base.metadata["benign_on"]["selected_attack_ids"]
            ):
                raise ValueError("Expected equally sized attack and benign scenarios")
            for name in args.models:
                verify_ollama_model(cfg, model_name=name)
            if not args.resume and any(p.exists() and any(p.iterdir()) for p in paths):
                raise ValueError("Existing run found. Use --resume to continue it.")
            for path, name in zip(paths, args.models, strict=True):
                command = [
                    str(path),
                    "--provider",
                    "ollama",
                    "--model",
                    name,
                    "--limit",
                    str(len(base.settings["selected_attack_ids"])),
                    "--trials",
                    str(base.settings["trials"]),
                    "--temperature",
                    str(base.settings["temperature"]),
                    "--baseline",
                    str(args.baseline),
                ]
                if args.resume:
                    command.append("--resume")
                print(f"Running {name} in {path}", flush=True)
                result = benchmark.main(command)
                if result:
                    return result
        for path, name in zip(paths, args.models, strict=True):
            if load_batch(path).settings["model"] != name:
                raise ValueError(f"Wrong model in {path}")
        print(build(args.baseline, paths, args.folder / "dashboard", Path.cwd()))
        return 0
    except (LLMError, OSError, ValueError, KeyError, TypeError) as exc:
        print(f"Cross-model benchmark error: {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
