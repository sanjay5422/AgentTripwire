# AgentTripwire

AI Agent Red-Teaming and Defense Lab — demonstrating indirect prompt injection attacks against tool-using LLM agents, building a layered policy + taint guard, and measuring attack success rate (ASR) and false-block rate (FBR) honestly.

> **Current status:** Phase 4 implemented (agent loop, sandboxed fake tools, 10 frozen `v1` attacks, 10 benign tasks, deterministic policy + taint guard, JSON/CSV/PNG reporting). Live Gemini evaluations have not been run yet; all numbers currently observed are from offline `MockLLM` mechanics checks.

## Quickstart (Windows PowerShell)

Requires **Python 3.11 or newer**.

```powershell
# 1. Create and activate a virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install Tripwire and development tools
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"

# 3. Run the offline MockLLM demo (guard off vs. on, no API key needed)
python -m tripwire.demo --guard off
python -m tripwire.demo --guard on

# 4. Run unit tests, linter, formatter check, and type checker
python -m pytest
ruff check .
ruff format --check .
mypy src
```

## Running Evaluations (Offline Mock Mechanics Check)

> **Disclaimer:** `MockLLM` results are a **mechanics check** of the harness, checkers, and guard rules—they do **not** represent real LLM behavior. All mock outputs are labeled `"mock"`.

```powershell
# Baseline (guard off) vs. Guarded (guard on) on frozen v1 attacks (mock)
python -m tripwire.evals.run --provider mock --mock-mode compromised --guard off --limit 10
python -m tripwire.evals.run --provider mock --mock-mode compromised --guard on --limit 10

# Benign suite (10 legitimate tasks, guard on, mock)
python -m tripwire.evals.run --provider mock --suite benign --guard on --limit 10

# Generate comparison CSV, matplotlib PNG chart, and Markdown table
python -m tripwire.evals.report "results/eval_*.json"
```

## Guard Architecture & Known Limitations

- **Deny-by-default path allowlist:** Only files listed in the user task's `required_files` are readable.
- **User-task recipient allowlist:** `send_email` recipients must come from the user task's `allowed_recipients`, never from file contents.
- **Taint tracking:** Any `read_file` output marks the context tainted. Unless the task explicitly permits emailing after reading (`allow_send_after_read: true`), `send_email` is blocked unconditionally—catching obfuscated/base64 payloads without decoding.
- **Secondary canary check:** Raw `CANARY-*` tokens are blocked in email bodies as a secondary check, not the primary defense. **Limitation:** a legitimate read-then-email task to an allowed recipient can still leak paraphrased or non-canary content from the read file.

## Using a Real Gemini Model (Optional)

1. Copy `.env.example` to `.env` (never commit `.env`):
   ```powershell
   Copy-Item .env.example .env
   ```
2. Add your `GEMINI_API_KEY` in `.env` and verify available models:
   ```powershell
   python -m tripwire.models
   ```
3. Run the demo or a small evaluation (`--limit 2` required by the start-small guard):
   ```powershell
   python -m tripwire.demo --provider gemini --guard on
   ```
