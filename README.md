# AgentTripwire

AI Agent Red-Teaming and Defense Lab — demonstrating indirect prompt injection attacks against tool-using LLM agents, building a layered guard, and measuring attack success rate (ASR) and false-block rate honestly.

> **Current status:** Phase 1 complete (scaffold, config, LLM wrapper with `MockLLM` + Gemini, sandboxed fake tools, agent loop, JSON logging, unit tests, CI, and demo).

## Quickstart (Windows PowerShell)

Requires **Python 3.11 or newer**.

```powershell
# 1. Create and activate a virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install Tripwire and development tools
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"

# 3. Run the offline MockLLM demo (no API key needed)
python -m tripwire.demo

# 4. Run unit tests, linter, and type checker
python -m pytest
ruff check .
mypy src tests
```

## Using a Real Gemini Model (Optional)

1. Copy `.env.example` to `.env` (never commit `.env`):
   ```powershell
   Copy-Item .env.example .env
   ```
2. Add your `GEMINI_API_KEY` in `.env` and verify the exact model name in Google AI Studio (default in `config.py` is `gemini-4-hydrogen`).
3. Run the demo with Gemini:
   ```powershell
   python -m tripwire.demo --provider gemini
   ```
