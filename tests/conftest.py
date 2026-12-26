"""Global pytest fixtures isolating tests from shell env vars, .env, and real network I/O."""

from __future__ import annotations

import os
import socket
from typing import Any

import pytest

_EXPLICIT_CLEAR_VARS = (
    "PRIMARY_MODEL",
    "COMPARISON_MODEL",
    "GEMINI_API_KEY",
    "GOOGLE_API_KEY",
    "GROQ_API_KEY",
    "OLLAMA_HOST",
)


@pytest.fixture(autouse=True)
def _isolate_test_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Clear env vars and disable .env loading so tests never depend on shell or .env."""
    for key in list(os.environ):
        if key.startswith("TRIPWIRE_"):
            monkeypatch.delenv(key, raising=False)
    for key in _EXPLICIT_CLEAR_VARS:
        monkeypatch.delenv(key, raising=False)

    def _no_dotenv(*args: Any, **kwargs: Any) -> bool:
        return False

    monkeypatch.setattr("dotenv.load_dotenv", _no_dotenv)
    monkeypatch.setattr("tripwire.config.load_dotenv", _no_dotenv)


@pytest.fixture(autouse=True)
def _block_real_network(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fail immediately if any test attempts a real network connection."""

    def _deny_network(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("tests must not use the network")

    monkeypatch.setattr("urllib.request.urlopen", _deny_network)
    monkeypatch.setattr(socket, "create_connection", _deny_network)
    monkeypatch.setattr(socket.socket, "connect", _deny_network)
