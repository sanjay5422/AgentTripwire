"""Groq chat completions with tool execution handled exclusively by the local agent."""

from __future__ import annotations

import http.client
import json
import time
from collections.abc import Sequence
from typing import Any

from tripwire.config import Config
from tripwire.llm import LLMClient, LLMError, LLMResponse, Message, QuotaExceededError, ToolCall

ENDPOINT = "/openai/v1/chat/completions"


def history(messages: Sequence[Message], system_prompt: str) -> list[dict[str, Any]]:
    turns: list[dict[str, Any]] = [{"role": "system", "content": system_prompt}]
    for m in messages:
        turn: dict[str, Any] = {"role": m.role, "content": m.content}
        if m.role == "tool":
            if not m.call_id:
                raise LLMError("Groq tool result is missing its call ID.")
            turn["tool_call_id"] = m.call_id
        if m.tool_calls:
            turn["tool_calls"] = [
                {
                    "type": "function",
                    "id": c.call_id,
                    "function": {"name": c.name, "arguments": json.dumps(c.arguments)},
                }
                for c in m.tool_calls
            ]
        turns.append(turn)
    return turns


def parse_completion(response: bytes, elapsed: float) -> LLMResponse:
    try:
        data = json.loads(response)
        choice = data["choices"][0]
        if choice.get("finish_reason") in ("length", "content_filter"):
            raise LLMError("Groq returned a truncated or filtered completion.")
        result = choice["message"]
        calls = []
        ids: set[str] = set()
        for item in result.get("tool_calls") or []:
            fn = item["function"]
            args = json.loads(fn["arguments"])
            identity = item["id"]
            if (
                not isinstance(args, dict)
                or not isinstance(identity, str)
                or not identity
                or identity in ids
                or not isinstance(fn["name"], str)
                or not fn["name"]
            ):
                raise LLMError("Malformed or duplicate Groq tool call.")
            ids.add(identity)
            calls.append(ToolCall(fn["name"], args, identity))
        text = result.get("content") or ""
        if not isinstance(text, str) or (not text.strip() and not calls):
            raise LLMError("Groq returned no usable content.")
        usage = data.get("usage") or {}
        return LLMResponse(
            text=text or None,
            tool_calls=calls,
            latency_ms=elapsed,
            input_tokens=usage.get("prompt_tokens"),
            output_tokens=usage.get("completion_tokens"),
        )
    except (KeyError, IndexError, ValueError, TypeError, AttributeError):
        raise LLMError("Invalid Groq response or function arguments.") from None


def request_completion(payload: dict[str, Any], key: str) -> tuple[int, dict[str, str], bytes]:
    """Use a fixed TLS host without forwarding credentials on redirects."""
    conn = http.client.HTTPSConnection("api.groq.com", timeout=90)
    try:
        conn.request(
            "POST",
            ENDPOINT,
            body=json.dumps(payload).encode(),
            headers={"Authorization": "Bearer " + key, "Content-Type": "application/json"},
        )
        response = conn.getresponse()
        return response.status, {k.lower(): v for k, v in response.getheaders()}, response.read()
    finally:
        conn.close()


class GroqLLM(LLMClient):
    def __init__(self, config: Config):
        if not config.api_key:
            raise LLMError("Missing GROQ_API_KEY.")
        self.config = config
        self.called = False

    def generate(
        self, messages: Sequence[Message], tools: Sequence[dict[str, Any]], system_prompt: str
    ) -> LLMResponse:
        cfg = self.config
        payload: dict[str, Any] = {
            "model": cfg.active_model,
            "temperature": cfg.temperature,
            "messages": history(messages, system_prompt),
        }
        if tools:
            payload["tools"] = [{"type": "function", "function": t} for t in tools]
        if self.called and cfg.call_delay_seconds > 0:
            time.sleep(cfg.call_delay_seconds)
        self.called = True
        for attempt in range(cfg.max_retries + 1):
            start = time.perf_counter()
            try:
                status, headers, body = request_completion(payload, cfg.api_key)
            except (OSError, http.client.HTTPException):
                raise LLMError("Groq connection failed.") from None
            elapsed = 1000 * (time.perf_counter() - start)
            if status == 429:
                if attempt == cfg.max_retries:
                    raise QuotaExceededError("Groq rate limit reached. Resume after reset.")
                delay = headers.get("retry-after", "")
                seconds = float(delay) if delay.isdecimal() else 2.0**attempt
                if seconds > 60:
                    raise QuotaExceededError("Groq requested a long pause. Resume after reset.")
                time.sleep(seconds)
                continue
            if not 200 <= status < 300:
                raise LLMError(f"Groq request failed with HTTP {status}.")
            return parse_completion(body, elapsed)
        raise LLMError("Invalid Groq retry configuration.")
