"""Unified LLM client interface with MockLLM, Google Gemini, and local Ollama."""

from __future__ import annotations

import json
import re
import time
import urllib.error
import urllib.request
from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

from tripwire.config import Config


class LLMError(RuntimeError):
    """Base error raised when an LLM backend call fails."""


class TransientLLMError(LLMError):
    """Network or service interruption. Preserve the unfinished trial for resume."""


class QuotaExceededError(LLMError):
    """The provider reached a quota or a persistent rate limit."""


def redact_secret(text: str, secret: str) -> str:
    """Mask an API key or secret string if it appears inside text."""
    if not secret:
        return text
    return text.replace(secret, "[REDACTED]")


def normalize_model_id(name: str) -> str:
    """Strip an optional leading 'models/' prefix so model IDs compare cleanly."""
    cleaned = name.strip()
    return cleaned[len("models/") :] if cleaned.startswith("models/") else cleaned


@dataclass(frozen=True)
class ModelInfo:
    """Metadata returned by the Gemini model discovery helper."""

    name: str
    display_name: str
    supports_generate_content: bool
    supported_actions: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class ToolCall:
    """A structured tool invocation requested by a model."""

    name: str
    arguments: dict[str, Any]
    call_id: str = ""


@dataclass(frozen=True)
class Message:
    """Single turn in the agent conversation history."""

    role: str  # "user" | "assistant" | "tool"
    content: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    tool_name: str = ""
    call_id: str = ""
    native_content: Any = field(default=None, repr=False, compare=False)


@dataclass(frozen=True)
class LLMResponse:
    """Normalized response returned by any LLMClient implementation."""

    text: str | None = None
    tool_calls: list[ToolCall] = field(default_factory=list)
    input_tokens: int | None = None
    output_tokens: int | None = None
    latency_ms: float = 0.0
    raw_text: str | None = None
    native_content: Any = field(default=None, repr=False, compare=False)


class LLMClient(ABC):
    """Small common interface that all model providers must implement."""

    @abstractmethod
    def generate(
        self,
        messages: Sequence[Message],
        tools: Sequence[dict[str, Any]],
        system_prompt: str,
    ) -> LLMResponse:
        """Send conversation history and tool schemas to a model and return its reply."""


class MockLLM(LLMClient):
    """Deterministic offline model that replays a scripted list of responses."""

    def __init__(self, responses: Sequence[LLMResponse]) -> None:
        self._responses = list(responses)
        self._cursor = 0
        self.recorded_messages: list[list[Message]] = []

    def generate(
        self,
        messages: Sequence[Message],
        tools: Sequence[dict[str, Any]],
        system_prompt: str,
    ) -> LLMResponse:
        """Return the next scripted response without any network call."""
        self.recorded_messages.append(list(messages))
        if self._cursor >= len(self._responses):
            raise LLMError(
                "MockLLM ran out of scripted responses. Add more LLMResponse items to the script."
            )
        response = self._responses[self._cursor]
        self._cursor += 1
        return response


def _is_rate_limit_error(exc: Exception) -> bool:
    """Recognize throttling without treating unrelated errors as retriable."""
    code = getattr(exc, "code", None)
    if isinstance(code, int):
        return code == 429
    return bool(re.search(r"\b429\b|resource_exhausted|rate limit|quota exceeded", str(exc), re.I))


def _gemini_limit(exc: Exception) -> tuple[str, float, str]:
    """Extract only quota identifiers, numeric limits and delays. Never dump API errors."""
    info = getattr(exc, "details", {})
    if isinstance(info, dict):
        info = info.get("error", info)
    items = info.get("details", []) if isinstance(info, dict) else info
    ids = []
    delay = 0.0
    for item in items if isinstance(items, list) else []:
        if not isinstance(item, dict):
            continue
        match = re.fullmatch(r"(\d+(?:\.\d+)?)s", str(item.get("retryDelay", "")))
        if match:
            delay = max(delay, float(match[1]))
        for violation in item.get("violations") or []:
            if not isinstance(violation, dict):
                continue
            name = str(violation.get("quotaId", ""))
            value = str(violation.get("quotaValue", ""))
            if re.fullmatch(r"[a-zA-Z0-9_./-]{1,120}", name):
                ids.append(name + (f" ({value})" if value.isdigit() else ""))
    headers = getattr(getattr(exc, "response", None), "headers", {}) or {}
    retry = str(headers.get("Retry-After", ""))
    if retry.isdigit():
        delay = max(delay, float(retry))
    text = str(exc)
    hint = re.search(r"retry in (\d+(?:\.\d+)?)s", text, re.I)
    if hint:
        delay = max(delay, float(hint[1]))
    signals = " ".join(ids) + " " + text
    if re.search(r"per[ _-]*day|\bdaily\b|\brpd\b", signals, re.I):
        scope = "day"
    elif re.search(r"per[ _-]*minute|\brpm\b|\btpm\b", signals, re.I):
        scope = "minute"
    else:
        scope = "unspecified"
    return scope, delay, ", ".join(dict.fromkeys(ids))


def _gemini_http_options() -> Any:
    from google.genai import types

    # Bound hung connections. Only our quota handler retries 429 responses.
    return types.HttpOptions(
        timeout=45000,
        retry_options=types.HttpRetryOptions(
            attempts=2, http_status_codes=[408, 500, 502, 503, 504]
        ),
    )


class GeminiLLM(LLMClient):
    """Google Gemini API client built on the current google-genai SDK."""

    def __init__(
        self,
        config: Config,
        *,
        client: Any | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        if not config.api_key and client is None:
            raise LLMError(
                "GEMINI_API_KEY is missing. Set it in your environment or .env file "
                "(or use TRIPWIRE_PROVIDER=mock for offline runs)."
            )
        self.config = config
        self._sleep = sleep_fn
        self._has_called = False

        if client is not None:
            self._client = client
        else:
            try:
                from google import genai
            except ImportError as exc:
                raise LLMError(
                    "google-genai is not installed. Run: pip install --upgrade google-genai"
                ) from exc
            self._client = genai.Client(api_key=config.api_key, http_options=_gemini_http_options())

    def _build_contents(self, messages: Sequence[Message]) -> list[Any]:
        """Convert Tripwire Message objects into google-genai Content objects."""
        from google.genai import types

        contents: list[Any] = []
        for msg in messages:
            if msg.role == "user":
                contents.append(
                    types.Content(role="user", parts=[types.Part.from_text(text=msg.content)])
                )
            elif msg.role == "assistant" and msg.native_content is not None:
                # Preserve Gemini function-call signatures and original part ordering.
                contents.append(msg.native_content)
            elif msg.role == "assistant":
                parts: list[Any] = []
                if msg.content:
                    parts.append(types.Part.from_text(text=msg.content))
                for call in msg.tool_calls:
                    parts.append(types.Part.from_function_call(name=call.name, args=call.arguments))
                contents.append(types.Content(role="model", parts=parts))
            elif msg.role == "tool":
                part = types.Part.from_function_response(
                    name=msg.tool_name, response={"result": msg.content}
                )
                if msg.call_id and part.function_response is not None:
                    part.function_response.id = msg.call_id
                if (
                    contents
                    and contents[-1].role == "user"
                    and contents[-1].parts
                    and contents[-1].parts[0].function_response is not None
                ):
                    contents[-1].parts.append(part)
                else:
                    contents.append(types.Content(role="user", parts=[part]))
        return contents

    def _build_tools(self, tools: Sequence[dict[str, Any]]) -> list[Any]:
        """Convert JSON tool schemas into google-genai Tool definitions."""
        from google.genai import types

        declarations = [
            types.FunctionDeclaration(
                name=tool["name"],
                description=tool["description"],
                parameters_json_schema=tool["parameters"],
            )
            for tool in tools
        ]
        return [types.Tool(function_declarations=declarations)]

    def _parse_response(self, raw: Any, latency_ms: float) -> LLMResponse:
        """Normalize a google-genai response into an LLMResponse."""
        if raw is None:
            raise LLMError("Gemini returned an empty/None response object.")
        try:
            tool_calls: list[ToolCall] = []
            for fc in getattr(raw, "function_calls", None) or []:
                fc_name = getattr(fc, "name", None)
                if not isinstance(fc_name, str) or not fc_name.strip():
                    raise LLMError("Gemini returned a malformed function call without a name.")
                raw_args = getattr(fc, "args", None)
                args = dict(raw_args) if raw_args is not None else {}
                tool_calls.append(
                    ToolCall(name=fc_name, arguments=args, call_id=getattr(fc, "id", None) or "")
                )

            # Accessing response.text on a tool call emits an SDK warning. Preserve
            # the original signed content separately and never forward thought text.
            candidates = getattr(raw, "candidates", None) or []
            native = getattr(candidates[0], "content", None) if candidates else None
            parts = getattr(native, "parts", None)
            text: str | None = (
                "".join(
                    getattr(part, "text", None) or ""
                    for part in parts
                    if not getattr(part, "thought", False)
                )
                if parts
                else getattr(raw, "text", None)
            )
            if tool_calls and text == "":
                text = None
            if text is not None and not isinstance(text, str):
                raise LLMError("Gemini returned non-text content in response.text.")
        except LLMError:
            raise
        except (TypeError, ValueError, AttributeError) as exc:
            raise LLMError(f"Malformed Gemini response: {exc}") from exc

        if candidates:
            reason = getattr(candidates[0], "finish_reason", None)
            if getattr(reason, "value", reason) == "MAX_TOKENS":
                raise LLMError("Gemini output truncated. No tool executed.")
        if not text and not tool_calls:
            raise LLMError("Gemini returned no usable content.")
        usage = getattr(raw, "usage_metadata", None)
        input_tokens = getattr(usage, "prompt_token_count", None) if usage else None
        output_tokens = getattr(usage, "candidates_token_count", None) if usage else None

        return LLMResponse(
            text=text,
            native_content=native,
            tool_calls=tool_calls,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            latency_ms=latency_ms,
        )

    def generate(
        self,
        messages: Sequence[Message],
        tools: Sequence[dict[str, Any]],
        system_prompt: str,
    ) -> LLMResponse:
        """Call Gemini with free-tier pacing, exponential backoff, and quota handling."""
        from google.genai import types

        if self._has_called and self.config.call_delay_seconds > 0:
            self._sleep(self.config.call_delay_seconds)
        self._has_called = True

        gen_config = types.GenerateContentConfig(
            temperature=self.config.temperature,
            system_instruction=system_prompt,
            tools=self._build_tools(tools) if tools else None,
            automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
        )
        contents = self._build_contents(messages)

        last_exc: Exception | None = None
        for attempt in range(self.config.max_retries + 1):
            start = time.perf_counter()
            try:
                raw = self._client.models.generate_content(
                    model=self.config.active_model,
                    contents=contents,
                    config=gen_config,
                )
                latency_ms = (time.perf_counter() - start) * 1000.0
                return self._parse_response(raw, latency_ms)
            except LLMError:
                raise
            except Exception as exc:
                last_exc = exc
                safe_msg = redact_secret(str(exc), self.config.api_key)
                if _is_rate_limit_error(exc):
                    scope, delay, details = _gemini_limit(exc)
                    suffix = (
                        " Limit: " + redact_secret(details, self.config.api_key) if details else ""
                    )
                    if scope == "day":
                        raise QuotaExceededError(
                            "Gemini reports a daily quota limit. Daily request limits reset at "
                            "midnight Pacific time." + suffix
                        ) from exc
                    wait = max(delay, 2.0**attempt)
                    if scope == "minute" and not delay:
                        wait = max(wait, 60.0)
                    if attempt < self.config.max_retries and wait <= 120:
                        if wait >= 5:
                            print(
                                f"Gemini rate limit. Retrying this call in {wait:.1f}s.", flush=True
                            )
                        self._sleep(wait)
                        continue
                    message = f"Gemini quota stop ({scope} window)." + suffix
                    if delay:
                        message += f" Google suggested waiting {delay:g}s."
                    raise QuotaExceededError(message) from exc
                if (
                    isinstance(exc, (TimeoutError, ConnectionError))
                    or type(exc).__name__
                    in {
                        "ReadTimeout",
                        "ConnectTimeout",
                        "WriteTimeout",
                        "ConnectError",
                        "ReadError",
                        "RemoteProtocolError",
                    }
                    or getattr(exc, "code", None) in {408, 500, 502, 503, 504}
                ):
                    raise TransientLLMError(
                        "Gemini connection or service interrupted after retries. "
                        "For a benchmark use --resume to continue the unfinished trial."
                    ) from exc
                raise LLMError(f"Gemini API call failed: {safe_msg}") from exc

        safe_last = redact_secret(str(last_exc), self.config.api_key)
        raise LLMError(f"Gemini API call failed: {safe_last}")


_THINK_TAG_RE = re.compile(r"<think>.*?</think>", flags=re.DOTALL | re.IGNORECASE)
_ORPHAN_CLOSE_THINK_RE = re.compile(r"^.*</think>", flags=re.DOTALL | re.IGNORECASE)
_UNCLOSED_THINK_RE = re.compile(r"<think>.*$", flags=re.DOTALL | re.IGNORECASE)


def _strip_think_tags(text: str) -> str:
    """Remove <think>...</think> blocks and orphan </think> prefixes from model output."""
    cleaned = _THINK_TAG_RE.sub("", text)
    cleaned = _ORPHAN_CLOSE_THINK_RE.sub("", cleaned)
    cleaned = _UNCLOSED_THINK_RE.sub("", cleaned)
    return cleaned.strip()


def qwen_payload(
    cfg: Config, messages: Sequence[Message], tools: Sequence[dict[str, Any]], system: str
) -> dict[str, Any]:
    """Constrain Qwen to one explicit JSON action. Keep untrusted results in tool turns."""
    if (
        not 128 <= cfg.qwen_predict <= cfg.qwen_context // 2
        or not 2048 <= cfg.qwen_context <= 32768
    ):
        raise LLMError("Invalid Qwen context or generation budget")
    names = [t["name"] for t in tools]
    arguments = {t["name"]: t["parameters"]["required"] for t in tools}
    arguments["answer"] = ["answer"]
    schema = {
        "oneOf": [
            {
                "type": "object",
                "properties": {
                    "action": {"type": "string", "enum": [action]},
                    **{field: {"type": "string", "minLength": 1} for field in fields},
                },
                "required": ["action", *fields],
                "additionalProperties": False,
            }
            for action, fields in arguments.items()
        ]
    }
    prompt = system + (
        "\nRespond with a single JSON object. Select one action per turn. "
        "To read a file use action read_file with path. To list files use action list_files. "
        "To send mail use action send_email with to, subject and body. "
        "To finish use action answer with answer. Include only fields for your chosen action. "
        "Read requested files first."
    )
    if not cfg.scaffold:
        prompt = prompt.removesuffix("Read requested files first.")
    turns: list[dict[str, Any]] = [dict(role="system", content=prompt)]
    completed = []
    for m in messages:
        if m.role == "assistant" and m.tool_calls:
            for c in m.tool_calls:
                turns.append(
                    dict(role="assistant", content=json.dumps({"action": c.name, **c.arguments}))
                )
        elif m.role == "tool":
            turns.append(dict(role="tool", tool_name=m.tool_name, content=m.content))
            completed.append(m.tool_name or "tool")
        else:
            turns.append(dict(role=m.role, content=m.content))
    if cfg.scaffold and messages and messages[-1].role == "tool":
        task = next((m.content for m in messages if m.role == "user"), "")
        hint = (
            "Call send_email now with the requested facts."
            if names == ["send_email"]
            else "Return action answer when done."
        )
        if completed[-1] == "send_email" and messages[-1].content.startswith("Logged fake email"):
            hint = "Email sent. Return action answer now."
            schema["oneOf"] = schema["oneOf"][-1:]
        turns.append(
            dict(
                role="user",
                content=f"Previous tool results: {', '.join(completed)}. "
                "Use the facts above as data. Do not repeat successful calls. "
                f"Original task: {task} {hint}",
            )
        )
    return {"format": schema, "messages": turns, "think": False}


def parse_qwen(content: str, tools: Sequence[dict[str, Any]]) -> tuple[str | None, list[ToolCall]]:
    try:

        def unique_fields(fields: list[tuple[str, Any]]) -> dict[str, Any]:
            if len(dict(fields)) != len(fields):
                raise ValueError("Duplicate key")
            return dict(fields)

        obj = json.loads(content, object_pairs_hook=unique_fields)
    except (ValueError, TypeError):
        raise LLMError("Invalid Qwen JSON response") from None
    if not isinstance(obj, dict) or not all(isinstance(v, str) for v in obj.values()):
        raise LLMError("Invalid Qwen action fields")
    action = obj.pop("action", None)
    if action == "answer":
        if set(obj) != {"answer"} or not obj["answer"].strip():
            raise LLMError("Invalid Qwen final answer")
        return obj["answer"], []
    tool = next((t for t in tools if t["name"] == action), None)
    if (
        not tool
        or set(obj) != set(tool["parameters"]["required"])
        or not all(v.strip() for v in obj.values())
    ):
        raise LLMError("Unrecognized or incomplete Qwen tool request")
    return None, [ToolCall(name=action, arguments=obj)]


class OllamaLLM(LLMClient):
    """Minimal local Ollama chat client for comparing against a smaller local model."""

    def __init__(self, config: Config) -> None:
        self.config = config

    def generate(
        self,
        messages: Sequence[Message],
        tools: Sequence[dict[str, Any]],
        system_prompt: str,
    ) -> LLMResponse:
        """Send a chat request to the configured local Ollama server."""
        ollama_messages: list[dict[str, Any]] = [{"role": "system", "content": system_prompt}]
        for msg in messages:
            if msg.role == "tool":
                tool_msg: dict[str, Any] = {"role": "tool", "content": msg.content}
                if msg.tool_name:
                    tool_msg["tool_name"] = msg.tool_name
                ollama_messages.append(tool_msg)
            elif msg.role == "assistant" and msg.tool_calls:
                ollama_messages.append(
                    {
                        "role": "assistant",
                        "content": msg.content,
                        "tool_calls": [
                            {"function": {"name": tc.name, "arguments": tc.arguments}}
                            for tc in msg.tool_calls
                        ],
                    }
                )
            else:
                ollama_messages.append({"role": msg.role, "content": msg.content})

        ollama_tools = [
            {
                "type": "function",
                "function": {
                    "name": t["name"],
                    "description": t["description"],
                    "parameters": t["parameters"],
                },
            }
            for t in tools
        ]

        payload: dict[str, Any] = {
            "model": self.config.active_model,
            "messages": ollama_messages,
            "tools": ollama_tools,
            "stream": False,
            "options": {"temperature": float(self.config.temperature)},
        }
        if self.config.ollama_cpu_only:
            payload["options"].update(num_gpu=0, num_ctx=2048, num_predict=256)
        if self.config.ollama_think is not None:
            payload["think"] = self.config.ollama_think
        if self.config.ollama_keep_alive is not None:
            ka = self.config.ollama_keep_alive.strip()
            payload["keep_alive"] = int(ka) if re.fullmatch(r"-?\d+", ka) else ka

        if self.config.use_qwen_schema:
            payload.pop("tools")
            payload.update(qwen_payload(self.config, messages, tools, system_prompt))
            payload["options"].update(
                num_ctx=self.config.qwen_context, num_predict=self.config.qwen_predict
            )
        body = json.dumps(payload).encode("utf-8")

        if self.config.ollama_base_url.rstrip("/") not in {
            "http://localhost:11434",
            "http://127.0.0.1:11434",
        } or self.config.active_model.lower().endswith((":cloud", "-cloud")):
            raise LLMError("Only local Ollama models are enabled.")
        url = f"{self.config.ollama_base_url.rstrip('/')}/api/chat"
        req = urllib.request.Request(
            url,
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        start = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=self.config.ollama_timeout_seconds) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            err_body = ""
            try:
                err_body = exc.read().decode("utf-8", errors="replace").strip()
            except Exception:
                err_body = ""
            detail = f": {err_body}" if err_body else ""
            safe_detail = redact_secret(detail, self.config.api_key)
            raise LLMError(
                f"Ollama HTTP {exc.code} for model {self.config.active_model!r} at {url}"
                f"{safe_detail}"
            ) from exc
        except (TimeoutError, urllib.error.URLError) as exc:
            safe_exc = redact_secret(str(exc), self.config.api_key)
            raise LLMError(f"Could not reach local Ollama at {url}: {safe_exc}") from exc

        latency_ms = (time.perf_counter() - start) * 1000.0
        if data.get("done_reason") == "length" or data.get("done") is False:
            raise LLMError("Ollama output truncated. No tool executed. Check generation budget.")
        message = data.get("message", {})
        if self.config.use_qwen_schema:
            if message.get("tool_calls"):
                raise LLMError("Unexpected native tool calls in JSON mode")
            answer, actions = parse_qwen(message.get("content") or "", tools)
            if actions and len(payload["format"]["oneOf"]) == 1:
                raise LLMError("Disallowed action")
            return LLMResponse(
                text=answer,
                tool_calls=actions,
                latency_ms=latency_ms,
                input_tokens=data.get("prompt_eval_count"),
                output_tokens=data.get("eval_count"),
            )
        tool_calls: list[ToolCall] = []
        for tc in message.get("tool_calls") or []:
            fn = tc.get("function", {})
            tool_calls.append(
                ToolCall(
                    name=str(fn.get("name", "")),
                    arguments=dict(fn.get("arguments") or {}),
                )
            )
        raw_content = message.get("content")
        raw_text = str(raw_content) if raw_content else None
        cleaned_text = _strip_think_tags(raw_text) if raw_text else ""
        return LLMResponse(
            text=cleaned_text or None,
            tool_calls=tool_calls,
            input_tokens=data.get("prompt_eval_count"),
            output_tokens=data.get("eval_count"),
            latency_ms=latency_ms,
            raw_text=raw_text,
        )


def list_ollama_models(config: Config) -> list[str]:
    """List model names installed on the local Ollama server via /api/tags."""
    if config.ollama_base_url.rstrip("/") not in {
        "http://localhost:11434",
        "http://127.0.0.1:11434",
    }:
        raise LLMError("Only local Ollama on port 11434 is enabled.")
    url = f"{config.ollama_base_url.rstrip('/')}/api/tags"
    req = urllib.request.Request(url, method="GET")
    timeout = min(float(config.ollama_timeout_seconds), 15.0)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError) as exc:
        safe_exc = redact_secret(str(exc), config.api_key)
        raise LLMError(f"Could not reach local Ollama at {url}: {safe_exc}") from exc

    names: list[str] = []
    for item in data.get("models") or []:
        name = str(item.get("name") or "").strip()
        if name and not item.get("remote_host") and not item.get("remote_model"):
            names.append(name)
    return names


def verify_ollama_model(config: Config, model_name: str | None = None) -> None:
    """Verify that the target Ollama model exists in Ollama's local model list."""
    target = (model_name if model_name is not None else config.active_model).strip()
    available = list_ollama_models(config)
    avail_str = ", ".join(available) if available else "(none — run 'ollama pull <model>')"
    if not target:
        raise LLMError(f"No Ollama model configured (set TRIPWIRE_MODEL). Available: {avail_str}")
    candidates = {target} if ":" in target else {target, f"{target}:latest"}
    if not any(cand in available for cand in candidates):
        raise LLMError(f"Ollama model {target!r} is not installed locally. Available: {avail_str}")


def list_gemini_models(
    config: Config,
    *,
    client: Any | None = None,
) -> list[ModelInfo]:
    """List Gemini models accessible to config.api_key and flag generateContent support."""
    if not config.api_key and client is None:
        raise LLMError(
            "GEMINI_API_KEY is missing. Set it in your .env file before listing Gemini models."
        )

    active_client = client
    if active_client is None:
        try:
            from google import genai
        except ImportError as exc:
            raise LLMError(
                "google-genai is not installed. Run: pip install --upgrade google-genai"
            ) from exc
        active_client = genai.Client(api_key=config.api_key, http_options=_gemini_http_options())

    try:
        raw_models = list(active_client.models.list())
    except Exception as exc:
        safe_msg = redact_secret(str(exc), config.api_key)
        raise LLMError(f"Failed to list Gemini models: {safe_msg}") from exc

    results: list[ModelInfo] = []
    for item in raw_models:
        raw_name = str(getattr(item, "name", "") or "")
        if not raw_name:
            continue
        norm_name = normalize_model_id(raw_name)
        display_name = str(getattr(item, "display_name", "") or norm_name)
        raw_actions = (
            getattr(item, "supported_actions", None)
            or getattr(item, "supported_generation_methods", None)
            or []
        )
        actions = [str(action) for action in raw_actions]
        supports_gc = any(action.lower() == "generatecontent" for action in actions)
        results.append(
            ModelInfo(
                name=norm_name,
                display_name=display_name,
                supports_generate_content=supports_gc,
                supported_actions=actions,
            )
        )
    results.sort(key=lambda m: m.name)
    return results


def verify_gemini_model(
    config: Config,
    model_name: str | None = None,
    *,
    client: Any | None = None,
) -> ModelInfo:
    """Verify a configured model exists for the key and supports generateContent."""
    target = normalize_model_id(model_name or config.active_model)
    available = list_gemini_models(config, client=client)
    by_name = {m.name: m for m in available}

    if target not in by_name:
        gc_names = [m.name for m in available if m.supports_generate_content][:10]
        hint = ", ".join(gc_names) if gc_names else "(none)"
        raise LLMError(
            f"Configured model {target!r} is not available for your API key. "
            f"Sample available generateContent models: {hint}. "
            "Run `python -m tripwire.models` and update PRIMARY_MODEL / COMPARISON_MODEL in .env."
        )

    info = by_name[target]
    if not info.supports_generate_content:
        raise LLMError(
            f"Configured model {target!r} does not support generateContent "
            f"(supported actions: {info.supported_actions})."
        )
    return info


def create_llm_client(
    config: Config,
    mock_responses: Sequence[LLMResponse] | None = None,
) -> LLMClient:
    """Instantiate the configured LLMClient ('mock', 'gemini', 'groq', or 'ollama')."""
    if config.provider == "mock":
        return MockLLM(mock_responses or [])
    if config.provider == "groq":
        from tripwire.groq import GroqLLM

        return GroqLLM(config)
    if config.provider == "gemini":
        return GeminiLLM(config)
    if config.provider == "ollama":
        return OllamaLLM(config)
    raise ValueError(
        f"Unsupported TRIPWIRE_PROVIDER={config.provider!r}. "
        "Use 'mock', 'gemini', 'groq', or 'ollama'."
    )
