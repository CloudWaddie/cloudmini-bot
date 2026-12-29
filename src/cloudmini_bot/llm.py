"""Async OpenAI-compatible client for CloudMini 3.x with tool & fallback parsing."""

from __future__ import annotations

import asyncio
import json
import logging
import re
import time
from dataclasses import dataclass
from typing import Any

import httpx

from .config import BotConfig

logger = logging.getLogger(__name__)

# Exact CloudMini 3.2 CLEAN_TOOLS schema.
CLOUDMINI_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "react",
            "description": (
                "Add a Unicode emoji reaction to a message in the channel "
                "(use 'self' to react to your own last message)."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "message_id": {
                        "type": "string",
                        "description": "Short message ID like 'm3', or 'self' for your own message.",
                    },
                    "emoji": {
                        "type": "string",
                        "description": "Standard Unicode emoji (e.g. '💀', '😂', '🔥').",
                    },
                },
                "required": ["message_id", "emoji"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "edit_message",
            "description": "Edit one of your own previous messages to fix a typo or change what you said.",
            "parameters": {
                "type": "object",
                "properties": {
                    "message_id": {
                        "type": "string",
                        "description": "Short message ID of your own message to edit.",
                    },
                    "new_content": {
                        "type": "string",
                        "description": "The updated message text.",
                    },
                },
                "required": ["message_id", "new_content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "ignore",
            "description": "Stay silent when a message does not need a reply.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "make_meme",
            "description": (
                "Create and send a custom meme GIF by putting text on a meme template. "
                "Use when someone asks for a meme/GIF or when a template fits the moment."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "template": {
                        "type": "string",
                        "description": (
                            "Template id from the meme library (like 'imgflip:171218846') "
                            "or a short search phrase like 'confused monkey'."
                        ),
                    },
                    "text": {
                        "type": "string",
                        "description": (
                            "Caption text for the template slots, top to bottom, separated by ' | '. "
                            "Example: 'when the code compiles | ship it'."
                        ),
                    },
                },
                "required": ["template", "text"],
            },
        },
    },
]

VALID_TOOL_NAMES = frozenset({"react", "edit_message", "ignore", "make_meme"})

_GEMMA4_TOOL_RE = re.compile(
    r"<\|tool_call>call:([a-zA-Z_][a-zA-Z0-9_]*)\{(.*)\}<tool_call\|>(?:<\|tool_response>)?",
    re.S,
)
_GEMMA4_ARG_RE = re.compile(
    r'([a-zA-Z_][a-zA-Z0-9_]*)\s*:\s*(?:<\|"\|>(.*?)<\|"\|>|"((?:[^"\\]|\\.)*)")',
    re.S,
)


@dataclass(frozen=True)
class ParsedToolCall:
    name: str
    arguments: dict[str, Any]


@dataclass(frozen=True)
class LLMResult:
    text: str
    tool_call: ParsedToolCall | None
    latency_ms: float
    prompt_tokens: int | None = None
    completion_tokens: int | None = None


def parse_gemma4_raw_tool_call(raw: str) -> ParsedToolCall | None:
    """Fallback parser for backends that return raw Gemma 4 tool tags in message.content."""
    if not raw or "<|tool_call>" not in raw:
        return None
    cleaned = raw.split("<turn|>")[0].split("<eos>")[0].strip()
    m = _GEMMA4_TOOL_RE.search(cleaned)
    if not m:
        return None
    name, body = m.group(1), m.group(2).strip()
    if name not in VALID_TOOL_NAMES or body.endswith("}"):
        return None

    args: dict[str, Any] = {}
    if body:
        pos = 0
        while pos < len(body):
            while pos < len(body) and body[pos] in " ,\n\t":
                pos += 1
            if pos >= len(body):
                break
            km = _GEMMA4_ARG_RE.match(body, pos)
            if not km:
                return None
            val = km.group(2) if km.group(2) is not None else km.group(3)
            if km.group(2) is None and val is not None:
                try:
                    val = json.loads(f'"{val}"')
                except json.JSONDecodeError:
                    pass
            args[km.group(1)] = val
            pos = km.end()

    return _validate_tool_call(name, args)


def _validate_tool_call(name: str, args: Any) -> ParsedToolCall | None:
    if name not in VALID_TOOL_NAMES or not isinstance(args, dict):
        return None
    if name == "ignore":
        return ParsedToolCall(name="ignore", arguments={})
    if name == "react":
        mid = str(args.get("message_id", "")).strip()
        emoji = str(args.get("emoji", "")).strip()
        if not mid or not emoji:
            return None
        return ParsedToolCall(name="react", arguments={"message_id": mid, "emoji": emoji})
    if name == "edit_message":
        mid = str(args.get("message_id", "")).strip()
        if not isinstance(args.get("new_content"), str):
            return None
        new_content = args["new_content"].strip()
        if not mid or not new_content:
            return None
        return ParsedToolCall(
            name="edit_message",
            arguments={"message_id": mid, "new_content": new_content},
        )
    if name == "make_meme":
        template = str(args.get("template", "")).strip()
        text = args.get("text")
        if not template or not isinstance(text, str):
            return None
        text = text.strip()
        if not text:
            return None
        return ParsedToolCall(
            name="make_meme",
            arguments={"template": template, "text": text},
        )
    return None


def parse_chat_completion_response(payload: dict[str, Any], latency_ms: float) -> LLMResult:
    choices = payload.get("choices") or []
    usage = payload.get("usage") or {}
    pt = usage.get("prompt_tokens")
    ct = usage.get("completion_tokens")
    if not choices:
        return LLMResult(text="", tool_call=None, latency_ms=latency_ms, prompt_tokens=pt, completion_tokens=ct)

    msg = choices[0].get("message") or {}
    raw_content = msg.get("content") or ""
    if not isinstance(raw_content, str):
        raw_content = str(raw_content)

    # 1. Preferred path: structured OpenAI tool_calls (vLLM --tool-call-parser gemma4).
    tool_calls = msg.get("tool_calls") or []
    if tool_calls:
        first = tool_calls[0]
        fn = first.get("function") or {}
        name = str(fn.get("name") or "").strip()
        raw_args = fn.get("arguments")
        parsed_args: Any = {}
        if isinstance(raw_args, dict):
            parsed_args = raw_args
        elif isinstance(raw_args, str) and raw_args.strip():
            try:
                parsed_args = json.loads(raw_args)
            except json.JSONDecodeError:
                parsed_args = {}
        tc = _validate_tool_call(name, parsed_args)
        if tc is not None:
            return LLMResult(
                text="",
                tool_call=tc,
                latency_ms=latency_ms,
                prompt_tokens=pt,
                completion_tokens=ct,
            )

    # 2. Fallback path: raw Gemma 4 tool call emitted in content.
    fallback_tc = parse_gemma4_raw_tool_call(raw_content)
    if fallback_tc is not None:
        return LLMResult(
            text="",
            tool_call=fallback_tc,
            latency_ms=latency_ms,
            prompt_tokens=pt,
            completion_tokens=ct,
        )

    if "<|tool_call>" in raw_content:
        logger.warning("Dropping malformed raw tool tag from model output: %r", raw_content[:120])
        return LLMResult(text="", tool_call=None, latency_ms=latency_ms, prompt_tokens=pt, completion_tokens=ct)

    return LLMResult(
        text=raw_content.strip(),
        tool_call=None,
        latency_ms=latency_ms,
        prompt_tokens=pt,
        completion_tokens=ct,
    )


class CloudMiniClient:
    """Async OpenAI-compatible HTTP client with cold-start tolerance and retries."""

    RETRYABLE_STATUS_CODES = frozenset({408, 429, 500, 502, 503, 504, 520, 521, 522, 523, 524})

    def __init__(self, config: BotConfig, *, client: httpx.AsyncClient | None = None) -> None:
        self.config = config
        self._owns_client = client is None
        headers = {
            "Authorization": f"Bearer {config.api_key}",
            "Content-Type": "application/json",
            "User-Agent": "cloudmini-bot/1.0",
        }
        if config.modal_proxy_key and config.modal_proxy_secret:
            headers["Modal-Key"] = config.modal_proxy_key
            headers["Modal-Secret"] = config.modal_proxy_secret

        self._client = client or httpx.AsyncClient(
            headers=headers,
            timeout=httpx.Timeout(
                connect=20.0,
                read=config.api_timeout_seconds,
                write=30.0,
                pool=20.0,
            ),
            follow_redirects=True,
            limits=httpx.Limits(max_connections=20, max_keepalive_connections=10),
        )

    @property
    def http_client(self) -> httpx.AsyncClient:
        return self._client

    async def close(self) -> None:
        if self._owns_client:
            await self._client.aclose()

    async def health_check(self) -> tuple[bool, float, list[str], str]:
        t0 = time.monotonic()
        try:
            resp = await self._client.get(self.config.models_url, timeout=self.config.api_timeout_seconds)
            elapsed_ms = (time.monotonic() - t0) * 1000.0
            if resp.status_code != 200:
                return False, elapsed_ms, [], f"HTTP {resp.status_code}"
            data = resp.json()
            models = [str(item.get("id", "")) for item in (data.get("data") or []) if item.get("id")]
            return True, elapsed_ms, models, "ok"
        except Exception as exc:
            elapsed_ms = (time.monotonic() - t0) * 1000.0
            return False, elapsed_ms, [], f"{type(exc).__name__}: {exc}"

    async def complete(
        self,
        messages: list[dict[str, Any]],
        *,
        include_tools: bool = True,
    ) -> LLMResult:
        if self.config.system_prompt and messages and messages[0]["role"] not in ("system", "developer"):
            messages = [{"role": "system", "content": self.config.system_prompt}, *messages]
        body: dict[str, Any] = {
            "model": self.config.model,
            "messages": messages,
            "temperature": self.config.temperature,
            "top_p": self.config.top_p,
            "max_tokens": self.config.max_tokens,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        if self.config.top_k > 0:
            body["top_k"] = self.config.top_k
        if self.config.min_p > 0.0:
            body["min_p"] = self.config.min_p
        if self.config.repetition_penalty != 1.0:
            body["repetition_penalty"] = self.config.repetition_penalty
        if self.config.frequency_penalty != 0.0:
            body["frequency_penalty"] = self.config.frequency_penalty
        if self.config.presence_penalty != 0.0:
            body["presence_penalty"] = self.config.presence_penalty
        if include_tools:
            body["tools"] = CLOUDMINI_TOOLS
            body["tool_choice"] = "auto"

        last_exc: Exception | None = None
        attempts = self.config.api_max_retries + 1

        for attempt in range(attempts):
            t0 = time.monotonic()
            try:
                resp = await self._client.post(self.config.chat_completions_url, json=body)
                elapsed_ms = (time.monotonic() - t0) * 1000.0
                vllm_only_keys = ("chat_template_kwargs", "top_k", "min_p", "repetition_penalty")
                if (
                    resp.status_code == 400
                    and any(k in body for k in vllm_only_keys)
                    and any(k in resp.text for k in vllm_only_keys)
                ):
                    body = {k: v for k, v in body.items() if k not in vllm_only_keys}
                    resp = await self._client.post(self.config.chat_completions_url, json=body)
                    elapsed_ms = (time.monotonic() - t0) * 1000.0
                if resp.status_code in self.RETRYABLE_STATUS_CODES and attempt + 1 < attempts:
                    delay = min(1.5 * (2**attempt), 8.0)
                    logger.warning(
                        "CloudMini API returned HTTP %d (attempt %d/%d); retrying in %.1fs",
                        resp.status_code,
                        attempt + 1,
                        attempts,
                        delay,
                    )
                    await asyncio.sleep(delay)
                    continue
                resp.raise_for_status()
                return parse_chat_completion_response(resp.json(), elapsed_ms)
            except (httpx.TimeoutException, httpx.TransportError, httpx.HTTPStatusError) as exc:
                last_exc = exc
                is_retryable_http = (
                    isinstance(exc, httpx.HTTPStatusError)
                    and exc.response.status_code in self.RETRYABLE_STATUS_CODES
                )
                is_network = isinstance(exc, (httpx.TimeoutException, httpx.TransportError))
                if (is_network or is_retryable_http) and attempt + 1 < attempts:
                    delay = min(1.5 * (2**attempt), 8.0)
                    logger.warning(
                        "CloudMini API transient error (%s, attempt %d/%d); retrying in %.1fs",
                        type(exc).__name__,
                        attempt + 1,
                        attempts,
                        delay,
                    )
                    await asyncio.sleep(delay)
                    continue
                raise

        assert last_exc is not None
        raise last_exc
