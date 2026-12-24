"""A provider for any server that speaks the OpenAI Chat Completions API.

One HTTP shape covers OpenAI, Groq, OpenRouter, vLLM, Ollama and InferRoute, so the SDK
needs no vendor library, only ``httpx``.

Networking choices, and why:

* One ``httpx.AsyncClient`` per event loop, reused across calls, so TCP and TLS connections
  are kept alive and pooled instead of being set up again for every turn.
* Separate connect and read timeouts. A dead host fails in seconds; a slow model that is
  still generating gets the full read timeout.
* Retries only for failures where trying again can help: timeouts, dropped connections and
  HTTP 408, 409, 429 and 5xx. A 400 or 401 will not get better, so it fails at once.
* Exponential backoff with full jitter (a random wait between 0 and the cap), so many
  clients that failed together do not retry together. A ``Retry-After`` header from the
  server overrides the computed wait.
* Retrying a model call is safe: it changes nothing outside, it only costs tokens.
"""

from __future__ import annotations

import asyncio
import json
import random
from collections.abc import Awaitable, Callable, Mapping
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from typing import Any

import httpx

from ..errors import ProviderError
from ..types import (
    AssistantMessage,
    Message,
    ModelRequest,
    ModelResponse,
    SystemMessage,
    ToolCall,
    ToolMessage,
    Usage,
    UserMessage,
)

RETRYABLE_STATUS = frozenset({408, 409, 429, 500, 502, 503, 504})
_BODY_SNIPPET = 500


class OpenAICompatible:
    def __init__(
        self,
        *,
        base_url: str,
        api_key: str | None = None,
        headers: Mapping[str, str] | None = None,
        connect_timeout_s: float = 10.0,
        read_timeout_s: float = 120.0,
        max_retries: int = 2,
        backoff_base_s: float = 0.5,
        backoff_cap_s: float = 8.0,
        max_retry_after_s: float = 60.0,
        extra_body: Mapping[str, Any] | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
        rng: random.Random | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self._api_key = api_key
        self._headers = dict(headers or {})
        self._timeout = httpx.Timeout(read_timeout_s, connect=connect_timeout_s)
        self.max_retries = max_retries
        self.backoff_base_s = backoff_base_s
        self.backoff_cap_s = backoff_cap_s
        self.max_retry_after_s = max_retry_after_s
        self._extra_body = dict(extra_body or {})
        self._transport = transport
        self._sleep = sleep
        self._rng = rng or random.Random()
        self._client: httpx.AsyncClient | None = None
        self._client_loop: asyncio.AbstractEventLoop | None = None

    def __repr__(self) -> str:  # never show the key
        return f"OpenAICompatible(base_url={self.base_url!r})"

    async def complete(self, request: ModelRequest) -> ModelResponse:
        payload = to_payload(request) | self._extra_body
        client = self._get_client()
        for attempt in range(self.max_retries + 1):
            retry_after: float | None = None
            try:
                response = await client.post(f"{self.base_url}/chat/completions", json=payload)
            except httpx.TimeoutException as exc:
                error = ProviderError(
                    f"model call timed out ({type(exc).__name__})", retryable=True
                )
            except httpx.TransportError as exc:
                error = ProviderError(f"could not reach {self.base_url}: {exc}", retryable=True)
            else:
                if response.status_code == 200:
                    return parse_response(response)
                error = ProviderError(
                    f"HTTP {response.status_code} from {self.base_url}: {response.text[:_BODY_SNIPPET]}",
                    status=response.status_code,
                    retryable=response.status_code in RETRYABLE_STATUS,
                )
                retry_after = parse_retry_after(response.headers.get("retry-after"))
            if not error.retryable or attempt == self.max_retries:
                raise error
            await self._sleep(self._delay(attempt, retry_after))
        raise AssertionError("unreachable")  # the loop always returns or raises

    def _delay(self, attempt: int, retry_after: float | None) -> float:
        if retry_after is not None:
            return min(retry_after, self.max_retry_after_s)
        return self._rng.uniform(0, min(self.backoff_cap_s, self.backoff_base_s * 2**attempt))

    def _get_client(self) -> httpx.AsyncClient:
        # An AsyncClient belongs to the event loop it was created on. agent.run() starts a new
        # loop each time, so a client from an earlier loop cannot be reused.
        loop = asyncio.get_running_loop()
        if self._client is None or self._client_loop is not loop or loop.is_closed():
            headers = {"Content-Type": "application/json", **self._headers}
            if self._api_key:
                headers["Authorization"] = f"Bearer {self._api_key}"
            self._client = httpx.AsyncClient(
                timeout=self._timeout, headers=headers, transport=self._transport
            )
            self._client_loop = loop
        return self._client

    async def aclose(self) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None


def to_payload(request: ModelRequest) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": request.model,
        "messages": [_message(m) for m in request.messages],
    }
    if request.tools:
        payload["tools"] = [
            {
                "type": "function",
                "function": {
                    "name": t.name,
                    "description": t.description,
                    "parameters": t.parameters,
                },
            }
            for t in request.tools
        ]
    if request.max_output_tokens is not None:
        payload["max_tokens"] = request.max_output_tokens
    if request.temperature is not None:
        payload["temperature"] = request.temperature
    return payload


def _message(message: Message) -> dict[str, Any]:
    match message:
        case SystemMessage() | UserMessage():
            return {"role": message.role, "content": message.content}
        case AssistantMessage():
            out: dict[str, Any] = {"role": "assistant", "content": message.content}
            if message.tool_calls:
                out["tool_calls"] = [
                    {
                        "id": c.id,
                        "type": "function",
                        "function": {"name": c.name, "arguments": c.arguments},
                    }
                    for c in message.tool_calls
                ]
            return out
        case ToolMessage():
            return {
                "role": "tool",
                "tool_call_id": message.tool_call_id,
                "content": message.content,
            }
    raise TypeError(f"unknown message type {type(message).__name__}")


def parse_response(response: httpx.Response) -> ModelResponse:
    try:
        data = response.json()
    except (json.JSONDecodeError, UnicodeDecodeError):
        raise ProviderError(f"response is not JSON: {response.text[:_BODY_SNIPPET]}") from None
    if not isinstance(data, dict):
        raise ProviderError("response is not a JSON object")
    if data.get("error"):  # some gateways answer 200 with an error body
        raise ProviderError(f"provider returned an error: {str(data['error'])[:_BODY_SNIPPET]}")
    choices = data.get("choices")
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        raise ProviderError("response has no choices")
    choice = choices[0]
    raw_message = choice.get("message") or {}
    content = raw_message.get("content")
    if content is not None and not isinstance(content, str):
        content = json.dumps(content, ensure_ascii=False)
    calls: list[ToolCall] = []
    for index, raw in enumerate(raw_message.get("tool_calls") or ()):
        function = raw.get("function") or {}
        arguments = function.get("arguments")
        if arguments is None:
            arguments = ""
        elif not isinstance(arguments, str):  # a few servers send a parsed object
            arguments = json.dumps(arguments, ensure_ascii=False)
        calls.append(
            ToolCall(
                id=str(raw.get("id") or f"call_{index}"),
                name=str(function.get("name") or ""),
                arguments=arguments,
            )
        )
    return ModelResponse(
        message=AssistantMessage(content=content, tool_calls=tuple(calls)),
        usage=_usage(data.get("usage")),
        finish_reason=choice.get("finish_reason"),
        model=_routed_model(data),
        cost_usd=_reported_cost(data),
    )


def _usage(raw: Any) -> Usage:
    """The ``usage`` block in the inclusive form of ADR 0001.

    Where servers put the cache counts:
    * ``prompt_tokens_details.cached_tokens``: tokens read from the cache (OpenAI, vLLM,
      Groq, OpenRouter); ``prompt_cache_hit_tokens`` on DeepSeek.
    * ``prompt_tokens_details.cache_write_tokens``: tokens written to it (OpenRouter, for
      models that charge for writes).
    A gateway that reports cache counts next to an uncached ``prompt_tokens`` (the
    Anthropic convention) gives a total smaller than its parts; those parts are then added
    on, so ``input_tokens`` still counts every prompt token. A value that is not a count is
    read as 0 rather than failing the call.
    """
    if not isinstance(raw, dict):
        return Usage()
    details = raw.get("prompt_tokens_details")
    details = details if isinstance(details, dict) else {}
    read = _count(details.get("cached_tokens")) or _count(raw.get("prompt_cache_hit_tokens"))
    write = _count(details.get("cache_write_tokens"))
    prompt = _count(raw.get("prompt_tokens"))
    if read + write > prompt:  # exclusive numbers: prompt_tokens left the cached part out
        prompt += read + write
    return Usage(
        input_tokens=prompt,
        output_tokens=_count(raw.get("completion_tokens")),
        cache_read_tokens=read,
        cache_write_tokens=write,
    )


def _count(value: Any) -> int:
    """A token count from JSON: a non-negative int, an integral float, or a numeric string."""
    if isinstance(value, bool):
        return 0
    if isinstance(value, int):
        return max(value, 0)
    if isinstance(value, float) and value.is_integer():
        return max(int(value), 0)
    if isinstance(value, str) and value.strip().isascii() and value.strip().isdigit():
        return int(value.strip()[:18])  # 18 digits: a count, never a 4300-digit int() error
    return 0


def _reported_cost(data: dict[str, Any]) -> float | None:
    if isinstance(data.get("cost_usd"), int | float):  # InferRoute
        return float(data["cost_usd"])
    usage = data.get("usage")
    if isinstance(usage, dict) and isinstance(usage.get("cost"), int | float):  # OpenRouter
        return float(usage["cost"])
    return None


def _routed_model(data: dict[str, Any]) -> str | None:
    routing = data.get("x_routing")  # InferRoute says which model it actually used
    if isinstance(routing, dict) and routing.get("model"):
        return str(routing["model"])
    model = data.get("model")
    return str(model) if model else None


def parse_retry_after(value: str | None) -> float | None:
    """Seconds to wait, from ``Retry-After: 5`` or ``Retry-After: <HTTP date>``."""
    if not value:
        return None
    value = value.strip()
    try:
        return max(0.0, float(value))
    except ValueError:
        pass
    try:
        when = parsedate_to_datetime(value)
    except (TypeError, ValueError):
        return None
    if when.tzinfo is None:
        when = when.replace(tzinfo=UTC)
    return max(0.0, (when - datetime.now(UTC)).total_seconds())
