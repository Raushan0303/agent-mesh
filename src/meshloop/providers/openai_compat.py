"""A provider for any server that speaks the OpenAI Chat Completions API.

One HTTP shape covers OpenAI, Groq, OpenRouter, vLLM, Ollama and InferRoute, so the SDK
needs no vendor library, only ``httpx``.

Networking choices, and why:

* One ``httpx.AsyncClient`` per event loop, reused across calls, so TCP and TLS connections
  are kept alive and pooled instead of being set up again for every turn. A client works
  only on the loop it was made on, and two threads can each run a loop at the same time,
  so every loop keeps its own client.
* Separate connect and read timeouts. A dead host fails in seconds; a slow model that is
  still generating gets the full read timeout.
* Retries only for failures where trying again can help: timeouts, dropped connections and
  HTTP 408, 409, 429 and 5xx. A 400 or 401 will not get better, so it fails at once.
* Exponential backoff with full jitter (a random wait between 0 and the cap), so many
  clients that failed together do not retry together. A ``Retry-After`` header from the
  server overrides the computed wait.
* Retrying a model call is safe: it changes nothing outside, it only costs tokens.

Failures, and why:

* A setting that can never work is a ``ConfigError`` when the provider is made, not a
  failed call later.
* Every failed call is a ``ProviderError`` (the contract in ``base.py``), including a reply
  that cannot be read, so the run ends with ``stop_reason="error"`` instead of a crash.
* No error message contains the API key. Messages quote server replies and httpx errors,
  and either can echo the key, so every message is redacted on its way out of ``complete``.
"""

from __future__ import annotations

import asyncio
import json
import math
import random
import threading
import weakref
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from typing import Any

import httpx

from ..errors import ConfigError, ProviderError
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
    clean_text,
)

RETRYABLE_STATUS = frozenset({408, 409, 429, 500, 502, 503, 504})
# Failures of the request itself: an illegal header, a URL httpx cannot send to. httpx
# counts them as transport errors, but the same request fails the same way every time.
_UNSENDABLE = (httpx.LocalProtocolError, httpx.UnsupportedProtocol)
_MAX_MESSAGE = 600  # characters; the start of a server's reply says what went wrong
_MAX_COUNT = 10**18 - 1  # the largest token count read: 18 digits, as in the string rule
_URL_HELP = "Pass the server's address, for example base_url='http://localhost:8000/v1'."
_JSON_TYPES: dict[type, str] = {
    dict: "an object",
    list: "an array",
    str: "a string",
    bool: "a boolean",
    int: "a number",
    float: "a number",
    type(None): "null",
}


@dataclass(frozen=True, slots=True)
class _Failure:
    """An attempt that failed: the error to raise when no retry is left, and how long the
    server asked to wait (``Retry-After``)."""

    error: ProviderError
    retry_after: float | None = None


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
        max_tokens_param: str = "max_tokens",
        extra_body: Mapping[str, Any] | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
        rng: random.Random | None = None,
    ) -> None:
        """Every setting is checked here, so a mistake is a ``ConfigError`` now rather than
        a failed call later.

        Args:
            api_key: sent as ``Authorization: Bearer <key>``. Whitespace around it is
                dropped, because a key read from a file often ends in a line break.
            max_tokens_param: the request field that carries ``max_output_tokens``.
                OpenAI's reasoning models refuse ``max_tokens`` and read
                ``max_completion_tokens``; other servers read ``max_tokens``.
        """
        self.base_url = _checked_base_url(base_url)
        self._api_key = _checked_key(api_key)
        self._headers = _checked_headers(headers or {}, self._api_key)
        self._timeout = httpx.Timeout(
            _positive("read_timeout_s", read_timeout_s),
            connect=_positive("connect_timeout_s", connect_timeout_s),
        )
        if not isinstance(max_retries, int) or max_retries < 0:
            raise ConfigError(
                "max_retries must be a whole number, 0 or more (0 means a single attempt), "
                f"got {max_retries!r}"
            )
        self.max_retries = max_retries
        self.backoff_base_s = _non_negative("backoff_base_s", backoff_base_s)
        self.backoff_cap_s = _non_negative("backoff_cap_s", backoff_cap_s)
        self.max_retry_after_s = _non_negative("max_retry_after_s", max_retry_after_s)
        self.max_tokens_param = max_tokens_param
        self._extra_body = dict(extra_body or {})
        self._transport = transport
        self._sleep = sleep
        self._rng = rng or random.Random()
        self._clients: weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, httpx.AsyncClient]
        self._clients = weakref.WeakKeyDictionary()
        self._clients_lock = threading.Lock()  # loops in different threads share _clients

    def __repr__(self) -> str:  # never show the key
        return f"OpenAICompatible(base_url={self.base_url!r})"

    async def complete(self, request: ModelRequest) -> ModelResponse:
        payload = to_payload(request, max_tokens_param=self.max_tokens_param) | self._extra_body
        for attempt in range(self.max_retries + 1):
            outcome = await self._attempt(payload)
            if isinstance(outcome, ModelResponse):
                return outcome
            if not outcome.error.retryable or attempt == self.max_retries:
                # A new error raised outside any except block, so no httpx exception is
                # chained to it: a traceback cannot show the key either.
                raise self._redacted(outcome.error)
            await self._sleep(self._delay(attempt, outcome.retry_after))
        raise AssertionError("unreachable: __init__ checks that max_retries >= 0")

    async def _attempt(self, payload: dict[str, Any]) -> ModelResponse | _Failure:
        """Send the request once. A failure is returned, for ``complete`` to judge."""
        client = self._get_client()  # looked up per attempt: a retry after aclose() gets a new one
        try:
            response = await client.post(f"{self.base_url}/chat/completions", json=payload)
        except httpx.RequestError as exc:
            return _Failure(self._request_failed(exc))
        if response.status_code != 200:
            return _Failure(
                ProviderError(
                    f"HTTP {response.status_code} from {self.base_url}: {response.text}",
                    status=response.status_code,
                    retryable=response.status_code in RETRYABLE_STATUS,
                ),
                parse_retry_after(response.headers.get("retry-after")),
            )
        try:
            return parse_response(response)
        except ProviderError as exc:
            return _Failure(exc)

    def _request_failed(self, exc: httpx.RequestError) -> ProviderError:
        """What a request that got no usable reply means, and whether a retry can help."""
        if isinstance(exc, httpx.TimeoutException):
            return ProviderError(f"model call timed out ({type(exc).__name__})", retryable=True)
        if isinstance(exc, _UNSENDABLE):
            return ProviderError(f"could not send the request to {self.base_url}: {exc}")
        if isinstance(exc, httpx.TransportError):  # the network failed; the next try may not
            return ProviderError(f"could not reach {self.base_url}: {exc}", retryable=True)
        # DecodingError (a corrupt compressed body) or TooManyRedirects: the server did
        # answer, and the same request would get the same unusable answer.
        return ProviderError(
            f"could not read the reply from {self.base_url} ({type(exc).__name__}): {exc}"
        )

    def _redacted(self, error: ProviderError) -> ProviderError:
        """``error`` as it may leave the provider: without the key, encodable, and short.
        The key is removed before the message is cut, so a cut never leaves part of it."""
        message = _redact(clean_text(str(error)), self._api_key)
        if len(message) > _MAX_MESSAGE:
            message = message[:_MAX_MESSAGE] + "..."
        return ProviderError(message, status=error.status, retryable=error.retryable)

    def _delay(self, attempt: int, retry_after: float | None) -> float:
        if retry_after is not None:
            return min(retry_after, self.max_retry_after_s)
        return self._rng.uniform(0, min(self.backoff_cap_s, self.backoff_base_s * 2**attempt))

    def _get_client(self) -> httpx.AsyncClient:
        """The running loop's client, made on the loop's first call.

        A loop that is garbage collected takes its entry along (a WeakKeyDictionary). A
        closed loop is not collected while its client is held here, because a pooled
        connection refers to its loop; such a client can no longer be closed either, so it
        is dropped here instead.
        """
        loop = asyncio.get_running_loop()
        with self._clients_lock:
            for closed in [other for other in self._clients if other.is_closed()]:
                del self._clients[closed]
            client = self._clients.get(loop)
            if client is None:
                client = httpx.AsyncClient(
                    timeout=self._timeout, headers=self._headers, transport=self._transport
                )
                self._clients[loop] = client
            return client

    async def aclose(self) -> None:
        """Close the running loop's client and forget it; a later call opens a new one.

        A client can only be closed on its own loop, so the clients of other loops stay
        open. ``Agent.run()`` starts a new loop every time, so it should call this before
        that loop ends; otherwise the connections stay open until garbage collection.
        """
        with self._clients_lock:
            client = self._clients.pop(asyncio.get_running_loop(), None)
        if client is not None:
            await client.aclose()


def _redact(text: str, secret: str | None) -> str:
    """``text`` with every copy of ``secret`` replaced by ``***``. This covers the header
    form too: an httpx error that quotes ``Bearer <key>`` ends up saying ``Bearer ***``."""
    return text.replace(secret, "***") if secret else text


def _checked_base_url(base_url: str) -> str:
    """``base_url`` without surrounding whitespace or a trailing slash, once it is clear
    that requests can be sent to it."""
    trimmed = base_url.strip().rstrip("/")
    try:
        url = httpx.URL(trimmed)
    except httpx.InvalidURL as exc:
        raise ConfigError(
            f"base_url {base_url!r} is not a valid URL ({exc}). {_URL_HELP}"
        ) from None
    if url.scheme not in ("http", "https") or not url.host:
        raise ConfigError(
            f"base_url {base_url!r} is not an http:// or https:// address. {_URL_HELP}"
        )
    if url.port is not None and not 0 < url.port < 65536:
        raise ConfigError(
            f"base_url {base_url!r} has port {url.port}, but ports go from 1 to 65535. {_URL_HELP}"
        )
    return trimmed


def _checked_key(api_key: str | None) -> str | None:
    """The key without surrounding whitespace, or None when there is no key.

    A space, a control character or a non-ASCII character inside the key can never be sent
    in a header, and the HTTP layer would quote the whole header in its error. So such a
    key is refused here, by a message that does not show it.
    """
    key = (api_key or "").strip()
    if not all("!" <= char <= "~" for char in key):
        raise ConfigError(
            "the API key has a space, a line break, a control character or a non-ASCII "
            "character inside it, so it cannot be sent in an HTTP header. Copy the key again, "
            "or check the variable or file it was read from."
        )
    return key or None


def _checked_headers(headers: Mapping[str, str], api_key: str | None) -> dict[str, str]:
    """The headers sent with every call. A value that cannot be sent is refused by the
    header's name and never shown, since a header can carry a key too (Azure's ``api-key``)."""
    checked = {"Content-Type": "application/json"}
    for name, value in headers.items():
        text = value.strip()
        if not all(char == "\t" or " " <= char <= "~" for char in text):
            raise ConfigError(
                f"header {name!r} has a line break, a control character or a non-ASCII "
                "character in its value, so it cannot be sent. Check where the value comes from."
            )
        checked[name] = text
    if api_key:
        checked["Authorization"] = f"Bearer {api_key}"
    return checked


def _positive(name: str, seconds: float) -> float:
    if math.isnan(seconds) or seconds <= 0:
        raise ConfigError(f"{name} must be more than 0 seconds, got {seconds!r}")
    return seconds


def _non_negative(name: str, seconds: float) -> float:
    if math.isnan(seconds) or seconds < 0:
        raise ConfigError(f"{name} must be 0 seconds or more, got {seconds!r}")
    return seconds


def to_payload(request: ModelRequest, *, max_tokens_param: str = "max_tokens") -> dict[str, Any]:
    """The Chat Completions request body. ``max_tokens_param`` names the field for the
    output-token limit, which differs between servers (see ``OpenAICompatible``)."""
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
        payload[max_tokens_param] = request.max_output_tokens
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
    """The reply in an HTTP 200 response, or a ``ProviderError`` that says why it is unusable.

    Each field is checked before it is read, so the error names the field that was wrong.
    A field with a safe reading gets that reading instead of an error: a call id that is
    missing or not a string becomes ``""`` (the agent then names the call), a
    ``finish_reason`` that is not a string becomes None, and a token count that is not a
    count becomes 0. Every text goes through ``clean_text``, so a broken ``\\u`` escape
    cannot crash the next request or the log. Error messages may quote the body;
    ``complete`` removes the key from them before they leave the provider.
    """
    try:
        return _read_reply(_json_object(response))
    except ProviderError:
        raise
    except Exception as exc:  # the final guard: a reply no check foresaw still ends the run
        raise ProviderError(f"could not read the reply ({type(exc).__name__}: {exc})") from None


def _json_object(response: httpx.Response) -> dict[str, Any]:
    try:
        data = response.json()
    except ValueError:  # not JSON, not UTF-8, or a number with more digits than int() reads
        raise ProviderError(f"response is not JSON: {response.text}") from None
    if not isinstance(data, dict):
        raise ProviderError(f"response is {_json_type(data)}, not a JSON object")
    return data


def _read_reply(data: dict[str, Any]) -> ModelResponse:
    if data.get("error"):  # some gateways answer 200 with an error body
        raise ProviderError(f"provider returned an error: {data['error']}")
    choices = data.get("choices")
    if not isinstance(choices, list) or not choices:
        raise ProviderError("response has no choices")
    choice = _object(choices[0], "choices[0]")
    message = _object(choice.get("message"), "choices[0].message")
    content = message.get("content")
    return ModelResponse(
        message=AssistantMessage(
            content=None if content is None else _as_text(content),
            tool_calls=_tool_calls(message.get("tool_calls")),
        ),
        usage=_usage(data.get("usage")),
        finish_reason=_text_or_none(choice.get("finish_reason")),
        model=_routed_model(data),
        cost_usd=_reported_cost(data),
    )


def _tool_calls(raw: Any) -> tuple[ToolCall, ...]:
    where = "choices[0].message.tool_calls"
    if raw is None:
        return ()
    if not isinstance(raw, list):
        raise _malformed(where, raw, "an array")
    return tuple(_tool_call(item, f"{where}[{index}]") for index, item in enumerate(raw))


def _tool_call(raw: Any, where: str) -> ToolCall:
    call = _object(raw, where)
    function = _object(call.get("function"), f"{where}.function")
    call_id, name, arguments = call.get("id"), function.get("name"), function.get("arguments")
    if name is not None and not isinstance(name, str):
        raise _malformed(f"{where}.function.name", name, "a string")
    return ToolCall(
        # A call without a usable id keeps "": the agent names it call_<turn>_<index>, which
        # is unique in the run. An id made up here could repeat on the next turn.
        id=clean_text(call_id) if isinstance(call_id, str) else "",
        name=clean_text(name or ""),
        arguments="" if arguments is None else _as_text(arguments),
    )


def _object(value: Any, where: str) -> dict[str, Any]:
    """``value`` if it is a JSON object. Null counts as an empty object."""
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise _malformed(where, value, "an object")
    return value


def _malformed(where: str, value: Any, expected: str) -> ProviderError:
    return ProviderError(f"malformed response: {where} is {_json_type(value)}, expected {expected}")


def _json_type(value: Any) -> str:
    return _JSON_TYPES.get(type(value), type(value).__name__)


def _as_text(value: Any) -> str:
    """A text field: a string as sent, or any other JSON value as JSON text (a few servers
    send tool arguments as a parsed object)."""
    return clean_text(value if isinstance(value, str) else json.dumps(value, ensure_ascii=False))


def _text_or_none(value: Any) -> str | None:
    return clean_text(value) if isinstance(value, str) else None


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
    """A token count from JSON: a non-negative int, an integral float, or a numeric string,
    capped at 18 digits. A bigger number is no real count, and it could overflow a cost."""
    if isinstance(value, bool):
        return 0
    if isinstance(value, int):
        return min(max(value, 0), _MAX_COUNT)
    if isinstance(value, float) and value.is_integer():
        return min(max(int(value), 0), _MAX_COUNT)
    if isinstance(value, str) and value.strip().isascii() and value.strip().isdigit():
        return int(value.strip()[:18])  # 18 digits: a count, never a 4300-digit int() error
    return 0


def _reported_cost(data: dict[str, Any]) -> float | None:
    """The cost the server reported: ``cost_usd`` (InferRoute) or ``usage.cost`` (OpenRouter)."""
    usage = data.get("usage")
    cost = _cost(data.get("cost_usd"))
    if cost is None and isinstance(usage, dict):
        cost = _cost(usage.get("cost"))
    return cost


def _cost(value: Any) -> float | None:
    """A cost in USD, or None (unknown) for anything but a finite, non-negative number.

    NaN would switch a budget off (``NaN >= budget`` is never true), and the log stores it
    as null, so a replay would disagree with the live run. A negative cost would lower the
    spend. Unknown is the safe reading: with a budget set, it stops the run with ERROR.
    """
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    try:
        cost = float(value)
    except OverflowError:  # an integer too large for a float
        return None
    return cost if math.isfinite(cost) and cost >= 0 else None


def _routed_model(data: dict[str, Any]) -> str | None:
    """The model that answered. InferRoute names the one it picked in ``x_routing.model``."""
    routing = data.get("x_routing")
    routed = _text_or_none(routing.get("model")) if isinstance(routing, dict) else None
    return routed or _text_or_none(data.get("model")) or None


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
