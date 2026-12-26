"""Tests for the OpenAI-compatible provider (providers/openai_compat.py) and resolve() (providers/__init__.py).

The provider is the SDK's only door to a real model, so these tests pin down what that door must
get right: what goes on the wire, how a reply is read, which failures are retried and how long the
provider waits, how its HTTP client lives across event loops, and which server and key a model
string such as "groq/llama-3.3-70b-versatile" resolves to.

Nothing here touches the network or needs an API key:

* FakeServer (below) stands in for the server, behind httpx.MockTransport. It answers from a
  script and records every request, so a test can check exactly what was sent, and how often.
* sleep= records each retry wait instead of waiting, so retry tests take no time, and
  rng=random.Random(0) makes the random jitter identical on every run. clock= (a FakeClock)
  stands in for time itself, so deadlines of minutes are tested without waiting.
* The `offline` fixture covers providers the SDK builds itself (resolve() takes no transport=).
* sse() writes a streamed reply as the server-sent events a streaming server sends.

A test marked xfail(strict=True) documents a bug in src/: it fails today and its reason says why.
Once the bug is fixed the test passes, strict mode reports that, and the marker should go.

Async tests are marked one by one (pytest-asyncio strict mode): this module also has sync tests,
and a module-wide pytestmark would warn on each of them.
"""

from __future__ import annotations

import asyncio
import base64
import gc
import gzip
import importlib.util
import json
import logging
import math
import os
import random
import sys
import threading
import traceback
import tracemalloc
import urllib.parse
import warnings
import weakref
import zlib
from collections.abc import AsyncIterator, Awaitable, Callable
from datetime import UTC, datetime, timedelta
from email.utils import format_datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any, TypeVar

import httpcore
import httpcore._async.http11 as httpcore_http11
import httpx
import pytest

from meshloop import (
    Agent,
    JsonlJournal,
    ModelRequested,
    ModelResponded,
    Record,
    RunResult,
    StopReason,
    ToolFinished,
    tool,
)
from meshloop.errors import ConfigError, ProviderError
from meshloop.providers import (
    PRESETS,
    OpenAICompatible,
    Provider,
    StreamingProvider,
    openai_compat,
    resolve,
)
from meshloop.providers.openai_compat import parse_response, parse_retry_after, retry_rule
from meshloop.tools import Tool, ToolContext
from meshloop.types import (
    AssistantMessage,
    ModelRequest,
    ModelResponse,
    NamedToolChoice,
    Price,
    ProviderState,
    ReasoningDelta,
    ResponseFormat,
    SystemMessage,
    TextDelta,
    ToolCall,
    ToolCallDelta,
    ToolMessage,
    ToolSchema,
    Usage,
    UserMessage,
)
from tests.sdk.test_usage import INFERROUTE_CLAIM  # one claim, proven in both files

T = TypeVar("T")

URL = "http://llm.test/v1"
HELLO = ModelRequest(model="test-model", messages=(UserMessage(content="Say hello."),))
POSIX_ONLY = pytest.mark.skipif(sys.platform == "win32", reason="needs os.fork (POSIX only)")


# ---------------------------------------------------------------------------------------------
# Helpers: reply builders, a scripted server, and a provider wired to it
# ---------------------------------------------------------------------------------------------


def chat(
    content: str | None = "Hello",
    *,
    tool_calls: list[dict[str, Any]] | None = None,
    finish_reason: str | None = "stop",
    **top_level: Any,
) -> dict[str, Any]:
    """A chat-completions reply body; ``top_level`` adds or replaces fields such as usage."""
    message: dict[str, Any] = {"role": "assistant", "content": content}
    if tool_calls is not None:
        message["tool_calls"] = tool_calls
    return {
        "id": "chatcmpl-1",
        "object": "chat.completion",
        "model": "test-model",
        "choices": [{"index": 0, "message": message, "finish_reason": finish_reason}],
        **top_level,
    }


def ok(content: str | None = "Hello", **fields: Any) -> httpx.Response:
    """HTTP 200 with a chat-completions body."""
    return httpx.Response(200, json=chat(content, **fields))


def fail(status: int, *, retry_after: str | None = None) -> httpx.Response:
    """An HTTP error reply, with a Retry-After header when one is given."""
    headers = {} if retry_after is None else {"Retry-After": retry_after}
    return httpx.Response(
        status, headers=headers, json={"error": {"message": f"simulated {status}"}}
    )


def tool_call(
    arguments: str, *, id: str | None = "call_abc", name: str = "get_price"
) -> dict[str, Any]:
    """One entry of a reply's tool_calls list; id=None leaves the id out, as some servers do."""
    raw: dict[str, Any] = {"type": "function", "function": {"name": name, "arguments": arguments}}
    if id is not None:
        raw["id"] = id
    return raw


def parse(body: Any) -> ModelResponse:
    """What the provider makes of an HTTP 200 reply with this JSON body."""
    return parse_response(httpx.Response(200, json=body))


def parse_with(raw: str, **reply: Any) -> ModelResponse:
    """Like parse(chat(**reply)), but every string "RAW" in the reply is replaced by the JSON
    text ``raw``, written as is: NaN, a 400-digit number or a broken \\u escape, which json=
    refuses to write."""
    body = json.dumps(chat(**reply)).replace('"RAW"', raw)
    return parse_response(httpx.Response(200, content=body.encode()))


class FakeServer:
    """An OpenAI-compatible server in memory, reached through httpx.MockTransport.

    Each request takes the next step of the script: an httpx.Response to send back, an exception
    to raise instead of a reply (a refused connection, a timeout), or a function of the request
    that returns a reply. A request after the script ran out fails the test loudly.
    """

    def __init__(
        self, *steps: httpx.Response | Exception | Callable[[httpx.Request], httpx.Response]
    ) -> None:
        self.steps = list(steps)
        self.requests: list[httpx.Request] = []
        self.clients: list[httpx.AsyncClient] = []  # filled in by the `offline` fixture
        self.transport = httpx.MockTransport(self._handle)

    def add(self, *steps: httpx.Response | Exception) -> None:
        self.steps.extend(steps)

    @property
    def payloads(self) -> list[dict[str, Any]]:
        """The JSON body of every request, decoded."""
        return [json.loads(request.content) for request in self.requests]

    def _handle(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if not self.steps:
            raise AssertionError(
                f"request #{len(self.requests)} was not expected: the script is empty"
            )
        step = self.steps.pop(0)
        if isinstance(step, httpx.Response):
            return step
        if isinstance(step, Exception):
            raise step
        return step(request)


def make_provider(server: FakeServer, **options: Any) -> tuple[OpenAICompatible, list[float]]:
    """An OpenAICompatible that talks to ``server``, plus the list of every wait it asked for.

    Its sleep records the delay and returns at once, and rng=random.Random(0) makes the jitter
    repeatable. ``options`` override any constructor argument.
    """
    delays: list[float] = []

    async def record_sleep(seconds: float) -> None:
        delays.append(seconds)

    defaults: dict[str, Any] = {
        "base_url": URL,
        "transport": server.transport,
        "sleep": record_sleep,
        "rng": random.Random(0),
    }
    return OpenAICompatible(**(defaults | options)), delays


async def bounded(awaitable: Awaitable[T], seconds: float = 5.0) -> T:
    """Await with a deadline, so a bug that waits forever fails the test instead of hanging it."""
    async with asyncio.timeout(seconds):
        return await awaitable


class FakeClock:
    """A clock for clock=: time moves only when a test (or a fake server) moves it."""

    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


def sse(*events: dict[str, Any] | str, done: bool = True) -> bytes:
    """A streamed reply as server-sent events: each event a ``data:`` line and a blank line,
    then ``data: [DONE]``. A str event is sent as written (a comment, an ``event:`` line)."""
    lines = [e if isinstance(e, str) else f"data: {json.dumps(e)}\n\n" for e in events]
    return ("".join(lines) + ("data: [DONE]\n\n" if done else "")).encode()


def streamed(body: bytes | httpx.AsyncByteStream) -> httpx.Response:
    """HTTP 200 with an event-stream body."""
    headers = {"content-type": "text/event-stream"}
    if isinstance(body, bytes):
        return httpx.Response(200, headers=headers, content=body)
    return httpx.Response(200, headers=headers, stream=body)


def piece(**delta: Any) -> dict[str, Any]:
    """One chunk of a streamed reply, carrying ``delta``."""
    return {
        "object": "chat.completion.chunk",
        "model": "test-model",
        "choices": [{"index": 0, "delta": delta, "finish_reason": None}],
    }


def finish(reason: str = "stop") -> dict[str, Any]:
    return {"model": "test-model", "choices": [{"index": 0, "delta": {}, "finish_reason": reason}]}


class Pieces(httpx.AsyncByteStream):
    """A body sent in the given pieces, which then fails with ``then`` (a dropped
    connection, say). It records how many pieces were pulled and whether it was closed."""

    def __init__(self, *pieces: bytes, then: Exception | None = None) -> None:
        self.pieces = pieces
        self.then = then
        self.pulled = 0
        self.closed = False

    async def __aiter__(self) -> AsyncIterator[bytes]:
        for part in self.pieces:
            self.pulled += 1
            yield part
        if self.then is not None:
            raise self.then

    async def aclose(self) -> None:
        self.closed = True


async def collect(provider: OpenAICompatible, request: ModelRequest = HELLO) -> list[Any]:
    """Everything ``stream`` yields for ``request``: the pieces, then the response."""
    return [item async for item in provider.stream(request)]


@pytest.fixture
def offline(monkeypatch: pytest.MonkeyPatch) -> FakeServer:
    """Point every httpx.AsyncClient the SDK creates at a FakeServer, and record each client.

    resolve() builds OpenAICompatible without a transport=, so this is how a test sees what it
    would send. Counting clients also shows how the provider manages them across event loops.
    """
    server = FakeServer()
    real_client = httpx.AsyncClient

    def offline_client(**kwargs: Any) -> httpx.AsyncClient:
        client = real_client(**{**kwargs, "transport": server.transport})
        server.clients.append(client)
        return client

    monkeypatch.setattr(httpx, "AsyncClient", offline_client)
    return server


@pytest.fixture
def env(monkeypatch: pytest.MonkeyPatch) -> pytest.MonkeyPatch:
    """monkeypatch, after removing every variable resolve() reads, so a key in your shell cannot change a result."""
    for name, preset in PRESETS.items():
        if preset.key_env:
            monkeypatch.delenv(preset.key_env, raising=False)
        monkeypatch.delenv(f"MESHLOOP_{name.upper()}_BASE_URL", raising=False)
    return monkeypatch


# ---------------------------------------------------------------------------------------------
# 1. What goes on the wire
# ---------------------------------------------------------------------------------------------

# Tool-call arguments as a model might write them: odd spacing, odd key order, non-ASCII text.
ODD_ARGUMENTS = '{"item":"USB-C cable",  "qty": 3 , "note":"naïve ☃"}'

CONVERSATION = ModelRequest(
    model="llama-3.3-70b-versatile",
    messages=(
        SystemMessage(content="You are a shop assistant."),
        UserMessage(content="What do 3 USB-C cables cost?"),
        AssistantMessage(
            tool_calls=(ToolCall(id="call_1", name="get_price", arguments=ODD_ARGUMENTS),)
        ),
        ToolMessage(tool_call_id="call_1", content="4.0"),
    ),
    tools=(
        ToolSchema(
            name="get_price",
            description="Price of one unit of an item, in USD.",
            parameters={
                "type": "object",
                "properties": {"item": {"type": "string"}},
                "required": ["item"],
            },
        ),
    ),
    max_output_tokens=256,
    temperature=0.0,
)


@pytest.mark.asyncio
async def test_payload_is_exactly_the_chat_completions_body():
    """Every key of the request body, one by one: the server reads exactly this and nothing more."""
    server = FakeServer(ok())
    provider, _ = make_provider(server)

    await bounded(provider.complete(CONVERSATION))

    assert server.payloads == [
        {
            "model": "llama-3.3-70b-versatile",
            "messages": [
                {"role": "system", "content": "You are a shop assistant."},
                {"role": "user", "content": "What do 3 USB-C cables cost?"},
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {"name": "get_price", "arguments": ODD_ARGUMENTS},
                        }
                    ],
                },
                {"role": "tool", "tool_call_id": "call_1", "content": "4.0"},
            ],
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "get_price",
                        "description": "Price of one unit of an item, in USD.",
                        "parameters": {
                            "type": "object",
                            "properties": {"item": {"type": "string"}},
                            "required": ["item"],
                        },
                    },
                }
            ],
            "max_tokens": 256,
            "temperature": 0.0,
        }
    ]


@pytest.mark.asyncio
async def test_tool_call_arguments_are_sent_back_byte_for_byte():
    """The model's argument text is never re-encoded: one changed space would break the server's prompt cache."""
    server = FakeServer(ok())
    provider, _ = make_provider(server)

    await bounded(provider.complete(CONVERSATION))

    sent = server.payloads[0]["messages"][2]["tool_calls"][0]["function"]["arguments"]
    assert sent == ODD_ARGUMENTS
    assert sent != json.dumps(json.loads(ODD_ARGUMENTS))  # proof that a re-encode would differ


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("max_output_tokens", "temperature", "added"),
    [
        pytest.param(None, None, {}, id="neither"),
        pytest.param(512, None, {"max_tokens": 512}, id="max_tokens"),
        pytest.param(None, 0.0, {"temperature": 0.0}, id="temperature-0-is-a-real-setting"),
        pytest.param(512, 0.7, {"max_tokens": 512, "temperature": 0.7}, id="both"),
    ],
)
async def test_optional_fields_are_sent_only_when_set(
    max_output_tokens: int | None, temperature: float | None, added: dict[str, Any]
):
    """Unset options and an empty tool list are left out so the server uses its defaults; 0.0 still counts as set."""
    request = ModelRequest(
        model="test-model",
        messages=HELLO.messages,
        max_output_tokens=max_output_tokens,
        temperature=temperature,
    )
    server = FakeServer(ok())
    provider, _ = make_provider(server)

    await bounded(provider.complete(request))

    assert server.payloads[0] == {
        "model": "test-model",
        "messages": [{"role": "user", "content": "Say hello."}],
        **added,
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("base_url", ["http://llm.test/v1", "http://llm.test/v1/"])
async def test_every_call_is_a_post_to_chat_completions(base_url: str):
    """Requests go to <base_url>/chat/completions; a trailing slash in base_url does not make a double slash."""
    server = FakeServer(ok())
    provider, _ = make_provider(server, base_url=base_url)

    await bounded(provider.complete(HELLO))

    (request,) = server.requests
    assert request.method == "POST"
    assert str(request.url) == "http://llm.test/v1/chat/completions"


def test_whitespace_around_base_url_is_dropped():
    """A URL read from a file or a variable often ends in a line break; it would otherwise fail every call."""
    provider = OpenAICompatible(base_url="  http://llm.test/v1/ \r\n")

    assert provider.base_url == "http://llm.test/v1"


@pytest.mark.parametrize(
    "base_url",
    [
        pytest.param("", id="empty"),
        pytest.param("   ", id="blank"),
        pytest.param("localhost:8000/v1", id="no-scheme"),
        pytest.param("ftp://llm.test/v1", id="not-http"),
        pytest.param("http://", id="no-host"),
        pytest.param("http://[::1", id="broken-host"),
        pytest.param("http://llm.test:99999/v1", id="port-out-of-range"),
        pytest.param("http://llm.test/v1\nHost: other", id="line-break-inside"),
    ],
)
def test_a_base_url_no_request_can_reach_is_refused_up_front(base_url: str):
    """A URL that can never work is a ConfigError when the provider is made, with an example of a good one, not a failure on every call."""
    with pytest.raises(ConfigError, match="base_url") as info:
        OpenAICompatible(base_url=base_url)

    assert "http" in str(info.value)  # the message shows what a good URL looks like


@pytest.mark.asyncio
async def test_extra_body_adds_server_specific_fields():
    """extra_body= carries fields the SDK does not model, such as OpenRouter's provider routing."""
    server = FakeServer(ok())
    provider, _ = make_provider(server, extra_body={"provider": {"order": ["groq"]}})

    await bounded(provider.complete(HELLO))

    assert server.payloads[0]["provider"] == {"order": ["groq"]}
    assert server.payloads[0]["model"] == "test-model"


@pytest.mark.asyncio
async def test_connect_and_read_timeouts_are_separate():
    """A dead host fails within connect_timeout_s, while a slow model still gets the whole read_timeout_s."""
    server = FakeServer(ok())
    provider, _ = make_provider(server, connect_timeout_s=3.0, read_timeout_s=90.0)

    await bounded(provider.complete(HELLO))

    timeout = server.requests[0].extensions["timeout"]
    assert (timeout["connect"], timeout["read"]) == (3.0, 90.0)


PRICE_TOOL = ToolSchema(
    name="get_price",
    description="Price of one unit.",
    parameters={"type": "object", "properties": {"item": {"type": "string"}}},
)


@pytest.mark.asyncio
async def test_request_settings_go_on_the_wire_byte_for_byte():
    """tool_choice, parallel_tool_calls, response_format, reasoning_effort and metadata, in OpenAI's names and shapes: a server reads exactly these bytes, and the same request is the same bytes on every attempt."""
    request = ModelRequest(
        model="test-model",
        messages=HELLO.messages,
        tools=(PRICE_TOOL,),
        tool_choice=NamedToolChoice(name="get_price"),
        parallel_tool_calls=False,
        response_format=ResponseFormat(name="answer", json_schema={"type": "object"}),
        reasoning_effort="low",
        metadata={"team": "growth"},
    )
    server = FakeServer(ok())
    provider, _ = make_provider(server)

    await bounded(provider.complete(request))

    assert server.requests[0].content == (
        b'{"model":"test-model","messages":[{"role":"user","content":"Say hello."}],'
        b'"tools":[{"type":"function","function":{"name":"get_price",'
        b'"description":"Price of one unit.","parameters":{"type":"object",'
        b'"properties":{"item":{"type":"string"}}}}}],'
        b'"tool_choice":{"type":"function","function":{"name":"get_price"}},'
        b'"parallel_tool_calls":false,'
        b'"response_format":{"type":"json_schema","json_schema":{"name":"answer",'
        b'"schema":{"type":"object"},"strict":true}},'
        b'"reasoning_effort":"low","metadata":{"team":"growth"}}'
    )
    assert server.requests[0].headers.get_list("content-type") == ["application/json"]


@pytest.mark.asyncio
@pytest.mark.parametrize("choice", ["auto", "none", "required"])
async def test_a_tool_choice_word_is_sent_as_a_string(choice: Any):
    """'auto', 'none' and 'required' go as plain strings; only a named tool is an object."""
    request = ModelRequest(
        model="test-model", messages=HELLO.messages, tools=(PRICE_TOOL,), tool_choice=choice
    )
    server = FakeServer(ok())
    provider, _ = make_provider(server)

    await bounded(provider.complete(request))

    assert server.payloads[0]["tool_choice"] == choice
    assert "parallel_tool_calls" not in server.payloads[0]  # unset: the server's default


@pytest.mark.asyncio
async def test_tool_settings_without_tools_are_left_out():
    """OpenAI refuses tool_choice and parallel_tool_calls in a request without tools, so a turn without tools sends neither."""
    request = ModelRequest(
        model="test-model",
        messages=HELLO.messages,
        tool_choice="required",
        parallel_tool_calls=True,
    )
    server = FakeServer(ok())
    provider, _ = make_provider(server)

    await bounded(provider.complete(request))

    assert server.payloads[0] == {
        "model": "test-model",
        "messages": [{"role": "user", "content": "Say hello."}],
    }


AZURE = "https://res.openai.azure.com/openai/deployments/gpt4o?api-version=2024-10-21"


@pytest.mark.asyncio
async def test_a_query_in_base_url_stays_after_the_endpoint_path():
    """PROV-15: Azure's base_url ends in ?api-version=...; the endpoint path goes before the query, where it was glued onto the query's value before."""
    server = FakeServer(ok())
    provider, _ = make_provider(server, base_url=AZURE)

    await bounded(provider.complete(HELLO))

    assert str(server.requests[0].url) == (
        "https://res.openai.azure.com/openai/deployments/gpt4o/chat/completions"
        "?api-version=2024-10-21"
    )
    assert repr(provider) == (
        "OpenAICompatible(base_url='https://res.openai.azure.com/openai/deployments/gpt4o"
        "?api-version=***')"
    )  # a query can carry a key, so its values are never shown


def test_a_base_url_with_a_fragment_is_refused():
    """PROV-15: a fragment is never sent, so 'http://llm.test/v1#section' would quietly post somewhere else than it says."""
    with pytest.raises(ConfigError, match="fragment"):
        OpenAICompatible(base_url="http://llm.test/v1#section")


@pytest.mark.parametrize(
    "extra_body",
    [
        pytest.param({"x": object()}, id="not-json"),
        pytest.param({"top_k_floor": math.inf}, id="infinity"),
        pytest.param({"stream": True}, id="streaming-is-the-providers-choice"),
    ],
)
def test_extra_body_that_cannot_be_sent_is_refused_up_front(extra_body: dict[str, Any]):
    """PROV-8: extra_body goes into every request; one that can never be encoded (or would switch streaming on under complete()) is a ConfigError now, not a crash on every call."""
    with pytest.raises(ConfigError, match="extra_body"):
        OpenAICompatible(base_url=URL, extra_body=extra_body)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "schema",
    [
        pytest.param(
            ToolSchema(
                name="search",
                description="Search near a place.",
                parameters={"properties": {"radius": {"type": "number", "default": math.inf}}},
            ),
            id="an-infinite-default",
        ),
        pytest.param(
            ToolSchema(name="read", description="Read caf\udce9.txt.", parameters={}),
            id="a-lone-surrogate",
        ),
    ],
)
async def test_a_request_that_cannot_be_encoded_is_a_provider_error(schema: ToolSchema):
    """PROV-8: a tool schema JSON cannot carry ends the call with a ProviderError that is not retryable, and nothing is sent; it used to escape complete() as a ValueError and crash every run."""
    server = FakeServer()
    provider, _ = make_provider(server)
    request = ModelRequest(model="test-model", messages=HELLO.messages, tools=(schema,))

    with pytest.raises(ProviderError, match="cannot be sent as JSON") as info:
        await bounded(provider.complete(request))
    with pytest.raises(ProviderError, match="cannot be sent as JSON"):
        await bounded(collect(provider, request))

    assert (info.value.retryable, info.value.lost_attempts) == (False, 0)
    assert server.requests == []


def test_tls_settings_that_cannot_load_are_refused_up_front(monkeypatch: pytest.MonkeyPatch):
    """PROV-8: SSL_CERT_FILE pointing nowhere is a ConfigError when the provider is made (httpx 0.27 skipped it silently; 0.28 raised from every call)."""
    monkeypatch.setenv("SSL_CERT_FILE", "/nonexistent")

    with pytest.raises(ConfigError, match="SSL_CERT_FILE"):
        OpenAICompatible(base_url=URL)
    OpenAICompatible(base_url=URL, transport=httpx.MockTransport(lambda request: ok()))  # no TLS


def without_proxies(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "NO_PROXY"):
        monkeypatch.delenv(name, raising=False)
        monkeypatch.delenv(name.lower(), raising=False)


@pytest.mark.parametrize(
    "proxy",
    [
        pytest.param("ftp://user:PROXYPASS@proxy.test:21", id="unknown-scheme"),
        pytest.param(
            "socks5://user:PROXYPASS@proxy.test:1080",
            id="socks-without-socksio",
            marks=pytest.mark.skipif(
                importlib.util.find_spec("socksio") is not None,
                reason="socksio is installed, so httpx can use a SOCKS proxy",
            ),
        ),
        # httpx reads the last "@" as the end of the password; the mask stopped at the first
        pytest.param("ftp://user:pa@PROXYPASS@proxy.test:21", id="an-unencoded-at-sign"),
        pytest.param("http://user:pa/PROXYPASS@proxy.test:8080", id="an-unencoded-slash"),
        # an "@" inside a query value ended the mask there, and the rest of the value showed
        pytest.param("ftp://proxy.test:21/?token=abc@PROXYPASS", id="an-at-sign-in-the-query"),
        # a query value inside the stretch masked up to the last "@" (also in httpx's own
        # words, which quote the URL): masked one after the other, the rest of it showed
        pytest.param("ftp://proxy.test:21/?w=x&PROXYPASS@foo", id="a-query-inside-the-mask"),
    ],
)
def test_a_proxy_from_the_environment_that_cannot_work_is_refused_up_front(
    monkeypatch: pytest.MonkeyPatch, proxy: str
):
    """PROV-8: a proxy variable httpx cannot use is a ConfigError when the provider is made, which names the variable and never shows the proxy's password."""
    without_proxies(monkeypatch)
    monkeypatch.setenv("HTTPS_PROXY", proxy)

    with pytest.raises(ConfigError, match="HTTPS_PROXY") as info:
        OpenAICompatible(base_url=URL)
    assert "PROXYPASS" not in str(info.value)

    monkeypatch.setenv("NO_PROXY", "*")  # no proxy at all: nothing to refuse
    OpenAICompatible(base_url=URL)


# ---------------------------------------------------------------------------------------------
# 2. The API key: sent only when there is one, and never shown
# ---------------------------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("api_key", "authorization"),
    [
        pytest.param("sk-test-123", "Bearer sk-test-123", id="key"),
        pytest.param(None, None, id="no-key"),
        pytest.param("", None, id="empty-key"),
    ],
)
async def test_authorization_header_only_when_there_is_a_key(
    api_key: str | None, authorization: str | None
):
    """A key goes out as 'Authorization: Bearer <key>'; with none (a local vLLM or Ollama) there is no header."""
    server = FakeServer(ok())
    provider, _ = make_provider(server, api_key=api_key)

    await bounded(provider.complete(HELLO))

    assert server.requests[0].headers.get("authorization") == authorization


@pytest.mark.asyncio
async def test_extra_headers_are_sent_with_the_json_content_type():
    """headers= adds fixed headers to every call (OpenRouter reads HTTP-Referer and X-Title)."""
    server = FakeServer(ok())
    provider, _ = make_provider(
        server, headers={"HTTP-Referer": "https://example.test", "X-Title": "meshloop tests"}
    )

    await bounded(provider.complete(HELLO))

    headers = server.requests[0].headers
    assert headers["http-referer"] == "https://example.test"
    assert headers["x-title"] == "meshloop tests"
    assert headers["content-type"] == "application/json"


@pytest.mark.asyncio
@pytest.mark.parametrize("streaming", [False, True], ids=["complete", "stream"])
async def test_a_reply_is_asked_for_only_in_codings_the_provider_unpacks(
    monkeypatch: pytest.MonkeyPatch, streaming: bool
):
    """OPENAI R3 (b): httpx asks for every coding it can decode, br and zstd too once brotli or zstandard is installed, but the provider unpacks only gzip and deflate, with a bound (a zip bomb). Each request asks for those two alone, whatever httpx would ask for."""
    monkeypatch.setattr(httpx._client, "ACCEPT_ENCODING", "gzip, deflate, br, zstd")
    server = FakeServer(streamed(sse(piece(content="Hi"), finish())) if streaming else ok())
    provider, _ = make_provider(server)

    await bounded(collect(provider) if streaming else provider.complete(HELLO))

    assert server.requests[0].headers["accept-encoding"] == "gzip, deflate"


def test_repr_never_shows_the_key():
    """repr() and str() end up in logs and tracebacks, so they say where the provider points, never its key."""
    provider = OpenAICompatible(base_url=URL, api_key="sk-live-SECRET")

    assert "SECRET" not in repr(provider)
    assert "SECRET" not in str(provider)
    assert URL in repr(provider)


def like_h11(request: httpx.Request) -> httpx.Response:
    """What the real HTTP/1.1 layer (h11) does before sending: refuse a header value with a line
    break and quote the whole value in its error. Checked against httpx 0.28 with no network."""
    for _, value in request.headers.raw:
        if b"\n" in value or b"\r" in value:
            raise httpx.LocalProtocolError(f"Illegal header value {value!r}")
    return ok()


@pytest.mark.asyncio
async def test_whitespace_around_the_key_is_dropped():
    """A key read with open(...).read(), or from a .env file with Windows line endings, ends in a line break; only the key is sent."""
    server = FakeServer(like_h11)
    provider, _ = make_provider(server, api_key="  sk-live-SECRET\r\n")

    await bounded(provider.complete(HELLO))

    assert server.requests[0].headers["authorization"] == "Bearer sk-live-SECRET"


@pytest.mark.parametrize(
    "api_key",
    [
        pytest.param("sk-live SECRET", id="space"),
        pytest.param("sk-live\nSECRET", id="line-break"),
        pytest.param("sk-live\tSECRET", id="tab"),
        pytest.param("sk-live\x00SECRET", id="nul"),
        pytest.param("sk-live\x7fSECRET", id="delete"),
        pytest.param("sk-lïve-SECRET", id="non-ascii"),
    ],
)
def test_a_key_that_cannot_be_sent_is_refused_without_showing_it(api_key: str):
    """A key with whitespace or a control character inside can never go in a header: a ConfigError at once, which does not print the key."""
    with pytest.raises(ConfigError, match="API key") as info:
        OpenAICompatible(base_url=URL, api_key=api_key)

    assert "SECRET" not in str(info.value)


@pytest.mark.parametrize(
    "value",
    [pytest.param("sk-\nSECRET", id="line-break"), pytest.param("sk-ïSECRET", id="non-ascii")],
)
def test_a_header_that_cannot_be_sent_is_refused_without_showing_it(value: str):
    """headers= can carry a key too (Azure's api-key header), so a value that cannot be sent is refused by the header's name only."""
    with pytest.raises(ConfigError, match="api-key") as info:
        OpenAICompatible(base_url=URL, headers={"api-key": value})

    assert "SECRET" not in str(info.value)


# No other text in these tests has a Q, so any piece of the key that survives would show.
ECHOED_KEY = "sk-live-" + "Q" * 32


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "reply",
    [
        pytest.param(
            lambda: httpx.Response(
                401, json={"error": {"message": f"Incorrect API key provided: {ECHOED_KEY}"}}
            ),
            id="401-body",
        ),
        pytest.param(
            lambda: httpx.Response(200, json={"error": f"key {ECHOED_KEY} is over its quota"}),
            id="200-error-body",
        ),
        pytest.param(
            lambda: httpx.Response(200, text=f"<html>bad key {ECHOED_KEY}</html>"),
            id="200-not-json",
        ),
        pytest.param(
            lambda: httpx.Response(502, text=ECHOED_KEY * 50),  # long: the message gets cut
            id="key-where-the-message-is-cut",
        ),
        pytest.param(
            lambda: httpx.ConnectError(f"proxy refused 'Authorization: Bearer {ECHOED_KEY}'"),
            id="transport-error-quotes-the-header",
        ),
        pytest.param(
            lambda: httpx.DecodingError(f"bad body near {ECHOED_KEY}"), id="decoding-error"
        ),
    ],
)
@pytest.mark.proof("no error message of OpenAICompatible holds its API key")
async def test_a_key_the_server_echoes_back_is_redacted(
    reply: Callable[[], httpx.Response | Exception],
):
    """Error messages quote the server and httpx, and either may echo the key: every message leaves with the key as ***."""
    server = FakeServer(*[reply() for _ in range(3)])  # enough for the default 1 + 2 retries
    provider, _ = make_provider(server, api_key=ECHOED_KEY)

    with pytest.raises(ProviderError) as info:
        await bounded(provider.complete(HELLO))

    message = str(info.value)
    assert "Q" not in message
    assert "***" in message


def traceback_text(exc: BaseException) -> str:
    """The traceback a crash reporter records (Sentry; loguru with diagnose=True): every
    frame, with the repr of every local variable in it."""
    return "".join(traceback.TracebackException.from_exception(exc, capture_locals=True).format())


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "reply",
    [
        pytest.param(
            lambda: httpx.Response(
                401, json={"error": {"message": f"Incorrect API key provided: {ECHOED_KEY}"}}
            ),
            id="http-error",
        ),
        pytest.param(
            lambda: httpx.Response(200, json={"error": {"message": f"key {ECHOED_KEY} is out"}}),
            id="200-error-body",
        ),
        pytest.param(
            lambda: httpx.ConnectError(f"proxy refused 'Authorization: Bearer {ECHOED_KEY}'"),
            id="transport-error",
        ),
        pytest.param(
            lambda: streamed(sse({"error": {"message": f"bad key {ECHOED_KEY}"}})),
            id="error-in-a-stream",
        ),
    ],
)
@pytest.mark.proof("no error message of OpenAICompatible holds its API key")
async def test_no_frame_of_the_traceback_holds_the_key(
    reply: Callable[[], httpx.Response | Exception],
):
    """PROV-9: a traceback with locals shows every frame's variables. The key is redacted where each failure is made, so the raw message is in no frame, of complete() or of stream()."""
    for call in (lambda p: p.complete(HELLO), lambda p: collect(p)):
        server = FakeServer(*[reply() for _ in range(3)])
        provider, _ = make_provider(server, api_key=ECHOED_KEY)

        with pytest.raises(ProviderError) as info:
            await bounded(call(provider))

        text = traceback_text(info.value)
        assert "QQQQ" not in text
        assert "***" in text


@pytest.mark.asyncio
async def test_credentials_in_base_url_go_in_basic_auth_and_are_never_shown(
    caplog: pytest.LogCaptureFixture,
):
    """PROV-10: 'http://user:PASSWORD123@host/v1' sends HTTP Basic auth to the URL without them; the password is in no repr, error, ConfigError or httpx log line."""
    server = FakeServer(httpx.Response(500, text="boom"))
    provider, _ = make_provider(
        server, base_url="http://user:PASSWORD123@llm.test/v1", max_retries=0
    )

    with caplog.at_level(logging.INFO, logger="httpx"), pytest.raises(ProviderError) as info:
        await bounded(provider.complete(HELLO))

    (request,) = server.requests
    assert str(request.url) == "http://llm.test/v1/chat/completions"
    expected = "Basic " + base64.b64encode(b"user:PASSWORD123").decode()
    assert request.headers.get_list("authorization") == [expected]
    assert any(record.name == "httpx" for record in caplog.records)  # httpx did log the call
    with pytest.raises(ConfigError) as refused:
        OpenAICompatible(base_url="http://user:PASSWORD123@llm.test:99999/v1")
    for shown in (repr(provider), str(info.value), caplog.text, str(refused.value)):
        assert "PASSWORD123" not in shown


def test_credentials_in_base_url_and_an_api_key_are_refused():
    """PROV-10: both go in the Authorization header and only one can; httpx used to let the URL's silently replace the key."""
    with pytest.raises(ConfigError, match="api_key"):
        OpenAICompatible(base_url="http://user:PASSWORD123@llm.test/v1", api_key="sk-test")


@pytest.mark.asyncio
async def test_a_key_in_the_query_reaches_the_server_and_is_never_shown():
    """PROV-10: a server that takes its key in the query (?key=...) gets it on every call, while repr and errors show the value as ***."""
    server = FakeServer(httpx.Response(403, text="key QUERYSECRET1 is not allowed"))
    provider, _ = make_provider(
        server, base_url="http://llm.test/v1?key=QUERYSECRET1", max_retries=0
    )

    with pytest.raises(ProviderError) as info:
        await bounded(provider.complete(HELLO))

    assert str(server.requests[0].url) == "http://llm.test/v1/chat/completions?key=QUERYSECRET1"
    assert "QUERYSECRET1" not in repr(provider)
    assert "QUERYSECRET1" not in str(info.value)


HEADER_KEY = "az-" + "B" * 24


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "headers",
    [
        pytest.param({"api-key": HEADER_KEY}, id="azure-api-key"),
        pytest.param({"Authorization": f"Bearer {HEADER_KEY}"}, id="authorization-in-headers"),
        pytest.param({"x-api-key": HEADER_KEY}, id="gateway-x-api-key"),
    ],
)
@pytest.mark.proof("no error message of OpenAICompatible holds its API key")
async def test_a_key_sent_in_headers_is_redacted_too(headers: dict[str, str]):
    """PROV-11: keys also go out through headers= (Azure's api-key, a gateway's x-api-key, a ready-made Authorization); a server that echoes one gets *** in the error, as for api_key=."""
    server = FakeServer(httpx.Response(401, text=f"Access denied for key {HEADER_KEY}"))
    provider, _ = make_provider(server, headers=headers, max_retries=0)

    with pytest.raises(ProviderError) as info:
        await bounded(provider.complete(HELLO))

    assert "BBBB" not in str(info.value)
    assert str(info.value).endswith("Access denied for key ***")


@pytest.mark.asyncio
async def test_exactly_one_authorization_header_is_sent():
    """PROV-16: header names ignore case, so headers={'authorization': ...} next to api_key= sent two; that is refused, and headers= alone sends exactly one."""
    with pytest.raises(ConfigError, match="Authorization"):
        OpenAICompatible(
            base_url=URL, api_key="sk-from-arg", headers={"authorization": "Bearer from-headers"}
        )
    server = FakeServer(ok())
    provider, _ = make_provider(
        server, headers={"authorization": "Bearer from-headers", "Content-Type": "text/plain"}
    )

    await bounded(provider.complete(HELLO))

    sent = server.requests[0].headers
    assert sent.get_list("authorization") == ["Bearer from-headers"]
    assert sent.get_list("content-type") == ["application/json"]  # the body is JSON, always


@pytest.mark.parametrize(
    ("headers", "says"),
    [
        pytest.param({"X-Title": "a", "x-title": "b"}, "X-Title", id="the-same-name-twice"),
        pytest.param({"X Title": "a"}, "header name", id="a-name-with-a-space"),
    ],
)
def test_headers_that_cannot_be_sent_as_given_are_refused(headers: dict[str, str], says: str):
    """PROV-16: two spellings of one header would both go out, and a name with a space never can; either is a ConfigError up front."""
    with pytest.raises(ConfigError, match=says):
        OpenAICompatible(base_url=URL, headers=headers)


BASE64_KEY = "Zk9vYmFy/K3x+Q2lm9TzLw1Rb0Ua=="


def runs_of(text: str, length: int = 10) -> set[str]:
    """Every run of ``length`` characters in ``text``."""
    return {text[i : i + length] for i in range(len(text) - length + 1)}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "echo",
    [
        pytest.param(BASE64_KEY.replace("/", "\\/"), id="php-escapes-the-slash"),
        pytest.param(BASE64_KEY.replace("+", "\\u002B"), id="dotnet-escapes-the-plus"),
        pytest.param(
            BASE64_KEY.replace("+", "\\u002b").replace("/", "\\u002F"), id="hex-in-either-case"
        ),
        pytest.param(urllib.parse.quote(BASE64_KEY, safe=""), id="percent-encoded"),
    ],
)
@pytest.mark.proof("no error message of OpenAICompatible holds its API key")
async def test_an_escaped_echo_of_the_key_is_redacted(echo: str):
    """PROV-17: a PHP or .NET gateway JSON-escapes the key it echoes (\\/, \\u002B) and a proxy may percent-encode it; no 10-character run of the key, or of its echo, survives."""
    body = '{"error":{"message":"Invalid API key: ' + echo + '"}}'
    server = FakeServer(httpx.Response(401, text=body))
    provider, _ = make_provider(server, api_key=BASE64_KEY, max_retries=0)

    with pytest.raises(ProviderError) as info:
        await bounded(provider.complete(HELLO))

    message = str(info.value)
    assert "Invalid API key: ***" in message
    assert not (runs_of(BASE64_KEY) | runs_of(echo)) & runs_of(message)


@pytest.mark.asyncio
async def test_a_key_with_a_backslash_is_redacted_from_a_200_error_body():
    """PROV-17: a 200 error body was shown with repr(), which doubles a backslash, so a key with one slipped past redaction; it is shown as JSON now, and redacted."""
    key = "sk-abc\\def0123456789"
    server = FakeServer(httpx.Response(200, json={"error": {"message": f"bad key {key}"}}))
    provider, _ = make_provider(server, api_key=key, max_retries=0)

    with pytest.raises(ProviderError) as info:
        await bounded(provider.complete(HELLO))

    message = str(info.value)
    assert "bad key ***" in message
    assert not runs_of(key) & runs_of(message)


@pytest.mark.asyncio
async def test_a_200_error_body_is_shown_as_json_so_each_echo_of_the_key_is_caught():
    """PROV-17: repr() writes Python, not JSON: it escapes a quote as \\' (an escape no echo form covers) and writes None for null. A key with both kinds of quote then slipped past redaction; written as JSON, it is caught."""
    key = 'sk-it\'s-"quoted"-0123456789'
    body = {"error": {"message": f"bad key {key}", "param": None}}
    server = FakeServer(httpx.Response(200, json=body))
    provider, _ = make_provider(server, api_key=key, max_retries=0)

    with pytest.raises(ProviderError) as info:
        await bounded(provider.complete(HELLO))

    assert (
        str(info.value) == 'provider returned an error: {"message": "bad key ***", "param": null}'
    )


@pytest.mark.asyncio
async def test_a_server_that_echoes_the_url_password_or_its_basic_token_gets_them_redacted():
    """PROV-10: credentials from base_url go out as HTTP Basic auth, and a server or a proxy may quote the password or the header it got. Both are secrets, as the key is."""
    token = base64.b64encode(b"user:PASSWORD123").decode()
    server = FakeServer(httpx.Response(401, text=f"bad password PASSWORD123; got 'Basic {token}'"))
    provider, _ = make_provider(
        server, base_url="http://user:PASSWORD123@llm.test/v1", max_retries=0
    )

    with pytest.raises(ProviderError) as info:
        await bounded(provider.complete(HELLO))

    assert str(info.value).endswith("bad password ***; got 'Basic ***'")


@pytest.mark.asyncio
async def test_a_secret_that_holds_another_is_redacted_whole():
    """PROV-11: secrets are replaced longest first. Shortest first, an api_key that is the start of a gateway's key would turn 'sk-abcdefgh-XYZ987654' into '***-XYZ987654', showing the rest of the longer one."""
    gateway_key = "sk-abcdefgh-XYZ987654"
    server = FakeServer(httpx.Response(401, text=f"denied {gateway_key}"))
    provider, _ = make_provider(
        server, api_key="sk-abcdefgh", headers={"x-api-key": gateway_key}, max_retries=0
    )

    with pytest.raises(ProviderError) as info:
        await bounded(provider.complete(HELLO))

    assert str(info.value).endswith("denied ***")


@pytest.mark.asyncio
async def test_a_key_that_straddles_the_cut_is_redacted_before_the_message_is_cut():
    """PROV-11: a message is cut at 600 characters. Cut first, a key that straddles the cut left its first 20 characters, which no longer match the whole key; redacted first, it is *** and the message is short enough to keep its end."""
    start = "HTTP 502 from http://llm.test/v1: "
    padding = "x" * (600 - len(start) - 20)  # the key starts 20 characters before the cut
    server = FakeServer(httpx.Response(502, text=padding + ECHOED_KEY + " and more"))
    provider, _ = make_provider(server, api_key=ECHOED_KEY, max_retries=0)

    with pytest.raises(ProviderError) as info:
        await bounded(provider.complete(HELLO))

    assert str(info.value) == start + padding + "*** and more"


@pytest.mark.parametrize(
    "base_url",
    [
        pytest.param("http://user:p@ssw0rd@llm.test:99999/v1", id="an-at-sign"),
        pytest.param("http://user:pa/ssw0rd@llm.test/v1", id="a-slash"),
        pytest.param("http://user:pa ssw0rd@llm.test:99999/v1", id="a-space"),
        pytest.param("user:p@ssw0rd@llm.test/v1", id="no-scheme"),  # read as scheme 'user'
        # '?w=x' reads as a query value inside the password: two masks, one inside the
        # other, showed the password's rest between them unless they are merged
        pytest.param("http://user:p?w=x&ssw0rd@llm.test/v1", id="a-query-inside-it"),
    ],
)
def test_a_password_that_is_not_percent_encoded_is_never_shown(base_url: str):
    """PROV-10: httpx reads the last '@' as the end of a password, but the mask stopped at the first, so 'p@ssw0rd' showed as '***@ssw0rd'; without '//' nothing was masked. With a '/' in it httpx cannot parse the URL, and its own words quote a piece ("Invalid port: 'pa'"). The URL is masked up to its last '@', and httpx's words give way to what to fix."""
    with pytest.raises(ConfigError, match="base_url") as info:
        OpenAICompatible(base_url=base_url)

    message = str(info.value)
    assert "***@llm.test" in message
    assert "ssw0rd" not in message
    assert "'pa'" not in message


@pytest.mark.parametrize(
    "base_url",
    [
        pytest.param("http://llm.test/v1?key=abc@SECRETTAIL#top", id="refused-for-a-fragment"),
        pytest.param("http://llm.test:99999/v1?key=abc@SECRETTAIL", id="refused-for-its-port"),
    ],
)
def test_a_query_value_that_holds_an_at_sign_is_never_shown(base_url: str):
    """OPENAI R2: the mask of a URL that may hold credentials ends at its last '@', and the query values were masked after that. With the '@' inside a query value, the start of the value went into the first mask and its rest showed: 'http://***@SECRETTAIL#top'. Both are now found in the URL as given."""
    with pytest.raises(ConfigError, match="base_url") as info:
        OpenAICompatible(base_url=base_url)

    assert "SECRETTAIL" not in str(info.value)


@pytest.mark.asyncio
async def test_a_query_value_too_short_to_be_a_key_is_not_redacted_from_every_word():
    """A query value under 8 characters (the rule for headers too) is no real key, and redacting it blanked out every word that held it: '?key=ab' turned 'abc' into '***c'. The URL in the message still shows every query value as ***."""
    server = FakeServer(httpx.Response(403, text="key ab rejected; also abc"))
    provider, _ = make_provider(server, base_url="http://llm.test/v1?key=ab", max_retries=0)

    with pytest.raises(ProviderError) as info:
        await bounded(provider.complete(HELLO))

    assert str(info.value) == "HTTP 403 from http://llm.test/v1?key=***: key ab rejected; also abc"


# ---------------------------------------------------------------------------------------------
# 3. Reading a reply
# ---------------------------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_a_text_reply_becomes_an_assistant_message():
    """A plain answer comes back as content with no tool calls, with the server's finish_reason and model."""
    server = FakeServer(ok("Hello there!"))
    provider, _ = make_provider(server)

    response = await bounded(provider.complete(HELLO))

    assert response.message == AssistantMessage(content="Hello there!")
    assert (response.finish_reason, response.model) == ("stop", "test-model")


def test_tool_calls_keep_their_order_and_exact_argument_text():
    """Parallel calls come back in the server's order, their argument text untouched (it is resent next turn)."""
    response = parse(
        chat(
            None,
            finish_reason="tool_calls",
            tool_calls=[
                tool_call('{"item":  "cable"}', id="call_a"),
                tool_call('{"item":"plug"}', id="call_b"),
            ],
        )
    )

    assert response.message.content is None
    assert response.message.tool_calls == (
        ToolCall(id="call_a", name="get_price", arguments='{"item":  "cable"}'),
        ToolCall(id="call_b", name="get_price", arguments='{"item":"plug"}'),
    )


def test_arguments_sent_as_an_object_become_json_text():
    """Some servers send arguments as a JSON object, not a string; it becomes JSON text with the same content."""
    raw = {
        "id": "call_a",
        "type": "function",
        "function": {"name": "get_weather", "arguments": {"city": "Zürich", "days": 3}},
    }

    (call,) = parse(chat(None, tool_calls=[raw])).message.tool_calls

    assert call.name == "get_weather"
    assert isinstance(call.arguments, str)
    assert json.loads(call.arguments) == {"city": "Zürich", "days": 3}


@pytest.mark.parametrize(
    "id_field",
    [
        pytest.param({}, id="no-id"),
        pytest.param({"id": None}, id="null"),
        pytest.param({"id": ""}, id="empty"),
        pytest.param({"id": 7}, id="a-number"),
    ],
)
def test_a_tool_call_without_an_id_is_still_read(id_field: dict[str, Any]):
    """Some servers send no usable call id; the call is kept with id "", which the agent renames call_<turn>_<index> (section 8)."""
    raw = tool_call('{"item": "cable"}', id=None) | id_field

    (call,) = parse(chat(None, tool_calls=[raw])).message.tool_calls

    assert call == ToolCall(id="", name="get_price", arguments='{"item": "cable"}')


@pytest.mark.parametrize("finish_reason", ["stop", "tool_calls", "length", "content_filter", None])
def test_finish_reason_arrives_unchanged(finish_reason: str | None):
    """The agent maps 'length' to max_tokens and 'content_filter' to a stop of its own, so the value must pass through as sent."""
    assert parse(chat("Hi", finish_reason=finish_reason)).finish_reason == finish_reason


@pytest.mark.parametrize(
    "finish_reason",
    [
        pytest.param(1, id="a-number"),
        pytest.param(True, id="a-boolean"),
        pytest.param(["stop"], id="an-array"),
        pytest.param({"type": "stop"}, id="an-object"),
    ],
)
def test_a_finish_reason_that_is_not_a_string_is_read_as_none(finish_reason: Any):
    """Was a pydantic ValidationError that crashed the run. Read as None, the reply is judged by its content."""
    response = parse(chat("Hi", finish_reason=finish_reason))

    assert (response.finish_reason, response.message.content) == (None, "Hi")


@pytest.mark.parametrize(
    ("usage", "expected"),
    [
        pytest.param(
            {
                "prompt_tokens": 1200,
                "completion_tokens": 50,
                "prompt_tokens_details": {"cached_tokens": 1024},
            },
            Usage(input_tokens=1200, output_tokens=50, cache_read_tokens=1024),
            id="openai-prompt_tokens_details.cached_tokens",
        ),
        pytest.param(
            {
                "prompt_tokens": 1200,
                "completion_tokens": 50,
                "prompt_cache_hit_tokens": 1024,
                "prompt_cache_miss_tokens": 176,
            },
            Usage(input_tokens=1200, output_tokens=50, cache_read_tokens=1024),
            id="deepseek-prompt_cache_hit_tokens",
        ),
        pytest.param(
            {
                "prompt_tokens": 3000,
                "completion_tokens": 50,
                "prompt_tokens_details": {"cached_tokens": 1024, "cache_write_tokens": 1500},
            },
            Usage(
                input_tokens=3000, output_tokens=50, cache_read_tokens=1024, cache_write_tokens=1500
            ),
            id="openrouter-prompt_tokens_details.cache_write_tokens",
        ),
        pytest.param(
            {"prompt_tokens": 1200, "completion_tokens": 50, "prompt_tokens_details": None},
            Usage(input_tokens=1200, output_tokens=50, cache_read_tokens=0),
            id="details-null-as-vllm-and-the-anthropic-compat-endpoint-send",
        ),
        pytest.param(
            {"prompt_tokens": 1200, "completion_tokens": 50, "prompt_tokens_details": {}},
            Usage(input_tokens=1200, output_tokens=50),
            id="anthropic-compat-endpoint-empty-details",
        ),
        pytest.param(
            {
                "prompt_tokens": 600,
                "completion_tokens": 50,
                "prompt_tokens_details": {"cached_tokens": 2000},
            },
            Usage(input_tokens=2600, output_tokens=50, cache_read_tokens=2000),
            id="gateway-counting-the-cache-apart-from-prompt_tokens",
        ),
        pytest.param(
            {
                "prompt_tokens": 600,
                "completion_tokens": 50,
                "prompt_tokens_details": {"cached_tokens": 2000, "cache_write_tokens": 400},
            },
            Usage(
                input_tokens=3000, output_tokens=50, cache_read_tokens=2000, cache_write_tokens=400
            ),
            id="gateway-counting-reads-and-writes-apart",
        ),
        pytest.param(
            {"prompt_tokens": 1200, "completion_tokens": 50},
            Usage(input_tokens=1200, output_tokens=50, cache_read_tokens=0),
            id="no-cache-information",
        ),
        pytest.param(
            {"prompt_tokens": 1200, "completion_tokens": 50, "prompt_tokens_details": "lots"},
            Usage(input_tokens=1200, output_tokens=50),
            id="details-that-are-not-an-object",
        ),
        pytest.param(
            {
                "prompt_tokens": 1200,
                "completion_tokens": 50,
                "prompt_tokens_details": {"cached_tokens": "lots"},
            },
            Usage(input_tokens=1200, output_tokens=50),
            id="a-cache-count-that-is-not-a-count-is-0",
        ),
        pytest.param(None, None, id="no-usage-at-all-is-unknown"),
        pytest.param("lots", None, id="usage-that-is-not-an-object-is-unknown"),
    ],
)
def test_usage_is_read_in_every_dialect(usage: Any, expected: Usage | None):
    """Token counts, including the cached part, drive cost and the cache report, whichever field a server uses (ADR 0001: inclusive). No counts at all is unknown (None), never zero."""
    assert parse(chat("Hi", usage=usage)).usage == expected


@pytest.mark.parametrize(
    "count",
    [
        pytest.param('"lots"', id="text"),
        pytest.param('"n/a"', id="n/a"),
        pytest.param("true", id="a-boolean"),
        pytest.param("-5", id="negative"),
        pytest.param("1.5", id="a-fraction"),
        pytest.param("null", id="null"),
    ],
)
@pytest.mark.parametrize("field", ["prompt_tokens", "completion_tokens"])
def test_a_token_count_that_is_not_a_count_makes_usage_unknown(count: str, field: str):
    """PROV-2: a junk count was read as 0, which priced the call at $0 and let a budget run on. Now usage is None (unknown), and the reply itself still arrives."""
    response = parse_with(
        count, usage={"prompt_tokens": 7, "completion_tokens": 3} | {field: "RAW"}
    )

    assert response.usage is None
    assert response.message.content == "Hello"


@pytest.mark.parametrize(
    ("count", "read_as"),
    [
        pytest.param('"1200"', 1200, id="digits-as-text-are-a-count"),
        pytest.param("1200.0", 1200, id="a-whole-float-is-a-count"),
        pytest.param('"' + "9" * 5000 + '"', 10**18 - 1, id="5000-digit-text-is-cut-to-18"),
        pytest.param("1" + "0" * 400, 10**18 - 1, id="400-digit-number-is-capped"),
    ],
)
def test_a_count_in_another_form_is_read_and_an_absurd_one_is_capped(count: str, read_as: int):
    """A count sent as text or as a whole float is still a count; an absurd one is capped, so it cannot overflow a cost later."""
    usage = parse_with(count, usage={"prompt_tokens": "RAW", "completion_tokens": "RAW"}).usage

    assert usage is not None
    assert (usage.input_tokens, usage.output_tokens) == (read_as, read_as)


@pytest.mark.parametrize(
    ("usage", "expected"),
    [
        pytest.param(
            {"prompt_tokens": 758, "completion_tokens": 102, "total_tokens": 1725},
            Usage(input_tokens=758, output_tokens=967),
            id="gemini-counts-thinking-only-in-the-total",
        ),
        pytest.param(
            {"prompt_tokens": 100, "completion_tokens": 50, "total_tokens": 150},
            Usage(input_tokens=100, output_tokens=50),
            id="openai-the-total-adds-up",
        ),
        pytest.param(
            {
                "prompt_tokens": 100,
                "completion_tokens": 1,
                "total_tokens": 101,
                "prompt_tokens_details": {"cached_tokens": 2000, "cache_write_tokens": 500},
            },
            Usage(
                input_tokens=2600, output_tokens=1, cache_read_tokens=2000, cache_write_tokens=500
            ),
            id="exclusive-gateway-a-smaller-total-changes-nothing",
        ),
        pytest.param(
            {"prompt_tokens": 100, "completion_tokens": 50, "total_tokens": "lots"},
            Usage(input_tokens=100, output_tokens=50),
            id="a-total-that-is-not-a-count-is-ignored",
        ),
    ],
)
def test_tokens_counted_only_in_the_total_are_output(usage: dict[str, Any], expected: Usage):
    """PROV-22: Gemini leaves thinking out of completion_tokens but counts it in total_tokens, and bills it as output; without the difference a priced call cost about a fifth of its bill."""
    assert parse(chat("Hi", usage=usage)).usage == expected


@pytest.mark.parametrize(
    ("fields", "expected"),
    [
        pytest.param({"cost_usd": 0.00042}, 0.00042, id="inferroute-top-level-cost_usd"),
        pytest.param(
            {"usage": {"prompt_tokens": 10, "completion_tokens": 5, "cost": 0.0003}},
            0.0003,
            id="openrouter-usage.cost",
        ),
        pytest.param({"cost_usd": 0}, 0.0, id="a-free-model-costs-0-not-unknown"),
        pytest.param({}, None, id="no-cost-reported-is-unknown"),
    ],
)
def test_reported_cost_is_used_as_is(fields: dict[str, Any], expected: float | None):
    """A cost the server reports is taken as is; None means unknown, which a budget_usd run must treat as an error."""
    assert parse(chat("Hi", **fields)).cost_usd == expected


@pytest.mark.parametrize(
    "cost",
    [
        pytest.param("NaN", id="NaN"),
        pytest.param("Infinity", id="Infinity"),
        pytest.param("-Infinity", id="minus-Infinity"),
        pytest.param("-0.01", id="negative"),
        pytest.param("true", id="a-boolean"),
        pytest.param('"0.001"', id="text"),
        pytest.param("1" + "0" * 400, id="too-large-for-a-float"),
    ],
)
@pytest.mark.parametrize(
    "where",
    [
        pytest.param({"cost_usd": "RAW"}, id="cost_usd"),
        pytest.param({"usage": {"prompt_tokens": 10, "cost": "RAW"}}, id="usage.cost"),
    ],
)
def test_a_cost_that_is_not_a_real_amount_is_unknown(cost: str, where: dict[str, Any]):
    """NaN would switch the budget off (NaN >= budget is never true) and a negative cost would lower the spend, so each is unknown (None)."""
    assert parse_with(cost, **where).cost_usd is None


BYOK = {"prompt_tokens": 1000, "completion_tokens": 100, "is_byok": True}


@pytest.mark.parametrize(
    ("usage", "expected"),
    [
        pytest.param(
            BYOK | {"cost": 0, "cost_details": {"upstream_inference_cost": 0.39}},
            0.39,
            id="byok-the-fee-is-waived-the-provider-bills-0.39",
        ),
        pytest.param(
            BYOK | {"cost": 0.95, "cost_details": {"upstream_inference_cost": 19}},
            19.95,
            id="openrouters-documented-example",
        ),
        pytest.param(
            BYOK | {"cost": 0, "cost_details": {"upstream_inference_cost": None}},
            None,
            id="byok-without-an-upstream-cost-is-unknown",
        ),
        pytest.param(
            BYOK
            | {"is_byok": False, "cost": 0.0003, "cost_details": {"upstream_inference_cost": None}},
            0.0003,
            id="not-byok-is-the-cost-alone",
        ),
        pytest.param(
            {"prompt_tokens": 1000, "completion_tokens": 100, "cost": 0.0003},
            0.0003,
            id="no-byok-flag-is-the-cost-alone",
        ),
    ],
)
def test_a_byok_reply_counts_the_providers_own_bill(usage: dict[str, Any], expected: float | None):
    """PROV-3: with OpenRouter BYOK, usage.cost is only OpenRouter's fee (often $0); the provider's bill is cost_details.upstream_inference_cost, and the budget must see both."""
    cost = parse(chat("Hi", usage=usage)).cost_usd

    assert cost == (None if expected is None else pytest.approx(expected))


def test_an_unusable_cost_usd_falls_back_to_usage_cost():
    """A gateway that sends both: when cost_usd is not a real amount, usage.cost still counts."""
    response = parse_with("NaN", cost_usd="RAW", usage={"prompt_tokens": 10, "cost": 0.0003})

    assert response.cost_usd == 0.0003


def test_a_broken_unicode_escape_in_a_reply_is_made_safe():
    """Half of a UTF-16 pair (a broken \\u escape) fits in a str but not in UTF-8, so it would crash the next request or the log write. Every text field gets a visible escape instead."""
    broken = '"caf\\ud800"'  # JSON text: the escape of a lone surrogate
    call = {"id": "RAW", "type": "function", "function": {"name": "RAW", "arguments": "RAW"}}

    response = parse_with(
        broken, content="RAW", finish_reason="RAW", model="RAW", tool_calls=[call]
    )

    (read,) = response.message.tool_calls
    texts = [response.message.content, response.finish_reason, response.model]
    texts += [read.id, read.name, read.arguments]
    assert texts == ["caf\\ud800"] * 6  # plain ASCII: a backslash, then "ud800"


@pytest.mark.parametrize(
    ("fields", "expected"),
    [
        pytest.param(
            {"model": "gpt-4o-mini-2024-07-18"}, "gpt-4o-mini-2024-07-18", id="top-level-model"
        ),
        pytest.param(
            {"model": "auto", "x_routing": {"model": "llama-3.1-8b-instant"}},
            "llama-3.1-8b-instant",
            id="inferroute-x_routing.model-wins",
        ),
        pytest.param({"model": None}, None, id="no-model"),
    ],
)
def test_the_model_that_actually_answered_is_recorded(fields: dict[str, Any], expected: str | None):
    """InferRoute picks a model per request and names it in x_routing.model; that is the one to price and log."""
    assert parse(chat("Hi", **fields)).model == expected


MAGISTRAL = {
    "choices": [
        {
            "message": {
                "role": "assistant",
                "content": [
                    {
                        "type": "thinking",
                        "thinking": [{"type": "text", "text": "France's capital: Paris."}],
                    },
                    {"type": "text", "text": "Paris."},
                ],
            },
            "finish_reason": "stop",
        }
    ]
}


def test_content_sent_as_typed_parts_is_only_its_text():
    """PROV-12: Magistral sends its reasoning in a thinking part and the answer in a text part; the answer was a JSON dump of both, which every later turn resent as the assistant's words."""
    assert parse(MAGISTRAL).message.content == "Paris."


@pytest.mark.parametrize(
    ("content", "text", "refusal"),
    [
        pytest.param(
            [{"type": "text", "text": "Par"}, "is."], "Paris.", None, id="plain-strings-are-text"
        ),
        pytest.param([{"type": "output_text", "text": "Paris."}], "Paris.", None, id="output_text"),
        pytest.param(
            [{"type": "refusal", "refusal": "I can't help with that."}],
            None,
            "I can't help with that.",
            id="a-refusal-part-alone-is-the-refusal",
        ),
        pytest.param(
            [{"type": "text", "text": "Here."}, {"type": "refusal", "refusal": "no"}],
            "Here.",
            None,
            id="text-beats-a-refusal-part",
        ),
        pytest.param(
            [{"type": "thinking", "thinking": "hmm"}], None, None, id="only-thinking-is-no-text"
        ),
        pytest.param(
            [{"type": "image_url", "image_url": {}}], None, None, id="unknown-parts-are-dropped"
        ),
    ],
)
def test_text_parts_are_the_answer(content: list[Any], text: str | None, refusal: str | None):
    """PROV-12: only text parts are the answer; a refusal part says why there is none, when nothing else is left."""
    response = parse(
        chat(None) | {"choices": [{"message": {"content": content}, "finish_reason": "stop"}]}
    )

    assert (response.message.content, response.message.refusal) == (text, refusal)
    assert response.finish_reason == ("refusal" if refusal else "stop")


def test_a_refusal_is_its_own_field_and_finish_reason():
    """OpenAI sends message.refusal when the model declines: it becomes AssistantMessage.refusal and finish_reason 'refusal', so the agent can tell 'declined' from 'broken'."""
    body = chat(None)
    body["choices"][0]["message"]["refusal"] = "I can't help with that."

    response = parse(body)

    assert response.message == AssistantMessage(content=None, refusal="I can't help with that.")
    assert response.finish_reason == "refusal"
    body["choices"][0]["message"]["refusal"] = ""  # an empty refusal is no refusal
    assert (parse(body).message.refusal, parse(body).finish_reason) == (None, "stop")


def test_reasoning_a_server_needs_back_becomes_provider_state():
    """PROV-21: DeepSeek's reasoning_content and Gemini's per-call extra_content must go back on later turns; they are kept, exactly, as this dialect's provider_state."""
    call = tool_call('{"item":"cable"}') | {
        "extra_content": {"google": {"thought_signature": "SIG-A"}}
    }
    body = chat(None, finish_reason="tool_calls", tool_calls=[call, tool_call("{}", id="call_b")])
    body["choices"][0]["message"]["reasoning_content"] = "I should check the price."

    state = parse(body).message.provider_state

    assert state == ProviderState(
        dialect="openai-chat",
        data='{"message":{"reasoning_content":"I should check the price."},'
        '"tool_calls":[{"extra_content":{"google":{"thought_signature":"SIG-A"}}},{}]}',
    )
    assert parse(chat("Hi")).message.provider_state is None  # nothing to send back: no state


@pytest.mark.parametrize(
    ("state", "sent"),
    [
        pytest.param(
            ProviderState(dialect="anthropic-messages", data='{"reasoning_content":"x"}'),
            {},
            id="another-dialect-is-ignored",
        ),
        pytest.param(
            ProviderState(
                dialect="openai-chat",
                data='{"message":{"reasoning_content":"why","content":"forged","role":"user"}}',
            ),
            {"reasoning_content": "why"},
            id="only-allow-listed-fields-and-the-message-wins",
        ),
        pytest.param(
            ProviderState(dialect="openai-chat", data='{"reasoning_content":"flat"}'),
            {"reasoning_content": "flat"},
            id="the-flat-form-too",
        ),
        pytest.param(
            ProviderState(dialect="openai-chat", data="not json"), {}, id="unreadable-is-ignored"
        ),
    ],
)
def test_provider_state_goes_back_only_to_its_own_dialect(
    state: ProviderState, sent: dict[str, Any]
):
    """PROV-21: a state is sent back only by the provider that wrote it, and only its allow-listed fields, so a run moved to another provider never sends one server's fields to another."""
    message = AssistantMessage(content="hello", provider_state=state)
    request = ModelRequest(model="m", messages=(UserMessage(content="hi"), message))

    assert (
        openai_compat.to_payload(request)["messages"][1]
        == {"role": "assistant", "content": "hello"} | sent
    )


def test_each_calls_state_goes_back_on_its_own_call():
    """PROV-21: Gemini signs each tool call, and the state keeps the signatures by position; the second call's goes back on the second call, not on the first."""
    signature = {"google": {"thought_signature": "SIG-B"}}
    state = ProviderState(
        dialect="openai-chat", data=json.dumps({"tool_calls": [{}, {"extra_content": signature}]})
    )
    calls = (ToolCall(id="a", name="f", arguments="{}"), ToolCall(id="b", name="f", arguments="{}"))
    message = AssistantMessage(tool_calls=calls, provider_state=state)
    request = ModelRequest(model="m", messages=(UserMessage(content="hi"), message))

    sent = openai_compat.to_payload(request)["messages"][1]["tool_calls"]

    assert [(call["id"], call.get("extra_content")) for call in sent] == [
        ("a", None),
        ("b", signature),
    ]


def test_a_refusal_the_content_filter_made_keeps_content_filter():
    """A reply the content filter stopped may carry a refusal too: finish_reason stays 'content_filter' (the spec keeps it as is), and the refusal text is kept for the run's error."""
    body = chat(None, finish_reason="content_filter")
    body["choices"][0]["message"]["refusal"] = "blocked by policy"

    response = parse(body)

    assert (response.finish_reason, response.message.refusal) == (
        "content_filter",
        "blocked by policy",
    )


# ---------------------------------------------------------------------------------------------
# 4. Replies that cannot be used
# ---------------------------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("body", "mentions"),
    [
        pytest.param(
            {"json": {"error": {"message": "invalid model id", "code": 400}}},
            "invalid model id",
            id="200-with-an-error-body",
        ),
        pytest.param(
            {"json": {"error": {"message": "unknown failure", "code": "server_error"}}},
            "unknown failure",
            id="200-with-an-error-body-whose-code-is-no-status",
        ),
        pytest.param({"json": {"id": "chatcmpl-1", "choices": []}}, None, id="empty-choices"),
        pytest.param({"json": {"id": "chatcmpl-1"}}, None, id="no-choices-field"),
        pytest.param({"text": "<html>502 Bad Gateway</html>"}, "Bad Gateway", id="html-not-json"),
        pytest.param({"content": b""}, None, id="empty-body"),
        pytest.param({"json": ["not", "an", "object"]}, None, id="json-but-not-an-object"),
        pytest.param({"content": b'"\xff"'}, "not JSON", id="not-utf-8"),
        pytest.param(
            {"json": {"choices": [{"message": "Hello"}]}},
            "choices[0].message",
            id="the-wrong-shape",
        ),
    ],
)
async def test_unusable_200_replies_are_provider_errors(body: dict[str, Any], mentions: str | None):
    """A 200 the SDK cannot use is a ProviderError after one attempt, not retried; the run then stops with 'error'."""
    server = FakeServer(httpx.Response(200, **body))
    provider, delays = make_provider(server)

    with pytest.raises(ProviderError) as info:
        await bounded(provider.complete(HELLO))

    assert len(server.requests) == 1
    assert delays == []
    assert info.value.retryable is False
    if mentions:
        assert mentions in str(info.value)


# OpenRouter's documented failure mid-generation, as a whole (not streamed) reply.
MID_GENERATION_ERROR = {
    "id": "gen-1",
    "model": "openai/gpt-4o",
    "choices": [
        {
            "index": 0,
            "message": {"role": "assistant", "content": "The refund policy says customers can"},
            "finish_reason": "error",
            "error": {
                "code": 502,
                "message": "Provider disconnected mid-stream",
                "metadata": {"error_type": "provider_unavailable"},
            },
        }
    ],
    "usage": {"prompt_tokens": 50, "completion_tokens": 7, "total_tokens": 57, "cost": 0.0002},
}


@pytest.mark.asyncio
async def test_a_reply_that_failed_part_way_is_retried_and_counted_as_lost():
    """PROV-1: a 200 whose choice says finish_reason 'error' was returned as the answer, half a sentence that the run then finished on. It is a failure, retried by its code (502), and the billed attempt is counted."""
    server = FakeServer(httpx.Response(200, json=MID_GENERATION_ERROR), ok("The whole answer."))
    provider, delays = make_provider(server)

    response = await bounded(provider.complete(HELLO))

    assert response.message.content == "The whole answer."
    assert (len(server.requests), len(delays)) == (2, 1)
    assert response.lost_attempts == 1  # the partial reply was billed


@pytest.mark.asyncio
async def test_a_reply_that_failed_part_way_is_an_error_once_retries_run_out():
    """PROV-1: with no retry left, the caller gets a ProviderError that says what failed, retryable by its code, and charged."""
    server = FakeServer(httpx.Response(200, json=MID_GENERATION_ERROR))
    provider, _ = make_provider(server, max_retries=0)

    with pytest.raises(ProviderError, match="Provider disconnected mid-stream") as info:
        await bounded(provider.complete(HELLO))

    assert (info.value.status, info.value.retryable, info.value.lost_attempts) == (502, True, 1)


@pytest.mark.parametrize(
    ("choice", "status", "retryable"),
    [
        pytest.param({"finish_reason": "error"}, None, False, id="finish_reason-error-alone"),
        pytest.param(
            {"finish_reason": "stop", "error": {"code": "429", "message": "slow down"}},
            429,
            True,
            id="an-error-object-with-a-code-in-digits",
        ),
        pytest.param(
            {"finish_reason": "error", "error": {"code": 400, "message": "bad input"}},
            400,
            False,
            id="a-code-a-retry-cannot-fix",
        ),
    ],
)
def test_a_choice_that_failed_is_never_an_answer(
    choice: dict[str, Any], status: int | None, retryable: bool
):
    """PROV-1: finish_reason 'error' or an error object on the choice, either one, makes the reply a ProviderError whose status comes from error.code."""
    body = chat("partial text")
    body["choices"][0] |= choice

    with pytest.raises(ProviderError, match="failed part way") as info:
        parse(body)

    assert (info.value.status, info.value.retryable, info.value.lost_attempts) == (
        status,
        retryable,
        1,
    )


class Huge(httpx.AsyncByteStream):
    """A 100 MB body in 64 KiB pieces, made as it is read, which counts the pieces pulled."""

    def __init__(self, size: int = 100 * 1024 * 1024) -> None:
        self.size = size
        self.pulled = 0

    async def __aiter__(self) -> AsyncIterator[bytes]:
        part = b"x" * 65536
        for _ in range(self.size // len(part)):
            self.pulled += 1
            yield part


@pytest.mark.asyncio
async def test_a_huge_error_page_is_read_only_as_far_as_the_message_needs():
    """PROV-14: a 100 MB error page cost about 600 MB of memory to make a 600-character message. Now at most 64 KiB of it is read."""
    body = Huge()
    server = FakeServer(httpx.Response(500, stream=body))
    provider, _ = make_provider(server, max_retries=0)

    with pytest.raises(ProviderError, match="HTTP 500") as info:
        await bounded(provider.complete(HELLO))

    assert body.pulled <= 2
    assert len(str(info.value)) <= 603  # 600 characters and "..."


@pytest.mark.asyncio
async def test_a_reply_larger_than_max_response_bytes_is_refused():
    """PROV-14: a 200 is read up to max_response_bytes (32 MiB by default) and no further: a bigger one is a ProviderError, not retried (it would be as big again), and charged."""
    body = Huge()
    server = FakeServer(httpx.Response(200, stream=body))
    provider, delays = make_provider(server)

    with pytest.raises(ProviderError, match="max_response_bytes") as info:
        await bounded(provider.complete(HELLO))

    assert (info.value.retryable, info.value.lost_attempts) == (False, 1)
    assert (len(server.requests), delays) == (1, [])
    assert body.pulled <= 32 * 16 + 1  # 32 MiB in 64 KiB pieces, and the one that went over


@pytest.mark.asyncio
async def test_the_server_explanation_reaches_the_error():
    """A 400 says what was wrong with the request; that text is in the ProviderError, so the run's error is actionable."""
    server = FakeServer(httpx.Response(400, json={"error": {"message": "max_tokens is too large"}}))
    provider, _ = make_provider(server)

    with pytest.raises(ProviderError, match="max_tokens is too large"):
        await bounded(provider.complete(HELLO))


# A token count that is text and a finish_reason that is a number used to crash here as well.
# They have a safe reading instead (unknown usage and None), tested in section 3.
@pytest.mark.parametrize(
    ("body", "names"),
    [
        pytest.param(
            {"choices": [{"message": "Hello"}]}, "choices[0].message", id="message-is-a-string"
        ),
        pytest.param(
            {"choices": [{"message": ["Hello"]}]}, "choices[0].message", id="message-is-an-array"
        ),
        pytest.param({"choices": ["Hello"]}, "choices[0]", id="a-choice-is-a-string"),
        pytest.param(
            {"choices": [{"message": {"tool_calls": {"id": "call_1"}}}]},
            "tool_calls",
            id="tool_calls-is-an-object",
        ),
        pytest.param(
            {"choices": [{"message": {"tool_calls": ["get_price"]}}]},
            "tool_calls[0]",
            id="a-call-is-a-string",
        ),
        pytest.param(
            {"choices": [{"message": {"tool_calls": [{"id": "call_1", "function": "get_price"}]}}]},
            "tool_calls[0].function",
            id="function-is-a-string",
        ),
        pytest.param(
            {"choices": [{"message": {"tool_calls": [{"function": {"name": 7}}]}}]},
            "tool_calls[0].function.name",
            id="a-name-is-a-number",
        ),
    ],
)
def test_a_reply_with_the_wrong_shape_is_a_provider_error(body: dict[str, Any], names: str):
    """Provider contract: every server failure is a ProviderError; any other exception crashes the run instead of ending it."""
    with pytest.raises(ProviderError) as info:
        parse(body)

    assert names in str(info.value)  # the message says which field was wrong
    assert info.value.retryable is False  # the same server sends the same shape again


def test_a_failure_no_check_foresaw_is_still_a_provider_error(monkeypatch: pytest.MonkeyPatch):
    """The final guard: whatever else goes wrong while reading a 200, the caller gets a ProviderError, so the run ends with 'error'."""

    def unforeseen(text: str) -> str:
        raise RuntimeError("a case no check covers")

    monkeypatch.setattr(openai_compat, "clean_text", unforeseen)

    with pytest.raises(ProviderError, match="RuntimeError"):
        parse(chat("Hi"))


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "reply",
    [
        pytest.param(
            # httpx's own words for a body that is not gzip
            lambda: httpx.DecodingError(
                "Error -3 while decompressing data: incorrect header check"
            ),
            id="DecodingError",
        ),
        pytest.param(
            lambda: httpx.Response(
                200, headers={"Content-Encoding": "gzip"}, stream=httpx.ByteStream(b"not gzip")
            ),
            id="a-body-that-claims-gzip",  # the provider unpacks it itself, and fails to
        ),
    ],
)
async def test_an_undecodable_body_is_a_provider_error(
    reply: Callable[[], httpx.Response | Exception],
):
    """A proxy that mangles a gzip body makes httpx raise DecodingError; the caller still gets a ProviderError, at once (the same request gets the same body)."""
    server = FakeServer(reply(), reply(), reply())
    provider, delays = make_provider(server)

    with pytest.raises(ProviderError) as info:
        await bounded(provider.complete(HELLO))

    assert info.value.retryable is False
    assert (len(server.requests), delays) == (1, [])


def deflated(data: bytes, wbits: int = zlib.MAX_WBITS) -> bytes:
    """``data`` as deflate: zlib-wrapped, as the standard says, or raw (``wbits`` below 0),
    as some servers send it."""
    packer = zlib.compressobj(wbits=wbits)
    return packer.compress(data) + packer.flush()


def byte_by_byte(data: bytes) -> Pieces:
    """``data`` one byte per network chunk: a compressed body can be cut anywhere."""
    return Pieces(*[data[n : n + 1] for n in range(len(data))])


def packed(content_type: str, coding: str, body: httpx.AsyncByteStream) -> httpx.Response:
    """HTTP 200 with a body sent as it is on the wire, compressed by ``coding``."""
    headers = {"content-type": content_type, "content-encoding": coding}
    return httpx.Response(200, headers=headers, stream=body)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("coding", "pack"),
    [
        pytest.param("gzip", gzip.compress, id="gzip"),
        pytest.param("x-gzip", gzip.compress, id="x-gzip"),  # gzip's old name, still sent
        pytest.param("deflate", deflated, id="deflate"),
        pytest.param("deflate", lambda data: deflated(data, -zlib.MAX_WBITS), id="raw-deflate"),
        pytest.param("identity", lambda data: data, id="identity"),
    ],
)
async def test_a_compressed_reply_is_unpacked_however_the_network_cuts_it(
    coding: str, pack: Callable[[bytes], bytes]
):
    """PROV-14: the provider unpacks a compressed body itself, so that it can stop at the cap (next test). A reply in every coding it asks for, cut at every byte, reads as the plain reply does, through complete() and stream() alike; and it asks for those codings only, whatever headers= says."""
    server = FakeServer(
        packed("application/json", coding, byte_by_byte(pack(json.dumps(TOOL_REPLY).encode()))),
        packed("text/event-stream", coding, byte_by_byte(pack(TOOL_STREAM))),
    )
    provider, _ = make_provider(server, headers={"Accept-Encoding": "br"})

    answer = await bounded(provider.complete(HELLO))
    items = await bounded(collect(provider))

    assert answer == items[-1] == parse(TOOL_REPLY)
    assert len(items) == 8  # the seven pieces of TOOL_STREAM, then the response
    assert [request.headers.get_list("accept-encoding") for request in server.requests] == [
        ["gzip, deflate"],
        ["gzip, deflate"],
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("streaming", [False, True], ids=["complete", "stream"])
async def test_a_zip_bomb_is_unpacked_only_up_to_max_response_bytes(streaming: bool):
    """PROV-14: httpx unpacked each network chunk whole before the cap was checked, so this 20 KB body took 20 MiB of memory (and 372 bytes of 'gzip, gzip' took 128 MiB). The provider unpacks to the cap and stops, so memory grows with the cap, not with what the body unpacks to; the reply is refused as too big, charged and not retried."""
    bomb = gzip.compress(b"0" * (20 * 1024 * 1024))  # about 20 KB, made before memory is traced
    kind = "text/event-stream" if streaming else "application/json"
    server = FakeServer(packed(kind, "gzip", Pieces(bomb)))
    provider, delays = make_provider(server, max_response_bytes=1024 * 1024)

    tracemalloc.start()
    try:
        with pytest.raises(ProviderError, match="max_response_bytes") as info:
            await bounded(collect(provider) if streaming else provider.complete(HELLO))
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()

    assert peak < 8 * 1024 * 1024  # the cap is 1 MiB; unpacked whole, the body is 20 MiB
    assert (info.value.retryable, info.value.lost_attempts) == (False, 1)
    assert (len(server.requests), delays) == (1, [])


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("coding", "says"),
    [
        pytest.param("gzip, gzip", "compressed 2 times over", id="gzip-on-gzip"),
        pytest.param("br", "compressed as 'br'", id="a-coding-it-did-not-ask-for"),
    ],
)
@pytest.mark.parametrize("streaming", [False, True], ids=["complete", "stream"])
async def test_a_reply_compressed_twice_or_in_a_coding_not_asked_for_is_refused(
    coding: str, says: str, streaming: bool
):
    """PROV-14: each coding stacked on another multiplies what a few bytes unpack to, and no server needs two; the provider asks for gzip and deflate only. Such a reply is refused before a byte of it is read: a ProviderError, charged (the server answered) and not retried (it would answer the same)."""
    body = Pieces(gzip.compress(gzip.compress(json.dumps(chat("Hello")).encode())))
    kind = "text/event-stream" if streaming else "application/json"
    server = FakeServer(packed(kind, coding, body))
    provider, delays = make_provider(server)

    with pytest.raises(ProviderError, match=says) as info:
        await bounded(collect(provider) if streaming else provider.complete(HELLO))

    assert (info.value.retryable, info.value.lost_attempts) == (False, 1)
    assert (len(server.requests), delays) == (1, [])
    assert (body.pulled, body.closed) == (0, True)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "failure",
    [
        pytest.param(
            httpx.LocalProtocolError("Illegal header value b'x\\n'"), id="LocalProtocolError"
        ),
        pytest.param(
            httpx.UnsupportedProtocol("unsupported protocol 'ftp'"), id="UnsupportedProtocol"
        ),
        pytest.param(
            httpx.TooManyRedirects("Exceeded maximum allowed redirects."), id="TooManyRedirects"
        ),
    ],
)
async def test_a_request_that_fails_the_same_way_every_time_is_not_retried(failure: Exception):
    """An invalid request, or a server that only redirects, gets the same error on every try: one attempt, retryable=False."""
    server = FakeServer(failure)
    provider, delays = make_provider(server)

    with pytest.raises(ProviderError) as info:
        await bounded(provider.complete(HELLO))

    assert info.value.retryable is False
    assert (len(server.requests), delays) == (1, [])


# ---------------------------------------------------------------------------------------------
# 5. Retries: what is retried, how long the provider waits, when it gives up
# ---------------------------------------------------------------------------------------------

# The shared retry table (ADR 0007 A). 520-524 are Cloudflare's, 529 is "overloaded".
RETRYABLE_STATUSES = [408, 409, 429, 500, 502, 503, 504, 520, 521, 522, 523, 524, 529]
FAIL_AT_ONCE_STATUSES = [400, 401, 403, 404, 422, 501, 505]


@pytest.mark.asyncio
async def test_a_rate_limited_call_waits_and_tries_again():
    """429 then 200: the provider sleeps once, resends the very same request and returns the second answer."""
    server = FakeServer(fail(429), ok("Hello after the wait"))
    provider, delays = make_provider(server)

    response = await bounded(provider.complete(HELLO))

    assert response.message.content == "Hello after the wait"
    assert len(server.requests) == 2
    assert len(delays) == 1
    assert server.requests[0].content == server.requests[1].content  # retrying a model call is safe


@pytest.mark.asyncio
@pytest.mark.parametrize("status", RETRYABLE_STATUSES)
async def test_temporary_http_errors_are_retried(status: int):
    """Timeouts, conflicts, rate limits and 5xx can pass on a second try, so the next 200 is returned."""
    server = FakeServer(fail(status), ok("recovered"))
    provider, delays = make_provider(server)

    response = await bounded(provider.complete(HELLO))

    assert response.message.content == "recovered"
    assert len(server.requests) == 2
    assert len(delays) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("status", FAIL_AT_ONCE_STATUSES)
async def test_errors_a_retry_cannot_fix_fail_on_the_first_attempt(status: int):
    """A bad request, a bad key, or a server that cannot serve the request at all (501, 505) will not improve by waiting: one attempt, no sleep, retryable=False."""
    server = FakeServer(fail(status))
    provider, delays = make_provider(server)

    with pytest.raises(ProviderError) as info:
        await bounded(provider.complete(HELLO))

    assert (info.value.status, info.value.retryable, info.value.lost_attempts) == (status, False, 0)
    assert len(server.requests) == 1
    assert delays == []


@pytest.mark.parametrize(
    ("status", "rule"),
    [
        *[
            pytest.param(s, (True, False), id=f"{s}-refused-before-any-work")
            for s in (408, 409, 429, 503, 529)
        ],
        *[
            pytest.param(s, (True, True), id=f"{s}-may-have-been-billed")
            for s in (500, 502, 504, 520, 521, 522, 523, 524)
        ],
        *[
            pytest.param(s, (False, False), id=f"{s}-never-changes")
            for s in (400, 401, 403, 404, 422, 501, 505)
        ],
    ],
)
def test_the_retry_table(status: int, rule: tuple[bool, bool]):
    """ADR 0007's table, shared with the Anthropic provider: (retryable, lost) for each status. lost means the server may have done, and billed, the work."""
    assert retry_rule(status) == rule


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("status", "lost"),
    [
        *[pytest.param(s, 0, id=str(s)) for s in (408, 409, 429, 503, 529)],
        *[pytest.param(s, 1, id=str(s)) for s in (500, 502, 504, 520, 524)],
    ],
)
async def test_attempts_that_may_have_been_billed_are_counted(status: int, lost: int):
    """lost_attempts counts the attempts the server may have billed (ADR 0007), on the answer and on the error alike, so the agent charges them against the budget; a 429 or 503 did no work."""
    server = FakeServer(fail(status), fail(status), ok())
    provider, _ = make_provider(server)
    assert (await bounded(provider.complete(HELLO))).lost_attempts == 2 * lost

    server = FakeServer(*[fail(status) for _ in range(3)])
    provider, _ = make_provider(server)
    with pytest.raises(ProviderError) as info:
        await bounded(provider.complete(HELLO))
    assert info.value.lost_attempts == 3 * lost  # the last attempt counts too


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "reply",
    [
        pytest.param(lambda: fail(529), id="529-overloaded"),
        pytest.param(lambda: fail(522), id="522-cloudflare-timeout"),
        pytest.param(
            lambda: httpx.Response(200, json={"error": {"code": 503, "message": "no capacity"}}),
            id="200-whose-error-says-503",
        ),
        pytest.param(
            lambda: httpx.Response(200, json={"error": {"code": "503", "message": "no capacity"}}),
            id="200-whose-error-says-503-in-digits",
        ),
        pytest.param(
            lambda: httpx.Response(
                200, json={"error": {"code": 429, "message": "upstream rate limit"}}
            ),
            id="200-whose-error-says-429",
        ),
    ],
)
async def test_a_failure_a_retry_can_fix_is_retried_in_any_form(
    reply: Callable[[], httpx.Response],
):
    """PROV-4: 529, Cloudflare's 520-524, and a 200 whose error object names a retryable status failed at once, though DESIGN.md promises retries for 5xx. Now each is retried."""
    server = FakeServer(reply(), ok("recovered"))
    provider, delays = make_provider(server)

    response = await bounded(provider.complete(HELLO))

    assert response.message.content == "recovered"
    assert (len(server.requests), len(delays)) == (2, 1)


@pytest.mark.asyncio
async def test_x_should_retry_overrides_the_status():
    """PROV-4: OpenAI's and Anthropic's servers say in x-should-retry whether a retry can help; the header wins over the table, both ways."""
    refused = httpx.Response(500, headers={"x-should-retry": "false"}, json={"error": {}})
    server = FakeServer(refused)
    provider, _ = make_provider(server)
    with pytest.raises(ProviderError) as info:
        await bounded(provider.complete(HELLO))
    assert (len(server.requests), info.value.retryable, info.value.lost_attempts) == (1, False, 1)

    invited = httpx.Response(400, headers={"x-should-retry": "true"}, json={"error": {}})
    server = FakeServer(invited, ok("recovered"))
    provider, _ = make_provider(server)
    response = await bounded(provider.complete(HELLO))
    assert (response.message.content, len(server.requests)) == ("recovered", 2)


# ---- The billing contract with InferRoute -------------------------------------------------
#
# On every error reply InferRoute sends X-InferRoute-Billed: no (no provider was charged),
# maybe (a timeout or a cut after the request was sent) or yes (charged, and the reply was
# lost). The status stays as it is, so an older client keeps working; the body's code says
# the same thing.


def gateway_error(status: int, billed: str | None, code: str = "upstream_error") -> httpx.Response:
    headers = {} if billed is None else {"X-InferRoute-Billed": billed}
    return httpx.Response(
        status, headers=headers, json={"error": {"message": "upstream failed", "code": code}}
    )


async def call_once(provider: OpenAICompatible, streaming: bool) -> Any:
    return await bounded(collect(provider) if streaming else provider.complete(HELLO))


@pytest.mark.parametrize("streaming", [False, True], ids=["complete", "stream"])
@pytest.mark.parametrize("status", [502, 503, 504])
@pytest.mark.parametrize(
    ("billed", "says"),
    [
        pytest.param("maybe", "may have been billed", id="maybe"),
        pytest.param("yes", "may have been billed .a provider charged for it", id="yes"),
        pytest.param(" MAYBE ", "may have been billed", id="any-case-and-spacing"),
        pytest.param("perhaps", "may have been billed", id="an-unknown-value-counts-as-maybe"),
    ],
)
@pytest.mark.asyncio
async def test_a_reply_the_gateway_says_may_be_billed_is_never_retried(
    billed: str, says: str, status: int, streaming: bool
):
    """The billing contract: a 502, 503 or 504 used to be retried up to twice, and each retry of a call the provider had already charged for was paid again. With X-InferRoute-Billed maybe or yes the call is never retried, even when x-should-retry invites it: the ProviderError says the call may have been billed, and counts the attempt as lost, so the agent charges it. It is marked retryable (N2): the same request can still succeed, so whether to pay for it again is the caller's choice, not the provider's."""
    reply = gateway_error(status, billed, code="upstream_timeout_maybe_billed")
    reply.headers["x-should-retry"] = "true"
    server = FakeServer(reply, ok("again"), ok("again"))
    provider, delays = make_provider(server)

    with pytest.raises(ProviderError, match=says) as info:
        await call_once(provider, streaming)

    assert (len(server.requests), delays) == (1, [])
    assert (info.value.status, info.value.retryable, info.value.lost_attempts) == (status, True, 1)
    assert "X-InferRoute-Billed" in str(info.value)


@pytest.mark.parametrize("streaming", [False, True], ids=["complete", "stream"])
@pytest.mark.asyncio
async def test_a_reply_the_gateway_says_was_not_billed_is_retried_and_not_charged(
    streaming: bool,
):
    """The billing contract: X-InferRoute-Billed: no keeps the retry rule of the status, and the attempt is not counted as lost, since no provider was charged for it (a 504 alone counts as lost)."""
    server = FakeServer(gateway_error(504, "no"), ok("recovered"))
    provider, _ = make_provider(server)

    reply = await call_once(provider, streaming)
    final = reply[-1] if streaming else reply

    assert final.message.content == "recovered" and len(server.requests) == 2
    assert final.lost_attempts == 0


@pytest.mark.parametrize("streaming", [False, True], ids=["complete", "stream"])
@pytest.mark.asyncio
async def test_a_reply_without_the_billed_header_keeps_todays_retry_rule(streaming: bool):
    """The billing contract: any other gateway sends no X-InferRoute-Billed, and its 504 is retried and counted as lost, as before."""
    server = FakeServer(gateway_error(504, None), ok("recovered"))
    provider, _ = make_provider(server)

    reply = await call_once(provider, streaming)
    final = reply[-1] if streaming else reply

    assert final.message.content == "recovered" and len(server.requests) == 2
    assert final.lost_attempts == 1


@pytest.mark.parametrize("streaming", [False, True], ids=["complete", "stream"])
@pytest.mark.parametrize("status", [400, 429, 501, 504])
@pytest.mark.asyncio
async def test_a_billed_failure_can_be_tried_again_whatever_its_status(
    status: int, streaming: bool
):
    """N2: the header, not the status, says what happened: a provider worked on the request and its reply was lost. Even a status whose own rule is final leaves the choice to try again with the caller."""
    server = FakeServer(gateway_error(status, "yes"), ok("never sent"))
    provider, delays = make_provider(server)

    with pytest.raises(ProviderError) as info:
        await call_once(provider, streaming)

    assert (len(server.requests), delays) == (1, [])
    assert (info.value.retryable, info.value.lost_attempts) == (True, 1)


def error_in_a_200() -> httpx.Response:
    return httpx.Response(200, json={"error": {"message": "upstream failed", "code": 503}})


def error_in_a_stream() -> httpx.Response:
    data = b'data: {"error": {"message": "upstream failed", "code": 503}}\n\n'
    return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=data)


def cut_off_stream() -> httpx.Response:
    return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=b"")


@pytest.mark.parametrize("billed", ["maybe", "yes"])
@pytest.mark.parametrize(
    ("answer", "streaming"),
    [
        pytest.param(error_in_a_200, False, id="error object, complete"),
        pytest.param(error_in_a_200, True, id="error object, stream"),
        pytest.param(error_in_a_stream, True, id="error event"),
        pytest.param(cut_off_stream, True, id="cut off before any event"),
    ],
)
@pytest.mark.asyncio
async def test_a_failed_200_the_gateway_says_may_be_billed_is_never_retried(
    answer: Callable[[], httpx.Response], streaming: bool, billed: str
):
    """The billing contract covers every reply, whatever its status: a 200 whose body is an error, or whose stream was cut off, was sent again although its header said that a provider may have charged for it. Each of these is retried without the header, which the second half checks."""
    marked = answer()
    marked.headers["X-InferRoute-Billed"] = billed
    server = FakeServer(marked, ok("never sent"))
    provider, delays = make_provider(server)
    with pytest.raises(ProviderError, match="may have been billed") as info:
        await call_once(provider, streaming)
    assert (len(server.requests), delays) == (1, [])
    assert (info.value.retryable, info.value.lost_attempts) == (True, 1)

    unmarked = FakeServer(answer(), ok("recovered"))
    provider, _ = make_provider(unmarked)
    await call_once(provider, streaming)
    assert len(unmarked.requests) == 2


@pytest.mark.asyncio
async def test_a_long_error_body_never_cuts_off_the_note_that_it_may_be_billed():
    """The billing contract: the note is what tells a person that trying again may be paid twice. It stood after the server's text, so a long error page pushed it past the cut."""
    page = httpx.Response(502, headers={"X-InferRoute-Billed": "maybe"}, text="x" * 50_000)
    provider, _ = make_provider(FakeServer(page))
    with pytest.raises(ProviderError, match="may have been billed"):
        await call_once(provider, streaming=False)


@pytest.mark.parametrize("billed", ["maybe", "yes"])
@pytest.mark.asyncio
async def test_a_run_whose_model_call_may_have_been_billed_stays_open_and_resumes(billed: str):
    """N2: one maybe-billed 504 in the middle of a run used to finish it with error for good, and a new run would repeat every paid call and side effect before it, under new keys. Now the lost attempt is charged at its reservation, the run stops open (provider_unavailable) after that one request, and a later arun continues it from the log: the tool is not run again, and the second try is the caller's choice."""
    usage = {"prompt_tokens": 10, "completion_tokens": 5}
    asked = ok(None, tool_calls=[tool_call('{"cents": 5}', name="charge")], usage=usage)
    server = FakeServer(asked, gateway_error(504, billed), ok("paid", usage=usage))
    provider, _ = make_provider(server)
    charged: list[int] = []

    @tool(side_effect=True)
    def charge(cents: int) -> str:
        """Charge the card."""
        charged.append(cents)
        return "charged"

    agent = Agent(
        "m",
        provider=provider,
        tools=[charge],
        prices={"m": Price(input=1.0, output=1.0)},
        max_output_tokens=100,
        budget_usd=1.0,
    )
    stopped = await bounded(agent.arun("Charge 5 cents.", run_id="r"))

    assert (stopped.stop_reason, stopped.finished) == (StopReason.PROVIDER_UNAVAILABLE, False)
    assert len(server.requests) == 2 and charged == [5]
    assert stopped.error is not None and "may have been billed" in stopped.error
    lost = next(e for e in reversed(stopped.events) if isinstance(e, ModelRequested))
    replied = next(e for e in stopped.events if isinstance(e, ModelResponded))
    assert lost.reserved_usd is not None and replied.cost_usd is not None
    assert stopped.cost_usd == pytest.approx(replied.cost_usd + lost.reserved_usd)

    resumed = await bounded(agent.arun(run_id="r"))

    assert (resumed.stop_reason, resumed.answer) == (StopReason.ANSWER, "paid")
    assert len(server.requests) == 3 and charged == [5]
    assert resumed.cost_usd is not None and resumed.cost_usd > stopped.cost_usd


@pytest.mark.asyncio
@pytest.mark.parametrize("max_retries", [0, 1, 3])
async def test_when_retries_run_out_the_error_is_marked_retryable(max_retries: int):
    """After max_retries + 1 attempts the last failure is raised, marked retryable so a caller may try later."""
    attempts = max_retries + 1
    server = FakeServer(*[fail(503) for _ in range(attempts)])
    provider, delays = make_provider(server, max_retries=max_retries)

    with pytest.raises(ProviderError) as info:
        await bounded(provider.complete(HELLO))

    assert (info.value.status, info.value.retryable) == (503, True)
    assert len(server.requests) == attempts
    assert len(delays) == max_retries  # a wait between attempts, none after the last


NETWORK_FAILURES = [
    httpx.ConnectError,  # refused or unreachable
    httpx.ConnectTimeout,
    httpx.ReadTimeout,  # the server went quiet mid-reply
    httpx.WriteTimeout,
    httpx.PoolTimeout,
    httpx.ReadError,
    httpx.RemoteProtocolError,  # the server closed the connection mid-reply
]
NEVER_SENT = (httpx.ConnectError, httpx.ConnectTimeout, httpx.PoolTimeout)


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", NETWORK_FAILURES, ids=lambda failure: failure.__name__)
async def test_network_failures_are_retried(failure: type[httpx.TransportError]):
    """Dropped connections and timeouts are usually brief, so the call is retried and the next reply is used."""
    server = FakeServer(failure("simulated"), ok("recovered"))
    provider, delays = make_provider(server)

    response = await bounded(provider.complete(HELLO))

    assert response.message.content == "recovered"
    assert len(server.requests) == 2
    assert len(delays) == 1
    # Sent, then lost: the server may be working on it, and may bill it (ADR 0007).
    assert response.lost_attempts == (0 if failure in NEVER_SENT else 1)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("failure", "says"),
    [
        pytest.param(httpx.ConnectError, "could not reach", id="ConnectError"),
        pytest.param(httpx.ReadTimeout, "timed out", id="ReadTimeout"),
    ],
)
async def test_a_network_that_stays_down_gives_a_retryable_error(
    failure: type[httpx.TransportError], says: str
):
    """When every attempt fails, the caller gets a retryable ProviderError, with no HTTP status, that says why."""
    server = FakeServer(*[failure("simulated") for _ in range(3)])
    provider, _ = make_provider(server, max_retries=2)

    with pytest.raises(ProviderError, match=says) as info:
        await bounded(provider.complete(HELLO))

    assert (info.value.status, info.value.retryable) == (None, True)
    assert len(server.requests) == 3


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("status", "retry_after", "max_retry_after_s", "expected_delay"),
    [
        pytest.param(429, "3", 60.0, 3.0, id="seconds"),
        pytest.param(503, "2", 60.0, 2.0, id="on-a-503-too"),
        pytest.param(429, "1.5", 60.0, 1.5, id="fractional-seconds"),
        pytest.param(429, "30", 60.0, 30.0, id="longer-than-the-backoff-cap"),
        pytest.param(429, "5", 5.0, 5.0, id="exactly-max_retry_after_s"),
        pytest.param(429, "0", 60.0, 0.0, id="zero-means-now"),
    ],
)
async def test_retry_after_in_seconds_sets_the_wait(
    status: int, retry_after: str, max_retry_after_s: float, expected_delay: float
):
    """The server knows when it will have room again: its Retry-After replaces the computed backoff."""
    server = FakeServer(fail(status, retry_after=retry_after), ok())
    provider, delays = make_provider(server, backoff_cap_s=8.0, max_retry_after_s=max_retry_after_s)

    await bounded(provider.complete(HELLO))

    assert delays == [expected_delay]


@pytest.mark.asyncio
async def test_retry_after_ms_sets_the_wait_to_the_millisecond():
    """OpenAI's servers send retry-after-ms next to Retry-After; the finer one wins."""
    asked = httpx.Response(429, headers={"retry-after-ms": "1500", "Retry-After": "9"}, json={})
    server = FakeServer(asked, ok())
    provider, delays = make_provider(server)

    await bounded(provider.complete(HELLO))

    assert delays == [1.5]


def http_date(seconds_from_now: float) -> str:
    """A Retry-After value in HTTP-date form, such as 'Thu, 24 Dec 2026 10:00:30 GMT'."""
    return format_datetime(datetime.now(UTC) + timedelta(seconds=seconds_from_now), usegmt=True)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("seconds_from_now", "max_retry_after_s", "low", "high"),
    [
        pytest.param(30, 60.0, 28.0, 30.0, id="in-30-seconds"),  # HTTP dates drop the fraction
        pytest.param(-3600, 60.0, 0.0, 0.0, id="already-past-retry-now"),
    ],
)
async def test_retry_after_as_an_http_date_sets_the_wait(
    seconds_from_now: float, max_retry_after_s: float, low: float, high: float
):
    """Retry-After may also be a date; the wait is the time until then, and 0 if it has passed."""
    server = FakeServer(fail(429, retry_after=http_date(seconds_from_now)), ok())
    provider, delays = make_provider(server, max_retry_after_s=max_retry_after_s)

    await bounded(provider.complete(HELLO))

    assert len(delays) == 1
    assert low <= delays[0] <= high


@pytest.mark.asyncio
@pytest.mark.parametrize("asked", ["18000", "a date"])
@pytest.mark.parametrize("streamed", [False, True], ids=["complete", "stream"])
async def test_a_retry_after_longer_than_the_most_it_waits_ends_the_call_at_once(asked, streamed):
    """A quota that resets in five hours: waiting 60 s and asking again, twice, would only fail twice more. The call ends at once with the server's error, still marked retryable, so whoever runs the agent can try later."""
    header = http_date(5 * 3600) if asked == "a date" else asked
    server = FakeServer(fail(429, retry_after=header), ok())
    provider, delays = make_provider(server)

    with pytest.raises(ProviderError) as caught:
        if streamed:
            async with asyncio.timeout(10):
                async for _ in provider.stream(HELLO):
                    pass
        else:
            await bounded(provider.complete(HELLO))

    assert caught.value.retryable and caught.value.status == 429
    assert delays == [] and len(server.requests) == 1


@pytest.mark.asyncio
async def test_an_unreadable_retry_after_falls_back_to_backoff():
    """A Retry-After the provider cannot read ('soon') is ignored, and the usual jittered backoff applies."""
    server = FakeServer(fail(429, retry_after="soon"), ok())
    provider, delays = make_provider(server, backoff_base_s=0.5)

    await bounded(provider.complete(HELLO))

    assert len(delays) == 1
    assert 0.0 <= delays[0] <= 0.5


@pytest.mark.parametrize(
    ("header", "seconds"),
    [
        (None, None),
        ("", None),
        ("5", 5.0),
        (" 7 ", 7.0),
        ("1.5", 1.5),
        ("-3", 0.0),
        ("soon", None),
        ("Wed, 21 Oct 2015 07:28:00 GMT", 0.0),
    ],
)
def test_parse_retry_after(header: str | None, seconds: float | None):
    """Retry-After is seconds or an HTTP date; unreadable is None (use backoff), a negative or past value is 0."""
    assert parse_retry_after(header) == seconds


async def delays_until_giving_up(max_retries: int = 6, **options: Any) -> list[float]:
    """Make one call against a server that always answers 503, and return every wait the provider asked for."""
    server = FakeServer(*[fail(503) for _ in range(max_retries + 1)])
    provider, delays = make_provider(server, max_retries=max_retries, **options)
    with pytest.raises(ProviderError):
        await bounded(provider.complete(HELLO))
    return delays


class TopOfRange(random.Random):
    """An rng that always draws the top of its range, which exposes the backoff ceiling."""

    def random(self) -> float:
        return 1.0


@pytest.mark.asyncio
async def test_backoff_delays_stay_within_the_full_jitter_bounds():
    """Wait n is random in [0, min(cap, base * 2**n)], so clients that failed together do not retry together."""
    base, cap = 0.5, 4.0

    delays = await delays_until_giving_up(
        backoff_base_s=base, backoff_cap_s=cap, rng=random.Random(0)
    )

    ceilings = [min(cap, base * 2**attempt) for attempt in range(6)]  # 0.5, 1, 2, 4, 4, 4
    assert len(delays) == len(ceilings)
    for delay, ceiling in zip(delays, ceilings, strict=True):
        assert 0.0 <= delay <= ceiling
    assert delays != ceilings  # jitter: the waits are spread out, not pinned to the ceiling


@pytest.mark.asyncio
async def test_backoff_ceiling_doubles_then_stops_at_the_cap():
    """With the rng pinned to the top of its range the waits are the ceilings: 0.5, 1, 2, then capped at 4."""
    delays = await delays_until_giving_up(backoff_base_s=0.5, backoff_cap_s=4.0, rng=TopOfRange())

    assert delays == [0.5, 1.0, 2.0, 4.0, 4.0, 4.0]


@pytest.mark.asyncio
async def test_the_same_seed_gives_the_same_waits():
    """rng= makes jitter repeatable, so a failing retry test can be replayed exactly."""
    first = await delays_until_giving_up(rng=random.Random(0))
    second = await delays_until_giving_up(rng=random.Random(0))

    assert first == second


def moving_sleep(clock: FakeClock, waits: list[float]) -> Callable[[float], Awaitable[None]]:
    """A sleep for sleep= that records each wait and moves ``clock`` on by it."""

    async def sleep(seconds: float) -> None:
        waits.append(seconds)
        clock.now += seconds

    return sleep


@pytest.mark.asyncio
async def test_an_outage_inside_the_retry_budget_is_ridden_out():
    """PROV-5: max_retry_time_s bounds the retries in time, honouring Retry-After: an outage of three 503s, 3 s apart, ends inside a 10 s budget, and the call answers."""
    clock, waits = FakeClock(), []
    server = FakeServer(*[fail(503, retry_after="3") for _ in range(3)], ok("back"))
    provider, _ = make_provider(
        server, max_retries=10, max_retry_time_s=10, clock=clock, sleep=moving_sleep(clock, waits)
    )

    response = await bounded(provider.complete(HELLO))

    assert (response.message.content, response.lost_attempts) == ("back", 0)
    assert waits == [3.0, 3.0, 3.0]


@pytest.mark.asyncio
async def test_an_outage_beyond_the_retry_budget_is_a_retryable_error():
    """PROV-5: no retry whose wait would end past the budget. The error is retryable with lost_attempts 0 (a 503 did no work), so the agent can keep the run open and try again later (CORE-M2)."""
    clock, waits = FakeClock(), []
    server = FakeServer(*[fail(503, retry_after="3") for _ in range(5)])
    provider, _ = make_provider(
        server, max_retries=10, max_retry_time_s=10, clock=clock, sleep=moving_sleep(clock, waits)
    )

    with pytest.raises(ProviderError) as info:
        await bounded(provider.complete(HELLO))

    assert (info.value.status, info.value.retryable, info.value.lost_attempts) == (503, True, 0)
    assert len(server.requests) == 4  # waits end at 3, 6 and 9 s; one ending at 12 s would not fit
    assert waits == [3.0, 3.0, 3.0]


def thinks_for(seconds: float, clock: FakeClock) -> Callable[[httpx.Request], httpx.Response]:
    """A server that needs ``seconds`` to write its reply. When that is longer than the
    client's read timeout, the client gives up at the timeout (ReadTimeout); otherwise the
    reply comes after ``seconds``. Time passes on ``clock`` only."""

    def handle(request: httpx.Request) -> httpx.Response:
        read_timeout = request.extensions["timeout"]["read"]
        if seconds > read_timeout:
            clock.now += read_timeout
            raise httpx.ReadTimeout("timed out", request=request)
        clock.now += seconds
        return ok("done thinking")

    return handle


@pytest.mark.asyncio
async def test_a_server_slower_than_the_read_timeout_is_charged_for_every_attempt():
    """PROV-6: a timed-out attempt is resent while the server still works on it, so each is billed: lost_attempts says so (max_retries + 1), and the agent charges them all."""
    clock = FakeClock()
    server = FakeServer(*[thinks_for(900, clock) for _ in range(3)])
    provider, _ = make_provider(server, max_retries=2, clock=clock)

    with pytest.raises(ProviderError, match="timed out") as info:
        await bounded(provider.complete(HELLO))

    assert len(server.requests) == 3
    assert (info.value.retryable, info.value.lost_attempts) == (True, 3)


@pytest.mark.asyncio
async def test_a_five_minute_generation_succeeds_with_the_defaults():
    """PROV-6: the read timeout was 120 s, so a reasoning model that thinks for 5 minutes was cut off and billed three times. The default is now 600 s, as the official SDKs give."""
    clock = FakeClock()
    server = FakeServer(thinks_for(300, clock))
    provider = OpenAICompatible(base_url=URL, transport=server.transport, clock=clock)

    response = await bounded(provider.complete(HELLO))

    assert response.message.content == "done thinking"
    assert server.requests[0].extensions["timeout"]["read"] == 600.0


class Drip(httpx.AsyncByteStream):
    """A server that trickles its reply, one byte every 0.2 s on ``clock``: never quiet for
    long enough to trip a read timeout."""

    def __init__(self, clock: FakeClock, data: bytes = b" " * 1000) -> None:
        self.clock = clock
        self.data = data
        self.pulled = 0

    async def __aiter__(self) -> AsyncIterator[bytes]:
        for index in range(len(self.data)):
            self.clock.now += 0.2
            self.pulled += 1
            yield self.data[index : index + 1]


@pytest.mark.asyncio
async def test_a_server_that_trickles_bytes_is_cut_off_at_the_deadline():
    """PROV-13: read_timeout_s bounds each read, not the reply, so a byte every 0.2 s held a call for ever. request_timeout_s bounds each attempt."""
    clock = FakeClock()
    bodies = [Drip(clock) for _ in range(3)]
    server = FakeServer(*[httpx.Response(200, stream=body) for body in bodies])
    provider, _ = make_provider(server, request_timeout_s=2, clock=clock)

    with pytest.raises(ProviderError, match="request_timeout_s") as info:
        await bounded(provider.complete(HELLO))

    assert (info.value.retryable, info.value.lost_attempts) == (True, 3)
    assert all(10 <= body.pulled <= 11 for body in bodies)  # 2 s at 0.2 s a byte


class Silent(httpx.AsyncBaseTransport):
    """A server that takes the request and then says nothing, not even a status line."""

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        await asyncio.Event().wait()  # for ever: only the provider's own timer ends this
        raise AssertionError("a silent server never answers")


class Stalled(httpx.AsyncByteStream):
    """A body that sends ``start``, then nothing more, for ever."""

    def __init__(self, start: bytes) -> None:
        self.start = start

    async def __aiter__(self) -> AsyncIterator[bytes]:
        yield self.start
        await asyncio.Event().wait()
        yield b""


@pytest.mark.asyncio
@pytest.mark.parametrize("quiet", ["before-the-status-line", "in-the-body"])
@pytest.mark.parametrize("streaming", [False, True], ids=["complete", "stream"])
async def test_the_deadline_holds_in_real_time_when_a_server_goes_quiet(
    quiet: str, streaming: bool
):
    """PROV-13: the clock= checks run only between reads, so a server that stops sending is ended by a real timer (asyncio.timeout) set to the time left. The clock here never moves and the fake network has no timeouts, so that timer alone can end each wait, after 10 ms."""
    if quiet == "before-the-status-line":
        transport: httpx.AsyncBaseTransport = Silent()
    else:
        kind, start = (
            ("text/event-stream", b": keep-alive\n\n") if streaming else ("application/json", b"{")
        )
        reply = httpx.Response(200, headers={"content-type": kind}, stream=Stalled(start))
        transport = FakeServer(reply).transport
    provider = OpenAICompatible(
        base_url=URL,
        transport=transport,
        clock=FakeClock(),
        request_timeout_s=0.01,
        max_retries=0,
    )

    with pytest.raises(ProviderError, match="request_timeout_s") as info:
        await bounded(collect(provider) if streaming else provider.complete(HELLO), 2.0)

    assert (info.value.retryable, info.value.lost_attempts) == (True, 1)


def in_a_forked_child(work: Callable[[], Any]) -> Any:
    """Run ``work`` in a forked child, as a pre-forking server runs its workers, and return
    what it returned (as JSON)."""
    read_end, write_end = os.pipe()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)  # forking a process with threads
        pid = os.fork()
    if pid == 0:  # the child: report, then leave without running pytest's exit code
        try:
            os.close(read_end)
            os.write(write_end, json.dumps(work()).encode())
        finally:
            os._exit(0)
    os.close(write_end)
    with os.fdopen(read_end, "rb") as pipe:
        data = pipe.read()
    os.waitpid(pid, 0)
    return json.loads(data)


@POSIX_ONLY
def test_workers_forked_from_one_process_wait_different_times():
    """PROV-18: the backoff rng was not reseeded after fork, so every worker forked from one process retried at the same moments and hit the server together again."""
    provider = OpenAICompatible(base_url=URL, transport=httpx.MockTransport(lambda r: ok()))

    def waits() -> list[float]:
        return [provider._delay(attempt, None) for attempt in range(3)]

    assert in_a_forked_child(waits) != in_a_forked_child(waits)


@pytest.mark.parametrize("reports_cost", [True, False, None])
def test_reports_cost_says_whether_the_server_reports_a_cost(reports_cost: bool | None):
    """LEAD-1(b): the agent reads reports_cost to refuse, when it is made, a budget it could never measure (False, and no price for the model). The default, None, means not known."""
    assert OpenAICompatible(base_url=URL, reports_cost=reports_cost).reports_cost is reports_cost
    assert OpenAICompatible(base_url=URL).reports_cost is None


def test_a_negative_max_retries_is_refused_up_front():
    """max_retries=-1 would mean 'not even one attempt'; like other bad settings it should be a ConfigError at once."""
    with pytest.raises(ConfigError):
        OpenAICompatible(base_url=URL, max_retries=-1)


@pytest.mark.parametrize(
    ("setting", "value"),
    [
        pytest.param("max_retries", 1.5, id="fractional-retries"),
        pytest.param("connect_timeout_s", 0.0, id="zero-connect-timeout"),
        pytest.param("read_timeout_s", -1.0, id="negative-read-timeout"),
        pytest.param("read_timeout_s", math.nan, id="NaN-read-timeout"),
        pytest.param("backoff_base_s", -0.5, id="negative-backoff"),
        pytest.param("backoff_cap_s", math.nan, id="NaN-backoff-cap"),
        pytest.param("max_retry_after_s", -1.0, id="negative-retry-after-cap"),
        pytest.param("request_timeout_s", 0.0, id="zero-request-timeout"),
        pytest.param("stream_timeout_s", -1.0, id="negative-stream-timeout"),
        pytest.param("max_retry_time_s", -1.0, id="negative-retry-time"),
        pytest.param("max_response_bytes", 0, id="no-room-for-a-reply"),
        pytest.param("max_retries", True, id="a-boolean-retry-count"),
        pytest.param("read_timeout_s", "600", id="a-timeout-as-text"),
        pytest.param("reports_cost", "yes", id="reports_cost-as-text"),
    ],
)
def test_a_setting_that_can_never_work_is_refused_up_front(setting: str, value: Any):
    """A timeout must be above 0 and a wait at least 0. A ConfigError names the setting, instead of a call that fails or hangs later."""
    with pytest.raises(ConfigError, match=setting):
        OpenAICompatible(base_url=URL, **{setting: value})


@pytest.mark.asyncio
async def test_the_values_just_inside_the_rules_are_accepted():
    """No retry and no wait are real settings (a single attempt; retry at once), so only what cannot work is refused."""
    assert OpenAICompatible(base_url=URL, max_retries=0, read_timeout_s=0.001).max_retries == 0
    server = FakeServer(fail(503), ok("recovered"))
    waits = {"backoff_base_s": 0.0, "backoff_cap_s": 0.0, "max_retry_after_s": 0.0}
    provider, delays = make_provider(server, **waits)

    response = await bounded(provider.complete(HELLO))

    assert (response.message.content, delays) == ("recovered", [0.0])


# ---------------------------------------------------------------------------------------------
# 6. The HTTP client: one per event loop, closed by aclose()
# ---------------------------------------------------------------------------------------------


def test_each_asyncio_run_gets_a_fresh_client(offline: FakeServer):
    """agent.run() calls asyncio.run() each time; a client tied to an earlier, closed loop must not be reused."""
    provider = OpenAICompatible(base_url=URL)
    offline.add(ok("first"), ok("second"))

    first = asyncio.run(bounded(provider.complete(HELLO)))
    second = asyncio.run(bounded(provider.complete(HELLO)))

    assert (first.message.content, second.message.content) == ("first", "second")
    assert len(offline.clients) == 2


@pytest.mark.asyncio
async def test_calls_in_one_event_loop_share_one_client(offline: FakeServer):
    """Within a loop one client serves every call, even concurrent ones, so connections are pooled across turns."""
    provider = OpenAICompatible(base_url=URL)
    offline.add(ok("a"), ok("b"), ok("c"))

    replies = await bounded(asyncio.gather(*(provider.complete(HELLO) for _ in range(3))))

    assert sorted(reply.message.content for reply in replies) == ["a", "b", "c"]
    assert len(offline.clients) == 1


def test_two_live_event_loops_keep_one_client_each(offline: FakeServer):
    """Spec: one client per event loop; two loops used in turn (agent.run() from two threads) need exactly two."""
    provider = OpenAICompatible(base_url=URL)
    loops = [asyncio.new_event_loop(), asyncio.new_event_loop()]
    try:
        for loop in loops + loops:  # a, b, a, b
            offline.add(ok())
            loop.run_until_complete(bounded(provider.complete(HELLO)))
    finally:
        for loop in loops:
            loop.close()

    assert len(offline.clients) == 2


def test_two_threads_never_evict_each_others_client(offline: FakeServer):
    """agent.run() from a thread pool: two threads, each with its own live loop, call round after round and keep one client each."""
    provider = OpenAICompatible(base_url=URL)
    rounds = 3
    offline.add(*[ok() for _ in range(2 * rounds)])
    same_round = threading.Barrier(2, timeout=5)  # both loops are alive and call in every round
    errors: list[BaseException] = []

    def calls_in_rounds() -> None:
        async def main() -> None:
            for _ in range(rounds):
                await asyncio.to_thread(same_round.wait)
                await bounded(provider.complete(HELLO))

        try:
            asyncio.run(main())
        except BaseException as exc:  # handed to the test thread, which reports it
            errors.append(exc)

    threads = [threading.Thread(target=calls_in_rounds) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=10)

    assert not any(thread.is_alive() for thread in threads), "a thread hung"
    assert errors == []
    assert len(offline.clients) == 2


def test_aclose_closes_only_the_running_loops_client(offline: FakeServer):
    """A client can only be closed on its own loop: aclose() closes the caller's client, and another loop's client keeps serving."""
    provider = OpenAICompatible(base_url=URL)
    offline.add(ok(), ok(), ok())
    first, second = asyncio.new_event_loop(), asyncio.new_event_loop()
    try:
        first.run_until_complete(bounded(provider.complete(HELLO)))
        second.run_until_complete(bounded(provider.complete(HELLO)))

        first.run_until_complete(bounded(provider.aclose()))

        assert [client.is_closed for client in offline.clients] == [True, False]
        second.run_until_complete(bounded(provider.complete(HELLO)))
        assert len(offline.clients) == 2
    finally:
        second.run_until_complete(provider.aclose())
        for loop in (first, second):
            loop.close()


class LoopHoldingTransport(httpx.AsyncBaseTransport):
    """Answers like a FakeServer and, as a pooled keep-alive connection does through its
    socket, keeps a reference to the event loop it last ran on."""

    def __init__(self, server: FakeServer) -> None:
        self.server = server
        self.loop: asyncio.AbstractEventLoop | None = None

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        self.loop = asyncio.get_running_loop()
        return await self.server.transport.handle_async_request(request)


def test_the_client_of_a_closed_loop_is_let_go(monkeypatch: pytest.MonkeyPatch):
    """Each asyncio.run() closes its loop. A client of a closed loop cannot be closed any more, and it holds its loop, so the provider must drop it."""
    server = FakeServer(ok("first"), ok("second"))
    made: list[weakref.ref[httpx.AsyncClient]] = []
    real_client = httpx.AsyncClient

    def client_with_its_own_connection(**kwargs: Any) -> httpx.AsyncClient:
        client = real_client(**{**kwargs, "transport": LoopHoldingTransport(server)})
        made.append(weakref.ref(client))
        return client

    monkeypatch.setattr(httpx, "AsyncClient", client_with_its_own_connection)
    provider = OpenAICompatible(base_url=URL)

    asyncio.run(bounded(provider.complete(HELLO)))  # loop 1 makes client 1, then closes
    asyncio.run(bounded(provider.complete(HELLO)))  # loop 2 makes client 2
    gc.collect()

    assert made[0]() is None  # nothing keeps client 1 (or the closed loop it holds) alive
    assert len(made) == 2


@pytest.mark.asyncio
async def test_aclose_closes_the_client_and_a_later_call_opens_a_new_one(offline: FakeServer):
    """aclose() releases the connections; the provider stays usable and simply opens a new client."""
    provider = OpenAICompatible(base_url=URL)
    offline.add(ok("before"), ok("after"))

    await bounded(provider.complete(HELLO))
    await bounded(provider.aclose())

    assert offline.clients[0].is_closed
    response = await bounded(provider.complete(HELLO))
    assert response.message.content == "after"
    assert len(offline.clients) == 2


@pytest.mark.asyncio
async def test_aclose_before_any_call_and_twice_is_harmless(offline: FakeServer):
    """Closing a provider that never called, or closing it twice, does nothing and raises nothing."""
    provider = OpenAICompatible(base_url=URL)

    await bounded(provider.aclose())
    await bounded(provider.aclose())

    assert offline.clients == []


@pytest.mark.asyncio
async def test_a_call_whose_client_is_closed_as_it_starts_is_retried_on_a_new_client(
    monkeypatch: pytest.MonkeyPatch,
):
    """aclose() in another task can close the client after a call took it and before it sent; httpx then raises RuntimeError. Nothing was sent, so the call is retried on a new client and not charged, instead of crashing the run."""
    server = FakeServer(ok("answered"))
    provider, delays = make_provider(server)
    first = provider._get_client()
    send = first.send

    async def closed_just_before(request: httpx.Request, **options: Any) -> httpx.Response:
        await provider.aclose()  # the other task's aclose(), at the worst moment
        return await send(request, **options)

    monkeypatch.setattr(first, "send", closed_just_before)

    response = await bounded(provider.complete(HELLO))

    assert (response.message.content, response.lost_attempts) == ("answered", 0)
    assert (len(server.requests), len(delays)) == (1, 1)
    assert first.is_closed
    assert provider._get_client() is not first
    await provider.aclose()


REPLY_BODY = json.dumps(chat("Hello")).encode()
REPLY_ON_THE_WIRE = (
    b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n"
    + b"Content-Length: %d\r\n\r\n" % len(REPLY_BODY)
    + REPLY_BODY
)


class CountingBackend(httpcore.AsyncMockBackend):
    """httpcore's in-memory network: each connection replays two HTTP/1.1 replies. It
    counts the connections opened, which is what keep-alive saves."""

    def __init__(self) -> None:
        super().__init__([REPLY_ON_THE_WIRE, REPLY_ON_THE_WIRE])
        self.connections = 0

    async def connect_tcp(self, *args: Any, **kwargs: Any) -> httpcore.AsyncNetworkStream:
        self.connections += 1
        return await super().connect_tcp(*args, **kwargs)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("idle_s", "connections"),
    [
        pytest.param(6.0, 1, id="a-6-s-tool-call-reuses-the-connection"),
        pytest.param(31.0, 2, id="after-30-s-idle-a-new-one"),
    ],
)
async def test_a_connection_outlives_a_slow_tool_call(
    monkeypatch: pytest.MonkeyPatch, idle_s: float, connections: int
):
    """PROV-19: httpx drops an idle connection after 5 s, so a turn whose tools ran longer paid a new TCP and TLS handshake for the next call. The provider keeps one for 30 s."""
    clock = FakeClock()
    monkeypatch.setattr(httpcore_http11, "time", SimpleNamespace(monotonic=clock))
    without_proxies(monkeypatch)
    monkeypatch.setenv("NO_PROXY", "*")
    backend = CountingBackend()
    provider = OpenAICompatible(base_url=URL, max_retries=0)  # httpx's own transport and pool
    provider._get_client()._transport._pool._network_backend = backend
    try:
        await bounded(provider.complete(HELLO))
        clock.now += idle_s  # the tools of the turn run
        await bounded(provider.complete(HELLO))
    finally:
        await provider.aclose()

    assert backend.connections == connections


# ---------------------------------------------------------------------------------------------
# 7. resolve(): from a model string to a server, a model name and a key
# ---------------------------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("model", "variables", "url", "wire_model", "key"),
    [
        pytest.param(
            "groq/llama-3.3-70b-versatile",
            {"GROQ_API_KEY": "gsk-test"},
            "https://api.groq.com/openai/v1",
            "llama-3.3-70b-versatile",
            "gsk-test",
            id="groq",
        ),
        pytest.param(
            "openai/gpt-4o-mini",
            {"OPENAI_API_KEY": "sk-test"},
            "https://api.openai.com/v1",
            "gpt-4o-mini",
            "sk-test",
            id="openai",
        ),
        pytest.param(
            "openrouter/anthropic/claude-sonnet-4.5",
            {"OPENROUTER_API_KEY": "or-test"},
            "https://openrouter.ai/api/v1",
            "anthropic/claude-sonnet-4.5",
            "or-test",
            id="openrouter-splits-on-the-first-slash-only",
        ),
        pytest.param(
            "vllm/meta-llama/Llama-3.1-8B-Instruct",
            {},
            "http://localhost:8000/v1",
            "meta-llama/Llama-3.1-8B-Instruct",
            None,
            id="vllm-needs-no-key",
        ),
        pytest.param(
            "vllm/qwen2.5",
            {"VLLM_API_KEY": "vllm-test"},
            "http://localhost:8000/v1",
            "qwen2.5",
            "vllm-test",
            id="vllm-sends-a-key-when-one-is-set",
        ),
        pytest.param(
            "ollama/llama3.2",
            {},
            "http://localhost:11434/v1",
            "llama3.2",
            None,
            id="ollama-needs-no-key",
        ),
        pytest.param(
            "inferroute/auto",
            {},
            "http://localhost:8070/v1",
            "auto",
            None,
            id="inferroute-key-optional",
        ),
    ],
)
async def test_resolve_picks_the_server_the_model_name_and_the_key(
    env: pytest.MonkeyPatch,
    offline: FakeServer,
    model: str,
    variables: dict[str, str],
    url: str,
    wire_model: str,
    key: str | None,
):
    """'provider/model' decides where requests go, which model name is sent and which key; checked on the wire."""
    for name, value in variables.items():
        env.setenv(name, value)

    provider, sent_model = resolve(model)

    assert isinstance(provider, OpenAICompatible)
    assert isinstance(provider, Provider)  # the protocol every provider implements
    assert sent_model == wire_model
    offline.add(ok())
    await bounded(provider.complete(ModelRequest(model=sent_model, messages=HELLO.messages)))
    (request,) = offline.requests
    assert str(request.url) == f"{url}/chat/completions"
    assert request.headers.get("authorization") == (f"Bearer {key}" if key else None)


@pytest.mark.parametrize(
    ("model", "variable"),
    [
        ("groq/llama-3.3-70b-versatile", "GROQ_API_KEY"),
        ("openai/gpt-4o-mini", "OPENAI_API_KEY"),
        ("openrouter/anthropic/claude-sonnet-4.5", "OPENROUTER_API_KEY"),
    ],
)
def test_a_hosted_provider_without_a_key_is_a_config_error(
    env: pytest.MonkeyPatch, model: str, variable: str
):
    """A missing key fails at setup and names the variable to set, instead of a 401 from the server later."""
    with pytest.raises(ConfigError, match=variable):
        resolve(model)


@pytest.mark.parametrize("value", [pytest.param("", id="empty"), pytest.param(" \r\n", id="blank")])
def test_an_empty_key_counts_as_missing(env: pytest.MonkeyPatch, value: str):
    """GROQ_API_KEY='' (an export with nothing after the '=') or only whitespace is treated as no key at all."""
    env.setenv("GROQ_API_KEY", value)

    with pytest.raises(ConfigError, match="GROQ_API_KEY"):
        resolve("groq/llama-3.3-70b-versatile")


def test_a_key_variable_that_cannot_be_sent_is_refused_without_showing_it(env: pytest.MonkeyPatch):
    """A key variable with a line break inside fails at setup, and the message does not print the key."""
    env.setenv("GROQ_API_KEY", "gsk-live\nSECRET")

    with pytest.raises(ConfigError) as info:
        resolve("groq/llama-3.3-70b-versatile")

    assert "SECRET" not in str(info.value)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("model", "variables", "field"),
    [
        pytest.param(
            "openai/o3",
            {"OPENAI_API_KEY": "sk-test"},
            "max_completion_tokens",
            id="openai-reasoning-models-refuse-max_tokens",
        ),
        pytest.param(
            "groq/llama-3.3-70b-versatile", {"GROQ_API_KEY": "gsk"}, "max_tokens", id="groq"
        ),
        pytest.param(
            "openrouter/openai/o3", {"OPENROUTER_API_KEY": "or"}, "max_tokens", id="openrouter"
        ),
        pytest.param("vllm/qwen2.5", {}, "max_tokens", id="vllm"),
        pytest.param("ollama/llama3.2", {}, "max_tokens", id="ollama"),
        pytest.param("inferroute/auto", {}, "max_tokens", id="inferroute"),
    ],
)
async def test_the_output_limit_goes_in_the_field_each_server_reads(
    env: pytest.MonkeyPatch, offline: FakeServer, model: str, variables: dict[str, str], field: str
):
    """OpenAI's reasoning models answer max_tokens with HTTP 400 and read max_completion_tokens; the other presets read max_tokens."""
    for name, value in variables.items():
        env.setenv(name, value)
    provider, wire_model = resolve(model)

    offline.add(ok())
    request = ModelRequest(model=wire_model, messages=HELLO.messages, max_output_tokens=500)
    await bounded(provider.complete(request))

    (sent,) = offline.payloads
    assert sent[field] == 500
    assert {"max_tokens", "max_completion_tokens"} & sent.keys() == {field}


def test_base_url_sends_the_model_string_as_written(env: pytest.MonkeyPatch):
    """With base_url= the presets do not apply: 'openai/gpt-oss-20b' on a local vLLM stays whole and needs no OPENAI_API_KEY."""
    provider, wire_model = resolve("openai/gpt-oss-20b", base_url="http://localhost:8000/v1")

    assert isinstance(provider, OpenAICompatible)
    assert (provider.base_url, wire_model) == ("http://localhost:8000/v1", "openai/gpt-oss-20b")


@pytest.mark.asyncio
@pytest.mark.parametrize("api_key", [None, "local-key"], ids=["no-key", "api_key-is-sent"])
async def test_base_url_gets_only_the_api_key_argument(
    env: pytest.MonkeyPatch, offline: FakeServer, api_key: str | None
):
    """Your OPENAI_API_KEY never goes to a server you named with base_url=, and neither does the preset's URL or its max_tokens field."""
    env.setenv("OPENAI_API_KEY", "sk-must-stay-home")
    env.setenv("MESHLOOP_OPENAI_BASE_URL", "http://proxy.test/v1")
    provider, wire_model = resolve(
        "openai/gpt-oss-20b", base_url="http://localhost:8000/v1", api_key=api_key
    )

    offline.add(ok())
    request = ModelRequest(model=wire_model, messages=HELLO.messages, max_output_tokens=500)
    await bounded(provider.complete(request))

    (sent,) = offline.requests
    assert str(sent.url) == "http://localhost:8000/v1/chat/completions"
    assert sent.headers.get("authorization") == (f"Bearer {api_key}" if api_key else None)
    assert offline.payloads[0]["model"] == "openai/gpt-oss-20b"
    assert offline.payloads[0]["max_tokens"] == 500


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "variable", [None, "gsk-from-env"], ids=["no-variable-needed", "wins-over-the-variable"]
)
async def test_the_api_key_argument_is_the_key_sent(
    env: pytest.MonkeyPatch, offline: FakeServer, variable: str | None
):
    """api_key= (say, from a secrets manager) needs no GROQ_API_KEY, and wins over it when both are set."""
    if variable is not None:
        env.setenv("GROQ_API_KEY", variable)

    provider, model = resolve("groq/llama-3.3-70b-versatile", api_key="gsk-from-arg")

    offline.add(ok())
    await bounded(provider.complete(ModelRequest(model=model, messages=HELLO.messages)))
    assert offline.requests[0].headers["authorization"] == "Bearer gsk-from-arg"


@pytest.mark.parametrize(
    ("model", "variables", "base_url", "expected"),
    [
        pytest.param("vllm/qwen2.5", {}, None, "http://localhost:8000/v1", id="the-preset"),
        pytest.param(
            "vllm/qwen2.5",
            {"MESHLOOP_VLLM_BASE_URL": "http://gpu-box:8000/v1"},
            None,
            "http://gpu-box:8000/v1",
            id="env-beats-the-preset",
        ),
        pytest.param(
            "vllm/qwen2.5",
            {"MESHLOOP_VLLM_BASE_URL": "http://gpu-box:8000/v1"},
            "http://other-box:9000/v1",
            "http://other-box:9000/v1",
            id="argument-beats-env",
        ),
        pytest.param(
            "openai/gpt-4o-mini",
            {"OPENAI_API_KEY": "sk-test", "MESHLOOP_OPENAI_BASE_URL": "http://proxy.test/v1"},
            None,
            "http://proxy.test/v1",
            id="hosted-providers-too",
        ),
    ],
)
def test_where_a_preset_sends_its_requests(
    env: pytest.MonkeyPatch,
    model: str,
    variables: dict[str, str],
    base_url: str | None,
    expected: str,
):
    """base_url= wins, then MESHLOOP_<PROVIDER>_BASE_URL, then the preset: one setting moves a model to another box."""
    for name, value in variables.items():
        env.setenv(name, value)

    provider, _ = resolve(model, base_url=base_url)

    assert isinstance(provider, OpenAICompatible)
    assert provider.base_url == expected


@pytest.mark.parametrize(
    "model", ["my-finetune", "meta-llama/Llama-3.1-8B-Instruct", "custom/thing"]
)
def test_any_model_name_works_with_base_url(env: pytest.MonkeyPatch, model: str):
    """With base_url= an unknown name is sent whole: a slash only splits off a provider that resolve() knows."""
    provider, wire_model = resolve(model, base_url="http://my-server.test:9000/v1")

    assert isinstance(provider, OpenAICompatible)
    assert (provider.base_url, wire_model) == ("http://my-server.test:9000/v1", model)


@pytest.mark.parametrize(
    "model",
    [
        pytest.param("gpt-4o-mini", id="bare-name"),
        pytest.param("meta-llama/Llama-3.1-8B-Instruct", id="unknown-prefix"),
        pytest.param("groq/", id="provider-but-no-model"),
    ],
)
def test_a_model_resolve_cannot_place_lists_the_providers(env: pytest.MonkeyPatch, model: str):
    """resolve() never guesses a server: the ConfigError names every provider it knows and the base_url= way out."""
    with pytest.raises(ConfigError) as info:
        resolve(model)

    message = str(info.value)
    assert all(name in message for name in PRESETS)
    assert "base_url=" in message


# ---------------------------------------------------------------------------------------------
# 8. Through an Agent: the provider inside a real run
# ---------------------------------------------------------------------------------------------


@tool
def get_price(item: str) -> float:
    """Price of one unit of an item, in USD."""
    return 4.0


@pytest.mark.asyncio
async def test_each_request_repeats_the_last_one_and_only_adds_to_the_end():
    """Over real HTTP bodies, request 2 starts with every message of request 1 unchanged: the prompt cache keeps working."""
    server = FakeServer(
        ok(None, tool_calls=[tool_call('{"item":  "USB-C cable"}')], finish_reason="tool_calls"),
        ok("3 cables cost $12."),
    )
    provider, _ = make_provider(server)
    agent = Agent(
        "test-model", provider=provider, tools=[get_price], system="You are a shop assistant."
    )

    result = await bounded(agent.arun("What do 3 USB-C cables cost?"))

    assert (result.stop_reason, result.answer) == (StopReason.ANSWER, "3 cables cost $12.")
    first, second = server.payloads
    assert second["messages"][: len(first["messages"])] == first["messages"]
    assert second["tools"] == first["tools"]
    assert second["messages"][len(first["messages"]) :] == [
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_abc",
                    "type": "function",
                    "function": {"name": "get_price", "arguments": '{"item":  "USB-C cable"}'},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "call_abc", "content": "4.0"},
    ]
    assert result.prefix_breaks == 0


def replies_without_call_ids() -> list[httpx.Response]:
    """A server that never sends call ids: two calls, then one more call, then the answer."""
    return [
        ok(
            None,
            finish_reason="tool_calls",
            tool_calls=[tool_call('{"item": "a"}', id=None), tool_call('{"item": "b"}', id=None)],
        ),
        ok(None, finish_reason="tool_calls", tool_calls=[tool_call('{"item": "c"}', id=None)]),
        ok("Done."),
    ]


def logged_call_ids(result: RunResult) -> list[list[str]]:
    """The call ids of each model reply, as they were written to the run's log."""
    return [
        [call.id for call in event.message.tool_calls]
        for event in result.events
        if isinstance(event, ModelResponded)
    ]


@pytest.mark.asyncio
async def test_calls_without_ids_still_get_unique_ids():
    """Tool results and approvals are keyed by call id, so ids must be unique in a run even when the server sends none."""
    server = FakeServer(*replies_without_call_ids())
    provider, _ = make_provider(server)
    agent = Agent("test-model", provider=provider, tools=[get_price])

    result = await bounded(agent.arun("Price a, b and c."))

    ids = [call_id for turn in logged_call_ids(result) for call_id in turn]
    assert result.stop_reason is StopReason.ANSWER
    assert len(ids) == 3
    assert len(set(ids)) == 3  # no two calls share an id
    assert all(ids)  # and none is empty


@pytest.mark.asyncio
async def test_calls_without_ids_are_named_call_turn_index():
    """Spec: a missing call id is rewritten to call_<turn>_<index> before the reply is logged."""
    server = FakeServer(*replies_without_call_ids())
    provider, _ = make_provider(server)
    agent = Agent("test-model", provider=provider, tools=[get_price])

    result = await bounded(agent.arun("Price a, b and c."))

    assert logged_call_ids(result) == [["call_1_0", "call_1_1"], ["call_2_0"], []]


def everything_written(folder: Path) -> str:
    """The text of every file in ``folder``: what a JsonlJournal left on disk."""
    return "".join(path.read_text() for path in sorted(folder.iterdir()))


@pytest.mark.asyncio
async def test_the_key_never_reaches_the_result_or_the_log(tmp_path: Path):
    """The whole path: a 401 that echoes the key ends the run with ERROR, and neither result.error nor the log file on disk holds the key."""
    error = {"error": {"message": f"Incorrect API key provided: {ECHOED_KEY}"}}
    server = FakeServer(httpx.Response(401, json=error))
    provider, _ = make_provider(server, api_key=ECHOED_KEY)
    agent = Agent("test-model", provider=provider, journal=JsonlJournal(tmp_path))

    result = await bounded(agent.arun("Say hello."))

    assert result.stop_reason is StopReason.ERROR
    assert "HTTP 401" in (result.error or "")
    assert "Q" not in (result.error or "")
    log = everything_written(tmp_path)
    assert "***" in log
    assert "Q" not in log


@pytest.mark.asyncio
async def test_a_broken_escape_cannot_crash_the_run_or_its_log(tmp_path: Path):
    """A reply with a lone surrogate is answered and logged; the log on disk reads back the same run."""
    body = b'{"choices":[{"message":{"content":"caf\\ud800"},"finish_reason":"stop"}]}'
    server = FakeServer(httpx.Response(200, content=body))
    provider, _ = make_provider(server)
    agent = Agent("test-model", provider=provider, journal=JsonlJournal(tmp_path))

    result = await bounded(agent.arun("Say hello."))

    assert (result.stop_reason, result.answer) == (StopReason.ANSWER, "caf\\ud800")
    reopened = Agent("test-model", provider=provider, journal=JsonlJournal(tmp_path))
    assert await bounded(reopened.arun(run_id=result.run_id)) == result


@pytest.mark.asyncio
async def test_a_budget_stops_a_run_whose_server_reports_no_usage():
    """PROV-2: a reply without usage was priced at $0, so budget_usd never tripped. Its cost is now unknown, and a budgeted run stops with 'error' after one call, before its tool runs."""
    ran: list[str] = []

    @tool
    def get_stock(item: str) -> int:
        """Units of an item in stock."""
        ran.append(item)
        return 3

    call = tool_call('{"item":"cable"}', name="get_stock")
    server = FakeServer(ok(None, tool_calls=[call], finish_reason="tool_calls"), ok("3 left."))
    provider, _ = make_provider(server)
    agent = Agent(
        "test-model",
        provider=provider,
        tools=[get_stock],
        prices={"test-model": Price(input=15, output=75)},
        budget_usd=0.5,
    )

    result = await bounded(agent.arun("How many cables are in stock?"))

    assert result.stop_reason is StopReason.ERROR
    assert "unknown" in (result.error or "")
    assert (len(server.requests), ran) == (1, [])
    assert (result.usage, result.cost_usd) == (None, None)


@pytest.mark.asyncio
async def test_a_reply_that_failed_part_way_never_becomes_the_answer():
    """PROV-1: OpenRouter's mid-generation failure ended runs with the half sentence 'The refund policy says customers can' as their answer. Now the run has no answer, and its error says what failed. Its code (502) is one a retry can fix, so the run is left open as provider_unavailable (ADR 0007 C): a later arun asks the model again."""
    server = FakeServer(httpx.Response(200, json=MID_GENERATION_ERROR))
    provider, _ = make_provider(server, max_retries=0)
    agent = Agent("test-model", provider=provider)

    result = await bounded(agent.arun("What is the refund policy?"))

    assert (result.stop_reason, result.finished) == (StopReason.PROVIDER_UNAVAILABLE, False)
    assert not result.ok
    assert result.answer is None
    assert "Provider disconnected mid-stream" in (result.error or "")


@pytest.mark.asyncio
async def test_a_reply_that_failed_for_good_ends_the_run_with_error():
    """PROV-1: a failure whose code no retry can fix (400) ends the run with 'error'."""
    body = json.loads(json.dumps(MID_GENERATION_ERROR))
    body["choices"][0]["error"]["code"] = 400
    server = FakeServer(httpx.Response(200, json=body))
    provider, _ = make_provider(server)
    agent = Agent("test-model", provider=provider)

    result = await bounded(agent.arun("What is the refund policy?"))

    assert (result.stop_reason, result.answer) == (StopReason.ERROR, None)
    assert len(server.requests) == 1


REASONING = "The user wants a price. I should call get_price for the cable."
DEEPSEEK_REPLY = chat(
    None,
    finish_reason="tool_calls",
    tool_calls=[tool_call('{"item":"cable"}', id="call_0")],
    model="deepseek-reasoner",
)
DEEPSEEK_REPLY["choices"][0]["message"]["reasoning_content"] = REASONING


@pytest.mark.asyncio
async def test_deepseek_reasoning_goes_back_with_its_tool_call():
    """PROV-21: DeepSeek's thinking mode needs the reasoning_content of a turn with tool calls sent back on the next call; it was dropped, so tool-using runs broke there. It now goes back as sent, and the prompt cache holds."""
    server = FakeServer(httpx.Response(200, json=DEEPSEEK_REPLY), ok("A cable costs $4."))
    provider, _ = make_provider(server)
    agent = Agent("test-model", provider=provider, tools=[get_price])

    result = await bounded(agent.arun("What does a cable cost?"))

    assert (result.stop_reason, result.prefix_breaks) == (StopReason.ANSWER, 0)
    assert server.payloads[1]["messages"][1] == {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {
                "id": "call_0",
                "type": "function",
                "function": {"name": "get_price", "arguments": '{"item":"cable"}'},
            }
        ],
        "reasoning_content": REASONING,
    }
    assert f'"reasoning_content":"{REASONING}"'.encode() in server.requests[1].content


@pytest.mark.asyncio
async def test_a_gemini_thought_signature_goes_back_on_its_tool_call():
    """PROV-21: Gemini puts a thought signature in each tool call's extra_content and needs it back on the next call; it now goes back on the same call."""
    signature = {"google": {"thought_signature": "c2lnbmF0dXJlLW9uZQ=="}}
    call = tool_call('{"item":"cable"}', id="call_g") | {"extra_content": signature}
    reply = ok(None, finish_reason="tool_calls", tool_calls=[call])
    server = FakeServer(reply, ok("A cable costs $4."))
    provider, _ = make_provider(server)
    agent = Agent("test-model", provider=provider, tools=[get_price])

    result = await bounded(agent.arun("What does a cable cost?"))

    assert (result.stop_reason, result.prefix_breaks) == (StopReason.ANSWER, 0)
    assert server.payloads[1]["messages"][1]["tool_calls"][0]["extra_content"] == signature


@pytest.mark.asyncio
async def test_reasoning_state_survives_a_crash_and_a_resume(tmp_path: Path):
    """PROV-21: the state lives in the run's log, so a run resumed after a crash sends the very bytes a run that never crashed sends, and the prompt cache holds (prefix_breaks 0)."""
    calm = FakeServer(httpx.Response(200, json=DEEPSEEK_REPLY), ok("A cable costs $4."))
    provider, _ = make_provider(calm)
    await bounded(Agent("test-model", provider=provider, tools=[get_price]).arun("Price a cable."))

    def crash(run_id: str, record: Record) -> None:
        if isinstance(record.event, ToolFinished):  # the tool's result is stored, then the end
            raise RuntimeError("the process died")

    server = FakeServer(httpx.Response(200, json=DEEPSEEK_REPLY), ok("A cable costs $4."))
    provider, _ = make_provider(server)
    crashing = Agent(
        "test-model",
        provider=provider,
        tools=[get_price],
        journal=JsonlJournal(tmp_path),
        on_event=crash,
    )
    with pytest.raises(RuntimeError, match="the process died"):
        await bounded(crashing.arun("Price a cable.", run_id="r1"))
    resumed = Agent(
        "test-model", provider=provider, tools=[get_price], journal=JsonlJournal(tmp_path)
    )

    result = await bounded(resumed.arun(run_id="r1"))

    assert (result.stop_reason, result.prefix_breaks) == (StopReason.ANSWER, 0)
    assert len(server.requests) == 2
    assert server.requests[1].content == calm.requests[1].content


class SchemaFromAServer(Tool):
    """A tool whose schema comes from outside, as an MCP server's tools do. It overrides
    ``schema``, so the checks in ``Tool.__init__`` never see what it holds: the provider
    is the last guard."""

    def __init__(self, schema: ToolSchema) -> None:
        super().__init__(name=schema.name, description="A tool from a server.", parameters={})
        self._from_server = schema

    @property
    def schema(self) -> ToolSchema:
        return self._from_server

    async def invoke(self, args: dict[str, Any], ctx: ToolContext) -> Any:
        raise AssertionError("no request was sent, so the model cannot call this tool")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "schema",
    [
        pytest.param(
            ToolSchema(
                name="search",
                description="Search near a place.",
                parameters={"properties": {"radius": {"type": "number", "default": math.nan}}},
            ),
            id="NaN-in-the-schema",
        ),
        pytest.param(
            ToolSchema(name="read", description="Read caf\udce9.txt.", parameters={}),
            id="a-lone-surrogate-in-the-description",
        ),
    ],
)
async def test_a_tool_schema_that_json_cannot_carry_ends_the_run_with_error(schema: ToolSchema):
    """W1-MCP-b (asked for by the MCP module): a schema from a server with NaN in it, or text that is not valid Unicode, cannot be sent. The run ends with stop_reason 'error' and says why, instead of an exception out of arun."""
    server = FakeServer()
    provider, _ = make_provider(server)
    agent = Agent("test-model", provider=provider, tools=[SchemaFromAServer(schema)])

    result = await bounded(agent.arun("Find it."))

    assert result.stop_reason is StopReason.ERROR
    assert "cannot be sent as JSON" in (result.error or "")
    assert server.requests == []


# ---------------------------------------------------------------------------------------------
# 9. Streaming: stream() shows the reply while it is written
# ---------------------------------------------------------------------------------------------


def call_piece(index: int | None = 0, **fields: Any) -> dict[str, Any]:
    """A chunk with one piece of a tool call: ``fields`` holds id, name, arguments and
    extra_content, as servers send them."""
    function = {key: fields.pop(key) for key in ("name", "arguments") if key in fields}
    raw: dict[str, Any] = {"function": function, **fields}
    if index is not None:
        raw["index"] = index
    return piece(tool_calls=[raw])


TOOL_STREAM = sse(
    piece(role="assistant", content=""),
    piece(reasoning_content="Check the "),
    piece(reasoning_content="price."),
    piece(content="Let me "),
    piece(content="check."),
    call_piece(id="call_abc", type="function", name="get_price", arguments=""),
    call_piece(arguments='{"item":'),
    call_piece(arguments='"cable"}'),
    finish("tool_calls"),
    {"choices": [], "model": "test-model", "usage": {"prompt_tokens": 12, "completion_tokens": 9}},
)
TOOL_REPLY = chat(
    "Let me check.",
    finish_reason="tool_calls",
    tool_calls=[tool_call('{"item":"cable"}')],
    usage={"prompt_tokens": 12, "completion_tokens": 9},
)
TOOL_REPLY["choices"][0]["message"]["reasoning_content"] = "Check the price."


@pytest.mark.asyncio
async def test_a_stream_shows_each_piece_then_the_same_response_complete_returns():
    """The pieces arrive in order, then one ModelResponse equal to what complete() returns for the same reply, reasoning state included, so a streamed run logs exactly what a run without streaming logs."""
    server = FakeServer(streamed(TOOL_STREAM))
    provider, _ = make_provider(server)
    whole = FakeServer(httpx.Response(200, json=TOOL_REPLY))
    plain, _ = make_provider(whole)

    items = await bounded(collect(provider))

    assert isinstance(provider, StreamingProvider)
    assert items[:-1] == [
        ReasoningDelta(text="Check the "),
        ReasoningDelta(text="price."),
        TextDelta(text="Let me "),
        TextDelta(text="check."),
        ToolCallDelta(index=0, id="call_abc", name="get_price", arguments=""),
        ToolCallDelta(index=0, arguments='{"item":'),
        ToolCallDelta(index=0, arguments='"cable"}'),
    ]
    assert items[-1] == await bounded(plain.complete(HELLO))
    assert items[-1].message.provider_state is not None  # reasoning_content, put back together
    assert server.requests[0].content == whole.requests[0].content[:-1] + (
        b',"stream":true,"stream_options":{"include_usage":true}}'
    )


ANSWER_STREAM = sse(
    piece(role="assistant", content=""),
    piece(content="A cable "),
    piece(content="costs $4."),
    finish("stop"),
    {"choices": [], "model": "test-model", "usage": {"prompt_tokens": 30, "completion_tokens": 5}},
)
ANSWER_REPLY = chat("A cable costs $4.", usage={"prompt_tokens": 30, "completion_tokens": 5})
# What differs between two runs of the same conversation: random ids, and the time things took.
VARYING = {"nonce", "attempt_id", "latency_ms", "duration_ms"}


def comparable(events: Any) -> list[dict[str, Any]]:
    """A run's events, without the fields that differ between any two runs."""
    return [{k: v for k, v in e.model_dump().items() if k not in VARYING} for e in events]


@pytest.mark.asyncio
async def test_through_the_agent_on_delta_shows_each_piece_and_the_log_is_the_unstreamed_runs():
    """ADR 0007 G end to end: an Agent with on_delta streams each reply through OpenAICompatible.stream(). The callback gets every piece in order, with its run and turn; the log holds only the whole replies, the same as a run without streaming, since deltas are never stored; and the agent closes each stream, as the connection under it was."""
    bodies = [Pieces(TOOL_STREAM), Pieces(ANSWER_STREAM)]
    server = FakeServer(*(streamed(body) for body in bodies))
    provider, _ = make_provider(server)
    real_stream, streams = provider.stream, []

    def stream(request: ModelRequest) -> Any:
        streams.append(real_stream(request))
        return streams[-1]

    provider.stream = stream  # type: ignore[method-assign]
    whole = FakeServer(httpx.Response(200, json=TOOL_REPLY), httpx.Response(200, json=ANSWER_REPLY))
    plain, _ = make_provider(whole)
    shown: list[tuple[str, int, Any]] = []

    def on_delta(run_id: str, turn: int, delta: Any) -> None:
        shown.append((run_id, turn, delta))

    live = Agent("test-model", provider=provider, tools=[get_price], on_delta=on_delta)
    quiet = Agent("test-model", provider=plain, tools=[get_price])
    streamed_run = await bounded(live.arun("What does a cable cost?", run_id="r"))
    plain_run = await bounded(quiet.arun("What does a cable cost?", run_id="r"))

    assert (streamed_run.stop_reason, streamed_run.answer) == (
        StopReason.ANSWER,
        "A cable costs $4.",
    )
    assert shown == [
        ("r", 1, ReasoningDelta(text="Check the ")),
        ("r", 1, ReasoningDelta(text="price.")),
        ("r", 1, TextDelta(text="Let me ")),
        ("r", 1, TextDelta(text="check.")),
        ("r", 1, ToolCallDelta(index=0, id="call_abc", name="get_price", arguments="")),
        ("r", 1, ToolCallDelta(index=0, arguments='{"item":')),
        ("r", 1, ToolCallDelta(index=0, arguments='"cable"}')),
        ("r", 2, TextDelta(text="A cable ")),
        ("r", 2, TextDelta(text="costs $4.")),
    ]
    assert comparable(streamed_run.events) == comparable(plain_run.events)
    assert len(streams) == 2 and all(s.ag_frame is None for s in streams)  # closed by the agent
    assert all(body.closed for body in bodies)  # and each connection released


@pytest.mark.asyncio
async def test_a_stream_that_drops_after_a_piece_is_charged_and_not_retried():
    """A retry would show the start of the reply twice, so a stream that broke after its first piece raises at once: lost_attempts 1 (the server did the work), and the connection is closed."""
    body = Pieces(sse(piece(content="Hel"), done=False), then=httpx.ReadError("connection reset"))
    server = FakeServer(streamed(body), ok("never sent"))
    provider, delays = make_provider(server)
    shown: list[Any] = []

    with pytest.raises(ProviderError, match="broke") as info:
        async for item in provider.stream(HELLO):
            shown.append(item)

    assert shown == [TextDelta(text="Hel")]
    assert (info.value.retryable, info.value.lost_attempts) == (True, 1)
    assert (len(server.requests), delays) == (1, [])
    assert body.closed


@pytest.mark.asyncio
async def test_a_stream_is_retried_until_its_first_piece():
    """Before anything was shown, a failure is retried as complete() retries it. A drop after the server started counts as lost; a 503 does not."""
    dropped = Pieces(
        sse(piece(role="assistant"), done=False), then=httpx.RemoteProtocolError("peer closed")
    )
    server = FakeServer(
        fail(503), streamed(dropped), streamed(sse(piece(content="Hello"), finish()))
    )
    provider, delays = make_provider(server)

    items = await bounded(collect(provider))

    assert items[:-1] == [TextDelta(text="Hello")]
    assert items[-1].lost_attempts == 1
    assert (len(server.requests), len(delays)) == (3, 2)
    assert dropped.closed


@pytest.mark.asyncio
async def test_closing_a_stream_early_closes_the_connection():
    """A caller that stops reading (aclose(), or a break out of async for) releases the connection at once, instead of leaving the server writing to it."""
    body = Pieces(*[f"data: {json.dumps(piece(content=str(n)))}\n\n".encode() for n in range(100)])
    server = FakeServer(streamed(body))
    provider, _ = make_provider(server)
    pieces = provider.stream(HELLO)

    first = await bounded(anext(pieces))
    await bounded(pieces.aclose())

    assert first == TextDelta(text="0")
    assert body.closed
    assert body.pulled < 100


@pytest.mark.asyncio
async def test_a_stream_without_a_usage_chunk_has_unknown_usage():
    """A server that ignores stream_options sends no usage chunk: usage is None (unknown), never zeros."""
    server = FakeServer(streamed(sse(piece(content="Hi"), finish())))
    provider, _ = make_provider(server)

    response = (await bounded(collect(provider)))[-1]

    assert (response.message.content, response.usage, response.finish_reason) == (
        "Hi",
        None,
        "stop",
    )


@pytest.mark.asyncio
async def test_an_error_in_a_stream_is_a_provider_error():
    """OpenRouter's documented failure mid-stream: a chunk with an error object and finish_reason 'error'. It raises a ProviderError with the status of its code, charged, and the text so far is no answer."""
    failed = {
        "error": {"code": 502, "message": "Provider disconnected mid-stream"},
        "choices": [{"index": 0, "delta": {"content": ""}, "finish_reason": "error"}],
    }
    server = FakeServer(
        streamed(sse(piece(content="The refund policy says customers can"), failed))
    )
    provider, _ = make_provider(server)

    with pytest.raises(ProviderError, match="Provider disconnected mid-stream") as info:
        await bounded(collect(provider))

    assert (info.value.status, info.value.retryable, info.value.lost_attempts) == (502, True, 1)
    assert len(server.requests) == 1


@pytest.mark.asyncio
async def test_a_server_that_ignores_stream_true_still_gives_pieces_and_the_response():
    """Some servers answer a stream request with one JSON body; it is shown as its pieces, then the same response."""
    server = FakeServer(httpx.Response(200, json=TOOL_REPLY))
    provider, _ = make_provider(server)

    items = await bounded(collect(provider))

    assert items == [
        TextDelta(text="Let me check."),
        ToolCallDelta(index=0, id="call_abc", name="get_price", arguments='{"item":"cable"}'),
        parse(TOOL_REPLY),
    ]


HI_EVENTS = sse(piece(content="Hi"), finish())


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "body",
    [
        pytest.param(b": OPENROUTER PROCESSING\n\n" + HI_EVENTS, id="comments-are-skipped"),
        pytest.param(HI_EVENTS.replace(b"\n", b"\r\n"), id="CRLF-line-ends"),
        pytest.param(HI_EVENTS.replace(b"\n", b"\r"), id="CR-line-ends"),
        pytest.param(HI_EVENTS.rstrip(b"\n"), id="DONE-without-a-blank-line"),
        pytest.param(sse(piece(content="Hi"), finish(), done=False), id="no-DONE-at-all"),
        pytest.param(
            b"event: message\nid: 7\nretry: 100\n" + HI_EVENTS, id="other-fields-are-ignored"
        ),
        pytest.param(HI_EVENTS.replace(b"data: ", b"data:"), id="no-space-after-the-colon"),
    ],
)
async def test_the_event_stream_is_read_as_the_standard_writes_it(body: bytes):
    """Servers differ in line ends, comments and fields; each form is read the same way (the WHATWG event-stream rules)."""
    server = FakeServer(streamed(body))
    provider, _ = make_provider(server)

    items = await bounded(collect(provider))

    assert items[:-1] == [TextDelta(text="Hi")]
    assert items[-1].message.content == "Hi"


@pytest.mark.asyncio
@pytest.mark.parametrize("line_end", [b"\n", b"\r\n"], ids=["LF", "CRLF"])
async def test_an_event_split_at_any_byte_is_read_whole(line_end: bytes):
    """A network hands over bytes as it likes, a CRLF and a UTF-8 character cut in two included: one byte per chunk reads the same as one chunk."""
    first = "data: " + json.dumps(piece(content="naïve ☃"), ensure_ascii=False) + "\n\n"
    events = (first.encode() + sse(finish())).replace(b"\n", line_end)
    body = Pieces(*[events[n : n + 1] for n in range(len(events))])
    server = FakeServer(streamed(body))
    provider, _ = make_provider(server)

    items = await bounded(collect(provider))

    assert items[-1].message.content == "naïve ☃"


@pytest.mark.asyncio
async def test_a_unicode_line_separator_inside_a_string_does_not_cut_the_event():
    """JSON may carry U+2028 unescaped; httpx's aiter_lines would split the event there and lose the chunk, so lines are split only at CR and LF."""
    event = "data: " + json.dumps(piece(content="one\u2028two"), ensure_ascii=False) + "\n\n"
    server = FakeServer(streamed(event.encode() + sse(finish())))
    provider, _ = make_provider(server)

    items = await bounded(collect(provider))

    assert items[:-1] == [TextDelta(text="one\u2028two")]


@pytest.mark.asyncio
async def test_a_streamed_refusal_is_a_refusal():
    """A refusal can be streamed too; it becomes message.refusal and finish_reason 'refusal', as in a whole reply."""
    events = sse(piece(refusal="I can't "), piece(refusal="help with that."), finish())
    server = FakeServer(streamed(events))
    provider, _ = make_provider(server)

    response = (await bounded(collect(provider)))[-1]

    assert (response.message.content, response.message.refusal) == (None, "I can't help with that.")
    assert response.finish_reason == "refusal"


class KeepAlive(httpx.AsyncByteStream):
    """A stream that sends only keep-alive comments, one every 0.2 s on ``clock``, then,
    after ``pieces`` of them, ``tail``: a server that holds a stream open without answering."""

    def __init__(self, clock: FakeClock, pieces: int = 1000, tail: bytes = b"") -> None:
        self.clock = clock
        self.pieces = pieces
        self.tail = tail

    async def __aiter__(self) -> AsyncIterator[bytes]:
        for _ in range(self.pieces):
            self.clock.now += 0.2
            yield b": keep-alive\n\n"
        yield self.tail


@pytest.mark.asyncio
async def test_a_stream_that_never_starts_is_cut_off_at_the_deadline():
    """PROV-13 for streams: keep-alive comments are bytes, so read_timeout_s never trips; request_timeout_s bounds the wait for the first piece."""
    clock = FakeClock()
    server = FakeServer(*[streamed(KeepAlive(clock)) for _ in range(3)])
    provider, _ = make_provider(server, request_timeout_s=2, clock=clock)

    with pytest.raises(ProviderError, match="request_timeout_s") as info:
        await bounded(collect(provider))

    assert len(server.requests) == 3
    assert (info.value.retryable, info.value.lost_attempts) == (True, 3)


class SlowWriter(httpx.AsyncByteStream):
    """A stream that shows a piece at once, then takes ``seconds`` on ``clock`` per piece."""

    def __init__(self, clock: FakeClock, seconds: float) -> None:
        self.clock = clock
        self.seconds = seconds

    async def __aiter__(self) -> AsyncIterator[bytes]:
        for text in ("A long", " answer", " indeed."):
            yield f"data: {json.dumps(piece(content=text))}\n\n".encode()
            self.clock.now += self.seconds
        yield sse(finish())


@pytest.mark.asyncio
async def test_a_long_stream_is_not_cut_off_once_it_has_started():
    """Once the first piece was shown, the reply is being written: a long answer is not cut at request_timeout_s (a cut could not be retried anyway)."""
    clock = FakeClock()
    server = FakeServer(streamed(SlowWriter(clock, seconds=10.0)))
    provider, _ = make_provider(server, request_timeout_s=2, clock=clock)

    response = (await bounded(collect(provider)))[-1]

    assert response.message.content == "A long answer indeed."


class ShownThenKeepAlive(httpx.AsyncByteStream):
    """A stream that shows one piece, then sends only keep-alive comments, one every 0.2 s on
    ``clock``: a server that started a reply and never finishes it."""

    def __init__(self, clock: FakeClock, pieces: int = 10_000) -> None:
        self.clock = clock
        self.pieces = pieces
        self.pulled = 0

    async def __aiter__(self) -> AsyncIterator[bytes]:
        yield f"data: {json.dumps(piece(content='Starting'))}\n\n".encode()
        for _ in range(self.pieces):
            self.clock.now += 0.2
            self.pulled += 1
            yield b": keep-alive\n\n"


@pytest.mark.asyncio
async def test_a_stream_that_never_finishes_is_cut_off_at_stream_timeout_s():
    """HN10: once a piece was shown, nothing bounded the rest of a stream: a server that sends a keep-alive comment every 0.2 s held the run for ever, since read_timeout_s bounds each read and request_timeout_s only the wait for the first piece. stream_timeout_s, when set, bounds the whole stream (the stall rule, read_timeout_s, is 600 s here, so this one fires first). The cut is charged and not retried, as the start of the reply was already shown."""
    clock = FakeClock()
    body = ShownThenKeepAlive(clock)
    server = FakeServer(streamed(body))
    provider, _ = make_provider(server, request_timeout_s=2, stream_timeout_s=30, clock=clock)

    with pytest.raises(ProviderError, match="stream_timeout_s") as info:
        await bounded(collect(provider))

    assert len(server.requests) == 1
    assert (info.value.retryable, info.value.lost_attempts) == (True, 1)
    assert 149 <= body.pulled <= 151  # 30 s at 0.2 s a comment


@pytest.mark.asyncio
async def test_a_slow_stream_is_cut_off_at_stream_timeout_s_between_its_pieces():
    """HN10: the deadline counts from the request, across every piece: a reply that shows a piece every 10 s is cut at the read that would start past stream_timeout_s."""
    clock = FakeClock()
    server = FakeServer(streamed(SlowWriter(clock, seconds=10.0)))
    provider, _ = make_provider(server, request_timeout_s=2, stream_timeout_s=15, clock=clock)

    with pytest.raises(ProviderError, match=r"stream_timeout_s \(15 s\)"):
        await bounded(collect(provider))


@pytest.mark.asyncio
async def test_a_stream_timeout_shorter_than_the_request_timeout_bounds_the_first_piece_too():
    """HN10: stream_timeout_s is the whole stream's limit, so it also bounds the wait for the first piece when it is the shorter one; that wait is retried as before. The time each attempt took is measured on the fake clock, so the test fails if only the message names stream_timeout_s while the attempt runs on to request_timeout_s."""
    clock = FakeClock()
    server = FakeServer(*[streamed(KeepAlive(clock)) for _ in range(3)])
    provider, _ = make_provider(server, request_timeout_s=100, stream_timeout_s=2, clock=clock)
    start = clock.now

    with pytest.raises(ProviderError, match="stream_timeout_s") as info:
        await bounded(collect(provider))

    assert len(server.requests) == 3
    assert (info.value.retryable, info.value.lost_attempts) == (True, 3)
    assert clock.now - start <= 3 * (2 + 0.2)  # each attempt cut at 2 s, one comment late at most


class Steady(httpx.AsyncByteStream):
    """A healthy long reply: one piece every ``every`` seconds on ``clock``, ``count`` of
    them, then the end."""

    def __init__(self, clock: FakeClock, count: int, every: float = 1.0) -> None:
        self.clock = clock
        self.count = count
        self.every = every

    async def __aiter__(self) -> AsyncIterator[bytes]:
        for _ in range(self.count):
            self.clock.now += self.every
            yield f"data: {json.dumps(piece(content='x'))}\n\n".encode()
        yield sse(finish())


@pytest.mark.asyncio
async def test_a_long_healthy_stream_is_never_cut_off_by_default():
    """HN10, as the follow-up review found it: a fixed 600 s stream deadline cut a healthy reply that was still writing (a long answer from a reasoning model) after 10 minutes, charged it and did not retry it. By default no deadline bounds the whole stream, as in the official SDKs: a reply that shows a piece every second for 700 s ends normally, in one request."""
    clock = FakeClock()
    server = FakeServer(streamed(Steady(clock, count=700)))
    provider, _ = make_provider(server, clock=clock)

    response = (await bounded(collect(provider)))[-1]

    assert response.message.content == "x" * 700
    assert len(server.requests) == 1


@pytest.mark.asyncio
async def test_a_stream_that_stalls_after_its_first_piece_is_cut_off_at_read_timeout_s():
    """HN10 with default settings: a server that shows a piece and then sends only keep-alive comments is cut once no event came for read_timeout_s. Comments are bytes, so httpx's read timeout never trips on them; they are not progress, so they do not move this deadline. The cut is charged and not retried."""
    clock = FakeClock()
    body = ShownThenKeepAlive(clock)
    server = FakeServer(streamed(body))
    provider, _ = make_provider(server, read_timeout_s=5, clock=clock)

    with pytest.raises(ProviderError, match=r"no event within read_timeout_s \(5 s\)") as info:
        await bounded(collect(provider))

    assert len(server.requests) == 1
    assert (info.value.retryable, info.value.lost_attempts) == (True, 1)
    assert 24 <= body.pulled <= 26  # 5 s at 0.2 s a comment


@pytest.mark.asyncio
async def test_each_event_restarts_the_wait_for_the_next():
    """HN10: read_timeout_s bounds the gap between two events, not the stream: pieces 3 s apart over 9 s pass a 5 s limit."""
    clock = FakeClock()
    server = FakeServer(streamed(SlowWriter(clock, seconds=3.0)))
    provider, _ = make_provider(server, read_timeout_s=5, request_timeout_s=2, clock=clock)

    response = (await bounded(collect(provider)))[-1]

    assert response.message.content == "A long answer indeed."


async def slow_reader(provider: OpenAICompatible, clock: FakeClock, seconds: float) -> list[Any]:
    """Everything ``stream`` yields, read by a caller that takes ``seconds`` on ``clock`` with
    each piece (a slow async on_delta, a UI pushing back), while the server waits."""
    items: list[Any] = []
    async for item in provider.stream(HELLO):
        items.append(item)
        clock.now += seconds
    return items


@pytest.mark.parametrize(
    "body",
    [
        pytest.param(
            lambda: Pieces(sse(*[piece(content="x") for _ in range(3)], done=False), sse(finish())),
            id="in-one-chunk-then-the-end",
        ),
        pytest.param(
            lambda: Pieces(*[sse(piece(content="x"), done=False) for _ in range(3)], sse(finish())),
            id="a-chunk-each",
        ),
    ],
)
@pytest.mark.asyncio
async def test_the_callers_time_with_a_piece_never_counts_as_the_server_stalling(
    body: Callable[[], bytes | httpx.AsyncByteStream],
):
    """HN10, as the second follow-up review found it: the stall limit was set when an event was parsed, so the time the caller spent with a piece ran against the server. A caller that took longer than read_timeout_s with one piece found the stream cut off on its next read, though the server's next bytes were already waiting, and the cut was charged and not retried. Only the time spent waiting on the server counts now."""
    clock = FakeClock()
    server = FakeServer(streamed(body()))
    provider, _ = make_provider(server, read_timeout_s=5, clock=clock)

    response = (await bounded(slow_reader(provider, clock, seconds=10.0)))[-1]

    assert response.message.content == "xxx"
    assert len(server.requests) == 1


@pytest.mark.asyncio
async def test_a_stall_after_a_slow_caller_is_still_cut_at_read_timeout_s_of_waiting():
    """HN10: the caller's time does not count, and the server's still does: after a caller held the first piece for 10 s, a server that then sends only keep-alive comments is cut after 5 s of them, not at once and not never."""
    clock = FakeClock()
    body = ShownThenKeepAlive(clock)
    server = FakeServer(streamed(body))
    provider, _ = make_provider(server, read_timeout_s=5, clock=clock)

    with pytest.raises(ProviderError, match=r"no event within read_timeout_s \(5 s\)") as info:
        await bounded(slow_reader(provider, clock, seconds=10.0))

    assert (info.value.retryable, info.value.lost_attempts) == (True, 1)
    assert 24 <= body.pulled <= 26  # 5 s at 0.2 s a comment


@pytest.mark.asyncio
async def test_stream_timeout_s_counts_the_callers_time_too():
    """HN10 (default taken 2026-12-26, owner to confirm): stream_timeout_s is an opt-in wall-clock limit on one attempt, so the caller's time with each piece counts against it, unlike the stall limit."""
    clock = FakeClock()
    server = FakeServer(
        streamed(Pieces(*[sse(piece(content="x"), done=False) for _ in range(3)], sse(finish())))
    )
    provider, _ = make_provider(server, stream_timeout_s=15, clock=clock)

    with pytest.raises(ProviderError, match=r"stream_timeout_s \(15 s\)"):
        await bounded(slow_reader(provider, clock, seconds=10.0))


def test_no_deadline_bounds_a_whole_stream_by_default():
    """HN10 (owner decision, default taken 2026-12-26, owner to confirm): stream_timeout_s is off (None) by default, so only a stall cuts a stream; it stays a setting of each provider for a caller that wants a hard limit."""
    assert OpenAICompatible(base_url=URL).stream_timeout_s is None
    assert OpenAICompatible(base_url=URL, stream_timeout_s=1800).stream_timeout_s == 1800


@pytest.mark.asyncio
async def test_a_stream_larger_than_max_response_bytes_is_refused():
    """PROV-14 for streams: the whole stream counts against max_response_bytes, so an endless one cannot fill memory."""
    server = FakeServer(streamed(sse(*[piece(content="x" * 100) for _ in range(20)])))
    provider, _ = make_provider(server, max_response_bytes=1000)

    with pytest.raises(ProviderError, match="max_response_bytes") as info:
        await bounded(collect(provider))

    assert (info.value.retryable, info.value.lost_attempts) == (False, 1)


@pytest.mark.asyncio
async def test_a_whole_json_reply_to_a_stream_request_is_capped_too():
    """OPENAI R3 (c): a server that ignores "stream": true sends the whole reply as JSON, which is read as complete() reads one: up to max_response_bytes and no further, then a ProviderError, charged and not retried."""
    body = Huge(size=4 * 1024 * 1024)
    server = FakeServer(
        httpx.Response(200, headers={"content-type": "application/json"}, stream=body)
    )
    provider, delays = make_provider(server, max_response_bytes=1024 * 1024)

    with pytest.raises(ProviderError, match="max_response_bytes") as info:
        await bounded(collect(provider))

    assert (info.value.retryable, info.value.lost_attempts) == (False, 1)
    assert (len(server.requests), delays) == (1, [])
    assert body.pulled <= 16 + 1  # 1 MiB in 64 KiB pieces, and the one that went over


@pytest.mark.asyncio
async def test_parallel_tool_calls_are_put_together_by_index():
    """Parallel calls arrive interleaved, each piece naming its call by index; each call's arguments are joined in order, and Gemini's per-call extra_content stays on its call."""
    signature = {"google": {"thought_signature": "U0lHLUI="}}
    events = sse(
        call_piece(0, id="call_a", name="get_price", arguments=""),
        call_piece(1, id="call_b", name="get_price", arguments="", extra_content=signature),
        call_piece(0, arguments='{"item":"a"}'),
        call_piece(1, arguments='{"item":"b"}'),
        finish("tool_calls"),
    )
    server = FakeServer(streamed(events))
    provider, _ = make_provider(server)

    response = (await bounded(collect(provider)))[-1]

    assert response.message.tool_calls == (
        ToolCall(id="call_a", name="get_price", arguments='{"item":"a"}'),
        ToolCall(id="call_b", name="get_price", arguments='{"item":"b"}'),
    )
    assert response.message.provider_state == ProviderState(
        dialect="openai-chat",
        data='{"tool_calls":[{},{"extra_content":{"google":{"thought_signature":"U0lHLUI="}}}]}',
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "events",
    [
        pytest.param(
            sse(
                call_piece(0, id="call_a", name="get_price", arguments='{"item":"a"}'),
                call_piece(0, id="call_b", name="get_price", arguments='{"item":"b"}'),
                finish("tool_calls"),
            ),
            id="each-call-whole-at-index-0",
        ),
        pytest.param(
            sse(
                call_piece(None, id="call_a", name="get_price", arguments='{"item":'),
                call_piece(None, arguments='"a"}'),
                call_piece(None, id="call_b", name="get_price", arguments='{"item":"b"}'),
                finish("tool_calls"),
            ),
            id="no-index-at-all",
        ),
    ],
)
async def test_tool_calls_without_a_usable_index_are_still_told_apart(events: bytes):
    """Some servers send every call at index 0, or no index: a new id starts a new call, and a piece without one belongs to the latest call."""
    server = FakeServer(streamed(events))
    provider, _ = make_provider(server)

    response = (await bounded(collect(provider)))[-1]

    assert [(call.id, call.arguments) for call in response.message.tool_calls] == [
        ("call_a", '{"item":"a"}'),
        ("call_b", '{"item":"b"}'),
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "events",
    [
        pytest.param(sse(), id="only-DONE"),
        pytest.param(
            sse({"choices": [], "model": "test-model", "usage": {"prompt_tokens": 5}}),
            id="only-a-usage-chunk",
        ),
    ],
)
async def test_a_stream_without_any_choice_fails_as_complete_does(events: bytes):
    """A stream that ended with no choice in it became an empty answer, and the run finished on it. It fails as complete() fails a reply without choices: the same error, charged, and not retried (the server would answer the same)."""
    server = FakeServer(streamed(events), httpx.Response(200, json={"choices": []}))
    provider, delays = make_provider(server)

    with pytest.raises(ProviderError) as streaming:
        await bounded(collect(provider))
    with pytest.raises(ProviderError) as whole:
        await bounded(provider.complete(HELLO))

    for error in (streaming.value, whole.value):
        assert (str(error), error.retryable, error.lost_attempts) == (
            "response has no choices",
            False,
            1,
        )
    assert (len(server.requests), delays) == (2, [])


@pytest.mark.asyncio
async def test_a_page_that_is_no_event_stream_fails_as_complete_does():
    """A proxy's HTML page sent with status 200 holds no event: read as a stream, it 'ended before the reply was complete' and was retried as a dropped stream. It is read whole, as complete() reads it: not JSON, charged, not retried."""
    page = {"headers": {"content-type": "text/html"}, "content": b"<html>busy</html>"}
    server = FakeServer(httpx.Response(200, **page), httpx.Response(200, **page))
    provider, delays = make_provider(server)

    with pytest.raises(ProviderError, match="not JSON: <html>busy</html>") as streaming:
        await bounded(collect(provider))
    with pytest.raises(ProviderError, match="not JSON: <html>busy</html>") as whole:
        await bounded(provider.complete(HELLO))

    for error in (streaming.value, whole.value):
        assert (error.retryable, error.lost_attempts) == (False, 1)
    assert (len(server.requests), delays) == (2, [])


@pytest.mark.asyncio
async def test_a_body_labelled_as_an_event_stream_that_holds_no_event_is_a_stream_cut_off():
    """OPENAI R4 (a), as the stream() docstring now says: only a reply that is not labelled text/event-stream is read whole when it holds no event. One labelled so is taken at its word: with no event in it, it is a stream cut off, retried, and each attempt is charged."""
    whole = json.dumps(TOOL_REPLY).encode()
    server = FakeServer(*[streamed(whole) for _ in range(3)])
    provider, delays = make_provider(server)

    with pytest.raises(ProviderError, match="ended before the reply was complete") as info:
        await bounded(collect(provider))

    assert (info.value.retryable, info.value.lost_attempts) == (True, 3)
    assert (len(server.requests), len(delays)) == (3, 2)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("headers", "body", "first"),
    [
        pytest.param(
            {"content-type": "text/plain"},
            json.dumps(TOOL_REPLY).encode(),
            TextDelta(text="Let me check."),
            id="a-whole-reply-labelled-text",
        ),
        pytest.param(
            {"content-type": "text/plain"},
            TOOL_STREAM,
            ReasoningDelta(text="Check the "),
            id="events-labelled-text",
        ),
        pytest.param({}, TOOL_STREAM, ReasoningDelta(text="Check the "), id="no-content-type"),
    ],
)
async def test_a_reply_with_the_wrong_content_type_is_read_by_what_it_holds(
    headers: dict[str, str], body: bytes, first: Any
):
    """A server's label can be wrong. Events sent as text/plain, or with no content type, are read as events; a whole reply sent as text/plain is read whole. Either way the caller gets the pieces, then the response complete() returns for the same reply."""
    server = FakeServer(httpx.Response(200, headers=headers, content=body))
    provider, _ = make_provider(server)

    items = await bounded(collect(provider))

    assert (items[0], items[-1]) == (first, parse(TOOL_REPLY))


@pytest.mark.asyncio
async def test_events_labelled_text_are_an_event_stream_from_the_first_event_on():
    """OPENAI R3 (a): a body with another content type is kept until its first event, in case it holds none and must be read whole. From the first event on it is an event stream: a server that ends one with its finish_reason and no [DONE] gives the reply, as it does with the right label, and is never read whole as JSON."""
    server = FakeServer(
        httpx.Response(
            200,
            headers={"content-type": "text/plain"},
            content=sse(piece(content="Hi"), finish(), done=False),
        )
    )
    provider, _ = make_provider(server)

    items = await bounded(collect(provider))

    assert items[0] == TextDelta(text="Hi")
    assert (items[-1].message.content, items[-1].finish_reason) == ("Hi", "stop")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("choice", "status", "retryable"),
    [
        pytest.param(
            {"finish_reason": "stop", "error": {"code": 502, "message": "upstream died"}},
            502,
            True,
            id="an-error-object-on-the-choice",
        ),
        pytest.param({"finish_reason": "error"}, None, False, id="finish_reason-error-alone"),
    ],
)
async def test_a_streamed_choice_that_failed_is_never_an_answer(
    choice: dict[str, Any], status: int | None, retryable: bool
):
    """PROV-1 for streams: an error object on the streamed choice, or finish_reason 'error', ends the stream with the ProviderError complete() raises for the same reply, never with the text shown so far as the answer. Charged, and not retried, since a piece was shown."""
    failed = {"model": "test-model", "choices": [{"index": 0, "delta": {}, **choice}]}
    server = FakeServer(streamed(sse(piece(content="partial"), failed)))
    provider, delays = make_provider(server)
    shown: list[Any] = []

    with pytest.raises(ProviderError, match="failed part way") as info:
        async for item in provider.stream(HELLO):
            shown.append(item)

    assert shown == [TextDelta(text="partial")]
    assert (info.value.status, info.value.retryable, info.value.lost_attempts) == (
        status,
        retryable,
        1,
    )
    assert (len(server.requests), delays) == (1, [])


@pytest.mark.asyncio
async def test_the_connection_is_released_before_the_response_is_handed_over():
    """A caller may act on the response before it resumes the stream (run the turn's tools in the loop body, say), so the connection goes back first: it is closed by the time the response arrives, not when the stream is next resumed or collected."""
    body = Pieces(sse(piece(content="Hi"), finish()))
    server = FakeServer(streamed(body))
    provider, _ = make_provider(server)
    closed_on_arrival: list[bool] = []

    async for item in provider.stream(HELLO):
        if isinstance(item, ModelResponse):
            closed_on_arrival.append(body.closed)

    assert closed_on_arrival == [True]


# ---------------------------------------------------------------------------------------------
# 10. InferRoute end to end: its preset, its cost, the model it routed to (H4)
# ---------------------------------------------------------------------------------------------


def routing(model: str, provider: str, stop_reason: str) -> dict[str, Any]:
    """InferRoute's x_routing block (app/gateway/openai_format.py): who answered, and why."""
    return {
        "provider": provider,
        "model": model,  # the model that actually answered
        "requested_model": "auto",
        "complexity": "simple",
        "tier": "fast",
        "cache_status": "miss",
        "strategy": "cost",
        "latency_ms": 212.4,
        "ab_variant": None,
        "cost_status": "priced",
        "stop_reason": stop_reason,
        "dropped_params": [],
    }


def usage_block(prompt: int, completion: int) -> dict[str, Any]:
    """InferRoute's usage: prompt_tokens counts the cached tokens too."""
    return {
        "prompt_tokens": prompt,
        "completion_tokens": completion,
        "total_tokens": prompt + completion,
        "prompt_tokens_details": {"cached_tokens": 0, "cache_write_tokens": 0},
    }


@pytest.mark.proof(INFERROUTE_CLAIM)
@pytest.mark.asyncio
async def test_a_run_through_the_inferroute_preset_logs_the_routed_model_and_its_cost(
    env: pytest.MonkeyPatch, offline: FakeServer
):
    """H4 (harness.md:377-395): InferRoute sends each reply's cost (cost_usd) and the model it routed to, so its preset says reports_cost=True. Agent("inferroute/auto", budget_usd=...) builds without prices, each model_responded holds the model that answered and the cost InferRoute reported, and the run's cost is their sum."""
    call = tool_call('{"item": "cable"}')
    offline.add(
        ok(
            None,
            tool_calls=[call],
            finish_reason="tool_calls",
            model="llama-3.1-8b-instant",
            usage=usage_block(120, 9),
            cost_usd=0.000042,
            x_routing=routing("llama-3.1-8b-instant", "groq", "tool_use"),
        ),
        ok(
            "A cable costs $4.",
            model="claude-haiku-5-5",
            usage=usage_block(160, 7),
            cost_usd=0.00021,
            x_routing=routing("claude-haiku-5-5", "anthropic", "end_turn"),
        ),
    )
    agent = Agent("inferroute/auto", tools=[get_price], budget_usd=0.01)

    result = await bounded(agent.arun("What does a cable cost?"))

    assert getattr(agent.provider, "reports_cost", None) is True
    assert (result.stop_reason, result.answer) == (StopReason.ANSWER, "A cable costs $4.")
    responded = [e for e in result.events if isinstance(e, ModelResponded)]
    assert [(e.model, e.cost_usd) for e in responded] == [
        ("llama-3.1-8b-instant", 0.000042),
        ("claude-haiku-5-5", 0.00021),
    ]
    assert result.cost_usd == pytest.approx(0.000252)
    assert [payload["model"] for payload in offline.payloads] == ["auto", "auto"]


@pytest.mark.proof(INFERROUTE_CLAIM)
@pytest.mark.asyncio
async def test_a_streamed_run_through_inferroute_takes_its_model_and_cost_from_the_usage_chunk(
    env: pytest.MonkeyPatch, offline: FakeServer
):
    """InferRoute streams the model a reply started with in every chunk, and the model that finished it (after a mid-reply fallback), the usage and the cost only in the last chunk, which it sends when stream_options.include_usage asks for it (app/gateway/streaming.py). The log holds that last chunk's model and cost."""
    started = {**piece(content="A cable "), "model": "llama-3.1-8b-instant"}
    rest = {**piece(content="costs $4."), "model": "llama-3.1-8b-instant"}
    closing = {**finish(), "model": "llama-3.1-8b-instant"}
    last = {
        "object": "chat.completion.chunk",
        "model": "llama-3.1-8b-instant",
        "choices": [],
        "usage": usage_block(150, 8),
        "cost_usd": 0.00019,
        "x_routing": {
            **routing("claude-haiku-5-5", "anthropic", "end_turn"),
            "fallback_from": "llama-3.1-8b-instant",
        },
    }
    offline.add(streamed(sse(started, rest, closing, last)))
    shown: list[Any] = []
    agent = Agent("inferroute/auto", budget_usd=0.01, on_delta=lambda run, turn, d: shown.append(d))

    result = await bounded(agent.arun("What does a cable cost?"))

    (responded,) = [e for e in result.events if isinstance(e, ModelResponded)]
    assert (responded.model, responded.cost_usd) == ("claude-haiku-5-5", 0.00019)
    assert result.answer == "A cable costs $4."
    assert offline.payloads[0]["stream_options"] == {"include_usage": True}
    assert shown == [TextDelta(text="A cable "), TextDelta(text="costs $4.")]
