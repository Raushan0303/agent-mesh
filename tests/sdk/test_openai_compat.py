"""Tests for the OpenAI-compatible provider (providers/openai_compat.py) and resolve() (providers/__init__.py).

The provider is the SDK's only door to a real model, so these tests pin down what that door must
get right: what goes on the wire, how a reply is read, which failures are retried and how long the
provider waits, how its HTTP client lives across event loops, and which server and key a model
string such as "groq/llama-3.3-70b-versatile" resolves to.

Nothing here touches the network or needs an API key:

* FakeServer (below) stands in for the server, behind httpx.MockTransport. It answers from a
  script and records every request, so a test can check exactly what was sent, and how often.
* sleep= records each retry wait instead of waiting, so retry tests take no time, and
  rng=random.Random(0) makes the random jitter identical on every run.
* The `offline` fixture covers providers the SDK builds itself (resolve() takes no transport=).

A test marked xfail(strict=True) documents a bug in src/: it fails today and its reason says why.
Once the bug is fixed the test passes, strict mode reports that, and the marker should go.

Async tests are marked one by one (pytest-asyncio strict mode): this module also has sync tests,
and a module-wide pytestmark would warn on each of them.
"""

from __future__ import annotations

import asyncio
import gc
import json
import math
import random
import threading
import weakref
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime, timedelta
from email.utils import format_datetime
from pathlib import Path
from typing import Any, TypeVar

import httpx
import pytest

from meshloop import Agent, JsonlJournal, ModelResponded, RunResult, StopReason, tool
from meshloop.errors import ConfigError, ProviderError
from meshloop.providers import PRESETS, OpenAICompatible, Provider, openai_compat, resolve
from meshloop.providers.openai_compat import parse_response, parse_retry_after
from meshloop.types import (
    AssistantMessage,
    ModelRequest,
    ModelResponse,
    SystemMessage,
    ToolCall,
    ToolMessage,
    ToolSchema,
    Usage,
    UserMessage,
)

T = TypeVar("T")

URL = "http://llm.test/v1"
HELLO = ModelRequest(model="test-model", messages=(UserMessage(content="Say hello."),))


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
async def test_a_malformed_key_never_leaks_into_an_error():
    """A key pasted with a trailing newline makes the HTTP layer quote the header in its error; that text must not carry the key."""
    server = FakeServer(like_h11, like_h11, like_h11)  # enough for the default 1 + 2 retries
    try:
        provider, _ = make_provider(server, api_key="sk-live-SECRET\n")
        await bounded(provider.complete(HELLO))
    except (ConfigError, ProviderError) as exc:  # refusing the key is fine, echoing it is not
        assert "SECRET" not in str(exc)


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
    """The agent maps 'length' to max_tokens and 'content_filter' to error, so the value must pass through as sent."""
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
        pytest.param(None, Usage(), id="no-usage-at-all"),
        pytest.param("lots", Usage(), id="usage-that-is-not-an-object"),
    ],
)
def test_usage_is_read_in_every_dialect(usage: Any, expected: Usage):
    """Token counts, including the cached part, drive cost and the cache report, whichever field a server uses (ADR 0001: inclusive)."""
    assert parse(chat("Hi", usage=usage)).usage == expected


@pytest.mark.parametrize(
    ("count", "read_as"),
    [
        pytest.param('"lots"', 0, id="text"),
        pytest.param('"n/a"', 0, id="n/a"),
        pytest.param("true", 0, id="a-boolean"),
        pytest.param("-5", 0, id="negative"),
        pytest.param("1.5", 0, id="a-fraction"),
        pytest.param("null", 0, id="null"),
        pytest.param('"1200"', 1200, id="digits-as-text-are-a-count"),
        pytest.param("1200.0", 1200, id="a-whole-float-is-a-count"),
        pytest.param('"' + "9" * 5000 + '"', 10**18 - 1, id="5000-digit-text-is-cut-to-18"),
        pytest.param("1" + "0" * 400, 10**18 - 1, id="400-digit-number-is-capped"),
    ],
)
def test_a_token_count_that_is_not_a_count_never_fails_the_call(count: str, read_as: int):
    """Usage is bookkeeping: a junk count is read as 0, and an absurd one is capped, so it cannot overflow a cost later."""
    usage = parse_with(count, usage={"prompt_tokens": "RAW", "completion_tokens": "RAW"}).usage

    assert (usage.input_tokens, usage.output_tokens) == (read_as, read_as)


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


# ---------------------------------------------------------------------------------------------
# 4. Replies that cannot be used
# ---------------------------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("body", "mentions"),
    [
        pytest.param(
            {"json": {"error": {"message": "upstream rate limit", "code": 429}}},
            "upstream rate limit",
            id="200-with-an-error-body",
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
    if mentions:
        assert mentions in str(info.value)


@pytest.mark.asyncio
async def test_the_server_explanation_reaches_the_error():
    """A 400 says what was wrong with the request; that text is in the ProviderError, so the run's error is actionable."""
    server = FakeServer(httpx.Response(400, json={"error": {"message": "max_tokens is too large"}}))
    provider, _ = make_provider(server)

    with pytest.raises(ProviderError, match="max_tokens is too large"):
        await bounded(provider.complete(HELLO))


# A token count that is text and a finish_reason that is a number used to crash here as well.
# They have a safe reading instead (0 and None), tested in section 3.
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
            id="a-body-that-claims-gzip",  # httpx itself reads the body and fails to unzip it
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

RETRYABLE_STATUSES = [408, 409, 429, 500, 502, 503, 504]  # the spec's list
FAIL_AT_ONCE_STATUSES = [400, 401, 403, 404, 422]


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
async def test_client_errors_fail_on_the_first_attempt(status: int):
    """A bad request or a bad key will not improve by waiting: one attempt, no sleep, retryable=False."""
    server = FakeServer(fail(status))
    provider, delays = make_provider(server)

    with pytest.raises(ProviderError) as info:
        await bounded(provider.complete(HELLO))

    assert (info.value.status, info.value.retryable) == (status, False)
    assert len(server.requests) == 1
    assert delays == []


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
        pytest.param(429, "3600", 5.0, 5.0, id="capped-by-max_retry_after_s"),
        pytest.param(429, "0", 60.0, 0.0, id="zero-means-now"),
    ],
)
async def test_retry_after_in_seconds_sets_the_wait(
    status: int, retry_after: str, max_retry_after_s: float, expected_delay: float
):
    """The server knows when it will have room again: its Retry-After replaces the computed backoff, up to a cap."""
    server = FakeServer(fail(status, retry_after=retry_after), ok())
    provider, delays = make_provider(server, backoff_cap_s=8.0, max_retry_after_s=max_retry_after_s)

    await bounded(provider.complete(HELLO))

    assert delays == [expected_delay]


def http_date(seconds_from_now: float) -> str:
    """A Retry-After value in HTTP-date form, such as 'Thu, 24 Dec 2026 10:00:30 GMT'."""
    return format_datetime(datetime.now(UTC) + timedelta(seconds=seconds_from_now), usegmt=True)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("seconds_from_now", "max_retry_after_s", "low", "high"),
    [
        pytest.param(30, 60.0, 28.0, 30.0, id="in-30-seconds"),  # HTTP dates drop the fraction
        pytest.param(3600, 5.0, 5.0, 5.0, id="in-an-hour-capped"),
        pytest.param(-3600, 60.0, 0.0, 0.0, id="already-past-retry-now"),
    ],
)
async def test_retry_after_as_an_http_date_sets_the_wait(
    seconds_from_now: float, max_retry_after_s: float, low: float, high: float
):
    """Retry-After may also be a date; the wait is the time until then, capped, and 0 if it has passed."""
    server = FakeServer(fail(429, retry_after=http_date(seconds_from_now)), ok())
    provider, delays = make_provider(server, max_retry_after_s=max_retry_after_s)

    await bounded(provider.complete(HELLO))

    assert len(delays) == 1
    assert low <= delays[0] <= high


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
    ],
)
def test_a_setting_that_can_never_work_is_refused_up_front(setting: str, value: float):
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
