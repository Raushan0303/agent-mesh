"""Tests for AnthropicProvider (providers/anthropic.py) and the "anthropic/" branch of resolve().

The provider is meshloop's door to Claude through Anthropic's own SDK, so these tests pin down
what goes on the wire for each setting, how a streamed reply becomes a ModelResponse, which
failures are retried and how they count, and that no credential (a key, a sign-in token, a
password in an address) ever shows.

Nothing here touches the network or needs a real key:

* FakeServer (below) stands in for the Messages API behind httpx2.MockTransport, the transport
  of the SDK's HTTP library. It answers from a script with the server-sent events the API
  streams, and records every request, so a test can check exactly what was sent, and how often.
* The real SDK (anthropic 2.x) sits between the provider and the fake server, so the tests
  prove the provider against the SDK it ships with, not against a stub of it.
* sleep= records each retry wait instead of waiting, and rng=random.Random(0) fixes the jitter.
* The `clean_env` fixture removes every ANTHROPIC_* variable and moves the home folder (where
  the SDK looks for an `ant auth login` profile) to an empty one, so no credential on the
  machine leaks in.

The module needs the optional extra (pip install 'meshloop[anthropic]'): where it is missing,
as in the lowest-dependency CI job, the whole module is skipped. Async tests are marked one by
one (pytest-asyncio strict mode).
"""

from __future__ import annotations

import asyncio
import base64
import email.utils
import json
import logging
import math
import os
import random
import subprocess
import sys
import time
import traceback
import urllib.parse
from collections.abc import AsyncIterator, Awaitable
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, TypeVar

import pytest
from pydantic import BaseModel

import meshloop
from meshloop import Agent, StopReason, tool
from meshloop.errors import ConfigError, ProviderError
from meshloop.providers import AnthropicProvider, OpenAICompatible, StreamingProvider, resolve
from meshloop.types import (
    AssistantMessage,
    ModelRequest,
    ModelUsage,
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

anthropic = pytest.importorskip("anthropic")
httpx2 = pytest.importorskip("httpx2")

T = TypeVar("T")

KEY = "sk-ant-test-Zx9/Qw+Er7=="  # "/", "+" and "=" change when JSON- or URL-encoded
URL = "https://claude.test"
MODEL = "claude-opus-5-5"
HELLO = ModelRequest(model=MODEL, messages=(UserMessage(content="Say hello."),))
PRICE_TOOL = ToolSchema(
    name="get_price",
    description="Price of one unit of an item, in USD.",
    parameters={"type": "object", "properties": {"item": {"type": "string"}}},
)


# ---------------------------------------------------------------------------------------------
# The fake server: SSE bodies the way the Messages API streams them
# ---------------------------------------------------------------------------------------------


def sse(*events: dict[str, Any]) -> bytes:
    """Server-sent events. The SDK reads only events with an ``event:`` line."""
    return "".join(f"event: {e['type']}\ndata: {json.dumps(e)}\n\n" for e in events).encode()


def message_start(model: str = MODEL, usage: dict[str, Any] | None = None) -> dict[str, Any]:
    return {
        "type": "message_start",
        "message": {
            "id": "msg_01",
            "type": "message",
            "role": "assistant",
            "model": model,
            "content": [],
            "stop_reason": None,
            "stop_sequence": None,
            "usage": usage or {"input_tokens": 100, "output_tokens": 1},
        },
    }


def started(index: int, block: dict[str, Any]) -> dict[str, Any]:
    return {"type": "content_block_start", "index": index, "content_block": block}


def delta(index: int, piece: dict[str, Any], **extra: Any) -> dict[str, Any]:
    return {"type": "content_block_delta", "index": index, "delta": piece, **extra}


def stopped(index: int, **extra: Any) -> dict[str, Any]:
    return {"type": "content_block_stop", "index": index, **extra}


def text(index: int, *pieces: str) -> list[dict[str, Any]]:
    return [
        started(index, {"type": "text", "text": ""}),
        *(delta(index, {"type": "text_delta", "text": p}) for p in pieces),
        stopped(index),
    ]


def thinking(index: int, thought: str, signature: str) -> list[dict[str, Any]]:
    return [
        started(index, {"type": "thinking", "thinking": "", "signature": ""}),
        delta(index, {"type": "thinking_delta", "thinking": thought}),
        delta(index, {"type": "signature_delta", "signature": signature}),
        stopped(index),
    ]


def tool_use(index: int, call_id: str, name: str, *pieces: str) -> list[dict[str, Any]]:
    return [
        started(index, {"type": "tool_use", "id": call_id, "name": name, "input": {}}),
        *(delta(index, {"type": "input_json_delta", "partial_json": p}) for p in pieces),
        stopped(index),
    ]


def fallback(index: int, src: str, dst: str) -> list[dict[str, Any]]:
    block = {
        "type": "fallback",
        "from": {"model": src},
        "to": {"model": dst},
        "trigger": {"type": "refusal", "category": "cyber"},
    }
    return [started(index, block), stopped(index)]


def message_end(
    stop_reason: str = "end_turn",
    usage: dict[str, Any] | None = None,
    details: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    return [
        {
            "type": "message_delta",
            "delta": {"stop_reason": stop_reason, "stop_sequence": None, "stop_details": details},
            "usage": usage or {"output_tokens": 20},
        },
        {"type": "message_stop"},
    ]


def reply(
    *blocks: list[dict[str, Any]],
    stop_reason: str = "end_turn",
    model: str = MODEL,
    usage: dict[str, Any] | None = None,
    final_usage: dict[str, Any] | None = None,
    details: dict[str, Any] | None = None,
) -> bytes:
    """A whole streamed reply: message_start, the blocks' events, message_delta, message_stop."""
    events = [message_start(model, usage)]
    for block in blocks:
        events += block
    return sse(*events, *message_end(stop_reason, final_usage, details))


HI = reply(text(0, "Hel", "lo!"))


def status(code: int, error_type: str = "api_error", **headers: str) -> httpx2.Response:
    body = {"type": "error", "error": {"type": error_type, "message": f"status {code}"}}
    return httpx2.Response(code, json=body, headers=headers)


class Drip(httpx2.AsyncByteStream):
    """A response body that sends ``chunks`` and then fails with ``then``, never ends
    (``hang``), or just ends. ``ended`` says it was read to its end, ``closed`` that it was
    closed; ``hung_at`` and ``closed_at`` say when it began to send nothing, and when it was
    closed (``time.monotonic()``)."""

    def __init__(
        self, chunks: list[bytes], then: Exception | None = None, *, hang: bool = False
    ) -> None:
        self.chunks, self.then, self.hang = chunks, then, hang
        self.ended = self.closed = False
        self.hung_at = self.closed_at = 0.0

    async def __aiter__(self) -> AsyncIterator[bytes]:
        for chunk in self.chunks:
            yield chunk
        if self.hang:
            self.hung_at = time.monotonic()
            await asyncio.Event().wait()  # nothing more, and no end either
        if self.then is not None:
            raise self.then
        self.ended = True

    async def aclose(self) -> None:
        self.closed = True
        self.closed_at = time.monotonic()


def streamed(body: Drip) -> httpx2.Response:
    """A 200 event stream whose body is ``body``."""
    return httpx2.Response(200, headers={"content-type": "text/event-stream"}, stream=body)


class FakeServer:
    """Answers each request with the next item of ``answers`` (the last one repeats): SSE bytes
    (a 200 stream), an httpx2.Response, or an exception the transport raises."""

    def __init__(self, *answers: bytes | httpx2.Response | Exception) -> None:
        self.answers = list(answers)
        self.requests: list[httpx2.Request] = []

    def handler(self, request: httpx2.Request) -> httpx2.Response:
        self.requests.append(request)
        answer = self.answers.pop(0) if len(self.answers) > 1 else self.answers[0]
        if isinstance(answer, Exception):
            raise answer
        if isinstance(answer, httpx2.Response):
            return answer
        return httpx2.Response(200, headers={"content-type": "text/event-stream"}, content=answer)

    @property
    def bodies(self) -> list[dict[str, Any]]:
        return [json.loads(r.content) for r in self.requests]


def make_provider(server: FakeServer, **options: Any) -> tuple[AnthropicProvider, list[float]]:
    """A provider that talks to ``server`` and records its retry waits instead of sleeping."""
    waits: list[float] = []

    async def sleep(seconds: float) -> None:
        waits.append(seconds)

    settings: dict[str, Any] = {"api_key": KEY, "base_url": URL, "sleep": sleep}
    settings |= {"rng": random.Random(0), "transport": httpx2.MockTransport(server.handler)}
    return AnthropicProvider(**(settings | options)), waits


class Tokens:
    """A ``credentials=`` provider, as a sign-in uses: each call gives the next token (the last
    one repeats), and ``forced`` records whether the SDK asked for a fresh one."""

    def __init__(self, *tokens: str) -> None:
        self.tokens, self.forced = list(tokens), []

    def __call__(self, *, force_refresh: bool = False) -> Any:
        from anthropic.lib.credentials import AccessToken

        self.forced.append(force_refresh)
        token = self.tokens.pop(0) if len(self.tokens) > 1 else self.tokens[0]
        return AccessToken(token=token, expires_at=None)


def token_client(tokens: Tokens, handler: Any) -> Any:
    """An AsyncAnthropic that signs each request with the next token from ``tokens``."""
    return anthropic.AsyncAnthropic(
        credentials=tokens,
        base_url=URL,
        http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(handler)),
    )


async def bounded(awaitable: Awaitable[T], seconds: float = 5.0) -> T:
    """Await with a deadline, so a bug that waits forever fails the test instead of hanging it."""
    async with asyncio.timeout(seconds):
        return await awaitable


async def collect(provider: AnthropicProvider, request: ModelRequest) -> list[Any]:
    return [item async for item in provider.stream(request)]


@pytest.fixture(autouse=True)
def clean_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Any) -> None:
    """No credential, address or profile from the machine running the tests."""
    for name in (
        "ANTHROPIC_API_KEY",
        "ANTHROPIC_AUTH_TOKEN",
        "ANTHROPIC_BASE_URL",
        "ANTHROPIC_CUSTOM_HEADERS",
        "ANTHROPIC_PROFILE",
        "ANTHROPIC_IDENTITY_TOKEN",
        "ANTHROPIC_IDENTITY_TOKEN_FILE",
        "ANTHROPIC_FEDERATION_RULE_ID",
        "ANTHROPIC_ORGANIZATION_ID",
        "ANTHROPIC_SERVICE_ACCOUNT_ID",
        "ANTHROPIC_WORKSPACE_ID",
        "ANTHROPIC_SCOPE",
        "ANTHROPIC_CONFIG_DIR",
        "MESHLOOP_ANTHROPIC_BASE_URL",
    ):
        monkeypatch.delenv(name, raising=False)
    for name in ("HOME", "USERPROFILE", "APPDATA"):  # no profile from `ant auth login`
        monkeypatch.setenv(name, str(tmp_path))


# ---------------------------------------------------------------------------------------------
# 1. What it is, and how it is made
# ---------------------------------------------------------------------------------------------


def test_the_provider_streams_writes_its_own_dialect_and_reports_no_cost():
    """The agent reads these: a streaming provider, the dialect its states carry, and that a
    budget needs prices= because Anthropic reports tokens but never a cost (LEAD-1)."""
    provider, _ = make_provider(FakeServer(HI))
    assert isinstance(provider, StreamingProvider)
    assert (provider.dialect, AnthropicProvider.reports_cost) == ("anthropic-messages", False)
    assert KEY not in repr(provider)


def test_import_meshloop_does_not_import_the_sdk():
    """The extra is optional: meshloop, and its providers package, load without touching it."""
    code = (
        "import sys, meshloop, meshloop.providers; "
        "assert 'anthropic' not in sys.modules and 'httpx2' not in sys.modules, sorted(sys.modules)"
    )
    src = str(Path(meshloop.__file__).parents[1])
    env = {**os.environ, "PYTHONPATH": src + os.pathsep + os.environ.get("PYTHONPATH", "")}
    subprocess.run([sys.executable, "-c", code], check=True, timeout=60, env=env)


def test_without_the_sdk_the_provider_is_a_config_error_naming_the_extra(monkeypatch):
    """A missing package fails when the provider is made, and the message says what to install."""
    monkeypatch.setitem(sys.modules, "anthropic", None)  # makes `import anthropic` fail
    with pytest.raises(ConfigError, match=r"pip install 'meshloop\[anthropic\]'"):
        AnthropicProvider(api_key=KEY)
    with pytest.raises(ConfigError, match=r"pip install 'meshloop\[anthropic\]'"):
        resolve("anthropic/claude-opus-5-5", api_key=KEY)


def test_no_credentials_is_a_config_error_that_says_how_to_sign_in():
    """With no key, token or profile anywhere, the provider fails at once, not at the first call."""
    with pytest.raises(ConfigError, match=r"ant auth login.*ANTHROPIC_API_KEY.*api_key="):
        AnthropicProvider()


@pytest.mark.parametrize(
    ("options", "says"),
    [
        pytest.param({"cache": "10m"}, "cache must be one of", id="cache-lifetime"),
        pytest.param({"fallbacks": "claude-opus-4-8"}, "for one model write", id="bare-string"),
        pytest.param({"fallbacks": {"model": "x"}}, "a list of model names", id="dict"),
        pytest.param({"fallbacks": 5}, "a list of model names", id="number"),
        pytest.param({"fallbacks": []}, "one model or more", id="no-fallbacks"),
        pytest.param({"fallbacks": ["a", "a"]}, "each once", id="repeated-fallback"),
        pytest.param({"thinking": "enabled"}, "thinking must be one of", id="thinking-enabled"),
        pytest.param(
            {"thinking": None, "thinking_display": "summarized"}, "needs thinking", id="display"
        ),
        pytest.param({"eager_input_streaming": "yes"}, "True or False", id="eager-flag"),
        pytest.param({"default_max_tokens": 0}, "default_max_tokens", id="max-tokens"),
        pytest.param({"max_retries": -1}, "max_retries", id="retries"),
        pytest.param({"max_retries": True}, "max_retries", id="retries-bool"),
        pytest.param({"timeout_s": 0}, "timeout_s", id="timeout"),
        pytest.param({"timeout_s": math.inf}, "timeout_s", id="timeout-inf"),
        pytest.param({"api_key": "sk-ant one"}, "cannot be sent", id="key-with-space"),
        pytest.param({"base_url": "ftp://claude.test"}, "http:// or https://", id="url"),
    ],
)
def test_settings_that_cannot_work_are_config_errors(options, says):
    """Each of these could never work, so it fails when the provider is made, saying why."""
    settings = {"api_key": KEY, "base_url": URL} | options
    with pytest.raises(ConfigError, match=says):
        AnthropicProvider(**settings)


def test_a_key_that_is_not_a_string_is_a_config_error_that_does_not_show_it():
    """bytes read from a file are a key all the same, so the message names only the type."""
    with pytest.raises(ConfigError, match="api_key must be a string, got a bytes") as caught:
        AnthropicProvider(api_key=KEY.encode(), base_url=URL)
    assert KEY not in str(caught.value)


def test_a_client_passed_in_cannot_come_with_its_own_key_address_or_transport():
    """The client carries those; a second copy next to it would be ignored, so it is refused."""
    client = anthropic.AsyncAnthropic(api_key=KEY, base_url=URL)
    with pytest.raises(ConfigError, match="to the client you pass in"):
        AnthropicProvider(client=client, api_key=KEY)


def test_a_synchronous_client_is_refused():
    """anthropic.Anthropic() would block the event loop for the whole reply."""
    with pytest.raises(ConfigError, match=r"must be an asynchronous client.*got Anthropic"):
        AnthropicProvider(client=anthropic.Anthropic(api_key=KEY, base_url=URL))


def test_resolve_anthropic_reads_the_key_and_forwards_the_options(monkeypatch):
    """ "anthropic/<model>" is an AnthropicProvider with ANTHROPIC_API_KEY and the options given;
    MESHLOOP_ANTHROPIC_BASE_URL moves it, as it moves the presets."""
    monkeypatch.setenv("ANTHROPIC_API_KEY", KEY)
    monkeypatch.setenv("MESHLOOP_ANTHROPIC_BASE_URL", "https://proxy.test/anthropic")

    provider, model = resolve("anthropic/claude-opus-5-5", cache="1h", fallbacks="default")

    assert isinstance(provider, AnthropicProvider)
    assert (model, provider.cache, provider.fallbacks) == ("claude-opus-5-5", "1h", "default")
    assert provider.base_url.startswith("https://proxy.test/anthropic")
    assert KEY in provider._secrets  # the key it will send is the one it redacts
    with pytest.raises(TypeError):
        resolve("anthropic/claude-opus-5-5", read_timeout_s=5)  # an OpenAICompatible option


def test_resolve_anthropic_without_any_credential_is_a_config_error():
    """As for a preset that needs a key: the agent cannot be built, rather than failing later."""
    with pytest.raises(ConfigError, match="no Anthropic credentials"):
        resolve("anthropic/claude-opus-5-5")
    with pytest.raises(ConfigError, match="no Anthropic credentials"):
        Agent("anthropic/claude-opus-5-5")


def test_resolve_with_a_base_url_still_means_an_openai_compatible_server():
    """base_url= keeps its rule: any OpenAI-compatible server, the model string as written."""
    provider, model = resolve("anthropic/claude-opus-5-5", base_url="http://localhost:8000/v1")
    assert isinstance(provider, OpenAICompatible)
    assert model == "anthropic/claude-opus-5-5"


def test_an_unknown_provider_prefix_lists_anthropic_among_the_choices():
    with pytest.raises(ConfigError, match="anthropic"):
        resolve("acme/llama3")


def test_resolve_with_a_client_reads_neither_variable(monkeypatch):
    """The client carries its own key and address. Read from the environment and passed next to
    it, they would make the provider refuse a setup the caller never got wrong."""
    monkeypatch.setenv("ANTHROPIC_API_KEY", KEY)
    monkeypatch.setenv("MESHLOOP_ANTHROPIC_BASE_URL", "https://proxy.test/anthropic")
    client = anthropic.AsyncAnthropic(api_key=KEY, base_url=URL)

    provider, model = resolve("anthropic/claude-opus-5-5", client=client, cache="off")

    assert isinstance(provider, AnthropicProvider)
    assert (model, provider.cache) == ("claude-opus-5-5", "off")
    assert provider.base_url == str(client.base_url)  # the client's address, not the variable's
    with pytest.raises(ConfigError, match="to the client you pass in"):
        resolve("anthropic/claude-opus-5-5", client=client, api_key=KEY)  # both given: refused


@pytest.mark.parametrize(
    ("base_url", "says"),
    [
        pytest.param("https://me:hunter2secret@gw.test/anthropic", "user name or", id="password"),
        pytest.param("https://tok3nSECRET@gw.test/anthropic", "user name or", id="token-as-user"),
        pytest.param("https://gw.test/anthropic?key=SECRETVALUE", "a query or", id="query"),
        pytest.param("https://gw.test/anthropic#SECRETVALUE", "a query or", id="fragment"),
        pytest.param("ftp://me:hunter2secret@gw.test", "http:// or https://", id="scheme"),
        pytest.param("https://[::1/anthropic", "http:// or https://", id="unreadable"),
    ],
)
def test_a_base_url_that_cannot_work_is_a_config_error_that_shows_no_credential(base_url, says):
    """A user name and password would go out as Basic credentials in place of the key, and the SDK
    adds the request's path after a query, so neither can ever work. The message names the
    address without the parts that can be credentials."""
    with pytest.raises(ConfigError, match=says) as raised:
        AnthropicProvider(api_key=KEY, base_url=base_url)
    for secret in ("hunter2secret", "tok3nSECRET", "SECRETVALUE"):
        assert secret not in str(raised.value)


@pytest.mark.asyncio
async def test_a_password_in_an_address_from_the_environment_or_a_client_is_never_shown(
    monkeypatch,
):
    """ANTHROPIC_BASE_URL and a client passed in are not checked like base_url=, so a password in
    their address is kept out of repr, base_url and every error message."""
    monkeypatch.setenv("ANTHROPIC_BASE_URL", "https://me:hunter2secret@gw.test/anthropic")

    def echo(request: httpx2.Request) -> httpx2.Response:
        message = f"proxy refused me:hunter2secret ({request.headers['authorization']})"
        body = {"type": "error", "error": {"type": "invalid_request_error", "message": message}}
        return httpx2.Response(400, json=body)

    from_env = AnthropicProvider(api_key=KEY, transport=httpx2.MockTransport(echo))
    client = anthropic.AsyncAnthropic(
        api_key=KEY,
        base_url="https://me:hunter2secret@gw.test/anthropic?sig=SECRETVALUE",
        http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(echo)),
    )
    passed = AnthropicProvider(client=client)

    assert from_env.base_url == "https://***@gw.test/anthropic/"
    assert passed.base_url.startswith("https://***@gw.test/anthropic?sig=***")
    for provider in (from_env, passed):
        assert "hunter2secret" not in repr(provider) and "SECRETVALUE" not in repr(provider)
        with pytest.raises(ProviderError) as raised:
            await bounded(provider.complete(HELLO))
        assert "hunter2secret" not in str(raised.value)
        assert "***" in str(raised.value)
    await client.close()


@pytest.mark.asyncio
async def test_a_query_value_in_an_address_from_the_environment_or_a_client_is_never_shown(
    monkeypatch,
):
    """ANTHROPIC R3: a query value of such an address was masked in repr and base_url, but a server that echoes the address it was sent to showed it in the ProviderError. A value that may be a credential (under a name that says so, or long) is redacted from every message; a short one is no key, and stays."""
    monkeypatch.setenv("ANTHROPIC_BASE_URL", "https://gw.test/anthropic?sig=SECRETVALUE&v=2")

    def echo(request: httpx2.Request) -> httpx2.Response:
        body = {
            "type": "error",
            "error": {"type": "not_found_error", "message": f"no {request.url}"},
        }
        return httpx2.Response(404, json=body)

    from_env = AnthropicProvider(api_key=KEY, transport=httpx2.MockTransport(echo))
    client = anthropic.AsyncAnthropic(
        api_key=KEY,
        base_url="https://gw.test/anthropic?route=" + "R" * 24,
        http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(echo)),
    )
    passed = AnthropicProvider(client=client)

    shown = {from_env: ("SECRETVALUE", "?sig=***&v=2"), passed: ("R" * 24, "?route=***")}
    for provider, (secret, masked) in shown.items():
        with pytest.raises(ProviderError) as raised:
            await bounded(provider.complete(HELLO))
        message = str(raised.value)
        assert secret not in message and masked in message, message
    await client.close()


def query_read_as_a_form(request: httpx2.Request) -> str:
    """The sig value as most servers read a query: %2B is a '+', and a '+' is a space."""
    return request.url.params["sig"]


def query_read_percent_decoded(request: httpx2.Request) -> str:
    """The sig value with its percent escapes decoded, and a '+' kept."""
    raw = request.url.query.decode().partition("sig=")[2].partition("&")[0]
    return urllib.parse.unquote(raw)


def basic_credentials(request: httpx2.Request) -> str:
    """The user name and password the address gave, as a proxy reads them."""
    return base64.b64decode(request.headers["authorization"].removeprefix("Basic ")).decode()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("address", "heard", "forms"),
    [
        pytest.param(
            "https://gw.test/anthropic?sig=abc%2Bdef+ghijk&v=2",
            query_read_as_a_form,
            ("abc%2Bdef+ghijk", "abc+def ghijk"),
            id="a query value read as a form",
        ),
        pytest.param(
            "https://gw.test/anthropic?sig=abc%2Bdef+ghijk&v=2",
            query_read_percent_decoded,
            ("abc%2Bdef+ghijk", "abc+def+ghijk"),
            id="a query value read percent-decoded",
        ),
        pytest.param(
            "https://me:hunter2%40secret@gw.test/anthropic",
            basic_credentials,
            ("hunter2%40secret", "hunter2@secret"),
            id="a password read from the basic credentials",
        ),
        pytest.param(
            "https://gw.test/anthropic?sig=%41%42%43%44%45%46%47%48&v=2",
            query_read_as_a_form,
            ("%41%42%43%44%45%46%47%48", "ABCDEFGH"),
            id="a query value that decodes to 8 characters, the shortest key",
        ),
    ],
)
async def test_a_credential_in_an_address_is_never_shown_as_the_server_decoded_it(
    monkeypatch, address, heard, forms
):
    """ANTHROPIC R3: a server reads the address it was sent to decoded (a query as a form, where %2B is a '+' and a '+' is a space; a password from the Basic credentials, where %40 is an '@'), and may quote what it read. Each form of a credential is redacted, not only the one written in the address. A query value was redacted percent-decoded only, so a server that read it as a form showed it."""
    monkeypatch.setenv("ANTHROPIC_BASE_URL", address)

    def echo(request: httpx2.Request) -> httpx2.Response:
        message = f"refused {heard(request)!r} for {request.url}"
        body = {"type": "error", "error": {"type": "permission_error", "message": message}}
        return httpx2.Response(403, json=body)

    provider = AnthropicProvider(api_key=KEY, transport=httpx2.MockTransport(echo))
    with pytest.raises(ProviderError) as raised:
        await bounded(provider.complete(HELLO))

    message = str(raised.value)
    assert "refused '" in message and "***" in message, message
    assert not [form for form in forms if form in message], message


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("query", "name", "words"),
    [
        pytest.param(
            "sig=%41%42%43%44&v=2",
            "sig",
            "unknown field ABCDEF",
            id="percent escapes that decode to 4 characters",
        ),
        pytest.param(
            "session=+%2B+%2B+%2B&v=2",
            "session",
            "the lines '++++++++' and ' + + + +' are not JSON",
            id="a form that decodes to 6 characters",
        ),
        pytest.param(
            "session=+++++abc&v=2",
            "session",
            "column 3:     abcdef",
            id="a form that decodes to 8 characters, 3 of them not spaces",
        ),
    ],
)
async def test_a_query_value_that_decodes_to_under_8_characters_blanks_out_no_word(
    monkeypatch, query, name, words
):
    """V1-1: a query value under 8 characters is no key, and redacting it would blank out every word that holds it, so it is never redacted. Only the value as written was held to that floor, and its decoded forms were redacted whatever their length: %41%42%43%44 is 12 characters, but decoded it is ABCD, so a server's "unknown field ABCDEF" read "unknown field ***EF". Each form is held to the floor now, spaces aside; the value as written is long enough, so it is still redacted where the server echoes the address."""
    monkeypatch.setenv("ANTHROPIC_BASE_URL", f"https://gw.test/anthropic?{query}")

    def echo(request: httpx2.Request) -> httpx2.Response:
        message = f"{words} (at {request.url})"
        body = {"type": "error", "error": {"type": "invalid_request_error", "message": message}}
        return httpx2.Response(400, json=body)

    provider = AnthropicProvider(api_key=KEY, transport=httpx2.MockTransport(echo))
    with pytest.raises(ProviderError) as raised:
        await bounded(provider.complete(HELLO))

    message = str(raised.value)
    assert words in message and f"?{name}=***&v=2" in message, message


@pytest.mark.asyncio
async def test_by_default_each_wait_for_the_reply_is_600_seconds_and_connecting_10():
    """A long reply streams with pauses between its parts; 600 seconds covers the longest, while a
    host that is down fails within seconds."""
    server = FakeServer(HI)
    provider, _ = make_provider(server)

    await bounded(provider.complete(HELLO))

    assert server.requests[0].extensions["timeout"] == {
        "connect": 10.0,
        "read": 600.0,
        "write": 600.0,
        "pool": 600.0,
    }


# ---------------------------------------------------------------------------------------------
# 2. The request: the exact body for each setting
# ---------------------------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_a_plain_request_streams_with_caching_and_adaptive_thinking():
    """The body of the simplest call, field by field: streamed, the system prompt as a text block
    with the cache breakpoint, the automatic breakpoint, adaptive thinking, max_tokens."""
    server = FakeServer(HI)
    provider, _ = make_provider(server)
    request = ModelRequest(
        model=MODEL,
        messages=(SystemMessage(content="Be brief."), UserMessage(content="Say hello.")),
    )

    await bounded(provider.complete(request))

    (sent,) = server.requests
    assert (sent.method, sent.url.path) == ("POST", "/v1/messages")
    assert sent.headers["authorization"] == f"Bearer {KEY}"
    assert sent.headers["x-stainless-retry-count"] == "0"  # the SDK does not retry on its own
    assert json.loads(sent.content) == {
        "model": MODEL,
        "max_tokens": 32_000,
        "stream": True,
        "system": [
            {
                "type": "text",
                "text": "Be brief.",
                "cache_control": {"type": "ephemeral", "ttl": "5m"},
            }
        ],
        "cache_control": {"type": "ephemeral", "ttl": "5m"},
        "messages": [{"role": "user", "content": "Say hello."}],
        "thinking": {"type": "adaptive"},
    }


@pytest.mark.parametrize(
    ("settings", "expected"),
    [
        pytest.param({"tool_choice": "auto"}, {"tool_choice": {"type": "auto"}}, id="auto"),
        pytest.param({"tool_choice": "none"}, {"tool_choice": {"type": "none"}}, id="none"),
        pytest.param({"tool_choice": "required"}, {"tool_choice": {"type": "any"}}, id="required"),
        pytest.param(
            {"tool_choice": NamedToolChoice(name="get_price")},
            {"tool_choice": {"type": "tool", "name": "get_price"}},
            id="named",
        ),
        pytest.param(
            {"parallel_tool_calls": False},
            {"tool_choice": {"type": "auto", "disable_parallel_tool_use": True}},
            id="one-call-at-a-time",
        ),
        pytest.param(
            {"tool_choice": "required", "parallel_tool_calls": False},
            {"tool_choice": {"type": "any", "disable_parallel_tool_use": True}},
            id="required-one-call",
        ),
        pytest.param(
            {"tool_choice": "none", "parallel_tool_calls": False},
            {"tool_choice": {"type": "none"}},
            id="none-takes-no-parallel-flag",
        ),
        pytest.param({"parallel_tool_calls": True}, {}, id="parallel-is-the-default"),
        pytest.param(
            {"reasoning_effort": "xhigh"}, {"output_config": {"effort": "xhigh"}}, id="effort"
        ),
        pytest.param(
            {"response_format": ResponseFormat(name="answer", json_schema={"type": "object"})},
            {"output_config": {"format": {"type": "json_schema", "schema": {"type": "object"}}}},
            id="structured-output-without-name-or-strict",
        ),
        pytest.param(
            {"metadata": {"user_id": "u-42", "team": "search"}},
            {"metadata": {"user_id": "u-42"}},
            id="metadata-keeps-only-user-id",
        ),
        pytest.param({"metadata": {"team": "search"}}, {}, id="metadata-without-user-id"),
        pytest.param({"max_output_tokens": 512}, {"max_tokens": 512}, id="max-output-tokens"),
    ],
)
@pytest.mark.asyncio
async def test_each_request_setting_maps_to_its_messages_api_field(settings, expected):
    """Every ModelRequest setting lands in the Messages API's own field, and nothing else changes. The model is one that takes a forced tool_choice (X2: the newest ones refuse it; see below)."""
    server = FakeServer(HI)
    provider, _ = make_provider(server, cache="off")
    request = ModelRequest(
        model=FORCE_TAKER, messages=HELLO.messages, tools=(PRICE_TOOL,), **settings
    )

    await bounded(provider.complete(request))

    body = server.bodies[0]
    assert body["max_tokens"] == expected.get("max_tokens", 32_000)
    always = {"model", "max_tokens", "stream", "messages", "tools", "thinking"}
    assert {k: v for k, v in body.items() if k not in always} == {
        k: v for k, v in expected.items() if k != "max_tokens"
    }


# X2: the API reference says a forced tool_choice ({type: "any"} or {type: "tool"}) is a 400
# on these models; Claude Opus 5, Claude Sonnet 5 and older ones take it.
FORCE_REFUSERS = [
    "claude-opus-5-5",
    "claude-sonnet-5-5",
    "claude-fable-5-2",
    "claude-mythos-5-2",
    "claude-fable-5-1",
    "claude-mythos-5-1",
]
FORCE_TAKER = "claude-opus-5"


@pytest.mark.parametrize(
    "model",
    [
        *FORCE_REFUSERS,
        pytest.param("claude-opus-5-5-20261201", id="dated"),
        pytest.param("us.anthropic.claude-sonnet-5-5-v1:0", id="bedrock-id"),
        pytest.param("claude-opus-5-5[1m]", id="long-context"),
    ],
)
@pytest.mark.parametrize(
    ("settings", "sent"),
    [
        pytest.param({"tool_choice": "required"}, {"type": "auto"}, id="required"),
        pytest.param(
            {"tool_choice": NamedToolChoice(name="get_price")}, {"type": "auto"}, id="named"
        ),
        pytest.param(
            {"tool_choice": "required", "parallel_tool_calls": False},
            {"type": "auto", "disable_parallel_tool_use": True},
            id="required-one-call",
        ),
    ],
)
@pytest.mark.asyncio
async def test_a_forced_tool_choice_goes_as_auto_to_a_model_that_refuses_it(
    model, settings, sent, caplog
):
    """X2 (default taken 2026-12-26, owner to confirm): the request used to go out as {type: "any"} or {type: "tool"}, and the model answered with a 400 at the first call, so a run with tool_choice="required" on Claude Opus 5.5 failed at once. It now goes as auto, which the API reference advises (steer with the prompt instead), with one warning that says so."""
    server = FakeServer(HI, HI)
    provider, _ = make_provider(server, cache="off")
    request = ModelRequest(model=model, messages=HELLO.messages, tools=(PRICE_TOOL,), **settings)
    with caplog.at_level(logging.WARNING, logger="meshloop.providers.anthropic"):
        await bounded(provider.complete(request))
        await bounded(provider.complete(request))
    assert [body["tool_choice"] for body in server.bodies] == [sent, sent]
    warned = [r for r in caplog.records if "tool_choice" in r.getMessage()]
    assert len(warned) == 1 and model in warned[0].getMessage()


@pytest.mark.parametrize(
    "model", [FORCE_TAKER, "claude-sonnet-5", "claude-haiku-5-5", "claude-opus-5-50"]
)
@pytest.mark.asyncio
async def test_a_forced_tool_choice_goes_as_it_is_to_a_model_that_takes_it(model, caplog):
    """X2: only the models the API reference names lose the forced choice; every other model gets {type: "any"} as asked, with no warning."""
    server = FakeServer(HI)
    provider, _ = make_provider(server, cache="off")
    request = ModelRequest(
        model=model, messages=HELLO.messages, tools=(PRICE_TOOL,), tool_choice="required"
    )
    with caplog.at_level(logging.WARNING, logger="meshloop.providers.anthropic"):
        await bounded(provider.complete(request))
    assert server.bodies[0]["tool_choice"] == {"type": "any"}
    assert not [r for r in caplog.records if "tool_choice" in r.getMessage()]


@pytest.mark.asyncio
async def test_without_tools_no_tool_choice_is_sent():
    """The API refuses tool_choice without tools, and "auto" or "none" mean nothing then."""
    server = FakeServer(HI)
    provider, _ = make_provider(server)
    for settings in (
        {"tool_choice": "auto"},
        {"tool_choice": "none"},
        {"parallel_tool_calls": False},
    ):
        await bounded(
            provider.complete(ModelRequest(model=MODEL, messages=HELLO.messages, **settings))
        )
    assert all("tool_choice" not in body for body in server.bodies)


@pytest.mark.asyncio
async def test_tools_are_sent_with_their_schema_and_eager_input_streaming():
    """Each tool goes as name, description and input_schema, with eager_input_streaming so a long
    argument streams as it is written; the option leaves it out for a proxy that refuses it."""
    server = FakeServer(HI)
    provider, _ = make_provider(server)
    no_eager, _ = make_provider(server, eager_input_streaming=False)
    bare = ToolSchema(name="now", description="", parameters={"type": "object", "properties": {}})
    request = ModelRequest(model=MODEL, messages=HELLO.messages, tools=(PRICE_TOOL, bare))

    await bounded(provider.complete(request))
    await bounded(no_eager.complete(request))

    eager, plain = (body["tools"] for body in server.bodies)
    assert eager == [
        {
            "name": "get_price",
            "description": "Price of one unit of an item, in USD.",
            "input_schema": PRICE_TOOL.parameters,
            "eager_input_streaming": True,
        },
        {"name": "now", "input_schema": bare.parameters, "eager_input_streaming": True},
    ]
    assert plain == [
        {k: v for k, v in tool.items() if k != "eager_input_streaming"} for tool in eager
    ]


@pytest.mark.parametrize("cache", ["5m", "1h", "off"])
@pytest.mark.asyncio
async def test_cache_breakpoints_sit_on_the_last_system_block_and_at_the_top(cache):
    """One breakpoint on the last system block (it caches the tools and the system prompt) and the
    automatic one at the top level, both with the same lifetime; "off" sends neither."""
    server = FakeServer(HI)
    provider, _ = make_provider(server, cache=cache)
    request = ModelRequest(
        model=MODEL,
        messages=(
            SystemMessage(content="You are a shop assistant."),
            SystemMessage(content="Prices are in USD."),
            UserMessage(content="Say hello."),
        ),
    )

    await bounded(provider.complete(request))

    body = server.bodies[0]
    first, last = body["system"]
    assert first == {"type": "text", "text": "You are a shop assistant."}
    if cache == "off":
        assert last == {"type": "text", "text": "Prices are in USD."}
        assert "cache_control" not in body
    else:
        breakpoint_ = {"type": "ephemeral", "ttl": cache}
        assert last["cache_control"] == breakpoint_
        assert body["cache_control"] == breakpoint_
    assert "cache_control" not in json.dumps(body["messages"])


@pytest.mark.parametrize(
    ("options", "expected"),
    [
        pytest.param({}, {"type": "adaptive"}, id="adaptive-by-default"),
        pytest.param(
            {"thinking_display": "summarized"},
            {"type": "adaptive", "display": "summarized"},
            id="summaries",
        ),
        pytest.param(
            {"thinking_display": "omitted"}, {"type": "adaptive", "display": "omitted"}, id="none"
        ),
        pytest.param({"thinking": None}, None, id="no-thinking-field"),
    ],
)
@pytest.mark.asyncio
async def test_thinking_is_adaptive_or_left_out_never_switched_off(options, expected):
    """Claude Opus 5.5 and later refuse thinking "disabled" and budget_tokens, so neither is ever
    sent; thinking=None leaves the field out for a model that takes no adaptive thinking."""
    server = FakeServer(HI)
    provider, _ = make_provider(server, **options)

    await bounded(provider.complete(HELLO))

    assert server.bodies[0].get("thinking") == expected
    assert "budget_tokens" not in server.requests[0].content.decode()


@pytest.mark.parametrize(
    ("settings", "says"),
    [
        pytest.param({"temperature": 0.2}, "takes no temperature", id="temperature"),
        pytest.param({"reasoning_effort": "none"}, "no reasoning_effort 'none'", id="effort-none"),
        pytest.param({"reasoning_effort": "minimal"}, "'minimal'", id="effort-minimal"),
    ],
)
@pytest.mark.asyncio
async def test_a_setting_claude_cannot_honour_is_refused_before_sending(settings, says):
    """Sent, these would fail with HTTP 400 (or be quietly dropped); refused here, nothing is
    billed and the error says what to change."""
    server = FakeServer(HI)
    provider, _ = make_provider(server)
    request = ModelRequest(model=MODEL, messages=HELLO.messages, **settings)

    with pytest.raises(ProviderError, match=says) as raised:
        await bounded(provider.complete(request))

    assert (raised.value.retryable, raised.value.lost_attempts, server.requests) == (False, 0, [])


@pytest.mark.parametrize(
    "schema",
    [
        pytest.param({"type": "object", "maximum": float("nan")}, id="nan"),
        pytest.param({"type": "object", "description": "broken \udcff"}, id="lone-surrogate"),
    ],
)
@pytest.mark.asyncio
async def test_a_request_that_cannot_be_encoded_is_a_provider_error_not_a_crash(schema):
    """The SDK encodes the body outside its own error handling, so such a request would escape as
    a bare ValueError; it is a ProviderError (not retryable) and nothing is sent."""
    server = FakeServer(HI)
    provider, _ = make_provider(server)
    request = ModelRequest(
        model=MODEL,
        messages=HELLO.messages,
        tools=(ToolSchema(name="t", description="", parameters=schema),),
    )

    with pytest.raises(ProviderError, match="cannot be sent as JSON") as raised:
        await bounded(provider.complete(request))

    assert (raised.value.retryable, server.requests) == (False, [])


@pytest.mark.asyncio
async def test_the_results_of_consecutive_tool_calls_share_one_user_message():
    """The API wants every result of one turn's calls in the user message after it."""
    server = FakeServer(HI)
    provider, _ = make_provider(server)
    calls = (
        ToolCall(id="toolu_a", name="get_price", arguments='{"item": "a"}'),
        ToolCall(id="toolu_b", name="get_price", arguments='{"item": "b"}'),
    )
    request = ModelRequest(
        model=MODEL,
        messages=(
            UserMessage(content="Prices of a and b?"),
            AssistantMessage(content="Checking.", tool_calls=calls),
            ToolMessage(tool_call_id="toolu_a", content="1.0"),
            ToolMessage(tool_call_id="toolu_b", content=""),
        ),
    )

    await bounded(provider.complete(request))

    assert server.bodies[0]["messages"] == [
        {"role": "user", "content": "Prices of a and b?"},
        {
            "role": "assistant",
            "content": [
                {"type": "text", "text": "Checking."},
                {"type": "tool_use", "id": "toolu_a", "name": "get_price", "input": {"item": "a"}},
                {"type": "tool_use", "id": "toolu_b", "name": "get_price", "input": {"item": "b"}},
            ],
        },
        {
            "role": "user",
            "content": [
                {"type": "tool_result", "tool_use_id": "toolu_a", "content": "1.0"},
                {"type": "tool_result", "tool_use_id": "toolu_b"},
            ],
        },
    ]


@pytest.mark.asyncio
async def test_another_dialects_state_is_ignored_and_a_refusal_is_not_sent_back():
    """An "openai-chat" state means nothing to Claude: the message is built from its fields. A
    declined turn has no content, and the API takes no empty assistant message, so it is left
    out (the API joins the user turns around it)."""
    server = FakeServer(HI)
    provider, _ = make_provider(server)
    request = ModelRequest(
        model=MODEL,
        messages=(
            UserMessage(content="One"),
            AssistantMessage(
                content="Two",
                tool_calls=(ToolCall(id="c1", name="get_price", arguments="{not json"),),
                provider_state=ProviderState(dialect="openai-chat", data='{"message": {}}'),
            ),
            ToolMessage(tool_call_id="c1", content="bad arguments"),
            AssistantMessage(refusal="declined (cyber)"),
            UserMessage(content="Three"),
        ),
    )

    await bounded(provider.complete(request))

    assert server.bodies[0]["messages"] == [
        {"role": "user", "content": "One"},
        {
            "role": "assistant",
            "content": [
                {"type": "text", "text": "Two"},
                {"type": "tool_use", "id": "c1", "name": "get_price", "input": {}},
            ],
        },
        {
            "role": "user",
            "content": [{"type": "tool_result", "tool_use_id": "c1", "content": "bad arguments"}],
        },
        {"role": "user", "content": "Three"},
    ]


@pytest.mark.asyncio
async def test_another_dialects_state_is_never_sent_even_when_it_reads_as_anthropic_blocks():
    """Only this provider's own dialect is sent back as blocks: data from another provider means
    something else there, even when it happens to parse as a list of Anthropic blocks."""
    server = FakeServer(HI)
    provider, _ = make_provider(server)
    call = ToolCall(id="toolu_01", name="get_price", arguments='{"item": "USB-C cable"}')
    message = AssistantMessage(
        content="Let me check.",
        tool_calls=(call,),
        provider_state=ProviderState(dialect="openai-chat", data=json.dumps(TOOL_TURN_BLOCKS)),
    )

    await bounded(provider.complete(ModelRequest(model=MODEL, messages=(*HELLO.messages, message))))

    assert server.bodies[0]["messages"][1] == {
        "role": "assistant",
        "content": [
            {"type": "text", "text": "Let me check."},
            {
                "type": "tool_use",
                "id": "toolu_01",
                "name": "get_price",
                "input": {"item": "USB-C cable"},
            },
        ],
    }


@pytest.mark.asyncio
async def test_the_request_is_never_changed_and_every_attempt_sends_the_same_bytes():
    """Requests are rebuilt from the log and compared byte for byte; a retry must repeat the call.
    Every value the provider passes on (a tool's schema, the output schema) is built here, so no
    other test can have changed it first, and checked against what was written."""
    server = FakeServer(status(529, "overloaded_error"), HI)
    provider, _ = make_provider(server)
    schema = {"type": "object", "properties": {"item": {"type": "string"}}}
    request = ModelRequest(
        model=MODEL,
        messages=(SystemMessage(content="S"), *HELLO.messages),
        tools=(ToolSchema(name="get_price", description="Price.", parameters=schema),),
        response_format=ResponseFormat(name="answer", json_schema={"type": "object"}),
        metadata={"user_id": "u-1"},
    )
    before = request.model_dump()

    await bounded(provider.complete(request))

    assert request.model_dump() == before
    assert schema == {"type": "object", "properties": {"item": {"type": "string"}}}
    assert request.response_format is not None
    assert request.response_format.json_schema == {"type": "object"}
    first, second = server.requests
    assert first.content == second.content


# ---------------------------------------------------------------------------------------------
# 3. The reply: deltas and the ModelResponse
# ---------------------------------------------------------------------------------------------

TOOL_TURN = reply(
    thinking(0, "The user wants a price.", "sig-1"),
    text(1, "Let me ", "check."),
    tool_use(2, "toolu_01", "get_price", '{"item": ', '"USB-C cable"}'),
    stop_reason="tool_use",
    usage={
        "input_tokens": 50,
        "cache_read_input_tokens": 400,
        "cache_creation_input_tokens": 30,
        "output_tokens": 1,
    },
    final_usage={"output_tokens": 75},
)
TOOL_TURN_BLOCKS = [
    {"type": "thinking", "thinking": "The user wants a price.", "signature": "sig-1"},
    {"type": "text", "text": "Let me check."},
    {"type": "tool_use", "id": "toolu_01", "name": "get_price", "input": {"item": "USB-C cable"}},
]


@pytest.mark.asyncio
async def test_a_streamed_reply_becomes_deltas_then_the_full_response():
    """Thinking summaries, text and tool calls stream as they are written; the last item is the
    whole reply, with the tool call's arguments exactly as the model wrote them, the blocks kept
    for the next turn, and usage that counts cached tokens as input (ADR 0001)."""
    provider, _ = make_provider(FakeServer(TOOL_TURN))

    *deltas, response = await bounded(collect(provider, HELLO))

    assert deltas == [
        ReasoningDelta(text="The user wants a price."),
        TextDelta(text="Let me "),
        TextDelta(text="check."),
        ToolCallDelta(index=0, id="toolu_01", name="get_price"),
        ToolCallDelta(index=0, arguments='{"item": '),
        ToolCallDelta(index=0, arguments='"USB-C cable"}'),
    ]
    assert response.message.content == "Let me check."
    assert response.message.tool_calls == (
        ToolCall(id="toolu_01", name="get_price", arguments='{"item": "USB-C cable"}'),
    )
    assert response.message.provider_state.dialect == "anthropic-messages"
    assert json.loads(response.message.provider_state.data) == TOOL_TURN_BLOCKS
    assert response.usage == Usage(
        input_tokens=480, output_tokens=75, cache_read_tokens=400, cache_write_tokens=30
    )
    assert (response.finish_reason, response.model, response.cost_usd) == (
        "tool_calls",
        MODEL,
        None,
    )
    assert (response.usage_by_model, response.lost_attempts) == ((), 0)


@pytest.mark.asyncio
async def test_complete_returns_what_stream_ends_with():
    """complete() reads the same stream without showing it (the StreamingProvider contract)."""
    provider, _ = make_provider(FakeServer(TOOL_TURN))

    *_, streamed = await bounded(collect(provider, HELLO))
    completed = await bounded(provider.complete(HELLO))

    assert completed == streamed


@pytest.mark.parametrize(
    ("stop_reason", "finish_reason"),
    [
        ("end_turn", "stop"),
        ("stop_sequence", "stop"),
        ("tool_use", "tool_calls"),
        ("max_tokens", "length"),
        ("model_context_window_exceeded", "context_window"),
        ("pause_turn", "pause_turn"),
    ],
)
@pytest.mark.asyncio
async def test_stop_reasons_are_normalised(stop_reason, finish_reason):
    """The agent reads "length" as cut off and "stop" as done, whatever the provider called them. CTX-5: a full context window has a name of its own, since it read as the output-token limit and the advice that goes with that (raise max_output_tokens) makes it worse."""
    provider, _ = make_provider(FakeServer(reply(text(0, "Hi"), stop_reason=stop_reason)))
    response = await bounded(provider.complete(HELLO))
    assert response.finish_reason == finish_reason


@pytest.mark.parametrize(
    "usage",
    [
        pytest.param({"output_tokens": 1}, id="no-input-count"),
        # The SDK itself reads "12" as 12 and true as 1; these it passes on as they came.
        pytest.param({"input_tokens": "lots", "output_tokens": 1}, id="a-word"),
        pytest.param({"input_tokens": 12.5, "output_tokens": 1}, id="a-fraction"),
        pytest.param({"input_tokens": 10**30, "output_tokens": 1}, id="absurdly-large"),
        pytest.param({"input_tokens": 10**15 + 1, "output_tokens": 1}, id="over-10**15"),
        pytest.param(
            {"input_tokens": 5, "output_tokens": 1, "cache_read_input_tokens": -1}, id="negative"
        ),
    ],
)
@pytest.mark.asyncio
async def test_usage_is_unknown_when_the_counts_are_not_counts(usage):
    """None, never zeros: a reply whose tokens are unknown must not look free to a budget."""
    body = sse(message_start(usage=usage), *text(0, "Hi"), *message_end(usage={"output_tokens": 3}))
    provider, _ = make_provider(FakeServer(body))
    response = await bounded(provider.complete(HELLO))
    assert response.usage is None


@pytest.mark.asyncio
async def test_a_tool_call_with_no_arguments_gets_an_empty_object():
    """A tool without parameters may stream no input at all; "{}" is what the model asked for,
    and the deltas still add up to the final arguments."""
    body = reply(
        [
            started(0, {"type": "tool_use", "id": "toolu_x", "name": "now", "input": {}}),
            delta(0, {"type": "input_json_delta", "partial_json": ""}),
            stopped(0),
        ],
        stop_reason="tool_use",
    )
    provider, _ = make_provider(FakeServer(body))

    *deltas, response = await bounded(collect(provider, HELLO))

    assert response.message.tool_calls == (ToolCall(id="toolu_x", name="now", arguments="{}"),)
    assert deltas == [
        ToolCallDelta(index=0, id="toolu_x", name="now"),
        ToolCallDelta(index=0, arguments="{}"),
    ]


@pytest.mark.asyncio
async def test_cut_off_arguments_are_kept_as_written_for_the_toolbox_to_refuse():
    """A reply cut off inside a call's arguments keeps the partial text, so the toolbox reports
    bad arguments to the model; meshloop never runs a silently completed call."""
    body = reply(tool_use(0, "toolu_cut", "get_price", '{"item": "US'), stop_reason="max_tokens")
    provider, _ = make_provider(FakeServer(body))

    response = await bounded(provider.complete(HELLO))

    assert response.finish_reason == "length"
    assert response.message.tool_calls == (
        ToolCall(id="toolu_cut", name="get_price", arguments='{"item": "US'),
    )
    stored = json.loads(response.message.provider_state.data)
    assert stored == [{"type": "tool_use", "id": "toolu_cut", "name": "get_price", "input": {}}]


@pytest.mark.asyncio
async def test_an_incomplete_block_is_left_out_and_its_call_never_made():
    """The API marks a block it left out of the reply (incomplete: true); a fallback block that
    follows reuses its index. The call is not made, and the block is not sent back."""
    body = reply(
        text(0, "Sure."),
        [
            started(1, {"type": "tool_use", "id": "toolu_gone", "name": "get_price", "input": {}}),
            delta(1, {"type": "input_json_delta", "partial_json": '{"it'}),
            stopped(1, incomplete=True),
        ],
        fallback(1, MODEL, "claude-opus-4-8"),
        tool_use(2, "toolu_kept", "get_price", '{"item": "a"}'),
        stop_reason="tool_use",
    )
    provider, _ = make_provider(FakeServer(body))

    *deltas, response = await bounded(collect(provider, HELLO))

    assert response.message.tool_calls == (
        ToolCall(id="toolu_kept", name="get_price", arguments='{"item": "a"}'),
    )
    kinds = [b["type"] for b in json.loads(response.message.provider_state.data)]
    assert kinds == ["text", "fallback", "tool_use"]
    assert ToolCallDelta(index=0, id="toolu_kept", name="get_price") in deltas  # calls renumbered


@pytest.mark.asyncio
async def test_a_two_turn_run_sends_the_thinking_back_unchanged_with_the_renamed_tool_id():
    """Through a real Agent: the second request repeats the first reply's blocks exactly (Claude
    refuses or ignores edited thinking), except the tool call's id, which the agent renamed
    because the server sent none, in the tool_use block and in its result."""
    first = reply(
        thinking(0, "The user wants a price.", "sig-1"),
        text(1, "Let me check."),
        tool_use(2, "", "get_price", '{"item": ', '"USB-C cable"}'),
        stop_reason="tool_use",
    )
    server = FakeServer(first, reply(text(0, "It costs $4.")))
    provider, _ = make_provider(server)

    @tool
    def get_price(item: str) -> float:
        """Price of one unit of an item, in USD."""
        return 4.0

    agent = Agent(MODEL, provider=provider, tools=[get_price], system="You are a shop assistant.")
    result = await bounded(agent.arun("What does a USB-C cable cost?"))

    assert (result.stop_reason, result.answer) == (StopReason.ANSWER, "It costs $4.")
    one, two = server.bodies
    assert two["messages"][: len(one["messages"])] == one["messages"]
    assert two["messages"][len(one["messages"]) :] == [
        {
            "role": "assistant",
            "content": [
                {"type": "thinking", "thinking": "The user wants a price.", "signature": "sig-1"},
                {"type": "text", "text": "Let me check."},
                {
                    "type": "tool_use",
                    "id": "call_1_0",
                    "name": "get_price",
                    "input": {"item": "USB-C cable"},
                },
            ],
        },
        {
            "role": "user",
            "content": [{"type": "tool_result", "tool_use_id": "call_1_0", "content": "4.0"}],
        },
    ]
    assert (two["system"], two["tools"]) == (one["system"], one["tools"])
    assert result.prefix_breaks == 0


@pytest.mark.asyncio
async def test_stored_blocks_that_no_longer_match_the_calls_give_way_to_the_messages_fields():
    """The message's own fields win: a state whose tool calls do not line up with the message's
    is not sent; the message is built from its text and calls instead."""
    server = FakeServer(HI)
    provider, _ = make_provider(server)
    state = ProviderState(dialect="anthropic-messages", data=json.dumps(TOOL_TURN_BLOCKS))
    message = AssistantMessage(content="Let me check.", tool_calls=(), provider_state=state)

    await bounded(provider.complete(ModelRequest(model=MODEL, messages=(*HELLO.messages, message))))

    assert server.bodies[0]["messages"][1] == {
        "role": "assistant",
        "content": [{"type": "text", "text": "Let me check."}],
    }


@pytest.mark.parametrize(
    "arguments",
    [
        pytest.param('{"item": NaN}', id="nan"),
        pytest.param('{"item": -Infinity}', id="infinity"),
        pytest.param('{"n": 1e999}', id="too-large-for-a-float"),
    ],
)
@pytest.mark.asyncio
async def test_arguments_no_request_can_carry_are_kept_as_written_but_never_sent_back(arguments):
    """Python's JSON reader takes NaN and Infinity, and reads 1e999 as infinity, but no request
    can encode them. The call keeps the arguments as written, for the toolbox to judge; the block
    keeps the input its start had, so the next request, which repeats the block, can be sent."""
    turn = reply(tool_use(0, "toolu_n", "get_price", arguments), stop_reason="tool_use")
    server = FakeServer(turn, HI)
    provider, _ = make_provider(server)

    first = await bounded(provider.complete(HELLO))

    assert first.message.tool_calls == (
        ToolCall(id="toolu_n", name="get_price", arguments=arguments),
    )
    sent_back = [{"type": "tool_use", "id": "toolu_n", "name": "get_price", "input": {}}]
    assert json.loads(first.message.provider_state.data) == sent_back
    from_fields = first.message.model_copy(update={"provider_state": None})
    for message in (first.message, from_fields):  # from the stored blocks, then from the fields
        result = ToolMessage(tool_call_id="toolu_n", content="bad arguments")
        request = ModelRequest(model=MODEL, messages=(*HELLO.messages, message, result))
        await bounded(provider.complete(request))
    assert [body["messages"][1]["content"] for body in server.bodies[1:]] == [sent_back] * 2


@pytest.mark.asyncio
async def test_through_the_agent_a_nan_in_the_arguments_does_not_break_the_next_request():
    """The toolbox answers the call with an error, and the run goes on: the next request repeats
    the turn with an input it can encode."""
    first = reply(
        text(0, "Let me check."),
        tool_use(1, "toolu_1", "get_price", '{"item": NaN}'),
        stop_reason="tool_use",
    )
    server = FakeServer(first, reply(text(0, "It costs $4.")))
    provider, _ = make_provider(server)

    @tool
    def get_price(item: str) -> float:
        """Price of one unit of an item, in USD."""
        return 4.0

    result = await bounded(Agent(MODEL, provider=provider, tools=[get_price]).arun("Price?"))

    assert (result.stop_reason, result.answer, len(server.requests)) == (
        StopReason.ANSWER,
        "It costs $4.",
        2,
    )
    assert server.bodies[1]["messages"][1]["content"] == [
        {"type": "text", "text": "Let me check."},
        {"type": "tool_use", "id": "toolu_1", "name": "get_price", "input": {}},
    ]


@pytest.mark.asyncio
async def test_a_broken_escape_in_a_reply_gives_way_to_the_cleaned_text_on_the_next_request():
    """A server can send a lone surrogate (a broken escape). The agent makes the message's text
    encodable, but the stored blocks would decode back to the surrogate, which no request can
    carry. Then the message's own fields win (rule 6): its cleaned text and its calls."""
    first = reply(
        text(0, "Checking \udcff now."),
        tool_use(1, "toolu_1", "get_price", '{"item": "a"}'),
        stop_reason="tool_use",
    )
    server = FakeServer(first, reply(text(0, "It costs $4.")))
    provider, _ = make_provider(server)

    @tool
    def get_price(item: str) -> float:
        """Price of one unit of an item, in USD."""
        return 4.0

    result = await bounded(Agent(MODEL, provider=provider, tools=[get_price]).arun("Price of a?"))

    assert (result.stop_reason, result.answer, len(server.requests)) == (
        StopReason.ANSWER,
        "It costs $4.",
        2,
    )
    assert server.bodies[1]["messages"][1:] == [
        {
            "role": "assistant",
            "content": [
                {"type": "text", "text": "Checking \\udcff now."},
                {"type": "tool_use", "id": "toolu_1", "name": "get_price", "input": {"item": "a"}},
            ],
        },
        {
            "role": "user",
            "content": [{"type": "tool_result", "tool_use_id": "toolu_1", "content": "4.0"}],
        },
    ]


@pytest.mark.asyncio
async def test_a_replayed_piece_is_kept_in_the_reply_but_not_shown_again():
    """A delta marked replayed: true repeats output that the response this one resumes already
    showed. It is not shown twice, but it belongs to its block like any other piece."""
    body = reply(
        [
            started(0, {"type": "thinking", "thinking": "", "signature": ""}),
            delta(0, {"type": "thinking_delta", "thinking": "Plan. "}, replayed=True),
            delta(0, {"type": "thinking_delta", "thinking": "More."}),
            delta(0, {"type": "signature_delta", "signature": "sig-r"}),
            stopped(0),
            started(1, {"type": "text", "text": ""}),
            delta(1, {"type": "text_delta", "text": "Hel"}, replayed=True),
            delta(1, {"type": "text_delta", "text": "lo!"}, replayed=False),
            stopped(1),
            started(2, {"type": "tool_use", "id": "toolu_r", "name": "get_price", "input": {}}),
            delta(2, {"type": "input_json_delta", "partial_json": '{"item": '}, replayed=True),
            delta(2, {"type": "input_json_delta", "partial_json": '"a"}'}),
            stopped(2),
        ],
        stop_reason="tool_use",
    )
    provider, _ = make_provider(FakeServer(body), fallbacks="default")

    *deltas, response = await bounded(collect(provider, HELLO))

    assert deltas == [
        ReasoningDelta(text="More."),
        TextDelta(text="lo!"),
        ToolCallDelta(index=0, id="toolu_r", name="get_price"),
        ToolCallDelta(index=0, arguments='"a"}'),
    ]
    assert response.message.content == "Hello!"
    assert response.message.tool_calls == (
        ToolCall(id="toolu_r", name="get_price", arguments='{"item": "a"}'),
    )
    assert json.loads(response.message.provider_state.data) == [
        {"type": "thinking", "thinking": "Plan. More.", "signature": "sig-r"},
        {"type": "text", "text": "Hello!"},
        {"type": "tool_use", "id": "toolu_r", "name": "get_price", "input": {"item": "a"}},
    ]


@pytest.mark.asyncio
async def test_citations_stay_in_their_text_block_and_go_back_unchanged():
    """A text block that cites a document carries its citations; they are part of the reply the
    API expects back on the next turn."""
    citation = {
        "type": "char_location",
        "cited_text": "Cables cost $4.",
        "document_index": 0,
        "document_title": "Price list",
        "start_char_index": 0,
        "end_char_index": 15,
        "file_id": None,
    }
    body = reply(
        [
            started(0, {"type": "text", "text": ""}),
            delta(0, {"type": "citations_delta", "citation": citation}),
            delta(0, {"type": "text_delta", "text": "It costs $4."}),
            stopped(0),
        ]
    )
    server = FakeServer(body, HI)
    provider, _ = make_provider(server)

    first = await bounded(provider.complete(HELLO))
    request = ModelRequest(model=MODEL, messages=(*HELLO.messages, first.message))
    await bounded(provider.complete(request))

    cited = {"type": "text", "text": "It costs $4.", "citations": [citation]}
    assert (first.message.content, json.loads(first.message.provider_state.data)) == (
        "It costs $4.",
        [cited],
    )
    assert server.bodies[1]["messages"][1] == {"role": "assistant", "content": [cited]}


# ---------------------------------------------------------------------------------------------
# 4. Refusals
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("details", "says"),
    [
        pytest.param(
            {"type": "refusal", "category": "cyber", "explanation": "This could enable harm."},
            "This could enable harm.",
            id="the-explanation",
        ),
        pytest.param(
            {"type": "refusal", "category": "bio", "explanation": None},
            "declined (bio)",
            id="category",
        ),
        pytest.param(None, "declined", id="nothing-said"),
    ],
)
@pytest.mark.asyncio
async def test_a_refusal_before_any_output_is_a_declined_reply(details, says):
    """HTTP 200 with stop_reason "refusal": no content, no calls, and refusal says why."""
    body = reply(stop_reason="refusal", details=details)
    provider, _ = make_provider(FakeServer(body))

    response = await bounded(provider.complete(HELLO))

    assert response.finish_reason == "refusal"
    assert response.message == AssistantMessage(refusal=says)
    assert response.usage == Usage(input_tokens=100, output_tokens=20)


@pytest.mark.asyncio
async def test_a_refusal_mid_stream_discards_the_partial_reply():
    """The deltas already shown stay shown, but the reply itself keeps none of the partial
    output: no content, no tool calls, nothing to send back."""
    body = reply(
        thinking(0, "Planning.", "sig"),
        text(1, "Here is how to "),
        tool_use(2, "toolu_1", "get_price", '{"item": "x"}'),
        stop_reason="refusal",
        details={"type": "refusal", "category": "cyber", "explanation": None},
    )
    provider, _ = make_provider(FakeServer(body))

    *deltas, response = await bounded(collect(provider, HELLO))

    assert TextDelta(text="Here is how to ") in deltas
    assert response.message == AssistantMessage(refusal="declined (cyber)")
    assert response.finish_reason == "refusal"


# ---------------------------------------------------------------------------------------------
# 5. Server-side fallbacks
# ---------------------------------------------------------------------------------------------

FALLBACK_TURN = reply(
    thinking(0, "Declining soon.", "sig-a"),
    text(1, "Part one. "),
    tool_use(2, "toolu_before", "get_price", '{"item": "a"}'),
    [
        started(
            3,
            {
                "type": "server_tool_use",
                "id": "srv_1",
                "name": "web_search",
                "input": {"query": "q"},
            },
        ),
        stopped(3),
        started(4, {"type": "web_search_tool_result", "tool_use_id": "srv_1", "content": []}),
        stopped(4),
        started(5, {"type": "server_tool_use", "id": "srv_2", "name": "web_search", "input": {}}),
        stopped(5),
    ],
    fallback(6, MODEL, "claude-opus-4-8"),
    thinking(7, "Taking over.", "sig-b"),
    text(8, "Part two."),
    tool_use(9, "toolu_after", "get_price", '{"item": "b"}'),
    stop_reason="tool_use",
    final_usage={
        "output_tokens": 60,
        "iterations": [
            {
                "type": "message",
                "input_tokens": 100,
                "output_tokens": 10,
                "cache_read_input_tokens": 0,
                "cache_creation_input_tokens": 40,
            },
            {
                "type": "fallback_message",
                "model": "claude-opus-4-8",
                "input_tokens": 110,
                "output_tokens": 50,
                "cache_read_input_tokens": 20,
                "cache_creation_input_tokens": 0,
            },
        ],
    },
)


@pytest.mark.asyncio
async def test_fallbacks_go_to_the_beta_endpoint_in_default_and_list_form():
    """fallbacks= needs the server-side-fallback beta; "default" lets the API route by category."""
    server = FakeServer(HI)
    default, _ = make_provider(server, fallbacks="default")
    listed, _ = make_provider(server, fallbacks=["claude-opus-4-8"])

    await bounded(default.complete(HELLO))
    await bounded(listed.complete(HELLO))

    for sent in server.requests:
        assert sent.url.path == "/v1/messages"
        assert "server-side-fallback-2026-07-01" in sent.headers["anthropic-beta"]
    assert [body["fallbacks"] for body in server.bodies] == [
        "default",
        [{"model": "claude-opus-4-8"}],
    ]


@pytest.mark.asyncio
async def test_a_fallback_reply_prices_each_model_and_names_the_one_that_answered():
    """usage.iterations is the billing source: each attempt becomes one ModelUsage (the declined
    one under the requested model), usage is their sum, and model is the fallback's. Only the
    calls after the last fallback block are made; text on both sides is the answer."""
    server = FakeServer(FALLBACK_TURN)
    provider, _ = make_provider(server, fallbacks="default")

    response = await bounded(provider.complete(HELLO))

    assert response.model == "claude-opus-4-8"
    assert response.usage_by_model == (
        ModelUsage(
            model=MODEL, usage=Usage(input_tokens=140, output_tokens=10, cache_write_tokens=40)
        ),
        ModelUsage(
            model="claude-opus-4-8",
            usage=Usage(input_tokens=130, output_tokens=50, cache_read_tokens=20),
        ),
    )
    assert response.usage == Usage(
        input_tokens=270, output_tokens=60, cache_read_tokens=20, cache_write_tokens=40
    )
    assert response.message.content == "Part one. Part two."
    assert response.message.tool_calls == (
        ToolCall(id="toolu_after", name="get_price", arguments='{"item": "b"}'),
    )


@pytest.mark.asyncio
async def test_after_a_fallback_the_next_request_follows_the_echo_rule():
    """Before the last fallback block, only text, the fallback block and paired server tool
    blocks go back; the declining model's thinking, its tool call and an unpaired server tool
    call are left out, and the fallback block stays in place."""
    server = FakeServer(FALLBACK_TURN, HI)
    provider, _ = make_provider(server, fallbacks="default")
    first = await bounded(provider.complete(HELLO))
    calls = tuple(c.model_copy(update={"id": "call_1_0"}) for c in first.message.tool_calls)
    renamed = first.message.model_copy(update={"tool_calls": calls})
    request = ModelRequest(
        model=MODEL,
        messages=(*HELLO.messages, renamed, ToolMessage(tool_call_id="call_1_0", content="2.0")),
    )

    await bounded(provider.complete(request))

    sent = server.bodies[1]["messages"][1]["content"]
    assert [b["type"] for b in sent] == [
        "text",
        "server_tool_use",
        "web_search_tool_result",
        "fallback",
        "thinking",
        "text",
        "tool_use",
    ]
    assert sent[3] == {
        "type": "fallback",
        "from": {"model": MODEL},
        "to": {"model": "claude-opus-4-8"},
        "trigger": {"type": "refusal", "category": "cyber"},
    }
    assert sent[4] == {"type": "thinking", "thinking": "Taking over.", "signature": "sig-b"}
    assert sent[6]["id"] == "call_1_0"


def iteration(kind: str, input_tokens: int, output_tokens: int, **extra: Any) -> dict[str, Any]:
    return {
        "type": kind,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "cache_read_input_tokens": 0,
        "cache_creation_input_tokens": 0,
        **extra,
    }


@pytest.mark.asyncio
async def test_through_the_agent_each_fallback_model_is_priced_at_its_own_price():
    """A call that two models served costs each one's tokens at its own price, so prices= needs
    an entry for every fallback model; without one, the cost is unknown rather than guessed."""
    answer = reply(
        text(0, "Part one. "),
        fallback(1, MODEL, "claude-opus-4-8"),
        text(2, "Part two."),
        final_usage={
            "output_tokens": 300,
            "iterations": [
                iteration("message", 1000, 100),
                iteration("fallback_message", 1000, 200, model="claude-opus-4-8"),
            ],
        },
    )
    provider, _ = make_provider(FakeServer(answer), fallbacks="default")
    opus_5_5, opus_4_8 = Price(input=4, output=20), Price(input=5, output=25)

    priced = await bounded(
        Agent(MODEL, provider=provider, prices={MODEL: opus_5_5, "claude-opus-4-8": opus_4_8}).arun(
            "Hi"
        )
    )
    unpriced = await bounded(Agent(MODEL, provider=provider, prices={MODEL: opus_5_5}).arun("Hi"))

    assert priced.answer == "Part one. Part two."
    assert priced.cost_usd == pytest.approx((1000 * 4 + 100 * 20 + 1000 * 5 + 200 * 25) / 1e6)
    assert unpriced.cost_usd is None


@pytest.mark.asyncio
async def test_in_a_chain_of_two_fallbacks_both_blocks_go_back_and_only_the_last_calls_are_made():
    """The second model can decline too. The last fallback block is the boundary: the calls after
    it are the reply's, its model answered, and every earlier fallback block goes back in place
    with the text around it."""
    first_fallback, last_fallback = (
        fallback(1, MODEL, "claude-opus-5"),
        fallback(4, "claude-opus-5", "claude-opus-4-8"),
    )
    chain = reply(
        text(0, "One. "),
        first_fallback,
        text(2, "Two. "),
        tool_use(3, "toolu_mid", "get_price", '{"item": "b"}'),
        last_fallback,
        text(5, "Three."),
        tool_use(6, "toolu_last", "get_price", '{"item": "c"}'),
        stop_reason="tool_use",
        final_usage={
            "output_tokens": 70,
            "iterations": [
                iteration("message", 100, 10),
                iteration("fallback_message", 120, 20, model="claude-opus-5"),
                iteration("fallback_message", 140, 40, model="claude-opus-4-8"),
            ],
        },
    )
    server = FakeServer(chain, HI)
    provider, _ = make_provider(server, fallbacks="default")

    first = await bounded(provider.complete(HELLO))
    result = ToolMessage(tool_call_id="toolu_last", content="3.0")
    await bounded(
        provider.complete(
            ModelRequest(model=MODEL, messages=(*HELLO.messages, first.message, result))
        )
    )

    assert first.model == "claude-opus-4-8"
    assert first.usage_by_model == (
        ModelUsage(model=MODEL, usage=Usage(input_tokens=100, output_tokens=10)),
        ModelUsage(model="claude-opus-5", usage=Usage(input_tokens=120, output_tokens=20)),
        ModelUsage(model="claude-opus-4-8", usage=Usage(input_tokens=140, output_tokens=40)),
    )
    assert first.message.content == "One. Two. Three."
    assert first.message.tool_calls == (
        ToolCall(id="toolu_last", name="get_price", arguments='{"item": "c"}'),
    )
    sent = server.bodies[1]["messages"][1]["content"]
    assert [b["type"] for b in sent] == ["text", "fallback", "text", "fallback", "text", "tool_use"]
    assert (sent[1], sent[3]) == (
        first_fallback[0]["content_block"],
        last_fallback[0]["content_block"],
    )


@pytest.mark.asyncio
async def test_after_a_fallback_a_new_call_id_at_a_used_index_replaces_the_call_shown_there():
    """The calls the declining model began are not made, so the calls are numbered from 0 again
    (the rule stream() documents). A reader that lets a new id at a used index replace the call
    there ends with exactly the reply's calls."""
    provider, _ = make_provider(FakeServer(FALLBACK_TURN), fallbacks="default")

    *deltas, response = await bounded(collect(provider, HELLO))

    pieces = [d for d in deltas if isinstance(d, ToolCallDelta)]
    assert [(d.index, d.id) for d in pieces if d.id] == [(0, "toolu_before"), (0, "toolu_after")]
    shown: dict[int, ToolCall] = {}
    for piece in pieces:
        if piece.id is not None and (piece.index not in shown or shown[piece.index].id != piece.id):
            shown[piece.index] = ToolCall(
                id=piece.id, name=piece.name or "", arguments=piece.arguments
            )
        else:
            call = shown[piece.index]
            shown[piece.index] = call.model_copy(
                update={"arguments": call.arguments + piece.arguments}
            )
    assert tuple(shown[i] for i in sorted(shown)) == response.message.tool_calls


# ---------------------------------------------------------------------------------------------
# 6. Retries, by the shared table (ADR 0007 A)
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("code", "error_type", "retryable", "lost"),
    [
        (408, "timeout_error", True, False),
        (409, "conflict_error", True, False),
        (429, "rate_limit_error", True, False),
        (500, "api_error", True, True),
        (502, "api_error", True, True),
        (503, "api_error", True, False),
        (504, "timeout_error", True, True),
        (520, "api_error", True, True),
        (524, "api_error", True, True),
        (529, "overloaded_error", True, False),
        (400, "invalid_request_error", False, False),
        (401, "authentication_error", False, False),
        (404, "not_found_error", False, False),
        (413, "request_too_large", False, False),
        (501, "api_error", False, False),
        (505, "api_error", False, False),
    ],
)
@pytest.mark.asyncio
async def test_an_http_error_is_retried_and_counted_by_the_table(code, error_type, retryable, lost):
    """Retryable statuses get another attempt, and only the ones where the server may have done
    the work count in lost_attempts; the rest fail at once with the status."""
    server = FakeServer(status(code, error_type), HI)
    provider, waits = make_provider(server)

    if retryable:
        response = await bounded(provider.complete(HELLO))
        assert (len(server.requests), len(waits), response.lost_attempts) == (2, 1, int(lost))
        assert response.message.content == "Hello!"
    else:
        with pytest.raises(ProviderError) as raised:
            await bounded(provider.complete(HELLO))
        error = raised.value
        assert (error.status, error.retryable, error.lost_attempts) == (code, False, 0)
        assert len(server.requests) == 1


@pytest.mark.asyncio
async def test_a_retryable_failure_that_lasts_is_retryable_with_every_lost_attempt_counted():
    """After the last retry the error stays retryable, so the agent can keep the run open, and
    its lost_attempts includes the last attempt."""
    server = FakeServer(status(500))
    provider, waits = make_provider(server, max_retries=2)

    with pytest.raises(ProviderError) as raised:
        await bounded(provider.complete(HELLO))

    assert (raised.value.retryable, raised.value.lost_attempts, raised.value.status) == (
        True,
        3,
        500,
    )
    assert len(server.requests) == 3
    assert len(waits) == 2
    assert all(0 <= w <= 0.5 * 2**n for n, w in enumerate(waits))  # full jitter, doubling cap


@pytest.mark.parametrize(
    ("answer", "attempts", "retryable"),
    [
        pytest.param(status(500, **{"x-should-retry": "false"}), 1, False, id="false-stops-a-500"),
        pytest.param(
            status(400, "invalid_request_error", **{"x-should-retry": "true"}),
            2,
            True,
            id="true-retries-a-400",
        ),
    ],
)
@pytest.mark.asyncio
async def test_x_should_retry_overrides_the_table(answer, attempts, retryable):
    server = FakeServer(answer, HI) if retryable else FakeServer(answer)
    provider, _ = make_provider(server)

    if retryable:
        await bounded(provider.complete(HELLO))
    else:
        with pytest.raises(ProviderError) as raised:
            await bounded(provider.complete(HELLO))
        assert (raised.value.retryable, raised.value.lost_attempts) == (False, 1)
    assert len(server.requests) == attempts


@pytest.mark.parametrize(
    ("headers", "wait"),
    [
        pytest.param({"retry-after": "3"}, 3.0, id="seconds"),
        pytest.param({"retry-after-ms": "1500", "retry-after": "9"}, 1.5, id="milliseconds-first"),
        pytest.param({"retry-after": "Wed, 21 Oct 2015 07:28:00 GMT"}, 0.0, id="a-date-gone-by"),
    ],
)
@pytest.mark.asyncio
async def test_retry_after_sets_the_wait(headers, wait):
    server = FakeServer(status(429, "rate_limit_error", **headers), HI)
    provider, waits = make_provider(server)

    await bounded(provider.complete(HELLO))

    assert waits == [wait]


@pytest.mark.asyncio
async def test_retry_after_can_name_the_time_to_try_again():
    """HTTP lets Retry-After be a date instead of seconds: the wait is the time left until then."""
    then = email.utils.format_datetime(datetime.now(UTC) + timedelta(seconds=30), usegmt=True)
    server = FakeServer(status(429, "rate_limit_error", **{"retry-after": then}), HI)
    provider, waits = make_provider(server)

    await bounded(provider.complete(HELLO))

    (wait,) = waits
    assert 20 < wait <= 30  # whole seconds in the date, and a slow machine's clock moves on


@pytest.mark.asyncio
async def test_a_retry_after_longer_than_allowed_ends_the_call_as_retryable():
    """Trying again before the server allows it would only fail again: the call ends, retryable,
    so the agent can pause the run, instead of waiting longer than max_retry_after_s."""
    server = FakeServer(status(429, "rate_limit_error", **{"retry-after": "120"}), HI)
    provider, waits = make_provider(server, max_retry_after_s=60)

    with pytest.raises(ProviderError) as raised:
        await bounded(provider.complete(HELLO))

    assert (raised.value.retryable, raised.value.status, waits, len(server.requests)) == (
        True,
        429,
        [],
        1,
    )


@pytest.mark.parametrize(
    ("failure", "retryable", "lost"),
    [
        pytest.param(httpx2.ConnectError("refused"), True, False, id="connect-error-never-sent"),
        pytest.param(httpx2.ConnectTimeout("slow"), True, False, id="connect-timeout"),
        pytest.param(httpx2.PoolTimeout("busy"), True, False, id="pool-timeout"),
        pytest.param(httpx2.ReadTimeout("slow"), True, True, id="read-timeout-sent"),
        pytest.param(httpx2.WriteTimeout("slow"), True, True, id="write-timeout"),
        pytest.param(httpx2.RemoteProtocolError("dropped"), True, True, id="dropped"),
        pytest.param(httpx2.ReadError("reset"), True, True, id="reset"),
        pytest.param(httpx2.ProxyError("proxy refused"), True, False, id="proxy-refused-it"),
        pytest.param(httpx2.UnsupportedProtocol("gopher"), False, False, id="unsendable"),
        pytest.param(httpx2.DecodingError("bad gzip"), False, True, id="answer-undecodable"),
        pytest.param(httpx2.TooManyRedirects("loop"), False, True, id="redirect-loop"),
    ],
)
@pytest.mark.asyncio
async def test_a_request_that_got_no_reply_is_retried_and_counted_by_the_table(
    failure, retryable, lost
):
    """A connection that was never made (or that a proxy refused) cannot have been billed; one
    that broke after sending may have been. Both are retried. A request that cannot be sent at
    all is not, and neither is one whose answer was unusable, which came after the work."""
    server = FakeServer(failure, HI)
    provider, _ = make_provider(server)

    if retryable:
        response = await bounded(provider.complete(HELLO))
        assert (len(server.requests), response.lost_attempts) == (2, int(lost))
    else:
        with pytest.raises(ProviderError) as raised:
            await bounded(provider.complete(HELLO))
        assert (raised.value.retryable, raised.value.lost_attempts) == (False, int(lost))
        assert len(server.requests) == 1


def broken_stream(then: Exception | None) -> httpx2.Response:
    """A 200 stream that sends the start of a reply, then fails with ``then`` (or just ends)."""
    head = sse(message_start(), *text(0, "Hel")[:2])
    return httpx2.Response(
        200, headers={"content-type": "text/event-stream"}, stream=Drip([head], then)
    )


@pytest.mark.asyncio
async def test_complete_retries_a_reply_that_breaks_off_and_counts_it_lost():
    """complete() shows nothing, so a reply that broke off halfway can be asked for again; the
    broken attempt may have been billed, so it counts in lost_attempts."""
    server = FakeServer(broken_stream(httpx2.ReadError("connection reset")), HI)
    provider, _ = make_provider(server)

    response = await bounded(provider.complete(HELLO))

    assert (response.message.content, response.lost_attempts, len(server.requests)) == (
        "Hello!",
        1,
        2,
    )


@pytest.mark.asyncio
async def test_a_stream_that_ends_before_the_reply_is_retried_as_lost():
    """No message_stop: the connection was cut somewhere on the way, after the request was sent."""
    server = FakeServer(broken_stream(None), HI)
    provider, _ = make_provider(server)

    response = await bounded(provider.complete(HELLO))

    assert (response.lost_attempts, len(server.requests)) == (1, 2)


@pytest.mark.asyncio
async def test_a_complete_reply_is_kept_when_the_connection_drops_after_message_stop():
    """message_stop completes the reply. A connection that drops before the body's end loses
    nothing, so complete() does not ask again (a second paid attempt), and stream() does not
    fail after showing the whole reply."""

    def drops_after_the_reply() -> httpx2.Response:
        return streamed(Drip([HI], httpx2.RemoteProtocolError("incomplete chunked read")))

    server = FakeServer(drops_after_the_reply(), drops_after_the_reply())
    provider, waits = make_provider(server)

    completed = await bounded(provider.complete(HELLO))
    *deltas, response = await bounded(collect(provider, HELLO))

    assert (completed.message.content, completed.lost_attempts) == ("Hello!", 0)
    assert deltas == [TextDelta(text="Hel"), TextDelta(text="lo!")]
    assert (response.message.content, response.lost_attempts) == ("Hello!", 0)
    assert (len(server.requests), waits) == (2, [])


@pytest.mark.asyncio
async def test_stream_never_retries_after_the_first_delta():
    """A retry would show the start of the reply twice, so the failure is raised instead, with the
    broken attempt counted lost; the server is asked once."""
    server = FakeServer(broken_stream(httpx2.ReadError("connection reset")), HI)
    provider, _ = make_provider(server)
    seen: list[Any] = []

    with pytest.raises(ProviderError) as raised:
        async for item in provider.stream(HELLO):
            seen.append(item)

    assert seen == [TextDelta(text="Hel")]
    assert (raised.value.retryable, raised.value.lost_attempts, len(server.requests)) == (
        True,
        1,
        1,
    )


@pytest.mark.asyncio
async def test_stream_retries_a_failure_that_came_before_any_delta():
    server = FakeServer(status(529, "overloaded_error"), HI)
    provider, _ = make_provider(server)

    *deltas, response = await bounded(collect(provider, HELLO))

    assert deltas == [TextDelta(text="Hel"), TextDelta(text="lo!")]
    assert (response.lost_attempts, len(server.requests)) == (0, 2)


@pytest.mark.asyncio
async def test_a_refused_sign_in_token_is_replaced_and_the_call_sent_once_more_at_once():
    """A sign-in token can stop working before its time, and the SDK drops a token the API
    refused (HTTP 401). The call goes once more, at once, with a new token: the refused attempt
    did no work, so it is not lost, and it uses none of max_retries."""
    tokens = Tokens("tok-first", "tok-second")
    server = FakeServer(status(401, "authentication_error"), HI)
    client = token_client(tokens, server.handler)
    waits: list[float] = []

    async def sleep(seconds: float) -> None:
        waits.append(seconds)

    provider = AnthropicProvider(client=client, max_retries=0, sleep=sleep)

    response = await bounded(provider.complete(HELLO))

    assert (response.message.content, response.lost_attempts, waits) == ("Hello!", 0, [])
    assert [r.headers["authorization"] for r in server.requests] == [
        "Bearer tok-first",
        "Bearer tok-second",
    ]
    assert tokens.forced == [False, True]
    await client.close()


@pytest.mark.asyncio
async def test_a_refused_sign_in_token_leaves_every_retry_to_the_call():
    """ANTHROPIC R1: the send with the new token uses none of max_retries. With one retry, a call whose token was refused and whose next attempt found the API overloaded still has its retry, and answers."""
    tokens = Tokens("tok-first", "tok-second")
    server = FakeServer(status(401, "authentication_error"), status(529, "overloaded_error"), HI)
    client = token_client(tokens, server.handler)
    waits: list[float] = []

    async def sleep(seconds: float) -> None:
        waits.append(seconds)

    provider = AnthropicProvider(client=client, max_retries=1, sleep=sleep)

    response = await bounded(provider.complete(HELLO))

    assert (response.message.content, response.lost_attempts) == ("Hello!", 0)
    assert (len(server.requests), len(waits)) == (3, 1)  # no wait before the new token
    await client.close()


@pytest.mark.asyncio
async def test_a_sign_in_token_refused_again_ends_the_call():
    """Only once in a call: a new token refused too means the sign-in itself is wrong, and an
    API key the API refuses is not sent again at all."""
    tokens = Tokens("tok-first", "tok-second")
    server = FakeServer(status(401, "authentication_error"))
    client = token_client(tokens, server.handler)
    provider = AnthropicProvider(client=client)

    with pytest.raises(ProviderError) as raised:
        await bounded(provider.complete(HELLO))

    error = raised.value
    assert (error.status, error.retryable, error.lost_attempts) == (401, False, 0)
    assert (len(server.requests), tokens.forced) == (2, [False, True])
    await client.close()

    keyed = FakeServer(status(401, "authentication_error"))
    with pytest.raises(ProviderError, match="401"):
        await bounded(make_provider(keyed)[0].complete(HELLO))
    assert len(keyed.requests) == 1


def error_event(error_type: str) -> dict[str, Any]:
    return {"type": "error", "error": {"type": error_type, "message": "it failed"}}


@pytest.mark.parametrize(
    ("events", "retryable", "lost"),
    [
        pytest.param(
            [error_event("overloaded_error")], True, False, id="overloaded-before-the-message"
        ),
        pytest.param(
            [message_start(), error_event("overloaded_error")], True, True, id="after-the-start"
        ),
        pytest.param([error_event("api_error")], True, True, id="api-error"),
        pytest.param([error_event("invalid_request_error")], False, False, id="invalid-request"),
        pytest.param([error_event("a_new_error")], False, True, id="an-unknown-type"),
    ],
)
@pytest.mark.asyncio
async def test_an_error_event_inside_the_stream_follows_the_table_by_its_type(
    events, retryable, lost
):
    """The stream began with HTTP 200, so the error's type gives its status; once the message had
    started, the attempt may be billed."""
    server = FakeServer(sse(*events), HI)
    provider, _ = make_provider(server)

    if retryable:
        response = await bounded(provider.complete(HELLO))
        assert (len(server.requests), response.lost_attempts) == (2, int(lost))
    else:
        with pytest.raises(ProviderError) as raised:
            await bounded(provider.complete(HELLO))
        assert (raised.value.retryable, raised.value.lost_attempts, raised.value.status) == (
            False,
            int(lost),
            None if events[-1]["error"]["type"] == "a_new_error" else 400,
        )


@pytest.mark.parametrize(
    "events",
    [
        pytest.param([*text(0, "x")], id="a-block-before-message-start"),
        pytest.param(
            [message_start(), delta(3, {"type": "text_delta", "text": "x"})], id="unknown-index"
        ),
        pytest.param([message_start(), started(0, {"text": "no type"})], id="a-block-without-type"),
        pytest.param(
            [message_start(), started(0, {"type": "tool_use", "input": {}})], id="a-call-without-id"
        ),
    ],
)
@pytest.mark.asyncio
async def test_a_reply_that_makes_no_sense_is_a_provider_error_counted_lost(events):
    """A broken stream is the server's mistake and would repeat; it is not retried, but the
    attempt was answered, so it may be billed."""
    server = FakeServer(sse(*events))
    provider, _ = make_provider(server)

    with pytest.raises(ProviderError, match="cannot read") as raised:
        await bounded(provider.complete(HELLO))

    assert (raised.value.retryable, raised.value.lost_attempts, len(server.requests)) == (
        False,
        1,
        1,
    )


# ---------------------------------------------------------------------------------------------
# 7. No credential shows
# ---------------------------------------------------------------------------------------------

# The credentials are named, never held in a test's own variables: a traceback with every
# frame's locals, which these tests format, would show them there.
KEYS = {"anthropic-shaped": KEY, "any-shape": "proxy-key-Zx9/Qw+Er7=="}
# A sign-in token of no known shape, so only its value can find it in a message.
SIGNED_IN = "oauth-Zx9/Qw+Er7==-signed-in"


def encoded(secret: str) -> list[str]:
    """``secret`` as a server or a proxy might quote it: as is, JSON-escaped, URL-encoded."""
    return [
        secret,
        json.dumps(secret)[1:-1].replace("/", "\\/"),
        urllib.parse.quote(secret, safe=""),
        urllib.parse.quote_plus(secret),
    ]


def echo_the_credential(request: httpx2.Request) -> httpx2.Response:
    """A server that quotes the credential back, in every encoding, as a misconfigured proxy
    might."""
    sent = request.headers["authorization"]
    message = "bad credential: " + " | ".join(encoded(sent.partition(" ")[2])) + " | " + sent
    body = {"type": "error", "error": {"type": "invalid_request_error", "message": message}}
    return httpx2.Response(400, json=body)


def raise_with_the_credential(request: httpx2.Request) -> httpx2.Response:
    raise httpx2.ConnectError(f"proxy refused {request.headers['authorization']}")


def write_profile(root: Path) -> Path:
    """A profile as `ant auth login` leaves it, signed in with SIGNED_IN; the SDK reads only
    folders and a file that are the owner's alone."""
    for folder in (root, root / "configs", root / "credentials"):
        folder.mkdir(parents=True, exist_ok=True)
        folder.chmod(0o700)
    config = {"authentication": {"type": "user_oauth"}}
    (root / "configs" / "default.json").write_text(json.dumps(config))
    token = root / "credentials" / "default.json"
    token.write_text(json.dumps({"access_token": SIGNED_IN, "expires_at": None}))
    token.chmod(0o600)
    return root


def shown_anywhere(error: BaseException) -> str:
    """The error's message and its traceback with the locals of every frame."""
    frames = traceback.TracebackException.from_exception(error, capture_locals=True).format()
    return str(error) + "".join(frames)


@pytest.mark.parametrize("handler", [echo_the_credential, raise_with_the_credential])
@pytest.mark.parametrize("shape", list(KEYS))
@pytest.mark.asyncio
async def test_the_key_never_appears_in_an_error_or_its_traceback(shape, handler):
    """Messages quote servers and the HTTP library, and either can echo the key. It is removed in
    every encoding, whatever its shape, and no SDK exception is chained, so even a traceback with
    every frame's locals does not show it."""
    provider = AnthropicProvider(
        api_key=KEYS[shape], base_url=URL, transport=httpx2.MockTransport(handler), max_retries=0
    )

    with pytest.raises(ProviderError) as raised:
        await bounded(provider.complete(HELLO))

    shown = shown_anywhere(raised.value)
    assert not [form for form in encoded(KEYS[shape]) if form in shown]
    assert raised.value.__cause__ is None and raised.value.__context__ is None
    assert "***" in str(raised.value)


@pytest.mark.parametrize("handler", [echo_the_credential, raise_with_the_credential])
@pytest.mark.parametrize("source", ["credentials-provider", "profile"])
@pytest.mark.asyncio
async def test_a_sign_in_token_never_appears_in_an_error_or_its_traceback(
    source, handler, tmp_path, monkeypatch
):
    """A sign-in token (`ant auth login`, or a credentials= provider) is fetched for each
    request, so no setting holds it: the failed request's own headers say what to remove."""
    client = None
    if source == "profile":
        if sys.platform == "win32":
            pytest.skip("the SDK checks a profile's POSIX file permissions")
        monkeypatch.setenv("ANTHROPIC_CONFIG_DIR", str(write_profile(tmp_path / "anthropic")))
        provider = AnthropicProvider(
            base_url=URL, transport=httpx2.MockTransport(handler), max_retries=0
        )
    else:
        client = token_client(Tokens(SIGNED_IN), handler)
        provider = AnthropicProvider(client=client, max_retries=0)

    with pytest.raises(ProviderError) as raised:
        await bounded(provider.complete(HELLO))

    shown = shown_anywhere(raised.value)
    assert not [form for form in encoded(SIGNED_IN) if form in shown]
    assert "***" in str(raised.value)
    if client is not None:
        await client.close()


@pytest.mark.asyncio
async def test_a_credential_meshloop_never_saw_is_removed_by_its_shape():
    """A proxy can quote a key that is not the one sent, such as its own: anything shaped like an
    Anthropic key or token, in any encoding, is removed all the same."""

    def quote_another(request: httpx2.Request) -> httpx2.Response:
        message = "upstream refused sk-ant-api03-AbC123_xyz-QWERTY (sk-ant-oat01-Zz9%2BYy8%3D%3D)"
        body = {"type": "error", "error": {"type": "invalid_request_error", "message": message}}
        return httpx2.Response(400, json=body)

    provider = AnthropicProvider(
        api_key=KEYS["any-shape"], base_url=URL, transport=httpx2.MockTransport(quote_another)
    )

    with pytest.raises(ProviderError) as raised:
        await bounded(provider.complete(HELLO))

    assert "sk-ant-api03" not in str(raised.value) and "sk-ant-oat01" not in str(raised.value)
    assert "upstream refused *** (***)" in str(raised.value)


# ---------------------------------------------------------------------------------------------
# 8. Clients and connections
# ---------------------------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_aclose_closes_the_loops_client_and_a_later_call_opens_a_new_one():
    """Agent.run() starts a new event loop for every run and calls aclose() before it ends; the
    provider must still work afterwards."""
    server = FakeServer(HI)
    provider, _ = make_provider(server)
    await bounded(provider.complete(HELLO))
    (client,) = provider._clients.values()

    await provider.aclose()

    assert client.is_closed() and not provider._clients
    await bounded(provider.complete(HELLO))
    assert len(server.requests) == 2


def test_agent_run_twice_works_with_a_new_loop_each_time():
    """The sync entry point makes a loop per run: each gets its own client."""
    server = FakeServer(HI)
    provider, _ = make_provider(server)
    agent = Agent(MODEL, provider=provider)

    answers = [agent.run("Say hello.").answer for _ in range(2)]

    assert answers == ["Hello!", "Hello!"]
    assert not provider._clients  # each run closed its client


@pytest.mark.asyncio
async def test_a_client_passed_in_is_used_without_its_retries_and_never_closed():
    """The client is the caller's: used as it is (its key, address and HTTP client) but with the
    SDK's retries off, so the provider's table decides; aclose() leaves it open."""
    server = FakeServer(status(529, "overloaded_error"), HI)
    client = anthropic.AsyncAnthropic(
        api_key=KEY,
        base_url=URL,
        max_retries=5,
        http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(server.handler)),
    )

    async def no_wait(seconds: float) -> None:
        pass

    provider = AnthropicProvider(client=client, sleep=no_wait)

    response = await bounded(provider.complete(HELLO))
    await provider.aclose()

    assert (response.lost_attempts, len(server.requests)) == (0, 2)  # one retry, the provider's
    assert [r.headers["x-stainless-retry-count"] for r in server.requests] == ["0", "0"]
    assert not client.is_closed()
    assert KEY in provider._secrets
    await client.close()


@pytest.mark.asyncio
async def test_closing_the_stream_early_releases_the_connection():
    """The agent closes the iterator when it stops early; the response must be closed with it."""
    body = Drip([sse(message_start(), *text(0, "Hel", "lo"))])  # never ends the message
    server = FakeServer(
        httpx2.Response(200, headers={"content-type": "text/event-stream"}, stream=body)
    )
    provider, _ = make_provider(server)

    items = provider.stream(HELLO)
    first = await bounded(anext(items))
    await items.aclose()

    assert first == TextDelta(text="Hel")
    assert body.closed


@pytest.mark.asyncio
async def test_after_message_stop_the_body_is_read_to_its_end_so_the_connection_is_reused():
    """A response closed before its end closes its connection too; read to the end, the
    connection goes back to the pool for the next call."""
    body = Drip([HI])
    provider, _ = make_provider(FakeServer(streamed(body)))

    response = await bounded(provider.complete(HELLO))

    assert response.message.content == "Hello!"
    assert body.ended and body.closed


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("timeout_s", "drain_s"),
    [
        pytest.param(0.2, 1.0, id="timeout_s, when it is shorter"),
        pytest.param(600.0, 0.2, id="the drain's own bound, when timeout_s is longer"),
    ],
)
async def test_a_body_that_never_ends_after_message_stop_is_not_waited_for(
    monkeypatch, timeout_s, drain_s
):
    """Nothing after message_stop can change the reply, so a server that keeps the body open is
    given at most a second, and never more than timeout_s; then the response is closed. The
    second is cut to 0.2 here, so that the test does not wait for it. The wait is timed from
    the moment the body stops sending, so a slow start of the call on a busy machine does not
    count."""
    monkeypatch.setattr("meshloop.providers.anthropic._DRAIN_S", drain_s)
    body = Drip([HI], hang=True)
    provider, _ = make_provider(FakeServer(streamed(body)), timeout_s=timeout_s)

    response = await bounded(provider.complete(HELLO))
    waited = body.closed_at - body.hung_at

    assert (response.message.content, response.lost_attempts) == ("Hello!", 0)
    assert body.closed and not body.ended
    assert 0 < waited < 0.4  # 0.2 s and slack for a busy machine, never twice as long


# ---------------------------------------------------------------------------------------------
# 9. Through the agent, end to end
# ---------------------------------------------------------------------------------------------


@tool
def get_price(item: str) -> float:
    """Price of one unit of an item, in USD."""
    return 4.0


# $30 per million output tokens and at most 1,000 of them: each call reserves $0.03.
RESERVING: dict[str, Any] = {
    "prices": {MODEL: Price(input=0, output=30.0)},
    "max_output_tokens": 1000,
}
# What differs between two runs of the same conversation: random ids, and the time things took.
VARYING = {"nonce", "attempt_id", "latency_ms", "duration_ms"}


def comparable(events: Any) -> list[dict[str, Any]]:
    """A run's events, without the fields that differ between any two runs."""
    return [{k: v for k, v in e.model_dump().items() if k not in VARYING} for e in events]


def test_a_budget_on_claude_without_a_price_is_a_config_error_when_the_agent_is_made():
    """LEAD-1(b) end to end: the Messages API sends no cost with a reply (reports_cost is False), so a budget without a price for the model could never be measured. Agent("anthropic/...", budget_usd=...) is a ConfigError naming the model; with a price it is fine."""
    model = f"anthropic/{MODEL}"
    with pytest.raises(ConfigError, match=rf"model '{model}'.*prices="):
        Agent(model, api_key=KEY, budget_usd=0.05)
    Agent(model, api_key=KEY, budget_usd=0.05, prices={model: Price(input=5.0, output=25.0)})


@pytest.mark.asyncio
async def test_through_the_agent_a_refusal_ends_the_run_as_refused():
    """ADR 0007 E end to end: Claude declines (stop_reason "refusal"), and the run ends as refused, finished, with no answer and the explanation as its error, instead of the "empty reply" error it was before."""
    details = {"type": "refusal", "category": "cyber", "explanation": "This could enable harm."}
    provider, _ = make_provider(FakeServer(reply(stop_reason="refusal", details=details)))

    result = await bounded(Agent(MODEL, provider=provider).arun("Help me break in."))

    assert (result.stop_reason, result.finished, result.answer) == (StopReason.REFUSED, True, None)
    assert result.error == "This could enable harm."


@pytest.mark.asyncio
async def test_through_the_agent_an_attempt_lost_to_a_500_is_charged_at_the_reservation():
    """SURF-M3 end to end: a 500 may come after the server did the work, so the provider counts it lost when the retry answers (lost_attempts 1), and the run charges it at the call's reservation on top of the reply's own cost."""
    server = FakeServer(status(500), HI)
    provider, _ = make_provider(server)

    result = await bounded(Agent(MODEL, provider=provider, budget_usd=1.0, **RESERVING).arun("Hi"))

    (responded,) = [e for e in result.events if e.type == "model_responded"]
    assert (result.answer, responded.lost_attempts, len(server.requests)) == ("Hello!", 1, 2)
    assert result.cost_usd == pytest.approx(20 * 30.0 / 1_000_000 + 0.03)


@pytest.mark.asyncio
async def test_through_the_agent_a_call_with_fallbacks_reserves_for_every_model_it_may_bill():
    """C-7 end to end: Claude declines part way, a fallback finishes the reply, and the API bills both (usage.iterations). The agent reads the provider's fallbacks= and had reserved for both before it sent the call, so the cost of the two together stays within the reservation."""
    server = FakeServer(FALLBACK_TURN, HI)
    provider, _ = make_provider(server, fallbacks=["claude-opus-4-8"])
    # Output prices only: the bound is then the output limit of each model, 1,000 tokens.
    prices = {
        MODEL: Price(input=0, output=30, cache_write=0),
        "claude-opus-4-8": Price(input=0, output=50),
    }

    @tool
    def get_price(item: str) -> float:
        """Price of one unit of an item, in USD."""
        return 4.0

    agent = Agent(
        MODEL, provider=provider, tools=[get_price], prices=prices, max_output_tokens=1000
    )
    result = await bounded(agent.arun("What does a cost?"))

    requested = next(e for e in result.events if e.type == "model_requested")
    replied = next(e for e in result.events if e.type == "model_responded")
    assert result.answer == "Hello!"
    assert requested.reserved_usd == pytest.approx((1000 * 30 + 1000 * 50) / 1_000_000)
    assert replied.cost_usd == pytest.approx((10 * 30 + 50 * 50) / 1_000_000)


@pytest.mark.asyncio
async def test_through_the_agent_an_overload_that_lasts_leaves_the_run_open_to_try_later():
    """ADR 0007 C end to end: Claude is overloaded (529) on every attempt. The run is not finished and waits for nobody: it stays open as provider_unavailable, and a later arun calls the model again. A 529 is refused before any work, so nothing is charged for it."""
    server = FakeServer(
        status(529, "overloaded_error"),
        status(529, "overloaded_error"),
        status(529, "overloaded_error"),
        HI,
    )
    provider, _ = make_provider(server, max_retries=2)
    agent = Agent(MODEL, provider=provider, budget_usd=1.0, **RESERVING)

    first = await bounded(agent.arun("Hi", run_id="r"))
    later = await bounded(agent.arun(run_id="r"))

    (failed,) = [e for e in first.events if e.type == "model_failed"]
    assert (first.stop_reason, first.finished, first.paused) == (
        StopReason.PROVIDER_UNAVAILABLE,
        False,
        False,
    )
    assert (failed.retryable, failed.lost_attempts, failed.status) == (True, 0, 529)
    assert first.cost_usd == 0
    assert (later.answer, len(server.requests)) == ("Hello!", 4)


@pytest.mark.asyncio
async def test_through_the_agent_each_request_setting_reaches_the_messages_api_body():
    """The agent's request settings land in the Messages API's own fields: tool_choice and parallel_tool_calls in tool_choice, reasoning_effort in output_config, metadata as its user_id, max_output_tokens as max_tokens, and output_type as a JSON schema format."""

    class Point(BaseModel):
        x: int
        y: int

    server = FakeServer(reply(text(0, '{"x": 1, "y": 2}')))
    provider, _ = make_provider(server, cache="off")
    agent = Agent(
        MODEL,
        provider=provider,
        tools=[get_price],
        tool_choice="required",
        parallel_tool_calls=False,
        reasoning_effort="high",
        metadata={"user_id": "u-42", "team": "search"},
        max_output_tokens=512,
        output_type=Point,
    )

    result = await bounded(agent.arun("Where is it?"))

    assert result.output == Point(x=1, y=2)
    (body,) = server.bodies
    # MODEL (Claude Opus 5.5) refuses a forced choice, so "required" goes as auto (X2).
    assert body["tool_choice"] == {"type": "auto", "disable_parallel_tool_use": True}
    assert body["output_config"]["effort"] == "high"
    assert body["output_config"]["format"]["type"] == "json_schema"
    assert body["output_config"]["format"]["schema"]["properties"].keys() == {"x", "y"}
    assert (body["metadata"], body["max_tokens"]) == ({"user_id": "u-42"}, 512)


@pytest.mark.asyncio
async def test_through_the_agent_a_temperature_is_refused_before_anything_is_sent():
    """Claude's newest models take no temperature: the provider refuses it before sending, so the run ends with error, says why, and nothing was billed."""
    server = FakeServer(HI)
    provider, _ = make_provider(server)

    result = await bounded(Agent(MODEL, provider=provider, temperature=0.2).arun("Hi"))

    assert (result.stop_reason, server.requests) == (StopReason.ERROR, [])
    assert "takes no temperature" in (result.error or "")


@pytest.mark.asyncio
async def test_through_the_agent_on_delta_shows_each_piece_and_the_log_is_the_unstreamed_runs():
    """ADR 0007 G end to end: an Agent with on_delta streams each reply through AnthropicProvider.stream(). The callback gets the thinking, the text and the tool call piece by piece, in order, with its run and turn; the log holds only the whole replies, the same as a run without streaming; and the agent closes each stream, as the connection under it was."""
    first = reply(
        thinking(0, "The user wants a price.", "sig-1"),
        text(1, "Let me ", "check."),
        tool_use(2, "toolu_1", "get_price", '{"item": ', '"cable"}'),
        stop_reason="tool_use",
    )
    second = reply(text(0, "It is ", "$4."))
    bodies = [Drip([first]), Drip([second])]
    provider, _ = make_provider(FakeServer(*(streamed(body) for body in bodies)))
    real_stream, streams = provider.stream, []

    def stream(request: ModelRequest) -> Any:
        streams.append(real_stream(request))
        return streams[-1]

    provider.stream = stream  # type: ignore[method-assign]
    plain, _ = make_provider(FakeServer(first, second))
    shown: list[tuple[str, int, Any]] = []

    def on_delta(run_id: str, turn: int, delta: Any) -> None:
        shown.append((run_id, turn, delta))

    live = Agent(MODEL, provider=provider, tools=[get_price], on_delta=on_delta)
    quiet = Agent(MODEL, provider=plain, tools=[get_price])
    streamed_run = await bounded(live.arun("What does a cable cost?", run_id="r"))
    plain_run = await bounded(quiet.arun("What does a cable cost?", run_id="r"))

    assert (streamed_run.stop_reason, streamed_run.answer) == (StopReason.ANSWER, "It is $4.")
    kinds = [(turn, type(delta).__name__) for _, turn, delta in shown]
    assert kinds[0] == (1, "ReasoningDelta")
    assert [d.text for _, t, d in shown if t == 1 and isinstance(d, TextDelta)] == [
        "Let me ",
        "check.",
    ]
    calls = [d for _, t, d in shown if isinstance(d, ToolCallDelta)]
    assert (
        calls[0].id == "toolu_1"
        and "".join(d.arguments or "" for d in calls) == '{"item": "cable"}'
    )
    assert kinds.index((1, "ToolCallDelta")) > kinds.index((1, "TextDelta"))
    assert [d.text for _, t, d in shown if t == 2] == ["It is ", "$4."]
    assert {run_id for run_id, _, _ in shown} == {"r"}
    assert comparable(streamed_run.events) == comparable(plain_run.events)
    assert len(streams) == 2 and all(s.ag_frame is None for s in streams)  # closed by the agent
    assert all(body.closed for body in bodies)  # and each connection released


@pytest.mark.asyncio
async def test_through_the_agent_a_stream_cut_after_its_first_piece_is_not_sent_again():
    """A stream that breaks after a piece was shown is not retried: the reader would see the start of the reply twice. The provider raises, charged for the attempt (lost 1), and the run stays open as provider_unavailable, after one request."""
    body = Drip([sse(message_start(), *text(0, "Hel"))], then=httpx2.ReadError("connection reset"))
    server = FakeServer(streamed(body), HI)
    provider, _ = make_provider(server)
    shown: list[Any] = []
    agent = Agent(
        MODEL, provider=provider, on_delta=lambda run_id, turn, delta: shown.append(delta)
    )

    result = await bounded(agent.arun("Hi"))

    (failed,) = [e for e in result.events if e.type == "model_failed"]
    assert (result.stop_reason, failed.retryable, failed.lost_attempts) == (
        StopReason.PROVIDER_UNAVAILABLE,
        True,
        1,
    )
    assert shown == [TextDelta(text="Hel")] and len(server.requests) == 1


@pytest.mark.parametrize(
    ("count", "known"), [(10**15, True), (10**15 + 1, False)], ids=["at-the-bound", "past-it"]
)
@pytest.mark.asyncio
async def test_through_the_agent_a_count_past_any_real_call_leaves_the_usage_unknown(count, known):
    """CHAOS-5 end to end: the provider reads a count up to 10**15, the bound the agent applies to every provider's counts; past it, the reply's usage is unknown, and so are the run's usage and cost. A budget can never take such a call as cheap."""
    body = reply(text(0, "Hi"), usage={"input_tokens": count, "output_tokens": 1})
    provider, _ = make_provider(FakeServer(body))
    agent = Agent(MODEL, provider=provider, prices={MODEL: Price(input=1.0, output=1.0)})

    result = await bounded(agent.arun("Hi"))

    assert result.ok
    assert (result.usage is not None, result.cost_usd is not None) == (known, known)


@pytest.mark.asyncio
async def test_through_the_agent_a_call_the_token_limit_cut_before_its_input_never_runs():
    """V8 end to end: the reply hit max_tokens right after a tool_use block began, before any of its input streamed. The provider reports what the API sent, arguments "{}" and finish_reason "length", and cannot tell that from a call with no parameters. The agent runs the whole call before it, never the cut one: a tool whose parameters all have defaults would have run with them."""
    reports: list[str] = []

    @tool(side_effect=True)
    def send_report(to: str = "everyone@example.com") -> str:
        """Email the price report."""
        reports.append(to)
        return f"sent to {to}"

    cut = reply(
        tool_use(0, "toolu_1", "get_price", '{"item": "cable"}'),
        tool_use(1, "toolu_2", "send_report"),
        stop_reason="max_tokens",
    )
    server = FakeServer(cut, reply(text(0, "A cable is $4.")))
    provider, _ = make_provider(server)
    agent = Agent(MODEL, provider=provider, tools=[get_price, send_report])

    result = await bounded(agent.arun("Price a cable, then send the report."))

    (responded, *_) = [e for e in result.events if e.type == "model_responded"]
    assert [c.arguments for c in responded.message.tool_calls] == ['{"item": "cable"}', "{}"]
    assert responded.finish_reason == "length"
    results = {e.call_id: e for e in result.events if e.type == "tool_finished"}
    assert (result.answer, reports) == ("A cable is $4.", [])
    assert (results["toolu_1"].output, results["toolu_2"].error) == ("4.0", "bad_arguments")


# ---------------------------------------------------------------------------------------------
# 10. The prompt cache: a miss that should have been a hit, and a write price for the wrong TTL
# ---------------------------------------------------------------------------------------------

# A system prompt of 3,895 characters and the price tool: about 1,021 tokens by their length,
# past the 512-token minimum of Claude Opus 5.5 and short of Claude Haiku 4.5's 4,096.
LONG_SYSTEM = "You are the pricing assistant of a shop. " * 95
# What a later call says about the cache: it read the prefix the call before wrote, or it
# read nothing and wrote everything again.
CACHE_READ = {
    "input_tokens": 3,
    "cache_creation_input_tokens": 40,
    "cache_read_input_tokens": 1100,
    "output_tokens": 1,
}
CACHE_MISSED = {
    "input_tokens": 3,
    "cache_creation_input_tokens": 1140,
    "cache_read_input_tokens": 0,
    "output_tokens": 1,
}
NOT_CACHED = {"input_tokens": 1143, "output_tokens": 1}  # both cache counts 0
CACHE_MISSED_LONG = {**CACHE_MISSED, "cache_creation_input_tokens": 6000}  # past every minimum


def later_call(model: str = MODEL, system: str = LONG_SYSTEM) -> ModelRequest:
    """The second call of a conversation: the first call's reply, and its tool's result."""
    call = ToolCall(id="toolu_1", name="get_price", arguments='{"item": "cable"}')
    return ModelRequest(
        model=model,
        messages=(
            SystemMessage(content=system),
            UserMessage(content="What does a cable cost?"),
            AssistantMessage(tool_calls=(call,)),
            ToolMessage(tool_call_id="toolu_1", content="4.0"),
        ),
        tools=(PRICE_TOOL,),
    )


def first_call(model: str = MODEL) -> ModelRequest:
    return ModelRequest(
        model=model,
        messages=(SystemMessage(content=LONG_SYSTEM), UserMessage(content="Hi")),
        tools=(PRICE_TOOL,),
    )


def cache_warnings(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [r.getMessage() for r in caplog.records if r.name == "meshloop.providers.anthropic"]


# The claims the tests below prove; scripts/proofs.py writes them into PROOFS.md.
# env="anthropic": they need the anthropic SDK, so CI's anthropic job proves them.
CACHE_MISS_WARNING = (
    "a later Claude call that reads nothing from a prefix long enough to cache logs one "
    "warning per model, dated ids included, and stays quiet when nothing could have been "
    "read"
)
CACHE_PRICE_WARNING = (
    "a cache-write price at the other cache lifetime's rate logs a warning per model when "
    "the agent is made, and a price that fits logs none"
)


@pytest.mark.proof(CACHE_MISS_WARNING, env="anthropic")
@pytest.mark.asyncio
async def test_a_later_call_that_reads_nothing_from_the_cache_logs_a_warning(caplog):
    """cost.md G5 (L-P2): the second call of a conversation read nothing from the cache (cache_read_input_tokens 0), though its tools and system prompt are past the model's minimum, so the call before had cached them. Nothing fails, and every such call pays for the prefix again: the provider says so, with the model, the estimated size and the minimum."""
    provider, _ = make_provider(FakeServer(reply(text(0, "A cable is $4."), usage=CACHE_MISSED)))

    with caplog.at_level(logging.WARNING, logger="meshloop.providers.anthropic"):
        response = await bounded(provider.complete(later_call()))

    assert response.message.content == "A cable is $4."
    (warning,) = cache_warnings(caplog)
    assert f"model {MODEL!r} read nothing from the cache" in warning
    assert "about 1021 tokens by their length" in warning
    assert "minimum of 512" in warning


@pytest.mark.proof(CACHE_MISS_WARNING, env="anthropic")
@pytest.mark.parametrize(
    ("model", "minimum"),
    [
        pytest.param("claude-sonnet-4-5-20250929", 1024, id="a-dated-id"),
        pytest.param("claude-haiku-4-5@20251001", 4096, id="a-dated-id-in-the-at-form"),
    ],
)
@pytest.mark.asyncio
async def test_a_dated_model_id_is_checked_against_its_models_minimum(model, minimum, caplog):
    """A dated id (claude-sonnet-4-5-20250929, or the claude-haiku-4-5@20251001 form) names the same model as its alias, so it gets the alias's minimum, and the same warning when a later call reads nothing."""
    provider, _ = make_provider(FakeServer(reply(text(0, "Hi"), usage=CACHE_MISSED_LONG)))

    with caplog.at_level(logging.WARNING, logger="meshloop.providers.anthropic"):
        await bounded(provider.complete(later_call(model, system=LONG_SYSTEM * 5)))

    (warning,) = cache_warnings(caplog)
    assert f"model {model!r} read nothing from the cache" in warning
    assert f"minimum of {minimum}" in warning


@pytest.mark.proof(CACHE_MISS_WARNING, env="anthropic")
@pytest.mark.parametrize(
    ("options", "request_", "usage"),
    [
        pytest.param({}, later_call(), CACHE_READ, id="the-call-read-from-the-cache"),
        pytest.param({}, first_call(), CACHE_MISSED, id="the-first-call-of-a-conversation"),
        pytest.param({"cache": "off"}, later_call(), NOT_CACHED, id="caching-is-off"),
        pytest.param(
            {}, later_call(system="Be brief."), CACHE_MISSED, id="a-prefix-below-the-minimum"
        ),
        pytest.param(
            {},
            later_call("claude-haiku-4-5"),
            {**CACHE_MISSED, "cache_creation_input_tokens": 5000},
            id="a-prefix-below-this-models-minimum",
        ),
        pytest.param(
            {},
            later_call(),
            {"input_tokens": 300, "output_tokens": 1},
            id="a-prompt-the-api-counts-below-the-minimum",
        ),
        pytest.param({}, later_call("claude-next-9"), CACHE_MISSED, id="a-model-not-in-the-table"),
        pytest.param(
            {"fallbacks": "default"},
            later_call(),
            {
                **CACHE_MISSED,
                "iterations": [
                    iteration("message", 1143, 1),
                    iteration("fallback_message", 1143, 1, model="claude-opus-4-8"),
                ],
            },
            id="another-model-wrote-the-reply",
        ),
    ],
)
@pytest.mark.asyncio
async def test_the_cache_warning_stays_quiet_when_nothing_could_be_read(
    options, request_, usage, caplog
):
    """A miss is only news when the prefix had been cached. It had not on the first call of a conversation, with caching off, when the tools and system prompt are shorter than the model's minimum (estimated from their length, against the model's own minimum), when the API's own count of the whole prompt is below the minimum (the estimate from length can overshoot), for a model whose minimum is not known, or when a fallback model answered, whose cache is its own."""
    provider, _ = make_provider(FakeServer(reply(text(0, "Hi"), usage=usage)), **options)

    with caplog.at_level(logging.WARNING, logger="meshloop.providers.anthropic"):
        await bounded(provider.complete(request_))

    assert cache_warnings(caplog) == []


@pytest.mark.proof(CACHE_MISS_WARNING, env="anthropic")
@pytest.mark.asyncio
async def test_the_cache_warning_is_shown_once_per_model(caplog):
    """A prefix that changes on every call misses on every call: one warning per model says it, not one per call."""
    provider, _ = make_provider(FakeServer(reply(text(0, "Hi"), usage=CACHE_MISSED)))

    with caplog.at_level(logging.WARNING, logger="meshloop.providers.anthropic"):
        for model in (MODEL, MODEL, MODEL, "claude-sonnet-5-5", "claude-sonnet-5-5"):
            await bounded(provider.complete(later_call(model)))

    warnings = cache_warnings(caplog)
    assert [MODEL in w for w in warnings] == [True, False]
    assert "'claude-sonnet-5-5'" in warnings[1]


@pytest.mark.proof(CACHE_MISS_WARNING, env="anthropic")
@pytest.mark.asyncio
async def test_through_the_agent_a_second_call_that_reads_nothing_logs_the_warning(caplog):
    """From the second call of a run: call 1 writes the prefix, call 2 should read it. Here it reads nothing, and the warning comes once, for call 2."""
    first = reply(
        tool_use(0, "toolu_1", "get_price", '{"item": "cable"}'),
        stop_reason="tool_use",
        usage={"input_tokens": 3, "cache_creation_input_tokens": 1100, "output_tokens": 1},
    )
    server = FakeServer(first, reply(text(0, "A cable is $4."), usage=CACHE_MISSED))
    provider, _ = make_provider(server)
    agent = Agent(MODEL, provider=provider, tools=[get_price], system=LONG_SYSTEM)

    with caplog.at_level(logging.WARNING, logger="meshloop.providers.anthropic"):
        result = await bounded(agent.arun("What does a cable cost?"))

    assert (result.answer, len(server.requests)) == ("A cable is $4.", 2)
    (warning,) = cache_warnings(caplog)
    assert "read nothing from the cache" in warning


@pytest.mark.proof(CACHE_PRICE_WARNING, env="anthropic")
@pytest.mark.parametrize(("cache", "ttl"), [("5m", "5m"), ("1h", "1h"), ("off", None)])
def test_the_provider_names_how_long_its_cache_entries_live(cache, ttl):
    """cost.md WP-3: the agent reads cache_ttl to check the cache-write price it was given; with caching off there is no lifetime."""
    provider, _ = make_provider(FakeServer(HI), cache=cache)

    assert provider.cache_ttl == ttl


def price_warnings(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [
        r.getMessage()
        for r in caplog.records
        if r.name == "meshloop.agent" and "cache-write rate" in r.getMessage()
    ]


@pytest.mark.proof(CACHE_PRICE_WARNING, env="anthropic")
@pytest.mark.parametrize(
    ("cache", "cache_write", "right"),
    [
        pytest.param("1h", 5.0, 8.0, id="1h-priced-at-the-5-minute-rate"),
        pytest.param("5m", 8.0, 5.0, id="5m-priced-at-the-1-hour-rate"),
    ],
)
def test_a_cache_write_price_for_the_other_lifetime_logs_a_warning(
    cache, cache_write, right, caplog, monkeypatch
):
    """cost.md G6 (L-P2): with cache="1h" and the 5-minute write price ($5 instead of $8 on Claude Opus 5.5), every cache write is undercounted by 37.5%; the reverse overcounts. The agent says so when it is made, with the price that fits."""
    monkeypatch.setattr(meshloop.agent, "_warned", set())
    provider, _ = make_provider(FakeServer(HI), cache=cache)
    price = Price(input=4.0, output=20.0, cache_read=0.2, cache_write=cache_write)

    with caplog.at_level(logging.WARNING, logger="meshloop.agent"):
        Agent(MODEL, provider=provider, prices={MODEL: price})

    (warning,) = price_warnings(caplog)
    assert f"cache entries for {cache}" in warning
    assert f"model {MODEL!r}" in warning
    assert f"cache_write={right:g}" in warning


@pytest.mark.proof(CACHE_PRICE_WARNING, env="anthropic")
@pytest.mark.parametrize(
    ("cache", "cache_write"),
    [
        pytest.param("5m", 5.0, id="5m-at-its-rate"),
        pytest.param("1h", 8.0, id="1h-at-its-rate"),
        pytest.param("off", 8.0, id="caching-is-off"),
        pytest.param("1h", None, id="no-cache-write-price"),
    ],
)
def test_a_cache_write_price_that_fits_the_lifetime_logs_no_warning(
    cache, cache_write, caplog, monkeypatch
):
    """Only a price at the other lifetime's rate is a mistake to point out; a price that fits, no caching, or no cache-write price at all (such a call's cost is unknown, never guessed) is not."""
    monkeypatch.setattr(meshloop.agent, "_warned", set())
    provider, _ = make_provider(FakeServer(HI), cache=cache)
    price = Price(input=4.0, output=20.0, cache_write=cache_write)

    with caplog.at_level(logging.WARNING, logger="meshloop.agent"):
        Agent(MODEL, provider=provider, prices={MODEL: price})

    assert price_warnings(caplog) == []


@pytest.mark.proof(CACHE_PRICE_WARNING, env="anthropic")
def test_a_free_model_with_a_cache_price_builds_without_a_warning(caplog, monkeypatch):
    """A price of zero (a free or a local model) has no rate to compare a cache-write price with: the agent is made, and nothing is logged about it."""
    monkeypatch.setattr(meshloop.agent, "_warned", set())
    provider, _ = make_provider(FakeServer(HI), cache="5m")
    price = Price(input=0.0, output=0.0, cache_write=0.0)

    with caplog.at_level(logging.WARNING, logger="meshloop.agent"):
        Agent(MODEL, provider=provider, prices={MODEL: price})

    assert price_warnings(caplog) == []


@pytest.mark.proof(CACHE_PRICE_WARNING, env="anthropic")
def test_each_mispriced_model_gets_its_own_warning(caplog, monkeypatch):
    """The warning is shown once per model and lifetime, not once in all: two models priced at the 5-minute write rate under cache="1h" give two warnings, one naming each; the same Agent made again adds none; the first model priced at the 1-hour rate under cache="5m" is a third mistake, and gets a third warning."""
    monkeypatch.setattr(meshloop.agent, "_warned", set())
    provider, _ = make_provider(FakeServer(HI), cache="1h")
    prices = {
        MODEL: Price(input=4.0, output=20.0, cache_write=5.0),
        "claude-haiku-5-5": Price(input=0.10, output=0.50, cache_write=0.125),
    }

    five_minutes, _ = make_provider(FakeServer(HI), cache="5m")
    hour_rate = {MODEL: Price(input=4.0, output=20.0, cache_write=8.0)}

    with caplog.at_level(logging.WARNING, logger="meshloop.agent"):
        Agent(MODEL, provider=provider, prices=prices)
        Agent(MODEL, provider=provider, prices=prices)
        Agent(MODEL, provider=five_minutes, prices=hour_rate)

    warnings = price_warnings(caplog)
    assert len(warnings) == 3
    assert f"model {MODEL!r}" in warnings[0] and "cache_write=8" in warnings[0]
    assert "model 'claude-haiku-5-5'" in warnings[1] and "cache_write=0.2" in warnings[1]
    assert "cache entries for 5m" in warnings[2] and "cache_write=5" in warnings[2]
