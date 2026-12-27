"""A provider for Claude, through Anthropic's Messages API and the official ``anthropic`` SDK.

The SDK is an optional extra: ``pip install 'meshloop[anthropic]'``. ``import meshloop``
never imports it, and making an ``AnthropicProvider`` without it is a ``ConfigError`` that
says what to install. ``resolve("anthropic/<model>")`` makes one (see ``providers``).

Choices, and why:

* Every call streams, ``complete`` too. A long reply to a request that is not streamed can
  run into an idle timeout on the way, and the SDK refuses such requests when it expects
  them to run long. ``complete`` reads the same stream and shows none of it, so it can
  still retry a reply that broke off halfway; ``stream`` retries only before its first
  delta (the ``StreamingProvider`` contract).
* The SDK's own retries are off (``max_retries=0`` on its client). This provider retries
  by meshloop's table (ADR 0007 A), so ``lost_attempts`` counts exactly the attempts that
  may have been billed, and a ``Retry-After`` longer than ``max_retry_after_s`` ends the
  call as retryable rather than trying again before the server allows it.
* Each reply's content blocks are kept as they arrived (``ProviderState``, dialect
  ``"anthropic-messages"``) and sent back unchanged on later turns: Claude refuses or
  ignores thinking blocks that were edited, and a changed block can miss the prompt
  cache. Only the tool call ids are replaced, by the ones the agent gave the calls, and
  after a server-side fallback the blocks the API says to leave out are left out.
* Prompt caching is on (``cache="5m"``): a breakpoint on the last system block, which
  caches the tools and the system prompt, and the top-level automatic one, which moves
  with the conversation. Both have the same lifetime (``cache_ttl``), so price cache writes
  at that lifetime's rate (``Price.cache_write``: for Claude Opus 5.5, $5 per million tokens
  for ``"5m"`` and $8 for ``"1h"``). A later call of a conversation that reads nothing from
  the cache, though its tools and system prompt are long enough to be cached, logs one
  warning per model: something in them changes between calls, or the entry expired.
* No error message holds a credential: the key, a sign-in token (``ant auth login``, a
  ``credentials=`` provider), which only the failed request itself carries, or a password
  in a URL. No SDK exception is chained to a ``ProviderError``, so a traceback that shows
  every frame's locals cannot show one either.
* A reply is complete at ``message_stop``. What the connection does after that (it drops,
  or it never ends the body) cannot cost the reply, nor a second paid attempt.
"""

from __future__ import annotations

import asyncio
import contextlib
import inspect
import json
import logging
import math
import random
import re
import threading
import urllib.parse
import weakref
from collections.abc import AsyncGenerator, AsyncIterator, Awaitable, Callable, Iterable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from typing import TYPE_CHECKING, Any, Literal, cast

from ..errors import ConfigError, ProviderError
from ..types import (
    AssistantMessage,
    Message,
    ModelRequest,
    ModelResponse,
    ModelUsage,
    NamedToolChoice,
    ProviderState,
    ReasoningDelta,
    StreamDelta,
    SystemMessage,
    TextDelta,
    ToolCall,
    ToolCallDelta,
    ToolMessage,
    ToolSchema,
    Usage,
    UserMessage,
    clean_text,
)
from ._too_long import says_too_long

if TYPE_CHECKING:
    import httpx2
    from anthropic import AsyncAnthropic, AsyncStream

DIALECT = "anthropic-messages"
# The beta that turns on server-side fallbacks (the ``fallbacks`` request field).
FALLBACK_BETA = "server-side-fallback-2026-07-01"
_INSTALL = "pip install 'meshloop[anthropic]'"
_CONNECT_TIMEOUT_S = 10.0  # a dead host fails in seconds; a slow reply gets timeout_s
_MAX_MESSAGE = 600  # characters; the start of a server's reply says what went wrong
_MAX_COUNT = 10**15  # the largest token count read (the bound CORE uses); more is no real count
# After message_stop, the most seconds spent reading the end of the body (so the connection
# can be used again); a server that sends nothing more is not waited for longer.
_DRAIN_S = 1.0
_FINISH = {
    "end_turn": "stop",
    "stop_sequence": "stop",
    "tool_use": "tool_calls",
    "max_tokens": "length",
    "model_context_window_exceeded": "context_window",  # not "length": more output cannot help
    "refusal": "refusal",
}
# An error inside a stream that began with HTTP 200 names only its type: the status that
# type has as an HTTP error, so the retry table applies to it too.
_ERROR_STATUS = {
    "invalid_request_error": 400,
    "authentication_error": 401,
    "billing_error": 402,
    "permission_error": 403,
    "not_found_error": 404,
    "conflict_error": 409,
    "request_too_large": 413,
    "rate_limit_error": 429,
    "api_error": 500,
    "timeout_error": 504,
    "overloaded_error": 529,
}
# Header names whose values are credentials, so never shown in an error message.
_SECRET_HEADER = re.compile(r"auth|key|token|secret|cookie", re.IGNORECASE)
# A query value of the address may be a credential too: one under such a name, or one long
# enough to be nothing else. A value under 8 characters is no real key, and redacting it
# would blank out every word that holds it (the rule of the OpenAI-compatible provider).
# The floor holds for each form a value is redacted in, decoded ones too (_url_secrets).
_SECRET_QUERY = re.compile(
    r"auth|key|token|secret|pass|pwd|cookie|session|sig|credential", re.IGNORECASE
)
_MIN_SECRET = 8
# The shape of Anthropic's keys and tokens (sk-ant-api03-..., sk-ant-oat01-...), in any
# encoding: the last guard, for a credential meshloop never saw, such as one a proxy quotes.
_TOKEN_SHAPE = re.compile(r"sk-ant-[A-Za-z0-9_\-+/=%\\]{8,}")
# The shortest prefix each model caches, in tokens (Anthropic's prompt caching docs, read in
# November 2026). A shorter one is not cached, silently: no error, and no cache counts.
_CACHE_MINIMUM = {
    **dict.fromkeys(
        (
            "claude-opus-5-5",
            "claude-opus-5",
            "claude-fable-5",
            "claude-fable-5-1",
            "claude-fable-5-2",
            "claude-mythos-5",
            "claude-mythos-5-1",
            "claude-mythos-5-2",
            "claude-sonnet-5-5",
            "claude-haiku-5-5",
        ),
        512,
    ),
    **dict.fromkeys(
        (
            "claude-opus-4-8",
            "claude-sonnet-5",
            "claude-sonnet-4-6",
            "claude-sonnet-4-5",
            "claude-opus-4-1",
            "claude-opus-4",
            "claude-sonnet-4",
        ),
        1024,
    ),
    **dict.fromkeys(("claude-opus-4-7", "claude-mythos-preview", "claude-3-5-haiku"), 2048),
    **dict.fromkeys(("claude-opus-4-6", "claude-opus-4-5", "claude-haiku-4-5"), 4096),
}
# The parts of a request that the token-counting endpoint takes, and how long it may think.
_COUNTED = frozenset(
    {"model", "messages", "system", "tools", "tool_choice", "thinking", "output_config"}
)
_COUNT_S = 30.0
_DATED = re.compile(r"[-@]\d{8}$")  # claude-sonnet-4-5-20250929, claude-haiku-4-5@20251001
# The size of the tools and the system prompt, in tokens, is estimated from their length.
_CHARS_PER_TOKEN = 4

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class _Failure:
    """An attempt that failed: the error to raise when no retry is left (its message is
    already safe to show), whether the attempt may have been billed, how long the server
    asked to wait (``Retry-After``), and whether a sign-in token was refused (``refresh``:
    the SDK has dropped it, so one more attempt sends a new one)."""

    error: ProviderError
    lost: bool
    retry_after: float | None = None
    refresh: bool = False


class AnthropicProvider:
    """Claude through Anthropic's Messages API (``pip install 'meshloop[anthropic]'``).

    It implements ``StreamingProvider``. Claude takes no ``temperature`` and no
    ``reasoning_effort`` of ``"none"`` or ``"minimal"``: a request with one is a
    ``ProviderError`` that is not retryable, never a value quietly dropped. A forced
    ``tool_choice`` (``"required"`` or a named tool) goes as ``auto``, with a warning, to the
    models that answer it with a 400 (Claude Opus 5.5, Sonnet 5.5, Fable and Mythos 5.1 and
    5.2).
    """

    dialect = DIALECT
    # Anthropic reports tokens, never a price: a budget needs prices= on the agent.
    reports_cost = False

    def __init__(
        self,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        cache: Literal["off", "5m", "1h"] = "5m",
        fallbacks: Sequence[str] | Literal["default"] | None = None,
        thinking: Literal["adaptive"] | None = "adaptive",
        thinking_display: Literal["summarized", "omitted"] | None = None,
        eager_input_streaming: bool = True,
        default_max_tokens: int = 32_000,
        timeout_s: float = 600,
        max_retries: int = 2,
        backoff_base_s: float = 0.5,
        backoff_cap_s: float = 8.0,
        max_retry_after_s: float = 60.0,
        client: AsyncAnthropic | None = None,
        transport: httpx2.AsyncBaseTransport | None = None,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
        rng: random.Random | None = None,
    ) -> None:
        """Every setting is checked here, so a mistake is a ``ConfigError`` now rather than
        a failed call later.

        Args:
            api_key: sent as ``Authorization: Bearer <key>``. None lets the SDK look, in
                order, at ``ANTHROPIC_API_KEY``, ``ANTHROPIC_AUTH_TOKEN``, the profile
                ``ANTHROPIC_PROFILE`` names, workload identity federation and the active
                profile from ``ant auth login``; finding nothing is a ``ConfigError``.
            base_url: None means ``ANTHROPIC_BASE_URL``, else ``https://api.anthropic.com``.
                It takes no user name or password (the credential goes in a header, and
                the HTTP library would send them instead of it) and no query or fragment
                (the SDK would add the path after them).
            cache: the prompt cache's lifetime, ``"5m"`` or ``"1h"``, or ``"off"``.
            fallbacks: what the API runs when the model declines (``stop_reason:
                "refusal"``): ``"default"`` lets it pick by the refusal's category, a list
                names the models. Sent with the ``server-side-fallback-2026-07-01`` beta.
                The reply's ``usage_by_model`` names each model that ran, so give each one
                a price in ``Agent(prices=...)``.
            thinking: ``"adaptive"`` sends ``thinking={"type": "adaptive"}``; None sends no
                ``thinking`` field, for a model that takes no adaptive thinking (Claude
                Haiku 4.5). Thinking is never switched off: Claude Opus 5.5 and later
                refuse that.
            thinking_display: ``"summarized"`` returns readable summaries of the thinking
                (streamed as ``ReasoningDelta``), ``"omitted"`` returns none; None keeps
                the model's default.
            eager_input_streaming: stream each tool call's input as it is written. False
                leaves the field out, for a proxy that refuses it.
            default_max_tokens: ``max_tokens`` for a request without ``max_output_tokens``.
            timeout_s: the longest wait for the next part of a reply. Connecting gets at
                most 10 seconds of it.
            max_retries: attempts after the first, for the failures that can be retried.
                A sign-in token the API refuses (HTTP 401) is not one of them: the SDK
                drops it, and the call is sent once more, at once, with a new one.
            client: an ``AsyncAnthropic`` (or a cloud platform's client) to send through,
                with its own credentials, address and HTTP client. Its retries are off for
                these calls; meshloop never closes it.
            transport: the ``httpx2`` transport for the clients this provider makes, such
                as ``httpx2.MockTransport`` in tests.
            sleep, rng: the wait between attempts and the jitter's randomness, for tests.
        """
        self.cache: Literal["off", "5m", "1h"] = _one_of("cache", cache, ("off", "5m", "1h"))
        self.fallbacks = _checked_fallbacks(fallbacks)
        self.thinking: Literal["adaptive"] | None = _one_of(
            "thinking", thinking, ("adaptive", None)
        )
        self.thinking_display: Literal["summarized", "omitted"] | None = _one_of(
            "thinking_display", thinking_display, ("summarized", "omitted", None)
        )
        if self.thinking is None and self.thinking_display is not None:
            raise ConfigError("thinking_display needs thinking='adaptive'")
        if not isinstance(eager_input_streaming, bool):
            raise ConfigError(
                f"eager_input_streaming must be True or False, got {eager_input_streaming!r}"
            )
        self.eager_input_streaming = eager_input_streaming
        self.default_max_tokens = _whole("default_max_tokens", default_max_tokens, minimum=1)
        self.max_retries = _whole("max_retries", max_retries, minimum=0)
        self.timeout_s = _seconds_setting("timeout_s", timeout_s, positive=True)
        self.backoff_base_s = _seconds_setting("backoff_base_s", backoff_base_s)
        self.backoff_cap_s = _seconds_setting("backoff_cap_s", backoff_cap_s)
        self.max_retry_after_s = _seconds_setting("max_retry_after_s", max_retry_after_s)
        self._sleep = sleep
        self._rng = rng or random.Random()
        self._cache_warned: set[str] = set()  # models already warned about a cache miss
        self._cache_warned_lock = threading.Lock()
        self._unforced: set[str] = set()  # models already warned about a forced tool_choice

        _sdk()  # a missing package is a ConfigError, before anything else is made
        import httpx2  # the SDK's HTTP library, there whenever the SDK is

        self._timeout = httpx2.Timeout(
            self.timeout_s, connect=min(self.timeout_s, _CONNECT_TIMEOUT_S)
        )
        self._clients: weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, AsyncAnthropic]
        self._clients = weakref.WeakKeyDictionary()
        self._clients_lock = threading.Lock()  # loops in different threads share _clients
        self._shared: AsyncAnthropic | None = None
        self._spare: AsyncAnthropic | None = None
        self._transport = transport
        if client is not None:
            if not inspect.iscoroutinefunction(getattr(client, "close", None)):
                # A synchronous client would block the event loop for the whole reply.
                raise ConfigError(
                    "client must be an asynchronous client, such as anthropic.AsyncAnthropic() "
                    f"or anthropic.AsyncAnthropicBedrock(), got {type(client).__name__}"
                )
            if api_key is not None or base_url is not None or transport is not None:
                raise ConfigError(
                    "pass api_key=, base_url= and the transport to the client you pass in, "
                    "not next to it"
                )
            self._api_key: str | None = None
            self._base_url: str | None = None
            address = str(client.base_url)
            self._secrets = _secret_forms([*_client_secrets(client), *_url_secrets(address)])
            self._shared = client.with_options(max_retries=0)
            self.base_url = _shown_url(address)  # its owner chose it: shown, never refused
            return
        self._api_key = _checked_key(api_key)
        self._base_url = _checked_base_url(base_url)
        self._secrets = _secret_forms([self._api_key])
        problem: str | None = None
        try:
            first = self._new_client()
        except Exception as exc:  # the SDK's own check of its settings
            problem = self._safe(f"{type(exc).__name__}: {exc}")
        if problem is not None:
            raise ConfigError(f"could not set up the Anthropic client: {problem}")
        if not _has_credentials(first):
            raise ConfigError(
                "no Anthropic credentials: sign in with `ant auth login`, set "
                "ANTHROPIC_API_KEY, or pass api_key="
            )
        # The address can still come from ANTHROPIC_BASE_URL or a profile, past the check of
        # base_url=, so a credential in it is redacted and never shown.
        address = str(first.base_url)
        self._secrets = _secret_forms(
            [self._api_key, *_client_secrets(first), *_url_secrets(address)]
        )
        self._spare = first  # the first loop that calls gets this one
        self.base_url = _shown_url(address)

    def __repr__(self) -> str:  # never show a credential: base_url is the shown form
        return f"AnthropicProvider(base_url={self.base_url!r}, cache={self.cache!r})"

    @property
    def cache_ttl(self) -> Literal["5m", "1h"] | None:
        """How long the cache entries this provider writes live, or None when it caches
        nothing. Every breakpoint has this lifetime, so the agent checks it against the
        cache-write price it was given (1.25x input for ``"5m"``, 2x for ``"1h"``)."""
        return None if self.cache == "off" else self.cache

    async def complete(self, request: ModelRequest) -> ModelResponse:
        """The reply to ``request``. It is streamed too (see the module docstring), but
        nothing is shown, so a reply that breaks off halfway can still be tried again."""
        async with contextlib.aclosing(self._run(request, show=False)) as items:
            async for item in items:
                if isinstance(item, ModelResponse):
                    return item
        raise AssertionError("unreachable: _run ends with a ModelResponse or raises")

    def stream(self, request: ModelRequest) -> AsyncIterator[StreamDelta | ModelResponse]:
        """The reply's text, thinking summaries and tool calls as they are written, then
        the ``ModelResponse`` that ``complete`` returns (see ``StreamingProvider``).

        After a server-side fallback, the calls the declining model began are not made, so
        the calls are numbered from 0 again: a ``ToolCallDelta`` with a new id at an index
        already used replaces the call shown there before.
        """
        return self._run(request, show=True)

    async def count_tokens(self, request: ModelRequest) -> int | None:
        """How many tokens Claude counts in ``request`` (``CountingProvider``), from the API's
        free token-counting endpoint, asked once. ``ProviderError`` when it does not answer."""
        params = self._params(request)
        counted = {name: value for name, value in params.items() if name in _COUNTED}
        client = self._get_client()
        failure: _Failure | None = None
        try:
            async with asyncio.timeout(min(_COUNT_S, self.timeout_s)):
                count = await client.messages.count_tokens(**counted, timeout=self._timeout)
        except TimeoutError:
            failure = _Failure(ProviderError("the Anthropic API did not count in time"), lost=False)
        except Exception as exc:  # every SDK failure becomes a ProviderError, as in _run
            failure = self._failure(exc, _Reply(request.model), client)
        if failure is not None:  # raised outside the except blocks: see _run
            raise failure.error
        return count.input_tokens

    async def _run(
        self, request: ModelRequest, *, show: bool
    ) -> AsyncGenerator[StreamDelta | ModelResponse, None]:
        """Send ``request`` and read the reply, retrying by the table until it answers or
        no retry is left. With ``show``, deltas are yielded, and none is retried after."""
        params = self._params(request)
        attempt = lost = 0
        refreshed = False
        while True:
            reply = _Reply(request.model)
            failure: _Failure | None = None
            shown = False
            stream: AsyncStream[Any] | None = None
            client = self._get_client()  # per attempt: a retry after aclose() gets a new one
            try:
                stream = await self._open(client, params)
            except Exception as exc:  # every SDK failure becomes a ProviderError, below
                failure = self._failure(exc, reply, client)
            if stream is not None:
                try:
                    while failure is None and not reply.finished:
                        try:
                            event = await anext(stream)
                            data = event.to_dict(mode="json", warnings=False)
                        except StopAsyncIteration:
                            break
                        except Exception as exc:
                            failure = self._failure(exc, reply, client)
                            break
                        try:
                            deltas = reply.feed(data)
                        except ProviderError as exc:  # an event that makes no sense
                            failure = _Failure(self._redacted(exc), lost=True)
                            break
                        if show:
                            for delta in deltas:
                                shown = True
                                yield delta
                    if reply.finished:
                        await self._drain(stream)
                finally:
                    # Releases the connection, also when the caller stops reading early.
                    with contextlib.suppress(Exception):
                        await stream.close()
            if failure is None:
                if reply.finished:
                    response = reply.response(lost)
                    self._check_cache(request, params, response)
                    yield response
                    return
                failure = _Failure(
                    ProviderError("the reply stream ended before the reply did", retryable=True),
                    lost=True,
                )
            if failure.refresh and not refreshed and not shown:
                # The API refused a sign-in token before doing any work, and the SDK has
                # dropped it: send once more, at once, so a new one goes. Not a retry of
                # max_retries, and never twice in one call.
                refreshed = True
                continue
            if failure.lost:
                lost += 1
            wait = None if shown else self._wait(attempt, failure)
            if wait is None:
                # A new error, raised outside any except block, so no SDK exception is
                # chained to it: a traceback cannot show the key either.
                error = failure.error
                raise ProviderError(
                    str(error),
                    status=error.status,
                    retryable=error.retryable,
                    lost_attempts=lost,
                    too_long=error.too_long,
                )
            await self._sleep(wait)
            attempt += 1

    async def _drain(self, stream: AsyncStream[Any]) -> None:
        """Read the rest of the body after ``message_stop``: a response closed before its
        end closes its connection, so draining it lets the next call reuse the connection.
        Nothing after ``message_stop`` can change the reply, so whatever comes is ignored,
        a failure (a connection dropped before the body's end) loses nothing, and a server
        that never ends the body is waited for no more than a second, or ``timeout_s`` when
        that is shorter."""
        with contextlib.suppress(Exception):
            async with asyncio.timeout(min(_DRAIN_S, self.timeout_s)):
                async for _ in stream:
                    pass

    async def _open(self, client: AsyncAnthropic, params: dict[str, Any]) -> AsyncStream[Any]:
        """Send the request once; the reply's events are read from what this returns."""
        if self.fallbacks is None:
            stream = await client.messages.create(**params, stream=True, timeout=self._timeout)
        else:
            stream = await client.beta.messages.create(
                **params,
                stream=True,
                timeout=self._timeout,
                betas=[FALLBACK_BETA],
                fallbacks="default"
                if self.fallbacks == "default"
                else [{"model": m} for m in self.fallbacks],
            )
        # The keyword arguments come as one dict, so the SDK's overloads cannot pick a type.
        return cast("AsyncStream[Any]", stream)

    def _failure(self, exc: Exception, reply: _Reply, client: Any) -> _Failure:
        """What a failed attempt means, by the shared table (ADR 0007 A)."""
        import anthropic

        # A sign-in token is fetched for each request, so only the request that failed knows
        # it: the credentials it carried are removed from the message too.
        sent = _sent_credentials(exc)
        if isinstance(exc, anthropic.APIStatusError):
            headers = exc.response.headers
            refresh = False
            if exc.status_code == 200:  # an error event inside a stream that had begun
                status = _ERROR_STATUS.get(exc.type or "")
                retryable, lost = _by_status(status) if status is not None else (False, True)
                # Once the server started the message, the attempt may be billed.
                lost = lost or reply.started
                text = f"the Anthropic API failed during the reply: {exc}"
            else:
                status = exc.status_code
                retryable, lost = _by_status(status)
                text = f"the Anthropic API answered {exc}"
                # A token credential: the SDK's auth flow drops a token the API refused, so
                # the next attempt fetches a new one (the SDK's own retry does the same).
                refresh = status == 401 and getattr(client, "credentials", None) is not None
            should_retry = headers.get("x-should-retry")
            if should_retry in ("true", "false"):
                retryable = should_retry == "true"
            too_long = says_too_long(status, text)
            error = ProviderError(
                self._safe(text, sent),
                status=status,
                retryable=retryable and not too_long,  # the same request never fits
                too_long=too_long,
            )
            return _Failure(error, lost, _retry_after(headers), refresh=refresh)
        if isinstance(exc, anthropic.APIConnectionError):  # APITimeoutError is one too
            retryable, lost = _by_cause(exc.__cause__)
            what = "timed out" if isinstance(exc, anthropic.APITimeoutError) else "failed"
            text = f"the request to the Anthropic API {what}: {exc}"
            return _Failure(ProviderError(self._safe(text, sent), retryable=retryable), lost)
        # Anything else from the SDK (no credential at send time, a setting it refuses, an
        # event it cannot read) fails the same way every time. Once the server started the
        # message, the attempt may be billed.
        text = f"the Anthropic SDK failed ({type(exc).__name__}): {exc}"
        return _Failure(ProviderError(self._safe(text, sent)), lost=reply.started)

    def _check_cache(
        self, request: ModelRequest, params: dict[str, Any], response: ModelResponse
    ) -> None:
        """Warn, once per model, when a later call of a conversation read nothing from the
        cache although its tools and system prompt are long enough to be cached: the call
        before wrote them, so a change in them (a date, an id, a list in another order) or
        an expired entry made this call pay for them again. A prefix below the model's
        minimum is never cached, so it is no reason to warn; nor is a reply that another
        model wrote (a fallback), whose cache is that model's own."""
        usage = response.usage
        if self.cache == "off" or usage is None or usage.cache_read_tokens > 0:
            return
        if not any(isinstance(m, AssistantMessage) for m in request.messages):
            return  # the first call of a conversation: nothing could be cached for it yet
        if any(part.model != request.model for part in response.usage_by_model):
            return
        minimum = _CACHE_MINIMUM.get(_DATED.sub("", request.model))
        if minimum is None or usage.input_tokens < minimum:
            return
        size = sum(len(block["text"]) for block in params.get("system", ()))
        if "tools" in params:
            size += len(json.dumps(params["tools"], ensure_ascii=False))
        tokens = size // _CHARS_PER_TOKEN
        if tokens < minimum:
            return
        with self._cache_warned_lock:
            if request.model in self._cache_warned:
                return
            self._cache_warned.add(request.model)
        logger.warning(
            "prompt cache: a later call of a conversation with model %r read nothing from the "
            "cache (cache_read_input_tokens 0). Its tools and system prompt, about %d tokens "
            "by their length, are above the model's minimum of %d, so the call before cached "
            "them: something in them changes between calls (a date, an id, a list in another "
            "order), or the entry expired (cache=%r) between the calls. This call paid for "
            "them in full again. Shown once per model.",
            request.model,
            tokens,
            minimum,
            self.cache,
        )

    def _wait(self, attempt: int, failure: _Failure) -> float | None:
        """Seconds to wait before the next attempt, or None when there is none."""
        if not failure.error.retryable or attempt >= self.max_retries:
            return None
        if failure.retry_after is not None:
            # Trying again before the server allows it would only fail again.
            return failure.retry_after if failure.retry_after <= self.max_retry_after_s else None
        return self._rng.uniform(0, min(self.backoff_cap_s, self.backoff_base_s * 2**attempt))

    def _safe(self, text: str, sent: Iterable[str] = ()) -> str:
        """``text`` as it may leave the provider: without a credential, encodable, short.
        ``sent`` are the credentials of the request it is about. Every form of each is
        removed, longest first, then anything shaped like an Anthropic key or token, and
        all of it before the cut, so a cut never leaves part of one."""
        text = clean_text(text)
        secrets = self._secrets
        extra = _secret_forms(sent)
        if extra:
            secrets = tuple(sorted({*secrets, *extra}, key=len, reverse=True))
        for secret in secrets:
            text = text.replace(secret, "***")
        text = _TOKEN_SHAPE.sub("***", text)
        return text if len(text) <= _MAX_MESSAGE else text[:_MAX_MESSAGE] + "..."

    def _redacted(self, error: ProviderError) -> ProviderError:
        return ProviderError(self._safe(str(error)), status=error.status, retryable=error.retryable)

    def _new_client(self) -> AsyncAnthropic:
        import anthropic

        http_client = None
        if self._transport is not None:  # the SDK's defaults, on this transport
            http_client = anthropic.DefaultAsyncHttpxClient(transport=self._transport)
        return anthropic.AsyncAnthropic(
            api_key=self._api_key, base_url=self._base_url, max_retries=0, http_client=http_client
        )

    def _get_client(self) -> AsyncAnthropic:
        """The client to send with: the one passed in, else the running loop's own.

        An HTTP client works only on the loop it was made on, so every loop gets its own,
        made on its first call. A closed loop's client can no longer be closed, so it is
        dropped; a loop that is garbage collected takes its entry along.
        """
        if self._shared is not None:
            return self._shared
        loop = asyncio.get_running_loop()
        with self._clients_lock:
            for closed in [other for other in self._clients if other.is_closed()]:
                del self._clients[closed]
            client = self._clients.get(loop)
            if client is None:
                client, self._spare = self._spare or self._new_client(), None
                self._clients[loop] = client
            return client

    async def aclose(self) -> None:
        """Close the running loop's client and forget it; a later call opens a new one.

        A client passed in stays open: it is its owner's to close. ``Agent.run()`` starts
        a new loop every time and calls this before that loop ends.
        """
        if self._shared is not None:
            return
        with self._clients_lock:
            client = self._clients.pop(asyncio.get_running_loop(), None)
        if client is not None:
            await client.close()

    # ---- the request ------------------------------------------------------------------

    def _params(self, request: ModelRequest) -> dict[str, Any]:
        """The Messages API request for ``request``, as keyword arguments for the SDK."""
        if request.temperature is not None:
            raise ProviderError(
                "the Anthropic API takes no temperature (API version 2026-10-21 refuses it "
                "on every model): leave temperature unset"
            )
        effort = request.reasoning_effort
        if effort in ("none", "minimal"):
            raise ProviderError(
                f"Claude has no reasoning_effort {effort!r}: use 'low', 'medium', 'high', "
                "'xhigh' or 'max', or leave it unset"
            )
        params: dict[str, Any] = {
            "model": request.model,
            "max_tokens": request.max_output_tokens or self.default_max_tokens,
            "messages": _messages(request.messages),
        }
        cache = {"type": "ephemeral", "ttl": self.cache} if self.cache != "off" else None
        system: list[dict[str, Any]] = [
            {"type": "text", "text": m.content}
            for m in request.messages
            if isinstance(m, SystemMessage) and m.content
        ]
        if system:
            if cache is not None:
                system[-1]["cache_control"] = dict(cache)
            params["system"] = system
        if cache is not None:
            params["cache_control"] = dict(cache)
        if request.tools:
            params["tools"] = [self._tool(t) for t in request.tools]
        choice = _tool_choice(request)
        if choice is not None and choice["type"] in _FORCED and _refuses_forced(request.model):
            choice = self._unforce(request.model, choice)
        if choice is not None:
            params["tool_choice"] = choice
        if self.thinking is not None:
            params["thinking"] = {"type": self.thinking}
            if self.thinking_display is not None:
                params["thinking"]["display"] = self.thinking_display
        output: dict[str, Any] = {}
        if effort is not None:
            output["effort"] = effort
        if request.response_format is not None:
            output["format"] = {
                "type": "json_schema",
                "schema": request.response_format.json_schema,
            }
        if output:
            params["output_config"] = output
        user_id = request.metadata.get("user_id")
        if user_id:
            params["metadata"] = {"user_id": user_id}
        problem = _unencodable(params)
        if problem is not None:
            raise ProviderError(self._safe(f"the request cannot be sent as JSON: {problem}"))
        return params

    def _unforce(self, model: str, choice: dict[str, Any]) -> dict[str, Any]:
        """``choice`` as ``auto``, for a model that answers a forced choice with a 400 (X2):
        sent as it is, the run would fail at its first call. The API reference advises
        auto, with the prompt steering the model to the tool. Warned once per model, so at
        most once in a run (default taken 2026-12-26, owner to confirm)."""
        with self._cache_warned_lock:
            first = model not in self._unforced
            self._unforced.add(model)
        if first:
            logger.warning(
                "model %r refuses a forced tool_choice (%r) with a 400, so it is sent as "
                "'auto': the model may answer without calling a tool. Say in the prompt which "
                "tool to call. Shown once per model.",
                model,
                choice.get("name", "required"),
            )
        return {"type": "auto"} | (
            {"disable_parallel_tool_use": True} if choice.get("disable_parallel_tool_use") else {}
        )

    def _tool(self, tool: ToolSchema) -> dict[str, Any]:
        spec: dict[str, Any] = {"name": tool.name}
        if tool.description:
            spec["description"] = tool.description
        spec["input_schema"] = tool.parameters
        if self.eager_input_streaming:
            spec["eager_input_streaming"] = True
        return spec


def _messages(messages: Iterable[Message]) -> list[dict[str, Any]]:
    """The conversation in the API's shape. System messages go to ``system`` instead, and
    the results of consecutive tool calls share one user message, as the API asks."""
    out: list[dict[str, Any]] = []
    results: list[dict[str, Any]] = []
    for message in messages:
        if isinstance(message, ToolMessage):
            result: dict[str, Any] = {"type": "tool_result", "tool_use_id": message.tool_call_id}
            if message.content:
                result["content"] = message.content
            results.append(result)
            continue
        if results:
            out.append({"role": "user", "content": results})
            results = []
        if isinstance(message, UserMessage):
            out.append({"role": "user", "content": message.content})
        elif isinstance(message, AssistantMessage):
            blocks = _assistant_blocks(message)
            if blocks:  # a refusal has none: the API takes no empty assistant message
                out.append({"role": "assistant", "content": blocks})
    if results:
        out.append({"role": "user", "content": results})
    return out


def _assistant_blocks(message: AssistantMessage) -> list[dict[str, Any]]:
    """The reply as it is sent back: its stored blocks when this provider wrote them,
    else blocks built from its text and tool calls."""
    state = message.provider_state
    if state is not None and state.dialect == DIALECT:
        blocks = _stored_blocks(state.data, message.tool_calls)
        if blocks is not None:
            return blocks
    built: list[dict[str, Any]] = []
    if message.content:
        built.append({"type": "text", "text": message.content})
    for call in message.tool_calls:
        built.append({"type": "tool_use", "id": call.id, "name": call.name, "input": _input(call)})
    return built


def _stored_blocks(data: str, calls: Sequence[ToolCall]) -> list[dict[str, Any]] | None:
    """The stored blocks, unchanged but for two things: blocks before the last ``fallback``
    block that the API says to leave out are left out, and each ``tool_use`` id is the id
    of the message's own call at its position (the agent may have renamed it).

    None, so that the message's own fields win, when the blocks cannot be read, no longer
    match the calls, or could not be sent: a lone surrogate (a broken escape the server
    sent, which the agent cleaned in the message's text, but which decodes back from the
    state) or a NaN would make every later request fail to encode."""
    try:
        blocks = _strict_json(data)
    except (ValueError, RecursionError):
        return None
    if not isinstance(blocks, list) or not all(
        isinstance(b, dict) and isinstance(b.get("type"), str) for b in blocks
    ):
        return None
    blocks = _echoed(blocks)
    uses = [n for n, b in enumerate(blocks) if b["type"] == "tool_use"]
    if len(uses) != len(calls):
        return None
    for n, call in zip(uses, calls, strict=True):
        if blocks[n].get("id") != call.id:
            blocks[n] = {**blocks[n], "id": call.id}
    if _unencodable(blocks) is not None:
        return None
    return blocks


def _echoed(blocks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The fallback echo rule. Before the last ``fallback`` block only text, the fallback
    blocks themselves and server tool calls that have their results go back; thinking,
    tool calls and anything else the declining model wrote are left out. The ``fallback``
    block stays where it was: the API checks the thinking around it by its position."""
    last = max((n for n, b in enumerate(blocks) if b["type"] == "fallback"), default=None)
    if last is None:
        return blocks
    head = blocks[:last]
    calls = {b.get("id") for b in head if b["type"] == "server_tool_use"}
    results = {b.get("tool_use_id") for b in head if b["type"] != "server_tool_use"}
    paired = {i for i in calls & results if isinstance(i, str)}
    kept = [
        block
        for block in head
        if block["type"] in ("text", "fallback")
        or (block["type"] == "server_tool_use" and block.get("id") in paired)
        or (block["type"] != "server_tool_use" and block.get("tool_use_id") in paired)
    ]
    return kept + blocks[last:]


def _input(call: ToolCall) -> dict[str, Any]:
    """A call's arguments as the object the API takes; {} when they are not one (a reply
    cut off in the middle of its arguments, or a NaN no request can carry)."""
    try:
        value = _strict_json(call.arguments)
    except (ValueError, RecursionError):
        return {}
    return value if isinstance(value, dict) else {}


def _strict_json(text: str) -> Any:
    """``text`` read as JSON that a request can carry again. Python's reader also takes
    NaN and Infinity, and reads 1e999 as infinity, none of which a request can encode, so
    those raise ``ValueError``, as invalid JSON does."""
    return json.loads(text, parse_constant=_no_constant, parse_float=_finite)


def _no_constant(name: str) -> Any:
    raise ValueError(f"{name} is not JSON")


def _finite(text: str) -> float:
    value = float(text)
    if not math.isfinite(value):
        raise ValueError(f"{text} is too large for a number")
    return value


# The models the API reference says answer a forced tool_choice ({type: "any"} or {type:
# "tool"}) with a 400 (X2), matched as a whole name inside a model id, so a dated id, a
# Bedrock id ("us.anthropic.claude-sonnet-5-5-v1:0") and "[1m]" match too, and
# "claude-opus-5-50" does not.
_FORCE_REFUSERS = re.compile(
    r"(?<![a-z0-9-])claude-(?:opus-5-5|sonnet-5-5|fable-5-[12]|mythos-5-[12])(?![0-9])"
)
_FORCED = ("any", "tool")


def _refuses_forced(model: str) -> bool:
    return _FORCE_REFUSERS.search(model) is not None


def _tool_choice(request: ModelRequest) -> dict[str, Any] | None:
    choice, single = request.tool_choice, request.parallel_tool_calls is False
    if not request.tools and choice in (None, "auto", "none"):
        return None  # nothing to choose from; the API refuses tool_choice without tools
    if choice is None:
        return {"type": "auto", "disable_parallel_tool_use": True} if single else None
    if isinstance(choice, NamedToolChoice):
        spec: dict[str, Any] = {"type": "tool", "name": choice.name}
    else:
        spec = {"type": {"auto": "auto", "none": "none", "required": "any"}[choice]}
    if single and spec["type"] != "none":
        spec["disable_parallel_tool_use"] = True
    return spec


def _unencodable(params: Any) -> str | None:
    """Why ``params`` cannot be sent as JSON, or None. The SDK encodes the body outside its
    own error handling, so a NaN in a tool's schema or a lone surrogate in a message would
    escape it as a bare ``ValueError``."""
    try:
        json.dumps(params, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode()
    except (TypeError, ValueError, RecursionError) as exc:
        return f"{type(exc).__name__}: {exc}"
    return None


# ---- the reply ----------------------------------------------------------------------


class _Reply:
    """One reply, put together from its stream events as they arrive."""

    def __init__(self, requested_model: str) -> None:
        self._requested_model = requested_model
        self.started = False  # message_start arrived: the server took the request
        self.finished = False  # message_stop arrived: the reply is complete
        self._model: str | None = None
        self._blocks: dict[int, dict[str, Any]] = {}  # by the index the server gave
        self._pieces: dict[int, list[str]] = {}  # input_json_delta text, by block index
        self._arguments: dict[int, str] = {}  # a finished tool_use block's arguments
        self._calls: dict[int, int] = {}  # tool_use block index -> the call's position
        self._usage: dict[str, Any] = {}
        self._stop_reason: str | None = None
        self._stop_details: Any = None

    def feed(self, event: dict[str, Any]) -> list[StreamDelta]:
        """Take one event; what it adds that can be shown. An event that makes no sense is
        a ``ProviderError``; an event of a type this provider does not know is skipped."""
        kind = event.get("type")
        if kind == "message_start":
            return self._message_start(event)
        if not self.started and kind in (
            "content_block_start",
            "content_block_delta",
            "content_block_stop",
            "message_delta",
            "message_stop",
        ):
            raise _malformed(f"{kind} came before message_start")
        if kind == "content_block_start":
            return self._block_start(event)
        if kind == "content_block_delta":
            return self._block_delta(event)
        if kind == "content_block_stop":
            return self._block_stop(event)
        if kind == "message_delta":
            self._message_delta(event)
        elif kind == "message_stop":
            self.finished = True
        return []

    def _message_start(self, event: dict[str, Any]) -> list[StreamDelta]:
        message = event.get("message")
        if self.started or not isinstance(message, dict):
            raise _malformed("a second message_start, or one without a message")
        self.started = True
        model = message.get("model")
        self._model = model if isinstance(model, str) and model else None
        usage = message.get("usage")
        if isinstance(usage, dict):
            self._usage = dict(usage)
        return []

    def _block_start(self, event: dict[str, Any]) -> list[StreamDelta]:
        index = _index(event)
        block = event.get("content_block")
        if not isinstance(block, dict) or not isinstance(block.get("type"), str):
            raise _malformed(f"content block {index} has no type")
        if index in self._blocks:
            raise _malformed(f"content block {index} started twice")
        block = dict(block)
        self._blocks[index] = block
        kind = block["type"]
        if kind == "fallback":  # another model takes over: the calls before are not made
            self._calls.clear()
            return []
        if kind == "tool_use":
            call_id, name = block.get("id"), block.get("name")
            if not isinstance(call_id, str) or not isinstance(name, str):
                raise _malformed(f"tool_use block {index} has no id or name")
            position = self._calls[index] = len(self._calls)
            return [ToolCallDelta(index=position, id=call_id, name=name)]
        if kind == "text" and _text(block.get("text")):
            return [TextDelta(text=block["text"])]
        if kind == "thinking" and _text(block.get("thinking")):
            return [ReasoningDelta(text=block["thinking"])]
        return []

    def _block_delta(self, event: dict[str, Any]) -> list[StreamDelta]:
        index = _index(event)
        block = self._blocks.get(index)
        delta = event.get("delta")
        if block is None or not isinstance(delta, dict):
            raise _malformed(f"a delta for content block {index}, which has not started")
        kind, block_kind = delta.get("type"), block["type"]
        show = event.get("replayed") is not True  # a replayed piece was shown already
        if kind == "text_delta" and block_kind == "text":
            piece = _piece(delta, "text")
            block["text"] = _text(block.get("text")) + piece
            return [TextDelta(text=piece)] if show and piece else []
        if kind == "thinking_delta" and block_kind == "thinking":
            piece = _piece(delta, "thinking")
            block["thinking"] = _text(block.get("thinking")) + piece
            return [ReasoningDelta(text=piece)] if show and piece else []
        if kind == "signature_delta" and block_kind == "thinking":
            block["signature"] = _piece(delta, "signature")
        elif kind == "citations_delta" and block_kind == "text":
            citations = block.get("citations")
            block["citations"] = [
                *(citations if isinstance(citations, list) else []),
                delta.get("citation"),
            ]
        elif kind == "input_json_delta" and block_kind.endswith("tool_use"):
            piece = _piece(delta, "partial_json")
            self._pieces.setdefault(index, []).append(piece)
            position = self._calls.get(index)
            if show and piece and position is not None:
                return [ToolCallDelta(index=position, arguments=piece)]
        return []

    def _block_stop(self, event: dict[str, Any]) -> list[StreamDelta]:
        index = _index(event)
        block = self._blocks.get(index)
        if block is None:
            raise _malformed(f"content block {index} stopped before it started")
        if event.get("incomplete") is True:
            # Left out of the reply: it was cut off, or another model took over (its
            # fallback block comes next, at this index). An incomplete call is never made.
            del self._blocks[index]
            self._pieces.pop(index, None)
            self._calls.pop(index, None)
            return []
        return self._finish_block(index, block)

    def _finish_block(self, index: int, block: dict[str, Any]) -> list[StreamDelta]:
        """Fix a tool call's arguments, and its block's ``input``, once its last piece is in."""
        if not block["type"].endswith("tool_use") or index in self._arguments:
            return []
        text = "".join(self._pieces.pop(index, []))
        if text.strip():
            arguments = text  # exactly as written: the toolbox checks it against the schema
            # The block keeps its start's input unless the text is JSON a later request can
            # carry again: a NaN stored here would make every later request fail to encode.
            with contextlib.suppress(ValueError, RecursionError):
                value = _strict_json(text)
                if isinstance(value, dict):
                    block["input"] = value
        else:  # the whole input came with the block's start, if any
            start = block.get("input")
            arguments = json.dumps(
                start if isinstance(start, dict) else {}, ensure_ascii=False, separators=(",", ":")
            )
        self._arguments[index] = arguments
        position = self._calls.get(index)
        if not text.strip() and position is not None:
            return [ToolCallDelta(index=position, arguments=arguments)]
        return []

    def _message_delta(self, event: dict[str, Any]) -> None:
        delta = event.get("delta")
        if isinstance(delta, dict):
            reason = delta.get("stop_reason")
            if isinstance(reason, str):
                self._stop_reason = reason
            if "stop_details" in delta:
                self._stop_details = delta["stop_details"]
        usage = event.get("usage")
        if isinstance(usage, dict):  # cumulative counts: each one replaces the last
            self._usage.update({k: v for k, v in usage.items() if v is not None})

    def response(self, lost_attempts: int) -> ModelResponse:
        for index, block in self._blocks.items():
            self._finish_block(index, block)  # a block the stream never stopped
        order = sorted(self._blocks)
        blocks = [self._blocks[i] for i in order]
        boundary = max((n for n, b in enumerate(blocks) if b["type"] == "fallback"), default=-1)
        model = self._model
        if boundary >= 0:  # the model the last fallback went to wrote what follows it
            to = blocks[boundary].get("to")
            if isinstance(to, dict) and isinstance(to.get("model"), str) and to["model"]:
                model = to["model"]
        reason = self._stop_reason
        if reason == "refusal":  # declined: what it wrote before is discarded
            message = AssistantMessage(refusal=_refusal(self._stop_details))
        elif reason == "schema_enforcement_failed":  # the API says to discard the reply
            message = AssistantMessage()
        else:
            text = "".join(
                b["text"] for b in blocks if b["type"] == "text" and isinstance(b.get("text"), str)
            )
            calls = tuple(
                ToolCall(id=b["id"], name=b["name"], arguments=self._arguments[i])
                for n, (i, b) in enumerate(zip(order, blocks, strict=True))
                if n > boundary and b["type"] == "tool_use"
            )
            state = ProviderState(
                dialect=DIALECT, data=json.dumps(blocks, ensure_ascii=False, separators=(",", ":"))
            )
            message = AssistantMessage(content=text or None, tool_calls=calls, provider_state=state)
        usage, by_model = self._usage_parts()
        return ModelResponse(
            message=message,
            usage=usage,
            finish_reason=_FINISH.get(reason, reason) if reason is not None else None,
            model=model,
            usage_by_model=by_model,
            lost_attempts=lost_attempts,
        )

    def _usage_parts(self) -> tuple[Usage | None, tuple[ModelUsage, ...]]:
        """The tokens, and with ``usage.iterations`` each attempt's: the declined attempt,
        each fallback, any server-side step. Every reported iteration counts, so a call that
        several models served is priced in full, each part at its own model's price."""
        iterations = self._usage.get("iterations")
        if not isinstance(iterations, list) or not iterations:
            return _usage(self._usage), ()
        parts = []
        for entry in iterations:
            usage = _usage(entry)
            if usage is None:  # one part unknown makes the whole call's tokens unknown
                return None, ()
            model = entry.get("model")
            name = model if isinstance(model, str) and model else self._requested_model
            parts.append(ModelUsage(model=name, usage=usage))
        return sum((p.usage for p in parts), Usage()), tuple(parts)


def _usage(raw: Any) -> Usage | None:
    """Anthropic's counts as meshloop's (ADR 0001): ``input_tokens`` there leaves out the
    tokens read from or written to the cache, so they are added. None when the counts are
    missing or are no counts: such a reply's cost is unknown, never zero."""
    if not isinstance(raw, dict):
        return None
    fresh, output = _count(raw.get("input_tokens")), _count(raw.get("output_tokens"))
    read, write = (
        _count(raw.get("cache_read_input_tokens", 0) or 0),
        _count(raw.get("cache_creation_input_tokens", 0) or 0),
    )
    if fresh is None or output is None or read is None or write is None:
        return None
    return Usage(
        input_tokens=fresh + read + write,
        output_tokens=output,
        cache_read_tokens=read,
        cache_write_tokens=write,
    )


def _count(value: Any) -> int | None:
    """A token count, or None for anything that is not one (a bool, a float, a string, a
    negative number, or one above 10**15, which no reply can hold)."""
    return value if type(value) is int and 0 <= value <= _MAX_COUNT else None


def _refusal(details: Any) -> str:
    """What to say about a decline: the API's explanation, else its category."""
    if isinstance(details, dict):
        explanation, category = details.get("explanation"), details.get("category")
        if isinstance(explanation, str) and explanation.strip():
            return explanation
        if isinstance(category, str) and category:
            return f"declined ({category})"
    return "declined"


def _index(event: dict[str, Any]) -> int:
    index = event.get("index")
    if type(index) is not int or index < 0:
        raise _malformed(f"{event.get('type')} has no valid index")
    return index


def _piece(delta: dict[str, Any], key: str) -> str:
    value = delta.get(key)
    if not isinstance(value, str):
        raise _malformed(f"{delta.get('type')} has no {key} text")
    return value


def _text(value: Any) -> str:
    return value if isinstance(value, str) else ""


def _malformed(what: str) -> ProviderError:
    return ProviderError(f"the Anthropic API sent a reply meshloop cannot read: {what}")


# ---- the retry table ----------------------------------------------------------------


def _by_status(status: int) -> tuple[bool, bool]:
    """(retryable, lost) for an HTTP status, by the shared table (ADR 0007 A)."""
    if status in (408, 409, 429, 503, 529):
        return True, False  # refused before any work was done
    if status in (501, 505) or status < 500:
        return False, False  # the same request fails the same way
    return True, True  # 500, 502, 504, 520-524: the server may have done the work


def _by_cause(cause: BaseException | None) -> tuple[bool, bool]:
    """(retryable, lost) for a request that got no HTTP reply, by its httpx2 error."""
    import httpx2

    if isinstance(
        cause, (httpx2.ConnectError, httpx2.ConnectTimeout, httpx2.PoolTimeout, httpx2.ProxyError)
    ):
        return True, False  # never sent
    if isinstance(cause, (httpx2.UnsupportedProtocol, httpx2.LocalProtocolError)):
        return False, False  # cannot be sent as it is
    if isinstance(cause, (httpx2.DecodingError, httpx2.TooManyRedirects)):
        return False, True  # the server answered, with nothing usable
    if isinstance(cause, httpx2.RequestError):
        return True, True  # a read or write timeout, a dropped connection: sent
    return False, False  # not the network's failure, such as a body that cannot be read


def _retry_after(headers: httpx2.Headers) -> float | None:
    """Seconds the server asked to wait: ``retry-after-ms``, else ``retry-after`` (seconds
    or an HTTP date)."""
    with contextlib.suppress(TypeError, ValueError):
        seconds = float(headers.get("retry-after-ms", "")) / 1000
        if math.isfinite(seconds) and seconds >= 0:
            return seconds
    value = (headers.get("retry-after") or "").strip()
    if not value:
        return None
    with contextlib.suppress(ValueError):
        seconds = float(value)
        return seconds if math.isfinite(seconds) and seconds >= 0 else None
    try:
        when = parsedate_to_datetime(value)
    except (TypeError, ValueError):
        return None
    if when.tzinfo is None:
        when = when.replace(tzinfo=UTC)
    return max(0.0, (when - datetime.now(UTC)).total_seconds())


# ---- settings -----------------------------------------------------------------------


def _sdk() -> None:
    """Import the SDK, or say how to install it."""
    try:
        import anthropic  # noqa: F401
    except ImportError as exc:
        problem = str(exc)
    else:
        return
    raise ConfigError(f"AnthropicProvider needs the anthropic package ({problem}): {_INSTALL}")


def _has_credentials(client: AsyncAnthropic) -> bool:
    """Whether ``client`` found something to sign its requests with."""
    if client.api_key or client.auth_token or client.credentials is not None:
        return True
    names = {name.lower() for name, value in client.default_headers.items() if value}
    return "authorization" in names or "x-api-key" in names


def _client_secrets(client: Any) -> list[str]:
    """Every credential the client sends: its key, its token, and the values of headers
    whose names say they hold one (with and without their ``Bearer`` scheme)."""
    found = [getattr(client, "api_key", None), getattr(client, "auth_token", None)]
    try:
        headers = dict(client.default_headers)
    except Exception:  # a cloud platform's client may build its headers differently
        headers = {}
    for name, value in headers.items():
        if isinstance(value, str) and _SECRET_HEADER.search(name):
            found += [value, value.partition(" ")[2]]
    return [value for value in found if isinstance(value, str) and value.strip()]


def _sent_credentials(exc: BaseException) -> list[str]:
    """The credentials in the headers of the request that failed (with and without their
    scheme, such as ``Bearer``). A sign-in token from ``ant auth login`` or a
    ``credentials=`` provider is fetched for each request, so it is in no setting: the
    request is the only place that holds it."""
    try:
        # An SDK error keeps its request; an httpx2 error raises if it never got one.
        pairs = list(cast(Any, exc).request.headers.multi_items())
    except Exception:
        return []
    found: list[str] = []
    for name, value in pairs:
        if isinstance(name, str) and isinstance(value, str) and _SECRET_HEADER.search(name):
            found += [value, value.partition(" ")[2]]
    return [value for value in found if value.strip()]


def _url_secrets(url: str) -> list[str]:
    """The credentials a URL holds: its password, its user name when there is no password
    (a token sent as the user name), and each query value that may be one (see
    ``_SECRET_QUERY``), as written and decoded. A server may echo the address it was sent
    to, or what it read from it, so they are redacted from messages, not only masked where
    the address is shown. A query value is read decoded in two ways: percent escapes alone,
    or as a form, where a ``+`` is also a space (how most servers read a query). A form
    under ``_MIN_SECRET`` characters, spaces aside, is left out, as a value written that
    short is: ``%41%42%43`` is ``ABC`` decoded, no key, and redacting that would blank out
    every word that holds it."""
    try:
        parts = urllib.parse.urlsplit(url)
    except ValueError:
        return []
    userinfo = parts.netloc.rpartition("@")[0]
    user, has_password, password = userinfo.partition(":")
    found = [userinfo, password] if has_password else [userinfo, user]
    secrets = [form for part in found if part for form in (part, urllib.parse.unquote(part))]
    for item in parts.query.split("&"):
        name, _, value = item.partition("=")
        if len(value) >= _MIN_SECRET and (_SECRET_QUERY.search(name) or len(value) >= 20):
            forms = (value, urllib.parse.unquote(value), urllib.parse.unquote_plus(value))
            secrets += [form for form in forms if len(form.strip()) >= _MIN_SECRET]
    return secrets


def _shown_url(url: str) -> str:
    """``url`` as it may be shown: a user name, a password or a query value can hold a
    credential, so each becomes ``***`` (the names in the query stay)."""
    try:
        parts = urllib.parse.urlsplit(url)
    except ValueError:
        return "***"
    netloc = parts.netloc
    if "@" in netloc:
        netloc = "***@" + netloc.rpartition("@")[2]
    query = "&".join(
        f"{item.partition('=')[0]}=***" if "=" in item else "***"
        for item in parts.query.split("&")
        if item
    )
    fragment = "***" if parts.fragment else ""
    return urllib.parse.urlunsplit((parts.scheme, netloc, parts.path, query, fragment))


def _secret_forms(secrets: Iterable[str | None]) -> tuple[str, ...]:
    """Every way a credential can appear in a message: as is, JSON-escaped and
    percent-encoded. Longest first, so a shorter one never splits a longer one."""
    forms: set[str] = set()
    for secret in secrets:
        if secret and secret.strip():
            forms |= {
                secret,
                json.dumps(secret)[1:-1],
                secret.replace("/", "\\/"),
                urllib.parse.quote(secret, safe=""),
                urllib.parse.quote_plus(secret),
            }
    return tuple(sorted(forms, key=len, reverse=True))


def _checked_key(api_key: str | None) -> str | None:
    """The key without surrounding whitespace, or None. A key with a space or a control
    character inside can never be sent in a header, and an HTTP library would quote the
    whole header in its error, so it is refused here by a message that does not show it."""
    if api_key is None:
        return None
    if not isinstance(api_key, str):  # its value is not shown: it may still be a key
        raise ConfigError(f"api_key must be a string, got a {type(api_key).__name__}")
    key = api_key.strip()
    if not key or not all("!" <= char <= "~" for char in key):
        raise ConfigError(
            "the API key is empty or has a space, a line break, a control character or a "
            "non-ASCII character inside it, so it cannot be sent. Copy the key again, or "
            "check the variable or file it was read from."
        )
    return key


def _checked_base_url(base_url: str | None) -> str | None:
    """The address to send to, or None. A message about it shows it without a user name,
    a password or query values, since any of them can be a credential."""
    if base_url is None:
        return None
    url = str(base_url).strip().rstrip("/")  # an httpx2.URL is fine too
    try:
        parts = urllib.parse.urlsplit(url)
        host = parts.hostname
    except ValueError:  # such as a broken IPv6 address; its text may quote the URL
        raise ConfigError(
            "base_url is not an http:// or https:// address, such as 'https://api.anthropic.com'"
        ) from None
    shown = _shown_url(url)
    if parts.scheme not in ("http", "https") or not host:
        raise ConfigError(
            f"base_url {shown!r} is not an http:// or https:// address, such as "
            "'https://api.anthropic.com'"
        )
    if "@" in parts.netloc:
        # The HTTP library would send them as Basic credentials in place of the key.
        raise ConfigError(
            f"base_url {shown!r} holds a user name or password: the Anthropic API takes its "
            "credential in a header, so pass api_key= (or sign in with `ant auth login`); "
            "for a proxy that needs its own credential, pass client= set up for it"
        )
    if parts.query or parts.fragment:
        raise ConfigError(
            f"base_url {shown!r} has a query or a fragment: the SDK adds the request's path "
            "after it, so every request would go to the wrong address"
        )
    return url


def _checked_fallbacks(
    fallbacks: Sequence[str] | Literal["default"] | None,
) -> tuple[str, ...] | Literal["default"] | None:
    if fallbacks is None:
        return None
    if fallbacks == "default":
        return "default"
    if not isinstance(fallbacks, list | tuple):  # a dict would quietly give its keys
        hint = f"; for one model write [{fallbacks!r}]" if isinstance(fallbacks, str) else ""
        raise ConfigError(
            f"fallbacks must be 'default' or a list of model names, got {fallbacks!r}{hint}"
        )
    models = tuple(fallbacks)
    if (
        not models
        or not all(isinstance(m, str) and m.strip() for m in models)
        or len(set(models)) != len(models)
    ):
        raise ConfigError(f"fallbacks must name one model or more, each once, got {list(models)!r}")
    return models


def _one_of(name: str, value: Any, allowed: tuple[Any, ...]) -> Any:
    if value not in allowed:
        options = ", ".join(repr(option) for option in allowed)
        raise ConfigError(f"{name} must be one of {options}, got {value!r}")
    return value


def _whole(name: str, value: int, *, minimum: int) -> int:
    if type(value) is not int or value < minimum:
        raise ConfigError(f"{name} must be a whole number, {minimum} or more, got {value!r}")
    return value


def _seconds_setting(name: str, seconds: float, *, positive: bool = False) -> float:
    if (
        isinstance(seconds, bool)
        or not isinstance(seconds, int | float)
        or not math.isfinite(seconds)
        or seconds < 0
        or (positive and seconds == 0)
    ):
        bound = "more than 0" if positive else "0 or more"
        raise ConfigError(f"{name} must be a number of seconds, {bound}, got {seconds!r}")
    return float(seconds)
