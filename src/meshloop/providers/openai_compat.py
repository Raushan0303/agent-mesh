"""A provider for any server that speaks the OpenAI Chat Completions API.

One HTTP shape covers OpenAI, Groq, OpenRouter, vLLM, Ollama and InferRoute, so the SDK
needs no vendor library, only ``httpx``. ``complete`` sends one request and reads the whole
reply; ``stream`` (``StreamingProvider``) shows the reply while it is written.

Networking choices, and why:

* One ``httpx.AsyncClient`` per event loop, reused across calls, so TCP and TLS connections
  are kept alive and pooled instead of being set up again for every turn. A client works
  only on the loop it was made on, and two threads can each run a loop at the same time,
  so every loop keeps its own client. An idle connection is kept for 30 s, longer than the
  tools of a turn usually run (httpx keeps one for 5 s).
* Separate connect and read timeouts, and a deadline per attempt. A dead host fails in
  seconds; a slow model that is still generating gets the full read timeout (600 s, as the
  official SDKs give reasoning models); a server that trickles bytes cannot hold an attempt
  past ``request_timeout_s``, nor hold a stream that has started open with keep-alive
  comments past ``read_timeout_s`` (or past ``stream_timeout_s``, when one is set).
* Retries only for failures where trying again can help, by the table in ADR 0007:
  timeouts, dropped connections, HTTP 408, 409, 429 and the 5xx a retry can fix, and a 200
  whose error object names one of those. A 400 or 401 will not get better, so it fails at
  once. A server's ``x-should-retry: true|false`` header overrides the table. An error reply
  that InferRoute marks ``X-InferRoute-Billed: maybe`` or ``yes`` is never retried here: a
  provider may already have charged for it. The error is still marked retryable, so the run
  stays open and its caller decides whether to pay for another try.
* Exponential backoff with full jitter (a random wait between 0 and the cap), so many
  clients that failed together do not retry together. A ``Retry-After`` header from the
  server overrides the computed wait.
* A retry changes nothing outside, but it can cost money: an attempt that reached the
  server and got no usable reply may have been billed. Such attempts are counted in
  ``lost_attempts``, and the agent charges each one against the budget.
* The environment's TLS settings (``SSL_CERT_FILE``, ``SSL_CERT_DIR``) and proxies are read
  once, when the provider is made, so one that cannot work is a ``ConfigError`` then.
* A reply is read in pieces, up to a cap: the first 64 KiB of an error page say what went
  wrong, and a 200 larger than ``max_response_bytes`` is refused. The provider asks only
  for gzip or deflate and unpacks the reply itself, a piece at a time and never past the
  cap, so a zip bomb takes about twice the cap at most (zlib's buffer as it grows), never
  what it would unpack to (httpx unpacks a whole network chunk at once, with no limit). A
  reply under the cap takes a few times its size while it is joined and parsed.

Failures, and why:

* A setting that can never work is a ``ConfigError`` when the provider is made, not a
  failed call later.
* Every failed call is a ``ProviderError`` (the contract in ``base.py``), including a reply
  that cannot be read and a request that cannot be encoded, so the run ends with a stop
  reason instead of a crash.
* No error message contains a secret: the API key, a key sent in ``headers=``, or the
  credentials in ``base_url``. Messages quote server replies and httpx errors, and either
  can echo a secret, also JSON-escaped or percent-encoded. So each message is redacted
  where the failure is made, and no frame of a traceback ever holds the raw text.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import inspect
import json
import math
import os
import random
import re
import ssl
import threading
import time
import urllib.request
import weakref
import zlib
from collections import deque
from collections.abc import AsyncIterator, Awaitable, Callable, Iterable, Mapping
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from typing import Any, Literal

import httpx

from ..errors import ConfigError, ProviderError
from ..types import (
    AssistantMessage,
    Message,
    ModelRequest,
    ModelResponse,
    NamedToolChoice,
    ProviderState,
    ReasoningDelta,
    StreamDelta,
    SystemMessage,
    TextDelta,
    ToolCall,
    ToolCallDelta,
    ToolChoice,
    ToolMessage,
    Usage,
    UserMessage,
    clean_text,
)
from ._too_long import says_too_long

DIALECT = "openai-chat"  # ProviderState.dialect of the state this provider writes and reads

# The shared retry table (ADR 0007 A), for an HTTP status.
_RETRY_NOT_LOST = frozenset({408, 409, 429, 503, 529})  # refused before any work was done
_NEVER_RETRY = frozenset({501, 505})  # the server cannot serve this request at all
# Failures of the request itself: an illegal header, a URL httpx cannot send to. httpx
# counts them as transport errors, but the same request fails the same way every time.
_UNSENDABLE = (httpx.LocalProtocolError, httpx.UnsupportedProtocol)
# The request never left: no connection, no free slot in the pool, a proxy that said no.
_NOT_SENT = (httpx.ConnectError, httpx.ConnectTimeout, httpx.PoolTimeout, httpx.ProxyError)
_MAX_MESSAGE = 600  # characters; the start of a server's reply says what went wrong
_MAX_QUOTE = 64 * 1024  # characters of a reply that are redacted, then cut to _MAX_MESSAGE
_ERROR_BODY_BYTES = 64 * 1024  # bytes of a reply that is not a 200 that are read at all
_MAX_COUNT = 10**18 - 1  # the largest token count read: 18 digits, as in the string rule
_MIN_SECRET = 8  # a header or query value shorter than this is never redacted
_LIMITS = httpx.Limits(max_connections=100, max_keepalive_connections=20, keepalive_expiry=30.0)
# Sent with every request, over anything in headers=: the body is JSON, and the reply may
# come only in a coding the provider unpacks itself, with a bound (_Unpacker).
_SENT_HEADERS = {"Content-Type": "application/json", "Accept-Encoding": "gzip, deflate"}
_PROVIDERS_HEADERS = frozenset({"content-type", "content-length", "accept-encoding"})
_URL_HELP = "Pass the server's address, for example base_url='http://localhost:8000/v1'."
_HEADER_NAME = re.compile(r"[!#$%&'*+\-.^_`|~0-9A-Za-z]+")  # an RFC 9110 token
_CREDENTIAL = re.compile(r"auth|key|token|secret|pass|pwd|cookie|session|sig|credential", re.I)
# A URL quoted in a text, up to the last "@" before a space or a quote: a password may hold
# an "@" of its own (httpx reads the last one as the end of the credentials).
_USERINFO = re.compile(r"(//)[^\s'\"]*@")
_QUERY_VALUE = re.compile(r"([?&][^=&#\s]*=)[^&#\s]*")
_ENCODE_CREDENTIALS = (
    "a user name or password in it may hold '@', '/', '?', '#' or a space, which must be "
    "percent-encoded there, such as %40 for '@'"
)
_EOL = re.compile(rb"\r\n|\r|\n")  # where a line of an event stream ends
# The fields of a reply sent back with it on every later turn (ADR 0007 E): DeepSeek's
# reasoning_content, OpenRouter's reasoning and reasoning_details, and on each tool call
# Gemini's extra_content (its thought signature).
_STATE_KEYS = ("reasoning_content", "reasoning", "reasoning_details")
_CALL_STATE_KEYS = ("extra_content",)
_TEXT_PARTS = frozenset({"text", "output_text"})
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
    """One attempt that failed. ``message`` is already safe to show: redacted, encodable and
    cut. ``lost``: the attempt reached the server and may have been billed (ADR 0007).
    ``retry_after``: how long the server asked to wait. ``retryable``: trying again could
    help. ``resend``: this call may do that itself; False leaves the choice to the caller,
    who alone can decide to pay for the same call twice."""

    message: str
    status: int | None = None
    retryable: bool = False
    lost: bool = False
    retry_after: float | None = None
    resend: bool = True
    too_long: bool = False  # the server says that the request does not fit the model

    def error(self, lost_attempts: int) -> ProviderError:
        return ProviderError(
            self.message,
            status=self.status,
            retryable=self.retryable,
            lost_attempts=lost_attempts,
            too_long=self.too_long,
        )


class OpenAICompatible:
    """A model behind an OpenAI-compatible ``/chat/completions`` endpoint.

    ``reports_cost`` says whether the server reports a cost with each reply: True for
    OpenRouter (``usage.cost``) and InferRoute (``cost_usd``), False for a server known not
    to, None when it is not known. The agent reads it to refuse, up front, a budget it could
    never measure.
    """

    def __init__(
        self,
        *,
        base_url: str,
        api_key: str | None = None,
        headers: Mapping[str, str] | None = None,
        connect_timeout_s: float = 10.0,
        read_timeout_s: float = 600.0,
        request_timeout_s: float = 600.0,
        stream_timeout_s: float | None = None,
        max_retries: int = 2,
        max_retry_time_s: float | None = None,
        backoff_base_s: float = 0.5,
        backoff_cap_s: float = 8.0,
        max_retry_after_s: float = 60.0,
        max_tokens_param: str = "max_tokens",
        max_response_bytes: int = 32 * 1024 * 1024,
        extra_body: Mapping[str, Any] | None = None,
        reports_cost: bool | None = None,
        token_counter: Callable[[ModelRequest], int | Awaitable[int]] | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
        clock: Callable[[], float] = time.monotonic,
        rng: random.Random | None = None,
    ) -> None:
        """Every setting is checked here, so a mistake is a ``ConfigError`` now rather than
        a failed call later.

        Args:
            base_url: the server's address, up to the path before ``/chat/completions``. A
                query (Azure's ``?api-version=...``) is kept on every request. A user name
                and password in it (``http://user:pw@host/v1``) are sent as HTTP Basic
                auth, and never shown. A fragment (``#...``) is refused: it is never sent.
            api_key: sent as ``Authorization: Bearer <key>``. Whitespace around it is
                dropped, because a key read from a file often ends in a line break.
            headers: sent with every request, such as OpenRouter's ``X-Title`` or Azure's
                ``api-key``. ``Content-Type``, ``Content-Length`` and ``Accept-Encoding``
                are the provider's own, and a value given here for one is dropped: the body
                is JSON, and the reply may come only as gzip or deflate, which the provider
                unpacks with a bound.
            read_timeout_s: the longest wait for the next byte of a reply. Once a stream
                has shown its first piece, also the longest wait for its next event:
                keep-alive comments are bytes but not progress, so a server that shows a
                piece and then sends only comments is cut off here (HN10). Only the time
                spent waiting on the server counts: the caller's own time with a piece
                does not.
            request_timeout_s: the longest one attempt may take, however its bytes trickle
                in. A stream is bound by it until its first piece arrives.
            stream_timeout_s: the longest one attempt of ``stream`` may take, from the
                request to the reply's last byte, however its pieces trickle in. None (the
                default): no limit, as in the official SDKs, so a long healthy reply is
                never cut; ``read_timeout_s`` still cuts one that stalls.
            max_retries: retries after the first attempt, for failures a retry can fix.
            max_retry_time_s: no retry whose wait would end more than this many seconds
                after the call started. None: only ``max_retries`` limits retries.
            max_tokens_param: the request field that carries ``max_output_tokens``.
                OpenAI's reasoning models refuse ``max_tokens`` and read
                ``max_completion_tokens``; other servers read ``max_tokens``.
            max_response_bytes: a 200 larger than this, once unpacked, is refused
                (``ProviderError``); a compressed one is never unpacked past it.
            extra_body: fields added to every request body, such as OpenRouter's
                ``provider`` routing. They must be plain JSON.
            token_counter: how many tokens the model makes of a request, for
                ``Agent(max_context_tokens=...)``: a function over the model's own tokenizer
                (its chat template included), or one that asks the server (vLLM has
                ``/tokenize``). These servers have no common way to count, so without it the
                agent goes by its careful estimate.
            transport, sleep, clock, rng: for tests. ``rng=None`` draws the backoff jitter
                from the ``random`` module, which is reseeded in a forked child, so
                workers forked from one process never wait in step.
        """
        url = _checked_base_url(base_url)
        username, password = url.username, url.password
        path, _, query = url.raw_path.partition(b"?")
        path = path.rstrip(b"/")
        after_path = b"?" + query if query else b""
        clean = url.copy_with(userinfo=b"", fragment=None, raw_path=path + after_path)
        self.base_url = str(clean)  # without credentials; the query stays
        self._endpoint = clean.copy_with(raw_path=path + b"/chat/completions" + after_path)
        self._shown = _shown_url(clean)
        self._api_key = _checked_key(api_key)
        self._auth = httpx.BasicAuth(username, password) if username or password else None
        if self._auth is not None and self._api_key is not None:
            raise ConfigError(
                "base_url has a user name or password in it and api_key= is set too: both "
                "go in the Authorization header, and only one can be sent. Pass the "
                "credentials one way."
            )
        user_headers = _checked_headers(headers or {})
        if any(name.lower() == "authorization" for name in user_headers) and (
            self._api_key is not None or self._auth is not None
        ):
            raise ConfigError(
                "headers= has an Authorization header, and api_key= (or a user name in "
                "base_url) sets one too: only one can be sent. Pass the key one way."
            )
        self._headers = httpx.Headers(user_headers)
        if self._api_key is not None:
            self._headers["Authorization"] = f"Bearer {self._api_key}"
        self._redact = _Redactor(
            _secrets(self._api_key, username, password, user_headers, clean.params.multi_items())
        )
        self._read_timeout_s = _positive("read_timeout_s", read_timeout_s)
        self._timeout = httpx.Timeout(
            self._read_timeout_s, connect=_positive("connect_timeout_s", connect_timeout_s)
        )
        self.request_timeout_s = _positive("request_timeout_s", request_timeout_s)
        self.stream_timeout_s = (
            None if stream_timeout_s is None else _positive("stream_timeout_s", stream_timeout_s)
        )
        if isinstance(max_retries, bool) or not isinstance(max_retries, int) or max_retries < 0:
            raise ConfigError(
                "max_retries must be a whole number, 0 or more (0 means a single attempt), "
                f"got {max_retries!r}"
            )
        self.max_retries = max_retries
        self.max_retry_time_s = (
            None
            if max_retry_time_s is None
            else _non_negative("max_retry_time_s", max_retry_time_s)
        )
        self.backoff_base_s = _non_negative("backoff_base_s", backoff_base_s)
        self.backoff_cap_s = _non_negative("backoff_cap_s", backoff_cap_s)
        self.max_retry_after_s = _non_negative("max_retry_after_s", max_retry_after_s)
        self.max_tokens_param = max_tokens_param
        if (
            isinstance(max_response_bytes, bool)
            or not isinstance(max_response_bytes, int)
            or max_response_bytes < 1
        ):
            raise ConfigError(
                f"max_response_bytes must be a whole number of bytes, 1 or more, "
                f"got {max_response_bytes!r}"
            )
        self.max_response_bytes = max_response_bytes
        self._extra_body = _checked_extra_body(extra_body)
        if reports_cost is not None and not isinstance(reports_cost, bool):
            raise ConfigError(f"reports_cost must be True, False or None, got {reports_cost!r}")
        self.reports_cost = reports_cost
        if token_counter is not None and not callable(token_counter):
            raise ConfigError(f"token_counter must be a function or None, got {token_counter!r}")
        self._token_counter = token_counter
        self._client_options: dict[str, Any] = {
            "timeout": self._timeout,
            "headers": self._headers,
            "transport": transport,
            "limits": _LIMITS,
        }
        if self._auth is not None:
            self._client_options["auth"] = self._auth
        if transport is None:  # httpx then builds its own transport, from these settings
            verify = _ssl_context()
            _check_proxies(verify)
            self._client_options["verify"] = verify
        self._sleep = sleep
        self._clock = clock
        self._uniform = random.uniform if rng is None else rng.uniform
        self._clients: weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, httpx.AsyncClient]
        self._clients = weakref.WeakKeyDictionary()
        self._clients_lock = threading.Lock()  # loops in different threads share _clients

    def __repr__(self) -> str:  # never shows a key, a password or a query value
        return f"OpenAICompatible(base_url={self._shown!r})"

    async def complete(self, request: ModelRequest) -> ModelResponse:
        body = self._encode(request, stream=False)
        if isinstance(body, _Failure):
            raise body.error(0)
        tries = _Tries(self)
        while True:
            outcome = await self._attempt(body)
            if isinstance(outcome, ModelResponse):
                return tries.answered(outcome)
            wait = tries.failed(outcome)
            if wait is None:
                # A new error, raised outside any except block, from a message that was
                # redacted where the failure was made: no frame or chained exception of
                # its traceback holds a secret.
                raise outcome.error(tries.lost)
            await self._sleep(wait)

    async def count_tokens(self, request: ModelRequest) -> int | None:
        """What ``token_counter`` says (``CountingProvider``); None without one."""
        if self._token_counter is None:
            return None
        count = self._token_counter(request)
        return await count if inspect.isawaitable(count) else count

    async def stream(self, request: ModelRequest) -> AsyncIterator[StreamDelta | ModelResponse]:
        """``complete``, shown while it is written (``StreamingProvider``).

        Yields ``TextDelta``, ``ReasoningDelta`` and ``ToolCallDelta`` pieces as they arrive,
        then the ``ModelResponse`` that ``complete`` would return for the same reply (usage
        None when the server sent no usage chunk). A reply that holds no event and is not
        labelled ``text/event-stream`` (a server that ignored ``"stream": true``, a proxy's
        page) is read whole, as ``complete`` reads it, and shown as its pieces; one labelled
        ``text/event-stream`` that holds no event is a stream cut off: retried, and each
        attempt charged. A stream with no choice in it fails as ``complete`` fails a reply
        without one. A failure before the first piece is retried like ``complete``'s; after
        it, the failure is raised. The connection is released before the response is
        yielded, and closing the iterator (``aclose``) closes it early.
        """
        body = self._encode(request, stream=True)
        if isinstance(body, _Failure):
            raise body.error(0)
        tries = _Tries(self)
        while True:
            attempt = _Streamed(self, body)
            try:
                failure = await attempt.open()
                while failure is None:
                    item = await attempt.next()
                    if isinstance(item, _Failure):
                        failure = item
                    elif isinstance(item, ModelResponse):
                        await attempt.aclose()
                        yield tries.answered(item)
                        return
                    else:
                        attempt.shown = True
                        yield item
            finally:
                await attempt.aclose()
            if attempt.headers is not None:
                failure = _unless_billed(failure, attempt.headers)
            # Once a piece was shown, a retry would show the start of the reply twice.
            wait = tries.failed(failure, retry=not attempt.shown)
            if wait is None:
                raise failure.error(tries.lost)
            await self._sleep(wait)

    def _encode(self, request: ModelRequest, *, stream: bool) -> bytes | _Failure:
        """The request body, encoded once: these exact bytes are sent on every attempt."""
        payload = to_payload(request, max_tokens_param=self.max_tokens_param) | self._extra_body
        if stream:
            payload |= {"stream": True, "stream_options": {"include_usage": True}}
        try:
            text = json.dumps(payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
            return text.encode("utf-8")
        except (TypeError, ValueError, RecursionError) as exc:  # NaN, a lone surrogate
            return self._fail(
                f"the request cannot be sent as JSON ({type(exc).__name__}: {exc}). A tool "
                "schema with NaN or infinity in it, or with text that is not valid Unicode, "
                "cannot be sent; nothing was sent."
            )

    async def _attempt(self, body: bytes) -> ModelResponse | _Failure:
        """Send the request once and read the reply. A failure is returned, already
        redacted, for the caller to judge."""
        deadline = self._clock() + self.request_timeout_s
        sent = await self._send(body, deadline)
        if isinstance(sent, _Failure):
            return sent
        try:
            if sent.status_code != 200:
                return _unless_billed(await self._http_error(sent, deadline), sent.headers)
            raw, failure = await self._read(sent, self.max_response_bytes, deadline)
            outcome = failure if failure is not None else self._reply(raw, sent)
            if isinstance(outcome, _Failure):
                return _unless_billed(outcome, sent.headers)
            return outcome
        finally:
            await _close(sent)

    async def _send(self, body: bytes, deadline: float) -> httpx.Response | _Failure:
        """Send the request and wait for the status line and headers, not the body."""
        try:
            client = self._get_client()  # per attempt: a retry after aclose() gets a new one
        except (ImportError, ValueError, OSError, httpx.InvalidURL) as exc:
            return self._fail(f"could not set up the HTTP client ({type(exc).__name__}: {exc})")
        try:
            request = client.build_request(
                "POST", self._endpoint, content=body, headers=_SENT_HEADERS
            )
            async with _timeout(deadline - self._clock()):
                return await client.send(request, stream=True)
        except TimeoutError:  # the deadline, from asyncio.timeout (httpx raises its own kinds)
            return self._timed_out()
        except httpx.RequestError as exc:
            return self._request_failed(exc)
        except RuntimeError:
            if not client.is_closed:
                raise
            return self._fail(  # aclose() ran in another task while this call started
                "the HTTP client was closed while the call was starting", retryable=True
            )

    async def _http_error(self, response: httpx.Response, deadline: float) -> _Failure:
        """A reply that is not a 200: its status decides, and its start says why. A gateway
        that says nobody was charged (``X-InferRoute-Billed: no``) is believed; what the
        other answers mean is the same for every reply, see ``_unless_billed``."""
        raw, _ = await self._read(response, _ERROR_BODY_BYTES, deadline)
        status = response.status_code
        text = f"HTTP {status} from {self._shown}: {_decoded(raw, response.charset_encoding)}"
        retryable, lost = retry_rule(status)
        free = _billed(response.headers) == "no"  # no provider was charged for this attempt
        return self._fail(
            text,
            status=status,
            retryable=retryable,
            lost=lost and not free,
            headers=response.headers,
        )

    async def _read(
        self, response: httpx.Response, limit: int, deadline: float
    ) -> tuple[bytes, _Failure | None]:
        """Up to ``limit`` bytes of the body, unpacked, and a failure when reading stopped
        before the end: the body was longer, the deadline passed, the connection broke, or
        the body does not unpack. The bytes read so far come back either way. A compressed
        body is unpacked a piece at a time, never past ``limit`` (``_Unpacker``), so a zip
        bomb is cut at ``limit`` like any other long body."""
        chunks: list[bytes] = []
        size = 0
        pieces: AsyncIterator[bytes] | None = None
        try:
            pieces, unpacker = _body(response)
            while True:
                if deadline - self._clock() <= 0:
                    return b"".join(chunks), self._timed_out()
                async with _timeout(deadline - self._clock()):
                    raw = await anext(pieces, None)
                room = limit - size
                chunk = unpacker.finish(room) if raw is None else unpacker.unpack(raw, room)
                if len(chunk) > room:
                    chunks.append(chunk[:room])
                    return b"".join(chunks), self._too_big()
                chunks.append(chunk)
                size += len(chunk)
                if raw is None:
                    return b"".join(chunks), None
        except TimeoutError:
            return b"".join(chunks), self._timed_out()
        except httpx.RequestError as exc:  # a dropped connection, a body that does not unpack
            return b"".join(chunks), self._request_failed(exc)
        finally:
            if pieces is not None:
                await _close_pieces(pieces)

    def _reply(self, raw: bytes, response: httpx.Response) -> ModelResponse | _Failure:
        """The reply in a whole 200 body, or why it cannot be used."""
        try:
            return _parse(raw, response.charset_encoding)
        except ProviderError as exc:
            return self._fail(
                str(exc),
                status=exc.status,
                retryable=exc.retryable,
                lost=exc.lost_attempts > 0,
                headers=response.headers,
            )

    def _request_failed(self, exc: httpx.RequestError) -> _Failure:
        """What a request that got no usable reply means, by the retry table."""
        name = type(exc).__name__
        if isinstance(exc, httpx.ConnectTimeout | httpx.PoolTimeout):
            return self._fail(f"model call timed out ({name}) before it was sent", retryable=True)
        if isinstance(exc, httpx.TimeoutException):  # sent: the server may be working on it
            return self._fail(f"model call timed out ({name})", retryable=True, lost=True)
        if isinstance(exc, _UNSENDABLE):
            return self._fail(f"could not send the request to {self._shown}: {exc}")
        if isinstance(exc, _NOT_SENT):
            return self._fail(f"could not reach {self._shown}: {exc}", retryable=True)
        if isinstance(exc, httpx.TransportError):  # broke after sending: retry, and charge it
            return self._fail(
                f"the connection to {self._shown} broke ({name}): {exc}", retryable=True, lost=True
            )
        # DecodingError (a corrupt compressed body, or a coding the provider does not
        # unpack) or TooManyRedirects: the server did answer, and the same request would
        # get the same unusable answer.
        return self._fail(
            f"could not read the reply from {self._shown} ({name}): {exc}",
            lost=isinstance(exc, httpx.DecodingError),
        )

    def _timed_out(self) -> _Failure:
        return self._fail(
            f"model call timed out: no reply within request_timeout_s "
            f"({self.request_timeout_s:g} s)",
            retryable=True,
            lost=True,
        )

    def _stream_timed_out(self) -> _Failure:
        return self._fail(
            f"model call timed out: the reply stream did not end within stream_timeout_s "
            f"({self.stream_timeout_s:g} s)",
            retryable=True,
            lost=True,
        )

    def _stream_stalled(self) -> _Failure:
        return self._fail(
            f"model call timed out: the reply stream sent no event within read_timeout_s "
            f"({self._read_timeout_s:g} s)",
            retryable=True,
            lost=True,
        )

    def _too_big(self) -> _Failure:
        return self._fail(
            f"the reply is larger than max_response_bytes ({self.max_response_bytes} bytes)",
            lost=True,
        )

    def _fail(
        self,
        text: str,
        *,
        status: int | None = None,
        retryable: bool = False,
        lost: bool = False,
        headers: httpx.Headers | None = None,
    ) -> _Failure:
        """A failure whose message may leave the provider: every secret replaced by ``***``
        (before the cut, so a cut never leaves part of one), encodable, and short. A
        server's ``x-should-retry`` and ``Retry-After`` headers are read here."""
        retry_after = None
        if headers is not None:
            retryable = _should_retry(headers.get("x-should-retry"), retryable)
            retry_after = _retry_after(headers)
        too_long = says_too_long(status, text)
        message = self._redact(clean_text(text[:_MAX_QUOTE]))
        if len(message) > _MAX_MESSAGE:
            message = message[:_MAX_MESSAGE] + "..."
        # A request that does not fit never will, whatever the server says about trying again.
        retryable = retryable and not too_long
        return _Failure(message, status, retryable, lost, retry_after, too_long=too_long)

    def _delay(self, attempt: int, retry_after: float | None) -> float:
        if retry_after is not None:
            return retry_after
        return self._uniform(0, min(self.backoff_cap_s, self.backoff_base_s * 2**attempt))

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
                client = httpx.AsyncClient(**self._client_options)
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


class _Tries:
    """The attempts of one call so far: retries made, attempts lost, and when it started."""

    __slots__ = ("_provider", "_retries", "_started", "lost")

    def __init__(self, provider: OpenAICompatible) -> None:
        self._provider = provider
        self._retries = 0
        self._started = provider._clock()
        self.lost = 0

    def answered(self, response: ModelResponse) -> ModelResponse:
        if not self.lost:
            return response
        return response.model_copy(update={"lost_attempts": self.lost})

    def failed(self, failure: _Failure, *, retry: bool = True) -> float | None:
        """Count ``failure``, and return the wait before the next attempt, or None when
        there is none: the failure is final or not this call's to send again (``resend``),
        the retries are used up, the server asked for a longer wait than
        ``max_retry_after_s`` (a quota that resets in hours: trying sooner would only fail
        again), or the wait would end after ``max_retry_time_s``."""
        self.lost += failure.lost
        provider = self._provider
        if not (retry and failure.resend and failure.retryable):
            return None
        if self._retries >= provider.max_retries:
            return None
        if failure.retry_after is not None and failure.retry_after > provider.max_retry_after_s:
            return None
        wait = provider._delay(self._retries, failure.retry_after)
        budget = provider.max_retry_time_s
        if budget is not None and provider._clock() - self._started + wait > budget:
            return None
        self._retries += 1
        return wait


class _Streamed:
    """One attempt of ``stream``: the response, the event-stream parser and the reply so far.

    Its methods return failures (already redacted) instead of raising them, and the raw
    server text lives only in its attributes, so no frame of a traceback shows it.
    """

    def __init__(self, provider: OpenAICompatible, body: bytes) -> None:
        self._provider = provider
        self._body = body
        self._response: httpx.Response | None = None
        self._pieces: AsyncIterator[bytes] | None = None
        self._unpacker = _Unpacker("")
        self._lines = _Lines()
        self._data: list[bytes] = []
        self._event = b""
        self._reply = _Assembly()
        self._ready: deque[StreamDelta | ModelResponse] = deque()
        self._failure: _Failure | None = None
        # Until the first piece is shown: the earlier of request_timeout_s and
        # stream_timeout_s, and the failure that names the one that set it.
        self._deadline = 0.0
        self._late: Callable[[], _Failure] = provider._timed_out
        self._stream_deadline = math.inf  # for the whole stream; inf when there is no limit
        # Once a piece was shown: what is left of read_timeout_s for the next event. Only
        # the waits in _read use it up, so the time the caller spends with a piece (a slow
        # on_delta, a UI pushing back) never counts as the server stalling.
        self._idle_left = math.inf
        self._size = 0
        self._ended = False  # the body is read to its end
        self._done = False
        # The body so far, while it may yet turn out to be no event stream at all: a reply
        # sent with another content type is kept until its first event (see open()).
        self._kept: list[bytes] | None = None
        self.shown = False  # a piece went to the caller: no retry from here on
        self.headers: httpx.Headers | None = None  # the reply's, once there is one

    async def open(self) -> _Failure | None:
        provider = self._provider
        start = provider._clock()
        whole = math.inf if provider.stream_timeout_s is None else provider.stream_timeout_s
        self._stream_deadline = start + whole
        self._deadline = start + min(provider.request_timeout_s, whole)
        if whole < provider.request_timeout_s:
            self._late = provider._stream_timed_out
        sent = await provider._send(self._body, self._deadline)
        if isinstance(sent, _Failure):
            return sent
        self._response = sent
        self.headers = sent.headers
        if sent.status_code != 200:
            return await provider._http_error(sent, self._deadline)
        if _is_json(sent):  # the server ignored "stream": true and sent the whole reply
            raw, failure = await provider._read(sent, provider.max_response_bytes, self._deadline)
            return failure or self._whole(raw)
        try:
            self._pieces, self._unpacker = _body(sent)
        except httpx.DecodingError as exc:  # a coding the provider does not unpack
            return provider._request_failed(exc)
        if not _is_event_stream(sent):
            # Another content type, or none: read it as events, but if the body ends without
            # one (an HTML page from a proxy, JSON labelled text/plain), read it whole, as
            # complete() reads it, rather than as a stream that was cut off and is retried.
            self._kept = []
        return None

    def _whole(self, raw: bytes) -> _Failure | None:
        """A reply that came whole instead of as events: read as ``complete`` reads it, and
        shown as its pieces."""
        assert self._response is not None  # open() sets it before any body is read
        reply = self._provider._reply(raw, self._response)
        if isinstance(reply, _Failure):
            return reply
        self._ready.extend(_deltas(reply))
        self._ready.append(reply)
        self._done = True
        return None

    async def next(self) -> StreamDelta | ModelResponse | _Failure:
        """The next piece, the final response, or why the stream failed. The pieces that
        came before a failure come first, however the network cut the bytes into chunks."""
        while not self._ready:
            if self._failure is not None:
                return self._failure
            self._failure = await self._more()
        return self._ready.popleft()

    async def _more(self) -> _Failure | None:
        """Read the next chunk of the body, and parse the events it completes."""
        chunk = await self._read()
        if isinstance(chunk, _Failure):
            return chunk
        if self._kept is not None and chunk:
            self._kept.append(chunk)
        lines = self._lines.close() if chunk is None else self._lines.feed(chunk)
        for line in lines:
            failure = self._line(line)
            if failure is not None or self._done:
                return failure
        if chunk is not None:
            return None
        # The body ended. An event it did not close with a blank line still counts.
        failure = self._dispatch()
        if failure is not None or self._done:
            return failure
        if self._kept is not None:  # not one event in it: the reply came whole
            return self._whole(b"".join(self._kept))
        if self._reply.finish_reason is not None:  # a server that sends no [DONE]
            return self._finish()
        return self._provider._fail(
            "the reply stream ended before the reply was complete", retryable=True, lost=True
        )

    async def _read(self) -> bytes | _Failure | None:
        """The next chunk, unpacked, or None at the end of the body. ``request_timeout_s``
        counts only until the first piece is shown: after that, a long reply is still being
        written, so only a stall (no event for ``read_timeout_s`` of waiting on the server)
        or ``stream_timeout_s`` cuts it (HN10). The whole stream counts against
        ``max_response_bytes``, and a compressed one is never unpacked past it."""
        provider = self._provider
        if self._done or self._pieces is None:
            return provider._fail("the reply stream was read past its end")
        if self._ended:
            return None
        room = provider.max_response_bytes - self._size
        started = provider._clock()
        deadline, late = self._limit(started)
        try:
            if deadline - started <= 0:
                return late()
            async with _timeout(deadline - started):
                raw = await anext(self._pieces, None)
            self._idle_left -= provider._clock() - started
            if raw is None:
                self._ended = True
                chunk = self._unpacker.finish(room)
            else:
                chunk = self._unpacker.unpack(raw, room)
        except TimeoutError:
            return late()
        except httpx.RequestError as exc:  # a dropped connection, a body that does not unpack
            return provider._request_failed(exc)
        self._size += len(chunk)
        if self._size > provider.max_response_bytes:
            return provider._too_big()
        return None if raw is None and not chunk else chunk

    def _limit(self, now: float) -> tuple[float, Callable[[], _Failure]]:
        """The deadline for a read that starts at ``now``, and the failure that names the
        timeout that set it. Both come from one comparison, so the message can never name
        the wrong one. stream_timeout_s is a wall-clock limit and counts the caller's time
        too; the stall limit counts only the time spent waiting on the server."""
        if not self.shown:
            return self._deadline, self._late
        idle_deadline = now + self._idle_left
        if self._stream_deadline <= idle_deadline:
            return self._stream_deadline, self._provider._stream_timed_out
        return idle_deadline, self._provider._stream_stalled

    def _line(self, line: bytes) -> _Failure | None:
        if not line:  # a blank line ends an event
            return self._dispatch()
        if line.startswith(b":"):  # a comment, such as OpenRouter's ": OPENROUTER PROCESSING"
            return None
        name, colon, value = line.partition(b":")
        if colon and value.startswith(b" "):
            value = value[1:]
        if name == b"data":
            self._data.append(value)
        elif name == b"event":
            self._event = value
        return None

    def _dispatch(self) -> _Failure | None:
        data, event = b"\n".join(self._data), self._event
        self._data, self._event = [], b""
        if not data:
            return None
        self._kept = None  # an event: the reply is an event stream, whatever its label said
        # An event is progress; a keep-alive comment is not (see _line), so a server that
        # only sends comments runs out the stall limit however often it sends them.
        self._idle_left = self._provider._read_timeout_s
        if data.strip() == b"[DONE]":
            return self._finish()
        try:
            try:
                chunk = json.loads(data)
            except (ValueError, RecursionError):
                if event == b"error":  # an error event whose data is plain text
                    raise ProviderError(
                        f"the server sent an error: {_decoded(data, None)}"
                    ) from None
                raise ProviderError(
                    f"the reply stream sent an event that is not JSON: {_decoded(data, None)}",
                    lost_attempts=1,
                ) from None
            if event == b"error" and isinstance(chunk, dict) and "error" not in chunk:
                chunk = {"error": chunk}
            if not isinstance(chunk, dict):
                raise ProviderError(
                    f"the reply stream sent {_json_type(chunk)}, not a JSON object",
                    lost_attempts=1,
                )
            self._ready.extend(self._reply.add(chunk))
        except ProviderError as exc:
            return self._failed(exc)
        except Exception as exc:  # the final guard, as in parse_response
            return self._failed(
                ProviderError(f"could not read the reply stream ({type(exc).__name__}: {exc})")
            )
        return None

    def _finish(self) -> _Failure | None:
        """The stream is complete: read the assembled reply as ``complete`` reads a body."""
        self._done = True
        try:
            reply = _read_reply(self._reply.body())
        except ProviderError as exc:
            return self._failed(exc)
        except Exception as exc:  # the final guard, as in parse_response
            return self._failed(
                ProviderError(f"could not read the reply ({type(exc).__name__}: {exc})")
            )
        self._ready.append(reply)
        return None

    def _failed(self, exc: ProviderError) -> _Failure:
        # Lost once the server started on the reply, whatever the error's code says.
        return self._provider._fail(
            str(exc),
            status=exc.status,
            retryable=exc.retryable,
            lost=exc.lost_attempts > 0 or self._reply.received or self.shown,
            headers=self._response.headers if self._response is not None else None,
        )

    async def aclose(self) -> None:
        if self._pieces is not None:
            await _close_pieces(self._pieces)
            self._pieces = None
        if self._response is not None:
            await _close(self._response)
            self._response = None


class _Lines:
    """Splits a byte stream into lines at CR, LF or CRLF, the line ends of an event stream.

    httpx's ``aiter_lines`` also splits at U+2028 and the other Unicode line breaks, which
    can stand unescaped inside a JSON string, so it would cut an event in two.
    """

    __slots__ = ("_partial", "_skip_lf")

    def __init__(self) -> None:
        self._partial: list[bytes] = []  # the line that is not finished yet, in pieces
        self._skip_lf = False  # the last chunk ended with CR: an LF next completes a CRLF

    def feed(self, chunk: bytes) -> list[bytes]:
        if self._skip_lf and chunk:
            self._skip_lf = False
            if chunk.startswith(b"\n"):
                chunk = chunk[1:]
        lines = []
        start = 0
        for end in _EOL.finditer(chunk):
            self._partial.append(chunk[start : end.start()])
            lines.append(b"".join(self._partial))
            self._partial = []
            start = end.end()
        if start < len(chunk):
            self._partial.append(chunk[start:])
        elif chunk.endswith(b"\r"):
            self._skip_lf = True
        return lines

    def close(self) -> list[bytes]:
        """The last line, when the body did not end with a line break."""
        rest = b"".join(self._partial)
        self._partial = []
        return [rest] if rest else []


class _Assembly:
    """A streamed reply, put back together chunk by chunk into the body that a call without
    streaming gets, so the final response is read by the same code as ``complete``'s."""

    def __init__(self) -> None:
        self.top: dict[str, Any] = {}  # model, x_routing, usage, cost_usd: the latest wins
        self.text: list[str] = []
        self.refusal: list[str] = []
        self.refusal_parts: list[str] = []
        self.reasoning: dict[str, list[str]] = {}  # reasoning_content and reasoning
        self.details: list[Any] = []  # reasoning_details
        self.calls: list[dict[str, Any]] = []
        self.positions: dict[int, int] = {}  # the server's tool call index -> position
        self.finish_reason: Any = None
        self.received = False  # a choice came: the server started on the reply

    def add(self, chunk: dict[str, Any]) -> list[StreamDelta]:
        """Take in one chunk and return the pieces it adds. Raises ``ProviderError`` for an
        error in the stream or a chunk of the wrong shape."""
        for key in ("model", "x_routing", "usage", "cost_usd"):
            if chunk.get(key) is not None:
                self.top[key] = chunk[key]
        error = chunk.get("error")
        if error:
            status = _error_status(error)
            retryable, lost = retry_rule(status) if status is not None else (False, False)
            raise ProviderError(
                f"provider returned an error: {_error_text(error)}",
                status=status,
                retryable=retryable,
                lost_attempts=int(lost),
            )
        choices = chunk.get("choices")
        if not choices:  # the usage chunk, or a keep-alive
            return []
        if not isinstance(choices, list):
            raise _malformed("choices", choices, "an array")
        self.received = True
        choice = _object(choices[0], "choices[0]")
        delta = _object(choice.get("delta"), "choices[0].delta")
        finish_reason = choice.get("finish_reason")
        _raise_choice_error(choice, _text_or_none(finish_reason))
        if finish_reason is not None:
            self.finish_reason = finish_reason
        pieces: list[StreamDelta] = []
        for key in ("reasoning_content", "reasoning"):
            value = delta.get(key)
            if isinstance(value, str) and value:
                self.reasoning.setdefault(key, []).append(value)
        if isinstance(delta.get("reasoning_details"), list):
            self.details.extend(delta["reasoning_details"])
        shown = next(
            (
                delta[key]
                for key in ("reasoning_content", "reasoning")
                if isinstance(delta.get(key), str) and delta[key]
            ),
            "",
        )
        text, refusal, thinking = _content_pieces(delta.get("content"))
        shown += thinking
        if shown:  # reasoning_content wins: a server may send the same text under both names
            pieces.append(ReasoningDelta(text=clean_text(shown)))
        if text:
            self.text.append(text)
            pieces.append(TextDelta(text=clean_text(text)))
        if refusal:
            self.refusal_parts.append(refusal)
        if isinstance(delta.get("refusal"), str):
            self.refusal.append(delta["refusal"])
        raw_calls = delta.get("tool_calls")
        if raw_calls is not None:
            if not isinstance(raw_calls, list):
                raise _malformed("choices[0].delta.tool_calls", raw_calls, "an array")
            for raw in raw_calls:
                pieces.append(self._call_piece(_object(raw, "choices[0].delta.tool_calls[]")))
        return pieces

    def _call_piece(self, raw: dict[str, Any]) -> ToolCallDelta:
        where = "choices[0].delta.tool_calls[]"
        function = _object(raw.get("function"), f"{where}.function")
        call_id, name, arguments = raw.get("id"), function.get("name"), function.get("arguments")
        if name is not None and not isinstance(name, str):
            raise _malformed(f"{where}.function.name", name, "a string")
        call_id = call_id if isinstance(call_id, str) and call_id else None
        position = self._position(raw.get("index"), call_id)
        call = self.calls[position]
        if call_id and not call["id"]:
            call["id"] = call_id
        if name and not call["name"]:
            call["name"] = name
        piece = "" if arguments is None else arguments
        piece = piece if isinstance(piece, str) else json.dumps(piece, ensure_ascii=False)
        call["arguments"].append(piece)
        if _present(raw.get("extra_content")):
            call["extra_content"] = raw["extra_content"]
        return ToolCallDelta(
            index=position,
            id=clean_text(call_id) if call_id else None,
            name=clean_text(name) if name else None,
            arguments=clean_text(piece),
        )

    def _position(self, index: Any, call_id: str | None) -> int:
        """The call's position in the reply. Pieces carry the server's ``index``; a piece
        without one belongs to the latest call, and a new id starts a new call."""
        indexed = isinstance(index, int) and not isinstance(index, bool) and index >= 0
        position = self.positions.get(index) if indexed else len(self.calls) - 1
        if position is not None and position >= 0:
            known = self.calls[position]["id"]
            if not (call_id and known and known != call_id):
                return position
        self.calls.append({"id": "", "name": "", "arguments": [], "extra_content": None})
        if indexed:
            self.positions[index] = len(self.calls) - 1
        return len(self.calls) - 1

    def body(self) -> dict[str, Any]:
        """The reply as a body without streaming would carry it. A stream in which no
        choice came (only ``[DONE]``, or only a usage chunk) has no choice here either, so
        it fails as ``complete`` fails a reply without one, instead of being an empty
        answer."""
        if not self.received:
            return {**self.top, "choices": []}
        text = "".join(self.text)
        content: Any = text or None
        if self.refusal_parts:
            content = [{"type": "text", "text": text}] if text else []
            content.append({"type": "refusal", "refusal": "".join(self.refusal_parts)})
        message: dict[str, Any] = {"role": "assistant", "content": content}
        for key, values in self.reasoning.items():
            message[key] = "".join(values)
        if self.details:
            message["reasoning_details"] = self.details
        if self.refusal:
            message["refusal"] = "".join(self.refusal)
        if self.calls:
            message["tool_calls"] = [
                {
                    "id": call["id"],
                    "type": "function",
                    "function": {"name": call["name"], "arguments": "".join(call["arguments"])},
                    **({"extra_content": call["extra_content"]} if call["extra_content"] else {}),
                }
                for call in self.calls
            ]
        choice = {"index": 0, "message": message, "finish_reason": self.finish_reason}
        return {**self.top, "choices": [choice]}


def _deltas(reply: ModelResponse) -> list[StreamDelta]:
    """The pieces of a whole reply, for a server that answered a stream request without
    streaming."""
    pieces: list[StreamDelta] = []
    if reply.message.content:
        pieces.append(TextDelta(text=reply.message.content))
    for index, call in enumerate(reply.message.tool_calls):
        pieces.append(
            ToolCallDelta(
                index=index, id=call.id or None, name=call.name or None, arguments=call.arguments
            )
        )
    return pieces


def _content_type(response: httpx.Response) -> str:
    kind: str = response.headers.get("content-type", "")
    return kind.partition(";")[0].strip().lower()


def _is_json(response: httpx.Response) -> bool:
    kind = _content_type(response)
    return kind == "application/json" or kind.endswith("+json")


def _is_event_stream(response: httpx.Response) -> bool:
    return _content_type(response) == "text/event-stream"


class _Unpacker:
    """Undoes a reply's ``Content-Encoding`` as it is read, never past the room left.

    httpx unpacks each network chunk whole, with no limit, and chains stacked codings, so
    372 bytes of ``gzip, gzip`` became 128 MiB in memory before any cap was checked.
    Here a chunk is unpacked to at most one byte more than the room left under the cap, so
    a compressed reply, a zip bomb included, stops at the cap like any other reply that is
    too big. Only the codings the provider asks for (gzip, deflate) are read.
    """

    __slots__ = ("_coding", "_head", "_inflate")

    def __init__(self, coding: str) -> None:
        self._coding = coding  # "" (not compressed), "gzip" or "deflate"
        self._head = b""  # deflate: the first bytes, until they show which form it is
        self._inflate = zlib.decompressobj(zlib.MAX_WBITS | 16) if coding == "gzip" else None

    @classmethod
    def of(cls, headers: httpx.Headers) -> _Unpacker:
        """The unpacker for a reply with these headers. A coding stacked on another (no
        server needs two, and each one multiplies what a few bytes unpack to) or one the
        provider did not ask for is ``httpx.DecodingError``: the reply cannot be read."""
        listed = headers.get_list("content-encoding", split_commas=True)
        codings = [c for c in (c.strip().lower() for c in listed) if c and c != "identity"]
        if len(codings) > 1:
            raise httpx.DecodingError(
                f"the reply is compressed {len(codings)} times over ({', '.join(codings)}); "
                "the provider unpacks one coding only"
            )
        coding = "gzip" if codings == ["x-gzip"] else codings[0] if codings else ""
        if coding not in ("", "gzip", "deflate"):
            raise httpx.DecodingError(
                f"the reply is compressed as {coding!r}, which the provider does not unpack "
                "(it asks for gzip or deflate only)"
            )
        return cls(coding)

    def unpack(self, data: bytes, room: int) -> bytes:
        """``data`` unpacked, but no more than ``room + 1`` bytes of it: more than ``room``
        means the body is larger than the cap, and the rest is never unpacked."""
        if not self._coding or not data:
            return data
        if self._inflate is None:
            # deflate is zlib-wrapped by the standard, but some servers send it raw: the
            # first two bytes tell, however the network cut them.
            self._head += data
            if len(self._head) < 2:
                return b""
            data, self._head = self._head, b""
            wrapped = data[0] & 0x0F == 8 and (data[0] << 8 | data[1]) % 31 == 0
            self._inflate = zlib.decompressobj(zlib.MAX_WBITS if wrapped else -zlib.MAX_WBITS)
        try:
            return self._inflate.decompress(data, room + 1)
        except zlib.error as exc:
            raise httpx.DecodingError(
                f"the reply does not unpack as {self._coding}: {exc}"
            ) from None

    def finish(self, room: int) -> bytes:
        """Anything still held back once the body has ended, with the same bound. Each
        piece was unpacked as far as its bytes go, so this is normally empty."""
        if self._inflate is None:
            return b""
        try:
            return self._inflate.flush()[: room + 1]
        except zlib.error as exc:
            raise httpx.DecodingError(
                f"the reply does not unpack as {self._coding}: {exc}"
            ) from None


def _body(response: httpx.Response) -> tuple[AsyncIterator[bytes], _Unpacker]:
    """The body's pieces as they come off the network, and what unpacks them. A body that
    was read when the reply was made (as ``httpx.MockTransport`` replies with ``content=``
    or ``json=`` are) was unpacked by httpx then, so its pieces pass as they are. Raises
    ``httpx.DecodingError`` for a coding the provider does not unpack."""
    if response.is_stream_consumed:
        return response.aiter_bytes(), _Unpacker("")
    unpacker = _Unpacker.of(response.headers)
    return response.aiter_raw(), unpacker


def _timeout(seconds: float) -> asyncio.Timeout:
    return asyncio.timeout(None if math.isinf(seconds) else max(seconds, 0.0))


async def _close(response: httpx.Response) -> None:
    """Close ``response``. Nothing that goes wrong here may replace the call's outcome."""
    with contextlib.suppress(Exception):
        await response.aclose()


async def _close_pieces(pieces: AsyncIterator[bytes]) -> None:
    close = getattr(pieces, "aclose", None)
    if close is not None:
        with contextlib.suppress(Exception):
            await close()


def retry_rule(status: int) -> tuple[bool, bool]:
    """``(retryable, lost)`` for an attempt answered with HTTP ``status`` (ADR 0007's table).

    retryable: the same request can succeed on another attempt. lost: the server may have
    done, and billed, the work, so the attempt counts in ``lost_attempts``. 408, 409, 429,
    503 and 529 are refusals before any work, worth retrying; 501 and 505 never change; any
    other 5xx (500, 502, 504, Cloudflare's 520-524) is worth retrying and may have been
    billed. Any other status is final; a 2xx other than 200 may have been billed too.
    """
    if status in _RETRY_NOT_LOST:
        return True, False
    if 500 <= status <= 599:
        return (False, False) if status in _NEVER_RETRY else (True, True)
    return False, 200 <= status <= 299


def _billed(headers: httpx.Headers) -> Literal["no", "maybe", "yes"] | None:
    """What InferRoute's ``X-InferRoute-Billed`` header says of an error reply: ``no`` (no
    provider was charged), ``maybe`` (a timeout or a cut after the request was sent) or
    ``yes`` (charged, and the reply was lost). None without the header: any other gateway,
    whose replies keep the status's retry rule. A value outside the three counts as
    ``maybe``, the safe side: a call is retried only when it surely cost nothing."""
    value = headers.get("x-inferroute-billed")
    if value is None:
        return None
    answer = value.strip().lower()
    return "no" if answer == "no" else "yes" if answer == "yes" else "maybe"


def _unless_billed(failure: _Failure, headers: httpx.Headers) -> _Failure:
    """``failure``, of an attempt that got a reply with ``headers``, unless the gateway says
    a provider may have charged for the call: then what it means is decided here, for every
    kind of reply (an error status, an error object in a 200, a stream cut off).

    Such a call is never sent again by the provider, whatever the status or x-should-retry
    say: it could be paid twice. But the same request can still succeed, so it is retryable
    for the caller: the run stays open with this attempt charged (lost). Finishing it instead
    would throw away every paid reply and side effect before this call (N2)."""
    billed = _billed(headers)
    if billed is None or billed == "no":
        return failure
    # Every message carries "may have been billed", the contract's words, so one check finds
    # both answers; "yes" says what the gateway knows on top. The note is added to a message
    # already cut to length, so a long error page never pushes it out.
    how = " (a provider charged for it and the reply was lost)" if billed == "yes" else ""
    return replace(
        failure,
        message=f"{failure.message} (X-InferRoute-Billed: {billed}: the call may have been "
        f"billed{how}, so it is not retried automatically)",
        retryable=True,
        lost=True,
        resend=False,
    )


def _should_retry(value: str | None, default: bool) -> bool:
    """A server's ``x-should-retry: true|false`` (OpenAI's and Anthropic's servers send it)
    overrides what the status says."""
    answer = (value or "").strip().lower()
    return True if answer == "true" else False if answer == "false" else default


def _retry_after(headers: httpx.Headers) -> float | None:
    """Seconds the server asked to wait: ``retry-after-ms``, else ``Retry-After``."""
    milliseconds = headers.get("retry-after-ms")
    if milliseconds:
        try:
            seconds = float(milliseconds) / 1000
        except ValueError:
            pass
        else:
            if math.isfinite(seconds) and seconds >= 0:
                return seconds
    return parse_retry_after(headers.get("retry-after"))


def _decoded(raw: bytes, charset: str | None) -> str:
    """Body bytes as text, for an error message."""
    try:
        return raw.decode(charset or "utf-8", errors="replace")
    except LookupError:  # a charset Python does not know
        return raw.decode("utf-8", errors="replace")


class _Redactor:
    """Replaces every copy of a secret in a text with ``***``: written as is, JSON-escaped
    (``\\/``, ``\\\\``, ``\\u002B`` with hex digits in either case) or percent-encoded, one
    character at a time, as PHP, .NET and URL echoes write them. Longest secrets first, so a
    secret that contains another is replaced whole."""

    __slots__ = ("_pattern",)

    def __init__(self, secrets: Iterable[str]) -> None:
        unique = sorted({secret for secret in secrets if secret}, key=len, reverse=True)
        self._pattern = re.compile("|".join(map(_echo_pattern, unique))) if unique else None

    def __call__(self, text: str) -> str:
        return text if self._pattern is None else self._pattern.sub("***", text)


def _echo_pattern(secret: str) -> str:
    forms = []
    for char in secret:
        code = ord(char)
        escapes = (
            [code]
            if code <= 0xFFFF
            else [0xD800 + ((code - 0x10000) >> 10), 0xDC00 + ((code - 0x10000) & 0x3FF)]
        )
        alternatives = [
            re.escape(char),
            "".join(r"\\u" + _any_case(f"{unit:04x}") for unit in escapes),
            "".join("%" + _any_case(f"{byte:02x}") for byte in char.encode("utf-8", "replace")),
        ]
        if char in '/\\"':
            alternatives.append(re.escape("\\" + char))
        forms.append("(?:" + "|".join(alternatives) + ")")
    return "".join(forms)


def _any_case(hex_digits: str) -> str:
    return "".join(f"[{d}{d.upper()}]" if d.isalpha() else d for d in hex_digits)


def _secrets(
    api_key: str | None,
    username: str,
    password: str,
    headers: Mapping[str, str],
    query: Iterable[tuple[str, str]],
) -> list[str]:
    """Every value a server may echo that must never be shown: the API key, the URL's
    credentials (and their Basic auth form), the values of headers whose names say they
    carry a credential (with the token after ``Bearer`` or ``Basic``, and each cookie), and
    the values of credential-like or long query parameters. A header or query value shorter
    than ``_MIN_SECRET`` is no real key, and redacting it would blank out every word that
    holds it (``?key=ab`` turned "abc" into "***c")."""
    found = [api_key or ""]
    if username or password:
        found.append(password or username)  # a token alone sits where the user name goes
        found.append(base64.b64encode(f"{username}:{password}".encode()).decode("ascii"))
    for name, value in headers.items():
        if not _CREDENTIAL.search(name):
            continue
        pieces = [value, value.partition(" ")[2].strip()]
        if name.lower() == "cookie":
            pieces += [part.partition("=")[2].strip() for part in value.split(";")]
        found += [piece for piece in pieces if len(piece) >= _MIN_SECRET]
    for name, value in query:
        if len(value) >= _MIN_SECRET and (_CREDENTIAL.search(name) or len(value) >= 20):
            found.append(value)
    return found


def _masked(text: str) -> str:
    """A text that quotes URLs (an httpx error), with each URL's credentials and query
    values as ``***``. Both are found in the text as given: an ``@`` inside a query value
    would otherwise end the credentials' mask there and leave the rest of the value."""
    spans = [(found.end(1), found.end() - 1) for found in _USERINFO.finditer(text)]
    spans += [(found.end(1), found.end()) for found in _QUERY_VALUE.finditer(text)]
    return _hidden(text, spans)


def _masked_url(url: str) -> str:
    """A URL as written, for a message: everything before its last ``@`` (from the ``//``
    on, or from the start of a URL without one, such as 'user:pw@host/v1') as ``***``,
    since that may be a user name and password, whatever they hold (an unencoded ``@``,
    ``/`` or space included); and each query value as ``***``. For a URL httpx may not be
    able to parse, so an ``@`` elsewhere in it is masked the same way, to be safe, and the
    query values are found in the URL as given (an ``@`` may sit inside one)."""
    spans = [(found.end(1), found.end()) for found in _QUERY_VALUE.finditer(url)]
    if _may_hold_credentials(url):
        at, slashes = url.rfind("@"), url.find("//")
        spans.append((slashes + 2 if -1 < slashes < at else 0, at))
    return _hidden(url, spans)


def _hidden(text: str, spans: Iterable[tuple[int, int]]) -> str:
    """``text`` with each stretch that the (start, end) ``spans`` cover as ``***``. Spans
    that overlap or touch are one stretch, so no piece of a value shows between masks."""
    stretches: list[list[int]] = []
    for start, end in sorted(span for span in spans if span[0] < span[1]):
        if stretches and start <= stretches[-1][1]:
            stretches[-1][1] = max(stretches[-1][1], end)
        else:
            stretches.append([start, end])
    pieces, shown = [], 0
    for start, end in stretches:
        pieces += [text[shown:start], "***"]
        shown = end
    return "".join([*pieces, text[shown:]])


def _may_hold_credentials(url: str) -> bool:
    """Any ``@``: in a URL that may not parse, nothing tells which part is the password."""
    return "@" in url


def _parse_error(url: str, exc: httpx.InvalidURL) -> str:
    """Why httpx could not parse ``url``, safe to show. httpx's own words can quote a piece
    of a password that holds a character a URL cannot ('http://user:pa/ss@host' gives
    "Invalid port: 'pa'"), so for a URL that may hold credentials their likely fault is
    shown instead."""
    return _ENCODE_CREDENTIALS if _may_hold_credentials(url) else _masked(str(exc))


def _shown_url(url: httpx.URL) -> str:
    """``url`` (already without credentials) as repr and messages show it: every query
    value as ``***``, since a query can carry a key (``?key=...``)."""
    if not url.query:
        return str(url)
    parts = [part.partition(b"=") for part in url.query.split(b"&")]
    masked = b"&".join(name + b"=***" if sep else name for name, sep, _ in parts)
    return str(url.copy_with(query=masked))


def _checked_base_url(base_url: str) -> httpx.URL:
    """``base_url`` without surrounding whitespace, once it is clear that requests can be
    sent to it. Messages show it with any credentials and query values masked."""
    trimmed = base_url.strip()
    shown = _masked_url(trimmed)
    try:
        url = httpx.URL(trimmed)
    except httpx.InvalidURL as exc:
        raise ConfigError(
            f"base_url {shown!r} is not a valid URL ({_parse_error(trimmed, exc)}). {_URL_HELP}"
        ) from None
    if url.scheme not in ("http", "https") or not url.host:
        raise ConfigError(f"base_url {shown!r} is not an http:// or https:// address. {_URL_HELP}")
    if url.port is not None and not 0 < url.port < 65536:
        raise ConfigError(
            f"base_url {shown!r} has port {url.port}, but ports go from 1 to 65535. {_URL_HELP}"
        )
    if url.fragment:
        raise ConfigError(
            f"base_url {shown!r} has a fragment (the part after '#'). A fragment is never "
            f"sent to the server, so requests would not go where the URL says. {_URL_HELP}"
        )
    return url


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


def _checked_headers(headers: Mapping[str, str]) -> dict[str, str]:
    """``headers=``, checked: valid names, each name once (names are case-insensitive), and
    values that can be sent. A bad value is refused by the header's name and never shown,
    since a header can carry a key (Azure's ``api-key``). ``Content-Type``,
    ``Content-Length`` and ``Accept-Encoding`` are dropped: the provider sends JSON and
    sets its type and length, and asks only for the codings it can unpack with a bound."""
    checked: dict[str, str] = {}
    seen: dict[str, str] = {}
    for name, value in headers.items():
        if not isinstance(name, str) or not _HEADER_NAME.fullmatch(name):
            raise ConfigError(
                f"header name {name!r} cannot be sent: a name is letters, digits and "
                "!#$%&'*+-.^_`|~, with no space or colon"
            )
        if not isinstance(value, str):
            raise ConfigError(f"header {name!r} must have a string value")
        text = value.strip()
        if not all(char == "\t" or " " <= char <= "~" for char in text):
            raise ConfigError(
                f"header {name!r} has a line break, a control character or a non-ASCII "
                "character in its value, so it cannot be sent. Check where the value comes from."
            )
        if name.lower() in seen:
            raise ConfigError(
                f"headers= has both {seen[name.lower()]!r} and {name!r}. Header names ignore "
                "case, so both would be sent; keep one."
            )
        seen[name.lower()] = name
        if name.lower() not in _PROVIDERS_HEADERS:
            checked[name] = text
    return checked


def _checked_extra_body(extra_body: Mapping[str, Any] | None) -> dict[str, Any]:
    """``extra_body``, as plain JSON (a deep copy, so later changes to the caller's dict do
    not change requests)."""
    body = dict(extra_body or {})
    taken = sorted({"stream", "stream_options"} & body.keys())
    if taken:
        raise ConfigError(
            f"extra_body cannot set {' or '.join(taken)}: complete() and stream() set them"
        )
    try:
        copied: dict[str, Any] = json.loads(json.dumps(body, allow_nan=False))
    except (TypeError, ValueError, RecursionError) as exc:
        raise ConfigError(
            "extra_body must be plain JSON: strings, numbers (not NaN or infinity), booleans, "
            f"null, lists and dicts with string keys ({type(exc).__name__}: {exc})"
        ) from None
    return copied


def _ssl_context() -> ssl.SSLContext:
    """The TLS settings every client of a provider uses, read from the environment once:
    ``SSL_CERT_FILE``, else ``SSL_CERT_DIR``, else the certifi bundle, as httpx reads them.
    One that cannot be loaded is a ``ConfigError`` now, instead of an exception from every
    call (httpx 0.27 would even skip a missing file, and quietly trust its own bundle)."""
    cafile, capath = os.environ.get("SSL_CERT_FILE"), os.environ.get("SSL_CERT_DIR")
    try:
        if cafile:
            return ssl.create_default_context(cafile=cafile)
        if capath:
            return ssl.create_default_context(capath=capath)
        return httpx.create_ssl_context()
    except (OSError, ValueError, ImportError) as exc:
        where = "SSL_CERT_FILE" if cafile else "SSL_CERT_DIR" if capath else "certifi's bundle"
        raise ConfigError(
            f"cannot load the TLS certificates from {where} ({type(exc).__name__}: {exc}). "
            "Point the variable at a readable PEM file (or directory), or unset it."
        ) from None


def _check_proxies(verify: ssl.SSLContext) -> None:
    """Refuse, now, a proxy from the environment that httpx could not use (each call would
    raise otherwise): an unknown scheme, a malformed URL, or SOCKS without the ``socksio``
    package. The variables are read as httpx reads them."""
    proxies = urllib.request.getproxies()
    if "*" in (host.strip() for host in proxies.get("no", "").split(",")):
        return
    for scheme in ("http", "https", "all"):
        url = proxies.get(scheme)
        if not url:
            continue
        url = url if "://" in url else f"http://{url}"
        try:
            httpx.AsyncHTTPTransport(proxy=url, verify=verify)
        except (ImportError, ValueError, OSError, httpx.InvalidURL) as exc:
            why = _parse_error(url, exc) if isinstance(exc, httpx.InvalidURL) else _masked(str(exc))
            raise ConfigError(
                f"the {scheme} proxy {_masked_url(url)!r} from the environment cannot be used "
                f"({type(exc).__name__}: {why}). Fix or unset {scheme.upper()}_PROXY, or set "
                "NO_PROXY=* to use no proxy."
            ) from None


def _positive(name: str, seconds: float) -> float:
    if not _is_number(seconds) or math.isnan(seconds) or seconds <= 0:
        raise ConfigError(f"{name} must be more than 0 seconds, got {seconds!r}")
    return seconds


def _non_negative(name: str, seconds: float) -> float:
    if not _is_number(seconds) or math.isnan(seconds) or seconds < 0:
        raise ConfigError(f"{name} must be 0 seconds or more, got {seconds!r}")
    return seconds


def _is_number(value: object) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool)


def to_payload(request: ModelRequest, *, max_tokens_param: str = "max_tokens") -> dict[str, Any]:
    """The Chat Completions request body. ``max_tokens_param`` names the field for the
    output-token limit, which differs between servers (see ``OpenAICompatible``). A setting
    left unset is left out, since some servers refuse fields they do not know; the tool
    settings go only with tools, since OpenAI refuses them without."""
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
    if request.tools and request.tool_choice is not None:
        payload["tool_choice"] = _tool_choice(request.tool_choice)
    if request.tools and request.parallel_tool_calls is not None:
        payload["parallel_tool_calls"] = request.parallel_tool_calls
    if request.response_format is not None:
        payload["response_format"] = {
            "type": "json_schema",
            "json_schema": {
                "name": request.response_format.name,
                "schema": request.response_format.json_schema,
                "strict": request.response_format.strict,
            },
        }
    if request.reasoning_effort is not None:
        payload["reasoning_effort"] = request.reasoning_effort
    if request.metadata:
        payload["metadata"] = dict(request.metadata)
    return payload


def _tool_choice(choice: ToolChoice) -> str | dict[str, Any]:
    if isinstance(choice, NamedToolChoice):
        return {"type": "function", "function": {"name": choice.name}}
    return choice


def _message(message: Message) -> dict[str, Any]:
    match message:
        case SystemMessage() | UserMessage():
            return {"role": message.role, "content": message.content}
        case AssistantMessage():
            out: dict[str, Any] = {"role": "assistant", "content": message.content}
            fields, call_fields = _state_to_send(message.provider_state)
            if message.tool_calls:
                out["tool_calls"] = [
                    {
                        "id": c.id,
                        "type": "function",
                        "function": {"name": c.name, "arguments": c.arguments},
                        **(call_fields[index] if index < len(call_fields) else {}),
                    }
                    for index, c in enumerate(message.tool_calls)
                ]
            for key, value in fields.items():
                out.setdefault(key, value)  # the message's own fields win
            return out
        case ToolMessage():
            return {
                "role": "tool",
                "tool_call_id": message.tool_call_id,
                "content": message.content,
            }
    raise TypeError(f"unknown message type {type(message).__name__}")


def _state_to_send(
    state: ProviderState | None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """The fields a stored ``provider_state`` puts back on the message, and on each tool
    call by position. Only this provider's dialect, and only the allow-listed fields, so a
    state can never replace the message's role, content or calls. A state that cannot be
    read is ignored rather than failing the call."""
    if state is None or state.dialect != DIALECT:
        return {}, []
    try:
        data = json.loads(state.data)
    except (ValueError, RecursionError):
        return {}, []
    if not isinstance(data, dict):
        return {}, []
    message = data.get("message")
    sources = [data, message if isinstance(message, dict) else {}]  # the flat form, too
    fields = {
        key: _plain(source[key]) for source in sources for key in _STATE_KEYS if key in source
    }
    calls = data.get("tool_calls")
    per_call = [
        {key: _plain(call[key]) for key in _CALL_STATE_KEYS if key in call}
        if isinstance(call, dict)
        else {}
        for call in (calls if isinstance(calls, list) else [])
    ]
    return {key: value for key, value in fields.items() if _present(value)}, per_call


def parse_response(response: httpx.Response) -> ModelResponse:
    """The reply in an HTTP 200 response, or a ``ProviderError`` that says why it is unusable.

    Each field is checked before it is read, so the error names the field that was wrong.
    A field with a safe reading gets that reading instead of an error: a call id that is
    missing or not a string becomes ``""`` (the agent then names the call), and a
    ``finish_reason`` that is not a string becomes None. Token counts that are not counts
    make ``usage`` None (unknown, never zero). Every text goes through ``clean_text``, so a
    broken ``\\u`` escape cannot crash the next request or the log. Error messages may
    quote the body; the provider removes every secret from them where it makes them.
    ``ProviderError.lost_attempts`` is 1 when the server may have done the work.
    """
    return _parse(response.content, response.charset_encoding)


def _parse(raw: bytes, charset: str | None) -> ModelResponse:
    try:
        return _read_reply(_json_object(raw, charset))
    except ProviderError:
        raise
    except Exception as exc:  # the final guard: a reply no check foresaw still ends the run
        raise ProviderError(
            f"could not read the reply ({type(exc).__name__}: {exc})", lost_attempts=1
        ) from None


def _json_object(raw: bytes, charset: str | None) -> dict[str, Any]:
    try:
        data = json.loads(raw)
    except ValueError:  # not JSON, not UTF-8, or a number with more digits than int() reads
        raise ProviderError(
            f"response is not JSON: {_decoded(raw[:_ERROR_BODY_BYTES], charset)}", lost_attempts=1
        ) from None
    if not isinstance(data, dict):
        raise ProviderError(f"response is {_json_type(data)}, not a JSON object", lost_attempts=1)
    return data


def _read_reply(data: dict[str, Any]) -> ModelResponse:
    choices = data.get("choices")
    error = data.get("error")
    if error:  # some gateways answer 200 with an error body
        status = _error_status(error)
        retryable, lost = retry_rule(status) if status is not None else (False, False)
        raise ProviderError(
            f"provider returned an error: {_error_text(error)}",
            status=status,
            retryable=retryable,
            # a partial reply next to the error: the server did work, whatever the code says
            lost_attempts=int(lost or (isinstance(choices, list) and bool(choices))),
        )
    if not isinstance(choices, list) or not choices:
        raise ProviderError("response has no choices", lost_attempts=1)
    choice = _object(choices[0], "choices[0]")
    message = _object(choice.get("message"), "choices[0].message")
    finish_reason = _text_or_none(choice.get("finish_reason"))
    _raise_choice_error(choice, finish_reason)
    content, part_refusal = _content(message.get("content"))
    refusal = _text_or_none(message.get("refusal")) or None
    if refusal is None and content is None:
        refusal = part_refusal
    if refusal is not None and finish_reason != "content_filter":
        finish_reason = "refusal"
    raw_calls = message.get("tool_calls")
    return ModelResponse(
        message=AssistantMessage(
            content=content,
            tool_calls=_tool_calls(raw_calls),
            refusal=refusal,
            provider_state=_provider_state(message, raw_calls),
        ),
        usage=_usage(data.get("usage")),
        finish_reason=finish_reason,
        model=_routed_model(data),
        cost_usd=_reported_cost(data),
    )


def _raise_choice_error(choice: dict[str, Any], finish_reason: str | None) -> None:
    """OpenRouter's documented failure mid-generation: a 200 whose choice holds the partial
    text, ``finish_reason: "error"`` and an error object. It is no answer: retryable by the
    error's code, and lost (the partial text was billed)."""
    error = choice.get("error")
    if not error and finish_reason != "error":
        return
    status = _error_status(error)
    detail = _error_text(error) if error else 'finish_reason "error", with no error object'
    raise ProviderError(
        f"the reply failed part way: {detail}",
        status=status,
        retryable=retry_rule(status)[0] if status is not None else False,
        lost_attempts=1,
    )


def _error_status(error: Any) -> int | None:
    """The HTTP status an error object names in ``code`` (an int or a string of digits),
    or None when it names none."""
    code = error.get("code") if isinstance(error, dict) else None
    if isinstance(code, str) and code.strip().isascii() and code.strip().isdigit():
        code = int(code.strip()[:4])
    if isinstance(code, int) and not isinstance(code, bool) and 100 <= code <= 599:
        return code
    return None


def _error_text(error: Any) -> str:
    """An error object as JSON text (``repr`` would double each backslash, so a key that
    has one would slip past redaction)."""
    if isinstance(error, str):
        return clean_text(error)
    try:
        return clean_text(json.dumps(error, ensure_ascii=False))
    except (TypeError, ValueError, RecursionError):
        return clean_text(repr(error))


def _content(raw: Any) -> tuple[str | None, str | None]:
    """The reply's text, and the text of its refusal parts.

    Most servers send a string. Some send a list of typed parts (Mistral's Magistral sends
    a ``thinking`` part with the reasoning, then a ``text`` part with the answer): the text
    of the text parts is the answer, and thinking, reasoning and unknown parts are not.
    Any other JSON value becomes JSON text.
    """
    if raw is None:
        return None, None
    if isinstance(raw, str):
        return clean_text(raw), None
    if not isinstance(raw, list):
        return _as_text(raw), None
    text, refusal, _ = _content_pieces(raw)
    return (clean_text(text) or None), (clean_text(refusal) or None)


def _content_pieces(raw: Any) -> tuple[str, str, str]:
    """``(text, refusal, thinking)`` of a content string or list of parts."""
    if raw is None:
        return "", "", ""
    if isinstance(raw, str):
        return raw, "", ""
    if not isinstance(raw, list):
        return _as_text(raw), "", ""
    text, refusal, thinking = [], [], []
    for part in raw:
        if isinstance(part, str):
            text.append(part)
            continue
        if not isinstance(part, dict):
            continue
        kind = part.get("type")
        if kind in _TEXT_PARTS and isinstance(part.get("text"), str):
            text.append(part["text"])
        elif kind == "refusal" and isinstance(part.get("refusal"), str):
            refusal.append(part["refusal"])
        elif kind in ("thinking", "reasoning"):
            thinking.append(_thinking_text(part))
    return "".join(text), "".join(refusal), "".join(thinking)


def _thinking_text(part: dict[str, Any]) -> str:
    inner = part.get("thinking", part.get("text"))
    if isinstance(inner, str):
        return inner
    if isinstance(inner, list):
        return "".join(
            p["text"] for p in inner if isinstance(p, dict) and isinstance(p.get("text"), str)
        )
    return ""


def _provider_state(message: dict[str, Any], raw_calls: Any) -> ProviderState | None:
    """What the reply needs sent back on later turns (ADR 0007 E): the allow-listed message
    fields and each tool call's ``extra_content``, by position. None when it has none."""
    fields = {key: _plain(message[key]) for key in _STATE_KEYS if _present(message.get(key))}
    calls = [
        {"extra_content": _plain(raw["extra_content"])}
        if isinstance(raw, dict) and _present(raw.get("extra_content"))
        else {}
        for raw in (raw_calls if isinstance(raw_calls, list) else [])
    ]
    data: dict[str, Any] = {}
    if fields:
        data["message"] = fields
    if any(calls):
        data["tool_calls"] = calls
    if not data:
        return None
    return ProviderState(
        dialect=DIALECT, data=json.dumps(data, ensure_ascii=False, separators=(",", ":"))
    )


def _present(value: Any) -> bool:
    return value is not None and value != "" and value != [] and value != {}


def _plain(value: Any) -> Any:
    """``value`` as JSON a request can carry: text that UTF-8 can encode, and no NaN or
    infinity (``json.loads`` reads them; ``allow_nan=False`` refuses to write them)."""
    if isinstance(value, str):
        return clean_text(value)
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, list):
        return [_plain(item) for item in value]
    if isinstance(value, dict):
        return {clean_text(str(key)): _plain(item) for key, item in value.items()}
    return value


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
    return ProviderError(
        f"malformed response: {where} is {_json_type(value)}, expected {expected}",
        lost_attempts=1,
    )


def _json_type(value: Any) -> str:
    return _JSON_TYPES.get(type(value), type(value).__name__)


def _as_text(value: Any) -> str:
    """A text field: a string as sent, or any other JSON value as JSON text (a few servers
    send tool arguments as a parsed object)."""
    return clean_text(value if isinstance(value, str) else json.dumps(value, ensure_ascii=False))


def _text_or_none(value: Any) -> str | None:
    return clean_text(value) if isinstance(value, str) else None


def _usage(raw: Any) -> Usage | None:
    """The ``usage`` block in the inclusive form of ADR 0001, or None when the reply has no
    usable counts: no block, or a ``prompt_tokens`` or ``completion_tokens`` that is not a
    count. Unknown is never read as zero, which would make the call look free (ADR 0007 D).

    Where servers put the cache counts:
    * ``prompt_tokens_details.cached_tokens``: tokens read from the cache (OpenAI, vLLM,
      Groq, OpenRouter); ``prompt_cache_hit_tokens`` on DeepSeek.
    * ``prompt_tokens_details.cache_write_tokens``: tokens written to it (OpenRouter, for
      models that charge for writes).
    A cache count that is not a count is read as 0. A gateway that reports cache counts
    next to an uncached ``prompt_tokens`` (the Anthropic convention) gives a total smaller
    than its parts; those parts are then added on, so ``input_tokens`` still counts every
    prompt token. Gemini leaves its thinking tokens out of ``completion_tokens`` but counts
    them in ``total_tokens``: a total larger than input plus output adds the difference to
    ``output_tokens``, where thinking is priced.
    """
    if not isinstance(raw, dict):
        return None
    prompt, completion = _count(raw.get("prompt_tokens")), _count(raw.get("completion_tokens"))
    if prompt is None or completion is None:
        return None
    details = raw.get("prompt_tokens_details")
    details = details if isinstance(details, dict) else {}
    read = _count(details.get("cached_tokens")) or _count(raw.get("prompt_cache_hit_tokens")) or 0
    write = _count(details.get("cache_write_tokens")) or 0
    if read + write > prompt:  # exclusive numbers: prompt_tokens left the cached part out
        prompt += read + write
    total = _count(raw.get("total_tokens"))
    if total is not None and total > prompt + completion:
        completion = total - prompt
    return Usage(
        input_tokens=prompt,
        output_tokens=completion,
        cache_read_tokens=read,
        cache_write_tokens=write,
    )


def _count(value: Any) -> int | None:
    """A token count from JSON: a non-negative int, an integral float, or a string of
    digits, capped at 18 digits (a bigger number is no real count, and it could overflow a
    cost). None for anything else."""
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return min(value, _MAX_COUNT) if value >= 0 else None
    if isinstance(value, float) and value.is_integer() and value >= 0:
        return min(int(value), _MAX_COUNT)
    if isinstance(value, str) and value.strip().isascii() and value.strip().isdigit():
        return int(value.strip()[:18])  # 18 digits: a count, never a 4300-digit int() error
    return None


def _reported_cost(data: dict[str, Any]) -> float | None:
    """The cost the server reported: ``cost_usd`` (InferRoute), else ``usage.cost``
    (OpenRouter).

    With OpenRouter's BYOK (``usage.is_byok: true``, the user's own provider key),
    ``usage.cost`` is only OpenRouter's fee, and the provider bills the inference to that
    key; the bill is in ``usage.cost_details.upstream_inference_cost``, and both are
    counted. A BYOK reply with no usable upstream cost is unknown. Without BYOK,
    ``usage.cost`` is the whole bill.
    """
    cost = _cost(data.get("cost_usd"))
    if cost is not None:
        return cost
    usage = data.get("usage")
    if not isinstance(usage, dict):
        return None
    cost = _cost(usage.get("cost"))
    if cost is None:
        return None
    details = usage.get("cost_details")
    upstream = _cost(details.get("upstream_inference_cost")) if isinstance(details, dict) else None
    if usage.get("is_byok") is True:
        return None if upstream is None else cost + upstream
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
