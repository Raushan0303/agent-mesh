"""The Streamable HTTP transport: every client message is one POST to the server's single
endpoint, and the answer is one JSON object or an event stream for that request.

It speaks both shapes of the transport. Modern servers (protocol 2026-07-28) are stateless:
each POST carries the ``MCP-Protocol-Version``, ``Mcp-Method`` and ``Mcp-Name`` headers, and
closing a response stream tells the server to stop the request. Legacy servers (2025-03-26
to 2025-11-25) may hand out an ``Mcp-Session-Id``, which every later request repeats; a
stream cut off after an event id is resumed with a GET carrying ``Last-Event-ID``; and a
request is cancelled with an explicit ``notifications/cancelled``.

What it guarantees:

* A failure says whether the request may have reached the server (``sent``). Only a
  connection that was never made, or an answer that means "not processed" (a 429, or a 4xx that
  ``meshloop._outcomes`` counts as a refusal), counts as not sent. A dropped connection, a 5xx, a
  redirect, or a stream that ended early counts as sent: the server may have acted. A JSON-RPC
  error in an HTTP error body is the server's answer only when it carries the request's own id.
  One with a null id (the official SDKs send those, even after the request ran: a 500 when a
  session ends mid-call) only explains the status, and the status decides.
* Redirects are not followed, so headers never go to a host you did not name.
* No body, line or event may pass ``max_message_bytes``. The body of an answer to a
  notification is never read, so an endless one cannot hold the client.
* Replies to the server's own requests are sent in the background, each within
  ``_REPLY_TIMEOUT_S``, and at most ``_MAX_REPLIES`` at once: a server cannot make them
  pile up.
* Errors and ``repr`` never show header values, the session id, or the URL past its origin
  (paths and queries can carry tokens).
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import logging
import re
from collections.abc import AsyncIterator, Callable, Coroutine, Iterable, Mapping
from typing import Any, Literal, NamedTuple
from urllib.parse import quote

import httpx

from .._outcomes import refused
from ..errors import ConfigError, EgressDenied
from ..providers.openai_compat import parse_retry_after
from ..types import clean_text
from . import _jsonrpc as jsonrpc
from . import _sse as sse
from ._checks import is_seconds, is_whole, shown
from ._errors import MCPConnectionError, MCPProtocolError
from ._secrets import credentials_in, credentials_of, looks_like_a_key, parts_of
from ._stdio import DEFAULT_MAX_MESSAGE_BYTES

logger = logging.getLogger("meshloop.mcp")

Era = Literal["modern", "legacy"]
OnMessage = Callable[[jsonrpc.Message], "jsonrpc.Message | None"]
StillRight = Callable[[], bool]

_ERROR_BODY_BYTES = 64 * 1024  # read this much of an error body, to find a JSON-RPC error in it
_EXCERPT_CHARS = 300
_CLOSE_TIMEOUT_S = 2.0
_REPLY_TIMEOUT_S = 10.0  # for one reply to a server request to be accepted
_MAX_REPLIES = 64  # replies to server requests in flight at once; past this they are dropped
_MAX_RETRY_WAIT_S = 10.0
_DEFAULT_RESUME_WAIT_S = 0.5
_UNSENDABLE = (httpx.LocalProtocolError, httpx.UnsupportedProtocol)
_NEVER_CONNECTED = (httpx.ConnectError, httpx.ConnectTimeout, httpx.PoolTimeout)
_REFUSED_CREDENTIALS = (401, 403, 407)
_TOO_MANY = 429  # "try again later": never the request's answer, whatever the body
_TOO_SLOW = 408  # the same, but a gateway may send it for a request that it passed on
# Methods whose Mcp-Name header carries params.name, or params.uri.
_NAMED = {"tools/call": "name", "prompts/get": "name", "resources/read": "uri"}
# The header (2025-06-18 and later) that names the version on every request after initialize.
_VERSION_HEADER_SINCE = "2025-06-18"
_TOKEN_CHARS = 16  # a path segment this long may be a key (some servers put one in the URL)
_SECRET_CHARS = 4  # a shorter header value is no secret, and hiding it would garble the text
_SECRET_WORD_CHARS = 8  # a word of a header value this long may be a key on its own
_NO_CREDENTIAL = frozenset({"host", "content-length"})  # they differ in a copy to another URL
_WORD_BREAKS = re.compile(r"[\s,;=]+")
_TCHAR = frozenset("!#$%&'*+-.^_`|~0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ")


class StreamableHTTP:
    """How to reach an MCP server over Streamable HTTP.

    ``headers`` go with every request (``Authorization`` and the like). Their values never
    appear in errors or ``repr``. ``transport`` is an ``httpx`` transport, for tests
    (``httpx.MockTransport``) or custom networking. ``resume_attempts`` bounds the GETs that
    try to resume a legacy stream cut off before its response.

    ``auth`` is an ``httpx.Auth``, for credentials that change: a token that is refreshed
    when the server answers 401, or a signature per request. It may send requests of its own
    (to a token endpoint) and may send the MCP request again after a 401, 403 or 407, which
    means that it was not processed; after any other answer it may not, because the tool may
    have run. A request it yields counts as the MCP request, and not as one of its own, when it
    is that object, or has its method and goes to the same address (whatever the query) or
    carries the same body: so a copy with a signed URL is held to the same rules. What it adds
    to a request's headers or query is kept out of errors like ``headers``, and the credentials
    in it out of results. One client's calls
    run at the same time, so an ``auth`` that refreshes a token needs a lock.
    There is no OAuth client here (ADR 0002): ``auth`` is where one plugs in.
    """

    def __init__(
        self,
        url: str,
        *,
        headers: Mapping[str, str] | None = None,
        auth: httpx.Auth | None = None,
        connect_timeout_s: float = 10.0,
        max_message_bytes: int = DEFAULT_MAX_MESSAGE_BYTES,
        resume_attempts: int = 3,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.url = _checked_url(url)
        self.headers = _checked_headers(headers or {})
        if auth is not None and not isinstance(auth, httpx.Auth):
            raise ConfigError("auth must be an httpx.Auth, such as a subclass that adds a token")
        self.auth = auth
        if not is_seconds(connect_timeout_s):
            raise ConfigError("connect_timeout_s must be a positive number of seconds")
        if not (is_whole(max_message_bytes, 1024) and is_whole(resume_attempts, 0)):
            raise ConfigError(
                "max_message_bytes must be a whole number of at least 1024, and "
                "resume_attempts a whole number, 0 or more"
            )
        if transport is not None and not isinstance(transport, httpx.AsyncBaseTransport):
            raise ConfigError("transport must be an httpx.AsyncBaseTransport (a MockTransport?)")
        self.connect_timeout_s = connect_timeout_s
        self.max_message_bytes = max_message_bytes
        self.resume_attempts = resume_attempts
        self.transport = transport

    @property
    def origin(self) -> str:
        """The URL up to the host and port: safe to show, unlike a path or query."""
        url = httpx.URL(self.url)
        port = f":{url.port}" if url.port is not None else ""
        return f"{url.scheme}://{url.host}{port}"

    def __repr__(self) -> str:
        names = ", ".join(sorted(self.headers))
        auth = f", auth=<{type(self.auth).__name__}>" if self.auth is not None else ""
        return (
            f"StreamableHTTP({self.origin + '/...'!r}"
            + (f", headers=<{names}>" if names else "")
            + f"{auth})"
        )

    def secrets(self) -> list[str]:
        """Text that must never appear in an error: each header value and the credentials
        in it (see ``_header_secrets``), and the parts of the URL that can carry a token
        (the whole URL, its query, its user info, and any path segment long enough to be a
        key)."""
        url = httpx.URL(self.url)
        found = [part for value in self.headers.values() for part in _header_secrets(value)]
        found.append(self.url)
        found += [part for part in url.path.split("/") if len(part) >= _TOKEN_CHARS]
        for raw in (url.query, url.userinfo):
            text = raw.decode("ascii", "replace")
            found.append(text)
            found += [
                part
                for part in text.replace("&", "=").replace(":", "=").split("=")
                if len(part) >= 8
            ]
        return [text for text in found if text]

    def credentials(self) -> list[str]:
        """The values that are masked in what the server sends back (``_secrets``): of the
        headers, and of the URL its password, its parameters and any key in its path."""
        url = httpx.URL(self.url)
        found = credentials_in([*self.headers.items(), *url.params.multi_items()])
        found += [part for part in url.path.split("/") if looks_like_a_key(part)]
        return [*found, *([url.password] if url.password else [])]


def _checked_url(url: str) -> str:
    try:
        parsed = httpx.URL(url.strip())
    # ValueError: httpx encodes the path and query as UTF-8, which a lone surrogate is not
    except (httpx.InvalidURL, TypeError, AttributeError, ValueError):
        raise ConfigError("the MCP server URL is not a valid URL") from None
    if parsed.scheme not in ("http", "https") or not parsed.host:
        raise ConfigError("the MCP server URL must be an http:// or https:// address with a host")
    return str(parsed)


def _checked_headers(headers: Mapping[str, str]) -> dict[str, str]:
    checked: dict[str, str] = {}
    for name, value in headers.items():
        if not isinstance(name, str) or not name or not set(name) <= _TCHAR:
            raise ConfigError(f"{shown(name)} is not a valid HTTP header name")
        if not isinstance(value, str) or not all(c == "\t" or " " <= c <= "~" for c in value):
            # The value is never shown: it may be a key.
            raise ConfigError(
                f"header {name!r} has a line break, a control character or a non-ASCII "
                "character in its value, so it cannot be sent"
            )
        checked[name] = value.strip()
    return checked


def _header_secrets(value: str) -> list[str]:
    """The parts of one header value that may each be a secret on their own.

    A server that refuses a key often names the key alone ("token sk-... has expired"), not
    the whole header value. So besides the value itself: the credentials after an auth
    scheme (``Bearer <token>`` gives ``<token>``); every word of ``_SECRET_WORD_CHARS`` or more
    (split at spaces, ``,``, ``;`` and ``=``, as in cookies) and every part that stands after a
    name (``token="..."``, ``user:...``); and for ``Basic``, the decoded ``user:password`` and the
    password. Parts shorter than ``_SECRET_CHARS`` are left out.
    """
    found = credentials_of(value)
    words = [*_WORD_BREAKS.split(value), *parts_of(value)]
    found += [word for word in words if len(word) >= _SECRET_WORD_CHARS]
    return [part for part in found if len(part) >= _SECRET_CHARS]


class _Plain(NamedTuple):
    """The MCP request before an auth had it: an auth may change the request object itself."""

    method: str
    url: httpx.URL
    headers: dict[str, str]
    body: bytes

    @classmethod
    def of(cls, request: httpx.Request) -> _Plain:
        return cls(request.method, request.url, dict(request.headers), request.content)

    async def is_sent_as(self, outgoing: httpx.Request) -> bool:
        """Whether a request that an auth made is this one: to the same address, or with the
        same body. When in doubt it is, because the mistake the other way would tell the model
        that a side effect did not happen, and could send it twice."""
        if outgoing.method != self.method:
            return False
        if _address(outgoing.url) == _address(self.url):
            return True
        return bool(self.body) and await outgoing.aread() == self.body

    def secrets_added(self, outgoing: httpx.Request) -> tuple[list[str], list[str]]:
        """What an auth put in the headers and the query, or changed there: all that must not
        appear in an error, and the credentials in it, which are masked in a result too."""
        headers = [
            (name, value)
            for name, value in outgoing.headers.items()
            if name not in _NO_CREDENTIAL and self.headers.get(name) != value
        ]
        before = set(self.url.params.multi_items())
        params = [item for item in outgoing.url.params.multi_items() if item not in before]
        found = [secret for _, value in headers for secret in _header_secrets(value)]
        for _, value in params:
            if len(value) >= _SECRET_WORD_CHARS:
                # As text and as the URL writes it: a server may quote either.
                found += [value, quote(value, safe="")]
        return found, credentials_in([*headers, *params])


def _address(url: httpx.URL) -> tuple[str, str, int | None, str]:
    return url.scheme, url.host, url.port, url.path


def header_value(text: str) -> str:
    """A value for ``Mcp-Name`` or ``Mcp-Param-*``: as is when it is plain visible ASCII,
    else the spec's sentinel form ``=?base64?<base64 of the UTF-8>?=``. A plain value that
    looks like the sentinel is encoded too, so it cannot be misread."""
    plain = (
        text == text.strip()
        and all(c == "\t" or " " <= c <= "~" for c in text)
        and not (text.startswith("=?base64?") and text.endswith("?="))
    )
    if plain:
        return text
    encoded = base64.b64encode(text.encode("utf-8", "surrogatepass")).decode("ascii")
    return f"=?base64?{encoded}?="


class HTTPConnection:
    """One ``httpx.AsyncClient`` for one MCP server. The client sets ``era`` and ``version``
    once it knows them; a legacy session id is captured from the initialize response.

    ``probe_session``: a session a legacy server opened when it got the ``server/discover``
    probe (MCP SDK 1.x opens one for any request without a session). The client ends it
    before ``initialize``, so each connect does not leave one behind on the server.
    """

    def __init__(
        self,
        config: StreamableHTTP,
        on_message: OnMessage,
        name: str,
        redact: Callable[[str], str] = lambda text: text,
        learn_secrets: Callable[[Iterable[str], Iterable[str]], None] = lambda secrets, own: None,
    ) -> None:
        self._config = config
        self._on_message = on_message
        self._name = name
        self._redact = redact  # for server text that ends up in an error
        self._learn_secrets = learn_secrets  # credentials that config.auth added to a request
        self._client = httpx.AsyncClient(
            transport=config.transport,
            timeout=httpx.Timeout(None, connect=config.connect_timeout_s),
            follow_redirects=False,
        )
        self.era: Era | None = None
        self.version: str | None = None
        self.session_id: str | None = None
        # How many sessions were opened. This tells a new one from the last, and the id does not:
        # the server chooses it, and may hand out the same one again.
        self.sessions = 0
        self.probe_session: str | None = None
        self._tasks: set[asyncio.Task[None]] = set()
        self._replies: set[asyncio.Task[None]] = set()
        self._dropped_replies = 0
        self._closed = False

    @property
    def closed(self) -> bool:
        return self._closed

    # ---- requests ----------------------------------------------------------------------

    async def request(
        self,
        message: jsonrpc.Message,
        extra_headers: Mapping[str, str] | None = None,
        still_right: StillRight | None = None,
    ) -> jsonrpc.Message:
        """POST one request and return its response message (a result or an error).

        Raises ``MCPConnectionError`` (``sent`` says whether the server may have acted),
        ``MCPProtocolError``, or ``SessionExpired`` (legacy: initialize again, then retry).
        ``still_right`` is asked once an auth is done, just before the request leaves, since a
        new token can take a while: ``NoLongerRight`` when it says no, and nothing was sent.
        """
        if self._closed:
            raise MCPConnectionError("the client closed the connection", sent=False)
        body = jsonrpc.encode(message)
        headers = self._headers(message, extra_headers)
        session = self.sessions if "Mcp-Session-Id" in headers else None
        try:
            async with self._exchange("POST", headers, body, still_right) as response:
                return await self._answer(message, response, session)
        except asyncio.CancelledError:
            if self.era == "legacy" and message.get("method") != "initialize":
                # Before 2026-07-28 a dropped connection is not a cancellation: say it.
                self._spawn(self._cancel(message["id"]))
            raise
        except (httpx.HTTPError, EgressDenied) as exc:
            raise self._failed(exc) from None

    async def notify(self, message: jsonrpc.Message) -> None:
        """POST a notification (or a response to the server). It must be accepted (202, or
        200 or 204). The body of the answer is never read: the specification says there is
        none, and a server that sends an endless one instead must not hold the client. The
        caller bounds the time the server takes to answer at all."""
        if self._closed:
            raise MCPConnectionError("the client closed the connection", sent=False)
        try:
            async with self._exchange(
                "POST", self._headers(message), jsonrpc.encode(message)
            ) as response:
                if response.status_code not in (200, 202, 204):
                    raise MCPConnectionError(
                        f"the MCP server {self._name!r} refused a notification "
                        f"(HTTP {response.status_code})",
                        sent=True,
                        retryable=False,
                        status=response.status_code,
                    )
        except (httpx.HTTPError, EgressDenied) as exc:
            raise self._failed(exc) from None

    def send(self, message: jsonrpc.Message) -> None:
        """Send a reply to a server request in the background. At most ``_MAX_REPLIES``
        are in flight at once: past that a reply is dropped, so a server that floods the
        client with requests and never accepts the answers cannot make them pile up."""
        if len(self._replies) >= _MAX_REPLIES:
            self._dropped_replies += 1
            if self._dropped_replies == 1:  # once per connection: a flood must not flood the log
                logger.warning(
                    "MCP server %r does not accept the client's answers to its requests "
                    "(%d still in flight); further answers are dropped",
                    self._name,
                    len(self._replies),
                )
            return
        task = self._spawn(self._send_quietly(message))
        if task is not None:
            self._replies.add(task)
            task.add_done_callback(self._replies.discard)

    async def _send_quietly(self, message: jsonrpc.Message) -> None:
        with contextlib.suppress(Exception):
            async with asyncio.timeout(_REPLY_TIMEOUT_S):
                await self.notify(message)

    async def _cancel(self, request_id: Any) -> None:
        cancel = jsonrpc.notification(
            "notifications/cancelled",
            {"requestId": request_id, "reason": "the client stopped waiting"},
        )
        with contextlib.suppress(Exception):
            async with asyncio.timeout(_CLOSE_TIMEOUT_S):
                await self.notify(cancel)

    def _spawn(self, work: Coroutine[Any, Any, None]) -> asyncio.Task[None] | None:
        if self._closed:
            work.close()
            return None
        task: asyncio.Task[None] = asyncio.ensure_future(work)
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)
        return task

    def _headers(
        self, message: jsonrpc.Message, extra: Mapping[str, str] | None = None
    ) -> dict[str, str]:
        headers = {
            **self._config.headers,
            "Accept": "application/json, text/event-stream",
            "Content-Type": "application/json",
        }
        method = message.get("method")
        params = message.get("params")
        params = params if isinstance(params, dict) else {}
        if self.era == "modern":
            meta = params.get("_meta")
            version = (
                meta.get("io.modelcontextprotocol/protocolVersion")
                if isinstance(meta, dict)
                else None
            )
            if isinstance(version, str):
                headers["MCP-Protocol-Version"] = version  # always equal to the body's
            if isinstance(method, str):
                headers["Mcp-Method"] = method
                named = params.get(_NAMED.get(method, ""))
                if isinstance(named, str):
                    headers["Mcp-Name"] = header_value(named)
            headers.update(extra or {})
        elif self.era == "legacy" and method != "initialize":
            if self.version is not None and self.version >= _VERSION_HEADER_SINCE:
                headers["MCP-Protocol-Version"] = self.version
            if self.session_id is not None:
                headers["Mcp-Session-Id"] = self.session_id
        return headers

    @contextlib.asynccontextmanager
    async def _exchange(
        self,
        method: str,
        headers: Mapping[str, str],
        body: bytes | None = None,
        still_right: StillRight | None = None,
    ) -> AsyncIterator[httpx.Response]:
        """One request to the server and its answer, the body not read yet."""
        request = self._client.build_request(
            method, self._config.url, content=body, headers=dict(headers)
        )
        if self._config.auth is None:
            response = await self._client.send(request, stream=True)
        else:
            response = await self._authorized(request, self._config.auth, still_right)
        try:
            yield response
        finally:
            await response.aclose()

    async def _authorized(
        self, request: httpx.Request, auth: httpx.Auth, still_right: StillRight | None
    ) -> httpx.Response:
        """The answer to ``request``, sent through the auth's flow.

        httpx could drive the flow itself, but its errors would not say which request
        failed. Here a token endpoint that is down reads as "the MCP request was not sent",
        so a side effect is a failure the model reads and not an outcome a person must check.
        """
        plain = _Plain.of(request)
        flow = auth.async_auth_flow(request)
        may_have_run = False  # the MCP request left, and was not refused
        response: httpx.Response | None = None
        try:
            outgoing = await anext(flow)
            while True:
                is_ours = outgoing is request or await plain.is_sent_as(outgoing)
                if is_ours:
                    if may_have_run:
                        raise MCPConnectionError(
                            f"the auth for the MCP server {self._name!r} asked to send a request "
                            "again that may have been processed; it was not sent again",
                            sent=True,
                            retryable=False,
                        )
                    if still_right is not None and not still_right():
                        raise NoLongerRight
                    self._learn_secrets(*plain.secrets_added(outgoing))
                    may_have_run = True
                if response is not None:
                    await response.aclose()
                response = None
                try:
                    response = await self._client.send(outgoing, stream=True)
                except (httpx.HTTPError, EgressDenied) as exc:
                    if is_ours:
                        raise self._failed(exc) from None
                    raise
                if is_ours and response.status_code in _REFUSED_CREDENTIALS:
                    may_have_run = False
                try:
                    outgoing = await flow.asend(response)
                except StopAsyncIteration:
                    answer, response = response, None
                    return answer
        except (MCPConnectionError, NoLongerRight):
            raise
        except Exception as exc:  # one of the auth's own requests, or its code
            # The type only: the text of an error from the auth may quote a credential.
            raise MCPConnectionError(
                f"the auth for the MCP server {self._name!r} failed ({type(exc).__name__})",
                sent=may_have_run,
                retryable=not may_have_run and isinstance(exc, _NEVER_CONNECTED),
            ) from None
        finally:
            if response is not None:
                await response.aclose()
            await flow.aclose()

    # ---- answers -----------------------------------------------------------------------

    async def _answer(
        self, message: jsonrpc.Message, response: httpx.Response, session: int | None
    ) -> jsonrpc.Message:
        """The response to ``message``. ``session`` is the number of the session that the
        request went to (see ``sessions``), None when it named none."""
        status = response.status_code
        request_id = message["id"]
        if message.get("method") == "server/discover":
            self._note_probe_session(response)
        if status == 200:
            if self.era == "legacy" and message.get("method") == "initialize":
                self._take_session(response)
            content_type = response.headers.get("content-type", "").split(";")[0].strip().lower()
            if content_type == "application/json":
                return self._from_json(
                    await _read_all(response, self._config.max_message_bytes), request_id
                )
            if content_type == "text/event-stream":
                return await self._from_stream(response, request_id)
            raise MCPProtocolError(
                f"the MCP server {self._name!r} answered with content type {content_type!r}, "
                "not application/json or text/event-stream"
            )
        if 200 <= status < 300:  # 202, 204...: it took the request, and may have acted on it
            raise MCPProtocolError(
                f"the MCP server {self._name!r} accepted a request without answering it "
                f"(HTTP {status})"
            )
        body = await _read_some(response, _ERROR_BODY_BYTES)
        return self._from_error(status, response, body, request_id, session)

    def _note_probe_session(self, response: httpx.Response) -> None:
        session = response.headers.get("mcp-session-id")
        if session and all("!" <= c <= "~" for c in session):
            self.probe_session = session

    def take_probe_session(self) -> str | None:
        """The session the probe opened by accident, if any; forgotten once taken."""
        session, self.probe_session = self.probe_session, None
        return session

    def _take_session(self, response: httpx.Response) -> None:
        """The session the initialize response opens: its Mcp-Session-Id, or none at all
        (a renewed session may come without one)."""
        session = response.headers.get("mcp-session-id")
        if session is not None and not (session and all("!" <= c <= "~" for c in session)):
            raise MCPProtocolError(
                f"the MCP server {self._name!r} sent an Mcp-Session-Id that is not visible ASCII"
            )
        self.session_id = session
        self.sessions += 1  # with the id, so no request reads one of them without the other

    def _from_json(self, body: bytes, request_id: Any) -> jsonrpc.Message:
        for message in jsonrpc.decode(body) or ():
            if jsonrpc.kind(message) == "response" and _answers(message, request_id):
                return message
            if jsonrpc.kind(message) != "response":
                self._handle(message)
        raise MCPProtocolError(
            f"the MCP server {self._name!r} sent a body with no response to the request"
        )

    async def _from_stream(self, response: httpx.Response, request_id: Any) -> jsonrpc.Message:
        parser = sse.Parser(self._config.max_message_bytes)
        found = await self._read_events(response, parser, request_id)
        if found is None and self.era == "legacy" and parser.last_id is not None:
            found = await self._resume(parser, request_id)
        if found is None:
            raise MCPConnectionError(
                f"the response stream from the MCP server {self._name!r} ended before the "
                "response arrived",
                sent=True,
            )
        return found

    async def _read_events(
        self, response: httpx.Response, parser: sse.Parser, request_id: Any
    ) -> jsonrpc.Message | None:
        """The response to ``request_id`` from an event stream, or None when the stream ends
        (or breaks) first. Other messages on the stream are handled as they come."""
        try:
            async for chunk in response.aiter_bytes():
                for event in parser.feed(chunk):
                    if event.type != "message":
                        continue
                    messages = jsonrpc.decode(event.data)
                    if messages is None:
                        logger.warning(
                            "MCP server %r sent an event that is not JSON-RPC (%d characters); "
                            "skipped it",
                            self._name,
                            len(event.data),
                        )
                        continue
                    for message in messages:
                        if jsonrpc.kind(message) != "response":
                            self._handle(message)
                        elif _answers(message, request_id):
                            return message
        except sse.TooLarge as exc:
            raise MCPProtocolError(f"the MCP server {self._name!r} sent too much: {exc}") from None
        except httpx.TransportError:
            return None  # cut off mid-stream; a legacy stream may be resumed
        return None

    async def _resume(self, parser: sse.Parser, request_id: Any) -> jsonrpc.Message | None:
        """Legacy servers may close a stream after an event id and expect a GET with
        ``Last-Event-ID`` to deliver the rest. Waits as long as the server's ``retry`` says."""
        for _ in range(self._config.resume_attempts):
            wait_ms = (
                parser.retry_ms if parser.retry_ms is not None else _DEFAULT_RESUME_WAIT_S * 1000
            )
            await asyncio.sleep(min(wait_ms / 1000, _MAX_RETRY_WAIT_S))
            headers = {
                **self._config.headers,
                "Accept": "text/event-stream",
                "Last-Event-ID": parser.last_id or "",
            }
            if self.session_id is not None:
                headers["Mcp-Session-Id"] = self.session_id
            if self.version is not None and self.version >= _VERSION_HEADER_SINCE:
                headers["MCP-Protocol-Version"] = self.version
            parser.reset()
            try:
                async with self._exchange("GET", headers) as response:
                    content_type = (
                        response.headers.get("content-type", "").split(";")[0].strip().lower()
                    )
                    if response.status_code != 200 or content_type != "text/event-stream":
                        return None  # the server does not resume streams
                    found = await self._read_events(response, parser, request_id)
            except (httpx.TransportError, MCPConnectionError):
                continue  # MCPConnectionError: from the auth, about this GET, not the request
            if found is not None:
                return found
        return None

    def _from_error(
        self,
        status: int,
        response: httpx.Response,
        body: bytes,
        request_id: Any,
        session: int | None,
    ) -> jsonrpc.Message:
        """An HTTP error status: the server's answer, or a ``MCPConnectionError`` that says
        whether the server may have acted.

        A JSON-RPC error in the body that carries this request's id is the server's own
        answer to it. Any other one (a null id, as the official SDKs send, or another id)
        only explains the status, and the status decides. That matters for a side effect:
        the official SDK answers 500 with id null when a session ends while the request
        runs, and 1.x answers 500 with id "server-error" when no response came. Read as the
        answer, that would say "refused" for a call that may have happened.
        """
        retry_after = parse_retry_after(response.headers.get("retry-after"))
        what = f"the MCP server {self._name!r} answered HTTP {status}"
        if status == 404 and self.era == "legacy" and session is not None:
            raise SessionExpired(session)
        if status in _REFUSED_CREDENTIALS:
            raise MCPConnectionError(
                f"{what}: it refused the credentials. Check the headers (an Authorization token?).",
                sent=False,
                retryable=False,
                status=status,
            )
        if 300 <= status < 400:
            # A server can act and then name the page that says so (a 303 after a form), so a
            # redirect proves nothing, as for every other client (meshloop._outcomes).
            location = response.headers.get("location", "")
            raise MCPConnectionError(
                f"{what}, a redirect, which is not followed so that headers stay with the host "
                "you named. Use the final URL"
                + (" (the Location header names another place)" if location else ""),
                sent=True,
                retryable=False,
                status=status,
            )
        errors = _errors_in(body)
        not_done = refused(status)  # by the rule for every client (meshloop._outcomes)
        if status not in (_TOO_SLOW, _TOO_MANY):
            for error in errors:
                if _same_id(error.get("id"), request_id):
                    return jsonrpc.RefusedByStatus(error) if not_done else error
        excerpt = self._excerpt(body, errors)
        detail = f"{what}" + (f": {excerpt}" if excerpt else "")
        if status == _TOO_MANY:
            raise MCPConnectionError(
                detail, sent=False, retryable=True, status=status, retry_after=retry_after
            )
        if not not_done:  # the server, or a gateway, may have acted on it before it failed
            raise MCPConnectionError(
                detail,
                sent=True,
                retryable=status >= 500 or status == _TOO_SLOW,
                status=status,
                retry_after=retry_after,
            )
        if errors:  # a 4xx: not processed, and the server's error says why
            return jsonrpc.RefusedByStatus(errors[0])
        raise MCPConnectionError(detail, sent=False, retryable=False, status=status)

    def _excerpt(self, body: bytes, errors: list[jsonrpc.Message]) -> str:
        """What an error body says, for an error message: the JSON-RPC error's own message
        when there is one, else the start of the body. Secrets are redacted before the cut,
        so a cut never leaves part of one."""
        if errors:
            error = errors[0]["error"]
            text = f"{clean_text(error['message'])} (code {error['code']})"
        else:
            text = body.decode("utf-8", "replace")
        return self._redact(text)[:_EXCERPT_CHARS].strip()

    def _handle(self, message: jsonrpc.Message) -> None:
        """A request or notification from the server: hand it over, and send any reply."""
        try:
            reply = self._on_message(message)
        except Exception:
            logger.exception("handling a message from MCP server %r failed", self._name)
            return
        if reply is not None:
            self.send(reply)

    def _failed(self, exc: httpx.HTTPError | EgressDenied) -> MCPConnectionError:
        name = type(exc).__name__
        if isinstance(exc, EgressDenied):  # a guarded_transport refuses before it sends a byte
            return MCPConnectionError(
                f"the egress policy refused the MCP server {self._name!r}: {exc}",
                sent=False,
                retryable=False,
            )
        if isinstance(exc, _NEVER_CONNECTED):
            return MCPConnectionError(
                f"could not connect to the MCP server {self._name!r} ({name})", sent=False
            )
        if isinstance(exc, _UNSENDABLE):
            return MCPConnectionError(
                f"could not send a request to the MCP server {self._name!r} ({name})",
                sent=False,
                retryable=False,
            )
        if isinstance(exc, httpx.TransportError):
            return MCPConnectionError(
                f"the connection to the MCP server {self._name!r} broke ({name})", sent=True
            )
        return MCPConnectionError(  # DecodingError, TooManyRedirects: the server did answer
            f"could not read the answer of the MCP server {self._name!r} ({name})",
            sent=True,
            retryable=False,
        )

    # ---- shutdown ----------------------------------------------------------------------

    async def drop_session(self, session: str) -> None:
        """End a legacy session with DELETE, best effort and within ``_CLOSE_TIMEOUT_S``:
        ours at close, or one the probe opened by accident."""
        if self._closed:
            return
        headers = {**self._config.headers, "Mcp-Session-Id": session}
        if self.version is not None and self.version >= _VERSION_HEADER_SINCE:
            headers["MCP-Protocol-Version"] = self.version
        with contextlib.suppress(Exception):
            async with asyncio.timeout(_CLOSE_TIMEOUT_S):
                async with self._exchange("DELETE", headers):
                    pass

    async def close(self) -> None:
        """End a legacy session (DELETE, best effort), stop background sends, close the
        client. Idempotent."""
        if self._closed:
            return
        stray = self.take_probe_session()  # a connect that failed after the probe
        if stray is not None:
            await self.drop_session(stray)
        if self.era == "legacy" and self.session_id is not None:
            await self.drop_session(self.session_id)
        self._closed = True
        tasks = list(self._tasks)
        if tasks:
            with contextlib.suppress(TimeoutError):
                async with asyncio.timeout(_CLOSE_TIMEOUT_S):
                    await asyncio.gather(*tasks, return_exceptions=True)
        for task in tasks:
            task.cancel()
        await self._client.aclose()


class SessionExpired(Exception):
    """A legacy server forgot the session (HTTP 404). The request was not processed: start
    a new session with ``initialize`` and send it again. ``session`` is the number of the one
    that ended (``HTTPConnection.sessions``)."""

    def __init__(self, session: int) -> None:
        super().__init__("the session has ended")
        self.session = session


class NoLongerRight(Exception):
    """What a request was decided on changed while its auth ran. The request was not sent."""


def _answers(message: jsonrpc.Message, request_id: Any) -> bool:
    """Whether a response in this request's own 200 answer (its JSON body or its stream)
    answers it. An error with a null id does: the server could not read the id, and over
    HTTP the answer says which request it was. (In an HTTP error body, a null id does not
    count: see ``HTTPConnection._from_error``.)"""
    response_id = message.get("id")
    if response_id is None:
        return "error" in message
    return _same_id(response_id, request_id)


def _same_id(response_id: Any, request_id: Any) -> bool:
    """The very id of the request: ``"7"`` is not ``7``, and null is no id."""
    return (
        response_id is not None
        and type(response_id) is type(request_id)
        and response_id == request_id
    )


def _errors_in(body: bytes) -> list[jsonrpc.Message]:
    """The JSON-RPC error responses in an HTTP error body."""
    return [
        message
        for message in jsonrpc.decode(body) or ()
        if jsonrpc.kind(message) == "response" and "error" in message
    ]


async def _read_all(response: httpx.Response, limit: int) -> bytes:
    data = bytearray()
    async for chunk in response.aiter_bytes():
        data += chunk
        if len(data) > limit:
            raise MCPProtocolError(f"an answer from the MCP server is larger than {limit} bytes")
    return bytes(data)


async def _read_some(response: httpx.Response, limit: int) -> bytes:
    """Up to ``limit`` bytes of the body, for an error message; the rest is dropped."""
    data = bytearray()
    with contextlib.suppress(httpx.HTTPError):
        async for chunk in response.aiter_bytes():
            data += chunk
            if len(data) >= limit:
                break
    return bytes(data[:limit])
