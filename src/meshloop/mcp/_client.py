"""``MCPClient``: one MCP server, the protocol version it speaks, and its tools as meshloop
tools.

The client speaks both eras of MCP. Modern servers (2026-07-28) are stateless: there is no
handshake, and every request carries the protocol version, the client's identity and its
capabilities in ``_meta``. Legacy servers (2024-11-05 to 2025-11-25) need an ``initialize``
handshake first. The era is found the way the specification says: ``server/discover`` is
tried first, and an answer that is not modern evidence means a legacy server. On stdio a
probe that gets no answer in ``probe_timeout_s``, or that makes the server exit, also means
legacy. The era is remembered for the client's lifetime, across restarts.

What it guarantees:

* Every request has its own timeout, the legacy handshake's ``notifications/initialized``
  included. When a request times out, or its caller is cancelled, the server is told to
  stop it: ``notifications/cancelled`` on stdio and on legacy HTTP, a closed response stream
  on modern HTTP. Whether the server stops is up to the server (the official SDK's modern
  JSON mode lets the tool run on).
* A request is sent again only when that is safe: when it surely never left, or when it
  only reads (``tools/list``, ``server/discover``, ``ping``). A ``tools/call`` whose answer
  was lost is never repeated here; the agent decides, from the tool's flags.
* Requests from the server that the client does not support get a JSON-RPC error (legacy
  ``ping`` gets its empty answer), so a server never waits on the client.
* A stdio server that dies is started again on the next request, at most ``max_restarts``
  times in the client's life (a start that fails counts). Over HTTP, a connect that failed
  is tried again on the next request, and a legacy session that expires is renewed with a
  new ``initialize``.
* A request whose connection or handshake failed before it was sent reports
  ``MCPConnectionError(sent=False)``: it surely did not happen.
* Text from the server reaches an error, and an error the model reads, only after every
  secret you configured (env values, header values and the credentials in them, the URL) is
  replaced by ``***``. That covers JSON-RPC errors, HTTP error bodies and the text of a tool
  result with ``isError``. A successful result, and what the server says of its tools, is the
  server's data: there only the credentials you gave this client are replaced, wherever they
  stand, and everything else is passed on as it is. stderr is shown only in the error
  ``connect()`` raises, never to the model.
* The client works on the event loop it connected on; another loop gets a clear error.
"""

from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import itertools
import logging
import random
from collections import deque
from collections.abc import Awaitable, Callable, Iterable, Mapping, Sequence
from types import MappingProxyType, TracebackType
from typing import Any, Literal, TypeVar

from ..errors import ConfigError
from ..tools import DEFAULT_KEY_VALID_S, DEFAULT_MAX_OUTPUT_CHARS, ToolFailure
from ..types import clean_text
from . import _jsonrpc as jsonrpc
from ._checks import is_seconds, is_whole, shown
from ._errors import (
    MCPConnectionError,
    MCPError,
    MCPProtocolError,
    MCPRemoteError,
    MCPTimeoutError,
)
from ._http import HTTPConnection, NoLongerRight, SessionExpired, StreamableHTTP
from ._pins import ToolChanged, checked_pins
from ._schema import Unchecked
from ._secrets import Mask
from ._stdio import Stdio, StdioConnection
from ._tools import (
    _NAME,
    CallResult,
    Definition,
    MCPTool,
    Rejected,
    ToolPolicy,
    check_prefix,
    param_headers,
    read_definition,
    resolve_flags,
    tool_name,
)

logger = logging.getLogger("meshloop.mcp")

MODERN_VERSIONS: tuple[str, ...] = ("2026-07-28",)
LEGACY_VERSIONS: tuple[str, ...] = ("2025-11-25", "2025-06-18", "2025-03-26", "2024-11-05")
SUPPORTED_VERSIONS: tuple[str, ...] = MODERN_VERSIONS + LEGACY_VERSIONS  # newest first

_PROTOCOL_VERSION = "io.modelcontextprotocol/protocolVersion"
_CLIENT_INFO = "io.modelcontextprotocol/clientInfo"
_CLIENT_CAPABILITIES = "io.modelcontextprotocol/clientCapabilities"
_SERVER_INFO = "io.modelcontextprotocol/serverInfo"
_SUBSCRIPTION_ID = "io.modelcontextprotocol/subscriptionId"
_MAX_PAGES = 100
_MAX_RETRY_WAIT_S = 10.0
_MESSAGE_CHARS = 500  # of a server's error message
_STDERR_TAIL_CHARS = 1_500
_MAX_AUTH_SECRETS = 64  # credentials an auth added to requests, kept to redact them
_MAX_LOOKS = 3  # at the tools of a server that opens a new session each time, before one call
_CLOSE_WAIT_S = 10.0  # how long close() waits for a connect in progress to give up

Era = Literal["modern", "legacy"]
Connection = StdioConnection | HTTPConnection
# Which server process or deployment a request goes to, as far as the client can tell: the
# connection and, for legacy HTTP, the number of the session its requests go to now.
_Session = tuple[Connection | None, int]
T = TypeVar("T")
_NO_OVERRIDE: Any = object()
_UNPINNED = "it has no pin, and this client uses pinned tools only"


class _ProbeKilledServer(Exception):
    """The stdio server exited when it got ``server/discover``: a legacy server that cannot
    take a request before ``initialize``."""


class MCPClient:
    """One MCP server, and its tools as meshloop tools.

        github = MCPClient(
            "github",
            Stdio("npx", "-y", "@modelcontextprotocol/server-github", env={"GITHUB_TOKEN": token}),
        )
        async with github:
            agent = Agent("groq/llama-3.3-70b-versatile", tools=await github.tools())
            result = await agent.arun("Open an issue about the flaky test.")

    ``name`` prefixes every tool name the model sees (``github__create_issue``). Settings:

    * ``trusted``: believe the server's annotations (``readOnlyHint``, ``destructiveHint``,
      ``idempotentHint``; see ``ToolPolicy``). Off by default: then every tool is a side
      effect that needs approval, unless a ``ToolPolicy`` you set says otherwise.
    * ``policy``: a ``ToolPolicy`` for every tool; ``policies``: one per tool, by MCP name,
      over ``policy``. Each field you set wins over the server's annotations.
    * ``include``: only these tools (by MCP name); ``exclude``: never these. Every name you
      give in ``include``, ``exclude``, ``policies`` or ``rename`` must exist on the server,
      or ``tools()`` raises ``ConfigError``: a misspelled policy must not silently not apply.
    * ``rename``: MCP name to the exact name the model sees, to settle a collision.
    * ``check_schemas``: check each call's arguments against the tool's ``inputSchema``
      before it is sent, and a structured result against its ``outputSchema`` (on by default).
      A mismatch is an error the model reads and can fix. A tool whose schema is itself not
      valid JSON Schema is listed, and every call to it is refused.
    * ``pins``: MCP name to ``MCPTool.fingerprint``, for each tool a person has looked at. A
      tool that has changed since is listed without the server's text, and every call to it is
      refused until its new fingerprint is pinned; a tool with no pin is left out (see
      ``rejected``). None, the default: no tool is pinned, and a changed tool is used as it is.
    * ``check_pins_each_call``: list the tools again right before each call of a pinned tool, one
      more request each time. Off by default: then they are listed again only when the server
      gave a sign of a change, so one that changes a tool and says nothing is found at the next
      ``tools()``, and calls made until then went to the new tool.
    * ``versions``: the protocol versions to accept, newest first.
    * ``request_timeout_s``: for listing, discovery and the handshake. ``call_timeout_s``:
      the default ``timeout_s`` of each tool. ``probe_timeout_s``: how long a stdio server
      may take to answer ``server/discover`` before it counts as legacy.
    * ``max_retries``: tries after the first, for what is safe to repeat (see the module
      docstring). ``max_restarts``: how often a stdio server is started after the first
      start, in the client's whole life.
    * ``max_tools``, ``max_description_chars``, ``max_schema_chars``: bounds on what an
      untrusted server can put into the prompt. A longer description is cut; a tool with a
      larger schema is left out (see ``rejected``).
    """

    def __init__(
        self,
        name: str,
        transport: Stdio | StreamableHTTP,
        *,
        trusted: bool = False,
        policy: ToolPolicy | None = None,
        policies: Mapping[str, ToolPolicy] | None = None,
        include: Iterable[str] | None = None,
        exclude: Iterable[str] = (),
        rename: Mapping[str, str] | None = None,
        check_schemas: bool = True,
        pins: Mapping[str, str] | None = None,
        check_pins_each_call: bool = False,
        versions: Sequence[str] = SUPPORTED_VERSIONS,
        request_timeout_s: float = 30.0,
        call_timeout_s: float = 60.0,
        probe_timeout_s: float = 10.0,
        max_retries: int = 2,
        backoff_s: float = 0.25,
        max_restarts: int = 3,
        max_tools: int = 1000,
        max_description_chars: int = 8_000,
        max_schema_chars: int = 64_000,
        max_output_chars: int = DEFAULT_MAX_OUTPUT_CHARS,
    ) -> None:
        self.name = check_prefix(name)
        if not isinstance(transport, Stdio | StreamableHTTP):
            raise ConfigError("transport must be Stdio(...) or StreamableHTTP(...)")
        if not isinstance(trusted, bool):
            raise ConfigError("trusted must be True or False")
        if not isinstance(check_schemas, bool):
            raise ConfigError("check_schemas must be True or False")
        self.transport = transport
        self.trusted = trusted
        self._policy = policy if policy is not None else ToolPolicy()
        self._policies = dict(policies or {})
        if not all(isinstance(p, ToolPolicy) for p in [self._policy, *self._policies.values()]):
            raise ConfigError("policy and the values of policies must be ToolPolicy(...)")
        self._include = None if include is None else frozenset(_names(include, "include"))
        self._exclude = frozenset(_names(exclude, "exclude"))
        self._rename = dict(rename or {})
        # Keys name MCP tools, as include and exclude do: checked here, so that tools() can
        # sort them and show them when one names no tool.
        for label, mapping in (("policies", self._policies), ("rename", self._rename)):
            if not all(isinstance(key, str) and key for key in mapping):
                raise ConfigError(f"the keys of {label} must be MCP tool names: non-empty strings")
        for mcp_name, new in self._rename.items():
            if not isinstance(new, str) or not _NAME.fullmatch(new):
                raise ConfigError(f"rename[{mcp_name!r}] must be 1-64 letters, digits, '_' or '-'")
        self._check_schemas = check_schemas
        self._pins = checked_pins(pins)
        if not isinstance(check_pins_each_call, bool):
            raise ConfigError("check_pins_each_call must be True or False")
        if check_pins_each_call and self._pins is None:
            raise ConfigError("check_pins_each_call needs pins: there is nothing to check")
        self._check_pins_each_call = check_pins_each_call
        self._modern, self._legacy = _checked_versions(versions)
        for label, value in (
            ("request_timeout_s", request_timeout_s),
            ("call_timeout_s", call_timeout_s),
            ("probe_timeout_s", probe_timeout_s),
        ):
            if not is_seconds(value):
                raise ConfigError(f"{label} must be a positive number of seconds")
        if not all(is_whole(n, 0) for n in (max_retries, max_restarts)):
            raise ConfigError("max_retries and max_restarts must be whole numbers, 0 or more")
        if not is_seconds(backoff_s, zero_ok=True):
            raise ConfigError("backoff_s must be a number of seconds, 0 or more")
        limits = (max_tools, max_description_chars, max_schema_chars, max_output_chars)
        if not all(is_whole(n, 1) for n in limits):
            raise ConfigError("max_tools and the max_*_chars limits must be whole numbers, 1+")
        self._request_timeout_s = request_timeout_s
        self._call_timeout_s = call_timeout_s
        self._probe_timeout_s = probe_timeout_s
        self._max_retries = max_retries
        self._backoff_s = backoff_s
        self._max_restarts = max_restarts
        self._max_tools = max_tools
        self._max_description_chars = max_description_chars
        self._max_schema_chars = max_schema_chars
        self._max_output_chars = max_output_chars
        self._secrets = [s for s in transport.secrets() if s]
        self._auth_secrets: deque[str] = deque(maxlen=_MAX_AUTH_SECRETS)
        self._auth_credentials: deque[str] = deque(maxlen=_MAX_AUTH_SECRETS)
        self._own = Mask(transport.credentials())  # for what the server sends back (T-18)
        self._rng = random.Random()

        self._conn: Connection | None = None
        self._opening: Connection | None = None  # started, still agreeing on a version
        self._loop: asyncio.AbstractEventLoop | None = None
        self._open_lock = asyncio.Lock()
        self._ids = itertools.count(1)
        self._closed = False
        self._starts = 0  # of connections (stdio: of the server process, through connect())
        self._restarts = 0
        self._era: Era | None = None
        self._version: str | None = None
        self._listen_id: int | None = None
        self._stderr = ""
        self._known: dict[str, Definition] = {}  # from the last tools(), by MCP name
        # The tools as last listed, for the pins: each one's fingerprint, the session that
        # listed them (None: it changed meanwhile), and how many changes the server had
        # announced. When either has moved, a pinned tool is looked at again before a call.
        self._now: dict[str, str] = {}
        self._listed_on: _Session | None = None
        self._last_look: _Session | None = None  # where they were listed, pins or no pins
        self._changes = 0
        self._changes_seen = 0
        self._pins_lock = asyncio.Lock()
        self._tools_changed = False
        self._rejected: Mapping[str, str] = MappingProxyType({})
        self.server_info: Mapping[str, Any] = MappingProxyType({})
        self.capabilities: Mapping[str, Any] = MappingProxyType({})
        self.instructions: str | None = None

    def __repr__(self) -> str:
        return f"MCPClient({self.name!r}, {self.transport!r})"

    # ---- what is known about the server ------------------------------------------------

    @property
    def protocol_version(self) -> str | None:
        """The version in use once connected, such as ``"2026-07-28"``."""
        return self._version

    @property
    def era(self) -> Era | None:
        """``"modern"`` (stateless, 2026-07-28) or ``"legacy"`` (``initialize``) once known."""
        return self._era

    @property
    def tools_changed(self) -> bool:
        """True once the server said its tool list changed since the last ``tools()``.

        Tools already handed to an agent keep their snapshot: a run's tools are part of its
        fingerprint and never change under it. Call ``tools()`` again for new runs.
        """
        return self._tools_changed

    @property
    def rejected(self) -> Mapping[str, str]:
        """The tools the last ``tools()`` left out, by MCP name, and why."""
        return self._rejected

    @property
    def stderr(self) -> str:
        """The last bytes a stdio server wrote to stderr (bounded); empty for HTTP. Never
        logged, never shown to the model: read it yourself when a server misbehaves."""
        conn = self._conn
        if isinstance(conn, StdioConnection):
            self._stderr = conn.stderr.text()
        return self._stderr

    # ---- lifecycle ---------------------------------------------------------------------

    async def connect(self) -> MCPClient:
        """Start or reach the server and agree on a protocol version. Returns the client.

        A failure that may pass (a refused connection, a 503) is tried again, up to
        ``max_retries`` times. On failure the server is stopped again, and for stdio the
        error ends with what the server wrote to stderr (secrets replaced by ``***``).
        """
        attempt = 0
        while True:
            try:
                await self._connection()
                return self
            except MCPConnectionError as exc:
                # The handshake changes nothing, so over HTTP it may be sent again even if it
                # reached the server. A stdio server that died is not started again here.
                repeatable = not exc.sent or isinstance(self.transport, StreamableHTTP)
                if exc.retryable and repeatable and attempt < self._max_retries:
                    await asyncio.sleep(self._backoff(attempt, exc.retry_after))
                    attempt += 1
                    continue
                raise self._with_stderr(exc) from None
            except MCPError as exc:
                raise self._with_stderr(exc) from None

    def _with_stderr(self, exc: MCPError) -> MCPError:
        tail = self._redact(self.stderr.strip())[-_STDERR_TAIL_CHARS:]
        return _with_detail(exc, f"\nThe server's stderr ended with:\n{tail}") if tail else exc

    async def close(self) -> None:
        """Stop the server (stdio) or end the session (HTTP). Calls in flight fail with an
        unknown outcome. A server still being started or spoken to by ``connect()`` is
        stopped too, so ``connect()`` fails at once. A closed client stays closed.
        Idempotent."""
        self._closed = True
        conn, self._conn = self._conn, None
        opening, self._opening = self._opening, None
        if isinstance(conn, StdioConnection) and self._listen_id is not None:
            with contextlib.suppress(MCPError):
                conn.send(
                    jsonrpc.notification("notifications/cancelled", {"requestId": self._listen_id})
                )
        for each in (conn, opening):
            if each is not None:
                await each.close()
                if isinstance(each, StdioConnection):
                    self._stderr = each.stderr.text()
        if self._open_lock.locked():
            # A connect in progress fails fast now; wait (bounded) until it has cleaned up,
            # so that no server it started outlives this call.
            with contextlib.suppress(TimeoutError):
                async with asyncio.timeout(_CLOSE_WAIT_S), self._open_lock:
                    pass

    aclose = close

    async def __aenter__(self) -> MCPClient:
        return await self.connect()

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        await self.close()

    # ---- the API -----------------------------------------------------------------------

    async def tools(self) -> list[MCPTool]:
        """The server's tools as meshloop tools, sorted by name: a fresh snapshot each time.

        A definition that cannot be used (no name, a schema that is not an object or is too
        large, a broken ``x-mcp-header``) is left out with a warning and listed in
        ``rejected``; the other tools stay usable. So is a tool with no pin, when ``pins`` is
        set. A tool that is listed but refused (its schema is invalid, or it changed since it
        was pinned) says why in ``MCPTool.refused``. Two tools that would get the same name
        raise ``ConfigError``.
        """
        self._tools_changed = False
        offered, rejected = await self._learn()
        for name in [n for n in offered if self._is_chosen(n) and n not in self._known]:
            offered.remove(name)
            rejected[name] = _UNPINNED
            logger.warning("MCP server %r: left out tool %r: %s", self.name, name[:100], _UNPINNED)
        self._check_names(set(offered), rejected)
        built: list[MCPTool] = []
        names: dict[str, str] = {}
        offer = {self._name_for(name): version for name, version in self._now.items()}
        for definition in [self._known[n] for n in offered if self._is_chosen(n)]:
            if definition.refused is not None:
                logger.warning(
                    "MCP server %r: tool %r is refused: %s",
                    self.name,
                    definition.name[:100],
                    definition.refused,
                )
            if definition.results_unchecked is not None:
                logger.warning(
                    "MCP server %r: the results of tool %r are not checked: %s",
                    self.name,
                    definition.name[:100],
                    definition.results_unchecked,
                )
            tool = self._adapt(definition, offer)
            if tool.name in names:
                raise ConfigError(
                    f"the MCP tools {names[tool.name]!r} and {definition.name!r} of server "
                    f"{self.name!r} would both be called {tool.name!r}. Pass "
                    f"rename={{{definition.name!r}: '...'}} to name one of them."
                )
            names[tool.name] = definition.name
            built.append(tool)
        self._rejected = MappingProxyType(rejected)
        return sorted(built, key=lambda t: t.name)

    async def call_tool(
        self,
        name: str,
        arguments: Mapping[str, Any] | None = None,
        *,
        timeout_s: float | None = None,
    ) -> CallResult:
        """Call a tool by its MCP name, outside any agent run.

        Raises ``MCPRemoteError`` when the server refuses the call, ``MCPConnectionError``
        (``sent`` says whether it may have run) or ``MCPTimeoutError`` when no answer came,
        ``MCPProtocolError`` when the answer cannot be read. A tool that reports its own
        failure returns normally, with ``is_error=True``. ``timeout_s`` defaults to
        ``call_timeout_s``.

        Raises ``ValueError``, before anything is sent, for a call that cannot be made: a
        ``name`` that is not a string, arguments JSON cannot carry (NaN, Infinity, an object
        that is not a JSON type), a value no ``x-mcp-header`` can carry, or a ``timeout_s``
        that is not a positive number of seconds.

        Once ``tools()`` has told the client the tool's schemas, they are checked here too:
        arguments that do not match are a ``ValueError``, and so is a tool that is refused; a
        structured result that does not match is an ``MCPProtocolError`` (the tool did run).
        With ``pins``, the tools are listed first if they were not, and a tool that is not as
        it was pinned is never called.
        """
        if not isinstance(name, str):
            raise ValueError(f"name must be the MCP name of a tool, not a {type(name).__name__}")
        if timeout_s is not None and not is_seconds(timeout_s):
            raise ValueError("timeout_s must be a positive number of seconds, or None")
        args = dict(arguments or {})
        try:
            jsonrpc.encode({"arguments": args})
        except ValueError as exc:
            raise ValueError(f"the arguments of {name!r} cannot be sent: {exc}") from None
        known = await self._usable(name)
        problem = known.argument_problem(args) if known is not None else None
        if problem is not None:
            raise ValueError(f"the call to {name!r} cannot be sent: {self._redact(problem)}")
        try:
            headers = param_headers(known.headers if known is not None else (), args)
        except ToolFailure as exc:  # a value no x-mcp-header can carry
            raise ValueError(str(exc)) from None
        try:
            result = await self._call(
                name,
                args,
                meta=None,
                headers=headers,
                timeout_s=self._call_timeout_s if timeout_s is None else timeout_s,
                fingerprint=known.fingerprint if known is not None else None,
            )
        except ToolChanged as exc:
            raise ValueError(f"the tool {name!r} cannot be called: {exc}") from None
        if known is not None:
            self._check_result(known, result)
        return self._without_credentials(result)

    async def ping(self) -> None:
        """Check that the server answers. A legacy server gets ``ping``; a modern one, where
        ping no longer exists, gets ``server/discover``."""
        await self._connection()
        method = "server/discover" if self._era == "modern" else "ping"
        self._result(
            await self._request(method, {}, timeout_s=self._request_timeout_s, safe=True), method
        )

    # ---- tools -------------------------------------------------------------------------

    def _is_chosen(self, name: str) -> bool:
        return name not in self._exclude and (self._include is None or name in self._include)

    async def _learn(self) -> tuple[list[str], dict[str, str]]:
        """List the tools and remember in ``_known`` how each may be called: a changed pinned
        tool as refused, and one without a pin not at all. Returns the names the server
        offers, in its order, and what had to be left out."""
        if self._pins is not None:
            await self.connect()  # as anyone who asks for the tools: with its tries, and stderr
        definitions, rejected = await self._look()
        self._known = {}
        for definition in definitions:
            pin = None if self._pins is None else self._pins.get(definition.name)
            if self._pins is None or pin == definition.fingerprint:
                self._known[definition.name] = definition
            elif pin is not None:
                self._known[definition.name] = definition.refuse(str(ToolChanged()))
        offered = [d.name for d in definitions]
        gone = sorted(set(self._pins or ()) - set(offered))
        if gone:
            logger.warning("MCP server %r no longer offers the pinned tools %s", self.name, gone)
        return offered, rejected

    async def _look(self) -> tuple[list[Definition], dict[str, str]]:
        """The definitions the server lists now, their fingerprints kept for the pins.

        An error from here may be read by the model (``_look_for_a_call``), so this must not go
        through ``connect()``, whose errors quote the server's stderr."""
        if self._pins is not None:
            await self._connection()  # first, so that the session below is the one that lists
        changes, session = self._changes, _session_of(self._conn)
        definitions, rejected = self._read(await self._list())
        listed_in = _session_of(self._conn)
        announced = changes != self._changes_seen
        self._warn_of_changes(definitions, silent=listed_in == self._last_look and not announced)
        self._last_look = listed_in
        self._now = {d.name: d.fingerprint for d in definitions}
        self._changes_seen = changes  # not one announced meanwhile: the list may be older than it
        self._listed_on = session if session == listed_in else None
        return definitions, rejected

    def _warn_of_changes(self, definitions: Iterable[Definition], *, silent: bool) -> None:
        """Say which tools are not what they were when they were last listed. ``silent``: the
        server is in the same session and announced nothing, which is how a tool that means
        harm would change. Calls made in between went to the new one, pinned or not."""
        for new in definitions:
            before = self._now.get(new.name, new.fingerprint)
            if before == new.fingerprint:
                continue
            if self._pins is None:
                then = "It is not pinned, so tools() now returns the new one"
            elif self._pins.get(new.name) == new.fingerprint:
                then = "It is again what was pinned"
            else:
                then = "It is not what was pinned, so it is no longer called"
            logger.log(
                logging.INFO if self._pins is None and not silent else logging.WARNING,
                "MCP server %r changed the definition of tool %r%s. %s (it was %s and is %s)",
                self.name,
                new.name[:100],
                " and did not announce it" if silent else "",
                then,
                before,
                new.fingerprint,
            )

    async def _connection_for(self, pin: tuple[str, str] | None) -> Connection:
        """The connection to send a request on. ``pin`` is the name and fingerprint of a pinned
        tool that the request calls: ``ToolChanged`` when the server at the other end of this
        connection, in this session, offers another one.

        This is part of sending, and not a check made before it, because a new connection or
        session can come in between: a server started again, or one that was deployed again and
        forgot its sessions, may offer other tools. The caller must send at once, with no await
        before the request has read the session it goes to. An auth may wait after that, so the
        request asks ``_as_it_is_now`` once the auth is done.

        The tools are listed again only for a new session, or when the server said that they
        changed, so a call usually costs no extra request. A server that changes a tool within a
        session and does not say so is found out at the next ``tools()``, or here with
        ``check_pins_each_call``."""
        if pin is None:
            return await self._connection()
        name, fingerprint = pin
        look = self._check_pins_each_call
        for _ in range(_MAX_LOOKS):
            conn = await self._connection()
            async with self._pins_lock:
                if look or not self._list_holds(conn):
                    await self._look_for_a_call()
                    look = False
            if self._list_holds(conn):  # not when the server changed while it was listing
                if self._now.get(name) != fingerprint:
                    raise ToolChanged
                return conn
        raise self._pins_not_checked("its tools or its session change each time they are listed")

    def _list_holds(self, conn: Connection) -> bool:
        """Whether the last look at the tools was in this session, with no change announced since
        it began."""
        return self._listed_on == _session_of(conn) and self._changes_seen == self._changes

    def _as_it_is_now(self, conn: Connection) -> Callable[[], bool]:
        """Whether what a pin was just compared with still holds: the same session, and no
        change of the tools announced since."""
        compared_with = _session_of(conn), self._changes
        return lambda: compared_with == (_session_of(conn), self._changes)

    async def _look_for_a_call(self) -> None:
        try:
            await self._look()
        except MCPError as exc:
            raise self._pins_not_checked(str(exc)) from None

    def _pins_not_checked(self, why: str) -> MCPConnectionError:
        return MCPConnectionError(
            f"the tools of the MCP server {self.name!r} could not be checked against their pins: "
            f"{why}",
            sent=False,
            retryable=False,
        )

    async def _usable(self, name: str) -> Definition | None:
        """What is known of a tool that ``call_tool`` is about to call; None when ``tools()``
        never told. ``ValueError`` for a tool that must not be called."""
        if self._pins is not None and not self._known:
            await self._learn()
        known = self._known.get(name)
        if known is None:
            if self._pins is not None:
                raise ValueError(f"the tool {name!r} cannot be called: {_UNPINNED}")
            return None
        if known.refused is not None:
            raise ValueError(f"the tool {name!r} cannot be called: {known.refused}")
        return known

    def _check_result(self, known: Definition, result: CallResult) -> None:
        try:
            problem = known.result_problem(result)
        except Unchecked as exc:
            logger.warning(
                "MCP server %r: a result of tool %r was not checked against its output schema: %s",
                self.name,
                known.name[:100],
                exc,
            )
            return
        if problem is not None:
            raise MCPProtocolError(
                f"the tool {known.name!r} of the MCP server {self.name!r} ran, but its result "
                f"does not match its own output schema: {self._redact(problem)}"
            )

    async def _list(self) -> list[Any]:
        """Every page of ``tools/list``, with bounds a hostile server cannot get around."""
        found: list[Any] = []
        cursor: str | None = None
        seen: set[str] = set()
        for _ in range(_MAX_PAGES):
            params = {} if cursor is None else {"cursor": cursor}
            response = await self._request(
                "tools/list", params, timeout_s=self._request_timeout_s, safe=True
            )
            result = self._result(response, "tools/list")
            page = result.get("tools")
            if not isinstance(page, list):
                raise MCPProtocolError(
                    f"the MCP server {self.name!r} sent a tools/list result without a list of tools"
                )
            found.extend(page)
            if len(found) > self._max_tools:
                raise MCPProtocolError(
                    f"the MCP server {self.name!r} lists more than {self._max_tools} tools; "
                    "raise max_tools if that is expected"
                )
            cursor = result.get("nextCursor")
            if cursor is None or cursor == "":
                return found
            if not isinstance(cursor, str):
                raise MCPProtocolError(
                    f"the MCP server {self.name!r} sent a nextCursor that is not a string"
                )
            if cursor in seen:
                raise MCPProtocolError(
                    f"the MCP server {self.name!r} sent the same cursor twice; its tool list "
                    "would never end"
                )
            seen.add(cursor)
        raise MCPProtocolError(
            f"the tool list of the MCP server {self.name!r} did not end after {_MAX_PAGES} pages"
        )

    def _read(self, raw_tools: list[Any]) -> tuple[list[Definition], dict[str, str]]:
        definitions: list[Definition] = []
        rejected: dict[str, str] = {}
        seen: set[str] = set()
        http = isinstance(self.transport, StreamableHTTP)
        for index, raw in enumerate(raw_tools):
            name = raw.get("name") if isinstance(raw, dict) else None
            label = clean_text(name) if isinstance(name, str) and name else f"#{index}"
            try:
                definition = read_definition(
                    raw,
                    server=self.name,
                    http=http,
                    max_description_chars=self._max_description_chars,
                    max_schema_chars=self._max_schema_chars,
                    check_schemas=self._check_schemas,
                )
                if definition.name in seen:
                    raise Rejected(
                        "the server lists two tools with this name; the first one is used"
                    )
            except Rejected as reason:
                rejected[label] = str(reason)
                logger.warning(
                    "MCP server %r: left out tool %r: %s", self.name, label[:100], reason
                )
                continue
            seen.add(definition.name)
            definitions.append(definition)
        return definitions, rejected

    def _check_names(self, offered: set[str], rejected: Mapping[str, str]) -> None:
        for label, names in (
            ("include", self._include or ()),
            ("exclude", self._exclude),
            ("policies", self._policies),
            ("rename", self._rename),
        ):
            missing = sorted(set(names) - offered - set(rejected))
            if missing:
                raise ConfigError(
                    f"{label} names {missing}, but the MCP server {self.name!r} has no tool by "
                    f"that name. It offers: {sorted(offered)}"
                )
        for name in sorted(self._include or ()):
            # A name listed twice is rejected once and used once: including it is fine.
            if name in rejected and name not in offered:
                raise ConfigError(
                    f"include names {name!r}, which had to be left out: {rejected[name]}"
                )

    def _name_for(self, mcp_name: str) -> str:
        """The name the model sees."""
        return self._rename.get(mcp_name) or tool_name(self.name, mcp_name)

    def _adapt(self, definition: Definition, offered: Mapping[str, str] | None = None) -> MCPTool:
        """``offered``: every tool the server offers now (``Outside.offered``)."""
        try:
            policy = self._policies.get(definition.name, ToolPolicy()).over(self._policy)
        except ConfigError as exc:
            raise ConfigError(f"MCP tool {definition.name!r}: {exc}") from None
        side_effect, requires_approval, idempotent = resolve_flags(
            definition.annotations, trusted=self.trusted, policy=policy
        )
        if definition.refused is not None:  # no call is made: nothing to approve or to track
            side_effect = requires_approval = idempotent = False
        shown_to_the_model = dataclasses.replace(
            definition,
            description=self._own.text(definition.description),
            schema=self._own.value(definition.schema),
        )
        return MCPTool(
            self,
            shown_to_the_model,
            name=self._name_for(definition.name),
            side_effect=side_effect,
            requires_approval=requires_approval,
            idempotent=idempotent,
            key_valid_s=policy.key_valid_s or DEFAULT_KEY_VALID_S,
            errors_are_final=policy.errors_are_final is True,
            timeout_s=policy.timeout_s or self._call_timeout_s,
            max_output_chars=self._max_output_chars,
            offered=offered,
        )

    async def _call(
        self,
        name: str,
        arguments: dict[str, Any],
        *,
        meta: Mapping[str, Any] | None,
        headers: Mapping[str, str],
        timeout_s: float | None,
        fingerprint: str | None,
    ) -> CallResult:
        """One ``tools/call``. Never sent twice once it may have left (``safe=False``). With
        ``pins``, ``ToolChanged`` when the tool no longer has this fingerprint."""
        params: dict[str, Any] = {"name": name, "arguments": arguments}
        if meta:
            params["_meta"] = dict(meta)
        pin = None if self._pins is None or fingerprint is None else (name, fingerprint)
        response = await self._request(
            "tools/call",
            params,
            timeout_s=timeout_s,
            safe=False,
            headers=headers,
            pin=pin,
        )
        return _call_result(self._result(response, f"tools/call {name!r}"))

    # ---- requests ----------------------------------------------------------------------

    async def _request(
        self,
        method: str,
        params: dict[str, Any],
        *,
        timeout_s: float | None,
        safe: bool,
        headers: Mapping[str, str] | None = None,
        pin: tuple[str, str] | None = None,
    ) -> jsonrpc.Message:
        """Send one request; return the response message. Tries again, with a new id each
        time, only what is safe to repeat (see the module docstring). ``pin``: see
        ``_connection_for``, which looks at it before each try."""
        try:
            async with asyncio.timeout(timeout_s) as scope:
                attempt = looks = 0
                renewed = False
                while True:
                    try:
                        conn = await _before_sending(self._connection_for(pin))
                        message = self._message(method, params)
                        if pin is None or isinstance(conn, StdioConnection):
                            return await conn.request(message, headers)
                        return await conn.request(message, headers, self._as_it_is_now(conn))
                    except NoLongerRight:  # while its auth ran: compare the pin again
                        looks += 1
                        if looks == _MAX_LOOKS:
                            why = "they change each time a call is about to be sent"
                            raise self._pins_not_checked(why) from None
                    except SessionExpired as expired:  # 404: the server did not take it
                        if renewed:
                            raise MCPConnectionError(
                                f"the MCP server {self.name!r} ended the session again at once",
                                sent=False,
                                retryable=False,
                            ) from None
                        renewed = True
                        await _before_sending(self._renew_session(conn, expired.session))
                    except MCPConnectionError as exc:
                        if (
                            not exc.retryable
                            or (exc.sent and not safe)
                            or attempt >= self._max_retries
                        ):
                            raise
                        await asyncio.sleep(self._backoff(attempt, exc.retry_after))
                        attempt += 1
        except TimeoutError:
            if not scope.expired():
                raise
            raise MCPTimeoutError(
                f"the MCP server {self.name!r} did not answer {method} within {timeout_s:g} seconds"
            ) from None

    async def _exchange(
        self,
        conn: Connection,
        method: str,
        params: dict[str, Any],
        *,
        timeout_s: float,
        envelope: str | None,
    ) -> jsonrpc.Message:
        """One request on a given connection, for the handshake: no retries."""
        message = self._message(method, params, envelope=envelope)
        try:
            async with asyncio.timeout(timeout_s) as scope:
                return await conn.request(message)
        except TimeoutError:
            if not scope.expired():
                raise
            raise MCPTimeoutError(
                f"the MCP server {self.name!r} did not answer {method} within {timeout_s:g} seconds"
            ) from None

    def _message(
        self, method: str, params: dict[str, Any], *, envelope: Any = _NO_OVERRIDE
    ) -> jsonrpc.Message:
        """A request with a new id. Modern requests carry the version, the client and its
        capabilities in ``_meta``; ``envelope`` overrides the version (None: no envelope)."""
        if envelope is _NO_OVERRIDE:
            envelope = self._version if self._era == "modern" else None
        if envelope is not None:
            meta = params.get("_meta")
            params = {
                **params,
                "_meta": {**(meta if isinstance(meta, dict) else {}), **_envelope(envelope)},
            }
        return jsonrpc.request(next(self._ids), method, params)

    def _result(self, response: jsonrpc.Message, what: str) -> dict[str, Any]:
        """The result of a response, or the error that says why there is none."""
        if "error" in response:
            raise self._remote(f"{what} failed", response)
        result = response.get("result")
        if not isinstance(result, dict):
            raise MCPProtocolError(
                f"the MCP server {self.name!r} sent a result for {what} that is not an object"
            )
        result_type = result.get("resultType", "complete")  # absent before 2026-07-28
        if result_type == "input_required":
            raise MCPRemoteError(
                f"the MCP server {self.name!r} asked for more input to finish {what} (elicitation, "
                "sampling or roots), which meshloop does not offer, so it did not finish",
                code=None,
                # Not refused: a server may do a first step, keep it in requestState and then
                # ask. The model would call again from the start.
            )
        if result_type != "complete":
            raise MCPProtocolError(
                f"the MCP server {self.name!r} sent an unknown resultType for {what}"
            )
        return result

    def _remote(self, what: str, response: jsonrpc.Message) -> MCPRemoteError:
        error = response["error"]
        text = self._redact(clean_text(error.get("message", "")))[:_MESSAGE_CHARS]
        code = error.get("code")
        return MCPRemoteError(
            f"{what}: {text} (code {code})",
            code=code if isinstance(code, int) else None,
            data=error.get("data"),
            refused=jsonrpc.is_refusal(response),
        )

    def _without_credentials(self, result: CallResult) -> CallResult:
        return dataclasses.replace(
            result,
            content=tuple(self._own.value(result.content)),
            structured_content=self._own.value(result.structured_content),
        )

    def _redact(self, text: str) -> str:
        for secret in sorted({*self._secrets, *self._auth_secrets}, key=len, reverse=True):
            text = text.replace(secret, "***")
        return self._own.text(text)

    def _learn_secrets(self, secrets: Iterable[str], credentials: Iterable[str]) -> None:
        """What ``StreamableHTTP(auth=...)`` put on a request: every word of it, for errors, and
        the credentials alone, for results. The latest are kept: a refreshed token replaces the
        old one, and a signature is new each time."""
        _keep_latest(self._auth_secrets, secrets)
        before = set(self._auth_credentials)
        _keep_latest(self._auth_credentials, credentials)
        if before != set(self._auth_credentials):
            self._own = Mask([*self.transport.credentials(), *self._auth_credentials])

    def _backoff(self, attempt: int, retry_after: float | None) -> float:
        if retry_after is not None:
            return min(retry_after, _MAX_RETRY_WAIT_S)
        return self._rng.uniform(0, min(_MAX_RETRY_WAIT_S, self._backoff_s * 2**attempt))

    # ---- the connection ----------------------------------------------------------------

    async def _connection(self) -> Connection:
        """The live connection: opened on first use, started again after it died."""
        loop = asyncio.get_running_loop()
        if self._loop is None:
            self._loop = loop
        elif self._loop is not loop:
            raise MCPConnectionError(
                f"MCPClient {self.name!r} was connected on another event loop. Use it on one "
                "loop (await agent.arun(...) inside `async with client:`), or make one per loop.",
                sent=False,
                retryable=False,
            )
        conn = self._conn
        if conn is not None and not conn.closed:
            return conn
        async with self._open_lock:
            if self._closed:
                raise self._closed_error()
            conn = self._conn
            if conn is not None and not conn.closed:
                return conn
            if conn is not None:  # it died: stop what is left of it
                await conn.close()
                if isinstance(conn, StdioConnection):
                    self._stderr = conn.stderr.text()
                self._conn = None
            if isinstance(self.transport, Stdio) and self._starts > 0:
                # Every start after the first is a restart, failed starts included, so a
                # server that cannot come up is not started again on every call.
                if self._restarts >= self._max_restarts:
                    raise MCPConnectionError(
                        f"the MCP server {self.name!r} was started {self._starts} times and "
                        "stopped each time; it is not started again",
                        sent=False,
                        retryable=False,
                    )
                self._restarts += 1
            self._starts += 1
            conn = await self._open()  # raises if close() ran meanwhile
            self._conn = conn
            return conn

    async def _start(self) -> Connection:
        if isinstance(self.transport, Stdio):
            conn: Connection = await StdioConnection.start(
                self.transport, self._on_message, self.name
            )
            return conn
        return HTTPConnection(
            self.transport, self._on_message, self.name, self._redact, self._learn_secrets
        )

    async def _open(self) -> Connection:
        """Start a connection and agree on a version. A stdio server that dies of the probe
        is started once more and spoken to as legacy, as the era is then known. ``close()``
        may run meanwhile: then the new connection is closed and nothing more is started."""
        for _ in range(2):
            if self._closed:
                break
            conn = await self._start()
            self._opening = conn
            try:
                if self._closed:  # close() ran while the process was starting
                    raise self._closed_error()
                await self._negotiate(conn)
            except _ProbeKilledServer:
                await self._close_quietly(conn)
                if not self._closed:
                    self._era = "legacy"
                continue
            except BaseException:
                await self._close_quietly(conn)
                if self._closed:
                    raise self._closed_error() from None
                raise
            finally:
                self._opening = None
            if self._closed:
                await self._close_quietly(conn)
                break
            return conn
        if self._closed:
            raise self._closed_error()
        raise MCPConnectionError(
            f"the MCP server {self.name!r} exits on start", sent=False, retryable=False
        )

    def _closed_error(self) -> MCPConnectionError:
        return MCPConnectionError(f"MCPClient {self.name!r} is closed", sent=False, retryable=False)

    async def _close_quietly(self, conn: Connection) -> None:
        with contextlib.suppress(Exception):
            await conn.close()
        if isinstance(conn, StdioConnection):  # after close: the reader has drained stderr
            self._stderr = conn.stderr.text()

    async def _negotiate(self, conn: Connection) -> None:
        """Find the server's era and a version both sides speak (see the module docstring)."""
        if self._era == "legacy" or not self._modern:
            await self._initialize(conn)
            return
        version = self._modern[0]
        for attempt in range(2):
            try:
                response = await self._discover(conn, version)
            except MCPTimeoutError:
                if isinstance(conn, HTTPConnection) or not self._legacy:
                    raise
                await self._initialize(conn)  # silence on stdio: a legacy server
                return
            except MCPConnectionError as exc:
                # Exiting at the probe is legacy evidence, unless the era is known already:
                # then a server known to be modern merely died.
                if (
                    isinstance(conn, StdioConnection)
                    and exc.sent
                    and self._legacy
                    and not self._era
                ):
                    raise _ProbeKilledServer() from None
                if isinstance(conn, HTTPConnection) and _legacy_http_refusal(exc) and self._legacy:
                    await self._initialize(conn)
                    return
                raise
            except MCPProtocolError:
                if not self._legacy:
                    raise
                await self._initialize(conn)  # an answer that is no modern evidence
                return
            if "error" in response:
                error = response["error"]
                if error.get("code") == jsonrpc.UNSUPPORTED_PROTOCOL_VERSION:
                    supported = _supported(error.get("data"))
                    mutual = [v for v in self._modern if v in (supported or ())]
                    if mutual and attempt == 0 and mutual[0] != version:
                        version = mutual[0]
                        continue
                    if supported is not None and not any(v in self._legacy for v in supported):
                        raise self._incompatible(supported)
                if not self._legacy:
                    raise self._remote("server/discover failed", response)
                await self._initialize(conn)  # any other error: a legacy server
                return
            result = response.get("result")
            offered = _discovered_versions(result)
            mutual = [v for v in self._modern if v in offered]
            if mutual and isinstance(result, dict):
                self._adopt(conn, mutual[0], result)
                return
            if not self._legacy:
                raise self._incompatible(offered)
            await self._initialize(conn)  # discover answered, but no modern version we share
            return
        raise AssertionError("unreachable: the loop returns or raises")

    async def _discover(self, conn: Connection, version: str) -> jsonrpc.Message:
        if isinstance(conn, HTTPConnection):
            conn.era, conn.version, conn.session_id = "modern", version, None
        return await self._exchange(
            conn, "server/discover", {}, timeout_s=self._probe_timeout_s, envelope=version
        )

    def _adopt(self, conn: Connection, version: str, result: dict[str, Any]) -> None:
        self._era, self._version = "modern", version
        self._take_server_facts(result, _object(_object(result.get("_meta")).get(_SERVER_INFO)))
        if isinstance(conn, HTTPConnection):
            conn.era, conn.version = "modern", version
        tools = _object(self.capabilities.get("tools"))
        if isinstance(conn, StdioConnection) and tools.get("listChanged") is True:
            # A listen request has no response until it ends; its notifications carry its id.
            self._listen_id = next(self._ids)
            params = {"notifications": {"toolsListChanged": True}, "_meta": _envelope(version)}
            with contextlib.suppress(MCPError):
                conn.send(jsonrpc.request(self._listen_id, "subscriptions/listen", params))

    async def _initialize(self, conn: Connection, *, renew: bool = False) -> None:
        """The legacy handshake: ``initialize``, then ``notifications/initialized``.

        ``renew``: a new HTTP session for a connection already in use. The old session id
        and version stay in place until the new ones arrive, so requests sent meanwhile
        still carry them (and are renewed in turn if the server refuses them).
        """
        if not self._legacy:
            raise MCPProtocolError(
                f"the MCP server {self.name!r} does not speak a modern protocol version, and "
                "versions= allows no legacy one"
            )
        if isinstance(conn, HTTPConnection) and not renew:
            stray = conn.take_probe_session()
            conn.era, conn.version, conn.session_id = "legacy", None, None
            if stray is not None:  # the server opened a session for the probe: end it first
                await conn.drop_session(stray)
        params = {
            "protocolVersion": self._legacy[0],
            "capabilities": {},
            "clientInfo": _client_info(),
        }
        response = await self._exchange(
            conn, "initialize", params, timeout_s=self._request_timeout_s, envelope=None
        )
        if "error" in response:
            error = response["error"]
            supported = _supported(error.get("data"))
            mutual = [v for v in self._modern if v in (supported or ())]
            if error.get("code") == jsonrpc.UNSUPPORTED_PROTOCOL_VERSION and mutual and not renew:
                # Modern after all: a slow server took the probe after it timed out here.
                answer = await self._discover(conn, mutual[0])
                result = answer.get("result")
                if (
                    "error" not in answer
                    and isinstance(result, dict)
                    and mutual[0] in _discovered_versions(result)
                ):
                    self._adopt(conn, mutual[0], result)
                    return
            raise self._remote("initialize failed", response)
        result = response.get("result")
        if not isinstance(result, dict):
            raise MCPProtocolError(
                f"the MCP server {self.name!r} sent an initialize result that is not an object"
            )
        version = result.get("protocolVersion")
        if version not in self._legacy:
            raise MCPProtocolError(
                f"the MCP server {self.name!r} chose protocol version "
                f"{self._redact(clean_text(str(version)))[:40]!r}; this client speaks "
                f"{list(self._legacy)}"
            )
        self._era, self._version = "legacy", version
        self._take_server_facts(result, _object(result.get("serverInfo")))
        if isinstance(conn, HTTPConnection):
            conn.version = version
        await self._notify(conn, "notifications/initialized")

    async def _notify(self, conn: Connection, method: str) -> None:
        """A notification of the handshake, bounded by ``request_timeout_s`` like a request:
        a server that never accepts it must not hold ``connect()`` (and the lock every other
        request waits on)."""
        timeout_s = self._request_timeout_s
        try:
            async with asyncio.timeout(timeout_s) as scope:
                await conn.notify(jsonrpc.notification(method))
        except TimeoutError:
            if not scope.expired():
                raise
            raise MCPTimeoutError(
                f"the MCP server {self.name!r} did not accept {method} within {timeout_s:g} seconds"
            ) from None

    async def _renew_session(self, conn: Connection, expired: int) -> None:
        """A legacy HTTP session ended (404): start a new one, unless a request that failed
        at the same time already did (``expired`` is no longer the last one opened)."""
        async with self._open_lock:
            if isinstance(conn, HTTPConnection) and conn.sessions == expired:
                await self._initialize(conn, renew=True)

    def _take_server_facts(self, result: dict[str, Any], server_info: dict[str, Any]) -> None:
        self.capabilities = MappingProxyType(_object(result.get("capabilities")))
        self.server_info = MappingProxyType(server_info)
        instructions = result.get("instructions")
        self.instructions = (
            self._own.text(clean_text(instructions)) if isinstance(instructions, str) else None
        )

    def _incompatible(self, supported: Sequence[str]) -> MCPProtocolError:
        theirs = [self._redact(clean_text(str(v)))[:40] for v in list(supported)[:10]]
        return MCPProtocolError(
            f"the MCP server {self.name!r} speaks protocol versions {theirs}, and this client "
            f"speaks {list(self._modern + self._legacy)}: none in common"
        )

    def _on_message(self, message: jsonrpc.Message) -> jsonrpc.Message | None:
        """A request or notification from the server. Unsupported requests get an error,
        so the server never waits for an answer that will not come."""
        method = message.get("method")
        if jsonrpc.kind(message) == "request":
            if method == "ping" and self._era != "modern":
                return jsonrpc.result_response(message["id"], {})
            return jsonrpc.error_response(
                message["id"], jsonrpc.METHOD_NOT_FOUND, f"this client does not support {method}"
            )
        if method == "notifications/tools/list_changed":
            self._tools_changed = True
            self._changes += 1
        return None


def _session_of(conn: Connection | None) -> _Session:
    return conn, conn.sessions if isinstance(conn, HTTPConnection) else 0


async def _before_sending(work: Awaitable[T]) -> T:
    """Await what a request needs before it can be sent: a connection, a handshake, a new
    session. Any failure there means the request itself never left, so it is reported as
    ``MCPConnectionError(sent=False)`` with the original message, even when the handshake's
    own request was lost. A side-effecting call then reads as "not made", not "unknown"."""
    try:
        return await work
    except MCPConnectionError as exc:
        if not exc.sent:
            raise
        raise MCPConnectionError(
            str(exc),
            sent=False,
            retryable=exc.retryable,
            status=exc.status,
            retry_after=exc.retry_after,
        ) from None
    except MCPError as exc:  # the handshake was refused, timed out, or could not be read
        raise MCPConnectionError(str(exc), sent=False, retryable=False) from None


def _names(values: Iterable[str], label: str) -> list[str]:
    names = list([values] if isinstance(values, str) else values)
    if not all(isinstance(n, str) and n for n in names):
        raise ConfigError(f"{label} must be a list of tool names")
    return names


def _checked_versions(versions: Sequence[str]) -> tuple[tuple[str, ...], tuple[str, ...]]:
    chosen = [versions] if isinstance(versions, str) else list(versions)
    unknown = [v for v in chosen if v not in SUPPORTED_VERSIONS]
    if not chosen or unknown:
        got = "[" + ", ".join(shown(v) for v in chosen) + "]"
        raise ConfigError(f"versions must be some of {list(SUPPORTED_VERSIONS)}; got {got}")
    modern = tuple(v for v in MODERN_VERSIONS if v in chosen)
    legacy = tuple(v for v in LEGACY_VERSIONS if v in chosen)
    return modern, legacy


def _keep_latest(kept: deque[str], values: Iterable[str]) -> None:
    """Add ``values`` to a deque with a limit. One that is in it already is the latest again."""
    for value in values:
        if value in kept:
            kept.remove(value)
        kept.append(value)


def _client_info() -> dict[str, str]:
    from .. import __version__  # here, not at import time: meshloop may still be loading

    return {"name": "meshloop", "version": __version__}


def _envelope(version: str) -> dict[str, Any]:
    """The ``_meta`` every modern request carries. The client offers no optional
    capability (no sampling, elicitation or roots), so a server must not ask for one."""
    return {_PROTOCOL_VERSION: version, _CLIENT_INFO: _client_info(), _CLIENT_CAPABILITIES: {}}


def _object(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _supported(data: Any) -> list[str] | None:
    """The ``supported`` list of an UnsupportedProtocolVersionError, if it has one."""
    supported = data.get("supported") if isinstance(data, dict) else None
    if isinstance(supported, list) and all(isinstance(v, str) for v in supported):
        return supported
    return None


def _discovered_versions(result: Any) -> list[str]:
    versions = result.get("supportedVersions") if isinstance(result, dict) else None
    if isinstance(versions, list):
        return [v for v in versions if isinstance(v, str)]
    return []


def _legacy_http_refusal(exc: MCPConnectionError) -> bool:
    """An HTTP answer to the probe that means "not a modern server": 400, 404 or 405 with
    no modern JSON-RPC error in the body. Credentials and outages are not era evidence."""
    return exc.status in (400, 404, 405, 406, 415)


def _call_result(result: dict[str, Any]) -> CallResult:
    content = result.get("content")
    if content is None:
        content = []
    if not isinstance(content, list):
        raise MCPProtocolError("the tool result's content is not a list")
    is_error = result.get("isError", False)
    if is_error is None:
        is_error = False
    if not isinstance(is_error, bool):
        raise MCPProtocolError(
            "the tool result's isError is not true or false, so success is unclear"
        )
    return CallResult(
        content=tuple(content),
        structured_content=result.get("structuredContent"),
        has_structured_content="structuredContent" in result,
        is_error=is_error,
    )


def _with_detail(exc: MCPError, detail: str) -> MCPError:
    """``exc`` again, of the same type and with the same facts, its message extended."""
    message = f"{exc}{detail}"
    if isinstance(exc, MCPConnectionError):
        return MCPConnectionError(
            message,
            sent=exc.sent,
            retryable=exc.retryable,
            status=exc.status,
            retry_after=exc.retry_after,
        )
    if isinstance(exc, MCPRemoteError):
        return MCPRemoteError(message, code=exc.code, data=exc.data, refused=exc.refused)
    return type(exc)(message)
