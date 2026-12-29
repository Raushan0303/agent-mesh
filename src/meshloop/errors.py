"""Exceptions.

The rule: a failure the run can handle becomes a stop reason or a tool error message the
model can read, never an exception. Exceptions are for mistakes in how the SDK is used
(bad configuration, resuming a run with different settings) and for bugs. meshloop.net's
EgressDenied is the exception: a refusal a tool may let out, which the run records as a
tool error.
"""

from __future__ import annotations

from typing import Any


class MeshloopError(Exception):
    """Base class for every error raised by meshloop."""


class ConfigError(MeshloopError, ValueError):
    """The agent, a tool or a provider was set up wrongly. Raised before any model call."""


class ProviderError(MeshloopError):
    """A model call failed. ``retryable`` says whether trying again could help.

    ``lost_attempts`` counts the attempts of this call that sent the request and got no
    usable reply, so may have been billed (a timeout after sending, a dropped connection, a
    5xx from a gateway), the last attempt included. The agent charges each one at the
    call's reservation (ADR 0007). ``status`` is the HTTP status of the failed attempt,
    when it had one; the agent records None in the log for any value that is not a
    three-digit status. ``too_long``: the server refused the request because it does not fit
    the model's window; the agent then compacts, or ends the run with ``context_full``.
    """

    def __init__(
        self,
        message: str,
        *,
        status: int | None = None,
        retryable: bool = False,
        lost_attempts: int = 0,
        too_long: bool = False,
    ):
        super().__init__(message)
        if lost_attempts < 0:
            raise ValueError("lost_attempts cannot be negative")
        self.status = status
        self.retryable = retryable
        self.lost_attempts = lost_attempts
        self.too_long = too_long


class LogError(MeshloopError):
    """The event log cannot be used as it is: a write conflict, a gap, an unknown version,
    a log no run could have written, or a file another writer changed. When the storage
    itself fails, the subclass ``StorageError`` is raised instead; retrying the same append
    is safe then."""


class StorageError(LogError):
    """The journal could not read or write its storage (a full disk, a permission, a lost
    network mount). The ``OSError`` (or ``sqlite3.Error``) is its ``__cause__``. The log
    itself may be fine: trying again once the storage works is safe. Every other
    ``LogError`` means the log cannot be used as it is."""


class RunBusyError(MeshloopError):
    """Another caller is driving this run right now, in this process or in another one that
    holds the run's lock or lease. Wait for it to finish, or read the run with
    ``Agent.get``."""


class FencedError(LogError):
    """The journal refused a write because the caller does not hold the run's lease.

    Either this caller's lease ran out and another caller took the run (with the next
    epoch), or another caller holds the run's lease and this caller has none. Nothing was
    written, and retrying fails the same way: stop driving the run. It goes on under its
    current holder, and ``load`` still reads it.
    """


class ReplayError(MeshloopError):
    """A run was resumed with an agent or input that does not match its log."""


# The MCP client's errors. meshloop.mcp imports them from here, and meshloop itself does
# not export them: they come only from MCPClient methods you call yourself.
class MCPError(MeshloopError):
    """Talking to an MCP server failed."""


class MCPRemoteError(MCPError):
    """The server answered with an error: a JSON-RPC error, or a result that says the call
    did not complete. The server did answer, so the request did not get lost.

    ``code`` is the JSON-RPC error code, or None when the server gave none. ``data`` is the
    server's extra detail. Both come from the server: treat them as untrusted input.
    ``refused`` is True when the answer means that the server did not do what was asked (it
    knows no such method, the arguments are wrong, an HTTP 4xx). False means that it may have:
    an "internal error" can come after the work was done.
    """

    def __init__(
        self, message: str, *, code: int | None, data: Any = None, refused: bool = False
    ) -> None:
        super().__init__(message)
        self.code = code
        self.data = data
        self.refused = refused


class MCPConnectionError(MCPError):
    """The connection failed before an answer came back.

    ``sent`` is True when the request may have reached the server, so what it asked for
    may have happened, or may still happen. False means it surely never left this process.
    ``retryable`` says whether trying again can help (a refused password will not).
    ``status`` is the HTTP status, when there was one.
    """

    def __init__(
        self,
        message: str,
        *,
        sent: bool,
        retryable: bool = True,
        status: int | None = None,
        retry_after: float | None = None,
    ) -> None:
        super().__init__(message)
        self.sent = sent
        self.retryable = retryable
        self.status = status
        self.retry_after = retry_after


class MCPTimeoutError(MCPError):
    """No answer came in time. The request was cancelled, but it may have taken effect."""


class MCPProtocolError(MCPError):
    """The server broke the protocol: a message that is not JSON-RPC, a result of the wrong
    shape, a message over the size limit, or no protocol version both sides speak."""


# meshloop.memory's error. meshloop.memory imports it from here, and meshloop itself does not
# export it: no core module raises it.
class MemoryBackendError(MeshloopError):
    """A memory backend failed to store or search (``meshloop.memory``, ADR 0006).

    The message names the operation and the type of the error, never the error's text: a
    database or model error can quote a connection string or an API key, and this message
    reaches tool results, run logs and application logs. The original exception stays on
    ``__context__`` for local debugging; tracebacks do not print it. Import it from
    ``meshloop.memory``: no core module raises it, so it is not in ``meshloop.__all__``.

    ``cost_usd``: what the call had spent on models before it failed, as in ``Episode``.
    """

    cost_usd: float | None = 0.0


# meshloop.net's error. meshloop.net imports it from here (``from meshloop.net import
# EgressDenied`` keeps working), and meshloop itself does not export it (ADR 0010).
class EgressDenied(MeshloopError):
    """A guarded client (``meshloop.net``) refused to send a request: its URL, its Host
    header, a request extension or an address its host resolves to is outside the client's
    ``EgressPolicy``. Nothing of the refused request was sent.

    ``reason`` names the rule: ``"scheme"``, ``"userinfo"``, ``"host"``, ``"port"``,
    ``"address"``, ``"header"``, ``"extension"`` or ``"socket"``. ``url`` is where the
    request was going, as ``scheme://host:port`` (``host:port`` when a connection was
    refused): never the path or the query, which can hold secrets.
    """

    def __init__(self, message: str, *, reason: str = "", url: str = "") -> None:
        super().__init__(message)
        self.reason = reason
        self.url = url
