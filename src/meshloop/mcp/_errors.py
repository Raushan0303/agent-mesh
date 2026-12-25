"""The errors the MCP client raises. Each one is a ``MeshloopError``.

They reach you only from ``MCPClient`` methods you call yourself (``connect``, ``tools``,
``call_tool``, ``ping``). A tool call that an agent makes never raises one: it becomes a tool
result the model can read, or an unknown outcome the run pauses on.
"""

from __future__ import annotations

from typing import Any

from ..errors import MeshloopError


class MCPError(MeshloopError):
    """Talking to an MCP server failed."""


class MCPRemoteError(MCPError):
    """The server answered with an error: a JSON-RPC error, or a result that says the call
    did not complete. The server did answer, so the request did not get lost.

    ``code`` is the JSON-RPC error code, or None when the server gave none. ``data`` is the
    server's extra detail. Both come from the server: treat them as untrusted input.
    """

    def __init__(self, message: str, *, code: int | None, data: Any = None) -> None:
        super().__init__(message)
        self.code = code
        self.data = data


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
