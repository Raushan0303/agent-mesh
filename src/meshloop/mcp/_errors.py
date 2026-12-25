"""The errors the MCP client raises. Each one is a ``MeshloopError``.

They are defined in ``meshloop.errors``, with every other meshloop error, and imported from
``meshloop.mcp``; ``meshloop`` itself does not export them. They reach you only from
``MCPClient`` methods you call yourself (``connect``, ``tools``, ``call_tool``, ``ping``).
A tool call that an agent makes never raises one: it becomes a tool result the model can
read, or an unknown outcome the run pauses on.
"""

from __future__ import annotations

from ..errors import (
    MCPConnectionError,
    MCPError,
    MCPProtocolError,
    MCPRemoteError,
    MCPTimeoutError,
)

__all__ = [
    "MCPConnectionError",
    "MCPError",
    "MCPProtocolError",
    "MCPRemoteError",
    "MCPTimeoutError",
]
