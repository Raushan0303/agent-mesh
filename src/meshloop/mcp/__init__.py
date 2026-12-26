"""Use the tools of any MCP server as meshloop tools.

    from meshloop import Agent
    from meshloop.mcp import MCPClient, Stdio, StreamableHTTP, ToolPolicy

    files = MCPClient("files", Stdio("npx", "-y", "@modelcontextprotocol/server-filesystem", "."))
    search = MCPClient(
        "search",
        StreamableHTTP("https://example.com/mcp", headers={"Authorization": f"Bearer {key}"}),
        policies={"delete_index": ToolPolicy(requires_approval=True)},
    )
    async with files, search:
        tools = [*await files.tools(), *await search.tools()]
        agent = Agent("groq/llama-3.3-70b-versatile", tools=tools)
        result = await agent.arun("Summarise the notes in this folder")

What holds:

* Each MCP tool is a meshloop ``Tool`` (``MCPTool``): its JSON schema is the server's
  ``inputSchema``, and its name is ``<server>__<tool>``, within ``^[a-zA-Z0-9_-]{1,64}$``.
  Two tools that would share a name are a ``ConfigError``.
* A call runs through the agent's usual path: approval, timeout, output cap, and the crash
  rules. A side-effecting call whose connection dies mid-call reports an unknown outcome,
  and the run pauses (``outcome_unknown``) instead of repeating it.
* Annotations from the server are hints from a party that may be untrusted, so they count
  only with ``trusted=True``. A tool has side effects unless ``readOnlyHint`` is true; a
  destructive one (the default) needs approval. ``ToolPolicy`` overrides.
* A call's arguments are checked against the tool's ``inputSchema`` before it is sent, and a
  structured result against its ``outputSchema``: a mismatch is an error the model reads.
* ``MCPClient(pins=...)`` refuses a tool that changed since a person read it, and
  ``StreamableHTTP(auth=...)`` takes an ``httpx.Auth`` for a token that is refreshed.
* Both eras of MCP: 2026-07-28 (stateless, ``server/discover``) and 2024-11-05 to
  2025-11-25 (``initialize``), over stdio and Streamable HTTP. The legacy HTTP+SSE
  transport (2024-11-05) is not supported.
* Secrets stay out of logs, errors and ``repr``: env values, header values, and URL paths.

ADR 0002 (``adr/0002-mcp-client.md``) explains the choices and their limits.
"""

from ._client import LEGACY_VERSIONS, MODERN_VERSIONS, SUPPORTED_VERSIONS, MCPClient
from ._errors import (
    MCPConnectionError,
    MCPError,
    MCPProtocolError,
    MCPRemoteError,
    MCPTimeoutError,
)
from ._http import StreamableHTTP
from ._stdio import DEFAULT_INHERITED_ENV, Stdio
from ._tools import IDEMPOTENCY_META_KEY, CallResult, MCPTool, ToolPolicy

__all__ = [
    "DEFAULT_INHERITED_ENV",
    "IDEMPOTENCY_META_KEY",
    "LEGACY_VERSIONS",
    "MODERN_VERSIONS",
    "SUPPORTED_VERSIONS",
    "CallResult",
    "MCPClient",
    "MCPConnectionError",
    "MCPError",
    "MCPProtocolError",
    "MCPRemoteError",
    "MCPTimeoutError",
    "MCPTool",
    "Stdio",
    "StreamableHTTP",
    "ToolPolicy",
]
