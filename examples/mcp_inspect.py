"""See what an agent would get from an MCP server, before you give it to one: each tool's
name, its safety flags, and the tools left out, with the reason. Nothing is called.

    python examples/mcp_inspect.py -- npx -y @modelcontextprotocol/server-everything
    python examples/mcp_inspect.py --env GITHUB_TOKEN -- npx -y @modelcontextprotocol/server-github
    python examples/mcp_inspect.py --url https://example.com/mcp --header Authorization=MCP_AUTH
    python examples/mcp_inspect.py -- python tests/sdk/data/mcp_server.py      # offline

Secrets never go on the command line, where any user can read them in the process list:
``--env NAME`` copies a variable from your environment into the server's (a stdio server
gets only a short allowlist otherwise), and ``--header NAME=VAR`` sends the header ``NAME``
with the value of the variable ``VAR``.
"""

from __future__ import annotations

import argparse
import asyncio
import os
import sys

from meshloop.mcp import MCPClient, MCPError, MCPTool, Stdio, StreamableHTTP


def flags(tool: MCPTool) -> str:
    """The rules meshloop applies to the tool, and the hints the server sent."""
    if not tool.side_effect:
        rule = "read-only: a cut-off call runs again"
    elif tool.idempotent:
        rule = "side effect, idempotent: a cut-off call runs again with the same key"
    else:
        rule = "side effect: a cut-off call pauses the run"
    if tool.requires_approval:
        rule += "; needs approval"
    hints = {k: v for k, v in tool.annotations.items() if k.endswith("Hint")}
    return f"{rule}\n{'':6}server hints: {hints or 'none'}"


async def inspect(server: MCPClient) -> None:
    async with server:
        tools = await server.tools()
        info = server.server_info
        print(
            f"{info.get('name', '?')} {info.get('version', '')}: protocol "
            f"{server.protocol_version} ({server.era}), {len(tools)} tools"
        )
        for tool in tools:
            print(f"  {tool.name}\n{'':6}{flags(tool)}")
        for name, reason in server.rejected.items():
            print(f"  left out {name!r}: {reason}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--name", default="server", help="the tool-name prefix (default: server)")
    parser.add_argument("--url", help="a Streamable HTTP endpoint, instead of a command")
    parser.add_argument("--header", action="append", default=[], metavar="NAME=VAR")
    parser.add_argument("--env", action="append", default=[], metavar="NAME")
    parser.add_argument("--trusted", action="store_true", help="believe the server's annotations")
    parser.add_argument("command", nargs="*", help="the stdio server to start, after --")
    args = parser.parse_args()

    transport: Stdio | StreamableHTTP
    if args.url:
        headers = {}
        for pair in args.header:
            name, _, variable = pair.partition("=")
            headers[name] = os.environ.get(variable, "")
        transport = StreamableHTTP(args.url, headers=headers)
    elif args.command:
        env = {name: os.environ[name] for name in args.env if name in os.environ}
        transport = Stdio(args.command[0], *args.command[1:], env=env)
    else:
        parser.error("give a command to start (after --) or --url")
    try:
        asyncio.run(inspect(MCPClient(args.name, transport, trusted=args.trusted)))
    except MCPError as exc:  # secrets in it are already replaced by ***
        sys.exit(f"error: {exc}")


if __name__ == "__main__":
    main()
