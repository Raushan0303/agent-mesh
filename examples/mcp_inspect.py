"""See what an agent would get from an MCP server, before you give it to one: each tool's
name, its safety flags, and the tools left out, with the reason. Nothing is called.

    python examples/mcp_inspect.py -- npx -y @modelcontextprotocol/server-everything
    python examples/mcp_inspect.py --env GITHUB_TOKEN -- npx -y @modelcontextprotocol/server-github
    python examples/mcp_inspect.py --url https://example.com/mcp --header Authorization=MCP_AUTH
    python examples/mcp_inspect.py -- python tests/sdk/data/mcp_server.py      # offline
    python examples/mcp_inspect.py --save-pins pins.json -- npx -y some-server@1.2.3

``--save-pins FILE`` also prints everything a fingerprint covers, whole and as the server sent
it: the title, the description, both schemas (the model reads what they say of each parameter)
and the hints. Every character outside plain ASCII is printed as an escape, so no text can hide:
there are too many characters that show as nothing to know them all. Then it writes the fingerprints of the tools you just read, for
``MCPClient(pins=json.loads(Path("pins.json").read_text()))``. ``--pins FILE`` shows which
tools changed since. To accept a change, read it and save again.

Secrets never go on the command line, where any user can read them in the process list:
``--env NAME`` copies a variable from your environment into the server's (a stdio server
gets only a short allowlist otherwise), and ``--header NAME=VAR`` sends the header ``NAME``
with the value of the variable ``VAR``.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import textwrap
from pathlib import Path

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
    return f"{rule}\n{'':6}server hints: {visible(str(hints or 'none'))}"


def visible(text: str) -> str:
    """The text with all but plain ASCII as escapes. A server may hide words in characters that
    show as nothing, that look like another one, or that change what a terminal shows next."""
    return "".join(c if " " <= c <= "~" else c.encode("unicode_escape").decode() for c in text)


def whole(tool: MCPTool) -> str:
    """All that the tool's fingerprint covers."""
    text = json.dumps(dict(tool.as_sent), indent=2, ensure_ascii=False)
    return "\n".join(visible(line) for line in text.split("\n"))


async def inspect(server: MCPClient, *, to_pin: bool) -> list[MCPTool]:
    async with server:
        tools = await server.tools()
        info = server.server_info
        who = visible(f"{info.get('name', '?')} {info.get('version', '')}")
        print(f"{who}: protocol {server.protocol_version} ({server.era}), {len(tools)} tools")
        for tool in tools:
            rule = f"refused: {visible(tool.refused)}" if tool.refused else flags(tool)
            print(f"  {tool.name}\n{'':6}{rule}")
            if to_pin:
                print(textwrap.indent(whole(tool), " " * 6))
        for name, reason in server.rejected.items():
            print(f"  left out {visible(repr(name))}: {visible(reason)}")
    return tools


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--name", default="server", help="the tool-name prefix (default: server)")
    parser.add_argument("--url", help="a Streamable HTTP endpoint, instead of a command")
    parser.add_argument("--header", action="append", default=[], metavar="NAME=VAR")
    parser.add_argument("--env", action="append", default=[], metavar="NAME")
    parser.add_argument("--trusted", action="store_true", help="believe the server's annotations")
    pinning = parser.add_mutually_exclusive_group()
    pinning.add_argument("--pins", type=Path, metavar="FILE", help="compare with saved pins")
    pinning.add_argument("--save-pins", type=Path, metavar="FILE", help="pin the tools as shown")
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
    pins = json.loads(args.pins.read_text()) if args.pins else None
    client = MCPClient(args.name, transport, trusted=args.trusted, pins=pins)
    try:
        tools = asyncio.run(inspect(client, to_pin=args.save_pins is not None))
    except MCPError as exc:  # secrets in it are already replaced by ***
        sys.exit(f"error: {exc}")
    if args.save_pins:
        found = {tool.mcp_name: tool.fingerprint for tool in tools}
        args.save_pins.write_text(json.dumps(found, indent=2, sort_keys=True) + "\n")
        print(f"pinned {len(found)} tools in {args.save_pins}")


if __name__ == "__main__":
    main()
