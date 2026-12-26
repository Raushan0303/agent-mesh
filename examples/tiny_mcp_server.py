"""A tiny MCP server over stdio, with the standard library only: a shop with two tools.

    python examples/tiny_mcp_server.py      # speaks JSON-RPC on stdin and stdout

``examples/mcp_agent.py`` and ``examples/mcp_overhead_bench.py`` start it. It exists so that
they run anywhere, with nothing to install: build a real server with the official MCP SDK. It
speaks the ``initialize`` protocol (2025-11-25) and trusts its arguments, as many small servers
do, which is why the client checks them.
"""

from __future__ import annotations

import json
import sys
from typing import Any

STOCK = {"usb-c cable": 112, "desk lamp": 4}

TOOLS: list[dict[str, Any]] = [
    {
        "name": "stock",
        "description": "How many of an item are in stock.",
        "inputSchema": {
            "type": "object",
            "properties": {"item": {"type": "string"}},
            "required": ["item"],
        },
        "outputSchema": {
            "type": "object",
            "properties": {"count": {"type": "integer"}},
            "required": ["count"],
        },
        "annotations": {"readOnlyHint": True},
    },
    {
        "name": "order",
        "description": "Order some of an item.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "item": {"type": "string"},
                "quantity": {"type": "integer", "minimum": 1},
            },
            "required": ["item", "quantity"],
        },
    },
]


def call(name: str, args: dict[str, Any]) -> dict[str, Any]:
    if name == "stock":
        count = {"count": STOCK.get(args["item"], 0)}
        return {
            "content": [{"type": "text", "text": json.dumps(count)}],
            "structuredContent": count,
        }
    STOCK[args["item"]] = STOCK.get(args["item"], 0) - args["quantity"]
    text = f"Ordered {args['quantity']} x {args['item']}."
    return {"content": [{"type": "text", "text": text}]}


def answer(method: str, params: dict[str, Any]) -> dict[str, Any] | None:
    """The result of a request; None for a method this server does not have."""
    if method == "initialize":
        return {
            "protocolVersion": "2025-11-25",
            "capabilities": {"tools": {}},
            "serverInfo": {"name": "tiny-shop", "version": "1.0"},
        }
    if method == "tools/list":
        return {"tools": TOOLS}
    if method == "tools/call":
        return call(params["name"], params.get("arguments") or {})
    return None


def main() -> None:
    for line in sys.stdin:
        message = json.loads(line)
        if "id" not in message:
            continue  # a notification has no answer
        reply: dict[str, Any] = {"jsonrpc": "2.0", "id": message["id"]}
        result = answer(message["method"], message.get("params") or {})
        if result is None:
            reply["error"] = {"code": -32601, "message": "Method not found"}
        else:
            reply["result"] = result
        print(json.dumps(reply), flush=True)


if __name__ == "__main__":
    main()
