"""An agent that uses the tools of an MCP server, from the first look at them to the answer.

    python examples/mcp_agent.py

It needs no network and no key: the server is ``tiny_mcp_server.py``, started over stdio, and
the model is a script (``FakeLLM``). To use a real model, pass its name to ``Agent`` and drop
``provider=``; to use another server, change ``SHOP``.

What it shows, in order:

1. Look at the tools and pin them. A person does this once, and saves the pins: a tool that
   changes later is refused until someone looks again.
2. Run the agent on the pinned tools. The server is not trusted, so its hints count for
   nothing: ``stock`` may run freely because *we* say that it only reads, and ``order`` asks a
   person each time.
3. The model gets an argument's name wrong. The call never leaves: the model reads what is
   wrong, and asks again.
"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

from meshloop import Agent, RunResult, ToolCall, ToolContext
from meshloop.mcp import MCPClient, Stdio, ToolPolicy
from meshloop.testing import FakeLLM, call, calls, reply

SHOP = Stdio(sys.executable, str(Path(__file__).with_name("tiny_mcp_server.py")))


def scripted_model() -> FakeLLM:
    """What a model might do. Its first call has the mistake: the parameter is "item"."""
    return FakeLLM(
        calls(call("shop__stock", {"name": "desk lamp"})),
        calls(call("shop__stock", {"item": "desk lamp"})),
        calls(call("shop__order", {"item": "desk lamp", "quantity": 2})),
        reply("There were 4 desk lamps in stock, and I ordered 2."),
    )


async def look_and_pin() -> dict[str, str]:
    """Each tool's fingerprint. Keep them in a file next to your code, under review."""
    async with MCPClient("shop", SHOP) as shop:
        tools = await shop.tools()
    for tool in tools:
        print(f"{tool.mcp_name}: {tool.description}  [{tool.fingerprint[:19]}...]")
    return {tool.mcp_name: tool.fingerprint for tool in tools}


def approve(tool_call: ToolCall, ctx: ToolContext) -> bool:
    """Stands in for a person, who sees the exact call."""
    print(f"approve {tool_call.name}({tool_call.arguments})? yes")
    return True


async def run(pins: dict[str, str]) -> RunResult:
    shop = MCPClient("shop", SHOP, pins=pins, policies={"stock": ToolPolicy(read_only=True)})
    async with shop:
        agent = Agent(
            "scripted", provider=scripted_model(), tools=await shop.tools(), approve=approve
        )
        return await agent.arun("Order 2 desk lamps if there are enough in stock.")


async def main() -> None:
    pins = await look_and_pin()
    result = await run(pins)
    for message in result.messages:
        if message.role == "tool":
            print(f"the model read: {message.content}")
    print(f"the answer: {result.answer}")


if __name__ == "__main__":
    asyncio.run(main())
