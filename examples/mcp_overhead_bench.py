"""What meshloop adds to one tool call, in this process and over MCP, on this machine.

    python examples/mcp_overhead_bench.py                         # the defaults, seconds
    python examples/mcp_overhead_bench.py --rounds 9 --calls 2000

One lookup in a dict stands for the tool, so the time is all overhead: parsing and checking
the arguments, the deadline, turning the result into text, and for MCP the two JSON-RPC
messages through the pipes of a child process (``tiny_mcp_server.py``). Every call goes through
``Toolbox.run``, one after another, as an agent makes it; the model and the log are not in it.

* ``async @tool``: an async function in this process.
* ``sync @tool``: a plain function, which runs on a thread of the tools' own pool.
* ``MCP, stdio``: the same lookup in the server, with the schema checks (the default).
* ``MCP, stdio, no checks``: with ``check_schemas=False``.
* ``the two checks alone``: the arguments and the result of that call against the tool's
  schemas, and nothing else. The two rows above differ by this much and by the noise of a pipe.

Each round measures every kind once, in turn, so a slow moment of the machine touches them
all. The table gives the median of the rounds' medians, the lowest and highest of them (the
spread), and the median of the rounds' 95th percentiles.
"""

from __future__ import annotations

import argparse
import asyncio
import os
import platform
import statistics
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

from meshloop import Tool, Toolbox, ToolCall, ToolContext, tool
from meshloop.mcp import MCPClient, MCPTool, Stdio, ToolPolicy
from meshloop.mcp._schema import Schema  # not public: only to time the checks by themselves

STOCK = {"usb-c cable": 112, "desk lamp": 4}
WARM_UP = 50


@tool
async def stock_async(item: str) -> dict[str, int]:
    """How many of an item are in stock."""
    return {"count": STOCK.get(item, 0)}


@tool
def stock_sync(item: str) -> dict[str, int]:
    """How many of an item are in stock."""
    return {"count": STOCK.get(item, 0)}


@dataclass
class Row:
    label: str
    tool: Tool | None  # None: the row is measured by checks_alone
    p50: list[float] = field(default_factory=list)  # microseconds, one per round
    p95: list[float] = field(default_factory=list)


async def one_round(row: Row, calls: int) -> None:
    assert row.tool is not None
    toolbox = Toolbox([row.tool])
    call = ToolCall(id="c1", name=row.tool.name, arguments='{"item": "desk lamp"}')
    ctx = ToolContext(run_id="bench", call_id="c1", turn=1, idempotency_key="k")
    times = []
    for index in range(WARM_UP + calls):
        start = time.perf_counter()
        outcome = await toolbox.run(call, ctx)
        took = time.perf_counter() - start
        if outcome.output != '{"count": 4}':
            raise SystemExit(f"{row.label}: unexpected result {outcome.output!r}")
        if index >= WARM_UP:
            times.append(took * 1e6)
    keep(row, times)


def checks_alone(row: Row, tool: MCPTool, calls: int) -> None:
    arguments = Schema(tool.as_sent["inputSchema"])
    result = Schema(tool.as_sent["outputSchema"])
    times = []
    for index in range(WARM_UP + calls):
        start = time.perf_counter()
        found = arguments.problems({"item": "desk lamp"}, "") or result.problems({"count": 4}, "")
        took = time.perf_counter() - start
        if found is not None:
            raise SystemExit(f"{row.label}: unexpected problem {found}")
        if index >= WARM_UP:
            times.append(took * 1e6)
    keep(row, times)


def keep(row: Row, times: list[float]) -> None:
    row.p50.append(statistics.median(times))
    row.p95.append(statistics.quantiles(times, n=20)[-1])


async def measure(rounds: int, calls: int) -> list[Row]:
    server = Stdio(sys.executable, str(Path(__file__).with_name("tiny_mcp_server.py")))
    policy = ToolPolicy(read_only=True)
    checked = MCPClient("shop", server, policy=policy)
    unchecked = MCPClient("shop", server, policy=policy, check_schemas=False)
    async with checked, unchecked:
        found = [
            next(t for t in await client.tools() if t.mcp_name == "stock")
            for client in (checked, unchecked)
        ]
        rows = [
            Row("async @tool", stock_async),
            Row("sync @tool", stock_sync),
            Row("MCP, stdio", found[0]),
            Row("MCP, stdio, no checks", found[1]),
        ]
        checks = Row("the two checks alone", None)
        for _ in range(rounds):
            for row in rows:
                await one_round(row, calls)
            checks_alone(checks, found[0], calls)
    return [*rows, checks]


def report(rows: list[Row], rounds: int, calls: int) -> str:
    load = f", load average {os.getloadavg()[0]:.1f}" if hasattr(os, "getloadavg") else ""
    lines = [
        f"Python {platform.python_version()}, {platform.system()} {platform.machine()}, "
        f"{os.cpu_count()} CPUs{load}",
        f"{rounds} rounds of {calls} calls each, after {WARM_UP} to warm up; microseconds per call",
        "",
        f"{'tool':<24}{'median':>8}{'lowest':>8}{'highest':>9}{'p95':>8}",
    ]
    for row in rows:
        p50, p95 = statistics.median(row.p50), statistics.median(row.p95)
        lines.append(
            f"{row.label:<24}{p50:>8.0f}{min(row.p50):>8.0f}{max(row.p50):>9.0f}{p95:>8.0f}"
        )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--calls", type=int, default=1000)
    args = parser.parse_args()
    if args.rounds < 1 or args.calls < 2:
        parser.error("--rounds must be 1 or more, and --calls 2 or more")
    rows = asyncio.run(measure(args.rounds, args.calls))
    print(report(rows, args.rounds, args.calls))


if __name__ == "__main__":
    main()
