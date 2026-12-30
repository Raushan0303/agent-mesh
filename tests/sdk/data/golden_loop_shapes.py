"""Write the golden logs of the shapes ADR 0009 added to schema version 1, one run each:

* golden-v1-shapes-tool-choice-reset.jsonl: run_started.reset_tool_choice is true.
* golden-v1-shapes-context-full.jsonl: limits.max_context_tokens is set, and stops the run.
* golden-v1-shapes-context-window.jsonl: a reply whose finish_reason is "context_window".
* golden-v1-shapes-tool-output-stored.jsonl: a tool_output_stored, and pages read from it.

This script is how the logs were made; it never runs in the tests. A golden log is never
edited or remade on purpose, so it refuses to write over one:

    PYTHONPATH=src python tests/sdk/data/golden_loop_shapes.py tests/sdk/data
"""

from __future__ import annotations

import asyncio
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any

from meshloop import Agent, JsonlJournal, Price, StopReason, tool
from meshloop.context import handle_for
from meshloop.testing import FakeLLM, call, calls, reply
from meshloop.types import Usage

MODEL = "fake"
PRICES = {MODEL: Price(input=1.0, output=2.0)}
USAGE = Usage(input_tokens=100, output_tokens=10)
PREFIX = "golden-v1-shapes-"


@tool
def read_orders(page: int) -> str:
    """Read one page of the orders.

    Args:
        page: the page number.
    """
    return "\n".join(f"order {page}{n:03}: 2 cables, paid" for n in range(100))


@tool(side_effect=True)
def refund(order: int) -> str:
    """Refund an order.

    Args:
        order: its number.
    """
    return f"refunded order {order}"


async def write(folder: Path, name: str, ends: StopReason, llm: FakeLLM, **settings: Any) -> None:
    run_id = PREFIX + name
    target = folder / f"{run_id}.jsonl"
    if target.exists():
        raise SystemExit(f"{target} exists: a golden log is never written again")
    with tempfile.TemporaryDirectory() as scratch:
        journal = JsonlJournal(scratch)
        agent = Agent(
            MODEL,
            provider=llm,
            tools=[read_orders, refund],
            system="You help with orders.",
            journal=journal,
            prices=PRICES,
            max_output_tokens=500,
            **settings,
        )
        result = await agent.arun("Which orders are unpaid?", run_id=run_id)
        assert result.stop_reason is ends, result
        shutil.copyfile(journal.path(run_id), target)


async def main(folder: Path) -> None:
    page = call("read_orders", {"page": 1}, id="c1")
    await write(
        folder,
        "tool-choice-reset",
        StopReason.ANSWER,
        FakeLLM(
            calls(page, usage=USAGE),
            calls(call("refund", {"order": 1001}, id="c2"), usage=USAGE),
            reply("Order 1001 was refunded.", usage=USAGE),
        ),
        tool_choice="required",
    )
    await write(
        folder,
        "context-full",
        StopReason.CONTEXT_FULL,
        FakeLLM(calls(page, usage=USAGE)),
        max_context_tokens=4_000,
    )
    await write(
        folder,
        "context-window",
        StopReason.CONTEXT_FULL,
        FakeLLM(reply("The unpaid orders are", usage=USAGE, finish_reason="context_window")),
    )
    handle = handle_for(PREFIX + "tool-output-stored", "c1")
    await write(
        folder,
        "tool-output-stored",
        StopReason.ANSWER,
        FakeLLM(
            calls(page, usage=USAGE),
            calls(
                call("read_result", {"handle": handle, "offset": 1500, "limit": 500}, id="c2"),
                usage=USAGE,
            ),
            reply("None: all are paid.", usage=USAGE),
        ),
        offload_over_chars=2_500,
    )


if __name__ == "__main__":
    asyncio.run(main(Path(sys.argv[1])))
