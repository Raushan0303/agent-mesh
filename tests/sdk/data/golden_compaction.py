"""Write the golden logs of the shapes ADR 0011 added to schema version 1, one run each:

* golden-v1-shapes-compaction.jsonl: a summary whose first try the provider could not answer
  (the run stopped, and another arun went on), a try whose reply was no summary, and a later
  summary from a provider that reports neither usage nor model, with a refund in its actions.
* golden-v1-shapes-defaults-compaction.jsonl: with no price, so nothing is reserved, and an
  empty summary and a usable one whose usage leaves out every key that has a default.
* golden-v1-shapes-too-long.jsonl: a request the provider refused as too long.

This script is how the logs were made; it never runs in the tests. A golden log is never
edited or remade on purpose, so it refuses to write over one:

    PYTHONPATH=src python tests/sdk/data/golden_compaction.py tests/sdk/data
"""

from __future__ import annotations

import asyncio
import json
import sys
import tempfile
import zlib
from pathlib import Path
from typing import Any

from meshloop import Agent, JsonlJournal, Price, ProviderError, StopReason, tool
from meshloop.context import Compaction
from meshloop.testing import FakeLLM, call, calls, reply
from meshloop.types import AssistantMessage, ModelResponse, Usage

MODEL = "fake"
PRICES = {MODEL: Price(input=1.0, output=2.0)}
USAGE = Usage(input_tokens=1_200, output_tokens=10)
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


def page(number: int) -> ModelResponse:
    return calls(call("read_orders", {"page": number}, id=f"c{number}"), usage=USAGE)


def bare(text: str) -> ModelResponse:
    """A reply, on the second try, from a server that says neither what it used nor which model
    answered."""
    return ModelResponse(message=AssistantMessage(content=text), lost_attempts=1)


def without_defaults(line: bytes) -> bytes:
    """The line as a writer that leaves out a usage's zero counts would have sealed it."""
    raw = json.loads(line)
    del raw["crc"]
    if raw["event"]["type"] in ("context_compacted", "compaction_failed"):
        raw["event"]["usage"] = {}
    head = json.dumps(raw, ensure_ascii=False, separators=(",", ":")).encode()[:-1]
    return head + b',"crc":"' + f"{zlib.crc32(head):08x}".encode() + b'"}'


async def write(
    folder: Path,
    name: str,
    ends: tuple[StopReason, ...],
    llm: FakeLLM,
    *,
    leave_out: bool = False,
    **settings: Any,
) -> None:
    """Run the agent once per stop reason in ``ends``, and keep its log."""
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
            max_output_tokens=500,
            **settings,
        )
        for reason in ends:
            result = await agent.arun("Which orders are unpaid?", run_id=run_id)
            assert result.stop_reason is reason, result
        lines = journal.path(run_id).read_bytes().splitlines()
        if leave_out:
            lines = [without_defaults(line) for line in lines]
        target.write_bytes(b"".join(line + b"\n" for line in lines))


async def main(folder: Path) -> None:
    compaction = Compaction(trigger=0.01, keep_turns=1, max_summary_tokens=200)
    await write(
        folder,
        "compaction",
        (StopReason.PROVIDER_UNAVAILABLE, StopReason.ANSWER),
        FakeLLM(
            page(1),
            page(2),
            ProviderError("HTTP 503: overloaded", status=503, retryable=True, lost_attempts=1),
            reply("Page 1: orders 1000 to 1099, all paid.", usage=USAGE, model=MODEL),
            calls(call("refund", {"order": 1001}, id="c3"), usage=USAGE),
            calls(call("read_orders", {"page": 4}, id="c4"), usage=USAGE),  # no summary
            page(5),
            bare("Pages 1 and 2: all paid."),
            reply("None: all are paid.", usage=USAGE),
        ),
        prices=PRICES,
        max_context_tokens=100_000,
        compaction=compaction,
    )
    await write(
        folder,
        "defaults-compaction",
        (StopReason.ANSWER,),
        FakeLLM(
            page(1),
            page(2),
            reply("", usage=Usage(), model=MODEL),
            page(3),
            reply("Pages 1 and 2: all paid.", usage=Usage()),
            reply("None: all are paid.", usage=USAGE),
        ),
        leave_out=True,
        max_context_tokens=100_000,
        compaction=compaction,
    )
    await write(
        folder,
        "too-long",
        (StopReason.CONTEXT_FULL,),
        FakeLLM(
            page(1), ProviderError("prompt is too long: 9,000 tokens", status=400, too_long=True)
        ),
        prices=PRICES,
    )


if __name__ == "__main__":
    asyncio.run(main(Path(sys.argv[1])))
