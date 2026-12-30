"""Write the golden logs of the shapes that recovery and a tool's check added to schema version 1:

* golden-v1-shapes-verified.jsonl: tool_finished.verdict, .verdict_note and .verified, and the
  error kind "did_not_happen".
* golden-v1-shapes-picked-up.jsonl: run_picked_up, twice in a row and once by hand.
* golden-v1-shapes-resumed.jsonl: run_resumed, between two calls of one reply.
* golden-v1-shapes-stored-verdict.jsonl: tool_output_stored.verdict, .verdict_note and .verified.

This script is how the logs were made; it never runs in the tests. A golden log is never
edited or remade on purpose, so it writes only those that are not there:

    PYTHONPATH=src python tests/sdk/data/golden_recovery_shapes.py tests/sdk/data
"""

from __future__ import annotations

import asyncio
import shutil
import sys
import tempfile
import time
import uuid
from pathlib import Path
from typing import Any

from meshloop import Agent, JsonlJournal, OutcomeUnknown, StopReason, ToolContext, tool
from meshloop.events import Record, RunPickedUp
from meshloop.recovery import scan, try_again
from meshloop.testing import FakeLLM, call, calls, reply
from meshloop.verify import Verdict, did_not_happen, happened, still_unknown

PREFIX = "golden-v1-shapes-"
VERDICTS = {
    1: happened("the bank shows receipt 1"),
    2: still_unknown("the bank is slow"),
    3: did_not_happen("the bank refused it"),
    4: happened("the bank shows receipt 4"),
    5: did_not_happen("the bank never got it"),
}


def ask_the_bank(arguments: dict[str, Any], ctx: ToolContext) -> Verdict:
    return VERDICTS[arguments["order"]]


@tool(side_effect=True, verify=ask_the_bank)
async def refund(order: int) -> str:
    """Refund an order.

    Args:
        order: its number.
    """
    if order == 3:
        raise RuntimeError("402 from the bank")
    if order in (4, 5):
        raise OutcomeUnknown("the connection dropped after sending")
    return f"refunded order {order}"


async def verified(target: Path) -> None:
    with tempfile.TemporaryDirectory() as scratch:
        journal = JsonlJournal(scratch)
        steps = [calls(call("refund", {"order": n}, id=f"c{n}")) for n in VERDICTS]
        agent = Agent(
            "fake", provider=FakeLLM(*steps, reply("All seen to.")), tools=[refund], journal=journal
        )
        result = await agent.arun("Refund orders 1 to 5.", run_id=target.stem)
        assert result.stop_reason is StopReason.ANSWER, result
        shutil.copyfile(journal.path(target.stem), target)


async def stored_verdict(target: Path) -> None:
    """Two results too long to show whole. The first is the tool's, and its check could not
    tell; the second tool failed, and the text is its check's."""
    long = "One line of the bank's statement. " * 90

    def read_the_statement(arguments: dict[str, Any], ctx: ToolContext) -> Verdict:
        return still_unknown("the bank is slow") if arguments["order"] == 1 else happened(long)

    @tool(side_effect=True, verify=read_the_statement)
    async def settle(order: int) -> str:
        """Settle an order.

        Args:
            order: its number.
        """
        if order == 2:
            raise RuntimeError("502 from the bank")
        return long

    with tempfile.TemporaryDirectory() as scratch:
        journal = JsonlJournal(scratch)
        steps = [calls(call("settle", {"order": n}, id=f"c{n}")) for n in (1, 2)]
        agent = Agent(
            "fake",
            provider=FakeLLM(*steps, reply("Both are settled.")),
            tools=[settle],
            journal=journal,
            offload_over_chars=2_500,
        )
        result = await agent.arun("Settle orders 1 and 2.", run_id=target.stem)
        assert result.stop_reason is StopReason.ANSWER, result
        shutil.copyfile(journal.path(target.stem), target)


async def picked_up(target: Path) -> None:
    """The worker dies in its first model call, then two scans die at once. A person puts the
    run back, and the next scan finishes it."""

    class Stuck(FakeLLM):
        async def complete(self, request: Any) -> Any:
            asked.set()
            await asyncio.sleep(3600)

    asked = asyncio.Event()
    with tempfile.TemporaryDirectory() as scratch:
        journal = JsonlJournal(scratch)
        worker = asyncio.create_task(
            Agent("fake", provider=Stuck(), journal=journal).arun("Say hello.", run_id=target.stem)
        )
        await asked.wait()
        worker.cancel()
        await asyncio.gather(worker, return_exceptions=True)
        for pickups in (1, 2):
            seq = len(await journal.load(target.stem))
            event = RunPickedUp(pickups=pickups, child_records=0, attempt_id=uuid.uuid4().hex)
            await journal.append(target.stem, Record(seq=seq, at=time.time(), event=event))
        await try_again(journal, target.stem)
        agent = Agent("fake", provider=FakeLLM(reply("Hello.")), journal=journal)
        (result,) = await scan(journal, [agent])
        assert result.stop_reason is StopReason.ANSWER, result
        shutil.copyfile(journal.path(target.stem), target)


async def resumed(target: Path) -> None:
    """The worker dies in the second of two reads. Another one reads that one again."""
    stuck = asyncio.Event()

    def agent(journal: JsonlJournal, *steps: Any, hangs: bool) -> Agent:
        @tool
        async def look_up(order: int) -> str:
            """Look an order up."""
            if hangs and order == 2:
                stuck.set()
                await asyncio.sleep(3600)
            return f"order {order} is paid"

        return Agent(
            "fake",
            provider=FakeLLM(*steps),
            tools=[look_up],
            journal=journal,
            max_parallel_tools=1,  # so the first result is stored when the second starts
        )

    asks = calls(call("look_up", {"order": 1}, id="c1"), call("look_up", {"order": 2}, id="c2"))
    with tempfile.TemporaryDirectory() as scratch:
        journal = JsonlJournal(scratch)
        first = agent(journal, asks, hangs=True)
        worker = asyncio.create_task(first.arun("Are they paid?", run_id=target.stem))
        await stuck.wait()
        worker.cancel()
        await asyncio.gather(worker, return_exceptions=True)
        result = await agent(journal, reply("Both are."), hangs=False).arun(run_id=target.stem)
        assert result.stop_reason is StopReason.ANSWER, result
        shutil.copyfile(journal.path(target.stem), target)


async def main(folder: Path) -> None:
    logs = {
        "verified": verified,
        "picked-up": picked_up,
        "stored-verdict": stored_verdict,
        "resumed": resumed,
    }
    for name, write in logs.items():
        target = folder / f"{PREFIX}{name}.jsonl"
        if not target.exists():
            await write(target)


if __name__ == "__main__":
    asyncio.run(main(Path(sys.argv[1])))
