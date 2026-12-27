"""Write the golden logs of the events and fields for the caller's controls, one run each:

* golden-v1-shapes-paused-and-decided.jsonl: run_paused for an approval, again when only one of
  two calls was decided, and for an unknown outcome; decisions with by, note and retry.
* golden-v1-shapes-stop-requested.jsonl: a hook stopped the run.
* golden-v1-shapes-tool-stopped-the-run.jsonl: tool_finished.stop is set.
* golden-v1-shapes-rejected-answer.jsonl: an answer of the wrong shape went back once.
* golden-v1-shapes-max-tool-calls.jsonl: limits.max_tool_calls is set, and stops the run.
* golden-v1-shapes-limits-raised.jsonl: a run that its budget ended goes on after a raise.
* golden-v1-shapes-defaults-limits-raised.jsonl: two raises, one after the other, whose lines
  leave out every key that has a default, as a line written before a limit was added does.

This script is how the logs were made; it never runs in the tests. A golden log is never
edited or remade on purpose, so it refuses to write over one:

    PYTHONPATH=src python tests/sdk/data/golden_controls.py tests/sdk/data
"""

from __future__ import annotations

import asyncio
import json
import sys
import tempfile
import zlib
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from meshloop import Agent, Hooks, JsonlJournal, Price, StopReason, ToolCall, ToolContext, tool
from meshloop.result import RunResult
from meshloop.testing import FakeLLM, call, calls, reply
from meshloop.types import Approve, Deny, RunLimits, StopRun, Usage

MODEL = "fake"
PRICES = {MODEL: Price(input=1000.0, output=2000.0)}
USAGE = Usage(input_tokens=100, output_tokens=10)  # $0.12 a call
PREFIX = "golden-v1-shapes-"


@tool
def look_up(order: int) -> str:
    """Look up an order.

    Args:
        order: its number.
    """
    return f"order {order}: arrived broken"


@tool(side_effect=True, requires_approval=True)
def refund(order: int, amount: int) -> str:
    """Refund an order.

    Args:
        order: its number.
        amount: how many dollars.
    """
    return f"refunded ${amount} for order {order}"


@tool(side_effect=True, timeout_s=0.01)
async def send_email(to: str) -> str:
    """Send an email. (It hangs, so nobody knows what it did.)

    Args:
        to: the address.
    """
    await asyncio.sleep(60)
    return f"sent to {to}"


@tool
def close_desk() -> StopRun:
    """Close the refund desk."""
    return StopRun("the refund desk is closed", stop_reason=StopReason.ERROR)


class Refunded(BaseModel):
    order: int


class DeskHours(Hooks):
    def before_tool(self, call: ToolCall, ctx: ToolContext) -> StopRun:
        return StopRun("the refund desk is closed")


class Desk:
    """One run: the agent that drives it, and the file its log ends in."""

    def __init__(self, folder: Path, name: str, llm: FakeLLM, **settings: Any) -> None:
        self.run_id = PREFIX + name
        self.target = folder / f"{self.run_id}.jsonl"
        if self.target.exists():
            raise SystemExit(f"{self.target} exists: a golden log is never written again")
        self.scratch = tempfile.TemporaryDirectory()
        self.journal = JsonlJournal(self.scratch.name)
        self.agent = Agent(
            MODEL,
            provider=llm,
            tools=[look_up, refund, send_email, close_desk],
            system="You help with orders.",
            journal=self.journal,
            prices=PRICES,
            max_output_tokens=500,
            **settings,
        )

    async def step(self, ends: StopReason, input: str | None = None, **given: Any) -> RunResult:
        result = await self.agent.arun(input, run_id=self.run_id, **given)
        assert result.stop_reason is ends, result
        return result

    def keep(self, *, short_raise: bool = False) -> None:
        lines = self.journal.path(self.run_id).read_bytes().splitlines()
        if short_raise:
            lines = [without_null_limits(line) for line in lines]
        self.target.write_bytes(b"".join(line + b"\n" for line in lines))
        self.scratch.cleanup()


def without_null_limits(line: bytes) -> bytes:
    """The line of a limits_raised without its null limits, under a new checksum."""
    record = json.loads(line)
    if record["event"]["type"] != "limits_raised":
        return line
    del record["crc"]
    limits = record["event"]["limits"]
    record["event"]["limits"] = {name: value for name, value in limits.items() if value is not None}
    head = json.dumps(record, ensure_ascii=False, separators=(",", ":")).encode()[:-1]
    return head + b',"crc":"' + f"{zlib.crc32(head):08x}".encode() + b'"}'


ASK = "Refund order 7 if it arrived broken."


async def main(folder: Path) -> None:
    desk = Desk(
        folder,
        "paused-and-decided",
        FakeLLM(
            calls(
                call("refund", {"order": 7, "amount": 20}, id="c1"),
                call("refund", {"order": 7, "amount": 900}, id="c2"),
                usage=USAGE,
            ),
            calls(call("send_email", {"to": "ana@example.com"}, id="c3"), usage=USAGE),
            reply("Refunded $20 and sent the email.", usage=USAGE),
        ),
    )
    await desk.step(StopReason.NEEDS_APPROVAL, ASK)
    await desk.step(StopReason.NEEDS_APPROVAL, approvals={"c1": Approve(by="ana@example.com")})
    no = Deny("the most is $100", retry=True, by="ana@example.com")
    await desk.step(StopReason.OUTCOME_UNKNOWN, approvals={"c2": no})
    await desk.step(StopReason.ANSWER, outcomes={"c3": "Sent: message id 4711"})
    desk.keep()

    look = call("look_up", {"order": 7}, id="c1")
    desk = Desk(folder, "stop-requested", FakeLLM(calls(look, usage=USAGE)), hooks=[DeskHours()])
    await desk.step(StopReason.CANCELLED, ASK)
    desk.keep()

    closing = FakeLLM(calls(call("close_desk", id="c1"), usage=USAGE))
    desk = Desk(folder, "tool-stopped-the-run", closing)
    await desk.step(StopReason.ERROR, ASK)
    desk.keep()

    wrong_then_right = FakeLLM(reply("Order 7.", usage=USAGE), reply('{"order":7}', usage=USAGE))
    desk = Desk(folder, "rejected-answer", wrong_then_right, output_type=Refunded, output_retries=1)
    await desk.step(StopReason.ANSWER, ASK)
    desk.keep()

    many = calls(*(call("look_up", {"order": n}, id=f"c{n}") for n in range(1, 4)), usage=USAGE)
    desk = Desk(folder, "max-tool-calls", FakeLLM(many), max_tool_calls=2)
    await desk.step(StopReason.MAX_TOOL_CALLS, ASK)
    desk.keep()

    def looks_then_answers() -> FakeLLM:
        return FakeLLM(calls(look, usage=USAGE), reply("It did: refunded.", usage=USAGE))

    limits: dict[str, Any] = {"budget_usd": 0.1, "max_context_tokens": 9_000, "max_tool_calls": 5}
    desk = Desk(folder, "limits-raised", looks_then_answers(), **limits)
    await desk.step(StopReason.BUDGET, ASK)
    more = RunLimits(budget_usd=5.0, max_turns=20, max_context_tokens=90_000, max_tool_calls=50)
    await desk.step(StopReason.ANSWER, raise_limits=more)
    desk.keep()

    desk = Desk(folder, "defaults-limits-raised", looks_then_answers(), max_turns=1, **limits)
    await desk.step(StopReason.BUDGET, ASK)
    await desk.step(StopReason.MAX_TURNS, raise_limits=RunLimits(budget_usd=5.0))
    await desk.step(StopReason.ANSWER, raise_limits=RunLimits(max_turns=2))
    desk.keep(short_raise=True)


if __name__ == "__main__":
    asyncio.run(main(Path(sys.argv[1])))
