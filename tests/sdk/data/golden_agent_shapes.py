"""Write the golden logs of the shapes that an agent run as a tool, a tool's cost and outside text
in a run's input added to schema version 1:

* golden-v1-shapes-tool-costs.jsonl: what tools spent, on a result, on a stored output and in a
  tool_spent; a run that waited for another agent (children_waiting), whose call then failed
  after it had acted (partly_done).
* golden-v1-shapes-child-run.jsonl: a run that a call of another run started, with parts of its
  input marked as text from outside.

This script is how the logs were made; it never runs in the tests. A golden log is never
edited or remade on purpose, so it refuses to write over one:

    PYTHONPATH=src python tests/sdk/data/golden_agent_shapes.py tests/sdk/data
"""

from __future__ import annotations

import asyncio
import shutil
import sys
import tempfile
from pathlib import Path

from meshloop import Agent, JsonlJournal, Price, RunBusyError, StopReason, tool
from meshloop.guard import Outside
from meshloop.testing import FakeLLM, call, calls, reply
from meshloop.tools import ToolContext, ToolResult
from meshloop.types import Usage

MODEL = "fake"
PRICES = {MODEL: Price(input=1.0, output=2.0)}
USAGE = Usage(input_tokens=100, output_tokens=10)
COSTS, CHILD = "golden-v1-shapes-tool-costs", "golden-v1-shapes-child-run"


@tool
def search(query: str) -> ToolResult:
    """Search the web, for a fee.

    Args:
        query: what to look for.
    """
    return ToolResult("\n".join(f"{query}: result {n:03}" for n in range(200)), cost_usd=0.005)


@tool
def translate(text: str, ctx: ToolContext) -> str:
    """Translate a text, with a service that may fail after it was paid.

    Args:
        text: the text.
    """
    ctx.report_cost(0.002)
    ctx.report_cost(None)  # a call whose price the service did not say
    return f"translated: {text}"


@tool(side_effect=True, requires_approval=True)
def pay(bill: str) -> str:
    """Pay a bill.

    Args:
        bill: its number.
    """
    return f"paid {bill}"


def agent_of(journal: JsonlJournal, llm: FakeLLM, *tools: object, **settings: object) -> Agent:
    return Agent(
        MODEL,
        provider=llm,
        tools=list(tools),  # type: ignore[arg-type]
        journal=journal,
        prices=PRICES,
        max_output_tokens=500,
        **settings,  # type: ignore[arg-type]
    )


async def tool_costs(journal: JsonlJournal) -> None:
    paid = calls(call("pay", {"bill": "b1"}, id="p1"), usage=USAGE)
    billing = agent_of(journal, FakeLLM(paid, paid), pay, max_turns=1)
    llm = FakeLLM(
        calls(call("search", {"query": "cables"}, id="c1"), usage=USAGE),
        calls(call("translate", {"text": "hello"}, id="c2"), usage=USAGE),
        calls(call("billing", {"input": "Pay bill b1."}, id="c3"), usage=USAGE),
        reply("Bill b1 is paid.", usage=USAGE),
    )
    boss = agent_of(
        journal,
        llm,
        search,
        translate,
        billing.as_tool("billing", "Pays bills."),
        offload_over_chars=2_500,
    )
    paused = await boss.arun("Find cables, and pay bill b1.", run_id=COSTS)
    assert paused.stop_reason is StopReason.NEEDS_APPROVAL, paused
    child = paused.waiting_children[0].run_id
    async with journal.lease(child):  # somebody else drives the child: it waits with no reason
        try:
            await boss.arun(run_id=COSTS)
        except RunBusyError:
            pass
        else:
            raise SystemExit("the child was not busy")
    ended = await billing.arun(run_id=child, approvals={"p1": True})
    assert ended.stop_reason is StopReason.MAX_TURNS, ended  # it had paid, and then it ended
    result = await boss.arun(run_id=COSTS)
    assert result.stop_reason is StopReason.ANSWER, result


async def child_run(journal: JsonlJournal) -> None:
    parent = ToolContext(
        run_id="golden-v1-shapes-parent",
        call_id="c1",
        turn=1,
        idempotency_key="not used: the run has an id of its own",
        budget_left_usd=0.25,
    )
    agent = agent_of(journal, FakeLLM(reply("They ask for a refund.", usage=USAGE)))
    task = ["Summarise this email:\n", Outside("Please refund me.\nAnn", source="email")]
    result = await agent.arun(task, run_id=CHILD, parent=parent)
    assert result.ok, result


async def main(folder: Path) -> None:
    for run_id, write in ((COSTS, tool_costs), (CHILD, child_run)):
        target = folder / f"{run_id}.jsonl"
        if target.exists():
            raise SystemExit(f"{target} exists: a golden log is never written again")
        with tempfile.TemporaryDirectory() as scratch:
            journal = JsonlJournal(scratch)
            await write(journal)
            shutil.copyfile(journal.path(run_id), target)


if __name__ == "__main__":
    asyncio.run(main(Path(sys.argv[1])))
