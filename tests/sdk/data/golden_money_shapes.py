"""Write the golden logs of the shapes that a tool's own bound and the shares of agents side by side
added to schema version 1:

* golden-v1-shapes-agents-share.jsonl: a run whose budget ended while two agents were at work
  (children_waiting with the reason "budget"), raised, and gone on with to its answer.
* golden-v1-shapes-child-share.jsonl: a run with a share of its caller's budget, which starts a tool
  that says its most (tool_reserved), is stopped by the share, and goes on without one.
* golden-v1-shapes-share-raised.jsonl: a run that waited for a person and got a larger share, then
  ran a side effect that says its most (tool_started.reserved_usd).
* golden-v1-shapes-share-held.jsonl: a run with two agents, one of which waited for a person while
  the other had used its share up (children_waiting.children.holds_usd).

This script is how the logs were made; it never runs in the tests. A golden log is never
edited or remade on purpose, so it writes over none:

    PYTHONPATH=src python tests/sdk/data/golden_money_shapes.py tests/sdk/data
"""

from __future__ import annotations

import asyncio
import shutil
import sys
import tempfile
from pathlib import Path

from meshloop import (
    Agent,
    JsonlJournal,
    ModelRequest,
    ModelResponse,
    Price,
    StopReason,
    tool,
)
from meshloop._shares import Share
from meshloop.testing import FakeLLM, call, calls, reply
from meshloop.tools import ToolContext, ToolResult
from meshloop.types import RunLimits

PRICES = {"fake": Price(input=0.0, output=20.0)}  # 500 tokens of reply cost up to $0.01
BOSS = "golden-v1-shapes-agents-share"
CHILD = "golden-v1-shapes-child-share"
RAISED = "golden-v1-shapes-share-raised"
HELD = "golden-v1-shapes-share-held"


@tool(max_cost_usd=0.02)
def search(query: str) -> ToolResult:
    """Search the web, for a fee of up to $0.02.

    Args:
        query: what to look for.
    """
    return ToolResult(f"{query}: found", cost_usd=0.015)


@tool(side_effect=True, requires_approval=True, max_cost_usd=0.002)
def pay(bill: str) -> str:
    """Pay a bill, for a fee of up to $0.002.

    Args:
        bill: its number.
    """
    return f"paid {bill}"


def agent_of(journal: JsonlJournal, llm: FakeLLM, *tools: object, **settings: object) -> Agent:
    return Agent(
        "fake",
        provider=llm,
        tools=list(tools),  # type: ignore[arg-type]
        journal=journal,
        prices=PRICES,
        max_output_tokens=500,
        **settings,  # type: ignore[arg-type]
    )


def caller(left: float, counted: float, *, together: bool, raised: bool) -> ToolContext:
    return ToolContext(
        run_id="golden-v1-shapes-parent",
        call_id="c1",
        turn=1,
        idempotency_key="not used: the run has an id of its own",
        budget_left_usd=left,
        _share=Share(counted, together, others=False, raised=raised),
    )


async def agents_share(journal: JsonlJournal) -> None:
    searching = calls(call("search", {"query": "cables"}, id="s1"), cost_usd=0.01)
    child = agent_of(
        journal, FakeLLM(*[searching] * 2, *[reply("Found.", cost_usd=0.01)] * 2), search
    )
    asked = (call("research", {"input": f"Find cable {n}."}, id=f"c{n}") for n in (1, 2))
    llm = FakeLLM(calls(*asked, cost_usd=0.001), reply("Both are found.", cost_usd=0.001))
    boss = agent_of(journal, llm, child.as_tool("research", "Looks things up."), budget_usd=0.03)
    stopped = await boss.arun("Find two cables.", run_id=BOSS)
    assert stopped.stop_reason is StopReason.BUDGET, stopped
    result = await boss.arun(run_id=BOSS, raise_limits=RunLimits(budget_usd=1.0))
    assert result.ok, result


async def child_share(journal: JsonlJournal) -> None:
    searching = calls(call("search", {"query": "cables"}, id="s1"), cost_usd=0.01)
    agent = agent_of(journal, FakeLLM(searching, reply("Found.", cost_usd=0.01)), search)
    beside = caller(0.03, 0.0, together=True, raised=False)
    stopped = await agent.arun("Find a cable.", run_id=CHILD, parent=beside)
    assert stopped.stop_reason is StopReason.BUDGET and stopped.cost_usd, stopped
    alone = caller(0.5, stopped.cost_usd, together=False, raised=False)
    result = await agent.arun(run_id=CHILD, parent=alone)
    assert result.ok, result


async def child_share_raised(journal: JsonlJournal) -> None:
    paying = calls(call("pay", {"bill": "b1"}, id="p1"), cost_usd=0.01)
    agent = agent_of(journal, FakeLLM(paying, reply("Paid.", cost_usd=0.01)), pay)
    before = caller(0.015, 0.0, together=True, raised=False)
    paused = await agent.arun("Pay bill b1.", run_id=RAISED, parent=before)
    assert paused.stop_reason is StopReason.NEEDS_APPROVAL, paused
    after = caller(0.5, 0.01, together=True, raised=True)
    result = await agent.arun(run_id=RAISED, parent=after, approvals={"p1": True})
    assert result.ok, result


async def agents_held(journal: JsonlJournal) -> None:
    def works(request: ModelRequest) -> ModelResponse:
        """One task pays a bill, which waits for a person. The other is two searches."""
        done = sum(message.role == "assistant" for message in request.messages)
        if request.messages[0].content == "Pay bill b1.":
            paying = calls(call("pay", {"bill": "b1"}, id="p1"), cost_usd=0.01)
            return paying if not done else reply("Paid.", cost_usd=0.01)
        searching = calls(call("search", {"query": f"cable {done}"}, id=f"s{done}"), cost_usd=0.01)
        return searching if done < 2 else reply("Found.", cost_usd=0.01)

    child = agent_of(journal, FakeLLM(*[works] * 9), search, pay)
    tasks = ("Pay bill b1.", "Find two cables.")
    asked = (call("assistant", {"input": task}, id=f"c{n}") for n, task in enumerate(tasks, 1))
    llm = FakeLLM(calls(*asked, cost_usd=0.001), reply("Both are done.", cost_usd=0.001))
    boss = agent_of(
        journal,
        llm,
        child.as_tool("assistant", "Does things."),
        budget_usd=0.1,
        sequential_side_effects=False,
    )
    paused = await boss.arun("Pay bill b1 and find two cables.", run_id=HELD)
    (waits,) = (w for w in paused.waiting_children if w.stop_reason is not StopReason.BUDGET)
    assert waits.stop_reason is StopReason.NEEDS_APPROVAL and waits.holds_usd, paused
    paid = await child.arun(run_id=waits.run_id, approvals={"p1": True})
    assert paid.ok, paid
    result = await boss.arun(run_id=HELD)
    assert result.ok, result


async def main(folder: Path) -> None:
    logs = {BOSS: agents_share, CHILD: child_share, RAISED: child_share_raised, HELD: agents_held}
    for run_id, write in logs.items():
        target = folder / f"{run_id}.jsonl"
        if target.exists():
            print(f"{target} exists: a golden log is never written again")
            continue
        with tempfile.TemporaryDirectory() as scratch:
            journal = JsonlJournal(scratch)
            await write(journal)
            shutil.copyfile(journal.path(run_id), target)


if __name__ == "__main__":
    asyncio.run(main(Path(sys.argv[1])))
