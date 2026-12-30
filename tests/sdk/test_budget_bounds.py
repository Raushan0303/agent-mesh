"""How far past ``budget_usd`` a run can get, and what happens to the work a spent budget stops.

A model call is bounded by its worst case (tests/sdk/test_usage.py). These are the other ways to
spend: many paid calls in one reply, a call whose process is killed, and agents side by side. The
last part is what a raised budget does for an agent that had used up what its caller gave it.

FakeLLM plays the models, and no test waits for a clock to be right.
"""

from __future__ import annotations

import asyncio
import contextlib
import itertools
import json
import logging
import os
import random
import subprocess
import sys
import textwrap
import threading
from collections.abc import Awaitable, Callable, Mapping
from pathlib import Path
from typing import Any, TypeVar

import pytest

import meshloop
from meshloop import (
    Agent,
    ConfigError,
    Hooks,
    JsonlJournal,
    MemoryJournal,
    ModelRequest,
    ModelResponse,
    Price,
    RunResult,
    StopReason,
    StorageError,
    ToolContext,
    ToolFinished,
    _costs,
    tool,
)
from meshloop._shares import Share
from meshloop._subagent import AgentTool
from meshloop.evals import areplay
from meshloop.events import (
    ChildrenWaiting,
    LimitsRaised,
    Record,
    RunFinished,
    RunPaused,
    RunStarted,
    ToolReserved,
    ToolSpent,
    ToolStarted,
)
from meshloop.recovery import scan
from meshloop.state import RunState
from meshloop.testing import FakeLLM, call, calls, reply
from meshloop.tools import ToolResult
from meshloop.types import RunLimits, StopRun
from meshloop.verify import Verdict, happened
from tests.sdk.test_evals_replay import MONEY_DECIDED

pytestmark = pytest.mark.asyncio

ONE_AT_A_TIME = (
    "the side effects of one reply run one at a time, in the order asked, and none starts "
    "after one whose outcome is unknown"
)
QUEUE = (
    "once the budget is spent, no call of the reply that is still waiting for its turn starts: "
    "only those already running go on"
)
AT_ONCE = (
    "what a tool reports while it runs is in the run's log at once, and counted once, so a process "
    "killed later in that call loses none of it"
)
COUNTED = (
    "an open run counts each cost that its tools and agents report in this process, and once, also "
    "when a write of its log failed, in the log or not, and when another process wrote the raise "
    "that opened it again"
)
RESERVED = (
    "a call whose tool says the most it can cost counts for that until it has ended, so a crash in "
    "it, or calls beside it, pass the budget by at most one such call"
)
SHARES = (
    "agents that run side by side together pass the budget of the run that called them by at most "
    "one model call, as one agent alone would"
)
HELD = (
    "an agent that waits for a person keeps what is left of its share, and no other call of that "
    "reply starts or goes on until it is done, so agents that wait add nothing to that one call"
)
SHARES_ONCE = (
    "a process that dies while agents run side by side has their shares given out once: the next one "
    "goes on with what each of them holds by its own log, before any other call of that reply"
)
CANCELLED = (
    "a cancel after a crash ends the agents that a run had started, those that only read too, and "
    "the run's cost holds what they had spent"
)
BELOW = (
    "a run that goes on after a crash counts what its agents and theirs had spent, also when the "
    "process died before the log above them said so, and when their call then ends without running"
)
RAISED = (
    "a run that a limit ended goes on only when the caller raises that limit, and repeats nothing"
)

T = TypeVar("T")
FREE = Price(input=0, output=0)  # only what the script says a call cost


async def bounded(awaitable: Awaitable[T], seconds: float = 20.0) -> T:
    async with asyncio.timeout(seconds):
        return await awaitable


def events_of(result: RunResult, kind: type[T]) -> list[T]:
    return [event for event in result.events if isinstance(event, kind)]


def asking_for(name: str, times: int) -> ModelResponse:
    """One reply that asks for ``name`` this many times."""
    asked = (call(name, {"n": n}, id=f"c{n}") for n in range(times))
    return calls(*asked, cost_usd=0.0)


# ---- 1. The calls of one reply (HL-7) ----------------------------------------------------------


@pytest.mark.proof(ONE_AT_A_TIME)
@pytest.mark.parametrize("budget", [0.05, 0.06, 1.0])
async def test_a_paid_read_that_has_to_wait_still_comes_before_the_payment(budget: float):
    """Two paid reads and a payment, in that order. With $0.05 the first read held all that was left while it ran, so the second one had to wait, and the payment went before it: it read a balance of $40 that had been $100."""
    balance = [100]

    async def look(n: int, ctx: ToolContext) -> str:
        seen = balance[0]
        await asyncio.sleep(0)
        await ctx.report_cost(0.01)
        return f"${seen}"

    async def pay() -> str:
        balance[0] -= 60
        return "paid"

    reads = [call("look", {"n": n}, id=f"look{n}") for n in range(2)]
    agent = Agent(
        "boss",
        provider=FakeLLM(
            calls(*reads, call("pay", id="pay"), cost_usd=0.0), reply("done", cost_usd=0.0)
        ),
        tools=[
            tool(look, description="The balance.", max_cost_usd=0.05),
            tool(pay, description="Pays.", side_effect=True),
        ],
        prices={"boss": FREE},
        budget_usd=budget,
        journal=MemoryJournal(),
    )
    result = await bounded(agent.arun("go", run_id="boss"))
    seen = {event.call_id: event.output for event in events_of(result, ToolFinished)}
    assert result.ok and seen == {"look0": "$100", "look1": "$100", "pay": "paid"}
    assert await replays(agent)


@pytest.mark.proof(QUEUE)
@pytest.mark.parametrize("acts", [False, True], ids=["reads", "acts"])
@pytest.mark.parametrize("at_once", [1, 2, 7])
async def test_a_paid_call_that_waits_its_turn_sees_what_the_others_spent(at_once: int, acts: bool):
    """One reply asked for 60 paid searches with $0.05 to spend. All 60 ran, for $0.60: only the calls of the next reply looked at the budget. Now the five that spend it are the last to start, beside those that were running with them."""
    ran: list[int] = []

    async def search(n: int) -> ToolResult:
        ran.append(n)
        await asyncio.sleep(0)
        return ToolResult("found", cost_usd=0.01)

    agent = Agent(
        "fake",
        provider=FakeLLM(asking_for("search", 60), reply("done", cost_usd=0.0)),
        tools=[tool(search, description="Search.", side_effect=acts, idempotent=acts)],
        prices={"fake": FREE},
        budget_usd=0.05,
        max_parallel_tools=at_once,
        sequential_side_effects=False,
    )
    result = await bounded(agent.arun("go", run_id="r"))
    assert result.stop_reason is StopReason.BUDGET
    assert 5 <= len(ran) <= 5 + at_once - 1
    assert result.cost_usd == pytest.approx(0.01 * len(ran))

    # The others have no result, and run once the budget is raised: each call once in all.
    done = await bounded(agent.arun(run_id="r", raise_limits=RunLimits(budget_usd=1.0)))
    assert done.ok and sorted(ran) == list(range(60))


# ---- 2. What a killed call had spent (COST-N2) -------------------------------------------------


def spent_in(folder: Path) -> float:
    """What the run's file says tools have spent, read as another process would read it."""
    lines = JsonlJournal(folder).path("r").read_text().splitlines()
    events = [json.loads(line)["event"] for line in lines]
    return sum(event["cost_usd"] for event in events if event["type"] == "tool_spent")


def one_call(made: Any, journal: Any = None, **settings: Any) -> Agent:
    """An agent whose model calls the tool once and then answers."""
    script = (calls(call(made.name, id="c1"), cost_usd=0.0), reply("done", cost_usd=0.0))
    settings = {"prices": {"fake": FREE}, **settings}
    return Agent("fake", provider=FakeLLM(*script), tools=[made], journal=journal, **settings)


@pytest.mark.proof(AT_ONCE)
async def test_what_a_sync_tool_reports_is_in_the_log_before_its_next_line(tmp_path: Path):
    seen: list[float] = []

    @tool
    def search(ctx: ToolContext) -> str:
        """Search."""
        for usd in (0.5, 0.25):
            ctx.report_cost(usd)
            seen.append(spent_in(tmp_path))
        return "found"

    result = await bounded(one_call(search, JsonlJournal(tmp_path)).arun("go", run_id="r"))
    assert seen == [0.5, 0.75]
    assert result.ok and result.cost_usd == pytest.approx(0.75)  # and none of it twice


@pytest.mark.proof(AT_ONCE)
async def test_what_an_async_tool_awaits_is_in_the_log_before_its_next_line(tmp_path: Path):
    seen: list[float] = []

    @tool
    async def search(ctx: ToolContext) -> str:
        """Search."""
        for usd in (0.5, 0.25):
            await ctx.report_cost(usd)
            seen.append(spent_in(tmp_path))
        return "found"

    result = await bounded(one_call(search, JsonlJournal(tmp_path)).arun("go", run_id="r"))
    assert seen == [0.5, 0.75] and result.cost_usd == pytest.approx(0.75)


class Tells(MemoryJournal):
    """Sets ``told`` once it holds what a tool spent."""

    def __init__(self) -> None:
        super().__init__()
        self.told = asyncio.Event()

    async def append(self, run_id: str, record: Record) -> None:
        await super().append(run_id, record)
        if isinstance(record.event, ToolSpent):
            self.told.set()


@pytest.mark.proof(AT_ONCE)
async def test_what_async_code_reports_without_waiting_is_stored_while_the_call_runs():
    journal = Tells()

    @tool
    async def search(ctx: ToolContext) -> str:
        """Search."""
        ctx.report_cost(0.5)
        await journal.told.wait()  # for ever, if the amount came only with the result
        return "found"

    result = await bounded(one_call(search, journal).arun("go", run_id="r"))
    assert result.ok and result.cost_usd == pytest.approx(0.5)


ENV = {**os.environ, "PYTHONPATH": str(Path(meshloop.__file__).parent.parent)}
KILLED = """
    import asyncio, os, sys
    from meshloop import Agent, JsonlJournal, Price, ToolContext, tool
    from meshloop.testing import FakeLLM, call, calls, reply

    @tool(idempotent=True)
    def pay(ctx: ToolContext) -> str:
        "Pay."
        ctx.report_cost(5.0)
        os._exit(9)

    agent = Agent(
        "fake",
        provider=FakeLLM(calls(call("pay", id="c1"), cost_usd=0.0)),
        tools=[pay],
        journal=JsonlJournal(sys.argv[1]),
        prices={"fake": Price(input=0, output=0)},
        budget_usd=7.0,
    )
    start = {} if asyncio.run(agent.aget("r")) else {"input": "go"}
    asyncio.run(agent.arun(run_id="r", **start))
"""


@pytest.mark.proof(AT_ONCE)
async def test_a_process_that_dies_in_a_paid_call_leaves_what_it_spent(tmp_path: Path):
    """The tool paid $5 and its process died, twice, under a budget of $7. The log knew of nothing, so a third attempt was made: $15. Now the $10 end the run, with the call put to a person."""

    def dies() -> None:
        script = [sys.executable, "-c", textwrap.dedent(KILLED), str(tmp_path)]
        done = subprocess.run(
            script, capture_output=True, text=True, timeout=60, check=False, env=ENV
        )
        assert done.returncode == 9, done.stderr

    await asyncio.to_thread(dies)
    await asyncio.to_thread(dies)
    again: list[int] = []

    @tool(idempotent=True)
    def pay(ctx: ToolContext) -> str:
        """Pay."""
        again.append(1)
        return "paid"

    agent = one_call(pay, JsonlJournal(tmp_path), budget_usd=7.0)
    result = await bounded(agent.arun(run_id="r"))
    assert result.cost_usd == pytest.approx(10.0) and not again
    assert result.stop_reason is StopReason.OUTCOME_UNKNOWN


@pytest.mark.proof(AT_ONCE)
@pytest.mark.parametrize("reader", ["check", "hook"])
async def test_what_a_call_spent_is_stored_before_its_result_is_looked_at(reader: str):
    """A check of the outside world, or a hook that reads the result, can take minutes, and the process can die in them. The call is over, and what it cost is in the log first."""
    journal, seen = Tells(), []

    async def check(_args: dict[str, Any], _ctx: ToolContext) -> Verdict:
        seen.append(journal.told.is_set())
        return happened("paid")

    class Reads(Hooks):
        async def on_tool_result(self, call: Any, result: Any, ctx: ToolContext) -> None:
            seen.append(journal.told.is_set())

    checked = {"side_effect": True, "verify": check} if reader == "check" else {}

    @tool(**checked)
    async def pay() -> ToolResult:
        """Pay."""
        return ToolResult("paid", cost_usd=0.5)

    hooks = [Reads()] if reader == "hook" else []
    result = await bounded(one_call(pay, journal, hooks=hooks).arun("go", run_id="r"))
    assert seen == [True] and result.ok and result.cost_usd == pytest.approx(0.5)


@pytest.mark.proof(AT_ONCE)
async def test_a_report_that_is_being_written_is_not_written_again():
    """Two calls report at once and end. The log is slow: when both have their result it has written the first amount only, and the run looks for amounts that no result holds. It took the second one as well, so $0.75 was counted for $0.50."""
    ended = asyncio.Event()
    left = 2

    class Slow(MemoryJournal):
        async def append(self, run_id: str, record: Record, *args: Any, **kwargs: Any) -> None:
            if isinstance(record.event, ToolSpent):  # each of them, or the second is over too soon
                await ended.wait()
                for _ in range(20):  # the results of both calls ask for the log meanwhile
                    await asyncio.sleep(0)
            await super().append(run_id, record, *args, **kwargs)

    @tool
    async def search(n: int, ctx: ToolContext) -> str:
        """Search."""
        nonlocal left
        ctx.report_cost(0.25)
        for _ in range(5):  # the write of both amounts begins
            await asyncio.sleep(0)
        left -= 1
        if not left:
            ended.set()
        return "found"

    agent = Agent(
        "fake",
        provider=FakeLLM(asking_for("search", 2), reply("done", cost_usd=0.0)),
        tools=[search],
        journal=Slow(),
        prices={"fake": FREE},
    )
    result = await bounded(agent.arun("go"))
    assert result.ok and result.cost_usd == pytest.approx(0.5)


async def test_a_slow_log_does_not_hold_a_tool_up(monkeypatch: pytest.MonkeyPatch):
    """The disk answers only once the tool has returned. The tool waits a moment for its first amount and for no other, and nothing is lost."""
    monkeypatch.setattr(_costs, "_STORE_WAIT_S", 0.01)
    returned = threading.Event()

    class Slow(MemoryJournal):
        async def append(self, run_id: str, record: Record) -> None:
            if isinstance(record.event, ToolSpent):
                assert await asyncio.to_thread(returned.wait, 20)
            await super().append(run_id, record)

    @tool
    def search(ctx: ToolContext) -> str:
        """Search."""
        for _ in range(3):
            ctx.report_cost(0.5)
        returned.set()
        return "found"

    result = await bounded(one_call(search, Slow()).arun("go", run_id="r"))
    assert result.ok and result.cost_usd == pytest.approx(1.5)


async def test_a_log_that_cannot_be_written_is_the_runs_error_and_not_the_tools():
    """The tool goes on, the caller of the run gets the StorageError, and the next arun writes the amount."""
    went_on: list[int] = []

    class Breaks(MemoryJournal):
        broken = True

        async def append(self, run_id: str, record: Record) -> None:
            if isinstance(record.event, ToolSpent) and self.broken:
                raise StorageError("no answer from the disk")
            await super().append(run_id, record)

    @tool
    async def search(ctx: ToolContext) -> str:
        """Search."""
        await ctx.report_cost(0.5)
        went_on.append(1)
        return "found"

    journal = Breaks()
    agent = one_call(search, journal)
    with pytest.raises(StorageError, match="no answer from the disk"):
        await bounded(agent.arun("go", run_id="r"))
    journal.broken = False
    result = await bounded(agent.arun(run_id="r"))
    assert result.ok and result.cost_usd == pytest.approx(0.5 * len(went_on))


# ---- 3. The most a call can cost (HL-8) --------------------------------------------------------


class LosesTheAnswer(MemoryJournal):
    """The first raise of a limit is stored, and its writer hears that it was not."""

    lost = False

    async def append(self, run_id: str, record: Record, *args: Any, **kwargs: Any) -> None:
        await super().append(run_id, record, *args, **kwargs)
        if isinstance(record.event, LimitsRaised) and not self.lost:
            self.lost = True
            raise StorageError("no answer from the disk")


def paid_searches(journal: MemoryJournal, seen: list[ToolContext]) -> Agent:
    """Asks for one search of $0.02 after another. Its budget is $0.01, so it ends after one."""

    @tool
    async def search(n: int, ctx: ToolContext) -> str:
        """Search."""
        seen.append(ctx)
        await ctx.report_cost(0.02)
        return f"found {n}"

    def asks(request: ModelRequest) -> ModelResponse:
        n = sum(message.role == "tool" for message in request.messages)
        return calls(call("search", {"n": n}, id=f"c{n}"), cost_usd=0.0)

    model = FakeLLM(*[asks] * 30)
    limits = {"budget_usd": 0.01, "loop_limit": None, "max_turns": 30}
    return Agent("m", provider=model, tools=[search], journal=journal, prices={"m": FREE}, **limits)


@pytest.mark.proof(COUNTED)
@pytest.mark.parametrize("raised_by", ["a write that failed", "another process"])
async def test_what_tools_spend_after_a_raise_counts_whoever_wrote_it(raised_by: str):
    """COST-R1: the raise was in the log, but this process never heard that it was. So the run it went on with was still over to it: ten searches of $0.02 were made, and more, of a budget of $0.10, and the log said $0.02."""
    seen: list[ToolContext] = []  # a tool may keep its context: the run's costs then live on
    raised = RunLimits(budget_usd=0.1)
    journal = LosesTheAnswer() if raised_by == "a write that failed" else MemoryJournal()
    agent = paid_searches(journal, seen)
    ended = await bounded(agent.arun("go", run_id="r"))
    assert ended.stop_reason is StopReason.BUDGET and ended.cost_usd == pytest.approx(0.02)
    spent = 0.02
    if raised_by == "a write that failed":
        with pytest.raises(StorageError):
            await bounded(agent.arun(run_id="r", raise_limits=raised))
        seen[0].report_cost(0.01)  # a thread that is late: the next arun writes it down
        spent += 0.01
    else:
        event = LimitsRaised(limits=raised)
        await journal.append("r", Record(seq=len(await journal.load("r")), at=1.0, event=event))
    result = await bounded(agent.arun(run_id="r"))
    spent += 0.02 * (len(seen) - 1)
    assert result.stop_reason is StopReason.BUDGET
    assert result.cost_usd == pytest.approx(spent) and 0.1 <= spent + 1e-9 < 0.12


@pytest.mark.proof(COUNTED)
@pytest.mark.parametrize("fails", [False, True], ids=["raised", "raised, though the write failed"])
async def test_somebody_who_reads_an_old_end_of_a_run_does_not_end_its_costs(fails: bool):
    """Whoever asks how an ended run stands holds no lease. The log was read just before another task raised the budget, and the answer came just after: from then on that task's run was over to this process, and nothing it spent counted."""

    class SlowToAnswer(MemoryJournal):
        async def load(self, run_id: str) -> list[Record]:
            found = await super().load(run_id)
            if asyncio.current_task() is polls:
                read.set()
                await answer.wait()
            return found

        async def append(self, run_id: str, record: Record, *args: Any, **kwargs: Any) -> None:
            await super().append(run_id, record, *args, **kwargs)
            if isinstance(record.event, LimitsRaised) and fails:
                raise StorageError("no answer from the disk")
            if isinstance(record.event, ToolSpent) and polls is not None:
                answer.set()
                await polls

    read, answer = asyncio.Event(), asyncio.Event()
    polls: asyncio.Task[RunResult] | None = None
    seen: list[ToolContext] = []
    agent = paid_searches(SlowToAnswer(), seen)
    await bounded(agent.arun("go", run_id="r"))
    polls = asyncio.create_task(agent.arun(run_id="r"))
    await bounded(read.wait())
    going_on = agent.arun(run_id="r", raise_limits=RunLimits(budget_usd=0.1))
    late = 0.0
    if fails:
        with pytest.raises(StorageError):
            await bounded(going_on)
        answer.set()
        await polls
        late = 0.001
        seen[0].report_cost(late)
        going_on = agent.arun(run_id="r")
    result = await bounded(going_on)
    assert (await polls).finished  # what it had read
    assert result.stop_reason is StopReason.BUDGET
    assert result.cost_usd == pytest.approx(0.02 * len(seen) + late) and len(seen) == 5


async def test_a_raise_that_was_not_written_leaves_the_run_ended(caplog: pytest.LogCaptureFixture):
    """Until the next arun has read the log, nobody knows. Then it is known that the run is over, and what a late thread reports is named again, and not kept without a word."""
    seen: list[ToolContext] = []
    journal = RefusesOnce()
    agent = paid_searches(journal, seen)
    await bounded(agent.arun("go", run_id="r"))
    journal.refuses = [lambda _, record: isinstance(record.event, LimitsRaised)]
    with pytest.raises(StorageError):
        await bounded(agent.arun(run_id="r", raise_limits=RunLimits(budget_usd=0.1)))
    assert (await bounded(agent.arun("go", run_id="r"))).finished
    seen[0].report_cost(0.5)
    assert "call 'c0' reported a cost of $0.5 that no run counts: its run has ended" in caplog.text


@pytest.mark.proof(RESERVED)
@pytest.mark.parametrize("acts", [False, True], ids=["reads", "acts"])
async def test_calls_that_say_their_most_pass_a_budget_by_one_of_them(acts: bool):
    """60 searches of up to $0.02 each were asked for at once, with $0.05 to spend and nothing to stop them but what each one reports when it is over. Three start: what a running one can cost is counted before the next one asks."""
    ran: list[int] = []

    async def search(n: int) -> ToolResult:
        ran.append(n)
        await asyncio.sleep(0)
        return ToolResult("found", cost_usd=0.02)

    agent = Agent(
        "fake",
        provider=FakeLLM(asking_for("search", 60)),
        tools=[
            tool(
                search,
                description="Search.",
                side_effect=acts,
                idempotent=acts,
                max_cost_usd=0.02,
            )
        ],
        prices={"fake": FREE},
        budget_usd=0.05,
        max_parallel_tools=None,
        sequential_side_effects=False,
    )
    result = await bounded(agent.arun("go"))
    assert result.stop_reason is StopReason.BUDGET and len(ran) == 3
    assert result.cost_usd == pytest.approx(0.06)


@pytest.mark.proof(RESERVED)
async def test_a_call_cut_off_before_it_said_its_cost_counts_for_its_most():
    """The process died in the middle of a paid read. Its next attempt cost $0.10, and the first may have cost up to $0.40: the run says $0.50."""
    reached = asyncio.Event()

    @tool(max_cost_usd=0.4)
    async def search(ctx: ToolContext) -> ToolResult:
        """Search."""
        if not reached.is_set():
            reached.set()
            await asyncio.Event().wait()
        return ToolResult("found", cost_usd=0.1)

    agent = one_call(search, MemoryJournal(), budget_usd=10.0)
    running = asyncio.ensure_future(agent.arun("go", run_id="r"))
    await bounded(reached.wait())
    running.cancel()
    with pytest.raises(asyncio.CancelledError):
        await running
    left = await agent.aget("r")
    assert left is not None and left.cost_usd == pytest.approx(0.4)
    done = await bounded(agent.arun(run_id="r"))
    assert done.ok and done.cost_usd == pytest.approx(0.5)
    first, second = events_of(done, ToolReserved)
    assert first.attempt_id != second.attempt_id


@pytest.mark.proof(RESERVED)
async def test_a_cut_off_call_that_its_check_found_still_counts_for_its_most():
    """The process died in a paid side effect. The tool's check says that it happened, and not what it cost. It then counted for nothing."""
    reached = asyncio.Event()

    @tool(side_effect=True, max_cost_usd=0.5, verify=lambda args, ctx: happened("it is there"))
    async def order(ctx: ToolContext) -> str:
        """Order."""
        reached.set()
        await asyncio.Event().wait()
        return "ordered"

    agent = one_call(order, MemoryJournal(), budget_usd=10.0)
    running = asyncio.ensure_future(agent.arun("go", run_id="r"))
    await bounded(reached.wait())
    running.cancel()
    with pytest.raises(asyncio.CancelledError):
        await running
    done = await bounded(agent.arun(run_id="r"))
    (found,) = events_of(done, ToolFinished)
    assert done.ok and found.verified and done.cost_usd == pytest.approx(0.5)


@pytest.mark.proof(RESERVED)
async def test_a_call_that_timed_out_counts_for_its_most_and_one_that_ended_for_its_cost():
    @tool(max_cost_usd=0.4, timeout_s=0.01)
    async def slow(ctx: ToolContext) -> str:
        """Search."""
        await ctx.report_cost(0.1)  # a part of the 0.4, not on top of it
        await asyncio.Event().wait()
        return "late"

    @tool(max_cost_usd=0.4)
    async def quick(ctx: ToolContext) -> str:
        """Search."""
        ctx.report_cost(0.1)
        return "found"

    timed_out = await bounded(one_call(slow).arun("go"))
    ended = await bounded(one_call(quick).arun("go"))
    assert timed_out.cost_usd == pytest.approx(0.4) and ended.cost_usd == pytest.approx(0.1)
    free = await bounded(
        one_call(tool(lambda: "x", name="n", description="N.", max_cost_usd=0.0)).arun("go")
    )
    assert free.ok and not events_of(free, ToolReserved)  # nothing to set aside, no record


@pytest.mark.parametrize("says", [None, 0.4], ids=["no most", "a most"])
async def test_a_paid_call_whose_cut_off_attempt_nobody_can_count_is_logged(
    says: float | None, caplog: pytest.LogCaptureFixture
):
    """A tool that never said it is a paid one was cut off, and its second attempt cost $0.10. Nobody knows what the first one had spent, so a WARNING says that, and what to set."""
    reached = asyncio.Event()

    @tool(idempotent=True, max_cost_usd=says)
    async def buy(ctx: ToolContext) -> str:
        """Buy."""
        if not reached.is_set():
            reached.set()
            await asyncio.Event().wait()
        await ctx.report_cost(0.1)
        return "bought"

    agent = one_call(buy, MemoryJournal(), budget_usd=10.0)
    running = asyncio.ensure_future(agent.arun("go", run_id="r"))
    await bounded(reached.wait())
    running.cancel()
    with pytest.raises(asyncio.CancelledError):
        await running
    with caplog.at_level(logging.WARNING):
        done = await bounded(agent.arun(run_id="r"))
    assert done.ok and done.cost_usd == pytest.approx(0.1 + (says or 0.0))
    assert ("is in no log and no budget" in caplog.text) == (says is None)


async def test_a_tool_that_costs_more_than_it_said_is_logged(caplog: pytest.LogCaptureFixture):
    @tool(max_cost_usd=0.1)
    def search(ctx: ToolContext) -> ToolResult:
        """Search."""
        ctx.report_cost(0.1)
        return ToolResult("found", cost_usd=0.2)

    with caplog.at_level(logging.WARNING):
        result = await bounded(one_call(search).arun("go"))
    assert result.cost_usd == pytest.approx(0.3)
    assert "spent $0.3, and its max_cost_usd is $0.1" in caplog.text


@pytest.mark.parametrize("wrong", [-1, float("nan"), float("inf"), "1", True])
async def test_the_most_a_call_can_cost_is_an_amount(wrong: Any):
    with pytest.raises(ConfigError, match="max_cost_usd"):
        tool(lambda: "x", name="n", description="N.", max_cost_usd=wrong)


# ---- 4. Agents side by side (COST-N4) ----------------------------------------------------------

STEP = 0.01  # what one model call of an agent below costs
# Its price and its longest reply say the same, so the worst case of a call is what it costs.
AS_PRICED = {"prices": {"child": Price(input=0, output=1_000)}, "max_output_tokens": 10}


class Team:
    """A boss that hands ``agents`` tasks out in one reply, to a child that takes ``steps`` steps
    (one tool call each; ``longer`` says which tasks take another number) and then answers. Every
    model call of the child costs ``STEP``."""

    def __init__(
        self,
        agents: int = 1,
        steps: int = 0,
        *,
        acts: bool = False,
        longer: Mapping[str, int] | None = None,
        journal: MemoryJournal | None = None,
        before: Callable[[str], Awaitable[None]] | None = None,
        **settings: Any,
    ) -> None:
        self.done: list[str] = []  # each step done, as "task/step"
        self.journal = journal or MemoryJournal()
        self.agents, self.steps, self.longer = agents, steps, longer or {}

        def step(name: str) -> str:
            self.done.append(name)
            return f"did {name}"

        async def slow_step(name: str) -> str:
            assert before is not None
            await before(name)
            return step(name)

        does = step if before is None else slow_step
        made = tool(does, name="step", description="Do a step.", side_effect=acts, idempotent=acts)
        self.child = Agent(
            "child",
            provider=FakeLLM(*[self._works] * 200),
            tools=[made],
            journal=self.journal,
            **{**AS_PRICED, **settings},
        )

    def _works(self, request: ModelRequest) -> ModelResponse:
        task = str(request.messages[0].content)
        done = sum(message.role == "tool" for message in request.messages)
        if done < self.longer.get(task, self.steps):
            return calls(call("step", {"name": f"{task}/{done}"}), cost_usd=STEP)
        return reply(f"report on {task}", cost_usd=STEP)

    def _asks(self, request: ModelRequest) -> ModelResponse:
        if request.messages[-1].role == "tool":
            return reply("done", cost_usd=0.0)
        tasks = (call("child", {"input": f"t{n}"}, id=f"c{n}") for n in range(self.agents))
        return calls(*tasks, cost_usd=0.0)

    def boss(self, budget: float | None, **settings: Any) -> Agent:
        return Agent(
            "boss",
            provider=FakeLLM(*[self._asks] * 9),
            tools=[self.child.as_tool("child", "Works.")],
            journal=self.journal,
            prices={"boss": FREE},
            budget_usd=budget,
            **settings,
        )

    async def children(self) -> list[RunState]:
        """The state of every child run, in no order."""
        logs = [await self.journal.load(run) for run in self.journal.run_ids()]
        states = [RunState.from_events([record.event for record in log]) for log in logs]
        return [s for s in states if s.started is not None and s.started.parent_run_id]


@pytest.mark.proof(SHARES)
@pytest.mark.parametrize("budget", [0.001, 0.05, 0.075])
async def test_agents_side_by_side_do_not_each_pass_the_budget(budget: float):
    """Eight agents and a tenth of a cent: each was under its eighth of it when it called its model, so all eight called. They now pass the budget as one agent does: by its last call."""
    team = Team(agents=8, steps=3)
    result = await bounded(team.boss(budget).arun("go"))
    assert result.stop_reason is StopReason.BUDGET
    assert result.cost_usd is not None and budget <= result.cost_usd < budget + STEP + 1e-9
    assert result.cost_usd == pytest.approx(sum(run.cost_usd for run in await team.children()))


@pytest.mark.proof(SHARES)
async def test_an_agent_stopped_by_its_share_goes_on_from_there_when_the_others_are_done():
    """$0.11 for four agents that need $0.02 each is enough, and a share of $0.0275 is too: nobody is stopped. With one of them that needs $0.05, its share is not enough and the budget is: it stops, and goes on alone, in the same run, with what the others left."""
    team = Team(agents=4, steps=1, longer={"t2": 4})
    result = await bounded(team.boss(0.1101).arun("go"))
    assert result.ok and result.cost_usd == pytest.approx(0.11)
    assert sorted(team.done) == ["t0/0", "t1/0", "t2/0", "t2/1", "t2/2", "t2/3", "t3/0"]
    runs = await team.children()
    assert len(runs) == 4 and all(run.finished is not None for run in runs)
    stopped = [e for run in runs for e in run.events if isinstance(e, RunFinished)]
    assert [e.stop_reason for e in stopped].count(StopReason.BUDGET) == 1


@pytest.mark.proof(SHARES)
async def test_no_agent_starts_a_paid_tool_that_could_pass_its_share():
    """Two agents have $0.05 each, and their tool costs up to $0.06. Neither starts it while the other runs; one after the other, each has enough."""
    running = most = 0

    @tool(max_cost_usd=0.06)
    async def search(name: str) -> ToolResult:
        """Search."""
        nonlocal running, most
        running += 1
        most = max(most, running)
        await asyncio.sleep(0)
        running -= 1
        return ToolResult("found", cost_usd=0.03)

    def works(request: ModelRequest) -> ModelResponse:
        if request.messages[-1].role == "tool":
            return reply("report", cost_usd=0.0)
        return calls(call("search", {"name": "x"}), cost_usd=0.0)

    team = Team(agents=2, prices={"child": FREE})
    team.child = Agent(
        "child",
        provider=FakeLLM(*[works] * 20),
        tools=[search],
        journal=team.journal,
        prices={"child": FREE},
    )
    result = await bounded(team.boss(0.1).arun("go"))
    assert result.ok and result.cost_usd == pytest.approx(0.06) and most == 1


@pytest.mark.proof(RESERVED)
@pytest.mark.parametrize("agents_first", [True, False])
@pytest.mark.parametrize(
    ("agents", "searches", "most", "budget"),
    [(4, 8, 0.15, 1.0), (2, 8, 0.2, 0.5), (2, 2, 0.45, 0.5)],
)
async def test_agents_and_paid_calls_of_one_reply_do_not_each_get_the_whole_budget(
    agents: int, searches: int, most: float, budget: float, agents_first: bool
):
    """One reply asked for four agents and eight searches of $0.15, with $1. The agents shared the dollar, and so did the searches: $2.05. The searches go first, and the agents share what they leave."""
    team = Team(agents=agents, steps=200, max_turns=500)
    paid = 0

    @tool(max_cost_usd=most)
    async def search(n: int, ctx: ToolContext) -> str:
        """Search."""
        nonlocal paid
        paid += 1
        await asyncio.sleep(0)
        await ctx.report_cost(most)
        return "found"

    helpers = [call("child", {"input": f"t{n}"}, id=f"c{n}") for n in range(agents)]
    searched = [call("search", {"n": n}, id=f"s{n}") for n in range(searches)]
    asked = [*helpers, *searched] if agents_first else [*searched, *helpers]
    boss = Agent(
        "boss",
        provider=FakeLLM(calls(*asked, cost_usd=0.0)),
        tools=[team.child.as_tool("child", "Works."), search],
        journal=team.journal,
        prices={"boss": FREE},
        budget_usd=budget,
    )
    result = await bounded(boss.arun("go"))
    spent = paid * most + sum(state.cost_usd for state in await team.children())
    assert result.stop_reason is StopReason.BUDGET and result.cost_usd == pytest.approx(spent)
    assert paid > 1 and spent <= budget + most + 1e-9


class Retries(FakeLLM):
    """A provider that says how often it tries again, and always does."""

    max_retries = 2

    async def complete(self, request: ModelRequest) -> ModelResponse:
        answer = await super().complete(request)
        return answer.model_copy(update={"lost_attempts": self.max_retries})


@pytest.mark.proof(SHARES)
async def test_a_share_has_room_for_every_attempt_of_a_model_call():
    """Each model call was sent three times, and all three may be billed. A share had room for one of them, so eight agents with $0.08 spent $0.24."""
    team = Team(agents=8)
    team.child = Agent(
        "child",
        provider=Retries(*[team._works] * 20),
        journal=team.journal,
        **AS_PRICED,
    )
    result = await bounded(team.boss(0.0801).arun("go"))
    assert result.stop_reason is StopReason.BUDGET
    assert result.cost_usd < 0.0801 + 3 * STEP


async def test_no_side_effect_starts_before_an_agent_asked_for_earlier_is_done():
    """Side effects run one after another, in the order asked. An agent used its share up, and the call after it, which was to act on what the agent had done, ran first."""
    order: list[str] = []

    def step(name: str) -> str:
        order.append(name)
        return "did it"

    journal = MemoryJournal()
    doer = Agent(
        "child",
        provider=FakeLLM(
            calls(call("step", {"name": "first"}), cost_usd=STEP), reply("did", cost_usd=STEP)
        ),
        tools=[tool(step, description="Do.", side_effect=True)],
        journal=journal,
        **AS_PRICED,
    )
    asked = calls(
        call("doer", {"input": "do"}, id="a"), call("step", {"name": "then"}, id="b"), cost_usd=0.0
    )
    lead = Agent(
        "lead",
        provider=FakeLLM(asked, reply("led", cost_usd=0.0)),
        tools=[doer.as_tool("doer", "Does."), tool(step, description="Do.", side_effect=True)],
        journal=journal,
        prices={"lead": FREE},
    )
    other = Agent(
        "other",
        provider=FakeLLM(reply("ok", cost_usd=0.0)),
        journal=journal,
        prices={"other": FREE},
    )
    both = calls(
        call("lead", {"input": "l"}, id="l"), call("other", {"input": "o"}, id="o"), cost_usd=0.0
    )
    top = Agent(
        "top",
        provider=FakeLLM(both, reply("done", cost_usd=0.0)),
        tools=[lead.as_tool("lead", "Leads."), other.as_tool("other", "Helps.")],
        journal=journal,
        prices={"top": FREE},
        budget_usd=0.03,
        sequential_side_effects=False,
    )
    result = await bounded(top.arun("go"))
    assert result.ok and order == ["first", "then"]


async def test_an_agent_that_is_given_nothing_stays_as_it_was():
    """Its caller has nothing left for it: it is asked how it stands, and its log does not change."""
    team = Team(agents=2, steps=1)
    stopped = await bounded(team.boss(0.001).arun("go", run_id="boss"))
    share = Share(counted_usd=0.0, together=True, others=True, raised=True)
    assert len(stopped.waiting_children) == 2
    for waits in stopped.waiting_children:
        log = await team.journal.load(waits.run_id)
        asks = ToolContext(
            "boss", waits.call_id, 1, waits.run_id, budget_left_usd=0.0, _share=share
        )
        result = await bounded(team.child.arun(run_id=waits.run_id, parent=asks))
        assert result.stop_reason is StopReason.BUDGET
        assert await team.journal.load(waits.run_id) == log


async def test_an_agent_that_can_get_no_more_is_not_asked_for_ever():
    """All that is left is a rounding error. An agent given that would do nothing, and be asked again, without an end."""
    team = Team(steps=9)
    stopped = await bounded(team.boss(0.02).arun("go", run_id="boss"))
    (waits,) = stopped.waiting_children
    short = await team.child.aget(waits.run_id)
    assert short is not None and short.cost_usd == 0.02
    child = team.child.as_tool("child", "Works.")
    for left, goes_on in ((1e-12, False), (STEP, True)):
        share = Share(counted_usd=0.02, together=False, others=False, raised=True)
        asks = ToolContext("boss", "c0", 1, waits.run_id, budget_left_usd=left, _share=share)
        assert child._may_get_more(short, asks) is goes_on


async def test_an_agent_that_a_tool_stopped_is_over_whatever_is_left():
    """A tool of each agent said that it had done enough, with the stop reason ``budget``. That is an end, and not a share that ran out: the agents are not gone on with."""
    team = Team(agents=2)

    def enough() -> StopRun:
        return StopRun("that is enough", stop_reason=StopReason.BUDGET)

    team.child = Agent(
        "child",
        provider=FakeLLM(*[calls(call("enough", {}, id="e"), cost_usd=STEP)] * 2),
        tools=[tool(enough, description="Stop.")],
        journal=team.journal,
        **AS_PRICED,
    )
    result = await bounded(team.boss(1.0).arun("go"))
    assert result.ok and not events_of(result, ChildrenWaiting)
    assert [e.error for e in events_of(result, ToolFinished)] == ["exception"] * 2
    assert len(await team.children()) == 2


async def test_an_agent_short_of_money_and_of_turns_ends_at_its_turns():
    """Two agents used their shares up, and their one model call. With more money each of them ends at ``max_turns``, and that is what the model reads."""
    team = Team(agents=2, steps=1, max_turns=1)
    result = await bounded(team.boss(0.031).arun("go"))
    said = [e.output for e in events_of(result, ToolFinished)]
    assert result.ok and len(said) == 2 and all("max_turns" in text for text in said), said


async def test_a_share_is_in_the_childs_log_and_not_in_that_of_an_agent_alone():
    """The rule holds whoever goes on with the child's run. A record without a share keeps the bytes it had before shares existed."""
    side_by_side, alone = Team(agents=2), Team(agents=1)
    await bounded(side_by_side.boss(1.0).arun("go"))
    await bounded(alone.boss(1.0).arun("go"))
    assert [run.share_usd for run in await side_by_side.children()] == [0.5, 0.5]
    (run,) = await alone.children()
    assert run.share_usd is None and run.started is not None
    assert "share_usd" not in run.started.model_dump_json()


class Tree:
    """Agents that call agents. ``steps``: how many steps each task takes, by its name; the agent of
    task "t" hands "t.0", "t.1" and so on out in its first reply, each to an agent of its own. Tasks
    in ``gated`` ask a person before each step. A model call costs ``STEP``, or ``cost`` of a task,
    and none can cost more than ``STEP``. Each step costs ``paid``, and says at most ``STEP``."""

    def __init__(
        self,
        steps: Mapping[str, int],
        *,
        gated: tuple[str, ...] = (),
        cost: Mapping[str, float] | None = None,
        paid: float = 0.0,
        **settings: Any,
    ) -> None:
        self.steps, self.gated, self.cost, self.paid = steps, gated, cost or {"t": 0.0}, paid
        self.done: list[str] = []
        self.spent = 0.0  # by every model call that was made, whatever a log says
        self.journal = MemoryJournal()
        self.settings = settings
        self.depth = max(name.count(".") for name in steps)

    def _works(self, request: ModelRequest) -> ModelResponse:
        task = str(request.messages[0].content)
        done = sum(message.role == "assistant" for message in request.messages)
        cost = self.cost.get(task, STEP)
        self.spent += cost
        depth = task.count(".") + 1
        below = [n for n in self.steps if n.startswith(f"{task}.") and n.count(".") == depth]
        if below and done == 0:
            asked = (call("agent", {"input": name}, id=f"a{name}") for name in below)
            return calls(*asked, cost_usd=cost)
        step = done - bool(below)
        if step < self.steps[task]:
            name = "gated" if task in self.gated else "step"
            return calls(call(name, {"name": f"{task}/{step}"}, id=f"s{step}"), cost_usd=cost)
        return reply("report", cost_usd=cost)

    def agent(self, depth: int = 0, budget: float | None = None) -> Agent:
        """The agent of a task at ``depth``; the top one has 0."""

        def step(name: str) -> ToolResult:
            self.done.append(name)
            self.spent += self.paid
            return ToolResult("did it", cost_usd=self.paid)

        most: dict[str, Any] = {
            "description": "Do a step.",
            "max_cost_usd": STEP if self.paid else None,
        }
        tools: list[Any] = [tool(step, **most)]
        if self.gated:  # such a tool acts, and so does an agent that has one
            tools.append(tool(step, name="gated", requires_approval=True, **most))
        if depth < self.depth:
            tools.append(self.agent(depth + 1).as_tool("agent", "Works."))
        return Agent(
            "child",
            provider=FakeLLM(*[self._works] * 500),
            tools=tools,
            journal=self.journal,
            budget_usd=budget,
            max_turns=50,
            **AS_PRICED,
            **self.settings,
        )

    async def run(self, budget: float, raised: float | None = None) -> RunResult:
        """The top task's run, begun with ``budget``, or gone on with after a raise."""
        if raised is None and "top" not in self.journal.run_ids():
            return await bounded(self.agent(budget=budget).arun("t", run_id="top"))
        raises = RunLimits(budget_usd=raised) if raised is not None else None
        return await bounded(self.agent(budget=budget).arun(run_id="top", raise_limits=raises))

    def in_full(self) -> list[str]:
        return sorted(f"{task}/{n}" for task, steps in self.steps.items() for n in range(steps))


@pytest.mark.proof(SHARES)
async def test_agents_of_agents_side_by_side_pass_the_budget_by_one_call():
    """Four agents, whose own replies are free, each called one that needs two calls of $0.01, with $0.0401 for all. Each share is enough for one call. It was not handed on, so each of the four was under the rule of an agent alone, and made the second one as well: $0.08."""
    leads = [f"t.{n}" for n in range(4)]
    tree = Tree(
        {"t": 0} | dict.fromkeys(leads, 0) | {f"{lead}.0": 1 for lead in leads},
        cost={"t": 0.0} | dict.fromkeys(leads, 0.0),
    )
    result = await tree.run(0.0401)
    assert result.stop_reason is StopReason.BUDGET
    assert tree.spent == pytest.approx(0.05) == result.cost_usd


@pytest.mark.proof(SHARES)
async def test_an_agent_that_goes_on_late_gets_what_is_left_and_not_its_old_share():
    """Two agents had $0.027 each, too little for the three that each of them called. The first goes on alone and spends $0.05 of the $0.054. The second still had its $0.027 in its log, and spent it: $0.08 in all."""
    first = {"t.0": 0, "t.0.0": 1, "t.0.1": 1, "t.0.2": 0}
    tree = Tree(
        {"t": 0, **first, "t.1": 0} | {f"t.1.{n}": 3 for n in range(3)},
        cost={"t": 0.0, "t.0": 0.0, "t.1": 0.0},
    )
    result = await tree.run(0.054)
    assert result.stop_reason is StopReason.BUDGET
    assert tree.spent == pytest.approx(0.06) == result.cost_usd


@pytest.mark.proof(HELD)
async def test_what_an_agent_that_waits_for_a_person_may_still_spend_is_given_to_nobody_else():
    """One of two agents waits for an approval with $0.04 of its $0.05 unspent. The other one used its share up, and went on with all the money there was, the $0.04 included. Then the person said yes, and it was spent a second time."""
    tree = Tree({"t": 0, "t.0": 3, "t.1": 9}, gated=("t.0",), sequential_side_effects=False)
    paused = await tree.run(0.1001)
    assert paused.stop_reason is StopReason.NEEDS_APPROVAL
    (waits,) = (w for w in paused.waiting_children if w.stop_reason is StopReason.NEEDS_APPROVAL)
    assert waits.holds_usd == pytest.approx(0.04, abs=1e-4)
    for _ in range(3):
        child = await tree.agent(1).aget(waits.run_id)
        assert child is not None and child.pending_approvals
        said = {asked.id: True for asked in child.pending_approvals}
        await bounded(tree.agent(1).arun(run_id=waits.run_id, approvals=said))
        assert tree.spent < 0.1001 + STEP
    result = await tree.run(0.1001)
    assert result.stop_reason is StopReason.BUDGET and tree.spent < 0.1001 + STEP
    done = await tree.run(0.1001, raised=1.0)
    assert done.ok and sorted(tree.done) == tree.in_full()


async def say_yes(tree: Tree, rng: random.Random | None = None, *, every: bool = False) -> int:
    """A person approves what the agents of the tree wait for, and goes on with their runs: all of them, or with ``rng`` a few in any order. ``every``: also with those that are only open. Returns how many."""
    waiting = []
    for run_id in tree.journal.run_ids():
        stands = await tree.agent().aget(run_id)
        if stands is None or stands.finished:
            continue
        if stands.pending_approvals or (every and run_id != "top"):
            started = stands.events[0]
            assert isinstance(started, RunStarted) and isinstance(started.input, str)
            said = {asked.id: True for asked in stands.pending_approvals}
            waiting.append((run_id, started.input.count("."), said))
    if rng is not None:
        waiting = rng.sample(waiting, rng.randint(1, len(waiting)) if waiting else 0)
    for run_id, depth, said in waiting:
        await bounded(tree.agent(depth).arun(run_id=run_id, approvals=said))
    return len(waiting)


@pytest.mark.proof(HELD)
async def test_a_raise_is_shared_by_agents_that_both_wait_for_a_person():
    """Two agents wait, and the caller's budget goes from $0.05 to $0.10. Each is given its part of the raise, and not what the other one still holds."""
    tree = Tree({"t": 0, "t.0": 9, "t.1": 9}, gated=("t.0", "t.1"), sequential_side_effects=False)
    assert (await tree.run(0.05)).stop_reason is StopReason.NEEDS_APPROVAL
    assert (await tree.run(0.05, raised=0.1)).stop_reason is StopReason.NEEDS_APPROVAL
    while await say_yes(tree):  # on their own, without their caller
        assert tree.spent < 0.1 + STEP
    result = await tree.run(0.05)
    while result.stop_reason is StopReason.NEEDS_APPROVAL:
        assert await say_yes(tree)
        result = await tree.run(0.05)
    assert result.stop_reason is StopReason.BUDGET and 0.1 <= tree.spent + 1e-9 < 0.1 + STEP


@pytest.mark.proof(MONEY_DECIDED)
async def test_an_agent_in_the_middle_that_goes_on_with_one_that_ran_short_replays():
    """COST-R4: a person went on with both agents of an agent that had only a share. One of them answered, and the other ran short. Its caller took the answer and went on with the short one in the same arun. The log does not say that the first was over by then, and a replay that took it for one still at work ended the run there, for want of money."""
    tree = Tree(
        {"t": 0, "t.0": 0, "t.0.0": 3, "t.0.1": 1, "t.1": 0},
        gated=("t.0.0", "t.0.1"),
        cost={"t": 0.0, "t.0.1": 0.002},
        sequential_side_effects=False,
    )
    result = await tree.run(0.1)
    while result.stop_reason is StopReason.NEEDS_APPROVAL:
        while await say_yes(tree):  # on their own, without their callers
            pass
        result = await tree.run(0.1)
    assert result.ok, result.error
    waits = [w for w in events_of(result, ChildrenWaiting) for w in w.children]
    middle = next(w.run_id for w in waits if w.call_id == "at.0")
    for run_id, depth in (("top", 0), (middle, 1)):
        found = await areplay(tree.agent(depth, 0.1 if not depth else None), run_id)
        assert found.ok, found.text()


class RefusesOnce(MemoryJournal):
    """A log that refuses one record for each of ``refuses``, in that order: the first one it says
    yes to."""

    def __init__(self) -> None:
        super().__init__()
        self.refuses: list[Callable[[str, Record], bool]] = []

    async def append(self, run_id: str, record: Record, *args: Any, **kwargs: Any) -> None:
        if self.refuses and self.refuses[0](run_id, record):
            self.refuses.pop(0)
            raise StorageError("disk full for a moment")
        await super().append(run_id, record, *args, **kwargs)


@pytest.mark.proof(HELD)
async def test_what_a_waiting_agent_has_spent_is_not_held_for_it_any_more():
    """An agent waited and held $0.08. It went on, spent $0.03, and the process died: the log had what it spent, and not yet what it still held. It was then given the $0.08 again, on top."""
    tree = Tree({"t": 0, "t.0": 20, "t.0.0": 1, "t.1": 0}, gated=("t.0.0",))
    journal = tree.journal = RefusesOnce()
    await tree.run(0.015)
    paused = await tree.run(0.015, raised=0.1)
    assert paused.stop_reason is StopReason.NEEDS_APPROVAL
    (waits,) = paused.waiting_children
    assert waits.holds_usd == pytest.approx(0.08)
    assert await say_yes(tree) == 1
    steps = itertools.count()

    def third_step(run_id: str, record: Record) -> bool:
        return (
            isinstance(record.event, ToolFinished) and run_id == waits.run_id and next(steps) == 3
        )

    journal.refuses = [
        third_step,
        lambda run_id, record: run_id == "top" and isinstance(record.event, ChildrenWaiting),
    ]
    with pytest.raises(StorageError):
        await tree.run(0.015)
    assert not journal.refuses and tree.spent > 0.05
    result = await tree.run(0.015)
    assert result.stop_reason is StopReason.BUDGET
    assert result.cost_usd == pytest.approx(tree.spent) and tree.spent < 0.1 + STEP


@pytest.mark.proof(HELD)
async def test_what_the_last_waiting_agent_has_spent_is_not_held_for_it_either():
    """The same, once the other agent has its result. One open call needs no look at its agent's log, so only the caller's own log says that what it held is spent: it spent $0.12 of $0.10."""
    steps = {"t": 0, "t.0": 20, "t.0.0": 1, "t.1": 3}
    tree = Tree(steps, gated=("t.0.0",), sequential_side_effects=False)
    journal = tree.journal = RefusesOnce()
    paused = await tree.run(0.1)
    assert paused.stop_reason is StopReason.NEEDS_APPROVAL
    (waits,) = paused.waiting_children
    assert waits.holds_usd == pytest.approx(0.03)
    assert await say_yes(tree) == 1
    journal.refuses = [
        lambda run_id, record: run_id == "top" and isinstance(record.event, ChildrenWaiting)
    ]
    with pytest.raises(StorageError):
        await tree.run(0.1)
    assert not journal.refuses and tree.spent == pytest.approx(0.09)
    result = await tree.run(0.1)
    assert result.stop_reason is StopReason.BUDGET
    assert result.cost_usd == pytest.approx(tree.spent) and tree.spent < 0.1 + STEP


def beside_a_dear_tool(tree: Tree, budget: float, at_once: int | None = None) -> Agent:
    """An agent whose one reply asks for "t.0", for a tool that costs $1 and says so only when it is done, and for "t.1"."""

    def buy() -> ToolResult:
        return ToolResult("bought", cost_usd=1.0)

    asked = calls(
        call("agent", {"input": "t.0"}, id="a0"),
        call("buy", {}, id="b"),
        call("agent", {"input": "t.1"}, id="a1"),
        cost_usd=0.0,
    )
    return Agent(
        "top",
        provider=FakeLLM(asked, reply("done", cost_usd=0.0)),
        tools=[tree.agent(1).as_tool("agent", "Works."), tool(buy, description="Buy.")],
        journal=tree.journal,
        prices={"top": FREE},
        budget_usd=budget,
        sequential_side_effects=False,
        max_parallel_tools=at_once,
    )


@pytest.mark.proof(HELD)
async def test_no_agent_starts_while_another_one_waits_for_a_person():
    """One agent waited for an approval, and a tool beside it spent the whole budget, so the second agent of the reply never started. After a raise it does not start either, until the first one is done."""
    tree = Tree({"t": 0, "t.0": 1, "t.1": 1}, gated=("t.0",))
    top = beside_a_dear_tool(tree, 0.5, at_once=1)
    assert not (await bounded(top.arun("go", run_id="top"))).ok
    raised = RunLimits(budget_usd=2.0)
    waits = await bounded(top.arun(run_id="top", raise_limits=raised))
    assert waits.stop_reason is StopReason.NEEDS_APPROVAL
    assert len(tree.journal.run_ids()) == 2  # the top one's, and that of the agent that waits
    assert await say_yes(tree) == 1
    assert (await bounded(top.arun(run_id="top"))).ok and sorted(tree.done) == tree.in_full()


@pytest.mark.proof(HELD)
async def test_an_agent_whose_log_cannot_be_read_keeps_its_whole_share():
    """An agent's log failed in the middle of its run. Nobody can say what it has left, so all it was given stays its own."""

    class Fails(MemoryJournal):
        failed = ""

        async def append(self, run_id: str, record: Record, *args: Any, **kwargs: Any) -> None:
            if not self.failed and run_id != "top" and isinstance(record.event, ToolFinished):
                self.failed = run_id
            self._check(run_id)
            await super().append(run_id, record, *args, **kwargs)

        async def load(self, run_id: str) -> list[Record]:
            self._check(run_id)
            return await super().load(run_id)

        def _check(self, run_id: str) -> None:
            if run_id == self.failed:
                raise StorageError("no such disk")

    tree = Tree({"t": 0, "t.0": 1, "t.1": 1})
    journal = tree.journal = Fails()
    with pytest.raises(StorageError):
        await tree.run(0.1)
    result = await tree.agent().aget("top")
    assert result is not None and not result.finished
    (waits,) = result.waiting_children
    assert waits.run_id == journal.failed and waits.holds_usd == pytest.approx(0.05)


@pytest.mark.proof(HELD)
@pytest.mark.parametrize("pairs", [1, 4, 8])
async def test_agents_beside_others_that_wait_for_a_person_pass_the_budget_by_one_call(pairs: int):
    """Each of eight agents ran one that waits for a person and one that always wants more. Those went on with what the waiting ones had left, each passed the budget by a call, and the next one still had its whole share: 8.4 calls too many."""
    leads = [f"t.{n}" for n in range(1, pairs + 1)]
    tree = Tree(
        {"t": 0, "t.0": 40}
        | dict.fromkeys(leads, 0)
        | {f"{lead}.0": 1 for lead in leads}
        | {f"{lead}.1": 40 for lead in leads},
        gated=tuple(f"{lead}.0" for lead in leads),
        cost={"t": 0.0} | dict.fromkeys(leads, 0.0) | {f"{lead}.0": 0.0001 for lead in leads},
        sequential_side_effects=False,
        max_parallel_tools=None,
        loop_limit=None,
    )
    budget = 2 * (pairs + 1) * (0.01 * (pairs + 1) + 0.0004)
    result = await tree.run(budget)
    while result.stop_reason is StopReason.NEEDS_APPROVAL:
        assert await say_yes(tree) and tree.spent < budget + STEP
        result = await tree.run(budget)
    assert result.stop_reason is StopReason.BUDGET
    assert budget <= tree.spent < budget + STEP


@pytest.mark.proof(HELD)
async def test_an_agent_that_used_its_share_up_after_an_approval_goes_on():
    """The person went on with an agent's run, which did its step and had no share left for the next call. Its caller took that for its end, and told the model that it had failed, with money left."""
    tree = Tree({"t": 0, "t.0": 0, "t.1": 1}, gated=("t.1",), sequential_side_effects=False)
    assert (await tree.run(0.031)).stop_reason is StopReason.NEEDS_APPROVAL
    assert await say_yes(tree) == 1 and tree.done == ["t.1/0"] and tree.spent == 2 * STEP
    result = await tree.run(0.031)
    assert result.ok and not [e for e in events_of(result, ToolFinished) if e.error is not None]
    assert tree.spent == pytest.approx(3 * STEP)


@pytest.mark.parametrize("cents", range(1, 13))
async def test_a_budget_that_is_spent_to_the_cent_is_spent(cents: int):
    """Ten times $0.01 adds up to a little less than $0.10. The rest, a rounding error, bought one more call; or an agent that got it did nothing with it, and its caller read that it had failed."""
    team = Team(agents=3, steps=3)
    budget = cents / 100
    first = await bounded(team.boss(budget).arun("go", run_id="boss"))
    failed = [e for e in events_of(first, ToolFinished) if e.error is not None]
    assert not failed and first.cost_usd == pytest.approx(budget, abs=1e-9)
    assert first.stop_reason is StopReason.BUDGET  # $0.12 is what the three need in all
    raised = RunLimits(budget_usd=1.0)
    done = await bounded(team.boss(budget).arun(run_id="boss", raise_limits=raised))
    assert done.ok and len(team.done) == 9 == len(set(team.done))


class Stalls(MemoryJournal):
    """Holds the agents of a ``Team`` up: a task that ``after`` names hangs in its step of that
    number. So a test knows how far each of them was when the process died."""

    def __init__(self) -> None:
        super().__init__()
        self.after: dict[str, int] = {}
        self.no_result = False  # the process dies before it stores what the agents cost and said
        self.no_end = False  # the process dies before the agents write down that they ended
        self.no_waits = ""  # the process dies before the agent of this task writes that it waits
        self.broken = ""  # the task whose log cannot be read
        self._task: dict[str, str] = {}
        self._moved = 0

    async def before(self, step: str) -> None:
        task, number = step.split("/")
        if int(number) == self.after.get(task):
            await asyncio.Event().wait()

    async def append(self, run_id: str, record: Record, *args: Any, **kwargs: Any) -> None:
        self._moved += 1
        event = record.event
        if isinstance(event, RunStarted):
            self._task[run_id] = event.input or ""
        ended = isinstance(event, ToolFinished) and event.name == "child"
        if self.no_result and (ended or (isinstance(event, ToolSpent) and event.child_run_id)):
            await self._all_others()
            raise StorageError("the process died")
        if self.no_end and isinstance(event, RunFinished):
            await self._all_others()
            raise StorageError("the process died")
        if isinstance(event, ChildrenWaiting) and self._task[run_id] == self.no_waits:
            raise StorageError("the process died")
        await super().append(run_id, record, *args, **kwargs)

    async def _all_others(self) -> None:
        """Until every other agent is as far as it gets."""
        still = -1
        while still != self._moved:
            still = self._moved
            for _ in range(200):
                await asyncio.sleep(0)

    async def load(self, run_id: str) -> list[Record]:
        if self.broken and self._task.get(run_id) == self.broken:
            raise StorageError("no such disk")
        return await super().load(run_id)

    async def let_die(self, running: Awaitable[Any]) -> None:
        """Drive ``running`` until nothing moves any more, and end it as a dying process does."""
        task = asyncio.ensure_future(running)
        await self._all_others()
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError, StorageError):
            await task
        _costs._runs.clear()  # what the process had in memory only
        _costs._waiting.clear()


async def replays(agent: Agent) -> bool:
    """Whether the run replays as it was recorded, whatever died in it."""
    found = await areplay(agent, "boss")
    assert found.ok, found.text()
    return True


def team_that_stalls(agents: int, **settings: Any) -> tuple[Team, Stalls]:
    """Agents that would each spend any budget alone, unless ``longer`` says how far one goes."""
    journal = Stalls()
    limits = {"loop_limit": None, "max_turns": 1_000}
    return Team(agents, 200, journal=journal, before=journal.before, **limits, **settings), journal


@pytest.mark.proof(SHARES_ONCE)
@pytest.mark.parametrize("acts", [False, True], ids=["reads", "acts"])
@pytest.mark.parametrize("agents", [2, 4, 8])
async def test_a_process_that_dies_gives_no_share_out_twice(agents: int, acts: bool):
    """Half of the agents had used their share up when the process died, and the others had hardly begun. The caller's log said none of that: the next process shared out what looked left, while those others still had their first share. $1.25 of a $1.00 budget."""
    team, journal = team_that_stalls(agents, acts=acts)
    journal.after = {f"t{n}": 1 for n in range(agents // 2, agents)}
    boss = {"sequential_side_effects": False}
    await bounded(journal.let_die(team.boss(1.0, **boss).arun("go", run_id="boss")))
    journal.after = {}
    result = await bounded(team.boss(1.0, **boss).arun(run_id="boss"))
    assert await replays(team.boss(1.0, **boss))
    spent = sum(run.cost_usd for run in await team.children())
    assert result.stop_reason is StopReason.BUDGET and result.cost_usd == pytest.approx(spent)
    assert 1.0 - STEP < spent < 1.0 + STEP
    assert len(team.done) == len(set(team.done))


@pytest.mark.proof(SHARES_ONCE)
@pytest.mark.parametrize("agents", [2, 4])
async def test_a_raise_and_one_more_death_give_no_share_out_twice(agents: int):
    """All of them were cut off, and the next process wrote down what each held. A raise gave each of them more, in its own log, and that process died too. The one after it took what was written down for what they hold: $2.18 of a raised $2.00."""
    team, journal = team_that_stalls(agents)
    names, boss = [f"t{n}" for n in range(agents)], {"sequential_side_effects": False}
    journal.after = dict.fromkeys(names, 1)
    await bounded(journal.let_die(team.boss(0.5, **boss).arun("go", run_id="boss")))
    journal.after = dict.fromkeys(names[1:], 2)  # the first one uses its share of the raise up
    raised = RunLimits(budget_usd=1.0)
    raising = team.boss(0.5, **boss).arun(run_id="boss", raise_limits=raised)
    await bounded(journal.let_die(raising))
    journal.after = {}
    result = await bounded(team.boss(0.5, **boss).arun(run_id="boss"))
    assert await replays(team.boss(0.5, **boss))
    spent = sum(run.cost_usd for run in await team.children())
    assert result.stop_reason is StopReason.BUDGET and result.cost_usd == pytest.approx(spent)
    assert 1.0 - STEP < spent < 1.0 + STEP


@pytest.mark.proof(SHARES_ONCE)
async def test_a_small_raise_after_a_death_shares_out_only_what_is_left():
    """One agent had spent $0.23 of its $0.25 when the process died, and the other one $0.02. The next process had a raise of $0.02 to share out. It must count those $0.25 first: with them taken for money that is left, the second agent was given $0.36, and $0.61 of $0.52 was spent."""
    team, journal = team_that_stalls(2)
    journal.after = {"t0": 22, "t1": 1}
    await bounded(journal.let_die(team.boss(0.5).arun("go", run_id="boss")))
    assert sorted(run.cost_usd for run in await team.children()) == pytest.approx([0.02, 0.23])
    journal.after = {}
    raised = RunLimits(budget_usd=0.52)
    result = await bounded(team.boss(0.5).arun(run_id="boss", raise_limits=raised))
    spent = sum(run.cost_usd for run in await team.children())
    assert result.stop_reason is StopReason.BUDGET and result.cost_usd == pytest.approx(spent)
    assert 0.52 - STEP < spent < 0.52 + STEP
    assert await replays(team.boss(0.5))


class Tall(Team):
    """The boss hands ``tasks`` to agents that work, and after them one to an agent in the middle,
    which hands ``below`` out. Two of its calls run at a time."""

    def __init__(
        self,
        journal: Stalls,
        steps: int = 200,
        *,
        below: tuple[str, ...] = ("t0", "t2"),
        tasks: tuple[str, ...] = ("t1", "t3"),
        **settings: Any,
    ) -> None:
        super().__init__(3, steps, journal=journal, before=journal.before, **settings)
        self.below, self.tasks = below, tasks
        self.middle = Agent(
            "middle",
            provider=FakeLLM(*[self._hands_on] * 9),
            tools=[self.child.as_tool("child", "Works.")],
            journal=journal,
            prices={"middle": FREE},
            sequential_side_effects=False,
        )

    def _hands_on(self, request: ModelRequest) -> ModelResponse:
        if request.messages[-1].role == "tool":
            return reply("done", cost_usd=0.0)
        asked = (call("child", {"input": t}, id=f"b{n}") for n, t in enumerate(self.below))
        return calls(*asked, cost_usd=0.0)

    def _asks(self, request: ModelRequest) -> ModelResponse:
        if request.messages[-1].role == "tool":
            return reply("done", cost_usd=0.0)
        asked = (call("child", {"input": t}, id=t) for t in self.tasks)
        return calls(*asked, call("middle", {"input": "m"}, id="m"), cost_usd=0.0)

    def boss(self, budget: float | None, **settings: Any) -> Agent:
        tools = [self.middle.as_tool("middle", "Leads."), self.child.as_tool("child", "Works.")]
        return Agent(
            "boss",
            provider=FakeLLM(*[self._asks] * 9),
            tools=tools,
            journal=self.journal,
            prices={"boss": FREE},
            budget_usd=budget,
            sequential_side_effects=False,
            max_parallel_tools=2,
            **settings,
        )

    async def spent(self) -> float:
        """By the agents that work: the others' replies are free."""
        return sum(r.cost_usd for r in await self.children() if r.started.model == "child")


@pytest.mark.proof(SHARES_ONCE)
async def test_an_agent_in_the_middle_does_not_end_while_one_of_its_own_holds_money():
    """Both agents of the one in the middle had used their shares up. A raise reached it, it went on with the first of them, and the process died. Its log said that both were short, so the next process ended it at once, and what the first one held was given to the next agent: $1.21 of $1.00."""
    journal = Stalls()
    team = Tall(journal, longer={"t1": 40, "t3": 35}, loop_limit=None, max_turns=1_000)
    journal.after, journal.no_waits = {"t1": 1}, "m"
    await bounded(journal.let_die(team.boss(0.3).arun("go", run_id="boss")))
    journal.after, journal.no_waits = {"t0": 6, "t1": 2}, ""
    raising = team.boss(0.3).arun(run_id="boss", raise_limits=RunLimits(budget_usd=1.0))
    await bounded(journal.let_die(raising))
    journal.after = {}
    result = await bounded(team.boss(0.3).arun(run_id="boss"))
    spent = await team.spent()
    assert result.stop_reason is StopReason.BUDGET and result.cost_usd == pytest.approx(spent)
    assert 1.0 - STEP < spent < 1.0 + STEP
    assert await replays(team.boss(0.3))
    (middle,) = [run for run in await team.children() if run.started.model == "middle"]
    found = await areplay(team.middle, middle.started.run_id)
    assert found.ok, found.text()


@pytest.mark.proof(SHARES_ONCE)
@pytest.mark.parametrize("seed", range(20))
async def test_processes_that_die_again_and_again_give_no_share_out_twice(seed: int):
    """As above, with agents that are anywhere in their work each time the process dies."""
    rng = random.Random(seed)
    agents, budget = rng.randint(2, 6), rng.choice([0.1, 0.3, 0.5])
    team, journal = team_that_stalls(agents)
    for died in range(rng.randint(1, 4)):
        # One at least stands still, so that something is running when the process dies.
        stuck = rng.sample(range(agents), rng.randint(1, agents))
        journal.after = {f"t{n}": rng.randint(died + 1, 8) for n in stuck}
        journal.after[f"t{stuck[0]}"] = died + 1
        started = {} if died else {"input": "go"}
        await bounded(journal.let_die(team.boss(budget).arun(run_id="boss", **started)))
    journal.after = {}
    result = await bounded(team.boss(budget).arun(run_id="boss"))
    assert await replays(team.boss(budget))
    spent = sum(run.cost_usd for run in await team.children())
    assert result.stop_reason is StopReason.BUDGET and result.cost_usd == pytest.approx(spent)
    assert spent < budget + STEP


def paid_step(most: float, costs: list[float], ran: list[int]) -> Any:
    async def paid(n: int, ctx: ToolContext) -> str:
        cost = costs.pop(0)
        ran.append(n)
        for _ in range(50):  # so that all of those that may start have started
            await asyncio.sleep(0)
        await ctx.report_cost(cost)
        return "ok"

    return tool(paid, description="Pays.", max_cost_usd=most)


@pytest.mark.proof(SHARES_ONCE)
@pytest.mark.parametrize("agents", ["open", "over", "open-again"])
async def test_after_a_crash_paid_calls_do_not_get_what_the_agents_have(agents: str):
    """Four of twenty paid calls ran, and no fifth would have fitted beside them. So the agents started, with all that was left. Then the process died. The next one ran more paid calls first, with the money that the agents held, or had spent when nobody had written it down: $1.87 of $1.00. ``open-again``: an agent that had used its share up goes on, with all that is left by then, as the process dies."""
    journal = Stalls()
    steps, cheap = {"open": (200, 4), "over": (39, 4), "open-again": (200, 6)}[agents]
    team = Team(
        2,
        steps,
        longer={"t0": 0} if agents == "open-again" else None,
        journal=journal,
        before=journal.before,
        loop_limit=None,
        max_turns=1_000,
    )
    journal.no_result = agents == "over"
    journal.after = {"open": {"t0": 5, "t1": 5}, "over": {}, "open-again": {"t1": 50}}[agents]
    ran: list[int] = []
    costs = [0.05] * cheap + [0.29] * 14

    def asks(request: ModelRequest) -> ModelResponse:
        if request.messages[-1].role == "tool":
            return reply("done", cost_usd=0.0)
        tasks = [call("child", {"input": f"t{n}"}, id=f"c{n}") for n in range(2)]
        paid = [call("paid", {"n": n}, id=f"p{n}") for n in range(20)]
        return calls(*tasks, *paid, cost_usd=0.0)

    def boss() -> Agent:
        return Agent(
            "boss",
            provider=FakeLLM(*[asks] * 3),
            tools=[team.child.as_tool("child", "Works."), paid_step(0.30, costs, ran)],
            journal=journal,
            prices={"boss": FREE},
            budget_usd=1.0,
        )

    await bounded(journal.let_die(boss().arun("go", run_id="boss")))
    assert len(ran) == cheap
    journal.after, journal.no_result = {}, False
    result = await bounded(boss().arun(run_id="boss"))
    assert await replays(boss())
    spent = sum(run.cost_usd for run in await team.children())
    spent += cheap * 0.05 + (len(ran) - cheap) * 0.29
    assert result.cost_usd == pytest.approx(spent) and spent < 1.0 + 0.30


@pytest.mark.proof(SHARES_ONCE)
@pytest.mark.parametrize("sequential", [False, True])
async def test_a_slow_read_beside_an_agent_runs_again_after_a_crash(sequential: bool):
    """The process died while both ran, and only the agent has a log of its own. The next process goes on with it first, and then reads again."""
    journal = Stalls()
    team = Team(1, 3, journal=journal, before=journal.before)
    dead = [True]

    async def look() -> str:
        if dead:
            await asyncio.Event().wait()
        return "seen"

    def asks(request: ModelRequest) -> ModelResponse:
        if request.messages[-1].role == "tool":
            return reply("done", cost_usd=0.0)
        return calls(
            call("look", {}, id="l"), call("child", {"input": "t0"}, id="c0"), cost_usd=0.0
        )

    def boss() -> Agent:
        return Agent(
            "boss",
            provider=FakeLLM(*[asks] * 3),
            tools=[tool(look, description="Look."), team.child.as_tool("child", "Works.")],
            journal=journal,
            prices={"boss": FREE},
            budget_usd=1.0,
            sequential_side_effects=sequential,
        )

    journal.after = {"t0": 1}
    await bounded(journal.let_die(boss().arun("go", run_id="boss")))
    journal.after = {}
    dead.clear()
    result = await bounded(boss().arun(run_id="boss"))
    assert result.ok and result.cost_usd == pytest.approx(4 * STEP)
    assert [event.call_id for event in events_of(result, ToolFinished)] == ["c0", "l"]
    assert await replays(boss())


class Twins(Team):
    """The boss asks for one task twice in its reply."""

    def _asks(self, request: ModelRequest) -> ModelResponse:
        if request.messages[-1].role == "tool":
            return reply("done", cost_usd=0.0)
        return calls(*[call("child", {"input": "t0"}, id=c) for c in ("c0", "c1")], cost_usd=0.0)


@pytest.mark.proof(SHARES)
@pytest.mark.parametrize("sequential", [False, True])
async def test_two_calls_with_one_task_go_on_when_their_share_was_too_small(sequential: bool):
    """The task needs $0.07, and each call was given $0.05 of $0.10. The first one was to go on last, with all that is left, and its copy was started before it: a log that no run can write, so the run failed for good."""
    team = Twins(2, 6, acts=True)
    boss = {"sequential_side_effects": sequential}
    result = await bounded(team.boss(0.1, **boss).arun("go", run_id="boss"))
    assert result.ok and result.cost_usd == pytest.approx(7 * STEP)
    assert team.done == [f"t0/{n}" for n in range(6)]
    assert await replays(team.boss(0.1, **boss))


@pytest.mark.proof(SHARES)
async def test_two_calls_with_one_task_wait_for_more_in_an_agent_with_a_share_too():
    """The agent that asked for the task twice has a share itself, and that was too small. It ends then, and goes on once its caller has more for it. It did not see that the second call only waits for the first, and tried to go on with nothing to give: it ended with an internal error, and its work was lost."""
    longer = {"t1": 2, "t3": 2}
    team = Tall(Stalls(), 6, below=("t0", "t0"), longer=longer, acts=True)
    result = await bounded(team.boss(0.2).arun("go", run_id="boss"))
    assert result.ok
    assert result.cost_usd == pytest.approx((7 + 3 + 3) * STEP) == await team.spent()
    others = [f"t{task}/{n}" for task in (1, 3) for n in range(2)]
    assert sorted(team.done) == [f"t0/{n}" for n in range(6)] + others
    assert await replays(team.boss(0.2))


@pytest.mark.proof(SHARES)
@pytest.mark.parametrize("sequential", [False, True])
async def test_two_calls_with_one_task_go_on_after_a_raise(sequential: bool):
    """The budget stopped the one run they share. A raise goes on with it, and both calls get its answer."""
    team = Twins(2, 6, acts=True)
    boss = {"sequential_side_effects": sequential}
    short = await bounded(team.boss(0.05, **boss).arun("go", run_id="boss"))
    assert short.stop_reason is StopReason.BUDGET
    raised = RunLimits(budget_usd=0.2)
    result = await bounded(team.boss(0.05, **boss).arun(run_id="boss", raise_limits=raised))
    assert result.ok and result.cost_usd == pytest.approx(7 * STEP)
    assert team.done == [f"t0/{n}" for n in range(6)]
    assert [e.output for e in events_of(result, ToolFinished)] == ["report on t0"] * 2
    assert await replays(team.boss(0.05, **boss))


@pytest.mark.proof(SHARES_ONCE)
async def test_a_copy_of_an_agents_call_holds_no_share_of_its_own_after_a_crash():
    """Two calls of a reply with the same task are one run. It was open when the process died, and is open once: counted for each of them, it would hold more than there is, and the agent beside it would get nothing."""

    journal = Stalls()
    team = Twins(2, 3, acts=True, journal=journal, before=journal.before)
    boss = {"sequential_side_effects": False}
    for died in range(2):  # the second time, the log says already that the first of them waits
        journal.after = {"t0": died + 1}
        started = {} if died else {"input": "go"}
        await bounded(journal.let_die(team.boss(0.1, **boss).arun(run_id="boss", **started)))
    journal.after = {}
    result = await bounded(team.boss(0.1, **boss).arun(run_id="boss"))
    assert await replays(team.boss(0.1, **boss))
    assert result.ok and result.cost_usd == pytest.approx(4 * STEP)
    assert team.done == ["t0/0", "t0/1", "t0/2"]
    # Two notes, one for each death, since it held less the second time. The copy is in neither.
    waits = [wait.children for wait in events_of(result, ChildrenWaiting)]
    assert [child.call_id for children in waits for child in children] == ["c0", "c0"]
    assert [child.holds_usd for (child,) in waits] == [pytest.approx(h) for h in (0.03, 0.02)]


@pytest.mark.proof(SHARES_ONCE)
async def test_the_agents_logs_are_read_once_each_time_the_run_is_taken_up(
    monkeypatch: pytest.MonkeyPatch,
):
    """A log can be long, and far away. An ``arun`` that starts the agents itself knows how they stand, and one that finds them open asks once, however many steps it then takes."""
    asked: list[str] = []
    stands = AgentTool.stands

    async def counted(self: AgentTool, ctx: ToolContext, **how: bool) -> Any:
        asked.append(ctx.call_id)
        return await stands(self, ctx, **how)

    monkeypatch.setattr(AgentTool, "stands", counted)
    team, journal = team_that_stalls(3, longer={"t1": 2})
    journal.after = {"t1": 1, "t2": 1}
    await bounded(journal.let_die(team.boss(0.3).arun("go", run_id="boss")))
    assert asked == []
    journal.after = {}
    await bounded(team.boss(0.3).arun(run_id="boss"))
    assert asked == ["c0", "c1", "c2"]


@pytest.mark.proof(CANCELLED)
@pytest.mark.parametrize("on_disk", [False, True], ids=["memory", "jsonl"])
@pytest.mark.parametrize("budget", [None, 1.0])
@pytest.mark.parametrize("agents", [1, 2])
async def test_a_cancel_after_a_crash_ends_agents_that_only_read(
    agents: int, budget: float | None, on_disk: bool, tmp_path: Path
):
    """A call to an agent that only reads leaves nothing in the caller's log when the process dies. The cancel ended the caller, with a cost of $0.00, and left the agents open: a scan went on with them, and spent the rest of the budget."""
    journal = JsonlJournal(tmp_path) if on_disk else MemoryJournal()
    dead, stuck = [True], asyncio.Semaphore(0)

    async def before(step: str) -> None:
        if dead and step.endswith("/2"):
            stuck.release()
            await asyncio.Event().wait()

    team = Team(agents, 50, journal=journal, before=before, loop_limit=None, max_turns=100)  # type: ignore[arg-type]
    task = asyncio.ensure_future(team.boss(budget).arun("go", run_id="boss"))
    for _ in range(agents):
        await bounded(stuck.acquire())
    task.cancel()
    with contextlib.suppress(asyncio.CancelledError):
        await task
    _costs._runs.clear()
    _costs._waiting.clear()
    dead.clear()
    cancel = asyncio.Event()
    cancel.set()
    result = await bounded(team.boss(budget).arun(run_id="boss", cancel=cancel))
    assert result.stop_reason is StopReason.CANCELLED
    assert result.cost_usd == pytest.approx(3 * STEP * agents)
    ended = events_of(result, ToolFinished)
    assert [event.call_id for event in ended] == [f"c{n}" for n in range(agents)]
    for event in ended:
        run = await team.child.aget(event.child_run_id or "")
        assert run is not None and run.stop_reason is StopReason.CANCELLED
        assert run.cost_usd == pytest.approx(3 * STEP)
    done = list(team.done)
    await bounded(scan(journal, [team.child, team.boss(budget)], outage_wait=0))
    assert team.done == done
    assert await replays(team.boss(budget))


@pytest.mark.proof(CANCELLED)
async def test_a_cancel_counts_what_an_agent_spent_that_somebody_else_drives():
    """Nobody can end the run of an agent while another caller drives it. Its caller ends all the same, and its cost says what the agent had spent by then."""
    team, journal = team_that_stalls(2)
    journal.after = {"t0": 1, "t1": 1}
    await bounded(journal.let_die(team.boss(1.0).arun("go", run_id="boss")))
    journal.after = {"t0": 3}
    (busy,) = [run for run in await team.children() if run.started.input == "t0"]
    other = asyncio.ensure_future(team.child.arun(run_id=busy.started.run_id))
    await journal._all_others()
    cancel = asyncio.Event()
    cancel.set()
    result = await bounded(team.boss(1.0).arun(run_id="boss", cancel=cancel))
    assert result.stop_reason is StopReason.CANCELLED and not other.done()
    assert result.cost_usd == pytest.approx((4 + 2) * STEP)
    assert [event.call_id for event in events_of(result, ToolFinished)] == ["c1"]
    assert await replays(team.boss(1.0))
    other.cancel()
    with contextlib.suppress(asyncio.CancelledError):
        await other


@pytest.mark.proof(SHARES_ONCE)
async def test_after_a_crash_nothing_is_given_out_while_an_agents_log_cannot_be_read():
    """What such an agent has spent, and still holds, nobody can say. So the run fails as it would when it went on with that agent, before it has started anything."""
    team, journal = team_that_stalls(3)
    journal.after = {"t1": 1, "t2": 1}
    await bounded(journal.let_die(team.boss(0.3).arun("go", run_id="boss")))
    journal.after, done = {}, list(team.done)
    journal.broken = "t2"
    with pytest.raises(StorageError):
        await bounded(team.boss(0.3).arun(run_id="boss"))
    assert team.done == done
    journal.broken = ""
    result = await bounded(team.boss(0.3).arun(run_id="boss"))
    assert result.stop_reason is StopReason.BUDGET
    assert sum(run.cost_usd for run in await team.children()) < 0.3 + STEP


@pytest.mark.proof(SHARES_ONCE)
async def test_a_run_whose_open_agents_spent_the_budget_ends_at_it_in_the_same_arun():
    """Each agent had made its last call and died before it could say that it ran short. Nothing is left, so none of them is gone on with: the run ends, and is not left waiting for them."""
    team, journal = team_that_stalls(2)
    journal.no_end = True
    await bounded(journal.let_die(team.boss(0.1).arun("go", run_id="boss")))
    journal.no_end = False
    assert all(run.finished is None for run in await team.children())
    result = await bounded(team.boss(0.1).arun(run_id="boss"))
    assert result.stop_reason is StopReason.BUDGET and result.cost_usd == pytest.approx(0.1)
    assert {wait.call_id for wait in result.waiting_children} == {"c0", "c1"}
    assert await replays(team.boss(0.1))
    raised = RunLimits(budget_usd=0.12)  # and both go on after a raise
    result = await bounded(team.boss(0.1).arun(run_id="boss", raise_limits=raised))
    assert result.stop_reason is StopReason.BUDGET and result.cost_usd == pytest.approx(0.12)
    assert len(team.done) == len(set(team.done))


@pytest.mark.proof(BELOW)
@pytest.mark.parametrize("between", [1, 2])
@pytest.mark.parametrize("on_disk", [False, True], ids=["memory", "jsonl"])
async def test_a_run_that_ends_counts_what_the_agents_of_its_agents_spent(
    on_disk: bool, between: int, tmp_path: Path
):
    """An agent in the middle handed work on, and the process died before its log said what that had cost. The read beside it had spent the budget, so the next process ended the run at once. Its result said $0.20, and $0.23 was spent: the rest showed only when somebody went on with the run."""
    journal = JsonlJournal(tmp_path) if on_disk else MemoryJournal()
    working, stored, dead = asyncio.Event(), asyncio.Event(), [True]

    async def look(ctx: ToolContext) -> str:
        await working.wait()
        await ctx.report_cost(0.2)
        return "seen"

    async def work() -> str:
        if dead:
            working.set()
            await asyncio.Event().wait()
        return "worked"

    def shown(run_id: str, record: Record) -> None:
        if isinstance(record.event, ToolFinished) and record.event.call_id == "look":
            stored.set()

    def agent(name: str, asks: Any, cost: float, *tools: Any, **settings: Any) -> Agent:
        model = FakeLLM(calls(asks, cost_usd=cost), reply("done", cost_usd=0.0))
        free = {"prices": {name: FREE}, "max_output_tokens": 10}
        return Agent(name, provider=model, tools=tools, journal=journal, **free, **settings)

    works = tool(work, description="Works.")
    hands_on = agent("leaf", call("work", id="w"), 0.03, works)
    for n in range(between):
        below = hands_on.as_tool("below", "Works.")
        hands_on = agent(f"m{n}", call("below", {"input": "go"}, id="b"), 0.0, below)
    asks = calls(call("look", id="look"), call("below", {"input": "go"}, id="b"), cost_usd=0.0)
    model = FakeLLM(asks, reply("done", cost_usd=0.0))

    def boss() -> Agent:
        return Agent(
            "boss",
            provider=model,
            tools=[tool(look, description="Looks."), hands_on.as_tool("below", "Works.")],
            journal=journal,
            prices={"boss": FREE},
            max_output_tokens=10,
            budget_usd=0.1,
            on_event=shown,
        )

    task = asyncio.ensure_future(boss().arun("go", run_id="boss"))
    await bounded(stored.wait())
    task.cancel()
    with contextlib.suppress(asyncio.CancelledError):
        await task
    _costs._runs.clear()
    _costs._waiting.clear()
    dead.clear()
    result = await bounded(boss().arun(run_id="boss"))
    assert result.stop_reason is StopReason.BUDGET
    assert result.cost_usd == pytest.approx(0.23)
    assert await replays(boss())
    raised = RunLimits(budget_usd=1.0)
    result = await bounded(boss().arun(run_id="boss", raise_limits=raised))
    assert result.ok and result.cost_usd == pytest.approx(0.23)
    assert await replays(boss())


@pytest.mark.proof(MONEY_DECIDED)
@pytest.mark.parametrize("acts", [True, False], ids=["acts", "reads"])
async def test_a_run_that_ends_at_what_the_arun_before_could_not_store_replays(acts: bool):
    """An agent used the budget up, and storing that failed. The next arun stored it first, and the run was over: it did not go on with the agent, and only noted how it stood. A replay counted the amount too late, and started the agent."""
    journal = RefusesOnce()
    team = Team(1, 9, acts=acts, journal=journal, loop_limit=None)
    journal.refuses = [lambda run_id, record: isinstance(record.event, ToolSpent)]
    with pytest.raises(StorageError):
        await bounded(team.boss(0.03).arun("go", run_id="boss"))
    result = await bounded(team.boss(0.03).arun(run_id="boss"))
    assert result.stop_reason is StopReason.BUDGET and result.cost_usd == pytest.approx(0.03)
    assert await replays(team.boss(0.03))
    result = await bounded(
        team.boss(0.03).arun(run_id="boss", raise_limits=RunLimits(budget_usd=1))
    )
    assert result.ok and await replays(team.boss(0.03))


class Blocks(Hooks):
    """Blocks every call to an agent."""

    def before_tool(self, call: Any, ctx: ToolContext) -> str | None:
        return "not now" if call.name == "child" else None


@pytest.mark.proof(BELOW)
@pytest.mark.parametrize("over", [False, True], ids=["open", "over"])
@pytest.mark.parametrize("way", ["a hook", "the budget"])
async def test_an_agent_whose_call_ends_without_running_is_counted_after_a_crash(
    way: str, over: bool
):
    """The process died while an agent that only reads was at work, or right after it had answered: its caller's log did not name its run. Then a hook blocked the call, or what a search beside it had spent ended the caller. That run's cost was in no result, and nothing ended the run that a hook had left behind."""
    team, journal = team_that_stalls(1, longer={"t0": 1 if over else 9})
    journal.after, journal.no_result = ({} if over else {"t0": 1}), over

    @tool
    async def search(ctx: ToolContext) -> str:
        """Search."""
        await ctx.report_cost(1.0)
        await asyncio.Event().wait()
        return "found"

    def asks(request: ModelRequest) -> ModelResponse:
        if request.messages[-1].role == "tool":
            return reply("done", cost_usd=0.0)
        beside = [call("search", {}, id="s")] if way == "the budget" else []
        return calls(call("child", {"input": "t0"}, id="c0"), *beside, cost_usd=0.0)

    def boss(**settings: Any) -> Agent:
        return Agent(
            "boss",
            provider=FakeLLM(*[asks] * 9),
            tools=[team.child.as_tool("child", "Works."), search],
            journal=journal,
            prices={"boss": FREE},
            budget_usd=1.0,
            **settings,
        )

    await bounded(journal.let_die(boss().arun("go", run_id="boss")))
    journal.after, journal.no_result = {}, False
    (left,) = await team.children()
    assert left.cost_usd == pytest.approx(0.02) and (left.finished is not None) is over
    result = await bounded(boss(hooks=[Blocks()] if way == "a hook" else []).arun(run_id="boss"))
    (child,) = await team.children()
    if way == "a hook":
        assert result.ok and events_of(result, ToolFinished)[0].error == "blocked"
        assert child.finished is not None  # no scan goes on with it
        assert result.cost_usd == pytest.approx(0.02)
    else:
        assert result.stop_reason is StopReason.BUDGET
        assert result.cost_usd == pytest.approx(1.02)
    assert child.cost_usd == pytest.approx(0.02)
    named = [spent.child_run_id for spent in events_of(result, ToolSpent) if spent.child_run_id]
    assert child.started is not None and named == [child.started.run_id]
    assert await replays(boss())


def grown(rng: random.Random, name: str = "t", depth: int = 2) -> dict[str, int]:
    """A random tree of tasks, each with its number of steps."""
    tasks = {name: rng.randint(0, 3)}
    for n in range(rng.randint(1, 3) if depth else 0):
        tasks |= grown(rng, f"{name}.{n}", rng.randint(0, depth - 1))
    return tasks


@pytest.mark.proof(SHARES)
@pytest.mark.parametrize("seed", range(40))
async def test_random_trees_of_agents_stay_in_their_budget_and_do_their_work_once(seed: int):
    """Random trees, budgets, raises and prices: no spend passes the budget by more than one call, the logs hold all of it, and once there is enough money every step was done once."""
    rng = random.Random(seed)
    steps = grown(rng)
    tree = Tree(
        steps,
        cost={task: rng.choice([0.002, 0.005, STEP]) for task in steps},
        max_parallel_tools=rng.choice([None, 1, 2]),
    )
    budget = first = rng.choice([0.001, 0.02, 0.05, 0.1])
    result = await tree.run(first)
    while result.stop_reason is StopReason.BUDGET:
        assert tree.spent < budget + STEP + 1e-9
        assert result.cost_usd == pytest.approx(tree.spent)
        budget = max(budget, tree.spent) + rng.choice([0.001, 0.02, 0.1])
        result = await tree.run(first, raised=budget)
    assert result.ok, result.error
    assert result.cost_usd == pytest.approx(tree.spent) and sorted(tree.done) == tree.in_full()
    assert len(tree.journal.run_ids()) == len(steps)


@pytest.mark.proof(HELD)
@pytest.mark.parametrize("seed", range(40))
async def test_random_trees_that_wait_for_people_stay_in_their_budget_too(seed: int):
    """As above, with steps that a person approves, one or a few at a time and in any order, and paid steps in half of the trees. Whoever goes on with whichever run, the spend passes the budget by one call at most, and a step is done once."""
    rng = random.Random(1000 + seed)
    steps = {**grown(rng), "t": 1, "t.0": 1, "t.1": 2}  # at least two agents
    below = sorted(steps.keys() - {"t"})
    tree = Tree(
        steps,
        gated=tuple(rng.sample(below, rng.randint(1, len(below)))),
        cost={task: rng.choice([0.002, 0.005, STEP]) for task in steps},
        paid=rng.choice([0.0, 0.007]),
        max_parallel_tools=rng.choice([None, 1, 2]),
        sequential_side_effects=rng.random() < 0.3,
    )
    budget = first = rng.choice([0.02, 0.05, 0.1, 0.2])
    result = await tree.run(first)
    while not result.ok:
        assert tree.spent < budget + STEP + 1e-9, result.error
        if result.stop_reason is StopReason.NEEDS_APPROVAL:
            assert await say_yes(tree, rng), result.error
            assert tree.spent < budget + STEP + 1e-9
            result = await tree.run(first)
        else:
            assert result.stop_reason is StopReason.BUDGET, result.error
            budget = max(budget, tree.spent) + rng.choice([0.001, 0.02, 0.1])
            result = await tree.run(first, raised=budget)
    assert result.cost_usd == pytest.approx(tree.spent) and sorted(tree.done) == tree.in_full()
    assert len(tree.journal.run_ids()) == len(steps)


class Unreliable(MemoryJournal):
    """One write in ``one_in`` fails, and half of those are in the log all the same. Not where a
    person would have to say what a step did, or an agent whose log never began."""

    def __init__(self, rng: random.Random, one_in: int) -> None:
        super().__init__()
        self.rng, self.one_in, self.failed = rng, one_in, 0

    async def append(self, run_id: str, record: Record, *args: Any, **kwargs: Any) -> None:
        event = record.event
        if self.rng.randrange(self.one_in):
            return await super().append(run_id, record, *args, **kwargs)
        self.failed += 1
        landed = self.rng.random() < 0.5
        if isinstance(event, ToolStarted | ToolFinished) and event.name == "gated":
            landed = isinstance(event, ToolFinished)
        if landed or isinstance(event, RunStarted):
            await super().append(run_id, record, *args, **kwargs)
        raise StorageError("no answer from the disk")


@pytest.mark.proof(COUNTED)
@pytest.mark.parametrize("seed", range(25))
async def test_random_trees_whose_writes_fail_stay_in_their_budget_and_lose_no_cost(seed: int):
    """COST-R1 got past the two tests above, since every write of theirs worked. Here some fail, and half of those are in the log all the same. Whoever goes on, the log never says less than was spent (a reply that was lost counts for the most it could cost), and the spend passes the budget by one call at most."""
    rng = random.Random(2000 + seed)
    steps = {**grown(rng), "t": 1, "t.0": 1, "t.1": 2}
    below = sorted(steps.keys() - {"t"})
    tree = Tree(
        steps,
        gated=tuple(rng.sample(below, rng.choice([0, 1, len(below) // 2]))),
        cost={task: rng.choice([0.002, 0.005, STEP]) for task in steps},
        paid=rng.choice([0.0, 0.007]),
        max_parallel_tools=rng.choice([None, 1, 2]),
        sequential_side_effects=rng.random() < 0.5,
    )
    tree.journal = journal = Unreliable(rng, rng.choice([10, 20, 40]))
    budget = first = rng.choice([0.001, 0.02, 0.05, 0.1])
    raised: float | None = None
    cut_off = False
    while True:
        assert tree.spent < budget + STEP + 1e-9
        try:
            if raised is None or cut_off:
                await say_yes(tree, rng, every=cut_off)
                assert tree.spent < budget + STEP + 1e-9
            result = await tree.run(first, raised=raised)
        except StorageError:
            raised = None  # was it written? only the log knows
            continue
        raised = None
        if result.ok:
            break
        # An agent that acts was cut off by the end of the money: a person goes on with its run.
        cut_off = result.stop_reason is StopReason.OUTCOME_UNKNOWN
        if cut_off or result.stop_reason is StopReason.BUDGET:
            assert result.cost_usd is not None
            assert cut_off or result.cost_usd >= tree.spent - 1e-9
            budget = raised = max(budget, result.cost_usd) + rng.choice([0.001, 0.02, 0.1])
        else:
            assert result.stop_reason is StopReason.NEEDS_APPROVAL, result.error
    assert result.cost_usd is not None
    assert -1e-9 < result.cost_usd - tree.spent < journal.failed * STEP + 1e-9
    assert sorted(set(tree.done)) == tree.in_full()
    assert len(journal.run_ids()) == len(steps)


# ---- 5. A raise, and the agents (the raise of ADR 0012 across runs) ----------------------------


@pytest.mark.proof(RAISED)
@pytest.mark.parametrize("acts", [False, True], ids=["reads", "acts"])
@pytest.mark.parametrize("agents", [1, 3])
async def test_a_raise_goes_on_with_the_work_of_an_agent_that_the_budget_stopped(
    agents: int, acts: bool
):
    """The budget ran out in the middle of a child's work. After a raise the parent called a new child, which did the same steps and paid for them again. The parent keeps the call open, and the raise goes on with the same run."""
    team = Team(agents=agents, steps=4, acts=acts)
    first = await bounded(team.boss(0.045).arun("go", run_id="boss"))
    assert first.stop_reason is StopReason.BUDGET and team.done
    raised = RunLimits(budget_usd=5.0)
    result = await bounded(team.boss(0.045).arun(run_id="boss", raise_limits=raised))
    assert result.ok, result.error
    assert sorted(team.done) == [f"t{n}/{step}" for n in range(agents) for step in range(4)]
    assert len(await team.children()) == agents
    assert result.cost_usd == pytest.approx(agents * 5 * STEP)


async def test_a_raise_of_too_little_stops_at_the_budget_again():
    """Each raise buys what it pays for, and the last one ends it: nothing is done twice on the way."""
    team = Team(steps=4)
    result = await bounded(team.boss(0.01).arun("go", run_id="boss"))
    for budget in (0.02, 0.03, 0.04, 0.05):
        assert result.stop_reason is StopReason.BUDGET
        (waits,) = result.waiting_children
        assert result.finished and waits.stop_reason is StopReason.BUDGET
        raised = RunLimits(budget_usd=budget)
        result = await bounded(team.boss(0.01).arun(run_id="boss", raise_limits=raised))
    assert result.cost_usd == pytest.approx(0.05)
    assert team.done == ["t0/0", "t0/1", "t0/2", "t0/3"] and len(await team.children()) == 1


def pays(team: Team) -> None:
    """Makes the child pay three invoices, each approved by a person, and then answer."""

    def pay(invoice: str) -> str:
        team.done.append(invoice)
        return "paid"

    made = tool(pay, description="Pay.", requires_approval=True)
    script = [
        calls(call("pay", {"invoice": f"INV-{n}"}, id=f"p{n}"), cost_usd=STEP) for n in (1, 2, 3)
    ]
    team.child = Agent(
        "child",
        provider=FakeLLM(*script, reply("report", cost_usd=STEP)),
        tools=[made],
        journal=team.journal,
        **AS_PRICED,
    )


async def test_a_raise_of_the_caller_reaches_an_agent_that_waits_for_a_person():
    """The parent's budget went from $0.03 to $1 while its child waited for an approval. The child kept its three cents, and ended on them. It is told of the raise, and still waits, as before."""
    team = Team()
    pays(team)
    paused = await bounded(team.boss(0.025).arun("go", run_id="boss"))
    assert paused.stop_reason is StopReason.NEEDS_APPROVAL
    child = paused.waiting_children[0].run_id
    raised = RunLimits(budget_usd=1.0)
    still = await bounded(team.boss(0.025).arun(run_id="boss", raise_limits=raised))
    assert still.stop_reason is StopReason.NEEDS_APPROVAL and team.done == []
    waits = await team.child.aget(child)
    assert waits is not None and waits.stop_reason is StopReason.NEEDS_APPROVAL
    assert isinstance(waits.events[-1], RunPaused)
    (given,) = events_of(waits, LimitsRaised)
    assert given.by_parent and given.limits.budget_usd == pytest.approx(1.0)

    # Asked again, it says nothing new: a parent that polls does not fill the child's log.
    await bounded(team.boss(0.025).arun(run_id="boss"))
    again = await team.child.aget(child)
    assert again is not None and len(events_of(again, LimitsRaised)) == 1

    for _ in range(3):  # with $0.025 it would have ended after the second payment
        waits = await team.child.aget(child)
        assert waits is not None and waits.pending_approvals
        approvals = {asked.id: True for asked in waits.pending_approvals}
        waits = await bounded(team.child.arun(run_id=child, approvals=approvals))
    assert waits.ok and team.done == ["INV-1", "INV-2", "INV-3"]
    done = await bounded(team.boss(0.025).arun(run_id="boss"))
    assert done.ok and done.cost_usd == pytest.approx(4 * STEP)


async def test_an_agent_that_ended_short_while_a_person_was_asked_about_it_goes_on_too():
    """A person gave an agent that waited for approvals more than its share, and its caller's budget was spent on it. So the caller asked a person about it. The person went on with that agent's run, which then used up what it had. After the raise the caller read that as a failure, and half of the work was lost."""
    tree = Tree({"t": 0, "t.0": 3, "t.1": 3}, gated=("t.0",), sequential_side_effects=False)
    paused = await tree.run(0.025)
    assert paused.stop_reason is StopReason.NEEDS_APPROVAL
    (child,) = [
        waits.run_id
        for waits in paused.waiting_children
        if waits.stop_reason is StopReason.NEEDS_APPROVAL
    ]
    waits = await tree.agent(1).aget(child)
    assert waits is not None
    said = {asked.id: True for asked in waits.pending_approvals}
    more = RunLimits(budget_usd=0.025)
    waits = await bounded(tree.agent(1).arun(run_id=child, approvals=said, raise_limits=more))
    # A person's own number ends the share: with $0.0125 it could not make this second call.
    assert waits.stop_reason is StopReason.NEEDS_APPROVAL and waits.cost_usd == 2 * STEP

    await tree.run(0.025)  # its caller reads what that has cost, which is more than it had
    asks = await tree.run(0.025)
    assert asks.stop_reason is StopReason.OUTCOME_UNKNOWN
    said = {asked.id: True for asked in waits.pending_approvals}
    short = await bounded(tree.agent(1).arun(run_id=child, approvals=said))
    assert short.stop_reason is StopReason.BUDGET and "t.0/1" in tree.done

    result = await tree.run(0.025, raised=1.0)
    assert result.stop_reason is StopReason.NEEDS_APPROVAL, result.error
    assert await say_yes(tree) == 1
    done = await tree.run(0.025)
    assert done.ok and sorted(tree.done) == tree.in_full()


async def test_a_pause_names_only_the_agents_that_a_person_was_asked_about():
    """The process died with the budget spent and two agents cut off: one waits for a person, and one only ran short. The pause named both, which the log refuses, so the run could not go on."""
    tree = Tree({"t": 0, "t.0": 1, "t.1": 3}, gated=("t.0",))
    journal = tree.journal = RefusesOnce()
    journal.refuses = [
        lambda run_id, record: run_id == "top" and isinstance(record.event, ChildrenWaiting)
    ]
    top = beside_a_dear_tool(tree, 0.03)
    with pytest.raises(StorageError):
        await bounded(top.arun("go", run_id="top"))
    asks = await bounded(top.arun(run_id="top"))
    assert asks.stop_reason is StopReason.OUTCOME_UNKNOWN
    (paused,) = events_of(asks, RunPaused)
    assert paused.call_ids == ("a0",)
    assert await say_yes(tree) == 1
    done = await bounded(top.arun(run_id="top", raise_limits=RunLimits(budget_usd=5.0)))
    assert done.ok and sorted(tree.done) == tree.in_full()


class FailsAtTheEnd(MemoryJournal):
    """A log that refuses the end of a run once for each of ``times``, as a full disk would."""

    times = 0

    async def append(self, run_id: str, record: Record, *args: Any, **kwargs: Any) -> None:
        if self.times and run_id != "boss" and isinstance(record.event, RunFinished):
            self.times -= 1
            raise StorageError("disk full for a moment")
        await super().append(run_id, record, *args, **kwargs)


@pytest.mark.proof(RAISED)
async def test_an_agent_cut_off_twice_at_its_budget_is_asked_about_twice():
    """The process of an agent was cut off as it had spent all its caller had. A person was asked, went on with the agent, and raised the caller. Then the same again. The second time nobody was asked: the caller returned stop_reason None at every arun, for ever."""
    journal = FailsAtTheEnd()
    team = Team(steps=6, acts=True, journal=journal)
    boss = team.boss(0.03)

    async def cut_off(**more: Any) -> None:
        journal.times = 1
        with contextlib.suppress(StorageError):
            await bounded(boss.arun(run_id="boss", **more))

    await cut_off(input="go")
    for budget in (0.05, 0.06):
        asks = await bounded(boss.arun(run_id="boss"))
        assert asks.stop_reason is StopReason.OUTCOME_UNKNOWN and len(asks.unknown_outcomes) == 1
        (child,) = [run for run in journal.run_ids() if run != "boss"]
        assert child in str(asks.error)  # the run to go on with
        short = await bounded(team.child.arun(run_id=child))
        assert short.stop_reason is StopReason.BUDGET
        await cut_off(raise_limits=RunLimits(budget_usd=budget))
    journal.times = 0
    if (await bounded(boss.arun(run_id="boss"))).stop_reason is StopReason.OUTCOME_UNKNOWN:
        await bounded(team.child.arun(run_id=child))
    done = await bounded(boss.arun(run_id="boss", raise_limits=RunLimits(budget_usd=1.0)))
    assert done.ok and team.done == [f"t0/{n}" for n in range(6)]


async def test_an_agent_that_only_ran_short_after_a_question_about_it_replays():
    """A person was asked about an agent that had been cut off, and went on with it. It had used up its share, so its caller ended at its budget and nobody is asked again. A replay has no journal of that agent: only the caller's log says that it ran short, and without that the replay stopped there."""
    journal = FailsAtTheEnd()
    team = Team(steps=6, acts=True, journal=journal)
    boss = team.boss(0.03)
    journal.times = 1
    with pytest.raises(StorageError):
        await bounded(boss.arun("go", run_id="boss"))
    asks = await bounded(boss.arun(run_id="boss"))
    assert asks.stop_reason is StopReason.OUTCOME_UNKNOWN
    (child,) = [run for run in journal.run_ids() if run != "boss"]
    await bounded(team.child.arun(run_id=child))
    short = await bounded(boss.arun(run_id="boss"))
    assert short.stop_reason is StopReason.BUDGET and len(events_of(short, ChildrenWaiting)) == 2
    assert await replays(boss)


async def test_an_agents_own_budget_stays_the_most_it_can_get():
    """The child's own budget stopped it, not its caller's: that is an error the caller's model reads, and the caller's raise does not lift it."""
    team = Team(steps=4, budget_usd=0.02)
    first = await bounded(team.boss(1.0).arun("go", run_id="boss"))
    (ended,) = events_of(first, ToolFinished)
    assert first.ok and ended.error == "exception" and not events_of(first, ChildrenWaiting)
    (run,) = await team.children()
    assert run.cost_usd == pytest.approx(0.02)

    # Its caller had less, was raised, and gives it no more than its own.
    team = Team(steps=4, budget_usd=0.02)
    await bounded(team.boss(0.01).arun("go", run_id="boss"))
    raised = RunLimits(budget_usd=1.0)
    result = await bounded(team.boss(0.01).arun(run_id="boss", raise_limits=raised))
    (ended,) = events_of(result, ToolFinished)
    (run,) = await team.children()
    assert ended.error == "exception" and run.cost_usd == pytest.approx(0.02)


@pytest.mark.proof(RAISED)
async def test_an_ended_agent_is_not_raised_behind_its_callers_back():
    """The child ended at a limit of its own, and the caller had read that and gone on. A raise of the child's run by hand made it pay an invoice that the caller had since given to somebody else."""
    team = Team(steps=4, max_turns=2)
    result = await bounded(team.boss(1.0).arun("go", run_id="boss"))
    child = events_of(result, ToolFinished)[0].child_run_id
    before = list(team.done)
    with pytest.raises(ValueError, match="was started by call 'c0' of run 'boss'"):
        await team.child.arun(run_id=child, raise_limits=RunLimits(max_turns=9))
    assert team.done == before


# ---- 6. Limits that count are per agent (HL-9) -------------------------------------------------


async def test_the_limits_that_count_are_each_agents_own_and_the_budget_is_for_all():
    """A decision, not an accident (DESIGN.md, "Agents that call agents"): max_tool_calls=1 of the caller says how often its own model may call. It does not count what the agent it called does; its budget does."""
    team = Team(steps=5)
    result = await bounded(team.boss(None, max_tool_calls=1).arun("go"))
    assert result.ok and len(team.done) == 5
    stopped = await bounded(Team(steps=5).boss(0.03, max_tool_calls=1).arun("go"))
    assert stopped.stop_reason is StopReason.BUDGET
