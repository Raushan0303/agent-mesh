"""What a tool spent (``ToolResult``, ``ToolContext.report_cost``): stored with the call's result,
counted in the run's cost and budget, and shown to the next call as what is left (C-9, HL-1).

An agent run as a tool uses the same counting; its tests are in test_agent_as_tool.py.
"""

from __future__ import annotations

import asyncio
import copy
import dataclasses
import json
import logging
import os
import pickle
import threading
import time
import warnings
from collections.abc import AsyncIterator, Awaitable, Callable, Iterator
from pathlib import Path
from typing import Any, TypeVar

import pytest

from meshloop import (
    Agent,
    Hooks,
    JsonlJournal,
    LogError,
    MemoryJournal,
    OutcomeUnknown,
    Price,
    ProviderError,
    RunResult,
    StopReason,
    StorageError,
    ToolContext,
    ToolFinished,
    ToolStarted,
    _costs,
    tool,
)
from meshloop.events import (
    ChildrenWaiting,
    ModelResponded,
    Record,
    RunFinished,
    RunStarted,
    ToolOutputStored,
    ToolSpent,
    WaitingChild,
)
from meshloop.state import RunState
from meshloop.testing import FakeLLM, call, calls, reply
from meshloop.tools import ToolResult, _tool_threads, in_flight
from meshloop.types import AssistantMessage, RunLimits

pytestmark = pytest.mark.asyncio

COUNTED = (
    "an open run counts each cost that its tools and agents report in this process, and once, also "
    "when a write of its log failed, in the log or not, and when another process wrote the raise "
    "that opened it again"
)

T = TypeVar("T")
FREE = {"fake": Price(input=0, output=0)}  # the model costs nothing: only the tools do


async def bounded(awaitable: Awaitable[T], seconds: float = 10.0) -> T:
    async with asyncio.timeout(seconds):
        return await awaitable


async def run(*tools: Any, turns: int = 1, args: dict[str, Any] | None = None, **settings: Any):
    """A run whose model calls the first tool ``turns`` times and then answers."""
    name = tools[0].name
    script = [calls(call(name, args, id=f"c{n}")) for n in range(1, turns + 1)]
    settings.setdefault("prices", FREE)
    agent = Agent("fake", provider=FakeLLM(*script, reply("done")), tools=list(tools), **settings)
    return await bounded(agent.arun("go", run_id="r"))


def events_of(result: RunResult, kind: type[T]) -> list[T]:
    return [event for event in result.events if isinstance(event, kind)]


# ---- 1. Every way a tool can say it ------------------------------------------------------------


async def _async_value() -> ToolResult:
    return ToolResult({"hits": 3}, cost_usd=0.01)


def _sync_value() -> ToolResult:
    return ToolResult({"hits": 3}, cost_usd=0.01)


def _awaitable_inside() -> ToolResult:
    async def value() -> dict[str, int]:
        return {"hits": 3}

    return ToolResult(value(), cost_usd=0.01)


def _generator_inside() -> ToolResult:
    def lines() -> Iterator[int]:
        yield 3

    return ToolResult(lines(), cost_usd=0.01)


async def _async_generator_inside() -> ToolResult:
    async def lines() -> AsyncIterator[int]:
        yield 3

    return ToolResult(lines(), cost_usd=0.01)


async def _reported(ctx: ToolContext) -> dict[str, int]:
    ctx.report_cost(0.004)
    ctx.report_cost(0.006)
    return {"hits": 3}


@pytest.mark.parametrize(
    ("fn", "output"),
    [
        (_async_value, '{"hits": 3}'),
        (_sync_value, '{"hits": 3}'),
        (_awaitable_inside, '{"hits": 3}'),
        (_generator_inside, "[3]"),
        (_async_generator_inside, "[3]"),
        (_reported, '{"hits": 3}'),
    ],
)
async def test_a_tool_says_what_it_spent_and_the_model_reads_only_its_output(
    fn: Callable[..., Any], output: str
):
    """The model reads what a plain return value would have shown it, and the cost is on the call's result and in the run's cost."""
    result = await run(tool(fn, name="search", description="Search."))
    (ended,) = events_of(result, ToolFinished)
    assert ended.output == output and ended.cost_usd == pytest.approx(0.01)
    assert result.cost_usd == pytest.approx(0.01)


@pytest.mark.parametrize("cost", [None, -1.0, float("nan"), float("inf"), "0.01", True])
async def test_an_amount_that_is_none_makes_the_cost_unknown_and_never_fails_the_call(
    cost: Any, caplog: pytest.LogCaptureFixture
):
    """The money is spent and the call worked, so an error would make the model ask, and pay, again. The run's cost is unknown instead, and a wrong amount is logged."""

    @tool
    def search() -> ToolResult:
        """Search."""
        return ToolResult("ok", cost_usd=cost)

    with caplog.at_level(logging.WARNING):
        result = await run(search)
    (ended,) = events_of(result, ToolFinished)
    assert (ended.output, ended.error, ended.cost_usd) == ("ok", None, None)
    assert result.ok and result.cost_usd is None
    assert bool(caplog.records) == (cost is not None)


async def test_an_unknown_cost_ends_a_run_that_has_a_budget():
    @tool
    def search(ctx: ToolContext) -> str:
        """Search."""
        ctx.report_cost(None)
        return "ok"

    result = await run(search, turns=2, budget_usd=1.0)
    assert result.stop_reason is StopReason.ERROR
    assert "a tool reported" in (result.error or "")
    assert len(events_of(result, ToolFinished)) == 1


# ---- 2. The budget counts it -------------------------------------------------------------------


async def test_tool_costs_count_in_the_budget_and_each_call_sees_what_is_left():
    """A search costs $0.04 and the budget is $0.1. Each call sees what the ones before it left, and after the third the run ends: the model's own calls were free, so without the tools' cost it would have gone on."""
    left: list[float | None] = []

    @tool
    def search(ctx: ToolContext) -> ToolResult:
        """Search."""
        left.append(ctx.budget_left_usd)
        return ToolResult("ok", cost_usd=0.04)

    result = await run(search, turns=5, budget_usd=0.1, loop_limit=None)
    assert result.stop_reason is StopReason.BUDGET
    assert left == [pytest.approx(0.1), pytest.approx(0.06), pytest.approx(0.02)]
    assert result.cost_usd == pytest.approx(0.12)


async def test_without_a_budget_a_tool_reads_none():
    left: list[float | None] = []

    @tool
    def search(ctx: ToolContext) -> str:
        """Search."""
        left.append(ctx.budget_left_usd)
        return "ok"

    assert (await run(search)).ok and left == [None]


async def test_no_later_call_of_a_reply_starts_once_the_budget_is_spent():
    """Three paid side effects in one reply run one at a time. The first spends the budget: the others never start."""
    ran: list[int] = []

    @tool(side_effect=True)
    def send(n: int) -> ToolResult:
        """Send a paid message."""
        ran.append(n)
        return ToolResult("sent", cost_usd=0.2)

    asked = calls(*(call("send", {"n": n}, id=f"c{n}") for n in range(3)))
    agent = Agent("fake", provider=FakeLLM(asked), tools=[send], budget_usd=0.1, prices=FREE)
    result = await bounded(agent.arun("go"))
    assert result.stop_reason is StopReason.BUDGET and ran == [0]


# ---- 3. A call that failed, was cut off, or never ended ------------------------------------------


async def test_a_call_that_fails_after_it_spent_still_costs():
    @tool
    def search(ctx: ToolContext) -> str:
        """Search."""
        ctx.report_cost(0.03)
        raise ValueError("the page was empty")

    result = await run(search)
    (ended,) = events_of(result, ToolFinished)
    assert ended.error == "exception" and result.cost_usd == pytest.approx(0.03)
    assert result.cost_usd == pytest.approx(0.03)


async def test_a_call_cut_off_by_its_timeout_still_costs():
    @tool(timeout_s=0.01)
    async def search(ctx: ToolContext) -> str:
        """Search."""
        ctx.report_cost(0.03)
        await asyncio.Event().wait()
        return "late"

    result = await run(search)
    (ended,) = events_of(result, ToolFinished)
    assert ended.error == "timeout" and result.cost_usd == pytest.approx(0.03)


async def test_a_side_effect_with_no_result_has_its_cost_stored_before_a_person_is_asked():
    """The payment's fee is spent and nobody knows whether the payment went through. The call has no result to hold the fee, so it has a record of its own, and a report by a person adds nothing to it."""

    @tool(side_effect=True)
    async def pay(ctx: ToolContext) -> str:
        """Pay."""
        ctx.report_cost(0.03)
        raise OutcomeUnknown("the connection dropped")

    journal = MemoryJournal()
    agent = Agent(
        "fake",
        provider=FakeLLM(calls(call("pay", id="c1")), reply("done")),
        tools=[pay],
        journal=journal,
        prices=FREE,
    )
    paused = await bounded(agent.arun("go", run_id="r"))
    assert paused.stop_reason is StopReason.OUTCOME_UNKNOWN
    assert paused.cost_usd == pytest.approx(0.03)
    (spent,) = events_of(paused, ToolSpent)
    assert (spent.call_id, spent.child_run_id) == ("c1", None)
    done = await bounded(agent.arun(run_id="r", outcomes={"c1": "Paid."}))
    assert done.ok and done.cost_usd == pytest.approx(0.03)


async def test_each_attempt_of_a_call_costs(monkeypatch: pytest.MonkeyPatch):
    """An idempotent payment is tried three times, and each try pays the fee: three fees, not the last one's."""

    async def quick(_seconds: float) -> None:
        return None

    monkeypatch.setattr("meshloop.agent._sleep", quick)
    tries: list[int] = []

    @tool(idempotent=True)
    async def pay(ctx: ToolContext) -> str:
        """Pay."""
        tries.append(ctx.attempt)
        ctx.report_cost(0.01)
        if ctx.attempt < 3:
            raise OutcomeUnknown("the connection dropped")
        return "paid"

    result = await run(pay)
    assert result.ok and tries == [1, 2, 3]
    assert result.cost_usd == pytest.approx(0.03)


async def test_a_thread_that_ends_after_its_deadline_still_reports_its_cost():
    """A sync tool passes its timeout; its thread goes on, spends, and ends. The result it left is recorded late, and its cost with it."""
    go = threading.Event()

    @tool(side_effect=True, timeout_s=0.01)
    def pay(ctx: ToolContext) -> str:
        """Pay."""
        go.wait(10)
        ctx.report_cost(0.03)
        return "paid"

    agent = Agent(
        "fake",
        provider=FakeLLM(calls(call("pay", id="c1")), reply("done")),
        tools=[pay],
        prices=FREE,
        journal=MemoryJournal(),
    )

    asyncio.get_running_loop().call_later(0.05, go.set)
    async with asyncio.timeout(10):
        result = await agent.arun("go", run_id="r")
        while not result.finished:  # it asks a person as long as the thread runs
            await asyncio.sleep(0.01)
            result = await agent.arun(run_id="r")
    assert result.ok and result.cost_usd == pytest.approx(0.03)


class Late:
    """A paid read-only sync tool that passes its timeout. Its thread goes on, spends $5, and
    ends when ``go`` is set."""

    def __init__(self, *, reports: bool = False) -> None:
        self.go = threading.Event()
        self.reports = reports

        @tool(timeout_s=0.01)
        def look(ctx: ToolContext) -> ToolResult:
            """Look something up."""
            self.go.wait(10)
            if self.reports:
                ctx.report_cost(5.0)
            return ToolResult("late", cost_usd=0.0 if self.reports else 5.0)

        self.tool = look

    async def ends(self) -> None:
        """Let the thread go on, and wait until no tool thread is late any more."""
        self.go.set()
        await asyncio.to_thread(self._wait)

    @staticmethod
    def _wait() -> None:
        while _tool_threads().load()[1]:
            time.sleep(0.001)


@pytest.mark.parametrize("reports", [True, False])
async def test_what_a_read_only_call_spends_after_its_timeout_counts(reports: bool):
    """The call timed out and the model went on, while the tool's thread spent $5 of a $1 budget. That was lost without a trace, and the tool ran again and again. It counts from the next step on: the second call never starts."""
    late = Late(reports=reports)

    async def asks_again(_request: Any) -> Any:
        await late.ends()
        return calls(call("look", id="c2"))

    agent = Agent(
        "fake",
        provider=FakeLLM(calls(call("look", id="c1")), asks_again),
        tools=[late.tool],
        budget_usd=1.0,
        prices=FREE,
    )
    result = await bounded(agent.arun("go"))
    assert result.stop_reason is StopReason.BUDGET and result.cost_usd == pytest.approx(5.0)
    (ended,), (spent,) = events_of(result, ToolFinished), events_of(result, ToolSpent)
    assert (ended.error, ended.cost_usd) == ("timeout", 0.0)
    assert (spent.turn, spent.call_id) == (1, "c1")  # the call's own turn, though it is over


async def test_what_a_thread_spends_while_nobody_drives_the_run_counts_in_the_next_arun():
    """The provider went down, so arun returned; then the late thread spent. The run is open, and the next arun in this process, with an agent made anew, writes the amount down first."""
    late, journal = Late(), MemoryJournal()
    llm = FakeLLM(
        calls(call("look", id="c1")),
        ProviderError("overloaded", status=503, retryable=True),
        reply("done"),
    )

    def agent() -> Agent:
        return Agent("fake", provider=llm, tools=[late.tool], journal=journal, prices=FREE)

    down = await bounded(agent().arun("go", run_id="r"))
    assert down.stop_reason is StopReason.PROVIDER_UNAVAILABLE and down.cost_usd == 0.0
    await bounded(late.ends())
    done = await bounded(agent().arun(run_id="r"))
    assert done.ok and done.cost_usd == pytest.approx(5.0)


async def test_what_a_thread_spends_after_the_run_has_ended_is_logged(
    caplog: pytest.LogCaptureFixture,
):
    """A finished run's log takes no more records. The amount is in a WARNING, never just gone."""
    late = Late()
    result = await run(late.tool)
    assert result.ok and result.cost_usd == 0.0
    await bounded(late.ends())
    assert "call 'c1' reported a cost of $5 that no run counts: its run has ended" in caplog.text


async def test_a_side_effects_thread_that_ends_with_no_known_outcome_still_costs():
    """The thread of a payment ends after the timeout, with a connection error: nobody knows whether it went through, so a person is asked. The fee it had reported is known, and counts."""
    go = threading.Event()

    @tool(side_effect=True, timeout_s=0.01)
    def pay(ctx: ToolContext) -> str:
        """Pay."""
        go.wait(10)
        ctx.report_cost(0.03)
        raise ConnectionResetError("no answer")

    journal = MemoryJournal()
    agent = Agent(
        "fake",
        provider=FakeLLM(calls(call("pay", id="c1")), reply("done")),
        tools=[pay],
        prices=FREE,
        journal=journal,
    )
    first = await bounded(agent.arun("go", run_id="r"))
    assert first.stop_reason is StopReason.OUTCOME_UNKNOWN
    go.set()
    async with asyncio.timeout(10):
        while in_flight(events_of(first, ToolStarted)[0].idempotency_key) is not None:
            await asyncio.sleep(0.001)
            await agent.arun(run_id="r")
    done = await bounded(agent.arun(run_id="r", outcomes={"c1": "Paid."}))
    assert done.ok and done.cost_usd == pytest.approx(0.03)


async def test_what_a_hook_spends_counts():
    """A hook gets the same context, and may pay for a check. before_tool of a call that it then blocks, and after_tool of one that ran, both count, and in the budget."""

    class Checks(Hooks):
        def before_tool(self, call: Any, ctx: ToolContext) -> str | None:
            ctx.report_cost(0.5)
            return "no" if call.id == "c1" else None

        def after_tool(self, call: Any, result: Any, ctx: ToolContext) -> None:
            ctx.report_cost(0.25)

    @tool
    def look() -> ToolResult:
        """Look."""
        return ToolResult("ok", cost_usd=0.01)

    result = await run(look, turns=2, hooks=[Checks()], loop_limit=None)
    assert result.ok and result.cost_usd == pytest.approx(1.26)
    stopped = await run(look, turns=5, hooks=[Checks()], loop_limit=None, budget_usd=1.2)
    assert stopped.stop_reason is StopReason.BUDGET
    assert len(events_of(stopped, ToolFinished)) == 2


async def test_what_a_hook_spends_stops_the_next_call_of_the_reply():
    """after_tool of the first call spends the budget, so the second call never starts."""

    class Checks(Hooks):
        def after_tool(self, call: Any, result: Any, ctx: ToolContext) -> None:
            ctx.report_cost(0.25)

    ran: list[int] = []

    @tool(side_effect=True)
    def send(n: int) -> str:
        """Send."""
        ran.append(n)
        return "sent"

    asked = calls(*(call("send", {"n": n}, id=f"c{n}") for n in range(2)))
    agent = Agent(
        "fake",
        provider=FakeLLM(asked),
        tools=[send],
        hooks=[Checks()],
        budget_usd=0.2,
        prices=FREE,
    )
    result = await bounded(agent.arun("go"))
    assert result.stop_reason is StopReason.BUDGET and ran == [0]


async def test_what_a_hook_spent_is_stored_before_a_person_is_asked():
    """A hook pays for its check, and forbids running a cut-off call again. The question is the last record of the pause, so whoever reads the log finds the run waiting."""

    class Checks(Hooks):
        blocks = False

        def before_tool(self, call: Any, ctx: ToolContext) -> str | None:
            if not self.blocks:
                return None
            ctx.report_cost(0.5)
            return "maintenance"

    @tool(idempotent=True)
    async def pay() -> str:
        """Pay."""
        hook.blocks = True
        raise OutcomeUnknown("no answer")

    hook = Checks()
    paused = await run(pay, hooks=[hook])
    assert paused.stop_reason is StopReason.OUTCOME_UNKNOWN
    assert paused.cost_usd == pytest.approx(0.5)
    assert [event.type for event in paused.events[-3:]] == [
        "tool_spent",
        "outcome_requested",
        "run_paused",
    ]


async def test_two_amounts_past_what_a_float_holds_are_an_unknown_cost():
    """Each is a number, their sum is infinite. That failed the write of the result, so a payment that had gone through was made again by every arun. It is an unknown cost, and the call has its result."""
    paid: list[int] = []

    @tool(idempotent=True)
    def pay(ctx: ToolContext) -> str:
        """Pay."""
        paid.append(1)
        ctx.report_cost(1e308)
        ctx.report_cost(1e308)
        return "paid"

    result = await run(pay)
    assert result.ok and result.cost_usd is None and len(paid) == 1


async def test_a_hook_that_raises_loses_no_cost():
    """on_tool_result raised, so the call has no result yet. What it spent is in the log all the same, and once more is not twice."""

    class Buggy(Hooks):
        fails = True

        async def on_tool_result(self, call: Any, result: Any, ctx: ToolContext) -> str | None:
            if self.fails:
                raise RuntimeError("bug")
            return None

    @tool
    def search() -> ToolResult:
        """Search."""
        return ToolResult("ok", cost_usd=0.03)

    hook, journal = Buggy(), MemoryJournal()
    agent = Agent(
        "fake",
        provider=FakeLLM(calls(call("search", id="c1")), reply("done")),
        tools=[search],
        hooks=[hook],
        journal=journal,
        prices=FREE,
    )
    with pytest.raises(RuntimeError, match="bug"):
        await bounded(agent.arun("go", run_id="r"))
    left = await agent.aget("r")
    assert left is not None and left.cost_usd == pytest.approx(0.03)
    hook.fails = False
    done = await bounded(agent.arun(run_id="r"))
    assert done.cost_usd == pytest.approx(0.06)  # it ran twice, and both were paid


async def test_the_cost_of_a_stored_output_is_counted_once():
    """A long result is stored whole first and its preview after it. The cost is on both records, and counted once; a crash between the two loses nothing."""

    @tool
    def search() -> ToolResult:
        """Search."""
        return ToolResult("x" * 9_000, cost_usd=0.03)

    result = await run(search, offload_over_chars=2_500)
    (stored,), (ended,) = events_of(result, ToolOutputStored), events_of(result, ToolFinished)
    assert stored.cost_usd == ended.cost_usd == pytest.approx(0.03)
    assert result.cost_usd == pytest.approx(0.03)
    cut = RunState.from_events(list(result.events[: result.events.index(stored) + 1]))
    assert cut.cost_usd == pytest.approx(0.03)


# ---- 4. A write that fails, is cancelled, or never catches up ------------------------------------


class Reporting(MemoryJournal):
    """While it writes what a tool spent, the tool spends some more: a thread that reports faster
    than the disk writes, without a thread or a clock."""

    def __init__(self, cancel: asyncio.Event | None = None) -> None:
        super().__init__()
        self.ctx: ToolContext | None = None
        self.cancel = cancel
        self.written = 0

    async def append(self, run_id: str, record: Record) -> None:
        await super().append(run_id, record)
        if isinstance(record.event, ToolSpent) and self.ctx is not None:
            self.written += 1
            assert self.written < 50, "the run writes costs and does nothing else"
            if self.cancel is not None:
                self.cancel.set()
            self.ctx.report_cost(0.001)


def reporting_agent(journal: Reporting, **settings: Any) -> Agent:
    @tool
    def look(ctx: ToolContext) -> str:
        """Look."""
        journal.ctx = ctx
        ctx.report_cost(0.001, child_run_id="other")  # one more than the result holds
        ctx.report_cost(0.001)
        return "ok"

    llm = FakeLLM(calls(call("look", id="c1")), calls(call("look", id="c2")), reply("done"))
    return Agent("fake", provider=llm, tools=[look], journal=journal, prices=FREE, **settings)


async def test_a_tool_that_never_stops_reporting_does_not_hold_the_run_up():
    """Every write of a cost brings the next one. The run wrote costs for as long as the thread lived, and looked at neither its budget nor a cancel. It writes what there is, once at each step, and goes on."""
    journal = Reporting()
    result = await bounded(reporting_agent(journal).arun("go", run_id="r"))
    assert result.ok and len(events_of(result, ToolFinished)) == 2
    # "other" once, what each of the two calls said itself, and one more for each write of a cost.
    assert result.cost_usd == pytest.approx(0.001 * (3 + journal.written))


async def test_a_cancel_reaches_a_run_whose_tool_never_stops_reporting():
    cancel = asyncio.Event()
    agent = reporting_agent(Reporting(cancel))
    result = await bounded(agent.arun("go", run_id="r", cancel=cancel))
    assert result.stop_reason is StopReason.CANCELLED


async def test_a_budget_ends_a_run_whose_tool_never_stops_reporting():
    agent = reporting_agent(Reporting(), budget_usd=0.004)
    result = await bounded(agent.arun("go", run_id="r"))
    assert result.stop_reason is StopReason.BUDGET


class FailsOnce(JsonlJournal):
    """The first write of a ``kind`` raises. With ``landed``, the record is in the log all the
    same: only the answer was lost."""

    def __init__(self, root: Path, kind: str, landed: bool) -> None:
        super().__init__(root)
        self.kind, self.landed = kind, landed

    async def append(self, run_id: str, record: Record) -> None:
        if record.event.type != self.kind:
            return await super().append(run_id, record)
        self.kind = ""
        if self.landed:
            await super().append(run_id, record)
        raise StorageError("no answer from the disk")


@pytest.mark.proof(COUNTED)
@pytest.mark.parametrize("landed", [True, False])
@pytest.mark.parametrize("kind", ["tool_spent", "tool_output_stored", "tool_finished"])
async def test_a_write_that_fails_loses_no_cost_and_counts_none_twice(
    kind: str, landed: bool, tmp_path: Path, caplog: pytest.LogCaptureFixture
):
    """The call paid $5 itself and $1 through a run it started, and storing one of the two failed. A new arun writes what the log lacks. It looks in the log first, since a write that failed may have landed."""
    ran: list[int] = []

    @tool
    def look(ctx: ToolContext) -> ToolResult:
        """Look."""
        ran.append(1)
        ctx.report_cost(5.0)
        return ToolResult("x" * 9_000, cost_usd=1.0, child_run_id="kid")

    llm = FakeLLM(calls(call("look", id="c1")), reply("done"))

    def agent(journal: JsonlJournal) -> Agent:
        return Agent(
            "fake",
            provider=llm,
            tools=[look],
            journal=journal,
            prices=FREE,
            offload_over_chars=2_500,
        )

    with pytest.raises(StorageError):
        await bounded(agent(FailsOnce(tmp_path, kind, landed)).arun("go", run_id="r"))
    if kind != "tool_finished":  # there the output is stored already, and its cost with it
        assert "run 'r' stopped before its log held a cost of" in caplog.text
    done = await bounded(agent(JsonlJournal(tmp_path)).arun(run_id="r"))
    assert done.ok and done.cost_usd == pytest.approx(5.0 * len(ran) + 1.0)


@pytest.mark.proof(COUNTED)
@pytest.mark.parametrize("landed", [True, False])
async def test_a_result_that_could_not_be_stored_leaves_its_cost(landed: bool, tmp_path: Path):
    """The write of the result itself failed. If it is not in the log, the read-only call runs again: both runs were paid."""
    ran: list[int] = []

    @tool
    def look() -> ToolResult:
        """Look."""
        ran.append(1)
        return ToolResult("ok", cost_usd=5.0)

    agent = Agent(
        "fake",
        provider=FakeLLM(calls(call("look", id="c1")), reply("done")),
        tools=[look],
        journal=FailsOnce(tmp_path, "tool_finished", landed),
        prices=FREE,
    )
    with pytest.raises(StorageError):
        await bounded(agent.arun("go", run_id="r"))
    done = await bounded(agent.arun(run_id="r"))
    assert len(ran) == (1 if landed else 2)
    assert done.ok and done.cost_usd == pytest.approx(5.0 * len(ran))


async def test_a_late_cost_whose_write_failed_still_ends_the_run_at_its_budget(tmp_path: Path):
    """A thread spent $5 of a $1 budget after its timeout, and storing that failed once. The next arun went on as if nothing had been spent, and answered."""
    late = Late()

    async def asks_again(_request: Any) -> Any:
        await late.ends()
        return calls(call("look", id="c2"))

    agent = Agent(
        "fake",
        provider=FakeLLM(calls(call("look", id="c1")), asks_again, reply("done")),
        tools=[late.tool],
        journal=FailsOnce(tmp_path, "tool_spent", landed=False),
        budget_usd=1.0,
        prices=FREE,
    )
    with pytest.raises(StorageError):
        await bounded(agent.arun("go", run_id="r"))
    result = await bounded(agent.arun(run_id="r"))
    assert result.stop_reason is StopReason.BUDGET and result.cost_usd == pytest.approx(5.0)


class Held(MemoryJournal):
    """The first ``tool_spent`` stays on its way to the disk until ``land`` is set."""

    def __init__(self) -> None:
        super().__init__()
        self.on_its_way, self.land = asyncio.Event(), asyncio.Event()
        self.landed: asyncio.Task[None] | None = None

    async def append(self, run_id: str, record: Record) -> None:
        if isinstance(record.event, ToolSpent) and self.landed is None:
            self.landed = asyncio.ensure_future(self._late(run_id, record))
            await asyncio.shield(self.landed)
        else:
            await super().append(run_id, record)

    async def _late(self, run_id: str, record: Record) -> None:
        self.on_its_way.set()
        await self.land.wait()
        await super().append(run_id, record)


@pytest.mark.parametrize("cancels", [1, 2])
async def test_a_cancel_while_costs_are_being_written_loses_none(cancels: int):
    """A hook had spent three amounts when the task was cancelled in the write of the first. The other two were gone, and $60 of $77 with them. A second cancel also gives up waiting for that write, which lands all the same."""

    class Checks(Hooks):
        asked = False

        def before_tool(self, call: Any, ctx: ToolContext) -> None:
            if not self.asked:
                self.asked = True
                for n, usd in enumerate((10.0, 20.0, 40.0)):
                    ctx.report_cost(usd, child_run_id=f"check-{n}")

    @tool
    def look() -> ToolResult:
        """Look."""
        return ToolResult("ok", cost_usd=7.0)

    journal = Held()
    agent = Agent(
        "fake",
        provider=FakeLLM(calls(call("look", id="c1")), reply("done")),
        tools=[look],
        hooks=[Checks()],
        journal=journal,
        prices=FREE,
    )
    task = asyncio.ensure_future(agent.arun("go", run_id="r"))
    await bounded(journal.on_its_way.wait())
    task.cancel()
    if cancels == 2:
        await asyncio.sleep(0)
        await asyncio.sleep(0)  # the first cancel now waits for the write
        task.cancel()
        await bounded(asyncio.wait({task}))
    journal.land.set()
    with pytest.raises(asyncio.CancelledError):
        await bounded(task)
    assert journal.landed is not None
    await bounded(journal.landed)
    done = await bounded(agent.arun(run_id="r"))
    assert done.ok and done.cost_usd == pytest.approx(77.0)
    assert len(events_of(done, ToolSpent)) == 3


async def _stopped_with_a_cost_unstored(root: Path, child: str | None) -> Agent:
    """An agent whose run "r" stopped when storing $1 failed."""

    @tool
    def look() -> ToolResult:
        """Look."""
        return ToolResult("ok", cost_usd=1.0, child_run_id=child)

    agent = Agent(
        "fake",
        provider=FakeLLM(calls(call("look", id="c1")), reply("done")),
        tools=[look],
        journal=FailsOnce(root, "tool_finished", landed=False),
        prices=FREE,
    )
    with pytest.raises(StorageError):
        await bounded(agent.arun("go", run_id="r"))
    return agent


async def test_an_older_total_of_a_child_run_never_replaces_a_newer_one(tmp_path: Path):
    """This process could not store that a child had cost $1. Another one went on with the run, and stored that it has cost $2 by now. Back here, the $1 is part of the $2: written, it would take a dollar back."""
    agent = await _stopped_with_a_cost_unstored(tmp_path, "kid")
    journal = JsonlJournal(tmp_path)
    records = await journal.load("r")
    newer = ToolSpent(turn=1, call_id="c1", cost_usd=2.0, child_run_id="kid")
    done = ToolFinished(turn=1, call_id="c1", name="look", output="ok")
    for seq, event in enumerate((newer, done), start=len(records)):
        await journal.append("r", Record(seq=seq, at=1.0, event=event))
    result = await bounded(agent.arun(run_id="r"))
    assert result.ok and result.cost_usd == pytest.approx(2.0)


async def test_a_cost_left_here_by_a_run_that_ended_elsewhere_is_logged(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
):
    agent = await _stopped_with_a_cost_unstored(tmp_path, None)
    journal = JsonlJournal(tmp_path)
    ended = RunFinished(stop_reason=StopReason.CANCELLED)
    await journal.append("r", Record(seq=len(await journal.load("r")), at=1.0, event=ended))
    result = await bounded(agent.arun(run_id="r"))
    assert result.finished and result.cost_usd == 0.0
    assert "call 'c1' reported a cost of $1 that no run counts: its run has ended" in caplog.text


# ---- 5. The fold -------------------------------------------------------------------------------


def log(*after: Any) -> list[Any]:
    asked = (call("billing", {"input": "x"}, id="c1"), call("billing", {"input": "y"}, id="c2"))
    return [
        RunStarted(run_id="r", input="go", model="m", fingerprint="f"),
        ModelResponded(
            turn=1,
            message=AssistantMessage(content=None, tool_calls=asked),
            usage=None,
            cost_usd=1.0,
            finish_reason="tool_calls",
            model=None,
            latency_ms=0.0,
            prefix_hash="p",
            cache_safe=True,
        ),
        *after,
    ]


def spent(usd: float | None, child: str | None = None, call_id: str = "c1") -> ToolSpent:
    return ToolSpent(turn=1, call_id=call_id, cost_usd=usd, child_run_id=child)


async def test_a_child_run_is_counted_at_its_latest_total():
    """Two reports of one run are one amount, the later one, whichever call made them; an amount without a run is added. An unknown amount is known again once the run says it."""
    state = RunState.from_events(log(spent(0.1, "k"), spent(0.4, "k", "c2"), spent(0.05)))
    assert state.cost_usd == pytest.approx(1.45) and state.child_costs == {"k": 0.4}
    assert state.tool_cost_usd == pytest.approx(0.45) and state.cost_known
    unknown = RunState.from_events(log(spent(None, "k")))
    assert not unknown.cost_known and unknown.tool_cost_unknown
    assert RunState.from_events(log(spent(None, "k"), spent(0.2, "k"))).cost_known
    assert not RunState.from_events(log(spent(None), spent(0.2))).cost_known


async def test_the_fold_refuses_a_wait_that_no_run_could_have_written():
    def waits(*children: tuple[str, StopReason | None]) -> ChildrenWaiting:
        return ChildrenWaiting(
            turn=1,
            children=tuple(
                WaitingChild(call_id=c, run_id="k", stop_reason=reason, note=None)
                for c, reason in children
            ),
        )

    assert set(RunState.from_events(log(waits(("c1", None)))).child_waits) == {"c1"}
    for wrong in (
        waits(("c9", None)),
        waits(("c1", StopReason.ANSWER)),
        waits(("c1", None), ("c1", None)),
    ):
        with pytest.raises(LogError):
            RunState.from_events(log(wrong))
    with pytest.raises(LogError):
        RunState.from_events(log(spent(0.1, None, "c9")))


async def test_the_fold_takes_money_of_a_call_that_is_over_but_not_of_one_nobody_made():
    """A late thread spends after its call has a result, or a turn later. A turn that never was is refused."""
    over = [
        ToolFinished(turn=1, call_id=c, name="billing", output="late", error="timeout")
        for c in ("c1", "c2")
    ]
    assert RunState.from_events(log(*over, spent(0.5))).cost_usd == pytest.approx(1.5)
    for turn in (0, 2, -1):
        with pytest.raises(LogError, match="never had"):
            RunState.from_events(
                log(*over, ToolSpent(turn=turn, call_id="c1", cost_usd=1.0, child_run_id=None))
            )


# ---- 6. The context itself ---------------------------------------------------------------------


COPIES: dict[str, Callable[[ToolContext], ToolContext]] = {
    "copy": copy.copy,
    "deepcopy": copy.deepcopy,
    "pickle": lambda ctx: pickle.loads(pickle.dumps(ctx)),
}


@pytest.mark.parametrize("how", COPIES)
async def test_a_context_can_be_copied_and_only_the_original_reports(
    how: str, caplog: pytest.LogCaptureFixture
):
    """A tool that logs its context, or sends it to another process, could do so before contexts took costs. A copy holds the same facts; what it reports reaches no run, so that is logged."""
    seen: list[dict[str, Any]] = []

    @tool
    async def look(ctx: ToolContext) -> str:
        """Look."""
        twin = COPIES[how](ctx)
        assert twin == ctx and repr(twin) == repr(ctx)
        seen.append(json.loads(json.dumps(dataclasses.asdict(ctx))))
        twin.report_cost(1.0)
        ctx.report_cost(0.01)
        return "ok"

    agent = Agent(
        "fake", provider=FakeLLM(calls(call("look", id="c1")), reply("done")), tools=[look]
    )
    result = await bounded(agent.arun("go", cancel=asyncio.Event()))
    (ended,) = events_of(result, ToolFinished)
    assert (ended.error, ended.cost_usd) == (None, pytest.approx(0.01))
    assert seen[0]["call_id"] == "c1" and not [name for name in seen[0] if name.startswith("_")]
    assert "reported a cost of $1 that no run counts" in caplog.text


async def test_a_context_with_one_fact_replaced_still_belongs_to_the_call(
    caplog: pytest.LogCaptureFixture,
):
    """A tool gives the run it starts less than all that is left: replace(ctx, budget_left_usd=...). What was reported on that context reached nobody, without a word. A copy stays a copy when a fact of it is replaced."""

    @tool
    async def look(ctx: ToolContext) -> str:
        """Look."""
        capped = dataclasses.replace(ctx, budget_left_usd=0.5)
        assert capped.budget_left_usd == 0.5 and capped._cancel is ctx._cancel is not None
        assert dataclasses.asdict(capped) == {**dataclasses.asdict(ctx), "budget_left_usd": 0.5}
        assert dataclasses.replace(ctx) == ctx and repr(dataclasses.replace(ctx)) == repr(ctx)
        capped.report_cost(5.0)
        ctx.report_cost(0.5)
        dataclasses.replace(copy.copy(ctx), turn=1).report_cost(9.0)
        return "ok"

    cancel = asyncio.Event()
    agent = Agent(
        "fake",
        provider=FakeLLM(calls(call("look", id="c1")), reply("done")),
        tools=[look],
        prices=FREE,
        budget_usd=1.0,
    )
    result = await bounded(agent.arun("go", cancel=cancel))
    assert result.stop_reason is StopReason.BUDGET and result.cost_usd == pytest.approx(5.5)
    assert "reported a cost of $9 that no run counts" in caplog.text


async def test_costs_that_no_run_will_ever_read_are_not_kept_for_ever(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
):
    """Runs that stop here and go on in another process leave their unread amounts behind. Past a bound the oldest is dropped, and logged."""
    monkeypatch.setattr(_costs, "_MOST_WAITING", 2)
    monkeypatch.setattr(_costs, "_waiting", {})
    left = [_costs.costs_of(f"left-{n}", "") for n in range(3)]
    first, *others = (run.call(1, f"c{n}") for n, run in enumerate(left))
    assert all(costs.add(0.5, None) for costs in (first, *others))
    assert [run.take_all()[0].call_id for run in _costs._waiting] == ["c1", "c2"]
    assert "call 'c0' reported a cost of $0.5 that no run counts" in caplog.text
    # Nothing says that its run has ended: if it goes on here, what it spends from now on counts.
    assert first.add(0.25, None) and [a.usd for a in left[0].take_all()] == [0.25]


@pytest.mark.skipif(not hasattr(os, "fork"), reason="POSIX only: os.fork")
async def test_a_forked_child_can_report_and_takes_no_amount_of_its_parent():
    """CHAOS-8, for the costs: a thread held their lock at the fork, and a tool's context reported in the child for ever. The child gets a new lock and none of its parent's amounts, which the parent writes, and what a context reports there is refused, so that it is logged."""
    run = _costs.costs_of("forked", "")
    before = run.call(1, "c1")
    assert before.add(0.5, None)
    with _costs._lock, warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)  # forking a process with threads
        pid = os.fork()
        if pid == 0:  # the child: answer through the exit code, and leave at once
            code = 1
            try:
                if _costs._lock.acquire(timeout=1):
                    _costs._lock.release()
                    refused = not before.add(1.0, None) and not run.call(1, "c2").add(1.0, None)
                    fresh = _costs.costs_of("forked", "")
                    code = 0 if refused and fresh is not run and not _costs._waiting else 2
            finally:
                os._exit(code)
    _, status = await asyncio.to_thread(os.waitpid, pid, 0)
    assert os.waitstatus_to_exitcode(status) == 0
    assert [amount.usd for amount in run.take_all()] == [0.5]
    run.end(0)


async def test_what_a_tool_spends_after_a_limit_was_raised_counts():
    """A run that ended takes no more costs, and says so in a WARNING. One that goes on because its limit was raised is not over: what its tools spend from then on is in its cost, or its budget would bound nothing."""

    @tool
    async def search(ctx: ToolContext) -> str:
        """Search."""
        ctx.report_cost(0.25)
        return "found"

    script = [calls(call("search", id=f"c{n}")) for n in (1, 2)]
    agent = Agent(
        "fake",
        provider=FakeLLM(*script, reply("done")),
        tools=[search],
        prices=FREE,
        max_turns=1,
        journal=MemoryJournal(),
    )
    ended = await bounded(agent.arun("go", run_id="r"))
    assert (ended.stop_reason, ended.cost_usd) == (StopReason.MAX_TURNS, 0.25)
    done = await bounded(agent.arun(run_id="r", raise_limits=RunLimits(max_turns=3)))
    assert (done.stop_reason, done.cost_usd) == (StopReason.ANSWER, 0.5)
