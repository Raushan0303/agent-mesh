"""A cancel that comes while a step works is written to the run's log at once. The step goes on to
its end, which can take long, and a process that dies meanwhile leaves nothing but the log: whoever
goes on with the run must read there that it was told to stop."""

import asyncio
import inspect
import logging
import os
import signal
import subprocess
import sys
import textwrap
import threading
import unittest
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any, TypeVar

import pytest

import meshloop.agent
from meshloop import (
    Agent,
    MemoryJournal,
    ModelRequest,
    ModelResponse,
    Price,
    ProviderError,
    RunResult,
    StopReason,
    StorageError,
    ToolCall,
    ToolContext,
    _costs,
    tool,
)
from meshloop.errors import LogError
from meshloop.evals.replay import areplay
from meshloop.events import CancelRequested, ChildrenWaiting, Event, Record, RunFinished
from meshloop.journal_sqlite import SqliteJournal
from meshloop.recovery import scan
from meshloop.testing import FakeLLM, call, calls, reply
from meshloop.verify import Verdict, happened

pytestmark = pytest.mark.asyncio

T = TypeVar("T")

IN_THE_LOG = (
    "a cancel is in a run's log while the step that it found at work still runs, and before an agent "
    "of the run ends for it: when the process dies then, the next one ends the run as cancelled and "
    "starts nothing new"
)
RESULT_KEPT = (
    "a cancel that cannot be written to the log takes no result with it: what the step at work gave "
    "is stored, the cancel is written once at most, and the run ends as cancelled"
)
STOPS_AT_ONCE = (
    "a program that sets the event and cancels its tasks right after leaves a run whose log says that "
    "it was told to stop, or a WARNING within 5 seconds that it does not, and what a tool had done by "
    "then is in the log too"
)
TOLD_ONCE = (
    "once a run was told to stop, no other call of that reply starts and nobody is asked about one: "
    "also when another thread sets the event, in asyncio's debug mode too, and when it is cleared "
    "again while the step works"
)
OTHER_LOOP = (
    "an agent that a sync tool drives in an event loop of its own has its caller write the cancel in "
    "the caller's loop, waits no longer than 5 seconds for it, and writes nothing to the log of a run "
    "that arun has left"
)
OVER_BY_THEN = (
    "arun lets go of a run only once its cancel is written: the end of a step cuts off neither that "
    "write nor an observer that is shown it, and task.cancel(), once or again, only the observer and "
    "a write that takes longer than 5 seconds, so the next arun finds a whole log"
)
REPLAY_NOTICES = (
    "a replay says so when today's loop no longer writes down that a run was told to stop, forgets it "
    "after a restart, pauses all the same, or starts another call of that reply"
)
REPLAY_WAITS = (
    "a replay tells a run to stop at the last thing that its step waits for, also before a call starts "
    "again and while a tool's check looks, and says so when today's loop then starts a call or leaves "
    "the run open"
)
REPLAY_SAME = (
    "a replay finds a cancelled run of today's loop unchanged, wherever its log says that it was told "
    "to stop: as agents wait, as a call runs again, and when the process died then too"
)


async def bounded(awaitable: Awaitable[T], seconds: float = 20.0) -> T:
    async with asyncio.timeout(seconds):
        return await awaitable


class Books(MemoryJournal):
    """A journal that keeps the order of all records, and whose process can die: at ``dies``, right
    after a record that fits it, or by hand. A dead process writes nothing more."""

    def __init__(self, dies: Callable[[str, Event], bool] = lambda run_id, event: False) -> None:
        super().__init__()
        self.dies, self.dead, self.gone = dies, asyncio.Event(), asyncio.Event()
        self.order: list[tuple[str, str]] = []

    async def append(self, run_id: str, record: Record) -> None:
        if self.dead.is_set():
            raise StorageError("this process is dead")
        await super().append(run_id, record)
        self.order.append((run_id, record.event.type))
        if self.dies(run_id, record.event):
            self.dead.set()
            await self.gone.wait()  # nobody hears of that write
            raise StorageError("this process is dead")

    def after_a_restart(self) -> "Books":
        """What the next process finds."""
        _costs._runs.clear()  # what the process had in memory only
        _costs._waiting.clear()
        found = Books()
        found._runs = {run_id: list(records) for run_id, records in self._runs.items()}
        return found

    def types(self, run_id: str) -> list[str]:
        return [record.event.type for record in self._runs.get(run_id, [])]


class Gate:
    """A step that works until it is let go."""

    def __init__(self) -> None:
        self.reached, self.open = asyncio.Event(), asyncio.Event()

    async def __call__(self, *_: object) -> None:
        self.reached.set()
        await self.open.wait()


async def until(true: Callable[[], bool], seconds: float = 20.0) -> None:
    async with asyncio.timeout(seconds):
        while not true():  # noqa: ASYNC110
            await asyncio.sleep(0.005)


async def dies(running: "asyncio.Task[RunResult]", journal: Books) -> None:
    """The process ends here: nothing it does after this counts."""
    journal.dead.set()
    journal.gone.set()
    running.cancel()
    await asyncio.gather(running, return_exceptions=True)


# ---- the steps that a cancel can find at work

NEXT = calls(call("pay", {"bill": "b2"}, id="next"))


def reading(gate: Gate, journal: Books, paid: list[str]) -> Agent:
    """A tool that only reads is at work: the log says nothing about it."""

    @tool
    async def look(bill: str) -> str:
        """Look at a bill."""
        await gate()
        return "it is due"

    llm = FakeLLM(calls(call("look", {"bill": "b1"}, id="c1")), NEXT, reply("done"))
    return Agent("m", provider=llm, tools=[look, paying(paid)], journal=journal)


def paying(paid: list[str], gate: Gate | None = None, *, asks: bool = False) -> Any:
    @tool(idempotent=True, requires_approval=asks)
    async def pay(bill: str, ctx: ToolContext) -> str:
        """Pay a bill."""
        paid.append(bill)
        if gate is not None:
            await gate()
        return "paid"

    return pay


def acting(gate: Gate, journal: Books, paid: list[str]) -> Agent:
    """A payment is at work, and another one comes after it."""
    both = calls(call("pay", {"bill": "b1"}, id="c1"), call("pay", {"bill": "b2"}, id="next"))
    tools = [paying(paid, gate)]
    return Agent("m", provider=FakeLLM(both, reply("done")), tools=tools, journal=journal)


def asking(gate: Gate, journal: Books, paid: list[str]) -> Agent:
    """The model is at work."""

    async def slow(_request: ModelRequest) -> ModelResponse:
        await gate()
        return NEXT

    llm = FakeLLM(slow, NEXT, reply("done"))
    return Agent("m", provider=llm, tools=[paying(paid)], journal=journal)


def counting(gate: Gate, journal: Books, paid: list[str]) -> Agent:
    """The provider counts the tokens of a request that may be too long."""

    class Counts(FakeLLM):
        async def count_tokens(self, _request: ModelRequest) -> int:
            await gate()
            return 10

    return Agent(
        "m",
        provider=Counts(NEXT, reply("done")),
        tools=[paying(paid)],
        journal=journal,
        system="7" * 5_000,
        max_context_tokens=4_000,
        max_output_tokens=100,
    )


def deciding(gate: Gate | None, journal: Books, paid: list[str]) -> Agent:
    """A person looks at a call. (Without a ``gate`` nobody is there, so the run waits.)"""

    async def approve(_call: ToolCall, _ctx: ToolContext) -> bool:
        assert gate is not None
        await gate()
        return True

    tools = [paying(paid, asks=True)]
    llm, asked = FakeLLM(NEXT, reply("done")), None if gate is None else approve
    return Agent("m", provider=llm, tools=tools, journal=journal, approve=asked)


def delegating(gate: Gate, journal: Books, paid: list[str]) -> Agent:
    """An agent two levels down is at work."""

    async def slow(_request: ModelRequest) -> ModelResponse:
        await gate()
        return NEXT

    low = Agent("low", provider=FakeLLM(slow, reply("low")), tools=[paying(paid)], journal=journal)
    ask = calls(call("low", {"input": "go"}, id="l1"))
    mid = Agent(
        "mid",
        provider=FakeLLM(ask, NEXT, reply("mid")),
        tools=[low.as_tool("low", "Works."), paying(paid)],
        journal=journal,
    )
    go = calls(call("mid", {"input": "go"}, id="m1"))
    return Agent(
        "top",
        provider=FakeLLM(go, NEXT, reply("top")),
        tools=[mid.as_tool("mid", "Works."), paying(paid)],
        journal=journal,
    )


STEPS = [reading, acting, asking, counting, deciding, delegating]


@pytest.mark.proof(IN_THE_LOG)
@pytest.mark.parametrize("step", STEPS)
async def test_a_cancel_is_in_the_log_while_the_step_still_works(step):
    """It was in the log only once the step had ended, or never: the run then ended by the event in
    this process. Now the log says it at once, one time, and the step goes on to its end."""
    gate, journal, paid, cancel = Gate(), Books(), [], asyncio.Event()
    agent = step(gate, journal, paid)
    running = asyncio.create_task(agent.arun("go", run_id="r", cancel=cancel))
    await bounded(gate.reached.wait())
    assert "cancel_requested" not in journal.types("r")
    cancel.set()
    await until(lambda: "cancel_requested" in journal.types("r"))
    assert not running.done()
    before = list(paid)
    gate.open.set()
    result = await bounded(running)
    assert result.stop_reason is StopReason.CANCELLED and paid == before
    assert all(journal.types(run_id).count("cancel_requested") <= 1 for run_id in journal._runs)
    replayed = await areplay(agent, journal._runs["r"])
    assert replayed.ok, replayed.text()


@pytest.mark.proof(IN_THE_LOG)
@pytest.mark.parametrize("by", ["a scan", "an arun"])
@pytest.mark.parametrize("step", STEPS)
async def test_a_process_that_dies_in_the_cancelled_step_leaves_a_run_that_ends(step, by):
    """The next process has no event that says it. It went on with the run, and paid."""
    gate, journal, paid, cancel = Gate(), Books(), [], asyncio.Event()
    running = asyncio.create_task(step(gate, journal, paid).arun("go", run_id="r", cancel=cancel))
    await bounded(gate.reached.wait())
    cancel.set()
    await until(lambda: "cancel_requested" in journal.types("r"))
    await dies(running, journal)

    found, before, opened = journal.after_a_restart(), list(paid), Gate()
    opened.open.set()
    agent = step(opened, found, paid)
    if by == "a scan":
        for _ in range(3):
            await bounded(scan(found, [agent], outage_wait=0))
        ended = await agent.aget("r")
    else:
        ended = await bounded(agent.arun(run_id="r"))
    assert paid == before
    if step is acting:  # a payment that was cut off: a person says what it did, and then it ends
        assert ended.stop_reason is StopReason.OUTCOME_UNKNOWN
        ended = await bounded(agent.arun(run_id="r", outcomes={"c1": "paid"}))
    assert ended.stop_reason is StopReason.CANCELLED and paid == before
    assert found.types("r").count("cancel_requested") == 1
    assert found.types("r").count("model_requested") == journal.types("r").count("model_requested")
    await bounded(scan(found, [agent], outage_wait=0))
    assert await found.unfinished() == await found.unfinished(paused=True) == []
    replayed = await areplay(agent, found._runs["r"])
    assert replayed.ok, replayed.text()


@pytest.mark.proof(IN_THE_LOG)
@pytest.mark.parametrize("dies_at", ["run_finished", "tool_finished"])
async def test_the_caller_says_that_it_was_cancelled_before_its_agent_ends(dies_at):
    """The agent ended as cancelled in its own log, and the process died before the caller's log said
    why. The next one read "the agent gave no answer", and its model asked for the work again. So the
    agent waits for that record, also when the disk takes its time over it."""
    gate, paid, cancel = Gate(), [], asyncio.Event()

    class Slow(Books):
        async def append(self, run_id: str, record: Record) -> None:
            if run_id == "r" and isinstance(record.event, CancelRequested):
                await asyncio.sleep(0.1)
            await super().append(run_id, record)

    journal = Slow(lambda run_id, event: event.type == dies_at and cancel.is_set())
    agent = delegating(gate, journal, paid)
    running = asyncio.create_task(agent.arun("go", run_id="r", cancel=cancel))
    await bounded(gate.reached.wait())
    cancel.set()
    gate.open.set()  # the step ends at once, so the agent reads the cancel before anybody else
    await bounded(journal.dead.wait())
    await dies(running, journal)
    said = [run_id for run_id, kind in journal.order if kind == "cancel_requested"]
    ends = [run_id for run_id, kind in journal.order if kind == "run_finished"]
    assert said[0] == "r" and len(said) == len(set(said))
    for ended in ends:  # each caller's log, before the end of its agent's run
        above = journal._runs[ended][0].event.parent_run_id
        order = journal.order
        assert order.index((above, "cancel_requested")) < order.index((ended, "run_finished"))
    found = journal.after_a_restart()
    agent = delegating(gate, found, paid)
    for _ in range(3):
        await bounded(scan(found, [agent], outage_wait=0))
    assert (await agent.aget("r")).stop_reason is StopReason.CANCELLED and paid == []
    assert await found.unfinished() == await found.unfinished(paused=True) == []


def set_by_a_thread(cancel: asyncio.Event) -> list[BaseException]:
    """What the thread is told for it."""
    raised: list[BaseException] = []

    def work() -> None:
        try:
            cancel.set()
        except BaseException as exc:
            raised.append(exc)

    thread = threading.Thread(target=work)
    thread.start()
    thread.join()
    return raised


async def stopped_by_a_thread() -> None:
    gate, journal, paid, cancel = Gate(), Books(), [], asyncio.Event()
    running = asyncio.create_task(acting(gate, journal, paid).arun("go", run_id="r", cancel=cancel))
    await bounded(gate.reached.wait())
    await asyncio.sleep(0.02)  # by now whoever would wait for the event does
    assert set_by_a_thread(cancel) == []
    await until(lambda: "cancel_requested" in journal.types("r"), 5)
    gate.open.set()
    assert (await bounded(running, 5)).stop_reason is StopReason.CANCELLED and paid == ["b1"]


async def on_a_thread(work: Callable[[], object]) -> None:
    """In an event loop of its own: one that hangs for good must not hold up the other tests."""
    raised: list[BaseException] = []

    def run() -> None:
        try:
            work()
        except BaseException as exc:
            raised.append(exc)

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    await asyncio.to_thread(thread.join, 15)
    assert not thread.is_alive() and not raised, raised or "it hangs"


@pytest.mark.proof(TOLD_ONCE)
@pytest.mark.parametrize("debug", [False, True])
async def test_another_thread_may_set_the_cancel(debug):
    """``asyncio.Event`` is for one thread: in asyncio's debug mode ``set()`` raised in the thread, as
    the run waited for the event, and that wait then never ended. So the run only looks at it."""
    await on_a_thread(lambda: asyncio.run(stopped_by_a_thread(), debug=debug))


@pytest.mark.proof(TOLD_ONCE)
async def test_a_thread_may_set_the_cancel_in_an_asyncio_test_of_unittest():
    """``IsolatedAsyncioTestCase`` turns the debug mode on."""

    class Stops(unittest.IsolatedAsyncioTestCase):
        async def test_it(self) -> None:
            self.assertTrue(asyncio.get_running_loop().get_debug())
            await stopped_by_a_thread()

    result = unittest.TestResult()
    await on_a_thread(lambda: Stops("test_it").run(result))
    assert result.testsRun == 1 and result.wasSuccessful(), result.errors + result.failures


@pytest.mark.proof(TOLD_ONCE)
async def test_the_caller_may_wait_for_its_event_in_another_loop():
    """An ``asyncio.Event`` belongs to the first loop that waits for it. That was the run's."""
    gate, journal, paid, cancel = Gate(), Books(), [], asyncio.Event()
    running = asyncio.create_task(acting(gate, journal, paid).arun("go", run_id="r", cancel=cancel))
    await bounded(gate.reached.wait())
    await asyncio.sleep(0.02)
    waits, loops = threading.Event(), list[asyncio.AbstractEventLoop]()

    async def shutdown() -> bool:
        loops.append(asyncio.get_running_loop())
        loops[0].call_soon(waits.set)
        return await bounded(cancel.wait())

    other = asyncio.create_task(asyncio.to_thread(asyncio.run, shutdown()))
    assert await asyncio.to_thread(waits.wait, 20)
    loops[0].call_soon_threadsafe(cancel.set)
    assert await bounded(other)
    await until(lambda: "cancel_requested" in journal.types("r"))
    gate.open.set()
    assert (await bounded(running)).stop_reason is StopReason.CANCELLED and paid == ["b1"]


# ---- an agent in an event loop of its own


class Desk:
    """A sync tool that runs another agent the way it can: in an event loop of its own. That one's model
    is at work until ``go``."""

    def __init__(self, journal: "Books") -> None:
        self.journal, self.cancel, self.go = journal, asyncio.Event(), threading.Event()
        self.reached, self.ended = threading.Event(), list[RunResult]()

        async def slow(_request: ModelRequest) -> ModelResponse:
            self.reached.set()
            while not self.go.is_set():  # noqa: ASYNC110
                await asyncio.sleep(0.005)
            return NEXT

        low = Agent(
            "low", provider=FakeLLM(slow, reply("low")), tools=[paying([])], journal=Books()
        )

        @tool
        def ask(ctx: ToolContext) -> str:
            """Ask the other agent."""
            told = low.arun("go", run_id="low", parent=ctx, cancel=self.cancel)
            self.ended.append(asyncio.run(told))
            return "asked"

        llm = FakeLLM(calls(call("ask", id="a1")), NEXT, reply("done"))
        self.agent = Agent("m", provider=llm, tools=[ask, paying([])], journal=journal)

    async def at_work(self) -> "asyncio.Task[RunResult]":
        running = asyncio.create_task(self.agent.arun("go", run_id="r", cancel=self.cancel))
        await until(self.reached.is_set)
        return running


@pytest.mark.proof(OTHER_LOOP)
@pytest.mark.parametrize("debug", [False, True])
async def test_an_agent_in_a_loop_of_its_own_is_told_to_stop_too(debug):
    """It wrote to its caller's log from its own loop, and waited there for a lock of the other one: a
    ``RuntimeError``, and in asyncio's debug mode it hung for good."""

    async def stopped() -> None:
        desk = Desk(journal := Slow())
        running = await desk.at_work()
        desk.cancel.set()
        await bounded(journal.write.reached.wait())
        await asyncio.sleep(0.15)  # by now the agent looked at the event as well
        journal.write.open.set()
        await until(lambda: "cancel_requested" in journal.types("r"))
        desk.go.set()
        assert (await bounded(running, 10)).stop_reason is StopReason.CANCELLED
        assert [result.stop_reason for result in desk.ended] == [StopReason.CANCELLED]
        assert journal.types("r").count("cancel_requested") == 1

    await on_a_thread(lambda: asyncio.run(stopped(), debug=debug))


@pytest.mark.proof(OTHER_LOOP)
async def test_an_agent_in_a_loop_of_its_own_writes_nothing_once_its_caller_was_left():
    """``task.cancel()`` ends the caller and not the tool's thread. The next ``arun`` met "another
    writer" when the event was set after that."""
    desk = Desk(journal := Books())
    running = await desk.at_work()
    running.cancel()
    await asyncio.gather(running, return_exceptions=True)
    before = journal.types("r")
    desk.cancel.set()
    await asyncio.sleep(0.15)
    desk.go.set()
    await until(lambda: bool(desk.ended))
    assert desk.ended[0].stop_reason is StopReason.CANCELLED and journal.types("r") == before


@pytest.mark.proof(OTHER_LOOP)
@pytest.mark.parametrize("loop_is", ["closed", "busy"])
async def test_an_agent_does_not_wait_for_a_loop_that_is_gone(loop_is, monkeypatch):
    monkeypatch.setattr("meshloop.agent._STORE_WAIT_S", 0.05)
    told: list[bool] = []

    def work() -> None:
        async def run_of_the_caller() -> Any:
            return meshloop.agent._Run(Agent("m", provider=FakeLLM()), "r", [])

        loop = asyncio.new_event_loop()  # it runs nothing after this
        run = loop.run_until_complete(run_of_the_caller())
        run.cancel = asyncio.Event()
        run.cancel.set()
        if loop_is == "closed":
            loop.close()
        told.append(asyncio.run(run.note_cancel()))
        if loop_is == "busy":
            run.cancel = None  # its arun is over by the time that the loop goes on
            loop.run_until_complete(asyncio.sleep(0))
        loop.close()

    await on_a_thread(work)
    assert told == [loop_is == "closed"]  # there is nothing to try again then


@pytest.mark.proof(TOLD_ONCE)
@pytest.mark.parametrize("then", ["cleared", "cleared and set again"])
@pytest.mark.parametrize("step", STEPS)
async def test_a_cancel_counts_though_its_event_is_cleared_while_the_step_works(step, then):
    """An app that has one event for all its runs. The log said that the run was told to stop, and the
    next payment started."""
    gate, journal, paid, cancel = Gate(), Books(), [], asyncio.Event()
    agent = step(gate, journal, paid)
    running = asyncio.create_task(agent.arun("go", run_id="r", cancel=cancel))
    await bounded(gate.reached.wait())
    cancel.set()
    await until(lambda: "cancel_requested" in journal.types("r"))
    cancel.clear()
    if then != "cleared":
        cancel.set()
        cancel.clear()
    before = list(paid)
    gate.open.set()
    assert (await bounded(running)).stop_reason is StopReason.CANCELLED and paid == before
    assert journal.types("r").count("cancel_requested") == 1
    assert await journal.unfinished() == []
    replayed = await areplay(agent, journal._runs["r"])
    assert replayed.ok, replayed.text()


@pytest.mark.proof(TOLD_ONCE)
@pytest.mark.parametrize("takes_s", [0, 0.2])
async def test_nobody_is_asked_about_the_other_calls_of_a_reply_after_a_cancel(takes_s):
    """The person who was asked first said stop. The next two were asked all the same, about payments
    that could not happen any more."""
    cancel, journal, paid, asked = asyncio.Event(), Books(), [], []

    async def approve(asks: ToolCall, _ctx: ToolContext) -> bool:
        asked.append(asks.id)
        cancel.set()
        await asyncio.sleep(takes_s)
        return True

    three = calls(*(call("pay", {"bill": f"b{n}"}, id=f"c{n}") for n in range(3)))
    llm, tools = FakeLLM(three, reply("done")), [paying(paid, asks=True)]
    agent = Agent("m", provider=llm, tools=tools, journal=journal, approve=approve)
    ended = await bounded(agent.arun("go", run_id="r", cancel=cancel))
    assert ended.stop_reason is StopReason.CANCELLED and asked == ["c0"] and paid == []
    replayed = await areplay(agent, journal._runs["r"])
    assert replayed.ok, replayed.text()


async def test_a_cancel_that_comes_during_a_step_ends_the_run_and_does_not_leave_it_waiting():
    """The step ends in a pause or an outage, for which ``arun`` returns. With a cancel there is
    nothing to wait for."""
    gate, cancel = Gate(), asyncio.Event()

    async def down(_request: ModelRequest) -> ModelResponse:
        await gate()
        raise ProviderError("overloaded", status=503, retryable=True)

    agent = Agent("m", provider=FakeLLM(down), journal=MemoryJournal())
    running = asyncio.create_task(agent.arun("go", run_id="r", cancel=cancel))
    await bounded(gate.reached.wait())
    cancel.set()
    gate.open.set()
    assert (await bounded(running)).stop_reason is StopReason.CANCELLED


async def test_a_run_that_was_cancelled_while_a_person_was_asked_ends_without_an_answer():
    """The log ends with the question and the cancel. A scan took it for a run that waits for a
    person, so it stayed open until somebody approved a payment of a run that had been cancelled."""
    journal, paid = Books(), []
    agent = deciding(None, journal, paid)
    assert (await bounded(agent.arun("go", run_id="r"))).stop_reason is StopReason.NEEDS_APPROVAL
    assert await scan(journal, [agent]) == []
    last = journal._runs["r"][-1]
    cancelled = last.model_copy(update={"seq": last.seq + 1, "event": CancelRequested()})
    await journal.append("r", cancelled)
    (ended,) = await bounded(scan(journal, [agent]))
    assert ended.stop_reason is StopReason.CANCELLED and paid == []


def out(_request: ModelRequest) -> ModelResponse:
    raise ProviderError("overloaded", status=503, retryable=True)


@pytest.mark.proof(IN_THE_LOG)
@pytest.mark.parametrize("one_journal", [True, False])
@pytest.mark.parametrize("waits_for", ["an approval", "its provider"])
async def test_a_cancelled_run_does_not_wait_for_what_its_agent_waits_for(waits_for, one_journal):
    """The agent waits: for a person, or for a provider that a scan leaves alone for a minute. The
    process died after it had written the cancel, before the agent's own log said anything."""
    paid: list[str] = []
    journal = Books(lambda run_id, event: isinstance(event, CancelRequested))
    other = Books()  # when the agent has one of its own, only the caller's log is known to a scan

    def office(books: Books) -> Agent:
        asks = waits_for == "an approval"
        llm = FakeLLM(NEXT if asks else out, NEXT, reply("done"))
        tools = [paying(paid, asks=asks)]
        keeps = books if one_journal else other
        billing = Agent("billing", provider=llm, tools=tools, journal=keeps)
        ask = calls(call("billing", {"input": "go"}, id="b"))
        helpers = [billing.as_tool("billing", "Pays bills.")]
        model = FakeLLM(ask, NEXT, reply("done"))
        return Agent("office", provider=model, tools=helpers, journal=books)

    agent, cancel = office(journal), asyncio.Event()
    waiting = await bounded(agent.arun("go", run_id="r"))
    assert not waiting.finished and waiting.waiting_children
    cancel.set()
    running = asyncio.create_task(agent.arun(run_id="r", cancel=cancel))
    await bounded(journal.dead.wait())
    await dies(running, journal)
    assert journal.types("r")[-1] == "cancel_requested"

    found = journal.after_a_restart()
    (ended,) = await bounded(scan(found, [office(found)]))
    assert ended.stop_reason is StopReason.CANCELLED and paid == []
    for books in (found, other):
        assert await books.unfinished() == await books.unfinished(paused=True) == []


@pytest.mark.proof(IN_THE_LOG)
async def test_a_cancelled_run_does_not_wait_for_the_end_of_an_outage():
    gate, cancel = Gate(), asyncio.Event()
    journal = Books(lambda run_id, event: event.type == "model_failed")

    async def down(request: ModelRequest) -> ModelResponse:
        await gate()
        return out(request)

    agent = Agent("m", provider=FakeLLM(down), journal=journal)
    running = asyncio.create_task(agent.arun("go", run_id="r", cancel=cancel))
    await bounded(gate.reached.wait())
    cancel.set()
    await until(lambda: "cancel_requested" in journal.types("r"))
    gate.open.set()
    await bounded(journal.dead.wait())
    await dies(running, journal)

    found, llm = journal.after_a_restart(), FakeLLM(reply("done"))
    (ended,) = await bounded(scan(found, [Agent("m", provider=llm, journal=found)]))
    assert ended.stop_reason is StopReason.CANCELLED and not llm.requests


async def test_an_agent_that_waits_beside_a_cancelled_one_replays_as_it_ended():
    """Both agents have used up their parts of the budget, and then the first one goes on alone with
    what is left. A cancel comes, that one ends, and only the next step ends the other. A replay that
    took both ends for the end of one step said that the loop had changed."""
    gate, journal, paid, cancel = Gate(), Books(), [], asyncio.Event()

    async def slow(_request: ModelRequest) -> ModelResponse:
        await gate()
        return calls(call("pay", {"bill": "b2"}, id="p2"), cost_usd=0.0145)  # nothing is left

    def priced(name: str, *script: Any, **more: Any) -> Agent:
        return Agent(
            name,
            provider=FakeLLM(*script),
            journal=journal,
            prices={name: Price(input=1, output=1)},
            max_output_tokens=10_000,  # so a call can cost a bit more than $0.01
            **more,
        )

    dear = calls(call("pay", {"bill": "b1"}, id="p1"), cost_usd=0.02)
    low = [priced(name, dear, slow, tools=[paying(paid)]) for name in "ab"]
    both = calls(*(call(name, {"input": "go"}, id=name) for name in "ab"), cost_usd=0.001)
    helpers = [agent.as_tool(name, "Works.") for agent, name in zip(low, "ab", strict=True)]
    agent = priced(
        "top", both, reply("top"), tools=helpers, budget_usd=0.055, sequential_side_effects=False
    )
    running = asyncio.create_task(agent.arun("go", run_id="r", cancel=cancel))
    await bounded(gate.reached.wait())
    cancel.set()
    await until(lambda: "cancel_requested" in journal.types("r"))
    gate.open.set()
    assert (await bounded(running)).stop_reason is StopReason.CANCELLED and paid == ["b1", "b1"]
    ends = [r.event.call_id for r in journal._runs["r"] if r.event.type == "tool_finished"]
    assert ends == ["a", "b"]
    replayed = await areplay(agent, journal._runs["r"])
    assert replayed.ok, replayed.text()


# ---- the write fails


class Fails(Books):
    """The first writes of a cancel fail, and may have landed all the same."""

    def __init__(self, times: int, *, landed: bool) -> None:
        super().__init__()
        self.left, self.landed = times, landed

    async def append(self, run_id: str, record: Record) -> None:
        if isinstance(record.event, CancelRequested) and self.left:
            self.left -= 1
            if self.landed:
                await super().append(run_id, record)
            raise StorageError("the disk is full")
        await super().append(run_id, record)


@pytest.mark.proof(RESULT_KEPT)
@pytest.mark.parametrize("times, landed", [(1, False), (1, True), (99, False)])
@pytest.mark.parametrize("step", [reading, acting, asking, delegating])
async def test_a_cancel_that_cannot_be_written_loses_no_result(step, times, landed, caplog):
    """Any other write that fails ends the ``arun``, and the result of a payment that ran meanwhile
    would be lost with it."""
    gate, journal, paid, cancel = Gate(), Fails(times, landed=landed), [], asyncio.Event()
    agent = step(gate, journal, paid)
    running = asyncio.create_task(agent.arun("go", run_id="r", cancel=cancel))
    await bounded(gate.reached.wait())
    with caplog.at_level(logging.WARNING, logger="meshloop.agent"):
        cancel.set()
        await until(lambda: "could not be written to its log" in caplog.text)
        before = list(paid)
        gate.open.set()
        result = await bounded(running)
    assert result.stop_reason is StopReason.CANCELLED and paid == before
    if step is not asking:
        assert "tool_finished" in journal.types("r")
    assert journal.types("r").count("cancel_requested") <= 1
    if landed:
        assert journal.types("r").count("cancel_requested") == 1
    assert [record.seq for record in journal._runs["r"]] == list(range(len(journal._runs["r"])))
    warned = [r for r in caplog.records if "'r' could not be written" in r.getMessage()]
    assert len(warned) == 1
    assert tuple(record.event for record in journal._runs["r"]) == result.events


@pytest.mark.proof(RESULT_KEPT)
async def test_a_cancel_is_written_again_until_it_is_in_the_log(monkeypatch):
    """The step can work for an hour, and the disk is full for a second."""
    monkeypatch.setattr("meshloop.agent._RETRY_FIRST_S", 0.01)
    gate, journal, cancel = Gate(), Fails(3, landed=False), asyncio.Event()
    running = asyncio.create_task(reading(gate, journal, []).arun("go", run_id="r", cancel=cancel))
    await bounded(gate.reached.wait())
    cancel.set()
    await until(lambda: "cancel_requested" in journal.types("r"))
    assert journal.left == 0 and not running.done()
    gate.open.set()
    assert (await bounded(running)).stop_reason is StopReason.CANCELLED


@pytest.mark.proof(RESULT_KEPT)
async def test_a_cancel_does_not_write_into_the_log_of_a_run_that_another_worker_took():
    """Its lease ran out while the step was at work. The journal refuses the late records, as it does
    any other of that worker."""
    gate, journal, paid, cancel = Gate(), Books(), [], asyncio.Event()
    running = asyncio.create_task(
        reading(gate, journal, paid).arun("go", run_id="r", cancel=cancel)
    )
    await bounded(gate.reached.wait())
    last = journal._runs["r"][-1]
    other = Record.model_validate(
        {"seq": last.seq + 1, "event": {"type": "run_resumed", "attempt_id": "another"}}
    )
    journal._runs["r"].append(other)
    cancel.set()
    gate.open.set()
    with pytest.raises(LogError, match="another writer"):
        await bounded(running)
    assert journal._runs["r"][-1] == other


class Unreadable(Fails):
    """The first write of a cancel fails, and so do the next ``reads`` of the log."""

    def __init__(self, reads: int, *, landed: bool) -> None:
        super().__init__(1, landed=landed)
        self.reads, self.raises = reads, StorageError

    async def load(self, run_id: str) -> list[Record]:
        if not self.left and self.reads:
            self.reads -= 1
            raise self.raises("the connection was lost")
        return await super().load(run_id)


@pytest.mark.proof(RESULT_KEPT)
@pytest.mark.parametrize("landed", [False, True])
@pytest.mark.parametrize("reads", [1, 4])
async def test_a_log_that_cannot_be_read_back_at_once_loses_no_result(reads, landed, monkeypatch):
    """Whether that write landed is read back before the result of the payment is stored. When this
    failed too, the ``arun`` ended there, and a person was asked what the payment had done."""
    waited: list[float] = []

    async def at_once(seconds: float) -> None:
        waited.append(seconds)

    monkeypatch.setattr("meshloop.agent._sleep", at_once)
    gate, journal, paid, cancel = Gate(), Unreadable(reads, landed=landed), [], asyncio.Event()
    agent = acting(gate, journal, paid)
    running = asyncio.create_task(agent.arun("go", run_id="r", cancel=cancel))
    await bounded(gate.reached.wait())
    cancel.set()
    await until(lambda: not journal.left)
    gate.open.set()
    ended = await bounded(running)
    assert ended.stop_reason is StopReason.CANCELLED and paid == ["b1"]
    assert "tool_finished" in journal.types("r") and waited == [0.5, 1, 2, 4][:reads]
    assert journal.types("r").count("cancel_requested") == landed


@pytest.mark.parametrize("raises, waits", [(StorageError, 4), (LogError, 0)])
async def test_a_log_that_nobody_can_read_back_ends_the_arun(raises, waits, monkeypatch):
    """Without an answer the run cannot know where its next record goes. A damaged log stays damaged,
    so it is read once."""
    waited: list[float] = []

    async def at_once(seconds: float) -> None:
        waited.append(seconds)

    monkeypatch.setattr("meshloop.agent._sleep", at_once)
    gate, journal, paid, cancel = Gate(), Unreadable(99, landed=False), [], asyncio.Event()
    journal.raises = raises
    running = asyncio.create_task(acting(gate, journal, paid).arun("go", run_id="r", cancel=cancel))
    await bounded(gate.reached.wait())
    cancel.set()
    await until(lambda: not journal.left)
    gate.open.set()
    with pytest.raises(raises, match="the connection was lost"):
        await bounded(running)
    assert "tool_finished" not in journal.types("r") and paid == ["b1"] and len(waited) == waits


@pytest.mark.proof(RESULT_KEPT)
async def test_the_cancel_does_not_keep_the_log_from_the_step_while_it_cannot_be_read(monkeypatch):
    """It has a next try of its own. The step's record, which has none, waits between two reads."""
    monkeypatch.setattr("meshloop.agent._RETRY_FIRST_S", 0.01)
    waited: list[float] = []

    async def at_once(seconds: float) -> None:
        waited.append(seconds)

    monkeypatch.setattr("meshloop.agent._sleep", at_once)
    gate, journal, cancel = Gate(), Unreadable(3, landed=False), asyncio.Event()
    running = asyncio.create_task(acting(gate, journal, []).arun("go", run_id="r", cancel=cancel))
    await bounded(gate.reached.wait())
    cancel.set()
    await until(lambda: "cancel_requested" in journal.types("r"))
    assert waited == [] and journal.reads == 0
    gate.open.set()
    assert (await bounded(running)).stop_reason is StopReason.CANCELLED


# ---- the step ends while the cancel is written


class Slow(Books):
    """The write of a cancel, or of another record, takes until it is let go."""

    def __init__(self, what: str = "cancel_requested") -> None:
        super().__init__()
        self.what, self.write = what, Gate()

    async def append(self, run_id: str, record: Record) -> None:
        if record.event.type == self.what:
            await self.write()
        await super().append(run_id, record)


@pytest.mark.proof(OVER_BY_THEN)
@pytest.mark.parametrize("times", [1, 2, 3])
@pytest.mark.parametrize("step", [counting, reading])
async def test_a_task_that_is_cancelled_waits_for_the_write_of_the_cancel(step, times):
    """The step had ended, and ``task.cancel()`` came while the run waited for that write. ``arun``
    gave its lease away, the record landed, and the next ``arun`` met "another writer"."""
    gate, journal, paid, cancel = Gate(), Slow(), [], asyncio.Event()
    running = asyncio.create_task(step(gate, journal, paid).arun("go", run_id="r", cancel=cancel))
    await bounded(gate.reached.wait())
    cancel.set()
    await bounded(journal.write.reached.wait())
    gate.open.set()
    await asyncio.sleep(0.02)
    for _ in range(times):
        running.cancel()
        await asyncio.sleep(0.02)
        assert not running.done()
    journal.write.open.set()
    with pytest.raises(asyncio.CancelledError):
        await bounded(running)
    assert journal.types("r").count("cancel_requested") == 1
    before = journal.types("r")
    ended = await bounded(step(gate, journal, paid).arun(run_id="r"))
    assert ended.stop_reason is StopReason.CANCELLED and paid == []
    assert journal.types("r")[: len(before)] == before


@pytest.mark.proof(STOPS_AT_ONCE)
@pytest.mark.parametrize("step_is", ["at work", "over"])
@pytest.mark.parametrize("cancels", ["once", "until it ends"])
async def test_a_write_that_never_ends_does_not_hold_a_task_that_is_cancelled(
    step_is, cancels, monkeypatch, caplog
):
    """A dead network disk. ``asyncio.run`` cancels each task once as the program ends, and that hung.
    A web framework cancels until the task ends, which must not begin the wait anew each time."""
    monkeypatch.setattr("meshloop.agent._STORE_WAIT_S", 0.3)
    gate, journal, cancel = Gate(), Slow(), asyncio.Event()
    running = asyncio.create_task(acting(gate, journal, []).arun("go", run_id="r", cancel=cancel))
    await bounded(gate.reached.wait())
    cancel.set()
    await bounded(journal.write.reached.wait())
    if step_is == "over":
        gate.open.set()
        await asyncio.sleep(0.02)
    running.cancel()
    try:
        async with asyncio.timeout(10):
            while cancels != "once" and not running.done():
                await asyncio.sleep(0.05)
                running.cancel()
            await asyncio.wait({running})
    finally:
        journal.write.open.set()  # nothing is left behind for the next test
    assert running.cancelled()
    assert "'r' was told to stop and its task was cancelled before its log could say" in caplog.text


@pytest.mark.proof(OVER_BY_THEN)
async def test_the_end_of_a_step_does_not_cut_off_an_observer_that_is_shown_the_cancel():
    """It mirrored the log to another system, and its copy had no ``cancel_requested``."""
    gate, observer, journal, cancel = Gate(), Gate(), Books(), asyncio.Event()
    mirrored: list[str] = []

    async def mirror(_run_id: str, record: Record) -> None:
        if isinstance(record.event, CancelRequested):
            await observer()
        mirrored.append(record.event.type)

    agent = counting(gate, journal, [])
    agent = Agent(
        "m",
        provider=agent.provider,
        tools=list(agent.toolbox.tools()),
        journal=journal,
        system=agent.system,
        max_context_tokens=4_000,
        max_output_tokens=100,
        on_event=mirror,
    )
    running = asyncio.create_task(agent.arun("go", run_id="r", cancel=cancel))
    await bounded(gate.reached.wait())
    cancel.set()
    await bounded(observer.reached.wait())
    gate.open.set()
    await asyncio.sleep(0.05)
    assert not running.done()  # as with any other record
    observer.open.set()
    assert (await bounded(running)).stop_reason is StopReason.CANCELLED
    assert mirrored == journal.types("r")


@pytest.mark.proof(OVER_BY_THEN)
@pytest.mark.parametrize("ends", ["the task is cancelled", "approve() raises"])
async def test_a_cancel_at_the_very_end_of_a_step_is_written_too(ends):
    """The program stops in the usual way: it sets the event, and cancels its tasks. The run had not
    looked at the event since, and a scan went on with it, and paid."""
    gate, journal, paid, cancel = Gate(), Books(), [], asyncio.Event()

    async def approve(_call: ToolCall, _ctx: ToolContext) -> bool:
        await gate()
        cancel.set()
        raise ValueError("the form is gone")

    agent = deciding(gate, journal, paid)
    if ends == "approve() raises":
        object.__setattr__(agent, "approve", approve)
    running = asyncio.create_task(agent.arun("go", run_id="r", cancel=cancel))
    await bounded(gate.reached.wait())
    await asyncio.sleep(0.01)
    if ends == "approve() raises":
        gate.open.set()
    else:
        cancel.set()
        running.cancel()
    with pytest.raises((asyncio.CancelledError, ValueError)):
        await bounded(running)
    assert journal.types("r")[-1] == "cancel_requested"
    (ended,) = await bounded(scan(journal, [deciding(gate, journal, paid)], outage_wait=0))
    assert ended.stop_reason is StopReason.CANCELLED and paid == []


@pytest.mark.proof(STOPS_AT_ONCE)
@pytest.mark.parametrize("writes", ["run_started", "model_requested", "model_responded"])
async def test_a_cancel_that_waits_behind_a_write_is_not_lost_to_the_end_of_the_task(writes):
    """The step wrote a record just then, or the run had only begun. The cancel waited for its turn and
    was gone with the task, without a word: the next scan went on with the run, and paid."""
    gate, journal, paid, cancel = Gate(), Slow(writes), [], asyncio.Event()
    gate.open.set()
    running = asyncio.create_task(asking(gate, journal, paid).arun("go", run_id="r", cancel=cancel))
    await bounded(journal.write.reached.wait())
    cancel.set()
    await asyncio.sleep(0.1)  # by now the run looked at the event
    running.cancel()
    await asyncio.sleep(0.02)
    journal.write.open.set()
    with pytest.raises(asyncio.CancelledError):
        await bounded(running)
    assert journal.types("r")[-2:] == [writes, "cancel_requested"]
    (ended,) = await bounded(scan(journal, [asking(gate, journal, paid)], outage_wait=0))
    assert ended.stop_reason is StopReason.CANCELLED and paid == []


@pytest.mark.proof(STOPS_AT_ONCE)
async def test_a_cancel_whose_write_fails_as_the_task_ends_is_written_again(monkeypatch):
    monkeypatch.setattr("meshloop.agent._RETRY_FIRST_S", 0.01)
    gate, journal, cancel = Gate(), Fails(3, landed=False), asyncio.Event()
    running = asyncio.create_task(reading(gate, journal, []).arun("go", run_id="r", cancel=cancel))
    await bounded(gate.reached.wait())
    cancel.set()
    running.cancel()
    with pytest.raises(asyncio.CancelledError):
        await bounded(running)
    assert journal.types("r")[-1] == "cancel_requested" and not journal.left


@pytest.mark.proof(STOPS_AT_ONCE)
@pytest.mark.parametrize("times", [1, 3])
@pytest.mark.parametrize("behind", ["the write of the cancel", "the reads after it failed"])
async def test_what_a_tool_did_is_not_lost_as_it_waits_for_the_cancel(behind, times, monkeypatch):
    """The payment was made, and its result waited for its turn when the task was cancelled. A person was
    asked what the payment had done."""
    reads = Gate()

    async def wait(_seconds: float) -> None:
        await reads()

    monkeypatch.setattr("meshloop.agent._sleep", wait)
    journal: Any = Slow() if behind == "the write of the cancel" else Unreadable(1, landed=True)
    at = journal.write if isinstance(journal, Slow) else reads
    gate, paid, cancel = Gate(), [], asyncio.Event()
    running = asyncio.create_task(acting(gate, journal, paid).arun("go", run_id="r", cancel=cancel))
    await bounded(gate.reached.wait())
    cancel.set()
    if at is reads:
        await until(lambda: not journal.left)
        gate.open.set()
    await bounded(at.reached.wait())
    gate.open.set()
    await asyncio.sleep(0.02)
    for _ in range(times):
        running.cancel()
        await asyncio.sleep(0.02)
    at.open.set()
    with pytest.raises(asyncio.CancelledError):
        await bounded(running)
    assert sorted(journal.types("r")[-2:]) == ["cancel_requested", "tool_finished"]
    ended = await bounded(acting(gate, journal, paid).arun(run_id="r"))
    assert ended.stop_reason is StopReason.CANCELLED and paid == ["b1"]


@pytest.mark.proof(OVER_BY_THEN)
@pytest.mark.parametrize("shown", ["before the task is cancelled", "after it"])
async def test_the_end_of_the_task_cuts_off_an_observer_that_is_shown_the_cancel(
    shown, monkeypatch
):
    """The record is stored, so nothing is lost: the program does not wait for a mirror that hangs."""
    monkeypatch.setattr("meshloop.agent._STORE_WAIT_S", 60.0)
    gate, observer, journal, cancel = Gate(), Gate(), Slow(), asyncio.Event()

    async def mirror(_run_id: str, record: Record) -> None:
        if isinstance(record.event, CancelRequested):
            await observer()

    agent = reading(gate, journal, [])
    object.__setattr__(agent, "on_event", mirror)
    running = asyncio.create_task(agent.arun("go", run_id="r", cancel=cancel))
    await bounded(gate.reached.wait())
    cancel.set()
    await bounded(journal.write.reached.wait())
    if shown == "after it":
        running.cancel()
        await asyncio.sleep(0.02)
    journal.write.open.set()
    await bounded(observer.reached.wait())
    running.cancel()
    try:
        await bounded(asyncio.wait({running}), 10)
    finally:
        observer.open.set()
    assert running.cancelled() and journal.types("r")[-1] == "cancel_requested"


# ---- a replay

Recorded = Callable[[], Awaitable[tuple[Agent, list[Record]]]]


async def in_a_step(step: Any) -> tuple[Agent, list[Record]]:
    gate, journal, cancel = Gate(), Books(), asyncio.Event()
    agent = step(gate, journal, [])
    running = asyncio.create_task(agent.arun("go", run_id="r", cancel=cancel))
    await bounded(gate.reached.wait())
    cancel.set()
    await until(lambda: "cancel_requested" in journal.types("r"))
    gate.open.set()
    await bounded(running)
    return agent, journal._runs["r"]


async def nobody_answers() -> tuple[Agent, list[Record]]:
    """The person never answers, and the run is cancelled meanwhile."""
    gate, cancel = Gate(), asyncio.Event()
    waits = deciding(gate, Books(), [])
    agent = Agent(
        "m",
        provider=waits.provider,
        tools=list(waits.toolbox.tools()),
        approve=waits.approve,
        journal=waits.journal,
        hook_timeout_s=0.2,
    )
    running = asyncio.create_task(agent.arun("go", run_id="r", cancel=cancel))
    await bounded(gate.reached.wait())
    cancel.set()
    await bounded(running)
    return agent, await agent.journal.load("r")


async def after_a_crash(*, told: bool) -> tuple[Agent, list[Record]]:
    """The process died in a payment. The run was cancelled in that one (``told``), or in the next. A
    person says what the payment did, and nobody has the event then."""
    gate, journal, cancel, after = Gate(), Books(), asyncio.Event(), asyncio.Event()
    running = asyncio.create_task(sending(gate, journal).arun("go", run_id="r", cancel=cancel))
    await bounded(gate.reached.wait())
    if told:
        cancel.set()
        await until(lambda: "cancel_requested" in journal.types("r"))
    else:
        after.set()
    await dies(running, journal)
    agent = sending(gate, found := journal.after_a_restart())
    assert (await bounded(agent.arun(run_id="r", cancel=after))).unknown_outcomes
    await bounded(agent.arun(run_id="r", outcomes={"s1": "it was sent"}))
    return agent, found._runs["r"]


def sending(gate: Gate, journal: Books) -> Agent:
    """A letter is at work, and may not simply be sent again."""

    @tool(side_effect=True)
    async def send() -> str:
        """Send a letter."""
        await gate()
        return "sent"

    llm = FakeLLM(calls(call("send", id="s1")), NEXT, reply("done"))
    return Agent("m", provider=llm, tools=[send, paying([])], journal=journal)


def two_agents(journal: Books, cancel: asyncio.Event, times: int, *, act: bool) -> Agent:
    """Two agents that run one after the other both wait: the shares they get are too small. One of them
    gets more once it is alone, and then it waits for a person. The cancel comes when the log says for
    the ``times``-th time that they wait: one record tells of both of them."""
    waits = list[str]()

    async def on_event(_run_id: str, record: Record) -> None:
        if record.event.type == "children_waiting":
            waits.append(record.event.type)
            if len(waits) == times:
                cancel.set()

    asks = calls(call("pay", {"bill": "b1"}, id="p1"))
    below = Agent(
        "low",
        provider=FakeLLM(asks, asks),
        tools=[paying([], asks=True)] if act else [],
        journal=journal,
        prices={"low": Price(input=1, output=1)},
        max_output_tokens=10_000,
    )
    both = calls(call("low", {"input": "a"}, id="a1"), call("low", {"input": "b"}, id="a2"))
    return Agent(
        "m",
        provider=FakeLLM(both, reply("done")),
        tools=[below.as_tool("low", "Pays.")],
        journal=journal,
        prices={"m": Price(input=1, output=1)},
        max_output_tokens=100,
        budget_usd=0.015,
        sequential_side_effects=False,
        max_parallel_tools=1,
        on_event=on_event,
    )


async def as_agents_wait(times: int) -> tuple[Agent, list[Record]]:
    journal, cancel = Books(), asyncio.Event()
    agent = two_agents(journal, cancel, times, act=True)
    await bounded(agent.arun("go", run_id="r", cancel=cancel))
    log = journal._runs["r"]
    waiting = [r.event.children for r in log if isinstance(r.event, ChildrenWaiting)]
    assert [len(children) for children in waiting] == [2] * times
    assert journal.types("r").count("cancel_requested") == 1
    return agent, log


async def as_reading_agents_wait() -> tuple[Agent, list[Record]]:
    """They only read, so the log does not say that they started. The process dies as the cancel is
    written."""
    journal, cancel = Books(lambda _, event: event.type == "cancel_requested"), asyncio.Event()
    agent = two_agents(journal, cancel, 1, act=False)
    running = asyncio.create_task(agent.arun("go", run_id="r", cancel=cancel))
    await bounded(journal.dead.wait())
    await dies(running, journal)
    agent = two_agents(found := journal.after_a_restart(), asyncio.Event(), 0, act=False)
    await bounded(agent.arun(run_id="r"))
    ends = ["tool_finished", "tool_finished", "run_finished"]
    came = ["children_waiting", "cancel_requested", "run_resumed"]
    assert found.types("r")[-6:] == [*came, *ends]
    return agent, found._runs["r"]


async def in_the_second_try() -> tuple[Agent, list[Record]]:
    """A payment took too long and runs again under its key. The cancel comes then."""
    journal, cancel, tries = Books(), asyncio.Event(), list[str]()

    @tool(idempotent=True, timeout_s=0.2)
    async def pay(bill: str) -> str:
        """Pay a bill."""
        tries.append(bill)
        if len(tries) == 1:
            await asyncio.sleep(20)
        cancel.set()
        await until(lambda: "cancel_requested" in journal.types("r"))
        return "paid"

    llm = FakeLLM(calls(call("pay", {"bill": "b1"}, id="c1")), NEXT, reply("done"))
    agent = Agent("m", provider=llm, tools=[pay], journal=journal)
    await bounded(agent.arun("go", run_id="r", cancel=cancel))
    assert journal.types("r").count("tool_started") == 2
    return agent, journal._runs["r"]


async def as_the_second_agent_goes_on() -> tuple[Agent, list[Record]]:
    """Two agents wait for their provider. Then the first one still does, and the second one waits for a
    person. The cancel comes as the log says so."""
    journal, cancel, waits = Books(), asyncio.Event(), list[str]()

    async def on_event(_run_id: str, record: Record) -> None:
        if record.event.type == "children_waiting":
            waits.append(record.event.type)
            if len(waits) == 2:
                cancel.set()

    asks = calls(call("pay", {"bill": "b1"}, id="p1"))
    pays: dict[str, Any] = {"tools": [paying([], asks=True)], "journal": journal}
    near = Agent("near", provider=FakeLLM(out, out), **pays)
    far = Agent("far", provider=FakeLLM(out, asks), **pays)
    both = calls(call("near", {"input": "a"}, id="a1"), call("far", {"input": "b"}, id="a2"))
    agent = Agent(
        "m",
        provider=FakeLLM(both, reply("done")),
        tools=[near.as_tool("near", "Works."), far.as_tool("far", "Pays.")],
        journal=journal,
        sequential_side_effects=False,
        max_parallel_tools=1,
        on_event=on_event,
    )
    assert not (await bounded(agent.arun("go", run_id="r", cancel=cancel))).finished
    await bounded(agent.arun(run_id="r", cancel=cancel))
    assert len(waits) == 2 and journal.types("r").count("cancel_requested") == 1
    return agent, journal._runs["r"]


async def in_a_try_before_a_read(*, checked: bool) -> tuple[Agent, list[Record]]:
    """A payment is at work when the cancel comes, and then takes too long. The read that comes after it
    in the reply does not start."""
    journal, cancel = Books(), asyncio.Event()

    async def check(_args: Any, _ctx: ToolContext) -> Verdict:
        return happened("paid")

    @tool(
        idempotent=not checked, side_effect=True, timeout_s=0.2, verify=check if checked else None
    )
    async def pay(bill: str) -> str:
        """Pay a bill."""
        cancel.set()
        await asyncio.sleep(20)
        return "paid"

    @tool
    async def look(bill: str) -> str:
        """Look at a bill."""
        return "it is due"

    both = calls(call("pay", {"bill": "b1"}, id="c1"), call("look", {"bill": "b1"}, id="c2"))
    llm = FakeLLM(both, NEXT, reply("done"))
    agent = Agent("m", provider=llm, tools=[pay, look], journal=journal)
    await bounded(agent.arun("go", run_id="r", cancel=cancel))
    return agent, journal._runs["r"]


async def after_two_calls_died() -> tuple[Agent, list[Record]]:
    """The process died in a payment that could run again and in a letter whose tool has a check. The
    next one is told to stop from the start, so it asks about both, in the order of the reply."""
    gate, cancel, begun = Gate(), asyncio.Event(), list[str]()

    async def check(_args: Any, _ctx: ToolContext) -> Verdict:
        return happened("it is in the outbox")

    @tool(idempotent=True)
    async def pay() -> str:
        """Pay a bill."""
        begun.append("pay")
        await gate()
        return "paid"

    @tool(side_effect=True, verify=check)
    async def send() -> str:
        """Send a letter."""
        begun.append("send")
        await gate()
        return "sent"

    def agent(journal: Books) -> Agent:
        llm = FakeLLM(calls(call("pay", id="c1"), call("send", id="c2")), NEXT, reply("done"))
        tools = [pay, send]
        return Agent("m", provider=llm, tools=tools, journal=journal, sequential_side_effects=False)

    running = asyncio.create_task(agent(journal := Books()).arun("go", run_id="r"))
    await until(lambda: len(begun) == 2)
    await dies(running, journal)
    again = agent(found := journal.after_a_restart())
    cancel.set()
    assert (await bounded(again.arun(run_id="r", cancel=cancel))).unknown_outcomes
    assert found.types("r")[-3:] == ["outcome_requested", "tool_finished", "run_paused"]
    return again, found._runs["r"]


async def before_the_check_of_the_next_process() -> tuple[Agent, list[Record]]:
    """The process is told to stop while a letter and a payment are at work, and dies. The next one,
    which knows of the cancel from the log, asks the letter's check, and a person about the payment."""
    gate, cancel = Gate(), asyncio.Event()

    async def check(_args: Any, _ctx: ToolContext) -> Verdict:
        return happened("it is in the outbox")

    @tool(side_effect=True, verify=check)
    async def send() -> str:
        """Send a letter."""
        await gate()
        return "sent"

    @tool(side_effect=True)
    async def pay(bill: str) -> str:
        """Pay a bill."""
        if bill == "b1":
            await gate()
        return "paid"

    def agent(journal: Books) -> Agent:
        first, second = call("pay", {"bill": "b2"}, id="c2"), call("pay", {"bill": "b1"}, id="c3")
        llm = FakeLLM(calls(call("send", id="c1"), first, second), NEXT, reply("done"))
        tools = [send, pay]
        return Agent("m", provider=llm, tools=tools, journal=journal, sequential_side_effects=False)

    running = asyncio.create_task(agent(journal := Books()).arun("go", run_id="r", cancel=cancel))
    await until(lambda: "tool_finished" in journal.types("r"))
    cancel.set()
    await until(lambda: "cancel_requested" in journal.types("r"))
    await dies(running, journal)
    again = agent(found := journal.after_a_restart())
    assert [c.id for c in (await bounded(again.arun(run_id="r"))).unknown_outcomes] == ["c3"]
    assert found.types("r")[-5:] == [
        "cancel_requested",
        "run_resumed",
        "tool_finished",
        "outcome_requested",
        "run_paused",
    ]
    return again, found._runs["r"]


async def in_a_paid_read_that_dies() -> tuple[Agent, list[Record]]:
    """Of two reads that cost money, one after the other, the second is at work when the cancel comes and
    the process dies. The log only says that it set its most aside."""
    gate, journal, cancel = Gate(), Books(), asyncio.Event()

    @tool(max_cost_usd=0.01)
    async def look(bill: str) -> str:
        """Look at a bill."""
        if bill == "b2":
            await gate()
        return "it is due"

    both = calls(call("look", {"bill": "b1"}, id="c1"), call("look", {"bill": "b2"}, id="c2"))

    def agent(journal: Books) -> Agent:
        llm = FakeLLM(both, NEXT, reply("done"))
        tools = [look, paying([])]
        return Agent(
            "m",
            provider=llm,
            tools=tools,
            journal=journal,
            prices={"m": Price(input=1, output=1)},
            max_output_tokens=100,
            budget_usd=1.0,
            max_parallel_tools=1,
        )

    running = asyncio.create_task(agent(journal).arun("go", run_id="r", cancel=cancel))
    await bounded(gate.reached.wait())
    cancel.set()
    await until(lambda: "cancel_requested" in journal.types("r"))
    await dies(running, journal)
    again = agent(found := journal.after_a_restart())
    await bounded(again.arun(run_id="r"))
    return again, found._runs["r"]


def paying_first(gate: Gate, journal: Books, paid: list[str]) -> Agent:
    """A payment is at work, and a tool that only reads comes after it: no log says that one started."""
    agent = reading(gate, journal, paid)
    look = agent.toolbox.get("look")
    assert look is not None
    both = calls(call("pay", {"bill": "b1"}, id="c1"), call("look", {"bill": "b1"}, id="next"))
    tools = [paying(paid, gate), look]
    return Agent("m", provider=FakeLLM(both, reply("done")), tools=tools, journal=journal)


def failing(gate: Gate, journal: Books, paid: list[str]) -> Agent:
    """The model is at work, and then its provider is out."""

    async def slow(request: ModelRequest) -> ModelResponse:
        await gate()
        return out(request)

    llm = FakeLLM(slow, NEXT, reply("done"))
    return Agent("m", provider=llm, tools=[paying(paid)], journal=journal)


async def before_the_second_try() -> tuple[Agent, list[Record]]:
    """A payment took too long, and waits a moment before it runs again. The cancel comes then."""
    journal, cancel = Books(), asyncio.Event()

    @tool(idempotent=True, timeout_s=0.05)
    async def pay(bill: str) -> str:
        """Pay a bill."""
        asyncio.get_running_loop().call_later(0.1, cancel.set)  # the wait is 0.25 s at least
        await asyncio.sleep(20)
        return "paid"

    llm = FakeLLM(calls(call("pay", {"bill": "b1"}, id="c1")), NEXT, reply("done"))
    agent = Agent("m", provider=llm, tools=[pay], journal=journal)
    assert (await bounded(agent.arun("go", run_id="r", cancel=cancel))).unknown_outcomes
    assert journal.types("r").count("tool_started") == 1
    return agent, journal._runs["r"]


async def during_the_check() -> tuple[Agent, list[Record]]:
    """The process died as a letter was sent. The next one asks the tool's check, and the cancel comes
    while that looks."""
    gate, looks, cancel = Gate(), Gate(), asyncio.Event()

    async def check(_args: Any, _ctx: ToolContext) -> Verdict:
        await looks()
        return happened("it is in the outbox")

    @tool(side_effect=True, verify=check)
    async def send() -> str:
        """Send a letter."""
        await gate()
        return "sent"

    def agent(journal: Books) -> Agent:
        llm = FakeLLM(calls(call("send", id="s1")), NEXT, reply("done"))
        return Agent("m", provider=llm, tools=[send, paying([])], journal=journal)

    running = asyncio.create_task(agent(journal := Books()).arun("go", run_id="r"))
    await bounded(gate.reached.wait())
    await dies(running, journal)
    again = agent(found := journal.after_a_restart())
    running = asyncio.create_task(again.arun(run_id="r", cancel=cancel))
    await bounded(looks.reached.wait())
    cancel.set()
    await until(lambda: "cancel_requested" in found.types("r"))
    looks.open.set()
    assert (await bounded(running)).stop_reason is StopReason.CANCELLED
    return again, found._runs["r"]


def with_a_bug(monkeypatch: Any, owner: Any, name: str, line: str, instead: str) -> None:
    """Another version of meshloop: one line of a method is not as today."""
    source = textwrap.dedent(inspect.getsource(getattr(owner, name)))
    assert source.count(line) == 1
    made: dict[str, Any] = {}
    exec(source.replace(line, instead), vars(meshloop.agent), made)
    monkeypatch.setattr(owner, name, made[name])


NOT_WRITTEN = "does not write down that it was told to stop"
BUGS = [
    *(
        pytest.param(
            lambda step=step: in_a_step(step),
            meshloop.agent._Run,
            "noting_cancel",
            "if self.cancel is None or self.state.cancel_requested:",
            "if True:",
            NOT_WRITTEN,
            id=f"no step writes it, {step.__name__}",
        )
        for step in STEPS
    ),
    *(
        pytest.param(
            record,
            meshloop.agent._Run,
            "noting_cancel",
            "if self.cancel is None or self.state.cancel_requested:",
            "if True:",
            NOT_WRITTEN,
            id=f"no step writes it, {what}",
        )
        for what, record in {
            "two agents wait": lambda: as_agents_wait(1),
            "two agents wait again": lambda: as_agents_wait(2),
            "a call runs again": in_the_second_try,
            "a paid read dies": in_a_paid_read_that_dies,
            "a letter dies": lambda: after_a_crash(told=True),
        }.items()
    ),
    pytest.param(
        lambda: after_a_crash(told=False),
        Agent,
        "_await_outcome",
        "if action.cancel and not run.state.cancel_requested:",
        "if False:",
        NOT_WRITTEN,
        id="a person is asked first",
    ),
    pytest.param(
        lambda: after_a_crash(told=True),
        Agent,
        "_decide_step",
        "stop = self._stop(state, limits, cancelled=cancelled or state.cancel_requested)",
        "stop = self._stop(state, limits, cancelled=cancelled)",
        "calls the model",
        id="a restart forgets it",
    ),
    pytest.param(
        nobody_answers,
        Agent,
        "_drive",
        "if not decided and not _is_set(cancel):",
        "if not decided:",
        "pauses, though it was told to stop",
        id="it pauses",
    ),
    pytest.param(
        lambda: in_a_step(acting),
        Agent,
        "_run_tools",
        "if _is_set(cancel) or run.result_hook_failed:",
        "if run.result_hook_failed:",
        "starts pay (next)",
        id="the next call starts",
    ),
]


@pytest.mark.proof(REPLAY_NOTICES)
@pytest.mark.parametrize("record, owner, name, line, instead, says", BUGS)
async def test_a_replay_says_that_a_loop_forgets_a_cancel(
    record: Recorded, owner, name, line, instead, says, monkeypatch
):
    """``cancel_requested`` comes at any time, so a replay skipped it. A loop that never wrote it
    passed, and after a crash it paid. The same for one that went on with the reply."""
    agent, log = await record()
    good = await areplay(agent, log)
    assert good.ok, good.text()
    with_a_bug(monkeypatch, owner, name, line, instead)
    found = await areplay(agent, log)
    assert not found.ok and says in found.text(), found.text()


@pytest.mark.proof(REPLAY_WAITS)
@pytest.mark.parametrize(
    "record, name, line, instead, says",
    [
        pytest.param(
            lambda: in_a_step(paying_first),
            "_run_tools",
            "break  # these calls stay unstarted",
            "pass  # these calls stay unstarted",
            "starts look (next), though it was told to stop",
            id="a read starts",
        ),
        pytest.param(
            before_the_second_try,
            "_run_tools",
            "if halted():  # it came while this call waited to start (a back-off)",
            "if False:",
            "starts pay (c1)",
            id="a call runs again",
        ),
        pytest.param(
            lambda: in_a_step(failing),
            "_drive",
            "if _outage(run.state) and not _is_set(cancel):\n"
            "                        return run.result()  # stays open",
            "if _outage(run.state):\n                        return run.result()  # stays open",
            "leaves the run open, though it was told to stop",
            id="an outage leaves it open",
        ),
        pytest.param(
            during_the_check,
            "_drive",
            "async with run.noting_cancel():\n                        waiting =",
            "if True:\n                        waiting =",
            NOT_WRITTEN,
            id="no check writes it",
        ),
    ],
)
async def test_a_replay_tells_the_run_to_stop_at_the_last_wait_of_its_step(
    record: Recorded, name, line, instead, says, monkeypatch
):
    """The log only says that the cancel came in between, and the replay took the first wait for it: what
    the loop does with one that comes later was never tried."""
    agent, log = await record()
    good = await areplay(agent, log)
    assert good.ok, good.text()
    with_a_bug(monkeypatch, Agent, name, line, instead)
    found = await areplay(agent, log)
    assert not found.ok and says in found.text(), found.text()


@pytest.mark.proof(REPLAY_SAME)
@pytest.mark.parametrize("step", STEPS)
async def test_a_replay_does_not_mind_where_the_log_says_that_the_run_was_told_to_stop(step):
    """The record is written while the step works, before or after what else the step writes."""
    agent, log = await in_a_step(step)
    events = [record.event for record in log]
    first = next(n for n, event in enumerate(events) if isinstance(event, CancelRequested))
    came = events.pop(first)
    assert isinstance(events[-1], RunFinished)
    for place in range(first, len(events)):
        moved = [*events[:place], came, *events[place:]]
        found = await areplay(agent, [Record(seq=n, event=e) for n, e in enumerate(moved)])
        assert found.ok, (place, found.text())


@pytest.mark.proof(REPLAY_SAME)
@pytest.mark.parametrize(
    "record",
    [
        lambda: as_agents_wait(1),
        lambda: as_agents_wait(2),
        as_reading_agents_wait,
        as_the_second_agent_goes_on,
        in_the_second_try,
        lambda: in_a_try_before_a_read(checked=False),
        lambda: in_a_try_before_a_read(checked=True),
        after_two_calls_died,
        before_the_check_of_the_next_process,
        in_a_paid_read_that_dies,
    ],
    ids=[
        "agents wait",
        "agents wait again",
        "reading agents",
        "the second agent goes on",
        "a call runs again",
        "a read comes after it",
        "a read comes after one with a check",
        "two calls died",
        "the next process checks",
        "a paid read",
    ],
)
async def test_a_replay_tells_the_run_to_stop_only_when_all_that_waits_has_run(record: Recorded):
    """The record of the agents that wait names them all, so the first of them took it for its own: the
    cancel came again there, the second agent never ran, and a healthy run counted as changed. A call
    that ran again took what its second try left in the log for the end of the first."""
    agent, log = await record()
    found = await areplay(agent, log)
    assert found.ok, found.text()


# ---- a real process

WORKER = """
import asyncio, os, signal, sys
from pathlib import Path
from tests.sdk.test_cancel_in_the_log import *

folder, step, dies = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
cancel = asyncio.Event()

def on_event(run_id, record):
    if record.event.type == dies and (run_id == "r") == (dies == "cancel_requested"):
        os.kill(os.getpid(), signal.SIGKILL)

async def main():
    until = cancel if dies == "run_finished" else None
    agent, at_work = in_files(folder, step, on_event, until)
    asyncio.get_running_loop().add_signal_handler(signal.SIGTERM, cancel.set)
    running = asyncio.create_task(agent.arun("go", run_id="r", cancel=cancel))
    await at_work.wait()
    print("at work", flush=True)
    await running

asyncio.run(main())
"""


def in_files(
    folder: Path, step: str, on_event: Any = None, until: asyncio.Event | None = None
) -> tuple[Agent, asyncio.Event]:
    """An agent on SQLite, for one of several processes, and the event that says that its step is at
    work. Its payments are lines in a file. ``step``: what works, a tool or an agent, ``until`` that
    event is set, or for ever."""
    journal, at_work = SqliteJournal(folder / "runs.db", full_fsync=False), asyncio.Event()

    @tool(idempotent=True)
    def pay(bill: str) -> str:
        """Pay a bill."""
        with open(folder / "payments", "a") as book:
            book.write(f"{bill}\n")
        return "paid"

    @tool
    async def look(bill: str) -> str:
        """Look at a bill. It takes long."""
        at_work.set()
        await (until or asyncio.Event()).wait()
        return "it is due"

    class Works:
        """Looks at a bill, and pays it."""

        async def complete(self, request: ModelRequest) -> ModelResponse:
            done = sum(message.role == "tool" for message in request.messages)
            first = call("look", {"bill": "b1"}, id="c1")
            return [calls(first), calls(call("pay", {"bill": "b1"}, id="c2")), reply("done")][done]

    class Insists:
        """Asks its agent until it hears that all is done."""

        async def complete(self, request: ModelRequest) -> ModelResponse:
            said = [str(message.content) for message in request.messages if message.role == "tool"]
            if (said and said[-1] == "done") or len(said) == 3:
                return reply("done")
            return calls(call("works", {"input": f"go {len(said)}"}, id=f"w{len(said)}"))

    works = Agent("works", provider=Works(), tools=[look, pay], journal=journal, on_event=on_event)
    if step == "a tool":
        return works, at_work
    team = [works.as_tool("works", "Pays a bill.")]
    return Agent("top", provider=Insists(), tools=team, journal=journal, on_event=on_event), at_work


def worker_in(folder: Path, step: str, dies_at: str) -> subprocess.Popen[bytes]:
    root = Path(__file__).resolve().parents[2]
    environment = {**os.environ, "PYTHONPATH": os.pathsep.join([str(root / "src"), str(root)])}
    command = [sys.executable, "-c", WORKER, str(folder), step, dies_at]
    return subprocess.Popen(command, cwd=root, env=environment, stdout=subprocess.PIPE)


@pytest.mark.proof(IN_THE_LOG)
@pytest.mark.skipif(sys.platform == "win32", reason="no SIGKILL there")
@pytest.mark.parametrize(
    "step, dies_at",
    [
        ("a tool", "cancel_requested"),
        ("an agent", "cancel_requested"),
        ("an agent", "run_finished"),
    ],
)
async def test_a_killed_worker_leaves_a_cancelled_run_that_a_scan_ends(tmp_path, step, dies_at):
    """Two processes. The first is told to stop (SIGTERM) while a step works, and is killed (SIGKILL)
    right after the log says so, or once the agent has ended for it. A plain scan paid the bill."""
    worker = worker_in(tmp_path, step, dies_at)
    try:
        assert worker.stdout is not None
        line = await bounded(asyncio.to_thread(worker.stdout.readline), 60)
        assert line == b"at work\n"
        worker.send_signal(signal.SIGTERM)
        status = await bounded(asyncio.to_thread(worker.wait), 60)
        assert status == -signal.SIGKILL
    finally:
        worker.kill()
        worker.wait()
        worker.stdout.close()
    agent, _ = in_files(tmp_path, step)
    journal = agent.journal
    for _ in range(3):
        await bounded(scan(journal, [agent], outage_wait=0), 60)
    ended = await agent.aget("r")
    assert ended.stop_reason is StopReason.CANCELLED
    assert not (tmp_path / "payments").exists()
    assert await journal.unfinished() == await journal.unfinished(paused=True) == []
