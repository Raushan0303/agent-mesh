"""An agent as a tool of another agent (``Agent.as_tool``): one run per call, whatever happens to
either of them.

Each section is one promise. Most tests use a payment: the billing agent pays, and then something
goes wrong with it, while the agent that called it has a model that asks again whenever it does not
read that the bill is paid, as real models do. FakeLLM plays the models; nothing here uses a network.
"""

from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import functools
import os
import pickle
import signal
import subprocess
import sys
import time
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any, TypeVar

import httpx
import pytest

from meshloop import (
    Agent,
    ConfigError,
    Hooks,
    JsonlJournal,
    MemoryJournal,
    ModelRequest,
    ModelResponse,
    Price,
    ProviderError,
    ReplayError,
    RunBusyError,
    RunLimits,
    RunResult,
    StopReason,
    StorageError,
    ToolContext,
    ToolFailure,
    ToolFinished,
    ToolStarted,
    Usage,
    _costs,
    tool,
)
from meshloop._subagent import AgentTool
from meshloop.errors import LogError
from meshloop.evals.replay import areplay
from meshloop.events import (
    CancelRequested,
    ChildrenWaiting,
    LimitsRaised,
    OutcomeRequested,
    Record,
    RunPickedUp,
    RunStarted,
    ToolSpent,
)
from meshloop.journal_sqlite import SqliteJournal
from meshloop.recovery import deploy_check, scan, set_aside
from meshloop.testing import FakeLLM, call, calls, refusal, reply
from meshloop.types import StopRun

pytestmark = pytest.mark.asyncio

T = TypeVar("T")

ONE_PAYMENT = (
    "an agent run as a tool does its work once: a pause, an outage, a crash or a failure of its "
    "run never starts a second one"
)
CHILD_SPEND = (
    "what an agent run as a tool spends counts in the budget of the run that called it, however "
    "its run ends"
)

OUTAGE = ProviderError("overloaded", status=503, retryable=True)
FREE = Price(input=0, output=0)  # only what the script says a reply cost
BROKEN = ProviderError("bad request", status=400, retryable=False)


async def bounded(awaitable: Awaitable[T], seconds: float = 10.0) -> T:
    async with asyncio.timeout(seconds):
        return await awaitable


class Insists:
    """A model that wants one bill paid. It asks the billing agent, and asks again, in new words,
    until it reads that the bill is paid or has asked six times."""

    def __init__(self) -> None:
        self.asked = 0
        self.read: list[str] = []

    async def complete(self, request: ModelRequest) -> ModelResponse:
        last = request.messages[-1]
        if last.role == "tool":
            self.read.append(str(last.content))
        if (self.read and "bill is paid" in self.read[-1]) or self.asked == 6:
            return reply("done", cost_usd=0.0)
        self.asked += 1
        task = {"input": f"Pay bill b1, please (request {self.asked})."}
        return calls(call("billing", task, id=f"ask{self.asked}"), cost_usd=0.0)


class Desk:
    """A billing agent that pays, and the agent that calls it. ``after``: what the billing agent's
    model does once it has paid. Each ``billing()`` and ``boss()`` is a new object, as after a
    restart; the script of the billing model and the insisting model go on."""

    def __init__(
        self,
        *after: Any,
        journal: Any = None,
        own_journal: Any = None,  # the billing agent's, when it is not the caller's
        pay: Callable[..., Any] | None = None,
        idempotent: bool = True,
        requires_approval: bool = False,
        **settings: Any,
    ) -> None:
        self.payments: list[str] = []
        self.journal = journal or MemoryJournal()
        self.own_journal = own_journal or self.journal
        self.llm = FakeLLM(calls(call("pay", {"bill": "b1"}, id="p1")), *after)
        self.model = Insists()
        self.settings = settings

        async def paying(bill: str, ctx: ToolContext) -> str:
            self.payments.append(ctx.idempotency_key)
            return "paid"

        self.pay = tool(
            pay or paying,
            name="pay",
            description="Pay a bill.",
            idempotent=idempotent,
            side_effect=True,
            requires_approval=requires_approval,
        )

    def billing(self) -> Agent:
        return Agent(
            "billing",
            provider=self.llm,
            tools=[self.pay],
            journal=self.own_journal,
            **self.settings,
        )

    def boss(self, **settings: Any) -> Agent:
        return Agent(
            "boss",
            provider=self.model,
            tools=[self.billing().as_tool("billing", "Pays bills.")],
            journal=self.journal,
            loop_limit=None,
            **settings,
        )

    async def run(self, **more: Any) -> RunResult:
        given = {} if "again" in more else {"input": "Pay my bill once."}
        more.pop("again", None)
        return await bounded(self.boss().arun(**given, run_id="boss", **more))

    async def again(self, **more: Any) -> RunResult:
        return await self.run(again=True, **more)


class Hangs:
    """A step of a model's script that never answers. ``reached`` is set once it is asked."""

    def __init__(self) -> None:
        self.reached = asyncio.Event()

    async def __call__(self, _request: ModelRequest) -> ModelResponse:
        self.reached.set()
        await asyncio.Event().wait()
        raise AssertionError("it was never to answer")


async def killed(running: Awaitable[RunResult], hangs: Hangs) -> None:
    """Drive a run until ``hangs`` is asked, and stop it there, as when its process dies."""
    task = asyncio.ensure_future(running)
    await bounded(hangs.reached.wait())
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    _costs._runs.clear()  # what the process had in memory only
    _costs._waiting.clear()


def logs_in(folder: Path) -> int:
    return len(list(folder.glob("*.jsonl")))


def child_of(result: RunResult) -> str:
    (child,) = result.waiting_children
    return child.run_id


def events_of(result: RunResult, kind: type[T]) -> list[T]:
    return [event for event in result.events if isinstance(event, kind)]


# ---- 1. One run per call (R-1) ----------------------------------------------------------------


@pytest.mark.proof(ONE_PAYMENT)
async def test_a_slow_agent_is_waited_for():
    """The default 30 s timeout of a hand-written tool cut a slow agent off after it had paid, and the model asked for the payment again. as_tool has no timeout of its own."""
    asked, late = asyncio.Event(), asyncio.Event()

    async def slow(_request: ModelRequest) -> ModelResponse:
        asked.set()
        await late.wait()
        return reply("The bill is paid.")

    desk = Desk(slow)
    assert desk.boss().toolbox.get("billing").timeout_s == float("inf")
    running = asyncio.create_task(desk.run())
    await bounded(asked.wait())
    late.set()
    result = await running
    assert result.ok and len(desk.payments) == 1 and desk.model.asked == 1


@pytest.mark.proof(ONE_PAYMENT)
async def test_an_outage_of_the_agents_model_pauses_the_caller_and_costs_no_second_payment():
    """The billing agent pays, and its provider goes down. By hand, its None answer became 'null', the model asked again, and a new run paid again. Now the caller stops provider_unavailable as well, names the run it waits for, and the next arun goes on with that run."""
    desk = Desk(OUTAGE, OUTAGE, reply("The bill is paid."))
    down = await desk.run()
    assert down.stop_reason is StopReason.PROVIDER_UNAVAILABLE
    assert not down.finished and not down.paused and "overloaded" in down.error

    still = await desk.again()
    assert still.stop_reason is StopReason.PROVIDER_UNAVAILABLE
    assert child_of(still) == child_of(down)

    up = await desk.again()
    assert up.ok and up.waiting_children == ()
    assert len(desk.payments) == 1 and desk.model.read == ["The bill is paid."]
    assert len(events_of(up, ToolStarted)) == 1  # polls are no attempts


@pytest.mark.proof(ONE_PAYMENT)
async def test_an_approval_inside_the_agent_pauses_the_caller():
    """The billing agent's tool needs a person. By hand the parent answered 'I refunded you' over a child that waited forever. Now the caller needs approval too, and once the child was approved and has ended, the caller reads its answer."""
    desk = Desk(reply("The bill is paid."), requires_approval=True)
    paused = await desk.run()
    assert paused.stop_reason is StopReason.NEEDS_APPROVAL and paused.paused
    assert paused.pending_approvals == ()  # nothing of its own to decide
    assert desk.payments == [] and desk.model.read == []

    child = child_of(paused)
    waiting = await desk.billing().aget(child)
    assert [c.id for c in waiting.pending_approvals] == ["p1"]
    assert (await bounded(desk.billing().arun(run_id=child, approvals={"p1": True}))).ok
    done = await desk.again()
    assert done.ok and len(desk.payments) == 1 and desk.model.asked == 1


@pytest.mark.proof(ONE_PAYMENT)
async def test_a_payment_whose_outcome_is_unknown_pauses_the_caller():
    """x4: the payment call timed out, so nobody knows whether it went through. By hand the parent read 'null' and a second child charged again. Now the caller pauses with the child's question, and reads the answer after a person told the child what happened."""
    charged: list[str] = []

    async def pay(bill: str) -> str:
        charged.append(bill)
        raise httpx.ReadTimeout("no answer")

    desk = Desk(reply("The bill is paid."), pay=pay, idempotent=False)
    paused = await desk.run()
    assert paused.stop_reason is StopReason.OUTCOME_UNKNOWN and paused.paused
    assert paused.unknown_outcomes == ()  # the question is the child's
    child = child_of(paused)
    told = await bounded(desk.billing().arun(run_id=child, outcomes={"p1": "Paid: receipt 7."}))
    assert told.ok
    assert (await desk.again()).ok
    assert charged == ["b1"] and desk.model.asked == 1


ENDS = {
    "its budget": ((), {"budget_usd": 0.001, "prices": {"billing": FREE}}, StopReason.BUDGET),
    "its turns": ((), {"max_turns": 1}, StopReason.MAX_TURNS),
    "an error": ((BROKEN,), {}, StopReason.ERROR),
    "a refusal": ((refusal(),), {}, StopReason.REFUSED),
    "a cut-off reply": ((reply(None, finish_reason="length"),), {}, StopReason.MAX_TOKENS),
}


@pytest.mark.parametrize("ending", ENDS)
@pytest.mark.proof(ONE_PAYMENT)
async def test_an_agent_that_fails_after_it_paid_is_an_error_and_a_person_decides_on_another_try(
    ending: str,
):
    """The billing agent pays, and then ends without an answer. The model reads an error that says what was already done, and asks again all the same. That second call waits for a person; denied, nothing more is paid."""
    after, settings, reason = ENDS[ending]
    paid: list[str] = []

    async def pay(bill: str, ctx: ToolContext) -> str:
        paid.append(ctx.idempotency_key)
        ctx.report_cost(0.002)  # the bank's fee, which is more than the budget in the first case
        return "paid"

    desk = Desk(*after, pay=pay, **settings)
    asks = await desk.run()

    assert asks.stop_reason is StopReason.NEEDS_APPROVAL
    assert [c.id for c in asks.pending_approvals] == ["ask2"]
    (read,) = desk.model.read
    assert read.startswith(f"Error (exception): the agent ended with {reason.value} and no answer")
    assert 'already done this: pay({"bill": "b1"}) -> paid' in read
    assert "Do not ask for any of it again" in read
    assert len(paid) == 1

    asks = await desk.again(approvals={"ask2": False})
    assert asks.stop_reason is StopReason.NEEDS_APPROVAL  # it insists: each new call is decided
    assert len(paid) == 1


async def test_a_person_may_let_the_agent_try_again():
    """The decision is a real one: approved, the second call starts a run of its own, under a key of its own."""
    desk = Desk(BROKEN)
    asks = await desk.run()
    desk.llm.extend(calls(call("pay", {"bill": "b1"}, id="p1")), reply("The bill is paid."))
    done = await desk.again(approvals={"ask2": True})
    assert asks.stop_reason is StopReason.NEEDS_APPROVAL and done.ok
    assert len(set(desk.payments)) == 2


async def test_an_agent_that_fails_before_it_acted_may_simply_be_asked_again():
    """Nothing was done, and the error says so, so the model may try again without a person."""
    desk = Desk()
    desk.llm = FakeLLM(
        BROKEN, calls(call("pay", {"bill": "b1"}, id="p1")), reply("The bill is paid.")
    )
    result = await desk.run()
    assert result.ok and len(desk.payments) == 1 and desk.model.asked == 2
    assert "It had changed nothing in the outside world" in desk.model.read[0]
    assert [e.partly_done for e in events_of(result, ToolFinished)] == [False, False]


async def test_an_agent_that_only_reads_is_no_side_effect():
    """An agent without side effects can run beside others, start again after a crash, and be asked again after an error, so its tool is read-only, and no tool_started is written for it."""

    @tool
    def look(at: str) -> str:
        """Look at something."""
        return "seen"

    reader = Agent("r", provider=FakeLLM(BROKEN, reply("found")), tools=[look])
    ask = [calls(call("reader", {"input": "look"}, id=f"c{n}")) for n in (1, 2)]
    boss = Agent(
        "b", provider=FakeLLM(*ask, reply("done")), tools=[reader.as_tool("reader", "Reads.")]
    )
    result = await bounded(boss.arun("go"))
    assert result.ok and not events_of(result, ToolStarted)
    ended = [(e.error, e.output) for e in events_of(result, ToolFinished)]
    assert ended[0][0] == "exception" and ended[1] == (None, "found")
    assert not reader.as_tool("reader", "Reads.").side_effect
    # An agent of an agent that acts is one that acts.
    acts = Desk().billing().as_tool("billing", "Pays.")
    middle = Agent("m", provider=FakeLLM(), tools=[acts]).as_tool("middle", "Hands on.")
    assert acts.side_effect and acts.idempotent and middle.side_effect


@pytest.mark.proof(ONE_PAYMENT)
async def test_a_busy_agent_is_no_error_for_the_model():
    """Somebody else drives the child's run (a second worker). Told to the model as an error, it would ask for the payment again. The caller's arun raises RunBusyError instead, both runs stay open, and the next arun reads the child's answer."""
    desk = Desk(OUTAGE, reply("The bill is paid."))
    child = child_of(await desk.run())
    async with desk.journal.lease(child):
        with pytest.raises(RunBusyError):
            await desk.again()
    left = await desk.boss().aget("boss")
    assert left.stop_reason is None and "RunBusyError" in left.error
    assert (await desk.again()).ok
    assert len(desk.payments) == 1 and desk.model.read == ["The bill is paid."]


@pytest.mark.proof(ONE_PAYMENT)
async def test_a_crash_while_the_agent_runs_goes_on_with_its_run(tmp_path: Path):
    """The process dies after the payment, while the billing agent's model writes. A new process, with new agents over the same files, goes on with both runs: one payment, one child run."""

    hangs = Hangs()
    desk = Desk(hangs, reply("The bill is paid."), journal=JsonlJournal(tmp_path))
    await killed(desk.run(), hangs)
    desk.journal = JsonlJournal(tmp_path)
    result = await desk.again()
    assert result.ok and len(desk.payments) == 1 and desk.model.asked == 1
    assert logs_in(tmp_path) == 2


@pytest.mark.proof(ONE_PAYMENT)
async def test_the_log_of_a_child_that_is_gone_is_a_question_for_a_person():
    """The caller's log says that the call's run was there, and the journal no longer has it. Started again, it would pay again, so a person is asked, and their report is the result."""
    desk = Desk(OUTAGE)
    child = child_of(await desk.run())
    del desk.journal._runs[child]
    asks = await desk.again()
    assert asks.stop_reason is StopReason.OUTCOME_UNKNOWN
    assert [c.id for c in asks.unknown_outcomes] == ["ask1"]
    assert f"the log of the run it started, {child}, is gone" in asks.error
    done = await desk.again(outcomes={"ask1": "The bill is paid."})
    assert done.ok and len(desk.payments) == 1


NEVER_BEGAN = (
    "nobody is asked what an agent run as a tool did when the journal it shares with the calling "
    "run says that its run never began and the calling run stops: after a raise of the budget it "
    "starts, and a cancel ends it. With a journal of its own a person is asked"
)
LATE_START = (
    "a cancel, a hook that stops the calling run, or its spent budget keeps an agent run as a tool, "
    "one that acts and shares the journal, from beginning later: a process that was only frozen, "
    "and wakes up to start it, finds a run that is over and does nothing"
)
ONE_RECORD = (
    "when a run stops before an agent it runs has begun, a crash or a refused write at any point of "
    "the stop leaves no agent that may act: neither a scan nor an arun of that agent makes it act, "
    "and nobody is asked"
)
NOT_STOPPED = (
    "a stop counts only once a log says so: when a worker with a spent budget dies while it stops a "
    "run, a worker without a budget goes on with that run and its agent, and once the end is stored "
    "none does"
)
CHANGED = (
    "a run that waits for an agent that a deploy has changed is in the list of `deploy_check`, also "
    "when that agent's run had ended at its budget. Scans go on with the other agents that it waits "
    "for, and when none can go on, they leave it alone after one try, with a WARNING, so its log does "
    "not grow. A cancel ends it once that agent's run is over"
)
CANCEL_HOLDS = (
    "once a cancel is in a run's log, an agent below it that goes on by itself, by a scan or by an "
    "arun of its own, and every agent that this one runs, end before their next step, also when the "
    "cancel died before it reached them"
)
POOR: dict[str, Any] = {"budget_usd": 0.01, "prices": {"boss": FREE}, "max_output_tokens": 9}


def cancelled() -> asyncio.Event:
    cancel = asyncio.Event()
    cancel.set()
    return cancel


async def cut_off_before_the_child_began(starts: int = 1, **settings: Any) -> Desk:
    """A caller whose process died ``starts`` times after it wrote that it starts the billing agent,
    and before that agent's first record. By then a hook had spent 0.02 on the call."""
    asks, says = calls(call("pay", {"bill": "b1"}, id="p1")), reply("The bill is paid.")
    free = [step.model_copy(update={"cost_usd": 0.0}) for step in (asks, says)]
    desk = Desk()
    desk.llm = FakeLLM(*free)
    whole = await bounded(desk.boss(**settings).arun("Pay my bill once.", run_id="boss"))
    (started,) = events_of(whole, ToolStarted)
    kept = [r for r in desk.journal._runs["boss"] if r.seq <= whole.events.index(started)]
    for n in range(1, starts):
        again = started.model_copy(update={"attempt_id": f"try-{n}"})
        kept.append(kept[-1].model_copy(update={"seq": len(kept), "event": again}))
    spent = ToolSpent(turn=1, call_id="ask1", cost_usd=0.02, child_run_id=None)
    kept.append(kept[-1].model_copy(update={"seq": len(kept), "event": spent}))
    desk.journal._runs = {"boss": kept}
    desk.payments.clear()
    desk.model.read.clear()
    desk.llm = FakeLLM(*free)
    return desk


@pytest.mark.proof(NEVER_BEGAN)
async def test_an_agent_that_never_began_waits_for_a_raise_and_nobody_is_asked():
    """The budget was spent when the caller went on. A person was asked what the call did, though
    the agent's journal had answered that there is no such run. They said, rightly, that it never
    ran, and then it never did, also after a raise. Now the raise starts it, and a crash right
    then is no question either."""
    poor = POOR
    desk = await cut_off_before_the_child_began(**poor)
    ended = await bounded(desk.boss(**poor).arun(run_id="boss"))
    assert ended.stop_reason is StopReason.BUDGET and not events_of(ended, OutcomeRequested)
    (wait,) = ended.waiting_children
    assert wait.note == "it has not started yet" and desk.payments == []
    assert (await areplay(desk.boss(**poor), desk.journal._runs["boss"])).ok

    hangs, load = Hangs(), desk.journal.load

    async def slow(run_id: str) -> Any:
        if run_id != "boss":
            await hangs(None)  # type: ignore[arg-type]
        return await load(run_id)

    desk.journal.load = slow
    more = RunLimits(budget_usd=5.0)
    await killed(desk.boss(**poor).arun(run_id="boss", raise_limits=more), hangs)
    desk.journal.load = load
    done = await bounded(desk.boss(**poor).arun(run_id="boss"))
    assert done.ok and len(desk.payments) == 1 and not events_of(done, OutcomeRequested)
    assert (await areplay(desk.boss(**poor), desk.journal._runs["boss"])).ok


@pytest.mark.proof(LATE_START)
@pytest.mark.parametrize("settings", [{}, POOR], ids=["no budget", "a spent budget"])
async def test_a_cancel_ends_a_call_whose_agent_never_began(settings):
    """The agent's run is begun and ended at once, so what the caller's log says of it stays true.
    It costs nothing, and both logs replay."""
    desk = await cut_off_before_the_child_began(**settings)
    boss = desk.boss(**settings)
    ended = await bounded(boss.arun(run_id="boss", cancel=cancelled()))
    assert ended.stop_reason is StopReason.CANCELLED and not events_of(ended, OutcomeRequested)
    (result,) = events_of(ended, ToolFinished)
    assert result.error == "exception" and "It had changed nothing" in result.output
    assert (result.cost_usd, ended.cost_usd) == (0.0, 0.02) and desk.payments == []
    assert [r.event.type for r in desk.journal._runs[result.child_run_id]] == NEVER_RAN
    assert (await areplay(boss, desk.journal._runs["boss"])).ok
    assert (await areplay(desk.billing(), desk.journal._runs[result.child_run_id])).ok


NEVER_RAN = ["run_started", "run_finished"]


class Switched(Hooks):
    """An operator stops all runs."""

    def before_tool(self, call: Any, ctx: ToolContext) -> StopRun:
        return StopRun("the operator stopped all runs")


STOPS: dict[str, dict[str, Any]] = {
    "a cancel": {},
    "a kill switch": {"hooks": [Switched()]},
    "a spent budget": POOR,
}
STOPPED = {"a cancel": "cancel_requested", "a kill switch": "stop_requested"}


@pytest.mark.proof(ONE_RECORD)
@pytest.mark.parametrize("fault", ["death before", "death after", "refusal"])
@pytest.mark.parametrize("why", STOPS)
async def test_a_fault_at_any_write_of_a_stop_leaves_no_agent_that_may_act(why, fault):
    """The process dies at each write of the stop in turn, those of the agent's log too, or one write
    is refused. Between the agent's first record and its last, its run was open like any other: the
    caller asked a person, and the next scan went on with that run, which paid after the stop. Now
    scans come by, and somebody goes on with the agent's run itself. Nothing is paid, and nobody is
    asked."""
    settings, writes, went_wrong, half_open = STOPS[why], 0, True, 0
    while went_wrong:
        writes += 1
        desk = await cut_off_before_the_child_began(**(POOR if settings is POOR else {}))
        child = desk.journal._runs["boss"][-2].event.idempotency_key
        store, left, went_wrong = desk.journal.append, writes, False

        async def fails(run_id: str, record: Any, store: Any = store) -> None:
            nonlocal left, went_wrong
            left -= 1
            if left == 0 and fault == "death after":
                await store(run_id, record)
            went_wrong = went_wrong or left == 0
            if left == 0 or (went_wrong and fault != "refusal"):
                raise StorageError("no space left on device")
            await store(run_id, record)

        desk.journal.append = fails
        stop = {"cancel": cancelled()} if why == "a cancel" else {}
        with contextlib.suppress(StorageError):
            await bounded(desk.boss(**settings).arun(run_id="boss", **stop))
        desk.journal.append = store
        written = [record.event.type for record in desk.journal._runs["boss"]]
        half_open += [r.event.type for r in desk.journal._runs.get(child, [])] == NEVER_RAN[:1]
        if why in STOPPED and STOPPED[why] not in written:
            continue  # it never was stopped
        if child in desk.journal._runs:
            await bounded(desk.billing().arun(run_id=child))
        for _ in range(2):
            boss = desk.boss(**POOR) if why == "a spent budget" else desk.boss()
            await scan(desk.journal, [desk.billing(), boss], outage_wait=0)
        ended = await boss.aget("boss")
        reason = StopReason.BUDGET if why == "a spent budget" else StopReason.CANCELLED
        assert ended.stop_reason is reason and not events_of(ended, OutcomeRequested), writes
        assert desk.payments == [] and ended.cost_usd == 0.02, writes
        log = [r.event.type for r in desk.journal._runs[child]]
        assert log[-1] == "run_finished" and "model_requested" not in log, writes
        assert (await areplay(boss, desk.journal._runs["boss"])).ok
        assert (await areplay(desk.billing(), desk.journal._runs[child])).ok
        if why == "a spent budget":  # it was only put off: a raise starts it
            more = RunLimits(budget_usd=5.0)
            done = await bounded(boss.arun(run_id="boss", raise_limits=more))
            assert done.ok and len(desk.payments) == 1
            assert (await areplay(desk.billing(), desk.journal._runs[child])).ok
    assert writes > 4 and half_open == 1  # the moment between the two records was among them


@pytest.mark.proof(ONE_RECORD)
async def test_a_stop_ends_an_agent_that_had_begun_and_done_nothing_yet():
    """The process died right after the agent's first record, and then an operator stops the caller.
    It asked a person about that agent, and a scan went on with the agent, which paid."""
    desk = Desk()
    hangs = Hangs()
    desk.llm = FakeLLM(hangs)
    await killed(desk.run(), hangs)
    child = events_of(await desk.boss().aget("boss"), ToolStarted)[0].idempotency_key
    desk.llm = FakeLLM(calls(call("pay", {"bill": "b1"}, id="p1")), reply("Paid."))
    ended = await bounded(desk.boss(hooks=[Switched()]).arun(run_id="boss"))
    assert ended.stop_reason is StopReason.CANCELLED and not events_of(ended, OutcomeRequested)
    assert await scan(desk.journal, workers(desk), outage_wait=0) == []
    assert (await desk.billing().aget(child)).stop_reason is StopReason.CANCELLED
    assert desk.payments == []


async def dies_after(desk: Desk, writes: int, work: Callable[[], Awaitable[Any]]) -> bool:
    """Do ``work`` in a process that dies right after its ``writes``-th write. False: it was done
    before that."""
    store, left = desk.journal.append, writes

    async def dying(run_id: str, record: Any) -> None:
        nonlocal left
        if left > 0:
            await store(run_id, record)
        left -= 1
        if left <= 0:
            raise StorageError("this process is dead")

    desk.journal.append = dying
    with contextlib.suppress(StorageError):
        await bounded(work())
    desk.journal.append = store
    _costs._runs.clear()  # what the process had in memory only
    _costs._waiting.clear()
    return left <= 0


@pytest.mark.proof(ONE_RECORD)
@pytest.mark.parametrize("why", STOPS)
async def test_a_raise_of_the_agents_own_limits_does_not_let_it_act(why):
    """The process dies between the two records that keep the agent from acting. The agent has a budget
    of its own, and a person raises it. That took the mark away, and the agent paid after the stop."""
    settings = STOPS[why]
    desk = await cut_off_before_the_child_began(**(POOR if settings is POOR else {}))
    desk.settings.update(budget_usd=1.0, prices={"billing": FREE}, max_output_tokens=9)
    child = desk.journal._runs["boss"][-2].event.idempotency_key
    stop = {"cancel": cancelled()} if why == "a cancel" else {}
    writes = 0
    while [r.event.type for r in desk.journal._runs.get(child, [])] != NEVER_RAN[:1]:
        writes += 1
        desk.journal._runs = {"boss": desk.journal._runs["boss"][:5]}
        await dies_after(desk, writes, lambda: desk.boss(**settings).arun(run_id="boss", **stop))
    more = RunLimits(budget_usd=2.0)
    ended = await bounded(desk.billing().arun(run_id=child, raise_limits=more))
    reason = StopReason.CANCELLED if why == "a cancel" else StopReason.BUDGET
    assert ended.stop_reason is reason and desk.payments == []
    assert [r.event.type for r in desk.journal._runs[child]] == NEVER_RAN
    assert (await areplay(desk.billing(), desk.journal._runs[child])).ok


@pytest.mark.proof(NOT_STOPPED)
@pytest.mark.parametrize("own_budget", [None, 1.0])
async def test_a_stop_that_no_log_holds_does_not_keep_the_agent_from_paying(own_budget):
    """The run has no budget. A worker that has one finds it spent, and dies at each write of the
    stop in turn. The next worker has none, so it goes on. Its model read that the agent had "ended
    with budget", and the bill was never paid, though the run's log knows of no stop. Only when its
    end is in the log is it over."""
    writes, died, reasons = 0, True, []
    while died:
        writes += 1
        desk = await cut_off_before_the_child_began()
        if own_budget is not None:
            desk.settings.update(budget_usd=own_budget, prices={"billing": FREE})
            desk.settings.update(max_output_tokens=9)
        child = desk.journal._runs["boss"][-2].event.idempotency_key
        poor = desk.boss(**POOR)
        died = await dies_after(desk, writes, functools.partial(poor.arun, run_id="boss"))
        written = [record.event.type for record in desk.journal._runs["boss"]]
        over = written[-1] == "run_finished"
        done = await bounded(desk.boss().arun(run_id="boss"))
        reasons.append(done.stop_reason)
        assert done.stop_reason is (StopReason.BUDGET if over else StopReason.ANSWER), writes
        assert len(desk.payments) == (0 if over else 1), writes
        assert not any("budget" in text for text in desk.model.read), writes
        assert not events_of(done, OutcomeRequested)
        if "children_waiting" not in written:  # what only a worker with a budget writes there
            assert (await areplay(desk.boss(), desk.journal._runs["boss"])).ok
        assert (await areplay(desk.billing(), desk.journal._runs[child])).ok
    assert reasons.count(StopReason.ANSWER) >= 4 and reasons[-1] is StopReason.BUDGET


@pytest.mark.proof(NOT_STOPPED)
@pytest.mark.parametrize("money", [{}, {**POOR, "budget_usd": 5.0}], ids=["no budget", "a budget"])
@pytest.mark.parametrize("before", ["it reads the agent's log", "it writes to the agent's log"])
async def test_a_frozen_process_lets_no_agent_go_on_after_the_end_is_stored(money, before):
    """A dead worker had kept the agent from acting. This process has more to give. It has stored that
    the run waits for the agent, and is frozen just before it lets that agent go on. Another worker,
    with a spent budget, ends the run. The first one wakes up, and the agent gets nothing."""
    desk = await cut_off_before_the_child_began()
    child = desk.journal._runs["boss"][-2].event.idempotency_key
    assert await dies_after(desk, 3, lambda: desk.boss(**POOR).arun(run_id="boss"))
    assert [r.event.type for r in desk.journal._runs[child]] == NEVER_RAN
    frozen, wakes = asyncio.Event(), asyncio.Event()
    store = desk.journal.append

    async def freeze() -> None:
        if not frozen.is_set():
            frozen.set()
            await wakes.wait()

    async def slow(run_id: str, record: Any) -> None:
        if isinstance(record.event, LimitsRaised):
            await freeze()
        await store(run_id, record)
        if isinstance(record.event, ChildrenWaiting) and "reads" in before:
            await freeze()

    desk.journal.append = slow
    desk.journal.lease = lambda run_id: contextlib.nullcontext()
    first = asyncio.create_task(desk.boss(**money).arun(run_id="boss"))
    await bounded(frozen.wait())
    ended = await bounded(desk.boss(**POOR).arun(run_id="boss"))
    assert ended.stop_reason is StopReason.BUDGET and not events_of(ended, OutcomeRequested)
    wakes.set()
    with pytest.raises(LogError):  # another caller took the run
        await bounded(first)
    assert desk.payments == []
    assert (await areplay(desk.billing(), desk.journal._runs[child])).ok
    more = RunLimits(budget_usd=5.0)
    done = await bounded(desk.boss(**POOR).arun(run_id="boss", raise_limits=more))
    assert done.ok and len(desk.payments) == 1


async def begun_and_asked_about() -> tuple[Desk, str]:
    """The agent has begun, its process died, and a person was asked at the caller's spent budget:
    the agent's own part of that budget is not spent."""
    desk = await cut_off_before_the_child_began(**POOR)
    child = desk.journal._runs["boss"][-2].event.idempotency_key
    spent = desk.journal._runs["boss"].pop()  # the agent begins before the hook has spent this
    await dies_after(desk, 3, lambda: desk.boss(**POOR).arun(run_id="boss"))
    assert [r.event.type for r in desk.journal._runs[child]] == NEVER_RAN[:1]
    await one_more(desk, spent.event)
    asks = await bounded(desk.boss(**POOR).arun(run_id="boss"))
    assert asks.stop_reason is StopReason.OUTCOME_UNKNOWN and desk.payments == []
    return desk, child


@pytest.mark.proof(CANCEL_HOLDS)
@pytest.mark.parametrize("by", ["a scan", "an arun of the agent"])
async def test_an_agent_does_not_pay_after_a_cancel_that_never_reached_it(by):
    """The cancel dies right after ``cancel_requested``. A person had been asked about the call, so
    the next scan went on with the agent as with a run of its own, and it paid. Its caller then reads
    how it ended, and nobody has to answer."""
    desk, child = await begun_and_asked_about()
    boss = desk.boss(**POOR)
    assert await dies_after(desk, 1, lambda: boss.arun(run_id="boss", cancel=cancelled()))
    assert desk.journal._runs["boss"][-1].event.type == "cancel_requested"
    if by == "a scan":
        await scan(desk.journal, [desk.billing(), boss], outage_wait=0)
    else:
        await bounded(desk.billing().arun(run_id=child, raise_limits=RunLimits(budget_usd=9.0)))
    left = await desk.billing().aget(child)
    assert left.stop_reason is StopReason.CANCELLED and desk.payments == []
    assert (await areplay(desk.billing(), desk.journal._runs[child])).ok
    ended = await bounded(boss.arun(run_id="boss"))
    assert ended.stop_reason is StopReason.CANCELLED and desk.payments == []


@pytest.mark.proof(CANCEL_HOLDS)
@pytest.mark.parametrize("by", ["itself", "the agent that runs it"])
async def test_a_cancel_two_levels_up_reaches_an_agent_that_is_at_work(by):
    """A person goes on with the agent of an agent, or with the one between. While the model of the
    last one answers, the run at the top is cancelled, by a process that finds the agents busy. It is
    read before the next step. Driven by the one between, the last one read nothing, and paid."""
    desk, hangs = Desk(), Hangs()
    pay, desk.llm = desk.llm, FakeLLM(hangs)
    asks = FakeLLM(calls(call("desk", {"input": "Pay my bill once."}, id="d1")))
    middle = desk.boss().as_tool("desk", "Pays.")
    top = Agent("top", provider=asks, tools=[middle], journal=desk.journal)
    await killed(top.arun("go", run_id="top"), hangs)
    ids = {log[0].event.model: run_id for run_id, log in desk.journal._runs.items()}
    child = ids["billing"]

    async def cancelled_meanwhile(request: ModelRequest) -> ModelResponse:
        await one_more(desk, CancelRequested(), "top")
        return await pay.complete(request)

    desk.llm = FakeLLM(cancelled_meanwhile)
    if by == "itself":
        await bounded(desk.billing().arun(run_id=child))
    else:
        between = await bounded(desk.boss().arun(run_id=ids["boss"]))
        assert between.stop_reason is StopReason.CANCELLED
        assert (await areplay(desk.boss(), desk.journal._runs[ids["boss"]])).ok
    ended = await desk.billing().aget(child)
    assert ended.stop_reason is StopReason.CANCELLED and ended.turns == 1
    assert desk.payments == []
    assert (await areplay(desk.billing(), desk.journal._runs[child])).ok


@pytest.mark.proof(CANCEL_HOLDS)
async def test_a_cancel_reaches_an_agent_that_got_a_copy_of_the_context():
    """A tool of one's own starts the agent with a context that was pickled, as in another process.
    The copy is tied to no run, so the agent asks the log of the run that called it itself."""
    journal, paid = MemoryJournal(), []

    @tool(side_effect=True, idempotent=True)
    async def pay(bill: str) -> str:
        """Pay a bill."""
        paid.append(bill)
        return "paid"

    async def cancelled_meanwhile(request: ModelRequest) -> ModelResponse:
        await journal.append("boss", Record(seq=3, at=1.0, event=CancelRequested()))
        return calls(call("pay", {"bill": "b1"}, id="p1"))

    billing = Agent("billing", provider=FakeLLM(cancelled_meanwhile), tools=[pay], journal=journal)

    @tool
    async def ask(ctx: ToolContext) -> str:
        """Ask the billing agent."""
        copied = pickle.loads(pickle.dumps(ctx))
        return str((await billing.arun("Pay b1.", run_id="child", parent=copied)).stop_reason)

    boss = Agent(
        "boss", provider=FakeLLM(calls(call("ask", id="a1"))), tools=[ask], journal=journal
    )
    with pytest.raises(LogError):  # the cancel of another process is in its log
        await bounded(boss.arun("go", run_id="boss"))
    assert (await billing.aget("child")).stop_reason is StopReason.CANCELLED and paid == []


@pytest.mark.proof(CHANGED)
@pytest.mark.parametrize("then", ["the old version", "a cancel", "a cancel that died"])
async def test_a_run_whose_agent_a_deploy_changed_is_named_and_its_log_stops_growing(caplog, then):
    """A worker with a spent budget kept the agent from acting, and died before the caller's end. Then
    a deploy changes the agent. Each scan left two records more in the caller's log, for ever, and
    ``deploy_check`` had said that the deploy strands nothing."""
    desk = await cut_off_before_the_child_began()
    child = desk.journal._runs["boss"][-2].event.idempotency_key
    assert await dies_after(desk, 5, lambda: desk.boss(**POOR).arun(run_id="boss"))
    old = desk.settings

    def agents() -> list[Agent]:
        return [desk.billing(), desk.boss(**POOR)]

    assert await deploy_check(desk.journal, agents()) == []
    desk.settings = {"system": "changed"}
    assert await deploy_check(desk.journal, agents()) == ["boss"]
    sizes = []
    for _ in range(4):
        caplog.clear()
        assert await scan(desk.journal, agents(), outage_wait=0) == []
        sizes.append(len(desk.journal._runs["boss"]))
    assert sizes[0] == sizes[-1] and child in caplog.text and "deploy_check" in caplog.text
    with pytest.raises(ReplayError):  # more money does not help
        more = RunLimits(budget_usd=5.0)
        await bounded(desk.boss(**POOR).arun(run_id="boss", raise_limits=more))
    if then == "the old version":
        desk.settings = old
        done = await bounded(desk.boss(**POOR).arun(run_id="boss"))
        assert done.ok and len(desk.payments) == 1
        return
    if then == "a cancel":
        await bounded(desk.boss(**POOR).arun(run_id="boss", cancel=cancelled()))
    else:
        await one_more(desk, CancelRequested())
        await one_more(desk, RunPickedUp(pickups=1, child_records=0, attempt_id="died"))
        await scan(desk.journal, agents(), outage_wait=0)
    ended = await desk.boss().aget("boss")
    assert ended.stop_reason is StopReason.CANCELLED and desk.payments == []


@pytest.mark.proof(CHANGED)
@pytest.mark.parametrize("other", ["can go on", "waits for a person", "has no budget", "is behind"])
async def test_a_changed_agent_does_not_keep_another_one_from_going_on(caplog, other):
    """A reply asked for two agents, and the old version's scan was stopped in good order. Then a
    deploy changes one of them. That scan's pickup looked like a try of the new version, so the other
    agent was never gone on with. Now it is, once, and when it cannot go on either (it waits for a
    person, or for more budget, or its turn comes after that of the changed one), the log of the
    caller still does not grow."""
    journal, paid, hangs = MemoryJournal(), [], True

    @tool(side_effect=True, idempotent=True, requires_approval=other == "waits for a person")
    async def pay(who: str) -> str:
        """Pay a bill."""
        paid.append(who)
        return "paid"

    class Works:
        async def complete(self, request: ModelRequest) -> ModelResponse:
            who = str(request.messages[-1].content)
            if request.messages[-1].role == "tool":
                return reply("done", cost_usd=0.0)
            if request.model == "boss":
                asks = [call(name, {"input": name}, id=name) for name in ("changed", "same")]
                return calls(*asks, cost_usd=0.0)
            if hangs and (who == "changed" or other in ("can go on", "is behind")):
                await asyncio.Event().wait()
            cost = 0.5 if other == "has no budget" and who == "same" else 0.0
            return calls(call("pay", {"who": who}, id="p1"), cost_usd=cost)

    free = {"prices": {"m": FREE, "boss": FREE}, "max_output_tokens": 9}

    def agents(system: str) -> list[Agent]:
        works: dict[str, Any] = {"provider": Works(), "tools": [pay], "journal": journal, **free}
        changed, same = Agent("m", system=system, **works), Agent("m", **works)
        tools = [changed.as_tool("changed", "Pays."), same.as_tool("same", "Pays.")]
        in_order = other == "is behind"
        works |= {"tools": tools, "sequential_side_effects": in_order, "budget_usd": 1.0}
        return [Agent("boss", **works), changed, same]

    async def stopped(running: Awaitable[object]) -> None:
        with contextlib.suppress(TimeoutError):
            await bounded(running, 0.3)
        _costs._runs.clear()
        _costs._waiting.clear()

    await stopped(agents("one")[0].arun("go", run_id="boss"))
    await stopped(scan(journal, agents("one"), outage_wait=0))
    assert isinstance(journal._runs["boss"][-1].event, RunPickedUp) and paid == []
    hangs, sizes = False, []
    for _ in range(4):
        caplog.clear()
        assert await bounded(scan(journal, agents("two"), outage_wait=0)) == []
        sizes.append(len(journal._runs["boss"]))
    assert paid == (["same"] if other == "can go on" else [])
    assert sizes[1] == sizes[-1] and "run 'boss' was not continued: it waits for" in caplog.text
    if other == "can go on":
        (done,) = await bounded(scan(journal, agents("one"), outage_wait=0))
        assert done.ok and sorted(paid) == ["changed", "same"]


@pytest.mark.proof(NOT_STOPPED)
async def test_a_run_does_not_end_while_its_agent_could_not_be_kept_from_starting():
    """A process that has more to give took the lease of the agent's run, and is frozen before its
    first write there. The one that ends the caller at its budget got no lease, took no notice, and
    ended it. Then the first one woke up, and the agent paid. Now the caller stays open, and is tried
    again. That fills no log."""
    desk = await cut_off_before_the_child_began()
    child = desk.journal._runs["boss"][-2].event.idempotency_key
    assert await dies_after(desk, 5, lambda: desk.boss(**POOR).arun(run_id="boss"))
    held = True

    def lease(run_id: str) -> Any:
        if held and run_id == child:
            raise RunBusyError(f"run {run_id!r} is driven by another process")
        return contextlib.nullcontext()

    desk.journal.lease = lease
    sizes = []
    for _ in range(3):
        with pytest.raises(RunBusyError):
            await bounded(desk.boss(**POOR).arun(run_id="boss"))
        sizes.append({run_id: len(log) for run_id, log in desk.journal._runs.items()})
    assert await scan(desk.journal, workers(desk), outage_wait=0) == []
    assert not (await desk.boss().aget("boss")).finished and sizes[1] == sizes[2]
    held = False
    ended = await bounded(desk.boss(**POOR).arun(run_id="boss"))
    assert ended.stop_reason is StopReason.BUDGET and desk.payments == []
    assert (await desk.billing().aget(child)).stop_reason is StopReason.BUDGET


@pytest.mark.proof(NOT_STOPPED)
async def test_a_spent_budget_ends_a_run_whose_agent_went_on_meanwhile():
    """The agent was kept from acting, and then a worker with more to give let it go on, and died at
    each write in turn. The caller's log may still say that the agent waits. A worker with a spent
    budget must not take the agent for one that somebody else holds, or the caller never ends."""
    writes, died = 0, True
    while died:
        writes += 1
        desk = await cut_off_before_the_child_began()
        poor = desk.boss(**POOR)
        assert await dies_after(desk, 5, functools.partial(poor.arun, run_id="boss"))
        rich = desk.boss(**{**POOR, "budget_usd": 5.0})
        died = await dies_after(desk, writes, functools.partial(rich.arun, run_id="boss"))
        paid = len(desk.payments)
        ended = await bounded(desk.boss(**POOR).arun(run_id="boss"))
        assert ended.finished or ended.stop_reason is StopReason.OUTCOME_UNKNOWN, writes
        assert paid <= len(desk.payments) <= 1, writes


def frozen_before_the_agent(desk: Desk, child: str, reads: int) -> tuple[asyncio.Event, ...]:
    """Whoever reads the log of ``child`` for the ``reads``-th time is frozen there, for longer than
    its leases: the events say that it is, and let it go on."""
    frozen, wakes, load = asyncio.Event(), asyncio.Event(), desk.journal.load

    async def slow(run_id: str) -> Any:
        nonlocal reads
        if run_id == child:
            reads -= 1
            if reads == 0:
                frozen.set()
                await wakes.wait()
        return await load(run_id)

    desk.journal.load = slow
    desk.journal.lease = lambda run_id: contextlib.nullcontext()
    return frozen, wakes


@pytest.mark.proof(LATE_START)
async def test_a_frozen_process_that_still_sees_money_starts_no_agent():
    """It was about to begin the agent with $5 to spend. Another process, with a stricter budget, ends
    the caller there, and what the first one has to give is an old number. Taken for more money, it
    opened the agent's run again, which paid. A raise is what gives it more."""
    desk = await cut_off_before_the_child_began()
    child = desk.journal._runs["boss"][-2].event.idempotency_key
    frozen, wakes = frozen_before_the_agent(desk, child, 1)
    first = asyncio.create_task(desk.boss(**{**POOR, "budget_usd": 5.0}).arun(run_id="boss"))
    await bounded(frozen.wait())
    ended = await bounded(desk.boss(**POOR).arun(run_id="boss"))
    assert ended.stop_reason is StopReason.BUDGET and not events_of(ended, OutcomeRequested)
    wakes.set()
    with pytest.raises(LogError):  # another caller took the run
        await bounded(first)
    assert desk.payments == []
    more = RunLimits(budget_usd=5.0)
    done = await bounded(desk.boss(**POOR).arun(run_id="boss", raise_limits=more))
    assert done.ok and len(desk.payments) == 1


@pytest.mark.proof(LATE_START)
async def test_a_frozen_process_starts_no_agent_while_another_is_about_to_store_the_end():
    """It wakes up just before the other process writes that the caller has ended, so no log says so
    yet. Its own log does not say that the caller waits for the agent, and it has to store that
    before it gives the agent anything. The journal refuses it."""
    desk = await cut_off_before_the_child_began()
    child = desk.journal._runs["boss"][-2].event.idempotency_key
    frozen, wakes = frozen_before_the_agent(desk, child, 1)
    first = asyncio.create_task(desk.boss(**{**POOR, "budget_usd": 5.0}).arun(run_id="boss"))
    await bounded(frozen.wait())
    store, ending, ends = desk.journal.append, asyncio.Event(), asyncio.Event()

    async def slow(run_id: str, record: Any) -> None:
        if run_id == "boss" and record.event.type == "run_finished" and not ending.is_set():
            ending.set()
            await ends.wait()
        await store(run_id, record)

    desk.journal.append = slow
    second = asyncio.create_task(desk.boss(**POOR).arun(run_id="boss"))
    await bounded(ending.wait())
    wakes.set()
    with pytest.raises(LogError):  # another caller took the run
        await bounded(first)
    ends.set()
    assert (await bounded(second)).stop_reason is StopReason.BUDGET and desk.payments == []


@pytest.mark.proof(LATE_START)
@pytest.mark.parametrize("had", ["not begun", "used up its part"])
@pytest.mark.parametrize("why", ["a cancel", "a kill switch"])
@pytest.mark.parametrize("reads", [1, 2])
async def test_a_process_that_had_raised_the_budget_starts_no_agent_after_a_stop(why, reads, had):
    """The caller had ended at its budget. A process raises it, and is frozen just before it goes on
    with the agent. Another one stops the caller. The first wakes up with money for the agent, whose
    run had ended only at its budget: it opened that run again, and paid."""
    if had == "not begun":
        desk = await cut_off_before_the_child_began(**POOR)
        await bounded(desk.boss(**POOR).arun(run_id="boss"))
    else:
        desk = Desk()
        asks = calls(call("pay", {"bill": "b1"}, id="p1"), cost_usd=0.02)
        desk.llm = FakeLLM(asks, reply("The bill is paid.", cost_usd=0.0))
        await bounded(desk.boss(**POOR).arun("Pay my bill once.", run_id="boss"))
    (child,) = (run_id for run_id in desk.journal._runs if run_id != "boss")
    frozen, wakes = frozen_before_the_agent(desk, child, reads)
    raising = desk.boss(**POOR).arun(run_id="boss", raise_limits=RunLimits(budget_usd=5.0))
    first = asyncio.create_task(raising)
    await bounded(frozen.wait())
    stop = {"cancel": cancelled()} if why == "a cancel" else {}
    ended = await bounded(desk.boss(**{**POOR, **STOPS[why]}).arun(run_id="boss", **stop))
    assert ended.stop_reason is StopReason.CANCELLED and not events_of(ended, OutcomeRequested)
    wakes.set()
    with pytest.raises(LogError):  # another caller took the run
        await bounded(first)
    assert desk.payments == []
    assert (await areplay(desk.billing(), desk.journal._runs[child])).ok


@pytest.mark.proof(LATE_START)
async def test_an_agent_that_somebody_begins_just_now_is_a_question_until_that_is_over():
    """Another process holds the lease of the agent's run, and has written nothing: nobody can say
    what it will do. Once it is gone, the run ends without an answer from a person."""
    desk = await cut_off_before_the_child_began()
    child = desk.journal._runs["boss"][-2].event.idempotency_key
    async with desk.journal.lease(child):
        asks = await desk.again(cancel=cancelled())
    assert asks.stop_reason is StopReason.OUTCOME_UNKNOWN
    assert "had not begun and may do so now" in str(asks.error)
    assert "never began" not in str(asks.error) and child not in desk.journal._runs
    ended = await desk.again()
    assert ended.stop_reason is StopReason.CANCELLED and desk.payments == []


@pytest.mark.proof(ONE_PAYMENT)
async def test_an_agent_that_a_frozen_process_starts_after_the_budget_was_spent_pays_once():
    """The caller ended at its budget, with a call whose agent had not started. The process that
    was about to start it wakes up and does. A raise then reads what that run did."""
    desk = await cut_off_before_the_child_began(**POOR)
    child = desk.journal._runs["boss"][-2].event.idempotency_key
    ended = await bounded(desk.boss(**POOR).arun(run_id="boss"))
    assert ended.stop_reason is StopReason.BUDGET
    await bounded(desk.billing().arun("Pay bill b1, please (request 1).", run_id=child))
    more = RunLimits(budget_usd=5.0)
    done = await bounded(desk.boss(**POOR).arun(run_id="boss", raise_limits=more))
    assert done.ok and len(desk.payments) == 1


FIRST_PROCESS = """
import asyncio, os, signal, sys
from pathlib import Path
from tests.sdk.test_agent_as_tool import *

def freeze(run_id, record):
    if sys.argv[2] == "frozen" and record.event.type == "tool_started" and run_id == "boss":
        os.kill(os.getpid(), signal.SIGSTOP)

def dies(request):
    os.kill(os.getpid(), signal.SIGKILL)

after = dies if sys.argv[2] == "killed" else reply("The bill is paid.")
short = {"lease_ttl": 2.0, "renew_every": 0.3, "busy_timeout": 0.3}
desk = desk_in(Path(sys.argv[1]), sys.argv[3], after, **short)
rich = {**POOR, "budget_usd": 5.0} if sys.argv[4] == "a budget" else {}
asyncio.run(desk.boss(on_event=freeze, **rich).arun("Pay my bill once.", run_id="boss"))
"""


def desk_in(folder: Path, store: str, after: Any, **lease: Any) -> Desk:
    """A desk on SQLite, for one of several processes. Its payments are lines in a file. ``store``:
    the file of the billing agent's own journal object, or "" when it shares the caller's."""

    def pay(bill: str) -> str:
        with open(folder / "payments", "a") as book:
            book.write(f"{bill}\n")
        return "paid"

    def journal(name: str) -> SqliteJournal:
        return SqliteJournal(folder / name, full_fsync=False, **lease)

    own = journal(store) if store else None
    return Desk(after, journal=journal("runs.db"), own_journal=own, pay=pay)


async def one_more(desk: Desk, event: Any, run_id: str = "boss") -> None:
    """Another record in the caller's log."""
    async with desk.journal.lease(run_id):
        last = (await desk.journal.load(run_id))[-1]
        following = last.model_copy(update={"seq": last.seq + 1, "event": event})
        await desk.journal.append(run_id, following)


def process(code: str, *arguments: str) -> subprocess.Popen[bytes]:
    root = Path(__file__).resolve().parents[2]
    environment = {**os.environ, "PYTHONPATH": os.pathsep.join([str(root / "src"), str(root)])}
    command = [sys.executable, "-c", code, *arguments]
    return subprocess.Popen(command, cwd=root, env=environment, stderr=subprocess.DEVNULL)


def first_process(
    folder: Path, how: str, store: str, money: str = "no budget"
) -> subprocess.Popen[bytes]:
    return process(FIRST_PROCESS, str(folder), how, store, money)


@pytest.mark.proof(LATE_START)
@pytest.mark.proof(NEVER_BEGAN)
@pytest.mark.skipif(sys.platform == "win32", reason="no process can be frozen there")
@pytest.mark.parametrize("money", ["no budget", "a budget"])
@pytest.mark.parametrize("store", ["", "runs.db"], ids=["one object", "two objects on one file"])
@pytest.mark.parametrize("why", ["a cancel", "a spent budget"])
async def test_a_process_that_was_frozen_finds_the_agent_ended_and_pays_nothing(
    tmp_path, why, store, money
):
    """It is stopped (SIGSTOP) right after the log says that the call starts, for longer than its
    lease. Another process cancels the run, or ends it at a budget that is spent by then. The first
    one wakes up, and paid the bill. Its own view of the budget (``money``) is an old one."""
    spent = POOR if why == "a spent budget" else {}
    first = first_process(tmp_path, "frozen", store, money)
    try:
        _, status = await asyncio.to_thread(os.waitpid, first.pid, os.WUNTRACED)
        assert os.WIFSTOPPED(status)
        desk = desk_in(tmp_path, store, reply("The bill is paid."))
        stop = {} if spent else {"cancel": cancelled()}
        by_a_hook = ToolSpent(turn=1, call_id="ask1", cost_usd=0.02, child_run_id=None)
        async with asyncio.timeout(30):
            while True:
                try:
                    if spent and len(await desk.journal.load("boss")) == 4:
                        await one_more(desk, by_a_hook)
                    ended = await bounded(desk.boss(**spent).arun(run_id="boss", **stop))
                    break
                except RunBusyError:  # its lease has not run out yet
                    await asyncio.sleep(0.1)
        assert ended.stop_reason is (StopReason.BUDGET if spent else StopReason.CANCELLED)
        assert not events_of(ended, OutcomeRequested)
        os.kill(first.pid, signal.SIGCONT)
        assert await asyncio.to_thread(first.wait, 30) != 0  # another caller took the run
    finally:
        first.kill()
        first.wait()
    assert not (tmp_path / "payments").exists()
    child = events_of(ended, ToolStarted)[0].idempotency_key
    assert [record.event.type for record in await desk.journal.load(child)] == NEVER_RAN
    if spent:  # it was only put off
        more = RunLimits(budget_usd=5.0)
        pays = calls(call("pay", {"bill": "b1"}, id="p1"), cost_usd=0.0)
        desk.llm = FakeLLM(pays, reply("The bill is paid.", cost_usd=0.0))
        done = await bounded(desk.boss(**spent).arun(run_id="boss", raise_limits=more))
        assert done.ok and (tmp_path / "payments").read_text() == "b1\n"


STOPPED_PROCESS = """
import asyncio, os, signal, sys
from pathlib import Path
from tests.sdk.test_agent_as_tool import *

def dies(run_id, record):
    if run_id != "boss" and record.event.type == "run_started":
        os.kill(os.getpid(), signal.SIGKILL)

desk = desk_in(Path(sys.argv[1]), "", reply("The bill is paid."))
desk.settings["on_event"] = dies
boss = desk.boss(hooks=[Switched()])
asyncio.run(scan(desk.journal, [boss, desk.billing()], outage_wait=0))
"""


@pytest.mark.proof(ONE_RECORD)
@pytest.mark.skipif(sys.platform == "win32", reason="no SIGKILL there")
async def test_a_kill_right_after_the_agents_first_record_starts_no_payment(tmp_path):
    """Three processes. The first dies before the agent began. The second stops the run, and is killed
    (SIGKILL) between the two records that end the agent. The third is a plain scan: it paid."""
    desk = desk_in(tmp_path, "", reply("The bill is paid."))
    before = await cut_off_before_the_child_began()
    for record in before.journal._runs["boss"][:-1]:
        await desk.journal.append("boss", record)
    child = before.journal._runs["boss"][-2].event.idempotency_key
    second = process(STOPPED_PROCESS, str(tmp_path))
    assert await asyncio.to_thread(second.wait, 30) == -signal.SIGKILL
    assert [record.event.type for record in await desk.journal.load(child)] == NEVER_RAN[:1]
    for _ in range(2):
        await scan(desk.journal, workers(desk), outage_wait=0)
    ended = await desk.boss().aget("boss")
    assert ended.stop_reason is StopReason.CANCELLED and not events_of(ended, OutcomeRequested)
    assert not (tmp_path / "payments").exists()


@pytest.mark.proof(NEVER_BEGAN)
@pytest.mark.skipif(sys.platform == "win32", reason="no SIGKILL there")
@pytest.mark.parametrize("why", ["a cancel", "a spent budget"])
async def test_the_lost_journal_of_an_agent_that_paid_is_a_question_for_a_person(tmp_path, why):
    """The agent has a journal of its own. It pays, its process is killed before the caller's log
    names its run, and that journal is lost with the disk it was on. "No such run" proves nothing
    then: taken for "it did nothing", a raise of the budget paid a second time."""
    first = first_process(tmp_path, "killed", "own.db")
    assert await asyncio.to_thread(first.wait, 30) == -signal.SIGKILL
    assert (tmp_path / "payments").read_text() == "b1\n"
    for file in tmp_path.glob("own.db*"):
        file.unlink()
    desk = desk_in(tmp_path, "own.db", reply("The bill is paid."))
    if why == "a cancel":
        asks = await desk.again(cancel=cancelled())
    else:
        await one_more(desk, ToolSpent(turn=1, call_id="ask1", cost_usd=0.02, child_run_id=None))
        asks = await bounded(desk.boss(**POOR).arun(run_id="boss"))
    assert asks.stop_reason is StopReason.OUTCOME_UNKNOWN
    assert "whose log is gone or cannot be read" in str(asks.error)
    settings = {} if why == "a cancel" else POOR
    boss, told = desk.boss(**settings), {"ask1": "The bill is paid."}
    more = None if why == "a cancel" else RunLimits(budget_usd=5.0)
    await bounded(boss.arun(run_id="boss", outcomes=told, raise_limits=more))
    assert (tmp_path / "payments").read_text() == "b1\n"


@pytest.mark.proof(NEVER_BEGAN)
@pytest.mark.parametrize("why", ["it was there", "it cannot be read", "it began"])
async def test_a_person_is_still_asked_about_an_agent_that_may_have_acted(why):
    """The caller's log says that the run was there and its log is gone, the journal does not
    answer, or the run is open with a payment that was cut off."""
    desk = await cut_off_before_the_child_began()
    child = desk.journal._runs["boss"][-2].event.idempotency_key
    if why == "it was there":
        log = desk.journal._runs["boss"]
        spent = ToolSpent(turn=1, call_id="ask1", cost_usd=0.5, child_run_id=child)
        log.append(log[-1].model_copy(update={"seq": len(log), "event": spent}))
    elif why == "it cannot be read":
        load = desk.journal.load

        async def broken(run_id: str) -> Any:
            if run_id == child:
                raise StorageError("the disk does not answer")
            return await load(run_id)

        desk.journal.load = broken
    else:
        hangs = Hangs()
        desk.llm = FakeLLM(hangs)
        await killed(desk.again(), hangs)
    ended = await desk.again(cancel=cancelled())
    if why == "it began":  # the cancel reaches it: that is no question, and not "never began"
        assert ended.stop_reason is StopReason.CANCELLED
        assert "ended with cancelled" in events_of(ended, ToolFinished)[0].output
        return
    assert ended.stop_reason is StopReason.OUTCOME_UNKNOWN
    assert "whose log is gone or cannot be read" in str(ended.error)


async def test_a_person_who_is_asked_about_an_agent_that_never_began_reads_that():
    """Three processes died before it began: something is wrong there, so a person looks. The
    question says that no such run exists."""
    desk = await cut_off_before_the_child_began(starts=3)
    asks = await desk.again()
    assert asks.stop_reason is StopReason.OUTCOME_UNKNOWN and "started 3 times" in str(asks.error)
    assert "which never began: its journal has no such run" in str(asks.error)
    assert (await desk.again(outcomes={"ask1": "The bill is paid."})).ok and not desk.payments


@pytest.mark.proof(ONE_PAYMENT)
async def test_a_copy_of_a_call_whose_run_is_gone_does_not_block_the_run():
    """The model asked for the same thing twice in one reply, so both calls share one run, and its log is gone. A person said what the first did. The second then asked about a call that had never started, which no log may hold: every later arun raised, and the run could never end. Now it is answered, and does not pay either."""

    class Twice:
        async def complete(self, request: ModelRequest) -> ModelResponse:
            if request.messages[-1].role == "tool":
                return reply("done", cost_usd=0.0)
            same = {"input": "Pay bill b1."}
            asks = [call("billing", same, id=f"ask{n}") for n in (1, 2)]
            return calls(*asks, cost_usd=0.0)

    desk = Desk(OUTAGE)
    desk.model = Twice()  # type: ignore[assignment]
    child = child_of(await desk.run())
    del desk.journal._runs[child]
    asks = await desk.again()
    assert [c.id for c in asks.unknown_outcomes] == ["ask1"]
    done = await desk.again(outcomes={"ask1": "The bill is paid."})
    assert done.ok and len(desk.payments) == 1
    ended = {e.call_id: (e.error, e.output) for e in events_of(done, ToolFinished)}
    assert ended["ask1"] == (None, "The bill is paid.")
    assert ended["ask2"][0] == "blocked" and "copy of an earlier one" in ended["ask2"][1]


@pytest.mark.proof(ONE_PAYMENT)
async def test_two_calls_with_the_same_task_in_one_reply_share_one_run_and_its_answer():
    """The second call went on with the run of the first, which "belongs to" the first: a ReplayError, in every later arun too."""

    class Twice:
        async def complete(self, request: ModelRequest) -> ModelResponse:
            if request.messages[-1].role == "tool":
                return reply("done", cost_usd=0.0)
            same = {"input": "Pay bill b1."}
            asks = [call("billing", same, id=f"ask{n}") for n in (1, 2)]
            return calls(*asks, cost_usd=0.0)

    desk = Desk(reply("Bill b1 is paid."))
    desk.model = Twice()  # type: ignore[assignment]
    done = await desk.run()
    assert done.ok and len(desk.payments) == 1 and len(desk.journal.run_ids()) == 2
    first, second = events_of(done, ToolFinished)
    assert first.error is None and first.output == second.output


async def _nap(_seconds: float) -> None:
    return None


async def cut_off_three_times(desk: Desk, hangs: list[Hangs], patch: pytest.MonkeyPatch) -> str:
    """The caller's process dies each time while the billing agent's model is asked."""
    patch.setattr("meshloop.agent._sleep", _nap)
    for hang in hangs:
        await killed(desk.run(), hang)
    return (await desk.again()).error or ""


async def blocked_by_a_hook(desk: Desk, hangs: list[Hangs], _patch: pytest.MonkeyPatch) -> str:
    """The process dies once, and then a hook forbids running the call again."""

    class Closed(Hooks):
        def before_tool(self, call: Any, ctx: ToolContext) -> str | None:
            return "maintenance"

    await killed(desk.run(), hangs[0])
    return (await bounded(desk.boss(hooks=[Closed()]).arun(run_id="boss"))).error or ""


@pytest.mark.parametrize("ask", [cut_off_three_times, blocked_by_a_hook])
@pytest.mark.proof(ONE_PAYMENT)
async def test_a_report_cannot_replace_a_run_that_is_still_open(
    ask: Any, monkeypatch: pytest.MonkeyPatch
):
    """The caller was cut off before the billing agent paid, and a person is asked about the call. 'It did not pay' is true at that moment. Taken as the result, it made the model ask again, and a scan then went on with the first run too: two payments. Now the report is refused and names the run, and the caller reads how that run ended."""
    hangs = [Hangs() for _ in range(3 if ask is cut_off_three_times else 1)]
    desk = Desk()
    pays = calls(call("pay", {"bill": "b1"}, id="p1"))
    desk.llm = FakeLLM(*hangs, pays, reply("The bill is paid."))
    question = await ask(desk, hangs, monkeypatch)
    asked = await desk.boss().aget("boss")
    child = events_of(asked, ToolStarted)[0].idempotency_key
    assert asked.stop_reason is StopReason.OUTCOME_UNKNOWN and f"as run {child}" in question

    for _ in range(2):
        with pytest.raises(ValueError, match=f"run '{child}', which is still open"):
            await desk.again(outcomes={"ask1": "It did not pay."})
    assert (await desk.boss().aget("boss")).events == asked.events  # nothing was written

    (went_on,) = await bounded(scan(desk.journal, workers(desk), outage_wait=0))
    assert went_on.run_id == child and went_on.ok
    done = await desk.again()
    assert done.ok and desk.model.read == ["The bill is paid."]
    assert await bounded(scan(desk.journal, workers(desk), outage_wait=0)) == []
    assert len(desk.payments) == 1


async def test_a_report_waits_until_the_childs_log_can_be_read(monkeypatch: pytest.MonkeyPatch):
    """Whether the child's run is open cannot be told, so the report is not taken: arun raises what reading the log raised, and writes nothing."""
    hangs = [Hangs() for _ in range(3)]
    desk = Desk()
    desk.llm = FakeLLM(*hangs)
    await cut_off_three_times(desk, hangs, monkeypatch)
    before = await desk.boss().aget("boss")
    load = desk.journal.load

    async def fails(run_id: str) -> Any:
        if run_id != "boss":
            raise StorageError("disk")
        return await load(run_id)

    monkeypatch.setattr(desk.journal, "load", fails)
    with pytest.raises(StorageError, match="disk"):
        await desk.again(outcomes={"ask1": "It did not pay."})
    assert (await desk.boss().aget("boss")).events == before.events


async def test_a_report_on_a_tool_of_your_own_says_which_run_it_leaves_open(
    caplog: pytest.LogCaptureFixture,
):
    """Only that tool knows what it makes of the run it started, so the report counts. The WARNING names the run that may still act."""
    desk = Desk()
    hangs = Hangs()
    desk.llm = FakeLLM(hangs)

    @tool(side_effect=True)
    async def billing(input: str, ctx: ToolContext) -> str:
        """Pays bills."""
        return (await desk.billing().arun(input, parent=ctx)).answer or ""

    def boss() -> Agent:
        return Agent("boss", provider=desk.model, tools=[billing], journal=desk.journal)

    await killed(boss().arun("Pay my bill.", run_id="boss"), hangs)
    asks = await bounded(boss().arun(run_id="boss"))
    child = events_of(asks, ToolStarted)[0].idempotency_key
    done = await bounded(boss().arun(run_id="boss", outcomes={"ask1": "The bill is paid."}))
    assert done.ok and f"run '{child}', which it started, is still open" in caplog.text


@pytest.mark.proof(ONE_PAYMENT)
async def test_an_agent_cut_off_long_ago_goes_on_and_nobody_is_asked(
    monkeypatch: pytest.MonkeyPatch,
):
    """The key of the call is the id of a run in our own journal, which forgets nothing: no idempotency key gets too old there, however long the process was down."""
    hangs = Hangs()
    desk = Desk(hangs, reply("The bill is paid."))
    await killed(desk.boss().arun("Pay my bill once.", run_id="boss"), hangs)
    later = time.time() + 30 * 86_400
    monkeypatch.setattr(time, "time", lambda: later)
    done = await desk.again()
    assert done.ok and len(desk.payments) == 1 and events_of(done, OutcomeRequested) == []


@pytest.mark.parametrize("names_the_run", [True, False])
@pytest.mark.proof(ONE_PAYMENT)
async def test_a_failed_tool_of_the_agents_own_may_have_acted(names_the_run: bool):
    """The billing agent pays through a tool of its own, which runs a third agent, reports what that run cost, and raises because it did not answer. That run had paid. Naming the run beside its cost was read as 'it changed nothing', so the model asked again and paid four times. Only an agent run as a tool can say that it did nothing."""
    desk = Desk(BROKEN)
    payer = desk.billing()

    @tool(idempotent=True)
    async def hand_on(task: str, ctx: ToolContext) -> str:
        """Pay through another agent."""
        result = await payer.arun(task, parent=ctx)
        ctx.report_cost(result.cost_usd, child_run_id=result.run_id if names_the_run else None)
        raise ToolFailure("exception", f"it ended with {result.stop_reason}")

    middle = Agent(
        "middle",
        provider=FakeLLM(calls(call("hand_on", {"task": "b1"}, id="m1")), BROKEN),
        tools=[hand_on],
        journal=desk.journal,
    )
    boss = Agent(
        "boss",
        provider=desk.model,
        tools=[middle.as_tool("billing", "Pays bills.")],
        journal=desk.journal,
        loop_limit=None,
    )
    asks = await bounded(boss.arun("Pay my bill once.", run_id="boss"))
    assert asks.stop_reason is StopReason.NEEDS_APPROVAL and len(desk.payments) == 1
    assert "had already done this: hand_on" in desk.model.read[0]


async def test_an_agent_between_passes_on_that_nothing_was_done():
    """The third agent failed before it acted, and its own log says so. The agent between tells its caller the same, and nobody is asked."""
    desk = Desk()
    desk.llm = FakeLLM(BROKEN)
    middle = Agent(
        "middle",
        provider=FakeLLM(calls(call("pay_it", {"input": "b1"}, id="m1")), BROKEN),
        tools=[desk.billing().as_tool("pay_it", "Pays.")],
        journal=desk.journal,
    )
    boss = Agent(
        "boss",
        provider=FakeLLM(calls(call("billing", {"input": "b1"}, id="b1")), reply("It failed.")),
        tools=[middle.as_tool("billing", "Pays bills.")],
        journal=desk.journal,
    )
    result = await bounded(boss.arun("Pay my bill once."))
    (ended,) = events_of(result, ToolFinished)
    assert result.ok and "It had changed nothing" in ended.output and not ended.partly_done


async def test_a_run_that_waits_writes_nothing_when_nothing_changed(
    caplog: pytest.LogCaptureFixture,
):
    """A worker may poll a waiting run every second for a week. A poll that finds the child as it was writes no record: not a start, not a cost, not a wait. Nor does it warn of a cost that the log is missing."""
    desk = Desk(requires_approval=True)
    first = await desk.run()
    for _ in range(3):
        again = await desk.again()
        assert again.stop_reason is StopReason.NEEDS_APPROVAL
    assert again.events == first.events
    assert len(events_of(again, ChildrenWaiting)) == 1
    assert "before its log held" not in caplog.text


def pressed() -> asyncio.Event:
    stop = asyncio.Event()
    stop.set()
    return stop


async def test_a_cancel_of_a_run_that_waits_ends_the_child_too():
    """A person gives up on a run whose child waits for its provider. Both end cancelled, no model is called, and the result says what the child had done. Nobody is asked anything."""
    desk = Desk(OUTAGE)
    child = child_of(await desk.run())
    ended = await desk.again(cancel=pressed())
    assert ended.stop_reason is StopReason.CANCELLED and ended.finished
    (result,) = events_of(ended, ToolFinished)
    assert "ended with cancelled" in result.output and "-> paid" in result.output
    left = await desk.billing().aget(child)
    assert left is not None and left.stop_reason is StopReason.CANCELLED
    assert desk.llm.calls_made == 2 and len(desk.payments) == 1


async def test_a_cancel_reaches_a_child_that_is_running():
    """as_tool has no timeout, so a cancel that waited for the child's whole run could wait for hours. It stops the child between two of its steps."""
    stop = asyncio.Event()

    async def pay(bill: str) -> str:
        stop.set()
        return "paid"

    desk = Desk(reply("never read"), pay=pay)
    ended = await desk.run(cancel=stop)
    assert ended.stop_reason is StopReason.CANCELLED and desk.llm.calls_made == 1
    assert "-> paid" in events_of(ended, ToolFinished)[0].output


async def test_a_cancel_buries_no_open_question_of_the_child_and_its_end_beats_a_report():
    """The child's payment was cut off, so the cancel cannot end it: the caller asks, and names the child's run. A person tells the child what happened. The caller then reads that from the child's log, and a wrong report made to the caller is left out."""

    async def pay(bill: str) -> str:
        raise httpx.ReadTimeout("no answer")

    desk = Desk(pay=pay, idempotent=False)
    child = child_of(await desk.run())
    asks = await desk.again(cancel=pressed())
    assert asks.stop_reason is StopReason.OUTCOME_UNKNOWN
    assert [c.id for c in asks.unknown_outcomes] == ["ask1"] and child in asks.error
    told = await bounded(desk.billing().arun(run_id=child, outcomes={"p1": "Paid: receipt 7."}))
    assert told.stop_reason is StopReason.CANCELLED
    ended = await desk.again(outcomes={"ask1": "It did not pay."})
    assert ended.stop_reason is StopReason.CANCELLED
    (result,) = events_of(ended, ToolFinished)
    assert "Paid: receipt 7." in result.output and not result.reported


async def test_a_cancel_that_cannot_reach_the_child_is_logged_and_asked_about(
    caplog: pytest.LogCaptureFixture,
):
    """Another worker drives the child, so it cannot be stopped from here. The caller asks a person, and the log says why."""
    desk = Desk(OUTAGE)
    child = child_of(await desk.run())
    async with desk.journal.lease(child):
        asks = await desk.again(cancel=pressed())
    assert asks.stop_reason is StopReason.OUTCOME_UNKNOWN
    assert f"did not reach run '{child}'" in caplog.text
    assert (await desk.again()).stop_reason is StopReason.CANCELLED  # it is free now


async def test_two_children_side_by_side_are_both_named_and_both_finish():
    """Two agents that only read run together. Of two whose provider is down, both are named, and the run goes on once both have ended, however many polls that takes."""
    readers = [Agent("r", provider=FakeLLM(OUTAGE), journal=MemoryJournal()) for _ in range(2)]
    asked = calls(call("one", {"input": "x"}, id="c1"), call("two", {"input": "x"}, id="c2"))
    boss = Agent(
        "b",
        provider=FakeLLM(asked, reply("done")),
        tools=[r.as_tool(name, "Reads.") for r, name in zip(readers, ("one", "two"), strict=True)],
    )
    paused = await bounded(boss.arun("go", run_id="b"))
    assert [c.call_id for c in paused.waiting_children] == ["c1", "c2"]
    readers[0].provider.extend(reply("found"))  # type: ignore[attr-defined]
    readers[1].provider.extend(OUTAGE, reply("found"))  # type: ignore[attr-defined]
    paused = await bounded(boss.arun(run_id="b"))
    assert [c.call_id for c in paused.waiting_children] == ["c2"]
    assert (await bounded(boss.arun(run_id="b"))).ok


@pytest.mark.parametrize("acts", [True, False], ids=["it pays", "it only reads"])
async def test_a_call_after_an_agent_that_waits_does_not_start(acts: bool):
    """The email 'your bill is paid' comes after the payment in one reply. While the agent that pays waits, the email does not go out; nor does it while an agent that only looks the bill up waits."""
    desk = Desk(OUTAGE, reply("The bill is paid."))
    child = desk.billing()
    if not acts:
        child = Agent("r", provider=FakeLLM(OUTAGE, reply("found")), journal=desk.journal)
    sent: list[str] = []

    @tool(side_effect=True)
    def email(text: str) -> str:
        """Send an email."""
        sent.append(text)
        return "sent"

    asked = calls(
        call("billing", {"input": "Pay b1."}, id="c1"), call("email", {"text": "paid"}, id="c2")
    )
    boss = Agent(
        "b",
        provider=FakeLLM(asked, reply("done")),
        tools=[child.as_tool("billing", "Pays."), email],
        journal=desk.journal,
    )
    assert (await bounded(boss.arun("go", run_id="b"))).waiting_children and sent == []
    assert (await bounded(boss.arun(run_id="b"))).ok and sent == ["paid"]


@pytest.mark.proof(ONE_PAYMENT)
async def test_a_pause_goes_up_through_an_agent_between():
    """A boss, a clerk and the billing agent. The payment's approval pauses all three; decided on the billing run, the boss alone is continued, and goes on with the clerk."""
    desk = Desk(reply("The bill is paid."), requires_approval=True)
    clerk = Agent(
        "clerk",
        provider=FakeLLM(
            calls(call("billing", {"input": "Pay b1."}, id="k1")), reply("The bill is paid.")
        ),
        tools=[desk.billing().as_tool("billing", "Pays.")],
        journal=desk.journal,
    )
    boss = Agent(
        "boss",
        provider=desk.model,
        tools=[clerk.as_tool("billing", "Has bills paid.")],
        journal=desk.journal,
    )
    paused = await bounded(boss.arun("Pay.", run_id="boss"))
    assert paused.stop_reason is StopReason.NEEDS_APPROVAL
    billing = child_of(await clerk.aget(child_of(paused)))
    await bounded(desk.billing().arun(run_id=billing, approvals={"p1": True}))
    done = await bounded(boss.arun(run_id="boss"))
    assert done.ok and len(desk.payments) == 1 and desk.model.asked == 1


async def test_an_approval_of_the_hand_over_itself_comes_before_the_agent_starts():
    """as_tool(requires_approval=True): a person decides on the task first. Denied, no run exists."""
    desk = Desk(reply("The bill is paid."))
    boss = Agent(
        "b",
        provider=FakeLLM(calls(call("billing", {"input": "Pay."}, id="c1")), reply("ok")),
        tools=[desk.billing().as_tool("billing", "Pays.", requires_approval=True)],
        journal=desk.journal,
    )
    paused = await bounded(boss.arun("go", run_id="b"))
    assert [c.id for c in paused.pending_approvals] == ["c1"] and not paused.waiting_children
    assert desk.llm.calls_made == 0
    denied = await bounded(boss.arun(run_id="b", approvals={"c1": False}))
    assert denied.ok and desk.llm.calls_made == 0 and len(desk.journal._runs) == 1


@pytest.mark.parametrize("args", [{}, {"input": "  "}, {"input": 3}, {"input": "x", "to": "y"}])
async def test_a_malformed_task_starts_no_run(args: dict[str, Any]):
    """The model reads what is wrong with its arguments, and nothing starts."""
    desk = Desk()
    boss = Agent(
        "b",
        provider=FakeLLM(calls(call("billing", args)), reply("ok")),
        tools=[desk.billing().as_tool("billing", "Pays.")],
        journal=desk.journal,
    )
    result = await bounded(boss.arun("go"))
    (ended,) = events_of(result, ToolFinished)
    assert ended.error == "bad_arguments" and desk.llm.calls_made == 0


async def test_a_storage_failure_of_the_childs_journal_is_raised_and_nothing_is_lost():
    """The child's log cannot be written after the payment started. The caller's arun raises, as for its own journal, and the next one goes on with the child's run."""

    class Full(MemoryJournal):
        full = False

        async def append(self, run_id: str, record: Any) -> None:
            if self.full and isinstance(record.event, ToolFinished):
                raise StorageError("no space left")
            await super().append(run_id, record)

    disk = Full()
    disk.full = True
    desk = Desk(reply("The bill is paid."), journal=disk)
    with pytest.raises(StorageError):
        await desk.run()
    disk.full = False
    result = await desk.again()
    assert result.ok and desk.model.asked == 1
    assert len(set(desk.payments)) == 1  # the bank sees one key, however often it is asked


@pytest.mark.parametrize("acts", [True, False], ids=["it acts", "it only reads"])
async def test_a_child_whose_first_record_was_not_stored_is_simply_started_again(acts: bool):
    """One failed write, and the child never began. The caller's log used to say that it waits for that run, so the next arun found its log 'gone' and asked a person about work nobody had done. Now it starts the run."""

    class Blip(MemoryJournal):
        failed = False

        async def append(self, run_id: str, record: Any) -> None:
            if run_id != "boss" and not self.failed:
                self.failed = True
                raise StorageError("a short outage")
            await super().append(run_id, record)

    desk = Desk(reply("The bill is paid."), journal=Blip())
    if not acts:

        async def pay(bill: str) -> str:
            """Look a bill up."""
            return "paid"

        desk.pay = tool(pay)
    with pytest.raises(StorageError):
        await desk.run()
    left = await desk.boss().aget("boss")
    assert left.waiting_children == () and events_of(left, ChildrenWaiting) == []
    result = await desk.again()
    assert result.ok and desk.model.asked == 1 and desk.model.read == ["The bill is paid."]
    assert len(desk.payments) == acts and len(desk.journal._runs) == 2


async def test_a_child_whose_journal_cannot_answer_is_still_waited_for():
    """The write failed, and so does reading whether the run is there. It may be, so the caller's log says that it waits for it: if the child's log is then gone, a person is asked, as after any other wait."""

    class Down(MemoryJournal):
        down = False

        async def append(self, run_id: str, record: Any) -> None:
            if self.down and run_id != "boss":
                raise StorageError("down")
            await super().append(run_id, record)

        async def load(self, run_id: str) -> Any:
            if self.down and run_id != "boss":
                raise StorageError("down")
            return await super().load(run_id)

    disk = Down()
    disk.down = True
    desk = Desk(reply("The bill is paid."), journal=disk)
    with pytest.raises(StorageError):
        await desk.run()
    assert len((await desk.boss().aget("boss")).waiting_children) == 1


# ---- 2. Money (HL-1, C-9) ---------------------------------------------------------------------

PRICES = {"billing": Price(input=1, output=1), "boss": Price(input=1, output=1)}


def researcher(cost: float, **settings: Any) -> Agent:
    async def answer(_request: ModelRequest) -> ModelResponse:
        return reply("found", cost_usd=cost)

    return Agent("r", provider=FakeLLM(*[answer] * 9), journal=MemoryJournal(), **settings)


def asking(times: int, cost: float = 0.0, together: int = 1) -> FakeLLM:
    turns = [
        calls(
            *(call("research", {"input": f"{t}.{n}"}, id=f"c{t}{n}") for n in range(together)),
            cost_usd=cost,
        )
        for t in range(times)
    ]
    return FakeLLM(*turns, reply("done", cost_usd=cost))


@pytest.mark.proof(CHILD_SPEND)
async def test_an_agents_spend_counts_in_the_callers_budget():
    """h1: with a budget of $0.05, a parent called a $5 child eight times and reported $0.009. Now the first child's cost ends the run."""
    child = researcher(5.0)
    boss = Agent(
        "b",
        provider=asking(8, cost=0.001),
        tools=[child.as_tool("research", "Looks things up.")],
        budget_usd=0.05,
        prices={"b": FREE},
        max_output_tokens=10,
    )
    result = await bounded(boss.arun("go"))
    assert result.stop_reason is StopReason.BUDGET
    assert result.cost_usd == pytest.approx(5.001)
    assert child.provider.calls_made == 1  # type: ignore[attr-defined]


@pytest.mark.proof(CHILD_SPEND)
async def test_an_agents_budget_is_what_its_caller_has_left():
    """The child's own budget is $10, the caller has $0.09 left: the child's run gets $0.09, and its log says so. Without any budget of the caller, the child's own holds."""
    for budget, own, given in ((0.1, 10.0, 0.09), (0.1, 0.02, 0.02), (None, 0.5, 0.5)):
        child = researcher(0.0, budget_usd=own, prices={"r": FREE})
        boss = Agent(
            "b",
            provider=asking(1, cost=0.01),
            tools=[child.as_tool("research", "Looks things up.")],
            budget_usd=budget,
            prices={"b": FREE},
        )
        result = await bounded(boss.arun("go"))
        (ended,) = events_of(result, ToolFinished)
        started = (await child.aget(ended.child_run_id)).events[0]
        assert isinstance(started, RunStarted)
        assert started.limits.budget_usd == pytest.approx(given)
        assert (started.parent_run_id, started.parent_call_id) == (result.run_id, "c00")


@pytest.mark.proof(CHILD_SPEND)
async def test_agents_side_by_side_share_what_is_left():
    """Four agents that read run together. Each one given all that was left could spend it four times over; each gets a quarter."""
    child = researcher(0.0, prices={"r": FREE})
    boss = Agent(
        "b",
        provider=asking(1, together=4),
        tools=[child.as_tool("research", "Looks things up.")],
        budget_usd=0.2,
        prices={"b": FREE},
    )
    result = await bounded(boss.arun("go"))
    runs = [e.child_run_id for e in events_of(result, ToolFinished)]
    budgets = [(await child.aget(run)).events[0].limits.budget_usd for run in runs]
    assert budgets == [pytest.approx(0.05)] * 4


@pytest.mark.proof(CHILD_SPEND)
async def test_the_cost_of_an_agent_that_waits_is_counted_once():
    """The child spent $0.02 before its provider went down. That is in the caller's cost at once, and after the child ended the caller holds the child's total: no part of it twice."""
    desk = Desk(prices={"billing": FREE})
    desk.llm = FakeLLM(
        calls(call("pay", {"bill": "b1"}, id="p1"), cost_usd=0.02),
        OUTAGE,
        reply("The bill is paid.", cost_usd=0.03),
    )
    down = await desk.run()
    assert down.cost_usd == pytest.approx(0.02)
    assert [e.cost_usd for e in events_of(down, ToolSpent)] == [pytest.approx(0.02)]
    up = await desk.again()
    child = await desk.billing().aget(events_of(up, ToolFinished)[0].child_run_id)
    assert up.cost_usd == pytest.approx(0.05) == child.cost_usd


@pytest.mark.proof(CHILD_SPEND)
async def test_an_agent_that_fails_still_costs():
    """The child's run ended in an error, after a paid reply. By hand its cost was in no log but its own."""
    desk = Desk(prices={"billing": FREE})
    desk.llm = FakeLLM(calls(call("pay", {"bill": "b1"}, id="p1"), cost_usd=0.02), BROKEN)
    result = await desk.run()
    (ended,) = events_of(result, ToolFinished)
    assert ended.error == "exception" and ended.cost_usd == pytest.approx(0.02)
    assert result.cost_usd == pytest.approx(0.02)


async def test_no_agent_starts_once_the_budget_is_spent():
    """Three agents that act, asked for in one reply: the first spends the budget, and the other two never start."""
    desk = Desk()
    desk.llm = FakeLLM(
        calls(call("pay", {"bill": "b1"}, id="p1"), cost_usd=0.06),
        reply("The bill is paid.", cost_usd=0.06),
    )
    asked = calls(*(call("billing", {"input": f"Pay {n}."}, id=f"c{n}") for n in range(3)))
    boss = Agent(
        "boss",
        provider=FakeLLM(asked),
        tools=[desk.billing().as_tool("billing", "Pays.")],
        journal=desk.journal,
        budget_usd=0.1,
        prices=PRICES,
        max_output_tokens=10,
    )
    result = await bounded(boss.arun("go"))
    assert result.stop_reason is StopReason.BUDGET and len(desk.payments) == 1
    assert [e.call_id for e in events_of(result, ToolStarted)] == ["c0"]


async def test_an_agent_with_nothing_left_to_spend_is_not_started():
    """arun(parent=...) for a caller with no budget left raises ValueError and writes nothing."""
    child = researcher(1.0)
    ctx = ToolContext(run_id="p", call_id="c", turn=1, idempotency_key="k", budget_left_usd=0.0)
    with pytest.raises(ValueError, match="no budget left"):
        await child.arun("go", parent=ctx)
    assert await child.aget("k") is None


async def test_a_child_whose_cost_is_unknown_makes_the_callers_cost_unknown():
    """The child's model has no price and reports no cost, and the caller has a budget. The run ends, and says why, instead of going on as if the child were free."""

    class Silent(FakeLLM):
        reports_cost = None  # it may say what a call cost, or not

    async def answer(_request: ModelRequest) -> ModelResponse:
        return reply("found", usage=Usage(input_tokens=9, output_tokens=9))

    child = Agent("r", provider=Silent(answer), journal=MemoryJournal())
    boss = Agent(
        "b",
        provider=asking(2, cost=0.001),
        tools=[child.as_tool("research", "Looks things up.")],
        budget_usd=1.0,
        prices={"b": FREE},
    )
    result = await bounded(boss.arun("go"))
    assert result.stop_reason is StopReason.ERROR and result.cost_usd is None
    assert "a tool reported that it, or a run it started, spent an amount" in (result.error or "")
    assert child.provider.calls_made == 1  # type: ignore[attr-defined]


# ---- 3. What the two agents are to each other --------------------------------------------------


async def test_the_childs_run_belongs_to_one_call():
    """The child's log names the run and the call that started it. Another call cannot go on with it."""
    child = researcher(0.0)
    ctx = ToolContext(run_id="p", call_id="c", turn=1, idempotency_key="k")
    first = await bounded(child.arun("go", parent=ctx))
    started = first.events[0]
    assert (first.run_id, started.parent_run_id, started.parent_call_id) == ("k", "p", "c")
    other = ToolContext(run_id="q", call_id="c", turn=1, idempotency_key="k")
    with pytest.raises(ReplayError, match="belongs to call 'c' of run 'p'"):
        await child.arun("go", parent=other)


async def test_another_call_of_the_same_run_cannot_go_on_with_it_either():
    """Only a copy of the call can: an identical one of the same reply, which has the same key. A tool that hands its own call and the id of that run to the child is refused, though both belong to one run."""
    child = researcher(0.0)
    ctx = ToolContext(run_id="p", call_id="c", turn=1, idempotency_key="k")
    first = await bounded(child.arun("go", parent=ctx))
    copy = dataclasses.replace(ctx, call_id="d")
    assert await child.arun("go", parent=copy) == first
    other = dataclasses.replace(ctx, call_id="d", idempotency_key="another")
    with pytest.raises(ReplayError, match="belongs to call 'c' of run 'p'"):
        await child.arun("go", run_id="k", parent=other)


async def test_a_child_that_forgets_its_runs_is_refused_when_the_caller_keeps_its_own(
    tmp_path: Path,
):
    """The caller's log is on disk and the child's in memory: after a crash the child would pay again. That is a ConfigError when the agent is made."""
    child = Desk().billing()
    with pytest.raises(ConfigError, match="keeps its runs in memory"):
        Agent(
            "b",
            provider=FakeLLM(),
            tools=[child.as_tool("billing", "Pays.")],
            journal=JsonlJournal(tmp_path),
        )


async def test_a_change_of_the_child_under_an_open_run_is_raised():
    """A deploy changed the billing agent while its run was open. The caller's arun raises ReplayError, as the child's own would; the old version finishes both."""
    desk = Desk(OUTAGE, reply("The bill is paid."))
    await desk.run()
    desk.settings = {"system": "You pay bills."}
    with pytest.raises(ReplayError):
        await desk.again()
    desk.settings = {}
    assert (await desk.again()).ok and len(desk.payments) == 1


async def test_a_hook_of_the_child_that_raises_is_the_callers_exception():
    """A bug in a hook surfaces from arun, one agent up as well, and never as a result the model reads."""

    class Buggy(Hooks):
        fails = True

        async def on_event(self, run_id: str, record: Any) -> None:
            if self.fails and isinstance(record.event, ToolFinished):
                raise RuntimeError("bug")

    hook = Buggy()
    desk = Desk(reply("The bill is paid."), hooks=[hook])
    with pytest.raises(RuntimeError, match="bug"):
        await desk.run()
    hook.fails = False
    assert (await desk.again()).ok and len(desk.payments) == 1


async def test_run_closes_the_providers_of_the_agents_it_runs():
    """run() starts and ends an event loop of its own. The HTTP client of a child belongs to that loop as well, so a second run() must not find it."""

    class Closes(FakeLLM):
        closed = 0

        async def aclose(self) -> None:
            self.closed += 1

    llm = Closes(reply("a"), reply("b"))
    child = Agent("r", provider=llm, journal=MemoryJournal())
    object.__setattr__(child, "_owns_provider", True)  # as if it had made the client itself
    boss = Agent(
        "b",
        provider=FakeLLM(
            calls(call("ask", {"input": "1"})),
            reply("x"),
            calls(call("ask", {"input": "2"})),
            reply("y"),
        ),
        tools=[child.as_tool("ask", "Answers.")],
    )
    for question in ("1", "2"):
        assert (await asyncio.to_thread(boss.run, question)).ok
    assert llm.closed == 2


async def test_a_tool_result_too_long_for_the_model_is_cut_like_any_other():
    child = Agent("r", provider=FakeLLM(reply("x" * 5000)), journal=MemoryJournal())
    boss = Agent(
        "b",
        provider=FakeLLM(calls(call("ask", {"input": "1"})), reply("ok")),
        tools=[child.as_tool("ask", "Answers.", max_output_chars=100)],
    )
    (ended,) = events_of(await bounded(boss.arun("go")), ToolFinished)
    assert 0 < len(ended.output) < 300


# ---- 4. The recovery scan -----------------------------------------------------------------------


def workers(desk: Desk) -> list[Agent]:
    return [desk.boss(), desk.billing()]


async def test_a_scan_continues_the_caller_once_its_child_no_longer_waits_for_a_person():
    """A person approved the child, whose worker then finished it. Nobody continues the caller: the scan does, and until then it leaves it alone."""
    desk = Desk(reply("The bill is paid."), requires_approval=True)
    child = child_of(await desk.run())
    assert await bounded(scan(desk.journal, workers(desk))) == []
    await bounded(desk.billing().arun(run_id=child, approvals={"p1": True}))
    (done,) = await bounded(scan(desk.journal, workers(desk)))
    assert done.run_id == "boss" and done.ok and len(desk.payments) == 1


async def test_a_scan_does_not_use_up_a_childs_tries_during_an_outage():
    """The child's provider is down. A scan every minute must not spend the child's model attempts: it waits as long for the caller as it does for the child."""
    desk = Desk(OUTAGE)
    await desk.run()
    for _ in range(5):
        assert await bounded(scan(desk.journal, workers(desk), outage_wait=3600)) == []
    assert desk.llm.calls_made == 2
    desk.llm.extend(reply("The bill is paid."))
    done = await bounded(scan(desk.journal, workers(desk), outage_wait=0))
    assert all(result.ok for result in done) and len(desk.payments) == 1
    assert (await desk.again()).ok


def helper_and_boss(*helped: Any, tools: Any = (), asks: Any = None) -> tuple[Agent, Agent]:
    """An agent that only reads, with a journal of its own, and the one that asks it."""
    helper = Agent("helper", provider=FakeLLM(*helped), journal=MemoryJournal())
    ask = call("helper", {"input": "Look it up."}, id="h1")
    boss = Agent(
        "boss",
        provider=FakeLLM(asks or calls(ask), reply("done")),
        tools=[helper.as_tool("helper", "Looks things up."), *tools],
        journal=MemoryJournal(),
    )
    return helper, boss


async def test_a_scan_does_not_set_a_caller_aside_for_an_outage_of_its_child():
    """The child keeps its log in a journal of its own, so the caller's journal shows no progress: each scan asks the child, hears that its provider is still down, and stores nothing new. The process survived each time, so none of those pickups counts, and the scan that finds the provider back finishes the run."""
    _helper, boss = helper_and_boss(OUTAGE, OUTAGE, OUTAGE, OUTAGE, reply("It is 7."))
    assert (await bounded(boss.arun("go", run_id="boss"))).stop_reason is (
        StopReason.PROVIDER_UNAVAILABLE
    )
    for _ in range(3):
        (still,) = await bounded(scan(boss.journal, [boss], outage_wait=0))
        assert still.stop_reason is StopReason.PROVIDER_UNAVAILABLE
    assert await set_aside(boss.journal) == []
    (done,) = await bounded(scan(boss.journal, [boss], outage_wait=0))
    assert done.ok and done.answer == "done"


async def test_a_stop_ends_the_run_although_an_agent_it_runs_still_waits():
    """The model asked an agent and another tool side by side. The agent waits for its provider, and the other tool stops the run. The stop counts at once, as it would in a run that is continued later, instead of a pause for an answer nobody will read."""

    @tool
    async def desk() -> StopRun:
        """Ask the desk."""
        return StopRun("the desk is closed", stop_reason=StopReason.ERROR)

    both = calls(call("helper", {"input": "Look it up."}, id="h1"), call("desk", id="d1"))
    _helper, boss = helper_and_boss(OUTAGE, tools=[desk], asks=both)
    result = await bounded(boss.arun("go", run_id="boss"))
    assert (result.stop_reason, result.finished) == (StopReason.ERROR, True)
    assert "the desk is closed" in str(result.error)


async def test_deploy_check_knows_the_agents_behind_the_tools():
    """The release passes only the boss. The billing agent's open run can go on through it, so it is not stranded; a boss with another billing agent strands both."""
    desk = Desk(OUTAGE)
    await desk.run()
    assert await deploy_check(desk.journal, [desk.boss()]) == []
    desk.settings = {"system": "changed"}
    assert len(await deploy_check(desk.journal, [desk.boss()])) == 1


async def test_a_person_asked_by_hand_is_told_which_run_to_look_at():
    """A caller cut off three times, with nothing done by the agent in between, asks a person, as for any idempotent side effect. (Before the first of the four deaths here it had paid.) The question names the child's run, and once that has ended nobody has to answer it."""

    hangs = [Hangs() for _ in range(4)]
    desk = Desk(*hangs, reply("The bill is paid."))

    async def quick(_seconds: float) -> None:
        return None

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr("meshloop.agent._sleep", quick)
        for hang in hangs:
            await killed(desk.run(), hang)
        asks = await desk.again()
    assert asks.stop_reason is StopReason.OUTCOME_UNKNOWN
    (asked,) = events_of(asks, OutcomeRequested)
    (started, *_) = events_of(asks, ToolStarted)
    assert f"as run {started.idempotency_key}" in (asked.note or "")
    assert (await bounded(desk.billing().arun(run_id=started.idempotency_key))).ok
    assert (await desk.again()).ok and len(desk.payments) == 1


# ---- An agent whose process dies again and again -----------------------------------------------

GETS_FURTHER = (
    "an agent run as a tool that gets something done between two deaths of its process is started "
    "again however often they come, and a person is asked once 3 starts in a row got nothing done"
)
ENDED_SINCE = (
    "a run that asks a person only what agents of it did goes on with a later scan once the runs of "
    "those agents have ended, and one that asks about any other call too waits for the answer"
)


class ManyBills:
    """The model of a billing agent with ``bills`` bills to pay, one after another. ``hangs`` is asked
    in the place of the reply after each payment that ``stops`` names."""

    def __init__(self, bills: int, *stops: int) -> None:
        self.bills, self.stops, self.hangs = bills, list(stops), Hangs()

    async def complete(self, request: ModelRequest) -> ModelResponse:
        paid = sum(message.role == "tool" for message in request.messages)
        if paid in self.stops:
            self.stops.remove(paid)
            return await self.hangs(request)
        if paid < self.bills:
            return calls(call("pay", {"bill": f"b{paid}"}, id=f"p{paid}"), cost_usd=0.0)
        return reply("The bill is paid.", cost_usd=0.0)


async def die_in(desk: Desk, drive: Callable[[], Awaitable[Any]]) -> None:
    """Drive the runs of ``desk`` until its billing model hangs, and let the process die there."""
    desk.llm.hangs = Hangs()
    await killed(drive(), desk.llm.hangs)


async def killed_in(desk: Desk, drive: Awaitable[Any], hangs: Hangs) -> None:
    """``killed``, and what the scan still wrote as it was stopped is gone: a process that is killed
    takes no pickup back."""
    task = asyncio.ensure_future(drive)
    await bounded(hangs.reached.wait())
    journals = [j for j in (desk.journal, desk.own_journal) if isinstance(j, MemoryJournal)]
    kept = [{run_id: list(log) for run_id, log in journal._runs.items()} for journal in journals]
    task.cancel()
    await asyncio.gather(task, return_exceptions=True)
    for journal, logs in zip(journals, kept, strict=True):
        journal._runs = logs
    _costs._runs.clear()
    _costs._waiting.clear()


def driver(desk: Desk, by: str) -> Callable[[], Awaitable[Any]]:
    if by == "an arun":
        return lambda: desk.boss().arun(run_id="boss")
    agents = [desk.boss()] if desk.own_journal is not desk.journal else workers(desk)
    return lambda: scan(desk.journal, agents, outage_wait=0)


@pytest.mark.proof(GETS_FURTHER)
@pytest.mark.parametrize("own", [False, True], ids=["one journal", "a journal of its own"])
@pytest.mark.parametrize("by", ["an arun", "a scan"])
async def test_an_agent_that_gets_further_each_time_is_never_given_up_on(by, own):
    """Seven deploys, each once the agent had paid one more bill. After the third the run asked a
    person what the agent had done, though nothing was wrong with it."""
    desk = Desk(own_journal=MemoryJournal() if own else None)
    desk.llm = ManyBills(7, *range(1, 8))
    await die_in(desk, desk.run)
    for _ in range(6):
        await die_in(desk, driver(desk, by))
    await bounded(driver(desk, by)())
    done = await desk.boss().aget("boss")
    assert done.ok and not events_of(done, OutcomeRequested)
    assert len(events_of(done, ToolStarted)) == 8 and len(desk.payments) == 7
    assert (await areplay(desk.boss(), list(desk.journal._runs["boss"]))).ok


@pytest.mark.proof(GETS_FURTHER)
@pytest.mark.parametrize("paid", [0, 1, 2])
async def test_an_agent_that_gets_no_further_is_a_question_after_three_starts(paid):
    """The agent paid ``paid`` bills, one between each two deaths, and then its process died three
    times at the same place. Those three starts count, and no other does."""
    desk = Desk()
    desk.llm = ManyBills(3, *range(1, paid + 1), paid, paid, paid)
    await die_in(desk, desk.run)
    for _ in range(paid + 2):
        await die_in(desk, driver(desk, "an arun"))
    asks = await desk.again()
    assert asks.stop_reason is StopReason.OUTCOME_UNKNOWN and len(desk.payments) == paid
    starts = len(events_of(asks, ToolStarted))
    assert starts == paid + 3
    assert f"started {starts} times and cut off each time" in str(asks.error)
    assert "got nothing done in the last 3" in str(asks.error)
    assert "another try will not help" not in str(asks.error)
    assert (await areplay(desk.boss(), list(desk.journal._runs["boss"]))).ok


@pytest.mark.proof(GETS_FURTHER)
@pytest.mark.parametrize("own", [False, True], ids=["one journal", "a journal of its own"])
@pytest.mark.parametrize("paid", [0, 1, 2])
async def test_a_scan_asks_a_person_too_before_it_sets_the_run_aside(paid, own):
    """Nobody but scans goes on with the run. Once its agent had got something done, the three starts
    that came to nothing were three pickups too: the run was set aside, open and with no stop reason,
    and nobody was asked."""
    desk = Desk(own_journal=MemoryJournal() if own else None)
    desk.llm = ManyBills(3, *range(1, paid + 1), paid, paid, paid)
    await die_in(desk, desk.run)
    for _ in range(paid + 2):
        desk.llm.hangs = Hangs()
        await killed_in(desk, driver(desk, "a scan")(), desk.llm.hangs)
    boss = [desk.boss()]  # so the agent's own run waits here
    await bounded(scan(desk.journal, boss, outage_wait=0))
    asks = await desk.boss().aget("boss")
    assert asks.stop_reason is StopReason.OUTCOME_UNKNOWN and len(desk.payments) == paid
    assert "got nothing done in the last 3" in str(asks.error)
    assert "boss" not in [run.run_id for run in await set_aside(desk.journal)]
    assert await scan(desk.journal, boss, outage_wait=0) == []  # it asks once


@pytest.mark.proof(GETS_FURTHER)
async def test_a_run_that_kills_its_process_as_it_asks_is_set_aside_after_one_more_pickup():
    """What it reads to ask can be what kills the process. So it may try that once."""
    desk = Desk()
    desk.llm = ManyBills(3, 1, 1, 1, 1)
    await die_in(desk, desk.run)
    for _ in range(3):
        desk.llm.hangs = Hangs()
        await killed_in(desk, driver(desk, "a scan")(), desk.llm.hangs)
    looks = Hangs()

    async def look(self: AgentTool, ctx: ToolContext) -> None:
        await looks(ModelRequest(model="m", messages=()))

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(AgentTool, "look", look)
        await killed_in(desk, scan(desk.journal, [desk.boss()], outage_wait=0), looks)
    assert await scan(desk.journal, [desk.boss()], outage_wait=0) == []
    assert "boss" in [run.run_id for run in await set_aside(desk.journal)]


@pytest.mark.proof(GETS_FURTHER)
async def test_what_an_agent_two_levels_down_gets_done_counts_too():
    """The agent in the middle only waits for its own agent, so its log does not grow."""
    desk = Desk()
    desk.llm = ManyBills(5, *range(1, 6))

    def top() -> Agent:
        ask = calls(call("middle", {"input": "Pay all."}, id="m1"), cost_usd=0.0)
        own = calls(call("billing", {"input": "Pay all."}, id="b1"), cost_usd=0.0)
        script = asked.setdefault("middle", FakeLLM(own, reply("All paid.", cost_usd=0.0)))
        middle = Agent(
            "middle",
            provider=script,
            tools=[desk.billing().as_tool("billing", "Pays bills.")],
            journal=desk.journal,
        )
        model = asked.setdefault("top", FakeLLM(ask, reply("done", cost_usd=0.0)))
        tools = [middle.as_tool("middle", "Has bills paid.")]
        return Agent("top", provider=model, tools=tools, journal=desk.journal)

    asked: dict[str, FakeLLM] = {}
    await die_in(desk, lambda: top().arun("Pay.", run_id="top"))
    for _ in range(4):
        await die_in(desk, lambda: scan(desk.journal, [top()], outage_wait=0))
    (done,) = await bounded(scan(desk.journal, [top()], outage_wait=0))
    assert done.ok and len(desk.payments) == 5
    for run_id in desk.journal._runs:
        assert not [r for r in desk.journal._runs[run_id] if r.event.type == "outcome_requested"]


@pytest.mark.proof(GETS_FURTHER)
@pytest.mark.parametrize("why", ["no times", "a clock that was ahead", "a log nobody can read"])
async def test_every_start_counts_when_nobody_can_say_what_came_of_it(why):
    desk = Desk()
    desk.llm = ManyBills(1, 1)
    await die_in(desk, desk.run)
    (child,) = [run_id for run_id in desk.journal._runs if run_id != "boss"]
    records = desk.journal._runs[child]
    started = next(r.at for r in desk.journal._runs["boss"] if r.event.type == "tool_started")
    billing = desk.boss().toolbox.get("billing")
    assert await billing.in_vain(child, [started - 9, started]) == 0
    assert await billing.in_vain(child, [started - 9, started, time.time(), None]) == 2
    if why == "a log nobody can read":
        billing = Desk(own_journal=Unreadable()).boss().toolbox.get("billing")
    else:
        at = None if why == "no times" else time.time() + 3600
        desk.journal._runs[child] = [r.model_copy(update={"at": at}) for r in records]
    assert await billing.in_vain(child, [started - 9, started]) == 2


class Unreadable(MemoryJournal):
    async def load(self, run_id: str) -> list[Record]:
        raise StorageError("the disk does not answer")


async def asked_about_the_agent(desk: Desk) -> str:
    """Three processes die in the same call to the billing model, so the caller asks a person about
    the agent. Returns the id of the agent's run."""
    await die_in(desk, desk.run)
    for _ in range(2):
        await die_in(desk, driver(desk, "an arun"))
    asks = await desk.again()
    assert asks.stop_reason is StopReason.OUTCOME_UNKNOWN
    return events_of(asks, ToolStarted)[0].idempotency_key


@pytest.mark.proof(ENDED_SINCE)
@pytest.mark.parametrize("own", [False, True], ids=["one journal", "a journal of its own"])
async def test_a_scan_goes_on_with_a_caller_that_only_asked_about_an_agent_that_has_ended(own):
    """Scans finished the agent and never its caller, though a plain ``arun`` of the caller read the
    agent's result and ended with an answer. Until the agent has ended the caller is left alone."""
    desk = Desk(own_journal=MemoryJournal() if own else None)
    desk.llm = ManyBills(1, 0, 0, 0)
    child = await asked_about_the_agent(desk)
    before = list(desk.journal._runs["boss"])
    if own:  # its runs are found by a scan of that journal
        assert await bounded(scan(desk.journal, [desk.boss()], outage_wait=0)) == []
        (went_on,) = await bounded(scan(desk.own_journal, [desk.billing()], outage_wait=0))
    else:
        (went_on,) = await bounded(scan(desk.journal, workers(desk), outage_wait=0))
    assert went_on.run_id == child and went_on.ok
    assert desk.journal._runs["boss"] == before
    agents = [desk.boss()] if own else workers(desk)
    (done,) = await bounded(scan(desk.journal, agents, outage_wait=0))
    assert done.run_id == "boss" and done.ok and len(desk.payments) == 1
    assert await bounded(scan(desk.journal, agents, outage_wait=0)) == []


@pytest.mark.proof(ENDED_SINCE)
async def test_a_caller_that_asks_about_another_call_too_still_waits_for_a_person():
    """The agent and a letter were at work side by side when the process died. Then the run was
    cancelled while another process held the agent's run, so a person is asked about both. The agent's
    log says what it did. Nobody knows whether the letter left, so no scan goes on, however often."""
    desk, sent = Desk(), list[str]()
    desk.llm = ManyBills(1, 0)
    letter_to_ada = call("letter", {"to": "ada"}, id="l1")
    both = calls(letter_to_ada, call("billing", {"input": "Pay."}, id="ask1"))

    @tool(side_effect=True)
    async def letter(to: str) -> str:
        """Send a letter."""
        sent.append(to)
        await asyncio.sleep(3600)
        return "sent"

    def boss() -> Agent:
        tools = [letter, desk.billing().as_tool("billing", "Pays bills.")]
        settings = {"sequential_side_effects": False, "journal": desk.journal}
        return Agent("boss", provider=FakeLLM(both), tools=tools, **settings)

    await die_in(desk, lambda: boss().arun("Go.", run_id="boss"))
    child = next(run_id for run_id in desk.journal._runs if run_id != "boss")
    async with desk.journal.lease(child):
        asks = await bounded(boss().arun(run_id="boss", cancel=cancelled()))
    assert [c.id for c in asks.unknown_outcomes] == ["l1", "ask1"]
    before = list(desk.journal._runs["boss"])
    for _ in range(3):
        await bounded(scan(desk.journal, [boss(), desk.billing()], outage_wait=0))
    assert (await desk.billing().aget(child)).stop_reason is StopReason.CANCELLED
    assert desk.journal._runs["boss"] == before
    ended = await bounded(boss().arun(run_id="boss", outcomes={"l1": "It was sent."}))
    assert ended.stop_reason is StopReason.CANCELLED and sent == ["ada"] and not desk.payments


@pytest.mark.proof(ENDED_SINCE)
async def test_a_caller_goes_on_when_its_agent_only_asked_about_an_agent_of_its_own():
    """Three levels. The one in the middle asks a person about the lowest, which has ended since. The
    top one waits for the middle one, and a scan took that for a wait for a person."""
    desk = Desk()
    desk.llm = ManyBills(1, 0, 0, 0)
    model = FakeLLM(calls(call("boss", {"input": "Pay."}, id="t1")), reply("done"))

    def top() -> Agent:
        tools = [desk.boss().as_tool("boss", "Has a bill paid.")]
        return Agent("top", provider=model, tools=tools, journal=desk.journal)

    def drive() -> Awaitable[Any]:
        return top().arun(run_id="top")

    await die_in(desk, lambda: top().arun("Go.", run_id="top"))
    for _ in range(2):
        await die_in(desk, drive)
    asks = await bounded(drive())
    assert asks.stop_reason is StopReason.OUTCOME_UNKNOWN and child_of(asks)
    for _ in range(2):  # the first one ends the lowest agent
        await bounded(scan(desk.journal, [top(), *workers(desk)], outage_wait=0))
    assert (await top().aget("top")).ok and len(desk.payments) == 1


@pytest.mark.proof(ENDED_SINCE)
async def test_a_caller_whose_agent_has_ended_is_set_aside_when_it_kills_its_scans():
    """Reading the agent's result kills the process, each time. The pickups count, as for any other
    run, so the scans stop with it."""
    desk = Desk()
    desk.llm = ManyBills(1, 0, 0, 0)
    await asked_about_the_agent(desk)
    await bounded(scan(desk.journal, workers(desk), outage_wait=0))
    tries = 0

    class Kills(Hooks):
        async def on_tool_result(self, call: Any, output: str, ctx: ToolContext) -> str:
            nonlocal tries
            tries += 1
            reached.set()
            await asyncio.sleep(3600)
            return output

    for _ in range(5):
        reached = asyncio.Event()
        agents = [desk.boss(hooks=[Kills()]), desk.billing()]
        scanning = asyncio.create_task(scan(desk.journal, agents, outage_wait=0))
        dying = asyncio.create_task(reached.wait())
        await bounded(asyncio.wait({scanning, dying}, return_when=asyncio.FIRST_COMPLETED))
        dying.cancel()
        if scanning.done():
            break
        kept = {run_id: list(log) for run_id, log in desk.journal._runs.items()}
        scanning.cancel()
        await asyncio.gather(scanning, return_exceptions=True)
        desk.journal._runs = kept  # a dead process takes no pickup back
        _costs._runs.clear()
        _costs._waiting.clear()
    assert tries == 3
    assert [run.run_id for run in await set_aside(desk.journal)] == ["boss"]


DEPLOYS = """
import asyncio, os, signal, sys
from pathlib import Path
from tests.sdk.test_agent_as_tool import *

def dies(run_id, record):
    if run_id != "boss" and record.event.type == "tool_finished":
        os.kill(os.getpid(), signal.SIGKILL)

desk = desk_in(Path(sys.argv[1]), "", None)
desk.llm = ManyBills(5)
desk.settings["on_event"] = dies
start = desk.boss().arun("Pay my bills.", run_id="boss")
asyncio.run(start if sys.argv[2] == "start" else scan(desk.journal, workers(desk), outage_wait=0))
"""


@pytest.mark.proof(GETS_FURTHER)
@pytest.mark.skipif(sys.platform == "win32", reason="no SIGKILL there")
async def test_a_worker_that_is_killed_after_each_payment_leaves_a_run_that_scans_finish(tmp_path):
    """Five processes, each killed (SIGKILL) right after the agent's log holds one more payment. The
    fourth start asked a person, and from then on no scan went on with the run."""
    for n in range(5):
        worker = process(DEPLOYS, str(tmp_path), "scan" if n else "start")
        assert await asyncio.to_thread(worker.wait, 60) == -signal.SIGKILL
    desk = desk_in(tmp_path, "", None)
    desk.llm = ManyBills(5)
    (done,) = await bounded(scan(desk.journal, workers(desk), outage_wait=0), 60)
    assert done.run_id == "boss" and done.ok and not events_of(done, OutcomeRequested)
    assert (tmp_path / "payments").read_text() == "b0\nb1\nb2\nb3\nb4\n"
