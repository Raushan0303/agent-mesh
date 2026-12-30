"""A cancel that comes while a step works is written to the run's log at once. The step goes on to
its end, which can take long, and a process that dies meanwhile leaves nothing but the log: whoever
goes on with the run must read there that it was told to stop."""

import asyncio
import logging
import os
import signal
import subprocess
import sys
import threading
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any, TypeVar

import pytest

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
from meshloop.events import CancelRequested, Event, Record
from meshloop.journal_sqlite import SqliteJournal
from meshloop.recovery import scan
from meshloop.testing import FakeLLM, call, calls, reply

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


@pytest.mark.proof(IN_THE_LOG)
async def test_a_cancel_from_another_thread_is_seen_too():
    """``asyncio.Event`` is for one thread. Set from a signal handler or another thread, it wakes
    nobody, so the run also looks at it, once a second."""
    gate, journal, cancel = Gate(), Books(), asyncio.Event()
    running = asyncio.create_task(reading(gate, journal, []).arun("go", run_id="r", cancel=cancel))
    await bounded(gate.reached.wait())
    threading.Thread(target=lambda: setattr(cancel, "_value", True)).start()  # set() may wake it
    await until(lambda: "cancel_requested" in journal.types("r"))
    gate.open.set()
    assert (await bounded(running)).stop_reason is StopReason.CANCELLED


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
