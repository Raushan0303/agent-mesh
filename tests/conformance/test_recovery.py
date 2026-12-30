"""``meshloop.recovery``: after a crash every open run is continued once, and a deploy says
beforehand which runs it would strand.

A crash is a log that stops in the middle, so most tests here run an agent to its end on a
journal in memory and store only the first records of its log in the journal under test: exactly
what a process that was killed after that write leaves. One test kills a real process.

The tests that take ``open_journal`` run on the JSON lines and SQLite journals here, and on
PostgresJournal in test_conformance_postgres.py.
"""

from __future__ import annotations

import asyncio
import contextlib
import functools
import logging
import os
import sys
import time
from collections.abc import AsyncIterator, Awaitable, Callable, Sequence
from pathlib import Path
from typing import Any, get_args

import pytest

from meshloop import (
    Agent,
    ConfigError,
    Hooks,
    JsonlJournal,
    LogError,
    MemoryJournal,
    ModelRequest,
    ModelResponse,
    Price,
    ProviderError,
    RunBusyError,
    RunLimits,
    StopReason,
    StorageError,
    ToolCall,
    ToolContext,
    _costs,
    tool,
)
from meshloop.agent import MODEL_ATTEMPTS, _Run
from meshloop.events import (
    CancelRequested,
    CompactionRequested,
    Event,
    LimitsRaised,
    ModelFailed,
    ModelRequested,
    ModelResponded,
    OutcomeRequested,
    Record,
    RunFinished,
    RunPaused,
    RunPickedUp,
    RunStarted,
    ToolFinished,
    ToolSpent,
    ToolStarted,
)
from meshloop.journal import LeasingJournal, same_store
from meshloop.journal_sqlite import SqliteJournal
from meshloop.recovery import (
    PICKUP_LIMIT,
    SetAside,
    _continue,
    _Pickup,
    deploy_check,
    scan,
    set_aside,
    try_again,
)
from meshloop.state import RunState, is_progress
from meshloop.testing import call, calls, reply
from meshloop.tools import idempotency_key
from meshloop.verify import Verdict

pytestmark = pytest.mark.asyncio

ROOT = Path(__file__).resolve().parents[2]
CLAIM = "after a crash, one scan continues every open run once, and two scans never drive one twice"
sent: list[str] = []  # every email that left, by its run's input


@pytest.fixture(autouse=True)
def _nothing_sent_yet() -> None:
    sent.clear()


@pytest.fixture(params=["jsonl", "sqlite"])
def open_journal(request, tmp_path) -> Callable[[], LeasingJournal]:
    """Opens the test's store, each time as another worker would."""
    if request.param == "jsonl":
        return lambda: JsonlJournal(tmp_path / "runs", full_fsync=False)
    return lambda: SqliteJournal(tmp_path / "runs.db", full_fsync=False)


@tool(side_effect=True)
async def email(to: str) -> str:
    """Send an email."""
    await asyncio.sleep(0.01)  # long enough for another scan to come by
    sent.append(to)
    return f"sent to {to}"


@tool(requires_approval=True)
def refund(to: str) -> str:
    """Give money back."""
    return f"refunded {to}"


class Model:
    """Asks for one call, named by the run's input ("email ada"), then answers. It reads all it
    knows from the messages, so any number of runs can share it."""

    def __init__(self) -> None:
        self.asked: list[str] = []  # the input of each request

    async def complete(self, request: ModelRequest) -> ModelResponse:
        task = next(m.content for m in request.messages if m.role == "user")
        assert isinstance(task, str)
        self.asked.append(task)
        if any(m.role == "tool" for m in request.messages):
            return reply(f"did: {task}")
        name, _, to = task.partition(" ")
        return calls(call(name, {"to": to}, id="c1"))


HANG_S = 30.0  # nothing here takes long; a wait this long means that it never comes


def make_agent(journal: LeasingJournal | None = None, system: str = "v1", **options) -> Agent:
    options = {"provider": Model(), **options}
    return Agent("m", tools=[email, refund], system=system, journal=journal, **options)


# How many records of a run are in its log when the process dies.
ASKED = 2  # run_started, model_requested: the reply never came
ANSWERED = 3  # the reply is stored, the call it asks for has not started
STARTED = 4  # the email was started, and no result is stored
RETURNED = 5  # its result is stored


async def crashed(
    journal: LeasingJournal, run_id: str, task: str, keep: int, system: str = "v1"
) -> None:
    """Leave the log of a run whose process died after its ``keep``-th record."""
    memory = MemoryJournal()
    await make_agent(memory, system).arun(task, run_id=run_id)
    records = await memory.load(run_id)
    assert len(records) > keep
    for record in records[:keep]:
        await journal.append(run_id, record)
    sent.clear()  # what the whole run sent, to make the log


@pytest.mark.proof(CLAIM)
async def test_a_scan_continues_each_open_run_once_wherever_it_was_cut_off(open_journal):
    """The side effect that had started is the exception that proves the rule: nobody knows
    whether that email left, so the run pauses for a person instead of sending it again."""
    before = open_journal()
    await crashed(before, "a-asked", "email ada", ASKED)
    await crashed(before, "b-answered", "email bob", ANSWERED)
    await crashed(before, "c-started", "email cyd", STARTED)
    await crashed(before, "d-returned", "email dan", RETURNED)
    await make_agent(before).arun("email eve", run_id="e-ended")
    sent.clear()

    journal = open_journal()
    model = Model()
    results = await scan(journal, [make_agent(journal, provider=model)])
    assert [(r.run_id, r.stop_reason) for r in results] == [
        ("a-asked", StopReason.ANSWER),
        ("b-answered", StopReason.ANSWER),
        ("c-started", StopReason.OUTCOME_UNKNOWN),
        ("d-returned", StopReason.ANSWER),
    ]
    assert sorted(sent) == ["ada", "bob"]
    assert "email eve" not in model.asked
    # The next scan finds nothing to do: the one run still open waits for a person.
    journal = open_journal()
    assert await scan(journal, [make_agent(journal)]) == []
    assert await journal.unfinished(paused=True) == ["c-started"]
    assert sorted(sent) == ["ada", "bob"]


@pytest.mark.proof(CLAIM)
async def test_scans_at_the_same_moment_never_drive_one_run_twice(open_journal):
    """Three workers restart together. Each run's lease lets one of them in."""
    names = [f"n{number}" for number in range(6)]
    for name in names:
        await crashed(open_journal(), f"run-{name}", f"email {name}", ANSWERED)
    journals = [open_journal() for _ in range(3)]
    await asyncio.gather(*(scan(journal, [make_agent(journal)]) for journal in journals))
    assert sorted(sent) == names
    for name in names:
        log = await open_journal().load(f"run-{name}")
        assert [r.event.type for r in log].count("tool_started") == 1
        assert log[-1].event.type == "run_finished"


KILLED = """
import asyncio, sys
from pathlib import Path
from tests.conformance.test_recovery import *

class Slow(Model):
    async def complete(self, request):
        answer = await super().complete(request)
        if len(self.asked) == 3:  # every run has asked: say so, and never answer
            print("working", flush=True)
        await asyncio.sleep(3600)
        return answer

async def main(kind, folder):
    journal = JsonlJournal(folder) if kind == "jsonl" else SqliteJournal(folder / "runs.db")
    agent = make_agent(journal, provider=Slow())
    await asyncio.gather(*(agent.arun(f"email n{n}", run_id=f"run-{n}") for n in range(3)))

asyncio.run(main(sys.argv[1], Path(sys.argv[2])))
"""


@pytest.mark.skipif(sys.platform == "win32", reason="a killed worker's lease ends with it on POSIX")
@pytest.mark.parametrize("kind", ["jsonl", "sqlite"])
async def test_the_runs_of_a_killed_worker_are_continued_by_the_next_one(kind, tmp_path):
    """A worker that drives three runs is killed with SIGKILL; the next one starts and scans."""
    environment = {**os.environ, "PYTHONPATH": os.pathsep.join([str(ROOT / "src"), str(ROOT)])}
    worker = await asyncio.create_subprocess_exec(
        *(sys.executable, "-c", KILLED, kind, str(tmp_path)),
        cwd=ROOT,
        env=environment,
        stdout=asyncio.subprocess.PIPE,
    )
    assert worker.stdout is not None
    try:
        assert await worker.stdout.readline() == b"working\n"
    finally:
        worker.kill()
        await worker.wait()
    journal = JsonlJournal(tmp_path) if kind == "jsonl" else SqliteJournal(tmp_path / "runs.db")
    assert await journal.unfinished() == ["run-0", "run-1", "run-2"]
    results = await scan(journal, [make_agent(journal)])
    assert [result.answer for result in results] == [f"did: email n{n}" for n in range(3)]
    assert sorted(sent) == ["n0", "n1", "n2"]


@pytest.mark.skipif(sys.platform == "win32", reason="a killed worker's lease ends with it on POSIX")
async def test_the_example_kills_a_worker_and_continues_its_runs():
    """examples/recovery.py, as a reader runs it."""
    example = await asyncio.create_subprocess_exec(
        *(sys.executable, str(ROOT / "examples" / "recovery.py")),
        env={**os.environ, "PYTHONPATH": str(ROOT / "src")},
        stdout=asyncio.subprocess.PIPE,
    )
    said = (await example.communicate())[0].decode()
    assert example.returncode == 0
    for who in ("ada", "bob", "cyd"):
        assert said.count(f"email sent to {who}") == 1
        assert f"run-{who}: answer, 'done: send_email {who}'" in said
    assert "the release would strand: ['run-refund']" in said
    assert "with the old agent beside it: []" in said


async def test_a_run_that_another_worker_drives_is_left_alone(open_journal, caplog):
    """It looks open, but its driver is alive: that is no problem, so nothing is logged."""
    await crashed(open_journal(), "run-1", "email ada", ANSWERED)
    journal = open_journal()
    async with open_journal().lease("run-1"):
        with caplog.at_level(logging.WARNING, logger="meshloop.recovery"):
            assert await scan(journal, [make_agent(journal)]) == []
    assert (sent, caplog.records) == ([], [])
    assert len(await scan(journal, [make_agent(journal)])) == 1


async def test_a_run_that_waits_for_a_person_is_left_alone_whatever_its_last_record_is(
    open_journal,
):
    """Two refunds wait. One is decided, and the worker dies before the other is: the last
    record is a decision, and the run still waits. Neither goes on without an answer."""
    journal = open_journal()

    class Both(Model):
        async def complete(self, request: ModelRequest) -> ModelResponse:
            return calls(call("refund", {"to": "a"}, id="c1"), call("refund", {"to": "b"}, id="c2"))

    agent = make_agent(journal, provider=Both())
    paused = await agent.arun("refund both", run_id="run-1")
    assert paused.stop_reason is StopReason.NEEDS_APPROVAL
    partly = await agent.arun(run_id="run-1", approvals={"c1": True})
    assert [c.id for c in partly.pending_approvals] == ["c2"]
    length = len(await journal.load("run-1"))
    assert await scan(journal, [agent]) == []
    assert len(await journal.load("run-1")) == length


async def test_each_run_goes_to_the_agent_it_was_started_with(open_journal, caplog):
    """After a release, runs of the old prompt are finished by an agent with the old prompt.
    A run that no agent here can continue is named, and stays."""
    before = open_journal()
    for system in ("v1", "v2", "v3"):
        await crashed(before, f"run-{system}", f"email {system}", ASKED, system)
    journal = open_journal()
    agents = {system: make_agent(journal, system, provider=Model()) for system in ("v1", "v2")}
    with caplog.at_level(logging.WARNING, logger="meshloop.recovery"):
        results = await scan(journal, list(agents.values()))
    assert [result.run_id for result in results] == ["run-v1", "run-v2"]
    assert {system: set(agent.provider.asked) for system, agent in agents.items()} == {
        "v1": {"email v1"},
        "v2": {"email v2"},
    }
    (warning,) = caplog.records
    assert "'run-v3'" in warning.getMessage() and "deploy_check" in warning.getMessage()
    assert await journal.unfinished() == ["run-v3"]


async def test_one_run_that_fails_never_stops_the_others(open_journal, caplog):
    """A full disk, or a bug in the application's own code: the run stays as it was for the next
    scan, and a secret in the error's URL is not logged."""
    for name in ("a", "b", "c", "d"):
        await crashed(open_journal(), f"run-{name}", f"email {name}", ANSWERED)
    journal = open_journal()
    append = journal.append

    async def full(run_id: str, record: Record) -> None:
        if run_id == "run-b":
            raise StorageError("could not write to https://user:hunter2@db.example/x?key=hunter2")
        if run_id == "run-c":
            raise RuntimeError("a bug")
        await append(run_id, record)

    journal.append = full  # type: ignore[method-assign]
    with caplog.at_level(logging.WARNING, logger="meshloop.recovery"):
        results = await scan(journal, [make_agent(journal)], at_once=1)
    assert [result.run_id for result in results] == ["run-a", "run-d"]
    assert "'run-b' was not continued" in caplog.text
    assert "'run-c' was not continued" in caplog.text
    assert "hunter2" not in caplog.text
    # Who watches meshloop.recovery sees both.
    failures = [r for r in caplog.records if "was not continued" in r.getMessage()]
    assert [(r.name, r.levelname) for r in failures] == [("meshloop.recovery", "WARNING")] * 2
    assert await open_journal().unfinished() == ["run-b", "run-c"]


# ---- a run that kills its process ----------------------------------------------------------------

POISON = (
    "a run that kills its process stops the recovery of no other run, and is set aside after 3 "
    "pickups in a row with nothing done"
)

DONE_COUNTS = (
    "only something done starts the count of a run's pickups again, in the run or in an agent it "
    "runs: not that a call starts, and not what it costs"
)

DEADLY = """
import asyncio, os, signal, sys
from pathlib import Path
from tests.conformance.test_recovery import *

@tool
async def parse(to: str) -> str:
    \"\"\"Read a file, with a library that crashes on one of them.\"\"\"
    with open(Path(sys.argv[2]) / "parsed", "a") as book:
        book.write(to + "\\n")
    if to == "bad":
        os.kill(os.getpid(), signal.SIGKILL)  # as the out-of-memory killer does
    await asyncio.sleep(0.05)  # still at work when a tool beside it kills the process
    return "read"

async def main(kind, folder, at_once):
    journal = JsonlJournal(folder) if kind == "jsonl" else SqliteJournal(folder / "runs.db")
    agent = Agent("m", provider=Model(), tools=[parse], journal=journal)
    for result in await scan(journal, [agent], at_once=at_once):
        print(result.run_id, flush=True)

asyncio.run(main(sys.argv[1], Path(sys.argv[2]), int(sys.argv[3])))
"""


@tool
async def parse(to: str) -> str:
    """Read a file, with a library that crashes on one of them."""
    return "read"


@pytest.mark.proof(POISON)
@pytest.mark.skipif(sys.platform == "win32", reason="a killed worker's lease ends with it on POSIX")
@pytest.mark.parametrize("at_once", [1, 4])
@pytest.mark.parametrize("kind", ["jsonl", "sqlite"])
async def test_a_run_that_kills_its_process_does_not_stop_the_others(
    kind, at_once, tmp_path, caplog
):
    """Four runs were cut off in a plain tool, which leaves no tool_started. In one of them the
    tool kills the process with SIGKILL, every time, and that run sorts first. Before, every scan
    died and no run was ever finished. Now a worker restarted after each death finishes the
    healthy ones, stops dying, and names the bad one, which goes on once its tool is mended."""

    def journal() -> LeasingJournal:
        if kind == "jsonl":
            return JsonlJournal(tmp_path)
        return SqliteJournal(tmp_path / "runs.db")

    names = {"a-bad": "bad", "b": "one", "c": "two", "d": "three"}
    for run_id, name in names.items():
        memory = MemoryJournal()
        agent = Agent("m", provider=Model(), tools=[parse], journal=memory)
        await agent.arun(f"parse {name}", run_id=run_id)
        for record in (await memory.load(run_id))[:ANSWERED]:
            await journal().append(run_id, record)

    environment = {**os.environ, "PYTHONPATH": os.pathsep.join([str(ROOT / "src"), str(ROOT)])}
    deaths = 0
    while deaths <= 2 * PICKUP_LIMIT:
        worker = await asyncio.create_subprocess_exec(
            *(sys.executable, "-c", DEADLY, kind, str(tmp_path), str(at_once)),
            cwd=ROOT,
            env=environment,
            stderr=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.DEVNULL,
        )
        if await worker.wait() == 0:
            break
        assert worker.returncode == -9
        deaths += 1
    assert deaths == PICKUP_LIMIT
    assert await journal().unfinished() == ["a-bad"]
    parsed = (tmp_path / "parsed").read_text().splitlines()
    assert parsed.count("bad") == PICKUP_LIMIT
    assert {parsed.count(name) for name in ("one", "two", "three")} <= {1, 2}  # a plain tool

    # It is visible, a scan leaves it alone, and it can be tried again.
    opened = journal()
    (found,) = await set_aside(opened)
    assert (found.run_id, found.pickups) == ("a-bad", PICKUP_LIMIT) and found.last_at is not None
    mended = Agent("m", provider=Model(), tools=[parse], journal=opened)
    with caplog.at_level(logging.WARNING, logger="meshloop.recovery"):
        assert await scan(opened, [mended]) == []
    assert "run 'a-bad' is set aside" in caplog.text and "try_again" in caplog.text
    await try_again(opened, "a-bad")
    assert await set_aside(opened) == []
    (result,) = await scan(opened, [mended])
    assert (result.run_id, result.stop_reason) == ("a-bad", StopReason.ANSWER)


async def picked_up(journal: LeasingJournal, run_id: str, times: int) -> None:
    """Leave the log as ``times`` scans that were killed at once leave it."""
    for _ in range(times):
        records = await journal.load(run_id)
        event = RunPickedUp(
            pickups=RunState.from_events([r.event for r in records]).pickups + 1,
            child_records=0,
            attempt_id=f"scan-{len(records)}",
        )
        await journal.append(run_id, Record(seq=len(records), at=1.0, event=event))


@pytest.mark.proof(POISON)
async def test_the_runs_that_may_be_to_blame_go_on_last_and_alone(open_journal):
    """Fresh runs first, together. Then the others, one at a time: were two of them at work when
    the process died, nobody could say which one had killed it."""
    for name, times in {"a": 2, "b": 0, "c": 1, "d": 0, "e": 1}.items():
        await crashed(open_journal(), name, f"email {name}", ASKED)
        await picked_up(open_journal(), name, times)
    order: list[str] = []
    at_work: list[int] = []
    now = 0
    both = asyncio.Barrier(2)  # the fresh runs meet at their first request, however slow the disk

    class Watched(Model):
        async def complete(self, request: ModelRequest) -> ModelResponse:
            nonlocal now
            now += 1
            answer = await super().complete(request)
            order.append(self.asked[-1])
            if order[-1] in ("email b", "email d") and order.count(order[-1]) == 1:
                async with asyncio.timeout(HANG_S):
                    await both.wait()
            else:
                await asyncio.sleep(0.02)
            at_work.append(now)
            now -= 1
            return answer

    journal = open_journal()
    results = await scan(journal, [make_agent(journal, provider=Watched())])
    assert [result.run_id for result in results] == ["a", "b", "c", "d", "e"]
    assert set(order[:4]) == {"email b", "email d"} and at_work[0] == 2
    assert order[4:] == [f"email {n}" for n in ("c", "c", "e", "e", "a", "a")]
    assert at_work[4:] == [1] * 6


ONE_BY_ONE = (
    "after a crash, the runs that may have caused it go on one after another, each as soon as the "
    "one before has got something done, also when several workers scan at once; and no run is set "
    "aside while a worker drives it"
)


@pytest.mark.proof(ONE_BY_ONE)
@pytest.mark.parametrize("in_a_child", [False, True])
async def test_a_long_run_does_not_hold_up_the_others_that_may_be_to_blame(monkeypatch, in_a_child):
    """One deploy, soon after a scan began, leaves every run it had picked up as one that may have
    killed it. Then one of them that takes hours held up all the others. It is no longer to blame
    once it has got something done, itself or in the agent that it runs."""
    monkeypatch.setattr("meshloop.recovery._LOOK_S", 0.01)
    journal, names = Mortal(), ["a", "b", "c"]
    workers, deploys = Workers(journal), True
    unproven: set[str] = set()  # at work, and nothing done yet in this scan
    others_done, seen = asyncio.Event(), 0

    class Watched(Model):
        async def complete(self, request: ModelRequest) -> ModelResponse:
            nonlocal seen
            task, last = str(request.messages[1].content), request.messages[-1]
            if request.model == "boss":
                if last.role == "tool":
                    return reply("done")
                return calls(call("work", {"input": task}, id="c1"))
            if deploys:
                await workers.die()
            if last.role != "tool":
                assert not unproven, "two at work, and either may be the one that kills"
                unproven.add(task)
                await asyncio.sleep(0.05)  # several looks: the next one must not start yet
                unproven.discard(task)
                return calls(call("email", {"to": task}, id="c1"))
            seen += 1
            if task == "a":
                await others_done.wait()  # it takes hours
            elif seen == len(names):
                others_done.set()
            return reply("done")

    worker = make_agent(journal, provider=Watched())
    agent = worker
    if in_a_child:
        ask = worker.as_tool("work", "Works.")
        agent = Agent("boss", tools=[ask], system="v1", provider=Watched(), journal=journal)
    for name in names:
        await workers.run(lambda name=name: agent.arun(name, run_id=name))
        await picked_up(journal, name, 1)
    deploys = False
    async with asyncio.timeout(HANG_S):
        results = await scan(journal, [agent, worker], at_once=3, outage_wait=0)
    assert [(r.run_id, r.answer) for r in results] == [(name, "done") for name in names]


LONG_STEP = (
    "a healthy run that takes hours over one step holds up the runs that may have caused a crash for "
    "10 seconds, and for 10 minutes, counted once for all of them, those that the next crash would "
    "set aside"
)
ALONE = (
    "a run is set aside only after a crash that no other run of that scan can have caused: beside "
    "another run, the pickup that would do it does not count. The exception is a run that was alone, "
    "and had got nothing done when its time for that was over"
)
FEW_LEFT = (
    "a run whose model has nearly used up its 5 requests goes on alone, before the other runs of a "
    "scan: until its time for that is over, no crash of another run takes its last request, or sets it "
    "aside for those that died, also when they were sent by an agent with a journal of its own"
)


@pytest.mark.proof(LONG_STEP)
@pytest.mark.parametrize("limit, minutes", [(PICKUP_LIMIT, 10), (PICKUP_LIMIT, 0), (None, 10)])
async def test_a_healthy_run_in_a_long_step_does_not_hold_up_the_others_for_long(
    monkeypatch, limit, minutes
):
    """Run z got something done since its last pickup, so it goes on with the first, and its model then
    takes hours over one reply. All runs of the last scan that had not were held up as long as that.
    Run c is on its last pickup, so it waits longer, for z to end. When that takes too long, it goes
    on beside z, with a pickup that does not count."""
    monkeypatch.setattr("meshloop.recovery._LOOK_S", 0.01)
    monkeypatch.setattr("meshloop.recovery._HEAD_START_S", 0.1)
    monkeypatch.setattr("meshloop.recovery._ALONE_S", minutes * 60, raising=False)
    waits = limit is not None and minutes > 0
    journal = MemoryJournal()
    for name, times in {"a": 1, "b": 1, "c": PICKUP_LIMIT - 1, "z": 0}.items():
        await crashed(journal, name, f"email {name}", ASKED)
        await picked_up(journal, name, times)
    order: list[str] = []
    answers, suspects_done = asyncio.Event(), asyncio.Event()

    class Slow(Model):
        async def complete(self, request: ModelRequest) -> ModelResponse:
            name = str(request.messages[1].content)[-1]
            if name not in order:
                order.append(name)
            elif name == ("b" if waits else "c"):  # its second request: it is about to end
                suspects_done.set()
            if name == "z":
                await answers.wait()
            return await super().complete(request)

    scanning = asyncio.create_task(
        scan(journal, [make_agent(journal, provider=Slow())], outage_wait=0, pickup_limit=limit)
    )
    async with asyncio.timeout(HANG_S):
        await suspects_done.wait()
    await asyncio.sleep(0.3)  # many looks later
    assert await journal.unfinished() == (["c", "z"] if waits else ["z"])
    assert order == (["z", "a", "b"] if waits else ["z", "a", "b", "c"])
    answers.set()
    async with asyncio.timeout(HANG_S):
        assert [result.run_id for result in await scanning] == ["a", "b", "c", "z"]
    log = [r.event for r in await journal.load("c")]
    last = [event.pickups for event in log if isinstance(event, RunPickedUp)][-1]
    assert last == (PICKUP_LIMIT if waits or limit is None else PICKUP_LIMIT - 1)


def suspected(
    workers: Workers, kills: dict[str, Callable[[], Awaitable[object]]], slow: dict[str, float]
) -> Agent:
    """The agent of a worker. The runs named in ``kills`` kill it from a tool that only reads, once
    what they wait for there is over. The model of the others takes as long as ``slow`` says."""

    @tool
    async def deadly(to: str) -> str:
        """Read a file, with a library that crashes on it."""
        await kills[to]()
        await workers.die()
        return "never"

    class Asks(Model):
        async def complete(self, request: ModelRequest) -> ModelResponse:
            name = str(request.messages[0].content)
            if name in kills:
                return calls(call("deadly", {"to": name}, id="c1"))
            await asyncio.sleep(slow.get(name, 0.0))
            return reply("fine")

    return Agent("m", provider=Asks(), tools=[deadly], journal=workers.journal)


async def at_once() -> None:
    """What a run waits for that kills its worker right away."""


async def left_open(journal: Mortal, run_id: str, keep: int, pickups: int) -> None:
    """A run of ``suspected`` whose process died after ``keep`` records, and then so many scans of it
    with nothing done."""
    dying = Workers(Mortal())
    agent = suspected(dying, {run_id: at_once}, {})
    await dying.run(lambda: agent.arun(run_id, run_id=run_id))
    for record in (await dying.journal.load(run_id))[:keep]:
        await journal.append(run_id, record)
    await picked_up(journal, run_id, pickups)


@pytest.mark.proof(ALONE)
@pytest.mark.parametrize("beside", [False, True])
async def test_a_run_is_not_set_aside_for_what_a_run_beside_it_did(monkeypatch, beside):
    """Two deploys killed scans that had just picked s up. Then h, which nobody suspects, gets a reply
    and kills the process from its tool. s had started once h had that reply, so the crash was its
    third, and it was set aside. Now it waits for h to end, and when that takes too long (``beside``)
    its pickup does not count. In the end h is set aside, and s is done."""
    monkeypatch.setattr("meshloop.recovery._LOOK_S", 0.01)
    monkeypatch.setattr("meshloop.recovery._HEAD_START_S", 0.05)
    monkeypatch.setattr("meshloop.recovery._ALONE_S", 0.05 if beside else 600.0, raising=False)
    journal = Mortal()
    workers = Workers(journal)
    await left_open(journal, "s", ASKED, PICKUP_LIMIT - 1)
    await left_open(journal, "h", ASKED, 0)

    async def asked() -> int:
        return [r.event.type for r in await journal.load("s")].count("model_requested")

    async def at_work() -> None:
        while beside and await asked() < 2:  # noqa: ASYNC110
            await asyncio.sleep(0)
        if not beside:
            await asyncio.sleep(0.4)  # long enough for s to start, if nothing holds it up

    async def restart(most: int = 1) -> None:
        agent = suspected(workers, {"h": at_work}, {"s": 0.6})
        await workers.run(lambda: scan(journal, [agent], outage_wait=0), most=most)

    async with asyncio.timeout(HANG_S):
        await restart()
    assert workers.deaths == 1 and await set_aside(journal) == []
    assert await asked() == (2 if beside else 1) and await counted(journal, "s") == PICKUP_LIMIT - 1
    async with asyncio.timeout(HANG_S):
        await restart(most=10)
    assert [found.run_id for found in await set_aside(journal)] == ["h"]
    assert await journal.unfinished() == ["h"] and workers.deaths == 1 + PICKUP_LIMIT


@pytest.mark.proof(ALONE)
async def test_a_run_that_kills_beside_a_long_one_is_set_aside_a_crash_later(monkeypatch):
    """A pickup that does not count only puts the end off: the long run gets on between two crashes,
    and once nothing else is at work, the crash is the other one's."""
    monkeypatch.setattr("meshloop.recovery._LOOK_S", 0.01)
    monkeypatch.setattr("meshloop.recovery._HEAD_START_S", 0.05)
    monkeypatch.setattr("meshloop.recovery._ALONE_S", 0.05, raising=False)
    journal = Mortal()
    workers = Workers(journal)
    await left_open(journal, "s", ANSWERED, PICKUP_LIMIT - 1)
    await left_open(journal, "z", ASKED, 0)
    slow = {"z": 3600.0}
    agent = suspected(workers, {"s": at_once}, slow)
    counts = []
    for _ in range(3):
        async with asyncio.timeout(HANG_S):
            await workers.run(lambda: scan(journal, [agent], outage_wait=0))
        counts.append(await counted(journal, "s"))
        slow["z"] = 0.0  # it answers after the first crash
    assert counts == [PICKUP_LIMIT - 1, PICKUP_LIMIT, PICKUP_LIMIT] and workers.deaths == 2
    assert [found.run_id for found in await set_aside(journal)] == ["s"]
    assert await journal.unfinished() == ["s"]


@pytest.mark.proof(ALONE)
async def test_with_a_limit_of_one_pickup_no_two_runs_are_at_work_when_a_crash_counts():
    """Then the first crash sets a run aside, so nobody is above suspicion from the start. All runs
    went on together, and one that kills took the healthy ones with it."""
    journal = Mortal()
    workers = Workers(journal)
    for name, keep in {"a": ASKED, "b": ANSWERED, "c": ASKED}.items():
        await left_open(journal, name, keep, 0)
    agent = suspected(workers, {"b": at_once}, {"a": 0.1, "c": 0.1})
    await workers.run(lambda: scan(journal, [agent], outage_wait=0, pickup_limit=1), most=2)
    assert await journal.unfinished() == ["b"] and workers.deaths == 1


@pytest.mark.proof(ALONE)
async def test_runs_whose_pickups_do_not_count_still_go_on_one_after_another(monkeypatch):
    """With a limit of one pickup such a record says 0, and that was read as something done: every
    run behind it started at once. Run a has got something done, and takes hours over the next step."""
    monkeypatch.setattr("meshloop.recovery._LOOK_S", 0.01)
    monkeypatch.setattr("meshloop.recovery._ALONE_S", 0.05)
    journal = MemoryJournal()
    for name in "abc":
        await crashed(journal, name, f"email {name}", ASKED)
    asked: list[str] = []
    beside, answers = asyncio.Event(), asyncio.Event()

    class Slow(Model):
        async def complete(self, request: ModelRequest) -> ModelResponse:
            name = str(request.messages[1].content)[-1]
            asked.append(name)
            if name == "b":
                beside.set()
            if name != "a" or asked.count("a") > 1:
                await answers.wait()
            return await super().complete(request)

    agent = make_agent(journal, provider=Slow())
    scanning = asyncio.create_task(scan(journal, [agent], outage_wait=0, pickup_limit=1))
    async with asyncio.timeout(HANG_S):
        await beside.wait()
    await asyncio.sleep(0.3)  # many looks later
    assert sorted(asked) == ["a", "a", "b"] and await counted(journal, "b") == 0
    answers.set()
    async with asyncio.timeout(HANG_S):
        assert [result.run_id for result in await scanning] == ["a", "b", "c"]


@pytest.mark.proof(LONG_STEP)
async def test_the_runs_on_their_last_pickup_share_the_time_they_wait_to_be_alone(monkeypatch):
    """Each with 10 minutes of its own, the last of thirty would wait for five hours."""
    monkeypatch.setattr("meshloop.recovery._LOOK_S", 0.01)
    monkeypatch.setattr("meshloop.recovery._HEAD_START_S", 0.05)
    monkeypatch.setattr("meshloop.recovery._ALONE_S", 0.05)
    journal = MemoryJournal()
    for name, times in {"a": PICKUP_LIMIT - 1, "b": PICKUP_LIMIT - 1, "z": 0}.items():
        await crashed(journal, name, f"email {name}", ASKED)
        await picked_up(journal, name, times)
    hours, both = asyncio.Event(), asyncio.Event()

    class Slow(Model):
        async def complete(self, request: ModelRequest) -> ModelResponse:
            name = str(request.messages[1].content)[-1]
            if name == "a":  # what is left of the time is worked out for b after this
                monkeypatch.setattr("meshloop.recovery._ALONE_S", 600.0)
            if name == "b":
                both.set()
            if name == "z":
                await hours.wait()
            return await super().complete(request)

    agent = make_agent(journal, provider=Slow())
    scanning = asyncio.create_task(scan(journal, [agent], outage_wait=0))
    async with asyncio.timeout(HANG_S):
        await both.wait()
        hours.set()
        assert len(await scanning) == 3


@pytest.mark.proof(LONG_STEP)
async def test_a_caller_whose_agent_got_further_is_not_on_its_last_pickup(monkeypatch):
    """Two scans died in its agent with nothing done, and then that agent got a step done before the
    process died. So its count in a row is 0, though its own last record says 2. It was held up as
    one that the next crash would set aside, for as long as a healthy run took over one step."""
    monkeypatch.setattr("meshloop.recovery._LOOK_S", 0.01)
    monkeypatch.setattr("meshloop.recovery._HEAD_START_S", 0.05)
    journal = MemoryJournal()
    hours = asyncio.Event()
    ask = make_agent(journal).as_tool("ask", "Works.")

    class Boss(Model):
        async def complete(self, request: ModelRequest) -> ModelResponse:
            if request.messages[0].content == "wait":
                await hours.wait()
            elif request.messages[-1].role != "tool":
                return calls(call("ask", {"input": "email ada"}, id="c1"))
            return reply("done")

    boss = Agent("boss", provider=Boss(), tools=[ask], journal=journal)
    whole = MemoryJournal()
    asked = make_agent(whole).as_tool("ask", "Works.")
    past = Agent("boss", provider=Boss(), tools=[asked], journal=whole)
    await past.arun("go", run_id="caller")
    sent.clear()
    log = await whole.load("caller")
    for record in log[:STARTED]:  # its agent was started, and has no result
        await journal.append("caller", record)
    await picked_up(journal, "caller", PICKUP_LIMIT - 1)
    child = log[STARTED - 1].event.idempotency_key  # type: ignore[union-attr]
    for record in (await whole.load(child))[:ANSWERED]:
        await journal.append(child, record)
    waiting = asyncio.create_task(boss.arun("wait", run_id="long"))
    await asyncio.sleep(0.01)
    waiting.cancel()
    await asyncio.gather(waiting, return_exceptions=True)

    scanning = asyncio.create_task(scan(journal, [boss, make_agent(journal)], outage_wait=0))
    async with asyncio.timeout(HANG_S):
        while "caller" in await journal.unfinished():  # noqa: ASYNC110
            await asyncio.sleep(0.01)
        hours.set()
        assert [r.run_id for r in await scanning] == ["caller", "long"]
    assert sent == ["ada"]


@pytest.mark.proof(ONE_BY_ONE)
@pytest.mark.parametrize("when", ["before it is read again", "before its lease is taken"])
async def test_a_run_that_another_worker_picked_up_meanwhile_goes_on_with_the_last(when):
    """Three workers scan at the same moment. The first dies in one run, and another it had picked
    up is healthy. The second worker had read both logs before that, so it drove them side by side
    again, and so did the third: the healthy run was set aside with the one that kills."""
    order: list[str] = []

    class AnotherWorker(MemoryJournal):
        """Picks b up, and dies, when this scan has come as far as ``when``."""

        loads = 0

        async def load(self, run_id: str) -> list[Record]:
            if run_id == "b":
                self.loads += 1
                if self.loads == 2 and when == "before it is read again":
                    await self.die()
            return await super().load(run_id)

        def lease(self, run_id: str) -> contextlib.AbstractAsyncContextManager[None]:
            return self.taken(run_id)

        @contextlib.asynccontextmanager
        async def taken(self, run_id: str) -> AsyncIterator[None]:
            if run_id == "b" and when == "before its lease is taken" and self.loads == 2:
                self.loads += 1
                await self.die()
            async with super().lease(run_id):
                yield

        async def die(self) -> None:
            log = await super().load("b")
            event = RunPickedUp(pickups=1, child_records=0, attempt_id="another")
            await self.append("b", Record(seq=len(log), at=1.0, event=event))

    class Watched(Model):
        async def complete(self, request: ModelRequest) -> ModelResponse:
            order.append(str(request.messages[1].content)[-1])
            return await super().complete(request)

    journal = AnotherWorker()
    for name in "abc":
        await crashed(journal, name, f"email {name}", RETURNED)
    results = await scan(journal, [make_agent(journal, provider=Watched())], at_once=1)
    assert [result.run_id for result in results] == ["a", "b", "c"]
    assert order == ["a", "c", "b"]


@pytest.mark.proof(ONE_BY_ONE)
async def test_a_run_that_a_worker_drives_right_now_is_not_set_aside(open_journal, caplog):
    """Its third pickup is in the log from the moment that worker goes on with it. Another scan said
    then that the run was set aside, and ``set_aside`` listed it, while it was about to finish."""
    await crashed(open_journal(), "run-1", "email ada", ASKED)
    await picked_up(open_journal(), "run-1", PICKUP_LIMIT - 1)
    at_work, go_on = asyncio.Event(), asyncio.Event()

    class Slow(Model):
        async def complete(self, request: ModelRequest) -> ModelResponse:
            at_work.set()
            await go_on.wait()
            return await super().complete(request)

    first, second = open_journal(), open_journal()
    driving = asyncio.create_task(scan(first, [make_agent(first, provider=Slow())]))
    await at_work.wait()
    assert await counted(second) == PICKUP_LIMIT
    with caplog.at_level(logging.INFO, logger="meshloop.recovery"):
        assert await scan(second, [make_agent(second)], outage_wait=0) == []
    assert "is left alone" in caplog.text and "set aside" not in caplog.text
    assert await set_aside(second) == []
    driving.cancel()  # and when it is over with nothing done, the lease is free again
    await asyncio.gather(driving, return_exceptions=True)
    await picked_up(second, "run-1", 1)
    assert [found.run_id for found in await set_aside(second)] == ["run-1"]


async def test_a_process_that_may_only_read_lists_the_runs_that_are_set_aside(monkeypatch):
    """A page for the people on call opens the store without the right to write a lease."""
    journal = MemoryJournal()
    await crashed(journal, "run-1", "email ada", ASKED)
    await picked_up(journal, "run-1", PICKUP_LIMIT)

    @contextlib.asynccontextmanager
    async def refused(_run_id: str) -> AsyncIterator[None]:
        raise StorageError("attempt to write a readonly database")
        yield

    monkeypatch.setattr(journal, "lease", refused)
    assert [found.run_id for found in await set_aside(journal)] == ["run-1"]


async def test_a_scan_over_many_runs_that_wait_reads_each_log_twice_and_folds_it_twice(monkeypatch):
    """Most open runs wait for something, and a scan every minute looks at all of them. Working out
    a state from its log is most of that: eight times for each run took 6.5 s for 1,000 runs."""
    journal = MemoryJournal()
    agent = make_agent(journal, provider=Down())
    names = [f"run-{n}" for n in range(5)]
    for name in names:
        await agent.arun(f"email {name}", run_id=name)
    folds, loads = [], []
    fold, load = RunState.from_records, journal.load

    async def loaded(run_id: str) -> list[Record]:
        loads.append(run_id)
        return await load(run_id)

    def folded(records: Sequence[Record]) -> RunState:
        folds.append(records[0].event.run_id)
        return fold(records)

    monkeypatch.setattr(RunState, "from_records", staticmethod(folded))
    monkeypatch.setattr(journal, "load", loaded)
    assert await scan(journal, [agent]) == []
    assert sorted(folds) == sorted(loads) == sorted(names * 2)


@pytest.mark.proof(DONE_COUNTS)
async def test_only_something_done_starts_the_count_again(open_journal):
    """A long run that a deploy stops every day gets a little further each time: with a reply in
    its log it was never picked up three times in a row with nothing done. That its model was
    asked is nothing done. But the scan that asked was only stopped, so its pickup is taken back."""
    journal = open_journal()
    await crashed(journal, "run-1", "email ada", ASKED)
    await picked_up(journal, "run-1", PICKUP_LIMIT - 1)
    slow = make_agent(journal, provider=Stuck())
    stopped_scan = asyncio.create_task(scan(journal, [slow]))
    await slow.provider.asked_once.wait()  # type: ignore[attr-defined]
    stopped_scan.cancel()
    await asyncio.gather(stopped_scan, return_exceptions=True)
    log = [record.event.type for record in await journal.load("run-1")]
    assert log[-3:] == ["run_picked_up", "model_requested", "run_picked_up"]
    assert await counted(journal) == PICKUP_LIMIT - 1 and await set_aside(journal) == []

    class Breaks(Hooks):
        def before_tool(self, call: ToolCall, ctx: ToolContext) -> str | None:
            raise RuntimeError("a bug")

    broken = make_agent(journal, hooks=[Breaks()])
    assert await scan(journal, [broken], outage_wait=0) == []  # it raises after the reply
    assert await counted(journal) == 0
    (result,) = await scan(journal, [make_agent(journal)])
    assert (result.stop_reason, sent) == (StopReason.ANSWER, ["ada"])


# Every kind of record, and whether it says that something was done since the last pickup.
DONE = {
    "model_responded",
    "model_failed",
    "context_compacted",
    "compaction_failed",
    "tool_finished",
    "tool_output_stored",
    "approval_requested",
    "approval_decided",
    "outcome_requested",
    "cancel_requested",
    "run_paused",
    "stop_requested",
    "answer_rejected",
    "limits_raised",
    "run_finished",
}
BEGUN = {
    "run_started",
    "model_requested",
    "compaction_requested",
    "tool_started",
    "tool_reserved",
    "tool_spent",
    "children_waiting",
    "run_picked_up",
    "run_resumed",
}


async def test_every_kind_of_record_is_something_done_or_only_begun():
    """A kind that is added later has to be put on one of the two lists by hand: taken for
    something done, a record that a run writes before it kills its process hides that it does."""
    kinds = {kind.model_fields["type"].default: kind for kind in get_args(get_args(Event)[0])}
    assert kinds.keys() == DONE | BEGUN and not DONE & BEGUN
    found = {name for name, kind in kinds.items() if is_progress(kind.model_construct())}
    assert found == DONE
    given = LimitsRaised(limits=RunLimits(), by_parent=True)
    assert not is_progress(given)  # a parent gives it to its child each time it goes on


class Workers:
    """A worker that dies, and is started again, as often as its runs kill it. Its journal stays,
    and a dead worker writes nothing more. ``die`` is what a tool calls to kill it."""

    def __init__(self, journal: Mortal) -> None:
        self.journal, self.deaths = journal, 0
        self.now: asyncio.Task[object] | None = None

    async def die(self) -> None:
        self.journal.dead = True
        assert self.now is not None
        self.now.cancel()
        await asyncio.sleep(3600)

    async def run(self, work: Callable[[], Awaitable[object]], most: int = 1) -> None:
        """Do ``work`` until it is done, and again after each death, ``most`` times in all."""
        for _ in range(most):
            self.now = asyncio.ensure_future(work())
            await asyncio.gather(self.now, return_exceptions=True)
            if not self.journal.dead:
                self.now.result()  # what went wrong, if anything
                return
            self.journal.dead = False
            _costs._runs.clear()  # what the process had in memory only
            _costs._waiting.clear()
            self.deaths += 1


KINDS: dict[str, dict[str, Any]] = {  # what the tool is that kills the worker
    "most": {"max_cost_usd": 1.0},
    "idempotent": {"idempotent": True},
}


def poisoned(workers: Workers, kind: str) -> Agent:
    """The agent of a worker. Its "bad" runs kill the worker from inside a tool, which has by then
    written what a tool of ``kind`` writes: "read" nothing, "report" what it spent. "child": two
    agents side by side do it, which share a budget, so what each holds is written each time too.
    The model of every other run is still at work when that happens."""
    journal = workers.journal
    spends = kind in ("report", "child")

    @tool(**KINDS.get(kind, {}))
    async def deadly(to: str, ctx: ToolContext) -> str:
        """Read a file, with a library that crashes on it."""
        if spends:
            ctx.report_cost(1.0)
            while (await journal.load(ctx.run_id))[-1].event.type != "tool_spent":  # noqa: ASYNC110
                await asyncio.sleep(0)
        await workers.die()
        return "never"

    class Asks(Model):
        async def complete(_, request: ModelRequest) -> ModelResponse:
            if "bad" not in str(request.messages[0].content):
                await asyncio.sleep(0.05)
                return reply("fine", cost_usd=0.001)
            if request.model == "boss":
                both = (call("ask", {"input": f"bad {n}"}, id=f"c{n}") for n in (1, 2))
                return calls(*both, cost_usd=0.001)
            return calls(call("deadly", {"to": "it"}, id="c1"), cost_usd=0.001)

    settings: dict[str, Any] = {
        "provider": Asks(),
        "journal": journal,
        "prices": {name: Price(input=1, output=1) for name in ("reader", "boss")},
        "max_output_tokens": 10,
    }
    reader = Agent("reader", tools=[deadly], **settings)
    if kind != "child":
        return reader
    return Agent("boss", tools=[reader.as_tool("ask", "Reads.")], budget_usd=50.0, **settings)


@pytest.mark.proof(DONE_COUNTS)
@pytest.mark.parametrize(
    "kind, killers",
    [("report", 1), ("most", 1), ("idempotent", 2), ("read", 4), ("child", 1), ("report", 4)],
)
async def test_a_run_that_writes_before_it_kills_its_process_stops_no_other(kind, killers):
    """A tool that reports a cost, one that says what it can cost, one that is announced, and an
    agent whose own tool does it: each wrote a record that started the count again. So the run was
    never set aside, was paid for each time, and was driven beside the healthy runs, whose model
    calls were cut off five times: then they ended with ``error``, for good."""
    journal = Mortal()
    workers = Workers(journal)
    names = [f"bad-{n}" for n in range(killers)] + ["one", "two", "three"]

    async def begin() -> None:
        agent = poisoned(workers, kind)
        await asyncio.gather(*(agent.arun(name, run_id=name) for name in names))

    await workers.run(begin)
    await workers.run(
        lambda: scan(journal, [poisoned(workers, kind)], outage_wait=0, at_once=len(names)), most=30
    )
    agent = poisoned(workers, kind)
    for name in ("one", "two", "three"):
        result = await agent.aget(name)
        assert result is not None and result.stop_reason is StopReason.ANSWER, result
        assert sum(isinstance(event, ModelRequested) for event in result.events) <= 3
    # The first two deaths take all of them down. From then on each killer is alone.
    if kind == "idempotent":  # started three times: a person is asked, as for any side effect
        assert workers.deaths == 2 + killers and await journal.unfinished() == []
        return
    assert workers.deaths == 2 + killers * (PICKUP_LIMIT - 1)
    found = await set_aside(journal)
    assert [(f.run_id, f.pickups) for f in found] == [(n, PICKUP_LIMIT) for n in names[:killers]]
    picked = [r.at for r in await journal.load("bad-0") if isinstance(r.event, RunPickedUp)]
    assert found[0].last_at == picked[-1]
    await try_again(journal, "bad-0")
    assert "bad-0" not in [f.run_id for f in await set_aside(journal, pickup_limit=1)]


KILLERS = """
import asyncio, os, signal, sys, time
from pathlib import Path
from tests.conformance.test_recovery import *

def deadly(name, **options):
    def kill(ctx: ToolContext) -> str:
        \"\"\"Do some work, with a library that crashes on it.\"\"\"
        if name == "report":
            ctx.report_cost(1.0)
            time.sleep(0.2)  # the cost is stored while the tool runs
        os.kill(os.getpid(), signal.SIGKILL)
    return tool(kill, name=name, **options)

class Asks(Model):
    async def complete(self, request):
        task = request.messages[0].content
        if task == "healthy":
            await asyncio.sleep(0.5)  # still at work when a tool beside it kills the process
            return reply("fine", cost_usd=0.0)
        given = {"input": "report"} if task == "child" else {}
        return calls(call(task, given, id="c1"), cost_usd=0.0)

async def main(folder):
    journal = SqliteJournal(folder / "runs.db")
    options = {"provider": Asks(), "journal": journal}
    child = Agent("child", tools=[deadly("report")], **options)
    tools = [
        deadly("report"),
        deadly("most", max_cost_usd=1.0),
        deadly("again", idempotent=True),
        child.as_tool("child", "Works."),
    ]
    agent = Agent("m", tools=tools, **options)
    tasks = {name: name for name in ("report", "most", "again", "child")}
    tasks |= {f"healthy-{n}": "healthy" for n in range(3)}
    begun = {run_id for run_id in tasks if await journal.load(run_id)}
    new = tasks.keys() - begun
    await asyncio.gather(*(agent.arun(tasks[run_id], run_id=run_id) for run_id in new))
    await scan(journal, [agent, child], outage_wait=0, at_once=7)

asyncio.run(main(Path(sys.argv[1])))
"""


@pytest.mark.proof(DONE_COUNTS)
@pytest.mark.skipif(sys.platform == "win32", reason="a killed worker's lease ends with it on POSIX")
async def test_killers_of_every_kind_stop_no_other_run_when_the_process_really_dies(tmp_path):
    """The same with SIGKILL and SQLite, and with all four kinds in one store."""
    environment = {**os.environ, "PYTHONPATH": os.pathsep.join([str(ROOT / "src"), str(ROOT)])}
    deaths = 0
    while deaths < 20:
        worker = await asyncio.create_subprocess_exec(
            *(sys.executable, "-c", KILLERS, str(tmp_path)), cwd=ROOT, env=environment
        )
        if await worker.wait() == 0:
            break
        assert worker.returncode == -9
        deaths += 1
    assert 0 < deaths <= 4 * (PICKUP_LIMIT + 1)
    journal = SqliteJournal(tmp_path / "runs.db")
    for n in range(3):
        state = RunState.from_records(await journal.load(f"healthy-{n}"))
        assert state.finished is not None and state.finished.stop_reason is StopReason.ANSWER
    aside = {found.run_id for found in await set_aside(journal)}
    assert aside | {"again"} == {"report", "most", "child", "again"}
    # Started three times, a person is asked about it. Another may have killed it before it started.
    again = RunState.from_records(await journal.load("again"))
    assert ("again" in aside) != (again.outcome_requests.keys() == {"c1"})


@pytest.mark.proof(DONE_COUNTS)
async def test_a_log_whose_count_began_again_with_each_start_is_read_and_counted():
    """A log of the version before: each pickup says 1, since the cost between them started the
    count again. It loads, the next pickup counts from there, and the run is set aside at last."""
    journal = Mortal()
    workers = Workers(journal)
    await workers.run(lambda: poisoned(workers, "report").arun("bad", run_id="run-1"))
    spent = (await journal.load("run-1"))[-1].event
    for n in range(5):
        for event in (RunPickedUp(pickups=1, child_records=0, attempt_id=f"old-{n}"), spent):
            await add(journal, event, "run-1")
    assert await counted(journal) == 1
    await workers.run(lambda: scan(journal, [poisoned(workers, "report")]), most=10)
    assert workers.deaths == 1 + PICKUP_LIMIT - 1
    assert [found.run_id for found in await set_aside(journal)] == ["run-1"]


class Stuck(Model):
    """Never answers, and says when it was asked."""

    def __init__(self) -> None:
        super().__init__()
        self.asked_once = asyncio.Event()

    async def complete(self, request: ModelRequest) -> ModelResponse:
        self.asked_once.set()
        await asyncio.sleep(3600)
        raise AssertionError("cancelled above")


class Mortal(MemoryJournal):
    """A journal in memory whose worker can be killed: a dead process writes nothing more."""

    dead = False

    async def append(self, run_id: str, record: Record) -> None:
        if self.dead:
            raise StorageError("this process was killed")
        await super().append(run_id, record)


async def stopped_in_a_tool(journal: LeasingJournal, cost: float = 0.0) -> None:
    """Start run-1, or scan, and stop the worker as a deploy does while a tool that only reads
    is at work: the log cannot show progress."""
    at_work = asyncio.Event()

    @tool
    async def look(to: str, ctx: ToolContext) -> str:
        """Look somebody up."""
        while cost and (await journal.load("run-1"))[-1].event.type != "tool_spent":
            ctx.report_cost(cost)
            await asyncio.sleep(0.01)
        at_work.set()
        await asyncio.sleep(3600)
        return "never"

    agent = Agent("m", provider=Model(), tools=[look], journal=journal)
    if not await journal.load("run-1"):
        worker: asyncio.Task[object] = asyncio.create_task(agent.arun("look ada", run_id="run-1"))
    else:
        worker = asyncio.create_task(scan(journal, [agent]))
    await at_work.wait()
    worker.cancel()
    with pytest.raises(asyncio.CancelledError):
        await worker


async def counted(journal: LeasingJournal, run_id: str = "run-1") -> int:
    """How many pickups in a row the run's log holds."""
    return RunState.from_events([r.event for r in await journal.load(run_id)]).pickups


@pytest.mark.proof(POISON)
async def test_an_outage_of_something_a_hook_needs_sets_no_run_aside(open_journal):
    """The audit service is down for more scans than the limit, and every continuation raises
    before it stores anything. Nothing killed the process, so once the service is back the next
    scan finishes every run and nobody has to put one back."""
    down = True

    class Audit(Hooks):
        def before_tool(self, call: ToolCall, ctx: ToolContext) -> str | None:
            if down:
                raise ConnectionError("the audit service is down")
            return None

    journal = open_journal()
    names = ("a", "b", "c")
    for name in names:
        await crashed(journal, name, f"email {name}", ANSWERED)
    agent = make_agent(journal, hooks=[Audit()])
    for _ in range(PICKUP_LIMIT + 1):
        assert await scan(journal, [agent]) == []
    assert await set_aside(journal, pickup_limit=1) == []
    down = False
    assert [result.run_id for result in await scan(journal, [agent])] == list(names)
    assert sorted(sent) == list(names)


@pytest.mark.proof(POISON)
@pytest.mark.parametrize("cost", [0.0, 0.5])
async def test_scans_that_are_cancelled_set_no_run_aside(open_journal, cost):
    """Deploys that stop the worker in the middle of one slow tool that only reads, and that may
    have written what it spent by then."""
    journal = open_journal()
    for _ in range(PICKUP_LIMIT + 2):
        await stopped_in_a_tool(journal, cost)
        assert await counted(journal) == 0
    log = [record.event for record in await journal.load("run-1")]
    assert [e.pickups for e in log if isinstance(e, RunPickedUp)] == [1, 0] * (PICKUP_LIMIT + 1)


@pytest.mark.proof(POISON)
async def test_a_pickup_that_is_taken_back_hides_no_crash(open_journal):
    """Two scans died in this run, and the third one only raised. The two still count, so one
    more death sets it aside. A run that stored something has no count to take back."""
    broken = True

    class Buggy(Hooks):
        def before_tool(self, call: ToolCall, ctx: ToolContext) -> str | None:
            if broken:
                raise RuntimeError("a bug")
            return None

        def after_tool(self, call: ToolCall, result: ToolFinished, ctx: ToolContext) -> None:
            raise RuntimeError("a bug")

    journal = open_journal()
    await crashed(journal, "run-1", "email ada", ANSWERED)
    await picked_up(journal, "run-1", PICKUP_LIMIT - 1)
    agent = make_agent(journal, hooks=[Buggy()])
    assert await scan(journal, [agent]) == []
    assert await counted(journal) == PICKUP_LIMIT - 1
    broken = False
    assert await scan(journal, [agent]) == []  # it raises, once the email's result is stored
    assert (await journal.load("run-1"))[-1].event.type == "tool_finished"
    await picked_up(journal, "run-1", PICKUP_LIMIT)
    assert [found.run_id for found in await set_aside(journal)] == ["run-1"]


@pytest.mark.proof(POISON)
async def test_a_run_whose_check_kills_its_process_is_set_aside_at_the_limit():
    """A run that has nothing to do but ask a person goes on once more than the limit says. This one
    asks its tool's check first, and that can be what kills."""
    journal = Mortal()
    workers = Workers(journal)
    looks: list[str] = []

    async def check(_args: Any, ctx: ToolContext) -> Verdict | None:
        looks.append(ctx.call_id)
        await workers.die()
        return None

    @tool(side_effect=True, verify=check)
    async def email(to: str) -> str:
        """Send an email."""
        await workers.die()
        return "sent"

    agent = Agent("m", provider=Model(), tools=[email], journal=journal)
    await workers.run(lambda: agent.arun("email ada", run_id="run-1"))
    for _ in range(PICKUP_LIMIT + 2):
        async with asyncio.timeout(HANG_S):
            await workers.run(lambda: scan(journal, [agent], outage_wait=0))
    assert len(looks) == PICKUP_LIMIT and await counted(journal) == PICKUP_LIMIT
    assert [found.run_id for found in await set_aside(journal)] == ["run-1"]


async def test_a_run_that_ends_its_process_politely_counts_like_one_that_kills_it():
    """``sys.exit()`` in the application's code ends the worker: the scan does not survive it."""

    class Exits(Hooks):
        def before_tool(self, call: ToolCall, ctx: ToolContext) -> str | None:
            raise SystemExit(3)

    journal = MemoryJournal()
    await crashed(journal, "run-1", "email ada", ANSWERED)
    agent = make_agent(journal, hooks=[Exits()])
    # Not through scan(): asyncio lets a SystemExit in a task end the whole test process.
    with pytest.raises(SystemExit):
        await _continue(journal, [agent], "run-1", None, 0.0, _Pickup(PICKUP_LIMIT, suspect=False))
    assert await counted(journal) == 1


async def test_a_pickup_that_cannot_be_taken_back_counts_and_stops_nobody(caplog):
    """The disk fills up between the two records, or another worker takes the run at once."""
    journal = Mortal()

    class FillsTheDisk(Hooks):
        def before_tool(self, call: ToolCall, ctx: ToolContext) -> str | None:
            journal.dead = True
            raise RuntimeError("a bug")

    await crashed(journal, "run-1", "email ada", ANSWERED)
    with caplog.at_level(logging.WARNING, logger="meshloop.recovery"):
        assert await scan(journal, [make_agent(journal, hooks=[FillsTheDisk()])]) == []
    assert "the pickup of run 'run-1' counts" in caplog.text
    assert "'run-1' was not continued: RuntimeError: a bug" in caplog.text
    journal.dead = False
    assert await counted(journal) == 1
    # Another worker holds the run, or has moved it on: its log is not this scan's to change.
    pickup = _Pickup(PICKUP_LIMIT, suspect=True)
    async with journal.lease("run-1"):
        run = await _Run.open(make_agent(journal), "run-1")
        await pickup.count(run)
        await pickup.take_back(journal, "run-1")
    assert await counted(journal) == 2
    await picked_up(journal, "run-1", 1)
    await pickup.take_back(journal, "run-1")
    assert await counted(journal) == 3


@pytest.mark.proof(DONE_COUNTS)
async def test_a_child_run_that_gets_further_is_progress_of_its_parent():
    """The parent's log cannot grow while its tool waits for the child agent. Three deploys in a
    row killed the worker there, and each time the child's model had answered once more. That it
    was only asked is no progress: a parent whose child stands still is set aside, and the child
    stays with it."""
    journal = Mortal()
    workers = Workers(journal)
    turns = 1  # how many the child gets done before it hangs

    @tool
    async def look(to: str) -> str:
        """Look somebody up."""
        return "found"

    class Child(Model):
        async def complete(_, request: ModelRequest) -> ModelResponse:
            done = sum(message.role == "tool" for message in request.messages)
            if done >= turns:
                await workers.die()
            return calls(call("look", {"to": str(done)}, id=f"l{done}"))

    child = Agent("m", system="child", provider=Child(), tools=[look], journal=journal)
    parent = parent_of(child, "parent", kind=PLAIN)

    async def killed_scan() -> int:
        await workers.run(lambda: scan(journal, [parent, child], outage_wait=0))
        return await counted(journal, "zz-parent")

    await workers.run(lambda: parent.arun("go", run_id="zz-parent"))
    counts = []
    for _ in range(3):
        turns += 1
        counts.append(await killed_scan())
    assert counts == [1, 1, 1] and await set_aside(journal) == []
    # Now the child stands still: its model is asked, and the worker dies each time. The first of
    # these scans still sees what the last one got done.
    assert [await killed_scan() for _ in range(PICKUP_LIMIT)] == [1, 2, PICKUP_LIMIT]
    (found,) = await set_aside(journal)
    assert (found.run_id, found.pickups) == ("zz-parent", PICKUP_LIMIT)
    before = workers.deaths
    assert await scan(journal, [parent, child], outage_wait=0) == []
    assert workers.deaths == before


async def test_a_run_that_is_set_aside_can_still_be_driven_by_hand(open_journal):
    """``arun`` never asks for the count: a person who drives the run knows what they do."""
    journal = open_journal()
    await crashed(journal, "run-1", "email ada", ASKED)
    await picked_up(journal, "run-1", PICKUP_LIMIT)
    assert await set_aside(journal) == [SetAside("run-1", PICKUP_LIMIT, 1.0)]
    assert await scan(journal, [make_agent(journal)]) == []
    result = await make_agent(journal).arun(run_id="run-1")
    assert (result.stop_reason, sent) == (StopReason.ANSWER, ["ada"])
    assert await set_aside(journal) == []


async def test_the_limit_of_pickups_can_be_changed_or_switched_off():
    journal = MemoryJournal()
    for name, times in {"one": 1, "five": 5}.items():
        await crashed(journal, name, f"email {name}", ASKED)
        await picked_up(journal, name, times)
    assert [found.run_id for found in await set_aside(journal, pickup_limit=1)] == ["five", "one"]
    assert [found.run_id for found in await set_aside(journal, pickup_limit=6)] == []
    agent = make_agent(journal)
    assert await scan(journal, [agent], pickup_limit=1) == []
    assert [r.run_id for r in await scan(journal, [agent], pickup_limit=2)] == ["one"]
    assert [r.run_id for r in await scan(journal, [agent], pickup_limit=None)] == ["five"]
    for limit in (0, -1, True, 1.5):
        with pytest.raises(ConfigError, match="pickup_limit"):
            await scan(journal, [], pickup_limit=limit)  # type: ignore[arg-type]
        with pytest.raises(ConfigError, match="pickup_limit"):
            await set_aside(journal, pickup_limit=limit)  # type: ignore[arg-type]


async def test_try_again_changes_only_a_run_that_was_picked_up_last(open_journal):
    journal = open_journal()
    await crashed(journal, "run-1", "email ada", ASKED)
    await try_again(journal, "run-1")
    assert len(await journal.load("run-1")) == ASKED
    await picked_up(journal, "run-1", 2)
    async with open_journal().lease("run-1"):
        with pytest.raises(RunBusyError):
            await try_again(open_journal(), "run-1")
    await try_again(journal, "run-1")
    last = (await journal.load("run-1"))[-1].event
    assert isinstance(last, RunPickedUp) and last.pickups == 0
    with pytest.raises(ValueError, match="'nobody' does not exist"):
        await try_again(journal, "nobody")
    with pytest.raises(ConfigError, match=r"NoLease has no lease\(\)"):
        await try_again(NoLease(), "run-1")


async def test_scans_at_the_same_moment_count_one_pickup(open_journal):
    """The count is read and written under the run's lease. Counted before it, the scans of
    three workers that restart together would set a healthy run aside."""
    await crashed(open_journal(), "run-1", "email ada", ASKED)
    journals = [open_journal() for _ in range(3)]
    await asyncio.gather(*(scan(journal, [make_agent(journal)]) for journal in journals))
    log = [record.event for record in await open_journal().load("run-1")]
    assert [e.pickups for e in log if isinstance(e, RunPickedUp)] == [1]
    assert sent == ["ada"]


async def test_a_run_picked_up_and_cut_off_during_an_outage_still_waits(monkeypatch):
    """The wait after an outage counts from the failure, though a pickup is the last record."""
    clock, journal = Clock(monkeypatch), MemoryJournal()
    await make_agent(journal, provider=Down()).arun("email ada", run_id="run-1")
    await picked_up(journal, "run-1", 1)
    assert await scan(journal, [make_agent(journal)]) == []
    clock.now += 61
    (result,) = await scan(journal, [make_agent(journal)])
    assert result.stop_reason is StopReason.ANSWER


async def test_a_log_whose_pickups_do_not_count_up_is_refused():
    """A count that jumps was not written by a scan: an edit, or another program's records."""
    journal = MemoryJournal()
    await crashed(journal, "run-1", "email ada", ASKED)
    jump = RunPickedUp(pickups=2, child_records=0, attempt_id="x")
    events = [record.event for record in await journal.load("run-1")]
    with pytest.raises(LogError, match="run_picked_up counts 2 after 0"):
        RunState.from_events([*events, jump])


# ---- an outage of the model's provider --------------------------------------------------------


class Down(Model):
    async def complete(self, request: ModelRequest) -> ModelResponse:
        await super().complete(request)
        raise ProviderError("overloaded", status=503, retryable=True)


class Clock:
    """The time of day, for the journal's records and for the scan, moved by hand."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.now = 1_800_000_000.0
        monkeypatch.setattr(time, "time", lambda: self.now)


async def test_a_run_left_open_by_an_outage_is_continued(open_journal):
    """``provider_unavailable`` leaves the run open. A scan is what comes back to it: not at
    once, unless its caller says that the provider is back."""
    journal = open_journal()
    down = await make_agent(journal, provider=Down()).arun("email ada", run_id="run-1")
    assert down.stop_reason is StopReason.PROVIDER_UNAVAILABLE
    assert await scan(journal, [make_agent(journal)]) == []
    (result,) = await scan(journal, [make_agent(journal)], outage_wait=0)
    assert (result.stop_reason, sent) == (StopReason.ANSWER, ["ada"])


async def test_a_scan_every_minute_does_not_end_the_open_runs_of_an_outage(monkeypatch):
    """A run ends after MODEL_ATTEMPTS requests without a reply. Scans that asked every minute
    used them up in four minutes, and every open run ended with ``error``."""
    clock, journal, down = Clock(monkeypatch), MemoryJournal(), Down()
    agent = make_agent(journal, provider=down)
    for name in ("ada", "bob"):
        await agent.arun(f"email {name}", run_id=f"run-{name}")
    asked_at = [0]  # minutes
    for minute in range(1, 4 * 60 + 1):
        clock.now += 60
        before = len(down.asked)
        results = await scan(journal, [agent])
        assert {r.stop_reason for r in results} <= {StopReason.PROVIDER_UNAVAILABLE}
        if len(down.asked) > before:
            assert len(down.asked) == before + 2  # both runs, once each
            asked_at.append(minute)
    assert asked_at == [0, 1, 7, 43]  # waits of 1, 6 and 36 minutes, and then of 216
    assert await journal.unfinished() == ["run-ada", "run-bob"]
    # The provider comes back, and the next scan that is due finishes both.
    clock.now += 19 * 60
    results = await scan(journal, [make_agent(journal)])
    assert [r.stop_reason for r in results] == [StopReason.ANSWER] * 2
    assert sorted(sent) == ["ada", "bob"]


class Loop:
    """A worker that dies soon after each start, for no fault of any run, while its runs wait for
    their model: a bad deploy, or a machine that is short of memory."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.clock, self.journal = Clock(monkeypatch), Mortal()
        self.workers = Workers(self.journal)
        self.asked: list[tuple[float, str]] = []  # when (minutes since the start), and which run
        self.began = self.clock.now
        self.mended = False

        class Waits(Model):
            async def complete(_, request: ModelRequest) -> ModelResponse:
                self.asked.append((self.minute, str(request.messages[0].content)))
                if not self.mended:
                    await self.workers.die()
                return reply("fine")

        self.agent = Agent("m", provider=Waits(), journal=self.journal)

    @property
    def minute(self) -> float:
        return round((self.clock.now - self.began) / 60, 1)

    async def restart(self, **options: Any) -> None:
        await self.workers.run(lambda: scan(self.journal, [self.agent], **options))


NOT_A_FAULT = (
    "a worker that dies again and again soon after each start ends no open run: a scan waits longer "
    "each time before it repeats a model call that ended with its process, and sets the run aside "
    "before the last one"
)


@pytest.mark.proof(NOT_A_FAULT)
async def test_workers_that_die_one_after_another_end_no_run_whose_model_was_at_work(monkeypatch):
    """Five deaths within seconds used up the requests of every open run, and each ended with
    ``error``, which no raise of a limit opens again. Now a run is asked again at once after the
    first death only. Once the cause is gone, a scan finishes every run."""
    loop = Loop(monkeypatch)
    names = ("a", "b", "c")

    async def begin() -> None:
        await asyncio.gather(*(loop.agent.arun(name, run_id=name) for name in names))

    await loop.workers.run(begin)
    for _ in range(30):  # restarted every second
        loop.clock.now += 1
        await loop.restart()
    assert await loop.journal.unfinished() == list(names)
    assert await set_aside(loop.journal) == []
    asked = [name for _, name in loop.asked]
    assert all(1 <= asked.count(name) <= 2 for name in names)
    loop.mended = True
    loop.clock.now += 60
    results = await scan(loop.journal, [loop.agent])
    assert [(r.run_id, r.stop_reason) for r in results] == [(n, StopReason.ANSWER) for n in names]


@pytest.mark.proof(NOT_A_FAULT)
@pytest.mark.parametrize("limit", [PICKUP_LIMIT, 10, None])
async def test_workers_that_die_for_hours_set_a_run_aside_and_do_not_end_it(monkeypatch, limit):
    """After a few deaths with nothing done a run is set aside: it can be put back, and the scan
    named it. With a high limit too, before the last request that its model has. Only a scan that sets no run aside goes on to the fifth request, the guard against
    paying for a call without end."""
    loop = Loop(monkeypatch)
    await loop.workers.run(lambda: loop.agent.arun("a", run_id="a"))
    for _ in range(4 * 60):
        await loop.restart(pickup_limit=limit)
        loop.clock.now += 60
    asked_at = [minute for minute, _ in loop.asked]
    result = await loop.agent.aget("a")
    assert result is not None
    if limit is None:
        assert asked_at == [0, 0, 1, 7, 43]  # at once, then after 1, 6 and 36 minutes
        assert result.stop_reason is StopReason.ERROR and "sent 5 times" in str(result.error)
        return
    assert asked_at == [0, 0, 1, 7] and not result.finished
    assert [found.run_id for found in await set_aside(loop.journal, pickup_limit=limit)] == ["a"]
    loop.mended = True
    await try_again(loop.journal, "a")
    (done,) = await scan(loop.journal, [loop.agent], pickup_limit=limit)
    assert done.stop_reason is StopReason.ANSWER


@pytest.mark.proof(NOT_A_FAULT)
async def test_a_run_that_kills_again_after_it_was_put_back_stays_open(monkeypatch):
    """That was the last request its model had. The next scan ended the run with ``error``."""
    loop = Loop(monkeypatch)
    await loop.workers.run(lambda: loop.agent.arun("a", run_id="a"))
    for _ in range(PICKUP_LIMIT):
        await loop.restart(outage_wait=0)
    await try_again(loop.journal, "a")
    for _ in range(3):
        await loop.restart(outage_wait=0)
    assert len(loop.asked) == MODEL_ATTEMPTS and await loop.journal.unfinished() == ["a"]
    assert [found.run_id for found in await set_aside(loop.journal)] == ["a"]


@pytest.mark.proof(FEW_LEFT)
@pytest.mark.parametrize("works", ["itself", "its agent", "its agent, in another journal"])
@pytest.mark.parametrize("limit", [PICKUP_LIMIT, 1, 10])
async def test_crashes_of_a_run_beside_it_neither_end_a_run_nor_set_it_aside(
    monkeypatch, limit, works
):
    """Run h gets steps done and then takes the process down, each time. Run s is healthy, and its
    model was at work whenever h did that. Each time cost it a request: it ended with ``error`` after
    the fifth, or was set aside after the fourth, for crashes that were not its own. Now it has its
    turn before h, alone, and is done."""
    monkeypatch.setattr("meshloop.recovery._LOOK_S", 0.01)
    monkeypatch.setattr("meshloop.recovery._HEAD_START_S", 0.05)
    monkeypatch.setattr("meshloop.recovery._ALONE_S", 0.05)
    journal = Mortal()
    below = MemoryJournal() if "another" in works else journal
    workers, asked, here, answered = Workers(journal), asyncio.Event(), 0, False

    @tool
    async def step(n: int) -> str:
        """One step of long work, which leaks memory."""
        nonlocal here
        here += 1
        if here > 1:  # the second one in this process
            if not answered:
                await asked.wait()
            await workers.die()
        return "ok"

    class Slow(Model):
        async def complete(self, request: ModelRequest) -> ModelResponse:
            done = sum(m.role == "tool" for m in request.messages)
            if request.messages[0].content == "h":
                return calls(call("step", {"n": done}, id=f"x{done}"))
            if request.model == "boss":
                return reply("fine") if done else calls(call("ask", {"input": "s"}, id="c1"))
            nonlocal answered
            asked.set()
            await asyncio.sleep(0.2)
            answered = True
            return reply("fine")

    options: dict[str, Any] = {"provider": Slow(), "tools": [step], "loop_limit": None}
    worker = Agent("m", journal=journal, **options)
    helper = Agent("m", journal=below, **options)
    boss = Agent("boss", tools=[helper.as_tool("ask", "Works.")], provider=Slow(), journal=journal)
    slow = worker if works == "itself" else boss

    async def begin() -> None:
        await asyncio.gather(worker.arun("h", run_id="h"), slow.arun("s", run_id="s"))

    work: Callable[[], Awaitable[object]] = begin
    for _ in range(MODEL_ATTEMPTS):
        here = 0
        asked.clear()
        async with asyncio.timeout(HANG_S):
            await workers.run(work)
        assert await set_aside(journal, pickup_limit=limit) == []
        work = functools.partial(scan, journal, [worker, boss], outage_wait=0, pickup_limit=limit)
    result = await slow.aget("s")
    assert result is not None and result.stop_reason is StopReason.ANSWER
    assert workers.deaths == MODEL_ATTEMPTS and await journal.unfinished() == ["h"]


class Unanswered:
    """Runs whose model has not answered a number of requests in a row, and scans of them. ``now``
    says what the model does: "dies" (its process does), "fails" (as in an outage), or "answers". An
    answer asks for a tool, and run "f" stays in it until ``leave``."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, alone_s: float) -> None:
        monkeypatch.setattr("meshloop.recovery._LOOK_S", 0.01)
        monkeypatch.setattr("meshloop.recovery._HEAD_START_S", 0.05)
        monkeypatch.setattr("meshloop.recovery._ALONE_S", alone_s)
        self.journal, self.now = Mortal(), "dies"
        self.workers = Workers(self.journal)
        self.asked: list[str] = []
        self.leave, self.g_asked = asyncio.Event(), asyncio.Event()

        @tool
        async def work(to: str) -> str:
            """Work for a while."""
            if to == "f":
                await self.leave.wait()
                if self.now == "answers, and g waits":
                    await self.workers.die()
            return "ok"

        class Now(Model):
            async def complete(_, request: ModelRequest) -> ModelResponse:
                name = str(request.messages[0].content)
                if self.now == "dies":
                    await self.workers.die()
                if self.now == "fails":
                    raise ProviderError("overloaded", status=503, retryable=True)
                self.asked.append(name)
                if name == "g":
                    self.g_asked.set()
                    if self.now == "answers, and g waits":
                        await asyncio.sleep(3600)
                if any(m.role == "tool" for m in request.messages):
                    return reply("done")
                return calls(call("work", {"to": name}, id="c1"))

        self.agent = Agent("m", provider=Now(), tools=[work], journal=self.journal)

    async def ask(self, run_id: str, how: str, times: int) -> None:
        """The first request of the run, and so many more, one process after another."""
        self.now = how
        for n in range(times):
            text = run_id if n == 0 else None
            await self.workers.run(lambda text=text: self.agent.arun(text, run_id=run_id))

    async def scan(self, **options: Any) -> None:
        async with asyncio.timeout(HANG_S):
            await self.workers.run(
                lambda: scan(self.journal, [self.agent], outage_wait=0, **options)
            )


@pytest.mark.proof(FEW_LEFT)
@pytest.mark.parametrize("alone_s", [600.0, 0.05])
@pytest.mark.parametrize("how", ["dies", "fails"])
async def test_the_last_request_is_never_sent_beside_another_run(monkeypatch, how, alone_s):
    """Runs f and g have one request left each. f goes first, gets its answer, and works on for hours.
    A crash of it would take the last request of g, so g waits for it to end, and when that takes too
    long, for the next scan."""
    runs = Unanswered(monkeypatch, alone_s)
    for name in ("f", "g"):
        await runs.ask(name, how, MODEL_ATTEMPTS - 1)
    runs.now = "answers"
    scanning = asyncio.create_task(runs.scan())
    await asyncio.sleep(0.5)  # many looks later
    assert runs.asked == ["f"]
    runs.leave.set()
    await scanning
    if alone_s < 1:
        assert await runs.journal.unfinished() == ["g"]
        await runs.scan()
    assert await runs.journal.unfinished() == [] and runs.asked == ["f", "f", "g", "g"]


@pytest.mark.proof(FEW_LEFT)
async def test_the_request_before_the_last_is_sent_beside_another_run_and_counts_for_nothing(
    monkeypatch,
):
    """Three deaths left f and g two requests each. f goes first and works on for hours, so in the end
    g goes on beside it. Then f takes the process down. That was not the fault of g, which has had its
    fourth request by now: it is not set aside, and the next scan begins with it."""
    runs = Unanswered(monkeypatch, 0.05)
    for name in ("f", "g"):
        await runs.ask(name, "dies", 3)
        await picked_up(runs.journal, name, PICKUP_LIMIT - 1)
    runs.now = "answers, and g waits"
    scanning = asyncio.create_task(runs.scan())
    async with asyncio.timeout(HANG_S):
        await runs.g_asked.wait()
    runs.leave.set()
    await scanning
    assert runs.workers.deaths == 2 * 3 + 1 and await set_aside(runs.journal) == []
    log = [r.event.type for r in await runs.journal.load("g")]
    assert log.count("model_requested") == MODEL_ATTEMPTS - 1
    runs.now = "answers"
    runs.asked.clear()
    await runs.scan()
    assert await runs.journal.unfinished() == [] and runs.asked[0] == "g"


@pytest.mark.proof(FEW_LEFT)
async def test_after_an_outage_the_runs_go_on_side_by_side_and_a_crash_sets_none_aside(monkeypatch):
    """Their model failed three times each. With hundreds of such runs, one after another would take
    hours. A crash is then nobody's fault that the logs could name, so it does not count."""
    runs = Unanswered(monkeypatch, 0.05)
    for name in ("f", "g"):
        await runs.ask(name, "fails", 3)
    runs.now = "answers, and g waits"
    runs.leave.set()
    await runs.scan()
    assert sorted(runs.asked) == ["f", "g"] and runs.workers.deaths == 1
    assert await counted(runs.journal, "g") == 0 and await set_aside(runs.journal) == []
    runs.now = "answers"
    await runs.scan()
    assert await runs.journal.unfinished() == []


@pytest.mark.proof(FEW_LEFT)
async def test_a_run_that_another_one_joins_is_not_set_aside_for_its_crash(monkeypatch):
    """Run g had three failures in an outage. It starts first, with nothing else at work, so its pickup
    counted. But f, which may have caused the last crash, waits only 10 seconds for it, and then kills
    the process while the model of g is still at work."""
    runs = Unanswered(monkeypatch, 0.05)
    await runs.ask("g", "fails", 3)
    await runs.ask("f", "dies", 1)
    await picked_up(runs.journal, "f", 1)
    runs.now = "answers, and g waits"
    runs.leave.set()
    await runs.scan()
    assert runs.asked == ["g", "f"] and await set_aside(runs.journal) == []
    runs.now = "answers"
    await runs.scan()
    assert await runs.journal.unfinished() == []


@pytest.mark.proof(ALONE)
async def test_a_run_whose_turn_comes_late_still_has_time_alone(monkeypatch):
    """Run e has used up most of the time that the last ones share when s, on its last pickup, starts
    alone. l has few requests left and waits behind them, so nobody waits for ever: t started beside s
    as soon as that time was over, and took the process down, and s was set aside for it."""
    monkeypatch.setattr("meshloop.recovery._LOOK_S", 0.01)
    monkeypatch.setattr("meshloop.recovery._HEAD_START_S", 0.05)
    monkeypatch.setattr("meshloop.recovery._ALONE_S", 1.0)
    journal = Mortal()
    workers, t_began, now = Workers(journal), asyncio.Event(), "dies"

    @tool
    async def work(to: str) -> str:
        """Work for a while. For t, with a library that crashes."""
        if to == "t":
            t_began.set()
            await workers.die()
        await asyncio.sleep(0.1)
        return "ok"

    class Now(Model):
        async def complete(self, request: ModelRequest) -> ModelResponse:
            if now == "dies":
                await workers.die()
            if now == "fails":
                raise ProviderError("overloaded", status=503, retryable=True)
            if any(m.role == "tool" for m in request.messages):
                return reply("done")
            if request.messages[0].content == "s":  # longer than what is left of the shared time
                with contextlib.suppress(TimeoutError):
                    await asyncio.wait_for(t_began.wait(), 1.5)
            return calls(call("work", {"to": str(request.messages[0].content)}, id="c1"))

    agent = Agent("m", provider=Now(), tools=[work], journal=journal)
    for name, pickups in {"e": 1, "s": PICKUP_LIMIT - 1, "t": PICKUP_LIMIT - 1}.items():
        await workers.run(lambda name=name: agent.arun(name, run_id=name))
        await picked_up(journal, name, pickups)
    now = "fails"
    for name in ("c", "l"):
        for text in (name, *[None] * (MODEL_ATTEMPTS - 2)):
            await workers.run(lambda name=name, text=text: agent.arun(text, run_id=name))
    now = "answers"
    async with asyncio.timeout(HANG_S):
        await workers.run(lambda: scan(journal, [agent], outage_wait=0))
    assert t_began.is_set() and await set_aside(journal) == []


@pytest.mark.proof(FEW_LEFT)
async def test_an_agent_with_a_journal_of_its_own_got_something_done_for_its_caller(monkeypatch):
    """The caller s is on its last pickup, alone, and its agent has a journal of its own. Once that
    agent has got something done there, the next run starts, and takes the process down. The log of s
    alone would say that it had come to nothing three times."""
    monkeypatch.setattr("meshloop.recovery._LOOK_S", 0.01)
    monkeypatch.setattr("meshloop.recovery._HEAD_START_S", 0.05)
    monkeypatch.setattr("meshloop.recovery._ALONE_S", 0.05)
    journal, below = Mortal(), MemoryJournal()
    workers, mended = Workers(journal), False

    @tool
    async def work(to: str) -> str:
        """Work for a while. For t, with a library that crashes."""
        if not mended:
            await (workers.die() if to == "t" else asyncio.sleep(3600))
        return "ok"

    class Both(Model):
        async def complete(self, request: ModelRequest) -> ModelResponse:
            name = str(request.messages[0].content)
            if any(m.role == "tool" for m in request.messages):
                return reply("fine")
            if name == "s" and request.model == "boss":
                return calls(call("ask", {"input": "s"}, id="c1"))
            if deploy:
                await workers.die()
            return calls(call("work", {"to": name}, id="c1"))

    deploy = True
    helper = Agent("m", provider=Both(), tools=[work], journal=below)
    tools = [helper.as_tool("ask", "Works."), work]
    boss = Agent("boss", provider=Both(), tools=tools, journal=journal)
    for name in "st":
        await workers.run(lambda name=name: boss.arun(name, run_id=name))
        await picked_up(journal, name, PICKUP_LIMIT - 1)
    deploy = False
    async with asyncio.timeout(HANG_S):
        await workers.run(lambda: scan(journal, [boss], outage_wait=0))
    assert await counted(journal, "s") == PICKUP_LIMIT and workers.deaths == 3
    mended = True
    async with asyncio.timeout(HANG_S):
        done = await scan(journal, [boss], outage_wait=0)
    assert [(r.run_id, r.ok) for r in done] == [("s", True), ("t", True)]


NO_ANSWER = (
    "one that never answers does not stop a scan with `at_once` of 2 or more: the runs whose model has "
    "few requests left hold up the healthy ones for 60 seconds, all of them together, and the journal "
    "that an agent has for itself for 5 seconds, each with a WARNING"
)


@pytest.mark.proof(NO_ANSWER)
@pytest.mark.parametrize("at_first", [True, False])
async def test_a_model_that_never_answers_does_not_hold_up_the_scan(monkeypatch, caplog, at_first):
    """Run g has few requests left, so it goes before the healthy run h, and k has too. The model of g
    never answers, and no other run was ever begun, without a line in the log. ``at_first`` False: f
    goes first and works on for hours, so g and k have their turns after h, and k waited for g."""
    runs = Unanswered(monkeypatch, 0.05)
    monkeypatch.setattr("meshloop.recovery._FEW_LEFT_S", 0.3, raising=False)
    if not at_first:
        await runs.ask("f", "fails", MODEL_ATTEMPTS - 1)
    for name in ("g", "k"):
        await runs.ask(name, "fails", MODEL_ATTEMPTS - 2)
        await picked_up(runs.journal, name, 1)
    await runs.ask("h", "fails", 1)
    runs.now = "answers, and g waits"
    scanning = asyncio.create_task(scan(runs.journal, [runs.agent], outage_wait=0))
    async with asyncio.timeout(HANG_S):
        while set(await runs.journal.unfinished()) & {"h", "k"}:  # noqa: ASYNC110
            await asyncio.sleep(0.01)
    assert not scanning.done() and runs.asked.count("g") == 1
    waits = [r.getMessage() for r in caplog.records if "have waited long enough" in r.getMessage()]
    assert len(waits) == 1 and "'g'" in waits[0]
    scanning.cancel()
    await asyncio.gather(scanning, return_exceptions=True)


@pytest.mark.proof(NO_ANSWER)
async def test_an_agents_own_journal_that_hangs_does_not_hold_up_the_scan(monkeypatch, caplog):
    """Before any run goes on, a scan reads the logs of the agents that the runs wait for. One such
    journal did not answer, and no run was begun, without a line in the log. Now it is left out, as
    one that cannot be read, and the healthy run h is done."""
    monkeypatch.setattr("meshloop.recovery._OWN_JOURNAL_S", 0.1, raising=False)
    journal, below = MemoryJournal(), MemoryJournal()
    asked, answers, healthy = asyncio.Event(), False, asyncio.Event()

    class Slow(Model):
        async def complete(self, request: ModelRequest) -> ModelResponse:
            if request.model == "boss" and request.messages[0].content != "h":
                return calls(call("ask", {"input": "s"}, id="c1"))
            asked.set()
            if not answers:
                await asyncio.sleep(3600)
            healthy.set()
            return reply("fine")

    helper = Agent("m", provider=Slow(), journal=below)
    boss = Agent("boss", provider=Slow(), tools=[helper.as_tool("ask", "Works.")], journal=journal)
    for name in ("a", "h"):
        asked.clear()
        first = asyncio.create_task(boss.arun(name, run_id=name))
        async with asyncio.timeout(HANG_S):
            await asked.wait()
        first.cancel()
        await asyncio.gather(first, return_exceptions=True)
    answers = True

    async def hangs(run_id: str) -> list[Record]:
        await asyncio.sleep(3600)
        return []

    monkeypatch.setattr(below, "load", hangs)
    scanning = asyncio.create_task(scan(journal, [boss], outage_wait=0))
    async with asyncio.timeout(HANG_S):
        await healthy.wait()
    (warning,) = [r.getMessage() for r in caplog.records]
    assert "did not answer" in warning and await below.unfinished() != []
    scanning.cancel()
    await asyncio.gather(scanning, return_exceptions=True)


@pytest.mark.proof(FEW_LEFT)
@pytest.mark.parametrize("left, failed, died", [(1, 1, 3), (0, 4, 1)])
async def test_the_warning_says_how_many_requests_are_left(monkeypatch, caplog, left, failed, died):
    """It said that one was left when there was none, and that each crash was the process's end when
    the first requests had failed in an outage."""
    runs = Unanswered(monkeypatch, 0.05)
    await runs.ask("s", "fails", failed)
    runs.now = "dies"
    for _ in range(died):
        await runs.scan(pickup_limit=10)
    caplog.clear()
    await runs.scan(pickup_limit=10)
    (warning,) = [r.getMessage() for r in caplog.records if "is set aside" in r.getMessage()]
    assert f"did not answer {MODEL_ATTEMPTS - left} requests in a row" in warning
    assert ("has one left" if left else "has none left") in warning and "each time" not in warning


@pytest.mark.proof(NOT_A_FAULT)
async def test_a_parent_waits_as_long_as_the_child_that_its_cut_off_call_started(monkeypatch):
    """The parent's tool asks the child's model again as soon as the parent goes on, so quick
    restarts would use up the child's requests, and the parent would end with a wrong answer."""
    loop = Loop(monkeypatch)
    parent = parent_of(loop.agent, "parent", kind=PLAIN)
    agents = [parent, loop.agent]
    await loop.workers.run(lambda: parent.arun("go", run_id="zz-parent"))
    for _ in range(10):
        await loop.workers.run(lambda: scan(loop.journal, agents, pickup_limit=None))
    assert len(loop.asked) == 2 and len(await loop.journal.unfinished()) == 2
    loop.mended = True
    loop.clock.now += 60
    (result,) = await scan(loop.journal, agents)
    assert (result.run_id, result.answer) == ("zz-parent", "the child said: fine")


@pytest.mark.proof(NOT_A_FAULT)
@pytest.mark.parametrize("before", ["a crash", "an outage"])
async def test_a_caller_waits_for_the_agent_of_its_agent_too(monkeypatch, before):
    """Three levels. After an outage of the one in the middle, the caller's log says that it waits
    for that one. A scan then asked how that one stood, and not the agent that it runs, so quick
    restarts used up the requests of the last one."""
    loop = Loop(monkeypatch)

    class HandsOn(Model):
        async def complete(_, request: ModelRequest) -> ModelResponse:
            if any(m.role == "tool" for m in request.messages):
                return reply(str(request.messages[-1].content))
            first = loop.clock.now == loop.began
            if request.model == "mid" and before == "an outage" and first:
                raise ProviderError("overloaded", status=503, retryable=True)
            return calls(call("ask", {"input": "go"}, id="c1"))

    def above(name: str, agent: Agent) -> Agent:
        tools = [agent.as_tool("ask", "Works.")]
        return Agent(name, tools=tools, provider=HandsOn(), journal=loop.journal)

    top = above("top", above("mid", loop.agent))
    await loop.workers.run(lambda: top.arun("go", run_id="top"))
    loop.clock.now += 60
    for _ in range(12):  # restarted every second
        loop.clock.now += 1
        await loop.workers.run(lambda: scan(loop.journal, [top], pickup_limit=None))
    assert len(loop.asked) == 2 and "top" in await loop.journal.unfinished()
    loop.mended = True
    loop.clock.now += 60
    (result,) = await scan(loop.journal, [top])
    assert (result.run_id, result.answer) == ("top", "fine")


async def test_a_call_for_a_summary_that_ended_with_its_process_waits_too(monkeypatch):
    """A turn has three tries for its summary, and the wait counts those. A cost that a thread of
    an earlier turn reports meanwhile changes nothing."""
    clock, journal = Clock(monkeypatch), MemoryJournal()
    await crashed(journal, "run-1", "email ada", RETURNED)
    records = await journal.load("run-1")
    answered = records[ANSWERED - 1].event
    assert isinstance(answered, ModelResponded)
    for n in (1, 2):
        ask = CompactionRequested(turn=2, through_turn=1, reserved_usd=None, attempt_id=f"try-{n}")
        await add(journal, ask, "run-1")
    (asked,) = answered.message.tool_calls
    late = ToolSpent(turn=1, call_id=asked.id, cost_usd=0.1, child_run_id=None)
    clock.now += 59
    await add(journal, late, "run-1")
    assert await scan(journal, [make_agent(journal)]) == []
    clock.now += 1
    (result,) = await scan(journal, [make_agent(journal)])
    assert result.stop_reason is StopReason.ANSWER


async def test_only_a_recent_failure_that_may_pass_holds_a_run_back(monkeypatch):
    """A failure dated a year from now (a machine whose clock was wrong) must not hold a run
    for a year. One a second ahead is a recent failure. And a crash just before the run's end
    was written leaves nothing to wait for: no request is left."""
    clock, journal = Clock(monkeypatch), MemoryJournal()
    memory = MemoryJournal()
    await make_agent(memory, provider=Down()).arun("email x", run_id="x")
    started, asked, failed = (record.event for record in await memory.load("x"))
    assert isinstance(asked, ModelRequested) and isinstance(failed, ModelFailed)
    final = failed.model_copy(update={"retryable": False})
    logs = {
        "a-second-ahead": ([started, asked, failed], clock.now + 1),
        "a-year-ahead": ([started, asked, failed], clock.now + 365 * 86_400),
        "no-request-left": ([started, *[asked, failed] * MODEL_ATTEMPTS], clock.now),
        "no-time": ([started, asked, failed], None),
        "will-not-pass": ([started, asked, final], clock.now),
    }
    for run_id, (events, at) in logs.items():
        for seq, event in enumerate(events):
            if isinstance(event, RunStarted):
                event = event.model_copy(update={"run_id": run_id})
            elif isinstance(event, ModelRequested):
                event = event.model_copy(update={"attempt_id": f"attempt-{seq}"})
            await journal.append(run_id, Record(seq=seq, at=at, event=event))
    results = await scan(journal, [make_agent(journal)])
    assert {r.run_id: r.stop_reason for r in results} == {
        "a-year-ahead": StopReason.ANSWER,
        "no-request-left": StopReason.ERROR,
        "no-time": StopReason.ANSWER,
        "will-not-pass": StopReason.ERROR,
    }


# ---- an agent that a tool of another agent runs -----------------------------------------------


# The tools that run again after a crash. The log announces a call to an idempotent one with
# tool_started, and says nothing of a call to a plain @tool until it has a result.
PLAIN: dict[str, bool] = {}
IDEMPOTENT = {"idempotent": True}
runs_again = pytest.mark.parametrize("kind", [PLAIN, IDEMPOTENT], ids=["plain", "idempotent"])


class Family:
    """A parent whose tool runs a child agent on the same journal, as an application builds it.
    ``prefix``: what the child's run id has before the call's key. ``kind``: the options of
    that tool. ``stuck``: the child's model never answers, so that a worker can be stopped
    there."""

    def __init__(
        self,
        journal: LeasingJournal,
        prefix: str = "",
        kind: dict[str, bool] = IDEMPOTENT,
        *,
        stuck: bool = False,
    ) -> None:
        self.child_asked = asyncio.Event()

        class Child(Model):
            async def complete(_, request: ModelRequest) -> ModelResponse:
                self.child_asked.set()
                await asyncio.sleep(3600 if stuck else 0.05)
                return reply("42")

        self.child = Agent("m", system="child", provider=Child(), journal=journal)
        self.parent = parent_of(self.child, "parent", prefix, kind)


def parent_of(
    child: Agent,
    system: str,
    prefix: str = "",
    kind: dict[str, bool] = IDEMPOTENT,
    questions: Sequence[str] = ("6 x 7",),
) -> Agent:
    """An agent whose tool runs ``child`` on the journal of ``child``. Its model asks all of
    ``questions`` in one reply, as the calls c1, c2 and so on."""

    class Parent(Model):
        async def complete(_, request: ModelRequest) -> ModelResponse:
            results = [m.content for m in request.messages if m.role == "tool"]
            if results:
                return reply(f"the child said: {results[0]}")
            asked = enumerate(questions, start=1)
            return calls(*(call("ask", {"question": q}, id=f"c{n}") for n, q in asked))

    @tool(**kind)
    async def ask(question: str, ctx: ToolContext) -> str:
        """Ask the child agent."""
        result = await child.arun(question, run_id=prefix + ctx.idempotency_key)
        return str(result.answer)

    return Agent("m", system=system, tools=[ask], provider=Parent(), journal=child.journal)


async def stopped(
    agent: Agent, family: Family, run_id: str = "zz-parent", asked: str = "go"
) -> None:
    """Drive ``agent`` until the child's model is asked, then stop the worker as a deploy
    does: every run stays open, and every lease is released."""
    worker = asyncio.create_task(agent.arun(asked, run_id=run_id))
    await family.child_asked.wait()
    worker.cancel()
    await asyncio.gather(worker, return_exceptions=True)


async def key_of_the_cut_off_call(journal: LeasingJournal, run_id: str) -> str:
    log = [record.event for record in await journal.load(run_id)]
    first, last = log[0], log[-1]
    if isinstance(last, ToolStarted):
        return last.idempotency_key
    # A plain tool: the reply that asked for it is the last thing the log knows.
    assert isinstance(first, RunStarted) and isinstance(last, ModelResponded)
    (asked,) = last.message.tool_calls
    return idempotency_key(run_id, asked.id, first.nonce)


@runs_again
@pytest.mark.parametrize("how", ["both-agents", "own-id, only the parent", "own-id, where"])
async def test_a_child_run_is_continued_by_its_parents_tool(open_journal, how, kind):
    """A scan that drove the child run as well would hold its lease when the parent's tool asks
    for it, and the parent would end with that error. The call's key as the child's run id tells
    the scan. With another id, the caller has to, in one of the two ways its docstring names."""
    prefix = "" if how == "both-agents" else "child-"
    before = Family(open_journal(), prefix, kind, stuck=True)
    await stopped(before.parent, before)

    journal = open_journal()
    assert len(await journal.unfinished()) == 2
    after = Family(journal, prefix, kind)
    both = [after.parent, after.child]
    if how == "both-agents":
        results = await scan(journal, both)
    elif how == "own-id, where":
        results = await scan(journal, both, where=lambda started: started.system != "child")
    else:
        results = await scan(journal, [after.parent])
    assert [(r.run_id, r.answer) for r in results] == [("zz-parent", "the child said: 42")]
    assert await journal.unfinished() == []  # the tool finished the child run


@runs_again
async def test_a_child_run_whose_parent_has_its_result_is_a_run_like_any_other(open_journal, kind):
    """The call ended without the child's answer (here: its own time limit), so no tool comes
    back for that run, and only the scan can finish it."""
    before = Family(open_journal(), kind=kind, stuck=True)
    await stopped(before.parent, before)
    journal = open_journal()
    log = await journal.load("zz-parent")
    gave_up = ToolFinished(turn=1, call_id="c1", name="ask", output="Error", error="timeout")
    await journal.append("zz-parent", Record(seq=len(log), event=gave_up))

    after = Family(journal, kind=kind)
    results = await scan(journal, [after.parent, after.child])
    assert sorted(str(r.answer) for r in results) == ["42", "the child said: Error"]


@runs_again
@pytest.mark.parametrize("busy", ["child", "grandchild"])
async def test_a_parent_waits_while_a_dead_workers_lease_on_its_child_still_runs(
    open_journal, busy, kind, caplog
):
    """Where only time ends the lease of a killed worker, the one on the parent can run out
    first. The parent's tool would then get RunBusyError as its result, and the parent would
    end with it. Here another journal object holds the child's lease in the worker's place."""
    before = Family(open_journal(), kind=kind, stuck=True)
    await stopped(parent_of(before.parent, "top", kind=kind), before, "zz-top")
    held = await key_of_the_cut_off_call(open_journal(), "zz-top")
    if busy == "grandchild":
        held = await key_of_the_cut_off_call(open_journal(), held)

    journal = open_journal()
    after = Family(journal, kind=kind)
    agents = [parent_of(after.parent, "top", kind=kind), after.parent, after.child]
    log = await journal.load("zz-top")
    caplog.set_level(logging.INFO, logger="meshloop.recovery")
    async with open_journal().lease(held):
        assert await scan(journal, agents) == []
    assert await journal.load("zz-top") == log
    (line,) = [m for m in caplog.messages if m.startswith("run 'zz-top' is left alone")]
    assert repr(held) in line
    # The lease has run out: the next scan continues all three, from the top.
    results = await scan(journal, agents)
    assert [(r.run_id, r.answer) for r in results] == [
        ("zz-top", "the child said: the child said: 42")
    ]
    assert await journal.unfinished() == []


@runs_again
async def test_a_parent_waits_for_a_child_whose_worker_died_before_its_first_record(
    open_journal, kind
):
    """That worker left a lease on the child's run id and no log."""
    memory = MemoryJournal()
    before = Family(memory, kind=kind, stuck=True)
    await stopped(before.parent, before)
    journal = open_journal()
    for record in await memory.load("zz-parent"):
        await journal.append("zz-parent", record)

    after = Family(journal, kind=kind)
    async with open_journal().lease(await key_of_the_cut_off_call(journal, "zz-parent")):
        assert await scan(journal, [after.parent, after.child]) == []
    (result,) = await scan(journal, [after.parent, after.child])
    assert result.answer == "the child said: 42"


async def test_the_look_at_a_childs_lease_cannot_disturb_another_scan(open_journal):
    """A scan takes the child's lease for a moment to see that it is free. If the parent's were
    free just then, another worker's tool could ask for the child, and find it busy."""
    before = Family(open_journal(), stuck=True)
    await stopped(before.parent, before)
    journal, other = open_journal(), open_journal()
    child = await key_of_the_cut_off_call(journal, "zz-parent")
    lease, taken = journal.lease, 0

    @contextlib.asynccontextmanager
    async def watched(run_id: str) -> AsyncIterator[None]:
        nonlocal taken
        async with lease(run_id):
            if run_id == child:
                taken += 1
                with pytest.raises(RunBusyError):
                    async with other.lease("zz-parent"):
                        pass
            yield

    journal.lease = watched  # type: ignore[method-assign]
    after = Family(journal)
    (result,) = await scan(journal, [after.parent, after.child])
    assert result.answer == "the child said: 42"
    assert taken == 2  # the look, and the tool


async def test_a_run_whose_log_could_not_be_read_once_is_left_for_the_next_scan(caplog):
    """A database connection drops on the first read of the parent's log. The scan does not
    know then which run is its child, so it must not drive the parent beside it."""
    journal = MemoryJournal()
    before = Family(journal, stuck=True)
    await stopped(before.parent, before)
    load, failures = journal.load, [StorageError("connection reset")]

    async def drops_once(run_id: str) -> list[Record]:
        if run_id == "zz-parent" and failures:
            raise failures.pop()
        return await load(run_id)

    journal.load = drops_once  # type: ignore[method-assign]
    after = Family(journal)
    results = await scan(journal, [after.parent, after.child])
    assert [r.answer for r in results] == ["42"]  # the child, driven alone
    (warning,) = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert "'zz-parent' was not continued" in warning and "connection reset" in warning
    (result,) = await scan(journal, [after.parent, after.child])
    assert result.answer == "the child said: 42"


def damage(journal: MemoryJournal, run_id: str) -> None:
    """From now on the log of this run cannot be read."""
    load = journal.load

    async def damaged(asked: str) -> list[Record]:
        if asked == run_id:
            raise LogError(f"run {run_id!r}: line 2 is damaged")
        return await load(asked)

    journal.load = damaged  # type: ignore[method-assign]


@runs_again
async def test_a_parent_whose_childs_log_is_damaged_is_left_as_it_is(kind, caplog):
    """Its tool would get that error as its result, and the parent might end with it."""
    journal = MemoryJournal()
    before = Family(journal, kind=kind, stuck=True)
    await stopped(before.parent, before)
    child = await key_of_the_cut_off_call(journal, "zz-parent")
    damage(journal, child)
    after = Family(journal, kind=kind)
    log = await journal.load("zz-parent")
    assert await scan(journal, [after.parent, after.child]) == []
    assert await journal.load("zz-parent") == log
    assert f"run 'zz-parent' was not continued: LogError: run {child!r}" in caplog.text


@pytest.mark.parametrize("child_is", ["free", "busy", "damaged"])
@pytest.mark.parametrize("depth", ["the run itself", "a child of it"])
async def test_a_run_that_will_only_ask_a_person_does_not_wait_for_its_child(child_is, depth):
    """A tool that is a side effect and not idempotent never runs again by itself, so no tool
    can get the child's error. Waiting would only keep the question from the person: for good,
    when the child's log is damaged. Once the run has paused, the child is a run of its own."""
    journal = MemoryJournal()
    kind = {"side_effect": True}
    before = Family(journal, kind=kind, stuck=True)
    asking = "zz-parent"
    if depth == "the run itself":
        await stopped(before.parent, before)
    else:
        await stopped(parent_of(before.parent, "top"), before, "zz-top")
        asking = await key_of_the_cut_off_call(journal, "zz-top")
    child = await key_of_the_cut_off_call(journal, asking)
    if child_is == "damaged":
        damage(journal, child)

    after = Family(journal, kind=kind)
    agents = [parent_of(after.parent, "top"), after.parent, after.child]
    held = journal.lease(child) if child_is == "busy" else contextlib.nullcontext()
    async with held:
        (result,) = await scan(journal, agents)
    if depth == "the run itself":
        assert result.stop_reason is StopReason.OUTCOME_UNKNOWN
    asked, paused = (await journal.load(asking))[-2:]
    assert isinstance(asked.event, OutcomeRequested) and isinstance(paused.event, RunPaused)
    later = await scan(journal, agents)
    assert [(r.run_id, r.answer) for r in later] == (
        [] if child_is == "damaged" else [(child, "42")]
    )


@runs_again
async def test_a_run_that_will_only_end_does_not_wait_for_its_child(kind):
    """It was cancelled, so its tool does not run again. A plain call is dropped, and a person
    is asked about one that the log says has started."""
    journal = MemoryJournal()
    before = Family(journal, kind=kind, stuck=True)
    await stopped(before.parent, before)
    damage(journal, await key_of_the_cut_off_call(journal, "zz-parent"))
    seq = len(await journal.load("zz-parent"))
    await journal.append("zz-parent", Record(seq=seq, event=CancelRequested()))

    after = Family(journal, kind=kind)
    (result,) = await scan(journal, [after.parent, after.child])
    expected = StopReason.CANCELLED if kind is PLAIN else StopReason.OUTCOME_UNKNOWN
    assert result.stop_reason is expected


async def add(journal: MemoryJournal, event: Event, run_id: str = "zz-parent") -> None:
    """Append one more record to the log of a run."""
    await journal.append(
        run_id, Record(seq=len(await journal.load(run_id)), at=time.time(), event=event)
    )


GAVE_UP = ToolFinished(turn=1, call_id="c1", name="ask", output="Error", error="timeout")
TWICE = ("6 x 7", "6 x 7")


@pytest.mark.parametrize("second", ["started", "not started yet"])
@pytest.mark.parametrize("parents_agent", ["passed", "not passed"])
async def test_a_child_run_is_left_to_the_second_copy_of_the_call_that_started_it(
    second, parents_agent
):
    """Copies of an idempotent call in one reply share the first copy's key, so the second one
    goes on with the child run that the first one started and gave up on. A crash between the
    first one's result and the second one's start leaves no key of the second in the log."""
    journal = MemoryJournal()
    before = Family(journal, stuck=True)
    await stopped(parent_of(before.child, "twice", questions=TWICE), before)
    first = (await journal.load("zz-parent"))[-1].event
    assert isinstance(first, ToolStarted)
    await add(journal, GAVE_UP)
    if second == "started":
        await add(journal, first.model_copy(update={"call_id": "c2", "attempt_id": "another"}))

    after = Family(journal)
    twice = parent_of(after.child, "twice", questions=TWICE)
    if parents_agent == "not passed":
        assert await scan(journal, [after.child]) == []
    assert [r.run_id for r in await scan(journal, [twice, after.child])] == ["zz-parent"]
    assert await journal.unfinished() == []  # the second copy's tool finished the child


async def test_a_plain_call_does_not_wait_for_the_child_of_a_call_that_looks_the_same():
    """Only copies of an idempotent call share a key. A plain one has its own, so it never
    meets the child of the first call, and a damaged log there must not hold it back."""
    journal = MemoryJournal()
    before = Family(journal, stuck=True)
    await stopped(parent_of(before.child, "twice", "", PLAIN, TWICE), before)
    started = (await journal.load("zz-parent"))[0].event
    assert isinstance(started, RunStarted)
    damage(journal, idempotency_key("zz-parent", "c1", started.nonce))
    await add(journal, GAVE_UP)

    after = Family(journal)
    twice = parent_of(after.child, "twice", "", PLAIN, TWICE)
    (result,) = await scan(journal, [twice, after.child])
    assert result.run_id == "zz-parent" and result.answer == "the child said: Error"


async def test_the_child_of_a_call_a_person_was_asked_about_does_not_wait_for_the_answer(caplog):
    """A person was asked about c1 and c2 and has answered c1. The parent still waits, so no scan
    continues it, but each one reads which children are the parent's own. Neither call will ever run again,
    so their children are runs of their own. c3 will run again, and gets its child."""
    questions = ("6 x 7", "40 + 2", "84 / 2")
    whole, journal = MemoryJournal(), MemoryJournal()
    before = Family(whole, stuck=True)
    await stopped(parent_of(before.child, "three", questions=questions), before)
    started, request, asked = (await whole.load("zz-parent"))[:3]
    assert isinstance(started.event, RunStarted) and isinstance(asked.event, ModelResponded)
    for record in (started, request, asked):
        await journal.append("zz-parent", record)
    # Written by hand from here: which calls of a reply run side by side is the agent's affair.
    three_calls = asked.event.message.tool_calls
    key = {c.id: idempotency_key("zz-parent", c.id, started.event.nonce) for c in three_calls}
    for c, question in zip(three_calls, questions, strict=True):
        begun = ToolStarted(turn=1, call_id=c.id, name="ask", idempotency_key=key[c.id])
        await add(journal, begun)
        before = Family(journal, stuck=True)
        await stopped(before.child, before, key[c.id], question)
    for c in three_calls[:2]:
        await add(journal, OutcomeRequested(turn=1, call=c))

    after = Family(journal)
    three = parent_of(after.child, "three", questions=questions)
    answered = await three.arun(run_id="zz-parent", outcomes={"c1": "42, by hand"})
    assert [c.id for c in answered.unknown_outcomes] == ["c2"]
    assert "zz-parent" not in await journal.unfinished()  # it waits, and the log says so

    caplog.set_level(logging.INFO, logger="meshloop.recovery")
    results = await scan(journal, [three, after.child])
    assert {r.run_id: r.answer for r in results} == {key["c1"]: "42", key["c2"]: "42"}
    (line,) = [m for m in caplog.messages if "is left to run 'zz-parent'" in m]
    assert repr(key["c3"]) in line
    last = await three.arun(run_id="zz-parent", outcomes={"c2": "42, by hand"})
    assert last.answer == "the child said: 42, by hand"
    assert await journal.unfinished() == []  # c3's tool finished its child


@pytest.mark.parametrize("parents_agent", ["passed", "not passed"])
async def test_the_child_of_a_call_a_person_was_asked_about_waits_for_a_copy_of_the_call(
    parents_agent,
):
    """A person was asked about c1 and c3 and has answered c3. c2 is a copy of c1 that has not
    started: once c1 is answered it starts under c1's key, and goes on with c1's child. A scan
    that drove the child meanwhile would make the copy's result a RunBusyError for good."""
    questions = ("6 x 7", "6 x 7", "40 + 2")
    whole, journal = MemoryJournal(), MemoryJournal()
    before = Family(whole, stuck=True)
    await stopped(parent_of(before.child, "copied", questions=questions), before)
    started, request, asked = (await whole.load("zz-parent"))[:3]
    assert isinstance(started.event, RunStarted) and isinstance(asked.event, ModelResponded)
    for record in (started, request, asked):
        await journal.append("zz-parent", record)
    first, _, third = asked.event.message.tool_calls
    key = {c.id: idempotency_key("zz-parent", c.id, started.event.nonce) for c in (first, third)}
    for c, question in ((first, questions[0]), (third, questions[2])):
        begun = ToolStarted(turn=1, call_id=c.id, name="ask", idempotency_key=key[c.id])
        await add(journal, begun)
        before = Family(journal, stuck=True)
        await stopped(before.child, before, key[c.id], question)
    for c in (first, third):
        await add(journal, OutcomeRequested(turn=1, call=c))

    after = Family(journal)
    copied = parent_of(after.child, "copied", questions=questions)
    answered = await copied.arun(run_id="zz-parent", outcomes={"c3": "42, by hand"})
    assert [c.id for c in answered.unknown_outcomes] == ["c1"]

    agents = [copied, after.child] if parents_agent == "passed" else [after.child]
    driven = [r.run_id for r in await scan(journal, agents)]
    assert key["c1"] not in driven
    assert key["c1"] in await journal.unfinished()
    last = await copied.arun(run_id="zz-parent", outcomes={"c1": "gave up"})
    assert last.answer == "the child said: gave up"
    assert key["c1"] not in await journal.unfinished()  # the copy's tool finished it


async def test_a_child_does_not_wait_for_another_call_to_the_same_tool():
    """c1 gave up on its child, and c2 asks the same tool something else: it will start under
    its own key and never meet that child, which is a run like any other by now."""
    journal = MemoryJournal()
    before = Family(journal, stuck=True)
    questions = ("6 x 7", "40 + 2")
    await stopped(parent_of(before.child, "two", questions=questions), before)
    first = next(
        e for r in await journal.load("zz-parent") if isinstance(e := r.event, ToolStarted)
    )
    assert first.call_id == "c1"
    await add(journal, GAVE_UP)

    after = Family(journal)
    two = parent_of(after.child, "two", questions=questions)
    assert first.idempotency_key in {r.run_id for r in await scan(journal, [two, after.child])}


async def test_a_parent_does_not_wait_for_the_calls_of_a_child_that_has_ended():
    """A run can end with calls that never got a result (its budget was spent, say). Nothing
    will run them again, so whatever they started holds nobody back."""
    journal = MemoryJournal()
    before = Family(journal, stuck=True)
    await stopped(parent_of(before.parent, "top"), before, "zz-top")
    ended = await key_of_the_cut_off_call(journal, "zz-top")
    grandchild = await key_of_the_cut_off_call(journal, ended)
    finished = RunFinished(stop_reason=StopReason.BUDGET, answer="half of it")
    await journal.append(ended, Record(seq=len(await journal.load(ended)), event=finished))

    after = Family(journal)
    async with journal.lease(grandchild):
        (result,) = await scan(journal, [parent_of(after.parent, "top"), after.parent])
    assert result.answer == "the child said: half of it"


@pytest.mark.parametrize("why", ["no agent for the parent", "where"])
async def test_a_child_run_left_to_a_parent_that_no_scan_continues_is_named(why, caplog):
    """It stays open for as long as its parent does, so a line in the log has to say so."""
    journal = MemoryJournal()
    before = Family(journal, stuck=True)
    await stopped(before.parent, before)
    child = await key_of_the_cut_off_call(journal, "zz-parent")
    after = Family(journal)
    caplog.set_level(logging.INFO, logger="meshloop.recovery")
    if why == "where":
        agents = [after.parent, after.child]
        results = await scan(journal, agents, where=lambda started: started.system == "child")
    else:
        results = await scan(journal, [after.child])
    assert results == []
    assert await journal.unfinished() == sorted([child, "zz-parent"])
    (line,) = [m for m in caplog.messages if m.startswith(f"run {child!r}")]
    assert "is left to run 'zz-parent'" in line


async def test_where_chooses_the_runs_by_how_they_began(open_journal):
    for name in ("ada", "bob"):
        await crashed(open_journal(), f"run-{name}", f"email {name}", ANSWERED)
    journal = open_journal()

    def only_bobs(started: RunStarted) -> bool:
        return started.input == "email bob"

    results = await scan(journal, [make_agent(journal)], where=only_bobs)
    assert [result.run_id for result in results] == ["run-bob"]
    assert sent == ["bob"]


async def test_no_more_than_at_once_runs_are_driven_together(open_journal):
    for number in range(5):
        await crashed(open_journal(), f"run-{number}", f"email {number}", ASKED)
    now = most = 0

    class Counts(Model):
        async def complete(self, request: ModelRequest) -> ModelResponse:
            nonlocal now, most
            now += 1
            most = max(most, now)
            await asyncio.sleep(0.02)
            now -= 1
            return await super().complete(request)

    journal = open_journal()
    results = await scan(journal, [make_agent(journal, provider=Counts())], at_once=2)
    assert (len(results), most) == (5, 2)


async def test_a_cancelled_scan_stops_and_a_later_one_goes_on(open_journal):
    """Its model call was the second that got no reply, so the next one is held back for a while."""
    await crashed(open_journal(), "run-1", "email ada", ASKED)

    class Hangs(Model):
        async def complete(self, request: ModelRequest) -> ModelResponse:
            await asyncio.sleep(3600)
            raise AssertionError("cancelled above")

    journal = open_journal()
    with pytest.raises(TimeoutError):
        async with asyncio.timeout(0.5):
            await scan(journal, [make_agent(journal, provider=Hangs())])
    assert await scan(journal, [make_agent(journal)]) == []
    (result,) = await scan(journal, [make_agent(journal)], outage_wait=0)
    assert (result.stop_reason, sent) == (StopReason.ANSWER, ["ada"])


# ---- settings that cannot work ----------------------------------------------------------------


class NoLease:
    """A product's own journal, with the two methods every journal must have."""

    async def load(self, run_id: str) -> list[Record]:
        return []

    async def append(self, run_id: str, record: Record) -> None: ...


async def test_a_scan_that_could_not_be_safe_is_refused_before_it_starts():
    journal, other = MemoryJournal(), MemoryJournal()
    with pytest.raises(ConfigError, match=r"NoLease has no lease\(\)"):
        await scan(NoLease(), [])
    with pytest.raises(ConfigError, match="another journal object"):
        await scan(journal, [make_agent(journal), make_agent(other)])
    for at_once in (0, -1, True, 1.5):
        with pytest.raises(ConfigError, match="at_once"):
            await scan(journal, [], at_once=at_once)  # type: ignore[arg-type]
    for wait in (-1, float("nan"), float("inf"), True, "60"):
        with pytest.raises(ConfigError, match="outage_wait"):
            await scan(journal, [], outage_wait=wait)  # type: ignore[arg-type]
    with pytest.raises(ConfigError, match=r"NoLease has no unfinished\(\)"):
        await deploy_check(NoLease(), [])


# ---- before a deploy --------------------------------------------------------------------------


async def test_deploy_check_lists_the_open_runs_a_release_would_strand(open_journal):
    """Runs in the middle and runs that wait for a person; never the ones that have ended."""
    journal = open_journal()
    old = make_agent(journal, "v1")
    await crashed(journal, "in-the-middle", "email ada", ASKED)
    await old.arun("refund bob", run_id="waits")
    await old.arun("email cyd", run_id="ended")
    await crashed(journal, "of-v2", "email dan", ASKED, "v2")

    sent.clear()
    release = make_agent(system="v2")  # it needs no journal to be checked
    assert await deploy_check(journal, [release]) == ["in-the-middle", "waits"]
    assert await deploy_check(journal, [release, make_agent(system="v1")]) == []
    assert await deploy_check(journal, []) == ["in-the-middle", "of-v2", "waits"]
    assert sent == []  # it only read


async def test_a_run_whose_log_cannot_be_read_is_listed_and_not_continued(tmp_path, caplog):
    """Nobody can say that the release would continue it."""
    journal = JsonlJournal(tmp_path)
    await crashed(journal, "hurt", "email ada", ANSWERED)
    path = journal.path("hurt")
    path.write_bytes(path.read_bytes().replace(b'"turn":1', b'"turn":3', 1))
    with caplog.at_level(logging.WARNING, logger="meshloop.recovery"):
        assert await deploy_check(JsonlJournal(tmp_path), [make_agent()]) == ["hurt"]
        journal = JsonlJournal(tmp_path)
        assert await scan(journal, [make_agent(journal)]) == []
    assert "'hurt' cannot be read" in caplog.text and "'hurt' was not continued" in caplog.text
    assert {record.name for record in caplog.records} == {"meshloop.recovery"}


# ---- One store, or two ------------------------------------------------------------------------


async def test_an_agent_on_another_object_of_the_same_store_is_kept_from_beginning(open_journal):
    """The caller and the agent it runs often have a journal object each, on one directory, file or
    database. "No such run" then means as much as with one object: a cancel ends that run before it
    begins, and a process that was only frozen finds it ended."""

    class Boss(Model):
        async def complete(self, request: ModelRequest) -> ModelResponse:
            return calls(call("ask", {"input": "email ada"}, id="c1"))

    def boss(journal: LeasingJournal, below: LeasingJournal) -> Agent:
        tools = [make_agent(below).as_tool("ask", "Works.")]
        return Agent("boss", tools=tools, provider=Boss(), journal=journal, max_turns=1)

    memory, first = MemoryJournal(), open_journal()
    await boss(memory, memory).arun("go", run_id="boss")
    records = (await memory.load("boss"))[:STARTED]
    for record in records:
        await first.append("boss", record)
    sent.clear()
    started = records[-1].event
    assert isinstance(started, ToolStarted)
    cancel = asyncio.Event()
    cancel.set()
    ended = await boss(open_journal(), open_journal()).arun(run_id="boss", cancel=cancel)
    assert ended.stop_reason is StopReason.CANCELLED
    late = await make_agent(open_journal()).arun("email ada", run_id=started.idempotency_key)
    assert late.stop_reason is StopReason.CANCELLED and sent == []


async def test_two_journals_are_one_store_only_when_both_name_the_same_place(tmp_path):
    """When nothing says that they are one, they are two, and a person is asked what an agent did."""
    here, link = tmp_path / "here", tmp_path / "link"
    here.mkdir()
    link.symlink_to(here, target_is_directory=True)

    class Mine(JsonlJournal):
        """May keep its runs anywhere."""

    memory = MemoryJournal()
    assert same_store(memory, memory) and not same_store(memory, MemoryJournal())
    assert same_store(JsonlJournal(here), JsonlJournal(link))
    assert not same_store(JsonlJournal(here), JsonlJournal(tmp_path / "there"))
    assert not same_store(JsonlJournal(here), Mine(here))
    file = SqliteJournal(here / "runs.db")
    assert same_store(file, SqliteJournal(link / "runs.db"))
    assert not same_store(file, SqliteJournal(here / "other.db"))
    assert not same_store(file, JsonlJournal(here))
