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
import logging
import os
import sys
import time
from collections.abc import AsyncIterator, Callable, Sequence
from pathlib import Path

import pytest

from meshloop import (
    Agent,
    ConfigError,
    JsonlJournal,
    LogError,
    MemoryJournal,
    ModelRequest,
    ModelResponse,
    ProviderError,
    RunBusyError,
    StopReason,
    StorageError,
    ToolContext,
    tool,
)
from meshloop.agent import MODEL_ATTEMPTS
from meshloop.events import (
    CancelRequested,
    Event,
    ModelFailed,
    ModelRequested,
    ModelResponded,
    OutcomeRequested,
    Record,
    RunFinished,
    RunPaused,
    RunStarted,
    ToolFinished,
    ToolStarted,
)
from meshloop.journal import LeasingJournal
from meshloop.journal_sqlite import SqliteJournal
from meshloop.recovery import deploy_check, scan
from meshloop.testing import call, calls, reply
from meshloop.tools import idempotency_key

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
    await journal.append(run_id, Record(seq=len(await journal.load(run_id)), event=event))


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


async def test_a_cancelled_scan_stops_and_the_next_one_goes_on(open_journal):
    await crashed(open_journal(), "run-1", "email ada", ASKED)

    class Hangs(Model):
        async def complete(self, request: ModelRequest) -> ModelResponse:
            await asyncio.sleep(3600)
            raise AssertionError("cancelled above")

    journal = open_journal()
    with pytest.raises(TimeoutError):
        async with asyncio.timeout(0.5):
            await scan(journal, [make_agent(journal, provider=Hangs())])
    (result,) = await scan(journal, [make_agent(journal)])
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
