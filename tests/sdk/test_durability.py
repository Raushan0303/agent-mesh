"""Durability: what a run's log promises when a process crashes, two callers race, a task is
cancelled in the middle of a write, or a deploy lands between a pause and its resume.

Every test here started as an attack on the event log, written to break it: a crash at a
chosen write, a double-clicked Approve, a status check on a run that is still working, a
cancel while the disk is slow, a log edited by hand. Each now states the rule that holds.

As in test_agent.py, every await sits under asyncio.timeout, so a bug fails instead of hanging.
"""

import asyncio
import contextlib
import errno
import logging
import os
import re
import sys
import threading
import time
import uuid
import warnings
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import pytest

try:
    import fcntl
except ImportError:  # Windows
    fcntl = None

import meshloop.agent
import meshloop.journal
import meshloop.tools
from meshloop import (
    Agent,
    ApprovalDecided,
    ApprovalRequested,
    CancelRequested,
    ConfigError,
    Hooks,
    JsonlJournal,
    LogError,
    MemoryJournal,
    ModelFailed,
    ModelRequested,
    ModelResponded,
    OutcomeRequested,
    OutcomeUnknown,
    Price,
    ProviderError,
    Record,
    ReplayError,
    RunBusyError,
    RunFinished,
    RunStarted,
    StopReason,
    StorageError,
    ToolCall,
    ToolContext,
    ToolFinished,
    ToolOutcome,
    ToolStarted,
    Usage,
    tool,
)
from meshloop._controls import as_decisions
from meshloop.agent import IDEMPOTENT_ATTEMPTS, MODEL_ATTEMPTS
from meshloop.events import RunResumed
from meshloop.journal_sqlite import SqliteJournal
from meshloop.state import RunState
from meshloop.testing import FakeLLM, call, calls, reply
from meshloop.tools import idempotency_key, in_flight
from meshloop.types import AssistantMessage, ModelResponse, SystemMessage, ToolMessage

pytestmark = pytest.mark.asyncio

OBSERVER_DOWN = (
    "an on_event that raises each time keeps no cut-off run from going on: what the next process "
    "did is stored before the exception reaches its caller"
)
TIMEOUT_S = 5.0  # every test takes well under a second; this only turns a hang into a failure


class Crash(BaseException):
    """The process dying at this exact point. A BaseException, like KeyboardInterrupt, so
    nothing in the SDK can mistake it for a tool error and carry on."""


class CrashAfter(Hooks):
    """Kills the "process" right after the first event of one type is stored."""

    def __init__(self, event_type: type) -> None:
        self.event_type, self.fired = event_type, False

    def on_event(self, run_id, record):
        if isinstance(record.event, self.event_type) and not self.fired:
            self.fired = True
            raise Crash()


class YieldingJournal(MemoryJournal):
    """A MemoryJournal that yields to the event loop on every call, as any real async
    backend does (a database driver, an HTTP log service). Each call is still atomic."""

    async def load(self, run_id):
        await asyncio.sleep(0)
        return await super().load(run_id)

    async def append(self, run_id, record):
        await asyncio.sleep(0)
        await super().append(run_id, record)


class PlainJournal:
    """Only load and append, no lease: what a journal someone writes for their own database
    may look like. It wraps a real journal for storage."""

    def __init__(self, inner=None) -> None:
        self.inner = inner if inner is not None else YieldingJournal()

    async def load(self, run_id):
        return await self.inner.load(run_id)

    async def append(self, run_id, record):
        await self.inner.append(run_id, record)


class SlowDisk(PlainJournal):
    """The first write of one event type takes `delay` seconds in a worker thread, like a
    disk that stalls. `stalled` is set the moment that write starts."""

    def __init__(self, inner, event_type: type, delay: float) -> None:
        super().__init__(inner)
        self.event_type, self.delay = event_type, delay
        self.stalled = asyncio.Event()

    async def append(self, run_id, record):
        if self.delay and isinstance(record.event, self.event_type):
            delay, self.delay = self.delay, 0.0
            self.stalled.set()
            await asyncio.to_thread(time.sleep, delay)
        await self.inner.append(run_id, record)


@pytest.fixture(params=["memory", "no-lease", "jsonl", "sqlite"])
def journal(request, tmp_path):
    """One of each kind of journal: one with an in-process lease, one with no lease at all
    (the agent then guards the run itself), and the two file journals."""
    if request.param == "memory":
        yield YieldingJournal()
    elif request.param == "no-lease":
        yield PlainJournal()
    elif request.param == "jsonl":
        yield JsonlJournal(tmp_path)
    else:
        journal = SqliteJournal(tmp_path / "runs.db")
        yield journal
        journal.close()


def event_types(records) -> list[str]:
    return [r.event.type for r in records]


@tool
def noop() -> str:
    """Do nothing."""
    return "ok"


@pytest.fixture
def registry(monkeypatch):
    """An in-flight registry (meshloop.tools.in_flight) of this test's own. The tool runner
    records into it a side-effecting sync call whose deadline passes, or whose run is
    cancelled, while its thread runs on (ADR 0007 I), and settles the record when the thread
    ends: a record one test leaves behind never reaches another."""
    records: dict = {}
    monkeypatch.setattr(meshloop.tools, "_in_flight", records)
    return records


class SeenAttempts(Hooks):
    """Keeps the attempt number each result was shown to after_tool with."""

    def __init__(self) -> None:
        self.seen: list[tuple[str, int]] = []

    def after_tool(self, call, result, ctx):
        self.seen.append((call.id, ctx.attempt))


def watch_in_flight(monkeypatch) -> tuple[threading.Event, list]:
    """Set an event when the agent first asks the registry about a call, and keep each
    record it got back with whether that record's thread had ended by then."""
    looked, seen = threading.Event(), []
    real_in_flight = meshloop.agent.in_flight

    def watched(key):
        entry = real_in_flight(key)
        seen.append((entry, entry.done() if entry is not None else None))
        looked.set()
        return entry

    monkeypatch.setattr(meshloop.agent, "in_flight", watched)
    return looked, seen


@pytest.fixture
def back_offs(monkeypatch):
    """The waits the agent makes before it runs a call again (meshloop.agent._sleep),
    recorded instead of slept, so no test waits for real."""
    waits: list[float] = []

    async def recorded(seconds: float) -> None:
        waits.append(seconds)

    monkeypatch.setattr(meshloop.agent, "_sleep", recorded)
    return waits


# ---------------------------------------------------------------------------------------------
# 1. A crash at a chosen point resumes cleanly
# ---------------------------------------------------------------------------------------------


@pytest.mark.proof("a crash at any write resumes without repeating work the log records")
async def test_a_crash_right_after_a_reply_is_stored_never_asks_the_model_for_it_again(tmp_path):
    """The process dies the moment the model's reply is on disk. The resumed run (a new process: a new journal over the same folder) reads that reply back and runs its tool call, so a reply that was paid for is never bought twice."""
    llm = FakeLLM(calls(call("noop", id="c1")), reply("done"))
    crashing = Agent(
        "fake",
        provider=llm,
        tools=[noop],
        journal=JsonlJournal(tmp_path),
        hooks=[CrashAfter(ModelResponded)],
    )
    resumer = Agent("fake", provider=llm, tools=[noop], journal=JsonlJournal(tmp_path))
    async with asyncio.timeout(TIMEOUT_S):
        with pytest.raises(Crash):
            await crashing.arun("go", run_id="r")
        resumed = await resumer.arun(run_id="r")
    assert resumed.answer == "done"
    assert llm.calls_made == 2  # one reply asked for the tool, one answered; none was repeated


@pytest.mark.proof("on_event is called at most once per event, even across a crash")
async def test_on_event_is_at_most_once_across_a_crash():
    """CHAOS-11: the process dies after the model's reply is stored and before on_event has seen it. The resumed run cannot know whether the observer got it, and does not deliver it again: delivery is at most once, never twice. An exporter that must see every event dedupes on (run_id, seq) and reads the journal to fill the gap."""
    delivered: list[tuple[str, int]] = []

    def export(run_id, record):
        delivered.append((run_id, record.seq))

    journal = MemoryJournal()
    llm = FakeLLM(calls(call("noop", id="c1")), reply("done"))
    crashing = Agent(
        "fake",
        provider=llm,
        tools=[noop],
        journal=journal,
        hooks=[CrashAfter(ModelResponded)],  # dies before on_event is called for the reply
        on_event=export,
    )
    resumer = Agent("fake", provider=llm, tools=[noop], journal=journal, on_event=export)
    async with asyncio.timeout(TIMEOUT_S):
        with pytest.raises(Crash):
            await crashing.arun("go", run_id="r")
        done = await resumer.arun(run_id="r")
        records = await journal.load("r")
    reply_seq = next(r.seq for r in records if isinstance(r.event, ModelResponded))
    assert done.stop_reason is StopReason.ANSWER
    assert [("r", r.seq) for r in records if ("r", r.seq) not in delivered] == [("r", reply_seq)]
    assert len(set(delivered)) == len(delivered)  # nothing was delivered twice


@pytest.mark.proof("a crash at any write resumes without repeating work the log records")
async def test_a_torn_last_record_is_dropped_and_its_step_worked_out_again(tmp_path):
    """A crash halfway through writing the last record leaves half a line. That record was never acknowledged, so nothing acted on it: loading drops it, and the resumed run reaches the same ending from the rest of the log without calling the model."""
    journal = JsonlJournal(tmp_path)
    idle = FakeLLM()
    async with asyncio.timeout(TIMEOUT_S):
        first = await Agent("fake", provider=FakeLLM("the answer"), journal=journal).arun(
            "q", run_id="r"
        )
        path = journal.path("r")
        path.write_bytes(path.read_bytes()[:-20])  # cut into the last line: run_finished
        again = await Agent("fake", provider=idle, journal=JsonlJournal(tmp_path)).arun(run_id="r")
        records = await JsonlJournal(tmp_path).load("r")
    assert again.answer == first.answer == "the answer"
    assert idle.calls_made == 0
    assert event_types(records) == [
        "run_started",
        "model_requested",
        "model_responded",
        "run_finished",
    ]


@pytest.mark.proof("a side effect cut off by a crash is never run again blindly")
async def test_a_crash_after_the_first_intent_record_pauses_instead_of_guessing():
    """Two emails in one turn; the process dies right after the first one's tool_started is stored, before it is sent. From the log, that email may have gone out, so the resumed run sends nothing and asks a person. Erring this way can cost a person a minute; the other way, it sends an email twice."""
    sent: list[str] = []

    @tool(side_effect=True)
    async def send(to: str) -> str:
        """Send an email."""
        sent.append(to)
        return "sent"

    journal = MemoryJournal()
    llm = FakeLLM(
        calls(
            call("send", {"to": "a@example.com"}, id="c1"),
            call("send", {"to": "b@example.com"}, id="c2"),
        ),
        reply("Both emails are out."),
    )
    crashing = Agent(
        "fake", provider=llm, tools=[send], journal=journal, hooks=[CrashAfter(ToolStarted)]
    )
    agent = Agent("fake", provider=llm, tools=[send], journal=journal)
    async with asyncio.timeout(TIMEOUT_S):
        with pytest.raises(Crash):
            await crashing.arun("email a and b", run_id="r")
        paused = await agent.arun(run_id="r")
        unknown = [c.id for c in paused.unknown_outcomes]
        done = await agent.arun(
            run_id="r",
            outcomes={cid: "Not sent: the mail server has no record." for cid in unknown},
        )
    assert paused.stop_reason is StopReason.OUTCOME_UNKNOWN and "c1" in unknown
    # Whether c2's intent record landed before the crash stopped the turn depends on task
    # scheduling. Either way the rule holds: a call that may have run never runs again, and
    # only a call that never started may run now.
    assert sent == ([] if "c2" in unknown else ["b@example.com"])
    assert done.stop_reason is StopReason.ANSWER


# ---------------------------------------------------------------------------------------------
# 2. One caller drives a run at a time
# ---------------------------------------------------------------------------------------------


@pytest.mark.proof("two callers that reach the same step perform it once")
async def test_a_double_submitted_approval_pays_once(journal):
    """A double-clicked Approve sends two arun calls with the same approval at the same moment. The run's lease lets one through and the other gets RunBusyError at once, so the payment happens once. A late third click is a harmless repeat of a decision already made."""
    paid: list[int] = []

    @tool(requires_approval=True)
    async def pay(amount: int) -> str:
        """Pay an amount in USD."""
        paid.append(amount)
        await asyncio.sleep(0.01)
        return "paid"

    llm = FakeLLM(calls(call("pay", {"amount": 5}, id="c1")), reply("Paid $5."))
    agent = Agent("fake", provider=llm, tools=[pay], journal=journal)
    async with asyncio.timeout(TIMEOUT_S):
        assert (await agent.arun("pay 5", run_id="r")).stop_reason is StopReason.NEEDS_APPROVAL
        outcomes = await asyncio.gather(
            agent.arun(run_id="r", approvals={"c1": True}),
            agent.arun(run_id="r", approvals={"c1": True}),
            return_exceptions=True,
        )
        late = await agent.arun(run_id="r", approvals={"c1": True})
    busy = [o for o in outcomes if isinstance(o, RunBusyError)]
    done = [o for o in outcomes if not isinstance(o, BaseException)]
    assert paid == [5]
    assert len(busy) == 1 and len(done) == 1, outcomes
    assert done[0].stop_reason is StopReason.ANSWER and late == done[0]


async def test_a_status_check_on_a_live_run_neither_ends_it_nor_waits_for_it(journal):
    """A dashboard reads a run while its email tool is running. aget answers at once: not finished (stop_reason None), the call started and has no result yet, and it writes nothing. A second arun gets RunBusyError instead of mistaking the running call for a crash."""
    started, release = asyncio.Event(), asyncio.Event()

    @tool(side_effect=True)
    async def send(to: str) -> str:
        """Send an email."""
        started.set()
        await release.wait()
        return "sent"

    llm = FakeLLM(calls(call("send", {"to": "a@example.com"}, id="c1")), reply("Sent."))
    agent = Agent("fake", provider=llm, tools=[send], journal=journal)
    async with asyncio.timeout(TIMEOUT_S):
        live = asyncio.create_task(agent.arun("email a", run_id="r"))
        await started.wait()
        peek = await agent.aget("r")
        with pytest.raises(RunBusyError):
            await agent.arun(run_id="r")
        release.set()
        done = await live
    assert peek is not None and peek.stop_reason is None and not peek.paused
    assert [c.id for c in peek.unknown_outcomes] == ["c1"]  # started, no result yet
    assert done.stop_reason is StopReason.ANSWER
    assert done.events[: len(peek.events)] == peek.events  # the peek added nothing to the log


HOW_ARUN_ENDS = ["paused", "raised", "crashed", "finished"]


@pytest.mark.parametrize("ending", HOW_ARUN_ENDS)
async def test_the_lease_is_released_however_arun_ends(ending, tmp_path):
    """Whether arun returns paused, raises on bad input, dies in a hook or finishes, the run is free again afterwards, including for a second journal over the same folder (another process)."""
    hooks = [CrashAfter(ApprovalRequested)] if ending == "crashed" else []

    @tool(requires_approval=True)
    def pay(amount: int) -> str:
        """Pay an amount in USD."""
        return "paid"

    script = [calls(call("pay", {"amount": 5}, id="c1")), reply("Paid.")]
    first = Agent(
        "fake", provider=FakeLLM(*script), tools=[pay], journal=JsonlJournal(tmp_path), hooks=hooks
    )
    async with asyncio.timeout(TIMEOUT_S):
        if ending == "crashed":
            with pytest.raises(Crash):
                await first.arun("pay 5", run_id="r")
        else:
            assert (await first.arun("pay 5", run_id="r")).paused
        if ending == "raised":
            with pytest.raises(ValueError):
                await first.arun(run_id="r", approvals={"no-such-call": True})
        if ending == "finished":
            assert (await first.arun(run_id="r", approvals={"c1": True})).ok
        other = Agent(
            "fake", provider=FakeLLM(*script[1:]), tools=[pay], journal=JsonlJournal(tmp_path)
        )
        again = await other.arun(run_id="r", approvals={"c1": True})  # no RunBusyError
    assert again.ok


async def test_aget_reads_a_run_without_ever_writing_to_it(tmp_path):
    """aget of an unknown run is None and creates no file. Of a paused run it is the same result arun returned. It never calls the model, so it is safe in a request handler."""
    journal = JsonlJournal(tmp_path)

    @tool(requires_approval=True)
    def pay(amount: int) -> str:
        """Pay an amount in USD."""
        return "paid"

    agent = Agent(
        "fake",
        provider=FakeLLM(calls(call("pay", {"amount": 5}, id="c1"))),
        tools=[pay],
        journal=journal,
    )
    async with asyncio.timeout(TIMEOUT_S):
        assert await agent.aget("never-started") is None
        assert list(tmp_path.iterdir()) == []
        paused = await agent.arun("pay 5", run_id="r")
        assert await agent.aget("r") == paused
        sync_view = await asyncio.to_thread(agent.get, "r")  # get() is the blocking form
    assert sync_view == paused and paused.stop_reason is StopReason.NEEDS_APPROVAL
    assert [c.id for c in paused.pending_approvals] == ["c1"]


async def test_a_call_for_a_run_that_does_not_exist_leaves_nothing_behind(tmp_path):
    """JOURNAL-M1: approve links from a crawler, stale bookmarks or an attacker name runs that do not exist. Each such arun raises ValueError, and since the log is read before any lease is taken (a lease can create a lock file that is never deleted), the journal's folder is not even created: a flood of them cannot fill a disk with lock files."""
    folder = tmp_path / "logs"
    agent = Agent("fake", provider=FakeLLM(), journal=JsonlJournal(folder))
    async with asyncio.timeout(TIMEOUT_S):
        for _ in range(100):
            with pytest.raises(ValueError, match="input= is required to start a new run"):
                await agent.arun(run_id=uuid.uuid4().hex, approvals={"c1": True})
        with pytest.raises(ValueError, match="input= is required to start a new run"):
            await agent.arun(run_id="nobody", outcomes={"c1": "sent"})
    assert not folder.exists()


@pytest.mark.skipif(
    sys.platform == "win32" or getattr(os, "geteuid", lambda: 1)() == 0,
    reason="POSIX file modes, which root does not obey",
)
async def test_a_finished_run_is_answered_from_its_log_without_a_lease(tmp_path):
    """JOURNAL-M1 (with JOURNAL-12): a finished run is read back without taking the lease, so the logs served from a read-only folder (here mode 0555, holding no lock files) still answer every finished run, and a status page asking for one writes nothing."""
    folder = tmp_path / "logs"
    async with asyncio.timeout(TIMEOUT_S):
        first = await Agent(
            "fake", provider=FakeLLM("the answer"), journal=JsonlJournal(folder)
        ).arun("q", run_id="r")
        for lock in folder.glob("*.lock"):
            lock.unlink()
        folder.chmod(0o555)
        try:
            again = await Agent("fake", provider=FakeLLM(), journal=JsonlJournal(folder)).arun(
                run_id="r"
            )
        finally:
            folder.chmod(0o755)
    assert again == first and again.answer == "the answer"
    assert not list(folder.glob("*.lock"))


async def test_a_run_reports_a_pause_for_a_person_only_once_its_log_records_it():
    """A side effect cut off by a crash: until something resumes the run, aget cannot know whether the call is running or dead, and says so (stop_reason None). The resume decides only a person can tell, writes outcome_requested, and from then on every reader sees outcome_unknown."""

    @tool(side_effect=True)
    async def send(to: str) -> str:
        """Send an email."""
        raise Crash()  # the process dies mid-send

    journal = MemoryJournal()
    agent = Agent(
        "fake",
        provider=FakeLLM(calls(call("send", {"to": "a@example.com"}, id="c1"))),
        tools=[send],
        journal=journal,
    )
    async with asyncio.timeout(TIMEOUT_S):
        with pytest.raises(Crash):
            await agent.arun("email a", run_id="r")
        before = await agent.aget("r")
        paused = await agent.arun(run_id="r")
        resumed_again = await agent.arun(run_id="r")  # nobody answered yet: still paused
        after = await agent.aget("r")
        records = await journal.load("r")
    assert before.stop_reason is None and [c.id for c in before.unknown_outcomes] == ["c1"]
    assert paused.stop_reason is StopReason.OUTCOME_UNKNOWN and after == paused == resumed_again
    assert event_types(records).count("outcome_requested") == 1  # asked once, not per resume


class LoadedEarlier(PlainJournal):
    """A second worker's view of a run on a journal without a lease: it read the log before
    the first worker's latest record reached it, and writes on from what it read."""

    def __init__(self, inner, records) -> None:
        super().__init__(inner)
        self.records = list(records)

    async def load(self, run_id):
        return list(self.records)


@pytest.mark.proof("two callers that reach the same step perform it once")
async def test_two_workers_that_reach_the_same_model_call_send_it_once():
    """Two workers drive one run through a journal without a lease, and both read its log before either wrote the next record, so both decide to call the model. Each writes model_requested before sending, with a random attempt_id, so the second worker's record differs from the first's at the same seq: the journal refuses it (LogError) and the second worker sends nothing. Were the two records the same, the journal would take the second for a harmless retry of the first, and the call would be paid for twice."""
    store = MemoryJournal()
    first = Agent(
        "fake",
        provider=FakeLLM(),
        journal=PlainJournal(store),
        hooks=[CrashAfter(ModelRequested)],  # stopped as it sends: its request is stored
    )
    llm = FakeLLM(reply("Hello."))
    async with asyncio.timeout(TIMEOUT_S):
        with pytest.raises(Crash):
            await first.arun("hi", run_id="r")
        records = await store.load("r")
        second = Agent("fake", provider=llm, journal=LoadedEarlier(store, records[:1]))
        with pytest.raises(LogError, match="different event"):
            await second.arun(run_id="r")
        after = await store.load("r")
    assert event_types(after) == ["run_started", "model_requested"] and llm.calls_made == 0
    attempt_id = after[1].event.attempt_id
    assert len(attempt_id) == 32 and int(attempt_id, 16) >= 0  # uuid4().hex


@pytest.mark.proof("two callers that reach the same step perform it once")
async def test_two_workers_that_reach_the_same_side_effect_run_it_once():
    """CHAOS-1: the same race one step later. Both workers read the log before either started the email, so both decide to send it. Each start is written before its tool runs, with a random attempt_id, so the second worker's tool_started differs from the first's at the same seq: the journal refuses it (LogError) and the second worker never sends. Were the two records equal, the journal would take the second for a harmless retry, and the email would go out twice."""
    sent: list[str] = []

    @tool(side_effect=True)
    def send(to: str) -> str:
        """Send an email."""
        sent.append(to)
        return "sent"

    store = MemoryJournal()
    first = Agent(
        "fake",
        provider=FakeLLM(calls(call("send", {"to": "a@example.com"}, id="c1"))),
        tools=[send],
        journal=PlainJournal(store),
        hooks=[CrashAfter(ToolStarted)],  # stopped as it sends: its start is stored
    )
    async with asyncio.timeout(TIMEOUT_S):
        with pytest.raises(Crash):
            await first.arun("email a", run_id="r")
        records = await store.load("r")
        second = Agent(
            "fake", provider=FakeLLM(), tools=[send], journal=LoadedEarlier(store, records[:-1])
        )
        with pytest.raises(LogError, match="different event"):
            await second.arun(run_id="r")
        after = await store.load("r")
    assert after == records and event_types(after)[-1] == "tool_started"
    assert sent == []  # the first worker stopped before sending; the second never got there
    attempt_id = after[-1].event.attempt_id
    assert len(attempt_id) == 32 and int(attempt_id, 16) >= 0  # uuid4().hex


async def test_a_retried_write_of_the_same_start_is_the_same_record(journal):
    """CHAOS-1, the other half: a write retried because its answer was lost sends the very same record, attempt_id and all, and the journal takes it as a harmless repeat. Only another start of the call (another attempt_id) is refused."""
    fingerprint = Agent("fake", provider=FakeLLM(), tools=[noop]).fingerprint
    begin = [start(fingerprint), responded(1, C1)]
    started = Record(seq=2, event=STARTED_C1.model_copy(update={"attempt_id": uuid.uuid4().hex}))
    other = Record(seq=2, event=STARTED_C1.model_copy(update={"attempt_id": uuid.uuid4().hex}))
    async with asyncio.timeout(TIMEOUT_S):
        for seq, event in enumerate(begin):
            await journal.append("r", Record(seq=seq, at=time.time(), event=event))
        await journal.append("r", started)
        await journal.append("r", started)  # the retry
        with pytest.raises(LogError, match="different event"):
            await journal.append("r", other)
        stored = await journal.load("r")
    assert [r.event for r in stored] == [*begin, started.event]


async def test_journal_objects_over_one_store_still_let_one_caller_drive_a_run(caplog, monkeypatch):
    """CORE-2, SURF-1: a web app that builds a journal object per request has two lease-less journals over one store. The agent's own guard is keyed by run id, not by journal object, so a double-clicked Approve still gets one RunBusyError and pays once. A warning says, once, that this guard covers one process only."""
    monkeypatch.setattr(meshloop.agent, "_warned", set())
    paid: list[int] = []

    @tool(requires_approval=True)
    async def pay(amount: int) -> str:
        """Pay an amount in USD."""
        paid.append(amount)
        await asyncio.sleep(0.01)
        return "paid"

    store = YieldingJournal()
    llm = FakeLLM(calls(call("pay", {"amount": 5}, id="c1")), reply("Paid $5."))

    def per_request() -> Agent:
        return Agent("fake", provider=llm, tools=[pay], journal=PlainJournal(store))

    with caplog.at_level(logging.WARNING, logger="meshloop.agent"):
        async with asyncio.timeout(TIMEOUT_S):
            assert (await per_request().arun("pay 5", run_id="r")).paused
            outcomes = await asyncio.gather(
                per_request().arun(run_id="r", approvals={"c1": True}),
                per_request().arun(run_id="r", approvals={"c1": True}),
                return_exceptions=True,
            )
    busy = [o for o in outcomes if isinstance(o, RunBusyError)]
    done = [o for o in outcomes if not isinstance(o, BaseException)]
    assert paid == [5]
    assert len(busy) == 1 and len(done) == 1, outcomes
    assert sum("has no lease()" in r.getMessage() for r in caplog.records) == 1


@pytest.mark.skipif(not hasattr(os, "fork"), reason="POSIX only: os.fork")
async def test_a_forked_child_inherits_no_run_guard_and_no_held_lock():
    """CHAOS-8 (the agent's half): a worker forked while this process drives a run on a lease-less journal drives none of its parent's runs, so it must not see that run as busy, nor inherit the guard's lock held by a thread that does not exist in the child (it would deadlock on its first run). The agent resets both in the child."""
    async with meshloop.agent._local_lease(PlainJournal(), "r"):
        with meshloop.agent._local_leases_lock, warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)  # forking a process with threads
            pid = os.fork()
            if pid == 0:  # the child: answer through the exit code, and leave at once
                code = 1
                try:
                    lock = meshloop.agent._local_leases_lock
                    if not meshloop.agent._local_leases and lock.acquire(timeout=1):
                        code = 0
                finally:
                    os._exit(code)
        _, status = await asyncio.to_thread(os.waitpid, pid, 0)
    assert os.waitstatus_to_exitcode(status) == 0


# ---------------------------------------------------------------------------------------------
# 3. Cancellation
# ---------------------------------------------------------------------------------------------


async def test_cancelling_a_run_while_its_reply_is_being_written_loses_nothing(tmp_path):
    """task.cancel() lands while the model's reply is being written to a slow disk. The write is let finish before the cancellation goes through, so the log and the run's own state never disagree: the resumed run reads the paid-for reply back, and the log stays readable."""
    disk = SlowDisk(JsonlJournal(tmp_path), ModelResponded, delay=0.3)
    llm = FakeLLM(reply("first answer"), reply("second answer"))
    agent = Agent("fake", provider=llm, journal=disk)
    async with asyncio.timeout(TIMEOUT_S):
        task = asyncio.create_task(agent.arun("hi", run_id="r"))
        await disk.stalled.wait()  # the model has answered; its reply is being written
        assert llm.calls_made == 1
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        resumed = await agent.arun(run_id="r")
        records = await JsonlJournal(tmp_path).load("r")
    assert resumed.answer == "first answer" and llm.calls_made == 1
    assert event_types(records) == [
        "run_started",
        "model_requested",
        "model_responded",
        "run_finished",
    ]


async def test_a_cancel_waits_for_the_write_in_flight_however_long_the_disk_stalls(tmp_path):
    """CHAOS-12: task.cancel() lands while the reply is being written to a disk that stalls for 0.3 s. A thread cannot be stopped, and a state that fell behind its log would reuse a seq, so the cancel takes effect only once the write is done: it takes at least as long as the stall. A caller that must stop sooner stops waiting on the task; it cannot make the write stop."""
    disk = SlowDisk(JsonlJournal(tmp_path), ModelResponded, delay=0.3)
    agent = Agent("fake", provider=FakeLLM(reply("first answer")), journal=disk)
    async with asyncio.timeout(TIMEOUT_S):
        task = asyncio.create_task(agent.arun("hi", run_id="r"))
        await disk.stalled.wait()
        began = time.perf_counter()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        waited = time.perf_counter() - began
        records = await JsonlJournal(tmp_path).load("r")
    assert waited >= 0.25, f"the cancel took {waited:.2f} s, less than the stalled write"
    assert event_types(records)[-1] == "model_responded"  # the write finished, then the cancel


async def test_an_event_stored_while_the_run_is_cancelled_still_reaches_on_event():
    """SURF-11 (p09): a cancel lands while the model's reply is being written. The write is let finish, so the reply is in the log, and on_event still gets it before the cancellation goes through: an exporter never misses a stored event because of when a cancel came."""
    seen: list[tuple[int, str]] = []
    disk = SlowDisk(MemoryJournal(), ModelResponded, delay=0.05)
    agent = Agent(
        "fake",
        provider=FakeLLM(reply("first answer")),
        journal=disk,
        on_event=lambda run_id, record: seen.append((record.seq, record.event.type)),
    )
    async with asyncio.timeout(TIMEOUT_S):
        task = asyncio.create_task(agent.arun("hi", run_id="r"))
        await disk.stalled.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        stored = [(r.seq, r.event.type) for r in await disk.load("r")]
    assert stored[-1] == (2, "model_responded")
    assert seen == stored


async def test_a_hook_that_fails_on_an_event_stored_during_a_cancel_never_replaces_the_cancellation(
    caplog,
):
    """SURF-11: a cancel lands while the model's reply is being written, and a metrics hook raises when that reply is shown to it. The task was cancelled, so it must still end with CancelledError: a KeyError in its place would read as a crash in the agent, and whatever waits for the cancellation (a request handler, asyncio.timeout, TaskGroup) would never see it. The hook's error is logged instead, and the reply is in the log."""

    class BrokenMetrics(Hooks):
        def on_event(self, run_id, record):
            if isinstance(record.event, ModelResponded):
                raise KeyError("metrics label")

    disk = SlowDisk(MemoryJournal(), ModelResponded, delay=0.05)
    agent = Agent(
        "fake", provider=FakeLLM(reply("first answer")), journal=disk, hooks=[BrokenMetrics()]
    )
    with caplog.at_level(logging.WARNING, logger="meshloop.agent"):
        async with asyncio.timeout(TIMEOUT_S):
            task = asyncio.create_task(agent.arun("hi", run_id="r"))
            await disk.stalled.wait()
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            stored = [r.event.type for r in await disk.load("r")]
    assert stored[-1] == "model_responded"
    (logged,) = [r for r in caplog.records if "while the run was being cancelled" in r.getMessage()]
    assert "goes on: KeyError: " in logged.getMessage()


@pytest.mark.parametrize(
    "rules", [{"side_effect": True}, {"idempotent": True}], ids=["side effect", "idempotent"]
)
@pytest.mark.proof("a side effect cut off by a crash is never run again blindly")
async def test_an_unknown_outcome_comes_before_a_cancel(rules):
    """CORE-5, CORE-M1: a run with a cut-off side effect is resumed with cancel already set. Ending the run there would bury an email nobody has checked, so it pauses for the outcome first, even when the tool is idempotent and could otherwise simply run again. The cancel is written down (cancel_requested), so once a person reports the outcome, from a call that carries no cancel at all (it usually comes from another request), the run ends as cancelled instead of carrying on."""
    sent: list[str] = []

    @tool(**rules)
    async def send(to: str) -> str:
        """Send an email."""
        sent.append(to)
        raise Crash()

    stop = asyncio.Event()
    stop.set()
    agent = Agent(
        "fake",
        provider=FakeLLM(calls(call("send", {"to": "a@example.com"}, id="c1"))),
        tools=[send],
    )
    async with asyncio.timeout(TIMEOUT_S):
        with pytest.raises(Crash):
            await agent.arun("email a", run_id="r")
        paused = await agent.arun(run_id="r", cancel=stop)
        cancelled = await agent.arun(run_id="r", outcomes={"c1": "Sent."})
    assert paused.stop_reason is StopReason.OUTCOME_UNKNOWN
    assert "cancel requested" in (paused.error or "")
    assert cancelled.stop_reason is StopReason.CANCELLED and cancelled.error is None
    assert sum(isinstance(e, CancelRequested) for e in cancelled.events) == 1
    assert sent == ["a@example.com"]


@pytest.mark.parametrize(
    "rules", [{"side_effect": True}, {"idempotent": True}], ids=["side effect", "idempotent"]
)
async def test_a_stop_pressed_while_a_send_times_out_ends_the_run_once_the_send_is_reported(rules):
    """CORE-M1 (m01), CORE-5 (v05): an agent is sending two emails, and the user presses Stop while the first send times out. The run pauses for a person rather than bury that email (an idempotent one is not sent again either: the run is stopping), and the Stop is in the log. An operator checks the mail server and reports the first email from another request, with no cancel event: the run ends as cancelled, and the second email, the one Stop was pressed to prevent, is never sent."""
    stop = asyncio.Event()
    sent: list[str] = []

    @tool(timeout_s=0.05, **rules)
    async def send(to: str) -> str:
        """Send an email."""
        sent.append(to)
        if to == "first":
            stop.set()  # the user presses Stop while this send hangs
            await asyncio.sleep(1)
        return "sent"

    llm = FakeLLM(
        calls(call("send", {"to": "first"}, id="s1")),
        calls(call("send", {"to": "second"}, id="s2")),
        reply("Both are out."),
    )
    agent = Agent("fake", provider=llm, tools=[send])
    async with asyncio.timeout(TIMEOUT_S):
        paused = await agent.arun("email both", run_id="r", cancel=stop)
        done = await agent.arun(run_id="r", outcomes={"s1": "Sent: message id 4711."})
    assert paused.stop_reason is StopReason.OUTCOME_UNKNOWN
    assert [c.id for c in paused.unknown_outcomes] == ["s1"]
    assert done.stop_reason is StopReason.CANCELLED
    assert sent == ["first"] and llm.calls_made == 1


# ---------------------------------------------------------------------------------------------
# 4. The log decides, not the code deployed today
# ---------------------------------------------------------------------------------------------


def make_pay(paid: list[int], **rules):
    @tool(name="pay", **rules)
    def pay(amount: int) -> str:
        """Pay an amount in USD."""
        paid.append(amount)
        return "paid"

    return pay


async def test_a_deploy_that_drops_an_approval_rule_cannot_resume_a_paused_run():
    """A run paused for approval; then a deploy removes requires_approval from the tool. Tool rules are part of the run's fingerprint, so the new code refuses to continue the old run (ReplayError) instead of paying without the approval the run asked for."""
    paid: list[int] = []
    journal = MemoryJournal()
    old = Agent(
        "fake",
        provider=FakeLLM(calls(call("pay", {"amount": 5}, id="c1"))),
        tools=[make_pay(paid, requires_approval=True)],
        journal=journal,
    )
    new = Agent(
        "fake",
        provider=FakeLLM("done"),
        tools=[make_pay(paid, requires_approval=False)],
        journal=journal,
    )
    async with asyncio.timeout(TIMEOUT_S):
        assert (await old.arun("pay 5", run_id="r")).paused
        with pytest.raises(ReplayError, match="tool rules"):
            await new.arun(run_id="r")
    assert old.fingerprint != new.fingerprint and paid == []


async def test_a_deploy_that_drops_a_side_effect_flag_cannot_rerun_a_cut_off_call():
    """A side effect cut off by a crash; then a deploy marks the tool read-only. The new code cannot treat the call as safe to repeat: the fingerprint differs and the resume is refused."""
    sent: list[int] = []

    async def crashing_pay(amount: int) -> str:
        """Pay an amount in USD."""
        sent.append(amount)
        raise Crash()

    journal = MemoryJournal()
    llm = FakeLLM(calls(call("pay", {"amount": 5}, id="c1")), reply("done"))
    old = Agent(
        "fake",
        provider=llm,
        tools=[tool(name="pay", side_effect=True)(crashing_pay)],
        journal=journal,
    )
    new = Agent("fake", provider=llm, tools=[make_pay(sent)], journal=journal)
    async with asyncio.timeout(TIMEOUT_S):
        with pytest.raises(Crash):
            await old.arun("pay 5", run_id="r")
        with pytest.raises(ReplayError):
            await new.arun(run_id="r")
    assert sent == [5]


async def test_a_new_run_that_reuses_a_run_id_gets_new_idempotency_keys():
    """Two different runs named lead-42 (the first one's log was deleted in between), and a server that numbers its calls call_0 every time. Each run draws its own nonce, so the keys differ and the email provider does not drop the second email as a repeat of the first."""
    keys: list[str] = []

    @tool(side_effect=True)
    def send(to: str, ctx: ToolContext) -> str:
        """Send an email."""
        keys.append(ctx.idempotency_key)
        return "sent"

    def same_ids_every_time() -> ModelResponse:
        return calls(ToolCall(id="call_0", name="send", arguments='{"to": "a@example.com"}'))

    async with asyncio.timeout(TIMEOUT_S):
        for _ in range(2):  # two lifetimes, each with a fresh in-memory journal
            agent = Agent("fake", provider=FakeLLM(same_ids_every_time(), "done"), tools=[send])
            await agent.arun("send the follow-up", run_id="lead-42")
    assert len(keys) == 2 and keys[0] != keys[1]


async def test_a_runs_nonce_is_drawn_once_and_kept_across_resumes():
    """The nonce in run_started is random per run and never changes, so the key a tool sees after a pause (or a crash) is the key it would have seen without one."""
    seen: list[str] = []

    @tool(requires_approval=True)
    def pay(amount: int, ctx: ToolContext) -> str:
        """Pay an amount in USD."""
        seen.append(ctx.idempotency_key)
        return "paid"

    llm = FakeLLM(calls(call("pay", {"amount": 5}, id="c1")), reply("Paid."))
    agent = Agent("fake", provider=llm, tools=[pay])
    async with asyncio.timeout(TIMEOUT_S):
        await agent.arun("pay 5", run_id="r1")
        done = await agent.arun(run_id="r1", approvals={"c1": True})
        other = await Agent("fake", provider=FakeLLM("hi")).arun("hello", run_id="r2")
    (started,) = [e for e in done.events if isinstance(e, RunStarted)]
    (other_started,) = [e for e in other.events if isinstance(e, RunStarted)]
    assert len(started.nonce) == 32 and int(started.nonce, 16) >= 0
    assert other_started.nonce != started.nonce
    assert seen == [idempotency_key("r1", "c1", started.nonce)]


async def test_the_system_prompt_is_recorded_in_the_log():
    """run_started records the system prompt, so a log on its own says what the model was told, and a result rebuilt from the log shows it."""
    agent = Agent("fake", provider=FakeLLM("Hello."), system="You run a shop.")
    async with asyncio.timeout(TIMEOUT_S):
        result = await agent.arun("hi", run_id="r")
    (started,) = [e for e in result.events if isinstance(e, RunStarted)]
    assert started.system == "You run a shop."
    assert result.messages[0] == SystemMessage(content="You run a shop.")


# Columns: the limits of the agent that starts the run, those of the agent that resumes it,
# how the resumed run ends, and the payments made. Each call costs $0.04 and asks to pay $5,
# which needs a person's OK; the run pauses for it after the first reply.
RESUME_LIMITS = [
    pytest.param(
        {"budget_usd": 0.05, "max_turns": 2},
        {"max_turns": 50},
        StopReason.BUDGET,
        [5],
        id="a deploy with no budget keeps the budget the run started with",
    ),
    pytest.param(
        {"budget_usd": 0.05},
        {"budget_usd": 1.0},
        StopReason.BUDGET,
        [5],
        id="a deploy with a larger budget keeps the smaller one the run started with",
    ),
    pytest.param(
        {"max_turns": 2},
        {"max_turns": 50},
        StopReason.MAX_TURNS,
        [5, 5],
        id="a deploy with more turns keeps the turns the run started with",
    ),
    pytest.param(
        {"loop_limit": 1},
        {"loop_limit": None},
        StopReason.LOOP_DETECTED,
        [5],
        id="a deploy that turns the loop check off keeps it on",
    ),
    pytest.param(
        {},
        {"budget_usd": 0.01},
        StopReason.BUDGET,
        [],
        id="a stricter budget applies at once",
    ),
    pytest.param(
        {}, {"max_turns": 1}, StopReason.MAX_TURNS, [5], id="a stricter max_turns applies"
    ),
    pytest.param(
        {"budget_usd": 0.05},
        {"budget_usd": 0.01},
        StopReason.BUDGET,
        [],
        id="a deploy with a smaller budget than the run's applies it",
    ),
    pytest.param(
        {},
        {"loop_limit": 1},
        StopReason.LOOP_DETECTED,
        [5],
        id="a deploy with a stricter loop check applies it",
    ),
]


@pytest.mark.parametrize(("started_with", "resumed_with", "ends_as", "payments"), RESUME_LIMITS)
@pytest.mark.proof("a resume runs under the stricter of the logged limits and its own")
async def test_a_resume_runs_under_the_stricter_of_the_logged_limits_and_its_own(
    started_with, resumed_with, ends_as, payments
):
    """CORE-9, SURF-6: a run's limits are in its log (run_started), and a resume runs under the stricter of those and its own agent's. A deploy can tighten a paused run's budget, turns or loop check, never loosen them: without that, a resume by a worker with default settings spends on with no budget at all."""
    paid: list[int] = []
    journal = MemoryJournal()
    script = [calls(call("pay", {"amount": 5}, id=f"c{n}"), cost_usd=0.04) for n in range(1, 8)]
    first = Agent(
        "fake",
        provider=FakeLLM(*script),
        tools=[make_pay(paid, requires_approval=True)],
        journal=journal,
        **started_with,
    )
    llm = FakeLLM(*script[1:])
    later = Agent(
        "fake",
        provider=llm,
        tools=[make_pay(paid, requires_approval=True)],
        approve=lambda call, ctx: True,  # from now on every payment is approved at once
        journal=journal,
        **resumed_with,
    )
    async with asyncio.timeout(TIMEOUT_S):
        paused = await first.arun("pay 5", run_id="r")
        resumed = await later.arun(run_id="r", approvals={"c1": True})
    (started,) = [e for e in resumed.events if isinstance(e, RunStarted)]
    assert paused.paused and started.limits == first.limits
    assert resumed.stop_reason is ends_as, resumed.error
    assert paid == payments and llm.calls_made <= 1


@pytest.mark.proof("a resume runs under the stricter of the logged limits and its own")
async def test_a_crashed_run_resumed_by_a_worker_without_a_budget_still_stops_at_it():
    """CHAOS-6: a run started with budget_usd=0.01 is cut off by a crash; a worker with default settings (no budget) picks it up. The budget came from the log, so the run stops once it is spent instead of running on the worker's settings."""
    journal = MemoryJournal()
    crashing = Agent(
        "fake",
        provider=FakeLLM(calls(call("noop", id="c1"), cost_usd=0.006)),
        tools=[noop],
        budget_usd=0.01,
        journal=journal,
        hooks=[CrashAfter(ModelResponded)],
    )
    replies = [calls(call("noop", id=f"c{n}"), cost_usd=0.006) for n in range(2, 6)]
    llm = FakeLLM(*replies, reply("done"))
    worker = Agent("fake", provider=llm, tools=[noop], journal=journal)
    async with asyncio.timeout(TIMEOUT_S):
        with pytest.raises(Crash):
            await crashing.arun("go", run_id="r")
        resumed = await worker.arun(run_id="r")
    assert resumed.stop_reason is StopReason.BUDGET
    assert resumed.cost_usd == pytest.approx(0.012) and llm.calls_made == 1


async def test_a_resume_without_a_budget_still_stops_when_the_logged_one_cannot_be_measured():
    """CORE-9: the rule "a budget is set but a call's cost is unknown: stop with error" reads the logged budget too. A run started with a $0.05 budget is resumed by a worker that has none, and the worker's next reply reports no cost and has no price. The run can no longer tell its spend against the budget it was promised, so it stops instead of paying on blind."""
    paid: list[int] = []
    journal = MemoryJournal()
    first = Agent(
        "fake",
        provider=FakeLLM(calls(call("pay", {"amount": 5}, id="c1"), cost_usd=0.01)),
        tools=[make_pay(paid, requires_approval=True)],
        journal=journal,
        budget_usd=0.05,
    )
    llm = FakeLLM(calls(call("pay", {"amount": 6}, id="c2")), reply("Paid both."))
    later = Agent(
        "fake",
        provider=llm,
        tools=[make_pay(paid, requires_approval=True)],
        approve=lambda call, ctx: True,
        journal=journal,
    )
    async with asyncio.timeout(TIMEOUT_S):
        paused = await first.arun("pay 5, then 6", run_id="r")
        resumed = await later.arun(run_id="r", approvals={"c1": True})
    assert paused.paused and later.budget_usd is None
    assert resumed.stop_reason is StopReason.ERROR and "is unknown" in (resumed.error or "")
    assert resumed.cost_usd is None and paid == [5] and llm.calls_made == 1


def cut_by_the_limit(*tool_calls: ToolCall) -> ModelResponded:
    """Turn 1's reply, ended by the output-token limit (finish_reason "length"), as code from
    before V8 stored it: its last call may be incomplete, and was acted on all the same."""
    return responded(1, *tool_calls).model_copy(update={"finish_reason": "length"})


@pytest.mark.parametrize(
    ("rules", "ends_as"),
    [
        pytest.param({"idempotent": True}, StopReason.ANSWER, id="idempotent: run again"),
        pytest.param({"side_effect": True}, StopReason.OUTCOME_UNKNOWN, id="a person says"),
    ],
)
async def test_a_cut_call_that_an_older_log_had_started_is_a_cut_off_call_like_any_other(
    rules, ends_as
):
    """V8: the last call of a reply the output-token limit cut off never runs; it gets a result saying it did not run. A log written before that rule may hold the start of such a call, and then the process died inside it, so the charge may have gone through. Told that it did not run, the model could charge again under a new key. What the log did stands: the call was cut off, so an idempotent charge runs again under the key it started with, and any other side effect waits for a person."""
    keys: list[str] = []

    @tool(name="charge", **rules)
    def charge(cents: int, ctx: ToolContext) -> str:
        """Charge the customer's card."""
        keys.append(ctx.idempotency_key)
        return "ch_1"

    journal = MemoryJournal()
    llm = FakeLLM(reply("Charged."))
    agent = Agent("fake", provider=llm, tools=[charge], journal=journal)
    c1 = ToolCall(id="c1", name="charge", arguments='{"cents": 500}')
    key = idempotency_key("r", "c1")  # start() writes no nonce
    started = ToolStarted(turn=1, call_id="c1", name="charge", idempotency_key=key)
    async with asyncio.timeout(TIMEOUT_S):
        for seq, event in enumerate([start(agent.fingerprint), cut_by_the_limit(c1), started]):
            await journal.append(
                "r", Record(seq=seq, at=time.time(), event=event)
            )  # the log the crash left
        resumed = await agent.arun(run_id="r")
    results = [
        (e.call_id, e.output, e.error) for e in resumed.events if isinstance(e, ToolFinished)
    ]
    starts = [e.idempotency_key for e in resumed.events if isinstance(e, ToolStarted)]
    assert resumed.stop_reason is ends_as
    if ends_as is StopReason.ANSWER:
        assert results == [("c1", "ch_1", None)]
        assert keys == [key] and starts == [key, key]
    else:
        assert results == [] and [c.id for c in resumed.unknown_outcomes] == ["c1"]
        assert keys == [] and llm.calls_made == 0


SEND_REPORT = ToolCall(id="c2", name="send_report", arguments="{}")


@pytest.mark.parametrize(
    ("logged", "approvals", "sent", "error"),
    [
        pytest.param(
            [ApprovalRequested(turn=1, call=SEND_REPORT)],
            {"c2": True},
            ["everyone@example.com"],
            None,
            id="sent for approval, then approved: it runs as the person saw it",
        ),
        pytest.param(
            [ApprovalRequested(turn=1, call=SEND_REPORT)],
            {"c2": False},
            [],
            "denied",
            id="sent for approval, then denied",
        ),
        pytest.param(
            [ApprovalDecided(call_id="c2", approved=True)],
            None,
            ["everyone@example.com"],
            None,
            id="approved by the approve callback, then the process died",
        ),
    ],
)
async def test_an_older_logs_approval_for_a_cut_call_still_decides_it(
    logged, approvals, sent, error
):
    """V8 asks nobody to approve the call that the output-token limit cut off, since it never runs. A run paused before that rule may be waiting for a person to approve such a call. When today's code passed the request over, the resumed run went on without that person, and its next pause still listed the call, beside the result saying it did not run. Approving it as that pause showed then stored a decision for a call of an earlier turn, which the log cannot be read with: every later arun and aget raised LogError. What the log did stands: the run waits for the person, and runs the call as they decided."""
    reports: list[str] = []

    @tool(side_effect=True, requires_approval=True)
    def send_report(to: str = "everyone@example.com") -> str:
        """Email the price report."""
        reports.append(to)
        return f"sent to {to}"

    journal = MemoryJournal()
    llm = FakeLLM(reply("Done."))
    agent = Agent("fake", provider=llm, tools=[send_report], journal=journal)
    log = [start(agent.fingerprint), cut_by_the_limit(SEND_REPORT), *logged]
    async with asyncio.timeout(TIMEOUT_S):
        for seq, event in enumerate(log):
            await journal.append(
                "r", Record(seq=seq, at=time.time(), event=event)
            )  # the log the old code left
        if approvals is not None:
            waiting = await agent.arun(run_id="r")  # a retry job, say, without the person
            assert waiting.stop_reason is StopReason.NEEDS_APPROVAL
            assert [c.id for c in waiting.pending_approvals] == ["c2"]
            assert (reports, llm.calls_made) == ([], 0)
            assert [e.type for e in waiting.events[len(log) :]] == ["run_paused"]
            done = await agent.arun(run_id="r", approvals=approvals)
        else:
            done = await agent.arun(run_id="r")
    (finished,) = [e for e in done.events if isinstance(e, ToolFinished)]
    assert done.stop_reason is StopReason.ANSWER and llm.calls_made == 1
    assert reports == sent and finished.error == error


# ---------------------------------------------------------------------------------------------
# 5. Calls cut off in the middle
# ---------------------------------------------------------------------------------------------


def charge_tool(keys: list[str], crashes: int):
    """An idempotent charge that dies mid-call the first `crashes` times it runs."""
    left = [crashes]

    @tool(idempotent=True)
    async def charge(amount: int, ctx: ToolContext) -> str:
        """Charge the customer's card."""
        keys.append(ctx.idempotency_key)
        if left[0] > 0:
            left[0] -= 1
            raise Crash()
        return "charged"

    return charge


@pytest.mark.proof("a side effect cut off by a crash is never run again blindly")
async def test_an_idempotent_call_cut_off_by_a_crash_runs_again_with_the_same_key():
    """A tool marked idempotent tells the SDK that the outside system drops a repeat of the same key. So a cut-off call is simply run again, with the same key, and the run finishes without a person."""
    keys: list[str] = []
    llm = FakeLLM(calls(call("charge", {"amount": 5}, id="c1")), reply("Charged $5."))
    agent = Agent("fake", provider=llm, tools=[charge_tool(keys, crashes=1)])
    async with asyncio.timeout(TIMEOUT_S):
        with pytest.raises(Crash):
            await agent.arun("charge 5", run_id="r")
        done = await agent.arun(run_id="r")
    starts = [e for e in done.events if isinstance(e, ToolStarted)]
    assert done.stop_reason is StopReason.ANSWER
    assert len(keys) == 2 and keys[0] == keys[1] == starts[0].idempotency_key
    assert len(starts) == 2 and sum(isinstance(e, ToolFinished) for e in done.events) == 1


@pytest.mark.proof("a side effect cut off by a crash is never run again blindly")
async def test_an_idempotent_call_that_keeps_being_cut_off_waits_for_a_person():
    """A call that dies every time it runs (a crash loop) is started IDEMPOTENT_ATTEMPTS times, then the run pauses: something is wrong that a retry will not fix. The count comes from tool_started events, so it survives the crashes it counts."""
    keys: list[str] = []
    llm = FakeLLM(calls(call("charge", {"amount": 5}, id="c1")), reply("Charged $5."))
    agent = Agent("fake", provider=llm, tools=[charge_tool(keys, crashes=99)])
    async with asyncio.timeout(TIMEOUT_S):
        for attempt in range(IDEMPOTENT_ATTEMPTS):
            with pytest.raises(Crash):
                await agent.arun("charge 5" if attempt == 0 else None, run_id="r")
        paused = await agent.arun(run_id="r")
        done = await agent.arun(
            run_id="r", outcomes={"c1": "Charged once: the provider shows one charge for the key."}
        )
    assert len(keys) == IDEMPOTENT_ATTEMPTS and len(set(keys)) == 1
    assert paused.stop_reason is StopReason.OUTCOME_UNKNOWN
    assert any(isinstance(e, OutcomeRequested) for e in paused.events)
    assert done.stop_reason is StopReason.ANSWER and len(keys) == IDEMPOTENT_ATTEMPTS


async def test_a_reported_outcome_is_what_the_model_reads():
    """outcomes= stores the person's words as the call's result (marked reported=True, since the tool never returned them), and the model's next request carries exactly that text."""

    @tool(side_effect=True)
    async def send(to: str) -> str:
        """Send an email."""
        raise Crash()

    llm = FakeLLM(calls(call("send", {"to": "a@example.com"}, id="c1")), reply("Noted."))
    agent = Agent("fake", provider=llm, tools=[send])
    report = "Not sent: the mail server has no record of it."
    async with asyncio.timeout(TIMEOUT_S):
        with pytest.raises(Crash):
            await agent.arun("email a", run_id="r")
        await agent.arun(run_id="r")
        done = await agent.arun(run_id="r", outcomes={"c1": report})
    (finished,) = [e for e in done.events if isinstance(e, ToolFinished)]
    assert (finished.call_id, finished.output, finished.reported) == ("c1", report, True)
    assert ToolMessage(tool_call_id="c1", content=report) in llm.requests[-1].messages


# Columns: the outcomes= mapping, the error it raises, and a word its message contains.
BAD_OUTCOMES = [
    pytest.param({"c9": "Sent."}, ValueError, "no cut-off call", id="a call that was not cut off"),
    pytest.param({"c1": ""}, TypeError, "text the model will read", id="an empty report"),
    pytest.param({"c1": "   "}, TypeError, "text the model will read", id="a blank report"),
    pytest.param({"c1": True}, TypeError, "text the model will read", id="a bool, not text"),
]


@pytest.mark.parametrize(("outcomes", "error", "says"), BAD_OUTCOMES)
async def test_a_bad_outcome_report_raises_and_writes_nothing(outcomes, error, says):
    """outcomes= must name a call that was cut off, with the words the model will read. A mistake raises before anything is written, so the run stays paused exactly as it was."""

    @tool(side_effect=True)
    async def send(to: str) -> str:
        """Send an email."""
        raise Crash()

    journal = MemoryJournal()
    agent = Agent(
        "fake",
        provider=FakeLLM(calls(call("send", {"to": "a@example.com"}, id="c1"))),
        tools=[send],
        journal=journal,
    )
    async with asyncio.timeout(TIMEOUT_S):
        with pytest.raises(Crash):
            await agent.arun("email a", run_id="r")
        await agent.arun(run_id="r")
        before = await journal.load("r")
        with pytest.raises(error, match=says):
            await agent.arun(run_id="r", outcomes=outcomes)
        assert await journal.load("r") == before


class CrashOnReport(MemoryJournal):
    """The process dies while the report for one call (`armed_for`) is written: the reports
    before it in the same outcomes= are stored."""

    def __init__(self) -> None:
        super().__init__()
        self.armed_for: str | None = None

    async def append(self, run_id, record):
        event = record.event
        if isinstance(event, ToolFinished) and event.reported and event.call_id == self.armed_for:
            self.armed_for = None
            raise Crash()
        await super().append(run_id, record)


async def test_outcome_reports_sent_again_after_a_crash_between_them_finish_the_run():
    """CORE-11, CHAOS-10 (v11): a person reports two cut-off emails, and the process dies between the two writes. Sending the same outcomes= again is the natural retry: the report already in the log is a harmless repeat, the other one is new, and the run finishes. Sent once more after the run has finished, it still changes nothing, as a repeated approval does; only a report that differs from the stored one is an error."""

    @tool(side_effect=True, timeout_s=0.05)
    async def send(to: str) -> str:
        """Send an email."""
        await asyncio.sleep(1)  # the mail server hangs: both sends are cut off
        return "sent"

    journal = CrashOnReport()
    llm = FakeLLM(
        calls(call("send", {"to": "a"}, id="c1"), call("send", {"to": "b"}, id="c2")),
        reply("Both are out."),
    )
    # Both at once, or the second email would wait for the first one's outcome.
    agent = Agent(
        "fake", provider=llm, tools=[send], journal=journal, sequential_side_effects=False
    )
    reports = {"c1": "Sent: id 1.", "c2": "Sent: id 2."}
    async with asyncio.timeout(TIMEOUT_S):
        paused = await agent.arun("email a and b", run_id="r")
        journal.armed_for = "c2"
        with pytest.raises(Crash):
            await agent.arun(run_id="r", outcomes=reports)
        done = await agent.arun(run_id="r", outcomes=reports)
        again = await agent.arun(run_id="r", outcomes=reports)
        with pytest.raises(
            ValueError, match=re.escape("already has a result, reported as 'Sent: id 1.'")
        ):
            await agent.arun(run_id="r", outcomes={"c1": "Not sent."})
    assert [c.id for c in paused.unknown_outcomes] == ["c1", "c2"]
    reported = [e for e in done.events if isinstance(e, ToolFinished) and e.reported]
    assert [(e.call_id, e.output) for e in reported] == list(reports.items())
    assert done.stop_reason is StopReason.ANSWER and again == done


async def test_a_report_sent_again_is_a_repeat_even_when_its_text_was_cleaned_to_be_stored():
    """CORE-11: a report is stored cleaned. A lone surrogate (what a broken decoder leaves in, say, a mail server's message id) cannot be written to the log, so it is stored as a visible escape, and the log then holds slightly different text from what the caller sent. Sending the same report again is still the harmless repeat it is, compared as it was stored, not "already has a result"."""

    @tool(side_effect=True)
    async def send(to: str) -> str:
        """Send an email."""
        raise Crash()

    llm = FakeLLM(calls(call("send", {"to": "a@example.com"}, id="c1")), reply("Noted."))
    agent = Agent("fake", provider=llm, tools=[send])
    report = {"c1": "Sent: message id \udc8f4711."}
    async with asyncio.timeout(TIMEOUT_S):
        with pytest.raises(Crash):
            await agent.arun("email a", run_id="r")
        await agent.arun(run_id="r")
        done = await agent.arun(run_id="r", outcomes=report)
        again = await agent.arun(run_id="r", outcomes=report)
    (finished,) = [e for e in done.events if isinstance(e, ToolFinished)]
    assert finished.output == "Sent: message id \\udc8f4711."  # what the log could store
    assert done.stop_reason is StopReason.ANSWER and again == done


class BlockReruns(Hooks):
    """A policy the resuming deploy brings: no call runs twice. It notes the attempt number
    of each call it is asked about."""

    def __init__(self) -> None:
        self.attempts: list[int] = []

    def before_tool(self, tool_call, ctx):
        self.attempts.append(ctx.attempt)
        return "this deploy runs no call twice" if ctx.attempt > 1 else None


@pytest.mark.parametrize("cut_off_by", ["a crash", "a timeout"])
async def test_a_hook_that_blocks_rerunning_a_started_call_pauses_instead_of_storing_blocked(
    cut_off_by,
):
    """CORE-1, CHAOS-2 (v01): an idempotent charge is cut off (the process dies in it, or it times out), and its re-run meets a hook that blocks it. The first attempt may have charged the card, so a "blocked" result would tell the model it did not, and the model would charge again under a new key. The run pauses for a person instead, with the call in unknown_outcomes and the hook's reason in the note; ctx.attempt told the hook this was a re-run."""
    charges: list[str] = []
    crash = cut_off_by == "a crash"

    @tool(idempotent=True, timeout_s=0.05)
    async def charge(cents: int, ctx: ToolContext) -> str:
        """Charge the customer's card."""
        charges.append(ctx.idempotency_key)
        if crash:
            raise Crash()
        await asyncio.sleep(1)  # the bank is slow: the call is cut off at its timeout
        return "charged"

    journal = MemoryJournal()
    hook = BlockReruns()
    llm = FakeLLM(calls(call("charge", {"cents": 500}, id="c1")), reply("Charged $5."))
    resumer = Agent("fake", provider=llm, tools=[charge], hooks=[hook], journal=journal)
    async with asyncio.timeout(TIMEOUT_S):
        if crash:
            first = Agent("fake", provider=llm, tools=[charge], journal=journal)
            with pytest.raises(Crash):
                await first.arun("charge 5", run_id="r")
            paused = await resumer.arun(run_id="r")
        else:
            paused = await resumer.arun("charge 5", run_id="r")
        done = await resumer.arun(run_id="r", outcomes={"c1": "Charged once: the bank has ch_1."})
    assert paused.stop_reason is StopReason.OUTCOME_UNKNOWN
    assert [c.id for c in paused.unknown_outcomes] == ["c1"]
    assert not any(isinstance(e, ToolFinished) for e in paused.events)  # no "blocked" result
    (asked,) = [e for e in paused.events if isinstance(e, OutcomeRequested)]
    assert "this deploy runs no call twice" in (asked.note or "")
    assert hook.attempts == ([2] if crash else [1, 2])
    assert done.stop_reason is StopReason.ANSWER and len(charges) == 1


async def test_a_hook_that_blocks_rerunning_a_started_call_holds_the_turns_other_calls_too():
    """CORE-1: one reply asked to charge a card and to ship the order, and the process died inside the charge. The resuming deploy's hook blocks re-runs, so the charge waits for a person. The shipment waits too, though no hook blocks it: nothing more of the turn happens until the person has said what the charge did, so they still choose with nothing shipped (report it and let the turn go on, or cancel the run). Here they report it; the shipment then runs, once, and the run answers."""
    shipped: list[str] = []

    @tool(idempotent=True)
    async def charge(cents: int, ctx: ToolContext) -> str:
        """Charge the customer's card."""
        return "ch_1"

    @tool(side_effect=True)
    async def ship(order: str) -> str:
        """Ship an order."""
        shipped.append(order)
        return f"shipped {order}"

    hook = BlockReruns()
    journal = MemoryJournal()
    llm = FakeLLM(reply("Charged and shipped."))
    agent = Agent("fake", provider=llm, tools=[charge, ship], hooks=[hook], journal=journal)
    c1 = ToolCall(id="c1", name="charge", arguments='{"cents": 500}')
    c2 = ToolCall(id="c2", name="ship", arguments='{"order": "o-17"}')
    started = ToolStarted(
        turn=1, call_id="c1", name="charge", idempotency_key=idempotency_key("r", "c1")
    )
    async with asyncio.timeout(TIMEOUT_S):
        for seq, event in enumerate([start(agent.fingerprint), responded(1, c1, c2), started]):
            await journal.append(
                "r", Record(seq=seq, at=time.time(), event=event)
            )  # the log the crash left
        paused = await agent.arun(run_id="r")
        shipped_while_paused = list(shipped)
        done = await agent.arun(run_id="r", outcomes={"c1": "Charged once: the bank has ch_1."})
    assert paused.stop_reason is StopReason.OUTCOME_UNKNOWN
    assert [c.id for c in paused.unknown_outcomes] == ["c1"]
    assert shipped_while_paused == []
    assert hook.attempts == [2, 1, 1]  # the shipment passed the hook, and still waited
    assert done.stop_reason is StopReason.ANSWER and shipped == ["o-17"]


@pytest.mark.parametrize(
    ("cost", "resumed_with", "ends_as", "says"),
    [
        pytest.param(
            None,
            {"budget_usd": 1.0},
            StopReason.ERROR,
            "is unknown",
            id="a budget the spend cannot be told against",
        ),
        pytest.param(
            0.02, {"budget_usd": 0.01}, StopReason.BUDGET, "budget", id="a budget already spent"
        ),
    ],
)
@pytest.mark.proof("a side effect cut off by a crash is never run again blindly")
async def test_a_cut_off_call_is_reported_before_a_budget_ends_the_run(
    cost, resumed_with, ends_as, says
):
    """CORE-5 (v05): an idempotent charge is cut off by a crash, and a deploy with a budget the run cannot meet resumes it. Stopping at once would bury a charge nobody has checked, and a finished run takes no outcomes=, so its log could never say whether the money moved. The run pauses for a person first (the note says why the call is not simply run again), then stops as it must."""
    keys: list[str] = []
    charge = charge_tool(keys, crashes=1)
    journal = MemoryJournal()
    first = Agent(
        "fake",
        provider=FakeLLM(calls(call("charge", {"amount": 5}, id="c1"), cost_usd=cost)),
        tools=[charge],
        journal=journal,
    )
    later = Agent("fake", provider=FakeLLM(), tools=[charge], journal=journal, **resumed_with)
    async with asyncio.timeout(TIMEOUT_S):
        with pytest.raises(Crash):
            await first.arun("charge 5", run_id="r")
        paused = await later.arun(run_id="r")
        done = await later.arun(run_id="r", outcomes={"c1": "Charged once: the bank has ch_1."})
    (asked,) = [e for e in paused.events if isinstance(e, OutcomeRequested)]
    assert paused.stop_reason is StopReason.OUTCOME_UNKNOWN
    assert [c.id for c in paused.unknown_outcomes] == ["c1"]
    assert "the run was stopping" in (asked.note or "")
    assert done.stop_reason is ends_as and says in (done.error or "")
    assert len(keys) == 1  # the charge never ran again


# ---------------------------------------------------------------------------------------------
# 5b. A call left running in this process (ADR 0007 I)
# ---------------------------------------------------------------------------------------------


async def test_a_new_record_for_a_key_replaces_the_old_one_and_outlives_its_forget(registry):
    """ADR 0007 I: the runner records an attempt at its deadline by the call's key, and a record already there for that key gives way to it (the simulations these tests used before the runner recorded anything were such records: the runner's took their place, and the agent waited on the runner's). Once replaced, the old record's settle and forget leave the new one alone, or the agent would lose sight of a thread that still runs."""
    old = meshloop.tools._track("k", "c1", "send_email")
    new = meshloop.tools._track("k", "c1", "send_email")
    assert in_flight("k") is new
    old._settle(ToolOutcome(output="sent", error=None, duration_ms=1.0))
    old.forget()
    assert in_flight("k") is new and not new.done()


async def test_an_idempotent_call_left_running_is_waited_for_and_never_started_twice(
    registry, monkeypatch
):
    """CORE-4, TOOLS-18 (the sync story): a sync charge passes its timeout while its thread runs on. Starting it again at once would put two requests with one key in flight: Stripe answers the second with 409, the model retries under a new key, and the card is charged twice. Before a re-run the agent waits for the attempt left running, up to the tool's timeout, and that attempt's own outcome becomes the call's result: one start, one execution at a time, one charge. The bank answers a moment after that wait begins, so an agent that only glanced at the call would have asked a person for nothing: nobody is asked. The record waited on is the runner's own, still running when the agent asked."""
    looked, seen = watch_in_flight(monkeypatch)
    charges: list[str] = []
    running, peak = [0], [0]
    count = threading.Lock()

    @tool(idempotent=True, timeout_s=0.2)
    def charge(cents: int, ctx: ToolContext) -> str:
        """Charge the customer's card."""
        with count:
            running[0] += 1
            peak[0] = max(peak[0], running[0])
        looked.wait(2)  # the bank answers only after the call's deadline has passed,
        time.sleep(0.03)  # and a moment after the agent has begun to wait for it
        charges.append(ctx.idempotency_key)
        with count:
            running[0] -= 1
        return "ch_1"

    llm = FakeLLM(calls(call("charge", {"cents": 500}, id="c1")), reply("Charged $5."))
    hook = SeenAttempts()
    agent = Agent("fake", provider=llm, tools=[charge], hooks=[hook])
    async with asyncio.timeout(TIMEOUT_S):
        done = await agent.arun("charge 5", run_id="r")
    (finished,) = [e for e in done.events if isinstance(e, ToolFinished)]
    assert done.stop_reason is StopReason.ANSWER
    assert (finished.output, finished.reported) == ("ch_1", False)  # the thread's own outcome
    assert not any(isinstance(e, OutcomeRequested) for e in done.events)  # nobody was asked
    assert sum(isinstance(e, ToolStarted) for e in done.events) == 1
    assert len(charges) == 1 and peak[0] == 1
    assert hook.seen == [("c1", 1)]  # the outcome of attempt 1, the only one that started
    ((entry, ended_then),) = seen
    assert (entry.call_id, entry.name, ended_then) == ("c1", "charge", False)
    assert in_flight(charges[0]) is None  # forgotten once its outcome is in the log


async def test_an_idempotent_call_still_running_after_the_wait_pauses_and_never_starts_twice(
    registry, back_offs
):
    """CORE-4, TOOLS-18: an idempotent sync charge passes its timeout, and the bank is slower still: its thread is running when the agent's wait before a re-run (up to the tool's timeout again) ends. Starting attempt 2 then would put two requests with one key in flight, the very overlap the wait exists to prevent. So the run pauses instead, with a note that the call is still running here, and no re-run is even scheduled. Once the thread ends, the next arun records the thread's own outcome: one start, never two at once."""
    release = threading.Event()
    attempts: list[int] = []
    running, peak = [0], [0]
    count = threading.Lock()

    @tool(idempotent=True, timeout_s=0.05)
    def charge(cents: int, ctx: ToolContext) -> str:
        """Charge the customer's card."""
        with count:
            running[0] += 1
            peak[0] = max(peak[0], running[0])
        attempts.append(ctx.attempt)
        release.wait(2)  # the bank answers long after the call's deadline
        with count:
            running[0] -= 1
        return "ch_1"

    llm = FakeLLM(calls(call("charge", {"cents": 500}, id="c1")), reply("Charged $5."))
    agent = Agent("fake", provider=llm, tools=[charge])
    try:
        async with asyncio.timeout(TIMEOUT_S):
            paused = await agent.arun("charge 5", run_id="r")
            while_paused = (peak[0], list(attempts))
            (started,) = [e for e in paused.events if isinstance(e, ToolStarted)]
            entry = in_flight(started.idempotency_key)
            assert entry is not None and not entry.done()  # the runner's record, still running
            release.set()
            assert await entry.wait(1) is not None  # it ends
            done = await agent.arun(run_id="r")
    finally:
        release.set()
    (asked,) = [e for e in paused.events if isinstance(e, OutcomeRequested)]
    assert paused.stop_reason is StopReason.OUTCOME_UNKNOWN
    assert "still running in this process" in (asked.note or "")
    assert while_paused == (1, [1])  # one attempt, and only one ever running
    assert back_offs == []  # no re-run was scheduled either
    (finished,) = [e for e in done.events if isinstance(e, ToolFinished)]
    assert done.stop_reason is StopReason.ANSWER
    assert (finished.output, finished.reported) == ("ch_1", False)  # the thread's own outcome
    assert sum(isinstance(e, ToolStarted) for e in done.events) == 1
    assert in_flight(started.idempotency_key) is None


async def test_an_idempotent_attempt_that_ends_unknown_runs_again_only_once_its_thread_ended(
    registry, back_offs, monkeypatch
):
    """ADR 0007 I: an idempotent sync charge passes its timeout, and its thread then ends, while the agent waits for it, in a way that says nothing (the connection reset after the request may have left). That attempt counts as cut off, as one that never ended would: the charge runs again under the same key, which the payment API drops if the first one took. It runs again only after the first thread ended, so two attempts never overlap, and nobody is asked."""
    looked, _ = watch_in_flight(monkeypatch)
    keys: list[str] = []
    running, peak = [0], [0]
    count = threading.Lock()

    @tool(idempotent=True, timeout_s=0.2)
    def charge(cents: int, ctx: ToolContext) -> str:
        """Charge the customer's card."""
        with count:
            running[0] += 1
            peak[0] = max(peak[0], running[0])
        keys.append(ctx.idempotency_key)
        try:
            if len(keys) == 1:
                looked.wait(2)  # the bank's answer is lost, after the call's deadline
                raise ConnectionResetError("connection reset by peer")
            return "ch_1"
        finally:
            with count:
                running[0] -= 1

    llm = FakeLLM(calls(call("charge", {"cents": 500}, id="c1")), reply("Charged $5."))
    async with asyncio.timeout(TIMEOUT_S):
        done = await Agent("fake", provider=llm, tools=[charge]).arun("charge 5", run_id="r")
    (finished,) = [e for e in done.events if isinstance(e, ToolFinished)]
    starts = [e for e in done.events if isinstance(e, ToolStarted)]
    assert done.stop_reason is StopReason.ANSWER
    assert (finished.output, finished.reported) == ("ch_1", False)
    assert len(starts) == 2 and len({s.idempotency_key for s in starts}) == 1 == len(set(keys))
    assert peak[0] == 1  # the second attempt started after the first thread had ended
    assert len(back_offs) == 1  # with the usual wait before a re-run
    assert not any(isinstance(e, OutcomeRequested) for e in done.events)
    assert in_flight(keys[0]) is None


async def test_a_send_still_running_takes_no_report_and_its_own_outcome_is_kept(registry):
    """CHAOS-15, TOOLS-4: a sync email tool passes its timeout, but Python cannot stop its thread, and the email is still on its way. Telling the model "it did not finish" would make it send again under a new key, so the run pauses instead, and the note says the call is still running here. A person who checks at once sees nothing yet, and their "Not sent" report is refused while the thread runs: taking it would have the model send again. Once the thread ends, the report is not needed: the call's own outcome is recorded, and the email goes out once."""
    release = threading.Event()
    sent: list[str] = []

    @tool(side_effect=True, timeout_s=0.05)
    def send_email(to: str, ctx: ToolContext) -> str:
        """Send an email."""
        release.wait(2)  # the mail server is slow
        sent.append(to)
        return "sent"

    llm = FakeLLM(calls(call("send_email", {"to": "a@example.com"}, id="c1")), reply("Sent once."))
    agent = Agent("fake", provider=llm, tools=[send_email])
    report = {"c1": "Not sent: the mail server has no record."}
    try:
        async with asyncio.timeout(TIMEOUT_S):
            paused = await agent.arun("email a", run_id="r")
            (started,) = [e for e in paused.events if isinstance(e, ToolStarted)]
            entry = in_flight(started.idempotency_key)
            assert entry is not None and not entry.done()
            assert (entry.call_id, entry.name) == ("c1", "send_email")
            with pytest.raises(ValueError, match="still running in this process"):
                await agent.arun(run_id="r", outcomes=report)
            release.set()
            assert await entry.wait(1) is not None  # it ends
            done = await agent.arun(run_id="r", outcomes=report)
    finally:
        release.set()
    (asked,) = [e for e in paused.events if isinstance(e, OutcomeRequested)]
    assert paused.stop_reason is StopReason.OUTCOME_UNKNOWN
    assert [c.id for c in paused.unknown_outcomes] == ["c1"]
    assert not any(isinstance(e, ToolFinished) for e in paused.events)
    assert "still running in this process" in (asked.note or "")
    assert "still running in this process" in (paused.error or "")
    (finished,) = [e for e in done.events if isinstance(e, ToolFinished)]
    assert done.stop_reason is StopReason.ANSWER and sent == ["a@example.com"]
    assert (finished.output, finished.reported) == ("sent", False)  # not the person's report
    assert ToolMessage(tool_call_id="c1", content="sent") in llm.requests[-1].messages
    assert llm.calls_made == 2  # the model never asked to send it again
    assert in_flight(started.idempotency_key) is None


async def test_a_send_running_when_its_run_is_cancelled_is_found_by_the_next_arun(registry):
    """ADR 0007 I: the task driving a run is cancelled (a request handler gives up) while a sync email tool runs. Python cannot stop the thread, so the email may still go out, and the runner records the attempt as left running. The next arun finds it there, waits for it, and records how it ended as the call's result: nobody is asked, and nothing is sent twice."""
    began, release = threading.Event(), threading.Event()
    sent: list[str] = []

    @tool(side_effect=True, timeout_s=2)
    def send_email(to: str) -> str:
        """Send an email."""
        began.set()
        release.wait(2)  # the mail server is slow
        sent.append(to)
        return "sent"

    llm = FakeLLM(calls(call("send_email", {"to": "a@example.com"}, id="c1")), reply("Sent once."))
    hook = SeenAttempts()
    agent = Agent("fake", provider=llm, tools=[send_email], hooks=[hook])
    try:
        async with asyncio.timeout(TIMEOUT_S):
            task = asyncio.create_task(agent.arun("email a", run_id="r"))
            assert await asyncio.to_thread(began.wait, 2)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            seen = await agent.aget("r")
            assert seen is not None
            (started,) = [e for e in seen.events if isinstance(e, ToolStarted)]
            entry = in_flight(started.idempotency_key)
            assert entry is not None and not entry.done() and entry.call_id == "c1"
            release.set()
            done = await agent.arun(run_id="r")
    finally:
        release.set()
    (finished,) = [e for e in done.events if isinstance(e, ToolFinished)]
    assert done.stop_reason is StopReason.ANSWER and sent == ["a@example.com"]
    assert (finished.output, finished.reported) == ("sent", False)
    assert not any(isinstance(e, OutcomeRequested) for e in done.events)
    assert sum(isinstance(e, ToolStarted) for e in done.events) == 1
    assert hook.seen == [("c1", 1)]  # the outcome of attempt 1, the only one that started
    assert in_flight(started.idempotency_key) is None


class FailingAfterTool(Hooks):
    """An after_tool that notes it ran, then raises."""

    def __init__(self, name: str, ran: list[str]) -> None:
        self.name, self.ran = name, ran

    def after_tool(self, call, result, ctx):
        self.ran.append(self.name)
        raise RuntimeError(f"the {self.name} hook failed")


async def test_hook_errors_on_the_outcome_of_a_thread_left_running_raise_the_first_and_log_the_rest(
    registry, caplog
):
    """CORE-tools N1: the outcome of an attempt left running is recorded on its own, outside any batch of calls. Every after_tool still sees it, once it is stored; then the first hook's exception is raised, and a later one is logged, not lost (CORE-10). The run goes on from its log."""
    began, release = threading.Event(), threading.Event()
    ran: list[str] = []

    @tool(side_effect=True, timeout_s=2)
    def send_email(to: str) -> str:
        """Send an email."""
        began.set()
        release.wait(2)  # the mail server is slow
        return "sent"

    llm = FakeLLM(calls(call("send_email", {"to": "a@example.com"}, id="c1")), reply("Sent once."))
    hooks = [FailingAfterTool("first", ran), FailingAfterTool("second", ran)]
    agent = Agent("fake", provider=llm, tools=[send_email], hooks=hooks)
    caplog.set_level(logging.WARNING, logger="meshloop.agent")
    try:
        async with asyncio.timeout(TIMEOUT_S):
            task = asyncio.create_task(agent.arun("email a", run_id="r"))
            assert await asyncio.to_thread(began.wait, 2)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            release.set()
            with pytest.raises(RuntimeError, match="the first hook failed"):
                await agent.arun(run_id="r")  # waits for the thread, and records its outcome
            stored = await agent.aget("r")
            done = await agent.arun(run_id="r")
    finally:
        release.set()
    assert ran == ["first", "second"]
    assert stored is not None
    (finished,) = [e for e in stored.events if isinstance(e, ToolFinished)]
    assert (finished.call_id, finished.output) == ("c1", "sent")
    later = [r for r in caplog.records if "after an earlier hook had raised" in r.getMessage()]
    assert len(later) == 1 and later[0].getMessage().endswith(": the second hook failed")
    assert done.stop_reason is StopReason.ANSWER and llm.calls_made == 2


async def test_a_thread_that_ends_still_unknown_is_asked_about_and_its_note_hides_url_secrets(
    registry, monkeypatch
):
    """ADR 0007 I: a send left running past its timeout ends while the agent waits for it, but how it ended says nothing (the connection reset after the request may have left). The run pauses for a person, and the note says what the thread ended with, with the URL's password and query values redacted as a result's would be, since the note is stored too. The entry is forgotten, so the person's report is taken."""
    looked, _ = watch_in_flight(monkeypatch)
    reset = "https://bot:hunter2@mail.example/send?token=s3cr3t: connection reset by peer"

    @tool(side_effect=True, timeout_s=0.2)
    def send_email(to: str, ctx: ToolContext) -> str:
        """Send an email."""
        looked.wait(2)  # the mail server answers only after the call's deadline
        raise ConnectionResetError(reset)

    llm = FakeLLM(calls(call("send_email", {"to": "a@example.com"}, id="c1")), reply("Not sent."))
    agent = Agent("fake", provider=llm, tools=[send_email])
    async with asyncio.timeout(TIMEOUT_S):
        paused = await agent.arun("email a", run_id="r")
        done = await agent.arun(run_id="r", outcomes={"c1": "Not sent: the server has no record."})
    (asked,) = [e for e in paused.events if isinstance(e, OutcomeRequested)]
    (started,) = [e for e in paused.events if isinstance(e, ToolStarted)]
    assert paused.stop_reason is StopReason.OUTCOME_UNKNOWN
    assert (asked.note or "").startswith(
        "its thread ended after its timeout, still with an unknown"
    )
    assert "https://***@mail.example/send?token=***" in (asked.note or "")
    assert not any("hunter2" in str(e) or "s3cr3t" in str(e) for e in done.events)
    assert in_flight(started.idempotency_key) is None
    assert done.stop_reason is StopReason.ANSWER


async def test_a_thread_that_ends_unknown_after_the_pause_takes_the_report_and_is_forgotten(
    registry,
):
    """ADR 0007 I, TOOLS-4: a send is left running past its timeout, and the run pauses with a note that it is still running here. Its thread then ends in a way that says nothing (the connection reset after the request may have left), so only a person can tell what it did, and their report is taken as the call's result. Once the log has that result, the record of the thread is dropped: a busy process must not keep one for every call that is long done."""
    release = threading.Event()

    @tool(side_effect=True, timeout_s=0.05)
    def send_email(to: str, ctx: ToolContext) -> str:
        """Send an email."""
        release.wait(2)  # the mail server is slow, then the connection resets
        raise ConnectionResetError("connection reset by peer")

    llm = FakeLLM(calls(call("send_email", {"to": "a@example.com"}, id="c1")), reply("Sent."))
    agent = Agent("fake", provider=llm, tools=[send_email])
    report = {"c1": "Sent: the mail server has it as message 4711."}
    try:
        async with asyncio.timeout(TIMEOUT_S):
            paused = await agent.arun("email a", run_id="r")
            release.set()
            (started,) = [e for e in paused.events if isinstance(e, ToolStarted)]
            ended = await in_flight(started.idempotency_key).wait(1)
            done = await agent.arun(run_id="r", outcomes=report)
    finally:
        release.set()
    (asked,) = [e for e in paused.events if isinstance(e, OutcomeRequested)]
    assert "still running in this process" in (asked.note or "")
    assert ended is not None and ended.unknown  # the runner settled it from the real error
    assert "connection reset by peer" in ended.output
    (finished,) = [e for e in done.events if isinstance(e, ToolFinished)]
    assert (finished.output, finished.reported) == (report["c1"], True)
    assert done.stop_reason is StopReason.ANSWER
    assert in_flight(started.idempotency_key) is None  # dropped once the log has the result


class KeyInUse(Exception):
    """HTTP 409 idempotency_key_in_use."""


class PaymentAPI:
    """Takes idempotency keys the way Stripe documents them: a repeat of a finished request
    gets the stored result, and a request whose key is still being worked on gets 409. The
    work goes on when the client stops waiting, as a server's does, and the bank answers
    once `bank` is set."""

    def __init__(self) -> None:
        self.bank = asyncio.Event()
        self.done: dict[str, str] = {}
        self.working: dict[str, asyncio.Future] = {}
        self.charges: list[str] = []
        self.conflicts = 0

    async def charge(self, key: str) -> str:
        if key in self.done:
            return self.done[key]
        if key in self.working:
            self.conflicts += 1
            raise KeyInUse("409 idempotency_key_in_use: a request with this key is in progress")
        self.working[key] = asyncio.ensure_future(self._work(key))
        return await asyncio.shield(self.working[key])

    async def _work(self, key: str) -> str:
        await self.bank.wait()
        self.charges.append(key)
        self.done[key] = f"ch_{len(self.charges)}"
        del self.working[key]
        return self.done[key]


@pytest.mark.parametrize(
    "busy_waits", [0, 1], ids=["done by the first retry", "still busy at the first retry"]
)
async def test_a_retry_waits_for_the_receiver_and_a_key_in_use_is_never_a_result(
    busy_waits, monkeypatch
):
    """TOOLS-18, CORE-4 (the async story): an idempotent charge is cut off at its timeout, but the payment server goes on with the request. A retry at once would get 409 "key in use", and that stored as the call's result would have the model charge again under a new key. The agent waits before each re-run (0.5 s, then 1 s, with jitter; the wait is injected here), and the tool reports a 409 as OutcomeUnknown, so the call stays open under its key until the server has answered: one charge, and no 409 ever reaches the model."""
    api = PaymentAPI()
    waits: list[float] = []

    async def the_bank_answers_meanwhile(seconds: float) -> None:
        waits.append(seconds)
        if len(waits) > busy_waits:
            api.bank.set()
            await asyncio.gather(*api.working.values())  # its answer is stored

    monkeypatch.setattr(meshloop.agent, "_sleep", the_bank_answers_meanwhile)

    @tool(idempotent=True, timeout_s=0.05)
    async def charge_card(cents: int, ctx: ToolContext) -> str:
        """Charge the customer's card. The API drops a repeat of the same idempotency key."""
        try:
            return await api.charge(ctx.idempotency_key)
        except KeyInUse as exc:
            raise OutcomeUnknown(f"the payment API is still working on this key: {exc}") from exc

    llm = FakeLLM(calls(call("charge_card", {"cents": 500}, id="c1")), reply("Charged $5."))
    async with asyncio.timeout(TIMEOUT_S):
        done = await Agent("fake", provider=llm, tools=[charge_card]).arun("charge 5")
    (finished,) = [e for e in done.events if isinstance(e, ToolFinished)]
    assert done.stop_reason is StopReason.ANSWER and finished.output == "ch_1"
    assert len(api.charges) == 1 and api.conflicts == busy_waits
    assert sum(isinstance(e, ToolStarted) for e in done.events) == 2 + busy_waits
    assert len(waits) == 1 + busy_waits
    assert 0.25 <= waits[0] <= 0.5  # 0.5 s, less up to half of it as jitter
    assert busy_waits == 0 or 0.5 <= waits[1] <= 1.0  # twice as long the second time


async def test_the_wait_before_a_re_run_is_jittered(back_offs, monkeypatch):
    """TOOLS-18: when one slow receiver cuts off many calls at once (an outage), their re-runs must not all arrive at the same instant and overload it again. So the wait before a re-run is 0.5 s less a random part of up to half of it: with random() at 0, the first wait is 0.25 s, not the full 0.5 s."""
    monkeypatch.setattr(meshloop.agent.random, "random", lambda: 0.0)
    keys: list[str] = []

    @tool(idempotent=True, timeout_s=0.05)
    async def charge(cents: int, ctx: ToolContext) -> str:
        """Charge the customer's card."""
        keys.append(ctx.idempotency_key)
        if len(keys) == 1:
            await asyncio.sleep(1)  # the first attempt is cut off at its timeout
        return "ch_1"

    llm = FakeLLM(calls(call("charge", {"cents": 500}, id="c1")), reply("Charged $5."))
    async with asyncio.timeout(TIMEOUT_S):
        done = await Agent("fake", provider=llm, tools=[charge]).arun("charge 5")
    assert done.stop_reason is StopReason.ANSWER
    assert len(keys) == 2 and len(set(keys)) == 1  # run again, under the same key
    assert back_offs == [0.25]


# ---------------------------------------------------------------------------------------------
# 6. Text and numbers from outside never break the log
# ---------------------------------------------------------------------------------------------


async def test_tool_output_with_an_undecodable_file_name_is_stored(tmp_path):
    """os.listdir returns lone surrogates (here \\udcff) for file names that are not valid UTF-8, and such a string cannot be written as UTF-8. The output is stored with a visible escape, and the run finishes on the file journal."""

    @tool
    def list_files() -> str:
        """List the files in the inbox folder."""
        return "report-\udcff.pdf"

    agent = Agent(
        "fake",
        provider=FakeLLM(calls(call("list_files", id="c1")), "Found one file."),
        tools=[list_files],
        journal=JsonlJournal(tmp_path),
    )
    async with asyncio.timeout(TIMEOUT_S):
        result = await agent.arun("what is in the inbox?", run_id="r")
        records = await JsonlJournal(tmp_path).load("r")
    (finished,) = [r.event for r in records if isinstance(r.event, ToolFinished)]
    assert result.stop_reason is StopReason.ANSWER
    assert finished.output == "report-\\udcff.pdf"


async def test_a_reply_with_broken_escapes_from_a_custom_provider_is_stored(tmp_path):
    """A provider of one's own can hand back text with lone surrogates (a broken \\ud83d escape from a server). The reply is cleaned before it is logged or sent again, so neither the log nor the next request breaks."""

    async def broken_server(request):
        if len(request.messages) == 1:  # the first call: a tool call with a broken escape
            return calls(ToolCall(id="c1", name="noop", arguments='{"note": "\ud83d"}'))
        return reply("caf\udce9 is open")

    agent = Agent(
        "fake",
        provider=FakeLLM(broken_server, broken_server),
        tools=[noop],
        journal=JsonlJournal(tmp_path),
    )
    async with asyncio.timeout(TIMEOUT_S):
        result = await agent.arun("is the cafe open?", run_id="r")
        records = await JsonlJournal(tmp_path).load("r")
    assert result.stop_reason is StopReason.ANSWER
    assert result.answer == "caf\\udce9 is open"
    assert len(records) == len(result.events)


async def test_a_nan_cost_counts_as_unknown_in_the_live_run_and_in_its_replay(tmp_path):
    """A server that reports a cost of NaN (json.loads accepts it). The live run treats it as unknown, as its replay must too (the log cannot store NaN), so with a budget set the run stops instead of spending blind."""
    llm = FakeLLM(calls(call("noop"), cost_usd=float("nan")), reply("done", cost_usd=0.001))
    agent = Agent(
        "fake", provider=llm, tools=[noop], budget_usd=0.01, journal=JsonlJournal(tmp_path)
    )
    replayer = Agent(
        "fake", provider=FakeLLM(), tools=[noop], budget_usd=0.01, journal=JsonlJournal(tmp_path)
    )
    async with asyncio.timeout(TIMEOUT_S):
        live = await agent.arun("go", run_id="r")
        replayed = await replayer.arun(run_id="r")
    assert live.stop_reason is StopReason.ERROR and "cost" in (live.error or "")
    assert live.cost_usd is None and replayed == live


async def test_a_final_answer_is_kept_even_when_its_cost_is_unknown():
    """With a budget set and no price for the model, the cost of each call is unknown. A reply that asks for more work stops the run; a final answer is already paid for, so it is kept, with the cost reported as unknown."""
    agent = Agent("fake", provider=FakeLLM(reply("Hello.")), budget_usd=1.0)
    async with asyncio.timeout(TIMEOUT_S):
        result = await agent.arun("hi")
    assert result.stop_reason is StopReason.ANSWER and result.answer == "Hello."
    assert result.cost_usd is None


class BlockProtectedFiles(Hooks):
    """A policy hook whose reason quotes a file name from os.listdir, which may hold a lone
    surrogate on Linux."""

    def before_tool(self, call, ctx):
        return "report-\udcff.pdf is protected"


# Columns: what brings text UTF-8 cannot encode into the run, the Agent settings, and how the
# run must end. Each one used to make every write of that record fail, so the run raised
# LogError on every resume and never ended.
UNENCODABLE_BOUNDARIES = [
    pytest.param(
        (ProviderError("upstream said: caf\udce9 is closed", status=400),),
        {},
        StopReason.ERROR,
        id="a provider error's text",
    ),
    pytest.param(
        (reply("Hello.", model="router-pick-\udce9", cost_usd=0.001),),
        {"budget_usd": 0.05},
        StopReason.ANSWER,
        id="the model a router picked",
    ),
    pytest.param(
        (reply("Hello.", finish_reason="stop\udce9"),), {}, StopReason.ANSWER, id="a finish reason"
    ),
    pytest.param(
        (calls(call("noop", id="c1")), reply("It is protected.")),
        {"hooks": [BlockProtectedFiles()]},
        StopReason.ANSWER,
        id="a hook's reason to block a call",
    ),
]


@pytest.mark.parametrize(("script", "settings", "ends_as"), UNENCODABLE_BOUNDARIES)
async def test_text_utf8_cannot_encode_from_any_boundary_still_ends_the_run(
    tmp_path, script, settings, ends_as
):
    """CHAOS-5: a custom provider or a hook can hand the agent a lone surrogate in an error message, a model name, a finish reason or a block reason. Each is escaped where it comes in, so the run reaches its stop reason on the file journal and its log loads back whole."""
    agent = Agent(
        "fake", provider=FakeLLM(*script), tools=[noop], journal=JsonlJournal(tmp_path), **settings
    )
    async with asyncio.timeout(TIMEOUT_S):
        result = await agent.arun("go", run_id="r")
        records = await JsonlJournal(tmp_path).load("r")
    assert result.stop_reason is ends_as, result.error
    assert [r.event for r in records] == list(result.events)


async def test_a_model_or_run_id_utf8_cannot_encode_is_refused_before_anything_is_written(
    tmp_path,
):
    """CHAOS-5: a model string or a run id that UTF-8 cannot encode could never be written, so it is refused at once (ConfigError, ValueError) instead of failing at the first write of every attempt; the journal stays empty and the model is never called."""
    with pytest.raises(ConfigError, match="UTF-8"):
        Agent("fake-\udce9", provider=FakeLLM())
    llm = FakeLLM("never sent")
    agent = Agent("fake", provider=llm, journal=JsonlJournal(tmp_path))
    async with asyncio.timeout(TIMEOUT_S):
        with pytest.raises(ValueError, match="UTF-8"):
            await agent.arun("go", run_id="run-\udce9")
    assert list(tmp_path.iterdir()) == [] and llm.calls_made == 0


async def test_a_reply_with_an_absurd_token_count_still_leaves_a_loadable_log(tmp_path):
    """CHAOS-13: a custom provider passes on a 5,000-digit token count. Python cannot read such a number back from JSON, so the log would become unreadable; a count beyond any real call is taken as unknown instead, and the log loads."""
    absurd = Usage(input_tokens=10**5000, output_tokens=5)
    agent = Agent(
        "fake", provider=FakeLLM(reply("Hello.", usage=absurd)), journal=JsonlJournal(tmp_path)
    )
    async with asyncio.timeout(TIMEOUT_S):
        result = await agent.arun("hi", run_id="r")
        records = await JsonlJournal(tmp_path).load("r")
    assert result.ok and result.usage is None and result.cost_usd is None
    assert [r.event for r in records] == list(result.events)


# Columns: the status a custom provider put on its ProviderError, and the status the log keeps.
ODD_STATUSES = [
    pytest.param(10**5000, None, id="a 5,001-digit number"),
    pytest.param(-1, None, id="a sentinel for no status"),
    pytest.param(True, None, id="a bool"),
    pytest.param(529, 529, id="an HTTP status, kept"),
]


@pytest.mark.parametrize(("status", "kept"), ODD_STATUSES)
async def test_a_failed_call_with_an_odd_status_still_leaves_a_loadable_log(tmp_path, status, kept):
    """CHAOS-13: a custom provider raises ProviderError with a status that is not an HTTP status. A 5,001-digit one used to be stored as is, and since Python cannot read such a number back from JSON, the run's log was unreadable from then on: every aget and arun on it failed. Only a three-digit status is recorded; any other is None, and the log loads."""
    llm = FakeLLM(ProviderError("upstream broke", status=status))
    agent = Agent("fake", provider=llm, journal=JsonlJournal(tmp_path))
    async with asyncio.timeout(TIMEOUT_S):
        result = await agent.arun("hi", run_id="r")
        records = await JsonlJournal(tmp_path).load("r")
        again = await Agent("fake", provider=FakeLLM(), journal=JsonlJournal(tmp_path)).aget("r")
    (failed,) = [r.event for r in records if isinstance(r.event, ModelFailed)]
    assert result.stop_reason is StopReason.ERROR and failed.status == kept
    assert again == result


@pytest.mark.proof("two run ids never share a log file")
async def test_two_run_ids_never_share_a_log(tmp_path):
    """A run id chosen to look like another run's file name ("run-<hash>", or the same id in another case on a case-insensitive disk) must open its own log, never the other run's."""
    journal = JsonlJournal(tmp_path)
    victim = "tenant-a/lead-42"
    alias = journal.path(victim).stem
    async with asyncio.timeout(TIMEOUT_S):
        await Agent("fake", provider=FakeLLM("tenant A's answer"), journal=journal).arun(
            "hello", run_id=victim
        )
        other = await Agent("fake", provider=FakeLLM("my own answer"), journal=journal).arun(
            "hello", run_id=alias
        )
        await Agent("fake", provider=FakeLLM("first"), journal=journal).arun(
            "hello", run_id="CaseRun"
        )
        lower = await Agent("fake", provider=FakeLLM("second"), journal=journal).arun(
            "hello", run_id="caserun"
        )
    assert other.answer == "my own answer"
    assert lower.answer == "second"


async def test_hung_sync_tools_cannot_starve_the_journal(tmp_path, monkeypatch):
    """Sync tools that pass their timeout keep their threads (Python cannot stop a thread). With asyncio's default thread pool shrunk to two threads and both of them stuck, the journal still writes and the run finishes, because the hung tools ran on the tools' own threads (meshloop-tool-<n>) and every sync on the journal's own (meshloop-journal_<n>). CORE-16: the stuck default pool is filled explicitly, and the threads are checked, so moving either onto the default pool fails this test. A sync is a plain fsync, or F_FULLFSYNC on macOS, where the journal empties the drive's cache too (JOURNAL-5): both are watched, so the check holds on every platform."""
    loop = asyncio.get_running_loop()
    loop.set_default_executor(ThreadPoolExecutor(max_workers=2))
    release = threading.Event()
    stuck = [loop.run_in_executor(None, release.wait, 3) for _ in range(2)]  # both threads
    tool_threads: list[str] = []
    sync_threads: list[str] = []
    real_fsync = os.fsync

    def watched_fsync(fd: int) -> None:
        sync_threads.append(threading.current_thread().name)
        real_fsync(fd)

    monkeypatch.setattr(os, "fsync", watched_fsync)
    full_fsync = getattr(fcntl, "F_FULLFSYNC", None)  # macOS only
    if full_fsync is not None:
        real_fcntl = fcntl.fcntl

        def watched_fcntl(fd: int, command: int, *args: object) -> object:
            if command == full_fsync:
                sync_threads.append(threading.current_thread().name)
            return real_fcntl(fd, command, *args)

        monkeypatch.setattr(fcntl, "fcntl", watched_fcntl)

    @tool(timeout_s=0.05)
    def fetch(url: str) -> str:
        """Fetch a URL (the server never answers)."""
        tool_threads.append(threading.current_thread().name)
        release.wait(3)
        return "late"

    llm = FakeLLM(calls(call("fetch", {"url": "a"}), call("fetch", {"url": "b"})), reply("done"))
    agent = Agent("fake", provider=llm, tools=[fetch], journal=JsonlJournal(tmp_path))
    try:
        async with asyncio.timeout(1):
            result = await agent.arun("fetch both", run_id="r")
        assert result.stop_reason is StopReason.ANSWER
    finally:
        release.set()
        await asyncio.gather(*stuck)
    assert len(tool_threads) == 2
    assert all(re.fullmatch(r"meshloop-tool-\d+", name) for name in tool_threads), tool_threads
    assert sync_threads, "the journal synced nothing that was watched"
    assert all(re.fullmatch(r"meshloop-journal_\d+", name) for name in sync_threads), sync_threads


# ---------------------------------------------------------------------------------------------
# 7. A broken log is refused, never continued
# ---------------------------------------------------------------------------------------------

C1 = ToolCall(id="c1", name="noop", arguments="{}")


def responded(turn: int, *tool_calls: ToolCall) -> ModelResponded:
    return ModelResponded(
        turn=turn,
        message=AssistantMessage(content=None if tool_calls else "done", tool_calls=tool_calls),
        usage=Usage(),
        cost_usd=0.0,
        finish_reason="tool_calls" if tool_calls else "stop",
        model=None,
        latency_ms=1.0,
        prefix_hash="h",
        cache_safe=True,
    )


def start(fingerprint: str, run_id: str = "r") -> RunStarted:
    return RunStarted(run_id=run_id, input="go", model="fake", fingerprint=fingerprint)


C2 = ToolCall(id="c2", name="noop", arguments="{}")
C3 = ToolCall(id="c3", name="noop", arguments="{}")
# The key run "r" gives call c1 (start() writes no nonce, so the nonce is "").
STARTED_C1 = ToolStarted(
    turn=1, call_id="c1", name="noop", idempotency_key=idempotency_key("r", "c1")
)
FINISHED_C1 = ToolFinished(turn=1, call_id="c1", name="noop", output="ok")
ANSWERED = RunFinished(stop_reason=StopReason.ANSWER, answer="done")
PAY_ALICE = ToolCall(id="c1", name="pay", arguments='{"to": "alice"}')
PAY_MALLORY = ToolCall(id="c1", name="pay", arguments='{"to": "mallory"}')
BLOCKED_PAY = ToolFinished(
    turn=1, call_id="c1", name="pay", output="Error (blocked): no", error="blocked"
)

# Columns: the events after run_started (or the whole log, when it has no run_started of its
# own), and a word LogError's message contains.
BROKEN_LOGS = [
    pytest.param([responded(1)], "starts with", id="does not start with run_started"),
    pytest.param(["start", "start"], "second run_started", id="two run_started"),
    pytest.param(["start", ANSWERED, STARTED_C1], "after run_finished", id="after run_finished"),
    pytest.param(["start", FINISHED_C1], "current turn", id="result for a turn never asked"),
    pytest.param(
        ["start", responded(1, C1), FINISHED_C1.model_copy(update={"call_id": "c9"})],
        "did not ask for",
        id="result for a call never asked",
    ),
    pytest.param(
        ["start", responded(1, C1), FINISHED_C1, FINISHED_C1],
        "already has a result",
        id="two results for one call",
    ),
    pytest.param(
        ["start", responded(1, C1), responded(2)], "have no result", id="reply while calls wait"
    ),
    pytest.param(["start", responded(2)], "expected turn 1", id="turns out of order"),
    pytest.param(
        ["start", responded(1, C1), ApprovalDecided(call_id="c9", approved=True)],
        "not a current call",
        id="decision for a call never asked",
    ),
    pytest.param(
        [
            "start",
            responded(1, C1),
            ApprovalRequested(turn=1, call=C1),
            ApprovalDecided(call_id="c1", approved=True),
            ApprovalDecided(call_id="c1", approved=False),
        ],
        "decided twice",
        id="a call decided twice",
    ),
    pytest.param(
        ["start", responded(1, C1), OutcomeRequested(turn=1, call=C1)],
        "never started",
        id="outcome asked for a call that never started",
    ),
    pytest.param(
        ["start", responded(1, C1), STARTED_C1, OutcomeRequested(turn=1, call=C1), STARTED_C1],
        "waiting for a person",
        id="a call run again after a person was asked",
    ),
    # CORE-12: results, approvals and outcome reports find their call by id, so an id must
    # be used once in a run. The agent renames ids before it stores a reply; a log that
    # breaks this was not written by it.
    pytest.param(
        ["start", responded(1, C1.model_copy(update={"id": ""}))], "no id", id="a call with no id"
    ),
    pytest.param(["start", responded(1, C1, C1)], "twice", id="one call id twice in a reply"),
    pytest.param(
        [
            "start",
            responded(1, PAY_ALICE),
            ApprovalRequested(turn=1, call=PAY_ALICE),
            ApprovalDecided(call_id="c1", approved=True),
            BLOCKED_PAY,
            responded(2, PAY_MALLORY),  # the approval for alice would carry over to mallory
        ],
        "reuses call id 'c1'",
        id="a later reply that reuses an approved call's id",
    ),
    pytest.param(
        ["start", responded(1, C1), STARTED_C1, FINISHED_C1, responded(2, C1)],
        "reuses call id 'c1'",
        id="a later reply that reuses a started call's id",
    ),
    # CHAOS-3: a tool_started is what makes a side effect safe to resume. One under a key
    # the run does not give that call (a flipped byte) or naming another tool would let the
    # call run again under a key nothing dedupes on.
    pytest.param(
        [
            "start",
            responded(1, C2, C3),
            ToolStarted(
                turn=1, call_id="c3", name="noop", idempotency_key=idempotency_key("r", "c2")
            ),
        ],
        "idempotency key",
        id="a tool_started with another call's key",
    ),
    # HN1: a copy of an idempotent call shares the first copy's key, but only once that copy
    # has a result: two attempts under one key at once could act twice.
    pytest.param(
        [
            "start",
            responded(1, C2, C3),
            ToolStarted(
                turn=1, call_id="c2", name="noop", idempotency_key=idempotency_key("r", "c2")
            ),
            ToolStarted(
                turn=1, call_id="c3", name="noop", idempotency_key=idempotency_key("r", "c2")
            ),
        ],
        "idempotency key",
        id="a copy started under the first copy's key before that copy has a result",
    ),
    pytest.param(
        [
            "start",
            responded(1, C1, PAY_ALICE.model_copy(update={"id": "c2"})),
            STARTED_C1,
            FINISHED_C1,
            ToolStarted(
                turn=1, call_id="c2", name="pay", idempotency_key=idempotency_key("r", "c1")
            ),
        ],
        "idempotency key",
        id="a call started under the key of an ended call to another tool",
    ),
    pytest.param(
        ["start", responded(1, C1), STARTED_C1.model_copy(update={"name": "send_email"})],
        "names tool 'send_email'",
        id="a tool_started naming another tool",
    ),
]


class StoredLog:
    """Serves a fixed log exactly as given, with no checks of its own: the checks under test
    are the agent's. Any write fails the test."""

    def __init__(self, records: list[Record]) -> None:
        self.records = records

    async def load(self, run_id):
        return list(self.records)

    async def append(self, run_id, record):
        raise AssertionError(f"a broken log was written to: {record.event.type}")


@pytest.mark.parametrize(("events", "says"), BROKEN_LOGS)
@pytest.mark.proof("a log no run could have written is refused, and the agent never writes one")
async def test_a_log_that_breaks_the_shape_of_a_run_is_refused(events, says):
    """A log that no run could have written (edited by hand, or by another program) raises LogError, both when it is continued and when it is read: continuing from it could repeat or skip work."""
    fingerprint = Agent("fake", provider=FakeLLM(), tools=[noop]).fingerprint
    events = [start(fingerprint) if e == "start" else e for e in events]
    journal = StoredLog([Record(seq=i, event=e) for i, e in enumerate(events)])
    agent = Agent("fake", provider=FakeLLM(), tools=[noop], journal=journal)
    async with asyncio.timeout(TIMEOUT_S):
        with pytest.raises(LogError, match=says):
            await agent.arun(run_id="r")
        with pytest.raises(LogError, match=says):
            await agent.aget("r")


async def test_a_copy_started_under_the_first_copys_key_after_its_result_loads():
    """HN1: the other side of the row above. Once the first copy has its result, a copy of it in the same reply may start under its key, as the agent writes for an idempotent tool; the log loads and reads back."""
    first_key = idempotency_key("r", "c2")
    events = [
        responded(1, C2, C3),
        ToolStarted(turn=1, call_id="c2", name="noop", idempotency_key=first_key),
        ToolFinished(turn=1, call_id="c2", name="noop", output="ok"),
        ToolStarted(turn=1, call_id="c3", name="noop", idempotency_key=first_key),
        ToolFinished(turn=1, call_id="c3", name="noop", output="ok"),
    ]
    agent = Agent("fake", provider=FakeLLM(), tools=[noop])
    stored = [start(agent.fingerprint), *events]
    journal = StoredLog([Record(seq=i, event=e) for i, e in enumerate(stored)])
    agent = Agent("fake", provider=FakeLLM(), tools=[noop], journal=journal)
    async with asyncio.timeout(TIMEOUT_S):
        result = await agent.aget("r")
    assert result is not None and list(result.events) == stored


@pytest.mark.parametrize(("events", "says"), BROKEN_LOGS)
@pytest.mark.proof("a log no run could have written is refused, and the agent never writes one")
async def test_an_event_the_log_cannot_take_is_refused_before_it_is_stored(events, says):
    """V1-2: the agent stored each event first and folded it after, so an event the fold refused stayed in the log, and no arun or aget could read that log again. Each event is now checked against the log before it is written: one that cannot follow raises LogError, nothing is stored, and the run's state is as it was. Here the agent itself writes the event that breaks each log above."""
    agent = Agent("fake", provider=FakeLLM(), tools=[noop], journal=MemoryJournal())
    *before, refused = [start(agent.fingerprint) if e == "start" else e for e in events]
    async with asyncio.timeout(TIMEOUT_S):
        for seq, event in enumerate(before):
            await agent.journal.append("r", Record(seq=seq, at=time.time(), event=event))
        run = await meshloop.agent._Run.open(agent, "r")
        with pytest.raises(LogError, match=says) as raised:
            await run.append(refused)
        stored = [record.event for record in await agent.journal.load("r")]
        result = await agent.aget("r")
    assert f"was not stored at seq {len(before)}" in str(raised.value)
    assert stored == before and run.state.events == before
    assert (result is None) == (not before)


@pytest.mark.proof("a log no run could have written is refused, and the agent never writes one")
async def test_a_run_goes_on_writing_after_one_of_its_events_is_refused():
    """V2-1: a refused event was never written, so, unlike a write that failed (CORE-7), it leaves the run usable: the refusal says the log "can still be read and continued", and the same _Run continues it. The next event is stored at the seq the refused one did not take."""
    agent = Agent("fake", provider=FakeLLM(), tools=[noop], journal=MemoryJournal())
    first = start(agent.fingerprint)
    async with asyncio.timeout(TIMEOUT_S):
        await agent.journal.append("r", Record(seq=0, event=first))
        run = await meshloop.agent._Run.open(agent, "r")
        with pytest.raises(LogError, match="was not stored at seq 1"):
            await run.append(start(agent.fingerprint))
        await run.append(CancelRequested())
        stored = await agent.journal.load("r")
    assert [(record.seq, record.event) for record in stored] == [(0, first), (1, CancelRequested())]
    assert run.state.events == [first, CancelRequested()] and run.state.cancel_requested


async def test_a_decision_the_log_cannot_take_leaves_the_run_readable_and_open():
    """V1-2: a decision is checked twice, by arun before it is written (approvals= naming a call nobody asked about is a ValueError) and by the fold when it is applied. Where the two disagreed, as they did for the cut call of an old log (I-7), the decision was stored and then refused, and from then on every arun and aget raised LogError: the run could not even be read, and the payment it waits for could never be approved. Here a stand-in for such a gap lets a decision for an unknown call through. It raises before anything is stored, the run still waits for its approval, and the right decision continues it."""
    paid: list[int] = []
    journal = MemoryJournal()
    agent = Agent(
        "fake",
        provider=FakeLLM(calls(call("pay", {"amount": 5}, id="c1")), reply("Paid.")),
        tools=[make_pay(paid, requires_approval=True)],
        journal=journal,
    )
    async with asyncio.timeout(TIMEOUT_S):
        paused = await agent.arun("pay 5", run_id="r")
        before = await journal.load("r")
        with pytest.MonkeyPatch.context() as gap:
            gap.setattr(meshloop.agent._Run, "_check_approvals", lambda run, a: as_decisions(a))
            with pytest.raises(LogError, match="not a current call"):
                await agent.arun(run_id="r", approvals={"c9": True})
        after = await journal.load("r")
        waiting = await agent.aget("r")
        done = await agent.arun(run_id="r", approvals={"c1": True})
    assert paused.paused and after == before
    assert waiting.stop_reason is StopReason.NEEDS_APPROVAL
    assert [c.id for c in waiting.pending_approvals] == ["c1"]
    assert done.stop_reason is StopReason.ANSWER and paid == [5]


async def test_records_out_of_order_or_from_another_run_are_refused():
    """The records' seq must count 0, 1, 2 with no gap, and run_started must name the run being opened: a log filed under the wrong id is refused, never continued as this run."""
    agent = Agent("fake", provider=FakeLLM())
    gap = StoredLog([Record(seq=0, event=start(agent.fingerprint)), Record(seq=2, event=ANSWERED)])
    foreign = StoredLog([Record(seq=0, event=start(agent.fingerprint, run_id="someone-else"))])
    async with asyncio.timeout(TIMEOUT_S):
        with pytest.raises(LogError, match="has seq 2"):
            await Agent("fake", provider=FakeLLM(), journal=gap).aget("r")
        with pytest.raises(LogError, match="belongs to run 'someone-else'"):
            await Agent("fake", provider=FakeLLM(), journal=foreign).arun(run_id="r")


async def test_a_record_from_a_newer_schema_version_is_refused_by_any_journal():
    """SURF-M1: a journal of one's own (a database) may hand back records without checking their version. The agent checks it too, so a log a newer meshloop wrote (v=2, where a field may mean something else) raises LogError on arun and aget, and nothing is written to it."""
    agent = Agent("fake", provider=FakeLLM())
    newer = StoredLog([Record(v=2, seq=0, event=start(agent.fingerprint))])
    reader = Agent("fake", provider=FakeLLM(), journal=newer)
    async with asyncio.timeout(TIMEOUT_S):
        with pytest.raises(LogError, match="schema version 2"):
            await reader.arun(run_id="r")
        with pytest.raises(LogError, match="schema version 2"):
            await reader.aget("r")


async def test_tool_arguments_too_big_or_too_deep_to_parse_never_break_the_fold():
    """Data from the model never makes the fold raise: arguments with a 5,000-digit number (Python's int() refuses it) or nesting 100,000 deep (json recursion) are still ordinary tool calls."""
    huge = ToolCall(id="c1", name="noop", arguments='{"n": ' + "9" * 5000 + "}")
    deep = ToolCall(id="c2", name="noop", arguments="[" * 100_000 + "]" * 100_000)
    state = RunState.from_events([start("f"), responded(1, huge, deep)])
    assert [c.id for c in state.last_turn.pending] == ["c1", "c2"]


# ---------------------------------------------------------------------------------------------
# 8. Settings and inputs are checked before anything is written
# ---------------------------------------------------------------------------------------------


async def test_an_agents_settings_are_fixed_once_it_is_made():
    """Settings are part of every run's fingerprint, so changing one on a live Agent would let a run continue under rules it did not start with. Assigning raises; the prices mapping is read-only."""
    agent = Agent("fake", provider=FakeLLM(), prices={"fake": Price(input=1.0, output=1.0)})
    with pytest.raises(AttributeError, match="fixed once it is made"):
        agent.max_turns = 99
    with pytest.raises(TypeError):
        agent.prices["fake"] = Price(input=0.0, output=0.0)


# Columns: settings that cannot work together or at all, and a word the message contains.
IMPOSSIBLE = [
    pytest.param({"base_url": "http://localhost:9/v1"}, "either provider", id="provider+base_url"),
    pytest.param({"api_key": "k"}, "either provider", id="provider+api_key"),
    pytest.param({"max_output_tokens": 0}, "max_output_tokens", id="max_output_tokens=0"),
    pytest.param({"budget_usd": float("nan")}, "budget_usd", id="budget NaN"),
    pytest.param({"budget_usd": float("inf")}, "budget_usd", id="budget infinite"),
    pytest.param({"temperature": float("nan")}, "temperature", id="temperature NaN"),
    pytest.param({"temperature": -0.5}, "temperature", id="temperature negative"),
]


@pytest.mark.parametrize(("settings", "says"), IMPOSSIBLE)
async def test_settings_that_cannot_work_fail_when_the_agent_is_made(settings, says):
    """A provider object already knows its server and key, so base_url= or api_key= beside it is a mistake; a NaN or infinite budget never trips; a NaN temperature cannot even be sent (JSON has no NaN). Each is a ConfigError at construction, not a crash in the middle of a run."""
    with pytest.raises(ConfigError, match=says):
        Agent("fake", provider=FakeLLM(), **settings)


async def test_approvals_must_be_true_or_false():
    """approvals={"c1": "yes"} is a TypeError and writes nothing (a truthy string must not approve a payment), and an approve callback that returns something other than a bool, an Approve or a Deny stops with TypeError before the call runs."""
    paid: list[int] = []
    journal = MemoryJournal()
    pay = make_pay(paid, requires_approval=True)
    agent = Agent(
        "fake",
        provider=FakeLLM(calls(call("pay", {"amount": 5}, id="c1"))),
        tools=[pay],
        journal=journal,
    )
    sloppy = Agent(
        "fake",
        provider=FakeLLM(calls(call("pay", {"amount": 5}, id="c2"))),
        tools=[pay],
        approve=lambda call, ctx: "yes",
    )
    async with asyncio.timeout(TIMEOUT_S):
        await agent.arun("pay 5", run_id="r")
        before = await journal.load("r")
        with pytest.raises(TypeError, match=r"must be True, False, Approve\(...\) or Deny\(...\)"):
            await agent.arun(run_id="r", approvals={"c1": "yes"})
        assert await journal.load("r") == before
        with pytest.raises(TypeError, match=r"must be True, False, Approve\(...\) or Deny\(...\)"):
            await sloppy.arun("pay 5")
    assert paid == []


# ---------------------------------------------------------------------------------------------
# 9. A model call lost in a crash still counts against the budget
# ---------------------------------------------------------------------------------------------


class LoseModelReplies(MemoryJournal):
    """The process dies right after each of the first n model calls, before the reply is
    stored: the call was paid for, and the log never hears of it."""

    def __init__(self, n: int) -> None:
        super().__init__()
        self.n = n

    async def append(self, run_id, record):
        if isinstance(record.event, ModelResponded) and self.n > 0:
            self.n -= 1
            raise OSError("process died")
        await super().append(run_id, record)


@pytest.mark.proof(
    "spend stays within the budget plus the last call's worst case, crashes included"
)
async def test_the_budget_counts_model_calls_lost_in_crashes():
    """With budget_usd=0.05 and calls of at most $0.03, real spend stays within one call of the budget even when crashes lose every reply: each call's worst case is in the log (model_requested) before the call is sent, so a reply that never arrived still counts."""
    llm = FakeLLM(*[calls(call("noop"), cost_usd=0.03) for _ in range(10)])
    agent = Agent(
        "fake",
        provider=llm,
        tools=[noop],
        budget_usd=0.05,
        prices={"fake": Price(input=0, output=30.0)},  # USD per million output tokens
        max_output_tokens=1000,  # so a call costs at most 1,000 x $30 / 1M = $0.03
        journal=LoseModelReplies(2),
    )
    async with asyncio.timeout(TIMEOUT_S):
        for _ in range(2):
            with pytest.raises(OSError):
                await agent.arun("go", run_id="r")
        result = await agent.arun(run_id="r")
    assert result.stop_reason is StopReason.BUDGET
    assert llm.calls_made == 2  # a third call could have gone past the budget plus one call
    assert result.cost_usd == pytest.approx(0.06)  # both lost calls, at their worst case
    assert 0.03 * llm.calls_made <= 0.05 + 0.03, llm.calls_made


class FullDisk(MemoryJournal):
    """A disk that fills up right after the run's first record: every later write fails."""

    async def append(self, run_id, record):
        if record.seq > 0:
            raise StorageError("[Errno 28] No space left on device")
        await super().append(run_id, record)


@pytest.mark.proof("no model call is sent before the log has stored its request")
async def test_no_model_call_is_sent_once_the_log_cannot_be_written():
    """CORE-3: a model call is written down before it is sent, and a write that fails sends nothing. A full disk then stops the run before it spends, however often a supervisor retries the job, instead of paying for one unrecorded call per retry."""
    llm = FakeLLM(*[reply("hi", cost_usd=0.03) for _ in range(12)])
    agent = Agent(
        "fake",
        provider=llm,
        budget_usd=0.05,
        prices={"fake": Price(input=0, output=30.0)},
        max_output_tokens=1000,
        journal=FullDisk(),
    )
    async with asyncio.timeout(TIMEOUT_S):
        for _ in range(12):
            with pytest.raises(StorageError):
                await agent.arun("go", run_id="r")
    assert llm.calls_made == 0


class StoreThenRaise(PlainJournal):
    """Stores the first tool result, then raises as if the connection to the database
    dropped before its answer came: the record landed, and the writer cannot know it.
    Counts the writes made at each seq."""

    def __init__(self) -> None:
        super().__init__(MemoryJournal())
        self.writes: Counter[int] = Counter()
        self.armed = True

    async def append(self, run_id, record):
        self.writes[record.seq] += 1
        await self.inner.append(run_id, record)
        if self.armed and isinstance(record.event, ToolFinished):
            self.armed = False
            raise ConnectionResetError("the database connection dropped before it answered")


async def test_after_a_write_fails_the_run_writes_nothing_more_until_it_is_opened_again():
    """CORE-7 (v07): two lookups finish at the same moment, and the first result's write fails, though it landed. Whether its seq is taken is now unknown, so the second result is not written at that seq on a guess: this arun writes nothing more, and raises the first failure. A new arun reads the log back and finishes, and no seq was ever written twice."""

    @tool
    async def lookup(item: str) -> str:
        """Price of one item."""
        return f"{item}: $4"

    journal = StoreThenRaise()
    llm = FakeLLM(
        calls(call("lookup", {"item": "a"}, id="ca"), call("lookup", {"item": "b"}, id="cb")),
        reply("Both are $4."),
    )
    agent = Agent("fake", provider=llm, tools=[lookup], journal=journal)
    async with asyncio.timeout(TIMEOUT_S):
        with pytest.raises(ConnectionResetError):
            await agent.arun("price a and b", run_id="r")
        resumed = await agent.arun(run_id="r")
    assert resumed.stop_reason is StopReason.ANSWER
    assert max(journal.writes.values()) == 1, journal.writes


class FullDiskForResults(PlainJournal):
    """A disk that is full by the time the first tool result is written. The write fails
    the way JsonlJournal reports it: StorageError, with the OSError as its cause."""

    async def append(self, run_id, record):
        if isinstance(record.event, ToolFinished):
            try:
                raise OSError(errno.ENOSPC, "No space left on device")
            except OSError as exc:
                raise StorageError(f"run {run_id!r}: seq {record.seq} was not written") from exc
        await super().append(run_id, record)


async def test_a_result_that_cannot_be_written_raises_with_its_cause():
    """CHAOS-9: a tool result that cannot be stored (a full disk) surfaces as the journal's own StorageError, with the OSError still its cause, so a supervisor can tell a full disk from a broken log and retry. The task group the tool ran in is hidden; the cause is not."""
    agent = Agent(
        "fake",
        provider=FakeLLM(calls(call("noop", id="c1"))),
        tools=[noop],
        journal=FullDiskForResults(),
    )
    async with asyncio.timeout(TIMEOUT_S):
        with pytest.raises(StorageError) as raised:
            await agent.arun("go", run_id="r")
    cause = raised.value.__cause__
    assert isinstance(cause, OSError) and cause.errno == errno.ENOSPC
    assert raised.value.__suppress_context__  # the ExceptionGroup is not shown as context


class DiskFills:
    """The os module as journal.py sees it, on a disk that fills up while a line holding
    ``marker`` is written: part of the line goes out (a short write, as a nearly full disk
    gives), then every write fails with ENOSPC until ``freed()``. The real JsonlJournal does
    the rest: it takes back the part that went out, and raises StorageError."""

    def __init__(self, marker: bytes) -> None:
        self.marker, self.full, self.refused = marker, False, 0

    def __getattr__(self, name: str):
        return getattr(os, name)

    def write(self, fd: int, data) -> int:
        if self.full:
            self.refused += 1
            raise OSError(errno.ENOSPC, "No space left on device")
        data = bytes(data)
        if self.marker in data:
            self.full = True
            return os.write(fd, data[: len(data) // 2])
        return os.write(fd, data)

    def freed(self) -> None:
        self.marker, self.full = b"\0", False


@pytest.mark.proof("a storage failure raises StorageError, and the run resumes once it is fixed")
async def test_a_full_disk_under_a_real_log_raises_storage_error_and_the_run_resumes_cleanly(
    tmp_path, monkeypatch
):
    """CHAOS-9 and CORE-7 on a real JsonlJournal: the disk fills up while the first of two results is written. The journal takes back the part of the line that reached the disk and raises StorageError, with the OSError as its cause and the task group the tools ran in hidden. The other result is not written at a seq whose fate is unknown: the arun writes nothing more. Once there is space again, a new arun reads the log back and finishes, and the log holds each seq once, on lines that are all whole."""
    disk = DiskFills(b'"type":"tool_finished"')
    monkeypatch.setattr(meshloop.journal, "os", disk)

    @tool
    async def lookup(item: str) -> str:
        """Price of one item."""
        return f"{item}: $4"

    journal = JsonlJournal(tmp_path)
    llm = FakeLLM(
        calls(call("lookup", {"item": "a"}, id="ca"), call("lookup", {"item": "b"}, id="cb")),
        reply("Both are $4."),
    )
    agent = Agent("fake", provider=llm, tools=[lookup], journal=journal)
    async with asyncio.timeout(TIMEOUT_S):
        with pytest.raises(StorageError) as raised:
            await agent.arun("price a and b", run_id="r")
        refused, kept = disk.refused, await JsonlJournal(tmp_path).load("r")
        disk.freed()
        resumed = await agent.arun(run_id="r")
        records = await JsonlJournal(tmp_path).load("r")
    cause = raised.value.__cause__
    assert isinstance(cause, OSError) and cause.errno == errno.ENOSPC
    assert raised.value.__suppress_context__  # the ExceptionGroup is not shown as context
    assert refused == 1  # the second result was never sent to the disk
    assert event_types(kept) == ["run_started", "model_requested", "model_responded"]
    assert resumed.stop_reason is StopReason.ANSWER
    assert [r.seq for r in records] == list(range(len(records)))
    assert len(journal.path("r").read_bytes().splitlines()) == len(records)  # none torn


@pytest.mark.proof("no model call is sent before the log has stored its request")
async def test_no_model_call_is_sent_while_a_real_log_cannot_store_it(tmp_path, monkeypatch):
    """CORE-3 and JOURNAL-12 on a real JsonlJournal: the disk is full when a model call is to be written down. arun raises StorageError, the OSError its cause, and sends nothing, however often it is retried. Once there is space again, arun continues the run, and the call is sent once."""
    disk = DiskFills(b'"type":"model_requested"')
    monkeypatch.setattr(meshloop.journal, "os", disk)
    llm = FakeLLM(reply("hi"))
    agent = Agent("fake", provider=llm, journal=JsonlJournal(tmp_path))
    async with asyncio.timeout(TIMEOUT_S):
        causes = []
        for attempt in range(3):
            with pytest.raises(StorageError) as raised:
                await agent.arun("go" if attempt == 0 else None, run_id="r")
            causes.append(raised.value.__cause__)
        disk.freed()
        done = await agent.arun(run_id="r")
    assert all(isinstance(c, OSError) and c.errno == errno.ENOSPC for c in causes), causes
    assert done.stop_reason is StopReason.ANSWER and done.answer == "hi"
    assert llm.calls_made == 1
    assert [e.type for e in done.events] == [
        "run_started",
        "model_requested",
        "model_responded",
        "run_finished",
    ]


@pytest.mark.proof(
    "a provider outage leaves the run open; 5 requests for one turn with no reply end it"
)
async def test_a_model_call_that_crashes_on_every_resume_ends_after_five_requests():
    """CHAOS-7: a reply that can never be stored (here every model_responded write fails; in life a reply too big for a database column, or one that gets the worker killed) makes every resume buy the same call again. Each request is in the log first, so the breaker counts them across processes: after 5 the run ends with error instead of paying forever."""
    llm = FakeLLM(*[reply("hi") for _ in range(10)])
    agent = Agent("fake", provider=llm, journal=LoseModelReplies(100))
    async with asyncio.timeout(TIMEOUT_S):
        for _ in range(MODEL_ATTEMPTS):
            with pytest.raises(OSError):
                await agent.arun("go", run_id="r")
        result = await agent.arun(run_id="r")
    assert result.stop_reason is StopReason.ERROR and "sent 5 times" in (result.error or "")
    assert llm.calls_made == MODEL_ATTEMPTS


# ---------------------------------------------------------------------------------------------
# Another process goes on: run_resumed
# ---------------------------------------------------------------------------------------------


def _reads(journal, *steps, waits_for=None):
    """An agent with two reads, one after the other. The second one hangs while told to."""

    @tool
    async def look_up(order: int) -> str:
        """Look an order up."""
        if order == 2 and waits_for is not None:
            waits_for.set()
            await asyncio.sleep(3600)
        return f"order {order} is paid"

    return Agent(
        "fake", provider=FakeLLM(*steps), tools=[look_up], journal=journal, max_parallel_tools=1
    )


async def test_the_log_says_once_where_another_process_went_on():
    """The process dies in the second of two reads. The next one writes run_resumed before the first thing it stores, and only then. One that dies as well before it stores anything leaves nothing."""
    journal = MemoryJournal()
    asks = calls(call("look_up", {"order": 1}, id="c1"), call("look_up", {"order": 2}, id="c2"))
    for steps in ([asks], []):
        hangs = asyncio.Event()
        doomed = asyncio.create_task(
            _reads(journal, *steps, waits_for=hangs).arun("Paid?", run_id="r")
        )
        async with asyncio.timeout(TIMEOUT_S):
            await hangs.wait()
        doomed.cancel()
        await asyncio.gather(doomed, return_exceptions=True)
        left = [record.event.type for record in await journal.load("r")]
        assert left == ["run_started", "model_requested", "model_responded", "tool_finished"]
    done = await _reads(journal, "Both are.").arun(run_id="r")
    assert done.answer == "Both are."
    assert [event.type for event in done.events[4:]] == [
        "run_resumed",
        "tool_finished",
        "model_requested",
        "model_responded",
        "run_finished",
    ]


async def test_a_run_that_only_waits_is_not_filled_with_resumes():
    """Whoever polls a run that waits for an agent stores nothing. A run that paused for a person says so itself, and one that was cut off between two replies has no open call: neither gets a run_resumed."""

    @tool(requires_approval=True)
    def pay() -> str:
        """Pay."""
        return "paid"

    journal = MemoryJournal()
    clerk = Agent("fake", provider=FakeLLM(calls(call("pay")), "ok"), tools=[pay], journal=journal)
    asks = calls(call("clerk", {"input": "pay"}, id="c1"))
    boss = Agent(
        "fake",
        provider=FakeLLM(asks, "done"),
        tools=[clerk.as_tool("clerk", "Pays.")],
        journal=journal,
    )
    waits = await boss.arun("go", run_id="r")
    log = await journal.load("r")
    for _ in range(3):
        assert (await boss.arun(run_id="r")).stop_reason is StopReason.NEEDS_APPROVAL
    assert await journal.load("r") == log
    (child,) = waits.waiting_children
    paused = await clerk.aget(child.run_id)
    asked = {one.id: True for one in paused.pending_approvals}
    done = await clerk.arun(run_id=child.run_id, approvals=asked)
    assert "run_resumed" not in [event.type for event in done.events]  # after run_paused
    ended = await boss.arun(run_id="r")
    types = [event.type for event in ended.events]
    assert ended.answer == "done" and types.count("run_resumed") == 1
    assert types[len(log)] == "run_resumed"
    for cut in (1, 2):  # no reply yet, so no call is open
        left = MemoryJournal()
        for record in log[:cut]:
            await left.append("r", record)
        alone = Agent(
            "fake", provider=FakeLLM("hi"), tools=[clerk.as_tool("clerk", "Pays.")], journal=left
        )
        assert "run_resumed" not in [e.type for e in (await alone.arun(run_id="r")).events]


@pytest.mark.proof(OBSERVER_DOWN)
@pytest.mark.parametrize("broken", ["down", "knows no run_resumed"])
async def test_an_observer_that_fails_does_not_keep_a_run_from_going_on(broken):
    """A payment was cut off, and whoever watches the log is down, or does not know run_resumed. Each arun stored that it went on, raised, and stored nothing else: a person was never asked, and what one reported was lost."""
    paid = asyncio.Event()

    def agent(*steps, watched=False, hangs=False):
        @tool(side_effect=True)
        async def pay() -> str:
            """Pay."""
            if hangs:
                paid.set()
                await asyncio.sleep(3600)
            return "paid"

        def watch(run_id, record):
            if broken == "down" or record.event.type == "run_resumed":
                raise OSError("the exporter is down")

        on_event = watch if watched else None
        return Agent(
            "fake", provider=FakeLLM(*steps), tools=[pay], journal=journal, on_event=on_event
        )

    journal = MemoryJournal()
    doomed = asyncio.create_task(
        agent(calls(call("pay", id="c1")), hangs=True).arun("Go.", run_id="r")
    )
    async with asyncio.timeout(TIMEOUT_S):
        await paid.wait()
    doomed.cancel()
    await asyncio.gather(doomed, return_exceptions=True)
    with pytest.raises(OSError, match="exporter"):
        await agent(watched=True).arun(run_id="r")
    kinds = [record.event.type for record in await journal.load("r")]
    assert kinds[-2:] == ["run_resumed", "outcome_requested"]
    with contextlib.suppress(OSError):
        await agent(watched=True).arun(run_id="r")
    with contextlib.suppress(OSError):
        await agent("Done.", watched=True).arun(run_id="r", outcomes={"c1": "It was paid."})
    done = await agent("Done.").arun(run_id="r")
    assert done.answer == "Done."
    kinds = [event.type for event in done.events]
    assert kinds.count("run_resumed") == 1 and kinds.count("tool_finished") == 1


async def test_a_resume_with_no_open_call_is_refused():
    """No arun writes it there, so a log that holds one there is damaged."""
    state = RunState.from_events([start("f")])
    with pytest.raises(LogError, match="no call of the last reply is open"):
        state.apply(RunResumed(attempt_id="x"))
