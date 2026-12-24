"""Durability: what a run's log promises when a process crashes, two callers race, a task is
cancelled in the middle of a write, or a deploy lands between a pause and its resume.

Every test here started as an attack on the event log, written to break it: a crash at a
chosen write, a double-clicked Approve, a status check on a run that is still working, a
cancel while the disk is slow, a log edited by hand. Each now states the rule that holds.
One is still an expected failure, a known gap with a planned fix; its marker says where.

As in test_agent.py, every await sits under asyncio.timeout, so a bug fails instead of hanging.
"""

import asyncio
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import pytest

from meshloop import (
    Agent,
    ApprovalDecided,
    ApprovalRequested,
    ConfigError,
    Hooks,
    JsonlJournal,
    LogError,
    MemoryJournal,
    ModelResponded,
    OutcomeRequested,
    Price,
    Record,
    ReplayError,
    RunBusyError,
    RunFinished,
    RunStarted,
    StopReason,
    ToolCall,
    ToolContext,
    ToolFinished,
    ToolStarted,
    Usage,
    tool,
)
from meshloop.agent import IDEMPOTENT_ATTEMPTS
from meshloop.state import RunState
from meshloop.testing import FakeLLM, call, calls, reply
from meshloop.tools import idempotency_key
from meshloop.types import AssistantMessage, ModelResponse, SystemMessage, ToolMessage

pytestmark = pytest.mark.asyncio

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
    disk that stalls."""

    def __init__(self, inner, event_type: type, delay: float) -> None:
        super().__init__(inner)
        self.event_type, self.delay = event_type, delay

    async def append(self, run_id, record):
        if self.delay and isinstance(record.event, self.event_type):
            delay, self.delay = self.delay, 0.0
            await asyncio.to_thread(time.sleep, delay)
        await self.inner.append(run_id, record)


@pytest.fixture(params=["memory", "no-lease", "jsonl"])
def journal(request, tmp_path):
    """One of each kind of journal: one with an in-process lease, one with no lease at all
    (the agent then guards the run itself), and the file journal."""
    if request.param == "memory":
        return YieldingJournal()
    if request.param == "no-lease":
        return PlainJournal()
    return JsonlJournal(tmp_path)


def event_types(records) -> list[str]:
    return [r.event.type for r in records]


@tool
def noop() -> str:
    """Do nothing."""
    return "ok"


# ---------------------------------------------------------------------------------------------
# 1. A crash at a chosen point resumes cleanly
# ---------------------------------------------------------------------------------------------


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
    assert event_types(records) == ["run_started", "model_responded", "run_finished"]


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
        await asyncio.sleep(0.1)  # the model has answered; its reply is being written
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        resumed = await agent.arun(run_id="r")
        records = await JsonlJournal(tmp_path).load("r")
    assert resumed.answer == "first answer" and llm.calls_made == 1
    assert event_types(records) == ["run_started", "model_responded", "run_finished"]


async def test_an_unknown_outcome_comes_before_a_cancel():
    """A run with a cut-off side effect is resumed with cancel already set. Ending the run there would bury an email nobody has checked, so it pauses for the outcome first; once a person reports it, the cancel takes effect."""
    sent: list[str] = []

    @tool(side_effect=True)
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
        cancelled = await agent.arun(run_id="r", outcomes={"c1": "Sent."}, cancel=stop)
    assert paused.stop_reason is StopReason.OUTCOME_UNKNOWN
    assert cancelled.stop_reason is StopReason.CANCELLED and cancelled.error is None
    assert sent == ["a@example.com"]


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


# ---------------------------------------------------------------------------------------------
# 5. Calls cut off in the middle
# ---------------------------------------------------------------------------------------------


async def test_a_side_effect_that_times_out_pauses_instead_of_being_retried_under_a_new_key():
    """A sync email tool passes its timeout, but its thread cannot be stopped and the email goes out anyway. Telling the model "it did not finish" would make it ask again, under a new key, and the email would go out twice. The run pauses instead, and a person says what happened."""
    sent: list[str] = []

    @tool(side_effect=True, timeout_s=0.05)
    def send_email(to: str) -> str:
        """Send an email."""
        time.sleep(0.2)
        sent.append(to)
        return "sent"

    llm = FakeLLM(calls(call("send_email", {"to": "a@example.com"}, id="c1")), reply("Sent once."))
    agent = Agent("fake", provider=llm, tools=[send_email])
    async with asyncio.timeout(TIMEOUT_S):
        paused = await agent.arun("email a", run_id="r")
        await asyncio.sleep(0.3)  # the thread finishes; the email leaves after all
        done = await agent.arun(
            run_id="r", outcomes={"c1": "Sent: it arrived 150 ms after the timeout."}
        )
    assert paused.stop_reason is StopReason.OUTCOME_UNKNOWN
    assert [c.id for c in paused.unknown_outcomes] == ["c1"]
    assert not any(isinstance(e, ToolFinished) for e in paused.events)
    assert done.stop_reason is StopReason.ANSWER and llm.calls_made == 2
    assert sent == ["a@example.com"]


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


async def test_hung_sync_tools_cannot_starve_the_journal(tmp_path):
    """Sync tools that pass their timeout keep their threads (Python cannot stop a thread). Even with asyncio's default thread pool shrunk to two and both threads stuck, the journal still writes and the run finishes: tools and the journal each have their own threads."""
    loop = asyncio.get_running_loop()
    loop.set_default_executor(ThreadPoolExecutor(max_workers=2))
    release = threading.Event()

    @tool(timeout_s=0.05)
    def fetch(url: str) -> str:
        """Fetch a URL (the server never answers)."""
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


STARTED_C1 = ToolStarted(turn=1, call_id="c1", name="noop", idempotency_key="k")
FINISHED_C1 = ToolFinished(turn=1, call_id="c1", name="noop", output="ok")
ANSWERED = RunFinished(stop_reason=StopReason.ANSWER, answer="done")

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
    """approvals={"c1": "yes"} is a TypeError and writes nothing (a truthy string must not approve a payment), and an approve callback that returns something other than a bool stops with TypeError before the call runs."""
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
        with pytest.raises(TypeError, match="True or False"):
            await agent.arun(run_id="r", approvals={"c1": "yes"})
        assert await journal.load("r") == before
        with pytest.raises(TypeError, match="True or False"):
            await sloppy.arun("pay 5")
    assert paid == []


# ---------------------------------------------------------------------------------------------
# 9. Known gaps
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


@pytest.mark.xfail(
    strict=True,
    reason="KNOWN GAP, fixed in Layer 3: the budget counts only replies that reached the log. "
    "The fix reserves a call's worst-case cost in the log before the call is sent.",
)
async def test_the_budget_counts_model_calls_lost_in_crashes():
    """With budget_usd=0.05 and calls at $0.03, real spend must stay within one call of the budget even if crashes lose replies; today each lost reply is spent but never counted."""
    llm = FakeLLM(*[calls(call("noop"), cost_usd=0.03) for _ in range(10)])
    agent = Agent("fake", provider=llm, tools=[noop], budget_usd=0.05, journal=LoseModelReplies(2))
    async with asyncio.timeout(TIMEOUT_S):
        for _ in range(2):
            with pytest.raises(OSError):
                await agent.arun("go", run_id="r")
        await agent.arun(run_id="r")
    assert 0.03 * llm.calls_made <= 0.05 + 0.03, llm.calls_made
