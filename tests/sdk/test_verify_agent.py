"""What an agent does with a tool's check (``tool(verify=...)``, ``Toolbox(verifiers=...)``).

test_verify.py proves the runner of a check. These prove the agent's half, through FakeLLM:

 1. The settings     which tools may have a check, and that it is no part of the fingerprint
 2. After a call     the verdict is stored with the result; where the tool and the check
                     disagree, no side effect is offered to the model a second time
 3. After a cut-off  the check is asked before a person is, and settles what it can
 4. Resumes          a call whose verdict the log holds is never checked again
 5. Recovery         a parent whose cut-off call a check may settle still waits for its child
"""

import asyncio
import threading
from typing import Any

import pytest

from meshloop import (
    Agent,
    ConfigError,
    Hooks,
    JsonlJournal,
    MemoryJournal,
    OutcomeUnknown,
    Record,
    RunResult,
    RunStarted,
    StopReason,
    StorageError,
    Tool,
    ToolCall,
    ToolContext,
    ToolFinished,
    ToolStarted,
    tool,
)
from meshloop._verdicts import NOTE_CHARS
from meshloop.events import OutcomeRequested, ToolSpent
from meshloop.recovery import scan
from meshloop.testing import FakeLLM, call, calls, reply
from meshloop.tools import (
    StopRun,
    Toolbox,
    ToolFailure,
    ToolOutcome,
    ToolResult,
    idempotency_key,
    in_flight,
)
from meshloop.verify import Verdict, did_not_happen, happened, still_unknown

pytestmark = pytest.mark.asyncio

CLAIM = (
    "a side effect whose tool has a check is checked after it ran and before a person is asked, "
    "and a call whose verdict is in the log is never checked or run again"
)
SAFE = (
    "a check is never asked while an attempt of its call still runs in this process, and where a "
    "tool and its check disagree a person decides"
)
HAPPENED = happened("the bank shows receipt 7")
REFUSED = did_not_happen("the bank refused the card")
UNSURE = still_unknown("the bank is slow")
HANG_S = 30.0  # nothing here takes long; a wait this long means that it never comes


class Bank:
    """A payment tool and its check, both scripted. ``does``: what the tool does after the
    charge was made: returns, fails (and says that it was not made), loses the reply, or raises
    an error that proves nothing."""

    def __init__(self, does: str, *verdicts: Verdict) -> None:
        self.does, self.verdicts = does, list(verdicts)
        self.says = "paid"
        self.charged = 0
        self.asked: list[tuple[dict[str, Any], ToolContext]] = []

    def check(self, arguments: dict[str, Any], ctx: ToolContext) -> Verdict:
        self.asked.append((arguments, ctx))
        return self.verdicts.pop(0) if len(self.verdicts) > 1 else self.verdicts[0]

    def tool(self, **flags: Any) -> Tool:
        @tool(verify=self.check, **{"side_effect": True, **flags})
        async def pay(cents: int) -> str:
            """Charge the card."""
            self.charged += 1
            if self.does == "loses the reply":
                raise OutcomeUnknown("the connection dropped after sending")
            if self.does == "fails":
                raise ToolFailure("exception", "502 from the bank")
            if self.does == "raises":
                raise RuntimeError("502 from the bank")
            return self.says

        return pay


def model(*ids: str) -> FakeLLM:
    return FakeLLM(calls(*(call("pay", {"cents": 500}, id=i) for i in ids or ["c1"])), reply("ok"))


async def drive(agent: Agent, *args: Any, **kwargs: Any) -> RunResult:
    async with asyncio.timeout(5):
        return await agent.arun(*args, **kwargs)


def results(result: RunResult) -> list[ToolFinished]:
    return [e for e in result.events if isinstance(e, ToolFinished)]


def questions(result: RunResult) -> list[OutcomeRequested]:
    return [e for e in result.events if isinstance(e, OutcomeRequested)]


# ---- 1. The settings --------------------------------------------------------------------------


async def test_only_a_side_effect_can_have_a_check_and_it_never_changes():
    bank = Bank("returns", HAPPENED)
    pay = bank.tool()
    assert pay.verify == bank.check
    with pytest.raises(AttributeError):
        pay.verify = None  # type: ignore[misc]

    def look(q: str) -> str:
        """Look something up."""
        return q

    with pytest.raises(ConfigError, match="no side effect"):
        tool(verify=bank.check)(look)
    with pytest.raises(ConfigError, match="must be a function"):
        tool(side_effect=True, verify="yes")(look)  # type: ignore[call-overload]


async def test_a_check_can_be_given_by_name_to_a_tool_that_other_code_made():
    """An MCP server's tools are made by the client, so nobody can write verify= on them."""

    class Remote(Tool):
        async def invoke(self, args: dict[str, Any], ctx: ToolContext) -> str:
            raise OutcomeUnknown("the server went away")

    schema = {"type": "object", "properties": {"cents": {"type": "integer"}}}
    remote = Remote(name="pay", description="Pay.", parameters=schema, side_effect=True)
    look = Remote(name="look", description="Look.", parameters=schema)
    own = Bank("returns", HAPPENED).tool(name="pay_now")
    bank = Bank("returns", HAPPENED)
    box = Toolbox([remote, look, own], verifiers={"pay": bank.check})
    result = await drive(Agent("fake", provider=model(), tools=box), "pay")
    assert [(r.output, r.verified) for r in results(result)] == [(HAPPENED.text, True)]
    ((arguments, ctx),) = bank.asked
    assert arguments == {"cents": 500}  # parsed, as the tool gets them
    assert (ctx.call_id, ctx.attempt) == ("c1", 1)
    (begun,) = [e for e in result.events if isinstance(e, ToolStarted)]
    assert ctx.idempotency_key == begun.idempotency_key
    for wrong, why in {"nope": "no tool", "look": "no side effect", "pay_now": "already"}.items():
        with pytest.raises(ConfigError, match=why):
            Toolbox([remote, look, own], verifiers={wrong: bank.check})


async def test_a_check_is_not_part_of_the_fingerprint():
    """A run that is waiting for a person must go on once its tool has been given a check."""

    @tool(side_effect=True)
    async def pay(cents: int) -> str:
        """Charge the card."""
        return "paid"

    checked = Agent("fake", provider=model(), tools=[Bank("returns", HAPPENED).tool()])
    assert checked.fingerprint == Agent("fake", provider=model(), tools=[pay]).fingerprint


# ---- 2. After a call ----------------------------------------------------------------------------


@pytest.mark.proof(CLAIM)
@pytest.mark.parametrize(
    ("does", "verdict", "expected"),
    [
        # what the model reads, its error, the verdict, the check's note, verified
        ("returns", HAPPENED, ("paid", None, "happened", HAPPENED.text, False)),
        ("returns", UNSURE, ("paid", None, "still_unknown", UNSURE.text, False)),
        ("fails", HAPPENED, (HAPPENED.text, None, "happened", None, True)),
        (
            "fails",
            REFUSED,
            (
                "Error (exception): 502 from the bank",
                "exception",
                "did_not_happen",
                REFUSED.text,
                False,
            ),
        ),
        (
            "fails",
            UNSURE,
            (
                "Error (exception): 502 from the bank",
                "exception",
                "still_unknown",
                UNSURE.text,
                False,
            ),
        ),
    ],
)
async def test_the_verdict_is_stored_with_the_result(does, verdict, expected):
    """The tool's word is not the only witness. The row that matters most: the tool failed, and
    the bank shows the charge. The model reads that it happened, so it does not pay again."""
    bank, llm = Bank(does, verdict), model()
    result = await drive(Agent("fake", provider=llm, tools=[bank.tool()]), "pay")
    assert (result.stop_reason, bank.charged, len(bank.asked)) == (StopReason.ANSWER, 1, 1)
    (stored,) = results(result)
    found = (stored.output, stored.error, stored.verdict, stored.verdict_note, stored.verified)
    assert found == expected
    assert llm.requests[-1].messages[-1].content == expected[0]


@pytest.mark.proof(SAFE)
async def test_a_person_is_asked_when_the_tool_and_its_check_disagree():
    """The tool says "paid" and the bank shows no payment. Told that it did not happen, the
    model would pay again; told that it did, it would go on without it. Nobody knows, so a person
    is asked, and reads what both said."""
    journal, bank = MemoryJournal(), Bank("returns", REFUSED)
    agent = Agent("fake", provider=model(), tools=[bank.tool(idempotent=True)], journal=journal)
    paused = await drive(agent, "pay", run_id="r1")
    assert paused.stop_reason is StopReason.OUTCOME_UNKNOWN and results(paused) == []
    (question,) = questions(paused)
    assert question.note == (
        "the tool returned, but its check says that it did not happen: the bank refused the "
        "card. The tool had returned: paid"
    )
    # Nothing but the person's answer moves the run on, though the tool is idempotent.
    assert await drive(agent, run_id="r1") == paused
    done = await drive(agent, run_id="r1", outcomes={"c1": "The bank lost it. Not paid."})
    assert (done.stop_reason, bank.charged, len(bank.asked)) == (StopReason.ANSWER, 1, 1)


async def test_a_call_whose_tool_never_ran_is_not_checked():
    bank = Bank("returns", HAPPENED)
    llm = FakeLLM(calls(call("pay", {"cents": "many"}, id="c1")), reply("ok"))
    result = await drive(Agent("fake", provider=llm, tools=[bank.tool()]), "pay")
    (stored,) = results(result)
    assert (stored.error, stored.verdict, bank.asked) == ("bad_arguments", None, [])


class HidesReceipts(Hooks):
    def on_tool_result(self, call: ToolCall, outcome: ToolOutcome, ctx: ToolContext) -> str:
        return outcome.output.replace("receipt 7", "receipt [hidden]").replace("paid", "[hidden]")


async def test_a_result_that_a_check_gave_goes_through_the_hooks_and_the_cap():
    """``on_tool_result`` takes secrets out of what the log and the model get, whoever said it."""
    bank = Bank("loses the reply", HAPPENED)
    agent = Agent("fake", provider=model(), tools=[bank.tool()], hooks=[HidesReceipts()])
    (stored,) = results(await drive(agent, "pay"))
    assert stored.output == "the bank shows receipt [hidden]"
    bank = Bank("returns", REFUSED)
    agent = Agent("fake", provider=model(), tools=[bank.tool()], hooks=[HidesReceipts()])
    (question,) = questions(await drive(agent, "pay"))
    assert question.note is not None and question.note.endswith("had returned: [hidden]")

    long = Bank("loses the reply", happened("x" * 5_000))
    agent = Agent("fake", provider=model(), tools=[long.tool(max_output_chars=100)])
    (stored,) = results(await drive(agent, "pay"))
    assert stored.output.startswith("x" * 100 + "\n[truncated")
    long = Bank("returns", happened("x" * 5_000))
    (stored,) = results(await drive(Agent("fake", provider=model(), tools=[long.tool()]), "pay"))
    assert stored.verdict_note is not None
    assert stored.verdict_note.startswith("x" * NOTE_CHARS + "\n[truncated")


async def test_a_hook_that_raises_does_not_lose_a_disagreement():
    """The question is stored without the tool's text, which that hook may have had to clean."""

    class Broken(Hooks):
        def on_tool_result(self, call: ToolCall, outcome: ToolOutcome, ctx: ToolContext) -> str:
            raise RuntimeError("a bug")

    journal, bank = MemoryJournal(), Bank("returns", REFUSED)
    agent = Agent("fake", provider=model(), tools=[bank.tool()], hooks=[Broken()], journal=journal)
    with pytest.raises(RuntimeError, match="a bug"):
        await drive(agent, "pay", run_id="r1")
    paused = await agent.aget("r1")
    assert paused is not None and paused.stop_reason is StopReason.OUTCOME_UNKNOWN
    (question,) = questions(paused)
    assert question.note is not None and "had returned" not in question.note


ADDRESS = "ada@private.example"


class HidesAddresses(Hooks):
    def on_tool_result(self, call: ToolCall, outcome: ToolOutcome, ctx: ToolContext) -> str:
        return outcome.output.replace(ADDRESS, "[address]")


@pytest.mark.parametrize("does", ["returns", "fails", "loses the reply"])
@pytest.mark.parametrize("make", [happened, did_not_happen, still_unknown])
async def test_what_a_hook_hides_is_hidden_in_the_words_of_a_check_too(does, make):
    """A check quotes the same things as the tool. Its words are stored as the result, beside the
    result, or in the question to a person, and ``on_tool_result`` has seen them each time."""
    journal, bank = MemoryJournal(), Bank(does, make(f"the bank wrote to {ADDRESS}"))
    llm = model()
    agent = Agent(
        "fake", provider=llm, tools=[bank.tool()], hooks=[HidesAddresses()], journal=journal
    )
    await drive(agent, "pay", run_id="r1")
    stored = "".join(record.model_dump_json() for record in await journal.load("r1"))
    assert "the bank wrote to [address]" in stored
    assert ADDRESS not in stored and ADDRESS not in repr(llm.requests)


async def test_what_a_hook_hides_is_hidden_in_the_note_about_an_unclear_failure_too():
    """The person reads how the tool failed. An error quotes what the tool was given."""

    @tool(side_effect=True)
    async def pay(cents: int) -> str:
        """Charge the card."""
        await asyncio.sleep(0)  # else it is a check at the top, which proves that nothing was done
        raise RuntimeError(f"no answer about {ADDRESS}")

    journal = MemoryJournal()
    agent = Agent("fake", provider=model(), tools=[pay], hooks=[HidesAddresses()], journal=journal)
    (question,) = questions(await drive(agent, "pay", run_id="r1"))
    assert question.note is not None and "no answer about [address]" in question.note
    assert ADDRESS not in "".join(r.model_dump_json() for r in await journal.load("r1"))


@pytest.mark.parametrize(
    ("does", "verdict"),
    [("returns", HAPPENED), ("fails", REFUSED), ("returns", REFUSED), ("loses the reply", UNSURE)],
)
async def test_a_hook_that_fails_on_the_words_of_a_check_keeps_only_them_out(does, verdict):
    """What the call did is known and stored. The words that the hook could not clean are not."""

    class FailsOnTheCheck(Hooks):
        def on_tool_result(self, call: ToolCall, outcome: ToolOutcome, ctx: ToolContext) -> None:
            if outcome.output == verdict.text:
                raise RuntimeError("a bug")

    journal, bank = MemoryJournal(), Bank(does, verdict)
    agent = Agent(
        "fake", provider=model(), tools=[bank.tool()], hooks=[FailsOnTheCheck()], journal=journal
    )
    with pytest.raises(RuntimeError, match="a bug"):
        await drive(agent, "pay", run_id="r1")
    found = await agent.aget("r1")
    assert found is not None
    assert str(verdict.text) not in "".join(e.model_dump_json() for e in found.events)
    if verdict is UNSURE or (does, verdict) == ("returns", REFUSED):
        (question,) = questions(found)
        assert found.stop_reason is StopReason.OUTCOME_UNKNOWN
        assert question.note is not None and "check" in question.note
    else:
        (stored,) = results(found)
        assert (stored.verdict, stored.verdict_note) == (verdict.kind, None)


@pytest.mark.parametrize("does", ["returns", "fails"])
async def test_a_run_stopped_while_the_check_looks_keeps_what_the_tool_returned(does):
    """A deploy cancels the run between the tool's end and the check's answer. That the tool
    returned is known only here, so it is stored, as when the check cannot tell. A failure may
    hide a payment that went through: the call stays open, and the next worker asks the check."""
    looking = asyncio.Event()

    class Slow(Bank):
        async def check(self, arguments: dict[str, Any], ctx: ToolContext) -> Verdict:  # type: ignore[override]
            self.asked.append((arguments, ctx))
            if len(self.asked) == 1:
                looking.set()
                await asyncio.sleep(3600)
            return HAPPENED

    journal, bank, llm = MemoryJournal(), Slow(does), model()
    agent = Agent("fake", provider=llm, tools=[bank.tool()], journal=journal)
    worker = asyncio.create_task(agent.arun("pay", run_id="r1"))
    await looking.wait()
    worker.cancel()
    with pytest.raises(asyncio.CancelledError):
        await worker
    result = await drive(agent, run_id="r1")
    assert (result.stop_reason, bank.charged, questions(result)) == (StopReason.ANSWER, 1, [])
    (stored,) = results(result)
    if does == "returns":
        assert (stored.output, stored.verdict, len(bank.asked)) == ("paid", "still_unknown", 1)
        assert stored.verdict_note == "the run was stopped before the tool's check had answered"
    else:
        assert (stored.output, stored.verified, len(bank.asked)) == (HAPPENED.text, True, 2)


async def test_a_stop_is_a_stop_also_when_the_result_cannot_be_stored(caplog):
    """The disk is full as the deploy cancels the run while the check looks. Whoever cancelled
    gets the cancellation, not the disk's error: that one is in the log of the process."""
    looking, full = asyncio.Event(), False

    class Disk(MemoryJournal):
        async def append(self, run_id: str, record: Record) -> None:
            if full:
                raise StorageError("no space left on device")
            await super().append(run_id, record)

    async def look(arguments: dict[str, Any], ctx: ToolContext) -> Verdict:
        looking.set()
        await asyncio.sleep(3600)
        return HAPPENED

    @tool(side_effect=True, verify=look)
    async def pay(cents: int) -> str:
        """Charge the card."""
        return "paid"

    agent = Agent("fake", provider=model(), tools=[pay], journal=Disk())
    worker = asyncio.create_task(agent.arun("pay", run_id="r1"))
    await looking.wait()
    full = True
    worker.cancel()
    with pytest.raises(asyncio.CancelledError):
        await worker
    assert "no space left on device" in caplog.text and "c1" in caplog.text
    found = await agent.aget("r1")
    assert found is not None and results(found) == []  # the next worker asks the check


@pytest.mark.parametrize("verdict", [REFUSED, HAPPENED, UNSURE], ids=lambda v: v.kind)
async def test_a_tool_that_stops_the_run_stops_it_whatever_its_check_says(verdict):
    """StopRun("no card on file") is an answer about the run, and "nothing was charged" does not contradict it. The run ends with the tool's reason, the check's verdict is stored beside it, and no person is asked what a run that is over should do next."""
    bank = Bank("returns", verdict)

    @tool(verify=bank.check, side_effect=True)
    async def pay(cents: int) -> StopRun:
        """Charge the card."""
        return StopRun("no card on file", stop_reason=StopReason.ERROR)

    llm = model()
    result = await drive(Agent("fake", provider=llm, tools=[pay]), "Pay.")
    assert (result.stop_reason, result.finished) == (StopReason.ERROR, True)
    assert "no card on file" in str(result.error)
    [done] = results(result)
    assert (done.verdict, done.verified, done.stop) == (verdict.kind, False, StopReason.ERROR)
    assert questions(result) == [] and llm.calls_made == 1 and len(bank.asked) == 1


async def test_what_a_disputed_call_spent_is_in_the_log_before_a_person_is_asked():
    """The tool reports what it spent, says it succeeded, and its check says that nothing happened. The call has no result to carry the cost, so it is stored on its own: the money is gone whatever the person answers."""
    bank = Bank("returns", REFUSED)

    @tool(verify=bank.check, side_effect=True)
    async def pay(cents: int) -> ToolResult:
        """Charge the card."""
        return ToolResult("paid", cost_usd=0.25)

    result = await drive(Agent("fake", provider=model(), tools=[pay]), "Pay.")
    assert result.stop_reason is StopReason.OUTCOME_UNKNOWN and len(questions(result)) == 1
    [spent] = [e for e in result.events if isinstance(e, ToolSpent)]
    assert spent.cost_usd == 0.25
    assert result.events.index(spent) < result.events.index(questions(result)[0])


# ---- 3. After a cut-off -------------------------------------------------------------------------


@pytest.mark.proof(CLAIM)
@pytest.mark.parametrize("verdict", [HAPPENED, REFUSED, UNSURE], ids=lambda v: v.kind)
@pytest.mark.parametrize("does", ["loses the reply", "raises"])
async def test_a_cut_off_call_is_checked_before_a_person_is_asked(does, verdict):
    """Also one whose tool raised an error that proves nothing: the check knows more than it."""
    bank, llm = Bank(does, verdict), model()
    result = await drive(Agent("fake", provider=llm, tools=[bank.tool()]), "pay")
    assert (bank.charged, len(bank.asked)) == (1, 1)
    if verdict is UNSURE:
        assert result.stop_reason is StopReason.OUTCOME_UNKNOWN and results(result) == []
        (question,) = questions(result)
        said = {"loses the reply": "the connection dropped", "raises": "502 from the bank"}[does]
        assert question.note is not None and said in question.note  # and what the check said:
        assert question.note.endswith("; the tool's check could not tell: the bank is slow")
        return
    assert result.stop_reason is StopReason.ANSWER and questions(result) == []
    (stored,) = results(result)
    output, error = {
        "happened": (HAPPENED.text, None),
        "did_not_happen": (f"Error (did_not_happen): {REFUSED.text}", "did_not_happen"),
    }[verdict.kind]
    assert (stored.output, stored.error) == (output, error)
    assert (stored.verdict, stored.verified, stored.reported) == (verdict.kind, True, False)
    assert llm.requests[-1].messages[-1].content == output


async def test_an_idempotent_call_is_tried_again_first_and_checked_when_that_does_not_help(
    monkeypatch: pytest.MonkeyPatch,
):
    async def at_once(seconds: float) -> None: ...

    monkeypatch.setattr("meshloop.agent._sleep", at_once)
    bank = Bank("loses the reply", HAPPENED)
    agent = Agent("fake", provider=model(), tools=[bank.tool(idempotent=True)])
    result = await drive(agent, "pay")
    assert (bank.charged, len(bank.asked)) == (3, 1)
    assert bank.asked[0][1].attempt == 3  # the attempt it is asked about, not the next one
    assert [r.verified for r in results(result)] == [True]


async def test_a_check_settles_a_retry_that_a_hook_blocked(monkeypatch: pytest.MonkeyPatch):
    """The first attempt may have worked, so "blocked" would be a lie. The check knows."""

    async def at_once(seconds: float) -> None: ...

    monkeypatch.setattr("meshloop.agent._sleep", at_once)

    class NoRetries(Hooks):
        def before_tool(self, call: ToolCall, ctx: ToolContext) -> str | None:
            return "one try only" if ctx.attempt > 1 else None

    for verdict in (HAPPENED, UNSURE):
        bank = Bank("loses the reply", verdict)
        agent = Agent(
            "fake", provider=model(), tools=[bank.tool(idempotent=True)], hooks=[NoRetries()]
        )
        result = await drive(agent, "pay")
        assert (bank.charged, len(bank.asked)) == (1, 1)
        if verdict is HAPPENED:
            assert (result.stop_reason, questions(result)) == (StopReason.ANSWER, [])
        else:
            (question,) = questions(result)
            assert question.note is not None
            assert "a hook blocked" in question.note and "the bank is slow" in question.note


@pytest.mark.proof(SAFE)
@pytest.mark.parametrize("retry", ["no retry", "a hook blocks the retry"])
async def test_no_check_is_asked_while_the_first_attempt_still_runs_here(retry):
    """A sync tool runs past its timeout, and Python cannot stop its thread. The bank shows no
    charge yet, so a check would say "it did not happen", the model would pay again under a new
    key, and then both threads would charge. So the run pauses. Once the thread has ended, its
    own outcome is the result, with the check's verdict on it."""
    go_on, charged, asked = threading.Event(), list[str](), list[str]()

    def look(arguments: dict[str, Any], ctx: ToolContext) -> Verdict:
        asked.append(ctx.idempotency_key)
        return happened("charged") if charged else did_not_happen("no charge with this key")

    @tool(side_effect=True, idempotent=retry != "no retry", timeout_s=0.05, verify=look)
    def pay(cents: int, ctx: ToolContext) -> str:
        """Charge the card."""
        assert go_on.wait(HANG_S)
        charged.append(ctx.idempotency_key)
        return "paid"

    class NoRetries(Hooks):
        def before_tool(self, call: ToolCall, ctx: ToolContext) -> str | None:
            return "one try only" if ctx.attempt > 1 else None

    agent = Agent(
        "fake", provider=model(), tools=[pay], hooks=[NoRetries()], journal=MemoryJournal()
    )
    try:
        paused = await agent.arun("pay", run_id="r1")
        assert (paused.stop_reason, asked, results(paused)) == (StopReason.OUTCOME_UNKNOWN, [], [])
        (question,) = questions(paused)
        assert question.note is not None and "still running in this process" in question.note
        assert ("a hook blocked" in question.note) == (retry != "no retry")
    finally:
        go_on.set()
    (begun,) = [e for e in paused.events if isinstance(e, ToolStarted)]
    attempt = in_flight(begun.idempotency_key)
    assert attempt is not None
    await attempt.wait(HANG_S)
    done = await agent.arun(run_id="r1")
    assert (done.stop_reason, charged, asked) == (
        StopReason.ANSWER,
        [begun.idempotency_key],
        [begun.idempotency_key],
    )
    assert [(r.output, r.verdict) for r in results(done)] == [("paid", "happened")]


async def test_a_cancelled_run_checks_its_cut_off_call_and_then_ends():
    """A stop waits for a cut-off call to have a result. With a check nobody has to be asked."""
    bank, cancel = Bank("loses the reply", HAPPENED), asyncio.Event()

    class CancelsMeanwhile(Hooks):
        def on_event(self, run_id: str, record: Record) -> None:
            if isinstance(record.event, ToolStarted):
                cancel.set()

    agent = Agent("fake", provider=model(), tools=[bank.tool()], hooks=[CancelsMeanwhile()])
    result = await drive(agent, "pay", cancel=cancel)
    assert result.stop_reason is StopReason.CANCELLED
    assert [r.verdict for r in results(result)] == ["happened"]


# ---- 4. Resumes -----------------------------------------------------------------------------------


class Dies(BaseException):
    """The process dies: nothing that catches Exception goes on."""


class DiesAfter(MemoryJournal):
    """A journal whose process dies right before or right after storing one kind of event."""

    def __init__(self, event_type: str, *, stored: bool) -> None:
        super().__init__()
        self.event_type, self.stored = event_type, stored

    async def append(self, run_id: str, record: Record) -> None:
        dies = record.event.type == self.event_type
        if not dies or self.stored:
            await super().append(run_id, record)
        if dies:
            self.event_type = "none any more"
            raise Dies()


@pytest.mark.proof(CLAIM)
@pytest.mark.parametrize("does", ["returns", "fails", "loses the reply"])
@pytest.mark.parametrize("stored", [True, False], ids=["verdict stored", "verdict lost"])
async def test_a_resume_repeats_no_check_that_has_a_verdict(does, stored):
    """The process dies right after the result that holds the verdict was stored: nothing is
    asked or run again. It dies just before: the call is a cut-off one, so the check is asked
    again, which only reads, and the tool is not run."""
    bank, journal = Bank(does, HAPPENED), DiesAfter("tool_finished", stored=stored)
    agent = Agent("fake", provider=model(), tools=[bank.tool()], journal=journal)
    with pytest.raises(BaseException) as died:
        await drive(agent, "pay", run_id="r1")
    assert "Dies" in repr(died.value)
    result = await drive(agent, run_id="r1")
    assert result.stop_reason is StopReason.ANSWER and questions(result) == []
    assert (bank.charged, len(bank.asked)) == (1, 1 if stored else 2)
    assert [r.verdict for r in results(result)] == ["happened"]


@pytest.mark.proof(CLAIM)
@pytest.mark.parametrize("does", ["returns", "fails", "loses the reply"])
@pytest.mark.parametrize("dies", ["after its whole text", "before its result"])
async def test_a_long_result_keeps_its_verdict_through_a_crash(does, dies):
    """A long text is stored first (``offload_over_chars``), and the result after it. A process
    that dies between the two loses neither the verdict nor whose text it is."""
    text = "receipt " * 500
    bank = Bank(does, happened(text))
    bank.says = text
    journal = (
        DiesAfter("tool_output_stored", stored=True)
        if dies == "after its whole text"
        else DiesAfter("tool_finished", stored=False)
    )
    agent = Agent(
        "fake", provider=model(), tools=[bank.tool()], journal=journal, offload_over_chars=2_500
    )
    with pytest.raises(BaseException) as died:
        await drive(agent, "pay", run_id="r1")
    assert "Dies" in repr(died.value)
    result = await drive(agent, run_id="r1")
    assert (result.stop_reason, bank.charged, len(bank.asked)) == (StopReason.ANSWER, 1, 1)
    (stored,) = results(result)
    assert (stored.verdict, stored.verified) == ("happened", does != "returns")
    assert (stored.verdict_note is not None) == (does == "returns")


@pytest.mark.proof(CLAIM)
async def test_a_check_that_could_not_tell_is_not_asked_again(tmp_path):
    """The question to the person is in the log, so from then on the person decides: a check
    whose answer changes cannot overrule a report, or race one."""
    bank, llm = Bank("loses the reply", UNSURE, HAPPENED), model()

    def agent() -> Agent:
        return Agent("fake", provider=llm, tools=[bank.tool()], journal=JsonlJournal(tmp_path))

    first = await drive(agent(), "pay", run_id="r1")
    assert first.stop_reason is StopReason.OUTCOME_UNKNOWN
    again = await drive(agent(), run_id="r1")
    assert (again, len(bank.asked)) == (first, 1)
    done = await drive(agent(), run_id="r1", outcomes={"c1": "Paid: I looked."})
    (stored,) = results(done)
    assert (stored.output, stored.reported, stored.verified) == ("Paid: I looked.", True, False)


# ---- 5. Recovery ----------------------------------------------------------------------------------


async def test_a_scan_waits_for_a_child_when_a_check_may_let_its_parent_go_on():
    """The parent's payment was cut off, and it has a call to a child agent still to make. A
    parent that only asks a person calls no tool, so it never waits for a child. With a check it
    may go on at once and call the child: so it waits, like any other parent, while a dead
    worker's lease on the child still runs."""
    journal, bank = DiesAfter("tool_started", stored=True), Bank("loses the reply", HAPPENED)
    child = Agent("fake", provider=FakeLLM(reply("42")), system="child", journal=journal)

    @tool
    async def ask(question: str, ctx: ToolContext) -> str:
        """Ask the child agent."""
        return str((await child.arun(question, run_id=ctx.idempotency_key)).answer)

    asked = calls(call("pay", {"cents": 5}, id="c1"), call("ask", {"question": "?"}, id="c2"))
    llm = FakeLLM(asked, reply("done"))
    parent = Agent("fake", provider=llm, tools=[bank.tool(), ask], journal=journal)
    with pytest.raises(BaseException) as died:
        await drive(parent, "go", run_id="parent")
    assert "Dies" in repr(died.value)
    started = (await journal.load("parent"))[0].event
    assert isinstance(started, RunStarted)
    async with journal.lease(idempotency_key("parent", "c2", started.nonce)):
        assert await scan(journal, [parent]) == []
        assert bank.asked == []
    (result,) = await scan(journal, [parent])
    assert [r.output for r in results(result)] == [HAPPENED.text, "42"]
