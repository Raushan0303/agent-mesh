"""A tool of your own asks an agent, and that agent waits for a person. Once the person has answered,
the tool starts again from the top, does what comes after the answer, and something goes wrong there.

The log used to say nothing of that second start. So it still read "the call waits for its agent",
and each ``arun`` started the tool once more: a card was charged each time that somebody looked. Each
start is in the log now, and from then on the call is like any other that was cut off.
"""

from __future__ import annotations

import asyncio
import dataclasses
import time
from collections.abc import Awaitable, Callable
from typing import Any

import httpx
import pytest

from meshloop import Agent, RunResult, StopReason, ToolContext, _costs, tool
from meshloop._shares import Share
from meshloop.evals.replay import areplay
from meshloop.events import (
    ApprovalDecided,
    ChildrenWaiting,
    Event,
    OutcomeRequested,
    Record,
    RunPaused,
    RunStarted,
    ToolReserved,
    ToolStarted,
    WaitingChild,
)
from meshloop.journal import Journal, MemoryJournal
from meshloop.state import RunState
from meshloop.testing import FakeLLM, call, calls, reply
from meshloop.tools import ChildFailed, FunctionTool, NothingDone, Toolbox, idempotency_key

AFTER_A_WAIT = (
    "a tool of your own that had waited for an agent goes on with a new start in the log, so what it "
    "does after the wait is done once: a crash or a lost answer there is a question to a person"
)
TIMEOUT_S = 10
DAY_S = 86_400.0
After = Callable[[ToolContext], Awaitable[Any]]


class Office:
    """A clerk, who needs a person's yes to read the amount, and a tool that asks the clerk for it and then goes on with ``after``."""

    def __init__(
        self,
        after: After,
        *,
        journal: Journal | None = None,
        clerks: Journal | None = None,
        turns: int = 5,
        in_its_own_words: bool = False,
        clerk_costs: float = 0.0,
        in_a_group: bool = False,
        **flags: Any,
    ) -> None:
        self.starts: list[int] = []
        self.journal = MemoryJournal() if journal is None else journal

        @tool(requires_approval=True)
        def read_amount(name: str) -> str:
            """Read what somebody is owed."""
            return "5000"

        looks_up = calls(call("read_amount", {"name": "a"}), cost_usd=clerk_costs)
        says = FakeLLM(looks_up, reply("5000", cost_usd=0.0))
        of = clerks if clerks is not None else self.journal
        self.clerk = Agent("fake", provider=says, tools=[read_amount], journal=of, max_turns=turns)
        asked = self.clerk.as_tool(name="clerk", description="Knows amounts.")

        async def pay_out(name: str, ctx: ToolContext) -> Any:
            """Look up the amount, and pay it."""
            self.starts.append(ctx.attempt)
            try:
                asks = asked.invoke({"input": name}, ctx)
                amount = await (grouped(asks) if in_a_group else asks)
            except ChildFailed as exc:
                if not in_its_own_words:
                    raise
                raise NothingDone(f"nothing was paid: {exc}") from exc
            return f"paid {amount}: {await after(ctx)}"

        self.pays = FunctionTool(pay_out, **{"timeout_s": 60, **flags})
        asks = calls(call("pay_out", {"name": "a"}), cost_usd=0.0)
        self.says = FakeLLM(asks, reply("done", cost_usd=0.0))
        self.boss = Agent("fake", provider=self.says, tools=[self.pays], journal=self.journal)

    async def starts_and_waits(self) -> str:
        """The first ``arun``. Returns the id of the clerk's run."""
        paused = await self.boss.arun("go", run_id="boss")
        assert paused.stop_reason is StopReason.NEEDS_APPROVAL
        (child,) = paused.waiting_children
        return child.run_id

    async def says_yes(self, run_id: str) -> RunResult:
        waits = await self.clerk.aget(run_id)
        assert waits is not None
        (approval,) = waits.pending_approvals
        return await self.clerk.arun(run_id=run_id, approvals={approval.id: True})

    async def looks(self, times: int = 1) -> RunResult:
        for _ in range(times):
            result = await self.boss.arun(run_id="boss")
        return result

    async def log(self) -> list[Record]:
        return list(await self.journal.load("boss"))


async def grouped(*asks: Awaitable[Any]) -> str:
    async with asyncio.TaskGroup() as group:
        tasks = [group.create_task(each) for each in asks]  # type: ignore[arg-type]
    return " and ".join(task.result() for task in tasks)


async def nothing_more(ctx: ToolContext) -> str:
    return "ok"


def answers(status: int) -> After:
    async def after(ctx: ToolContext) -> str:
        request = httpx.Request("POST", "https://bank.example/charge")
        httpx.Response(status, request=request).raise_for_status()
        return "ok"

    return after


@pytest.mark.proof(AFTER_A_WAIT)
@pytest.mark.asyncio
async def test_a_charge_whose_answer_is_lost_after_a_wait_is_made_once() -> None:
    charged: list[int] = []

    async def charge(ctx: ToolContext) -> None:
        charged.append(ctx.attempt)
        raise TimeoutError("the bank did not answer")

    async with asyncio.timeout(TIMEOUT_S):
        office = Office(charge, acts_last=True)
        await office.says_yes(await office.starts_and_waits())
        result = await office.looks(4)
    assert result.stop_reason is StopReason.OUTCOME_UNKNOWN and not result.waiting_children
    assert charged == [2]


@pytest.mark.proof(AFTER_A_WAIT)
@pytest.mark.asyncio
async def test_a_charge_that_a_crash_follows_after_a_wait_is_made_once() -> None:
    """The process dies right after the charge. The log it leaves says that the tool had started again."""
    charged: list[int] = []
    there = asyncio.Event()

    async def charge(ctx: ToolContext) -> None:
        charged.append(ctx.attempt)
        there.set()
        await asyncio.sleep(3600)

    async with asyncio.timeout(TIMEOUT_S):
        office = Office(charge, acts_last=True)
        await office.says_yes(await office.starts_and_waits())
        dies = asyncio.create_task(office.looks())
        await there.wait()
        dies.cancel()
        await asyncio.gather(dies, return_exceptions=True)
        _costs._runs.clear()  # what the process had in memory only
        _costs._waiting.clear()
        result = await office.looks(3)
    assert result.stop_reason is StopReason.OUTCOME_UNKNOWN and charged == [2]


@pytest.mark.proof(AFTER_A_WAIT)
@pytest.mark.parametrize("acts_last", [True, False])
@pytest.mark.asyncio
async def test_a_key_that_got_old_while_a_person_thought_is_not_used_again(
    acts_last: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The tool may have acted under its key before it asked, and the bank has forgotten the key a day later. One that acts last had done nothing yet, so its key does not matter."""
    async with asyncio.timeout(TIMEOUT_S):
        office = Office(nothing_more, idempotent=True, acts_last=acts_last)
        await office.says_yes(await office.starts_and_waits())
        later = time.time() + DAY_S + 1
        monkeypatch.setattr(time, "time", lambda: later)
        result = await office.looks()
    if acts_last:
        assert result.answer == "done" and office.starts == [1, 2]
    else:
        assert result.stop_reason is StopReason.OUTCOME_UNKNOWN and office.starts == [1]
        assert "idempotency key was first used" in (result.error or "")


@pytest.mark.asyncio
async def test_the_log_has_each_start() -> None:
    async with asyncio.timeout(TIMEOUT_S):
        office = Office(nothing_more, acts_last=True)
        await office.says_yes(await office.starts_and_waits())
        assert (await office.looks()).answer == "done"
        kept = [r.event for r in await office.log()]
    first, again = [event for event in kept if isinstance(event, ToolStarted)]
    assert first.idempotency_key == again.idempotency_key and first.attempt_id != again.attempt_id
    assert office.starts == [1, 2]


@pytest.mark.parametrize("flags", [{"acts_last": True}, {"idempotent": True}, {}])
@pytest.mark.asyncio
async def test_a_look_at_a_run_that_waits_starts_nothing(flags: dict[str, bool]) -> None:
    """The clerk's log says that it still waits. Before, each look started the tool from the top, and it did what comes before the question once more."""
    async with asyncio.timeout(TIMEOUT_S):
        office = Office(nothing_more, **flags)
        run_id = await office.starts_and_waits()
        before = await office.log()
        looked = await office.looks(3)
        assert looked.stop_reason is StopReason.NEEDS_APPROVAL
        assert looked.waiting_children[0].run_id == run_id
        assert await office.log() == before and office.starts == [1]
        await office.says_yes(run_id)
        assert (await office.looks()).answer == "done"


@pytest.mark.asyncio
async def test_only_the_tool_can_ask_an_agent_with_a_journal_of_its_own() -> None:
    """Its log is not here, so the tool is started to ask it. Those starts count toward no limit: nothing went wrong in them."""
    async with asyncio.timeout(TIMEOUT_S):
        office = Office(nothing_more, idempotent=True, clerks=MemoryJournal())
        run_id = await office.starts_and_waits()
        looked = await office.looks(4)
        assert looked.stop_reason is StopReason.NEEDS_APPROVAL and office.starts == [1, 2, 3, 4, 5]
        await office.says_yes(run_id)
        assert (await office.looks()).answer == "done"


@pytest.mark.asyncio
async def test_an_outage_of_the_agent_is_tried_again() -> None:
    """It waits for its provider and not for a person, so the next ``arun`` asks it again."""

    class DownOnce(FakeLLM):
        down = True

        async def complete(self, request: Any) -> Any:
            if self.down:
                self.down = False
                raise RuntimeError("the provider is down")
            return await super().complete(request)

    async with asyncio.timeout(TIMEOUT_S):
        office = Office(nothing_more, acts_last=True)
        object.__setattr__(office.clerk, "provider", DownOnce(reply("5000")))
        with pytest.raises(RuntimeError, match="down"):
            await office.boss.arun("go", run_id="boss")
        assert (await office.looks()).answer == "done"
    assert office.starts == [1, 2]


@pytest.mark.parametrize("flags", [{"acts_last": True}, {"acts_last": True, "idempotent": True}])
@pytest.mark.asyncio
async def test_a_refusal_after_the_wait_is_an_ordinary_error(flags: dict[str, bool]) -> None:
    """The tool had only asked before, so the bank's no says of the whole call that nothing was done."""
    async with asyncio.timeout(TIMEOUT_S):
        office = Office(answers(402), **flags)
        await office.says_yes(await office.starts_and_waits())
        result = await office.looks()
    assert result.answer == "done" and office.starts == [1, 2]
    assert "402" in str(office.says.requests[-1].messages[-1])


@pytest.mark.asyncio
async def test_a_refusal_after_the_wait_leaves_open_what_an_idempotent_tool_had_done() -> None:
    """It may have acted under its key before it asked. It is started three more times, as after a crash, and then a person is asked."""
    async with asyncio.timeout(TIMEOUT_S):
        office = Office(answers(402), idempotent=True)
        await office.says_yes(await office.starts_and_waits())
        result = await office.looks(2)
    assert result.stop_reason is StopReason.OUTCOME_UNKNOWN and office.starts == [1, 2, 3, 4]
    assert "started 4 times and cut off 3 of them" in (result.error or "")


@pytest.mark.proof(AFTER_A_WAIT)
@pytest.mark.asyncio
async def test_a_refusal_says_nothing_of_a_start_that_was_cut_off_after_the_wait() -> None:
    """The bank took the money, and the answer was lost. The next start is refused, which is no word about the one before."""
    tried: list[int] = []

    async def charge(ctx: ToolContext) -> None:
        tried.append(ctx.attempt)
        if len(tried) == 1:
            raise TimeoutError("the bank did not answer")
        await answers(402)(ctx)

    async with asyncio.timeout(TIMEOUT_S):
        office = Office(charge, acts_last=True, idempotent=True)
        await office.says_yes(await office.starts_and_waits())
        result = await office.looks()
    assert result.stop_reason is StopReason.OUTCOME_UNKNOWN and tried == [2, 3, 4]


@pytest.mark.parametrize("in_its_own_words", [False, True])
@pytest.mark.asyncio
async def test_a_call_whose_agent_ends_without_an_answer_after_the_yes_ends_too(
    in_its_own_words: bool,
) -> None:
    """Before, the run said for good that it waits for an agent whose run was over."""
    async with asyncio.timeout(TIMEOUT_S):
        office = Office(nothing_more, acts_last=True, turns=1, in_its_own_words=in_its_own_words)
        ended = await office.says_yes(await office.starts_and_waits())
        assert ended.stop_reason is StopReason.MAX_TURNS
        result = await office.looks()
    assert result.answer == "done" and not result.waiting_children
    read = str(office.says.requests[-1].messages[-1])
    assert "max_turns" in read and ("nothing was paid" in read) is in_its_own_words


@pytest.mark.proof(AFTER_A_WAIT)
@pytest.mark.asyncio
async def test_a_wait_from_before_the_rule_does_not_start_a_tool_that_may_not_run_twice() -> None:
    """An older version let every tool wait. Its log says no more than that, and the tool may have charged before it asked."""
    async with asyncio.timeout(TIMEOUT_S):
        before = Office(nothing_more, acts_last=True)
        run_id = await before.starts_and_waits()
        office = Office(nothing_more, journal=before.journal, side_effect=True)
        await before.says_yes(run_id)
        result = await office.looks()
    assert result.stop_reason is StopReason.OUTCOME_UNKNOWN and office.starts == []
    assert "does not say that it may" in (result.error or "")


@pytest.mark.asyncio
async def test_what_a_start_can_cost_is_set_aside_each_time() -> None:
    async with asyncio.timeout(TIMEOUT_S):
        office = Office(nothing_more, acts_last=True, max_cost_usd=0.5)
        reads = Office(nothing_more, max_cost_usd=0.5)
        for each in (office, reads):
            await each.says_yes(await each.starts_and_waits())
            assert (await each.looks()).answer == "done"
    started = [e for r in await office.log() if isinstance(e := r.event, ToolStarted)]
    held = [e for r in await reads.log() if isinstance(e := r.event, ToolReserved)]
    assert [event.reserved_usd for event in (*started, *held)] == [0.5] * 4
    for each in (office, reads):  # what the first start spent is known: nothing
        assert (await each.looks()).cost_usd == 0.0


@pytest.mark.parametrize("flags", [{"acts_last": True}, {}])
@pytest.mark.asyncio
async def test_a_start_after_the_wait_that_a_crash_cut_off_counts_for_its_most(
    flags: dict[str, bool],
) -> None:
    async with asyncio.timeout(TIMEOUT_S):
        office = Office(nothing_more, max_cost_usd=0.5, **flags)
        await office.says_yes(await office.starts_and_waits())
        await office.looks()
    log = [record.event for record in await office.log()]
    _, again = [n for n, e in enumerate(log) if isinstance(e, ToolStarted | ToolReserved)]
    begun = RunState.from_events(log[: again + 1])
    assert begun.tool_reserved_usd == 0.5 and not begun.child_waits
    begun.apply(log[again])  # the process died in it, and another one starts it once more
    assert begun.tool_reserved_usd == 1.0


@pytest.mark.parametrize("cut_off", [False, True])
@pytest.mark.asyncio
async def test_only_a_start_that_was_cut_off_may_have_spent_what_nobody_knows(
    cut_off: bool, caplog: pytest.LogCaptureFixture
) -> None:
    async def costs(ctx: ToolContext) -> str:
        ctx.report_cost(0.1)
        if cut_off and ctx.attempt == 2:
            raise TimeoutError("the bank did not answer")
        return "ok"

    async with asyncio.timeout(TIMEOUT_S):
        office = Office(costs, idempotent=True)
        await office.says_yes(await office.starts_and_waits())
        assert (await office.looks()).answer == "done"
    assert ("was cut off and has run again" in caplog.text) is cut_off


@pytest.mark.asyncio
async def test_a_tool_that_had_begun_goes_on_when_its_share_is_nearly_spent() -> None:
    """The run has only a share of its caller's budget, and what the tool can cost was set aside when it started. Held back for want of room for it once more, the call would say for good that it waits for the clerk, who is done."""
    share = Share(0.0, together=True, others=True, raised=False)
    above = ToolContext("top", "c", 1, "boss", budget_left_usd=0.5, _share=share)
    async with asyncio.timeout(TIMEOUT_S):
        office = Office(nothing_more, acts_last=True, max_cost_usd=0.4, clerk_costs=0.05)
        paused = await office.boss.arun("go", run_id="boss", parent=above)
        await office.says_yes(paused.waiting_children[0].run_id)
        assert (await office.looks()).answer == "done"
    assert office.starts == [1, 2]


@pytest.mark.asyncio
async def test_an_agent_that_a_person_is_asked_about_waits_too() -> None:
    """What a call of the agent did, only a person can say, so there is nothing to start for. But when that call runs an agent of its own, the log of that one may say it by now."""
    async with asyncio.timeout(TIMEOUT_S):
        office = Office(nothing_more, acts_last=True)
        run_id = await office.starts_and_waits()
        (begun, *_, last) = await office.journal.load(run_id)
        assert isinstance(begun.event, RunStarted)
        clerk = await office.clerk.aget(run_id)
        assert clerk is not None
        asked = clerk.pending_approvals[0]
        key = idempotency_key(run_id, asked.id, begun.event.nonce)
        wait = WaitingChild(
            call_id="c", run_id=run_id, stop_reason=StopReason.OUTCOME_UNKNOWN, note=None
        )
        assert not await office.boss._still_waits(wait)  # it waits for something else
        for_a_yes = wait.model_copy(update={"stop_reason": StopReason.NEEDS_APPROVAL})
        assert await office.boss._still_waits(for_a_yes)
        below = WaitingChild(call_id=asked.id, run_id="b", stop_reason=None, note=None)
        for event in (
            ChildrenWaiting(turn=1, children=(below,)),
            RunPaused(turn=1, call_ids=(asked.id,), kind="approval"),
        ):
            last = Record(seq=last.seq + 1, event=event)
            await office.journal.append(run_id, last)
        assert not await office.boss._still_waits(for_a_yes)  # an agent of its own may be done
        since: list[Event] = [
            ApprovalDecided(call_id=asked.id, approved=True),
            ToolStarted(turn=1, call_id=asked.id, name=asked.name, idempotency_key=key),
            OutcomeRequested(turn=1, call=asked),
            RunPaused(turn=1, call_ids=(asked.id,), kind="outcome"),
        ]
        for seq, event in enumerate(since, start=last.seq + 1):
            await office.journal.append(run_id, Record(seq=seq, event=event))
        assert await office.boss._still_waits(wait)
        await Agent("fake", provider=FakeLLM(reply("ok")), journal=office.journal).arun(
            "the run of the agent that the call runs", run_id=key
        )
        assert not await office.boss._still_waits(wait)


@pytest.mark.parametrize(
    "flags", [{"acts_last": True}, {"idempotent": True}, {}, {"side_effect": True}]
)
@pytest.mark.asyncio
async def test_a_wait_comes_out_of_a_task_group_as_a_wait(flags: dict[str, bool]) -> None:
    """A group of tasks fails with a group of what they raised. The model read "unhandled errors in a TaskGroup" while a person was being asked."""
    async with asyncio.timeout(TIMEOUT_S):
        office = Office(nothing_more, in_a_group=True, **flags)
        if "side_effect" in flags:  # it may have acted before it asked
            paused = await office.boss.arun("go", run_id="boss")
            assert paused.stop_reason is StopReason.OUTCOME_UNKNOWN
            return
        await office.says_yes(await office.starts_and_waits())
        assert (await office.looks()).answer == "done"
    assert len(office.starts) == 2


@pytest.mark.parametrize("beside", ["a tool that acts", "a failure"])
@pytest.mark.asyncio
async def test_a_task_beside_the_one_that_waits_counts_too(beside: str) -> None:
    clerk = Office(nothing_more).clerk.as_tool(name="clerk", description="Knows amounts.")

    @tool(side_effect=True)
    async def desk(name: str, ctx: ToolContext) -> str:
        """Book it, and ask the clerk."""
        return str(await clerk.invoke({"input": name}, ctx))

    async def fails() -> str:
        try:
            return str(await asyncio.sleep(TIMEOUT_S, "never"))
        except asyncio.CancelledError:  # the clerk waits, so the group ends
            raise OSError("the disk is full") from None

    @tool(acts_last=True)
    async def pay(name: str, ctx: ToolContext) -> str:
        """Pay."""
        if beside == "a failure":
            return await grouped(clerk.invoke({"input": name}, ctx), fails())
        return await grouped(desk(name, ctx))

    async with asyncio.timeout(TIMEOUT_S):
        given = ToolContext("run", "c", 1, "key")
        ended = await Toolbox([pay]).run(call("pay", {"name": "a"}), given)
    assert ended.unknown and ended.waiting is None


@pytest.mark.parametrize("in_a_group", [False, True])
@pytest.mark.parametrize("flags", [{"acts_last": True}, {}])
@pytest.mark.asyncio
async def test_a_tool_waits_for_two_agents_one_after_the_other(
    flags: dict[str, bool], in_a_group: bool
) -> None:
    """And its replay does the same: there the second wait looked like the first one, for a tool whose starts are not in the log."""
    journal = MemoryJournal()
    clerks = [Office(nothing_more, journal=journal).clerk for _ in range(2)]
    starts = []

    async def order(name: str, ctx: ToolContext) -> str:
        """Ask both."""
        starts.append(ctx.attempt)
        other = dataclasses.replace(ctx, idempotency_key=ctx.idempotency_key + "-b")
        first, second = [clerk.as_tool(name="clerk", description="Knows.") for clerk in clerks]
        if in_a_group:
            return await grouped(
                first.invoke({"input": name}, ctx), second.invoke({"input": name}, other)
            )
        await first.invoke({"input": name}, ctx)
        return str(await second.invoke({"input": name}, other))

    says = FakeLLM(calls(call("order", {"name": "a"})), reply("done"))
    boss = Agent("fake", provider=says, tools=[FunctionTool(order, **flags)], journal=journal)
    async with asyncio.timeout(TIMEOUT_S):
        result = await boss.arun("go", run_id="boss")
        for clerk in clerks:
            (child,) = result.waiting_children
            waits = await clerk.aget(child.run_id)
            assert waits is not None
            yes = {approval.id: True for approval in waits.pending_approvals}
            await clerk.arun(run_id=child.run_id, approvals=yes)
            result = await boss.arun(run_id="boss")
    assert result.answer == "done" and len(starts) == 3
    played = await areplay(boss, await journal.load("boss"))
    assert played.ok, played.text()


@pytest.mark.asyncio
async def test_a_look_starts_nothing_while_the_agents_further_down_wait() -> None:
    """The tool had asked an agent that asked two others, and those wait for a person. Once one of them can go on, so can the tool."""
    async with asyncio.timeout(TIMEOUT_S):
        office = Office(nothing_more)
        other = Office(nothing_more, journal=office.journal)
        low = [
            each.clerk.as_tool(name=name, description="Knows amounts.")
            for name, each in (("low", office), ("lower", other))
        ]
        says = FakeLLM(
            calls(call("low", {"input": "a"}), call("lower", {"input": "b"})), reply("5")
        )
        middle = Agent(
            "fake",
            provider=says,
            tools=low,
            journal=office.journal,
            sequential_side_effects=False,  # so it asks both at once
        )
        asked, starts = middle.as_tool(name="middle", description="Asks."), []

        @tool(acts_last=True)
        async def pay(name: str, ctx: ToolContext) -> str:
            """Pay."""
            starts.append(ctx.attempt)
            return str(await asked.invoke({"input": name}, ctx))

        model = FakeLLM(calls(call("pay", {"name": "a"})), reply("done"))
        boss = Agent("fake", provider=model, tools=[pay], journal=office.journal)
        await boss.arun("go", run_id="boss")
        before = await office.log()
        for _ in range(3):
            looked = await boss.arun(run_id="boss")
            assert looked.stop_reason is StopReason.NEEDS_APPROVAL
        assert await office.log() == before and starts == [1]
        (child,) = looked.waiting_children
        log = await office.journal.load(child.run_id)
        waits = next(r.event for r in log if isinstance(r.event, ChildrenWaiting))
        for number, (each, child) in enumerate(zip([office, other], waits.children, strict=True)):
            await each.says_yes(child.run_id)
            looked = await boss.arun(run_id="boss")
            assert looked.answer == (None if number == 0 else "done")
    assert starts == [1, 2, 3]


@pytest.mark.parametrize("ends", ["paid", "answer lost", "declined", "key too old", "still waits"])
@pytest.mark.asyncio
async def test_a_run_that_went_on_after_a_wait_replays_as_recorded(
    ends: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def lost(ctx: ToolContext) -> None:
        raise TimeoutError("the bank did not answer")

    after = {"answer lost": lost, "declined": answers(402)}.get(ends, nothing_more)
    flags = {"idempotent": True} if ends == "key too old" else {"acts_last": True}
    async with asyncio.timeout(TIMEOUT_S):
        office = Office(after, **flags)
        run_id = await office.starts_and_waits()
        if ends != "still waits":
            await office.says_yes(run_id)
        if ends == "key too old":
            later = time.time() + DAY_S + 1
            monkeypatch.setattr(time, "time", lambda: later)
        await office.looks(2)
        played = await areplay(office.boss, await office.log())
    assert played.ok, played.text()


@pytest.mark.asyncio
async def test_a_log_from_before_the_rule_replays_without_the_second_start() -> None:
    """Older versions wrote nothing down when a tool started again after its wait."""
    async with asyncio.timeout(TIMEOUT_S):
        office = Office(nothing_more, acts_last=True)
        await office.says_yes(await office.starts_and_waits())
        await office.looks()
        kept, starts = list[Record](), 0
        for record in await office.log():
            starts += isinstance(record.event, ToolStarted)
            if not (isinstance(record.event, ToolStarted) and starts == 2):
                kept.append(record.model_copy(update={"seq": len(kept)}))
        assert starts == 2
        played = await areplay(office.boss, kept)
    assert played.ok, played.text()
