"""An idempotency key has a lifetime (RT-2).

An idempotent tool is safe to run again because its receiver drops a repeat of a key. Receivers
forget: Stripe may after 24 hours, an SQS FIFO queue does after 5 minutes. A call cut off by a
crash on Friday and run again on Monday charged the card a second time, under the same key. So a
key is used again only while its receiver still knows it (``key_valid_s``); after that a person
says what the call did, as for a tool that has no keys.
"""

from __future__ import annotations

import asyncio
import inspect
import math
import time
from typing import Any

import pytest

import meshloop.agent
from meshloop import Agent, ConfigError, Hooks, MemoryJournal, StopReason, Tool, tool
from meshloop.events import OutcomeRequested, Record, ToolFinished, ToolStarted
from meshloop.recovery import scan
from meshloop.result import RunResult
from meshloop.testing import FakeLLM, call, calls, reply
from meshloop.tools import DEFAULT_KEY_VALID_S, FunctionTool, ToolContext
from meshloop.verify import Verdict, happened

KEY_LIFE = (
    "a cut-off call is not run again once its receiver may have forgotten the call's idempotency "
    "key: the run asks a person instead"
)
HOUR, DAY = 3600.0, 86_400.0


class Clock:
    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.now = 1_800_000_000.0
        monkeypatch.setattr(time, "time", lambda: self.now)


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> Clock:
    return Clock(monkeypatch)


class Bank:
    """A receiver that drops a repeat of a key for as long as it remembers it."""

    def __init__(self, clock: Clock, remembers_s: float) -> None:
        self.clock, self.remembers_s = clock, remembers_s
        self.seen: dict[str, float] = {}
        self.charges: list[int] = []

    def charge(self, cents: int, key: str) -> None:
        if self.clock.now - self.seen.get(key, -math.inf) >= self.remembers_s:
            self.seen[key] = self.clock.now
            self.charges.append(cents)

    def tool(self, **settings: Any) -> Tool:
        @tool(idempotent=True, **settings)
        async def charge(cents: int, ctx: ToolContext) -> str:
            """Charge a card."""
            self.charge(cents, ctx.idempotency_key)
            return "charged"

        return charge


def agent(t: Tool, journal: MemoryJournal, *asked: Any) -> Agent:
    replies = [calls(*asked)] if asked else []
    return Agent("fake", provider=FakeLLM(*replies, reply("Done.")), tools=[t], journal=journal)


async def cut_off(t: Tool, *asked: Any, at: str = "started") -> MemoryJournal:
    """The journal a crash leaves: the first charge went out, and the process died before its
    result (``at="started"``), or just after it (``"finished"``), was stored."""
    whole, left = MemoryJournal(), MemoryJournal()
    await agent(t, whole, *(asked or [call("charge", {"cents": 500}, id="c1")])).arun(
        "Charge the card.", run_id="r"
    )
    last = ToolStarted if at == "started" else ToolFinished
    for record in await whole.load("r"):
        await left.append("r", record)
        if isinstance(record.event, last):
            break
    return left


def note(result: RunResult) -> str:
    [asked] = [e for e in result.events if isinstance(e, OutcomeRequested)]
    return asked.note or ""


@pytest.mark.asyncio
@pytest.mark.proof(KEY_LIFE)
@pytest.mark.parametrize("driver", ["arun", "scan"])
async def test_a_call_cut_off_three_days_ago_asks_a_person(clock, driver):
    """The bank forgets a key after a day. The run is picked up on Monday: it does not charge the card a second time, it asks."""
    bank = Bank(clock, DAY)
    t = bank.tool()
    journal = await cut_off(t)
    clock.now += 3 * DAY
    again = agent(t, journal)
    if driver == "scan":
        [result] = await scan(journal, [again])
    else:
        result = await again.arun(run_id="r")
    assert result.stop_reason is StopReason.OUTCOME_UNKNOWN and bank.charges == [500]
    assert "first used on 2027-01-15 at 08:00:00 UTC" in note(result)
    assert "remembers a key for 86400 seconds only (key_valid_s)" in note(result)
    ended = await agent(t, journal).arun(run_id="r", outcomes={"c1": "Charged: receipt 4711."})
    assert ended.answer == "Done." and bank.charges == [500]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("valid", "after", "runs"),
    [
        pytest.param(DAY, HOUR, True, id="an hour later: the key still counts"),
        pytest.param(DAY, DAY - 31, True, id="just inside, with the attempt's own 30 seconds"),
        pytest.param(DAY, DAY - 29, False, id="it could arrive too late"),
        pytest.param(300.0, 600.0, False, id="a queue that forgets after 5 minutes"),
        pytest.param(None, 1000 * DAY, True, id="None: for ever"),
        pytest.param(math.inf, 1000 * DAY, True, id="infinity: for ever"),
        pytest.param(DAY, -2 * DAY, False, id="a clock that is two days behind proves nothing"),
        pytest.param(DAY, -5.0, True, id="a clock that is a little behind"),
    ],
)
@pytest.mark.proof(KEY_LIFE)
async def test_a_call_runs_again_only_while_its_key_is_known(clock, valid, after, runs):
    bank = Bank(clock, math.inf if valid is None else valid)
    t = bank.tool(key_valid_s=valid)
    journal = await cut_off(t)
    clock.now += after
    result = await agent(t, journal).arun(run_id="r")
    assert result.stop_reason is (StopReason.ANSWER if runs else StopReason.OUTCOME_UNKNOWN)
    assert bank.charges == [500]


@pytest.mark.asyncio
@pytest.mark.proof(KEY_LIFE)
async def test_the_age_counts_from_the_first_attempt(clock):
    """The receiver may count from the first request it saw, so a second attempt does not make the key younger."""
    bank = Bank(clock, DAY)
    t = bank.tool()
    journal = await cut_off(t)
    [begun] = [r.event for r in await journal.load("r") if isinstance(r.event, ToolStarted)]
    clock.now += 20 * HOUR
    second = begun.model_copy(update={"attempt_id": "another"})
    await journal.append("r", Record(seq=len(await journal.load("r")), at=clock.now, event=second))
    clock.now += 20 * HOUR
    result = await agent(t, journal).arun(run_id="r")
    assert result.stop_reason is StopReason.OUTCOME_UNKNOWN and bank.charges == [500]


@pytest.mark.asyncio
@pytest.mark.proof(KEY_LIFE)
async def test_a_first_attempt_at_an_unknown_time_counts_as_too_old(clock):
    """Nobody can say that the receiver still knows the key."""
    bank = Bank(clock, DAY)
    t = bank.tool()
    journal = MemoryJournal()
    for record in await (await cut_off(t)).load("r"):
        await journal.append("r", record.model_copy(update={"at": None}))
    result = await agent(t, journal).arun(run_id="r")
    assert result.stop_reason is StopReason.OUTCOME_UNKNOWN
    assert "first used at an unknown time" in note(result)


@pytest.mark.asyncio
@pytest.mark.proof(KEY_LIFE)
async def test_a_key_that_gets_too_old_while_a_hook_or_a_back_off_waits_is_not_used(
    clock, monkeypatch
):
    """The decision was made in time, and then a person took two days over a hook's question. The key is looked at again right before the call starts."""
    bank = Bank(clock, DAY)
    t = bank.tool()
    journal = await cut_off(t)

    class Slow(Hooks):
        async def before_tool(self, call: Any, ctx: ToolContext) -> None:
            clock.now += 2 * DAY

    slow = Agent(
        "fake", provider=FakeLLM(reply("Done.")), tools=[t], journal=journal, hooks=[Slow()]
    )
    result = await slow.arun(run_id="r")
    assert result.stop_reason is StopReason.OUTCOME_UNKNOWN and bank.charges == [500]
    assert "key_valid_s" in note(result)


@pytest.mark.asyncio
@pytest.mark.proof(KEY_LIFE)
async def test_a_copy_of_a_call_does_not_run_under_a_key_that_is_too_old(clock):
    """One reply asked twice for the same charge. The two share a key, so the receiver drops the second. The run stopped between them for three days: under the forgotten key the second would be a real charge, so it does not run, and the model is told to use the first one's result."""
    bank = Bank(clock, DAY)
    t = bank.tool()
    twice = [call("charge", {"cents": 500}, id=name) for name in ("c1", "c2")]
    journal = await cut_off(t, *twice, at="finished")
    clock.now += 3 * DAY
    result = await agent(t, journal).arun(run_id="r")
    assert result.answer == "Done." and bank.charges == [500]
    ended = {e.call_id: e for e in result.events if isinstance(e, ToolFinished)}
    assert ended["c1"].output == "charged" and ended["c2"].error == "blocked"
    assert "Use the result of the earlier call" in ended["c2"].output


@pytest.mark.asyncio
@pytest.mark.proof(KEY_LIFE)
@pytest.mark.parametrize("too_old", ["when the run goes on", "once a hook has answered"])
async def test_a_check_is_asked_before_a_person_when_the_key_is_too_old(clock, too_old):
    """The bank forgot the key, and can still say what it did under it. The call is not run again, and nobody is asked."""
    bank, asked = Bank(clock, DAY), []

    def look(arguments: dict[str, Any], ctx: ToolContext) -> Verdict:
        asked.append(ctx.idempotency_key)
        return happened("receipt 4711")

    class Slow(Hooks):
        async def before_tool(self, call: Any, ctx: ToolContext) -> None:
            clock.now += 2 * DAY

    t = bank.tool(verify=look)
    journal = await cut_off(t)
    asked.clear()
    hooks = [Slow()] if too_old == "once a hook has answered" else []
    clock.now += 0 if hooks else 3 * DAY
    again = Agent("fake", provider=FakeLLM(reply("Done.")), tools=[t], journal=journal, hooks=hooks)
    result = await again.arun(run_id="r")
    assert result.answer == "Done." and bank.charges == [500] and len(asked) == 1
    [ended] = [e for e in result.events if isinstance(e, ToolFinished)]
    assert (ended.output, ended.verified) == ("receipt 4711", True)
    assert not any(isinstance(e, OutcomeRequested) for e in result.events)


@pytest.mark.asyncio
async def test_the_note_of_a_call_that_failed_three_times_says_how(clock, monkeypatch):
    async def at_once(seconds: float) -> None:
        pass

    monkeypatch.setattr(meshloop.agent, "_sleep", at_once)

    @tool(idempotent=True)
    async def charge(cents: int) -> str:
        """Charge a card."""
        await asyncio.sleep(0)
        raise TimeoutError("the bank did not answer")

    asked = call("charge", {"cents": 500}, id="c1")
    result = await agent(charge, MemoryJournal(), asked).arun("Charge.")
    assert result.stop_reason is StopReason.OUTCOME_UNKNOWN
    assert note(result).startswith("started 3 times and cut off each time; another try will not")
    assert "The last one said: Error (exception): TimeoutError: the bank did not" in note(result)


@pytest.mark.parametrize("value", [0, -1, math.nan, "a day", True], ids=repr)
def test_a_lifetime_that_is_no_time_is_a_config_error(value):
    with pytest.raises(ConfigError, match="key_valid_s"):
        Bank(None, 1).tool(key_valid_s=value)  # type: ignore[arg-type]


def test_every_way_to_make_a_tool_takes_the_same_default():
    """24 hours: the shortest that the well-known payment and email APIs promise."""
    assert DEFAULT_KEY_VALID_S == DAY
    for maker in (Tool.__init__, FunctionTool.__init__, tool):
        assert inspect.signature(maker).parameters["key_valid_s"].default == DAY
