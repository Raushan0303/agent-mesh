"""A run whose conversation did not fit goes on once there is room (CTX-N5), and what the agent does
with a count that comes late, or from another model than it asked for (CTX-N7, CTX-N8).

The servers here refuse a request over ``window`` tokens, at a fair four bytes to a token, and
count what they answer the same way.
"""

from __future__ import annotations

import asyncio
import logging
import re
import time
from collections import Counter
from collections.abc import Awaitable
from typing import Any, TypeVar

import pytest

from meshloop import (
    Agent,
    LogError,
    MemoryJournal,
    ModelRequested,
    ModelResponded,
    Price,
    ProviderError,
    Record,
    RunFinished,
    RunResult,
    RunStarted,
    StopReason,
    ToolContext,
    Usage,
    tool,
)
from meshloop import agent as agent_module
from meshloop._compaction import Compact, cut_last_results, next_compaction, why_unusable
from meshloop.context import DEFAULT_INSTRUCTION, Compaction
from meshloop.evals.replay import areplay
from meshloop.events import CompactionFailed, CompactionRequested, ContextCompacted, LimitsRaised
from meshloop.guard import MARK_CLOSE, mark
from meshloop.prompt import render
from meshloop.recovery import _Log, _outage_left
from meshloop.state import RunState
from meshloop.testing import FakeLLM, call, calls, recorded_steps, refusal, reply
from meshloop.tools import idempotency_key
from meshloop.types import (
    AssistantMessage,
    ModelRequest,
    ModelResponse,
    ProviderState,
    RunLimits,
    ToolMessage,
    UserMessage,
)

pytestmark = pytest.mark.asyncio

T = TypeVar("T")

GOES_ON = (
    "a run that ended context_full goes on with a larger limit, or with compaction when a summary "
    "can make room, also when it never had a limit and its server refused the request, and it "
    "repeats nothing"
)
FEWER_TURNS = (
    "a run that would end for want of room asks for a summary of fewer turns when the call for more "
    "does not fit, and leaves no turn with signed reasoning behind it"
)
ASKS_AGAIN = (
    "a run that would end for want of room asks for its summary again after a reply that was empty, "
    "a tool call or cut off, at most 3 times for a turn"
)
WINDOW = 12_000
SETTINGS = Compaction(max_summary_tokens=300)
ASKS = UserMessage(content=DEFAULT_INSTRUCTION)
ROOM = RunLimits(max_context_tokens=WINDOW)


async def bounded(awaitable: Awaitable[T], seconds: float = 60.0) -> T:
    """Only turns a hang into a failure, on the slowest machine too."""
    async with asyncio.timeout(seconds):
        return await awaitable


class Server:
    """A model behind a window of ``window`` tokens. It mails ann, then reads ``pages`` pages, then
    answers; it goes by the turn number, so a summary does not confuse it. ``signs``: its replies
    carry reasoning that is bound to the conversation before it."""

    def __init__(self, pages: int = 6, *, window: int = WINDOW, signs: bool = False) -> None:
        self.pages, self.window, self.signs = pages, window, signs
        self.turn = 0
        self.refused = 0
        self.requests: list[ModelRequest] = []

    async def complete(self, request: ModelRequest) -> ModelResponse:
        tokens = len(render(request)) // 4
        if tokens + (request.max_output_tokens or 0) > self.window:
            self.refused += 1
            raise ProviderError("prompt is too long", status=400, too_long=True)
        self.requests.append(request)
        usage = Usage(input_tokens=tokens, output_tokens=20)
        if getattr(request.messages[-1], "content", "") == DEFAULT_INSTRUCTION:
            return reply("Ann has her mail. Pages were read.", usage=usage)
        self.turn += 1
        state = ProviderState(dialect="anthropic-messages", data="{}") if self.signs else None
        if self.turn == 1:
            return calls(call("mail", {"to": "ann"}, id="m"), usage=usage, provider_state=state)
        if self.turn <= self.pages + 1:
            page = call("read", {"page": self.turn}, id=f"p{self.turn}")
            return calls(page, usage=usage, provider_state=state)
        return reply("All read.", usage=usage)


class Desk:
    """The agent's side: its journal, its tools, and the mails that really went out."""

    def __init__(self, page: int = 9_000) -> None:
        self.journal = MemoryJournal()
        self.mails: list[str] = []

        @tool(side_effect=True, idempotent=True)
        def mail(to: str, ctx: ToolContext) -> str:
            """Send a mail."""
            self.mails.append(ctx.idempotency_key)
            return f"sent to {to}"

        @tool(max_output_chars=200_000)
        def read(page: int) -> str:
            """Read a page."""
            return f"page {page} starts here. " + "plain words " * (size // 12)

        size = page
        self.tools = [mail, read]

    def agent(self, server: Any, **settings: Any) -> Agent:
        options: dict[str, Any] = {
            "provider": server,
            "tools": self.tools,
            "journal": self.journal,
            "max_turns": 50,
            "max_output_tokens": 500,
        }
        return Agent("fake", **{**options, **settings})

    async def run(self, server: Any, *input: str, **settings: Any) -> RunResult:
        raised = settings.pop("raise_limits", None)
        agent = self.agent(server, **settings)
        return await bounded(agent.arun(*input, run_id="r", raise_limits=raised))

    async def log(self) -> list[Record]:
        return await self.journal.load("r")


# ---- 1. A run that ended with context_full goes on (CTX-N5) --------------------------------------


@pytest.mark.proof(GOES_ON)
@pytest.mark.parametrize("signs", [False, True], ids=["plain", "signed reasoning"])
@pytest.mark.parametrize("limit", [None, WINDOW], ids=["it had no limit", "it had this limit"])
async def test_a_full_run_goes_on_with_compaction(limit: int | None, signs: bool):
    """CTX-N5: an agent with the default settings sent a mail, and then its server said "prompt is too long". raise_limits= said "the run has no such limit", and a resume with a limit and compaction, which is what the error text advises, gave the same end again. The mail was paid for and the run was lost. A run that had the very same limit could not go on either, though 32,001 for 32,000 worked."""
    desk, server = Desk(), Server(signs=signs)
    full = await desk.run(server, "Mail ann, then read.", max_context_tokens=limit)
    assert full.stop_reason is StopReason.CONTEXT_FULL and full.finished
    assert server.refused == (1 if limit is None else 0)
    before = await desk.log()

    settings: dict[str, Any] = {"max_context_tokens": WINDOW, "compaction": SETTINGS}
    assert await desk.run(server, **settings) == full  # no word, no raise
    assert await desk.log() == before

    result = await desk.run(server, raise_limits=ROOM, **settings)
    assert (result.stop_reason, result.answer) == (StopReason.ANSWER, "All read.")
    log = await desk.log()
    assert log[: len(before)] == before
    assert log[len(before)].event == LimitsRaised(limits=ROOM)
    assert isinstance(log[len(before) + 2].event, ContextCompacted)  # at once, nothing refused
    assert server.refused == (1 if limit is None else 0)
    started = log[0].event
    assert isinstance(started, RunStarted)
    assert desk.mails == [idempotency_key("r", "m", started.nonce)]
    if signs:  # signed reasoning is never sent behind a summary, nor in front of a cut result
        at = next(n for n, r in enumerate(server.requests) if r.messages[-1] == ASKS)
        assert len(server.requests[at + 1].messages) == 1
        cut = ["are left out here" in str(m) for m in server.requests[at].messages]
        assert sum(cut) == 1 and cut[-2]  # only the last result, behind all that is signed
    # The same raise once more is a harmless repeat.
    assert await desk.run(server, raise_limits=ROOM, **settings) == result
    assert await desk.log() == log


@pytest.mark.proof(GOES_ON)
async def test_a_refused_run_goes_on_when_its_server_has_a_larger_window():
    """A local server is started again with room for more. The caller says how much, and the request goes out once more. When the server refuses it all the same, that cost nothing and the run ends as it did."""
    desk, server = Desk(), Server()
    full = await desk.run(server, "Mail ann, then read.")
    assert full.stop_reason is StopReason.CONTEXT_FULL and server.refused == 1

    still = await desk.run(server, raise_limits=RunLimits(max_context_tokens=50_000))
    assert still.stop_reason is StopReason.CONTEXT_FULL and server.refused == 2
    assert "raise_limits=RunLimits(max_context_tokens=...)" in (still.error or "")

    for more in range(1, agent_module.MODEL_ATTEMPTS + 1):  # a refusal uses up no try of the turn
        limit = RunLimits(max_context_tokens=50_000 + more)
        still = await desk.run(server, raise_limits=limit)
        assert still.stop_reason is StopReason.CONTEXT_FULL and server.refused == 2 + more
    refused = server.refused

    server.window = 60_000
    result = await desk.run(server, raise_limits=RunLimits(max_context_tokens=60_000))
    assert result.answer == "All read." and len(desk.mails) == 1 and server.refused == refused


@pytest.mark.proof(GOES_ON)
async def test_the_raise_holds_after_a_crash():
    """The process dies right after the raise. Another worker with the same settings goes on, and needs no word."""
    desk, server = Desk(), Server()
    await desk.run(server, "Mail ann, then read.")
    settings: dict[str, Any] = {"max_context_tokens": WINDOW, "compaction": SETTINGS}
    turn = server.turn
    await desk.run(server, raise_limits=ROOM, **settings)
    records = await desk.log()
    at = next(n for n, r in enumerate(records) if isinstance(r.event, LimitsRaised))
    desk.journal = MemoryJournal()
    for record in records[: at + 1]:
        await desk.journal.append("r", record)
    server.turn = turn
    result = await desk.run(server, **settings)
    assert result.ok and len(desk.mails) == 1


async def test_a_raise_that_makes_no_room_is_refused_and_writes_nothing():
    """The task alone is too long, so no summary can help. The caller reads why at once. A limit under the one the run has is refused as before."""
    desk, server = Desk(), Server()
    task = "Mail ann. " + "Mind the rules. " * 4_000
    settings: dict[str, Any] = {"max_context_tokens": WINDOW, "compaction": SETTINGS}
    full = await desk.run(server, task, max_context_tokens=WINDOW)
    assert full.stop_reason is StopReason.CONTEXT_FULL and full.turns == 0
    before = await desk.log()
    with pytest.raises(ValueError, match=r"stop again at once.*no turn is left to summarize"):
        await desk.run(server, raise_limits=ROOM, **settings)
    with pytest.raises(ValueError, match="can only raise a limit"):
        await desk.run(server, raise_limits=RunLimits(max_context_tokens=9_000), **settings)
    assert await desk.run(server, raise_limits=ROOM, max_context_tokens=WINDOW) == full
    assert await desk.log() == before


class Summaries(Server):
    """Summaries that are cut off when they may have under ``needs`` tokens, as a model that thinks
    first needs many. ``broken``: its server refuses to write any."""

    def __init__(self, *, needs: int = 0, broken: bool = False, **settings: Any) -> None:
        super().__init__(**settings)
        self.needs, self.broken = needs, broken
        self.paid = 0

    async def complete(self, request: ModelRequest) -> ModelResponse:
        if getattr(request.messages[-1], "content", "") != DEFAULT_INSTRUCTION:
            return await super().complete(request)
        if self.broken:
            raise ProviderError("HTTP 400 no", status=400)
        response = await super().complete(request)
        self.paid += 1
        if (request.max_output_tokens or 0) >= self.needs:
            return response
        half = AssistantMessage(content="Ann has")
        return response.model_copy(update={"message": half, "finish_reason": "length"})


def compacts(most: int) -> dict[str, Any]:
    return {
        "max_context_tokens": WINDOW,
        "compaction": Compaction(max_summary_tokens=most),
    }


@pytest.mark.proof(GOES_ON)
@pytest.mark.parametrize("raised", [WINDOW, WINDOW + 1], ids=["the same limit", "a larger one"])
async def test_a_run_whose_summaries_were_cut_off_goes_on_with_room_for_a_longer_one(raised: int):
    """CTX-R2: the error said that Compaction(max_summary_tokens=...) bounds a summary, and a resume with a larger one was refused: this turn had had its tries. In a window that cannot grow the run was lost. A raise gives them back."""
    desk, server = Desk(), Summaries(needs=1_000)
    full = await desk.run(server, "Mail ann, then read.", **compacts(300))
    assert full.stop_reason is StopReason.CONTEXT_FULL and "max_summary_tokens" in str(full.error)
    paid = server.paid
    raise_limits = RunLimits(max_context_tokens=raised)
    result = await desk.run(server, raise_limits=raise_limits, **compacts(1_000))
    assert result.answer == "All read." and len(desk.mails) == 1
    assert result.compactions and server.paid == paid + len(result.compactions)


@pytest.mark.proof(GOES_ON)
async def test_a_run_whose_summaries_were_refused_goes_on_once_the_server_is_put_right():
    """CTX-R2: a 400 to the summary call used up the turn's tries for good. It cost nothing, so the same raise may be sent as often as it takes, also more often than one turn has tries of its own."""
    desk, server = Desk(), Summaries(broken=True)
    full = await desk.run(server, "Mail ann, then read.", **compacts(300))
    assert full.stop_reason is StopReason.CONTEXT_FULL
    for _ in range(agent_module.MODEL_ATTEMPTS + 1):
        full = await desk.run(server, raise_limits=ROOM, **compacts(300))
        assert full.stop_reason is StopReason.CONTEXT_FULL and "HTTP 400 no" in str(full.error)
    server.broken = False
    result = await desk.run(server, raise_limits=ROOM, **compacts(300))
    assert result.answer == "All read." and len(desk.mails) == 1


async def test_after_a_raise_recovery_waits_out_an_outage_as_the_first_time():
    """The raise gave the turn its tries again. A recovery that still counted the ones before it would find none left to save, and ask a server that is down at once."""
    desk, server = Desk(), Summaries(broken=True)
    await desk.run(server, "Mail ann, then read.", **compacts(300))
    await desk.run(server, raise_limits=ROOM, **compacts(300))

    class Down(Server):
        async def complete(self, request: ModelRequest) -> ModelResponse:
            raise ProviderError("HTTP 503", status=503, retryable=True)

    down = await desk.run(Down(), raise_limits=ROOM, **compacts(300))
    assert down.stop_reason is StopReason.PROVIDER_UNAVAILABLE
    records = await desk.log()
    assert isinstance(records[-1].event, CompactionFailed)
    now = [*records[:-1], records[-1].model_copy(update={"at": time.time()})]
    assert 3_500 < _outage_left(_Log(now), 3_600) <= 3_600


async def test_a_raise_sent_twice_does_not_pay_twice():
    """The raise opened the run, its summary was cut off and paid for, and it ended full again. The same raise, sent again by a double click, finds nothing new to try: no call, no record. With other settings there is something to try."""
    desk, server = Desk(), Summaries(needs=1_000)
    await desk.run(server, "Mail ann, then read.")
    full = await desk.run(server, raise_limits=ROOM, **compacts(300))
    assert full.stop_reason is StopReason.CONTEXT_FULL and server.paid
    before, paid = await desk.log(), server.paid
    assert await desk.run(server, raise_limits=ROOM, **compacts(300)) == full
    assert await desk.log() == before and server.paid == paid
    result = await desk.run(server, raise_limits=ROOM, **compacts(1_000))
    assert result.answer == "All read." and len(desk.mails) == 1


@pytest.mark.proof(GOES_ON)
async def test_a_refused_run_that_compacts_goes_on_when_its_server_has_a_larger_window():
    """CTX-R4: with signed reasoning and short results no summary could be asked for, and the raise was refused, though the server had room by then. The same raise without compaction worked. The refused request is sent once more here too."""
    desk, server = Desk(page=2_400), Server(pages=20, signs=True)
    settings: dict[str, Any] = {"max_context_tokens": 20_000, "compaction": SETTINGS}
    full = await desk.run(server, "Mail ann, then read.", **settings)
    assert full.stop_reason is StopReason.CONTEXT_FULL and server.refused == 1
    server.window = 60_000
    larger = RunLimits(max_context_tokens=60_000)
    result = await desk.run(server, raise_limits=larger, **settings)
    assert result.answer == "All read." and len(desk.mails) == 1 and server.refused == 1


async def test_a_raise_of_another_limit_does_not_send_a_refused_request_again():
    """The process died between the refusal and the end of the run. A higher budget is no word about the window, so the run ends on what the server said."""
    desk, server = Desk(), Server()
    full = await desk.run(server, "Mail ann, then read.", max_turns=40)
    records = (await desk.log())[:-1]
    assert full.stop_reason is StopReason.CONTEXT_FULL and server.refused == 1
    desk.journal = MemoryJournal()
    for record in records:
        await desk.journal.append("r", record)
    result = await desk.run(server, raise_limits=RunLimits(max_turns=60), max_turns=40)
    assert result.stop_reason is StopReason.CONTEXT_FULL and server.refused == 1


class Fills(Server):
    """The reply that asks for page 4 fills the model's own window, and breaks off in a second call."""

    async def complete(self, request: ModelRequest) -> ModelResponse:
        response = await super().complete(request)
        full = response.message.tool_calls and response.message.tool_calls[0].id == "p4"
        if not full:
            return response
        both = (*response.message.tool_calls, call("read", {"page": 5}, id="cut"))
        message = response.message.model_copy(update={"tool_calls": both})
        return response.model_copy(update={"message": message, "finish_reason": "context_window"})


async def test_a_signed_reply_that_filled_the_window_leaves_no_summary_to_ask_for():
    """The call for one would hold that reply, so a shorter result makes no room. Nothing is paid for a summary that cannot come."""
    desk, server = Desk(), Fills(window=1_000_000, signs=True)
    result = await desk.run(
        server, "Mail ann, then read.", max_context_tokens=900_000, compaction=SETTINGS
    )
    assert result.stop_reason is StopReason.CONTEXT_FULL
    assert not any(r.messages[-1] == ASKS for r in server.requests)
    assert not any(isinstance(e, CompactionFailed) for e in result.events)


async def test_a_reply_that_filled_the_window_needs_compaction_and_not_a_number():
    """Claude's own window is what it is: a larger number does not change it, and the call would be paid for. With compaction the run goes on."""

    desk, server = Desk(), Fills(window=1_000_000)
    full = await desk.run(server, "Mail ann, then read.")
    assert full.stop_reason is StopReason.CONTEXT_FULL and full.finished
    larger = RunLimits(max_context_tokens=900_000)
    with pytest.raises(ValueError, match="filled the model's context window"):
        await desk.run(server, raise_limits=larger)
    result = await desk.run(
        server, raise_limits=larger, max_context_tokens=900_000, compaction=SETTINGS
    )
    assert result.ok and len(desk.mails) == 1 and len(result.compactions) == 1


async def test_only_a_run_whose_conversation_did_not_fit_takes_a_window_it_never_had():
    """For any other run a first limit would tighten it, and the same number again would say nothing."""
    desk = Desk()
    ended = await desk.run(FakeLLM(reply("done")), "x", max_turns=1)
    with pytest.raises(ValueError, match="has no such limit"):
        await desk.run(FakeLLM(), raise_limits=ROOM)
    assert ended.ok
    events = list(ended.events)

    def log(stop: StopReason, *raises: int) -> list[Any]:
        end = RunFinished(stop_reason=stop, error="x")
        out = [*events[:1]]
        for value in raises:
            out += [end, LimitsRaised(limits=RunLimits(max_context_tokens=value))]
        return out

    RunState.from_events(log(StopReason.CONTEXT_FULL, 5_000, 5_000))
    with pytest.raises(LogError, match="does not raise max_context_tokens"):
        RunState.from_events(log(StopReason.CONTEXT_FULL, 5_000, 4_999))
    twice = [
        *log(StopReason.CONTEXT_FULL, 5_000),
        LimitsRaised(limits=RunLimits(max_context_tokens=5_000)),
    ]
    with pytest.raises(LogError, match="does not raise max_context_tokens"):
        RunState.from_events(twice)  # the run is open: the second says nothing
    turns = [
        *log(StopReason.CONTEXT_FULL, 5_000),
        RunFinished(stop_reason=StopReason.MAX_TURNS, error="x"),
        LimitsRaised(limits=RunLimits(max_context_tokens=5_000, max_turns=9)),
    ]
    with pytest.raises(LogError, match="does not raise max_context_tokens"):
        RunState.from_events(turns)  # it was not room that this one lacked


async def test_a_raise_of_an_open_run_gives_no_tries_back():
    """Only a run that ended for want of room gets its turn's tries again. One that kills its process at each call must still come to an end, however often a limit is raised meanwhile."""
    started = RunStarted(run_id="r", input="x", model="fake", fingerprint="f")
    sent = [ModelRequested(turn=1, reserved_usd=None, attempt_id=str(n)) for n in range(2)]
    raised = LimitsRaised(limits=RunLimits(max_turns=9))
    assert RunState.from_events([started, *sent, raised]).unanswered_requests == 2


async def test_a_full_run_names_the_last_error_when_a_crash_took_the_last_try():
    """The try that a crash cut off has no error of its own, and the caller needs the one there was."""
    result = await Desk(page=60_000).run(Server(pages=1), "Mail ann.", max_context_tokens=WINDOW)
    failed = CompactionFailed(
        turn=3,
        error="HTTP 503: overloaded",
        status=503,
        retryable=True,
        replied=False,
        lost_attempts=1,
        usage=None,
        cost_usd=None,
        model=None,
    )
    tries = [
        CompactionRequested(turn=3, through_turn=2, reserved_usd=None, attempt_id=str(n))
        for n in range(3)
    ]
    until_full = [e for e in result.events if not isinstance(e, RunFinished)]
    state = RunState.from_events([*until_full, tries[0], failed, tries[1], failed, tries[2]])
    why = next_compaction(
        SETTINGS,
        state,
        summary_tokens=300,
        fires=lambda: False,
        ask=lambda through, cut, most: None,
        too_long=True,
        refused=False,
    )
    assert why == failed.error


async def test_an_old_failure_of_a_summary_is_forgotten():
    """What ``next_compaction`` and a full run name as the reason must be of this turn: a raise that made room, a summary that came and a reply each end what failed before."""
    desk, server = Desk(), Summaries(needs=1_000)
    full = await desk.run(server, "Mail ann, then read.", **compacts(300))
    raised = [*full.events, LimitsRaised(limits=ROOM)]
    assert RunState.from_events(full.events).compaction_failure is not None
    assert RunState.from_events(raised).compaction_failure is None
    await desk.run(server, raise_limits=ROOM, **compacts(1_000))
    events = [record.event for record in await desk.log()]
    came = next(i for i, e in enumerate(events) if isinstance(e, ContextCompacted))
    assert RunState.from_events(full.events).failed_summaries
    assert RunState.from_events(raised).failed_summaries == []
    assert RunState.from_events(events[: came + 1]).failed_summaries == []

    broken = Summaries(broken=True)
    early = Compaction(trigger=0.3, max_summary_tokens=300)
    late = await Desk().run(broken, "Read.", max_context_tokens=WINDOW, compaction=early)
    failed = next(i for i, e in enumerate(late.events) if isinstance(e, CompactionFailed))
    answered = next(
        i for i, e in enumerate(late.events) if i > failed and isinstance(e, ModelResponded)
    )
    assert RunState.from_events(late.events[: failed + 1]).failed_summaries
    assert RunState.from_events(late.events[: answered + 1]).failed_summaries == []


# ---- 2. One long result is what does not fit ----------------------------------------------------


PLAIN = [(1, False), (2, False), (2, True), (1, False)]
SIGNED = [(2, False), (2, True), (2, False)]  # signed reasoning needs all the turns, early too


@pytest.mark.parametrize(
    ("signs", "asks"), [(False, PLAIN), (True, SIGNED)], ids=["plain", "signed reasoning"]
)
async def test_only_a_run_that_would_end_asks_for_a_summary_with_a_cut_result(
    signs: bool, asks: list[tuple[int, bool]]
):
    """The turns it leaves out keep their results whole behind it, so a cut in it would make no room. Nor for one that comes early: the run goes on without it, and the model has not read that result yet."""
    desk, server = Desk(page=60_000), Server(pages=1, signs=signs)
    result = await desk.run(server, "Mail ann, then read.", max_context_tokens=WINDOW)
    state = RunState.from_events([e for e in result.events if not isinstance(e, RunFinished)])
    asked: list[tuple[int, bool]] = []

    def ask(through: int, cut: bool, most: int) -> None:
        asked.append((through, cut))

    settings = Compaction(keep_turns=1, max_summary_tokens=20)
    for too_long in (True, False):
        why = next_compaction(
            settings,
            state,
            summary_tokens=20,
            fires=lambda: True,
            ask=ask,
            too_long=too_long,
            refused=False,
        )
        assert why == "the call that asks for it would not fit either"
    assert asked == asks


@pytest.mark.parametrize("signs", [False, True], ids=["plain", "signed reasoning"])
async def test_a_result_longer_than_the_window_does_not_end_a_run_that_compacts(signs: bool):
    """A page of 60,000 characters came back, and no summary could be asked for, since the call for one would hold that page too. It holds the page's two ends now, so the run goes on, and the summary is told what was left out."""

    class Long(Server):
        async def complete(self, request: ModelRequest) -> ModelResponse:
            if self.turn == 2:
                assert getattr(request.messages[-1], "content", "") == DEFAULT_INSTRUCTION
            return await super().complete(request)

    desk, server = Desk(page=60_000), Server(pages=1, signs=signs)
    result = await desk.run(
        server, "Mail ann, then read.", max_context_tokens=WINDOW, compaction=SETTINGS
    )
    assert result.ok and server.refused == 0, result.error
    (compacted,) = result.compactions
    assert compacted.through_turn == 2 and len(desk.mails) == 1
    asked = next(r for r in server.requests if r.messages[-1] == ASKS)
    shown = asked.messages[-2]
    assert isinstance(shown, ToolMessage) and len(shown.content) < 2_500
    assert shown.content.startswith("page 2 starts here.")
    assert "characters of this result are left out here" in shown.content
    page = next(m for m in result.messages if isinstance(m, ToolMessage) and "page 2" in m.content)
    assert len(page.content) > 59_000  # the log has it whole


async def test_only_the_last_results_are_cut_and_the_marks_around_them_stay():
    """Everything before them is as the model signed it. A mark that loses its end would let outside text run on into ours."""
    long = "y" * 9_000
    asked = AssistantMessage(
        content="", tool_calls=(call("read", {}, id="b"), call("read", {}, id="c"))
    )
    messages = [
        UserMessage(content=long),
        AssistantMessage(content="", tool_calls=(call("read", {}, id="a"),)),
        ToolMessage(tool_call_id="a", content=long),
        asked,
        ToolMessage(tool_call_id="b", content="short"),
        ToolMessage(tool_call_id="c", content=mark(long, "read")),
    ]
    cut = cut_last_results(messages)
    assert cut is not None and cut[:5] == messages[:5]
    last = cut[5]
    assert isinstance(last, ToolMessage)
    assert last.content.startswith('<tool_output tool="read"') and last.content.endswith(MARK_CLOSE)
    assert re.search(r"\[7,\d\d\d characters of this result are left out here", last.content)
    assert cut_last_results(messages[:5]) is None  # nothing long at the end
    assert cut_last_results(messages[:1]) is None


# ---- 3. The turns are small, or the summary is no use ---------------------------------------------


@pytest.mark.proof(FEWER_TURNS)
@pytest.mark.parametrize("refused", [True, False], ids=["its server refused", "it had this limit"])
@pytest.mark.parametrize(
    ("window", "tokens"),
    [(32_000, 100), (32_000, 500), (32_000, 1_000), (131_072, 300), (131_072, 1_000)],
)
async def test_a_full_run_with_small_turns_goes_on(window: int, tokens: int, refused: bool):
    """CTX-R7: the two turns that the default settings keep were smaller than the summary itself, so the call for it did not fit, and no shorter one was tried. The way out that the README names ended in a ValueError."""
    desk = Desk(page=tokens * 4)
    server = Server(pages=5_000, window=window)
    options: dict[str, Any] = {"max_output_tokens": 4_000, "max_turns": 5_000}
    options["max_context_tokens"] = None if refused else window
    full = await desk.run(server, "Mail ann, then read.", **options)
    assert full.stop_reason is StopReason.CONTEXT_FULL and server.refused == refused

    server.pages = server.turn + 30  # and on it goes for a while
    options.update(max_context_tokens=window, compaction=Compaction())
    room = RunLimits(max_context_tokens=window)
    result = await desk.run(server, raise_limits=room, **options)
    assert result.answer == "All read." and len(desk.mails) == 1
    assert server.refused == refused
    first, *later = [e for e in result.events if isinstance(e, CompactionRequested)]
    assert full.turns - 12_000 // tokens < first.through_turn < full.turns  # as many as fit
    assert len(result.compactions) == 1 + len(later) <= 1 + 30 * tokens // 10_000


@pytest.mark.proof(FEWER_TURNS)
async def test_the_longest_summary_call_that_fits_is_found_in_a_few_steps():
    """Each step builds a request, so a run of thousands of turns cannot try them one by one. Turns up to the last one that carries signed reasoning are never left behind a summary."""
    desk, server = Desk(page=100), Server(pages=80)
    result = await desk.run(server, "Mail ann, then read.", max_turns=99)
    events = [e for e in result.events if not isinstance(e, RunFinished)]
    signed = ProviderState(dialect="anthropic-messages", data="{}")

    def longest(room: int, signs: int = 0) -> tuple[int | None, int]:
        """What is asked for when a call for over ``room`` turns does not fit, and in how many
        steps, when turn ``signs`` carries reasoning."""
        log = [
            e.model_copy(
                update={"message": e.message.model_copy(update={"provider_state": signed})}
            )
            if isinstance(e, ModelResponded) and e.turn == signs
            else e
            for e in events
        ]
        asked: list[int] = []

        def ask(through: int, cut: bool, most: int) -> Compact | None:
            asked.append(through)
            return Compact(through, most) if through <= room else None

        found = next_compaction(
            SETTINGS,
            RunState.from_events(log),
            summary_tokens=20,
            fires=lambda: False,
            ask=ask,
            too_long=True,
            refused=False,
        )
        return (found.through if isinstance(found, Compact) else None), len(asked)

    for room in (20, 47, 60, 78):
        assert longest(room)[0] == room
        assert longest(room)[1] < 12
    assert longest(50, signs=40)[0] == 50
    assert longest(40, signs=40)[0] == 40  # the summary may end with that turn itself
    assert longest(39, signs=40)[0] is None
    turns = result.turns
    assert longest(turns - 1, signs=turns - 1)[0] == turns - 1
    assert longest(turns - 1, signs=turns)[0] is None


@pytest.mark.proof(FEWER_TURNS)
@pytest.mark.parametrize("page", [31, 32])
async def test_a_summary_may_end_with_the_last_turn_that_carries_signed_reasoning(page: int):
    """A long page came right after that turn, so the longest summary call that fits ended with it. It was never asked about, and the run ended full."""

    class SignsOnce(Server):
        async def complete(self, request: ModelRequest) -> ModelResponse:
            self.signs = self.turn + 1 == page
            return await super().complete(request)

    @tool(max_output_chars=200_000)
    def read(page: int) -> str:
        """Read a page."""
        return f"page {page} starts here. " + "plain words " * (1_000 if page == long else 233)

    long = page + 1
    desk, server = Desk(), SignsOnce(pages=70, window=32_000)
    desk.tools = [desk.tools[0], read]
    options = {"compaction": Compaction(trigger=1.0), "max_output_tokens": None, "max_turns": 99}
    result = await desk.run(server, "Mail ann, then read.", max_context_tokens=32_000, **options)
    assert result.answer == "All read." and len(desk.mails) == 1
    assert result.compactions[0].through_turn == page
    behind = next(i for i, r in enumerate(server.requests) if r.messages[-1] == ASKS) + 1
    replies = [m for m in server.requests[behind].messages if isinstance(m, AssistantMessage)]
    assert replies and all(m.provider_state is None for m in replies)


CALLED = calls(call("mail", {"to": "bob"}, id="x"), text="Page 2 is read.")
CUT = reply("Ann has", finish_reason="length")
USELESS = {
    "a tool call": CALLED,
    "no text": reply("  "),
    "cut off": CUT,
    "declined": refusal("No."),
    "filtered": reply("Ann", finish_reason="content_filter"),
}
AT_THE_LIMIT = Compaction(trigger=1.0, max_summary_tokens=300)
TIGHT: dict[str, Any] = {"max_context_tokens": WINDOW, "compaction": AT_THE_LIMIT}


class Useless(Server):
    """The first replies to a summary call are these, and then come summaries."""

    def __init__(self, *useless: ModelResponse, **settings: Any) -> None:
        super().__init__(**settings)
        self.useless = list(useless)

    async def complete(self, request: ModelRequest) -> ModelResponse:
        response = await super().complete(request)
        if request.messages[-1] == ASKS and self.useless:
            return self.useless.pop(0).model_copy(update={"usage": response.usage})
        return response


def summary_calls(server: Server) -> list[ModelRequest]:
    return [r for r in server.requests if r.messages[-1] == ASKS]


@pytest.mark.proof(ASKS_AGAIN)
@pytest.mark.parametrize("useless", ["a tool call", "no text", "cut off"])
async def test_a_reply_that_is_no_summary_does_not_end_the_run(useless: str):
    """CTX-R8: at the point where the next request no longer fits, one empty reply ended the run, though a turn has three tries. Each try is a call like any other: in the log, and in the cost."""
    prices = {"fake": Price(input=1.0, output=2.0)}
    desk, server = Desk(), Useless(USELESS[useless])
    options = {**TIGHT, "prices": prices, "budget_usd": 5.0}
    result = await desk.run(server, "Mail ann, then read.", **options)
    assert result.answer == "All read." and len(desk.mails) == 1
    first, second = summary_calls(server)[:2]
    asked, failed, again, came = result.events[
        (at := next(i for i, e in enumerate(result.events) if isinstance(e, CompactionRequested))) :
    ][:4]
    assert isinstance(asked, CompactionRequested) and isinstance(failed, CompactionFailed)
    assert isinstance(again, CompactionRequested) and isinstance(came, ContextCompacted)
    assert asked.turn == again.turn and failed.replied and at > 0
    assert result.cost_usd == pytest.approx(
        sum((len(render(r)) // 4 + 2 * 20) / 1e6 for r in server.requests)
    )
    # A cut-off summary gets more room, and a model that called a tool cannot do so again.
    assert (first.max_output_tokens, second.max_output_tokens) == (
        300,
        600 if useless == "cut off" else 300,
    )
    assert second.tool_choice == ("none" if useless == "a tool call" else first.tool_choice)
    replayed = await areplay(desk.agent(server, **options), "r")
    assert replayed.ok, replayed.text()


@pytest.mark.proof(ASKS_AGAIN)
@pytest.mark.parametrize(
    ("useless", "tries"),
    [("a tool call", 3), ("no text", 3), ("cut off", 2), ("declined", 1), ("filtered", 1)],
)
async def test_a_model_that_writes_no_summary_is_asked_a_few_times(useless: str, tries: int):
    """The run ends then, and says why. A summary that was cut off is asked for once more, with twice the room; a model that declined is not pressed. The same raise twice buys the same replies only once."""
    desk, server = Desk(), Useless(*[USELESS[useless]] * 99)
    full = await desk.run(server, "Mail ann, then read.", **TIGHT)
    assert full.stop_reason is StopReason.CONTEXT_FULL
    assert len(summary_calls(server)) == tries
    failed = [e for e in full.events if isinstance(e, CompactionFailed)]
    assert len(failed) == tries and (full.error or "").endswith(failed[-1].error)
    replayed = await areplay(desk.agent(server, **TIGHT), "r")
    assert replayed.ok, replayed.text()

    await desk.run(server, raise_limits=ROOM, **TIGHT)
    assert len(summary_calls(server)) == 2 * tries
    before = await desk.log()
    await desk.run(server, raise_limits=ROOM, **TIGHT)
    assert await desk.log() == before and len(summary_calls(server)) == 2 * tries


async def test_a_summary_that_was_cut_off_is_asked_for_again_when_more_room_does_not_fit():
    """Signed reasoning needs the whole conversation in the call, and that leaves no room for a longer summary. The next one may still be short enough."""
    desk, server = Desk(page=1_200), Useless(CUT, pages=60, signs=True)
    options = {**TIGHT, "max_output_tokens": 1_200, "max_turns": 99}
    result = await desk.run(server, "Mail ann, then read.", **options)
    assert result.answer == "All read.", result.error
    assert [r.max_output_tokens for r in summary_calls(server)][:2] == [300, 300]


class Refuses(Useless):
    """Its first summary is cut off, and after that it answers no summary call for more than
    ``most`` tokens. ``sizes``: what each summary call asked for."""

    def __init__(self, most: int, **settings: Any) -> None:
        super().__init__(CUT, **settings)
        self.most, self.sizes = most, list[int | None]()

    async def complete(self, request: ModelRequest) -> ModelResponse:
        if request.messages[-1] == ASKS:
            self.sizes.append(request.max_output_tokens)
            if len(self.sizes) > 1 and (request.max_output_tokens or 0) > self.most:
                raise ProviderError(f"HTTP 400: at most {self.most} output tokens", status=400)
        return await super().complete(request)


@pytest.mark.proof(ASKS_AGAIN)
async def test_a_size_the_model_may_not_write_does_not_end_the_run():
    """After a summary that was cut off, twice its size was more than the model can write. The server's 400 ended the run, and its error no longer said that a summary had been cut off."""
    desk, server = Desk(page=3_000), Refuses(400, pages=20)
    options = {**TIGHT, "max_output_tokens": 300}
    result = await desk.run(server, "Mail ann, then read.", **options)
    assert result.answer == "All read.", result.error
    assert server.sizes[:3] == [300, 600, 300]
    replayed = await areplay(desk.agent(server, **options), "r")
    assert replayed.ok, replayed.text()


async def test_a_server_that_refuses_for_another_reason_is_asked_once_more_at_most():
    """The log does not say why a call was refused, so the first size is tried again once. The error names both faults, since either may be the one to put right. When the refused call had the first size already, nothing is new to try."""
    desk, server = Desk(page=3_000), Refuses(0, pages=20)
    options = {**TIGHT, "max_output_tokens": 300}
    full = await desk.run(server, "Mail ann, then read.", **options)
    assert full.stop_reason is StopReason.CONTEXT_FULL and server.sizes == [300, 600, 300]
    assert "it was cut off" in (full.error or "") and "HTTP 400" in (full.error or "")
    assert (full.error or "").count("HTTP 400") == 1

    tight = Refuses(0, pages=60, signs=True)  # no room for twice the size
    options = {**TIGHT, "max_output_tokens": 1_200, "max_turns": 99}
    full = await Desk(page=1_200).run(tight, "Mail ann, then read.", **options)
    assert full.stop_reason is StopReason.CONTEXT_FULL and tight.sizes == [300, 300]


@pytest.mark.proof(ASKS_AGAIN)
@pytest.mark.parametrize("useless", ["a tool call", "no text", "cut off"])
async def test_a_crash_between_two_tries_changes_nothing(useless: str):
    """What is asked next is read from the log, so another process asks the same. A log of an earlier version that stops after its one failed try goes on in the same way."""
    whole = Desk()
    server = Useless(USELESS[useless], USELESS[useless])
    done = await whole.run(server, "Mail ann, then read.", **TIGHT)
    records = await whole.log()
    first = next(i for i, r in enumerate(records) if isinstance(r.event, CompactionRequested))
    calls_before = sum(isinstance(r.event, ModelRequested) for r in records[:first])
    for kept in range(first, first + 5):
        desk = Desk()
        desk.journal = MemoryJournal()
        for record in records[:kept]:
            await desk.journal.append("r", record)
        ended = sum(isinstance(r.event, CompactionFailed) for r in records[:kept])
        later = Useless(*[USELESS[useless]] * (2 - ended))
        later.turn = calls_before
        result = await desk.run(later, **TIGHT)
        # A call that the crash cut off is one of the three tries, and has no reply to go by.
        lost = isinstance(records[kept - 1].event, CompactionRequested)
        if done.ok and not lost:
            assert later.requests == server.requests[calls_before + ended :]
        tries = Counter(e.turn for e in result.events if isinstance(e, CompactionRequested))
        assert max(tries.values()) <= 3


async def test_the_log_s_words_for_a_useless_reply_stay_and_a_replay_hears_them_again():
    """What a run tries next follows from these words, so a log written by one version must be read the same by the next. A replay gets a reply that is of no use for the same reason."""
    words = {name: why_unusable(response) for name, response in USELESS.items()}
    assert words == {
        "a tool call": "the reply was not a usable summary: the model asked for a tool call",
        "no text": "the reply was not a usable summary: it has no text",
        "cut off": "the reply was not a usable summary: it was cut off "
        "(Compaction(max_summary_tokens=...) bounds it)",
        "declined": "the reply was not a usable summary: the model declined",
        "filtered": "the reply was not a usable summary: the provider's content filter stopped it",
    }
    for why in words.values():
        assert why is not None
        (step,) = recorded_steps([no_use(why)])
        assert isinstance(step, ModelResponse) and why_unusable(step) == why


def no_use(why: str) -> CompactionFailed:
    return CompactionFailed(
        turn=3,
        error=why,
        status=None,
        retryable=False,
        replied=True,
        lost_attempts=0,
        usage=Usage(input_tokens=1, output_tokens=1),
        cost_usd=0.1,
        model=None,
    )


async def test_a_turn_without_a_summary_counts_once_however_often_it_asked():
    """Three such turns in a row stop the early summaries, so one turn with three tries must not count as three."""
    result = await Desk().run(Server(pages=1), "Mail ann.", max_context_tokens=WINDOW)
    log = [e for e in result.events if not isinstance(e, RunFinished)][:-2]
    turn = RunState.from_events(log).last_turn
    assert turn is not None
    asked = CompactionRequested(
        turn=turn.number + 1, through_turn=1, reserved_usd=None, attempt_id="a"
    )
    failed = no_use("the reply was not a usable summary: it has no text").model_copy(
        update={"turn": turn.number + 1}
    )
    counts = [
        RunState.from_events([*log, *[asked, failed] * tries]).failed_compactions
        for tries in range(4)
    ]
    assert counts == [0, 1, 1, 1]


# ---- 4. The provider's count --------------------------------------------------------------------


class Shelf(Server):
    """Asks for ten pages in every reply: many results, each too short to be cut."""

    async def complete(self, request: ModelRequest) -> ModelResponse:
        response = await super().complete(request)
        asked = [c for c in response.message.tool_calls if c.name == "read"]
        if not asked:
            return response
        ten = [
            call("read", {"page": self.turn * 100 + n}, id=f"p{self.turn}-{n}") for n in range(10)
        ]
        message = response.message.model_copy(update={"tool_calls": ten})
        return response.model_copy(update={"message": message})


@pytest.mark.parametrize("keep_turns", [0, 3])
@pytest.mark.parametrize("window", [20_000, 30_000, 40_000])
async def test_a_newest_turn_too_long_to_summarize_is_kept_and_the_rest_summarized(
    window: int, keep_turns: int
):
    """CTX-S1: ten results of 2,900 characters filled the window in one turn. The whole conversation did not fit into a summary call, no result was long enough to cut, and the run ended full, though a summary of the turns before that one had room."""
    desk = Desk(page=2_900)
    settings = Compaction(max_summary_tokens=1_000, keep_turns=keep_turns)
    limits = {"max_context_tokens": window, "max_output_tokens": 1_000}
    server = Shelf(pages=10, window=window)
    result = await desk.run(server, "Mail ann, then read.", compaction=settings, **limits)
    assert result.answer == "All read." and len(desk.mails) == 1
    assert result.compactions and not server.refused


async def test_a_signed_newest_turn_never_follows_a_summary():
    """The way out of CTX-S1 is not open to it: its reasoning is bound to the turns before it."""
    desk, server = Desk(page=2_900), Shelf(pages=10, window=20_000, signs=True)
    settings = Compaction(max_summary_tokens=1_000)
    limits = {"max_context_tokens": 20_000, "max_output_tokens": 1_000}
    result = await desk.run(server, "Mail ann, then read.", compaction=settings, **limits)
    assert result.stop_reason is StopReason.CONTEXT_FULL
    assert all(c.through_turn == c.turn - 1 for c in result.compactions)


class Counts(FakeLLM):
    """A model whose provider can count, and never answers when it is asked to."""

    async def count_tokens(self, request: ModelRequest) -> int | None:
        await asyncio.sleep(3600)
        return 1


@pytest.mark.parametrize("hook_timeout", [0.05, None], ids=["hook_timeout_s", "its own limit"])
async def test_a_count_that_hangs_does_not_hold_the_run(hook_timeout, monkeypatch, caplog):
    """CTX-N8: a provider of the user's own whose count_tokens never answers held the run, and its lease, for ever. The careful estimate takes over."""
    monkeypatch.setattr(agent_module, "COUNT_TIMEOUT_S", 0.05 if hook_timeout is None else 600.0)
    text = "The quick brown fox jumps. " * 800
    agent = Agent(
        "fake", provider=Counts(reply("ok")), max_context_tokens=20_000, hook_timeout_s=hook_timeout
    )
    with caplog.at_level(logging.WARNING, logger="meshloop.agent"):
        result = await bounded(agent.arun(text))
    assert result.ok
    assert "its size is estimated: no answer in 0.05 s" in caplog.text


async def test_a_timeout_of_the_provider_s_own_is_no_answer_either():
    """Its error is named in the log, and the run goes on."""

    class Late(FakeLLM):
        async def count_tokens(self, request: ModelRequest) -> int | None:
            raise TimeoutError("the counter is busy")

    agent = Agent("fake", provider=Late(reply("ok")), max_context_tokens=20_000)
    assert (await bounded(agent.arun("The quick brown fox jumps. " * 800))).ok


class Router(Server):
    """A router: it answers under the name of the model it picked, and never under the one asked
    for. ``heavy``: how much more ``cerebras/qwen`` counts."""

    def __init__(self, names: tuple[str, ...], heavy: float = 1.0, **settings: Any) -> None:
        super().__init__(**settings)
        self.names, self.heavy = names, heavy

    async def complete(self, request: ModelRequest) -> ModelResponse:
        response = await super().complete(request)
        name = self.names[self.turn % len(self.names)]
        assert response.usage is not None
        if name == "cerebras/qwen":
            more = int(response.usage.input_tokens * self.heavy)
            response = response.model_copy(
                update={"usage": Usage(input_tokens=more, output_tokens=20)}
            )
        return response.model_copy(update={"model": name})


def prompts(result: RunResult) -> list[int]:
    return [
        e.usage.input_tokens for e in result.events if isinstance(e, ModelResponded) and e.usage
    ]


@pytest.mark.parametrize("names", [("groq/llama",), ("groq/llama", "cerebras/qwen")])
async def test_a_router_s_counts_are_used_with_a_margin(names: tuple[str, ...], caplog):
    """CTX-N7: a router answers under another model's name, so its count proves nothing for the next request, and every byte was estimated again: a run with a limit of 100,000 ended at 36,000 tokens. The two last counts, the larger one and a quarter more, are an estimate like the other, and named in the same warning."""
    server = Router(names, pages=60, window=100_000)
    with caplog.at_level(logging.WARNING, logger="meshloop.agent"):
        result = await Desk().run(server, "Mail ann, then read.", max_context_tokens=100_000)
    assert result.stop_reason is StopReason.CONTEXT_FULL and server.refused == 0
    assert 60_000 < prompts(result)[-1] < 80_000  # a quarter is kept for another tokenizer
    assert sum("is sent on an estimate of" in m for m in caplog.messages) == 1


async def test_a_router_s_heavier_model_sets_the_size():
    """Two models take turns, and one makes 1.6 tokens of what is one to the other. The size of the next request is by the heavier one's count, whichever answered last, so the run ends at the same turn."""
    names = ("groq/llama", "cerebras/qwen")
    turns = []
    for order in (names, names[::-1]):
        server = Router(order, heavy=1.6, pages=60, window=1_000_000)
        result = await Desk().run(server, "Mail ann, then read.", max_context_tokens=100_000)
        assert result.stop_reason is StopReason.CONTEXT_FULL
        real = max(len(render(r)) // 4 for r in server.requests)
        assert real * 1.6 < 100_000
        turns.append(result.turns)
    assert turns[0] == turns[1]


async def test_a_router_s_count_that_says_more_than_the_bytes_is_not_used():
    """What a router's model counted is one guess, and the bytes are another. The lower one decides: neither is a bound, and one odd count must not end a run."""
    server = Router(("cerebras/qwen",), heavy=30.0, pages=10, window=100_000)
    result = await Desk(page=2_400).run(server, "Mail ann, then read.", max_context_tokens=20_000)
    assert max(prompts(result)) > 20_000 and result.answer == "All read."


async def test_a_router_s_run_compacts_near_the_limit_too():
    """The call for a summary is measured the same way, or it would not fit by its bytes when the run needs it."""
    server = Router(("groq/llama",), pages=40, window=100_000)
    settings: dict[str, Any] = {"max_context_tokens": 100_000, "compaction": Compaction()}
    result = await Desk().run(server, "Mail ann, then read.", **settings)
    assert result.ok and server.refused == 0
    assert result.compactions and max(prompts(result)) > 55_000
