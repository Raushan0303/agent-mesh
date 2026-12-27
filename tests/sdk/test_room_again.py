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
from collections.abc import Awaitable
from typing import Any, TypeVar

import pytest

from meshloop import (
    Agent,
    LogError,
    MemoryJournal,
    ModelRequested,
    ModelResponded,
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
from meshloop._compaction import cut_last_results, next_compaction
from meshloop.context import DEFAULT_INSTRUCTION, Compaction
from meshloop.events import CompactionFailed, CompactionRequested, ContextCompacted, LimitsRaised
from meshloop.guard import MARK_CLOSE, mark
from meshloop.prompt import render
from meshloop.recovery import _outage_left
from meshloop.state import RunState
from meshloop.testing import FakeLLM, call, calls, reply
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
    "a run that ended context_full goes on with compaction or a larger limit, also when it never "
    "had a limit and its server refused the request, and it repeats nothing"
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
    assert 3_500 < _outage_left(now, 3_600) <= 3_600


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
        ask=lambda through, cut: None,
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
    assert RunState.from_events(events[: came - 1]).failed_summary is not None
    assert RunState.from_events(events[: came + 1]).failed_summary is None

    broken = Summaries(broken=True)
    early = Compaction(trigger=0.3, max_summary_tokens=300)
    late = await Desk().run(broken, "Read.", max_context_tokens=WINDOW, compaction=early)
    failed = next(i for i, e in enumerate(late.events) if isinstance(e, CompactionFailed))
    answered = next(
        i for i, e in enumerate(late.events) if i > failed and isinstance(e, ModelResponded)
    )
    assert RunState.from_events(late.events[: failed + 1]).failed_summary is not None
    assert RunState.from_events(late.events[: answered + 1]).failed_summary is None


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

    def ask(through: int, cut: bool) -> None:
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


# ---- 3. The provider's count --------------------------------------------------------------------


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
