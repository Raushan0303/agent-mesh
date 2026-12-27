"""The loop and context shapes of ADR 0009, through the agent: side effects one at a time, a
forced tool choice that lets go, the context limit, and long tool results kept in the log.

Each section is one promise. FakeLLM plays the model; nothing here uses a network. The parts
these steps are built from (the token estimate, the preview, the pages) are tested alone in
test_context.py, and the golden logs these shapes write in test_journal_events.py.
"""

from __future__ import annotations

import asyncio
import re
from collections.abc import Awaitable
from typing import Any, TypeVar

import pytest

import meshloop.agent
from meshloop import (
    Agent,
    ConfigError,
    Hooks,
    LogError,
    MemoryJournal,
    ModelRequested,
    NamedToolChoice,
    OutcomeUnknown,
    Price,
    Record,
    RunResult,
    StopReason,
    ToolFinished,
    ToolStarted,
    Usage,
    tool,
)
from meshloop.context import careful_tokens, estimate_tokens, handle_for, preview
from meshloop.events import ToolOutputStored
from meshloop.prompt import render
from meshloop.state import RunState
from meshloop.testing import FakeLLM, call, calls, reply
from meshloop.tools import NothingDone, Tool

pytestmark = pytest.mark.asyncio

T = TypeVar("T")

ONE_AT_A_TIME = (
    "the side effects of one reply run one at a time, in the order asked, and none starts "
    "after one whose outcome is unknown"
)
CONTEXT_LIMIT = (
    "a request is sent only when it and the room for its reply fit max_context_tokens: by one "
    "token per byte, by the provider's count, or by a careful estimate that a warning names"
)
STORED = (
    "a tool result stored whole in the log is read back exactly, and a crash after it is "
    "stored never runs the tool again"
)


async def bounded(awaitable: Awaitable[T], seconds: float = 5.0) -> T:
    async with asyncio.timeout(seconds):
        return await awaitable


# ---- 1. One side effect at a time within a reply (HN5, T-5, L-C18a) ---------------------------


class Desk:
    """Tools that write down when each call starts and ends."""

    def __init__(self) -> None:
        self.seen: list[str] = []

    async def _work(self, name: str) -> str:
        self.seen.append(f"{name} starts")
        await asyncio.sleep(0.01)
        self.seen.append(f"{name} ends")
        return "ok"

    def tools(self) -> list[Tool]:
        @tool(side_effect=True)
        async def pay(to: str) -> str:
            """Pay someone."""
            return await self._work(f"pay {to}")

        @tool
        async def look(at: str) -> str:
            """Look at something."""
            return await self._work(f"look {at}")

        return [pay, look]


_TO = {"pay": {"to": "y"}, "look": {"at": "a"}}  # arguments for each of Desk's tools


@pytest.mark.proof(ONE_AT_A_TIME)
async def test_the_side_effects_of_one_reply_run_one_at_a_time_in_the_order_asked():
    """HN5, T-5: two side effects of one reply overlapped, so a refund could reach the bank before the charge it undoes. Now each starts once the one before it has ended, in the order the model wrote them. Read-only calls next to each other still run together, and stay on their side of a side effect: a balance read after a payment sees it."""
    desk = Desk()
    asked = [
        call("look", {"at": "a"}),
        call("look", {"at": "b"}),
        call("pay", {"to": "x"}),
        call("pay", {"to": "y"}),
        call("look", {"at": "c"}),
    ]
    agent = Agent("fake", provider=FakeLLM(calls(*asked), reply("done")), tools=desk.tools())
    result = await bounded(agent.arun("go"))

    assert result.ok
    assert desk.seen == [
        *("look a starts", "look b starts", "look a ends", "look b ends"),
        *("pay x starts", "pay x ends"),
        *("pay y starts", "pay y ends"),
        *("look c starts", "look c ends"),
    ]


async def test_an_agent_may_ask_for_every_call_of_a_reply_at_once():
    """HN5: ten slow, unrelated side effects may be worth running together, so it is a setting: sequential_side_effects=False runs every call of a reply at the same time, as before."""
    desk = Desk()
    asked = calls(call("pay", {"to": "x"}), call("pay", {"to": "y"}))
    agent = Agent(
        "fake",
        provider=FakeLLM(asked, reply("done")),
        tools=desk.tools(),
        sequential_side_effects=False,
    )
    assert (await bounded(agent.arun("go"))).ok
    assert desk.seen[:2] == ["pay x starts", "pay y starts"]


@pytest.mark.proof(ONE_AT_A_TIME)
async def test_an_unknown_outcome_stops_the_side_effects_after_it():
    """HN5: when nobody knows whether the charge went through, the refund after it must not go out: it waits, unstarted, until a person says what the charge did, and then runs once."""
    ran: list[str] = []

    @tool(side_effect=True)
    def charge() -> str:
        """Charge the card."""
        ran.append("charge")
        raise OutcomeUnknown("the connection dropped after the request was sent")

    @tool(side_effect=True)
    def refund() -> str:
        """Refund the card."""
        ran.append("refund")
        return "refunded"

    llm = FakeLLM(calls(call("charge", id="c1"), call("refund", id="c2")), reply("done"))
    agent = Agent("fake", provider=llm, tools=[charge, refund])
    paused = await bounded(agent.arun("go", run_id="r"))

    assert paused.stop_reason is StopReason.OUTCOME_UNKNOWN and ran == ["charge"]
    assert [e.call_id for e in paused.events if isinstance(e, ToolStarted)] == ["c1"]

    done = await bounded(agent.arun(run_id="r", outcomes={"c1": "Charged: ch_1."}))
    assert done.ok and ran == ["charge", "refund"]


async def test_a_known_failure_does_not_stop_the_calls_after_it():
    """HN5: a tool that says it failed settled its call, so the ones after it run, and the model reads every result."""
    ran: list[str] = []

    @tool(side_effect=True)
    def step(n: int) -> str:
        """One step."""
        ran.append(str(n))
        if n == 1:
            raise NothingDone("no such account")
        return "ok"

    asked = calls(call("step", {"n": 1}), call("step", {"n": 2}))
    agent = Agent("fake", provider=FakeLLM(asked, reply("done")), tools=[step])
    result = await bounded(agent.arun("go"))
    errors = [e.error for e in result.events if isinstance(e, ToolFinished)]
    assert result.ok and ran == ["1", "2"] and errors == ["exception", None]


@pytest.mark.parametrize("later", ["pay", "look"])
async def test_a_cancel_keeps_the_calls_after_the_running_one_from_starting(later: str):
    """HN5: run one at a time, the side effects of a reply went on starting for as long as they took after a person had pressed stop: a whole reply is one step, and a cancel was read only between steps. The call that is running ends and keeps its result; nothing after it starts, and the run ends cancelled."""
    desk, stop = Desk(), asyncio.Event()

    @tool(side_effect=True)
    async def first() -> str:
        """The call that is running when the cancel comes."""
        stop.set()
        await asyncio.sleep(0.01)
        return "sent"

    asked = calls(
        call("first", id="c1"), call(later, _TO[later], id="c2"), call("pay", {"to": "z"}, id="c3")
    )
    agent = Agent("fake", provider=FakeLLM(asked), tools=[first, *desk.tools()])
    result = await bounded(agent.arun("go", cancel=stop))

    assert result.stop_reason is StopReason.CANCELLED and result.finished
    assert desk.seen == []
    assert [e.call_id for e in result.events if isinstance(e, ToolStarted)] == ["c1"]
    ended = [(e.call_id, e.output) for e in result.events if isinstance(e, ToolFinished)]
    assert ended == [("c1", "sent")]


@pytest.mark.parametrize("in_turn", [True, False])
@pytest.mark.parametrize("blocks", [True, False])
@pytest.mark.parametrize("first", ["pay", "look"])
async def test_a_cancel_while_the_hooks_are_asked_keeps_the_first_call_from_starting(
    first: str, blocks: bool, in_turn: bool
):
    """HN5: a before_tool hook that asks a policy service or a person can take minutes. A cancel that came meanwhile was read only after the first call had run. Now nothing starts, whether or not the step has recorded a blocked call, and a step that recorded nothing is no internal error: the run ends cancelled."""
    desk, stop = Desk(), asyncio.Event()

    class Slow(Hooks):
        async def before_tool(self, call: Any, ctx: Any) -> str | None:
            if call.id != "c1":
                return None
            stop.set()
            await asyncio.sleep(0)
            return "not allowed" if blocks else None

    asked = calls(
        call("look", {"at": "x"}, id="c1"),
        call(first, _TO[first], id="c2"),
        call("pay", {"to": "z"}, id="c3"),
    )
    agent = Agent(
        "fake",
        provider=FakeLLM(asked),
        tools=desk.tools(),
        hooks=[Slow()],
        sequential_side_effects=in_turn,
    )
    result = await bounded(agent.arun("go", cancel=stop))

    assert result.stop_reason is StopReason.CANCELLED and result.error is None
    assert desk.seen == [] and not [e for e in result.events if isinstance(e, ToolStarted)]
    ended = [(e.call_id, e.error) for e in result.events if isinstance(e, ToolFinished)]
    assert ended == ([("c1", "blocked")] if blocks else [])


async def test_a_cancel_during_the_wait_before_a_retry_keeps_the_call_from_starting_again(
    monkeypatch: pytest.MonkeyPatch,
):
    """HN5: a cut-off idempotent call waits up to 30 s before it is tried again. A cancel that comes during that wait keeps it from starting: a person says what the first attempt did, as when the cancel comes before the wait, and then the run ends cancelled."""
    stop = asyncio.Event()

    async def cancelled_meanwhile(_seconds: float) -> None:
        stop.set()

    monkeypatch.setattr(meshloop.agent, "_sleep", cancelled_meanwhile)

    @tool(side_effect=True, idempotent=True, timeout_s=0.01)
    async def charge() -> str:
        """Charge the card."""
        await asyncio.Event().wait()
        return "charged"

    agent = Agent("fake", provider=FakeLLM(calls(call("charge", id="c1"))), tools=[charge])
    paused = await bounded(agent.arun("go", run_id="r", cancel=stop))
    assert paused.stop_reason is StopReason.OUTCOME_UNKNOWN
    assert len([e for e in paused.events if isinstance(e, ToolStarted)]) == 1

    done = await bounded(agent.arun(run_id="r", outcomes={"c1": "Charged: ch_1."}))
    assert done.stop_reason is StopReason.CANCELLED


async def test_every_hook_answers_before_the_first_call_starts():
    """HN5: running calls in turn does not change when hooks are asked: before_tool still sees the whole reply before anything runs, so a hook that raises leaves no side effect done."""
    seen: list[str] = []

    class Watch(Hooks):
        def before_tool(self, call: Any, ctx: Any) -> str | None:
            seen.append(f"asked {call.id}")
            return None

    @tool(side_effect=True)
    def step(n: int) -> str:
        """One step."""
        seen.append(f"ran c{n}")
        return "ok"

    asked = calls(call("step", {"n": 1}, id="c1"), call("step", {"n": 2}, id="c2"))
    agent = Agent("fake", provider=FakeLLM(asked, reply("done")), tools=[step], hooks=[Watch()])
    assert (await bounded(agent.arun("go"))).ok
    assert seen == ["asked c1", "asked c2", "ran c1", "ran c2"]


# ---- 2. A forced tool choice lets go after the first tool turn (HN6, L-C18a) ------------------


@tool
def look(q: str) -> str:
    """Look something up."""
    return f"found {q}"


@pytest.mark.parametrize("forced", ["required", NamedToolChoice(name="look")], ids=str)
async def test_a_forced_choice_becomes_auto_once_a_tool_was_called(forced: Any):
    """HN6: tool_choice="required" was sent on every call, so the model could never answer: the run called tools until max_turns, ten paid calls for nothing. It is now forced until the first reply that calls a tool, then "auto". The settings line changes once, which is one honest prefix break."""
    llm = FakeLLM(
        calls(call("look", {"q": "a"})), calls(call("look", {"q": "b"})), reply("It is b.")
    )
    result = await bounded(Agent("fake", provider=llm, tools=[look], tool_choice=forced).arun("?"))

    assert result.answer == "It is b."
    assert [request.tool_choice for request in llm.requests] == [forced, "auto", "auto"]
    assert result.events[0].reset_tool_choice is True
    assert result.prefix_breaks == 1


@pytest.mark.parametrize("choice", [None, "auto", "none"])
async def test_a_choice_that_forces_nothing_is_sent_as_it_is(choice: Any):
    """HN6: only a forced choice traps a run. Any other is sent unchanged on every call, the log records no reset, and the cache prefix never breaks."""
    llm = FakeLLM(calls(call("look", {"q": "a"})), reply("done"))
    result = await bounded(Agent("fake", provider=llm, tools=[look], tool_choice=choice).arun("?"))
    assert [request.tool_choice for request in llm.requests] == [choice, choice]
    assert result.events[0].reset_tool_choice is False and result.prefix_breaks == 0


async def test_the_log_decides_whether_a_run_resets_its_forced_choice():
    """HN6: the rule belongs to the run, not to the agent that happens to continue it: a run started without the reset (every run logged before it existed) keeps its forced choice under an agent that has it, and the other way round, so a resume sends what the run would have sent. The fingerprint does not hold the setting, so neither resume is refused."""

    class Stop(BaseException):
        pass

    def crash(request: Any) -> Any:
        raise Stop

    async def second_choice(first: bool, later: bool) -> Any:
        journal = MemoryJournal()

        def agent(llm: FakeLLM, reset: bool) -> Agent:
            return Agent(
                "fake",
                provider=llm,
                tools=[look],
                tool_choice="required",
                reset_tool_choice=reset,
                journal=journal,
            )

        with pytest.raises(Stop):
            await agent(FakeLLM(calls(call("look", {"q": "a"})), crash), first).arun(
                "?", run_id="r"
            )
        llm = FakeLLM(reply("done"))
        result = await agent(llm, later).arun(run_id="r")
        assert result.ok
        return llm.requests[0].tool_choice, result.prefix_breaks

    assert await bounded(second_choice(first=False, later=True)) == ("required", 0)
    # The one honest break is still counted when a crash falls right before it.
    assert await bounded(second_choice(first=True, later=False)) == ("auto", 1)


# ---- 3. The context limit (HN7, CTX-1, CTX-5, L-C10) ------------------------------------------


@tool
def read(name: str) -> str:
    """Read a file."""
    return "x" * 5_000


@pytest.mark.proof(CONTEXT_LIMIT)
async def test_a_run_stops_before_a_request_that_could_be_too_long_is_sent():
    """L-C10: with no limit, a conversation grew until the provider refused it with a 400, and the run ended with a generic error. With max_context_tokens, the agent works out the most the next request can hold and ends the run with context_full: the provider never sees it, no request is recorded, and the error names both numbers."""
    llm = FakeLLM(calls(call("read", {"name": "a"})), reply("never sent"))
    agent = Agent("fake", provider=llm, tools=[read], max_context_tokens=6_000)
    result = await bounded(agent.arun("Read a."))

    assert result.stop_reason is StopReason.CONTEXT_FULL and result.finished and not result.paused
    assert len(llm.requests) == 1
    assert sum(isinstance(e, ModelRequested) for e in result.events) == 1
    found = re.fullmatch(
        r"the next request could hold up to ([\d,]+) tokens, which is over "
        r"max_context_tokens=6,000, so it was not sent",
        result.error or "",
    )
    assert found is not None, result.error
    assert int(found[1].replace(",", "")) > 6_000


@pytest.mark.proof(CONTEXT_LIMIT)
async def test_the_limit_is_the_last_size_that_is_still_sent():
    """L-C10: a request that can hold exactly max_context_tokens is sent, and one token less of limit stops the run. A limit is the most allowed, not the first refused. The input is digits, which the careful estimate counts as the bound does, so nothing but the bound decides."""

    async def run(limit: int | None) -> Any:
        llm = FakeLLM(reply("done"))
        agent = Agent("fake", provider=llm, max_context_tokens=limit)
        return await bounded(agent.arun("7" * 900)), llm

    _, llm = await run(None)
    size = careful_tokens(llm.requests[0])
    at_the_limit, _ = await run(size)
    below, unasked = await run(size - 1)
    assert at_the_limit.stop_reason is StopReason.ANSWER
    assert below.stop_reason is StopReason.CONTEXT_FULL and unasked.requests == []


async def test_the_limit_counts_from_the_provider_s_own_count():
    """L-C10: one token per byte is about four times the real size of English, so counting the whole conversation that way would stop a run at a quarter of its limit. The part the provider has counted counts as it said; only what is new is bounded by its bytes."""
    llm = FakeLLM(
        calls(call("read", {"name": "a"}), usage=Usage(input_tokens=100)),
        calls(call("read", {"name": "b"}), usage=Usage(input_tokens=1_500)),
        reply("done"),
    )
    agent = Agent("fake", provider=llm, tools=[read], max_context_tokens=9_500)
    result = await bounded(agent.arun("Read both."))
    assert result.ok and len(llm.requests) == 3
    assert estimate_tokens(llm.requests[-1]).most > 9_500  # by its bytes alone it was over


async def test_what_the_provider_has_counted_is_not_rendered_again_to_be_measured(
    monkeypatch: pytest.MonkeyPatch,
):
    """L-C10, L-C16: the size of the next request was worked out by rendering the whole conversation twice, once for the limit and once more for the reservation, so every call of a long run cost five renders where it needs one. Once the provider has counted a request, only what was added is measured."""
    whole: list[int] = []

    def counted(request: Any) -> bytes:
        whole.append(len(request.messages))
        return render(request)

    monkeypatch.setattr("meshloop.context.render", counted)
    turns = 4
    script = [
        calls(call("read", {"name": str(n)}), usage=Usage(input_tokens=1_000 * n))
        for n in range(1, turns + 1)
    ]
    agent = Agent(
        "fake",
        provider=FakeLLM(*script, reply("done")),
        tools=[read],
        max_context_tokens=1_000_000,
        max_output_tokens=10,
        prices={"fake": Price(input=1.0, output=1.0)},
    )
    assert (await bounded(agent.arun("Read them."))).ok
    assert set(whole) == {1}  # only the first request, which nobody had counted yet


async def test_another_model_s_count_does_not_bound_the_next_request():
    """L-C10: a router let another model answer, and its tokenizer counted 10 tokens. That says nothing about how this model counts the same text, so the whole request is bounded by its bytes."""
    llm = FakeLLM(
        calls(call("read", {"name": "a"}), usage=Usage(input_tokens=10), model="another-model"),
        reply("done"),
    )
    long = "y" * 5_000
    agent = Agent("fake", provider=llm, tools=[read], max_context_tokens=9_500)
    result = await bounded(agent.arun(long))
    assert result.stop_reason is StopReason.CONTEXT_FULL and len(llm.requests) == 1


@pytest.mark.parametrize(
    ("started", "later", "ends"),
    [
        pytest.param(3_000, None, StopReason.CONTEXT_FULL, id="no limit cannot loosen it"),
        pytest.param(3_000, 50_000, StopReason.CONTEXT_FULL, id="a larger one cannot either"),
        pytest.param(50_000, 3_000, StopReason.CONTEXT_FULL, id="a smaller one tightens it"),
        pytest.param(None, 3_000, StopReason.CONTEXT_FULL, id="an old log takes the agent's"),
        pytest.param(50_000, None, StopReason.ANSWER, id="within the limit it goes on"),
    ],
)
async def test_a_resume_runs_under_the_stricter_context_limit(
    started: int | None, later: int | None, ends: StopReason
):
    """L-C10: the limit is recorded with the run's other limits, so a resume can tighten it and never loosen it. A run logged before the limit existed holds none, and the resuming agent's own applies."""

    class Crash(BaseException):
        pass

    def crash_after_the_tool(run_id: str, record: Record) -> None:
        if isinstance(record.event, ToolFinished):
            raise Crash

    journal = MemoryJournal()
    asked = calls(call("look", {"q": "z" * 4_000}))  # the next request holds over 4,000 bytes
    first = Agent(
        "fake",
        provider=FakeLLM(asked),
        tools=[look],
        journal=journal,
        max_context_tokens=started,
        on_event=crash_after_the_tool,
    )
    with pytest.raises(Crash):
        await bounded(first.arun("?", run_id="r"))
    second = Agent(
        "fake",
        provider=FakeLLM(reply("done")),
        tools=[look],
        journal=journal,
        max_context_tokens=later,
    )
    assert (await bounded(second.arun(run_id="r"))).stop_reason is ends


async def test_a_reply_that_filled_the_model_s_window_is_not_called_an_output_limit():
    """CTX-5: Claude stops with model_context_window_exceeded when the conversation fills its window. The run ended max_tokens, "cut off by the output-token limit", and the advice that goes with that (raise max_output_tokens) makes it worse. It now ends context_full, keeps the text that was written, and says what to do. The output-token limit still ends a run with max_tokens."""
    window = FakeLLM(reply("Half an ans", finish_reason="context_window"))
    result = await bounded(Agent("fake", provider=window).arun("?"))
    assert (result.stop_reason, result.answer) == (StopReason.CONTEXT_FULL, "Half an ans")
    assert "context window" in (result.error or "")
    assert "output-token limit" not in (result.error or "")

    limit = FakeLLM(reply("Half an ans", finish_reason="length"))
    result = await bounded(Agent("fake", provider=limit).arun("?"))
    assert (result.stop_reason, result.answer) == (StopReason.MAX_TOKENS, "Half an ans")
    assert result.error == "the reply was cut off by the output-token limit"


async def test_a_reply_cut_by_the_window_runs_its_whole_calls_and_then_the_run_ends():
    """CTX-5: when the window fills in the middle of a tool call, that call may be incomplete and never runs, as at the output-token limit; the calls before it were whole and run. The next request would hold all of that reply and more, so it is not sent: the run ends context_full with no max_context_tokens set."""
    ran: list[str] = []

    @tool(side_effect=True)
    def note(text: str) -> str:
        """Write a note."""
        ran.append(text)
        return "ok"

    asked = [call("note", {"text": "a"}), call("note", {"text": "b"})]
    llm = FakeLLM(calls(*asked, finish_reason="context_window"))
    result = await bounded(Agent("fake", provider=llm, tools=[note]).arun("?"))

    assert ran == ["a"] and len(llm.requests) == 1
    assert result.stop_reason is StopReason.CONTEXT_FULL
    cut = [e for e in result.events if isinstance(e, ToolFinished) and e.error is not None]
    assert [(e.call_id, e.error) for e in cut] == [(asked[1].id, "bad_arguments")]
    assert "context window" in cut[0].output and "output-token" not in cut[0].output


# ---- 4. Long tool results are kept whole in the log (CTX-3, L-C11) ----------------------------

LONG = "".join(f"line {n}: the value is {n * 7919 % 1000}\n" for n in range(2_000))
OVER = 3_000  # the offload_over_chars these tests use


@tool
def report() -> str:
    """Read the report."""
    return LONG


def offloading(llm: FakeLLM, **settings: Any) -> Agent:
    options: dict[str, Any] = {"tools": [report], "offload_over_chars": OVER, **settings}
    return Agent("fake", provider=llm, **options)


def stored_in(result: RunResult) -> list[ToolOutputStored]:
    return [e for e in result.events if isinstance(e, ToolOutputStored)]


def outputs_of(result: RunResult, name: str) -> list[ToolFinished]:
    return [e for e in result.events if isinstance(e, ToolFinished) and e.name == name]


async def test_a_long_result_is_kept_whole_and_the_model_reads_a_preview():
    """L-C11: a result over 20,000 characters was cut and the rest lost, and one under it was sent again whole on every later call. With offload_over_chars, the whole text is written to the log just before the call's result, and the model reads its start, its end and a handle."""
    assert len(LONG) > 50_000
    llm = FakeLLM(calls(call("report", id="c1")), reply("done"))
    result = await bounded(offloading(llm).arun("?", run_id="r"))

    (stored,), (finished,) = stored_in(result), outputs_of(result, "report")
    assert (stored.text, stored.handle) == (LONG, handle_for("r", "c1"))
    assert finished.output == preview(LONG, stored.handle) and finished.error is None
    assert finished.duration_ms == stored.duration_ms
    assert result.events.index(finished) == result.events.index(stored) + 1
    assert llm.requests[1].messages[-1].content == finished.output
    assert result.prefix_breaks == 0


@pytest.mark.proof(STORED)
async def test_the_model_pages_the_whole_text_back_through_read_result():
    """L-C11: the preview names read_result, a tool the agent adds from the first call on. Following each page's [next: ...] line from offset 0 gives back every character, in order; a page is never stored again; and every request of the run holds the same tools."""
    pages: list[str] = []
    next_line = re.compile(r'\n\[next: read_result\("(r-[0-9a-f]{12})", offset=(\d+)\)\]\Z')

    def follow(request: Any) -> Any:
        shown = request.messages[-1].content
        found = next_line.search(shown)
        pages.append(next_line.sub("", shown))
        if found is None:
            return reply("read it all")
        return calls(call("read_result", {"handle": found[1], "offset": int(found[2])}))

    first = calls(call("read_result", {"handle": handle_for("r", "c1")}))
    llm = FakeLLM(calls(call("report", id="c1")), first, *[follow] * 8)
    result = await bounded(offloading(llm, max_turns=20).arun("?", run_id="r"))

    assert result.ok and "".join(pages) == LONG
    assert [len(p) for p in pages[:-1]] == [8_000] * (len(pages) - 1)
    assert len(stored_in(result)) == 1
    names = [[schema.name for schema in request.tools] for request in llm.requests]
    assert names == [["read_result", "report"]] * len(llm.requests)
    assert result.prefix_breaks == 0


@pytest.mark.parametrize(
    ("arguments", "says"),
    [
        ({"handle": "r-000000000000"}, "Handles of this run: r-"),
        ({"handle": "$", "offset": 10**9}, "[nothing at offset 1000000000: this result has"),
        ({"handle": "$", "offset": -1}, "Error (bad_arguments)"),
        ({"handle": "$", "limit": 8_001}, "Error (bad_arguments)"),
        ({"handle": "$", "limit": 0}, "Error (bad_arguments)"),
        ({"offset": 0}, "Error (bad_arguments)"),
        ({"handle": "$", "page": 2}, "Error (bad_arguments)"),
        ("{not json", "Error (bad_arguments)"),
    ],
    ids=str,
)
async def test_a_read_that_cannot_be_served_says_why(arguments: Any, says: str):
    """L-C11: a wrong handle, a place past the end or arguments outside the schema get a result the model can act on, and the run goes on."""
    if isinstance(arguments, dict) and arguments.get("handle") == "$":
        arguments = {**arguments, "handle": handle_for("r", "c1")}
    asked = calls(call("read_result", arguments))
    llm = FakeLLM(calls(call("report", id="c1")), asked, reply("done"))
    result = await bounded(offloading(llm).arun("?", run_id="r"))
    (read_back,) = outputs_of(result, "read_result")
    assert result.ok and says in read_back.output


@pytest.mark.proof(STORED)
async def test_a_crash_between_the_stored_output_and_its_result_never_runs_the_tool_again():
    """L-C11: the tool returned once its output is stored, so a crash right after leaves nothing unknown. The resume writes the result from the log: a side effect is not asked about, nothing runs twice, on_tool_result is not asked again, and after_tool sees the result, with the attempt that ran."""

    class Crash(BaseException):
        pass

    ran: list[str] = []
    seen: list[str] = []

    @tool(side_effect=True)
    def export() -> str:
        """Export everything."""
        ran.append("export")
        return LONG

    class Watch(Hooks):
        def on_tool_result(self, call: Any, outcome: Any, ctx: Any) -> str | None:
            seen.append("on_tool_result")
            return None

        def after_tool(self, call: Any, result: ToolFinished, ctx: Any) -> None:
            seen.append(f"after_tool {call.id} attempt {ctx.attempt}")

    def crash_once_stored(run_id: str, record: Record) -> None:
        if isinstance(record.event, ToolOutputStored):
            raise Crash

    journal = MemoryJournal()
    settings: dict[str, Any] = {"tools": [export], "journal": journal, "hooks": [Watch()]}
    first = offloading(
        FakeLLM(calls(call("export", id="c1"))), **settings, on_event=crash_once_stored
    )
    with pytest.raises(Crash):
        await bounded(first.arun("?", run_id="r"))
    second = offloading(FakeLLM(reply("done")), **settings)
    between = await bounded(second.aget("r"))
    assert between is not None and between.unknown_outcomes == ()
    result = await bounded(second.arun(run_id="r"))

    assert result.ok and ran == ["export"]
    (stored,), (finished,) = stored_in(result), outputs_of(result, "export")
    assert (finished.output, finished.duration_ms) == (
        preview(LONG, stored.handle),
        stored.duration_ms,
    )
    assert seen == ["on_tool_result", "after_tool c1 attempt 1"]


async def test_a_hook_sees_the_whole_text_before_any_of_it_is_stored():
    """L-C11: a hook that takes a secret out must see all of a result that is kept whole, or the secret would come back on a later page. It is shown the whole text, and what it returns is what is stored and previewed."""
    secret = "sk-hunter2"

    @tool
    def dump() -> str:
        """Dump the settings."""
        return LONG + secret

    class Redact(Hooks):
        def on_tool_result(self, call: Any, outcome: Any, ctx: Any) -> str:
            return outcome.output.replace(secret, "[secret]")

    llm = FakeLLM(calls(call("dump")), reply("done"))
    result = await bounded(offloading(llm, tools=[dump], hooks=[Redact()]).arun("?"))
    assert stored_in(result)[0].text == LONG + "[secret]"
    assert all(secret not in str(event) for event in result.events)


async def test_which_results_are_stored():
    """L-C11: a result is stored when it is longer than offload_over_chars, or than the tool's own max_output_chars (it would have been cut). One at the limit, an error (even one a hook made long), and the result of a tool that keeps its results shorter than a preview are not; with the setting off nothing is, and a long result is cut as before."""

    async def stored(length: int, cap: int = 20_000, over: int | None = OVER) -> tuple[int, int]:
        @tool(max_output_chars=cap)
        def make() -> str:
            """Make text."""
            return "x" * length

        llm = FakeLLM(calls(call("make")), reply("done"))
        result = await bounded(offloading(llm, tools=[make], offload_over_chars=over).arun("?"))
        (finished,) = outputs_of(result, "make")
        return sum(len(e.text) for e in stored_in(result)), len(finished.output)

    assert await stored(OVER) == (0, OVER)
    assert (await stored(OVER + 1))[0] == OVER + 1
    assert (await stored(4_000, cap=2_600, over=10_000))[0] == 4_000  # the tool would cut it
    kept, shown = await stored(4_000, cap=100)
    assert kept == 0 and shown < 200
    kept, shown = await stored(30_000, over=None)
    assert kept == 0 and 20_000 < shown < 20_100
    # The ceiling, and the note that says so.
    assert 1_000_000 < (await stored(1_100_000))[0] < 1_000_100

    @tool
    def broken() -> str:
        """Fail at length."""
        raise ValueError("e" * 50_000)

    class Explain(Hooks):
        def on_tool_result(self, call: Any, outcome: Any, ctx: Any) -> str:
            return outcome.output + " Advice: " + "try again. " * 1_000

    llm = FakeLLM(calls(call("broken")), reply("done"))
    failed = await bounded(offloading(llm, tools=[broken], hooks=[Explain()]).arun("?"))
    assert failed.ok and stored_in(failed) == []
    assert outputs_of(failed, "broken")[0].error == "exception"


async def test_the_same_long_result_again_is_still_a_loop():
    """L-C11 with CORE-M3: each preview names its own handle, so two equal results look different to the model. The loop check compares the stored texts: a model that asks for the same report forever is stopped at loop_limit, as it was before offloading."""
    llm = FakeLLM(*[calls(call("report")) for _ in range(6)])
    result = await bounded(offloading(llm, loop_limit=2).arun("?"))
    assert result.stop_reason is StopReason.LOOP_DETECTED and len(llm.requests) == 3


async def test_the_name_read_result_is_the_agent_s_while_it_offloads():
    """L-C11: a user's tool of that name would shadow the pager, or be shadowed by it, so it is refused when the agent is made; without offloading the name is free, and no tool is added."""

    @tool
    def read_result(q: str) -> str:
        """My own tool."""
        return q

    with pytest.raises(ConfigError, match="read_result"):
        offloading(FakeLLM(), tools=[read_result])
    llm = FakeLLM(calls(call("read_result", {"q": "mine"})), reply("done"))
    result = await bounded(Agent("fake", provider=llm, tools=[read_result]).arun("?"))
    assert outputs_of(result, "read_result")[0].output == "mine"


BAD_STORED = [
    pytest.param({"handle": "r-000000000000"}, "which this run does not give", id="handle"),
    pytest.param({"call_id": "c9"}, "did not ask for", id="a call nobody made"),
    pytest.param({"turn": 2}, "the current turn is not that one", id="another turn"),
]


@pytest.mark.parametrize(("change", "says"), BAD_STORED)
async def test_a_stored_output_that_cannot_be_the_run_s_own_is_refused(change: Any, says: str):
    """L-C11: the fold checks a stored output as it checks a result, so an edited log is refused instead of showing the model another text."""
    llm = FakeLLM(calls(call("report", id="c1")), reply("done"))
    events = (await bounded(offloading(llm).arun("?", run_id="r"))).events
    at = next(i for i, e in enumerate(events) if isinstance(e, ToolOutputStored))
    bad = events[at].model_copy(update=change)
    with pytest.raises(LogError, match=says):
        RunState.from_events([*events[:at], bad])
    with pytest.raises(LogError, match="already stored"):
        RunState.from_events([*events[: at + 1], events[at]])


# ---- The settings themselves ------------------------------------------------------------------


@pytest.mark.parametrize(
    "setting",
    [
        {"reset_tool_choice": None},
        {"reset_tool_choice": "yes"},
        {"sequential_side_effects": 0},
        {"max_context_tokens": 0},
        {"max_context_tokens": True},
        {"max_context_tokens": 1.5},
        {"offload_over_chars": 2_499},
        {"offload_over_chars": "3000"},
    ],
    ids=str,
)
async def test_a_setting_that_cannot_work_is_refused_when_the_agent_is_made(setting: Any):
    """A wrong value is a ConfigError that names the setting, before any run."""
    with pytest.raises(ConfigError, match=next(iter(setting))):
        Agent("fake", provider=FakeLLM(), tools=[look], **setting)
