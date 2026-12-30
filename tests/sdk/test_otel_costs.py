"""Where the money of a run is in its trace: on the spans of its calls, all of it, and once.

``RunResult.cost_usd`` is one number, and a trace is where somebody looks to see what it went to. So
for every run that has ended, the model spans (``gen_ai.usage.cost``) and the tool spans
(``meshloop.usage.cost_usd``) must add up to it, whatever became of the calls: cut off by a crash,
stopped by the budget while their agent waited for more, asked about, raised and gone on with, or
still spending after their result. And an agent run as a tool links to the call that started it, so
that call must have a span.

Two ways to make runs nobody thought of, each from a seed, so that a failure is the same on every
machine. Logs made of random records that the fold accepts hold every order of events, also those
that need a thread to outlive its call. Runs of real agents, whose processes die and whose budget is
raised, hold what the agent writes, traced live by each process and exported at the end.
"""

from __future__ import annotations

import asyncio
import contextlib
import random
from collections import Counter
from typing import Any

import pytest

from meshloop import (
    Agent,
    LogError,
    MemoryJournal,
    ModelRequested,
    OutcomeRequested,
    Price,
    RunFinished,
    StopReason,
    ToolCall,
    ToolFinished,
    tool,
)
from meshloop.events import ChildrenWaiting, LimitsRaised, ToolReserved, ToolSpent, WaitingChild
from meshloop.otel import _Leaf, _span_id, _Trace, export_with_children
from meshloop.state import RunState
from meshloop.testing import FakeLLM, call, calls, reply
from meshloop.types import RunLimits
from tests.sdk.test_evals_replay_random import Crew
from tests.sdk.test_otel import (
    SETTINGS,
    TOOL_COST_CLAIM,
    children,
    failed,
    records,
    replied,
    run_spans,
    sinks,
    started,
    tool_finished,
    tool_started,
)

__all__ = ["sinks"]  # the fixture

CLAIM = (
    "once a run has ended, the spans of its model calls and of its tool calls add up to its cost, each "
    "amount once, whatever raises, crashes and processes it went through, and every run that its log "
    "says a call of it started links to a span that is there"
)
COST, RESERVED = "meshloop.usage.cost_usd", "meshloop.usage.reserved_usd"
CLOSE = {"rel": 1e-9, "abs": 1e-9}


# ---- logs of random records --------------------------------------------------------------------


class Written:
    """A log as a seed writes it: random records, of which the fold refuses those that cannot follow."""

    def __init__(self, seed: int) -> None:
        self.dice = random.Random(f"log {seed}")
        self.state, self.events = RunState(), list[Any]()
        self.totals: dict[str, float] = {}  # what each agent below has cost so far
        self.add(started())
        while len(self.events) < 60:
            self.step()
        ends = RunFinished(stop_reason=StopReason.BUDGET)
        if self.state.finished is None:
            self.add(ends)

    def add(self, event: Any) -> None:
        with contextlib.suppress(LogError):
            self.state.apply(event)
            self.events.append(event)

    def amount(self) -> float | None:
        return self.dice.choice([0.0, 0.1, 0.25, 0.7, 0.7, *([None] if self.unpriced else [])])

    @property
    def unpriced(self) -> bool:
        return self.dice.random() < 0.02

    def step(self) -> None:
        dice, state, turn = self.dice, self.state, len(self.state.turns)
        if state.finished is not None:
            self.add(LimitsRaised(limits=RunLimits(budget_usd=10.0 + len(self.events))))
            return
        last = state.last_turn
        if last is None or not last.pending:
            self.add(requested(turn + 1, dice))
            if dice.random() < 0.3:  # money that comes in while the model answers
                self.spends()
            if dice.random() < 0.1:
                self.add(RunFinished(stop_reason=StopReason.BUDGET))
                return
            rolled = dice.random()
            if rolled < 0.7:
                asked = [
                    ToolCall(id=f"c{turn + 1}{n}", name=dice.choice("tu"), arguments="{}")
                    for n in range(dice.randint(1, 4))
                ]
                lost = dice.choice([0, 0, 1])
                self.add(replied(turn + 1, *asked, cost=self.amount(), lost=lost))
            elif rolled < 0.85:
                self.add(failed(turn + 1, lost=dice.randint(0, 2)))
            return
        call = dice.choice(last.pending)
        rolled = dice.random()
        if rolled < 0.06:
            self.add(RunFinished(stop_reason=StopReason.BUDGET))
        elif rolled < 0.12:
            self.add(OutcomeRequested(turn=turn, call=call))
        elif rolled < 0.30:
            most = dice.choice([None, 0.5, 0.5])
            if call.name == "t":
                self.add(tool_started(call, turn).model_copy(update={"reserved_usd": most}))
            elif most is not None:
                self.add(
                    ToolReserved(turn=turn, call_id=call.id, reserved_usd=most, attempt_id="a")
                )
        elif rolled < 0.38:
            waits = WaitingChild(
                call_id=call.id, run_id=f"kid-{call.id}", stop_reason=None, note=""
            )
            self.add(ChildrenWaiting(turn=turn, children=(waits,)))
        elif rolled < 0.75:
            self.spends()
        else:
            how: dict[str, Any] = dice.choice(
                [{}, {}, *({"error": kind} for kind in ("timeout", "blocked", "exception"))]
                if dice.random() < 0.7
                else [{"reported": True}, {"verified": True}]
            )
            self.add(tool_finished(call, turn, **how, **self.cost_of(call.id)))

    def spends(self) -> None:
        """Any call of any turn: a thread can outlive its call, and a hook spends for one that never ran."""
        asked = [(turn.number, call.id) for turn in self.state.turns for call in turn.calls]
        if asked:
            turn, call_id = self.dice.choice(asked[-6:])
            self.add(ToolSpent(turn=turn, call_id=call_id, **self.cost_of(call_id)))

    def cost_of(self, call_id: str) -> dict[str, Any]:
        cost, kid = self.amount(), f"kid-{call_id}"
        if self.dice.random() < 0.6 or cost is None:
            return {"cost_usd": cost, "child_run_id": None}
        self.totals[kid] = self.totals.get(kid, 0.0) + cost
        return {"cost_usd": self.totals[kid], "child_run_id": kid}


def requested(turn: int, dice: random.Random) -> ModelRequested:
    return ModelRequested(turn=turn, reserved_usd=0.3, attempt_id=str(dice.random()))


def calls_named(events: list[Any]) -> set[str]:
    """The calls that started a run, as far as the log says."""
    named = {
        event.call_id
        for event in events
        if isinstance(event, ToolFinished | ToolSpent) and event.child_run_id is not None
    }
    waits = [event for event in events if isinstance(event, ChildrenWaiting)]
    return named | {child.call_id for event in waits for child in event.children}


def assert_adds_up(leaves: list[Any], state: RunState, note: object) -> None:
    """``leaves``: the model and tool spans of a run that has ended, as anything with ``name`` and ``attributes``."""
    chats = [leaf.attributes for leaf in leaves if leaf.name.startswith("chat")]
    tools = [leaf.attributes for leaf in leaves if leaf.name.startswith("execute_tool")]
    assert len(chats) + len(tools) == len(leaves), note
    by_tools = sum(tool.get(COST, 0.0) for tool in tools)
    assert by_tools == pytest.approx(state.tool_cost_usd + state.tool_reserved_usd, **CLOSE), note
    held = sum(tool.get(RESERVED, 0.0) for tool in tools)
    assert held == pytest.approx(state.tool_reserved_usd, **CLOSE), note
    if state.cost_known:
        by_models = sum(chat["gen_ai.usage.cost"] for chat in chats)
        assert by_models + by_tools == pytest.approx(state.cost_usd, **CLOSE), note


@pytest.mark.proof(CLAIM)
def test_the_calls_of_any_log_that_ended_add_up_to_its_cost():
    """Three hundred logs of random records. At each end of a run, the raised ones included, the spans of its calls hold all it has cost and all that is reserved, no two have one id, and each call that started a run has the span which that run links to. A process that takes the run over at a random record sends the very spans that the first one did not."""
    ends = Counter[str]()
    for seed in range(300):
        check_a_written_log(seed, ends)
    assert ends["ends"] > 900 and ends["late"] > 100 and ends["again"] > 100, ends


def check_a_written_log(seed: int, ends: Counter[str]) -> None:
    log = records(*Written(seed).events)
    taken_over = random.Random(seed).randrange(len(log))
    trace, second = _Trace("r1", SETTINGS), _Trace("r1", SETTINGS)
    leaves: list[_Leaf] = []
    for record in log:
        made = [op for op in trace.apply(record, emit=True) if isinstance(op, _Leaf)]
        ops = second.apply(record, emit=record.seq >= taken_over)
        assert [op for op in ops if isinstance(op, _Leaf)] == (
            made if record.seq >= taken_over else []
        )
        leaves += made
        ids = {leaf.span_id for leaf in leaves}
        assert len(ids) == len(leaves), f"seed {seed}: two spans have one id"
        if isinstance(record.event, RunFinished):
            note = f"seed {seed}, record {record.seq}"
            assert_adds_up(leaves, trace.state, note)
            events = trace.state.events
            linked = {_span_id("r1", "n1", "tool", call, 1) for call in calls_named(events)}
            assert linked <= ids, note
            ends["ends"] += 1
    ends["late"] += sum("meshloop.tool.late_cost" in leaf.attributes for leaf in leaves)
    ends["again"] += sum(leaf.attributes.get("meshloop.tool.attempt", 1) > 1 for leaf in leaves)


@pytest.mark.parametrize("ended_between", [False, True])
def test_a_start_that_ended_in_a_wait_has_a_span_that_is_no_error(ended_between: bool) -> None:
    """The tool had asked an agent that waits for a person. The start after that said that the first one was cut off, and that the $0.50 it may cost was spent."""
    pays = ToolCall(id="c1", name="pays", arguments="{}")
    starts = tool_started(pays, 1).model_copy(update={"reserved_usd": 0.5})
    waits = WaitingChild(call_id="c1", run_id="kid", stop_reason=None, note="")
    between: list[Any] = [RunFinished(stop_reason=StopReason.BUDGET)]
    between += [LimitsRaised(limits=RunLimits(budget_usd=9.0))]
    log = [
        *(started(), requested(1, random.Random(1)), replied(1, pays, cost=0.0), starts),
        ToolSpent(turn=1, call_id="c1", cost_usd=0.1, child_run_id=None),
        ChildrenWaiting(turn=1, children=(waits,)),
        *(between if ended_between else []),
        *(starts, tool_finished(pays, 1, cost_usd=0.2)),
    ]
    trace, tools = _Trace("r1", SETTINGS), list[_Leaf]()
    for record in records(*log):
        made = trace.apply(record, emit=True)
        tools += [op for op in made if isinstance(op, _Leaf) and op.name == "execute_tool pays"]
    first, last = tools
    assert [span.attributes["meshloop.tool.attempt"] for span in tools] == [1, 2]
    assert last.error is None and "meshloop.tool.waited" not in last.attributes
    assert sum(span.attributes[COST] for span in tools) == pytest.approx(0.3)
    if not ended_between:  # else the end of the run had shown it, with the money still held
        assert first.error is None and "error.type" not in first.attributes
        assert first.attributes["meshloop.tool.waited"] is True and RESERVED not in first.attributes
        assert first.attributes[COST] == pytest.approx(0.1) and first.end_ns > first.start_ns


# ---- runs of real agents -----------------------------------------------------------------------


class Followed:
    """A crew of agents (``Crew``) whose processes die, traced live by each of them."""

    def __init__(self, seed: int, make_sink: Any, **settings: Any) -> None:
        self.dice = random.Random(f"followed {seed}")
        self.crew, self.make_sink = Crew(seed, **settings), make_sink
        self.sent: list[Any] = []  # by every process

    def process(self) -> Any:
        """A new process, with hooks of its own: where it sends its spans."""
        sink = self.make_sink()
        hook = sink.hook(journal=self.crew.journal, timeout_s=30.0)
        self.crew.settings["hooks"] = [hook]
        return sink

    async def run(self, *, cancelled: bool) -> Any:
        """The whole run: some processes die, one ends it, and others go on after a raise."""
        for number in range(self.dice.randint(0, 3)):
            sink = self.process()
            await self.crew.die(number)
            self.sent += sink.spans()
        result, raises, budget = None, self.dice.randint(0, 2), self.crew.budget
        while True:
            sink, cancel = self.process(), asyncio.Event()
            if cancelled and not raises:
                cancel.set()
            result = await self.crew._go_on(cancel)
            if result.stop_reason is StopReason.BUDGET and raises:
                raises, budget = raises - 1, budget * self.dice.choice([1.2, 2, 9])
                more = RunLimits(budget_usd=budget)
                with contextlib.suppress(ValueError):  # too little: it would stop again at once
                    await self.crew.agent().arun(run_id="r", raise_limits=more)
                    self.sent += sink.spans()
                    continue
            self.sent += sink.spans()
            return result

    async def exported(self) -> list[Any]:
        sink = self.process()
        await export_with_children(self.crew.agent(), "r")
        return list(sink.spans())


async def check_a_crew(
    seed: int, make_sink: Any, seen: Counter[str], *, cancelled: bool, **settings: Any
) -> None:
    followed = Followed(seed, make_sink, **settings)
    await asyncio.wait_for(followed.run(cancelled=cancelled), 60)
    spans = await followed.exported()
    ids = {(span.context.trace_id, span.context.span_id) for span in spans}
    assert len(ids) == len(spans), seed
    ended: dict[str, RunState] = {}
    for run_id in followed.crew.journal.run_ids():
        log = await followed.crew.journal.load(run_id)
        state = RunState.from_records(log)
        if state.finished is not None:
            ended[run_id] = state
            mine = [s for s in spans if s.attributes["meshloop.run.id"] == run_id]
            leaves = [s for s in mine if s.name.startswith(("chat", "execute_tool"))]
            assert_adds_up(leaves, state, f"seed {seed}, run {run_id}")
            seen["runs"] += 1
            seen["stopped by the budget"] += state.finished.stop_reason is StopReason.BUDGET
            seen["raised"] += state.raised.budget_usd is not None
            seen["reserved"] += state.tool_reserved_usd > 0
    for span in run_spans(spans):
        if span.attributes.get("meshloop.run.parent_id") in ended:
            (link,) = span.links
            assert (link.context.trace_id, link.context.span_id) in ids, f"seed {seed}: {span.name}"
            seen["links"] += 1
    # What the processes sent live: the same spans, and no call twice.
    exported = {span["id"]: span for span in children(spans)}
    live = [span for span in children(followed.sent) if not span["name"].startswith("run")]
    assert len({span["id"] for span in live}) == len(live), f"seed {seed}: a call was sent twice"
    assert all(exported[span["id"]] == span for span in live), f"seed {seed}"
    if not settings.get("torn"):
        sent = [span for span in exported.values() if not span["name"].startswith("run")]
        assert len(sent) == len(live), f"seed {seed}: a call was not sent"


@pytest.mark.asyncio
@pytest.mark.proof(CLAIM)
@pytest.mark.parametrize("cancelled", [False, True], ids=["to-the-end", "cancelled"])
@pytest.mark.parametrize("torn", [False, True], ids=["between-records", "at-a-write"])
async def test_the_calls_of_agents_whose_processes_died_add_up_to_their_cost(
    sinks, cancelled, torn
):
    """Agents, paid calls and reads side by side under one budget, in processes that die, with a budget that is raised once or twice, or a cancel at the end. For each run that ended, the export's spans of its calls hold its whole cost, and each agent's run links to a span of the call that started it. What each process sent live is among them, and no call was sent twice; where no write was lost, none is missing."""
    seen = Counter[str]()
    for seed in range(12):
        await check_a_crew(seed, sinks, seen, cancelled=cancelled, torn=torn)
    assert seen["links"] > 20 and seen["raised"] > 3, seen
    assert seen["stopped by the budget"] and seen["reserved"], seen


@pytest.mark.asyncio
@pytest.mark.proof(CLAIM)
@pytest.mark.parametrize("agents", [1, 2, 4])
async def test_an_agent_that_the_budget_stopped_has_its_span_and_one_more_after_a_raise(
    sinks, agents
):
    """Agents that only read use up the budget and wait for more, and the run ends. No record says that such a call started, so it had no span: $0 of $0.05 was on tool spans, and each agent's trace linked to nothing. Now each has one, and one more when a raise let it spend more."""
    live, journal = sinks(), MemoryJournal()

    @tool
    def look(place: int) -> str:
        """Look."""
        return "nothing"

    def works(request: Any) -> Any:
        looked = sum(message.role == "tool" for message in request.messages)
        if looked == 8:
            return reply("done", cost_usd=0.01)
        return calls(call("look", {"place": looked}), cost_usd=0.01)

    def asks(request: Any) -> Any:
        if request.messages[-1].role == "tool":
            return reply("done", cost_usd=0.0)
        return calls(*(call("ask", {"input": str(n)}) for n in range(agents)), cost_usd=0.0)

    def make(script: Any, tools: list[Any], **more: Any) -> Agent:
        return Agent(
            "m", provider=FakeLLM(*[script] * 99), tools=tools, journal=journal,
            hooks=[live.hook(journal=journal)], prices={"m": Price(input=0, output=1000)},
            max_output_tokens=10, max_turns=20, loop_limit=None, **more,
        )  # fmt: skip

    boss = make(asks, [make(works, [look]).as_tool("ask", "Ask.")], budget_usd=0.05)

    async def spans_of_calls(cost: float) -> list[Any]:
        log = await journal.load("r")
        spans = [s for s in live.spans() if s.attributes["meshloop.run.id"] == "r"]
        leaves = [s for s in spans if s.name.startswith(("chat", "execute_tool"))]
        state = RunState.from_records(log)
        assert state.cost_usd == pytest.approx(cost)
        assert_adds_up(leaves, state, agents)
        ids = {span.context.span_id for span in live.spans()}
        links = [link.context.span_id for span in live.spans() for link in span.links]
        assert len(links) == agents and set(links) <= ids
        return [span for span in leaves if span.name == "execute_tool ask"]

    async with asyncio.timeout(20):
        assert (await boss.arun("go", run_id="r")).stop_reason is StopReason.BUDGET
        first = await spans_of_calls(0.05)
        assert [span.attributes["error.type"] for span in first] == ["cut_off"] * agents
        assert all(span.attributes["meshloop.tool.child_run_id"] for span in first)
        assert (await boss.arun(run_id="r", raise_limits=RunLimits(budget_usd=5.0))).ok
    both = await spans_of_calls(0.09 * agents)
    attempts = Counter(span.attributes["meshloop.tool.attempt"] for span in both)
    assert attempts == {1: agents, 2: agents}


@pytest.mark.proof(TOOL_COST_CLAIM)
@pytest.mark.parametrize("goes_on", [True, False], ids=["goes-on", "cancelled"])
def test_a_paid_read_that_a_crash_cut_off_shows_what_stays_reserved_for_it(goes_on):
    """A read that can cost $0.50 reported $0.30, and its process died. Nobody knows what became of the other $0.20, so the run counts it, and it was on no span; nor was the $0.30 when the run then ended. Each attempt has its span now, with the reservation as a part of its cost."""
    c1 = ToolCall(id="c1", name="search", arguments="{}")
    reserves = ToolReserved(turn=1, call_id="c1", reserved_usd=0.5, attempt_id="a")
    spends = ToolSpent(turn=1, call_id="c1", cost_usd=0.3, child_run_id=None)
    rest = [reserves, spends, tool_finished(c1), replied(2)] if goes_on else []
    log = records(
        started(), replied(1, c1), reserves, spends, *rest,
        RunFinished(stop_reason=StopReason.ANSWER if goes_on else StopReason.CANCELLED),
    )  # fmt: skip
    trace = _Trace("r1", SETTINGS)
    leaves = [op for r in log for op in trace.apply(r, emit=True) if isinstance(op, _Leaf)]
    tools = [leaf.attributes for leaf in leaves if leaf.name == "execute_tool search"]
    assert tools[0][COST] == pytest.approx(0.5) and tools[0][RESERVED] == pytest.approx(0.2)
    assert tools[0]["error.type"] == "cut_off" and tools[0]["meshloop.tool.attempt"] == 1
    assert [(t[COST], t["meshloop.tool.attempt"], t.get(RESERVED)) for t in tools[1:]] == (
        [(0.3, 2, None)] if goes_on else []
    )
    assert_adds_up(leaves, trace.state, goes_on)
