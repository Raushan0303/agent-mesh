"""An agent that runs another agent, summarizes its old turns and has its limit raised, killed.

The harness (``--family``) kills it as it kills the agent of ``world.py``. The *shop* asks a
*clerk* (``Agent.as_tool``, with a run and a log of its own) to settle two orders, and does two
itself. So a kill can also land

* between the clerk's last record and the shop's record of its answer, or in a person's answer to
  the clerk while the shop waits for it;
* in the call that writes a summary, or between the summary and the next request;
* between the end of a run at its limit and the raise that opens it again.

The models keep nothing, as in ``world.py``: what is left to do follows from the results they are
shown, in a tool message or in a summary. A summary that lost a result would make the model ask for
that call again, and a result that was lost, doubled or mixed up shows in the final answer.
"""

from __future__ import annotations

import asyncio
import re
from collections import Counter
from dataclasses import dataclass
from typing import Any

from meshloop import Agent, ModelRequest, ModelResponse, Price, RunResult, StopReason, ToolCall
from meshloop.context import Compaction
from meshloop.events import (
    CompactionRequested,
    ContextCompacted,
    Event,
    LimitsRaised,
    ModelRequested,
    Record,
    RunStarted,
    ToolFinished,
    ToolStarted,
)
from meshloop.journal import LeasingJournal
from meshloop.state import RunState
from meshloop.testing import call, calls, reply
from meshloop.tools import Tool, idempotency_key
from meshloop.types import RunLimits
from tests.chaos.world import (
    TOOL_S,
    Point,
    PointedJournal,
    World,
    digest,
    done,
    make_tools,
    not_done,
    once_free,
    person_reports,
)

INPUT = "settle the day's orders"
SUMMARIZE = "Write down each result, one on a line."
# What the shop asks for, a list for each reply. Orders 11 and 13 are the clerk's.
SHOP = (
    ("lookup-1", "clerk-11"),
    ("charge-2", "email-2"),
    ("clerk-13", "lookup-3"),
    ("email-4",),
)
CLERK = {
    11: (("lookup-11", "charge-11", "email-11"),),
    13: (("charge-13", "email-13"), ("refund-13",)),  # a refund needs a person's approval
}
MAX_TURNS = 2  # the shop's own limit; a person raises it by two until the run has its answer
NEVER_BEGAN = "the clerk never began"
PRICES = {name: Price(input=1.0, output=1.0) for name in ("shop", "clerk")}
_RESULT = re.compile(r"^([a-z]+-\d+): (.*)$", re.MULTILINE)


class Model:
    """Asks for the first list of calls of which one has no result yet, then quotes every result
    it was shown. ``steps`` gives the lists for the run's input."""

    def __init__(self, name: str, world: World, point: Point) -> None:
        self.name, self.world, self.point = name, world, point

    async def complete(self, request: ModelRequest) -> ModelResponse:
        self.point()
        self.world.note("model", self.name)
        await asyncio.sleep(TOOL_S)
        self.point()
        shown = results_in(request)
        if request.messages[-1].content == SUMMARIZE:
            return reply(
                "\n".join(f"{name}: {text}" for name, text in shown.items()), cost_usd=0.01
            )
        for names in self.steps(request):
            if not set(names) <= set(shown):
                return calls(*map(asked, names), cost_usd=0.01)
        between = "\n" if self.name == "shop" else "; "  # the clerk's answer is one line
        return reply(between.join(f"{name}: {text}" for name, text in shown.items()), cost_usd=0.01)

    def steps(self, request: ModelRequest) -> tuple[tuple[str, ...], ...]:
        if self.name == "shop":
            return SHOP
        task = next(m.content for m in request.messages if m.role == "user")
        return CLERK[int(str(task).split()[-1])]


def results_in(request: ModelRequest) -> dict[str, str]:
    """The results the model can see, by call id: those in a summary, then those in messages."""
    shown: dict[str, str] = {}
    for message in request.messages:
        if message.role == "user":
            shown.update(_RESULT.findall(str(message.content)))
        elif message.role == "tool":
            shown[message.tool_call_id] = message.content
    return shown


def asked(call_id: str) -> ToolCall:
    name, order = call_id.split("-")
    if name == "clerk":
        return call("clerk", {"input": f"settle order {order}"}, id=call_id)
    return call(name, {"order": int(order)}, id=call_id)


@dataclass(frozen=True)
class Shop:
    agent: Agent
    clerk: Agent


def open_shop(
    world: World,
    journal: LeasingJournal,
    point: Point,
    *,
    blind_email: bool = False,
    checks: bool = False,
) -> Shop:
    """Both agents, as a worker process makes them. The options are those of ``make_tools``."""

    def acknowledged(run_id: str, record: Record) -> None:
        world.note("acknowledged", run_id, record.seq, digest(record))

    pointed = PointedJournal(journal, point)

    def make(name: str, tools: list[Tool], **options: Any) -> Agent:
        return Agent(
            name,
            provider=Model(name, world, point),
            tools=[*make_tools(world, point, blind_email=blind_email, checks=checks), *tools],
            journal=pointed,
            on_event=acknowledged,
            prices=PRICES,
            max_output_tokens=100,
            **options,
        )

    clerk = make("clerk", [])
    shop = make(
        "shop",
        [clerk.as_tool("clerk", "Settle one order.")],
        max_turns=MAX_TURNS,
        # So low a trigger that every turn worth a summary gets one.
        max_context_tokens=50_000,
        compaction=Compaction(
            trigger=0.0001, keep_turns=1, max_summary_tokens=10, instruction=SUMMARIZE
        ),
    )
    return Shop(shop, clerk)


async def drive(shop: Shop, world: World, run_id: str, *, storage_retries: int = 0) -> RunResult:
    """Start or continue the shop's run until it has its answer, as its owner would: raise the
    limit that ended it, answer what it asks, and go on with a clerk that waits."""

    async def free(agent: Agent, **given: Any) -> RunResult:
        return await once_free(world, lambda: agent.arun(**given), storage_retries=storage_retries)

    async def answer(agent: Agent, result: RunResult) -> RunResult:
        """The run's own questions."""
        if result.stop_reason is StopReason.NEEDS_APPROVAL:
            approvals = {c.id: True for c in result.pending_approvals}
            return await free(agent, run_id=result.run_id, approvals=approvals)
        outcomes = await reports(result)
        answered = await free(agent, run_id=result.run_id, outcomes=outcomes)
        world.note("person", *outcomes)
        return answered

    async def reports(result: RunResult) -> dict[str, str]:
        """A cut-off call of the clerk is settled by its run's own log, once that run has ended."""
        cut = [c for c in result.unknown_outcomes if c.name != "clerk"]
        found = person_reports(world, tuple(cut))
        for asked_call in result.unknown_outcomes:
            if asked_call.name == "clerk":
                await settle(child_of(result, asked_call.id))
                found[asked_call.id] = NEVER_BEGAN  # not read when the run is there
        return found

    async def settle(clerk_run: str) -> None:
        """Drive one of the clerk's runs to its end. Nothing when it never began."""
        if await shop.clerk.aget(clerk_run) is None:
            return
        result = await free(shop.clerk, run_id=clerk_run)
        while not result.finished:
            result = await answer(shop.clerk, result)

    result = await free(shop.agent, input=INPUT, run_id=run_id)
    while result.stop_reason is not StopReason.ANSWER:
        if result.stop_reason is StopReason.MAX_TURNS:
            more = RunLimits(max_turns=result.turns + 2)
            result = await free(shop.agent, run_id=run_id, raise_limits=more)
        elif result.finished:
            raise RuntimeError(f"the shop ended with {result.stop_reason}: {result.error}")
        elif result.waiting_children:
            for child in result.waiting_children:
                await settle(child.run_id)
            result = await free(shop.agent, run_id=run_id)
        else:
            result = await answer(shop.agent, result)
    return result


def child_of(result: RunResult, call_id: str) -> str:
    started = result.events[0]
    assert isinstance(started, RunStarted)
    return idempotency_key(started.run_id, call_id, started.nonce)


# ---- the check --------------------------------------------------------------------------------


async def check(world: World, journal: LeasingJournal, run_id: str, shop: Shop) -> dict[str, Any]:
    """As ``harness.check``, over the shop's log and those of the clerk's runs together. ``shop``
    is made as the run's own was, for opening the finished run again."""
    logs = {run_id: await journal.load(run_id)}
    started = logs[run_id][0].event
    assert isinstance(started, RunStarted)
    children = {order: idempotency_key(run_id, f"clerk-{order}", started.nonce) for order in CLERK}
    for child in children.values():
        logs[child] = await journal.load(child)
    states = {
        name: RunState.from_events([record.event for record in log]) for name, log in logs.items()
    }
    events = [record.event for log in logs.values() for record in log]
    wrong = [
        *_ended(states),
        *_acknowledged(world, logs),
        *_world_as_announced(world, logs, events),
        *_answers(world, run_id, children, states),
        *_costs(run_id, states),
        *await _reopened(world, shop, run_id, children),
    ]
    own = [e for e in events if isinstance(e, ToolFinished) and not (e.reported or e.verified)]
    acted = [e for e in own if e.name not in ("lookup",)]
    starts = sum(isinstance(e, ToolStarted) for e in events)
    seen = {
        "summaries": sum(isinstance(e, ContextCompacted) for e in events),
        "raised limits": sum(isinstance(e, LimitsRaised) for e in events),
        "child runs": sum(bool(log) for name, log in logs.items() if name != run_id),
    }
    return {"wrong": wrong, "cut_off": starts - len(acted), "seen": seen}


def _ended(states: dict[str, RunState]) -> list[str]:
    ends = {name: state.finished for name, state in states.items() if state.events}
    return [
        f"the run ended with {end}"
        for end in ends.values()
        if end is None or end.stop_reason is not StopReason.ANSWER
    ]


def _acknowledged(world: World, logs: dict[str, list[Record]]) -> list[str]:
    stored = {(name, r.seq): digest(r) for name, log in logs.items() for r in log}
    told = world.read("acknowledged")
    unknown = {name for name, _, _ in told} - set(logs)
    if unknown:
        return [f"{len(unknown)} runs of the clerk that no call of the shop has"]
    lost = [seq for name, seq, seen in told if stored.get((name, seq)) != seen]
    return [f"acknowledged records lost or changed: {lost}"] if lost else []


def _world_as_announced(
    world: World, logs: dict[str, list[Record]], events: list[Event]
) -> list[str]:
    """No side effect twice, none that no log announced, each charge under its own key."""
    wrong = []
    started = Counter(e.name for e in events if isinstance(e, ToolStarted))
    for name in ("email", "refund"):
        for order, times in Counter(entry[0] for entry in world.read(name)).items():
            if times > 1:
                wrong.append(f"{name} {order} happened {times} times")
    for name in ("email", "refund", "charge"):
        if len(world.read(name)) > started[name]:
            wrong.append(f"{name} happened more often than the log says it started")
    keys = set()
    for log in logs.values():
        first = log[0].event if log else None
        if isinstance(first, RunStarted):
            for order in (2, 11, 13):
                keys.add((order, idempotency_key(first.run_id, f"charge-{order}", first.nonce)))
    if not {(order, key) for order, key in world.read("charge")} <= keys:
        wrong.append("a charge went out under a wrong key")
    asked_model = sum(isinstance(e, ModelRequested | CompactionRequested) for e in events)
    if len(world.read("model")) > asked_model:
        wrong.append("the model was called more often than the log says")
    return wrong


def _answers(
    world: World, run_id: str, children: dict[int, str], states: dict[str, RunState]
) -> list[str]:
    """Each run's answer quotes every call's result, once, as the books say it went."""

    def line(call_id: str, state: RunState) -> str:
        name, number = call_id.split("-")
        order = int(number)
        if name == "clerk":
            child = states[children[order]]
            return f"{call_id}: {answers[order] if child.events else NEVER_BEGAN}"
        if any(entry[0] == order for entry in world.read(name)):
            return f"{call_id}: {done(name, order)}"
        checked = any(
            isinstance(e, ToolFinished) and e.call_id == call_id and e.verified
            for e in state.events
        )
        said = "Error (did_not_happen): " if checked else ""
        return f"{call_id}: {said}{not_done(name, order)}"

    def whole(steps: tuple[tuple[str, ...], ...], state: RunState) -> list[str]:
        return [line(call_id, state) for names in steps for call_id in names]

    answers = {
        order: "; ".join(whole(steps, states[children[order]])) for order, steps in CLERK.items()
    }
    expected = {children[order]: text for order, text in answers.items()}
    expected[run_id] = "\n".join(whole(SHOP, states[run_id]))
    wrong = []
    for name, state in states.items():
        if state.finished is not None and state.finished.answer != expected[name]:
            wrong.append(f"the answer is {state.finished.answer!r}, not {expected[name]!r}")
        results = [e.call_id for e in state.events if isinstance(e, ToolFinished)]
        if state.finished is not None and len(results) != len(state.call_ids):
            wrong.append("some call has no result, or more than one")
    return wrong


def _costs(run_id: str, states: dict[str, RunState]) -> list[str]:
    """The shop's cost holds what each run of the clerk cost in the end, once."""
    own = {name: s.cost_usd for name, s in states.items() if name != run_id and s.events}
    counted = {name: cost or 0.0 for name, cost in states[run_id].child_costs.items()}
    if counted.keys() != own.keys():
        return ["the shop's log does not name the runs of the clerk"]
    if any(abs(counted[name] - own[name]) > 1e-9 for name in own):
        return [f"the shop counts {counted} for the clerk's runs, which cost {own}"]
    return []


async def _reopened(world: World, shop: Shop, run_id: str, children: dict[int, str]) -> list[str]:
    """Opening the finished runs again must change no book."""
    books = ("model", "lookup", "charge", "email", "refund")
    before = {book: world.read(book) for book in books}
    await shop.agent.arun(run_id=run_id)
    for child in children.values():
        if await shop.clerk.aget(child) is not None:
            await shop.clerk.arun(run_id=child)
    after = {book: world.read(book) for book in books}
    return [] if after == before else ["opening the finished run did work"]
