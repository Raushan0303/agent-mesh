"""Replay of runs that nobody wrote down: agents and runs made from a random seed.

The conformance table replays the ways a run can go that somebody thought of. Here a seed picks
the agent (its limits, hooks, approve function, summaries, tools and their checks, another agent
as a tool) and how its world behaves (outages, tools that fail, stop the run or do not know,
people who answer late, in part or not at all). Each run is replayed whole, cut off after each
record, as a crash there would have left it, and after a new process went on with it; so is each
run of an agent it used as a tool, on its own. All of them must come out as recorded, or be
refused by name.

The seeds are fixed, so a failure is the same on every machine, and names its seed. The last
check is that the runs were worth replaying: every event a log can hold was in one of them.
"""

from __future__ import annotations

import asyncio
import random
import re
import zlib
from collections import Counter
from collections.abc import Callable
from typing import Any, get_args

import pytest
from pydantic import BaseModel

import meshloop.agent
from meshloop import (
    Agent,
    Hooks,
    MemoryJournal,
    MeshloopError,
    OutcomeUnknown,
    Price,
    ProviderError,
    Record,
    ReplayError,
    StopReason,
    Tool,
    ToolCall,
    ToolContext,
    Usage,
    tool,
)
from meshloop._subagent import AgentTool
from meshloop.context import Compaction
from meshloop.evals import Golden, areplay
from meshloop.events import Event
from meshloop.guard import Outside
from meshloop.testing import FakeLLM, call, calls, reply
from meshloop.tools import ToolFailure
from meshloop.types import Approve, Deny, RunLimits, StopRun
from meshloop.verify import did_not_happen, happened, still_unknown
from tests.sdk.test_evals_replay import SAME

BATCHES, SEEDS = 8, 12  # 96 agents, and some 2,000 logs of theirs
RAISED = {
    StopReason.BUDGET: RunLimits(budget_usd=0.5),
    StopReason.MAX_TURNS: RunLimits(max_turns=9),
    StopReason.MAX_TOOL_CALLS: RunLimits(max_tool_calls=20),
    StopReason.CONTEXT_FULL: RunLimits(max_context_tokens=60_000),
}


class Reached(BaseException):
    """A replay reached the world. Not an ``Exception``, so no part of the loop can swallow it."""


class World:
    """What the agent of a seed reaches: it answers at random, and never during a replay."""

    def __init__(self, seed: int) -> None:
        self.dice = random.Random(seed)
        self.closed = False

    def roll(self) -> float:
        if self.closed:
            raise Reached
        return self.dice.random()


class Answer(BaseModel):
    n: int


class Rules(Hooks):
    """Blocks some calls and rewrites some results, always the same ones, and may stop the run."""

    def __init__(self, world: World) -> None:
        self.world = world

    def before_tool(self, call: ToolCall, ctx: ToolContext) -> Any:
        if self.world.roll() < 0.1:
            ctx.report_cost(0.0005)
        if self.world.roll() < 0.03:
            return StopRun("a hook stops the run", stop_reason=StopReason.ERROR)
        return "not allowed" if _of(call) == 0 else None

    def on_tool_result(self, call: ToolCall, outcome: Any, ctx: ToolContext) -> str | None:
        self.world.roll()
        rewritten = {
            1: outcome.output[:50] + "!",
            2: outcome.output * 2,
            3: "see https://user:word@shop.example/x " + outcome.output,
        }
        return rewritten.get(_of(call))


def _of(call: ToolCall) -> int:
    return zlib.crc32((call.name + call.arguments).encode()) % 9


def _tool(name: str, world: World, dice: random.Random) -> Tool:
    async def act(x: int, ctx: ToolContext) -> Any:
        rolled = world.roll()
        if world.roll() < 0.25:
            ctx.report_cost(world.dice.choice([0.0001, 0.004]))
        if rolled < 0.12:
            raise ValueError(f"bad {x}")
        if rolled < 0.25:
            raise OutcomeUnknown("the connection dropped")
        if rolled < 0.30:
            raise ToolFailure("blocked", "the server says no")
        if rolled < 0.33:
            stop = world.dice.choice([StopReason.CANCELLED, StopReason.ERROR])
            return StopRun("that is all", stop_reason=stop)
        if rolled < 0.45:
            return "z" * 3_000 + str(x)
        return "y" * 30_000 if rolled < 0.50 else f"v{x}"

    def check(args: Any, ctx: ToolContext) -> Any:
        rolled = world.roll()
        if rolled < 0.40:
            return happened("it is there")
        return did_not_happen("not there") if rolled < 0.75 else still_unknown("cannot see")

    asks, acts, idempotent = dice.random() < 0.3, dice.random() < 0.7, dice.random() < 0.5
    settings: dict[str, Any] = {}
    if idempotent:
        settings["key_valid_s"] = dice.choice([None, 86_400.0, 1e-9])
    if dice.random() < 0.6 and (asks or acts or idempotent):
        settings["verify"] = check
    return tool(
        name=name,
        description="Does something.",
        requires_approval=asks,
        side_effect=acts,
        idempotent=idempotent,
        **settings,
    )(act)


def _model(world: World, dice: random.Random) -> FakeLLM:
    """A model that calls tools that exist and one that does not, with good and bad arguments."""

    def answer(request: Any) -> Any:
        world.roll()
        usage = Usage(input_tokens=dice.choice([100, 3_000]), output_tokens=50)
        names = {tool.name for tool in request.tools}
        if not names and "ummar" in str(request.messages[-1])[:3_000]:
            return reply(dice.choice(["a summary", "a summary", ""]), usage=usage)
        rolled = dice.random()
        if rolled < 0.10:
            raise ProviderError("down", retryable=dice.random() < 0.6, status=503)
        if rolled < 0.13:
            raise ProviderError("too long", status=400, too_long=True)
        if rolled < 0.35:
            return reply(dice.choice(["done", '{"n": 1}', '{"n": "x"}']), usage=usage)
        handles = re.findall(r'read_result\("([^"]+)"', str(request.messages[-6:]))
        return calls(*(_call(dice, names, handles) for _ in range(dice.randint(1, 4))), usage=usage)

    return FakeLLM(*[answer] * 400)


def _call(dice: random.Random, names: set[str], handles: list[str]) -> ToolCall:
    if handles and dice.random() < 0.3:
        where = {"handle": dice.choice(handles), "offset": dice.choice([0, 2_000, 99_999])}
        return call("read_result", where)
    if "helper" in names and dice.random() < 0.35:
        return call("helper", {"input": f"job {dice.randint(0, 1)}"})
    rolled = dice.random()
    name = f"t{dice.randint(0, 3 if rolled < 0.1 else 2)}"
    args = {"x": dice.randint(0, 2)} if rolled < 0.85 else {"y": "a"}
    return call(name, args, id=dice.choice([None, None, "again"]))


def _maker(world: World, dice: random.Random, *, helper: bool = False) -> Callable[..., Agent]:
    """The agent of a seed, to be made once for each process that drives its run."""
    tools_dice, compacts = dice.random(), dice.random() < 0.5
    budget = dice.choice([None, None, 0.02])
    settings: dict[str, Any] = {
        "system": "You help.",
        "prices": {"m": Price(input=1, output=2)},
        "hook_timeout_s": 0.01,
        "max_turns": 3 if helper else 6,
        "budget_usd": budget,
        "max_output_tokens": 200 if budget else dice.choice([None, 200]),
        "loop_limit": dice.choice([None, 2, 3]),
        "max_parallel_tools": dice.choice([1, 2, 10, None]),
        "max_tool_calls": dice.choice([None, None, 6]),
        "offload_over_chars": 2_500 if dice.random() < 0.4 else None,
        "max_context_tokens": dice.choice([9_000, 12_000] if compacts else [None, None, 12_000]),
        "compaction": Compaction(trigger=0.15, keep_turns=1) if compacts else None,
    }
    if dice.random() < 0.3:
        settings |= {"output_type": Answer, "output_retries": 2}
    if dice.random() < 0.6:
        settings["hooks"] = [Rules(world)]
    if dice.random() < 0.67:
        settings["approve"] = _approver(world)
    counts = dice.random() < 0.5
    inner = None if helper or dice.random() < 0.65 else _maker(world, dice, helper=True)

    def make(journal: MemoryJournal, dice: random.Random) -> Agent:
        provider = _model(world, dice)
        if counts:
            provider.count_tokens = _counter(world)  # type: ignore[attr-defined]
        tools = [_tool(f"t{n}", world, random.Random(tools_dice + n)) for n in range(3)]
        if inner is not None:
            tools.append(inner(journal, dice).as_tool(name="helper", description="Helps."))
        return Agent("m", provider=provider, tools=tools, journal=journal, **settings)

    return make


def _approver(world: World) -> Any:
    async def approve(call: ToolCall, ctx: ToolContext) -> Any:
        if world.roll() < 0.2:
            await asyncio.sleep(9)  # longer than hook_timeout_s
        return world.dice.choice([True, True, False, Approve(by="ana"), Deny("no", retry=True)])

    return approve


def _counter(world: World) -> Any:
    async def count(request: Any) -> int | None:
        rolled = world.roll()
        return None if rolled < 0.2 else (10**6 if rolled < 0.35 else 50)

    return count


async def _drive(agent: Agent, dice: random.Random, *, begins: bool, cancelled: bool) -> None:
    """Run it until it ends, or until the people around it have answered often enough."""
    cancel = asyncio.Event() if cancelled else None
    if cancel is not None:
        cancel.set()
    asks = dice.choice(["go", ["Read this: ", Outside("a mail", "mail"), " and answer."]])
    then: dict[str, Any] = {}
    for turn in range(12):
        try:
            result = await agent.arun(
                asks if begins and turn == 0 else None, run_id="r", cancel=cancel, **then
            )
        except (MeshloopError, ValueError):  # it cannot go on: its log is a log all the same
            return
        said, then = dice.random() < 0.8, {}
        if result.finished:
            if result.stop_reason not in RAISED or not said:
                return
            then = {"raise_limits": RAISED[result.stop_reason]}
        elif result.stop_reason is StopReason.NEEDS_APPROVAL and said:
            kinds = [True, False, Approve(by="ana"), Deny("not this one", by="bo")]
            then = {"approvals": {c.id: dice.choice(kinds) for c in result.pending_approvals}}
        elif result.stop_reason is StopReason.OUTCOME_UNKNOWN and said:
            then = {"outcomes": {c.id: "It was done." for c in result.unknown_outcomes}}


class Tally:
    """What the replays of a batch found."""

    def __init__(self) -> None:
        self.replayed, self.refused, self.changed = 0, Counter[str](), list[str]()
        self.types: set[str] = set()
        self.waited, self.below = 0, 0  # replays of a run that waited, and of an agent's below

    async def replay(self, world: World, agent: Agent, log: list[Record], what: str) -> None:
        self.types |= {record.event.type for record in log}
        world.closed = True
        try:
            found = await areplay(agent, log)
            if found.ok and log[-1].event.type == "run_finished":
                case = Golden.from_json((await Golden.arecord(agent, log, name="case")).to_json())
                found = await case.areplay(agent)
        except ReplayError as exc:
            assert "cannot be replayed" in str(exc), f"{what}: {exc}"
            self.refused[str(exc).partition(": ")[2]] += 1
            return
        finally:
            world.closed = False
        self.replayed += 1
        self.waited += any(record.event.type == "children_waiting" for record in log)
        self.below += log[0].event.run_id != "r"
        if not found.ok:
            self.changed.append(f"{what}: {found.text()}")


async def _one(seed: int, tally: Tally) -> None:
    dice, world = random.Random(seed), World(seed + 1)
    make, journal = _maker(world, dice), MemoryJournal()
    agent = make(journal, dice)
    await _drive(agent, dice, begins=True, cancelled=False)
    log = await journal.load("r")
    await tally.replay(world, agent, log, f"seed {seed}, whole")
    for cut in range(1, len(log)):
        await tally.replay(world, agent, log[:cut], f"seed {seed}, cut off after {cut}")
        if dice.random() < 0.3:
            later = MemoryJournal()
            for record in log[:cut]:
                await later.append("r", record)
            if dice.random() < 0.5:  # the runs of the agent below survived, as they do on a disk
                for run_id in journal.run_ids()[1:]:
                    for record in await journal.load(run_id):
                        await later.append(run_id, record)
            heir = make(later, dice)
            await _drive(heir, dice, begins=False, cancelled=dice.random() < 0.3)
            went_on = await later.load("r")
            await tally.replay(world, heir, went_on, f"seed {seed}, taken over after {cut}")
    helper = agent.toolbox.get("helper")
    for run_id in journal.run_ids():
        if run_id != "r" and isinstance(helper, AgentTool):
            log = await journal.load(run_id)
            for cut in range(1, len(log) + 1):
                what = f"seed {seed}, the helper's, cut off after {cut}"
                await tally.replay(world, helper.agent, log[:cut], what)


@pytest.fixture(scope="module")
def seen() -> dict[int, Tally]:
    return {}


@pytest.mark.proof(SAME)
@pytest.mark.asyncio
@pytest.mark.parametrize("batch", range(BATCHES))
async def test_runs_made_at_random_replay_as_recorded_or_are_refused(batch, seen, monkeypatch):
    """No run is called changed when nothing changed, whatever was in it and wherever it was cut off. A refusal is allowed only for a reason with a name, and has to be the exception."""

    async def no_wait(seconds: float) -> None:
        return None

    monkeypatch.setattr(meshloop.agent, "_sleep", no_wait)
    seen[batch] = tally = Tally()
    for seed in range(batch * SEEDS, (batch + 1) * SEEDS):
        await _one(seed, tally)
    assert not tally.changed, "\n\n".join(tally.changed[:3])
    assert tally.replayed > 5 * tally.refused.total(), tally.refused


def test_the_random_runs_held_every_event_a_log_can_hold(seen):
    """Runs in which nothing happened would all replay. So between them they must have had everything: summaries, raised limits, checks, answers sent back, costs of a call, waiting agents."""
    if len(seen) < BATCHES:
        pytest.skip("it looks at what all the batches made, and not all of them ran")
    union, *_ = get_args(Event)
    every = {event.model_fields["type"].default for event in get_args(union)}
    made = set[str]().union(*(tally.types for tally in seen.values()))
    # Only a queue's worker picks a run up, and there is none here.
    assert every - made <= {"run_picked_up"}, every - made
    assert sum(tally.waited for tally in seen.values()) > 50
    assert sum(tally.below for tally in seen.values()) > 100
