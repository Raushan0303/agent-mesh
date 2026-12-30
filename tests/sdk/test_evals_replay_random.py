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
import contextlib
import itertools
import random
import re
import zlib
from collections import Counter
from collections.abc import AsyncIterator, Callable
from typing import Any, ClassVar, get_args

import pytest
import pytest_asyncio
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
    _costs,
    tool,
)
from meshloop._subagent import AgentTool
from meshloop.context import DEFAULT_INSTRUCTION, Compaction
from meshloop.evals import Golden, areplay
from meshloop.events import Event
from meshloop.guard import Outside
from meshloop.testing import FakeLLM, call, calls, refusal, reply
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


@pytest_asyncio.fixture(autouse=True)
async def _a_clock_that_only_waits_move(monkeypatch: pytest.MonkeyPatch) -> None:
    """The loop's clock stands still while anything can run, and then goes to the next timer at once. So a seed makes the same runs on a slow machine as on a fast one. The tools and their checks are async for the same reason: a thread is done whenever it is."""
    loop: Any = asyncio.get_running_loop()
    now, select = loop.time(), loop._selector.select

    def skip(timeout: float | None) -> Any:
        nonlocal now
        now += timeout or 0.0
        return select(timeout and 0)

    monkeypatch.setattr(loop, "time", lambda: now)
    monkeypatch.setattr(loop._selector, "select", skip)


class Reached(BaseException):
    """A replay reached the world. Not an ``Exception``, so no part of the loop can swallow it."""


class World:
    """What the agent of a seed reaches: it answers at random, and never during a replay."""

    def __init__(self, seed: int) -> None:
        self.dice = random.Random(seed)
        self.closed = False
        self.summaries = False  # the model knows when it is asked for a summary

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
    asked = re.sub(r"r-[0-9a-f]+", "", call.arguments)  # a handle comes from the id of the run
    return zlib.crc32((call.name + asked).encode()) % 9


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

    async def check(args: Any, ctx: ToolContext) -> Any:
        await asyncio.sleep(0)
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
    if dice.random() < 0.3:
        settings["max_cost_usd"] = 0.004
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
        if world.summaries and _asks_for_a_summary(request):
            return _summary(dice, usage)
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


def _asks_for_a_summary(request: Any) -> bool:
    return str(getattr(request.messages[-1], "content", "")) == DEFAULT_INSTRUCTION


def _summary(dice: random.Random, usage: Usage) -> Any:
    """A summary, or one of the replies that are none."""
    ended = dice.choice(["stop"] * 4 + ["length", "length", "content_filter", "refusal", "empty"])
    if ended == "refusal":
        return refusal(usage=usage)
    text = "" if ended == "empty" else "a summary of what was done"
    return reply(text, usage=usage, finish_reason="stop" if ended == "empty" else ended)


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


def _maker(
    world: World, dice: random.Random, *, helper: bool = False, **more: Any
) -> Callable[..., Agent]:
    """The agent of a seed, to be made once for each process that drives its run. ``more``: settings
    that are not left to the seed."""
    tools_dice, compacts = dice.random(), dice.random() < 0.5
    budget = dice.choice([None, None, 0.02])
    settings: dict[str, Any] = {
        "system": "You help.",
        "prices": {"m": Price(input=1, output=2)},
        "hook_timeout_s": 0.01,
        "max_turns": 3 if helper else (12 if compacts else 6),  # a summary needs old turns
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
    settings |= more
    counts = dice.random() < 0.5
    inner = None if helper or dice.random() < 0.65 else _maker(world, dice, helper=True, **more)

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


def _forget() -> None:
    """What a process had in memory only is gone when another one goes on with its run."""
    _costs._runs.clear()
    _costs._waiting.clear()


async def _one(seed: int, tally: Tally, *, summaries: bool = False, **more: Any) -> bool:
    """Drives the run of a seed and replays it, whole, cut off anywhere and taken over by another
    process. With ``summaries`` only a run that got a summary it could not use counts."""
    dice, world = random.Random(seed), World(seed + 1)
    world.summaries = summaries
    make, journal = _maker(world, dice, **more), MemoryJournal()
    agent = make(journal, dice)
    await _drive(agent, dice, begins=True, cancelled=False)
    log = await journal.load("r")
    if summaries and all(record.event.type != "compaction_failed" for record in log):
        return False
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
            _forget()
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
    return True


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


@pytest.mark.proof(SAME)
@pytest.mark.asyncio
@pytest.mark.parametrize(
    "seed", [13, 28, 38, 120, 126, 226, 236, 272, 283, 424, 558, 1227, 1558, 1882]
)
async def test_a_run_whose_agents_a_crash_cut_off_replays_as_recorded(seed, monkeypatch):
    """The next process writes down how those agents stood, and goes on with them before any other call. A replay took each of these runs for one that had changed: it put the calls in their usual order, or asked a person first."""

    async def no_wait(seconds: float) -> None:
        return None

    monkeypatch.setattr(meshloop.agent, "_sleep", no_wait)
    tally = Tally()
    await _one(seed, tally)
    assert not tally.changed, "\n\n".join(tally.changed[:3])


@pytest.mark.proof(SAME)
@pytest.mark.asyncio
@pytest.mark.parametrize("batch", range(4))
async def test_runs_whose_summaries_come_to_nothing_replay_as_recorded(batch, monkeypatch):
    """The model writes summaries, and some are cut off, filtered, declined or empty. In the runs above it never did: it was asked for one with the tools in front of it, and answered with a call."""

    async def no_wait(seconds: float) -> None:
        return None

    monkeypatch.setattr(meshloop.agent, "_sleep", no_wait)
    tally = Tally()
    small = {  # a window in which old turns have to be summed up
        "max_turns": 12,
        "max_context_tokens": 9_000,
        "compaction": Compaction(trigger=0.15, keep_turns=1),
        "budget_usd": None,
    }
    runs, seeds = 0, iter(range(5_000 + 1_000 * batch, 6_000 + 1_000 * batch))
    while runs < 3:  # most runs end before that, so more are drawn
        runs += await _one(next(seeds), tally, summaries=True, **small)
    assert not tally.changed, "\n\n".join(tally.changed[:3])
    assert tally.replayed > 5 * tally.refused.total(), tally.refused
    assert {"context_compacted", "compaction_failed"} <= tally.types


@pytest.mark.proof(SAME)
@pytest.mark.asyncio
@pytest.mark.parametrize("seed", [1383, 1489])
async def test_a_cost_counts_in_a_replay_when_it_did_in_the_run(seed, monkeypatch):
    """A read reported its cost while it ran, beside an earlier call that a crash had cut off, and the replay counted it before the read began. Or a tool said "blocked" and named a cost, and the replay took that for a hook's word and left the cost out. The budget then stopped the run at another step."""

    async def no_wait(seconds: float) -> None:
        return None

    monkeypatch.setattr(meshloop.agent, "_sleep", no_wait)
    tally = Tally()
    await _one(seed, tally)
    assert not tally.changed, "\n\n".join(tally.changed[:3])


@pytest.mark.proof(SAME)
@pytest.mark.asyncio
@pytest.mark.parametrize("places", [2, None])
async def test_runs_made_at_random_whose_calls_act_side_by_side_replay_as_recorded(
    places, monkeypatch
):
    """Payments that need not take turns, two at a time or all at once. One whose end nobody knows gives its place to the next, and one that ends the run does so while others still work."""

    async def no_wait(seconds: float) -> None:
        return None

    monkeypatch.setattr(meshloop.agent, "_sleep", no_wait)
    tally = Tally()
    for seed in [*range(8), 50, 157, 247]:
        await _one(seed, tally, sequential_side_effects=False, max_parallel_tools=places)
    assert not tally.changed, "\n\n".join(tally.changed[:3])
    assert tally.replayed > 5 * tally.refused.total(), tally.refused


class Three:
    """A reply whose three calls change the outside world side by side, two at a time: ``a``, ``b``, and a third that waits for a free place. One of the first two goes on until the other is over. No clock and no dice."""

    def __init__(
        self, third: str, slow: str, *, checked: bool, idempotent: bool, most: Any
    ) -> None:
        self.asks = [("act", {"id": "a"}), ("act", {"id": "b"}), *self.THIRD[third]]
        self.slow, self.over, self.cancel = slow, asyncio.Event(), asyncio.Event()
        self.cancels = False
        self.flags: dict[str, Any] = {"idempotent": idempotent, "max_cost_usd": most}
        if checked:
            self.flags["verify"] = self.check

    THIRD: ClassVar[dict[str, list[tuple[str, dict[str, str]]]]] = {
        "bad arguments": [("act", {"no": "c"})],
        "approval": [("ask", {"id": "c"})],
        "approval, bad arguments": [("ask", {"no": "c"})],
    }

    async def check(self, args: Any, ctx: ToolContext) -> Any:
        return did_not_happen("not there")

    def agent(self, journal: MemoryJournal) -> Agent:
        async def act(id: str) -> str:
            if id == self.slow:
                await self.over.wait()
            else:
                if self.cancels:
                    self.cancel.set()
                self.over.set()
            return f"did {id}"

        async def ask(id: str) -> str:
            return "ok"

        def answers(request: Any) -> Any:
            if request.messages[-1].role == "tool":
                return reply("done", cost_usd=0.0)
            named = zip("abc", self.asks, strict=True)
            return calls(*(call(name, args, id=one) for one, (name, args) in named), cost_usd=0.0)

        return Agent(
            "m",
            provider=FakeLLM(*[answers] * 9),
            tools=[
                tool(act, description="Acts.", side_effect=True, **self.flags),
                tool(ask, description="Asks.", requires_approval=True),
            ],
            journal=journal,
            budget_usd=1.0,
            max_output_tokens=9,
            prices={"m": Price(input=0, output=0)},
            sequential_side_effects=False,
            max_parallel_tools=2,
        )

    async def run(self, journal: MemoryJournal) -> tuple[Agent, list[Record]]:
        agent, cancel = self.agent(journal), self.cancel
        begins = not await journal.load("r")
        result = await agent.arun("go" if begins else None, run_id="r", cancel=cancel)
        while not result.finished:
            result = await agent.arun(
                run_id="r",
                approvals={asked.id: True for asked in result.pending_approvals},
                outcomes={asked.id: "Done." for asked in result.unknown_outcomes},
                cancel=cancel,
            )
        return agent, await journal.load("r")

    async def runs(self) -> AsyncIterator[tuple[str, Agent, list[Record]]]:
        """The run, cut off after each record, and as another process ended it from there."""
        agent, log = await self.run(MemoryJournal())
        yield "whole", agent, log
        self.over.set()
        for cut in range(3, len(log)):
            yield f"cut off after {cut}", agent, log[:cut]
            for cancelled in (False, True):
                self.cancel = asyncio.Event()
                if cancelled:
                    self.cancel.set()
                later = MemoryJournal()
                for record in log[:cut]:
                    await later.append("r", record)
                heir, went_on = await self.run(later)
                yield f"taken over after {cut}, cancelled: {cancelled}", heir, went_on


@pytest.mark.proof(SAME)
@pytest.mark.asyncio
@pytest.mark.parametrize("cancels", [False, True], ids=["to-the-end", "cancelled"])
@pytest.mark.parametrize("third", Three.THIRD)
async def test_three_calls_that_act_side_by_side_replay_as_recorded(third, cancels):
    """The process died, or a cancel came, while two of them ran and the third waited for its place, or a person was asked about one before the third began. A replay took that for a changed loop, and later refused some of these runs: it could not tell which calls had begun. Now the log says where another process went on."""
    replayed = 0
    for slow, checked, idempotent, most in itertools.product(
        "ab", (False, True), (False, True), (None, 0.01)
    ):
        three = Three(third, slow, checked=checked, idempotent=idempotent, most=most)
        three.cancels = cancels
        async for how, agent, log in three.runs():
            what = f"slow {slow}, checked {checked}, idempotent {idempotent}, {most}: {how}"
            found = await areplay(agent, log)
            assert found.ok, f"{what}: {found.text()}"
            replayed += 1
    assert replayed > 100


# Crews whose runs a replay took for changed ones until it knew one more thing, and some more.
CREWS = {
    "any": [*range(20), 37, 41, 67, 73],
    "known": [107, 112, 133, 162, 208, 220, 231, 233, 237, 413, 446, 449, 1709],
    "rare": [1925, 1937, 2442, 2734],
    "torn": [*range(15), 231, 237, 518, 562],
}


class Torn(MemoryJournal):
    """A journal whose process can die at a write: that one is lost, and so is every later one."""

    left: int | None = None  # writes until then
    died = False

    async def append(self, run_id: str, record: Record) -> None:
        self.died = self.died or self.left == 0
        if self.died:
            raise OSError("the process died")
        if self.left is not None:
            self.left -= 1
        await super().append(run_id, record)


class Crew:
    """A run with a budget that hands work to agents, some of which hand it on, and in the same reply reads, pays and asks for an approval. Each of them can stand still, until the process dies. ``torn``: it can also die at any write."""

    def __init__(self, seed: int, *, torn: bool = False, **settings: Any) -> None:
        dice = random.Random(f"crew {seed}")
        agents = dice.randint(1, 4)
        self.dice, self.torn, self.journal = dice, torn, Torn()
        self.leads = [dice.random() < 0.3 for _ in range(agents)]
        self.steps = [dice.choice([0, 1, 3, 8, 30]) for _ in range(agents)]
        self.budget = dice.choice([0.1, 0.25, 0.5, 3.0])
        self.most = dice.choice([0.02, 0.06])
        self.acts = settings.pop("acts", dice.random() < 0.4)
        self.settings: dict[str, Any] = {
            # Agents that act side by side have a test of their own.
            "sequential_side_effects": self.acts or dice.random() < 0.6,
            "max_parallel_tools": dice.choice([None, None, 1, 2]),
            "loop_limit": None,
            "max_turns": 99,
            "max_output_tokens": 10,
            **settings,
        }
        asked = [("lead" if leads else "work", str(n)) for n, leads in enumerate(self.leads)]
        for name, most in (("read", 3), ("pay", 4), ("send", 1)):
            asked += [(name, f"{name}{n}") for n in range(dice.randint(0, most))]
        dice.shuffle(asked)
        self.asked = asked
        below = [f"{n}{end}" for n, leads in enumerate(self.leads) if leads for end in "ab"]
        self.names = below + [task for name, task in asked if name != "lead"]
        self.still: dict[str, int] | None = None  # who stands still, and at which step
        self.moved = 0

    async def _hold(self, task: str, step: int = 0) -> None:
        self.moved += 1
        if self.still is not None and step >= self.still.get(task, 1_000):
            await asyncio.Event().wait()

    def agent(self, kind: str = "boss") -> Agent:
        async def step(input: str) -> str:
            task, number = input.split("/")
            await self._hold(task, int(number))
            return "ok"

        async def simple(input: str) -> str:
            await self._hold(input)
            return f"did {input}"

        async def pay(input: str, ctx: ToolContext) -> str:
            ctx.report_cost(self.most * (1 if int(input[-1]) % 2 else 0.2))
            return await simple(input)

        def works(request: Any) -> Any:
            task = str(request.messages[0].content)
            done = sum(message.role == "tool" for message in request.messages)
            if done == self.steps[int(task[0])]:
                return reply(f"report {task}", cost_usd=0.01)
            return calls(call("step", {"input": f"{task}/{done}"}, id=f"s{done}"), cost_usd=0.01)

        def asks(request: Any) -> Any:
            if request.messages[-1].role == "tool":
                return reply("done", cost_usd=0.0)
            task = str(request.messages[0].content)
            asked = self.asked if kind == "boss" else [("work", task + end) for end in "ab"]
            return calls(*(call(n, {"input": t}, id=f"c{t}") for n, t in asked), cost_usd=0.0)

        def make(tools: list[Any], script: Any, **settings: Any) -> Agent:
            settings = {**self.settings, "prices": {"m": Price(input=0, output=1000)}, **settings}
            provider = FakeLLM(*[script] * 999)
            return Agent("m", provider=provider, tools=tools, journal=self.journal, **settings)

        if kind == "work":
            return make(
                [tool(step, description="A step.", side_effect=self.acts, idempotent=self.acts)],
                works,
            )
        tools: list[Any] = [self.agent("work").as_tool("work", "Works.")]
        free = {"prices": {"m": Price(input=0, output=0)}}
        if kind == "lead":
            return make(tools, asks, **free)
        tools += [
            self.agent("lead").as_tool("lead", "Leads."),
            tool(simple, name="read", description="Reads."),
            tool(pay, description="Pays.", max_cost_usd=self.most),
            tool(
                simple, name="send", description="Sends.", requires_approval=True, idempotent=True
            ),
        ]
        return make(tools, asks, budget_usd=self.budget, **free)

    async def _go_on(self, cancel: asyncio.Event | None = None) -> Any:
        begins = not await self.journal.load("r")
        result = await self.agent().arun("go" if begins else None, run_id="r", cancel=cancel)
        # A side effect that every process died in is not run again: a person has to look.
        while not result.finished and result.stop_reason is not StopReason.OUTCOME_UNKNOWN:
            approvals = {asked.id: True for asked in result.pending_approvals}
            result = await self.agent().arun(run_id="r", approvals=approvals, cancel=cancel)
        return result

    async def die(self, number: int) -> None:
        """Go on until nothing moves any more, and end as a dying process does."""
        self.still = {
            name: number + self.dice.randint(0, 3) if name[0].isdigit() else 0
            for name in self.names
            if self.dice.random() < 0.5
        }
        if self.torn and self.dice.random() < 0.5:
            self.journal.left = self.dice.randint(1, 40)
        task = asyncio.ensure_future(self._go_on())
        before = -1
        while not task.done() and before != self.moved and not self.journal.died:
            before = self.moved
            for _ in range(300):
                await asyncio.sleep(0)
        self.journal.died = self.torn  # nor does it write anything as it ends
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        self.still, self.journal.left, self.journal.died = None, None, False
        _forget()

    async def run(self, *, cancelled: bool) -> Any:
        """The whole run: one process or more that die, and one that goes on to the end."""
        for number in range(self.dice.randint(1, 3)):
            await self.die(number)
        cancel = asyncio.Event()
        if cancelled:
            cancel.set()
        return await asyncio.wait_for(self._go_on(cancel), 30)

    async def ended(self) -> list[tuple[str, Agent, list[Record]]]:
        """Each run of theirs that ended: its task, its agent and its log."""
        found = []
        for run_id in self.journal.run_ids():
            log = await self.journal.load(run_id)
            task = str(log[0].event.input)
            leads = task != "go" and len(task) == 1 and self.leads[int(task)]
            agent = self.agent("boss" if task == "go" else "lead" if leads else "work")
            if log[-1].event.type == "run_finished":
                found.append((task, agent, log))
        return found


@pytest.mark.proof(SAME)
@pytest.mark.asyncio
@pytest.mark.parametrize("cancelled", [False, True], ids=["to-the-end", "cancelled"])
@pytest.mark.parametrize("crews", CREWS)
async def test_a_team_that_processes_died_under_replays_as_recorded(crews, cancelled):
    """Agents, slow reads, paid calls and an approval in one reply, each as far as it got when the process died, once or more. The next process does other things first than one that never died, and the log says only what it did."""
    changed: list[str] = []
    ended = 0
    for seed in CREWS[crews]:
        crew = Crew(seed, torn=crews == "torn")
        result = await crew.run(cancelled=cancelled)
        for task, agent, log in await crew.ended():
            found = await areplay(agent, log)
            if not found.ok:
                changed.append(f"crew {seed}, the run of {task}: {found.text()}")
        ended += result.finished  # the others wait for a person: nobody knows what a call did
    assert not changed, "\n\n".join(changed[:3])
    assert ended > len(CREWS[crews]) / 2


@pytest.mark.proof(SAME)
@pytest.mark.asyncio
@pytest.mark.parametrize("cancelled", [False, True], ids=["to-the-end", "cancelled"])
async def test_a_team_that_acts_side_by_side_replays_as_recorded(cancelled):
    """Agents that change the outside world, all at the same time, when the process dies or a cancel comes. None is refused either: what each process did is in the log."""
    replayed = 0
    for seed in [*range(40), 80, 135, 141, 142, 363, 398, 1012]:
        torn = seed in (80, 135, 141, 142, 1012)
        crew = Crew(seed, torn=torn, acts=True, sequential_side_effects=False)
        await crew.run(cancelled=cancelled)
        for task, agent, log in await crew.ended():
            found = await areplay(agent, log)
            assert found.ok, f"crew {seed}, the run of {task}: {found.text()}"
            replayed += 1
    assert replayed > 40


@pytest.mark.asyncio
@pytest.mark.parametrize("change", [{"most": None}, {"acts": True}, {"acts": False}], ids=str)
async def test_a_team_that_changed_after_its_processes_died_still_gets_an_answer(change):
    """The log says that a paid call started again before others ended, and today's tool names no most, or its agents now act. The replay waited for that start for ever, or wrote down that an agent waits that was over by then."""
    changed = 0
    for seed in (4, 7, 17, 19, 25):
        crew = Crew(seed, torn=True)
        await crew.run(cancelled=False)
        vars(crew).update(change)
        for _, agent, log in await crew.ended():
            with contextlib.suppress(ReplayError):  # that is an answer too
                changed += not (await asyncio.wait_for(areplay(agent, log), 30)).ok
    assert changed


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
