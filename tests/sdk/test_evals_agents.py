"""Evals of an agent that runs other agents (``Agent.as_tool``): what they cost, and who they were.

An agent used as a tool has a log of its own, and the log of its caller learns what it cost only
when the call ends or waits. These tests cut a trial off in between, in every way an eval can end
(a budget, a timeout, a crash after any record, SIGKILL), and compare what the eval then says and
spends with a count of the logs that shares no code with it.
"""

from __future__ import annotations

import asyncio
import dataclasses
import json
import random
import signal
import subprocess
import sys
import textwrap
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from pydantic import BaseModel

from meshloop import (
    Agent,
    ConfigError,
    Hooks,
    JsonlJournal,
    MemoryJournal,
    Price,
    ProviderError,
    ReplayError,
    StopReason,
    ToolContext,
    tool,
)
from meshloop.context import Compaction
from meshloop.evals import (
    Case,
    DirectoryStore,
    MemoryStore,
    Outcome,
    Report,
    Setup,
    Suite,
    contains,
    final_state,
    judge,
)
from meshloop.evals._family import Member, active_ms, family, is_named, lost_below
from meshloop.evals.runner import Runner, Settings, _check_halt, _Halt, agent_key
from meshloop.events import RunStarted, load_record
from meshloop.journal import Journal
from meshloop.testing import FakeLLM, call, calls, reply
from meshloop.tools import ToolResult
from meshloop.types import AssistantMessage, ModelRequest, ModelResponse
from tests.sdk.test_evals import REPO, load_module

pytestmark = pytest.mark.asyncio

TIMEOUT_S = 90.0  # only turns a hang into a failure
COST = 0.001  # what each scripted reply costs
PRICED: dict[str, Any] = {"prices": {"fake": Price(input=1, output=1)}, "max_output_tokens": 100}
COUNTED = (
    "a suite's budget and report count what a trial's agent and every agent it runs (as_tool, "
    "arun(parent=ctx)) have spent, each once, also when a budget stop, a timeout or a SIGKILL cut "
    "the trial off inside one of them"
)


class Crash(BaseException):
    """The process dies here, as far as the eval can tell."""


class CrashAfter(Hooks):
    """Dies once, right after the given record was stored, whichever agent wrote it."""

    def __init__(self, record: int) -> None:
        self.left = record

    def on_event(self, run_id: str, record: Any) -> None:
        self.left -= 1
        if self.left == 0:
            raise Crash


def model(*steps: Any) -> FakeLLM:
    """Replies by how many the conversation already holds, so a resumed run gets the next one."""

    def respond(request: ModelRequest) -> ModelResponse:
        step = steps[sum(isinstance(m, AssistantMessage) for m in request.messages)]
        return calls(*step(), cost_usd=COST) if callable(step) else reply(step, cost_usd=COST)

    return FakeLLM(*[respond] * 400)


def ask(*names: str) -> Callable[[], list[Any]]:
    """A reply that calls these tools. The ids are the same in every process, as in a log."""
    return lambda: [
        call(name.partition(" ")[0], {"input": f"job {i}"}, id=f"{name}-{i}")
        for i, name in enumerate(names)
    ]


@tool
def stamp(input: str) -> ToolResult:
    """Stamp a page, for a fee."""
    return ToolResult("stamped", cost_usd=0.0007)


def office(journal: Journal, hooks: Any = (), *, own_id: bool = False, **settings: Any) -> Agent:
    """An agent that runs two clerks side by side, each of whom runs an intern, and that has a tool
    of its own which runs a runner and does not say what that cost. ``own_id``: nor does it give
    that run the id that follows from the call."""
    shared: dict[str, Any] = {"journal": journal, "hooks": list(hooks), **PRICED}
    intern = Agent("fake", provider=model(ask("stamp"), "filed"), tools=[stamp], **shared)
    clerk = Agent(
        "fake",
        provider=model(ask("intern", "stamp"), "typed"),
        tools=[intern.as_tool("intern", "Files."), stamp],
        **shared,
    )
    runner = Agent("fake", provider=model(ask("stamp"), "brought"), tools=[stamp], **shared)

    @tool
    async def errand(input: str, ctx: ToolContext) -> str:
        """Run an errand."""
        run_id = f"{ctx.run_id}/errand" if own_id else None
        return (await runner.arun(input, run_id=run_id, parent=ctx)).answer or ""

    tools = [clerk.as_tool("clerk", "Types."), errand, stamp]
    steps = model(ask("clerk one", "clerk two", "errand", "stamp"), "shipped")
    return Agent("fake", provider=steps, tools=tools, **{**shared, **settings})


# Replies: the office 2, each clerk 2, each intern 2, the runner 2. Stamps: one in each of six runs.
WHOLE = 12 * COST + 6 * 0.0007
RECORDS = 60  # more than such a trial writes


def office_suite(hooks: Any = (), **settings: Any) -> Suite:
    case = Case("c", "Ship it.", expect=contains("shipped"))
    return Suite("s", [case], agent=lambda setup: office(setup.journal, hooks, **settings))


async def run(suite: Suite, **settings: Any) -> Report:
    async with asyncio.timeout(TIMEOUT_S):
        return await suite.arun(**settings)


def runner_of(store: Any, suite: Suite, **settings: Any) -> Runner:
    checked: dict[str, Any] = {
        "trials": 1,
        "k": 1,
        "concurrency": 1,
        "budget_usd": None,
        "timeout_s": TIMEOUT_S,
    }
    return Runner(suite, Settings.check(**{**checked, **settings}), store)


async def on_the_books(store: Any, suite: Suite, **settings: Any) -> tuple[Report, float]:
    """An eval's report, and what it says it has spent."""
    runner = runner_of(store, suite, **settings)
    async with asyncio.timeout(TIMEOUT_S):
        report = await runner.run()
    return report, runner.spend.spent


async def spent(journal: MemoryJournal) -> float:
    return cost_of([[r.event for r in await journal.load(run)] for run in journal.run_ids()])


def spent_in(store: Path) -> float:
    def event(line: str) -> Any:
        fields = json.loads(line)
        return load_record(json.dumps({k: v for k, v in fields.items() if k != "crc"})).event

    files = (store / "runs").glob("*.jsonl")
    return cost_of([[event(line) for line in file.read_text().splitlines()] for file in files])


def cost_of(logs: list[list[Any]]) -> float:
    """What some runs cost, by a count of its own: each reply, each call that got no reply at its
    reservation, and each fee that is not the cost of another run."""
    total = 0.0
    for log in logs:
        reserved = 0.0
        for event in log:
            if event.type == "model_requested":
                total, reserved = total + reserved, event.reserved_usd
            elif event.type == "model_responded":
                total, reserved = total + event.cost_usd, 0.0
            elif event.type in ("tool_finished", "tool_spent") and event.child_run_id is None:
                total += event.cost_usd
        total += reserved
    return total


# ---- what they cost ----------------------------------------------------------------------------


async def test_a_trial_that_runs_agents_costs_what_all_of_them_did():
    """The control: nothing is cut off, and the report counts each run once, the one that nobody reported a cost for included."""
    store = MemoryStore()
    report, counted = await on_the_books(store, office_suite())
    assert report.passed == 1
    assert await spent(store.journal) == pytest.approx(WHOLE)
    assert report.cost_usd == pytest.approx(WHOLE) and counted == pytest.approx(WHOLE)
    again, counted = await on_the_books(store, office_suite())
    assert again.cost_usd == pytest.approx(WHOLE) and counted == pytest.approx(WHOLE)


@pytest.mark.proof(COUNTED)
@pytest.mark.parametrize("own_id", [False, True], ids=["the calls' ids", "an id of its own"])
async def test_a_trial_cut_off_after_any_record_costs_what_its_logs_say(own_id):
    """A crash after each record of a trial in turn, in whichever of its six agents that was. The next eval first counts the store: with its budget spent it runs nothing, and says what the crash left. The one after that goes on, and in the end every dollar in the logs is in the report and in the suite's spend, once."""
    crashed = 0
    for cut in range(1, RECORDS):
        store = MemoryStore()
        try:
            await on_the_books(store, office_suite([CrashAfter(cut)], own_id=own_id))
        except Crash:
            crashed += 1
        else:
            break  # the trial is shorter than that
        left = await spent(store.journal)
        ended = (await store.journal.load("eval/s/c/0"))[-1].event.type == "run_finished"
        if left > 0 and not ended:  # one that ended needs no money to be graded
            stopped, counted = await on_the_books(
                store, office_suite(own_id=own_id), budget_usd=left / 2
            )
            assert [u.reason for u in stopped.unfinished] == ["budget"], cut
            assert stopped.cost_usd == pytest.approx(left), cut
            assert counted == pytest.approx(left), cut
            assert await spent(store.journal) == pytest.approx(left), cut
        done, counted = await on_the_books(store, office_suite(own_id=own_id))
        whole = await spent(store.journal)
        assert done.passed == 1 and whole >= WHOLE - 1e-9, cut
        assert done.cost_usd == pytest.approx(whole) and counted == pytest.approx(whole), cut
    assert crashed > 40


@pytest.mark.proof(COUNTED)
async def test_the_same_budget_is_not_spent_again_by_the_next_eval(tmp_path):
    """The budget runs out inside the agent that the agent runs. Before, each new eval counted the few replies of the caller alone, and spent the whole budget again."""
    replies: list[str] = []

    def step(request: ModelRequest) -> ModelResponse:
        replies.append("paid")
        return calls(call("stamp", {"input": "x"}, id=f"s{len(replies)}"), cost_usd=COST)

    def agent(setup: Setup) -> Agent:
        shared: dict[str, Any] = {"journal": setup.journal, "max_turns": 90, "loop_limit": None}
        clerk = Agent("fake", provider=FakeLLM(*[step] * 90), tools=[stamp], **shared, **PRICED)
        tools = [clerk.as_tool("clerk", "Types.")]
        return Agent("fake", provider=model(ask("clerk")), tools=tools, **shared, **PRICED)

    suite = Suite("s", [Case("c", "Go.", expect=contains("x"))], agent=agent)
    for _ in range(4):
        report = await run(suite, store=tmp_path, budget_usd=0.02)
        assert report.unfinished and report.cost_usd == pytest.approx(0.02, abs=COST + 0.0007)
        assert spent_in(tmp_path) == pytest.approx(report.cost_usd)


@pytest.mark.proof(COUNTED)
async def test_agents_started_side_by_side_under_ids_of_their_own_are_all_counted(tmp_path):
    """Three runs start at once, each under an id that no other log names, and the budget ends the trial inside them. The ids are in the trial's record on the disk, so each later eval of the same budget knows of all three and pays for nothing."""

    def agent(setup: Setup) -> Agent:
        shared: dict[str, Any] = {"journal": setup.journal, "loop_limit": None, **PRICED}
        steps = [ask(f"stamp {n}") for n in range(30)]
        clerk = Agent("fake", provider=model(*steps), tools=[stamp], max_turns=30, **shared)

        @tool
        async def helper(input: str, ctx: ToolContext) -> str:
            """Ask a clerk."""
            mine = f"{ctx.run_id}/{input}"
            return (await clerk.arun(input, run_id=mine, parent=ctx)).answer or ""

        boss = model(ask("helper one", "helper two", "helper three"))
        return Agent("fake", provider=boss, tools=[helper], **shared)

    suite = Suite("s", [Case("c", "Go.", expect=contains("x"))], agent=agent)
    first = await run(suite, store=tmp_path, budget_usd=0.02)
    paid = spent_in(tmp_path)
    record = await DirectoryStore(tmp_path).get("s", "c", 0)
    assert record is not None
    assert sorted(record.named_runs) == [f"eval/s/c/0/job {n}" for n in range(3)]
    assert first.unfinished and first.cost_usd == pytest.approx(paid) and paid >= 0.02
    for _ in range(3):
        again = await run(suite, store=tmp_path, budget_usd=0.02)
        assert again.cost_usd == pytest.approx(paid) == spent_in(tmp_path)


async def test_a_slow_write_of_the_record_loses_no_name():
    """Three runs start at once, and a store may finish its writes in any order. Here the write that
    names one run is slow. Were the next two not made to wait for it, it would land last, on top of
    the record that names all three."""

    class Slow(MemoryStore):
        async def put(self, suite: str, record: Any) -> None:
            if len(record.named_runs) == 1:
                for _ in range(200):  # turns of the event loop, so no clock is needed
                    await asyncio.sleep(0)
            await super().put(suite, record)

    def agent(setup: Setup) -> Agent:
        async def reads(request: ModelRequest) -> ModelResponse:
            named.append((await store.get("s", "c", 0)).named_runs)  # type: ignore[union-attr]
            return reply("done", cost_usd=COST)

        clerk = Agent("fake", provider=FakeLLM(*[reads] * 3), journal=setup.journal, **PRICED)

        @tool
        async def helper(input: str, ctx: ToolContext) -> str:
            """Ask a clerk."""
            mine = f"{ctx.run_id}/{input}"
            return (await clerk.arun(input, run_id=mine, parent=ctx)).answer or ""

        boss = model(ask("helper one", "helper two", "helper three"), "shipped")
        return Agent("fake", provider=boss, tools=[helper], journal=setup.journal, **PRICED)

    store, named = Slow(), list[tuple[str, ...]]()
    await run(Suite("s", [Case("c", "Go.", expect=contains("shipped"))], agent=agent), store=store)
    assert sorted(named[-1]) == [f"eval/s/c/0/job {n}" for n in range(3)]


@pytest.mark.proof(COUNTED)
async def test_a_name_whose_write_failed_once_is_written_with_the_next_try():
    """The disk is full for a moment when the id of a run is stored. The tool fails, the model calls it again, and the run starts, with nothing that tells of it. The next eval of the same budget reported $0.003 of $0.021, and paid for more."""

    class Full(MemoryStore):
        failures = 1

        async def put(self, suite: str, record: Any) -> None:
            if record.named_runs and self.failures:
                self.failures -= 1
                raise OSError("no space left on device")
            await super().put(suite, record)

    def agent(setup: Setup) -> Agent:
        shared: dict[str, Any] = {"journal": setup.journal, "loop_limit": None, **PRICED}
        steps = [ask(f"stamp {n}") for n in range(30)]
        clerk = Agent("fake", provider=model(*steps), tools=[stamp], max_turns=30, **shared)

        @tool
        async def helper(input: str, ctx: ToolContext) -> str:
            """Ask a clerk."""
            return (await clerk.arun(input, run_id=f"{ctx.run_id}/mine", parent=ctx)).answer or ""

        steps = [ask("helper one"), ask("helper two"), "done"]
        return Agent("fake", provider=model(*steps), tools=[helper], **shared)

    store = Full()
    suite = Suite("s", [Case("c", "Go.", expect=contains("done"))], agent=agent)
    first = await run(suite, store=store, budget_usd=0.02)
    paid = await spent(store.journal)
    assert store.failures == 0 and first.cost_usd == pytest.approx(paid) and paid >= 0.02
    for _ in range(2):
        again = await run(suite, store=store, budget_usd=0.02)
        assert again.cost_usd == pytest.approx(paid) == await spent(store.journal)


async def test_a_run_named_beside_the_result_does_not_take_it_away():
    """A tool gathers two pieces of work. One fails, and the other is left running: it starts a run while the trial's result is being written. Its write came last, without the result, so each eval of a suite with a world paid for the trial once more."""
    writing, late = asyncio.Event(), list[asyncio.Task[Any]]()

    class Slow(MemoryStore):
        async def put(self, suite: str, record: Any) -> None:
            if record.result is not None:
                writing.set()
                for _ in range(200):  # turns of the event loop, so no clock is needed
                    await asyncio.sleep(0)
            await super().put(suite, record)

    def agent(setup: Setup) -> Agent:
        shared: dict[str, Any] = {"journal": setup.journal, **PRICED}
        clerk = Agent("fake", provider=model("typed"), **shared)

        @tool
        async def helper(input: str, ctx: ToolContext) -> str:
            """Ask a clerk, and look something up."""

            async def asks() -> Any:
                await writing.wait()
                return await clerk.arun(input, run_id=f"{ctx.run_id}/mine", parent=ctx)

            late.append(asyncio.ensure_future(asks()))
            await asyncio.sleep(0)
            raise ValueError("the lookup failed")

        return Agent("fake", provider=model(ask("helper"), "done"), tools=[helper], **shared)

    store = Slow()
    suite = Suite(
        "s", [Case("c", "Go.", expect=contains("done"))], agent=agent, world=lambda case: {}
    )
    assert (await run(suite, store=store)).passed == 1
    async with asyncio.timeout(TIMEOUT_S):
        await asyncio.gather(*late)
    record = await store.get("s", "c", 0)
    assert record is not None and record.named_runs == ("eval/s/c/0/mine",)
    assert record.result is not None and record.result.outcome is Outcome.PASSED


async def test_the_id_of_a_run_is_kept_before_that_run_starts():
    """The process dies when the first record of such a run has just been stored. That record is written once, so the id must be in the trial's record by then: the next eval goes on with the run, and nothing would tell of it later."""

    class Dies(MemoryJournal):
        async def append(self, run_id: str, record: Any) -> None:
            await super().append(run_id, record)
            if run_id.endswith("/errand"):
                raise Crash

    store = MemoryStore(Dies())
    with pytest.raises(Crash):
        await on_the_books(store, office_suite(own_id=True))
    record = await store.get("s", "c", 0)
    assert record is not None and record.named_runs == ("eval/s/c/0/errand",)


@pytest.mark.parametrize("own_id", [False, True])
async def test_a_record_holds_the_names_of_runs_only_when_there_are_some(tmp_path, own_id):
    """An older meshloop refuses a field it does not know. A trial without such runs has nothing to
    say there, so its record is the one that version writes, and reads."""
    await on_the_books(DirectoryStore(tmp_path), office_suite(own_id=own_id))
    stored = json.loads(DirectoryStore(tmp_path).path("s", "c", 0).read_text())["record"]
    assert stored["result"] is not None
    assert stored.get("named_runs") == (["eval/s/c/0/errand"] if own_id else None)
    assert ("named_runs" in stored) is own_id


async def test_an_agent_with_a_journal_and_an_id_of_its_own_costs_what_its_caller_says():
    """Its log is nowhere the eval can read. The caller's log names the run and what it cost, so the trial costs that too, and the report has a line for that agent."""
    elsewhere = MemoryJournal()

    def agent(setup: Setup) -> Agent:
        clerk = Agent("fake", provider=model("typed"), journal=elsewhere, **PRICED)

        @tool
        async def helper(input: str, ctx: ToolContext) -> ToolResult:
            """Ask a clerk."""
            done = await clerk.arun(input, run_id="mine", parent=ctx)
            return ToolResult(done.answer, cost_usd=done.cost_usd, child_run_id=done.run_id)

        boss = model(ask("helper"), "shipped")
        return Agent("fake", provider=boss, tools=[helper], journal=setup.journal, **PRICED)

    suite = Suite("s", [Case("c", "Go.", expect=contains("shipped"))], agent=agent)
    report, counted = await on_the_books(MemoryStore(), suite)
    assert report.cost_usd == pytest.approx(3 * COST) == counted


@pytest.mark.parametrize("named", [True, False])
async def test_a_tool_that_reports_its_agents_cost_as_a_fee_is_named(named, caplog):
    """What a tool says it cost is a fee of its own, unless it names the run that cost it. A tool that passes on the cost of the agent it ran, without the run's id, makes the trial cost that twice. The eval cannot tell it from a fee, so it counts both, and a WARNING names the tool, once."""

    def agent(setup: Setup) -> Agent:
        clerk = Agent("fake", provider=model("typed"), journal=setup.journal, **PRICED)

        @tool
        async def helper(input: str, ctx: ToolContext) -> ToolResult:
            """Ask a clerk."""
            done = await clerk.arun(input, parent=ctx)
            run_id = done.run_id if named else None
            return ToolResult(done.answer, cost_usd=done.cost_usd, child_run_id=run_id)

        boss = model(ask("helper", "helper"), "shipped")
        return Agent("fake", provider=boss, tools=[helper], journal=setup.journal, **PRICED)

    suite = Suite("s", [Case("c", "Go.", expect=contains("shipped"))], agent=agent)
    report = await run(suite, trials=2)
    said = [r.getMessage() for r in caplog.records if "child_run_id" in r.getMessage()]
    assert report.cost_usd == pytest.approx(2 * (4 if named else 6) * COST)
    assert len(said) == (0 if named else 1)
    assert named or "'agent/helper'" in said[0]


KILLED = textwrap.dedent(
    '''
    """An eval in a process of its own, killed inside an agent that another agent runs."""
    import os
    import signal
    import sys

    from meshloop import Agent, Hooks, Price, tool
    from meshloop.evals import Case, Suite, contains
    from meshloop.testing import FakeLLM, call, calls, reply
    from meshloop.types import AssistantMessage


    class KillAfter(Hooks):
        def __init__(self, replies):
            self.left = replies

        def on_event(self, run_id, record):
            if record.event.type == "model_responded":
                self.left -= 1
                if self.left == 0:
                    os.kill(os.getpid(), signal.SIGKILL)


    @tool
    def look(page: int) -> str:
        """Look at a page."""
        return f"page {page}"


    def respond(request):
        n = sum(isinstance(m, AssistantMessage) for m in request.messages)
        return calls(call("look", {"page": n}, id=f"p{n}"), cost_usd=0.1) if n < 6 else reply("shipped", cost_usd=0.1)


    def build(killed_after=0):
        def agent(setup):
            hooks = [KillAfter(killed_after)] if killed_after else []
            shared = {"journal": setup.journal, "prices": {"fake": Price(input=1, output=1)}, "max_output_tokens": 100}
            clerk = Agent("fake", provider=FakeLLM(*[respond] * 20), tools=[look], hooks=hooks, **shared)
            asks = calls(call("clerk", {"input": "Go."}, id="k1"), cost_usd=0.001)
            answer = reply("shipped", cost_usd=0.001)
            step = lambda r: answer if any(isinstance(m, AssistantMessage) for m in r.messages) else asks
            return Agent("fake", provider=FakeLLM(step, step), tools=[clerk.as_tool("clerk", "Looks.")], **shared)

        return Suite("killed", [Case("c", "Go.", expect=contains("shipped"))], agent=agent)


    if __name__ == "__main__":
        build(killed_after=3).run(store=sys.argv[1])
    '''
)


@pytest.mark.skipif(sys.platform == "win32", reason="SIGKILL is POSIX")
@pytest.mark.proof(COUNTED)
async def test_what_an_agent_spent_before_a_sigkill_is_counted_after_it(tmp_path):
    """A real SIGKILL after the third reply of the agent that the agent runs: $0.301 is spent, and the caller's log holds $0.001 of it. The next eval has a budget of $0.35, so it may pay for one reply more and no other."""
    script, store = tmp_path / "killed_eval.py", tmp_path / "store"
    script.write_text(KILLED)
    env = {"PYTHONPATH": str(REPO / "src"), "PYTHONDONTWRITEBYTECODE": "1"}
    killed = await asyncio.to_thread(
        subprocess.run, [sys.executable, str(script), str(store)], env=env, timeout=60
    )
    assert killed.returncode == -signal.SIGKILL
    suite = load_module(script, "killed_eval").build()
    stopped = await run(suite, store=store, budget_usd=0.35)
    assert stopped.unfinished and stopped.cost_usd == pytest.approx(0.401)
    done = await run(suite, store=store, budget_usd=5.0)
    assert done.passed == 1 and done.cost_usd == pytest.approx(0.702)


@pytest.mark.proof(COUNTED)
async def test_a_trial_that_times_out_inside_an_agent_keeps_that_agents_cost(monkeypatch):
    """A timeout is a stored result, read back for ever. So what the agent below had spent by then has to be in it from the start. The clock of the event loop jumps ahead once the agent below digs, so a slow machine times out at the same place."""

    @tool(timeout_s=600)
    async def dig(input: str) -> str:
        """Dig, for hours."""
        loop = asyncio.get_running_loop()
        now = loop.time
        monkeypatch.setattr(loop, "time", lambda: now() + 200)
        await asyncio.sleep(3600)
        return "never"

    def agent(setup: Setup) -> Agent:
        shared: dict[str, Any] = {"journal": setup.journal, **PRICED}
        clerk = Agent(
            "fake", provider=model(ask("stamp"), ask("dig")), tools=[stamp, dig], **shared
        )
        return Agent(
            "fake", provider=model(ask("clerk")), tools=[clerk.as_tool("clerk", "Digs.")], **shared
        )

    suite = Suite("s", [Case("c", "Go.", expect=contains("x"))], agent=agent)
    store = MemoryStore()
    for _ in range(2):
        report = await suite.arun(store=store, timeout_s=100.0)
        assert report.cases[0].timeouts == 1
        assert report.cost_usd == pytest.approx(3 * COST + 0.0007)


@pytest.mark.parametrize("batch", range(4))
async def test_budgets_and_crashes_at_random_never_lose_a_dollar(batch):
    """Several trials at once, each invocation with a budget and a crash of its own, on one store until the suite is done. After each: the report and the suite's own count agree with the logs, and no eval that found its budget spent has spent more."""
    for seed in range(batch * 12, (batch + 1) * 12):
        dice, store, budget = random.Random(seed), MemoryStore(), 0.0
        for _ in range(60):
            before = await spent(store.journal)
            budget = dice.choice([budget, budget + dice.uniform(0.0, 0.02)]) or 0.001
            hooks = [CrashAfter(dice.randint(1, 80))] if dice.random() < 0.6 else []
            settings = {"trials": 3, "concurrency": dice.choice([1, 3]), "budget_usd": budget}
            suite = office_suite(hooks, own_id=seed % 2 == 1)
            try:
                report, counted = await on_the_books(store, suite, **settings)
            except Crash:
                continue
            now = await spent(store.journal)
            assert report.cost_usd == pytest.approx(now), seed
            assert counted == pytest.approx(now), seed
            if before >= budget:
                assert now == pytest.approx(before), seed
            if not report.unfinished:
                break
        assert report.passed == 3, seed


@pytest.mark.proof(
    "a suite without a world overruns its budget by at most one model call per agent running at once"
)
@pytest.mark.parametrize("trials_at_once", [1, 2])
async def test_agents_side_by_side_overrun_the_budget_by_one_call_each(trials_at_once):
    """Three clerks at once in each trial, whose calls take a while. The first that finds the budget spent ends the others, whose calls in flight count at the most they could cost. No clerk makes a second call after that."""
    under_way, most_at_once = 0, 0

    async def step(_request: ModelRequest) -> ModelResponse:
        nonlocal under_way, most_at_once
        under_way += 1
        most_at_once = max(most_at_once, under_way)
        try:
            await asyncio.sleep(0.005)
            return calls(*ask("look")(), cost_usd=COST)
        finally:
            under_way -= 1

    @tool
    def look(input: str) -> str:
        """Look."""
        return "seen"

    def agent(setup: Setup) -> Agent:
        shared: dict[str, Any] = {"journal": setup.journal, "loop_limit": None, **PRICED}
        clerk = Agent("fake", provider=FakeLLM(*[step] * 100), tools=[look], **shared)
        boss = model(ask("clerk one", "clerk two", "clerk three"))
        return Agent("fake", provider=boss, tools=[clerk.as_tool("clerk", "Looks.")], **shared)

    suite = Suite("s", [Case("c", "Go.", expect=contains("x"))], agent=agent)
    for budget in (0.0035, 0.008, 0.0125):
        store = MemoryStore()
        report, counted = await on_the_books(
            store, suite, trials=4, concurrency=trials_at_once, budget_usd=budget
        )
        held = [r.event for run in store.journal.run_ids() for r in await store.journal.load(run)]
        most = max(COST, *(e.reserved_usd for e in held if e.type == "model_requested"))
        assert report.unfinished and counted == pytest.approx(await spent(store.journal))
        assert -1e-12 <= counted - budget <= 3 * trials_at_once * most + 1e-12
    assert most_at_once >= 3


async def test_calls_in_flight_do_not_spend_the_budget_at_the_most_they_could_cost():
    """Three clerks and a runner side by side. Each call could cost $0.016 and costs $0.001, so two in flight could cost more than the budget of $0.03, and the trial costs $0.007. No agent is stopped for that: not at a call, not at a reply that asks for a tool, not at its start. Else the calls in flight would be thrown away and counted at their most for good, and the trial could never end on this budget."""
    asked: list[str] = []
    all_in, asked_again, all_ran = asyncio.Event(), asyncio.Event(), asyncio.Event()

    async def step(request: ModelRequest) -> ModelResponse:
        who = str(request.messages[0].content)
        asked.append(who)
        if len(asked) == 3:
            all_in.set()
        await all_in.wait()
        if who == "job 0":
            if any(isinstance(m, AssistantMessage) for m in request.messages):
                asked_again.set()
                return reply("typed", cost_usd=COST)
            return calls(*ask("look")(), cost_usd=COST)
        await all_ran.wait()
        return reply("typed", cost_usd=COST)

    @tool
    def look(input: str) -> str:
        """Look."""
        return "seen"

    def agent(setup: Setup) -> Agent:
        shared: dict[str, Any] = {
            "journal": setup.journal,
            "prices": PRICED["prices"],
            "max_output_tokens": 16_000,
        }
        clerk = Agent("fake", provider=FakeLLM(*[step] * 9), tools=[look], **shared)
        runner = Agent("fake", provider=model("brought"), **shared)

        @tool
        async def errand(input: str, ctx: ToolContext) -> str:
            """Run an errand, once the clerks are busy."""
            await all_in.wait()
            answer = (await runner.arun(input, parent=ctx)).answer or ""
            await asked_again.wait()
            all_ran.set()
            return answer

        steps = model(ask("clerk one", "clerk two", "clerk three", "errand"), "shipped")
        tools = [clerk.as_tool("clerk", "Types."), errand]
        return Agent("fake", provider=steps, tools=tools, **shared)

    suite = Suite("s", [Case("c", "Go.", expect=contains("shipped"))], agent=agent)
    store = MemoryStore()
    report, counted = await on_the_books(store, suite, budget_usd=0.03)
    assert report.passed == 1 and not report.unfinished
    assert counted == pytest.approx(7 * COST) == await spent(store.journal)


async def test_a_trial_starts_beside_one_whose_call_could_cost_the_whole_budget():
    """Two trials at a time. A call could cost $0.016 and costs $0.001, and the budget of six such calls is $0.015. A trial that is to start while the other one's call is in flight starts."""

    async def step(_request: ModelRequest) -> ModelResponse:
        answered.append(len(answered))
        for _ in range(50 * (len(answered) % 2 + 1)):  # they do not end together
            await asyncio.sleep(0)
        return reply("done", cost_usd=COST)

    def agent(setup: Setup) -> Agent:
        steps = FakeLLM(*[step] * 9)
        return Agent("fake", provider=steps, journal=setup.journal, **dear)

    answered = list[int]()
    dear: dict[str, Any] = {"prices": PRICED["prices"], "max_output_tokens": 16_000}
    suite = Suite(
        "s", [Case(f"c{n}", "Go.", expect=contains("done")) for n in range(6)], agent=agent
    )
    report, counted = await on_the_books(MemoryStore(), suite, concurrency=2, budget_usd=0.015)
    assert report.passed == 6 and not report.unfinished
    assert counted == pytest.approx(6 * COST)


def gives_up(clerk: Agent, waiting: asyncio.Event) -> Any:
    """A tool that runs an agent, and cuts it off once its call is in flight, as the timeout of a
    tool does, but at the same place on any machine."""

    @tool
    async def helper(input: str, ctx: ToolContext) -> str:
        """Ask a clerk, and give up."""
        waiting.clear()
        run = asyncio.ensure_future(clerk.arun(input, parent=ctx))
        await waiting.wait()
        run.cancel()
        await asyncio.wait([run])
        return "no answer"

    return helper


def never(waiting: asyncio.Event) -> Callable[[ModelRequest], Any]:
    async def step(_request: ModelRequest) -> ModelResponse:
        waiting.set()
        await asyncio.sleep(3600)
        raise AssertionError("cut off before")

    return step


@pytest.mark.proof(
    "a suite without a world overruns its budget by at most one model call per agent running at once"
)
async def test_a_call_that_was_cut_off_is_spent_and_not_in_flight():
    """A tool gives up on the agent it runs, again and again, each time with a call in flight that may be billed. Nobody waits for those calls any more, so each spends its reservation of about $0.016, and three of them a budget of $0.04."""
    waiting = asyncio.Event()

    def agent(setup: Setup) -> Agent:
        shared = {"journal": setup.journal, "prices": PRICED["prices"], "loop_limit": None}
        clerk = Agent(
            "fake", provider=FakeLLM(*[never(waiting)] * 9), max_output_tokens=16_000, **shared
        )
        asks = [ask(f"helper {n}") for n in range(8)]
        return Agent(
            "fake",
            provider=model(*asks, "done"),
            tools=[gives_up(clerk, waiting)],
            max_output_tokens=100,
            **shared,
        )

    suite = Suite("s", [Case("c", "Go.", expect=contains("done"))], agent=agent)
    store = MemoryStore()
    report, counted = await on_the_books(store, suite, budget_usd=0.04)
    assert report.unfinished and counted == pytest.approx(await spent(store.journal))
    assert len(store.journal.run_ids()) == 1 + 3  # the caller's run, and three of the clerk's


@pytest.mark.proof(
    "a suite without a world overruns its budget by at most one model call per agent running at once"
)
async def test_a_caller_asks_nothing_more_once_the_agent_it_ran_has_spent_the_budget():
    """The clerk's last reply spends the budget, and asks for no tool, so the clerk ends. Its caller used to make one more call with its answer, and so did the caller of that one. Nothing is written of a call that is not made, and an eval with more to spend goes on from there."""

    def agent(setup: Setup) -> Agent:
        shared: dict[str, Any] = {"journal": setup.journal, **PRICED}
        clerk = Agent("fake", provider=model("typed"), **shared)
        tools = [clerk.as_tool("clerk", "Types.")]
        return Agent("fake", provider=model(ask("clerk"), "shipped"), tools=tools, **shared)

    suite = Suite("s", [Case("c", "Go.", expect=contains("shipped"))], agent=agent)
    store = MemoryStore()
    for _ in range(2):
        report, counted = await on_the_books(store, suite, budget_usd=1.5 * COST)
        assert [u.reason for u in report.unfinished] == ["budget"]
        assert counted == pytest.approx(2 * COST) == await spent(store.journal)
    last = (await store.journal.load("eval/s/c/0"))[-1].event
    assert last.type == "tool_finished" and last.output == "typed"
    report, counted = await on_the_books(store, suite, budget_usd=1.0)
    assert report.passed == 1 and counted == pytest.approx(3 * COST)


@pytest.mark.proof(
    "a suite without a world overruns its budget by at most one model call per agent running at once"
)
async def test_the_tools_that_a_reply_asks_for_do_not_run_once_it_has_spent_the_budget():
    """A tool may cost money too. The reply that spends the budget is the last thing the eval pays for, and its tools run when an eval with more to spend goes on."""
    fees: list[str] = []

    @tool
    def lab(input: str) -> ToolResult:
        """Order a lab test, for a fee."""
        fees.append(input)
        return ToolResult("clean", cost_usd=1.0)

    def agent(setup: Setup) -> Agent:
        steps = model(ask("lab", "lab"), "shipped")
        return Agent("fake", provider=steps, tools=[lab], journal=setup.journal, **PRICED)

    suite = Suite("s", [Case("c", "Go.", expect=contains("shipped"))], agent=agent)
    store = MemoryStore()
    report, counted = await on_the_books(store, suite, budget_usd=COST / 2)
    assert report.unfinished and not fees and counted == pytest.approx(COST)
    report, counted = await on_the_books(store, suite, budget_usd=5.0)
    assert report.passed == 1 and len(fees) == 2 and counted == pytest.approx(2.0 + 2 * COST)


async def test_no_summary_is_asked_for_once_the_budget_is_spent():
    """The clerk's reply spends the budget, and its long answer makes the caller want a summary before it goes on. A summary is a paid call too."""
    asked: list[str] = []
    in_flight: list[float] = []

    def step(request: ModelRequest) -> ModelResponse:
        if "SUMMARY" in str(request.messages[-1]):
            asked.append("summary")
            in_flight.append(sum(runner.spend.in_flight.values()))
            return reply("notes", cost_usd=COST)
        asked.append("turn")
        return calls(call("clerk", {"input": f"{len(asked)}"}, id=f"k{len(asked)}"), cost_usd=COST)

    def agent(setup: Setup) -> Agent:
        shared: dict[str, Any] = {"journal": setup.journal, "prices": PRICED["prices"]}
        clerk = Agent("fake", provider=model("word " * 3000), max_output_tokens=100, **shared)
        summary = Compaction(
            trigger=0.2, keep_turns=1, max_summary_tokens=300, instruction="SUMMARY please"
        )
        return Agent(
            "fake",
            provider=FakeLLM(*[step] * 20),
            tools=[clerk.as_tool("clerk", "Types.", max_output_chars=20_000)],
            max_output_tokens=100,
            max_context_tokens=24_000,
            compaction=summary,
            **shared,
        )

    suite = Suite("s", [Case("c", "Go.", expect=contains("x"))], agent=agent)
    runner = runner_of(MemoryStore(), suite, budget_usd=6.5 * COST)
    report = await runner.run()
    assert report.unfinished and "summary" in asked  # with money left, one is asked for
    assert in_flight[0] > 0  # and it is no reason to stop the agents beside it
    sent = asked.index("summary")
    asked.clear()
    # The turns before that summary, each with the clerk's reply: the last of them spends it all.
    report, counted = await on_the_books(MemoryStore(), suite, budget_usd=(2 * sent - 0.5) * COST)
    assert report.unfinished and asked == ["turn"] * sent
    assert counted == pytest.approx(2 * sent * COST)


async def test_an_error_beside_the_end_of_the_budget_is_not_hidden_by_it():
    """One agent finds the budget spent while the disk is full for another. The trial is not merely unfinished: the eval ends with the write's error."""
    stops = BaseExceptionGroup("one", [_Halt("budget"), _Halt("budget")])
    _check_halt(_Halt("budget"))
    _check_halt(BaseExceptionGroup("all", [stops, _Halt("budget")]))
    with pytest.raises(ExceptionGroup) as raised:
        _check_halt(BaseExceptionGroup("all", [stops, OSError("disk full")]))
    assert [str(error) for error in raised.value.exceptions] == ["disk full"]


async def test_an_unknown_cost_of_one_of_two_agents_side_by_side_ends_the_eval():
    """Their provider usually says what a call cost, and now it does not. The budget can no longer be kept, which is an error, and not a budget that was spent."""

    class Sometimes(FakeLLM):
        reports_cost = None

    def agent(setup: Setup) -> Agent:
        shared: dict[str, Any] = {"journal": setup.journal}
        clerk = Agent("other", provider=Sometimes(*["typed"] * 2), **shared)
        boss = model(ask("clerk one", "clerk two"), "shipped")
        tools = [clerk.as_tool("clerk", "Types.")]
        return Agent("fake", provider=boss, tools=tools, **shared, **PRICED)

    suite = Suite("s", [Case("c", "Go.", expect=contains("shipped"))], agent=agent)
    with pytest.raises(ConfigError, match="is unknown"):
        await on_the_books(MemoryStore(), suite, budget_usd=1.0)


async def test_an_answer_is_not_corrected_once_the_budget_is_spent():
    """An answer that does not fit its type asks for no tool, so the run went on and paid for a correction, over the budget."""

    class Total(BaseModel):
        cents: int

    llm = FakeLLM(*[reply("a lot", cost_usd=COST)] * 5)

    def agent(setup: Setup) -> Agent:
        typed: dict[str, Any] = {"output_type": Total, "output_retries": 3}
        return Agent("fake", provider=llm, journal=setup.journal, **typed, **PRICED)

    suite = Suite("s", [Case("c", "Add up.", expect=contains("x"))], agent=agent)
    report, counted = await on_the_books(MemoryStore(), suite, budget_usd=COST / 2)
    assert report.unfinished and llm.calls_made == 1 and counted == pytest.approx(COST)


async def test_a_judges_cost_is_counted_beside_the_agents(tmp_path):
    """The judges' runs are counted from their own logs too, and once."""
    verdict = reply('{"reason": "fine", "score": 9}', cost_usd=0.005)
    checks = [contains("shipped"), judge("Is it?", model="j", provider=FakeLLM(verdict))]
    suite = Suite(
        "s", [Case("c", "Ship it.", expect=checks)], agent=lambda setup: office(setup.journal)
    )
    for _ in range(2):
        report = await run(suite, store=tmp_path)
        assert report.cost_usd == pytest.approx(WHOLE + 0.005)
        assert report.cases[0].judge_cost_usd == pytest.approx(0.005)


async def test_with_a_budget_every_agent_writes_to_the_evals_journal_and_has_a_price(tmp_path):
    """A run in another journal is seen only when its call ends, so a budget could not stop it. A model that nobody has a price for would end the eval at its first reply, once the caller's was paid. Both are refused before any call; without a budget both run."""

    class Unpriced(FakeLLM):
        reports_cost = False

    other = JsonlJournal(tmp_path / "other")

    def suite(**settings: Any) -> Suite:
        def agent(setup: Setup) -> Agent:
            shared = {"journal": setup.journal, "provider": model("typed"), **PRICED, **settings}
            clerk = Agent("fake", **shared)
            boss = model(ask("clerk"), "shipped")
            tools = [clerk.as_tool("clerk", "Types.")]
            return Agent("fake", provider=boss, tools=tools, journal=setup.journal)

        return Suite("s", [Case("c", "Go.", expect=contains("shipped"))], agent=agent)

    with pytest.raises(ConfigError, match=r"'agent/clerk'.*a journal of its own"):
        await run(suite(journal=other), store=tmp_path / "a", budget_usd=1.0)
    unpriced = suite(prices={}, provider=Unpriced("typed"))
    with pytest.raises(ConfigError, match=r"'agent/clerk'.*no price"):
        await run(unpriced, store=tmp_path / "b", budget_usd=1.0)
    assert not list(tmp_path.glob("[ab]/runs/*.jsonl"))
    report = await run(suite(journal=other), store=tmp_path / "a")
    result = report.cases[0].results[0]
    assert report.passed == 1 and result.cost_usd == pytest.approx(3 * COST)
    assert not result.usage_known  # its tokens are in the other journal
    other.close()


async def test_an_outage_below_that_spends_the_callers_budget_is_an_outage():
    """The caller has a budget of its own. The provider loses two calls of the clerk after sending, each charged at the most it could cost, and that is what the budget went on. The caller's replies are far under it, so the trial says nothing about the agent, and starts over."""
    provider = {"up": False}

    def types(_request: ModelRequest) -> str:
        if not provider["up"]:
            raise ProviderError("timed out", status=504, retryable=True, lost_attempts=2)
        return "typed"

    def agent(setup: Setup) -> Agent:
        shared: dict[str, Any] = {"journal": setup.journal, **PRICED}
        clerk = Agent("fake", provider=FakeLLM(types, types), **shared)
        tools = [clerk.as_tool("clerk", "Types.")]
        boss = model(ask("clerk"), "shipped")
        return Agent("fake", provider=boss, tools=tools, budget_usd=COST + 0.0002, **shared)

    suite = Suite("s", [Case("c", "Go.", expect=contains("shipped"))], agent=agent)
    store = MemoryStore()
    down = (await run(suite, store=store)).cases[0].results[0]
    assert (down.outcome, down.stop_reason) == (Outcome.ERROR, StopReason.PROVIDER_UNAVAILABLE)
    provider["up"] = True
    spent = (await run(suite, store=store)).cases[0].results[0]
    assert (spent.outcome, spent.stop_reason) == (Outcome.OUTAGE, StopReason.BUDGET)
    again = (await run(suite, store=store)).cases[0].results[0]
    assert again.attempt == 1


@pytest.mark.parametrize("heard", [False, True], ids=["nothing heard", "its reply heard"])
async def test_calls_that_the_caller_was_not_charged_for_are_no_outage(heard):
    """The agent spends its own budget by itself. Before that it gave up on a clerk with a call in flight, and that call is in the clerk's log alone, at the most it could cost: the caller had heard of nothing, or of the clerk's one reply. No lost call is in what the caller spent, so the trial failed. As an outage it would start over and be paid for again in each eval."""
    waiting = asyncio.Event()

    def agent(setup: Setup) -> Agent:
        shared: dict[str, Any] = {"journal": setup.journal, "loop_limit": None}

        async def step(request: ModelRequest) -> Any:
            if heard and not any(isinstance(m, AssistantMessage) for m in request.messages):
                return calls(*ask("look")(), cost_usd=COST)
            return await never(waiting)(request)

        reports: list[ToolContext] = []

        class Says(Hooks):
            def on_event(self, run_id: str, record: Any) -> None:
                if record.event.type == "model_responded":
                    reports[-1].report_cost(COST, child_run_id=run_id)

        prices = {"prices": PRICED["prices"]}
        clerk = Agent(
            "fake",
            provider=FakeLLM(*[step] * 9),
            tools=[look],
            hooks=[Says()],
            max_output_tokens=16_000,
            **prices,
            **shared,
        )
        given_up = gives_up(clerk, waiting)

        class Keeps(Hooks):
            def before_tool(self, call: Any, ctx: ToolContext) -> None:
                reports.append(ctx)

        return Agent(
            "fake",
            provider=model(ask("helper"), *[ask(f"look {n}") for n in range(9)]),
            tools=[given_up, look],
            hooks=[Keeps()],
            max_output_tokens=100,
            budget_usd=4 * COST,
            **prices,
            **shared,
        )

    @tool
    def look(input: str) -> str:
        """Look."""
        return "seen"

    suite = Suite("s", [Case("c", "Go.", expect=contains("x"))], agent=agent)
    store = MemoryStore()
    for _ in range(2):
        result = (await run(suite, store=store)).cases[0].results[0]
        assert (result.outcome, result.stop_reason) == (Outcome.FAILED, StopReason.BUDGET)
        assert result.attempt == 0


# ---- how long they took ------------------------------------------------------------------------


async def test_the_time_that_an_agent_below_used_before_a_crash_is_counted():
    """The clerk's three replies take 0.05 s each, and then the process dies. The caller's log says nothing of that time: its call has no result. An eval with a limit of 0.1 s has none of it left, so it makes no call. One with a longer limit goes on, and its report has the clerk's whole time, not only that of its last part."""
    asked: list[int] = []

    async def step(request: ModelRequest) -> ModelResponse:
        done = sum(isinstance(m, AssistantMessage) for m in request.messages)
        asked.append(done)
        if done < 3:
            await asyncio.sleep(0.05)
            return calls(*ask(f"stamp {done}")(), cost_usd=COST)
        return reply("typed", cost_usd=COST)

    def suite(*hooks: Hooks) -> Suite:
        def agent(setup: Setup) -> Agent:
            shared: dict[str, Any] = {"journal": setup.journal, "hooks": hooks, "loop_limit": None}
            clerk = Agent("fake", provider=FakeLLM(*[step] * 9), tools=[stamp], **shared)
            chief = Agent(
                "fake",
                provider=model(ask("clerk"), "led"),
                tools=[clerk.as_tool("clerk", "Types.")],
                **shared,
            )
            tools = [chief.as_tool("chief", "Leads.")]
            return Agent("fake", provider=model(ask("chief"), "shipped"), tools=tools, **shared)

        return Suite("s", [Case("c", "Go.", expect=contains("shipped"))], agent=agent)

    class DiesAfterStamps(Hooks):
        stamps = 0

        def on_event(self, run_id: str, record: Any) -> None:
            self.stamps += record.event.type == "tool_finished"
            if self.stamps == 3:
                raise Crash

    store = MemoryStore()
    with pytest.raises(Crash):
        await run(suite(DiesAfterStamps()), store=store, timeout_s=TIMEOUT_S)
    assert asked == [0, 1, 2]
    late = (await run(suite(), store=store, timeout_s=0.1)).cases[0].results[0]
    assert late.outcome is Outcome.TIMEOUT and late.latency_ms >= 149 and asked == [0, 1, 2]
    done = (await run(suite(), store=store, timeout_s=TIMEOUT_S)).cases[0].results[0]
    assert done.outcome is Outcome.PASSED and done.latency_ms >= 149 and asked == [0, 1, 2, 3]


async def test_agents_side_by_side_took_the_time_of_the_slowest():
    """Every reply took 10 ms, and the calls themselves say nothing, as after a crash. The office
    asked twice; each clerk did too, and so did its intern. The clerks and the runner worked at the
    same time, so the trial took 60 ms and not the sum of them all."""

    def timed(record: Any) -> Any:
        field = {"model_responded": ("latency_ms", 10.0), "tool_finished": ("duration_ms", 0.0)}
        if record.event.type not in field:
            return record
        event = record.event.model_copy(update=dict([field[record.event.type]]))
        return record.model_copy(update={"event": event})

    store = MemoryStore()
    await run(office_suite(), store=store)
    runs = await family(store.journal, "eval/s/c/0", "agent")
    assert len(runs) == 6
    runs = [dataclasses.replace(r, records=[timed(record) for record in r.records]) for r in runs]
    assert active_ms(runs) == 60

    def slow_errand(record: Any) -> Any:  # its own tool did more than wait for the runner
        if record.event.type != "tool_finished" or not record.event.call_id.startswith("errand"):
            return record
        return record.model_copy(
            update={"event": record.event.model_copy(update={"duration_ms": 70.0})}
        )

    boss = dataclasses.replace(runs[0], records=[slow_errand(r) for r in runs[0].records])
    assert active_ms([boss, *runs[1:]]) == 90


async def test_a_call_lost_two_agents_down_is_part_of_what_the_first_one_was_charged():
    """An intern's call of $0.5 got no reply. The clerk heard of the intern's cost, and the first agent of the clerk's."""

    def ran(run_id: str, cost: float, reserved: float = 0.0, **heard: float) -> Any:
        state = SimpleNamespace(cost_usd=cost, reserved_usd=reserved, child_costs=heard)
        return Member(run_id, run_id, cost, state=state)  # type: ignore[arg-type]

    runs = [ran("first", 0.7, clerk=0.6), ran("clerk", 0.6, intern=0.5), ran("intern", 0.5, 0.5)]
    assert lost_below(runs) == pytest.approx(0.5)


async def test_a_run_whose_caller_is_in_another_journal_is_kept_by_name():
    started = RunStarted(
        run_id="k", input="x", model="fake", fingerprint="f", parent_run_id="r", parent_call_id="c"
    )
    assert is_named(started, None)
    assert not is_named(started.model_copy(update={"parent_run_id": None}), None)


# ---- its world ---------------------------------------------------------------------------------


@pytest.mark.parametrize("own_id", [False, True])
async def test_a_world_that_only_an_agent_below_acted_on_is_not_gone_on_with(tmp_path, own_id):
    """A crash right after the clerk's stamp, which changed the trial's world. The caller's log says nothing of it: the clerk's tools are marked as read-only, so its call was not even announced. Going on would grade a new world that never saw the first stamp. The trial starts over instead."""

    def agent_with(hooks: Any) -> Any:
        def agent(setup: Setup) -> Agent:
            @tool
            def note(input: str) -> str:
                """Write a note."""
                if setup.world is not None:
                    setup.world.append(input)
                return "noted"

            shared: dict[str, Any] = {"journal": setup.journal, "hooks": hooks}
            clerk = Agent(
                "fake", provider=model(ask("note"), ask("note"), "typed"), tools=[note], **shared
            )

            @tool(name="clerk")
            async def own(input: str, ctx: ToolContext) -> str:
                """Types."""
                mine = f"{ctx.run_id}/clerk"
                return (await clerk.arun(input, run_id=mine, parent=ctx)).answer or ""

            tools = [own if own_id else clerk.as_tool("clerk", "Types.")]
            return Agent("fake", provider=model(ask("clerk"), "shipped"), tools=tools, **shared)

        return agent

    def suite(hooks: Any) -> Suite:
        both = final_state(lambda world: world == ["job 0", "job 0"], name="both notes")
        return Suite("s", [Case("c", "Go.", expect=both)], agent=agent_with(hooks), world=list_of)

    class AfterANote(Hooks):
        def on_event(self, run_id: str, record: Any) -> None:
            if record.event.type == "tool_finished":
                raise Crash

    with pytest.raises(Crash):
        await run(suite([AfterANote()]), store=tmp_path)
    result = (await run(suite([]), store=tmp_path)).cases[0].results[0]
    assert result.outcome is Outcome.PASSED and result.attempt == 1


async def test_an_outage_of_an_agent_that_acted_on_the_world_says_that_the_trial_starts_over():
    """The clerk's provider is down after its note, which changed the world. The caller's log has nothing of the note, and the world ends with this eval, so the trial cannot be gone on with."""
    down = ProviderError("down", status=503, retryable=True)

    def agent(setup: Setup) -> Agent:
        @tool
        def note(input: str) -> str:
            """Write a note."""
            return "noted"

        clerk = Agent(
            "fake",
            provider=FakeLLM(calls(*ask("note")()), down),
            tools=[note],
            journal=setup.journal,
        )
        tools = [clerk.as_tool("clerk", "Types.")]
        return Agent("fake", provider=model(ask("clerk")), tools=tools, journal=setup.journal)

    suite = Suite("s", [Case("c", "Go.", expect=contains("x"))], agent=agent, world=list_of)
    result = (await run(suite)).cases[0].results[0]
    assert result.outcome is Outcome.ERROR and "it starts over next time" in (result.error or "")


def list_of(_case: Case) -> list[str]:
    return []


# ---- who they were -----------------------------------------------------------------------------


def nested(journal: Journal, **deepest: Any) -> Agent:
    """An agent that runs an agent that runs an agent, whose settings are given."""
    settings = {"provider": model("typed"), "journal": journal, **deepest}
    clerk = Agent(settings.pop("model", "fake"), **settings)
    chief = Agent(
        "fake",
        provider=model(ask("clerk"), "done"),
        tools=[clerk.as_tool("clerk", "Types.")],
        journal=journal,
    )
    tools = [chief.as_tool("chief", "Leads.")]
    return Agent("fake", provider=model(ask("chief"), "shipped"), tools=tools, journal=journal)


CHANGES = {
    "model": {"model": "other"},
    "prompt": {"system": "Be brief."},
    "tools": {"tools": [stamp]},
    "a limit": {"max_turns": 3},
    "prices": PRICED,
}


@pytest.mark.parametrize("change", CHANGES.values(), ids=CHANGES)
async def test_a_store_refuses_an_agent_that_runs_a_changed_agent(tmp_path, change):
    """The agent two levels down changed, and the one the suite names did not. Its old passes were read back as if nothing had happened."""

    def suite(**deepest: Any) -> Suite:
        case = Case("c", "Go.", expect=contains("shipped"))
        return Suite("s", [case], agent=lambda setup: nested(setup.journal, **deepest))

    assert (await run(suite(), store=tmp_path)).passed == 1
    assert (await run(suite(), store=tmp_path)).passed == 1  # the same: read back
    with pytest.raises(ReplayError, match="an agent it runs as a tool"):
        await run(suite(**change), store=tmp_path)


async def test_a_report_names_every_agent_and_counts_its_tokens(tmp_path):
    """Each agent has a line of its own, under the tools it is reached by, with the digest of its own settings. The tokens are those of all of them, as the cost is."""

    def agent(setup: Setup) -> Agent:
        return nested(setup.journal, model="small")

    suite = Suite("s", [Case("c", "Go.", expect=contains("shipped"))], agent=agent)
    before = await run(suite, store=tmp_path)
    assert [(m.name, m.model) for m in before.models] == [
        ("agent", "fake"),
        ("agent/chief", "fake"),
        ("agent/chief/clerk", "small"),
    ]
    clerk = Agent("small", provider=model("typed"), journal=MemoryJournal())
    assert before.models[2].settings == agent_key(clerk)
    now = Suite(
        "s",
        [Case("c", "Go.", expect=contains("shipped"))],
        agent=lambda setup: nested(setup.journal, model="large"),
    )
    shown = (await run(now)).compare(before).table()
    assert "now, agent/chief/clerk: large" in shown and "agent/chief/clerk: small" in shown


async def test_an_agent_that_a_tool_made_is_in_the_report_by_its_fingerprint():
    """Nobody can ask such a tool for its agent, but its log is there: the model and the fingerprint it ran under."""
    report = await run(office_suite())
    found = {m.name: m for m in report.models}
    assert list(found) == [
        "agent",
        "agent/clerk",
        "agent/clerk/intern",
        "agent/errand",
    ]
    runner = Agent("fake", provider=model("x"), tools=[stamp])
    assert found["agent/errand"].settings == runner.fingerprint


async def test_the_tokens_of_a_trial_are_those_of_every_agent():
    """They were the caller's alone, next to a cost that held everybody's."""
    from meshloop import Usage

    usage = Usage(input_tokens=100, output_tokens=10)

    def agent(setup: Setup) -> Agent:
        clerk = Agent("fake", provider=FakeLLM(reply("typed", usage=usage)), journal=setup.journal)
        boss = FakeLLM(calls(*ask("clerk")(), usage=usage), reply("shipped", usage=usage))
        tools = [clerk.as_tool("clerk", "Types.")]
        return Agent("fake", provider=boss, tools=tools, journal=setup.journal)

    report = await run(Suite("s", [Case("c", "Go.", expect=contains("shipped"))], agent=agent))
    assert report.usage == Usage(input_tokens=300, output_tokens=30) and report.usage_known


async def test_the_key_of_an_agent_that_runs_no_other_is_what_it_was():
    """Stores and golden files from before hold such keys."""
    from meshloop.evals import _util

    alone = Agent("fake", provider=model("x"))
    assert agent_key(alone) == _util.digest({"fingerprint": alone.fingerprint})


async def test_the_providers_of_every_agent_are_closed(tmp_path):
    """Their connections belong to the event loop that the eval ends with."""
    closed: list[str] = []

    class Closes(FakeLLM):
        async def aclose(self) -> None:
            closed.append("clerk")

    suite = Suite(
        "s",
        [Case("c", "Go.", expect=contains("shipped"))],
        agent=lambda setup: nested(setup.journal, provider=Closes("typed")),
    )
    await asyncio.to_thread(suite.run, store=DirectoryStore(tmp_path))
    assert closed
