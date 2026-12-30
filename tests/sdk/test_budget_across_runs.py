"""examples/budget_across_runs.py holds what its text says. ADR 0001 names a budget over many runs
and a semantic cache as non-goals and sends the reader there, so the few lines it gives must be
right."""

import asyncio
import importlib.util
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

from meshloop import Agent, MemoryJournal, Price, Usage, tool
from meshloop.testing import FakeLLM, call, calls, reply

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "examples" / "budget_across_runs.py"
TIMEOUT_S = 5.0
# Without it, Windows loads no sockets, and asyncio cannot be imported.
WINDOWS = {k: v for k, v in os.environ.items() if k.upper() == "SYSTEMROOT"}
TODAY = date(2026, 12, 27)
EACH = Usage(input_tokens=1_000, output_tokens=200)  # $0.0014


def load() -> ModuleType:
    spec = importlib.util.spec_from_file_location("budget_across_runs", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


example = load()


def agent_over(*script: Any, **settings: Any) -> tuple[Agent, FakeLLM]:
    llm = FakeLLM(*script)
    fixed: dict[str, Any] = {
        "prices": {"m": Price(input=1.0, output=2.0)},
        "budget_usd": 0.002,
        "max_output_tokens": 500,
        "journal": MemoryJournal(),
    }
    return Agent("m", provider=llm, **(fixed | settings)), llm


async def ask(agent: Agent, allowance: Any, run_id: str, user: str = "ada", **more: Any) -> Any:
    async with asyncio.timeout(TIMEOUT_S):
        return await example.run_for(
            user, "go", agent=agent, allowance=allowance, run_id=run_id, **{"day": TODAY} | more
        )


def test_it_runs_as_a_reader_runs_it():
    done = subprocess.run(
        [sys.executable, str(SCRIPT)], capture_output=True, text=True, timeout=60, cwd=ROOT,
        env={**WINDOWS, "PYTHONPATH": str(ROOT / "src"), "PYTHONDONTWRITEBYTECODE": "1"},
    )  # fmt: skip
    assert done.returncode == 0, done.stderr
    assert done.stdout.splitlines() == [
        "Is the hub in stock?   Answer 1. ($0.0014 spent today)",
        "Is the hub in stock?   Answer 1. ($0.0014 spent today)",
        "And the cable?         Answer 2. ($0.0028 spent today)",
        "Why?                   not asked: ada has $0.0028 of today's spent",
        "4 questions, 2 model calls",
    ]


@pytest.mark.asyncio
async def test_a_user_past_the_days_allowance_makes_no_model_call(tmp_path):
    agent, llm = agent_over(*[reply("ok", usage=EACH) for _ in range(9)])
    allowance = example.Allowance(tmp_path / "a.sqlite", usd_per_day=0.004)
    await ask(agent, allowance, "r1")
    await ask(agent, allowance, "r2")
    with pytest.raises(example.OverAllowance):  # $0.0028 spent, and a run may cost $0.002
        await ask(agent, allowance, "r3")
    assert llm.calls_made == 2
    await ask(agent, allowance, "r4", user="ben")
    await ask(agent, allowance, "r5", day=TODAY + timedelta(days=1))
    assert llm.calls_made == 4
    assert allowance.spent("ada", TODAY) == pytest.approx(0.0028)


def test_runs_started_at_the_same_moment_cannot_both_take_the_last_of_it(tmp_path):
    allowance = example.Allowance(tmp_path / "a.sqlite", usd_per_day=0.0061)
    with ThreadPoolExecutor(8) as pool:
        taken = list(
            pool.map(lambda n: allowance.set_aside(f"r{n}", "ada", 0.002, TODAY), range(24))
        )
    assert taken.count(True) == 3
    assert allowance.spent("ada", TODAY) == pytest.approx(0.006)


@pytest.mark.asyncio
async def test_a_run_that_is_not_over_keeps_its_whole_budget_set_aside_and_counts_once(tmp_path):
    @tool(requires_approval=True)
    def pay() -> str:
        """Pay."""
        return "paid"

    agent, _ = agent_over(
        calls(call("pay", id="c1"), usage=Usage(input_tokens=100)),
        reply("done", usage=EACH),
        tools=[pay],
        budget_usd=0.01,
    )
    allowance = example.Allowance(tmp_path / "a.sqlite", usd_per_day=0.02)
    assert (await ask(agent, allowance, "r1")).paused
    assert allowance.spent("ada", TODAY) == pytest.approx(0.01)
    async with asyncio.timeout(TIMEOUT_S):
        done = await agent.arun(run_id="r1", approvals={"c1": True})
    allowance.settle(done)
    assert done.ok and allowance.spent("ada", TODAY) == pytest.approx(done.cost_usd)


@pytest.mark.asyncio
async def test_a_run_of_unknown_cost_keeps_what_was_set_aside(tmp_path):
    """Its reply wrote to a cache that has no price: money was spent, and nobody knows how much."""
    agent, _ = agent_over(reply("done", usage=EACH.model_copy(update={"cache_write_tokens": 500})))
    allowance = example.Allowance(tmp_path / "a.sqlite", usd_per_day=0.02)
    done = await ask(agent, allowance, "r1")
    assert done.finished and done.cost_usd is None
    assert allowance.spent("ada", TODAY) == pytest.approx(0.002)


def test_the_id_of_a_question_holds_what_the_model_is_asked_with():
    """The last three are not in ``Agent.fingerprint``, so a run can go on after one changed."""
    agent, _ = agent_over()
    changes: list[dict[str, Any]] = [
        {"system": "Be brief."},
        {"temperature": 1.0},
        {"reasoning_effort": "high"},
        {"max_output_tokens": 5},
    ]
    others = [agent_over(**change)[0] for change in changes]
    ids = [
        example.question_id("ada", "q", agent=agent, day=TODAY),
        example.question_id("ben", "q", agent=agent, day=TODAY),
        example.question_id("ada", "q?", agent=agent, day=TODAY),
        *(example.question_id("ada", "q", agent=other, day=TODAY) for other in others),
        example.question_id("ada", "q", agent=agent, day=TODAY + timedelta(days=1)),
    ]
    assert len(set(ids)) == len(ids)
    assert ids[0] == example.question_id("ada", "q", agent=agent, day=TODAY)
