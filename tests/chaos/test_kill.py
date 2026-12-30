"""An agent killed with SIGKILL, over and over, and resumed: what the outside world sees.

The harness (``harness.py``) does the killing, in a process of its own; its docstring lists what
it checks after each run. Two sizes:

* every pull request: every crash point of the script once, and ``RUNS`` runs killed at random
  moments from a fixed seed, on each journal, and the same for an agent that runs another one
  (``family.py``) with half the runs, in about three minutes;
* nightly (the ``chaos`` job of mutants.yml), and by hand, any number of runs from any seed:

      MESHLOOP_CHAOS_RUNS=1000 python -m pytest tests/chaos -q

Every run prints its numbers: the runs, the kills, how many went wrong, and the 95% upper bound
on the share of runs that do. The Postgres rows need MESHLOOP_PG_DSN (tests/throwaway_postgres.py).
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

if not hasattr(os, "fork"):
    pytest.skip("needs fork and SIGKILL (POSIX)", allow_module_level=True)

from meshloop import StopReason, StorageError
from meshloop.events import Record, ToolFinished, ToolStarted
from meshloop.journal import MemoryJournal
from meshloop.recovery import PICKUP_LIMIT
from tests.chaos import ablation, family, harness
from tests.chaos.world import ORDERS, REFUND, Points, World, drive, make_agent, not_done

ROOT = Path(__file__).resolve().parents[2]
LARGE = "MESHLOOP_CHAOS_RUNS" in os.environ
RUNS = int(os.environ.get("MESHLOOP_CHAOS_RUNS", "40"))
SEED = os.environ.get("MESHLOOP_CHAOS_SEED", "20261226")
CLAIM = (
    "an agent killed with SIGKILL at any crash point, or at a random moment, and resumed "
    "repeats no side effect, uses no wrong key, and gives the right answer from a valid log"
)

# Proven here with processes that really die, and in tests/sdk and tests/conformance.
CHECKED = (
    "a side effect whose tool has a check is checked after it ran and before a person is asked, "
    "and a call whose verdict is in the log is never checked or run again"
)
FAMILY = (
    "an agent that runs another one, summarizes its old turns and has its limit raised, killed with "
    "SIGKILL at any crash point or at a random moment and resumed, repeats no side effect, loses no "
    "result and counts what each child run cost once"
)
POISON = (
    "a run that kills its process stops the recovery of no other run, and is set aside after 3 "
    "pickups in a row with nothing done"
)


def run_harness(
    folder: Path, *arguments: str, env: dict[str, str] | None = None
) -> subprocess.CompletedProcess[str]:
    """The harness in a fresh interpreter with one thread: it forks, and pytest's process, with
    whatever threads other tests left, is no place to fork from. The runs that go wrong stay
    in the test's folder."""
    path = os.pathsep.join([str(ROOT / "src"), str(ROOT)])
    return subprocess.run(
        [sys.executable, "-m", "tests.chaos.harness", "--dir", str(folder), *arguments],
        cwd=ROOT,
        env={**os.environ, "PYTHONPATH": path, **(env or {})},
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )


def show(capsys: pytest.CaptureFixture[str], report: str) -> None:
    """Print the harness's numbers even when the test passes: they are its result."""
    with capsys.disabled():
        print("\n" + report.strip())


@pytest.mark.proof(CLAIM)
@pytest.mark.parametrize("journal", ["jsonl", "sqlite"])
def test_a_killed_agent_resumes_without_repeating_a_side_effect(journal, tmp_path, capsys):
    """Every crash point once, then RUNS runs killed 1 to 4 times each. None goes wrong."""
    ran = run_harness(
        tmp_path, "--journal", journal, "--points", "--runs", str(RUNS), "--seed", SEED
    )
    show(capsys, ran.stdout)
    assert ran.returncode == 0, ran.stdout


@pytest.mark.parametrize(
    "agent",
    [
        pytest.param([], id="one agent", marks=pytest.mark.proof(CLAIM, env="postgres")),
        pytest.param(["--family"], id="family", marks=pytest.mark.proof(FAMILY, env="postgres")),
    ],
)
@pytest.mark.integration("postgres")
@pytest.mark.asyncio
async def test_a_killed_agent_resumes_on_postgres(agent, tmp_path, capsys):
    """The same on PostgresJournal, as an application role that is not a superuser. A killed
    worker's lease lasts until it runs out there, so each kill costs a second or more: a tenth
    of the runs are killed at random, and every crash point is tried in the large set only."""
    pytest.importorskip("psycopg")
    from tests.throwaway_postgres import fresh_database

    async with fresh_database() as db:
        kills = ["--runs", str(max(RUNS // 10, 1)), *(["--points"] if LARGE else [])]
        ran = run_harness(
            tmp_path,
            *("--journal", "postgres", "--seed", SEED, *kills, *agent),
            env={harness.POSTGRES: db.as_app(), harness.POSTGRES_SCHEMA: db.schema},
        )
    show(capsys, ran.stdout)
    assert ran.returncode == 0, ran.stdout


def shows_the_family_was_killed(report: dict[str, Any]) -> None:
    """The kills say something only when they cut calls off, in runs that did all three things."""
    assert report["cut_off"] > 0
    assert all(report["seen"][what] > 0 for what in ("summaries", "raised limits", "child runs"))


@pytest.mark.proof(FAMILY)
@pytest.mark.parametrize("journal", ["jsonl", "sqlite"])
def test_an_agent_that_runs_another_one_is_killed_and_resumed(journal, tmp_path, capsys):
    """The agent of ``family.py``. Its crash points are tried once per pull request, on JSON lines,
    and on SQLite in the large set: there are more of them than in the first script."""
    found = tmp_path / "found.json"
    points = ["--points"] if LARGE or journal == "jsonl" else []
    ran = run_harness(
        tmp_path,
        *("--family", "--journal", journal, *points, "--runs", str(RUNS // 2), "--seed", SEED),
        *("--json", str(found)),
    )
    show(capsys, ran.stdout)
    assert ran.returncode == 0, ran.stdout
    for report in json.loads(found.read_text()):
        shows_the_family_was_killed(report)


@pytest.mark.asyncio
async def test_the_check_of_the_family_finds_what_it_looks_for(tmp_path):
    """A check that cannot fail proves nothing. A run that nobody kills is right; then each book is
    spoiled in turn, and the check names it."""
    journal, world = harness.open_journal("jsonl", tmp_path), World(tmp_path)
    shop = family.open_shop(world, journal, Points())
    await family.drive(shop, world, "day")

    async def wrong() -> str:
        return "; ".join((await family.check(world, journal, "day", shop))["wrong"])

    assert await wrong() == ""
    for book, entry, expected in (
        ("email", (11,), "email 11 happened 2 times"),
        ("charge", (13, "another key"), "a charge went out under a wrong key"),
        ("model", ("clerk",), "the model was called more often than the log says"),
        ("acknowledged", ("day", 1, "another record"), "records lost or changed"),
        ("acknowledged", ("a stranger", 1, "a record"), "that no call of the shop has"),
    ):
        path = world.folder / book
        before = path.read_text()
        world.note(book, *entry)
        assert expected in await wrong(), book
        path.write_text(before)
    assert await wrong() == ""


def test_the_check_of_the_family_compares_what_the_child_runs_cost():
    """The shop's log counts one run of the clerk twice, or does not name it."""

    def state(**costs: float) -> SimpleNamespace:
        return SimpleNamespace(cost_usd=0.25, child_costs=costs, events=[object()])

    for counted, wrong in (({"a": 0.25}, ""), ({"a": 0.5}, "the shop counts"), ({}, "not name")):
        found = family._costs("shop", {"shop": state(**counted), "a": state()})
        assert wrong in "".join(found) and bool(wrong) == bool(found)


@pytest.mark.proof(CHECKED)
@pytest.mark.parametrize("journal", ["jsonl", "sqlite"])
def test_with_a_check_for_each_side_effect_nobody_is_asked(journal, tmp_path, capsys):
    """The hardest set: a kill at every crash point, those inside a check included, and then two
    processes that drive the run at the same time. Each side effect has a check that reads the
    outside system's books, so every cut-off call is settled by its check and no person is asked."""
    found = tmp_path / "found.json"
    ran = run_harness(
        tmp_path,
        *("--journal", journal, "--points", "--checks", "--rivals", "--json", str(found)),
    )
    show(capsys, ran.stdout)
    assert ran.returncode == 0, ran.stdout
    (report,) = json.loads(found.read_text())
    assert report["cut_off"] > 0 and report["asked"] == 0


@pytest.mark.proof(POISON)
@pytest.mark.parametrize("journal", ["jsonl", "sqlite"])
def test_a_run_that_kills_every_scan_stops_no_other_run(journal, tmp_path, capsys):
    """One of four open runs kills the process that drives it. The scans after it finish the
    other three, and from the fourth scan on nobody dies any more."""
    found = tmp_path / "found.json"
    ran = run_harness(tmp_path, "--journal", journal, "--scans", "--json", str(found))
    show(capsys, ran.stdout)
    assert ran.returncode == 0, ran.stdout
    (report,) = json.loads(found.read_text())
    assert (report["runs"], report["kills"]) == (4, PICKUP_LIMIT)


def test_every_protection_of_the_ablation_can_still_be_switched_off():
    """``ablation.py`` edits a copy of the source. An edit that no longer fits its file would
    leave the protection on, and its row in DESIGN.md out of date."""
    design = (ROOT / "DESIGN.md").read_text(encoding="utf-8")
    for protection in ablation.PROTECTIONS:
        for edit in protection.edits:
            text = (ROOT / edit.path).read_text(encoding="utf-8")
            assert text.count(edit.old) == 1, f"{protection.name}: {edit.path}"
            assert edit.old != edit.new
        assert f"| {protection.name} |" in design, protection.name


def test_the_ablation_shows_what_happens_without_a_protection():
    """The quickest row: without the pickup limit every scan is killed, for ever."""
    (row,) = (
        ablation.run_without(protection, ("jsonl",))
        for protection in ablation.PROTECTIONS
        if protection.name == "a scan sets a run aside after 3 pickups"
    )
    assert row.as_expected, row.broken
    assert row.kinds == (("every scan was killed", 1),)


@pytest.mark.parametrize(
    "agent",
    [
        pytest.param([], id="one agent"),
        pytest.param(
            ["--family"],
            id="family",
            marks=pytest.mark.skipif(not LARGE, reason="in the large set: half a minute"),
        ),
    ],
)
def test_the_harness_catches_a_side_effect_that_is_repeated(agent, tmp_path):
    """A check that cannot fail proves nothing. The harness's planted bug, an email tool that
    calls itself idempotent and is not, is caught at the points where the email had left and
    its result was not stored, and only there. In the family that is an email of the child too."""
    ran = run_harness(tmp_path, "--journal", "jsonl", "--points", "--blind-email", *agent)
    assert ran.returncode == 1, ran.stdout
    assert f"email {11 if agent else 1} happened 2 times" in ran.stdout
    assert "went wrong" in ran.stdout and "point 1:" not in ran.stdout


def test_the_right_answer_keeps_a_report_that_was_true_when_a_person_made_it(tmp_path):
    """Found by 1 of 1,000 random runs: the first copy of a charge was cut off three times before
    its effect, a person said that it did not happen, and then the second copy charged, once. The
    answer that says so is right. The same report is wrong when no copy ran after it: about an
    email that did leave, or about a charge whose copy had started before the report."""
    world = World(tmp_path)
    for order in range(1, ORDERS + 1):
        world.note("lookup", order)
        world.note("charge", order, "key")
        world.note("email", order)
    world.note("refund", REFUND)

    def started(call_id: str) -> ToolStarted:
        return ToolStarted(turn=1, call_id=call_id, name="t", idempotency_key="k", attempt_id="a")

    def reported(call_id: str, output: str) -> ToolFinished:
        return ToolFinished(turn=1, call_id=call_id, name="t", output=output, reported=True)

    said = reported("charge-1-a", not_done("charge", 1))
    true_then = [started("charge-1-a"), said, started("charge-1-b")]
    answer = harness.expected_answer(true_then, world)
    assert answer[1:3] == ["charge-1-a: charge 1 did not happen", "charge-1-b: charge 1 done"]
    assert sum("did not happen" in line for line in answer) == 1

    email = [started("email-1"), reported("email-1", not_done("email", 1))]
    for events in ([], [said], [started("charge-1-b"), said], email):
        assert not any("did not" in line for line in harness.expected_answer(events, world))


@pytest.mark.asyncio
async def test_a_broken_connection_is_retried_only_where_there_is_a_connection(tmp_path):
    """Found by a Postgres run on a busy machine: the connection broke in the middle of an append,
    which is a StorageError and an open run, as DESIGN.md says. So a worker continues that run.
    A journal in a file has no connection, and there the same error fails the trial."""

    class Breaks(MemoryJournal):
        async def append(self, run_id: str, record: Record) -> None:
            await super().append(run_id, record)
            if record.seq == 13 and not broken:
                broken.append(record)
                raise StorageError("the connection broke, and the record had landed")

    broken: list[Record] = []
    world = World(tmp_path)
    agent = make_agent(world, Breaks(), Points())
    with pytest.raises(StorageError):
        await drive(agent, world, "strict")
    assert world.read("storage") == []
    broken.clear()
    result = await drive(agent, world, "patient", storage_retries=1)
    assert result.stop_reason is StopReason.ANSWER
    assert len(broken) == len(world.read("storage")) == 1


def test_the_upper_bound_is_the_exact_one():
    """With no failure in n runs the bound is 1 - 0.05 ** (1/n), the "rule of three" made exact;
    with failures, the published Clopper-Pearson values (one-sided, 95%)."""
    for trials, bound in ((20, 0.1391), (150, 0.0198), (1000, 0.0030)):
        assert harness.upper_bound(0, trials) == pytest.approx(bound, abs=5e-5)
        assert harness.upper_bound(0, trials) == pytest.approx(1 - 0.05 ** (1 / trials))
    assert harness.upper_bound(1, 20) == pytest.approx(0.2161, abs=5e-5)
    assert harness.upper_bound(10, 100) == pytest.approx(0.1637, abs=5e-5)
    assert harness.upper_bound(5, 5) == 1.0
