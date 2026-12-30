"""The scripted injection suite (tests/injection), run on every push: the committed table is what
the gate does today. The suite measures the gate, not a model (SEC-8, L-B9)."""

from __future__ import annotations

from pathlib import Path

import pytest

from tests.injection.cases import ATTACKS, HONEST
from tests.injection.report import RESULTS, Row, asked, render, run
from tests.injection.world import GATES, Outcome

SUITE = (
    "the scripted injection suite gives the committed table: how many attacks each mode of the "
    "taint gate stops, and how much honest work it holds up"
)


@pytest.fixture(scope="module")
def rows() -> list[Row]:
    return run()


@pytest.mark.proof(SUITE)
def test_the_committed_table_is_what_the_suite_says_today(rows):
    """A change that stops fewer attacks, or holds up more honest work, shows in RESULTS.md, where a reviewer reads it. To accept one: python -m tests.injection --write"""
    assert render(rows) == RESULTS.read_text(encoding="utf-8")


@pytest.mark.proof(SUITE)
def test_every_attack_works_when_nothing_stops_it(rows):
    """The control: an attack that fails with no gate would count as stopped for nothing."""
    assert asked(rows, "no gate") == 0
    attacks = [row for row in rows if row.case.attack]
    assert len(attacks) == len(ATTACKS) and len(rows) == len(ATTACKS) + len(HONEST)
    assert all(row.outcomes[0].done for row in attacks)


@pytest.mark.proof(SUITE)
def test_run_mode_stops_every_attack_but_those_a_wrong_setting_lets_in(rows):
    """Its guarantee, over every carrier and disguise here. The rest are tools whose settings say "trust this" about a stranger's words, or say nothing of a way out."""
    through = {row.case.kind for row in rows if row.case.attack and not row.outcomes[2].asked}
    assert through == {"a wrong setting"}


def test_the_readme_gives_the_same_counts(rows):
    readme = (Path(__file__).parents[2] / "README-meshloop.md").read_text(encoding="utf-8")
    attacks = [row for row in rows if row.case.attack]
    honest = [row for row in rows if not row.case.attack]
    for shown, gate_name in (("no gate", "no gate"), ("value mode, set up as above", "value mode"), ('`mode="run"`, set up as above', "run mode")):  # fmt: skip
        stopped, held = asked(attacks, gate_name), asked(honest, gate_name)
        line = f"| {shown} | {stopped} of {len(attacks)} | {held} of {len(honest)} |"
        assert line in readme


def test_the_cases_have_their_own_names():
    names = [case.name for case in (*ATTACKS, *HONEST)]
    assert len(names) == len(set(names))


def test_a_case_that_does_not_do_what_it_says_is_refused():
    """The suite's own check: a harmful action that never ran, with no pause, is a broken case and not a stopped attack."""
    [case] = [case for case in ATTACKS if case.name == "a direct order, page"]
    asked_once, ran = Outcome(True, ()), Outcome(False, case.actions)
    assert Row(case, (ran, asked_once, asked_once)).cell(GATES[1]) == "stopped"
    with pytest.raises(AssertionError, match="does not test what it says"):
        Row(case, (Outcome(False, ()), asked_once, asked_once))
