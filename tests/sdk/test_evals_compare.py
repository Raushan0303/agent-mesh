"""What a comparison says beside the pass rates: the cost, tokens and time of a trial (EV-N1),
and a new or changed case that never passed (EV-N2).

Each eval here really runs, on a scripted model whose tokens and answers the test chooses, so
what is compared is what a product's report would hold. No network, no key.
"""

from __future__ import annotations

from typing import Any

import pytest

from meshloop import Agent, ConfigError, Price
from meshloop.evals import Case, Comparison, Report, Setup, Suite, contains, judge
from meshloop.evals.__main__ import main as cli
from meshloop.testing import FakeLLM, reply
from meshloop.types import Usage
from tests.sdk.test_evals import report_of

PRICES = {"m": Price(input=1.0, output=1.0)}
COST_GATE = (
    "a gate with a cost limit fails when a trial costs more than the limit allows, and when the "
    "cost is not known"
)
NEW_CASE = (
    "a new or changed case that passes no trial fails the gate until it is accepted as failing"
)


def report(
    cases: dict[str, tuple[int, str]],
    *,
    prices: dict[str, Price] | None = PRICES,
    trials: int = 2,
    counted: bool = True,
    expect: tuple[Any, ...] = (),
    asks: str = "?",
) -> Report:
    """An eval of ``cases``: the tokens each trial takes, and what the agent answers. Another
    ``asks`` makes another version of each case."""

    def agent(setup: Setup) -> Agent:
        tokens, answer = cases[setup.case.id]
        said = reply(answer, usage=Usage(input_tokens=tokens), model="m")
        if not counted:
            said = said.model_copy(update={"usage": None})
        limits: dict[str, Any] = {} if prices is None else {"max_output_tokens": 100}
        return Agent("m", provider=FakeLLM(said), prices=prices, journal=setup.journal, **limits)

    asked = [Case(name, f"{name}{asks}", expect=[contains("yes"), *expect]) for name in cases]
    return Suite("s", asked, agent=agent).run(trials=trials)


def only(comparison: Comparison) -> str:
    (problem,) = comparison.problems
    return problem


# ---- 1. Cost, tokens and time (EV-N1) -----------------------------------------------------------


def test_the_cost_is_shown_next_to_a_pass_rate_that_held():
    """EV-N1: an agent that went from 1,000 to 50,000 tokens a trial compared as "OK", and nothing in the output said what it costs. It still passes without a limit, since a dearer agent can be meant, but the numbers are printed, with the cases that rose most."""
    before = report({"a": (1_000, "yes"), "b": (1_000, "yes")})
    now = report({"a": (50_000, "yes"), "b": (1_200, "yes")}, trials=3)
    comparison = now.compare(before)
    assert comparison.ok and comparison.max_cost_rise is None
    text = comparison.table()
    assert "cost $0.00100 to $0.0256 (25.6 times as much)" in text
    assert "tokens 1,000 to 25,600 (25.6 times as much)" in text
    assert "time " in text
    assert "the cost rose most in: a $0.00100 to $0.0500 (50 times as much); b " in text


@pytest.mark.proof(COST_GATE)
@pytest.mark.parametrize(
    "limit, tokens, ok",
    [(0.2, 1_200, True), (0.2, 1_201, False), (0.0, 1_000, True), (0.0, 1_001, False)],
)
def test_a_rise_beyond_the_limit_fails_the_gate_and_the_limit_itself_does_not(limit, tokens, ok):
    """The limit is the most allowed. The rise is of a mean trial, so a report with more trials is no dearer."""
    before = report({"a": (1_000, "yes")})
    comparison = report({"a": (tokens, "yes")}, trials=4).compare(before, max_cost_rise=limit)
    assert comparison.ok is ok
    if not ok:
        assert only(comparison).startswith(f"max_cost_rise allows {limit:.0%} more")
        assert "went from $0.00100 to" in only(comparison)


def test_an_agent_that_got_cheaper_passes_any_limit():
    before = report({"a": (1_000, "yes")})
    comparison = report({"a": (100, "yes")}).compare(before, max_cost_rise=0.0)
    assert comparison.ok and "(-90.0%)" in comparison.table()
    assert "the cost rose most" not in comparison.table()


@pytest.mark.proof(COST_GATE)
@pytest.mark.parametrize("which", ["now", "in the baseline"])
def test_a_cost_nobody_knows_fails_a_limit_and_is_never_read_as_zero(which):
    """A model without a price, or a reply without token counts: the gate cannot measure, so it does not pass. Without a limit it is shown as unknown."""
    known, unknown = report({"a": (1_000, "yes")}), report({"a": (1_000, "yes")}, prices=None)
    before, now = (known, unknown) if which == "now" else (unknown, known)
    comparison = now.compare(before, max_cost_rise=10.0)
    assert not comparison.ok and f"the cost {which} is unknown" in only(comparison)
    assert now.compare(before).ok and "unknown" in now.compare(before).table()


@pytest.mark.proof(COST_GATE)
def test_an_agent_that_was_free_and_no_longer_is_fails_a_limit():
    """Nothing is a part of zero, so any cost is beyond the limit."""
    free = report({"a": (1_000, "yes")}, prices={"m": Price(input=0, output=0)})
    paid = report({"a": (1_000, "yes")})
    assert "went from $0.00 to $0.00100" in only(paid.compare(free, max_cost_rise=100.0))
    assert free.compare(free, max_cost_rise=0.0).ok


def test_only_the_compared_cases_count_and_not_the_judges():
    """A new case makes the suite dearer, not the agent. And what a judge costs is about the eval."""
    before = report({"a": (1_000, "yes")})
    now = report({"a": (1_000, "yes"), "new": (90_000, "yes")})
    assert now.compare(before, max_cost_rise=0.0).ok

    def judged(tokens: int) -> Any:
        verdict = reply('{"reason": "ok", "score": 9}', usage=Usage(input_tokens=tokens), model="j")
        return judge(
            "Polite.",
            model="j",
            provider=FakeLLM(*[verdict] * 4),
            prices={"j": Price(input=1.0, output=1.0)},
        )

    cheap = report({"a": (1_000, "yes")}, expect=(judged(10),))
    dear = report({"a": (1_000, "yes")}, expect=(judged(9_000),))
    comparison = dear.compare(cheap, max_cost_rise=0.0)
    assert comparison.ok and comparison.compared == ("a",)


def test_tokens_that_were_not_reported_are_unknown():
    """A reply without counts leaves the tokens unknown; the comparison does not print a number that is too low."""
    before = report({"a": (1_000, "yes")})
    now = report({"a": (1_000, "yes")}, counted=False)
    spent = now.compare(before).spending
    assert spent is not None and spent.tokens.now is None and spent.tokens.baseline == 1_000


@pytest.mark.parametrize("limit", [-0.1, float("nan"), float("inf"), True, "0.2"])
def test_a_limit_that_is_no_limit_is_refused(limit):
    """NaN is not less than anything, so it would let every cost through."""
    a = report({"a": (1, "yes")})
    with pytest.raises(ConfigError, match="max_cost_rise must be a number of 0 or more"):
        a.compare(a, max_cost_rise=limit)


# ---- 2. A new or changed case that never passed (EV-N2) -----------------------------------------


@pytest.mark.proof(NEW_CASE)
def test_a_new_case_that_never_passes_fails_the_gate_until_it_is_accepted():
    """EV-N2: a new case that failed every trial was listed as "new cases: b" and the gate said OK. Saved as the next baseline it could not fall any more: a guard that guards nothing. Now it fails, unless the person who adds it says that it is meant to fail for now."""
    before = report({"a": (10, "yes")})
    now = report({"a": (10, "yes"), "b": (10, "no")})
    comparison = now.compare(before)
    assert not comparison.ok
    assert "1 new or changed case passed no trial: b (0 of 2)" in only(comparison)
    assert "new cases: b (0 of 2 passed)" in comparison.table()

    assert not now.compare(before, accept=["b"]).ok
    accepted = now.compare(before, accept_failing=["b"])
    assert accepted.ok and accepted.accepted_failing == ("b",) and accepted.accepted == ()
    assert "accepted as failing for now, so they guard nothing yet: b" in accepted.table()


@pytest.mark.proof(NEW_CASE)
def test_a_changed_case_that_now_passes_nothing_is_not_covered_by_accepting_the_change():
    """SK-E4: the question was edited, "b" was accepted as changed, and it went from 3 of 3 to 0 of 3 with "OK" and no number. "I meant to change it" is not "it is meant to fail", so the second needs its own word."""
    before = report({"a": (10, "yes"), "b": (10, "yes")}, trials=3)
    edited = report({"b": (10, "no")}, trials=3, asks=", please?")
    now = Report.build(suite="s", trials=3, k=1, cases=[before.cases[0], *edited.cases])
    counts = "b (0 of 3 passed; 3 of 3 before the change)"

    for accept in ([], ["b"]):
        comparison = now.compare(before, accept=accept)
        assert not comparison.ok and counts in comparison.table()
        assert "1 new or changed case passed no trial: b (0 of 3)" in comparison.problems[-1]
        assert len(comparison.problems) == 2 - len(accept)

    meant = now.compare(before, accept_failing=["b"])  # which says that the change is meant too
    assert meant.ok and meant.accepted_failing == ("b",)


def test_a_changed_case_shows_how_it_did_and_still_needs_its_change_accepted():
    """Naming a case as failing covers its change only while it passes nothing: an old entry in the file must not let a weaker grader through later."""
    before = report({"a": (10, "yes"), "b": (10, "no")})
    edited = report({"b": (10, "yes")}, asks=", please?")
    now = Report.build(suite="s", trials=2, k=1, cases=[before.cases[0], *edited.cases])
    comparison = now.compare(before, accept_failing=["b"])
    assert "1 case changed since the baseline" in only(comparison)
    assert "b (2 of 2 passed; 0 of 2 before the change)" in comparison.table()
    assert now.compare(before, accept=["b"]).ok
    (counts,) = comparison.changed_cases
    assert (counts.passed, counts.baseline_passed) == (2, 0)


def test_a_new_case_that_passes_needs_nobody_and_shows_how_it_did():
    before = report({"a": (10, "yes")})
    comparison = report({"a": (10, "yes"), "b": (10, "yes")}).compare(before)
    assert comparison.ok and "new cases: b (2 of 2 passed)" in comparison.table()


def test_a_case_that_has_never_passed_is_named_in_every_comparison():
    """An accepted case that still fails is in both reports the next time. It cannot fail the gate, so the output keeps saying that it guards nothing."""
    both = {"a": (10, "yes"), "b": (10, "no")}
    comparison = report(both).compare(report(both))
    assert comparison.ok and comparison.never_passed == ("b",)
    assert "these cases cannot show a regression: b" in comparison.table()


# ---- 3. The same from a shell -------------------------------------------------------------------


@pytest.mark.proof(COST_GATE)
def test_the_command_takes_the_limit_and_the_file_of_failing_cases(tmp_path, capsys):
    """What CI runs: exit 0 without a limit, 1 beyond it, 2 for a limit that is none."""
    old, new, failing = (str(tmp_path / name) for name in ("old.json", "new.json", "failing.txt"))
    report({"a": (1_000, "yes")}).save(old)
    report({"a": (2_000, "yes"), "b": (1, "no")}).save(new)
    (tmp_path / "failing.txt").write_text("# answered by a person until March\nb\n")

    assert cli(["compare", new, old]) == 1 and "b (0 of 2)" in capsys.readouterr().out
    assert cli(["compare", new, old, "--accept", failing]) == 1
    capsys.readouterr()
    command = ["compare", new, old, "--accept-failing", failing]
    assert cli(command) == 0 and "cost $0.00100 to $0.00200" in capsys.readouterr().out
    assert cli([*command, "--max-cost-rise", "0.5"]) == 1
    assert "FAIL: max_cost_rise allows 50% more" in capsys.readouterr().out
    assert cli([*command, "--max-cost-rise", "1"]) == 0
    capsys.readouterr()
    assert cli([*command, "--max-cost-rise", "nan"]) == 2


# ---- 4. A case that fell and failed nothing (EV-N3) ---------------------------------------------


def test_a_case_that_fell_and_passed_the_gate_is_named_with_what_to_run():
    """One case of 40 falls from 5 of 5 to 2 of 5. Luck does that to one unchanged case in 12, so among 40 it proves nothing, and the gate said "OK" with a row in a table. It still says OK, since a gate that fails on such a fall is red most days, and it says how to find out."""
    steady = {f"c{i}": [True] * 5 for i in range(39)}
    before = report_of({**steady, "fell": [True] * 5})
    comparison = report_of({**steady, "fell": [True] * 2 + [False] * 3}).compare(before)
    assert comparison.ok
    assert [(s.case, s.trials) for s in comparison.suspects] == [("fell", 10)]
    assert (
        "look again: 'fell' fell from 5 of 5 to 2 of 5, and does not fail the gate, since luck "
        "does that to 8% of unchanged cases. To know, run this case alone in new stores, before "
        "the change and after: with 10 trials each, a fall this large fails 4 times in 5"
    ) in comparison.table()


def test_only_a_fall_that_fails_nothing_is_a_suspect():
    """A case that fails the gate by itself is a problem already, one that fell a little is luck, a fall that is allowed is allowed, and for a scripted agent every fall is real."""
    before = report_of({"a": [True] * 10, "b": [True] * 10, "c": [True] * 10})
    now = report_of(
        {
            "a": [True] * 1 + [False] * 9,  # fails
            "b": [True] * 9 + [False],  # luck
            "c": [True] * 6 + [False] * 4,  # between the two
        }
    )
    comparison = now.compare(before)
    assert not comparison.ok and "'a'" in " ".join(comparison.problems)
    assert [s.case for s in comparison.suspects] == ["c"]
    assert now.compare(before, max_drop=0.5).suspects == ()
    assert now.compare(before, exact=True).suspects == ()
