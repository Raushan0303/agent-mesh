"""The eval gate's statistics (meshloop.evals.stats): how often it cries wolf, and what it sees.

A gate is only useful when its red means something. These tests run it thousands of times on
agents whose true pass rate is known: agents that did not change, where every red is a false
alarm (N1), and agents that got worse, where every green is a miss. The random numbers are
seeded, so each measured rate is the same on every machine. The simulation is evals/power.py's,
which measures the table of ADR 0005 with it, and the decision simulated is the gate's own.
"""

import math
import random
from fractions import Fraction
from itertools import combinations
from statistics import fmean

import pytest

from evals import power
from evals.power import MAX_DROP, fails
from meshloop.evals import wilson
from meshloop.evals.report import _TEST_RATE, _suspects
from meshloop.evals.stats import (
    FALSE_ALARM_RATE,
    Pair,
    collapse_chance,
    detectable_mean_drop,
    drop_p_value,
    mean_drop_p_value,
    mean_interval,
    mean_test_rate,
    significant_drops,
    too_small_to_judge,
    trials_to_tell,
)

RUNS = 1000  # simulated comparisons per row: a measured rate is good to about 1.5 points
HONEST = (
    "the eval gate fails an unchanged agent that passes 80% or 90% of the time in at most 5% of "
    "comparisons (measured at 4x3, 40x5, 40x10 and 40x1 cases x trials), and catches the drop it "
    "says it can detect at least 3 times in 4"
)
INTERVAL = (
    "a pass rate's 95% interval holds the true rate about 95 times in 100, averaged over true "
    "rates from 5% to 95% and counted exactly for 3, 5, 10 and 200 trials"
)


def simulated(
    rates: list[tuple[float, float]], trials: int, *, runs: int = RUNS, seed: int = 1
) -> list[list[Pair]]:
    return power.simulated(rates, trials, runs=runs, seed=seed)


SHAPES = [
    pytest.param(4, 3, id="4 cases x 3 trials"),
    pytest.param(40, 5, id="40 x 5"),
    pytest.param(40, 10, id="40 x 10"),
    pytest.param(40, 1, id="40 x 1"),
]


@pytest.mark.proof(HONEST)
@pytest.mark.parametrize("cases, trials", SHAPES)
@pytest.mark.parametrize("max_drop", [0.0, MAX_DROP])
def test_an_unchanged_agent_rarely_fails_the_gate(cases, trials, max_drop):
    """The gate used to test each case at about 5% with no correction, so an unchanged agent that passes 80% of the time failed 64% of runs at 40 x 5, and 99.8% at 40 x 1. Now at most 5% of runs fail at each shape, for an agent at 80%, one at 90%, and a suite whose cases differ (some always pass, some hardly ever)."""
    mixed = [(1.0, 0.95, 0.8, 0.5, 0.1)[i % 5] for i in range(cases)]
    for rates in ([0.8] * cases, [0.9] * cases, mixed):
        suites = simulated([(rate, rate) for rate in rates], trials)
        assert fails(suites, max_drop=max_drop) <= FALSE_ALARM_RATE, rates[:5]


@pytest.mark.proof(HONEST)
@pytest.mark.parametrize(
    "cases, trials, drop, caught",
    [
        pytest.param(4, 3, 0.51, 0.80, id="4 x 3 sees only a collapse"),
        pytest.param(40, 5, 0.13, 0.81, id="40 x 5"),
        pytest.param(40, 10, 0.09, 0.82, id="40 x 10"),
        pytest.param(40, 1, 0.30, 0.82, id="40 x 1"),
    ],
)
def test_the_drop_the_gate_says_it_can_detect_is_the_drop_it_catches(cases, trials, drop, caught):
    """The power, honestly. For an agent that passes 80% of the time, each shape catches the drop in its row about 4 times in 5, and the drop the gate prints (min_detectable_drop) is close to it. Four cases of three trials see nothing smaller than about 50 points."""
    suites = simulated([(0.8, 0.8 - drop)] * cases, trials)
    assert fails(suites) == pytest.approx(caught, abs=0.04)
    said = [
        detectable_mean_drop(s, _TEST_RATE, MAX_DROP)
        for s in simulated([(0.8, 0.8)] * cases, trials, runs=100)
    ]
    known = [d for d in said if d is not None]
    assert len(known) > 50 and fmean(known) == pytest.approx(drop, abs=0.07 if cases == 4 else 0.02)


@pytest.mark.proof(HONEST)
@pytest.mark.parametrize("max_drop", [0.0, MAX_DROP])
@pytest.mark.parametrize(
    "good, bad, trials",
    [
        pytest.param(20, 20, 5, id="20 pass and 20 fail, x 5"),
        pytest.param(32, 8, 5, id="32 pass and 8 fail, x 5"),
        pytest.param(32, 8, 10, id="32 pass and 8 fail, x 10"),
        pytest.param(10, 10, 5, id="10 pass and 10 fail, x 5"),
        pytest.param(32, 8, 1, id="32 pass and 8 fail, x 1"),
        pytest.param(6, 0, 1, id="6 pass, x 1"),
    ],
)
def test_cases_that_never_pass_do_not_make_the_detectable_drop_look_small(
    good, bad, trials, max_drop
):
    """A case that always fails cannot fall, so the fall is on the others. The estimate used to work from the mean pass rate, as if every case were at it: for 20 cases that always pass and 20 that never do it said half a point, and such a drop was never caught. Now the mean falls by exactly what the gate prints and is caught at least 3 times in 4, while two thirds of it is not: the number is not padded either."""
    steady = [Pair(trials, trials, trials, trials)] * good + [Pair(trials, 0, trials, 0)] * bad
    drop = detectable_mean_drop(steady, _TEST_RATE, max_drop)
    assert drop is not None

    def caught(share: float) -> float:
        fall = share * drop * (good + bad) / good
        rates = [(1.0, 1 - fall)] * good + [(0.0, 0.0)] * bad
        return fails(simulated(rates, trials), max_drop=max_drop)

    assert caught(1) >= 0.75
    assert caught(2 / 3) < 0.7


def test_no_detectable_drop_is_claimed_where_even_a_fall_to_nothing_is_missed():
    """Six cases of one trial, half of which passed: losing all three is luck 1 time in 8."""
    half = [Pair(1, 1, 1, 1)] * 3 + [Pair(1, 0, 1, 0)] * 3
    assert detectable_mean_drop(half, _TEST_RATE, MAX_DROP) is None
    assert fails(simulated([(1.0, 0.5)] * 6, 1)) < 0.75  # and a half is not a large fall there


@pytest.mark.parametrize(
    "trials, now, caught",
    [
        pytest.param(5, 0.0, 0.95, id="5 trials: from 95% to nothing"),
        pytest.param(5, 0.4, 0.29, id="5 trials: from 95% to 40%, mostly missed"),
        pytest.param(10, 0.2, 0.94, id="10 trials: from 95% to 20%"),
        pytest.param(10, 0.4, 0.66, id="10 trials: from 95% to 40%"),
    ],
)
def test_how_often_one_broken_case_of_forty_is_caught(trials, now, caught):
    """The mean over 40 cases hardly moves when one case breaks, so the tests of single cases must see it. What they see depends on the trials: at 5, only a case that all but stops passing."""
    suites = simulated([(0.95, now), *[(0.95, 0.95)] * 39], trials, runs=500)
    assert fails(suites) == pytest.approx(caught, abs=0.05)


def suspects(suite: list[Pair]) -> set[str]:
    changes = [power.change(f"c{i}", pair) for i, pair in enumerate(suite)]
    return {suspect.case for suspect in _suspects(changes, max_drop=MAX_DROP)}


def test_a_partial_fall_that_the_gate_misses_is_mostly_named():
    """One case of 40 falls from 100% to 40% at 5 trials: the gate alone sees it in about one run in three (EV-N3), and a test that saw more would cry wolf over the other 39. So the case is named, with what to run to know. Caught or named is two runs in three, and an agent that did not change gets a name in one run in five."""
    fallen = simulated([(1.0, 0.4), *[(0.9, 0.9)] * 39], 5)
    caught = fails(fallen)
    seen = fmean(fails([suite]) or "c0" in suspects(suite) for suite in fallen)
    assert caught < 0.36 and seen > 0.62
    unchanged = simulated([(0.9, 0.9)] * 40, 5)
    assert fmean(len(suspects(suite)) for suite in unchanged) < 0.3


@pytest.mark.parametrize("before, now", [(1.0, 0.4), (1.0, 0.6), (0.9, 0.5), (1.0, 0.8)])
def test_the_trials_it_asks_for_catch_the_fall(before, now):
    """The number is worked out exactly, and the gate itself, on that case alone, catches such a fall that often."""
    trials = trials_to_tell(before, now, _TEST_RATE, MAX_DROP)
    assert trials is not None and trials > 5
    assert fails(simulated([(before, now)], trials)) > 0.77
    assert fails(simulated([(before, now)], trials // 2)) < 0.8


def test_a_small_fall_takes_more_trials_than_anybody_runs():
    assert trials_to_tell(0.8, 0.75, _TEST_RATE, 0.0) is None
    assert trials_to_tell(1.0, 0.6, _TEST_RATE, 0.5) is None  # the fall itself is allowed


def test_a_collapse_costs_false_alarms_only_with_two_or_three_trials_and_the_gate_says_so():
    """A case that falls from every trial passing to none always fails the gate, and an unchanged case does that by luck at most 1 time in 4^trials. At 40 x 3 this alone is far above the 5% target, so the bound the gate prints counts it, and holds."""
    suites = simulated([(0.8, 0.8)] * 40, 3)
    bound = FALSE_ALARM_RATE + collapse_chance(suites[0])
    assert bound == pytest.approx(0.05 + 40 / 64)
    assert FALSE_ALARM_RATE < fails(suites) <= bound
    worst = simulated([(0.5, 0.5)] * 40, 5)
    assert fails(worst) <= FALSE_ALARM_RATE + collapse_chance(worst[0]) < 0.09
    assert collapse_chance([Pair(1, 1, 1, 0)] * 40) == 0.0  # one trial has no such rule


# ---- the tests behind the gate, against counting by hand ----------------------------------------


def by_counting(pairs: list[Pair]) -> Fraction:
    """The p-value of the mean's fall from its definition: over every way to deal each case's
    outcomes to the two reports, the share with no more passes now than there were."""
    counts: dict[int, int] = {0: 1}
    for pair in pairs:
        passed = pair.passed_before + pair.passed
        outcomes = [True] * passed + [False] * (pair.trials_before + pair.trials - passed)
        dealt: dict[int, int] = {}
        for now in combinations(outcomes, pair.trials):
            for so_far, ways in counts.items():
                dealt[so_far + sum(now)] = dealt.get(so_far + sum(now), 0) + ways
        counts = dealt
    observed = sum(pair.passed for pair in pairs)
    return Fraction(sum(w for k, w in counts.items() if k <= observed), sum(counts.values()))


def test_the_p_values_match_counting_every_way_to_deal_the_outcomes():
    """Unequal trial counts and cases that never vary included."""
    rnd = random.Random(7)
    for _ in range(40):
        pairs = []
        for _ in range(rnd.randint(1, 3)):
            before, now = rnd.randint(1, 4), rnd.randint(1, 4)
            pairs.append(Pair(before, rnd.randint(0, before), now, rnd.randint(0, now)))
        assert mean_drop_p_value(pairs) == pytest.approx(float(by_counting(pairs)))
        assert drop_p_value(pairs[0]) == pytest.approx(float(by_counting(pairs[:1])))


def test_the_mean_gets_the_cases_share_only_when_no_case_could_be_named():
    """At one trial a case's fall is luck half of the time, so the tests of single cases never fire and their half of the 5% would be lost: 5 of 10 cases lost (3.1% by luck) would pass. One case that could be named keeps the shares apart, or the two tests would add up to more than 5%."""
    single = [Pair(1, 1, 1, 0)] * 5 + [Pair(1, 1, 1, 1)] * 5
    assert mean_test_rate(single, _TEST_RATE) == FALSE_ALARM_RATE
    assert _TEST_RATE < mean_drop_p_value(single) < FALSE_ALARM_RATE
    assert mean_test_rate([*single, Pair(5, 5, 5, 0)], _TEST_RATE) == _TEST_RATE


@pytest.mark.parametrize(
    "pairs, too_small",
    [
        pytest.param([Pair(1, 1, 1, 0)] * 4, True, id="4 passes of one trial: lost 1 time in 16"),
        pytest.param([Pair(1, 1, 1, 0)] * 5, False, id="5 passes of one trial: 1 time in 32"),
        pytest.param([Pair(1, 1, 1, 0), *[Pair(1, 1, 1, 1)] * 4], False, id="and one of 5 lost"),
        pytest.param([Pair(2, 2, 2, 1)], True, id="2 of 2: 1 time in 6"),
        pytest.param([Pair(3, 2, 3, 1)], True, id="2 of 3: 1 time in 5"),
        pytest.param([Pair(3, 3, 3, 2)], False, id="3 of 3: 1 time in 20"),
        pytest.param([Pair(10, 4, 10, 3)], False, id="4 of 10, one lost: all four, 1 time in 23"),
    ],
)
def test_a_suite_is_too_small_only_when_the_test_would_pass_the_loss_of_everything(
    pairs, too_small
):
    """The rule for untestable suites stands in for the test of the mean, so it must ask that test's own question. It used to compare with 2.5% where the test has 5%, so with five passes of one trial any single flip failed the gate, though the test would have caught the loss of all five."""
    assert too_small_to_judge(pairs, _TEST_RATE) is too_small
    lost = [Pair(p.trials_before, p.passed_before, p.trials, 0) for p in pairs]
    assert (mean_drop_p_value(lost) > mean_test_rate(lost, _TEST_RATE)) is too_small


@pytest.mark.parametrize(
    "cases, trials, rate, unchanged, collapsed",
    [
        pytest.param(6, 1, 0.8, 0.05, 0.95, id="6 x 1 at 80%"),
        pytest.param(5, 1, 0.9, 0.05, 0.95, id="5 x 1 at 90%"),
        pytest.param(1, 3, 0.9, 0.05, 0.95, id="1 x 3 at 90%"),
    ],
)
def test_a_small_suite_is_quiet_for_an_unchanged_agent_and_still_sees_a_collapse(
    cases, trials, rate, unchanged, collapsed
):
    """With 2.5% as the bound for "too small", these failed 18%, 27% and 21% of unchanged runs. The table promises no bound at these sizes, but that noise bought little: a fall to 10% is still caught in all but a few runs, 1 to 3 in 100 more than before."""
    assert fails(simulated([(rate, rate)] * cases, trials)) <= unchanged
    assert fails(simulated([(rate, 0.1)] * cases, trials)) >= collapsed


def test_naming_one_unchanged_case_is_held_to_the_rate_over_all_cases():
    """Holm's correction, and Tarone's refinement of it. Ten of 40 cases really broke; the chance of naming any of the other 30 stays under the rate. And a case at 10 of 10 that fell to 3 of 10 is named among 39 steady ones, where dividing the rate by all 40 cases would miss it."""
    suites = simulated([(0.9, 0.2)] * 10 + [(0.8, 0.8)] * 30, 10)
    named = [significant_drops(s, FALSE_ALARM_RATE) for s in suites]
    assert sum(any(i >= 10 for i in found) for found in named) / RUNS <= FALSE_ALARM_RATE
    assert fmean(len([i for i in found if i < 10]) for found in named) > 5
    fallen, steady = Pair(10, 10, 10, 3), Pair(10, 10, 10, 10)
    assert significant_drops([fallen, *[steady] * 39], _TEST_RATE) == {0}
    assert drop_p_value(fallen) > _TEST_RATE / 40  # plain Holm's bound


# ---- intervals ------------------------------------------------------------------------------------


def test_wilson_matches_known_values():
    """Against the values published for the interval (Newcombe 1998, table I)."""
    assert wilson(81, 263) == pytest.approx((0.2553, 0.3662), abs=5e-5)
    assert wilson(15, 148) == pytest.approx((0.0624, 0.1605), abs=5e-5)
    assert wilson(0, 20) == pytest.approx((0.0, 0.1611), abs=5e-5)
    assert wilson(1, 29) == pytest.approx((0.0061, 0.1718), abs=5e-5)
    assert wilson(5, 5)[1] == 1.0 and wilson(0, 5)[0] == 0.0  # exactly
    for bad in ((1, 0), (3, 2), (-1, 2)):
        with pytest.raises(ValueError):
            wilson(*bad)
    with pytest.raises(ValueError):
        wilson(1, 2, confidence=95)


@pytest.mark.proof(INTERVAL)
@pytest.mark.parametrize("trials, least", [(3, 0.83), (5, 0.89), (10, 0.91), (200, 0.93)])
def test_an_interval_holds_the_true_rate_about_95_times_in_100(trials, least):
    """Counted exactly, for true pass rates from 5% to 95%: the average is 95% or so at every size, and the worst rate is not far below. Few trials give a wide interval, not a wrong one."""

    def coverage(rate: float) -> float:
        return math.fsum(
            math.comb(trials, k) * rate**k * (1 - rate) ** (trials - k)
            for k in range(trials + 1)
            if wilson(k, trials)[0] <= rate <= wilson(k, trials)[1]
        )

    covered = [coverage(percent / 100) for percent in range(5, 96)]
    assert min(covered) >= least and 0.94 <= fmean(covered) <= 0.97


def test_a_suites_interval_counts_all_of_its_trials():
    """With the same trials in every case it is the interval of all the trials together. A case with few trials makes it wider, since each case weighs the same in the mean."""
    assert mean_interval([0.8, 0.6], [5, 5]) == pytest.approx(wilson(7, 10))
    low, high = mean_interval([0.8, 0.6], [5, 1])
    even_low, even_high = mean_interval([0.8, 0.6], [3, 3])
    assert low < even_low and even_high < high
