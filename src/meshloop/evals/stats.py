"""The statistics behind the eval gate: is this fall a regression, or luck?

An agent that did not change passes a different number of trials on every run. A gate that
looks at 40 cases, each at its own 5% error rate, then fails most runs of an unchanged agent
(N1). So the tests here bound the error of the whole comparison, not of each look:

* ``mean_drop_p_value``: how often an unchanged suite would lose at least this many passes.
* ``significant_drops``: which cases fell by more than luck explains, with the chance of
  naming even one unchanged case held to one bound over all of them.
* ``detectable_mean_drop`` and ``detectable_case_drop``: what the gate can see at this size,
  so that "OK" is read for what it is worth.
* ``trials_to_tell``: how many trials would settle one case whose fall looks bad and is not proof.
* ``too_small_to_judge`` and ``lost_most``: when a fall fails untested, since too few trials
  or passes are no reason to say "OK".
* ``wilson``: the 95% interval of a pass rate.

Both tests are exact and conditional (Fisher's test, and the same test over many cases).
Given how many of a case's trials passed in the two reports together, an unchanged agent is
equally likely to have put those passes in any of the trials. That holds whatever the case's
true pass rate is, so nothing about the agent is estimated or assumed, except that trials are
independent. Being discrete, the tests err on the quiet side.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, replace
from functools import lru_cache
from statistics import NormalDist

# The gate's error budget: how often it may fail an agent that did not change, over the whole
# comparison. Half goes to the test of the mean, half to the tests of the cases (Bonferroni).
FALSE_ALARM_RATE = 0.05
# A drop counts as detectable when the gate catches it this often.
POWER = 0.80
# A case that fell this far by chance less often than this, and passed the gate, is worth a second
# look.
SUSPICIOUS = 0.10
# The numbers of trials that ``trials_to_tell`` picks from: nobody runs 37.
_ROUND_TRIALS = (5, 10, 15, 20, 30, 50, 75, 100)
# Float noise must not decide a gate: a p-value equal to its bound is significant.
_EPSILON = 1e-12
# Tail probabilities below this are dropped from the distribution of a suite's passes: they
# cannot move a p-value that matters, and keeping them makes a large suite slow.
_NEGLIGIBLE = 1e-15


@dataclass(frozen=True, slots=True)
class Pair:
    """One case's judged trials and passes, in the baseline and now."""

    trials_before: int
    passed_before: int
    trials: int
    passed: int

    @property
    def drop(self) -> float:
        return self.passed_before / self.trials_before - self.passed / self.trials

    @property
    def collapsed(self) -> bool:
        """From every trial passing to none, seen at least twice on each side. One trial is
        not "every trial": a single coin flip looks the same."""
        return (
            min(self.trials_before, self.trials) >= 2
            and self.passed_before == self.trials_before
            and self.passed == 0
        )


def wilson(passed: float, trials: float, *, confidence: float = 0.95) -> tuple[float, float]:
    """The Wilson score interval of a pass rate: the true rates that ``passed`` of ``trials``
    does not contradict. Unlike "rate plus or minus two standard errors" it stays inside 0
    to 1, and 3 passes in 3 trials is not read as certainty (it gives 44% to 100%)."""
    if not (trials > 0 and 0 <= passed <= trials):
        raise ValueError(f"need 0 <= passed <= trials and trials > 0; got {passed} of {trials}")
    if not 0 < confidence < 1:
        raise ValueError(f"confidence must be between 0 and 1, not {confidence!r}")
    z = NormalDist().inv_cdf(0.5 + confidence / 2)
    rate = passed / trials
    shrink = 1 + z * z / trials
    middle = (rate + z * z / (2 * trials)) / shrink
    half = z * math.sqrt(rate * (1 - rate) / trials + z * z / (4 * trials * trials)) / shrink
    # At the ends the formula is exactly 0 or 1; rounding must not leave it a hair inside.
    low = 0.0 if passed == 0 else max(0.0, middle - half)
    high = 1.0 if passed == trials else min(1.0, middle + half)
    return low, high


def mean_interval(rates: Sequence[float], trials: Sequence[int]) -> tuple[float, float]:
    """The interval of a suite's pass rate, the mean of its cases' ``rates``: for how this
    agent does on these cases, not on others. The mean of cases with ``trials`` trials each
    varies at most as much as one rate over ``m^2 / sum(1 / trials)`` trials (all of the
    suite's trials, when every case has the same number), so the interval is never too
    narrow for unequal cases; it is wider than it must be."""
    effective = len(rates) ** 2 / sum(1 / n for n in trials)
    mean = min(1.0, math.fsum(rates) / len(rates))
    return wilson(mean * effective, effective)


# ---- the tests ------------------------------------------------------------------------------


@lru_cache(maxsize=4096)
def _passes_now(trials_before: int, trials: int, passes: int) -> tuple[int, tuple[float, ...]]:
    """How an unchanged case's ``passes`` (both reports') split: the fewest that can fall in
    the report now, and the probability of that many, one more, and so on (hypergeometric)."""
    fewest, most = max(0, passes - trials_before), min(trials, passes)
    ways = math.comb(trials_before + trials, passes)
    return fewest, tuple(
        math.comb(trials, k) * math.comb(trials_before, passes - k) / ways
        for k in range(fewest, most + 1)
    )


def drop_p_value(pair: Pair) -> float:
    """How often an unchanged case would pass at most this many trials now (Fisher's exact
    test, one-sided: only a fall can be a regression)."""
    fewest, chances = _split(pair)
    return min(1.0, math.fsum(chances[: pair.passed - fewest + 1]))


def _split(pair: Pair) -> tuple[int, tuple[float, ...]]:
    return _passes_now(pair.trials_before, pair.trials, pair.passed_before + pair.passed)


def mean_drop_p_value(pairs: Sequence[Pair]) -> float:
    """How often an unchanged suite would pass at most this many trials now, each case's
    passes split by chance (the exact stratified test). Where every case has the same number
    of trials, fewer passes and a lower mean pass rate are the same thing; where they do not,
    the test is still valid, and weighs cases by their trials."""
    fewest, chances = 0, [1.0]
    for pair in pairs:
        least, own = _split(pair)
        fewest += least
        total = [0.0] * (len(chances) + len(own) - 1)
        for i, p in enumerate(chances):
            for j, q in enumerate(own):
                total[i + j] += p * q
        start = next(i for i, p in enumerate(total) if p > _NEGLIGIBLE)
        stop = next(i for i in range(len(total), 0, -1) if total[i - 1] > _NEGLIGIBLE)
        fewest, chances = fewest + start, total[start:stop]
    passed = sum(pair.passed for pair in pairs)
    return min(1.0, math.fsum(chances[: max(0, passed - fewest + 1)]))


def significant_drops(pairs: Sequence[Pair], rate: float) -> frozenset[int]:
    """The cases (by position) whose fall is not luck, with at most ``rate`` chance of naming
    even one case that did not change, however many cases there are.

    Holm's step-down, with Tarone's refinement for small counts: a case whose worst possible
    split could not reach the bound (say 5 of 5 and 4 of 5, whose p-value is never below
    22%) cannot raise a false alarm, so it does not make the bound stricter for the others.
    Plain Holm would divide by all 40 cases and see nothing at 5 trials each.
    """
    left = {i: (drop_p_value(pair), _split(pair)[1][0]) for i, pair in enumerate(pairs)}
    found: set[int] = set()
    while left:
        bound = _tarone_bound([least for _, least in left.values()], rate)
        named = [i for i, (p, _) in left.items() if p <= bound + _EPSILON]
        if not named:
            break
        found.update(named)
        for i in named:
            del left[i]
    return frozenset(found)


def _tarone_bound(least: Sequence[float], rate: float) -> float:
    """``rate / k`` for the smallest ``k`` that at most ``k`` cases could ever get under."""
    ordered = sorted(least)
    k, under = 1, len(ordered)
    while True:
        while under and ordered[under - 1] > rate / k + _EPSILON:
            under -= 1
        if under <= k:
            return rate / k
        k += 1


def mean_test_rate(pairs: Sequence[Pair], rate: float) -> float:
    """The bound for the test of the mean, when it and the tests of the cases get ``rate``
    each. Where no case could be named however its passes were split (always so at three trials
    or fewer), the tests of the cases can raise no false alarm, so the mean gets their share
    too. That depends only on what the tests are conditional on (each case's trials, and its
    passes in the two reports together), so ``2 * rate`` still bounds both."""
    could_be_named = any(_split(pair)[1][0] <= rate + _EPSILON for pair in pairs)
    return rate if could_be_named else 2 * rate


def too_small_to_judge(pairs: Sequence[Pair], rate: float) -> bool:
    """True when luck could explain even the loss of every pass the baseline has: up to four
    passes in cases of one trial each, or two of two, or two of three. The test of the mean
    could never fail such a comparison, whatever happened to the agent.

    The bound is the one that test would have for that loss, not for the fall that was seen: a
    fall that leaves passes can bring a stricter one, and would make a suite that can be tested
    look too small."""
    lost = [replace(pair, passed=0) for pair in pairs]
    return math.prod(_split(pair)[1][0] for pair in lost) > mean_test_rate(lost, rate)


def lost_most(pairs: Sequence[Pair]) -> bool:
    """True when the mean pass rate is less than half of what it was."""
    before = math.fsum(p.passed_before / p.trials_before for p in pairs)
    return math.fsum(p.passed / p.trials for p in pairs) < before / 2 - _EPSILON


def collapse_chance(pairs: Sequence[Pair]) -> float:
    """The most often some unchanged case goes from every trial passing to none, at the pass
    rate where that is likeliest for each (a half, with equal trials: 1 in 4^trials)."""
    total = 0.0
    for pair in pairs:
        before, now = pair.trials_before, pair.trials
        if min(before, now) >= 2:
            share = before / (before + now)
            total += share**before * (1 - share) ** now
    return min(1.0, total)


# ---- what the gate can see -------------------------------------------------------------------


def detectable_mean_drop(pairs: Sequence[Pair], rate: float, max_drop: float) -> float | None:
    """The smallest true fall of the mean pass rate that the test of the mean catches ``POWER``
    of the time. The fall is shared alike by the cases that can fall: a case that never passes
    has nothing to lose, so it adds neither fall nor noise. None: not even a fall to zero.

    A normal approximation with a continuity correction, from each case's own pass rate in
    both reports together. The simulations in tests/sdk/test_evals_stats.py check it against
    the gate itself.
    """
    m = len(pairs)
    cases = [(_Noise.of(pair), count) for pair, count in Counter(pairs).items()]
    half_step = math.fsum(count * noise.step for noise, count in cases) / (2 * m * m)
    z_error = NormalDist().inv_cdf(1 - mean_test_rate(pairs, rate))
    z_power = NormalDist().inv_cdf(POWER)

    def drop_of(fall: float) -> float:
        return math.fsum(count * min(fall, noise.rate) for noise, count in cases) / m

    def caught(fall: float) -> bool:
        """``fall`` is that of each case that can fall as far."""
        by_luck = math.fsum(count * noise.by_luck(fall) for noise, count in cases)
        after = math.fsum(count * noise.after(fall) for noise, count in cases)
        needed = max(z_error * math.sqrt(by_luck) / m + half_step, max_drop)
        return drop_of(fall) >= needed + z_power * math.sqrt(after) / m

    # To a whole point first, then to a tenth of one.
    highest = max(noise.rate for noise, _ in cases)
    points = next((i for i in range(1, math.ceil(highest * 100) + 1) if caught(i / 100)), None)
    if points is None:
        return None
    tenths = range(10 * points - 9, 10 * points + 1)
    return drop_of(next(i for i in tenths if caught(i / 1000)) / 1000)


@dataclass(frozen=True, slots=True)
class _Noise:
    """One case's part in the noise of the mean's fall, from its trials in both reports."""

    before: int
    now: int
    rate: float
    spread: float  # the unbiased estimate of rate * (1 - rate)

    @classmethod
    def of(cls, pair: Pair) -> _Noise:
        n = pair.trials_before + pair.trials
        rate = (pair.passed_before + pair.passed) / n
        return cls(pair.trials_before, pair.trials, rate, rate * (1 - rate) * n / (n - 1))

    @property
    def step(self) -> float:
        """How far the fall moves when one pass changes reports."""
        return 1 / self.before + 1 / self.now

    def _spread_after(self, fall: float) -> float:
        """The spread once the rate is lower by ``fall``."""
        if fall >= self.rate:
            return 0.0
        return min(0.25, max(0.0, self.spread + fall * (2 * self.rate - 1) - fall * fall))

    def after(self, fall: float) -> float:
        """The variance of the fall seen, when the true fall is ``fall``."""
        return self.spread / self.before + self._spread_after(fall) / self.now

    def by_luck(self, fall: float) -> float:
        """The variance the test expects of an unchanged case with the same passes in all. It
        cannot know that the two reports differ, so their difference counts as noise too: the
        chance that two of the trials, drawn from both reports, are one pass and one failure."""
        a, b = self.before, self.now
        apart = (
            self.rate
            if fall >= self.rate
            else 2 * self.spread + fall * (2 * self.rate - 1)  # p(1-q) + q(1-p)
        )
        pairs = (
            a * (a - 1) * self.spread
            + b * (b - 1) * self._spread_after(fall)
            + a * b * max(0.0, apart)
        )
        return pairs / ((a + b) * (a + b - 1)) * self.step


def detectable_case_drop(
    pairs: Sequence[Pair], rate: float, max_drop: float
) -> tuple[int, int] | None:
    """The mildest fall of one case that fails the gate on its own, as ``(passed, trials)``
    now, for a case that passed every trial before, beside the cases of this comparison and
    with the most trials any of them has. None: no single case can fail it."""
    before = max(p.trials_before for p in pairs)
    trials = max(p.trials for p in pairs)
    for passed in range(trials - 1, -1, -1):
        fallen = Pair(before, before, trials, passed)
        if fallen.drop <= max_drop + _EPSILON:
            continue
        if fallen.collapsed or len(pairs) in significant_drops([*pairs, fallen], rate):
            return passed, trials
    return None


def trials_to_tell(before: float, now: float, rate: float, max_drop: float) -> int | None:
    """How many trials in each report make the gate catch a case ``POWER`` of the time, when it is
    compared alone and its true pass rate fell from ``before`` to ``now``. The power is exact: the
    chance of every pair of counts that would fail. None: more than 100.

    For new trials. The ones that made a case look bad were picked for looking bad, so counting
    them again would find a fall in cases that did not change."""
    return next(
        (n for n in _ROUND_TRIALS if _power_alone(n, before, now, rate, max_drop) >= POWER), None
    )


def _power_alone(trials: int, before: float, now: float, rate: float, max_drop: float) -> float:
    had, has = _binomial(trials, before), _binomial(trials, now)
    return math.fsum(
        p * q
        for a, p in enumerate(had)
        for b, q in enumerate(has)
        if p * q > _NEGLIGIBLE and _fails_alone(Pair(trials, a, trials, b), rate, max_drop)
    )


def _fails_alone(pair: Pair, rate: float, max_drop: float) -> bool:
    if pair.drop <= max_drop + _EPSILON:
        return False
    return pair.collapsed or drop_p_value(pair) <= mean_test_rate([pair], rate) + _EPSILON


def _binomial(trials: int, rate: float) -> list[float]:
    return [math.comb(trials, k) * rate**k * (1 - rate) ** (trials - k) for k in range(trials + 1)]
