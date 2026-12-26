"""How often the eval gate cries wolf, and what it catches: the table of ADR 0005, measured.

    python -m evals.power                 # every row of the table; takes a few minutes
    python -m evals.power 4x3 40x1        # only these shapes (cases x trials)

Each row simulates the gate's own decision (``report._drops``, all that ``Report.compare``
adds to the bookkeeping) on a suite whose cases have a known true pass rate: an agent that did
not change, where every red is a false alarm, and one that got worse, where every green is a
miss. The random numbers are seeded, so a row is the same on every machine. Run it again and
update the ADR when the gate's rules change; tests/sdk/test_evals_gate.py checks one row.

No model is called: this measures the gate, not an agent.
"""

from __future__ import annotations

import argparse
import random
import sys
from collections.abc import Sequence

from meshloop.evals import CaseChange
from meshloop.evals.report import _drops, _worth
from meshloop.evals.stats import POWER, Pair, drop_p_value

SHAPES = ((4, 3), (6, 1), (10, 1), (40, 5), (40, 10), (40, 1), (40, 3), (40, 2))
MAX_DROP = 0.05
RATE = 0.8  # the true pass rate before a drop
FALSE_ALARM_RUNS = 3000
POWER_RUNS = 1000
BOUND_RUNS = 300
SEED = 5
HEADER = (
    "| Cases x trials | Unchanged, 80% | Unchanged, 90% | Unchanged, 50% | Bound it prints "
    "| 80% to 70% caught | 80% to 60% caught | Drop caught 4 in 5 |\n"
    "|---|---|---|---|---|---|---|---|"
)


def change(name: str, pair: Pair) -> CaseChange:
    """One case of a comparison, as ``Report.compare`` makes it."""
    return CaseChange(
        case=name,
        pass_rate=pair.passed / pair.trials,
        baseline=pair.passed_before / pair.trials_before,
        passed=pair.passed,
        judged=pair.trials,
        baseline_passed=pair.passed_before,
        baseline_judged=pair.trials_before,
        p_value=drop_p_value(pair),
    )


def simulated(
    rates: Sequence[tuple[float, float]], trials: int, *, runs: int, seed: int
) -> list[list[Pair]]:
    """``runs`` comparisons of a suite whose cases have these true pass rates, (before, now)."""
    rnd = random.Random(seed)

    def passes(rate: float) -> int:
        return sum(rnd.random() < rate for _ in range(trials))

    return [
        [Pair(trials, passes(before), trials, passes(now)) for before, now in rates]
        for _ in range(runs)
    ]


def fails(suites: Sequence[Sequence[Pair]], *, max_drop: float = MAX_DROP) -> float:
    """The share of comparisons that fail the gate."""
    red = [bool(_drops(_changes(suite), max_drop=max_drop, exact=False)) for suite in suites]
    return sum(red) / len(red)


def printed_bound(suites: Sequence[Sequence[Pair]]) -> str:
    """The bound on false alarms the gate prints. A small suite gets one in some runs only:
    not in those where its baseline, or both reports, leave too little to test."""
    bounds = [
        _worth(_changes(suite), max_drop=MAX_DROP, exact=False)["false_alarm_bound"]
        for suite in suites
    ]
    given = [bound for bound in bounds if bound is not None]
    if not given:
        return "none"
    share = len(given) / len(bounds)
    return f"{max(given):.1%}" + (f", in {share:.0%} of runs" if share < 1 else "")


def _changes(suite: Sequence[Pair]) -> list[CaseChange]:
    return [change(f"c{i}", pair) for i, pair in enumerate(suite)]


def row(cases: int, trials: int) -> str:
    """The table's row for one shape, every case at the same true rate."""

    def red(before: float, now: float, runs: int) -> float:
        return fails(simulated([(before, now)] * cases, trials, runs=runs, seed=SEED))

    same = [f"{red(rate, rate, FALSE_ALARM_RUNS):.1%}" for rate in (RATE, 0.9, 0.5)]
    unchanged = simulated([(RATE, RATE)] * cases, trials, runs=BOUND_RUNS, seed=SEED)
    caught = [f"{red(RATE, now, POWER_RUNS):.0%}" for now in (0.7, 0.6)]
    points = (p for p in range(1, 81) if red(RATE, max(0.0, RATE - p / 100), POWER_RUNS) >= POWER)
    smallest = next(points, None)
    cells = [
        f"{cases} x {trials}",
        *same,
        printed_bound(unchanged),
        *caught,
        "none" if smallest is None else f"{smallest} points",
    ]
    return f"| {' | '.join(cells)} |"


def _shape(text: str) -> tuple[int, int]:
    cases, _, trials = text.partition("x")
    if not (cases.isdecimal() and trials.isdecimal() and int(cases) and int(trials)):
        raise argparse.ArgumentTypeError(f"{text!r} is not CASESxTRIALS, such as 40x5")
    return int(cases), int(trials)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("shapes", nargs="*", type=_shape, metavar="CASESxTRIALS")
    print(HEADER)
    for cases, trials in parser.parse_args(argv).shapes or SHAPES:
        print(row(cases, trials), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
