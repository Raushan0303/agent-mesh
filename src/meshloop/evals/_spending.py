"""What one trial of the compared cases costs, now and in the baseline (``Report.compare``).

A pass rate that holds can hide an agent that now costs fifty times as much: a prompt that
grew, a tool that returns a whole table, a model that takes ten turns. So a comparison always
shows the money, the tokens and the time next to the pass rates, and ``max_cost_rise`` makes a
rise of the cost fail the gate.

Each number is the mean over the compared cases of the case's mean trial, so a report with more
trials, or a new case, is not dearer for it. The judges are left out: what they cost is about the
eval, not the agent. A cost or a token count that some reply did not report is unknown, never
zero, and a limit cannot pass on an unknown cost.

No test of luck stands behind the limit, unlike the pass rate's: an agent on a real model costs
a little more or less on every run. Set the limit above that: 0.2 allows a fifth more.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Sequence
from statistics import fmean
from typing import TYPE_CHECKING

from ..errors import ConfigError
from ..types import Frozen

if TYPE_CHECKING:
    from .report import CaseReport, TrialResult

# Float noise must not decide a gate: a rise of exactly the limit is allowed.
_EPSILON = 1e-9
_RAN = ("passed", "failed")  # outcomes of a trial that ran to its end: only its time means much
_SHOWN = 3  # the cases named when the cost went up


class Amount(Frozen):
    """One number in the baseline and now; None where it is unknown."""

    baseline: float | None
    now: float | None

    @property
    def rise(self) -> float | None:
        """How much more it is now, as a part of what it was: 0.5 is half as much again, and
        -0.5 half as much. None when either is unknown, or it was nothing."""
        if self.baseline is None or self.now is None:
            return None
        if self.baseline == 0:
            return 0.0 if self.now == 0 else None
        return self.now / self.baseline - 1


class CaseSpending(Frozen):
    """What a mean trial of one case took. ``cost_usd`` is the agent's alone."""

    case: str
    cost_usd: Amount
    tokens: Amount
    latency_ms: Amount


class Spending(Frozen):
    """What a mean trial of the compared cases takes, over all of them and for each."""

    cost_usd: Amount
    tokens: Amount
    latency_ms: Amount
    cases: tuple[CaseSpending, ...]

    def lines(self) -> list[str]:
        """The three numbers for a CI log, then the cases whose cost rose most."""
        parts = [
            f"cost {_line(self.cost_usd, usd)}",
            f"tokens {_line(self.tokens, lambda value: f'{value:,.0f}')}",
            f"time {_line(self.latency_ms, lambda value: f'{value / 1000:.2f}s')}",
        ]
        lines = ["a mean trial, against the baseline's: " + "; ".join(parts)]
        dearer = sorted(
            (case for case in self.cases if _more(case.cost_usd)),
            key=lambda case: -_extra(case.cost_usd),
        )
        if dearer:
            named = [f"{case.case} {_line(case.cost_usd, usd)}" for case in dearer[:_SHOWN]]
            more = f"; and {len(dearer) - _SHOWN} more" if len(dearer) > _SHOWN else ""
            lines.append("the cost rose most in: " + "; ".join(named) + more)
        return lines

    def problem(self, limit: float) -> str | None:
        """Why the cost fails a gate that allows it to rise by ``limit``, or None."""
        cost, allowed = self.cost_usd, f"max_cost_rise allows {limit:.0%} more"
        for value, where in ((cost.now, "now"), (cost.baseline, "in the baseline")):
            if value is None:
                return (
                    f"{allowed}, but the cost {where} is unknown: a reply reported no cost or no "
                    "tokens, or its model has no price (Agent(prices=...))"
                )
        assert cost.now is not None and cost.baseline is not None
        if cost.now <= cost.baseline * (1 + limit) + _EPSILON * cost.baseline:
            return None
        return f"{allowed}, and a mean trial's cost went from {_line(cost, usd)}"


def check_limit(max_cost_rise: float | None) -> None:
    """Refuse a limit that is no number of 0 or more: with NaN, no cost would be too high."""
    if max_cost_rise is None:
        return
    if (
        isinstance(max_cost_rise, bool)
        or not isinstance(max_cost_rise, int | float)
        or not (math.isfinite(max_cost_rise) and max_cost_rise >= 0)
    ):
        raise ConfigError(
            "max_cost_rise must be a number of 0 or more (0.2 allows a fifth more), or None, "
            f"not {max_cost_rise!r}"
        )


def spending(pairs: Sequence[tuple[CaseReport, CaseReport]]) -> Spending | None:
    """The compared cases, each as (in the baseline, now). None when there is none."""
    if not pairs:
        return None
    cases = tuple(
        CaseSpending(
            case=now.case,
            cost_usd=Amount(baseline=_mean_of(old, _cost), now=_mean_of(now, _cost)),
            tokens=Amount(baseline=_mean_of(old, _tokens), now=_mean_of(now, _tokens)),
            latency_ms=Amount(baseline=old.latency_ms, now=now.latency_ms),
        )
        for old, now in pairs
    )
    return Spending(
        cost_usd=_over(case.cost_usd for case in cases),
        tokens=_over(case.tokens for case in cases),
        latency_ms=_over(case.latency_ms for case in cases),
        cases=cases,
    )


def usd(value: float) -> str:
    """Dollars to three digits that mean something: a trial often costs a part of a cent."""
    if value == 0 or value >= 1:
        return f"${value:,.2f}"
    return f"${value:.{2 - math.floor(math.log10(value))}f}"


def _cost(trial: TrialResult) -> float | None:
    return trial.cost_usd


def _tokens(trial: TrialResult) -> float | None:
    if not trial.usage_known:
        return None
    return trial.usage.input_tokens + trial.usage.output_tokens


def _mean_of(case: CaseReport, of: Callable[[TrialResult], float | None]) -> float | None:
    """Over the trials that were judged. The others already fail the gate, and an outage's
    cost is the provider's lost calls."""
    judged = [trial for trial in case.results if trial.outcome not in ("error", "outage")]
    return _mean([of(trial) for trial in judged])


def _over(amounts: Iterable[Amount]) -> Amount:
    both = list(amounts)
    return Amount(baseline=_mean([a.baseline for a in both]), now=_mean([a.now for a in both]))


def _mean(values: Sequence[float | None]) -> float | None:
    """None as soon as one value is unknown: the rest would read as less than it was."""
    known = [value for value in values if value is not None]
    return fmean(known) if known and len(known) == len(values) else None


def _extra(amount: Amount) -> float:
    return (amount.now or 0.0) - (amount.baseline or 0.0)


def _more(amount: Amount) -> bool:
    known = amount.baseline is not None and amount.now is not None
    return known and _extra(amount) > _EPSILON * (amount.baseline or 0.0)


def _line(amount: Amount, show: Callable[[float], str]) -> str:
    """ "$0.0010 to $0.0500 (50 times as much)"."""
    was, now = (
        "unknown" if value is None else show(value) for value in (amount.baseline, amount.now)
    )
    rise = amount.rise
    if rise is None:
        return f"{was} to {now}"
    if abs(rise) < 0.0005:
        return f"{now} (no change)"
    if rise >= 1:
        return f"{was} to {now} ({rise + 1:.3g} times as much)"
    return f"{was} to {now} ({rise:+.1%})"
