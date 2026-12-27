"""What an eval measured, as data: a JSON document for machines and a short table for people.

A trial is one run of one case, graded. A case's judged trials (passed, failed or timed out)
give its pass rate, pass@k and pass^k. A trial that ended in ``error`` could not be judged,
so it is counted apart and never in a rate; so is an ``outage``, a run whose own budget the
provider's lost attempts spent: an outage is not the agent failing. The suite's
rates are means over its cases, so every case counts the same however many of its trials
were judged. Every pass rate comes with its 95% interval, since a handful of trials says
little. A saved report is the baseline for the next one: ``Report.compare`` tells CI whether
the pass rate dropped by more than it allows and by more than luck explains (``stats.py``),
and fails when either report could not judge all of its trials.

Token counts can be partial: a provider may send a reply without them. Such a reply is
graded like any other, but its tokens are unknown, never zero, so every token count here
comes with a flag (``usage_known``, ``judge_usage_known``) that is False when some reply
reported none, and the table marks such a count with a ``+``: at least this many.

Every model here is frozen, refuses unknown fields, and holds only text that UTF-8 can
encode and numbers that are finite and in range (a rate from 0 to 1), so a report always
serializes, and a report from a newer meshloop, or one edited into nonsense, is refused
instead of being misread.
"""

from __future__ import annotations

import json
import math
from collections import Counter
from collections.abc import Collection, Iterable, Iterator, Sequence
from enum import StrEnum
from pathlib import Path
from statistics import fmean, stdev
from typing import Annotated, Any

from pydantic import AfterValidator, Field, ValidationError, model_validator

from ..errors import ConfigError
from ..types import Frozen, StopReason, Usage, clean_text
from . import _who, stats
from ._spending import Spending, check_limit, spending
from ._util import read_file, write_atomically
from ._who import ModelUsed

REPORT_VERSION = 1
# Float noise must not decide a CI gate: a drop of exactly max_drop is allowed.
_EPSILON = 1e-9
# Each of the gate's two tests, of the mean and of the cases, gets half of the error budget.
_TEST_RATE = stats.FALSE_ALARM_RATE / 2

Text = Annotated[str, AfterValidator(clean_text)]
Cost = Annotated[float, Field(ge=0.0, allow_inf_nan=False)]
Rate = Annotated[float, Field(ge=0.0, le=1.0, allow_inf_nan=False)]
Interval = tuple[Rate, Rate]
Millis = Annotated[float, Field(ge=0.0, allow_inf_nan=False)]
Count = Annotated[int, Field(ge=0)]


def pass_at_k(n: int, c: int, k: int) -> float:
    """The chance that at least one of ``k`` trials passes, from ``c`` passes in ``n`` trials.

    The unbiased estimator of Chen et al. (2021), "Evaluating Large Language Models Trained
    on Code": ``1 - C(n-c, k) / C(n, k)``, the chance that ``k`` of the ``n`` trials, drawn
    without replacement, are not all failures. The binomials are exact integers.
    """
    _check_counts(n, c, k)
    return 1.0 - math.comb(n - c, k) / math.comb(n, k)


def pass_hat_k(n: int, c: int, k: int) -> float:
    """The chance that all ``k`` trials pass, from ``c`` passes in ``n`` trials: pass^k.

    The unbiased estimator of Yao et al. (2024), "tau-bench": ``C(c, k) / C(n, k)``. Where
    pass@k rewards an agent that gets it right sometimes, pass^k rewards one that gets it
    right every time, which is what a product needs.
    """
    _check_counts(n, c, k)
    return math.comb(c, k) / math.comb(n, k)


def _check_counts(n: int, c: int, k: int) -> None:
    for name, value in (("n", n), ("c", c), ("k", k)):
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError(f"{name} must be an int, not {value!r}")
    if not (0 <= c <= n and 1 <= k <= n):
        raise ValueError(f"need 0 <= c <= n and 1 <= k <= n; got n={n}, c={c}, k={k}")


class Outcome(StrEnum):
    """How a trial ended."""

    PASSED = "passed"  # every grader passed
    FAILED = "failed"  # some grader failed
    # The trial could not be judged: user code raised, a grader could not decide, the
    # provider could not serve a model call (for now, or for good), or a side effect's
    # outcome is unknown. An error is never a pass, it is in no rate, and it is never
    # reused: the next run of the eval tries again.
    ERROR = "error"
    TIMEOUT = "timeout"  # the run did not finish within timeout_s: a failure
    # The run stopped at its own budget, which attempts that got no reply spent (the
    # provider lost them after sending, or a crash cut them off): its replies alone were
    # under it. Like an error it is in no rate and never reused (the next run of the eval
    # starts the trial over), but it is counted apart, so a report says "the provider"
    # rather than "your code". X1.
    OUTAGE = "outage"


class Grade(Frozen):
    """One grader's verdict on one trial. A grade with an ``error`` never passes."""

    grader: Text
    passed: bool
    reason: Text = ""
    score: Annotated[float, Field(ge=0.0, le=1.0, allow_inf_nan=False)] | None = None
    error: Text | None = None  # the grader could not decide, and why
    model: Text | None = None  # the model that graded (a judge), as its provider reported it
    cost_usd: Cost | None = 0.0  # what grading cost: a judge's model call. None: unknown
    usage: Usage = Field(default_factory=Usage)
    usage_known: bool = True  # False: a reply had no token counts, so usage is partial

    @model_validator(mode="after")
    def _an_error_never_passes(self) -> Grade:
        if self.error is not None and self.passed:
            raise ValueError("a grade with an error cannot pass")
        return self


class TrialResult(Frozen):
    """One trial: one run of one case, and its grades.

    ``cost_usd`` and ``usage`` cover the agent's runs of every attempt (a trial restarts when
    its world was lost, see ``runner.py``); ``judge_cost_usd`` and ``judge_usage`` cover the
    runs its graders made. ``usage_known`` and ``judge_usage_known`` are False when a reply
    in those runs had no token counts: the tokens are then partial, at least what is shown.
    ``turns``, ``latency_ms`` and ``prefix_breaks`` describe the last attempt. ``latency_ms``
    is read from the log: the model's time, plus the slowest tool call of each turn, since
    the calls of a turn run at once. A call that runs an agent took at least the time in that
    agent's own log, also when it was cut off and went on later.
    """

    case: str
    trial: Count
    attempt: Count = 0
    run_id: Text
    outcome: Outcome
    stop_reason: StopReason | None = None
    answer: Text | None = None  # the first 1,000 characters; the whole answer is in the log
    answer_digest: str | None = None  # of the whole answer; None from before it was recorded
    error: Text | None = None
    grades: tuple[Grade, ...] = ()
    cost_usd: Cost | None = 0.0
    judge_cost_usd: Cost | None = 0.0
    usage: Usage = Field(default_factory=Usage)
    judge_usage: Usage = Field(default_factory=Usage)
    usage_known: bool = True
    judge_usage_known: bool = True
    turns: Count = 0
    latency_ms: Millis = 0.0
    prefix_breaks: Count = 0
    # What the trial measured, so a stored one is reused only for the same case and graders:
    # the case's input and settings, all of its graders, and each grader on its own (by name).
    case_key: str
    grading_key: str
    grader_keys: dict[str, str] = Field(default_factory=dict)
    timeout_s: Annotated[float, Field(gt=0.0, allow_inf_nan=False)] | None = None  # of a timeout
    # The models of the agent's runs and of each judge's, every attempt's. Empty in a result
    # from before they were recorded.
    models: tuple[ModelUsed, ...] = ()

    @property
    def passed(self) -> bool:
        return self.outcome is Outcome.PASSED

    @property
    def total_cost_usd(self) -> float | None:
        """The agent's runs and the graders' runs together. None when either is unknown."""
        return _sum((self.cost_usd, self.judge_cost_usd))


class Unfinished(Frozen):
    """A trial that did not finish this time. The next run of the eval continues it."""

    case: str
    trial: Count
    reason: str  # "budget": the suite's budget ran out before or while it ran
    cost_usd: Cost | None = 0.0  # what it has cost so far


class CaseReport(Frozen):
    """One case over its trials. ``judged`` counts the trials that passed, failed or timed
    out; a timeout is a failure. Errors and outages could not be judged: they are counted,
    but they are in no rate. Rates are None until a trial was judged; pass@k and pass^k are
    None until ``k`` were."""

    case: str
    case_key: str
    grading_key: str
    trials: Count  # trials with an outcome, errors and outages included
    judged: Count  # trials that passed, failed or timed out: the rates' denominator
    passed: Count
    failed: Count
    errors: Count
    timeouts: Count
    pass_rate: Rate | None
    pass_at_k: Rate | None
    pass_hat_k: Rate | None
    cost_usd: Cost | None  # the agent's runs and the graders' runs; None: some is unknown
    judge_cost_usd: Cost | None  # the graders' runs alone
    usage: Usage  # the agent's tokens
    judge_usage: Usage
    latency_ms: Millis | None  # mean over trials that ran to the end (passed or failed)
    usage_known: bool = True  # False: some trial's tokens are partial
    judge_usage_known: bool = True
    prefix_breaks: Count
    graders: dict[str, Count]  # grader name -> trials it passed
    stop_reasons: dict[str, Count]
    results: tuple[TrialResult, ...]
    # Trials the provider's lost attempts ended (Outcome.OUTAGE). Last and defaulted, so a
    # version-1 report written before outages existed still reads.
    outages: Count = 0

    @model_validator(mode="after")
    def _counts_add_up(self) -> CaseReport:
        if (
            self.judged != self.passed + self.failed + self.timeouts
            or self.trials != self.judged + self.errors + self.outages
            or self.trials != len(self.results)
        ):
            raise ValueError(f"case {self.case!r}: its trial counts do not add up")
        return self

    @property
    def pass_rate_interval(self) -> Interval | None:
        """The 95% interval (Wilson) of the pass rate: 3 of 3 is 44% to 100%, not certainty."""
        return stats.wilson(self.passed, self.judged) if self.judged else None

    @classmethod
    def build(
        cls,
        *,
        case: str,
        case_key: str,
        grading_key: str,
        results: Iterable[TrialResult],
        k: int,
    ) -> CaseReport:
        ordered = tuple(sorted(results, key=lambda r: r.trial))
        passed = sum(r.passed for r in ordered)
        outcomes = Counter(r.outcome for r in ordered)
        n = len(ordered) - outcomes[Outcome.ERROR] - outcomes[Outcome.OUTAGE]  # judged
        graders: dict[str, int] = {}
        for result in ordered:
            for grade in result.grades:
                graders[grade.grader] = graders.get(grade.grader, 0) + grade.passed
        ran = [r.latency_ms for r in ordered if r.outcome in (Outcome.PASSED, Outcome.FAILED)]
        return cls(
            case=case,
            case_key=case_key,
            grading_key=grading_key,
            trials=len(ordered),
            judged=n,
            passed=passed,
            failed=outcomes[Outcome.FAILED],
            errors=outcomes[Outcome.ERROR],
            timeouts=outcomes[Outcome.TIMEOUT],
            outages=outcomes[Outcome.OUTAGE],
            pass_rate=passed / n if n else None,
            pass_at_k=pass_at_k(n, passed, k) if n >= k else None,
            pass_hat_k=pass_hat_k(n, passed, k) if n >= k else None,
            cost_usd=_sum(r.total_cost_usd for r in ordered),
            judge_cost_usd=_sum(r.judge_cost_usd for r in ordered),
            usage=sum((r.usage for r in ordered), Usage()),
            judge_usage=sum((r.judge_usage for r in ordered), Usage()),
            latency_ms=fmean(ran) if ran else None,
            usage_known=all(r.usage_known for r in ordered),
            judge_usage_known=all(r.judge_usage_known for r in ordered),
            prefix_breaks=sum(r.prefix_breaks for r in ordered),
            graders=graders,
            stop_reasons=dict(
                sorted(Counter(str(r.stop_reason) for r in ordered if r.stop_reason).items())
            ),
            results=ordered,
        )


class CaseChange(Frozen):
    """A case's pass rate now and in the baseline, with the judged trials behind each.
    ``p_value`` is how often a case that did not change would fall at least this far."""

    case: str
    pass_rate: Rate
    baseline: Rate
    passed: Count
    judged: Count
    baseline_passed: Count
    baseline_judged: Count
    p_value: Rate

    @property
    def delta(self) -> float:
        return self.pass_rate - self.baseline


class NewCase(Frozen):
    """A case that the baseline does not have, and how it did."""

    case: str
    passed: Count
    judged: Count

    @property
    def never_passed(self) -> bool:
        """Trials were judged, and none passed."""
        return self.judged > 0 and self.passed == 0


class ChangedCase(NewCase):
    """A case that both reports have, and that is not the same case any more. The two counts are
    of two different questions, or of two ways to grade one, so they are shown and not compared."""

    baseline_passed: Count
    baseline_judged: Count


class Suspect(Frozen):
    """A compared case that fell further than luck often takes one, and not far enough to fail the
    gate. ``trials``: how many new ones in each report would catch a fall as large as this one looks
    four times in five, with the case compared alone. None: more than 100."""

    case: str
    trials: Count | None


class Comparison(Frozen):
    """A report against a baseline, over the cases both have in the same version.

    ``delta`` is the mean change of those cases' pass rates. ``standard_error`` is the
    standard error of that mean (paired: each case against itself), as recommended in
    Miller (2024), "Adding Error Bars to Evals". The two intervals are 95%.

    ``ok`` is False when the pass rate fell by more than ``max_drop`` and by more than luck
    explains, for the mean or for one case (see ``Report.compare``), when a case went from
    every trial passing to none, when a case changed or was removed and is not in
    ``accepted``, when a new or changed case passed none of its trials and is not in
    ``accepted_failing``, when the cost rose by more than ``max_cost_rise`` (if one was set),
    when either report has unfinished trials or trials it could not judge, or when nothing
    could be compared; ``problems`` says which.

    ``spending`` is what a mean trial of the compared cases costs, in dollars, tokens and time,
    now and in the baseline.

    What the verdict is worth: ``p_value`` is how often an unchanged agent's mean would fall
    at least this far. ``min_detectable_drop`` is the smallest fall of the mean, shared by
    every case that can fall, that the gate catches four times in five;
    ``min_detectable_case`` is the mildest fall, from every trial passing, that fails the gate
    in one case alone, as passes and trials now. Each is None when no fall, however large,
    would do.
    ``false_alarm_bound`` is the most often this gate can fail an agent that did not change;
    None when it cannot be bounded (``exact``, or too few trials or passes to test a fall), and
    when no trial passed in the baseline, so that nothing can fall.
    """

    ok: bool
    max_drop: float
    compared: tuple[str, ...]
    pass_rate: float | None
    baseline_pass_rate: float | None
    delta: float | None
    standard_error: float | None
    changes: tuple[CaseChange, ...]  # compared cases whose pass rate moved, worst first
    changed: tuple[str, ...]  # in both reports, but the case or its graders differ
    unjudged: tuple[str, ...]  # in both reports, but one has no judged trial of it
    added: tuple[str, ...]
    removed: tuple[str, ...]
    problems: tuple[str, ...]
    accepted: tuple[str, ...] = ()  # changed or removed cases accepted by name
    # New or changed cases that passed no trial, accepted by name as failing for now.
    accepted_failing: tuple[str, ...] = ()
    changed_cases: tuple[ChangedCase, ...] = ()  # those of ``changed``, and how each did
    exact: bool = False  # every fall beyond max_drop counted as real
    interval: Interval | None = None
    baseline_interval: Interval | None = None
    p_value: Rate | None = None
    min_detectable_drop: Rate | None = None
    min_detectable_case: tuple[Count, Count] | None = None
    false_alarm_bound: Rate | None = None
    single_trial: tuple[str, ...] = ()  # compared cases with one judged trial in a report
    max_cost_rise: float | None = None  # the limit that was set, if one was
    spending: Spending | None = None  # None when nothing was compared
    new: tuple[NewCase, ...] = ()  # the cases in ``added``, with how they did
    never_passed: tuple[str, ...] = ()  # compared cases that passed no trial in either report
    models: tuple[ModelUsed, ...] = ()  # which models ran and judged now (see Report.models)
    baseline_models: tuple[ModelUsed, ...] = ()
    suspects: tuple[Suspect, ...] = ()  # cases to run again before "OK" is believed, worst first

    def table(self) -> str:
        """The comparison for a CI log."""
        lines = []
        if self.delta is not None:
            lines.append(self._headline(self.delta))
        lines += [f"FAIL: {problem}" for problem in self.problems] or ["OK"]
        if self.spending is not None:
            lines += self.spending.lines()
        if self.delta is not None:
            lines += self._what_it_can_see(self.delta)
        if self.changes:
            rows = [
                [
                    c.case,
                    _pct(c.pass_rate),
                    _span(stats.wilson(c.passed, c.judged)),
                    _pct(c.baseline),
                    _span(stats.wilson(c.baseline_passed, c.baseline_judged)),
                    _signed_points(c.delta),
                    f"{c.p_value:.3f}",
                ]
                for c in self.changes
            ]
            header = ["case", "now", "interval", "baseline", "interval", "change", "by-chance"]
            lines.append(_render(header, rows))
        if self.changed:
            # A comparison from before the counts were kept has only the names.
            counted = [
                f"{c.case} ({c.passed} of {c.judged} passed; {c.baseline_passed} of "
                f"{c.baseline_judged} before the change)"
                for c in self.changed_cases
            ]
            lines.append(
                "not compared, the case or its graders changed: "
                + ", ".join(counted or self.changed)
            )
        if self.unjudged:
            lines.append("not compared, no trial was judged: " + ", ".join(self.unjudged))
        if self.never_passed:
            lines.append(
                "passed no trial, now or in the baseline, so these cases cannot show a "
                "regression: " + ", ".join(self.never_passed)
            )
        if self.new:
            lines.append(
                "new cases: "
                + ", ".join(f"{new.case} ({new.passed} of {new.judged} passed)" for new in self.new)
            )
        if self.removed:
            lines.append("removed cases: " + ", ".join(self.removed))
        if self.accepted:
            lines.append("accepted: " + ", ".join(self.accepted))
        if self.accepted_failing:
            lines.append(
                "accepted as failing for now, so they guard nothing yet: "
                + ", ".join(self.accepted_failing)
            )
        lines += [f"now, {line}" for line in _who.lines(self.models)]
        lines += [f"baseline, {line}" for line in _who.lines(self.baseline_models)]
        lines += [
            f"warning: {warning}" for warning in _who.warnings(self.models, self.baseline_models)
        ]
        return "\n".join(lines)

    def _headline(self, delta: float) -> str:
        spread = (
            f", standard error {_points(self.standard_error)}"
            if self.standard_error is not None
            else ""
        )
        return (
            f"pass rate {_pct(self.pass_rate, 1)} ({_span(self.interval)}) against "
            f"{_pct(self.baseline_pass_rate, 1)} ({_span(self.baseline_interval)}) "
            f"over {_many(len(self.compared), 'case')}: {_signed_points(delta)}{spread}; "
            f"allowed drop {_points(self.max_drop)}"
        )

    def _what_it_can_see(self, delta: float) -> list[str]:
        """What the verdict is worth: the smallest fall this comparison could have caught, and
        how often it would fail an agent that did not change."""
        if self.exact:
            return ["exact: any fall beyond the allowed drop counts as real, never as luck"]
        if self.baseline_pass_rate == 0:  # more trials would not help: do not ask for them
            return ["no trial passed in the baseline, so there is no drop this gate could detect"]
        lines = []
        if self.ok and self.p_value is not None and -delta > self.max_drop + _EPSILON:
            lines.append(
                f"the fall is beyond the allowed drop, but luck alone does that in "
                f"{_pct(self.p_value, 1)} of runs, so it does not fail the gate: more trials "
                "would tell"
            )
        mean, case = self.min_detectable_drop, self.min_detectable_case
        lines.append(
            "smallest drop this gate can detect: "
            + (
                f"about {_points(mean)} of the pass rate (4 times in 5, when every case that "
                "can fall falls alike)"
                if mean is not None
                else "none of the pass rate, there are too few trials or passes"
            )
            + "; for one case alone, "
            + (
                f"from every trial passing to {case[0]} of {case[1]}"
                if case is not None
                else "none, there are too few trials"
            )
        )
        if self.false_alarm_bound is None:
            lines.append(
                "the suite is too small to tell a drop of the pass rate from luck, so a loss of "
                "more than half of it fails untested, and so does any drop when the baseline "
                "has too few passes to lose: an agent whose results vary can fail this gate "
                "unchanged, and a smaller drop can pass it"
            )
        else:
            extra = self.false_alarm_bound - stats.FALSE_ALARM_RATE
            lines.append(
                f"an agent that did not change fails this gate in at most "
                f"{_pct(self.false_alarm_bound, 1)} of runs"
                + (
                    f" ({_pct(extra, 1)} of them because a case that goes from every trial "
                    "passing to none always fails; more trials make that rarer)"
                    if extra > 0.0005
                    else ""
                )
            )
        lines += self._look_again()
        if self.single_trial:
            lines.append(
                f"{_many(len(self.single_trial), 'case')} had one trial in a report: one trial "
                "cannot tell a regression from luck, so only the mean gates "
                f"{_them(self.single_trial)}. Run more trials, or compare with exact when the "
                "agent is scripted"
            )
        return lines

    def _look_again(self) -> Iterator[str]:
        """What to do about each case that looks worse and fails nothing."""
        fell = {change.case: change for change in self.changes}
        for suspect in self.suspects:
            case, trials = fell[suspect.case], suspect.trials
            yield (
                f"look again: {case.case!r} fell from {case.baseline_passed} of "
                f"{case.baseline_judged} to {case.passed} of {case.judged}, and does not fail the "
                f"gate, since luck does that to {_pct(case.p_value)} of unchanged cases. To know, "
                "run this case alone in new stores, before the change and after: "
                + (
                    f"with {trials} trials each, a fall this large fails 4 times in 5"
                    if trials is not None
                    else "a fall of this size takes more than 100 trials each"
                )
            )


class Report(Frozen):
    """A suite's results. ``finished`` counts the trials with an outcome, ``judged`` those of
    them that were judged (all but the errors). ``cost_usd`` is everything the suite's runs
    cost, the agent's and the graders', unfinished trials included: the number its budget is
    checked against. ``latency_p50_ms`` and ``latency_p95_ms`` are nearest-rank percentiles
    over the trials that ran to the end (passed or failed)."""

    v: int = REPORT_VERSION
    meshloop: str
    suite: str
    trials: Annotated[int, Field(ge=1)]  # asked for per case
    k: Annotated[int, Field(ge=1)]
    cases: tuple[CaseReport, ...]
    finished: Count
    judged: Count
    passed: Count
    errors: Count
    timeouts: Count
    pass_rate: Rate | None
    pass_at_k: Rate | None
    pass_hat_k: Rate | None
    cost_usd: Cost | None
    judge_cost_usd: Cost | None
    usage: Usage
    judge_usage: Usage
    latency_p50_ms: Millis | None
    latency_p95_ms: Millis | None
    prefix_breaks: Count
    unfinished: tuple[Unfinished, ...] = ()
    budget_usd: Annotated[float, Field(gt=0.0, allow_inf_nan=False)] | None = None
    usage_known: bool = True  # False: some trial's tokens are partial
    judge_usage_known: bool = True
    outages: Count = 0  # see CaseReport.outages
    # Which models ran and judged, on which settings and when. Empty in an older report.
    models: tuple[ModelUsed, ...] = ()

    @model_validator(mode="after")
    def _counts_add_up(self) -> Report:
        cases = self.cases
        if (
            self.finished != sum(c.trials for c in cases)
            or self.judged != sum(c.judged for c in cases)
            or self.passed != sum(c.passed for c in cases)
            or self.errors != sum(c.errors for c in cases)
            or self.timeouts != sum(c.timeouts for c in cases)
            or self.outages != sum(c.outages for c in cases)
        ):
            raise ValueError("the suite's trial counts do not add up to its cases' counts")
        return self

    @property
    def pass_rate_interval(self) -> Interval | None:
        """The 95% interval of the suite's pass rate: how this agent does on these cases."""
        judged = [c for c in self.cases if c.pass_rate is not None]
        if not judged:
            return None
        return stats.mean_interval(
            [c.passed / c.judged for c in judged], [c.judged for c in judged]
        )

    @property
    def pass_at_k_interval(self) -> Interval | None:
        """The 95% interval of the suite's pass@k. Each case counts as one observation, so
        with few cases it is wide."""
        return _interval_over_cases(c.pass_at_k for c in self.cases)

    @property
    def pass_hat_k_interval(self) -> Interval | None:
        """The 95% interval of the suite's pass^k, as ``pass_at_k_interval``."""
        return _interval_over_cases(c.pass_hat_k for c in self.cases)

    @classmethod
    def build(
        cls,
        *,
        suite: str,
        trials: int,
        k: int,
        cases: Sequence[CaseReport],
        unfinished: Sequence[Unfinished] = (),
        budget_usd: float | None = None,
    ) -> Report:
        from .. import __version__

        results = [r for case in cases for r in case.results]
        ran = [r.latency_ms for r in results if r.outcome in (Outcome.PASSED, Outcome.FAILED)]
        return cls(
            meshloop=__version__,
            suite=suite,
            trials=trials,
            k=k,
            cases=tuple(cases),
            finished=len(results),
            judged=sum(c.judged for c in cases),
            passed=sum(r.passed for r in results),
            errors=sum(c.errors for c in cases),
            timeouts=sum(c.timeouts for c in cases),
            outages=sum(c.outages for c in cases),
            pass_rate=_mean(c.pass_rate for c in cases),
            pass_at_k=_mean(c.pass_at_k for c in cases),
            pass_hat_k=_mean(c.pass_hat_k for c in cases),
            cost_usd=_sum([*(c.cost_usd for c in cases), *(u.cost_usd for u in unfinished)]),
            judge_cost_usd=_sum(c.judge_cost_usd for c in cases),
            usage=sum((c.usage for c in cases), Usage()),
            judge_usage=sum((c.judge_usage for c in cases), Usage()),
            latency_p50_ms=_percentile(ran, 50),
            latency_p95_ms=_percentile(ran, 95),
            prefix_breaks=sum(c.prefix_breaks for c in cases),
            unfinished=tuple(unfinished),
            budget_usd=budget_usd,
            usage_known=all(c.usage_known for c in cases),
            judge_usage_known=all(c.judge_usage_known for c in cases),
            models=_who.merged(model for r in results for model in r.models),
        )

    @property
    def complete(self) -> bool:
        """True when every trial that was asked for has an outcome. An error is an outcome
        that could not be judged: see ``errors``, which ``compare`` also fails on."""
        return not self.unfinished

    # ---- comparison -------------------------------------------------------------------

    def compare(
        self,
        baseline: Report,
        *,
        max_drop: float = 0.0,
        accept: Collection[str] = (),
        accept_failing: Collection[str] = (),
        exact: bool = False,
        max_cost_rise: float | None = None,
    ) -> Comparison:
        """Compare with a baseline, for a CI gate.

        Only cases that both reports have, with the same input, settings and graders
        (``case_key`` and ``grading_key``), are compared: a changed case measures something
        else. ``max_drop`` is the largest fall of a pass rate allowed, from 0 to 1 (0.05 is
        five percentage points), for the mean over the compared cases and for each case.

        A pass rate moves by luck, so a fall beyond ``max_drop`` fails the gate only when
        luck does not explain it. Two exact tests decide that, and together they fail an
        agent that did not change in at most 5% of comparisons, whatever its pass rate and
        however many cases there are (``stats.FALSE_ALARM_RATE``; ADR 0005, amendment N1):

        * the mean over all cases;
        * each case on its own, since the mean hides a case that falls while another rises,
          with Holm's correction for the number of cases.

        A case that goes from every trial passing to none always fails, tested or not (from
        two trials up, and as long as ``max_drop`` is under 1). An unchanged case can do that
        too, rarely: ``false_alarm_bound`` counts it.

        A gate that cannot measure does not pass. So when luck could explain even the loss of
        every pass the baseline has (up to four passes in cases of one trial, two of two, or
        two of three), any fall of the mean beyond ``max_drop`` fails. And when no fall of the
        mean could be caught reliably (``min_detectable_drop`` is None), one that takes more
        than half of it fails, tested or not. Neither has a bound on false alarms. A smaller
        fall in such a suite passes, and the table says what the gate could not see.

        ``exact`` is for an agent whose results do not vary, such as one on a scripted model:
        every fall beyond ``max_drop`` is then real, for the mean or for one case, even at
        one trial.

        A case changed since the baseline fails the gate (its graders could have been
        weakened), and so does one that is gone (it could have been the failing one), unless
        ``accept`` names it: the person who changes a case says so in the same change. A new
        case needs no acceptance when it passes.

        A new or changed case that passes none of its trials fails the gate too, unless
        ``accept_failing`` names it: in the next baseline it would be a case that cannot fall,
        so it would look like a guard and never be one. ``accept`` does not cover that: "I
        meant to change it" is not "it is meant to fail". ``accept_failing`` covers both, for
        as long as the case passes nothing.

        ``max_cost_rise`` is the largest rise of a mean trial's cost allowed, as a part of what
        it was (0.2 is a fifth more), over the compared cases and without the judges. None, the
        default, sets no limit; the cost, tokens and time are shown either way. A cost that is
        unknown fails a limit. The rise is not tested for luck: leave room for what an agent on
        a real model varies by.

        A comparison that cannot measure fails too, with the reason in ``problems``: a
        baseline of another suite, unfinished trials in either report, trials either report
        could not judge (errors and outages: a baseline saved during an outage would hide a
        regression, and an outage now is no regression), or no case to compare.
        """
        if (
            isinstance(max_drop, bool)
            or not isinstance(max_drop, int | float)
            or not (math.isfinite(max_drop) and 0 <= max_drop <= 1)
        ):
            raise ConfigError(f"max_drop must be a number from 0 to 1, not {max_drop!r}")
        for name, ids in (("accept", accept), ("accept_failing", accept_failing)):
            if isinstance(ids, str) or not all(isinstance(case, str) for case in ids):
                raise ConfigError(f"{name} must be a collection of case ids, not {ids!r}")
        check_limit(max_cost_rise)
        before = {c.case: c for c in baseline.cases}
        now = {c.case: c for c in self.cases}
        pairs: list[CaseChange] = []
        changed: list[str] = []
        unjudged: list[str] = []
        for case_id, current in now.items():
            old = before.get(case_id)
            if old is None:
                continue
            if (current.case_key, current.grading_key) != (old.case_key, old.grading_key):
                changed.append(case_id)
                continue
            if current.pass_rate is None or old.pass_rate is None:
                unjudged.append(case_id)
                continue
            pairs.append(_change(old, current))
        removed = [c for c in before if c not in now]
        deltas = [p.delta for p in pairs]
        delta = fmean(deltas) if deltas else None
        problems: list[str] = []
        if baseline.suite != self.suite:
            problems.append(f"the baseline is for suite {baseline.suite!r}, not {self.suite!r}")
        if not self.complete:
            problems.append(
                f"{_many(len(self.unfinished), 'trial')} did not finish (the budget ran out), "
                "so the pass rate covers only part of the suite"
            )
        if not baseline.complete:
            problems.append(
                f"{_many(len(baseline.unfinished), 'trial')} of the baseline did not finish, "
                "so its pass rate covers only part of the suite"
            )
        if self.errors:
            problems.append(
                f"{_many(self.errors, 'trial')} could not be judged (errors), so the pass "
                "rate covers only part of the suite"
            )
        if baseline.errors:
            problems.append(
                f"{_many(baseline.errors, 'trial')} of the baseline could not be judged "
                "(errors), so its pass rate covers only part of the suite"
            )
        for which, report in (("", self), (" of the baseline", baseline)):
            if report.outages:  # not the agent, but not measured either: run it again
                problems.append(
                    f"{_many(report.outages, 'trial')}{which} ended in a provider outage, so "
                    "the pass rate covers only part of the suite: run the eval again once "
                    "the provider is back"
                )
        if delta is None:
            problems.append(
                "no case can be compared: each one is new, removed, changed or has no judged trial"
            )
        problems += _drops(pairs, max_drop=max_drop, exact=exact)
        edited = [_changed_case(before[case], now[case]) for case in changed]
        new = [
            NewCase(case=c.case, passed=c.passed, judged=c.judged)
            for c in self.cases
            if c.case not in before
        ]
        failing = [c for c in (*new, *edited) if c.never_passed]
        meant = [c.case for c in failing if c.case in accept_failing]
        problems += _unaccepted(changed, removed, {*accept, *meant})
        problems += _never_passed([c for c in failing if c.case not in accept_failing])
        spent = spending([(before[p.case], now[p.case]) for p in pairs])
        too_dear = None if spent is None or max_cost_rise is None else spent.problem(max_cost_rise)
        problems += [] if too_dear is None else [too_dear]
        return Comparison(
            ok=not problems,
            max_drop=max_drop,
            compared=tuple(p.case for p in pairs),
            pass_rate=fmean(p.pass_rate for p in pairs) if pairs else None,
            baseline_pass_rate=fmean(p.baseline for p in pairs) if pairs else None,
            delta=delta,
            standard_error=stdev(deltas) / math.sqrt(len(deltas)) if len(deltas) >= 2 else None,
            changes=tuple(sorted((p for p in pairs if p.delta), key=lambda p: (p.delta, p.case))),
            changed=tuple(changed),
            unjudged=tuple(unjudged),
            added=tuple(c for c in now if c not in before),
            removed=tuple(removed),
            problems=tuple(problems),
            accepted=tuple(c for c in [*changed, *removed] if c in accept),
            accepted_failing=tuple(meant),
            changed_cases=tuple(edited),
            exact=exact,
            max_cost_rise=max_cost_rise,
            spending=spent,
            new=tuple(new),
            models=self.models,
            baseline_models=baseline.models,
            never_passed=tuple(p.case for p in pairs if not p.passed and not p.baseline_passed),
            **_worth(pairs, max_drop=max_drop, exact=exact),
        )

    # ---- JSON -----------------------------------------------------------------------------

    def to_json(self, *, indent: int | None = 2) -> str:
        """The report as JSON. A report without outages leaves the ``outages`` counts out, as
        version 1 had none at first. A report that names its models (every report of an eval
        that ran from 2026-12-27 on) is refused by a meshloop from before that, whose reports
        refuse unknown fields: read old reports with a new meshloop, not the other way round."""
        exclude = None if self.outages else _NO_OUTAGES
        return self.model_dump_json(indent=indent, exclude=exclude)

    @classmethod
    def from_json(cls, text: str | bytes) -> Report:
        """Read a report. One that is not JSON (NaN and Infinity are not), not a report, or
        from another report version raises ``ConfigError``: a baseline is never guessed at.
        A NaN pass rate would pass every gate, since no comparison with NaN is true."""
        try:
            raw = json.loads(text, parse_constant=_no_constant)
        except (ValueError, RecursionError) as exc:  # a UnicodeDecodeError is a ValueError
            raise ConfigError(f"the report is not JSON: {exc}") from None
        version = raw.get("v") if isinstance(raw, dict) else None
        if type(version) is not int or version != REPORT_VERSION:  # True == 1: check the type
            raise ConfigError(
                f"the report has version {version!r}; this meshloop reads version "
                f"{REPORT_VERSION}. A newer meshloop wrote it, or it is not an eval report."
            )
        try:
            return cls.model_validate(raw)
        except ValidationError as exc:
            raise ConfigError(
                f"the report does not match version {REPORT_VERSION}: {exc}"
            ) from None

    def save(self, path: str | Path) -> None:
        """Write the report as JSON, atomically: a crash leaves the old file or the new one.
        The file gets the usual permissions (0o666 less the umask): CI hands reports around."""
        write_atomically(Path(path), self.to_json().encode(), mode=0o666)

    @classmethod
    def load(cls, path: str | Path) -> Report:
        """Read a saved report. A symbolic link is followed, as CI layouts use them
        (``baseline.json -> reports/2026-12-01.json``)."""
        try:
            data = read_file(Path(path), follow_symlinks=True)
        except OSError as exc:
            raise ConfigError(f"cannot read the report {path}: {exc}") from None
        if data is None:
            raise ConfigError(f"there is no report at {path}")
        return cls.from_json(data)

    # ---- text -----------------------------------------------------------------------------

    def table(self) -> str:
        """The report as a compact table, one row per case and one for the suite."""
        k = self.k
        header = [
            "case",
            "passed",
            "rate",
            "interval",
            f"pass@{k}",
            f"pass^{k}",
            "cost",
            "tokens",
            "latency",
            "breaks",
            "errors",
            "timeouts",
        ]
        rows = [
            [
                c.case,
                f"{c.passed}/{c.judged}",
                _pct(c.pass_rate),
                _span(c.pass_rate_interval),
                _pct(c.pass_at_k),
                _pct(c.pass_hat_k),
                _usd(c.cost_usd),
                _tokens(c.usage, known=c.usage_known),
                _seconds(c.latency_ms),
                str(c.prefix_breaks),
                str(c.errors),
                str(c.timeouts),
            ]
            for c in self.cases
        ]
        rows.append(
            [
                "all",
                f"{self.passed}/{self.judged}",
                _pct(self.pass_rate),
                _span(self.pass_rate_interval),
                _pct(self.pass_at_k),
                _pct(self.pass_hat_k),
                _usd(self.cost_usd),
                _tokens(self.usage, known=self.usage_known),
                _seconds(self.latency_p50_ms),
                str(self.prefix_breaks),
                str(self.errors),
                str(self.timeouts),
            ]
        )
        title = (
            f"suite {self.suite}: {_many(len(self.cases), 'case')}, "
            f"{_many(self.trials, 'trial')} each, k={k}"
        )

        judged = _tokens(self.judge_usage, known=self.judge_usage_known)
        notes = [
            f"latency p50 {_seconds(self.latency_p50_ms)}, p95 {_seconds(self.latency_p95_ms)}",
            f"judges {_usd(self.judge_cost_usd)} ({judged} tokens)",
            f"intervals are 95%: pass@{k} {_span(self.pass_at_k_interval)}, "
            f"pass^{k} {_span(self.pass_hat_k_interval)}",
        ]
        if not (self.usage_known and self.judge_usage_known):
            notes.append("tokens with + are partial: some replies reported no token counts")
        if self.budget_usd is not None:
            notes.append(f"budget {_usd(self.cost_usd)} of {_usd(self.budget_usd)}")
        if self.errors:
            notes.append(f"{_many(self.errors, 'error')}, in no rate: could not be judged")
        if self.outages:
            notes.append(f"{_many(self.outages, 'outage')}, in no rate: the provider lost calls")
        lines = [title, _render(header, rows), "; ".join(notes), *_who.lines(self.models)]
        lines += [f"warning: {warning}" for warning in _who.warnings(self.models)]
        if self.unfinished:
            lines.append(
                f"unfinished ({len(self.unfinished)}): "
                + ", ".join(f"{u.case}#{u.trial} ({u.reason})" for u in self.unfinished)
            )
        return "\n".join(lines)


# ---- helpers ------------------------------------------------------------------------------

# The fields a report without outages leaves out of its JSON (see Report.to_json).
_NO_OUTAGES: dict[str, Any] = {"outages": True, "cases": {"__all__": {"outages"}}}


def _change(old: CaseReport, now: CaseReport) -> CaseChange:
    """One compared case. Both reports judged at least one of its trials (the caller checks)."""
    pair = stats.Pair(old.judged, old.passed, now.judged, now.passed)
    return CaseChange(
        case=now.case,
        pass_rate=now.passed / now.judged,
        baseline=old.passed / old.judged,
        passed=now.passed,
        judged=now.judged,
        baseline_passed=old.passed,
        baseline_judged=old.judged,
        p_value=stats.drop_p_value(pair),
    )


def _pairs(changes: Sequence[CaseChange]) -> list[stats.Pair]:
    return [stats.Pair(c.baseline_judged, c.baseline_passed, c.judged, c.passed) for c in changes]


def _drops(changes: Sequence[CaseChange], *, max_drop: float, exact: bool) -> list[str]:
    """The falls that fail the gate: of the mean, then of single cases, worst first."""
    if not changes:
        return []
    pairs = _pairs(changes)
    problems = []
    drop = -fmean(c.delta for c in changes)
    if drop > max_drop + _EPSILON:
        why = "" if exact else _beyond_luck(pairs, max_drop)
        if why is not None:
            problems.append(
                f"the pass rate dropped by {_points(drop)}, more than the "
                f"{_points(max_drop)} allowed{why}"
            )
    significant = frozenset() if exact else stats.significant_drops(pairs, _TEST_RATE)
    ranked = sorted(range(len(changes)), key=lambda i: (changes[i].delta, changes[i].case))
    for i in ranked:
        case, collapsed = changes[i], pairs[i].collapsed
        if -case.delta <= max_drop + _EPSILON or not (exact or collapsed or i in significant):
            continue
        problems.append(
            f"case {case.case!r} dropped by {_points(-case.delta)}, more than the "
            f"{_points(max_drop)} allowed: {case.baseline_passed} of {case.baseline_judged} "
            f"passed before, {case.passed} of {case.judged} now"
        )
    return problems


def _beyond_luck(pairs: Sequence[stats.Pair], max_drop: float) -> str | None:
    """Why the fall of the mean fails the gate, or None when it may be an accident."""
    if stats.too_small_to_judge(pairs, _TEST_RATE):
        return " (the suite is too small to tell it from luck)"
    p_value = stats.mean_drop_p_value(pairs)
    if p_value <= stats.mean_test_rate(pairs, _TEST_RATE):
        return f", and luck alone does that in only {_pct(p_value, 2)} of runs"
    if stats.lost_most(pairs) and stats.detectable_mean_drop(pairs, _TEST_RATE, max_drop) is None:
        return " (more than half of it is gone, and the suite is too small to call that luck)"
    return None


def _worth(changes: Sequence[CaseChange], *, max_drop: float, exact: bool) -> dict[str, Any]:
    """The fields of a ``Comparison`` that say what its verdict is worth."""
    if not changes:
        return {}
    pairs = _pairs(changes)
    fields: dict[str, Any] = {
        "interval": stats.mean_interval(
            [c.pass_rate for c in changes], [c.judged for c in changes]
        ),
        "baseline_interval": stats.mean_interval(
            [c.baseline for c in changes], [c.baseline_judged for c in changes]
        ),
    }
    if exact:
        return fields
    detectable = stats.detectable_mean_drop(pairs, _TEST_RATE, max_drop)
    # Without a test that can see a fall, falls fail untested (_beyond_luck): nothing to bound.
    untested = detectable is None or stats.too_small_to_judge(pairs, _TEST_RATE)
    return {
        **fields,
        "p_value": stats.mean_drop_p_value(pairs),
        "min_detectable_drop": detectable,
        "min_detectable_case": stats.detectable_case_drop(pairs, _TEST_RATE, max_drop),
        "false_alarm_bound": None
        if untested
        else min(1.0, stats.FALSE_ALARM_RATE + stats.collapse_chance(pairs)),
        "single_trial": tuple(c.case for c in changes if min(c.judged, c.baseline_judged) == 1),
        "suspects": _suspects(changes, max_drop=max_drop),
    }


def _suspects(changes: Sequence[CaseChange], *, max_drop: float) -> tuple[Suspect, ...]:
    """The cases that fell beyond ``max_drop``, further than luck often takes one, and that fail no
    test. In a suite of 40 cases a lone partial fall is mostly like that: the bound that keeps the
    gate from crying wolf over all of them cannot see it."""
    named = stats.significant_drops(_pairs(changes), _TEST_RATE)
    found = [
        change
        for i, (change, pair) in enumerate(zip(changes, _pairs(changes), strict=True))
        if -change.delta > max_drop + _EPSILON
        and change.p_value <= stats.SUSPICIOUS
        and not (pair.collapsed or i in named)
    ]
    return tuple(
        Suspect(
            case=c.case,
            trials=stats.trials_to_tell(c.baseline, c.pass_rate, _TEST_RATE, max_drop),
        )
        for c in sorted(found, key=lambda c: (c.delta, c.case))
    )


def _unaccepted(
    changed: Sequence[str], removed: Sequence[str], accept: Collection[str]
) -> list[str]:
    """The changed and removed cases nobody accepted, as problems: each one could hide a
    regression (a weakened grader, a deleted failing case)."""
    problems = []
    edited = [c for c in changed if c not in accept]
    if edited:
        problems.append(
            f"{_many(len(edited), 'case')} changed since the baseline (its input, settings or "
            f"graders): {', '.join(edited)}. Accept {_them(edited)} by name if the change is "
            "meant"
        )
    gone = [c for c in removed if c not in accept]
    if gone:
        problems.append(
            f"{_many(len(gone), 'case')} of the baseline {'is' if len(gone) == 1 else 'are'} "
            f"gone: {', '.join(gone)}. Accept {_them(gone)} by name if the removal is meant"
        )
    return problems


def _changed_case(old: CaseReport, now: CaseReport) -> ChangedCase:
    return ChangedCase(
        case=now.case,
        passed=now.passed,
        judged=now.judged,
        baseline_passed=old.passed,
        baseline_judged=old.judged,
    )


def _never_passed(cases: Sequence[NewCase]) -> list[str]:
    """The new and changed cases that passed no trial and that nobody accepted as failing, as
    one problem."""
    if not cases:
        return []
    named = ", ".join(f"{case.case} (0 of {case.judged})" for case in cases)
    return [
        f"{_many(len(cases), 'new or changed case')} passed no trial: {named}. A case that "
        "fails from the start cannot show a regression: fix it, or name it in accept_failing "
        "(--accept-failing) if it is meant to fail for now"
    ]


def _them(cases: Sequence[str]) -> str:
    return "it" if len(cases) == 1 else "them"


def _no_constant(name: str) -> object:
    raise ValueError(f"{name} is not JSON")


def _sum(values: Iterable[float | None]) -> float | None:
    """The total, or None as soon as one value is unknown."""
    total = 0.0
    for value in values:
        if value is None:
            return None
        total += value
    return total


def _mean(values: Iterable[float | None]) -> float | None:
    known = [v for v in values if v is not None]
    return fmean(known) if known else None


def _interval_over_cases(values: Iterable[float | None]) -> Interval | None:
    """The interval of a mean over cases whose values are estimates from 0 to 1. Such a value
    varies at most as much as a pass or fail does, so each case counts as one trial."""
    known = [v for v in values if v is not None]
    return stats.mean_interval(known, [1] * len(known)) if known else None


def _percentile(values: Sequence[float], percent: float) -> float | None:
    """The nearest-rank percentile: the smallest value with ``percent`` of them at or below."""
    if not values:
        return None
    ordered = sorted(values)
    return ordered[max(1, math.ceil(percent / 100 * len(ordered))) - 1]


def _pct(value: float | None, digits: int = 0) -> str:
    return "-" if value is None else f"{value:.{digits}%}"


def _span(interval: Interval | None) -> str:
    """An interval as "44-100%": no spaces, so a column of them stays one word."""
    return "-" if interval is None else f"{interval[0] * 100:.0f}-{interval[1]:.0%}"


def _points(value: float | None) -> str:
    return "-" if value is None else f"{value * 100:.1f} points"


def _signed_points(value: float) -> str:
    return f"{value * 100:+.1f} points"


def _usd(value: float | None) -> str:
    if value is None:
        return "unknown"
    return f"${value:.4f}" if value < 1 else f"${value:,.2f}"


def _many(count: int, noun: str) -> str:
    return f"{count} {noun}" if count == 1 else f"{count} {noun}s"


def _tokens(usage: Usage, *, known: bool) -> str:
    """Input and output tokens. A partial count is a floor: at least this many."""
    total = f"{usage.input_tokens + usage.output_tokens:,}"
    return total if known else f"{total}+"


def _seconds(ms: float | None) -> str:
    return "-" if ms is None else f"{ms / 1000:.2f}s"


def _render(header: list[str], rows: list[list[str]]) -> str:
    """Columns padded to their widest cell: the first one left-aligned, numbers right."""
    widths = [max(len(row[i]) for row in [header, *rows]) for i in range(len(header))]

    def line(cells: list[str]) -> str:
        first = cells[0].ljust(widths[0])
        rest = (cell.rjust(width) for cell, width in zip(cells[1:], widths[1:], strict=True))
        return "  ".join([first, *rest]).rstrip()

    return "\n".join(line(row) for row in [header, *rows])
