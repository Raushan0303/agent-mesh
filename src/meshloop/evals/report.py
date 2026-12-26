"""What an eval measured, as data: a JSON document for machines and a short table for people.

A trial is one run of one case, graded. A case's judged trials (passed, failed or timed out)
give its pass rate, pass@k and pass^k. A trial that ended in ``error`` could not be judged,
so it is counted apart and never in a rate; so is an ``outage``, a run whose own budget the
provider's lost attempts spent: an outage is not the agent failing. The suite's
rates are means over its cases, so every case counts the same however many of its trials
were judged. A saved report is the baseline for the next one: ``Report.compare`` tells CI
whether the pass rate dropped by more than it allows, and fails when either report could
not judge all of its trials.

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
from collections.abc import Collection, Iterable, Sequence
from enum import StrEnum
from pathlib import Path
from statistics import fmean, stdev
from typing import Annotated, Any

from pydantic import AfterValidator, Field, ValidationError, model_validator

from ..errors import ConfigError
from ..types import Frozen, StopReason, Usage, clean_text
from ._util import read_file, write_atomically

REPORT_VERSION = 1
# Float noise must not decide a CI gate: a drop of exactly max_drop is allowed.
_EPSILON = 1e-9
# A case's own noise band, in pooled standard errors of its two pass rates: the one-sided
# 95% point of the normal curve, since only a fall can fail the gate (ADR 0005, E5).
CASE_DROP_Z = 1.645

Text = Annotated[str, AfterValidator(clean_text)]
Cost = Annotated[float, Field(ge=0.0, allow_inf_nan=False)]
Rate = Annotated[float, Field(ge=0.0, le=1.0, allow_inf_nan=False)]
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
    the calls of a turn run at once.
    """

    case: str
    trial: Count
    attempt: Count = 0
    run_id: Text
    outcome: Outcome
    stop_reason: StopReason | None = None
    answer: Text | None = None  # the first 1,000 characters; the whole answer is in the log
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
    """A case's pass rate now and in the baseline."""

    case: str
    pass_rate: Rate
    baseline: Rate

    @property
    def delta(self) -> float:
        return self.pass_rate - self.baseline


class Comparison(Frozen):
    """A report against a baseline, over the cases both have in the same version.

    ``delta`` is the mean change of those cases' pass rates. ``standard_error`` is the
    standard error of that mean (paired: each case against itself), as recommended in
    Miller (2024), "Adding Error Bars to Evals". With few cases or trials it is large: a
    drop smaller than about two standard errors may be noise. ``bands`` holds each compared
    case's noise band: how far its pass rate may fall before the gate calls it a regression
    (see ``Report.compare``). ``strict`` names the compared cases with too few passes or
    judged trials for a noise band: each is held to ``max_drop`` alone. ``ok`` is False when the mean drop
    is larger than ``max_drop``, when one case falls beyond its band, when a case changed or
    was removed and is not in ``accepted``, when either report has unfinished trials or
    trials it could not judge, or when nothing could be compared; ``problems`` says which.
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
    bands: dict[str, float] = Field(default_factory=dict)  # compared case -> its noise band
    accepted: tuple[str, ...] = ()  # changed or removed cases the caller accepted by name
    strict: tuple[str, ...] = ()  # compared cases too thin for a noise band: max_drop alone

    def table(self) -> str:
        """The comparison for a CI log."""
        lines = []
        if self.delta is not None and self.pass_rate is not None:
            assert self.baseline_pass_rate is not None
            spread = (
                f", standard error {_points(self.standard_error)}"
                if self.standard_error is not None
                else ""
            )
            lines.append(
                f"pass rate {_pct(self.pass_rate, 1)} against {_pct(self.baseline_pass_rate, 1)} "
                f"over {_many(len(self.compared), 'case')}: {_signed_points(self.delta)}{spread}; "
                f"allowed drop {_points(self.max_drop)}"
            )
        lines += [f"FAIL: {problem}" for problem in self.problems] or ["OK"]
        if self.changes:
            rows = [
                [c.case, _pct(c.pass_rate), _pct(c.baseline), _signed_points(c.delta)]
                for c in self.changes
            ]
            lines.append(_render(["case", "now", "baseline", "change"], rows))
        if self.changed:
            lines.append(
                "not compared, the case or its graders changed: " + ", ".join(self.changed)
            )
        if self.unjudged:
            lines.append("not compared, no trial was judged: " + ", ".join(self.unjudged))
        if self.added:
            lines.append("new cases: " + ", ".join(self.added))
        if self.removed:
            lines.append("removed cases: " + ", ".join(self.removed))
        if self.accepted:
            lines.append("accepted: " + ", ".join(self.accepted))
        if self.strict:
            lines.append(
                "too few passes or trials for a noise band, so any drop beyond max_drop fails: "
                + ", ".join(self.strict)
            )
        return "\n".join(lines)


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
        )

    @property
    def complete(self) -> bool:
        """True when every trial that was asked for has an outcome. An error is an outcome
        that could not be judged: see ``errors``, which ``compare`` also fails on."""
        return not self.unfinished

    # ---- comparison -------------------------------------------------------------------

    def compare(
        self, baseline: Report, *, max_drop: float = 0.0, accept: Collection[str] = ()
    ) -> Comparison:
        """Compare with a baseline, for a CI gate.

        Only cases that both reports have, with the same input, settings and graders
        (``case_key`` and ``grading_key``), are compared: a changed case measures something
        else. ``max_drop`` is the largest fall of the pass rate allowed, from 0 to 1 (0.05
        is five percentage points), for the mean over the compared cases.

        The mean alone can hide a regression (ADR 0005, amendment E5), so three more rules
        fail the gate. One case's pass rate falls by more than its noise band: the larger
        of ``max_drop`` and ``CASE_DROP_Z`` pooled standard errors of its two pass rates,
        from its own trial counts (a one-sided two-proportion test), so a fall of one trial
        in three is noise and a fall from all to none is not. A case so thin that even a
        fall to no pass at all would stay inside its band has no band: it is held to
        ``max_drop`` alone and listed in ``strict``, since a band no fall can leave would
        pass every regression. That is one trial each (the eval's default), but also a
        baseline of one pass, or two from four trials up, at any trial count, the same in
        both: more trials do not give it a band, a ``max_drop`` that covers one trial does. A case changed
        since the baseline (its graders could have been weakened), or a case of the baseline is gone
        (it could have been the failing one), unless ``accept`` names it: the person who
        changes a case says so in the same change. A new case needs no acceptance.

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
        if isinstance(accept, str) or not all(isinstance(case, str) for case in accept):
            raise ConfigError(f"accept must be a collection of case ids, not {accept!r}")
        before = {c.case: c for c in baseline.cases}
        now = {c.case: c for c in self.cases}
        pairs: list[CaseChange] = []
        bands: dict[str, float] = {}
        strict: list[str] = []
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
            pairs.append(
                CaseChange(case=case_id, pass_rate=current.pass_rate, baseline=old.pass_rate)
            )
            band = _noise_band(old, current)
            if band is None:
                strict.append(case_id)
            bands[case_id] = max_drop if band is None else max(max_drop, band)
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
        elif delta < -max_drop - _EPSILON:
            problems.append(
                f"the pass rate dropped by {_points(-delta)}, more than the "
                f"{_points(max_drop)} allowed"
            )
        problems += _case_drops(pairs, bands, strict)
        problems += _unaccepted(changed, removed, accept)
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
            bands=bands,
            accepted=tuple(c for c in [*changed, *removed] if c in accept),
            strict=tuple(strict),
        )

    # ---- JSON -----------------------------------------------------------------------------

    def to_json(self, *, indent: int | None = 2) -> str:
        """The report as JSON. A report without outages leaves the ``outages`` counts out, so
        it is the same version-1 file as before outages existed, and an older meshloop (whose
        reports refuse unknown fields) still reads it as a baseline. One with an outage keeps
        them: an older meshloop refuses it, which is right, as its gate would fail anyway."""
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
        ]
        if not (self.usage_known and self.judge_usage_known):
            notes.append("tokens with + are partial: some replies reported no token counts")
        if self.budget_usd is not None:
            notes.append(f"budget {_usd(self.cost_usd)} of {_usd(self.budget_usd)}")
        if self.errors:
            notes.append(f"{_many(self.errors, 'error')}, in no rate: could not be judged")
        if self.outages:
            notes.append(f"{_many(self.outages, 'outage')}, in no rate: the provider lost calls")
        lines = [title, _render(header, rows), "; ".join(notes)]
        if self.unfinished:
            lines.append(
                f"unfinished ({len(self.unfinished)}): "
                + ", ".join(f"{u.case}#{u.trial} ({u.reason})" for u in self.unfinished)
            )
        return "\n".join(lines)


# ---- helpers ------------------------------------------------------------------------------

# The fields a report without outages leaves out of its JSON (see Report.to_json).
_NO_OUTAGES: dict[str, Any] = {"outages": True, "cases": {"__all__": {"outages"}}}


def _noise_band(baseline: CaseReport, now: CaseReport) -> float | None:
    """How far a case's pass rate can fall by chance alone, or None when its passes or
    trials are too few to tell any fall from chance: when even a fall to no pass at all
    would stay inside the band. That is one judged trial in each report, a baseline of one
    pass, or of two from four trials up (whatever the trial count, the same in both: the band shrinks with
    the trials as fast as the pass rate does), or a report now with far fewer trials than
    the baseline (3 of 6 against 3 trials). Such a band could never
    fail the gate, and a gate that cannot measure must not pass by default (E5), so the
    caller holds the case to ``max_drop`` alone. At least one judged trial in each report
    is assumed (the caller checks)."""
    worst = _two_proportion_band(baseline.judged, baseline.passed, now.judged, 0)
    if baseline.passed and baseline.passed / baseline.judged <= worst + _EPSILON:
        return None  # the worst fall is inside the band, and so is every smaller one
    return _two_proportion_band(baseline.judged, baseline.passed, now.judged, now.passed)


def _two_proportion_band(n0: int, passed0: int, n1: int, passed1: int) -> float:
    """``CASE_DROP_Z`` standard errors of the difference of two pass rates, pooled over
    both reports' judged trials (the two-proportion test). Pooled, so a case that passed
    every trial before still has a band."""
    pooled = (passed0 + passed1) / (n0 + n1)
    return CASE_DROP_Z * math.sqrt(pooled * (1 - pooled) * (1 / n0 + 1 / n1))


def _case_drops(
    pairs: Sequence[CaseChange], bands: dict[str, float], strict: Collection[str]
) -> list[str]:
    """One problem per compared case whose pass rate fell beyond its band: its noise band,
    or ``max_drop`` for a case in ``strict``."""
    return [
        f"case {p.case!r} dropped by {_points(-p.delta)}, beyond "
        + (
            f"the {_points(bands[p.case])} allowed (too few passes or trials for a noise band)"
            if p.case in strict
            else f"its noise band of {_points(bands[p.case])}"
        )
        for p in sorted(pairs, key=lambda p: (p.delta, p.case))
        if -p.delta > bands[p.case] + _EPSILON
    ]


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


def _percentile(values: Sequence[float], percent: float) -> float | None:
    """The nearest-rank percentile: the smallest value with ``percent`` of them at or below."""
    if not values:
        return None
    ordered = sorted(values)
    return ordered[max(1, math.ceil(percent / 100 * len(ordered))) - 1]


def _pct(value: float | None, digits: int = 0) -> str:
    return "-" if value is None else f"{value:.{digits}%}"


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
