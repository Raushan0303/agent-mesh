"""Is the judge right? Its verdicts against a person's, on the same trials (E6).

A judge is a model, and "92% passed" is only what that model thinks. Before a gate rests on it,
a person grades some of the same trials without seeing its verdicts, and the two are compared:

    sheet = label_sheet(report, judge="tone", cases=suite.cases)   # CSV: fill in "passed"
    found = calibrate(report, read_labels(sheet_as_filled_in), judge="tone")
    print(found.text())

or, from a shell, ``python -m meshloop.evals label-sheet`` and ``calibrate``.

What it prints, each with its 95% interval, since fifty labels say less than they seem to:

* **false passes**: of the trials a person failed, how many the judge passed. This is the number
  to look at for a gate: each one is a bad answer that nobody hears of.
* **false fails**: of the trials a person passed, how many the judge failed.
* **agreement**: how often the two say the same. It flatters a judge when most trials pass: one
  that passes everything agrees 90% of the time with a person who passes 90%.
* **Cohen's kappa**: the agreement beyond what two graders with these pass rates would reach by
  chance. 0 is chance, 1 is always the same, and the judge that passes everything gets 0.

It refuses fewer than ``MIN_LABELS`` labels, or fewer than ``MIN_OF_EACH`` trials that a person
passed or failed: with three failures, no false-pass rate means anything. When people fail too
few trials, label more of the cases the agent finds hard.

A label is of one answer. A suite that runs again has the same cases and trials with other answers
in them, so the sheet's ``key`` column says which answer each row shows, and ``calibrate`` refuses
a label whose key is not that of the report's trial. The same answers graded by a changed judge
keep their keys, and their labels.

The intervals treat every label as separate evidence. Ten trials of one case are not: label a
few trials of many cases, not many of a few. And a calibration is of one judge (its model, its
rubric, its settings) on one kind of answer. It names them, with the date; when one changes,
calibrate again.
"""

from __future__ import annotations

import csv
import io
import random
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path

from ..errors import ConfigError
from ..types import Frozen
from . import _who
from ._util import digest, read_file, write_atomically
from ._who import ModelUsed
from .report import Count, Interval, Rate, Report, TrialResult
from .runner import _ANSWER_CHARS
from .stats import wilson
from .suite import Case

MIN_LABELS = 50
MIN_OF_EACH = 10
_DRAWS = 10_000  # tables drawn for kappa's interval
_SEED = 20261227  # the same labels give the same interval, on every machine
_YES = frozenset({"yes", "y", "true", "pass", "passed", "1"})
_NO = frozenset({"no", "n", "false", "fail", "failed", "0"})
_FORMULA = ("=", "+", "-", "@", "\t", "\r")  # how a cell that a spreadsheet would run begins


class Label(Frozen):
    """A person's verdict on one trial."""

    case: str
    trial: Count
    passed: bool
    key: str | None = None  # of the answer they read, from the sheet; None: it is not known


class Calibration(Frozen):
    """A judge's verdicts against a person's. See the module's docstring."""

    judge: str
    models: tuple[ModelUsed, ...]  # the judge's model, settings and dates, from the report
    cases: Count  # how many cases the labels are of
    both_passed: Count
    false_passes: Count  # a person failed it, the judge passed it
    false_fails: Count  # a person passed it, the judge failed it
    both_failed: Count
    undecided: Count  # labelled trials the judge gave no verdict on: in none of the numbers
    agreement: Rate
    agreement_interval: Interval
    kappa: float
    kappa_interval: tuple[float, float]
    false_pass_rate: Rate
    false_pass_interval: Interval
    false_fail_rate: Rate
    false_fail_interval: Interval

    @property
    def labels(self) -> int:
        """The labelled trials that the numbers are over."""
        return self.both_passed + self.false_passes + self.false_fails + self.both_failed

    def text(self) -> str:
        """The result for a person."""
        failed, passed = self.false_passes + self.both_failed, self.both_passed + self.false_fails
        by_judge = self.both_passed + self.false_passes
        lines = [
            f"judge {self.judge!r} against {self.labels} labels of {self.cases} cases",
            *_who.lines(self.models),
            f"false passes: {self.false_passes} of the {failed} trials a person failed, "
            f"{_rate(self.false_pass_rate, self.false_pass_interval)}",
            f"false fails: {self.false_fails} of the {passed} trials a person passed, "
            f"{_rate(self.false_fail_rate, self.false_fail_interval)}",
            f"agreement: {_rate(self.agreement, self.agreement_interval)}",
            f"Cohen's kappa: {self.kappa:.2f} ({self.kappa_interval[0]:.2f} to "
            f"{self.kappa_interval[1]:.2f}); 0 is chance, 1 is always the same",
            f"pass rate: {by_judge / self.labels:.0%} by the judge, "
            f"{passed / self.labels:.0%} by a person",
        ]
        if self.undecided:
            lines.append(f"left out: {self.undecided} labelled trials without a verdict")
        if len({(m.model, m.settings, m.answered_by) for m in self.models}) > 1:
            lines.append(
                "warning: these verdicts came from more than one model or set of settings, so "
                "the numbers are an average over different judges"
            )
        if self.cases * 2 < self.labels:
            lines.append(
                "the intervals treat each label as separate evidence, and trials of one case are "
                "not: with more than two for each case, read them as wider than they look"
            )
        return "\n".join(lines)


def calibrate(
    report: Report,
    labels: Iterable[Label],
    *,
    judge: str | None = None,
    accept_unkeyed: bool = False,
) -> Calibration:
    """Compare a judge's verdicts in ``report`` with a person's.

    ``judge`` is the judge's name, and may be left out when the report has one judge. Raises
    ``ConfigError`` when there are too few labels, when a label names a trial the report does not
    have or another answer than its trial holds, or when a trial is labelled twice.

    ``accept_unkeyed`` takes labels that do not say which answer they are of, such as those of a
    sheet made by hand: you then vouch for it that they are of this report's answers. A label that
    does say it is checked either way.
    """
    judge = _the_judge(report, judge)
    labels = list(labels)
    trials = {(c.case, r.trial): r for c in report.cases for r in c.results}
    seen: set[tuple[str, int]] = set()
    counts = {(person, by_judge): 0 for person in (True, False) for by_judge in (True, False)}
    decided: set[str] = set()
    undecided = 0
    _refuse_other_answers(trials, labels, accept_unkeyed=accept_unkeyed)
    for label in labels:
        key = (label.case, label.trial)
        if key in seen:
            raise ConfigError(f"trial {label.trial} of case {label.case!r} is labelled twice")
        seen.add(key)
        if key not in trials:
            raise ConfigError(
                f"the report has no trial {label.trial} of case {label.case!r}: the labels are "
                "of another report"
            )
        verdict = _verdict(trials[key], judge)
        if verdict is None:
            undecided += 1
            continue
        decided.add(label.case)
        counts[label.passed, verdict] += 1
    table = (counts[True, True], counts[False, True], counts[True, False], counts[False, False])
    _refuse_too_few(table)
    both_passed, false_passes, false_fails, both_failed = table
    total, passed, failed = sum(table), both_passed + false_fails, false_passes + both_failed
    agreed = both_passed + both_failed
    return Calibration(
        judge=judge,
        models=tuple(m for m in report.models if m.role == "judge" and m.name == judge),
        cases=len(decided),
        both_passed=both_passed,
        false_passes=false_passes,
        false_fails=false_fails,
        both_failed=both_failed,
        undecided=undecided,
        agreement=agreed / total,
        agreement_interval=wilson(agreed, total),
        kappa=cohens_kappa(*table),
        kappa_interval=kappa_interval(*table),
        false_pass_rate=false_passes / failed,
        false_pass_interval=wilson(false_passes, failed),
        false_fail_rate=false_fails / passed,
        false_fail_interval=wilson(false_fails, passed),
    )


def cohens_kappa(
    both_passed: float, false_passes: float, false_fails: float, both_failed: float
) -> float:
    """(agreement - chance) / (1 - chance), where chance is how often two graders with these
    two pass rates agree when neither looks at the answer. Cohen (1960). 0 when both give one
    verdict to everything: nothing then tells agreement from chance."""
    total = both_passed + false_passes + false_fails + both_failed
    person = (both_passed + false_fails) / total
    judge = (both_passed + false_passes) / total
    chance = person * judge + (1 - person) * (1 - judge)
    if chance >= 1:
        return 0.0
    return ((both_passed + both_failed) / total - chance) / (1 - chance)


def kappa_interval(
    both_passed: int, false_passes: int, false_fails: int, both_failed: int, *, draws: int = _DRAWS
) -> tuple[float, float]:
    """The 95% interval of kappa: the middle of the kappas of the tables these counts leave
    likely (a Dirichlet posterior, with Jeffreys' prior of a half in each cell).

    The textbook formula for kappa's standard error gives no width at all to a judge that agreed
    50 times of 50, which is where a person would trust it too much. This one does.
    """
    cells = [count + 0.5 for count in (both_passed, false_passes, false_fails, both_failed)]
    source = random.Random(_SEED)
    # Gamma draws in these proportions are a Dirichlet draw but for their sum, which kappa
    # divides out.
    found = sorted(
        cohens_kappa(*(source.gammavariate(cell, 1.0) for cell in cells)) for _ in range(draws)
    )
    cut = round(0.025 * draws)
    return found[cut], found[-cut - 1]


# ---- the sheet a person fills in ----------------------------------------------------------------


def label_sheet(report: Report, *, judge: str | None = None, cases: Iterable[Case] = ()) -> str:
    """The trials a judge graded, as CSV for a spreadsheet, with an empty "passed" column.

    The judge's verdict is left out on purpose: a person who sees it agrees with it more. Pass
    the suite's ``cases`` to show what the agent was asked. A report keeps the first 1,000
    characters of an answer; a longer one says so, and names its run, to be read in the store.
    Leave the ``key`` column as it is: it ties each label to the answer it was given for.
    """
    judge = _the_judge(report, judge)
    tasks = {case.id: case.input for case in cases}
    out = io.StringIO()
    sheet = csv.writer(out, lineterminator="\n")
    sheet.writerow(["case", "trial", "key", *(["task"] if tasks else []), "answer", "passed"])
    for case in report.cases:
        for trial in case.results:
            if _verdict(trial, judge) is None:
                continue
            asked = [_cell(tasks.get(case.case, ""))] if tasks else []
            row = [case.case, trial.trial, _key(trial), *asked, _cell(_answer(trial)), ""]
            sheet.writerow(row)
    return out.getvalue()


def read_labels(text: str) -> list[Label]:
    """The labels of a filled-in sheet: its columns ``case``, ``trial``, ``passed`` (yes or no)
    and ``key``, if it has one; any other column is ignored. A row without a verdict is one that
    nobody labelled. Any other word in ``passed`` is refused, with its row: a guess would be a
    label nobody gave."""
    text = text.removeprefix("\ufeff")  # written by a spreadsheet
    head = text.partition("\n")[0]
    delimiter = ";" if head.count(";") > head.count(",") else ","  # where "," is the decimal point
    rows = csv.DictReader(io.StringIO(text), delimiter=delimiter)
    missing = {"case", "trial", "passed"} - set(rows.fieldnames or ())
    if missing:
        raise ConfigError(f"the labels have no column {', '.join(map(repr, sorted(missing)))}")
    labels = []
    for number, row in enumerate(rows, start=1):
        said = (row["passed"] or "").strip().lower()
        if not said:
            continue
        if said not in _YES | _NO:
            raise ConfigError(f"label {number}: passed is {said!r}, not yes or no")
        trial = (row["trial"] or "").strip()
        if not (trial.isascii() and trial.isdigit()):
            raise ConfigError(f"label {number}: trial is {trial!r}, not a number")
        case = (row["case"] or "").strip()
        key = (row.get("key") or "").strip() or None
        labels.append(Label(case=case, trial=int(trial), passed=said in _YES, key=key))
    return labels


def load_labels(path: str | Path) -> list[Label]:
    """``read_labels`` of a file."""
    try:
        data = read_file(Path(path), follow_symlinks=True)
        if data is None:
            raise ConfigError(f"there are no labels at {path}")
        return read_labels(data.decode("utf-8"))
    except (OSError, UnicodeDecodeError, csv.Error) as exc:
        raise ConfigError(f"cannot read the labels {path}: {exc}") from None


def save_text(path: str | Path, text: str) -> None:
    """Write a sheet or a calibration, whole or not at all."""
    write_atomically(Path(path), text.encode(), mode=0o666)


# ---- helpers ------------------------------------------------------------------------------------


def _the_judge(report: Report, name: str | None) -> str:
    known = sorted({m.name for m in report.models if m.role == "judge"})
    graders = sorted({g.grader for c in report.cases for r in c.results for g in r.grades})
    if name is None:
        if len(known) != 1:
            found = ", ".join(known) or "none that it names"
            raise ConfigError(f"say which judge to calibrate: the report has {found}")
        return known[0]
    if name not in graders:
        raise ConfigError(f"the report has no judge {name!r}; its graders: {', '.join(graders)}")
    return name


def _verdict(trial: TrialResult, judge: str) -> bool | None:
    """The judge's verdict on a trial; None when it gave none."""
    grade = next((grade for grade in trial.grades if grade.grader == judge), None)
    return None if grade is None or grade.error is not None else grade.passed


def _key(trial: TrialResult) -> str:
    """Which answer to which question a trial holds. It begins with a letter, since a
    spreadsheet takes a digest like 12e4567890123456 for a number, and writes it back as one."""
    whole = trial.answer_digest or digest(trial.answer)
    return f"k{digest([trial.case_key, whole])}"


def _refuse_other_answers(
    trials: Mapping[tuple[str, int], TrialResult], labels: Sequence[Label], *, accept_unkeyed: bool
) -> None:
    """Cases and trials have the same names each time a suite runs, and other answers. A label
    put on another answer gives numbers that look right and are not."""
    known = [(label, trials.get((label.case, label.trial))) for label in labels]
    other = [label for label, trial in known if trial and label.key and label.key != _key(trial)]
    if other:
        raise ConfigError(
            f"{len(other)} of the {len(labels)} labels are of other answers than this report's "
            f"(the first: trial {other[0].trial} of case {other[0].case!r}). The suite ran again, "
            "or the case changed, after the sheet was written: use the report it was written from, "
            "or write a new sheet"
        )
    unkeyed = sum(label.key is None for label in labels)
    if unkeyed and not accept_unkeyed:
        raise ConfigError(
            f"{unkeyed} of the {len(labels)} labels do not say which answer they are of (the "
            "sheet's column 'key'), and the same trial holds another answer each time a suite "
            "runs. If they are of this report's answers, say so with accept_unkeyed=True "
            "(--accept-unkeyed)"
        )


def _refuse_too_few(table: Sequence[int]) -> None:
    both_passed, false_passes, false_fails, both_failed = table
    total, passed, failed = sum(table), both_passed + false_fails, false_passes + both_failed
    if total < MIN_LABELS:
        raise ConfigError(
            f"{total} labels of trials the judge graded are too few to say how good it is: "
            f"label at least {MIN_LABELS}"
        )
    for count, what in ((passed, "passed"), (failed, "failed")):
        if count < MIN_OF_EACH:
            raise ConfigError(
                f"a person {what} only {count} of the {total} labelled trials; at least "
                f"{MIN_OF_EACH} are needed to say how often the judge is wrong about them: label "
                f"more cases that the agent gets {'right' if what == 'passed' else 'wrong'}"
            )


def _answer(trial: TrialResult) -> str:
    answer = trial.answer or ""
    if len(answer) < _ANSWER_CHARS:
        return answer
    return f"{answer} [cut here: read the whole answer in run {trial.run_id}]"


def _cell(text: str) -> str:
    """A model's text that a spreadsheet shows, and never runs as a formula."""
    return f"'{text}" if text.startswith(_FORMULA) else text


def _rate(rate: float, interval: tuple[float, float]) -> str:
    return f"{rate:.0%} ({interval[0]:.0%} to {interval[1]:.0%})"


__all__ = [
    "MIN_LABELS",
    "MIN_OF_EACH",
    "Calibration",
    "Label",
    "calibrate",
    "cohens_kappa",
    "kappa_interval",
    "label_sheet",
    "load_labels",
    "read_labels",
]
