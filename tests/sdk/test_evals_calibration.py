"""Which model ran and judged (E6), and how good the judge is, against a person's labels.

The labels here are made up, so the right numbers are known: from a table worked out by hand,
from Cohen's formula in its other form, and from simulated judges whose true kappa is known.
How good a real judge is takes real labels, which only a person can give.
"""

from __future__ import annotations

import csv
import io
import json
import random
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

from meshloop import Agent, ConfigError, Price
from meshloop.evals import (
    Case,
    DirectoryStore,
    Grade,
    Label,
    ModelUsed,
    Outcome,
    Report,
    Setup,
    Suite,
    TrialResult,
    calibrate,
    contains,
    judge,
    label_sheet,
    read_labels,
)
from meshloop.evals.__main__ import main as cli
from meshloop.evals.calibration import (
    MIN_LABELS,
    MIN_OF_EACH,
    cohens_kappa,
    kappa_interval,
)
from meshloop.evals.report import CaseReport
from meshloop.testing import FakeLLM, reply
from meshloop.types import Usage

JUDGED = (
    "a judge's calibration gives the agreement, Cohen's kappa and the false-pass rate of a "
    "table worked out by hand, and refuses too few labels and labels of other answers"
)
TONE = ModelUsed(
    role="judge",
    name="tone",
    model="judge-1",
    settings="5e771265",
    answered_by=("judge-1-2026-01-01",),
    first_at=1_798_329_600.0,
    last_at=1_798_329_600.0,
)


def graded(
    verdicts: list[bool | None], *, per_case: int = 1, answers: dict[int, str] | None = None
) -> Report:
    """A report whose judge "tone" gave these verdicts (None: it could not decide)."""
    cases: dict[str, list[TrialResult]] = {}
    for number, verdict in enumerate(verdicts):
        case, trial = f"c{number // per_case}", number % per_case
        grade = (
            Grade(grader="tone", passed=False, error="no verdict")
            if verdict is None
            else Grade(grader="tone", passed=verdict, reason="SECRET VERDICT")
        )
        outcome = Outcome.ERROR if verdict is None else Outcome.FAILED
        cases.setdefault(case, []).append(
            TrialResult(
                case=case,
                trial=trial,
                run_id=f"eval/s/{case}/{trial}",
                outcome=Outcome.PASSED if verdict else outcome,
                answer=(answers or {}).get(number, f"answer {number}"),
                grades=(grade,),
                case_key="k",
                grading_key="g",
                models=(TONE,),
            )
        )
    built = [
        CaseReport.build(case=case, case_key="k", grading_key="g", results=results, k=1)
        for case, results in cases.items()
    ]
    return Report.build(suite="s", trials=per_case, k=1, cases=built)


def labelled(both_passed: int, false_passes: int, false_fails: int, both_failed: int) -> Any:
    """A report and the labels of a person, with these four counts."""
    pairs = (
        [(True, True)] * both_passed
        + [(False, True)] * false_passes
        + [(True, False)] * false_fails
        + [(False, False)] * both_failed
    )
    report = graded([by_judge for _, by_judge in pairs])
    return report, keyed(report, [said for said, _ in pairs])


def keyed(report: Report, said: list[bool]) -> list[Label]:
    """What a person said of each trial of ``report``, read back from its filled-in sheet."""
    rows = list(csv.reader(io.StringIO(label_sheet(report, judge="tone"))))
    verdicts = iter(said)
    for row in rows[1:]:
        row[-1] = "yes" if next(verdicts) else "no"
    out = io.StringIO()
    csv.writer(out).writerows(rows)
    return read_labels(out.getvalue())


# ---- 1. The numbers -----------------------------------------------------------------------------


@pytest.mark.proof(JUDGED)
def test_the_numbers_are_those_of_a_table_worked_out_by_hand():
    """50 trials: both pass 20, the judge alone 10, the person alone 5, both fail 15. They agree on 35 of 50 (0.7). The person passes 25 and the judge 30, so chance agrees 0.5 * 0.6 + 0.5 * 0.4 = 0.5, and kappa is (0.7 - 0.5) / (1 - 0.5) = 0.4. The person failed 25, of which the judge passed 10."""
    report, labels = labelled(20, 10, 5, 15)
    found = calibrate(report, labels, judge="tone")
    assert found.labels == found.cases == 50 and found.undecided == 0
    assert found.agreement == pytest.approx(0.7) and found.kappa == pytest.approx(0.4)
    assert found.false_pass_rate == pytest.approx(10 / 25)
    assert found.false_fail_rate == pytest.approx(5 / 25)
    for value, (low, high) in (
        (found.agreement, found.agreement_interval),
        (found.kappa, found.kappa_interval),
        (found.false_pass_rate, found.false_pass_interval),
        (found.false_fail_rate, found.false_fail_interval),
    ):
        assert low < value < high
    text = found.text()
    assert "false passes: 10 of the 25 trials a person failed, 40% (23% to 59%)" in text
    assert "Cohen's kappa: 0.40 (" in text
    assert "judge tone: judge-1, answered by judge-1-2026-01-01, settings 5e771265" in text


def test_kappa_is_the_same_by_its_other_formula():
    """For a two by two table kappa is also 2(ad - bc) / ((a+b)(b+d) + (a+c)(c+d)). Both forms on random tables."""
    source = random.Random(1)
    for _ in range(200):
        a, b, c, d = (source.randint(1, 40) for _ in range(4))
        other = 2 * (a * d - b * c) / ((a + b) * (b + d) + (a + c) * (c + d))
        assert cohens_kappa(a, b, c, d) == pytest.approx(other)


@pytest.mark.proof(JUDGED)
def test_a_judge_that_passes_everything_agrees_often_and_gets_a_kappa_of_zero():
    """With a person who passes 80%, it agrees 80% of the time and knows nothing. Kappa says so, and the false-pass rate is all of them."""
    found = calibrate(*labelled(40, 10, 0, 0))
    assert found.agreement == pytest.approx(0.8)
    assert found.kappa == pytest.approx(0.0, abs=1e-12) and found.false_pass_rate == 1.0
    assert cohens_kappa(10, 0, 0, 0) == 0.0


def test_a_perfect_score_on_few_labels_is_not_certain():
    """50 of 50 is not proof of a judge that is always right: every interval says so. The usual formula for kappa's error gives a width of zero here."""
    found = calibrate(*labelled(30, 0, 0, 20))
    assert found.agreement == found.kappa == 1.0
    assert found.kappa_interval[0] < 0.97 and found.agreement_interval[0] < 0.95
    assert found.false_pass_interval[1] > 0.1


def test_the_interval_of_kappa_holds_the_true_one_about_95_times_in_100():
    """Simulated judges, whose true table is known: tables of 60 labels are drawn from it, and the interval of each is asked whether the true kappa is in it. The draws are seeded, so this gives the same result on every machine."""
    source = random.Random(7)
    for true in ((0.45, 0.10, 0.10, 0.35), (0.60, 0.15, 0.02, 0.23)):
        kappa, held, runs = cohens_kappa(*true), 0, 300
        for _ in range(runs):
            drawn = source.choices(range(4), weights=true, k=60)
            low, high = kappa_interval(*(drawn.count(cell) for cell in range(4)), draws=400)
            held += low <= kappa <= high
        assert 0.91 <= held / runs <= 0.99


# ---- 2. What it refuses, and what it leaves out -------------------------------------------------


@pytest.mark.proof(JUDGED)
@pytest.mark.parametrize(
    "table, says",
    [
        ((20, 9, 5, 15), "49 labels of trials the judge graded are too few"),
        ((41, 5, 0, 4), "a person failed only 9 of the 50 labelled trials"),
        ((5, 20, 4, 21), "a person passed only 9 of the 50 labelled trials"),
    ],
)
def test_too_few_labels_are_refused(table, says):
    """Below these counts the numbers would look like an answer and be none."""
    assert (MIN_LABELS, MIN_OF_EACH) == (50, 10)
    with pytest.raises(ConfigError, match=says):
        calibrate(*labelled(*table))


@pytest.mark.parametrize(
    "extra, says",
    [
        (Label(case="c0", trial=0, passed=True), "labelled twice"),
        (Label(case="c0", trial=0, passed=False), "labelled twice"),
        (Label(case="c999", trial=0, passed=True), "the labels are of another report"),
        (Label(case="c0", trial=7, passed=True), "no trial 7 of case 'c0'"),
    ],
)
def test_labels_that_do_not_fit_the_report_are_refused(extra, says):
    report, labels = labelled(20, 10, 5, 15)
    with pytest.raises(ConfigError, match=says):
        calibrate(report, [*labels, extra], accept_unkeyed=True)


@pytest.mark.proof(JUDGED)
def test_labels_of_an_earlier_run_of_the_suite_are_refused():
    """SK-E3: the suite ran again, so the cases and trials have the same names and other answers. The same labels then gave a kappa of -1 and a false-pass rate of 100%, without a word. Now they are refused, vouched for or not, as soon as one answer is another."""
    verdicts = [i % 2 == 0 for i in range(60)]
    first = graded(verdicts, answers={i: f"first run {i}" for i in range(60)})
    again = graded([not v for v in verdicts], answers={i: f"second run {i}" for i in range(60)})
    labels = keyed(first, verdicts)
    assert calibrate(first, labels).kappa == 1.0
    for vouched in (False, True):
        with pytest.raises(ConfigError, match="60 of the 60 labels are of other answers"):
            calibrate(again, labels, accept_unkeyed=vouched)
    answers = {i: f"first run {i}" for i in range(59)}
    with pytest.raises(ConfigError, match=r"1 of the 60 .* trial 0 of case 'c59'"):
        calibrate(graded(verdicts, answers=answers), labels)


def test_labels_are_kept_when_only_the_judge_changed():
    """The answers are the same, so the afternoon of labelling still counts: this is how a new rubric is compared with the old one."""
    verdicts = [i % 2 == 0 for i in range(60)]
    labels = keyed(graded(verdicts), verdicts)
    assert calibrate(graded([True] * 60), labels).false_pass_rate == 1.0


def test_the_same_answer_to_another_question_is_another_answer():
    """A label of "yes" says nothing about "yes" to an edited question."""
    report = graded([True] * 25 + [False] * 25)
    labels = keyed(report, [True] * 25 + [False] * 25)
    edited = [
        case.model_copy(
            update={"results": tuple(r.model_copy(update={"case_key": "k2"}) for r in case.results)}
        )
        for case in report.cases
    ]
    with pytest.raises(ConfigError, match="or the case changed"):
        calibrate(report.model_copy(update={"cases": tuple(edited)}), labels)


def test_labels_that_do_not_say_which_answer_they_are_of_need_somebodys_word():
    """A sheet made by hand has no key. Whether it is of these answers only its owner knows."""
    report, _ = labelled(20, 10, 5, 15)
    said = [True] * 20 + [False] * 10 + [True] * 5 + [False] * 15
    labels = [Label(case=f"c{i}", trial=0, passed=passed) for i, passed in enumerate(said)]
    with pytest.raises(ConfigError, match=r"50 of the 50 labels do not say which answer"):
        calibrate(report, labels)
    assert calibrate(report, labels, accept_unkeyed=True).kappa == pytest.approx(0.4)


def test_two_answers_that_differ_past_what_a_report_shows_have_two_keys():
    """A report holds the first 1,000 characters of an answer. The digest is of all of it."""

    def report(end: str) -> Report:
        def agent(setup: Setup) -> Agent:
            return Agent("m", provider=FakeLLM(reply("x" * 1_500 + end)), journal=setup.journal)

        return Suite("s", [Case("a", "a?", expect=contains("x"))], agent=agent).run()

    one, same, other = report("1"), report("1"), report("2")
    sheets = [label_sheet(each, judge="contains:x") for each in (one, same, other)]
    assert one.cases[0].results[0].answer == other.cases[0].results[0].answer
    assert sheets[0] == sheets[1] != sheets[2]


def test_a_trial_the_judge_gave_no_verdict_on_is_counted_apart():
    """It is no verdict, so it is neither right nor wrong; but a judge that often gives none is worth knowing about."""
    verdicts: list[bool | None] = [True] * 25 + [False] * 25 + [None] * 3
    labels = [Label(case=f"c{i}", trial=0, passed=i < 25) for i in range(53)]
    found = calibrate(graded(verdicts), labels, accept_unkeyed=True)
    assert found.labels == 50 and found.undecided == 3 and found.kappa == 1.0
    assert "left out: 3 labelled trials without a verdict" in found.text()


def test_labels_of_the_same_few_cases_come_with_a_warning():
    """Fifty trials of five cases are not fifty independent pieces of evidence."""
    report = graded([True] * 25 + [False] * 25, per_case=10)
    labels = keyed(report, [i < 25 for i in range(50)])
    found = calibrate(report, labels)
    assert found.cases == 5 and "trials of one case are not" in found.text()
    assert "trials of one case are not" not in calibrate(*labelled(20, 10, 5, 15)).text()


# ---- 3. The sheet a person fills in -------------------------------------------------------------


def test_the_sheet_hides_the_verdict_and_reads_back_as_labels():
    """A person who sees what the judge said agrees with it more. The sheet shows the task and the answer, and a filled-in one reads back."""
    report = graded([True, False, None], answers={0: "first, with a comma\nand a line", 1: "b"})
    cases = [Case(f"c{i}", f"task {i}", expect=contains("x")) for i in range(3)]
    sheet = label_sheet(report, cases=cases)
    assert "SECRET VERDICT" not in sheet and "passed" not in sheet.partition("\n")[2]
    rows = list(csv.reader(io.StringIO(sheet)))
    assert rows[0] == ["case", "trial", "key", "task", "answer", "passed"]
    key, other = rows[1][2], rows[2][2]
    assert rows[1] == ["c0", "0", key, "task 0", "first, with a comma\nand a line", ""]
    # A letter first: a spreadsheet reads 12e4567890123456 as a number and writes another back.
    assert key[0] == other[0] == "k" and key != other
    assert len(rows) == 3  # the trial without a verdict has nothing to compare with

    assert read_labels(sheet) == []  # nobody labelled anything yet
    rows[1][-1], rows[2][-1] = "Yes", "no"
    out = io.StringIO()
    csv.writer(out, delimiter=";").writerows(rows)  # as some spreadsheets save it
    assert read_labels("\ufeff" + out.getvalue()) == [
        Label(case="c0", trial=0, passed=True, key=key),
        Label(case="c1", trial=0, passed=False, key=other),
    ]


@pytest.mark.parametrize("answer", ["=1+1", "+1", "-1", "@SUM(A1)", "\t=1"])
def test_an_answer_never_runs_as_a_formula(answer):
    """The answers are a model's text, and the sheet is opened in a spreadsheet: a cell that begins like a formula can fetch a URL with the sheet's contents."""
    (_, row) = csv.reader(io.StringIO(label_sheet(graded([True], answers={0: answer}))))
    assert row[3] == "'" + answer


def test_an_answer_that_the_report_cut_says_so():
    sheet = label_sheet(graded([True], answers={0: "x" * 1_000}))
    assert "[cut here: read the whole answer in run eval/s/c0/0]" in sheet


@pytest.mark.parametrize(
    "text, says",
    [
        ("case,trial\nc0,0\n", "no column 'passed'"),
        ("case,trial,passed\nc0,0,maybe\n", "label 1: passed is 'maybe', not yes or no"),
        ("case,trial,passed\nc0,first,yes\n", "label 1: trial is 'first', not a number"),
    ],
)
def test_a_label_that_cannot_be_read_is_never_guessed(text, says):
    with pytest.raises(ConfigError, match=says):
        read_labels(text)


def test_the_judge_must_be_one_of_the_report():
    report, labels = labelled(20, 10, 5, 15)
    with pytest.raises(ConfigError, match="no judge 'other'; its graders: tone"):
        calibrate(report, labels, judge="other")
    nobody = report.model_copy(update={"models": ()})
    with pytest.raises(ConfigError, match="say which judge"):
        calibrate(nobody, labels)
    assert calibrate(nobody, labels, judge="tone").kappa == pytest.approx(0.4)


# ---- 4. Which model ran, and which one judged ---------------------------------------------------


def suite(*, agent_said: str = "m-2026-01-01", judge_said: str = "j-2026-01-01", **judged: Any):
    """A suite whose replies come under these names, as a provider's snapshots do."""
    price = Price(input=1.0, output=1.0)
    verdict = reply('{"reason": "fine", "score": 8}', usage=Usage(input_tokens=5), model=judge_said)

    def agent(setup: Setup) -> Agent:
        said = reply("yes", usage=Usage(input_tokens=5), model=agent_said)
        return Agent(
            "m",
            provider=FakeLLM(said),
            prices={"m": price},
            max_output_tokens=10,
            journal=setup.journal,
        )

    tone = judge(
        "Polite.",
        **{
            "name": "tone",
            "model": "j",
            "provider": FakeLLM(*[verdict] * 9),
            "prices": {"j": price},
            **judged,
        },
    )
    return Suite("s", [Case("a", "a?", expect=tone), Case("b", "b?", expect=tone)], agent=agent)


def test_a_report_says_which_model_ran_and_judged_on_which_settings_and_when():
    """E6: a report held the pass rate and not the agent's model. Now it names the model asked for, the snapshot that answered, a digest of the settings and the day, for the agent and for each judge."""
    report = suite().run(trials=2)
    agent, tone = report.models
    assert (agent.role, agent.name, agent.model) == ("agent", "agent", "m")
    assert (tone.role, tone.name, tone.model) == ("judge", "tone", "j")
    assert agent.answered_by == ("m-2026-01-01",) and tone.answered_by == ("j-2026-01-01",)
    assert agent.settings and tone.settings and agent.settings != tone.settings
    for used in report.models:
        assert used.first_at is not None and used.last_at is not None
        assert used.first_at <= used.last_at
    assert "agent: m, answered by m-2026-01-01, settings " in report.table()
    assert "judge tone: j, answered by j-2026-01-01, settings " in report.table()
    assert Report.from_json(report.to_json()) == report

    stricter = suite(pass_score=8).run().models[1]
    assert stricter.settings != tone.settings  # the same model, and another bar to pass


def test_a_judge_that_moved_to_another_snapshot_is_named_in_the_comparison():
    """The name asked for did not change, so the case is the same case, and the pass rate may have moved with the judge. It is said, and does not fail the gate: a provider does this without asking."""
    before, now = suite().run(trials=2), suite(judge_said="j-2026-06-01").run(trials=2)
    comparison = now.compare(before)
    text = comparison.table()
    assert comparison.ok
    assert (
        "warning: judge 'tone' was answered by j-2026-01-01 in the baseline and is answered by "
        "j-2026-06-01 now" in text
    )
    assert "baseline, judge tone: j, answered by j-2026-01-01" in text
    assert "warning" not in before.compare(before).table()


def test_a_judge_on_the_agents_own_model_comes_with_a_warning():
    """A model rates its own answers higher. A dated snapshot of it is still the same model."""
    own = suite(judge_said="m-2026-01-01").run()
    assert "warning: judge 'tone' runs on the model it judges" in own.table()
    assert "warning" not in suite().run().table()


def test_a_trial_stored_before_models_were_recorded_gets_them_from_its_log(tmp_path):
    """A store from an older version holds results without them, and the logs beside them say it. The trial is not run again, and its date is the day it ran."""
    store = DirectoryStore(tmp_path)
    first = suite().run(store=store)
    _forget_the_models(tmp_path)
    again = suite(agent_said="never asked", judge_said="never asked").run(store=store)
    assert again.models == first.models and again.cost_usd == first.cost_usd


def _forget_the_models(folder: Path) -> None:
    """Rewrite the stored results as they were before a result had ``models``."""
    found = 0
    for path in folder.rglob("*.json"):
        stored = json.loads(path.read_text())
        if "record" in stored:
            del stored["record"]["result"]["models"]
            path.write_text(json.dumps(stored))
            found += 1
    assert found == 2


def test_an_older_report_reads_and_compares_without_them():
    report = suite().run()
    old = Report.from_json(
        report.model_dump_json(
            exclude={
                "models": True,
                "cases": {"__all__": {"results": {"__all__": {"models"}}}},
            }
        )
    )
    assert old.models == ()
    comparison = report.compare(old)
    assert comparison.ok and "baseline, " not in comparison.table()


# ---- 5. From a shell ----------------------------------------------------------------------------


def test_the_two_commands_go_from_a_report_to_the_numbers(tmp_path, monkeypatch, capsys):
    """What the owner runs: write the sheet, fill it in, compare. A sheet that exists is never written over: it may be an afternoon of somebody's work."""
    pairs = [(True, True)] * 20 + [(False, True)] * 10 + [(True, False)] * 5 + [(False, False)] * 15
    report, sheet, out = (tmp_path / name for name in ("report.json", "labels.csv", "tone.json"))
    graded([by_judge for _, by_judge in pairs]).save(report)
    write = ["label-sheet", str(report), "--out", str(sheet)]
    assert cli(write) == 0 and "without looking at the report" in capsys.readouterr().out
    assert cli(write) == 2 and "exists" in capsys.readouterr().err

    module = ModuleType("tone_suite")
    module.suite = suite()  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "tone_suite", module)
    with_tasks = ["label-sheet", str(report), "--out", str(tmp_path / "tasks.csv")]
    assert cli([*with_tasks, "--suite", "tone_suite:suite"]) == 0
    assert (tmp_path / "tasks.csv").read_text().startswith("case,trial,key,task,answer,passed\n")
    assert cli([*write, "--suite", "tone_suite:nothing"]) == 2
    capsys.readouterr()

    compare = ["calibrate", str(report), str(sheet), "--out", str(out)]
    assert cli(compare) == 2 and "0 labels" in capsys.readouterr().err  # nothing filled in yet
    rows = list(csv.reader(io.StringIO(sheet.read_text())))
    for row, (person, _) in zip(rows[1:], pairs, strict=True):
        row[-1] = "yes" if person else "no"
    with sheet.open("w", newline="") as file:
        csv.writer(file).writerows(rows)
    assert cli(compare) == 0
    assert "Cohen's kappa: 0.40" in capsys.readouterr().out
    assert '"false_passes": 10' in out.read_text()

    by_hand = tmp_path / "by_hand.csv"
    lines = [f"c{i},0,{'yes' if person else 'no'}" for i, (person, _) in enumerate(pairs)]
    by_hand.write_text("\n".join(["case,trial,passed", *lines]))
    command = ["calibrate", str(report), str(by_hand)]
    assert cli(command) == 2 and "--accept-unkeyed" in capsys.readouterr().err
    assert cli([*command, "--accept-unkeyed"]) == 0
    assert "Cohen's kappa: 0.40" in capsys.readouterr().out
