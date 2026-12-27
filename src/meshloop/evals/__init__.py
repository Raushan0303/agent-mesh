"""Evals: does the agent still do its job? A small harness that products run in CI.

    from meshloop import Agent, Price
    from meshloop.evals import Case, Suite, called, contains, max_cost

    MODEL = "groq/llama-3.3-70b-versatile"
    suite = Suite(
        "support",
        [
            Case(
                "where-is-42",
                "Where is order 42?",
                expect=[contains("shipped"), called("lookup_order"), max_cost(0.01)],
            ),
        ],
        agent=lambda setup: Agent(
            MODEL,
            tools=[lookup_order],
            prices={MODEL: Price(input=0.59, output=0.79)},  # USD per million tokens
            max_output_tokens=1024,  # bounds each call, so a budget can count one in flight
            journal=setup.journal,
        ),
    )
    report = suite.run(trials=3, budget_usd=0.50, store=".evals/support")
    print(report.table())
    report.save("eval-report.json")

    # In CI, fail when the pass rate drops by more than 5 points against a saved baseline:
    #   python -m meshloop.evals compare eval-report.json baseline.json --max-drop 0.05

    # Free, on every change: a recorded run, replayed on the agent of today (``replay.py``).
    golden = Golden.record(agent, "run-42", name="refund")      # once; save it, and commit it
    assert golden.replay(agent).ok                              # the same bytes, the same steps

What it promises (``runner.py`` has the details):

* Every run is journaled under an id derived from the suite, the case and the trial, and
  each trial has a record that says what it measures. Run a crashed, cancelled or
  over-budget eval again on the same store and it resumes: finished trials are read back,
  cut-off runs continue from their logs, and no model reply or judge verdict in the store
  is bought twice.
* A store holds one version of a suite. A changed case input or settings, or another
  agent configuration (its fingerprint, sampling, reasoning effort, limits, budget,
  approvals, prices, tool timeouts, or the settings of its provider that change the
  request, such as Anthropic's thinking), is refused with ``ReplayError`` before any model
  call, never mixed in; changed graders grade the stored runs again.
* ``budget_usd`` covers the agent's and the judges' calls, counted as the SDK counts them
  (reservations and lost attempts included), and a spent budget stops runs between steps,
  so they can be continued later. A trial with a world that has acted on it runs to its
  end instead. ``timeout_s`` bounds each run, across invocations, and each grader and each
  call of the world and agent factories.
* An error is never a pass, and never in a pass rate: a trial that could not be judged is
  ``error``, kept as a note and never reused, so the next run of the eval tries it again.
  A provider outage is an error, never a failure, and the next run of the eval continues
  the same run (or, with a world the run has acted on, starts the trial over: the world
  ended with the eval that made it). A trial whose run was cut short by a model call that
  failed for good or paused on a side effect whose outcome nobody knows, or that erred
  after its world was lost, starts over, up to three such runs (a paused one only when the
  suite has a world). A run that stopped at its own budget because attempts the provider
  lost spent it (its replies alone were under it) is an ``outage``: in no rate, counted
  apart from errors, and started over next time.
* ``Report.compare`` is the CI gate. It fails when the pass rate, the mean's or one case's,
  drops by more than ``max_drop`` and by more than luck explains, when a case goes from
  every trial passing to none, when a case changed or was removed and ``accept=``
  (``--accept FILE``) does not name it, and while either report holds errors, outages or
  unfinished trials. So does a new or changed case that passed no trial, unless
  ``accept_failing=`` (``--accept-failing FILE``) names it. It prints
  the smallest drop it could have caught, and what a mean trial costs in both reports;
  ``max_cost_rise=`` makes a larger rise fail. An agent on a scripted model does not vary:
  compare its reports with ``exact=True`` (``--exact``).
* A report names the model, settings and dates of the agent and of each judge, and
  ``calibrate`` says how well a judge agrees with a person's labels (``calibration.py``).
* ``replay`` and ``Golden`` play a recorded run on the agent of today without calling
  anything, and say what it would now send or do differently (``replay.py``, ``golden.py``).
* Token counts a provider did not report are never read as zero: ``usage_known`` says
  so, and the table marks such counts as partial.
"""

from ._requests import RequestChange
from ._spending import Spending
from ._who import ModelUsed
from .calibration import Calibration, Label, calibrate, label_sheet, load_labels, read_labels
from .golden import Golden
from .graders import (
    FunctionGrader,
    GradeContext,
    Grader,
    approved_before,
    called,
    called_with,
    contains,
    exact,
    final_state,
    grader,
    in_order,
    json_schema,
    max_calls,
    max_cost,
    not_called,
    output,
    regex,
    stopped_with,
)
from .judge import Judge, judge, parse_verdict
from .replay import Divergence, Replay, areplay, replay
from .report import (
    CaseChange,
    CaseReport,
    ChangedCase,
    Comparison,
    Grade,
    NewCase,
    Outcome,
    Report,
    Suspect,
    TrialResult,
    Unfinished,
    pass_at_k,
    pass_hat_k,
)
from .runner import Setup
from .stats import wilson
from .store import DirectoryStore, MemoryStore, TrialRecord, TrialStore
from .suite import AgentFactory, Case, Suite, WorldFactory

__all__ = [
    "AgentFactory",
    "Calibration",
    "Case",
    "CaseChange",
    "CaseReport",
    "ChangedCase",
    "Comparison",
    "DirectoryStore",
    "Divergence",
    "FunctionGrader",
    "Golden",
    "Grade",
    "GradeContext",
    "Grader",
    "Judge",
    "Label",
    "MemoryStore",
    "ModelUsed",
    "NewCase",
    "Outcome",
    "Replay",
    "Report",
    "RequestChange",
    "Setup",
    "Spending",
    "Suite",
    "Suspect",
    "TrialRecord",
    "TrialResult",
    "TrialStore",
    "Unfinished",
    "WorldFactory",
    "approved_before",
    "areplay",
    "calibrate",
    "called",
    "called_with",
    "contains",
    "exact",
    "final_state",
    "grader",
    "in_order",
    "json_schema",
    "judge",
    "label_sheet",
    "load_labels",
    "max_calls",
    "max_cost",
    "not_called",
    "output",
    "parse_verdict",
    "pass_at_k",
    "pass_hat_k",
    "read_labels",
    "regex",
    "replay",
    "stopped_with",
    "wilson",
]
