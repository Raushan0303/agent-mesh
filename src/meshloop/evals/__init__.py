"""Evals: does the agent still do its job? A small harness that products run in CI.

    from meshloop import Agent
    from meshloop.evals import Case, Suite, called, contains, max_cost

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
            "groq/llama-3.3-70b-versatile", tools=[lookup_order], journal=setup.journal
        ),
    )
    report = suite.run(trials=3, budget_usd=0.50, store=".evals/support")
    print(report.table())
    report.save("eval-report.json")

    # In CI, fail when the pass rate drops by more than 5 points against a saved baseline:
    #   python -m meshloop.evals compare eval-report.json baseline.json --max-drop 0.05

What it promises (``runner.py`` has the details):

* Every run is journaled under an id derived from the suite, the case and the trial, and
  each trial has a record that says what it measures. Run a crashed, cancelled or
  over-budget eval again on the same store and it resumes: finished trials are read back,
  cut-off runs continue from their logs, and no model reply or judge verdict in the store
  is bought twice.
* A store holds one version of a suite. A changed case input or settings, or another
  agent configuration (its fingerprint, sampling, limits, budget, approvals, prices or
  tool timeouts), is refused with ``ReplayError`` before any model call, never mixed in;
  changed graders grade the stored runs again.
* ``budget_usd`` covers the agent's and the judges' calls, and a spent budget stops runs
  between steps, so they can be continued later. A trial with a world that has acted on
  it runs to its end instead. ``timeout_s`` bounds each run, across invocations, and each
  grader and each call of the world and agent factories.
* An error is never a pass, and never in a pass rate: a trial that could not be judged is
  ``error``, kept as a note and never reused, so the next run of the eval tries it again.
  A trial whose run was cut short by a failed model call or paused on a side effect whose
  outcome nobody knows, or that erred after its world was lost, starts over, up to three
  such runs (a paused one only when the suite has a world). ``Report.compare`` fails
  while either report holds errors.
"""

from .graders import (
    FunctionGrader,
    GradeContext,
    Grader,
    approved_before,
    called,
    contains,
    exact,
    final_state,
    grader,
    json_schema,
    max_calls,
    max_cost,
    not_called,
    regex,
    stopped_with,
)
from .judge import Judge, judge, parse_verdict
from .report import (
    CaseChange,
    CaseReport,
    Comparison,
    Grade,
    Outcome,
    Report,
    TrialResult,
    Unfinished,
    pass_at_k,
    pass_hat_k,
)
from .runner import Setup
from .store import DirectoryStore, MemoryStore, TrialRecord, TrialStore
from .suite import AgentFactory, Case, Suite, WorldFactory

__all__ = [
    "AgentFactory",
    "Case",
    "CaseChange",
    "CaseReport",
    "Comparison",
    "DirectoryStore",
    "FunctionGrader",
    "Grade",
    "GradeContext",
    "Grader",
    "Judge",
    "MemoryStore",
    "Outcome",
    "Report",
    "Setup",
    "Suite",
    "TrialRecord",
    "TrialResult",
    "TrialStore",
    "Unfinished",
    "WorldFactory",
    "approved_before",
    "called",
    "contains",
    "exact",
    "final_state",
    "grader",
    "json_schema",
    "judge",
    "max_calls",
    "max_cost",
    "not_called",
    "parse_verdict",
    "pass_at_k",
    "pass_hat_k",
    "regex",
    "stopped_with",
]
