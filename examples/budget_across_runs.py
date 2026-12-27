"""A budget for each user and day, and one answer for one question: a few lines around ``arun``.

Needs nothing but meshloop: no API key, no network.

    python examples/budget_across_runs.py

``budget_usd`` bounds one run. A limit over many runs needs to know whose runs they are and when
the count starts again, which only your application does (ADR 0001, "Non-goals"). It takes two
steps: set a run's whole budget aside before it starts, so that runs started at the same moment
cannot both take the last dollar; then put what it really cost in its place.

* A run that is not over (it waits for a person, its provider is down, its worker was killed)
  keeps what was set aside. Continued under the same run id, it is counted once.
* A run whose cost is unknown keeps it too.
* A run can pass its budget by its last model call (README, "Budgets"). So can a user's day.

The second part, ``question_id``, is a cache of whole answers that never gives one question's
answer to another: a finished run that is opened again returns its answer from its log, and calls
nothing. So a run id made from the question is all it takes.
"""

import asyncio
import hashlib
import json
import sqlite3
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import date
from pathlib import Path

from meshloop import Agent, Price, RunResult, Usage
from meshloop.journal_sqlite import SqliteJournal
from meshloop.testing import FakeLLM, reply


class Allowance:
    """What each user may spend in a day, in one SQLite file that several workers can share."""

    def __init__(self, path: Path, usd_per_day: float) -> None:
        self.path = path
        self.usd_per_day = usd_per_day
        with self._transaction() as db:
            db.execute(
                "CREATE TABLE IF NOT EXISTS runs "
                "(run_id TEXT PRIMARY KEY, user TEXT NOT NULL, day TEXT NOT NULL, usd REAL NOT NULL)"
            )

    def set_aside(self, run_id: str, user: str, usd: float, day: date) -> bool:
        """Count ``usd`` for a run that is about to start. False: the user has less than that
        left today, so do not start it. A run that was counted before stays as it is."""
        with self._transaction() as db:
            if db.execute("SELECT 1 FROM runs WHERE run_id = ?", (run_id,)).fetchone():
                return True
            if self._spent(db, user, day) + usd > self.usd_per_day:
                return False
            row = (run_id, user, day.isoformat(), usd)
            db.execute("INSERT INTO runs VALUES (?, ?, ?, ?)", row)
            return True

    def settle(self, result: RunResult) -> None:
        """Count what the run cost instead, once it is over and its cost is known."""
        if result.finished and result.cost_usd is not None:
            with self._transaction() as db:
                row = (result.cost_usd, result.run_id)
                db.execute("UPDATE runs SET usd = ? WHERE run_id = ?", row)

    def spent(self, user: str, day: date) -> float:
        with self._transaction() as db:
            return self._spent(db, user, day)

    def _spent(self, db: sqlite3.Connection, user: str, day: date) -> float:
        total = "SELECT TOTAL(usd) FROM runs WHERE user = ? AND day = ?"
        return float(db.execute(total, (user, day.isoformat())).fetchone()[0])

    @contextmanager
    def _transaction(self) -> Iterator[sqlite3.Connection]:
        """One writer at a time, across processes: the sum and the new row belong together."""
        db = sqlite3.connect(self.path, timeout=10, isolation_level=None)
        try:
            db.execute("BEGIN IMMEDIATE")
            yield db
            db.execute("COMMIT")
        finally:
            db.close()  # without the COMMIT, nothing was written


class OverAllowance(Exception):
    """The user has spent today's allowance, or what is left is less than one run may cost."""


async def run_for(
    user: str, question: str, *, agent: Agent, allowance: Allowance, run_id: str, day: date
) -> RunResult:
    """``agent.arun``, within the user's allowance for the day. Call it again with the same
    ``run_id`` to continue a run."""
    assert agent.budget_usd is not None, "the agent needs a budget: it is what is set aside"
    if not allowance.set_aside(run_id, user, agent.budget_usd, day):
        raise OverAllowance(f"{user} has ${allowance.spent(user, day):.4f} of today's spent")
    result = await agent.arun(question, run_id=run_id)
    allowance.settle(result)
    return result


def question_id(user: str, question: str, *, agent: Agent, day: date) -> str:
    """The same id for the same question, so that asking twice costs once. It holds the user
    (never share one user's answer with another), what the agent asks the model with, and the
    day, after which the answer is too old. Not in it: the agent's limits, and the settings of
    its provider. Add those, and whatever else of yours changes an answer, if they vary. A run
    that ended without an answer is given back as well: put a retry number in the id to ask
    again."""
    # The fingerprint leaves these three out, so that a run can go on after one of them changed.
    settings = [agent.temperature, agent.reasoning_effort, agent.max_output_tokens]
    text = json.dumps([user, agent.fingerprint, settings, day.isoformat(), question])
    return "question-" + hashlib.sha256(text.encode()).hexdigest()[:32]


async def main() -> None:
    today = date(2026, 12, 27)
    each = Usage(input_tokens=1_000, output_tokens=200)  # $0.0014 at the price below
    model = FakeLLM(*[reply(f"Answer {n}.", usage=each) for n in range(1, 10)])
    with tempfile.TemporaryDirectory() as folder:
        journal = SqliteJournal(Path(folder) / "runs.sqlite")
        agent = Agent(
            "example-model",
            provider=model,
            prices={"example-model": Price(input=1.0, output=2.0)},
            budget_usd=0.002,
            max_output_tokens=500,
            journal=journal,
        )
        allowance = Allowance(Path(folder) / "allowance.sqlite", usd_per_day=0.004)
        for question in ("Is the hub in stock?", "Is the hub in stock?", "And the cable?", "Why?"):
            run_id = question_id("ada", question, agent=agent, day=today)
            try:
                result = await run_for(
                    "ada", question, agent=agent, allowance=allowance, run_id=run_id, day=today
                )
            except OverAllowance as stopped:
                print(f"{question:<22} not asked: {stopped}")
            else:
                spent = allowance.spent("ada", today)
                print(f"{question:<22} {result.answer} (${spent:.4f} spent today)")
        await journal.aclose()
    print(f"4 questions, {model.calls_made} model calls")


if __name__ == "__main__":
    asyncio.run(main())
