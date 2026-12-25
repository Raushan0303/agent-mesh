"""The conformance suite of test_conformance.py, run on SqliteJournal.

Every failure case of the table runs again with its log in one SQLite file. As with the JSON
lines journal, each step of a case (the first run, every resume, the reopening at the end)
gets a NEW SqliteJournal on that file, so each one reads the log back the way a restarted
process would: through its own connections, with nothing remembered from the journal before.

The suite's tests are taken as they are, so this file can never drift from the table: only
the `journals` fixture below differs. A test the suite marks as a known bug stays a strict
xfail here too.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from pathlib import Path

import pytest

from meshloop import Journal
from meshloop.journal_sqlite import SqliteJournal
from tests.conformance import test_conformance as suite

pytestmark = pytest.mark.asyncio

# The suite's autouse fixture: every test starts with a clean probe (which tool bodies ran).
_fresh_probe = suite._fresh_probe


@pytest.fixture(params=["sqlite"])
def journals(tmp_path: Path) -> Iterator[Callable[[], Journal]]:
    """A new SqliteJournal on the same file for every step of the run. Each one is closed at
    the end, so no test leaves threads or open connections behind."""
    made: list[SqliteJournal] = []

    def journal() -> Journal:
        made.append(SqliteJournal(tmp_path / "runs.db"))
        return made[-1]

    yield journal
    for journal_ in made:
        journal_.close()


test_failure_case_ends_in_a_defined_stop_reason = (
    suite.test_failure_case_ends_in_a_defined_stop_reason
)
test_a_late_approval_cannot_change_a_finished_run = (
    suite.test_a_late_approval_cannot_change_a_finished_run
)
