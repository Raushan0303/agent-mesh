"""The conformance suite of test_conformance.py, run on PostgresJournal.

Every failure case of the table runs again with its log in Postgres. As with the JSON lines
journal, each step of a case (the first run, every resume, the reopening at the end) gets a
NEW PostgresJournal on the same schema, with a connection of its own, so each one reads the
log back the way a restarted worker would: from the database, with nothing remembered from
the journal before.

The journals connect as an application role that is not a superuser, for one tenant and
with its key, so row-level security applies to every statement of every case
(tests/throwaway_postgres.py).

The suite's tests are taken as they are, so this file can never drift from the table: only
the `journals` fixture below differs, and a deadline under the suite's DEADLINE_S, which is
raised to it here (below). A test the suite marks as a known bug stays a strict xfail here
too. Without MESHLOOP_PG_DSN every test here skips.
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Callable
from dataclasses import replace

import pytest
import pytest_asyncio

try:
    import psycopg  # noqa: F401  (only to skip this file when the extra is not installed)
except ImportError:  # the postgres extra is not installed
    pytest.skip("needs psycopg: pip install 'meshloop[postgres]'", allow_module_level=True)

from meshloop import Journal
from meshloop.journal import same_store
from meshloop.journal_postgres import PostgresJournal
from tests.conformance import test_conformance as suite
from tests.conformance import test_recovery as recovery
from tests.throwaway_postgres import fresh_database

# integration("postgres"): the only tests the network guard lets reach MESHLOOP_PG_DSN.
pytestmark = [pytest.mark.asyncio, pytest.mark.integration("postgres")]

# The suites' autouse fixtures: every test starts with a clean probe (which tool bodies ran).
_fresh_probe = suite._fresh_probe
_nothing_sent_yet = recovery._nothing_sent_yet


@pytest_asyncio.fixture(params=["postgres"])
async def journals() -> AsyncIterator[Callable[[], Journal]]:
    """A new PostgresJournal on the test's own schema for every step of the run. Each one is
    closed at the end, and the schema and its roles are dropped."""
    async with fresh_database() as db:
        made: list[PostgresJournal] = []

        key = db.key("conformance")

        def journal() -> Journal:
            made.append(
                PostgresJournal(db.as_app(), schema=db.schema, tenant="conformance", tenant_key=key)
            )
            return made[-1]

        try:
            yield journal
        finally:
            for journal_ in made:
                await journal_.aclose()


# Every row of the table, each with a deadline of at least the suite's DEADLINE_S. A row may
# give itself less, for a log in memory or in a file: tool-raises-cancelled-error gives 1 s,
# since the bug it looks for is a hang. Here every step of a story opens a new journal on a
# connection of its own, and on a loaded machine that one second ran out in about half the
# runs, the code no different (the sixth check, V4-2). A hang still runs past DEADLINE_S.
CASES = [
    suite.as_param(replace(case, deadline_s=max(case.deadline_s, suite.DEADLINE_S)))
    for case in suite.CASES
]


# Proven in the postgres CI job only, the one with a database (scripts/proofs.py --env).
@pytest.mark.proof(suite.HEADLINE, env="postgres")
@pytest.mark.parametrize("case", CASES)
async def test_failure_case_ends_in_a_defined_stop_reason(
    case: suite.Case, journals: Callable[[], Journal]
) -> None:
    """Every failure ends in its stop reason with an intact log, so callers can handle it."""
    await suite.test_failure_case_ends_in_a_defined_stop_reason(case, journals)


test_a_late_approval_cannot_change_a_finished_run = (
    suite.test_a_late_approval_cannot_change_a_finished_run
)


# ---- meshloop.recovery ------------------------------------------------------------------------
# The tests of test_recovery.py, on this journal: each worker is a new PostgresJournal.


@pytest.fixture
def open_journal(journals: Callable[[], Journal]) -> Callable[[], Journal]:
    return journals


test_a_scan_continues_each_open_run_once_wherever_it_was_cut_off = (
    recovery.test_a_scan_continues_each_open_run_once_wherever_it_was_cut_off
)
test_scans_at_the_same_moment_never_drive_one_run_twice = (
    recovery.test_scans_at_the_same_moment_never_drive_one_run_twice
)
test_a_run_that_another_worker_drives_is_left_alone = (
    recovery.test_a_run_that_another_worker_drives_is_left_alone
)
test_a_run_that_waits_for_a_person_is_left_alone_whatever_its_last_record_is = (
    recovery.test_a_run_that_waits_for_a_person_is_left_alone_whatever_its_last_record_is
)
test_one_run_that_fails_never_stops_the_others = (
    recovery.test_one_run_that_fails_never_stops_the_others
)
test_a_run_left_open_by_an_outage_is_continued = (
    recovery.test_a_run_left_open_by_an_outage_is_continued
)
test_the_runs_that_may_be_to_blame_go_on_last_and_alone = (
    recovery.test_the_runs_that_may_be_to_blame_go_on_last_and_alone
)
test_only_something_done_starts_the_count_again = (
    recovery.test_only_something_done_starts_the_count_again
)
test_a_run_that_is_set_aside_can_still_be_driven_by_hand = (
    recovery.test_a_run_that_is_set_aside_can_still_be_driven_by_hand
)
test_an_outage_of_something_a_hook_needs_sets_no_run_aside = (
    recovery.test_an_outage_of_something_a_hook_needs_sets_no_run_aside
)
test_scans_that_are_cancelled_set_no_run_aside = (
    recovery.test_scans_that_are_cancelled_set_no_run_aside
)
test_try_again_changes_only_a_run_that_was_picked_up_last = (
    recovery.test_try_again_changes_only_a_run_that_was_picked_up_last
)
test_scans_at_the_same_moment_count_one_pickup = (
    recovery.test_scans_at_the_same_moment_count_one_pickup
)
test_a_child_run_is_continued_by_its_parents_tool = (
    recovery.test_a_child_run_is_continued_by_its_parents_tool
)
test_a_parent_waits_while_a_dead_workers_lease_on_its_child_still_runs = (
    recovery.test_a_parent_waits_while_a_dead_workers_lease_on_its_child_still_runs
)
test_a_parent_waits_for_a_child_whose_worker_died_before_its_first_record = (
    recovery.test_a_parent_waits_for_a_child_whose_worker_died_before_its_first_record
)
test_the_look_at_a_childs_lease_cannot_disturb_another_scan = (
    recovery.test_the_look_at_a_childs_lease_cannot_disturb_another_scan
)
test_deploy_check_lists_the_open_runs_a_release_would_strand = (
    recovery.test_deploy_check_lists_the_open_runs_a_release_would_strand
)
test_a_run_that_a_worker_drives_right_now_is_not_set_aside = (
    recovery.test_a_run_that_a_worker_drives_right_now_is_not_set_aside
)
test_an_agent_on_another_object_of_the_same_store_is_kept_from_beginning = (
    recovery.test_an_agent_on_another_object_of_the_same_store_is_kept_from_beginning
)


async def test_two_objects_are_one_store_only_for_one_database_schema_and_client() -> None:
    """A run of another client is out of reach, so "no such run" says nothing about it."""
    async with fresh_database() as db:
        keys = {name: db.key(name) for name in ("ada", "bob")}

        def journal(client: str) -> PostgresJournal:
            return PostgresJournal(
                db.as_app(), schema=db.schema, tenant=client, tenant_key=keys[client]
            )

        same = same_store(journal("ada"), journal("ada"))
        client = same_store(journal("ada"), journal("bob"))
        other = PostgresJournal(db.as_app(), schema="elsewhere")
        schema = same_store(PostgresJournal(db.as_app(), schema=db.schema), other)
    assert (same, client, schema) == (True, False, False)
