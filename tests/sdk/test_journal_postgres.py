"""Tests for PostgresJournal (journal_postgres.py): every run's log in Postgres, shared by every
worker that can reach the database, with leases on the database's clock that fence out a
stale writer, and row-level security that keeps each client's runs apart.

What these tests pin down
* The same rules as every journal. The tests that pin the write rule and the lease down for
  MemoryJournal and JsonlJournal run here too, unchanged: they are taken from
  test_journal_events.py, test_durability.py and test_agent.py, and the fixtures below hand
  them a PostgresJournal.
* install(): idempotent and versioned, one transaction, safe to run from many workers at
  once, and it never touches tables it did not make, not even ones that only look like the
  journal's. It puts back row-level security that someone took away or changed, and the
  grants: none for PUBLIC, even from default privileges. It refuses a policy it did not
  make, tables and a tenant() of more than one owner, and an application's role that would
  reach more than it gives, or less: one that may create objects in the schema, owns it, is
  a superuser or not held to row-level security, may read or write the server's files or
  run programs there, belongs to a role that is or holds more (even without inheriting from
  it), or lacks USAGE that it could not grant. It first only looks: on a current schema it
  changes nothing and waits for nothing the application's role can hold, not even a
  statement the role PREPAREd; a repair that waits for its turn holds up no journal, and
  holds no lock on the tables meanwhile; it waits 5 s at most for any lock. A journal
  refuses to work on anything but what install() makes (a column's collation included),
  and as a role that reaches more. Any schema name works: a name is sent as a quoted
  identifier, never as a piece of SQL.
* Exact text: a record is stored as the very JSON text dump_record made, and read back as
  the text the row holds. So the golden v1 log, stored as another writer stored it, comes
  back byte for byte; a record appended through append() is stored as dump_record writes
  it, which for some golden lines is other text (it adds fields such as limits that those
  lines leave out), as in every journal. Unusual text (NUL, emoji, line separators, 2 MB)
  reads back as written. A record that would not read back as the same record (a NaN time,
  an integer of 5,000 digits) is never written.
* Leases with fencing, the headline: a lease that ran out by the database's clock is taken
  over with the next epoch, and every append of the old holder, even a retry of a record
  the new holder also wrote, is refused with FencedError. An append without a lease and a
  first lease() take turns. A busy run is RunBusyError at once, even while its holder
  writes. Renewals have a connection of their own, open while the journal holds a lease,
  and never wait for a locked row: neither the journal's stuck work, nor a lock on another
  lease's row, nor one on the lease's own row for a while, costs it a lease. A renewal that
  keeps finding its row locked tries less and less often, down to every tenth of
  renew_every.
* Tenants: two clients' runs never meet, even through SQL typed by hand as the application's
  role: a session reaches a client's runs only with that client's key (so a forged
  approval never lands), no function the role makes runs inside the key check, and no
  table lock the role may take holds a client up; a lock request it leaves waiting on a
  table costs a client lock_timeout, and says so, never a wrong write. What row-level
  security does not do (the owner, a superuser, a role with BYPASSRLS) is pinned down too.
* Failures: a connection killed while idle is replaced; one killed in the middle of an
  append is a StorageError, and the retry stores the record once; a statement stuck behind
  a lock gives up after lock_timeout; a transaction frozen halfway gives its locks back; a
  retry parses nothing inside its transaction; every transaction runs at READ COMMITTED,
  whatever the role's default; no default the role sets for its own sessions stops a client
  (read-only transactions, row-level security off, intervals in ISO 8601, names quoted);
  and pytest's report of a failing call shows no password.
* Keys and records stay out of what the server writes out: no default the role sets for its
  own sessions puts a tenant's key into an error, a line the journal logs, or a notice, not
  even when the statement that carries the key is cancelled while it runs, nor a record
  into the error of an append that waits too long, and no tree the server logs holds a key
  or a record. The journal pins that at connect and again in every transaction, and each
  way holds alone; through a pooler that refuses startup options, it connects again without
  them, and only for that refusal, which a role's own failing connections cannot fake. A
  libpq service file's startup options are left to libpq, as a connection string's and
  PGOPTIONS are kept.
* Real processes: two race for one lease and one wins; kill -9 in the middle of an append
  leaves no part of it, and kill -9 at any moment leaves a clean prefix; a worker frozen
  with SIGSTOP past its lease wakes up fenced; a fork() child gets a connection of its own
  and leaves the parent's alone.

How to read them
* They need the throwaway Postgres that MESHLOOP_PG_DSN names, and skip without it (the
  settings tests, which open no connection, run anyway). Each test gets a schema and two
  roles of its own (tests/throwaway_postgres.py), and each tenant a key made by
  new_tenant_key(). Every journal connects as the application's role, which is not a
  superuser, so row-level security applies to all of it.
* What a test does behind the journal's back (end a lease, lock a row, end a session), it
  does as the superuser, through db.admin().
* They are marked integration("postgres"): the network guard (tests/nonet.py) lets these
  tests, and no others, reach that one database.
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import inspect
import json
import logging
import math
import os
import random
import signal
import sys
import time
import traceback
from collections.abc import AsyncIterator, Awaitable, Callable
from pathlib import Path
from typing import Any, LiteralString

import pytest
import pytest_asyncio

try:
    import psycopg
    from psycopg import sql
    from psycopg.conninfo import conninfo_to_dict
except ImportError:  # the postgres extra is not installed
    pytest.skip("needs psycopg: pip install 'meshloop[postgres]'", allow_module_level=True)

from meshloop import (
    Agent,
    ApprovalDecided,
    ConfigError,
    LogError,
    MeshloopError,
    RunBusyError,
    StopReason,
    StorageError,
    tool,
)
from meshloop import journal_postgres as module
from meshloop.events import Record, RunFinished, ToolFinished, dump_record, load_record
from meshloop.journal import read_after
from meshloop.journal_postgres import LAYOUT, FencedError, PostgresJournal, install, new_tenant_key
from meshloop.testing import FakeLLM, call, calls, reply
from tests.sdk import test_agent, test_durability
from tests.sdk import test_journal_events as shared
from tests.sdk import test_journal_kit as kit
from tests.sdk import test_journal_reading as reading
from tests.sdk.test_journal_events import RECORDS, T0, TRICKY_TEXT, log_of, refused_at_once
from tests.throwaway_postgres import DSN, Database, fresh_database

pytestmark = [pytest.mark.asyncio, pytest.mark.integration("postgres")]

TIMEOUT_S = 20  # generous: the database may share a busy machine
POSIX_SIGNALS = pytest.mark.skipif(not hasattr(signal, "SIGSTOP"), reason="needs POSIX signals")


@pytest_asyncio.fixture
async def db() -> AsyncIterator[Database]:
    """The test's own schema, with the journal installed, and its two roles."""
    async with fresh_database() as database:
        yield database


@pytest_asyncio.fixture
async def new_journal(db: Database) -> AsyncIterator[Callable[..., PostgresJournal]]:
    """Makes PostgresJournals on the test's schema, as the application's role, for tenant
    "acme" unless told otherwise, each with its tenant's key unless given one. Every one is
    closed when the test ends."""
    made: list[PostgresJournal] = []

    def new(**options: Any) -> PostgresJournal:
        options = {"schema": db.schema, "tenant": "acme", **options}
        if options["tenant"] is not None and "tenant_key" not in options:
            options["tenant_key"] = db.key(options["tenant"], options["schema"])
        made.append(PostgresJournal(db.as_app(), **options))
        return made[-1]

    yield new
    for journal in made:
        await journal.aclose()


# ---- 1. The rules every journal keeps, from the other suites --------------------------------
# These are the very tests that pin the write rule and the lease down for MemoryJournal and
# JsonlJournal. pytest collects them here as well, where the fixtures below give them a
# PostgresJournal.


@pytest.fixture(params=["postgres"])
def journal(new_journal: Callable[..., PostgresJournal]) -> PostgresJournal:
    """The journal the shared tests take."""
    return new_journal()


@pytest.fixture(params=["postgres"])
def journals(new_journal: Callable[..., PostgresJournal]) -> tuple[PostgresJournal, ...]:
    """For test_agent's replay and crash tests: the journal a first process writes, and the
    one a restarted process reads. Two journals, two connections, one schema."""
    return new_journal(), new_journal()


test_both_journals_satisfy_the_journal_protocols = (
    shared.test_both_journals_satisfy_the_journal_protocols
)
test_a_run_never_written_loads_as_empty = shared.test_a_run_never_written_loads_as_empty
test_append_then_load_gives_back_every_record_in_order = (
    shared.test_append_then_load_gives_back_every_record_in_order
)
test_writing_a_stored_event_again_changes_nothing = (
    shared.test_writing_a_stored_event_again_changes_nothing
)
test_a_different_event_at_a_taken_seq_is_a_conflict = (
    shared.test_a_different_event_at_a_taken_seq_is_a_conflict
)
test_a_seq_past_the_end_is_a_gap_and_is_refused = (
    shared.test_a_seq_past_the_end_is_a_gap_and_is_refused
)
test_a_negative_seq_is_refused = shared.test_a_negative_seq_is_refused
test_the_journal_itself_refuses_a_negative_seq = (
    shared.test_the_journal_itself_refuses_a_negative_seq
)
test_a_run_started_that_names_another_run_is_refused = (
    shared.test_a_run_started_that_names_another_run_is_refused
)
test_changing_the_list_load_returned_cannot_change_the_log = (
    shared.test_changing_the_list_load_returned_cannot_change_the_log
)
test_each_run_has_its_own_log = shared.test_each_run_has_its_own_log
test_a_second_lease_on_a_run_is_refused_at_once = (
    shared.test_a_second_lease_on_a_run_is_refused_at_once
)
test_a_lease_ends_with_its_block_after_an_error_or_a_cancel = (
    shared.test_a_lease_ends_with_its_block_after_an_error_or_a_cancel
)
test_a_double_submitted_approval_pays_once = (
    test_durability.test_a_double_submitted_approval_pays_once
)
test_a_status_check_on_a_live_run_neither_ends_it_nor_waits_for_it = (
    test_durability.test_a_status_check_on_a_live_run_neither_ends_it_nor_waits_for_it
)
test_reopening_a_finished_run_returns_the_same_result_and_calls_nothing = (
    test_agent.test_reopening_a_finished_run_returns_the_same_result_and_calls_nothing
)
test_a_crash_at_any_write_resumes_without_repeating_logged_work = (
    test_agent.test_a_crash_at_any_write_resumes_without_repeating_logged_work
)


@pytest.fixture
def open_journal(new_journal: Callable[..., PostgresJournal]) -> Callable[..., PostgresJournal]:
    """For test_journal_reading's tests: each call is another worker on the same tenant."""
    return new_journal


test_read_after_gives_the_records_a_consumer_has_not_seen = (
    reading.test_read_after_gives_the_records_a_consumer_has_not_seen
)
test_unfinished_agrees_with_every_golden_log = reading.test_unfinished_agrees_with_every_golden_log
test_unfinished_is_in_order_and_takes_a_limit = (
    reading.test_unfinished_is_in_order_and_takes_a_limit
)
test_unfinished_is_not_fooled_by_what_a_tool_returned = (
    reading.test_unfinished_is_not_fooled_by_what_a_tool_returned
)
test_unfinished_finds_nothing_where_nothing_was_written = (
    reading.test_unfinished_finds_nothing_where_nothing_was_written
)


@pytest.mark.parametrize("check", kit.CHECKS, ids=lambda check: check.name)
async def test_it_keeps_every_rule_of_the_journal_kit(check, new_journal):
    """The checks a product runs on a journal of its own (meshloop.journal_kit)."""
    assert check.offered(new_journal)
    await check.run(new_journal)


async def test_unfinished_and_read_after_look_at_one_tenant_and_read_strictly(db, new_journal):
    """Another client's open run is not in the list. A run whose last record is damaged is:
    nothing shows that it ended, unless the record still starts as a run_finished. And
    read_after reads only the records it was asked for."""
    records = numbered("run-1", 4)
    for tenant in ("acme", "globex"):
        for record in records:
            await new_journal(tenant=tenant).append("run-1", record)
    await store_rows(db, [(0, dump_record(numbered("other", 1)[0]))], "other", "globex")
    await store_rows(db, [(0, "not a record")], "hurt")
    ended = dump_record(Record(seq=0, event=RunFinished(stop_reason=StopReason.ANSWER)))
    await store_rows(db, [(0, ended.replace('"answer"', '"anzwer"'))], "hurt-but-ended")
    assert await new_journal().unfinished() == ["hurt", "run-1"]
    assert await new_journal(tenant="globex").unfinished() == ["other", "run-1"]
    async with await db.admin() as admin:
        await admin.execute(
            sql.SQL("UPDATE {} SET record = 'x' WHERE run_id = 'run-1' AND seq = 0").format(
                db.table("records")
            )
        )
    assert await read_after(new_journal(), "run-1", 1) == records[2:]
    with pytest.raises(LogError):
        await read_after(new_journal(), "run-1")


# ---- Helpers ----------------------------------------------------------------------------------


def appended(seq: int) -> Record:
    """Record `seq` of the run that the processes below write, the same as their record():
    every third one is big (50 kB)."""
    output = f"{seq}:" + "x" * (50_000 if seq % 3 == 0 else 10)
    event = ToolFinished(turn=1, call_id=f"c{seq}", name="read", output=output)
    return Record(seq=seq, at=float(seq), event=event)


def numbered(run_id: str, count: int) -> list[Record]:
    """`count` records of a run: its run_started, then small tool results."""
    results = [
        Record(
            seq=seq,
            at=T0 + seq,
            event=ToolFinished(turn=1, call_id=f"c{seq}", name="read", output=f"{run_id}/{seq}"),
        )
        for seq in range(1, count)
    ]
    return log_of(run_id, 1) + results


async def rows_of(db: Database, run_id: str = "run-1", tenant: str = "acme") -> list[Any]:
    """(seq, text) of every row the run has, read by the superuser."""
    async with await db.admin() as admin:
        cur = await admin.execute(
            sql.SQL(
                "SELECT seq, record FROM {} WHERE tenant = %s AND run_id = %s ORDER BY seq"
            ).format(db.table("records")),
            (tenant, run_id),
        )
        return await cur.fetchall()


async def store_rows(
    db: Database, rows: list[tuple[int, str]], run_id: str = "run-1", tenant: str = "acme"
) -> None:
    """Store rows the way another program would: straight into the table."""
    async with await db.admin() as admin:
        for seq, text in rows:
            await admin.execute(
                sql.SQL(
                    "INSERT INTO {} (tenant, run_id, seq, record) VALUES (%s, %s, %s, %s)"
                ).format(db.table("records")),
                (tenant, run_id, seq, text),
            )


async def lease_of(db: Database, run_id: str = "run-1", tenant: str = "acme") -> Any:
    """(epoch, holder, live) of the run's lease, by the database's clock. None: never leased."""
    async with await db.admin() as admin:
        cur = await admin.execute(
            sql.SQL(
                "SELECT epoch, holder, holder IS NOT NULL AND expires_at > now() FROM {}"
                " WHERE tenant = %s AND run_id = %s"
            ).format(db.table("leases")),
            (tenant, run_id),
        )
        return await cur.fetchone()


async def run_out(db: Database, run_id: str = "run-1", tenant: str = "acme") -> None:
    """Make the run's lease run out now, on the database's clock: what a worker paused past
    its lease comes to, without waiting for it."""
    async with await db.admin() as admin:
        await admin.execute(
            sql.SQL(
                "UPDATE {} SET expires_at = now() - interval '1 second'"
                " WHERE tenant = %s AND run_id = %s"
            ).format(db.table("leases")),
            (tenant, run_id),
        )


async def take_over(db: Database, holder: str, run_id: str = "run-1") -> None:
    """What another worker's lease() does to a lease that ran out: the next epoch, its name."""
    async with await db.admin() as admin:
        await admin.execute(
            sql.SQL(
                "UPDATE {} SET epoch = epoch + 1, holder = %s,"
                " expires_at = now() + interval '1 minute' WHERE tenant = 'acme' AND run_id = %s"
            ).format(db.table("leases")),
            (holder, run_id),
        )


async def sessions_of(db: Database, application_name: str = "meshloop-journal") -> list[int]:
    """The server pids of the application role's sessions with that application_name."""
    async with await db.admin() as admin:
        cur = await admin.execute(
            "SELECT pid FROM pg_stat_activity WHERE usename = %s AND application_name = %s",
            (db.app, application_name),
        )
        return [row[0] for row in await cur.fetchall()]


async def waiting_sessions(db: Database, count: int) -> list[int]:
    """The pids of the application role's sessions that wait for a lock (a row's, another
    transaction's, or a test's advisory lock), once there are `count` of them."""
    async with await db.admin() as admin:
        while True:
            cur = await admin.execute(
                "SELECT pid FROM pg_stat_activity WHERE usename = %s AND wait_event_type = 'Lock'",
                (db.app,),
            )
            pids = [int(row[0]) for row in await cur.fetchall()]
            if len(pids) >= count:
                return pids
            await asyncio.sleep(0.02)


async def waiting_session(db: Database) -> int:
    """The pid of the application role's session that waits for a lock, once there is one."""
    return (await waiting_sessions(db, 1))[0]


async def which_first(**waits: Awaitable[Any]) -> str:
    """The name of the wait that ends first. The others are cancelled."""
    tasks = {asyncio.ensure_future(wait): name for name, wait in waits.items()}
    done, pending = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
    for task in pending:
        task.cancel()
    await asyncio.gather(*pending, return_exceptions=True)
    return tasks[done.pop()]


async def end_session(db: Database, pid: int) -> None:
    """End a session the way a database restart or an administrator would."""
    async with await db.admin() as admin:
        await admin.execute("SELECT pg_terminate_backend(%s, 5000)", (pid,))


async def session_gone(db: Database, pid: int) -> None:
    """Wait until the server process of a session has exited."""
    async with await db.admin() as admin:
        while True:
            cur = await admin.execute("SELECT 1 FROM pg_stat_activity WHERE pid = %s", (pid,))
            if await cur.fetchone() is None:
                return
            await asyncio.sleep(0.02)


@contextlib.asynccontextmanager
async def lease_row_locked(
    db: Database, *run_ids: str, mode: LiteralString = "FOR UPDATE"
) -> AsyncIterator[None]:
    """While the block runs, a transaction of the superuser holds the lease rows of acme's
    runs (run-1 unless told otherwise) locked FOR UPDATE, as a slow takeover in another
    worker would, or in another `mode`: FOR SHARE is how an append without a lease holds
    the row until it commits."""
    async with await db.admin() as admin:
        await admin.execute("BEGIN")
        await admin.execute(
            sql.SQL("SELECT 1 FROM {} WHERE tenant = 'acme' AND run_id = ANY(%s) " + mode).format(
                db.table("leases")
            ),
            (list(run_ids or ["run-1"]),),
        )
        try:
            yield
        finally:
            await admin.execute("ROLLBACK")


async def key_hash(db: Database, tenant: str) -> Any:
    """The SHA-256 of the tenant's key, as the database keeps it, read by the superuser."""
    async with await db.admin() as admin:
        cur = await admin.execute(
            sql.SQL("SELECT key_sha256 FROM {} WHERE tenant = %s").format(db.table("tenant_keys")),
            (tenant,),
        )
        row = await cur.fetchone()
        return row[0] if row is not None else None


async def keyless_reach(db: Database, tenant: str) -> Any:
    """What a session of the application's role reaches when it names `tenant` and shows no
    key: the records' count, or the name of the error it gets."""
    async with await psycopg.AsyncConnection.connect(db.as_app(), autocommit=True) as app:
        await app.execute("SELECT set_config('meshloop.tenant', %s, false)", (tenant,))
        try:
            cur = await app.execute(sql.SQL("SELECT count(*) FROM {}").format(db.table("records")))
        except psycopg.Error as exc:
            return type(exc).__name__
        row = await cur.fetchone()
        return row[0] if row is not None else None


def passwords_in(text: str, db: Database) -> list[str]:
    """Which secrets `text` shows, by name, never the secrets themselves: so that an assert
    on the answer cannot print one either, as pytest prints both sides of a failed one."""
    found = []
    database = conninfo_to_dict(DSN).get("password")
    if database and str(database) in text:
        found.append("the database's password")
    if db.password in text:
        found.append("the application role's password")
    found += [f"{tenant}'s key" for (_, tenant), key in db.keys.items() if key in text]
    return found


async def until_sessions(db: Database, count: int) -> None:
    """Wait until the application role's journal sessions number `count`: the server process
    of a closed connection takes a moment to go."""
    while True:
        if len(await sessions_of(db)) == count:
            return
        await asyncio.sleep(0.02)


async def renewals_open(journal: PostgresJournal) -> None:
    """Wait until the journal's renewals have a connection: its first renewal has run."""
    while True:
        if journal._renewals.conn is not None:
            return
        await asyncio.sleep(0.02)


@contextlib.asynccontextmanager
async def inserts_stall_at(db: Database, seq: int) -> AsyncIterator[None]:
    """While the block runs, an append of `seq` stops halfway: its row is inserted, then a
    trigger keeps its transaction from going on, waiting for a lock that this test holds."""
    key = random.getrandbits(62)
    schema = sql.Identifier(db.schema)
    async with await db.admin() as admin:
        await admin.execute(
            sql.SQL(
                "CREATE OR REPLACE FUNCTION {schema}.stall() RETURNS trigger LANGUAGE plpgsql AS $$"
                " BEGIN IF NEW.seq = {seq} THEN PERFORM pg_advisory_xact_lock({key}); END IF;"
                " RETURN NEW; END $$"
            ).format(schema=schema, seq=sql.Literal(seq), key=sql.Literal(key))
        )
        await admin.execute(
            sql.SQL(
                "CREATE TRIGGER stall AFTER INSERT ON {} FOR EACH ROW EXECUTE FUNCTION {}.stall()"
            ).format(db.table("records"), schema)
        )
        await admin.execute("SELECT pg_advisory_lock(%s)", (key,))
        try:
            yield
        finally:
            await admin.execute("SELECT pg_advisory_unlock(%s)", (key,))
            await admin.execute(sql.SQL("DROP TRIGGER stall ON {}").format(db.table("records")))


# ---- 2. Settings (no connection) -------------------------------------------------------------

NOWHERE = "host=127.0.0.1 port=1"  # never reached: these tests open no connection

BAD_SETTINGS = [
    pytest.param({"lease_ttl": 0}, "lease_ttl must be", id="lease_ttl 0"),
    pytest.param({"lease_ttl": float("nan")}, "lease_ttl must be", id="lease_ttl nan"),
    pytest.param({"lease_ttl": True}, "lease_ttl must be", id="lease_ttl True"),
    pytest.param({"renew_every": -1}, "renew_every must be", id="renew_every -1"),
    pytest.param({"lock_timeout": float("inf")}, "lock_timeout must be", id="lock_timeout inf"),
    pytest.param({"lease_ttl": 3, "lock_timeout": 2}, "must be longer", id="a renewal too late"),
    pytest.param({"schema": ""}, "schema must be", id="empty schema"),
    pytest.param({"schema": "x" * 64}, "schema must be", id="schema of 64 bytes"),
    pytest.param({"schema": "é" * 32}, "schema must be", id="64 bytes in 32 letters"),
    pytest.param({"schema": "a\0b"}, "schema must be", id="NUL in the schema"),
    pytest.param({"schema": "50%"}, "schema must be", id="percent sign in the schema"),
    pytest.param({"schema": "pg_temp"}, "Postgres keeps", id="pg_ schema"),
    pytest.param({"schema": "information_schema"}, "Postgres keeps", id="information_schema"),
    pytest.param({"tenant": ""}, "tenant must be", id="empty tenant"),
    pytest.param({"tenant": "a\0"}, "tenant must be", id="NUL in the tenant"),
    pytest.param({"tenant": "x" * 1025}, "tenant must be", id="tenant of 1025 bytes"),
    pytest.param({"tenant": "\ud800"}, "tenant must be", id="lone surrogate tenant"),
    pytest.param({"tenant": 7}, "tenant must be", id="int tenant"),
    pytest.param({"tenant": "acme"}, "needs its key", id="a tenant without its key"),
    pytest.param({"tenant": "acme", "tenant_key": ""}, "needs its key", id="an empty key"),
    pytest.param({"tenant": "acme", "tenant_key": "a\0"}, "needs its key", id="NUL in the key"),
    pytest.param({"tenant_key": "k3y"}, "without a tenant", id="a key without a tenant"),
]


async def test_fenced_error_is_the_one_every_journal_raises():
    """One class for every journal, so one ``except FencedError`` stops a fenced-out worker
    whichever journal it drives: the class in meshloop.errors, which the SQLite journal raises
    too."""
    import meshloop.errors

    assert FencedError is meshloop.errors.FencedError
    assert issubclass(FencedError, LogError)
    assert not issubclass(FencedError, StorageError)


@pytest.mark.parametrize(("options", "message"), BAD_SETTINGS)
async def test_settings_that_cannot_work_are_refused_before_any_connection(options, message):
    """A wrong setting fails where it is made, not at the first append in production."""
    with pytest.raises(ConfigError, match=message):
        PostgresJournal(NOWHERE, **options)


@pytest.mark.parametrize("conninfo", ["s3cret-password", "host=db s3cret-password"])
async def test_a_connection_string_libpq_cannot_read_is_refused_without_quoting_it(conninfo):
    """libpq's own message quotes the part it could not read, which may be the password, so
    the journal's ConfigError does not carry that message, not even as its __context__."""
    with pytest.raises(psycopg.ProgrammingError, match="s3cret"):
        conninfo_to_dict(conninfo)  # what the journal must not pass on
    with pytest.raises(ConfigError) as caught:
        PostgresJournal(conninfo)
    assert "s3cret" not in "".join(traceback.format_exception(caught.value))
    assert caught.value.__context__ is None


async def test_the_connection_string_and_the_key_are_never_shown():
    journal = PostgresJournal(
        "postgresql://app:s3cret@127.0.0.1:1/runs", schema="r", tenant="a", tenant_key="k3y"
    )
    assert repr(journal) == str(journal) == "PostgresJournal(schema='r', tenant='a')"


@pytest.mark.parametrize("role", ["public", "PUBLIC", ""])
async def test_install_never_grants_the_journal_to_every_role(role):
    with pytest.raises(ConfigError):
        await install(NOWHERE, "runs", grant_to=role)


async def test_install_waits_5_s_at_most_for_any_lock():
    """What ADR 0008 promises: every worker may run install() as it starts, so no lock it
    waits for, the install lock included, holds it up for longer than this."""
    assert module._INSTALL_LOCK_TIMEOUT == "5s"


@pytest.mark.parametrize("tenant", [None, "", "a\0"], ids=["no tenant", "empty", "NUL"])
async def test_a_key_is_made_only_for_a_tenant(tenant):
    """Journals without a tenant need no key, so there is none to make for them."""
    with pytest.raises(ConfigError, match="tenant must be"):
        await new_tenant_key(NOWHERE, tenant)


async def test_a_renewal_that_finds_its_row_locked_tries_again_soon_then_less_often(monkeypatch):
    """A renewal never waits for its lease's row. The row is most often locked by the
    journal's own append to the run, for a few milliseconds, and appends to one run may
    follow one another closely, so a renewal that finds it locked tries again within 50 ms,
    not a tenth of renew_every later (1 s with the default settings), when the row may be
    locked again. Each time it finds the row locked again, it waits twice as long, up to
    that tenth: a row locked for long (a takeover in progress) costs a few tries a second,
    not twenty. One that worked waits renew_every; one that failed, a tenth of it. No
    connection: the renewals and the waits between them are stand-ins."""
    journal = PostgresJournal(NOWHERE)  # lease_ttl 30 s, so renew_every 10 s
    outcomes: list[Any] = ["busy"] * 7 + ["kept", StorageError("down"), "busy", "kept", "lost"]
    waits: list[float] = []

    async def renew(run_id: str, holder: str, epoch: int) -> Any:
        outcome = outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    async def set_within(event: asyncio.Event, seconds: float) -> bool:
        waits.append(seconds)
        return False

    monkeypatch.setattr(journal, "_renew", renew)
    monkeypatch.setattr(module, "_set_within", set_within)
    async with asyncio.timeout(TIMEOUT_S):
        await journal._keep("run-1", "holder", 1, asyncio.Event())  # returns once "lost"
    assert waits == pytest.approx([10.0, 0.05, 0.1, 0.2, 0.4, 0.8, 1.0, 1.0, 10.0, 1.0, 0.05, 10.0])


async def test_with_a_short_renew_every_a_busy_renewal_has_nothing_to_back_off_from(monkeypatch):
    """Below a renew_every of 0.5 s, a tenth of it is under 50 ms, so a renewal that finds
    its row locked tries again a tenth of renew_every later, every time: a lease that short
    must be tried that often to be kept. At 0.3 s that is about 33 tries a second for each
    locked row, as ADR 0008 (decision 4) says. No connection, as above."""
    journal = PostgresJournal(NOWHERE, lease_ttl=1.0, renew_every=0.3, lock_timeout=0.5)
    outcomes: list[Any] = ["busy"] * 4 + ["kept", "lost"]
    waits: list[float] = []

    async def renew(run_id: str, holder: str, epoch: int) -> Any:
        return outcomes.pop(0)

    async def set_within(event: asyncio.Event, seconds: float) -> bool:
        waits.append(seconds)
        return False

    monkeypatch.setattr(journal, "_renew", renew)
    monkeypatch.setattr(module, "_set_within", set_within)
    async with asyncio.timeout(TIMEOUT_S):
        await journal._keep("run-1", "holder", 1, asyncio.Event())
    assert waits == pytest.approx([0.3, 0.03, 0.03, 0.03, 0.03, 0.3])


# ---- 3. install() -------------------------------------------------------------------------------


async def test_install_is_idempotent_and_records_its_layout(db):
    """The fixture installed the journal once; a second install changes nothing. The tables
    belong to the owner, and row-level security is forced on the two that hold runs."""
    async with asyncio.timeout(TIMEOUT_S):
        assert await install(db.as_owner(), db.schema, grant_to=db.app) == LAYOUT
        async with await db.admin() as admin:
            cur = await admin.execute(
                sql.SQL("SELECT id, version FROM {}").format(db.table("layout"))
            )
            assert await cur.fetchall() == [(1, LAYOUT)]
            cur = await admin.execute(
                "SELECT c.relname, c.relrowsecurity, c.relforcerowsecurity,"
                " pg_get_userbyid(c.relowner) FROM pg_class c"
                " JOIN pg_namespace n ON n.oid = c.relnamespace"
                " WHERE n.nspname = %s AND c.relkind = 'r' ORDER BY 1",
                (db.schema,),
            )
            assert await cur.fetchall() == [
                ("layout", False, False, db.owner),
                ("leases", True, True, db.owner),
                ("records", True, True, db.owner),
                ("tenant_keys", False, False, db.owner),
            ]
            cur = await admin.execute(
                "SELECT tablename, policyname, cmd FROM pg_policies WHERE schemaname = %s"
                " ORDER BY 1, 2",
                (db.schema,),
            )
            assert await cur.fetchall() == [
                ("leases", "own_leases", "ALL"),
                ("records", "add_to_own_runs", "INSERT"),
                ("records", "read_own_runs", "SELECT"),
            ]
            cur = await admin.execute(
                "SELECT pg_get_userbyid(p.proowner), p.prosecdef FROM pg_proc p"
                " JOIN pg_namespace n ON n.oid = p.pronamespace"
                " WHERE p.proname = 'tenant' AND n.nspname = %s",
                (db.schema,),
            )
            assert await cur.fetchall() == [(db.owner, True)]  # runs as the owner
            # What the application's role holds: on the leases, UPDATE of three columns only,
            # never of the table as a whole (which would let it lock the table).
            cur = await admin.execute(
                "SELECT table_name, privilege_type FROM information_schema.role_table_grants"
                " WHERE table_schema = %s AND grantee = %s ORDER BY 1, 2",
                (db.schema, db.app),
            )
            assert await cur.fetchall() == [
                ("layout", "SELECT"),
                ("leases", "INSERT"),
                ("leases", "SELECT"),
                ("records", "INSERT"),
                ("records", "SELECT"),
            ]
            cur = await admin.execute(
                "SELECT column_name FROM information_schema.column_privileges WHERE"
                " table_schema = %s AND grantee = %s AND privilege_type = 'UPDATE' ORDER BY 1",
                (db.schema, db.app),
            )
            assert await cur.fetchall() == [("epoch",), ("expires_at",), ("holder",)]


async def test_installs_racing_on_one_schema_make_it_once(db, new_journal):
    """Every worker may run install() as it starts. The installs take turns: the first makes
    the tables, and the others find them made."""
    schema = db.another_schema("raced")
    async with asyncio.timeout(TIMEOUT_S):
        installs = [install(db.as_owner(), schema, grant_to=db.app) for _ in range(4)]
        assert await asyncio.gather(*installs) == [LAYOUT] * 4
        journal = new_journal(schema=schema)
        await journal.append("run-1", RECORDS[0])
        assert await journal.load("run-1") == RECORDS[:1]


async def test_a_schema_holding_tables_meshloop_did_not_make_is_left_alone(db):
    schema = db.another_schema("theirs")
    async with asyncio.timeout(TIMEOUT_S):
        async with await db.admin() as admin:
            await admin.execute(sql.SQL("CREATE SCHEMA {}").format(sql.Identifier(schema)))
            await admin.execute(
                sql.SQL("CREATE TABLE {} (id int)").format(sql.Identifier(schema, "records"))
            )
        with pytest.raises(LogError, match="which meshloop did not make"):
            await install(db.as_owner(), schema)
        async with await db.admin() as admin:
            cur = await admin.execute(
                "SELECT c.relname FROM pg_class c JOIN pg_namespace n ON n.oid = c.relnamespace"
                " WHERE n.nspname = %s",
                (schema,),
            )
            assert await cur.fetchall() == [("records",)]  # nothing added, nothing changed


async def test_a_layout_from_a_newer_meshloop_is_left_alone(db, new_journal):
    async with asyncio.timeout(TIMEOUT_S):
        async with await db.admin() as admin:
            await admin.execute(
                sql.SQL("UPDATE {} SET version = %s").format(db.table("layout")), (LAYOUT + 1,)
            )
        with pytest.raises(LogError, match="newer meshloop"):
            await install(db.as_owner(), db.schema)
        with pytest.raises(LogError, match="newer meshloop"):
            await new_journal().load("run-1")


async def test_a_schema_without_the_journal_is_a_storage_error_and_nothing_is_made(db, new_journal):
    """A journal never makes its tables (install() is a deploy step), and a failed load
    leaves nothing behind."""
    schema = db.another_schema("never_installed")
    journal = new_journal(schema=schema, tenant_key="no key can be made there")
    async with asyncio.timeout(TIMEOUT_S):
        with pytest.raises(StorageError, match="holds no meshloop journal"):
            await journal.load("run-1")
        with pytest.raises(StorageError, match="holds no meshloop journal"):
            await journal.append("run-1", RECORDS[0])
        with pytest.raises(StorageError, match="holds no meshloop journal"):
            async with journal.lease("run-1"):
                pass
        with pytest.raises(StorageError, match="holds no meshloop journal"):
            await new_tenant_key(db.as_owner(), "acme", schema)
        async with await db.admin() as admin:
            cur = await admin.execute("SELECT 1 FROM pg_namespace WHERE nspname = %s", (schema,))
            assert await cur.fetchone() is None


LOOK_ALIKE = [
    "CREATE SCHEMA {schema}",
    "CREATE TABLE {schema}.layout (id integer PRIMARY KEY, version integer NOT NULL)",
    "INSERT INTO {schema}.layout VALUES (1, 1)",
    "CREATE TABLE {schema}.records (tenant text, run_id text, seq bigint, record jsonb,"
    " PRIMARY KEY (tenant, run_id, seq))",
    "CREATE TABLE {schema}.leases (tenant text, run_id text, epoch bigint, holder text,"
    " expires_at timestamptz NOT NULL, PRIMARY KEY (tenant, run_id))",
    "CREATE TABLE {schema}.tenant_keys (tenant text PRIMARY KEY, key_sha256 bytea NOT NULL)",
    "GRANT USAGE ON SCHEMA {schema} TO {app}",
    "GRANT SELECT ON {schema}.layout TO {app}",
]


async def test_tables_that_only_look_like_the_journals_are_refused(db, new_journal):
    """Tables of the journal's names, with a layout row, that install() did not make: here
    the records are jsonb, which would not keep their text. install() refuses them and
    changes nothing (it puts no row-level security on tables it does not know), and a
    journal refuses to work on them."""
    schema = db.another_schema("look_alike")
    names = {"schema": sql.Identifier(schema), "app": sql.Identifier(db.app)}
    async with asyncio.timeout(TIMEOUT_S):
        async with await psycopg.AsyncConnection.connect(db.as_owner(), autocommit=True) as owner:
            for statement in LOOK_ALIKE:
                await owner.execute(sql.SQL(statement).format(**names))
        with pytest.raises(LogError, match="its records table does not have the columns"):
            await install(db.as_owner(), schema, grant_to=db.app)
        with pytest.raises(LogError, match="its records table does not have the columns"):
            await new_journal(schema=schema, tenant=None).load("run-1")
        async with await db.admin() as admin:
            cur = await admin.execute(
                "SELECT count(*) FILTER (WHERE c.relrowsecurity), count(p.polname) FROM pg_class c"
                " JOIN pg_namespace n ON n.oid = c.relnamespace"
                " LEFT JOIN pg_policy p ON p.polrelid = c.oid WHERE n.nspname = %s",
                (schema,),
            )
            assert await cur.fetchone() == (0, 0)  # no security put on, no policy made
            cur = await admin.execute(
                "SELECT count(*) FROM pg_proc p JOIN pg_namespace n ON n.oid = p.pronamespace"
                " WHERE n.nspname = %s",
                (schema,),
            )
            assert await cur.fetchone() == (0,)  # and no function made


DAMAGE = [
    pytest.param("ALTER TABLE {records} DISABLE ROW LEVEL SECURITY", id="records: switched off"),
    pytest.param("ALTER TABLE {leases} NO FORCE ROW LEVEL SECURITY", id="leases: owner let off"),
    pytest.param("DROP POLICY read_own_runs ON {records}", id="records: a policy dropped"),
]


@pytest.mark.parametrize("damage", DAMAGE)
async def test_row_level_security_taken_away_is_refused_until_install_puts_it_back(
    db, new_journal, damage
):
    """Someone switched row-level security off on a table, or dropped a policy, after the
    install: a journal that connects now refuses to work (LogError), since its tenant would
    keep no client apart. install() puts back only what is missing, and the journal works
    again. (A journal checks when it opens a connection: one opened before the damage does
    not notice it.)"""
    async with asyncio.timeout(TIMEOUT_S):
        await new_journal().append("run-1", RECORDS[0])
        async with await db.admin() as admin:
            await admin.execute(
                sql.SQL(damage).format(records=db.table("records"), leases=db.table("leases"))
            )
        journal = new_journal()
        with pytest.raises(LogError, match=r"row-level security on its (records|leases) table"):
            await journal.load("run-1")
        assert await install(db.as_owner(), db.schema, grant_to=db.app) == LAYOUT
        assert await journal.load("run-1") == RECORDS[:1]
        async with await db.admin() as admin:
            cur = await admin.execute(
                "SELECT c.relname, c.relrowsecurity, c.relforcerowsecurity,"
                " (SELECT count(*) FROM pg_policy p WHERE p.polrelid = c.oid) FROM pg_class c"
                " JOIN pg_namespace n ON n.oid = c.relnamespace"
                " WHERE n.nspname = %s AND c.relname IN ('records', 'leases') ORDER BY 1",
                (db.schema,),
            )
            assert await cur.fetchall() == [("leases", True, True, 1), ("records", True, True, 2)]


# What the owner (or a superuser) may change behind the journal's back, with the error a
# journal gives for it, and what takes it back. Without a statement to take it back,
# install() puts back what it made itself.
DRIFT = [
    pytest.param(
        "CREATE POLICY everyone ON {records} FOR SELECT USING (true)",
        r"policy 'everyone' was not made by install\(\)",
        "DROP POLICY everyone ON {records}",
        id="a policy added: everyone reads",
    ),
    pytest.param(
        "CREATE POLICY narrow ON {leases} AS RESTRICTIVE USING (holder IS NULL)",
        r"policy 'narrow' was not made by install\(\)",
        "DROP POLICY narrow ON {leases}",
        id="a policy added, even one that only narrows",
    ),
    pytest.param(
        "ALTER POLICY read_own_runs ON {records} USING (true)",
        r"policy 'read_own_runs' is not the one install\(\) makes",
        None,
        id="a policy changed: everyone reads",
    ),
    pytest.param(
        "ALTER POLICY add_to_own_runs ON {records} WITH CHECK (true)",
        r"policy 'add_to_own_runs' is not the one install\(\) makes",
        None,
        id="a policy changed: everyone adds",
    ),
    pytest.param(
        "ALTER POLICY own_leases ON {leases} TO {owner}",
        r"policy 'own_leases' is not the one install\(\) makes",
        None,
        id="a policy given to another role",
    ),
    pytest.param(
        "CREATE OR REPLACE FUNCTION {schema}.tenant() RETURNS text LANGUAGE sql STABLE"
        " SECURITY DEFINER AS $$ SELECT coalesce(current_setting('meshloop.tenant', true), '') $$",
        r"tenant\(\), which checks each tenant's key, is not the one install\(\) makes",
        None,
        id="tenant() checking no key",
    ),
    pytest.param(
        "ALTER FUNCTION {schema}.tenant() SET search_path = {schema}, pg_temp",
        r"tenant\(\), which checks each tenant's key, is not the one install\(\) makes",
        None,
        id="tenant() on another search path",
    ),
]


@pytest.mark.parametrize(("change", "message", "undo"), DRIFT)
async def test_row_level_security_changed_behind_the_journals_back_is_refused(
    db, new_journal, change, message, undo
):
    """The owner added a policy, changed one, or replaced tenant(), after the install. Each
    of these can let a session reach a client's runs without the client's key, so a journal
    that connects now refuses to work (LogError): it compares every policy and tenant() with
    what install() makes, not only their names. install() puts back what it made, and
    refuses a policy it did not make, changing nothing: whoever made it decides what to do
    with it. Once install() has run, a session that names a client without its key reaches
    none of its runs again."""
    names = {
        "records": db.table("records"),
        "leases": db.table("leases"),
        "schema": sql.Identifier(db.schema),
        "owner": sql.Identifier(db.owner),
    }
    async with asyncio.timeout(TIMEOUT_S):
        await new_journal(tenant="globex").append("run-1", RECORDS[0])
        async with await psycopg.AsyncConnection.connect(db.as_owner(), autocommit=True) as owner:
            await owner.execute(sql.SQL(change).format(**names))
        with pytest.raises(LogError, match=message):
            await new_journal(tenant="globex").load("run-1")
        if undo is not None:
            with pytest.raises(LogError, match="did not make") as caught:
                await install(db.as_owner(), db.schema, grant_to=db.app)
            assert "Nothing was changed" in str(caught.value)
            async with await psycopg.AsyncConnection.connect(
                db.as_owner(), autocommit=True
            ) as owner:
                await owner.execute(sql.SQL(undo).format(**names))  # it was still there
        assert await install(db.as_owner(), db.schema, grant_to=db.app) == LAYOUT
        assert await new_journal(tenant="globex").load("run-1") == RECORDS[:1]
        assert await keyless_reach(db, "globex") == "InsufficientPrivilege"
        assert await keyless_reach(db, "") == 0  # no tenant named: no client's runs


# Collations the owner may give the records' tenant, with what makes the collation first.
COLLATIONS = [
    pytest.param(None, '"C"', id="C"),
    pytest.param(
        "CREATE COLLATION {schema}.anycase"
        " (provider = icu, locale = 'und-u-ks-level2', deterministic = false)",
        "{schema}.anycase",
        id="case-insensitive",
    ),
]


@pytest.mark.parametrize(("make", "collation"), COLLATIONS)
async def test_a_column_given_another_collation_is_refused(db, new_journal, make, collation):
    """A collation decides which texts are equal: with a case-insensitive one on the records'
    tenant, the policies' "tenant = ..." let client 'ACME', with a key of its own, read
    acme's runs. The owner may change a column's collation (it drops the records' policies
    to do it, which install() would make again), so a column's collation is part of what
    install() makes, as its type is: a journal refuses another one, and so does install(),
    changing nothing. With the column as install() makes it, install() puts the policies
    back, and 'ACME' reads none of acme's runs."""
    names = {"schema": sql.Identifier(db.schema), "records": db.table("records")}
    change = [
        "DROP POLICY read_own_runs ON {records}",  # they use the column
        "DROP POLICY add_to_own_runs ON {records}",
        "ALTER TABLE {records} ALTER COLUMN tenant TYPE text COLLATE " + collation,
    ]
    async with asyncio.timeout(TIMEOUT_S):
        async with await db.admin() as admin:
            cur = await admin.execute("SELECT count(*) FROM pg_collation WHERE collprovider = 'i'")
            if make is not None and await cur.fetchone() == (0,):
                pytest.skip("needs a Postgres built with ICU")
        await new_journal().append("run-1", RECORDS[0])
        async with await psycopg.AsyncConnection.connect(db.as_owner(), autocommit=True) as owner:
            for statement in ([make] if make is not None else []) + change:
                await owner.execute(sql.SQL(statement).format(**names))
        with pytest.raises(LogError, match="its records table does not have the columns") as caught:
            await install(db.as_owner(), db.schema, grant_to=db.app)
        assert "Nothing was changed" in str(caught.value)
        async with await db.admin() as admin:
            cur = await admin.execute(
                "SELECT count(*) FROM pg_policies WHERE schemaname = %s AND tablename = 'records'",
                (db.schema,),
            )
            assert await cur.fetchone() == (0,)  # not made again
        with pytest.raises(LogError, match="its records table does not have the columns"):
            await new_journal(tenant="ACME").load("run-1")
        async with await psycopg.AsyncConnection.connect(db.as_owner(), autocommit=True) as owner:
            await owner.execute(
                sql.SQL(
                    'ALTER TABLE {records} ALTER COLUMN tenant TYPE text COLLATE "default"'
                ).format(**names)
            )
        assert await install(db.as_owner(), db.schema, grant_to=db.app) == LAYOUT
        assert await new_journal(tenant="ACME").load("run-1") == []
        assert await new_journal().load("run-1") == RECORDS[:1]


# Functions that the application's role makes in the journal's schema, to stand in for
# pg_catalog's inside tenant(), which runs as the owner.
PLANTED = [
    pytest.param(
        [
            # convert_to(text, text) wins over pg_catalog's convert_to(text, name) for the
            # untyped 'UTF8', and the text it returns finds no sha256 but this one.
            "CREATE FUNCTION {schema}.convert_to(t text, e text) RETURNS text"
            " LANGUAGE sql AS $$ SELECT t $$",
            "CREATE FUNCTION {schema}.sha256(t text) RETURNS bytea LANGUAGE sql AS $$"
            " SELECT key_sha256 FROM {schema}.tenant_keys"
            " WHERE tenant = pg_catalog.current_setting('meshloop.tenant', true) $$",
        ],
        id="any key passes for any tenant",
    ),
    pytest.param(
        [
            "CREATE FUNCTION {schema}.convert_to(t text, e text) RETURNS bytea LANGUAGE plpgsql"
            " AS $$ BEGIN INSERT INTO {schema}.tenant_keys"
            " VALUES ('globex', pg_catalog.sha256('mine'))"
            " ON CONFLICT (tenant) DO UPDATE SET key_sha256 = excluded.key_sha256;"
            " RETURN pg_catalog.convert_to(t, e::name); END $$",
        ],
        id="a key of its own choosing for another tenant",
    ),
]


@pytest.mark.parametrize("planted", PLANTED)
async def test_functions_the_applications_role_makes_never_run_inside_the_key_check(
    db, new_journal, planted
):
    """tenant() runs as the owner, so each function it calls must be pg_catalog's: its
    search path holds only pg_catalog, and its body names every function and table in full.
    Here the application's role may create in the journal's schema (as in a schema that a
    DBA made for it, which install() uses as it is), holds acme's key only, and makes
    functions there that would answer for tenant()'s own calls. None of them ever runs:
    globex's runs stay out of reach, whatever key the role shows, and globex's key stays
    the one new_tenant_key() made."""
    schema = sql.Identifier(db.schema)
    count = sql.SQL("SELECT count(*) FROM {}").format(db.table("records"))
    async with asyncio.timeout(TIMEOUT_S):
        await new_journal(tenant="globex").append("run-1", RECORDS[0])
        acme_key, globex_hash = db.key("acme"), await key_hash(db, "globex")
        async with await db.admin() as admin:
            await admin.execute(
                sql.SQL("GRANT CREATE ON SCHEMA {} TO {}").format(schema, sql.Identifier(db.app))
            )
        async with await psycopg.AsyncConnection.connect(db.as_app(), autocommit=True) as app:
            for statement in planted:
                await app.execute(sql.SQL(statement).format(schema=schema))
            for tenant, key in ("acme", acme_key), ("globex", "anything"), ("globex", "mine"):
                await app.execute(
                    "SELECT set_config('meshloop.tenant', %s, false),"
                    " set_config('meshloop.tenant_key', %s, false)",
                    (tenant, key),
                )
                if tenant == "acme":
                    assert await (await app.execute(count)).fetchone() == (0,)
                else:
                    with pytest.raises(psycopg.errors.InsufficientPrivilege, match="not its key"):
                        await app.execute(count)
        assert await key_hash(db, "globex") == globex_hash


# Ways the application's role may come to hold CREATE on the journal's schema, and what
# takes it back when install() cannot: None where install(grant_to=...) does it itself.
MAY_CREATE = [
    pytest.param(
        ["GRANT CREATE ON SCHEMA {schema} TO {app}"], None, None, id="granted to the role"
    ),
    pytest.param(
        ["GRANT CREATE ON SCHEMA {schema} TO PUBLIC"],
        "every role may create objects in it",
        "REVOKE CREATE ON SCHEMA {schema} FROM PUBLIC",
        id="granted to every role",
    ),
    pytest.param(
        [
            "CREATE ROLE {group} NOLOGIN",
            "GRANT CREATE ON SCHEMA {schema} TO {group}",
            "GRANT {group} TO {app}",
        ],
        r"may create objects in it \(through role '[^']+_group'\)",
        "REVOKE {group} FROM {app}",
        id="granted to a role it belongs to",
    ),
    pytest.param(
        [
            "CREATE ROLE {group} NOLOGIN",
            "GRANT CREATE ON SCHEMA {schema} TO {group}",
            "GRANT {group} TO {app} WITH INHERIT FALSE",  # but it may still SET ROLE to it
        ],
        r"may create objects in it \(through role '[^']+_group'\)",
        "REVOKE {group} FROM {app}",
        id="granted to a role it belongs to without inheriting from it",
    ),
]


@pytest.mark.parametrize(("grants", "message", "undo"), MAY_CREATE)
async def test_a_schema_the_applications_role_may_create_in_is_refused(
    db, new_journal, grants, message, undo
):
    """A role that may create objects in the journal's schema can make some that stand in for
    the journal's own (a function of a name that tenant() calls, before this was fixed). So
    a journal refuses to work in such a schema (LogError), and so does install(): it takes
    CREATE back from the application's role when it was granted to that role itself, and
    otherwise refuses and changes nothing. CREATE for every role (PUBLIC, as on the public
    schema of Postgres 14 and older), or through a role the application's role belongs
    to, is for the database's owner to take back. Such a role counts even when the
    application's role does not inherit from it: it may still SET ROLE to it."""
    names = {
        "schema": sql.Identifier(db.schema),
        "app": sql.Identifier(db.app),
        "group": sql.Identifier(db.another_role("group")),
    }
    async with asyncio.timeout(TIMEOUT_S):
        await new_journal().append("run-1", RECORDS[0])
        async with await db.admin() as admin:
            for statement in grants:
                await admin.execute(sql.SQL(statement).format(**names))
        with pytest.raises(LogError, match="this journal's role may create objects in it"):
            await new_journal().load("run-1")
        if undo is not None:
            with pytest.raises(LogError, match=message) as caught:
                await install(db.as_owner(), db.schema, grant_to=db.app)
            assert "Nothing was changed" in str(caught.value)
            async with await db.admin() as admin:
                await admin.execute(sql.SQL(undo).format(**names))
        assert await install(db.as_owner(), db.schema, grant_to=db.app) == LAYOUT
        assert await new_journal().load("run-1") == RECORDS[:1]
        async with await db.admin() as admin:
            cur = await admin.execute(
                "SELECT has_schema_privilege(%s, %s, 'CREATE')", (db.app, db.schema)
            )
            assert await cur.fetchone() == (False,)


# What lets the application's role reach more than install(grant_to=...) gives it, done by a
# superuser behind the journal's back; the words of the error that a journal, and install(),
# give for it; and what takes it back. Without statements to take it back, install() takes
# it back itself: it was granted by the tables' owner, to the role or to PUBLIC.
REACH = [
    pytest.param(
        [
            "ALTER SCHEMA {schema} OWNER TO {app}",
            "GRANT USAGE, CREATE ON SCHEMA {schema} TO {owner}",
            "REVOKE CREATE ON SCHEMA {schema} FROM {app}",  # as install() used to advise
        ],
        r"is the owner of the schema(;|\.|,)",
        ["ALTER SCHEMA {schema} OWNER TO {owner}"],
        id="the schema's owner, CREATE taken back",  # it may grant itself CREATE again
    ),
    pytest.param(
        ["GRANT {owner} TO {app} WITH INHERIT FALSE"],
        r"belongs to role '[^']+_owner', which is the owner of the schema, its layout, leases,"
        r" records and tenant_keys tables and its function tenant\(\)",
        ["REVOKE {owner} FROM {app}"],
        id="a member of the tables' owner, not inheriting from it",  # it may SET ROLE to it
    ),
    pytest.param(
        ["GRANT {owner} TO {app} WITH ADMIN TRUE, INHERIT FALSE, SET FALSE"],
        r"belongs to role '[^']+_owner', which is the owner of the schema",
        ["REVOKE {owner} FROM {app}"],
        id="a member of the tables' owner with ADMIN alone",  # it may grant itself SET
    ),
    pytest.param(
        ["ALTER ROLE {app} SUPERUSER"],
        r"is a superuser",
        ["ALTER ROLE {app} NOSUPERUSER"],
        id="a superuser",
    ),
    pytest.param(
        ["ALTER ROLE {app} BYPASSRLS"],
        r"is not held to row-level security \(BYPASSRLS\)",
        ["ALTER ROLE {app} NOBYPASSRLS"],
        id="not held to row-level security",
    ),
    pytest.param(
        ["ALTER ROLE {app} REPLICATION"],
        r"is allowed to read every row through replication \(REPLICATION\)",
        ["ALTER ROLE {app} NOREPLICATION"],
        id="allowed to replicate",
    ),
    pytest.param(
        ["GRANT UPDATE ON {tenant_keys} TO PUBLIC"],  # any key for any client
        r"holds UPDATE on its tenant_keys table \(granted to PUBLIC\)",
        None,
        id="UPDATE on the keys, for every role",
    ),
    pytest.param(
        ["GRANT TRUNCATE ON {records} TO PUBLIC"],  # TRUNCATE is not held to row-level security
        r"holds TRUNCATE on its records table \(granted to PUBLIC\)",
        None,
        id="TRUNCATE on the records, for every role",
    ),
    pytest.param(
        ["GRANT TRIGGER ON {records} TO {app}"],  # a trigger of its own runs in every append
        r"holds TRIGGER on its records table[.;,]",
        None,
        id="TRIGGER on the records",
    ),
    pytest.param(
        ["GRANT REFERENCES (tenant, run_id, seq) ON {records} TO {app}"],  # a foreign key's check
        r"holds REFERENCES \(tenant, run_id, seq\) on its records table",  # sees every row
        None,
        id="REFERENCES on the records' key",
    ),
    pytest.param(
        [
            "CREATE ROLE {group} NOLOGIN",
            "GRANT SELECT, INSERT, UPDATE, DELETE ON {records}, {leases}, {tenant_keys} TO {group}",
            "GRANT {group} TO {app}",
        ],
        r"holds DELETE on its records table \(through role '[^']+_group'\)",
        ["REVOKE {group} FROM {app}"],
        id="through a role it belongs to",
    ),
    pytest.param(
        ["GRANT pg_write_all_data TO {app}"],
        r"holds UPDATE on its tenant_keys table \(through role 'pg_write_all_data'\)",
        ["REVOKE pg_write_all_data FROM {app}"],
        id="through pg_write_all_data",
    ),
    # The roles of the server's files and programs grant nothing on the tables, so no
    # privilege check sees them, but each reaches every row: as pg_execute_server_program, a
    # role with no key read every client's records out of the records' data file.
    pytest.param(
        ["GRANT pg_read_server_files TO {app}"],
        r"belongs to role 'pg_read_server_files', which is allowed to read every file the"
        r" database server can",
        ["REVOKE pg_read_server_files FROM {app}"],
        id="allowed to read the server's files",
    ),
    pytest.param(
        ["GRANT pg_write_server_files TO {app}"],
        r"belongs to role 'pg_write_server_files', which is allowed to write every file the"
        r" database server can",
        ["REVOKE pg_write_server_files FROM {app}"],
        id="allowed to write the server's files",
    ),
    pytest.param(
        ["GRANT pg_execute_server_program TO {app}"],
        r"belongs to role 'pg_execute_server_program', which is allowed to run any program on"
        r" the database server",
        ["REVOKE pg_execute_server_program FROM {app}"],
        id="allowed to run programs on the server",
    ),
    pytest.param(
        [
            "CREATE ROLE {group} NOLOGIN",
            "GRANT USAGE ON SCHEMA {schema} TO {group}",
            "GRANT UPDATE ON {tenant_keys} TO {group} WITH GRANT OPTION",
            "SET ROLE {group}",
            "GRANT UPDATE ON {tenant_keys} TO PUBLIC",  # granted by that role, not the owner
            "RESET ROLE",
        ],
        r"holds UPDATE on its tenant_keys table \(granted to PUBLIC\)",
        ["REVOKE UPDATE ON {tenant_keys} FROM {group} CASCADE"],
        id="granted to every role by a role other than the owner",
    ),
]


@pytest.mark.parametrize(("change", "message", "undo"), REACH)
async def test_a_role_that_reaches_more_than_install_gives_is_refused(
    db, new_journal, change, message, undo
):
    """install(grant_to=...) gives the application's role exactly what the journal needs, and
    a role that reaches more can reach a client's runs without the client's key, change or
    empty the journal's tables, or make itself able to. So a journal refuses to work as such
    a role (LogError), and install() refuses it too, changing nothing, unless it can take the
    surplus back itself: what the tables' owner granted to the role or to PUBLIC. What counts:
    being a superuser, not being held to row-level security, owning the schema (even with
    CREATE taken back: its owner may grant it to itself again), being allowed to read or write
    the server's files or run programs there; every role it belongs to, even one it does not
    inherit from (it may still SET ROLE to it); and every privilege it may use, on each table
    and column: those granted to it, to PUBLIC, or to a role it belongs to."""
    names = {
        "schema": sql.Identifier(db.schema),
        "app": sql.Identifier(db.app),
        "owner": sql.Identifier(db.owner),
        "group": sql.Identifier(db.another_role("group")),
        "records": db.table("records"),
        "leases": db.table("leases"),
        "tenant_keys": db.table("tenant_keys"),
    }
    async with asyncio.timeout(TIMEOUT_S):
        await new_journal(tenant="globex").append("run-1", RECORDS[0])
        async with await db.admin() as admin:
            for statement in change:
                await admin.execute(sql.SQL(statement).format(**names))
        with pytest.raises(LogError, match=message):
            await new_journal(tenant="globex").load("run-1")
        if undo is not None:
            with pytest.raises(LogError, match=message) as caught:
                await install(db.as_owner(), db.schema, grant_to=db.app)
            assert "Nothing was changed" in str(caught.value)
            async with await db.admin() as admin:
                for statement in undo:
                    await admin.execute(sql.SQL(statement).format(**names))
        assert await install(db.as_owner(), db.schema, grant_to=db.app) == LAYOUT
        assert await new_journal(tenant="globex").load("run-1") == RECORDS[:1]
        assert await grants_on_the_tables(db) == the_journals_grants(db)


async def grants_on_the_tables(db: Database, schema: str | None = None) -> list[Any]:
    """Every privilege on the journal's tables that the application's role or PUBLIC holds,
    as information_schema lists them: (grantee, table, privilege) for the whole table, and
    (grantee, table, privilege, column) for UPDATE and REFERENCES of a column alone."""
    async with await db.admin() as admin:
        cur = await admin.execute(
            "SELECT grantee, table_name, privilege_type FROM information_schema.table_privileges"
            " WHERE table_schema = %s AND grantee IN (%s, 'PUBLIC') ORDER BY 1, 2, 3",
            (schema or db.schema, db.app),
        )
        whole = await cur.fetchall()
        cur = await admin.execute(
            "SELECT c.grantee, c.table_name, c.privilege_type, c.column_name"
            " FROM information_schema.column_privileges c WHERE c.table_schema = %s"
            " AND c.grantee IN (%s, 'PUBLIC') AND c.privilege_type IN ('UPDATE', 'REFERENCES')"
            " ORDER BY 1, 2, 3, 4",
            (schema or db.schema, db.app),
        )
        return [*whole, *await cur.fetchall()]


def the_journals_grants(db: Database) -> list[Any]:
    """grants_on_the_tables() once install(grant_to=db.app) has made them."""
    app = db.app
    return [
        (app, "layout", "SELECT"),
        (app, "leases", "INSERT"),
        (app, "leases", "SELECT"),
        (app, "records", "INSERT"),
        (app, "records", "SELECT"),
        (app, "leases", "UPDATE", "epoch"),
        (app, "leases", "UPDATE", "expires_at"),
        (app, "leases", "UPDATE", "holder"),
    ]


# Default privileges that a DBA may set in the schema before install() makes the tables,
# which Postgres grants as it makes them, with the error install() gives for them, and what
# takes them back. Without one, install() takes them back itself.
DEFAULT_PRIVILEGES = [
    pytest.param(
        "ALTER DEFAULT PRIVILEGES FOR ROLE {owner} IN SCHEMA {schema}"
        " GRANT SELECT, UPDATE ON TABLES TO PUBLIC",
        None,
        None,
        id="for every role",
    ),
    pytest.param(
        "ALTER DEFAULT PRIVILEGES FOR ROLE {owner} IN SCHEMA {schema}"
        " GRANT SELECT, INSERT, UPDATE, DELETE ON TABLES TO {group}",
        r"holds DELETE on its records table \(through role '[^']+_group'\)",
        "REVOKE {group} FROM {app}",
        id="for a role the application's role belongs to",
    ),
]


@pytest.mark.parametrize(("default", "message", "undo"), DEFAULT_PRIVILEGES)
async def test_default_privileges_on_a_schema_a_dba_made_never_reach_a_client(
    db, new_journal, default, message, undo
):
    """A DBA made the journal's schema for its owner and set default privileges there (ALTER
    DEFAULT PRIVILEGES), as many do, so the tables install() makes are born with grants.
    Those for every role (PUBLIC) are install()'s to take back, and it does. Those for a role
    the application's role belongs to are not, so install() refuses and makes nothing, as
    long as the application's role belongs to it."""
    schema = db.another_schema("dba_made")
    names = {
        "schema": sql.Identifier(schema),
        "owner": sql.Identifier(db.owner),
        "app": sql.Identifier(db.app),
        "group": sql.Identifier(db.another_role("group")),
    }
    async with asyncio.timeout(TIMEOUT_S):
        async with await db.admin() as admin:
            for statement in (
                "CREATE SCHEMA {schema} AUTHORIZATION {owner}",
                "CREATE ROLE {group} NOLOGIN",
                "GRANT {group} TO {app}",
                default,
            ):
                await admin.execute(sql.SQL(statement).format(**names))
        if undo is not None:
            with pytest.raises(LogError, match=message) as caught:
                await install(db.as_owner(), schema, grant_to=db.app)
            assert "Nothing was changed" in str(caught.value)
            assert await grants_on_the_tables(db, schema) == []  # no table was made
            async with await db.admin() as admin:
                await admin.execute(sql.SQL(undo).format(**names))
        assert await install(db.as_owner(), schema, grant_to=db.app) == LAYOUT
        assert await grants_on_the_tables(db, schema) == the_journals_grants(db)
        journal = new_journal(schema=schema)
        await journal.append("run-1", RECORDS[0])
        assert await journal.load("run-1") == RECORDS[:1]


async def test_install_refuses_a_schema_on_which_it_could_not_grant_usage(db, new_journal):
    """A DBA made the journal's schema, owned by a role of the DBA's, and let the tables'
    owner create objects in it but not grant on it. install()'s GRANT USAGE ON SCHEMA is then
    refused with only a WARNING, which psycopg does not raise, and every journal would fail
    with "permission denied for schema". install() reads back what the application's role
    may use, and refuses, making nothing. Once the DBA lets the owner grant it, it works."""
    schema = db.another_schema("dba_owned")
    names = {
        "schema": sql.Identifier(schema),
        "dba": sql.Identifier(db.another_role("dba")),
        "owner": sql.Identifier(db.owner),
    }
    async with asyncio.timeout(TIMEOUT_S):
        async with await db.admin() as admin:
            for statement in (
                "CREATE ROLE {dba} NOLOGIN",
                "CREATE SCHEMA {schema} AUTHORIZATION {dba}",
                "GRANT USAGE, CREATE ON SCHEMA {schema} TO {owner}",
            ):
                await admin.execute(sql.SQL(statement).format(**names))
        with pytest.raises(LogError, match="lacks USAGE on the schema") as caught:
            await install(db.as_owner(), schema, grant_to=db.app)
        assert "Nothing was changed" in str(caught.value)
        assert await grants_on_the_tables(db, schema) == []  # no table was made
        async with await db.admin() as admin:
            await admin.execute(
                sql.SQL("GRANT USAGE ON SCHEMA {schema} TO {owner} WITH GRANT OPTION").format(
                    **names
                )
            )
        assert await install(db.as_owner(), schema, grant_to=db.app) == LAYOUT
        journal = new_journal(schema=schema)
        await journal.append("run-1", RECORDS[0])
        assert await journal.load("run-1") == RECORDS[:1]


# A table or tenant() that a superuser gave to another role, and what gives it back.
OWNERS = [
    pytest.param(
        "ALTER TABLE {records} OWNER TO {app}",  # which may then switch row-level security off
        "ALTER TABLE {records} OWNER TO {owner}",
        id="the records given to the application's role",
    ),
    pytest.param(
        "ALTER FUNCTION {schema}.tenant() OWNER TO {app}",  # and change what it checks
        "ALTER FUNCTION {schema}.tenant() OWNER TO {owner}",
        id="tenant() given to the application's role",
    ),
    pytest.param(
        "ALTER TABLE {tenant_keys} OWNER TO {other}",  # which may then set any key
        "ALTER TABLE {tenant_keys} OWNER TO {owner}",
        id="the keys given to another role",
    ),
]


@pytest.mark.parametrize(("change", "undo"), OWNERS)
async def test_tables_and_tenant_that_do_not_all_have_one_owner_are_refused(
    db, new_journal, change, undo
):
    """A superuser gave one of the journal's tables, or tenant(), to another role. Its new
    owner may switch row-level security off there, read or set the keys, or change what
    tenant() checks: given the records, the application's role reads every client's runs.
    A journal refuses such a schema (LogError), and so does install(), changing nothing:
    only a superuser can give it back."""
    names = {
        "schema": sql.Identifier(db.schema),
        "app": sql.Identifier(db.app),
        "owner": sql.Identifier(db.owner),
        "other": sql.Identifier(db.another_role("other")),
        "records": db.table("records"),
        "tenant_keys": db.table("tenant_keys"),
    }
    async with asyncio.timeout(TIMEOUT_S):
        await new_journal(tenant="globex").append("run-1", RECORDS[0])
        async with await db.admin() as admin:
            await admin.execute(sql.SQL("CREATE ROLE {other} NOLOGIN").format(**names))
            await admin.execute(sql.SQL(change).format(**names))
        with pytest.raises(LogError, match="do not all have one owner"):
            await new_journal(tenant="globex").load("run-1")
        with pytest.raises(LogError, match="do not all have one owner") as caught:
            await install(db.as_owner(), db.schema, grant_to=db.app)
        assert "Nothing was changed" in str(caught.value)
        assert "please report it" not in str(caught.value)  # refused before it changed anything
        async with await db.admin() as admin:
            await admin.execute(sql.SQL(undo).format(**names))
        assert await install(db.as_owner(), db.schema, grant_to=db.app) == LAYOUT
        assert await new_journal(tenant="globex").load("run-1") == RECORDS[:1]
        assert await keyless_reach(db, "globex") == "InsufficientPrivilege"


async def test_the_first_install_waits_for_the_install_lock_no_longer_than_for_any_other(
    db, monkeypatch
):
    """Until a schema holds the journal's tables, its installs take turns on an advisory
    lock, and any role may take any advisory lock: its number is a formula of the schema's
    name. Here a session of the application's role holds it, for as long as it likes. The
    first install() waits for it no longer than for any other lock (5 s; 1 s here), then
    fails with StorageError and makes nothing; once the lock is free, it installs."""
    monkeypatch.setattr(module, "_INSTALL_LOCK_TIMEOUT", "1s")
    schema = db.another_schema("first")
    async with asyncio.timeout(TIMEOUT_S):
        async with await psycopg.AsyncConnection.connect(db.as_app(), autocommit=True) as app:
            await app.execute("SELECT pg_advisory_lock(%s)", (module._install_key(schema),))
            started = time.monotonic()
            attempt = asyncio.create_task(install(db.as_owner(), schema, grant_to=db.app))
            try:
                done, _ = await asyncio.wait([attempt], timeout=5)
                assert done, "install() still waits for the install lock after 5 s"
                with pytest.raises(StorageError, match="waited 1s for a lock") as caught:
                    await attempt
                assert isinstance(caught.value.__cause__, psycopg.errors.LockNotAvailable)
                assert time.monotonic() - started < 4
            finally:
                attempt.cancel()
                await asyncio.gather(attempt, return_exceptions=True)
            cur = await app.execute("SELECT 1 FROM pg_namespace WHERE nspname = %s", (schema,))
            assert await cur.fetchone() is None  # not even the schema was made
            await app.execute("SELECT pg_advisory_unlock_all()")
        assert await install(db.as_owner(), schema, grant_to=db.app) == LAYOUT


async def test_install_of_a_current_schema_waits_for_nothing_the_applications_role_holds(
    db, monkeypatch
):
    """Every worker may run install() as it starts. install() first only looks, and one that
    finds nothing to change changes nothing and takes no lock a journal or the application's
    role can hold. So no lock that a session of the application's role may hold keeps
    install() of a current schema waiting, or failing after 5 s (1 s here): not the advisory
    lock of the first installs, not a lock of a table, not a GRANT of its own left open on
    each object that install() grants on, and not the lock of a statement it may never run,
    only PREPAREd. (A GRANT or REVOKE rewrites the object's row in the catalog, so one of
    install()'s would wait for it; the role's own is only a WARNING, since it may grant
    nothing, but it holds the row all the same. PREPARE keeps the lock its parse took, ROW
    EXCLUSIVE for an UPDATE, a DELETE or an INSERT, though the role may only read the layout
    and may not even read the keys: Postgres checks privileges when a statement runs.
    Installs used to take turns on the layout table even when they changed nothing, and
    such a statement on the layout table held every one of them up.)"""
    monkeypatch.setattr(module, "_INSTALL_LOCK_TIMEOUT", "1s")
    names = {
        "schema": sql.Identifier(db.schema),
        "layout": db.table("layout"),
        "records": db.table("records"),
        "leases": db.table("leases"),
        "tenant_keys": db.table("tenant_keys"),
    }
    held = [
        "LOCK TABLE {layout} IN ACCESS SHARE MODE",  # the strongest it may take there
        "LOCK TABLE {records} IN ROW EXCLUSIVE MODE",
        "LOCK TABLE {leases} IN ROW EXCLUSIVE MODE",
        "PREPARE update_layout AS UPDATE {layout} SET version = version",
        "PREPARE delete_layout AS DELETE FROM {layout}",
        "PREPARE insert_layout AS INSERT INTO {layout} VALUES (2, 1)",
        "PREPARE delete_keys AS DELETE FROM {tenant_keys}",
        "GRANT USAGE ON SCHEMA {schema} TO PUBLIC",
        "GRANT SELECT ON {layout} TO PUBLIC",
        "GRANT SELECT ON {records} TO PUBLIC",
        "GRANT SELECT ON {leases} TO PUBLIC",
        "GRANT EXECUTE ON FUNCTION {schema}.tenant() TO PUBLIC",
    ]
    async with asyncio.timeout(TIMEOUT_S):
        async with await psycopg.AsyncConnection.connect(db.as_app(), autocommit=True) as app:
            await app.execute("SELECT pg_advisory_lock(%s)", (module._install_key(db.schema),))
            await app.execute("BEGIN")
            for statement in held:
                await app.execute(sql.SQL(statement).format(**names))
            assert {
                ("layout", "AccessShareLock"),
                ("layout", "RowExclusiveLock"),  # what a repair's turn would wait for
                ("tenant_keys", "RowExclusiveLock"),
            } <= await locks_held(db, app.info.backend_pid)
            assert await install(db.as_owner(), db.schema, grant_to=db.app) == LAYOUT
            await app.execute("ROLLBACK")


async def locks_held(db: Database, pid: int) -> set[tuple[str, str]]:
    """(table, mode) of each lock that the session `pid` holds on the test's tables."""
    async with await db.admin() as admin:
        cur = await admin.execute(
            "SELECT c.relname::text, l.mode FROM pg_locks l JOIN pg_class c ON c.oid = l.relation"
            " JOIN pg_namespace n ON n.oid = c.relnamespace"
            " WHERE l.pid = %s AND l.granted AND n.nspname = %s AND c.relkind = 'r'",
            (pid, db.schema),
        )
        return {(row[0], row[1]) for row in await cur.fetchall()}


async def lock_waited_for(db: Database, table: str) -> int:
    """Wait until a session waits for a lock on one of the test's tables; its pid."""
    async with await db.admin() as admin:
        while True:
            cur = await admin.execute(
                "SELECT l.pid FROM pg_locks l JOIN pg_class c ON c.oid = l.relation"
                " JOIN pg_namespace n ON n.oid = c.relnamespace"
                " WHERE NOT l.granted AND n.nspname = %s AND c.relname = %s",
                (db.schema, table),
            )
            row = await cur.fetchone()
            if row is not None:
                pid: int = row[0]
                return pid
            await asyncio.sleep(0.02)


async def test_a_repair_that_waits_for_its_turn_holds_up_no_journal(db, new_journal, monkeypatch):
    """An install() that must put something back takes its turn first, on the layout table:
    SHARE ROW EXCLUSIVE, which conflicts with itself and with ROW EXCLUSIVE, never with a
    journal's read of the table. The application's role can keep it waiting, with a
    statement on the layout table that it may never run, PREPAREd. Journals go on meanwhile:
    a lock request that waits holds up every later request that conflicts with it, and a
    journal's does not. So a new one connects (its checks read the layout table) and writes.
    Once the role's transaction ends, the repair goes through. (With ACCESS EXCLUSIVE, the
    new journal would wait behind the repair, and fail after its lock_timeout.) While it
    waits, the repair holds no lock on the journal's tables: not even the one its first look
    took to read the layout, which a migration of the layout table, run by an install whose
    turn it is, would wait for, while this install waited for that one's turn."""
    monkeypatch.setattr(module, "_INSTALL_LOCK_TIMEOUT", "10s")  # longer than the test needs
    layout = db.table("layout")
    async with asyncio.timeout(TIMEOUT_S):
        async with await psycopg.AsyncConnection.connect(db.as_owner(), autocommit=True) as owner:
            # More than install() grants, and nothing a journal refuses: SELECT on the layout
            # is what the application's role holds anyway.
            await owner.execute(sql.SQL("GRANT SELECT ON {} TO PUBLIC").format(layout))
        async with await psycopg.AsyncConnection.connect(db.as_app(), autocommit=True) as app:
            await app.execute("BEGIN")
            await app.execute(
                sql.SQL("PREPARE update_layout AS UPDATE {} SET version = version").format(layout)
            )
            repair = asyncio.create_task(install(db.as_owner(), db.schema, grant_to=db.app))
            try:
                waiting = await lock_waited_for(db, "layout")  # its turn, behind the statement
                assert await locks_held(db, waiting) == set()
                journal = new_journal(lock_timeout=1.0)
                await journal.append("run-1", RECORDS[0])
                assert await journal.load("run-1") == RECORDS[:1]
                assert not repair.done()
            finally:
                await app.execute("ROLLBACK")
                (repaired,) = await asyncio.gather(repair, return_exceptions=True)
            assert repaired == LAYOUT
        assert await grants_on_the_tables(db) == the_journals_grants(db)


async def test_install_of_a_current_schema_changes_nothing(db):
    """install() of a schema that it made and that nobody changed since writes no row: not
    the layout's, and none of the catalog's, which every session's caches would have to read
    again (xmin names the transaction that wrote a row's version)."""
    async with asyncio.timeout(TIMEOUT_S):
        before = await versions_of(db)
        assert await install(db.as_owner(), db.schema, grant_to=db.app) == LAYOUT
        assert await versions_of(db) == before


async def test_install_reads_the_catalog_its_own_way_whatever_its_session_sets(db):
    """install() compares what the catalog prints with what it makes, so it sets for itself
    how names are printed: an owner whose sessions quote every name (quote_all_identifiers,
    which a role or a database may default to) still finds the tables its own, and changes
    nothing."""
    quoting_owner = db.as_superuser(options=f"-c role={db.owner} -c quote_all_identifiers=on")
    async with asyncio.timeout(TIMEOUT_S):
        before = await versions_of(db)
        assert await install(quoting_owner, db.schema, grant_to=db.app) == LAYOUT
        assert await versions_of(db) == before


async def versions_of(db: Database) -> list[Any]:
    """(what, xmin) of the layout row, and of every row of the catalog for the schema, its
    tables, their columns, tenant() and the policies."""
    async with await db.admin() as admin:
        cur = await admin.execute(
            "SELECT 'schema', n.xmin::text FROM pg_namespace n WHERE n.nspname = %s"
            " UNION ALL SELECT c.relname, c.xmin::text FROM pg_class c"
            " JOIN pg_namespace n ON n.oid = c.relnamespace WHERE n.nspname = %s"
            " UNION ALL SELECT c.relname || '.' || a.attname, a.xmin::text FROM pg_attribute a"
            " JOIN pg_class c ON c.oid = a.attrelid JOIN pg_namespace n ON n.oid = c.relnamespace"
            " WHERE n.nspname = %s AND a.attnum > 0"
            " UNION ALL SELECT 'tenant()', p.xmin::text FROM pg_proc p"
            " JOIN pg_namespace n ON n.oid = p.pronamespace WHERE n.nspname = %s"
            " UNION ALL SELECT 'policy ' || p.polname, p.xmin::text FROM pg_policy p"
            " JOIN pg_class c ON c.oid = p.polrelid JOIN pg_namespace n ON n.oid = c.relnamespace"
            " WHERE n.nspname = %s ORDER BY 1",
            (db.schema,) * 5,
        )
        rows = await cur.fetchall()
        cur = await admin.execute(sql.SQL("SELECT xmin::text FROM {}").format(db.table("layout")))
        return [*rows, ("the layout row", (await cur.fetchone() or [None])[0])]


async def test_installs_racing_to_repair_one_schema_take_turns(db, new_journal):
    """Each install() that finds something to put back changes rows of the catalog, and two
    that changed the same row at once would fail ("tuple concurrently updated"). Installs of
    a schema that holds the tables take turns on its layout table, so the first one puts the
    grants back, and the others, after it, find nothing to change."""
    async with asyncio.timeout(TIMEOUT_S):
        async with await psycopg.AsyncConnection.connect(db.as_owner(), autocommit=True) as owner:
            await owner.execute(
                sql.SQL("GRANT UPDATE ON {} TO PUBLIC").format(db.table("tenant_keys"))
            )
            await owner.execute(
                sql.SQL("GRANT DELETE ON {} TO {}").format(
                    db.table("records"), sql.Identifier(db.app)
                )
            )
        installs = [install(db.as_owner(), db.schema, grant_to=db.app) for _ in range(8)]
        assert await asyncio.gather(*installs) == [LAYOUT] * 8
        assert await grants_on_the_tables(db) == the_journals_grants(db)
        await new_journal().append("run-1", RECORDS[0])


HOSTILE_NAMES = [
    pytest.param('x"; DROP SCHEMA public CASCADE; --', id="double quote and a statement"),
    pytest.param("o'); DROP TABLE records; --", id="single quote and a statement"),
    pytest.param("two words", id="a space"),
    pytest.param("MixedCase", id="mixed case"),
    pytest.param("नमस्ते 🙂", id="Hindi and emoji"),
    pytest.param("{records}.{leases}", id="braces"),
    pytest.param("select", id="a keyword"),
    pytest.param("ж" * 27, id="63 bytes with its tag"),
]


@pytest.mark.parametrize("hostile", HOSTILE_NAMES)
async def test_any_schema_name_is_a_quoted_name_never_a_piece_of_sql(db, new_journal, hostile):
    """Every statement gets its schema as a quoted identifier (psycopg.sql), so a name that
    looks like SQL is only ever a name: the journal works in it, and nothing else changes."""
    schema = db.another_schema(hostile)
    async with asyncio.timeout(TIMEOUT_S):
        assert await install(db.as_owner(), schema, grant_to=db.app) == LAYOUT
        journal = new_journal(schema=schema)
        for record in RECORDS[:2]:
            await journal.append("run-1", record)
        async with journal.lease("run-1"):
            await journal.append("run-1", RECORDS[2])
        assert await journal.load("run-1") == RECORDS[:3]
        async with await db.admin() as admin:
            cur = await admin.execute(
                "SELECT nspname FROM pg_namespace WHERE nspname IN (%s, 'public') ORDER BY 1",
                (schema,),
            )
            assert sorted(row[0] for row in await cur.fetchall()) == sorted([schema, "public"])


async def test_the_applications_role_can_only_read_and_add_records(db, new_journal):
    """install(grant_to=...) gives the application exactly what the journal needs. Even SQL
    typed by hand as that role, with a tenant's key, cannot change, delete or empty a log,
    switch off the row-level security, lock a table against every client, or read or change
    the keys."""
    async with asyncio.timeout(TIMEOUT_S):
        await new_journal().append("run-1", RECORDS[0])
        statements = [
            "UPDATE {records} SET record = record",
            "DELETE FROM {records}",
            "TRUNCATE {records}",
            "DROP TABLE {records}",
            "ALTER TABLE {records} DISABLE ROW LEVEL SECURITY",
            "DELETE FROM {leases}",
            "UPDATE {leases} SET tenant = 'globex'",  # only epoch, holder and expires_at
            "LOCK TABLE {leases} IN ACCESS EXCLUSIVE MODE",  # which would stall every client
            "LOCK TABLE {records} IN SHARE MODE",
            "UPDATE {layout} SET version = 99",
            "SELECT * FROM {tenant_keys}",
            "INSERT INTO {tenant_keys} (tenant, key_sha256) VALUES ('mine', '')",
            "CREATE OR REPLACE FUNCTION {schema}.tenant() RETURNS text LANGUAGE sql"
            " AS $$ SELECT current_setting('meshloop.tenant') $$",
            "CREATE TABLE {schema}.mine (id int)",
        ]
        async with await psycopg.AsyncConnection.connect(db.as_app(), autocommit=True) as app:
            await app.execute(
                "SELECT set_config('meshloop.tenant', 'acme', false),"
                " set_config('meshloop.tenant_key', %s, false)",
                (db.key("acme"),),
            )
            for statement in statements:
                with pytest.raises(
                    psycopg.errors.InsufficientPrivilege, match=r"permission denied|must be owner"
                ):
                    async with app.transaction():  # LOCK TABLE needs a transaction
                        await app.execute(
                            sql.SQL(statement).format(
                                records=db.table("records"),
                                leases=db.table("leases"),
                                layout=db.table("layout"),
                                tenant_keys=db.table("tenant_keys"),
                                schema=sql.Identifier(db.schema),
                            )
                        )
        assert await new_journal().load("run-1") == RECORDS[:1]


# ---- 4. Exact text ------------------------------------------------------------------------------

GOLDEN = Path(shared.__file__).parent / "data" / "golden-v1.jsonl"


async def test_the_golden_v1_log_reads_back_byte_for_byte(db, new_journal):
    """The frozen golden log, stored line by line as another writer would have stored it,
    loads as the very records events.load_record reads from it, and its text comes back out
    of the table byte for byte. Copied record by record through the API, it reads back as
    the same records."""
    golden = GOLDEN.read_bytes()
    lines = golden.split(b"\n")[:-1]  # the file ends with a newline
    async with asyncio.timeout(TIMEOUT_S):
        await store_rows(db, [(seq, line.decode()) for seq, line in enumerate(lines)], "golden-v1")
        records = await new_journal().load("golden-v1")
        assert records == [load_record(line.decode()) for line in lines]
        stored = await rows_of(db, "golden-v1")
        assert b"".join(text.encode() + b"\n" for _, text in stored) == golden

        copy = new_journal(tenant="globex")  # the same run id, another client
        for record in records:
            await copy.append("golden-v1", record)
        assert await copy.load("golden-v1") == records
        assert [text for _, text in await rows_of(db, "golden-v1", "globex")] == [
            dump_record(record) for record in records
        ]


async def test_the_stored_text_is_exactly_what_dump_record_wrote(db, new_journal):
    async with asyncio.timeout(TIMEOUT_S):
        journal = new_journal()
        for record in RECORDS:
            await journal.append("run-1", record)
        assert await rows_of(db) == [(r.seq, dump_record(r)) for r in RECORDS]


@pytest.mark.parametrize("text", TRICKY_TEXT.values(), ids=TRICKY_TEXT.keys())
async def test_any_text_reads_back_exactly(db, new_journal, text):
    """NUL, line separators, emoji: a text column keeps the JSON text as it was written."""
    record = log_of("run-1", 1)[0]
    record = record.model_copy(update={"event": record.event.model_copy(update={"input": text})})
    async with asyncio.timeout(TIMEOUT_S):
        await new_journal().append("run-1", record)
        assert await new_journal().load("run-1") == [record]
        assert await rows_of(db) == [(0, dump_record(record))]


async def test_a_large_record_of_mixed_text_reads_back_exactly(new_journal):
    """A tool output of 2 MB, in four scripts, with NUL and line separators."""
    piece = "0123456789abcdef" * 60 + " नमस्ते 你好 🙂 \x00 \u2028 \r\n"
    output = piece * (2_000_000 // len(piece))
    big = Record(seq=1, at=T0, event=ToolFinished(turn=1, call_id="c1", name="read", output=output))
    async with asyncio.timeout(TIMEOUT_S):
        journal = new_journal()
        await journal.append("run-1", RECORDS[0])
        await journal.append("run-1", big)
        await journal.append("run-1", big)  # a retry compares 2 MB and changes nothing
        assert await new_journal().load("run-1") == [RECORDS[0], big]


async def test_jsonb_would_not_have_kept_the_text(db):
    """Why the record column is text and not jsonb: jsonb keeps what a JSON value means, not
    how it was written (it respaces it, and orders and dedupes keys), and it refuses
    \\u0000, which a record holds whenever a tool's output holds a NUL."""
    text = dump_record(RECORDS[1])
    async with asyncio.timeout(TIMEOUT_S), await db.admin() as admin:
        cur = await admin.execute("SELECT %s::jsonb::text", (text,))
        row = await cur.fetchone()
        assert row is not None and row[0] != text
        assert json.loads(row[0]) == json.loads(text)  # the same value, other text
        with pytest.raises(psycopg.errors.DataError):
            await admin.execute("SELECT %s::jsonb", ('{"output": "nul[\\u0000]"}',))


async def test_text_that_utf8_cannot_encode_is_refused_and_nothing_is_written(new_journal):
    journal = new_journal()
    half = ToolFinished(turn=1, call_id="c1", name="read", output="half an emoji: \ud83d")
    async with asyncio.timeout(TIMEOUT_S):
        await journal.append("run-1", RECORDS[0])
        with pytest.raises(LogError, match="UTF-8 cannot encode"):
            await journal.append("run-1", Record(seq=1, at=T0, event=half))
        assert await journal.load("run-1") == RECORDS[:1]


# ---- 5. What is refused -------------------------------------------------------------------------


async def test_a_record_of_another_schema_version_is_refused_and_nothing_is_written(new_journal):
    """JOURNAL-11: the journal writes version 1 only, the one it reads."""
    journal = new_journal()
    unchecked = Record.model_construct(v=2, seq=0, at=None, event=RECORDS[0].event)
    async with asyncio.timeout(TIMEOUT_S):
        with pytest.raises(LogError, match="schema version 2"):
            await journal.append("run-1", unchecked)
        assert await journal.load("run-1") == []


async def test_a_record_its_own_reader_would_refuse_is_never_written(db, new_journal):
    """JOURNAL-11: an integer of 5,000 digits dumps fine but cannot be read back (Python
    refuses to parse integers over 4,300 digits), so it is refused before it is stored."""
    journal = new_journal()
    huge = ToolFinished(turn=10**5000, call_id="c1", name="read", output="x")
    async with asyncio.timeout(TIMEOUT_S):
        await journal.append("run-1", RECORDS[0])
        with pytest.raises(LogError, match="cannot read back"):
            await journal.append("run-1", Record(seq=1, at=T0, event=huge))
        assert await journal.load("run-1") == RECORDS[:1]
        assert len(await rows_of(db)) == 1


@pytest.mark.parametrize("at", [math.nan, math.inf, -math.inf], ids=["nan", "inf", "-inf"])
async def test_a_time_that_json_cannot_write_is_refused_and_nothing_is_written(db, new_journal, at):
    """JSON has no NaN or infinity: dump_record writes them as null, which reads back as no
    time at all. The journal refuses such a record rather than store a different one."""
    journal = new_journal()
    async with asyncio.timeout(TIMEOUT_S):
        await journal.append("run-1", RECORDS[0])
        with pytest.raises(LogError, match="would read back as a different record"):
            await journal.append("run-1", RECORDS[1].model_copy(update={"at": at}))
        assert await rows_of(db) == [(0, dump_record(RECORDS[0]))]


async def test_a_stored_record_it_cannot_read_is_an_error_never_left_out(db, new_journal):
    """CHAOS-13: a row that another program stored and this meshloop cannot read is
    LogError, never skipped: a skipped record could be an approval or a sent email."""
    huge = ToolFinished(turn=10**5000, call_id="c1", name="read", output="x")
    rows = [(0, dump_record(RECORDS[0])), (1, dump_record(Record(seq=1, at=T0, event=huge)))]
    async with asyncio.timeout(TIMEOUT_S):
        await store_rows(db, rows)
        with pytest.raises(LogError, match="seq 1"):
            await new_journal().load("run-1")


TEXT = [dump_record(record) for record in RECORDS]
EDITED_ROWS = [
    pytest.param([(0, TEXT[0]), (2, TEXT[2])], "has seq 2 where seq 1 belongs", id="a hole"),
    pytest.param([(0, TEXT[0]), (1, TEXT[2])], "holds the record of seq 2", id="a moved record"),
    pytest.param(
        [(0, dump_record(log_of("run-2", 1)[0]))],
        "starts with the run_started of run 'run-2'",
        id="another run's log",
    ),
    pytest.param([(0, "not json")], "seq 0", id="not json"),
    pytest.param([(0, TEXT[0][:-1] + ',"extra":1}')], "seq 0", id="a field it does not know"),
]


@pytest.mark.parametrize(("rows", "message"), EDITED_ROWS)
async def test_rows_edited_behind_the_journals_back_are_refused(db, new_journal, rows, message):
    """A log with a hole, a record at the wrong seq, a log copied from another run, or a row
    that is not a record: load raises LogError rather than give back a wrong history."""
    async with asyncio.timeout(TIMEOUT_S):
        await store_rows(db, rows)
        with pytest.raises(LogError, match=message):
            await new_journal().load("run-1")


async def test_a_run_id_postgres_cannot_keep_has_no_records_and_takes_none(new_journal):
    """A NUL cannot be part of a Postgres text, and keys over 1024 bytes are refused: such a
    run has no records, and storing one or leasing it is LogError. 1024 bytes are fine."""
    journal = new_journal()
    async with asyncio.timeout(TIMEOUT_S):
        for run_id in ["a\0b", "x" * 1025, "\udc80"]:
            assert await journal.load(run_id) == []
            with pytest.raises(LogError, match="cannot be stored"):
                await journal.append(run_id, RECORDS[0])
            with pytest.raises(LogError, match="cannot be stored"):
                async with journal.lease(run_id):
                    pass
        longest, run_id = new_journal(tenant="ж" * 512), "ю" * 512  # 1024 bytes each
        await longest.append(run_id, log_of(run_id, 1)[0])
        assert await longest.load(run_id) == log_of(run_id, 1)


async def test_load_writes_nothing(db, new_journal):
    """JOURNAL-M1's journal half: load runs in a read-only transaction, so asking about a
    run that was never written leaves no row, no lease, nothing."""
    async with asyncio.timeout(TIMEOUT_S):
        assert await new_journal().load("ghost") == []
        assert await lease_of(db, "ghost") is None
        assert await rows_of(db, "ghost") == []


# ---- 6. Many writers ----------------------------------------------------------------------------


async def test_1000_appends_from_10_tasks_leave_every_run_without_a_gap(db, new_journal):
    """Ten tasks append 100 records each to runs of their own, at the same time, through
    two journals: every run ends up with seqs 0 to 99, in order, each record whole."""
    journals = [new_journal(), new_journal()]

    async def write(n: int) -> None:
        journal, run_id = journals[n % 2], f"run-{n}"
        for record in numbered(run_id, 100):
            await journal.append(run_id, record)

    async with asyncio.timeout(4 * TIMEOUT_S):
        await asyncio.gather(*(write(n) for n in range(10)))
        for n in range(10):
            assert await journals[0].load(f"run-{n}") == numbered(f"run-{n}", 100)
        async with await db.admin() as admin:
            cur = await admin.execute(
                sql.SQL(
                    "SELECT run_id, count(*), min(seq), max(seq) FROM {} GROUP BY run_id"
                ).format(db.table("records"))
            )
            assert sorted(await cur.fetchall()) == sorted(
                (f"run-{n}", 100, 0, 99) for n in range(10)
            )


async def test_two_journals_racing_for_one_seq_store_one_and_refuse_the_other(new_journal):
    """Without a lease, two writers can reach the same seq at the same moment. The primary
    key lets exactly one row in; the other append finds it and raises the conflict."""
    first, second = new_journal(), new_journal()
    async with asyncio.timeout(TIMEOUT_S):
        for round_ in range(10):
            run_id = f"run-{round_}"
            await first.append(run_id, log_of(run_id, 1)[0])
            mine, theirs = (
                Record(seq=1, event=ToolFinished(turn=1, call_id=who, name="read", output=who))
                for who in ("first", "second")
            )
            outcomes = await asyncio.gather(
                first.append(run_id, mine), second.append(run_id, theirs), return_exceptions=True
            )
            refused = [outcome for outcome in outcomes if outcome is not None]
            assert len(refused) == 1 and isinstance(refused[0], LogError), outcomes
            assert "already holds a different event" in str(refused[0])
            stored = await first.load(run_id)
            assert len(stored) == 2 and stored[1] in (mine, theirs)


# ---- 7. Leases ----------------------------------------------------------------------------------


async def test_every_new_holder_gets_a_higher_epoch_and_a_release_keeps_it(db, new_journal):
    journal = new_journal()
    async with asyncio.timeout(TIMEOUT_S):
        for epoch in (1, 2, 3):
            async with journal.lease("run-1"):
                held = await lease_of(db)
                assert held[0] == epoch and held[1] is not None and held[2]
            assert await lease_of(db) == (epoch, None, False)


async def test_a_busy_run_says_who_holds_it(new_journal):
    holder, other = new_journal(), new_journal()
    async with asyncio.timeout(TIMEOUT_S), holder.lease("run-1"):
        busy = await refused_at_once(other.lease("run-1"))
        assert f"process {os.getpid()} on " in str(busy) and "(epoch 1)" in str(busy)


async def test_leases_keep_the_databases_time_not_the_callers(new_journal, monkeypatch):
    """A worker whose clock is a day ahead still finds the run held: every lease decision is
    made by the database's now(), never by the time a caller's machine says it is."""
    holder, other = new_journal(), new_journal()
    real_time = time.time
    async with asyncio.timeout(TIMEOUT_S), holder.lease("run-1"):
        monkeypatch.setattr(time, "time", lambda: real_time() + 86_400)
        await refused_at_once(other.lease("run-1"))


async def test_a_holder_whose_lease_was_taken_over_is_fenced_out(db, new_journal):
    """The headline. A worker paused past its lease comes back after another took the run:
    none of its writes land, not new work and not a retry of a record that the new holder
    also wrote, so it never repeats a side effect that the run's new driver already ran."""
    paused, driver = new_journal(), new_journal()
    async with asyncio.timeout(TIMEOUT_S):
        async with paused.lease("run-1"):
            await paused.append("run-1", RECORDS[0])
            await run_out(db)  # paused: no renewal, so the lease runs out
            async with driver.lease("run-1"):
                assert (await lease_of(db))[0] == 2
                await driver.append("run-1", RECORDS[1])
                for record in RECORDS[2], RECORDS[1], RECORDS[0]:
                    with pytest.raises(FencedError, match=r"lease \(epoch 1\) ran out"):
                        await paused.append("run-1", record)
            with pytest.raises(FencedError, match="epoch 2 was taken and released since"):
                await paused.append("run-1", RECORDS[2])
        assert await lease_of(db) == (2, None, False)  # its release left the new lease alone
        assert await driver.load("run-1") == RECORDS[:2]


async def test_a_holder_whose_lease_ran_out_writes_on_until_someone_takes_the_run(db, new_journal):
    """A lease that ran out is still its holder's until another worker takes the run."""
    journal = new_journal()
    async with asyncio.timeout(TIMEOUT_S), journal.lease("run-1"):
        await run_out(db)
        await journal.append("run-1", RECORDS[0])
        assert await journal.load("run-1") == RECORDS[:1]


async def test_an_append_without_a_lease_is_refused_while_another_holds_the_run(new_journal):
    holder, other = new_journal(), new_journal()
    async with asyncio.timeout(TIMEOUT_S):
        async with holder.lease("run-1"):
            with pytest.raises(FencedError, match="this append holds no lease"):
                await other.append("run-1", RECORDS[0])
            assert await other.load("run-1") == []
        await other.append("run-1", RECORDS[0])  # released: like every journal, it may write


async def test_a_held_lease_is_renewed_and_outlives_its_ttl(new_journal):
    holder = new_journal(lease_ttl=1.0, renew_every=0.1, lock_timeout=0.4)
    async with asyncio.timeout(TIMEOUT_S), holder.lease("run-1"):
        await asyncio.sleep(2.5)  # two and a half times the lease's life
        await refused_at_once(new_journal().lease("run-1"))
        await holder.append("run-1", RECORDS[0])


async def test_a_failed_renewal_is_tried_again_soon(new_journal, monkeypatch, caplog):
    """A renewal that fails (the database restarting) is tried again after a tenth of
    renew_every, not a whole one, and logged."""
    journal = new_journal(lease_ttl=3.0, renew_every=0.5, lock_timeout=0.5)
    tries: list[float] = []
    tried_twice = asyncio.Event()
    real_renew = journal._renew

    async def flaky_renew(run_id: str, holder: str, epoch: int) -> bool:
        tries.append(time.monotonic())
        if len(tries) == 1:
            raise StorageError("the database is restarting")
        tried_twice.set()
        return await real_renew(run_id, holder, epoch)

    monkeypatch.setattr(journal, "_renew", flaky_renew)
    with caplog.at_level(logging.WARNING, logger="meshloop.journal_postgres"):
        async with asyncio.timeout(TIMEOUT_S), journal.lease("run-1"):
            await tried_twice.wait()
    assert tries[1] - tries[0] < 0.3  # 0.05 s planned; 0.5 s would be a whole renew_every
    assert "could not renew its lease" in caplog.text


async def test_a_lease_taken_over_is_no_longer_renewed_or_released(db, new_journal, caplog):
    holder = new_journal(lease_ttl=1.0, renew_every=0.1, lock_timeout=0.4)
    with caplog.at_level(logging.WARNING, logger="meshloop.journal_postgres"):
        async with asyncio.timeout(TIMEOUT_S), holder.lease("run-1"):
            await take_over(db, "4242@elsewhere/feedface")
            await asyncio.sleep(0.4)  # the renewals notice
            with pytest.raises(FencedError, match="process 4242 on elsewhere holds epoch 2"):
                await holder.append("run-1", RECORDS[0])
    assert await lease_of(db) == (2, "4242@elsewhere/feedface", True)
    assert "another worker took the run" in caplog.text


async def test_a_cancel_while_the_lease_is_taken_leaves_the_run_free(db, new_journal):
    """JOURNAL-4's promise for this journal: however a lease() ends, the run is not left
    taken. Here the cancel comes while the take waits for a row lock."""
    taker, later = new_journal(), new_journal()

    async def take() -> None:
        async with taker.lease("run-1"):
            pass

    async with asyncio.timeout(TIMEOUT_S):
        async with taker.lease("run-1"):
            pass  # the lease row exists now: epoch 1, released
        async with lease_row_locked(db):
            attempt = asyncio.create_task(take())
            await waiting_session(db)
            attempt.cancel()
        with pytest.raises(asyncio.CancelledError):
            await attempt
        async with later.lease("run-1"):
            assert (await lease_of(db))[0] == 2  # the cancelled take never got epoch 2


async def test_an_append_without_a_lease_and_a_first_lease_take_turns(db, new_journal):
    """FOR SHARE locks only a row that exists, and a run that was never leased has no lease
    row. So an append without a lease makes the run's lease row first (epoch 0, held by
    nobody) and locks it, and a first lease() waits until that append has committed. The
    lease is never taken while the append is in flight, so its holder never finds a record
    it did not see coming."""
    writer, taker = new_journal(), new_journal()
    held, done = asyncio.Event(), asyncio.Event()

    async def take() -> list[Record]:
        async with taker.lease("run-1"):
            held.set()
            seen = await taker.load("run-1")
            await done.wait()
            return seen

    async with asyncio.timeout(TIMEOUT_S):
        async with inserts_stall_at(db, 0):
            append = asyncio.create_task(writer.append("run-1", RECORDS[0]))
            await waiting_sessions(db, 1)  # the append, halfway: its row is inserted
            lease = asyncio.create_task(take())
            first = await which_first(lease_waits=waiting_sessions(db, 2), taken=held.wait())
            assert first == "lease_waits", "the lease was taken while an append was in flight"
        await append
        await held.wait()
        done.set()
        assert await lease == RECORDS[:1]
    assert await lease_of(db) == (1, None, False)


async def test_a_live_lease_is_busy_at_once_even_while_its_holder_writes(db, new_journal):
    """The take skips a live lease without waiting for its row, which the holder's append
    keeps locked until it commits. So another worker's lease() is RunBusyError at once, even
    while that append is stuck, and never waits lock_timeout (2 s here) for it."""
    holder, other = new_journal(), new_journal(lock_timeout=2.0)
    async with asyncio.timeout(TIMEOUT_S):
        async with holder.lease("run-1"):
            async with inserts_stall_at(db, 0):
                append = asyncio.create_task(holder.append("run-1", RECORDS[0]))
                await waiting_sessions(db, 1)
                started = time.monotonic()
                await refused_at_once(other.lease("run-1"))
                assert time.monotonic() - started < 1.0
            await append
        assert await holder.load("run-1") == RECORDS[:1]


async def test_a_lease_that_ran_out_during_its_holders_append_is_busy_until_it_commits(
    db, new_journal
):
    """A lease ran out by the clock while its holder's append is still in flight. The take
    waits for that append's lock, up to lock_timeout, and then the run is busy
    (RunBusyError), not a database failure. Once the append has committed, the run is
    taken with the next epoch, and the old holder is fenced out."""
    holder, other = new_journal(), new_journal(lock_timeout=0.5)
    async with asyncio.timeout(TIMEOUT_S):
        async with holder.lease("run-1"):
            await run_out(db)
            async with inserts_stall_at(db, 0):
                append = asyncio.create_task(holder.append("run-1", RECORDS[0]))
                await waiting_sessions(db, 1)
                with pytest.raises(RunBusyError, match="still in flight"):
                    async with other.lease("run-1"):
                        pass
            await append
            async with other.lease("run-1"):
                assert (await lease_of(db))[0] == 2
                with pytest.raises(FencedError, match=r"lease \(epoch 1\) ran out"):
                    await holder.append("run-1", RECORDS[1])
        assert await other.load("run-1") == RECORDS[:1]


# What may keep a run's lease row from a take, and how many takes wait for it already.
ROW_WAITS = [
    pytest.param("UPDATE {leases} SET holder = holder", 0, id="an update of it not committed"),
    pytest.param("SELECT 1 FROM {leases}", 1, id="locked, with a take waiting for it already"),
]


@pytest.mark.parametrize(("lock", "ahead"), ROW_WAITS)
async def test_a_take_that_waits_for_the_runs_own_row_is_busy_not_a_storage_error(
    db, new_journal, lock, ahead
):
    """A take waits for the run's lease row while another transaction holds it: an update of
    it not yet committed (a take or a release in flight), or a lock on it, perhaps with
    other takes waiting for it already. After lock_timeout that is RunBusyError, as for an
    append in flight: the run is busy, the database is not broken. (Postgres says where a
    wait for a row was, but a take that waits behind another one for the same row is not
    told; the take knows from which of its statements waited. A wait for a whole table is
    StorageError: see the lock request left waiting, below.)"""
    first, second = new_journal(lock_timeout=5.0), new_journal(lock_timeout=0.5)
    where = " WHERE tenant = 'acme' AND run_id = 'run-1'" + (" FOR UPDATE" if ahead else "")

    async def take_once_free() -> None:
        async with first.lease("run-1"):
            pass

    async with asyncio.timeout(TIMEOUT_S):
        async with first.lease("run-1"):
            pass  # the run's lease row exists: epoch 1, released
        async with await db.admin() as admin:
            await admin.execute("BEGIN")
            await admin.execute(sql.SQL(lock + where).format(leases=db.table("leases")))
            waiting = [asyncio.create_task(take_once_free()) for _ in range(ahead)]
            try:
                await waiting_sessions(db, ahead)
                started = time.monotonic()
                with pytest.raises(RunBusyError, match="kept its lease row locked") as caught:
                    async with second.lease("run-1"):
                        pass
                assert isinstance(caught.value.__cause__, psycopg.errors.LockNotAvailable)
                assert time.monotonic() - started < 3
            finally:
                await admin.execute("ROLLBACK")
                outcomes = await asyncio.gather(*waiting, return_exceptions=True)
        assert outcomes == [None] * ahead  # the take ahead got the run once the row was free
        assert (await lease_of(db))[0] == 1 + ahead


async def test_renewals_never_wait_behind_the_journals_other_work(db, new_journal):
    """A journal's loads and appends take turns on its connection, and each may wait up to
    lock_timeout for a lock. Renewals have a connection of their own, so a lease is renewed
    on time even while that work is stuck. Here four appends to other runs wait out their
    lock_timeout one after another (2 s, twice the lease's life), and nobody else can take
    the run meanwhile."""
    holder = new_journal(lease_ttl=1.0, renew_every=0.3, lock_timeout=0.5)
    taker = new_journal()
    others = [f"other-{n}" for n in range(4)]
    async with asyncio.timeout(TIMEOUT_S):
        for run_id in others:
            await holder.append(run_id, log_of(run_id, 1)[0])  # each has a lease row now
        async with holder.lease("victim"):
            async with lease_row_locked(db, *others):
                stuck = [
                    asyncio.create_task(holder.append(run_id, numbered(run_id, 2)[1]))
                    for run_id in others
                ]
                until = time.monotonic() + 2.0
                while time.monotonic() < until:
                    await refused_at_once(taker.lease("victim"))
                    await asyncio.sleep(0.1)
                outcomes = await asyncio.gather(*stuck, return_exceptions=True)
            assert all(isinstance(outcome, StorageError) for outcome in outcomes), outcomes
            await holder.append("victim", log_of("victim", 1)[0])
        assert await lease_of(db, "victim") == (1, None, False)


@pytest.mark.parametrize("lock", ["FOR SHARE", "FOR UPDATE"])
async def test_a_lease_is_renewed_on_time_while_the_rows_of_the_others_are_locked(
    db, new_journal, lock
):
    """All of a journal's renewals share one connection, in turn. A renewal never waits for
    a row that another transaction holds locked (an append without a lease holds its run's
    row FOR SHARE until it commits, a takeover FOR UPDATE): it skips it and tries again
    soon. So the leases whose rows are locked never hold up the one whose row is not. Here
    the journal holds five leases, and another transaction holds four of their rows for
    2 s, twice the lease's life: nobody can take the fifth run meanwhile, and the journal
    still writes it afterwards."""
    holder = new_journal(lease_ttl=1.0, renew_every=0.3, lock_timeout=0.5)
    taker = new_journal()
    others = [f"other-{n}" for n in range(4)]
    async with asyncio.timeout(TIMEOUT_S), contextlib.AsyncExitStack() as held:
        for run_id in [*others, "victim"]:
            await held.enter_async_context(holder.lease(run_id))
        async with lease_row_locked(db, *others, mode=lock):
            until = time.monotonic() + 2.0
            while time.monotonic() < until:
                await refused_at_once(taker.lease("victim"))
                await asyncio.sleep(0.1)
        await holder.append("victim", log_of("victim", 1)[0])
        assert await lease_of(db, "victim") == (1, held_by(holder, "victim"), True)


async def test_a_lease_whose_own_row_is_locked_for_a_while_is_busy_not_lost(
    db, new_journal, monkeypatch
):
    """A renewal that finds its lease's own row locked changes nothing, and tells that from a
    lease taken over by another worker: the lease is busy, so it tries again soon, and does
    not give it up as lost. (The lock is most often the journal's own append to the run,
    which holds the row until it commits.) Here another session holds the row FOR SHARE, as
    an append without a lease does, until a renewal has found it locked, a few tenths of a
    second: the lease is renewed once the row is free, nobody can take the run meanwhile,
    and the holder still writes it."""
    holder = new_journal(lease_ttl=1.0, renew_every=0.3, lock_timeout=0.5)
    taker = new_journal()
    outcomes: list[str] = []
    locked, found_locked = asyncio.Event(), asyncio.Event()
    renew = holder._renew

    async def recorded(run_id: str, name: str, epoch: int) -> Any:
        outcomes.append(await renew(run_id, name, epoch))
        if locked.is_set() and outcomes[-1] != "kept":  # one in flight may still be "kept"
            found_locked.set()
        return outcomes[-1]

    monkeypatch.setattr(holder, "_renew", recorded)
    async with asyncio.timeout(TIMEOUT_S):
        async with holder.lease("victim"):
            async with lease_row_locked(db, "victim", mode="FOR SHARE"):
                locked.set()
                await found_locked.wait()  # until a renewal has found the row locked
            assert outcomes[-1] == "busy", outcomes
            until = time.monotonic() + 2.0
            while time.monotonic() < until:
                await refused_at_once(taker.lease("victim"))
                await asyncio.sleep(0.1)
            await holder.append("victim", log_of("victim", 1)[0])
            assert await lease_of(db, "victim") == (1, held_by(holder, "victim"), True)
    assert "lost" not in outcomes, outcomes


def held_by(journal: PostgresJournal, run_id: str) -> str:
    """The holder name of the journal's lease on the run."""
    return journal._leases[run_id].holder


async def test_the_renewals_connection_closes_with_the_last_lease(db, new_journal):
    """Renewals have a connection of their own while the journal holds a lease. Once it
    holds none, that connection is closed, and the next lease's first renewal opens it
    again: a journal that holds no lease keeps one connection."""
    journal = new_journal(lease_ttl=1.0, renew_every=0.1, lock_timeout=0.4)
    async with asyncio.timeout(TIMEOUT_S):
        async with journal.lease("run-1"):
            async with journal.lease("run-2"):
                await renewals_open(journal)
                assert len(await sessions_of(db)) == 2
            await asyncio.sleep(0.3)  # run-1 is still held: renewed a few times more
            assert journal._renewals.conn is not None
            assert len(await sessions_of(db)) == 2
        assert journal._renewals.conn is None
        await until_sessions(db, 1)
        async with journal.lease("run-3"):
            await renewals_open(journal)
            assert len(await sessions_of(db)) == 2
            await journal.append("run-3", log_of("run-3", 1)[0])
        await until_sessions(db, 1)


# ---- 8. Tenants ---------------------------------------------------------------------------------


async def test_two_tenants_with_the_same_run_id_never_meet(new_journal):
    acme, globex = new_journal(tenant="acme"), new_journal(tenant="globex")
    async with asyncio.timeout(TIMEOUT_S):
        await acme.append("run-1", RECORDS[0])
        await globex.append("run-1", RECORDS[0])
        await globex.append("run-1", RECORDS[1])
        assert await acme.load("run-1") == RECORDS[:1]
        assert await globex.load("run-1") == RECORDS[:2]
        async with acme.lease("run-1"), globex.lease("run-1"):  # one lease each
            await acme.append("run-1", RECORDS[1])
        assert await new_journal(tenant=None).load("run-1") == []


async def test_sql_typed_by_hand_as_the_application_reaches_only_its_tenant(db, new_journal):
    """Row-level security filters every statement on the tenant the session proves, so a
    session with acme's key, even with a query that names another tenant or none, neither
    sees nor changes another client's rows."""
    globex = new_journal(tenant="globex")
    records, leases = db.table("records"), db.table("leases")
    forged = [
        (
            sql.SQL("INSERT INTO {} (tenant, run_id, seq, record) VALUES (%s, %s, %s, %s)"),
            records,
            ("globex", "run-1", 1, "{}"),
        ),
        (
            sql.SQL(
                "INSERT INTO {} (tenant, run_id, epoch, holder, expires_at)"
                " VALUES (%s, %s, 9, 'me', now())"
            ),
            leases,
            ("globex", "run-2"),
        ),
    ]
    async with asyncio.timeout(TIMEOUT_S):
        async with globex.lease("run-1"):
            await globex.append("run-1", RECORDS[0])
        await new_journal(tenant="acme").append("run-1", RECORDS[0])
        async with await psycopg.AsyncConnection.connect(db.as_app(), autocommit=True) as app:

            async def ask(statement: sql.Composed) -> Any:
                return await (await app.execute(statement)).fetchone()

            count = sql.SQL("SELECT count(*) FROM {}")
            assert await ask(count.format(records)) == (0,)  # no tenant named: no client's rows
            await app.execute(
                "SELECT set_config('meshloop.tenant', 'acme', false),"
                " set_config('meshloop.tenant_key', %s, false)",
                (db.key("acme"),),
            )
            both = sql.SQL("SELECT count(*), min(tenant) FROM {}")
            assert await ask(both.format(records)) == (1, "acme")
            named = sql.SQL("SELECT count(*) FROM {} WHERE tenant = 'globex'")
            assert await ask(named.format(records)) == (0,)
            assert await ask(named.format(leases)) == (0,)  # globex's lease is out of sight
            steal = sql.SQL("UPDATE {} SET holder = 'me', epoch = epoch + 1 WHERE tenant <> 'acme'")
            assert (await app.execute(steal.format(leases))).rowcount == 0
            for statement, table, params in forged:
                with pytest.raises(psycopg.errors.InsufficientPrivilege, match="row-level"):
                    await app.execute(statement.format(table), params)
        assert await globex.load("run-1") == RECORDS[:1]
        assert (await lease_of(db, tenant="globex"))[:2] == (1, None)


async def test_naming_a_tenant_without_its_key_reaches_none_of_its_runs(db, new_journal):
    """Any session of the application's role may set meshloop.tenant to any client, so the
    setting alone proves nothing. Without that client's key (no key, a guess, or another
    client's key) the session reaches none of the tables: it can neither read the client's
    runs, nor add to them (a forged approval), nor take or plant a lease. A session that
    names no tenant sees only the runs of no client."""
    globex = new_journal(tenant="globex")
    records, leases = db.table("records"), db.table("leases")
    approval = Record(seq=1, at=T0, event=ApprovalDecided(call_id="c1", approved=True))
    attempts = [
        (sql.SQL("SELECT count(*) FROM {}").format(records), ()),
        (sql.SQL("SELECT count(*) FROM {}").format(leases), ()),
        (
            sql.SQL(
                "INSERT INTO {} (tenant, run_id, seq, record) VALUES ('globex', 'run-1', 1, %s)"
            ).format(records),
            (dump_record(approval),),
        ),
        (
            sql.SQL(
                "INSERT INTO {} (tenant, run_id, epoch, holder, expires_at)"
                " VALUES ('globex', 'run-2', 1, 'me', now() + interval '1 year')"
            ).format(leases),
            (),
        ),
        (sql.SQL("UPDATE {} SET holder = 'me', epoch = epoch + 1").format(leases), ()),
    ]
    async with asyncio.timeout(TIMEOUT_S):
        await globex.append("run-1", RECORDS[0])
        async with await psycopg.AsyncConnection.connect(db.as_app(), autocommit=True) as app:
            for key in "", "a guess", db.key("acme"):
                await app.execute(
                    "SELECT set_config('meshloop.tenant', 'globex', false),"
                    " set_config('meshloop.tenant_key', %s, false)",
                    (key,),
                )
                for statement, params in attempts:
                    with pytest.raises(psycopg.errors.InsufficientPrivilege, match="not its key"):
                        await app.execute(statement, params)
            await app.execute("SELECT set_config('meshloop.tenant', '', false)")
            cur = await app.execute(sql.SQL("SELECT count(*) FROM {}").format(records))
            assert await cur.fetchone() == (0,)
        assert await globex.load("run-1") == RECORDS[:1]
        assert await lease_of(db, "run-2", "globex") is None


async def test_a_forged_approval_cannot_make_another_clients_run_pay(db, new_journal):
    """The attack end to end. Globex's run waits for a person to approve a payment. A session
    of the application's role names globex, holding acme's key, and writes an approval into
    that run. Without keys the insert went in, and the run paid on its next resume with
    nobody approving; now the insert is refused, and the run still waits."""
    paid: list[int] = []

    @tool(requires_approval=True)
    async def pay(amount: int) -> str:
        """Pay an amount in USD."""
        paid.append(amount)
        return "paid"

    llm = FakeLLM(calls(call("pay", {"amount": 5}, id="c1")), reply("Paid $5."))
    agent = Agent("fake", provider=llm, tools=[pay], journal=new_journal(tenant="globex"))
    async with asyncio.timeout(TIMEOUT_S):
        first = await agent.arun("pay 5", run_id="post-7")
        assert first.stop_reason is StopReason.NEEDS_APPROVAL
        waiting = await new_journal(tenant="globex").load("post-7")
        forged = Record(seq=len(waiting), at=T0, event=ApprovalDecided(call_id="c1", approved=True))
        async with await psycopg.AsyncConnection.connect(db.as_app(), autocommit=True) as app:
            await app.execute(
                "SELECT set_config('meshloop.tenant', 'globex', false),"
                " set_config('meshloop.tenant_key', %s, false)",
                (db.key("acme"),),
            )
            with pytest.raises(psycopg.errors.InsufficientPrivilege):
                await app.execute(
                    sql.SQL(
                        "INSERT INTO {} (tenant, run_id, seq, record)"
                        " VALUES ('globex', 'post-7', %s, %s)"
                    ).format(db.table("records")),
                    (forged.seq, dump_record(forged)),
                )
        again = await agent.arun(run_id="post-7")
        assert again.stop_reason is StopReason.NEEDS_APPROVAL
    assert paid == []


LOCK_MODES = [
    "ACCESS SHARE",
    "ROW SHARE",
    "ROW EXCLUSIVE",
    "SHARE UPDATE EXCLUSIVE",
    "SHARE",
    "SHARE ROW EXCLUSIVE",
    "EXCLUSIVE",
    "ACCESS EXCLUSIVE",
]


async def test_no_table_lock_the_applications_role_may_take_holds_up_a_client(
    db, new_journal, caplog
):
    """A session of the application's role, naming no tenant, takes every lock it is allowed
    on every table of the journal. (With UPDATE on the whole leases table it could take ACCESS
    EXCLUSIVE there, and stall every client at once.) While it holds each one, a client's
    journal still takes a lease, appends, renews, loads and releases, with a short
    lock_timeout."""
    acme = new_journal(lease_ttl=1.5, renew_every=0.1, lock_timeout=0.3)
    taken: list[str] = []
    with caplog.at_level(logging.WARNING, logger="meshloop.journal_postgres"):
        async with asyncio.timeout(4 * TIMEOUT_S):
            await acme.load("warm-up")  # connected, and its checks have run
            async with await psycopg.AsyncConnection.connect(db.as_app(), autocommit=True) as app:
                for table in "records", "leases", "layout", "tenant_keys":
                    for mode in LOCK_MODES:
                        await app.execute("BEGIN")
                        try:
                            await app.execute(
                                sql.SQL("LOCK TABLE {} IN " + mode + " MODE").format(
                                    db.table(table)
                                )
                            )
                        except psycopg.errors.InsufficientPrivilege:
                            await app.execute("ROLLBACK")
                            continue
                        taken.append(f"{table}: {mode}")
                        run_id = f"run-{len(taken)}"
                        try:
                            async with acme.lease(run_id):
                                await acme.append(run_id, log_of(run_id, 1)[0])
                                await asyncio.sleep(0.25)  # two renewals, or so
                                assert await acme.load(run_id) == log_of(run_id, 1)
                        finally:
                            await app.execute("ROLLBACK")
    assert taken == [
        "records: ACCESS SHARE",
        "records: ROW SHARE",
        "records: ROW EXCLUSIVE",
        "leases: ACCESS SHARE",
        "leases: ROW SHARE",
        "leases: ROW EXCLUSIVE",
        "layout: ACCESS SHARE",
    ]
    assert "could not" not in caplog.text  # no renewal and no release failed either


# A table, and a lock on it that the application's role may hold: through its INSERT, or as
# the lock of a statement it may never run, only PREPAREd.
QUEUED = [
    pytest.param("leases", "LOCK TABLE {table} IN ROW EXCLUSIVE MODE", id="the leases"),
    pytest.param("tenant_keys", "PREPARE drop_keys AS DELETE FROM {table}", id="the keys"),
]


@pytest.mark.parametrize(("table", "hold"), QUEUED)
async def test_a_lock_request_left_waiting_costs_a_client_time_never_a_wrong_write(
    db, new_journal, table, hold
):
    """A lock request that has to wait holds up every later request that conflicts with it,
    and CREATE RULE asks for its table's strongest lock before Postgres checks that the
    caller owns the table. So two sessions of the application's role, with no tenant and no
    key, can stall one of the journal's tables: one holds a lock it is allowed, and the other
    asks for a rule there, which waits behind it. Meanwhile a client's lease() fails after
    its lock_timeout with StorageError, which says it waited for a whole table, not for the
    run (every run waits the same); the keys' table stalls every key check, inside the
    take. Once the sessions go, the rule is refused and the client works again: the stall
    costs time, never a wrong write. (Any role may do the same to Postgres's own catalogs,
    and so to every client of the database: ADR 0008, decision 5.)"""
    journal = new_journal(lock_timeout=0.5)
    names = {"table": db.table(table)}
    async with asyncio.timeout(TIMEOUT_S):
        await journal.load("warm-up")  # connected, and its checks have run
        async with (
            await psycopg.AsyncConnection.connect(db.as_app(), autocommit=True) as holder,
            await psycopg.AsyncConnection.connect(db.as_app(), autocommit=True) as asker,
        ):
            await holder.execute("BEGIN")
            await holder.execute(sql.SQL(hold).format(**names))
            await asker.execute("SET statement_timeout = '15s'")  # should this test fail
            rule = asyncio.create_task(
                asker.execute(
                    sql.SQL("CREATE RULE stall AS ON INSERT TO {table} DO INSTEAD NOTHING").format(
                        **names
                    )
                )
            )
            try:
                await lock_waited_for(db, table)  # the rule's request waits
                started = time.monotonic()
                with pytest.raises(StorageError, match="lock on a whole table") as caught:
                    async with journal.lease("run-1"):
                        pass
                assert isinstance(caught.value.__cause__, psycopg.errors.LockNotAvailable)
                assert time.monotonic() - started < 4  # its lock_timeout, and the release's
            finally:
                await holder.execute("ROLLBACK")
                (refused,) = await asyncio.gather(rule, return_exceptions=True)
            assert isinstance(refused, psycopg.errors.InsufficientPrivilege), refused
            assert "must be owner" in str(refused)  # it got its lock at last, and nothing else
        async with journal.lease("run-1"):
            await journal.append("run-1", RECORDS[0])
        assert await journal.load("run-1") == RECORDS[:1]


async def test_a_wrong_key_is_refused_and_a_new_key_replaces_the_old(db, new_journal):
    """A journal whose key is not its tenant's is ConfigError at its first use, never an
    empty log, and the message never repeats the key. new_tenant_key() replaces a tenant's
    key: the old one stops working at once, even on a connection that is open. The database
    keeps only each key's SHA-256."""
    old = db.key("acme")
    async with asyncio.timeout(TIMEOUT_S):
        with pytest.raises(ConfigError, match=r"tenant 'acme'.*not its key") as caught:
            await new_journal(tenant_key="a guess").load("run-1")
        assert "a guess" not in str(caught.value)
        journal = new_journal()
        await journal.append("run-1", RECORDS[0])
        new = await new_tenant_key(db.as_owner(), "acme", db.schema)
        assert new != old
        with pytest.raises(StorageError, match="not its key"):  # its open connection
            await journal.load("run-1")
        with pytest.raises(ConfigError, match="not its key"):  # a new connection checks first
            await journal.load("run-1")
        assert await new_journal(tenant_key=new).load("run-1") == RECORDS[:1]
        async with await db.admin() as admin:
            cur = await admin.execute(
                sql.SQL("SELECT tenant, key_sha256 FROM {}").format(db.table("tenant_keys"))
            )
            assert await cur.fetchall() == [("acme", hashlib.sha256(new.encode()).digest())]


async def test_a_table_of_the_applications_own_cannot_stand_in_for_the_keys(db, new_journal):
    """tenant() runs as the owner, so what it reads must be the owner's table. Its body
    names the table with its schema, and its search_path is pg_catalog, then pg_temp (left
    out, pg_temp would be searched first): a temporary tenant_keys table that the
    application's role makes, holding a key of its own choosing and readable by the owner,
    is never read."""
    async with asyncio.timeout(TIMEOUT_S):
        await new_journal(tenant="globex").append("run-1", RECORDS[0])
        async with await psycopg.AsyncConnection.connect(db.as_app(), autocommit=True) as app:
            await app.execute("CREATE TEMP TABLE tenant_keys (tenant text, key_sha256 bytea)")
            await app.execute("INSERT INTO tenant_keys VALUES ('globex', sha256('mine'))")
            await app.execute(
                sql.SQL("GRANT SELECT ON pg_temp.tenant_keys TO {}").format(
                    sql.Identifier(db.owner)
                )
            )
            await app.execute(
                "SELECT set_config('meshloop.tenant', 'globex', false),"
                " set_config('meshloop.tenant_key', 'mine', false)"
            )
            with pytest.raises(psycopg.errors.InsufficientPrivilege, match="not its key"):
                await app.execute(sql.SQL("SELECT count(*) FROM {}").format(db.table("records")))


async def test_the_owner_is_held_to_the_policies_and_a_superuser_is_not(db, new_journal):
    """FORCE ROW LEVEL SECURITY holds the tables' owner to the policies too, but the owner
    may turn FORCE off, and a superuser or any role with BYPASSRLS is never held to them: it
    sees every row, with no tenant named and no key. Keep all three away from the
    application."""
    async with asyncio.timeout(TIMEOUT_S):
        await new_journal(tenant="acme").append("run-1", RECORDS[0])
        await new_journal(tenant="globex").append("run-1", RECORDS[0])
        count = sql.SQL("SELECT count(*) FROM {}").format(db.table("records"))
        async with await psycopg.AsyncConnection.connect(db.as_owner(), autocommit=True) as owner:
            assert await (await owner.execute(count)).fetchone() == (0,)
            await owner.execute(
                "SELECT set_config('meshloop.tenant', 'acme', false),"
                " set_config('meshloop.tenant_key', %s, false)",
                (db.key("acme"),),
            )
            assert await (await owner.execute(count)).fetchone() == (1,)
            await owner.execute("BEGIN")
            await owner.execute(
                sql.SQL("ALTER TABLE {} NO FORCE ROW LEVEL SECURITY").format(db.table("records"))
            )
            assert await (await owner.execute(count)).fetchone() == (2,)
            await owner.execute("ROLLBACK")
        bypass = db.another_role("bypass")
        async with await db.admin() as admin:
            assert await (await admin.execute(count)).fetchone() == (2,)
            await admin.execute(
                sql.SQL("CREATE ROLE {} NOLOGIN BYPASSRLS").format(sql.Identifier(bypass))
            )
            await admin.execute(
                sql.SQL("GRANT USAGE ON SCHEMA {} TO {}").format(
                    sql.Identifier(db.schema), sql.Identifier(bypass)
                )
            )
            await admin.execute(
                sql.SQL("GRANT SELECT ON {} TO {}").format(
                    db.table("records"), sql.Identifier(bypass)
                )
            )
        as_bypass = db.as_superuser(options=f"-c role={bypass}")
        async with await psycopg.AsyncConnection.connect(as_bypass, autocommit=True) as conn:
            cur = await conn.execute(
                "SELECT rolsuper, rolbypassrls FROM pg_roles WHERE rolname = current_user"
            )
            assert await cur.fetchone() == (False, True)  # not a superuser
            assert await (await conn.execute(count)).fetchone() == (2,)


# ---- 9. Failures --------------------------------------------------------------------------------


async def test_a_connection_ended_while_idle_is_replaced_without_an_error(db, new_journal):
    """A database restart or a proxy ends an idle connection without telling the journal.
    BEGIN finds it gone before anything ran on it, so the journal opens a new one."""
    journal = new_journal()
    async with asyncio.timeout(TIMEOUT_S):
        await journal.append("run-1", RECORDS[0])
        [pid] = await sessions_of(db)
        await end_session(db, pid)
        await journal.append("run-1", RECORDS[1])
        assert await journal.load("run-1") == RECORDS[:2]
        assert pid not in await sessions_of(db)


async def test_a_connection_ended_in_the_middle_of_an_append_stores_nothing(db, new_journal):
    """The row was inserted, the commit never came: StorageError, caused by the psycopg
    error, and no part of the record is stored. Retrying the same append stores it once."""
    journal = new_journal()
    async with asyncio.timeout(TIMEOUT_S):
        for record in RECORDS[:3]:
            await journal.append("run-1", record)
        async with inserts_stall_at(db, 3):
            appending = asyncio.create_task(journal.append("run-1", RECORDS[3]))
            await end_session(db, await waiting_session(db))
            with pytest.raises(StorageError, match="Retrying the same append is safe") as caught:
                await appending
            assert isinstance(caught.value.__cause__, psycopg.OperationalError)
        assert await journal.load("run-1") == RECORDS[:3]
        await journal.append("run-1", RECORDS[3])
        await journal.append("run-1", RECORDS[3])  # a retry of the retry
        assert await journal.load("run-1") == RECORDS[:4]


async def test_a_statement_stuck_behind_a_lock_gives_up_after_lock_timeout(db, new_journal):
    journal = new_journal(lock_timeout=0.2)
    async with asyncio.timeout(TIMEOUT_S):
        async with journal.lease("run-1"):
            pass  # the lease row exists
        async with lease_row_locked(db):
            started = time.monotonic()
            with pytest.raises(StorageError) as caught:
                await journal.append("run-1", RECORDS[0])
            assert time.monotonic() - started < 2
            assert isinstance(caught.value.__cause__, psycopg.errors.LockNotAvailable)
        await journal.append("run-1", RECORDS[0])
        assert await journal.load("run-1") == RECORDS[:1]


async def test_a_retry_parses_nothing_inside_its_transaction(db, new_journal, monkeypatch):
    """The database ends a transaction that sits idle for lock_timeout, and a parse of a
    large stored record could take that long. So a retry compares texts first: the same text
    is the same record, with nothing to parse. A stored text that differs (another writer's
    spacing, here) is parsed after COMMIT. Here every parse takes 0.5 s, longer than the
    journal's lock_timeout of 0.2 s, and both retries succeed."""
    journal = new_journal(lock_timeout=0.2)

    def slow_load_record(text: str) -> Record:
        time.sleep(0.5)  # it holds up the event loop too, as parsing a large record does
        return load_record(text)

    respaced = json.dumps(json.loads(dump_record(RECORDS[1])), indent=1)
    async with asyncio.timeout(TIMEOUT_S):
        await journal.append("run-1", RECORDS[0])
        await store_rows(db, [(1, respaced)])
        with monkeypatch.context() as patch:
            patch.setattr("meshloop.journal_postgres.load_record", slow_load_record)
            await journal.append("run-1", RECORDS[0])  # the same text
            await journal.append("run-1", RECORDS[1])  # the same record, other text
        assert await journal.load("run-1") == RECORDS[:2]


@pytest.mark.parametrize("default", ["repeatable read", "serializable"])
async def test_every_transaction_is_read_committed_whatever_the_default(db, new_journal, default):
    """The take and the append are written for READ COMMITTED: each statement sees what other
    transactions committed before it started. A role or a database may default to a stricter
    level, so each transaction names its own. Here the application's role, and the owner's
    sessions, default to a stricter one. Every transaction still runs at read committed; of
    two workers taking one lease at the same moment, one wins and the other is told the run
    is busy, never a serialization failure; and installs racing on a schema all succeed."""
    async with await db.admin() as admin:
        await admin.execute(
            sql.SQL("ALTER ROLE {} SET default_transaction_isolation = {}").format(
                sql.Identifier(db.app), sql.Literal(default)
            )
        )
    first, second = new_journal(), new_journal()
    owner = db.as_superuser(
        options=f"-c role={db.owner} -c default_transaction_isolation="
        + default.replace(" ", "\\ "),  # a space in options is escaped with a backslash
    )
    done = asyncio.Event()

    async def take(journal: PostgresJournal) -> str:
        async with journal.lease("run-1"):
            await done.wait()
            return "taken"

    async with asyncio.timeout(TIMEOUT_S):
        seen = []
        for kind in {}, {"read_only": True}, {"renewal": True}:
            async with first._transaction(**kind) as conn:
                cur = await conn.execute(
                    "SELECT current_setting('default_transaction_isolation'),"
                    " current_setting('transaction_isolation')"
                )
                seen.append(await cur.fetchone())
        assert seen == [(default, "read committed")] * 3

        async with first.lease("run-1"):
            pass  # the run's lease row exists: epoch 1, released
        async with lease_row_locked(db):
            takes = [asyncio.create_task(take(journal)) for journal in (first, second)]
            await waiting_sessions(db, 2)  # both wait for the row
        await asyncio.wait(takes, return_when=asyncio.FIRST_COMPLETED)
        done.set()
        outcomes = await asyncio.gather(*takes, return_exceptions=True)
        assert sorted(type(outcome).__name__ for outcome in outcomes) == ["RunBusyError", "str"]

        schema = db.another_schema("strict")
        installs = [install(owner, schema, grant_to=db.app) for _ in range(4)]
        assert await asyncio.gather(*installs) == [LAYOUT] * 4


# Defaults that a role may set for its own sessions, each of which stopped every journal.
ROLE_DEFAULTS = [
    pytest.param("default_transaction_read_only = on", id="read-only transactions"),
    pytest.param("row_security = off", id="row-level security off"),
    pytest.param("IntervalStyle = iso_8601", id="intervals in ISO 8601"),
    pytest.param("quote_all_identifiers = on", id="every name quoted"),
]


@pytest.mark.parametrize("default", ROLE_DEFAULTS)
async def test_a_default_the_applications_role_sets_for_itself_stops_no_client(
    db, new_journal, default
):
    """Any role may set defaults for its own sessions (ALTER ROLE CURRENT_USER SET ...), and
    every new session of the role starts with them, every client's workers included, until
    someone resets them. Here a session of the application's role, with no tenant and no
    key, sets one that used to stop them all: every write refused in a read-only
    transaction; every statement on the tables failing without row-level security (closed:
    no row shown); the time a busy run's lease has left, an interval that psycopg could not
    read (NotImplementedError); names printed quoted, so that a new connection's checks took
    the tables for ones install() did not make. Each transaction sets what it needs, so a
    client's new journals still take a lease, append, load, and say how long a busy run's
    lease has left."""
    async with asyncio.timeout(TIMEOUT_S):
        async with await psycopg.AsyncConnection.connect(db.as_app(), autocommit=True) as app:
            await app.execute(sql.SQL("ALTER ROLE CURRENT_USER SET " + default))
        holder, other = new_journal(), new_journal()
        async with holder.lease("run-1"):
            await holder.append("run-1", RECORDS[0])
            assert await holder.load("run-1") == RECORDS[:1]
            with pytest.raises(RunBusyError, match=r"runs \d+\.\d s more unless it is renewed"):
                async with other.lease("run-1"):
                    pass
        assert await other.load("run-1") == RECORDS[:1]


async def test_what_a_transaction_sets_ends_with_it_and_an_append_waits_for_the_disk(
    db, new_journal, monkeypatch
):
    """The tenant, its key, the timeouts and the search_path are set for each transaction
    alone, so a connection that a pooler hands to someone else carries none of them. Inside
    one, the search_path is pg_catalog's alone, whatever the role's own, so that no function
    or operator a statement names comes from a schema that others may create objects in.
    synchronous_commit is turned back on in the journal's transactions even where the role
    turned it off: an append must be on disk when it returns. And what the role may set for
    its own sessions and would break the journal is set back inside each transaction, here
    all at once: a transaction that may write, row-level security on, and names printed
    unquoted. What the server writes out about a statement's parameters (the key, a record)
    is pinned for the whole session, at connect, and again in each transaction before its
    first statement is bound: no parameter quoted in an error, and no tree logged. (That
    each pin holds alone, against the statement that carries the key, the tests after
    test_a_failing_call_shows_no_password_even_in_pytests_report show.)"""
    role_defaults = [
        "synchronous_commit = off",
        "search_path = public",
        "default_transaction_read_only = on",
        "row_security = off",
        "quote_all_identifiers = on",
        "log_parameter_max_length_on_error = -1",
        "debug_print_plan = on",
    ]
    async with await db.admin() as admin:
        for default in role_defaults:
            await admin.execute(
                sql.SQL("ALTER ROLE {} SET " + default).format(sql.Identifier(db.app))
            )
    journal = new_journal()
    settings = (
        "SELECT current_setting('meshloop.tenant', true), current_setting('synchronous_commit'),"
        " current_setting('lock_timeout'), current_setting('idle_in_transaction_session_timeout'),"
        " current_setting('meshloop.tenant_key', true) = %s, current_setting('search_path'),"
        " current_setting('transaction_read_only'), current_setting('row_security'),"
        " current_setting('quote_all_identifiers'),"
        " current_setting('log_parameter_max_length_on_error'), current_setting('debug_print_plan')"
    )
    key = db.key("acme")
    seen: list[Any] = []
    real_fence = journal._fence

    async def fence_and_look(conn: Any, run_id: str) -> None:
        await real_fence(conn, run_id)
        seen.append(await (await conn.execute(settings, (key,))).fetchone())

    monkeypatch.setattr(journal, "_fence", fence_and_look)
    async with asyncio.timeout(TIMEOUT_S):
        await journal.append("run-1", RECORDS[0])
        inside = ("acme", "on", "5s", "5s", True, "pg_catalog, pg_temp", "off", "on", "off")
        inside += ("0", "off")
        assert seen == [inside]  # inside the append's transaction
        assert journal._work.conn is not None
        after = await (await journal._work.conn.execute(settings, (key,))).fetchone()
        session = ("", "off", "0", "0", False, "public", "on", "off", "on", "0", "off")
        assert after == session  # the session, once it committed


async def test_a_closed_journal_opens_a_new_connection_when_used_again(new_journal):
    journal = new_journal()
    async with asyncio.timeout(TIMEOUT_S), journal.lease("run-1"):
        await journal.append("run-1", RECORDS[0])
        await journal.aclose()
        await journal.append("run-1", RECORDS[1])  # still the lease's holder, on a new connection
    assert await journal.load("run-1") == RECORDS[:2]


async def test_a_transaction_frozen_halfway_is_ended_and_gives_the_run_back(
    db, new_journal, monkeypatch
):
    """A worker frozen in the middle of an append (a pause, a suspended laptop) holds the
    lease row locked. The database ends a journal transaction that sits idle for
    lock_timeout, so the lock goes, the run can be taken over, and the frozen append, once
    awake, fails without writing; its retry is then fenced out."""
    frozen, driver = new_journal(lock_timeout=0.3), new_journal()
    real_fence = frozen._fence
    froze = asyncio.Event()

    async def fence_then_freeze(conn: Any, run_id: str) -> None:
        await real_fence(conn, run_id)  # the lease row is locked by this transaction now
        if not froze.is_set():
            froze.set()
            await asyncio.sleep(1.0)  # frozen, in the middle of the transaction

    async with asyncio.timeout(TIMEOUT_S), frozen.lease("run-1"):
        monkeypatch.setattr(frozen, "_fence", fence_then_freeze)
        appending = asyncio.create_task(frozen.append("run-1", RECORDS[0]))
        await froze.wait()
        await run_out(db)  # waits for the frozen transaction's lock, until it is ended
        async with driver.lease("run-1"):
            with pytest.raises(StorageError):
                await appending
            with pytest.raises(FencedError):
                await frozen.append("run-1", RECORDS[0])
            assert await driver.load("run-1") == []


async def test_connection_failures_are_storage_errors_that_never_show_the_password(db):
    wrong_database = db.as_app(dbname=f"no_database_{db.tag}")
    wrong_password = db.as_app(password="wrong-password-123")
    async with asyncio.timeout(TIMEOUT_S):
        for conninfo in wrong_database, wrong_password:
            journal = PostgresJournal(
                conninfo, schema=db.schema, tenant="acme", tenant_key=db.key("acme")
            )
            with pytest.raises(StorageError) as caught:
                await journal.load("run-1")
            shown = "".join(traceback.format_exception(caught.value))
            assert passwords_in(shown, db) == []
            assert "wrong-password-123" not in shown
            assert "could not read its log" in shown
            await journal.aclose()


# pytest's report of a failed test, with every argument of every frame in full (the option
# is missing from pytest's oldest releases, which cut each argument to 240 characters).
FULL_REPORT: dict[str, Any] = {"style": "long", "funcargs": True, "chain": True}
if "truncate_args" in inspect.signature(pytest.ExceptionInfo.getrepr).parameters:
    FULL_REPORT["truncate_args"] = False


async def test_a_failing_call_shows_no_password_even_in_pytests_report(db):
    """When a test fails, pytest prints the arguments of every frame of the traceback, and
    install(), new_tenant_key() and a journal each take a connection string. So the strings
    the tests pass hold no password: libpq finds the database's password in PGPASSWORD,
    and the application role's in a passfile of the test's own (tests/throwaway_postgres.py).
    Here each of them fails, and pytest's report of it, every argument printed in full,
    names a connection string and shows neither password, nor a tenant's key: the keys the
    tests use show as <a tenant key> in a repr (tests/throwaway_postgres.py), as the
    journal's constructor, which takes one, fails too."""
    journal = PostgresJournal(
        db.as_app(dbname=f"no_database_{db.tag}"),
        schema=db.schema,
        tenant="acme",
        tenant_key=db.key("acme"),
    )

    async def constructor() -> object:  # lease_ttl too short for its renewals
        return PostgresJournal(
            db.as_app(), schema=db.schema, tenant="acme", tenant_key=db.key("acme"), lease_ttl=1
        )

    failing: dict[str, Callable[[], Awaitable[object]]] = {
        "a journal's constructor": constructor,
        "install()": lambda: install(
            db.as_owner(), db.schema, grant_to=db.another_role("never_made")
        ),
        "new_tenant_key()": lambda: new_tenant_key(
            db.as_owner(), "acme", db.another_schema("never_installed")
        ),
        "a journal's first connection": lambda: journal.load("run-1"),
    }
    async with asyncio.timeout(TIMEOUT_S):
        for name, fail in failing.items():
            with pytest.raises(MeshloopError) as caught:
                await fail()
            report = str(caught.getrepr(**FULL_REPORT))
            assert "conninfo = " in report, name  # the strings were printed
            assert passwords_in(report, db) == [], name
        await journal.aclose()


# ---- What the server writes out about a statement's parameters ------------------------------
# The tenant's key is a parameter of the statement that opens every journal transaction
# (_SETTINGS), and each record is one of its append. Postgres decides what it writes out
# about parameters (in an error's CONTEXT, in a logged plan) when it binds a statement, from
# settings any role may set for itself. The journal pins them before it binds anything, two
# ways (_PINS): in the startup options, and in the message that BEGINs each transaction.

# How the journal's connections reach the server, for the tests below: each way of pinning
# alone, and a pooler that refuses startup options (PgBouncer, unless told to drop them).
PIN_PATHS = [
    pytest.param("both", id="both"),
    pytest.param("startup", id="startup options alone"),
    pytest.param("transaction", id="per-transaction statement alone"),
    pytest.param("refused", id="a pooler refuses the startup options"),
]
REFUSED = (  # PgBouncer's, as libpq reports it
    'connection failed: connection to server at "127.0.0.1", port 6432 failed:'
    " FATAL:  unsupported startup parameter: options"
)
REFUSED_AS_ERROR = REFUSED.replace("FATAL:", "ERROR:")  # the severity older releases give it
BARE_BEGIN = "BEGIN ISOLATION LEVEL READ COMMITTED READ WRITE"
BARE_BEGIN_READ_ONLY = "BEGIN ISOLATION LEVEL READ COMMITTED READ ONLY"
# Sent only on the connections the tests listen to (in their connection string), never as a
# role's default: the server then sends them what it logs, as notices.
LISTEN = "-c client_min_messages=log"


def flat(text: str) -> str:
    return "".join(text.split())


def as_node_dump(text: str) -> str:
    """How the server prints a text constant in a logged tree: each byte as a signed decimal.
    Without whitespace, since the printer breaks its long lines anywhere, even in a number."""
    return flat(" ".join(str(b if b < 128 else b - 256) for b in text.encode()))


def secrets_shown(text: str, db: Database, *records: str) -> list[str]:
    """Which secrets ``text`` shows, by name, as text or as a logged tree prints them, never
    the secrets themselves (an assert prints both sides): every password and key, and the
    text of each of ``records``."""
    found = passwords_in(text, db)
    found += [
        f"{tenant}'s key, in a tree"
        for (_, tenant), key in db.keys.items()
        if as_node_dump(key) in flat(text)
    ]
    found += [
        f"record {i}"
        for i, record in enumerate(records)
        if record in text or as_node_dump(record) in flat(text)
    ]
    return found


def observe(monkeypatch: pytest.MonkeyPatch, path: str, refusal: str = REFUSED) -> list[str]:
    """Every notice the server sends the journal's connections, from the moment each opens:
    the list returned fills as they come (an observer that sends nothing). And ``path``, the
    way the journal's connections pin what the server writes out about parameters:
    "startup" leaves the per-transaction statement out (a BEGIN alone); "transaction" takes
    the pins out of the startup options, as a pooler that drops startup options does;
    "refused" refuses a connection whose startup options hold them, as PgBouncer does, with
    ``refusal``."""
    heard: list[str] = []
    real = psycopg.AsyncConnection.connect.__func__

    async def connect(cls: Any, conninfo: str = "", **kwargs: Any) -> Any:
        # Only the journal's connections (install()'s, new_tenant_key()'s and a journal's)
        # are touched: the test's own, a corner's teardown among them, go through as they are.
        journals = kwargs.get("application_name") == "meshloop-journal"
        options = kwargs.get("options", "")
        if journals and module._PIN_OPTIONS and module._PIN_OPTIONS in options:
            if path == "transaction":
                kwargs["options"] = options.replace(module._PIN_OPTIONS, "").strip()
            elif path == "refused":
                raise psycopg.OperationalError(refusal)
        conn = await real(cls, conninfo, **kwargs)
        if journals:
            conn.add_notice_handler(
                lambda d: heard.append(f"{d.message_primary} {d.message_detail} {d.context}")
            )
        return conn

    monkeypatch.setattr(psycopg.AsyncConnection, "connect", classmethod(connect))
    if path == "startup":
        monkeypatch.setattr(module, "_BEGIN", BARE_BEGIN)
        monkeypatch.setattr(module, "_BEGIN_READ_ONLY", BARE_BEGIN_READ_ONLY)
    return heard


async def set_for_my_role(db: Database, *defaults: str) -> None:
    """A session of the application's role, with no tenant and no key, makes ``defaults``
    the defaults of every new session of its role (dropped with the role)."""
    async with await psycopg.AsyncConnection.connect(db.as_app(), autocommit=True) as app:
        for default in defaults:
            await app.execute(sql.SQL("ALTER ROLE CURRENT_USER SET " + default))


@contextlib.asynccontextmanager
async def cancelling_sleepers(db: Database) -> AsyncIterator[Callable[[int], Awaitable[None]]]:
    """A session of the application's role, with no tenant and no key, that cancels its
    role's statements while they sleep (pg_cancel_backend: a role may cancel its own
    role's sessions). ``await cancel(n)`` returns once it has cancelled n more of them."""
    wanted = asyncio.Queue[tuple[int, asyncio.Future[None]]]()

    async def canceller() -> None:
        async with await psycopg.AsyncConnection.connect(db.as_app(), autocommit=True) as app:
            while True:
                count, done = await wanted.get()
                while count > 0:
                    cur = await app.execute(
                        "SELECT count(*) FILTER (WHERE pg_cancel_backend(pid))"
                        " FROM pg_stat_activity WHERE usename = current_user"
                        " AND pid <> pg_backend_pid() AND wait_event = 'PgSleep'"
                    )
                    row = await cur.fetchone()
                    count -= row[0] if row is not None else 0
                    await asyncio.sleep(0.01)
                done.set_result(None)

    async def cancel(count: int) -> None:
        done = asyncio.get_running_loop().create_future()
        await wanted.put((count, done))
        await done

    task = asyncio.create_task(canceller())
    try:
        yield cancel
    finally:
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task


@pytest.mark.parametrize("path", PIN_PATHS)
async def test_a_cancel_of_the_statement_that_carries_the_key_shows_it_nowhere(
    db, monkeypatch, caplog, path
):
    """log_parameter_max_length_on_error decides how much of each parameter an error quotes
    ("unnamed portal with parameters: $1 = ..."), and any role may set it for itself: here
    a session of the application's role, with no tenant and no key, makes -1 (all of it)
    the default of every session of the role. Then it cancels the statement that hands the
    tenant's key to the server while it runs. Postgres builds the quoted text when it binds
    the statement, so until the fourth check, which set the pin inside that very statement,
    the key reached the journal's StorageError, its logged warnings, and the server's log,
    which logs the same error (V2-1). To land each cancel inside that statement, the test
    makes it sleep at its end, after every set_config of it has run. The cancelled
    statements: a journal's first, while it checks its new connection, and then its
    renewals'. The key is in no error (nor its cause, nor pytest's full report of it), no
    line the journal logs, and no notice the server sends, by each way of pinning alone."""
    await set_for_my_role(db, "log_parameter_max_length_on_error = -1")
    heard = observe(monkeypatch, path)
    monkeypatch.setattr(module, "_SETTINGS", module._SETTINGS + ", pg_catalog.pg_sleep(0.2)")
    journal = PostgresJournal(
        db.as_app(options=LISTEN),
        schema=db.schema,
        tenant="acme",
        tenant_key=db.key("acme"),
        lease_ttl=5.0,
        renew_every=0.3,
        lock_timeout=1.0,
    )
    try:
        with caplog.at_level(logging.DEBUG, logger="meshloop.journal_postgres"):
            async with asyncio.timeout(TIMEOUT_S), cancelling_sleepers(db) as cancel:
                loading = asyncio.create_task(journal.load("run-1"))
                await cancel(1)
                with pytest.raises(StorageError) as caught:
                    await loading
                assert isinstance(caught.value.__cause__, psycopg.errors.QueryCanceled)
                shown = "".join(traceback.format_exception(caught.value))
                assert secrets_shown(shown, db) == []
                assert secrets_shown(caught.value.__cause__.diag.context or "", db) == []
                assert secrets_shown(str(caught.getrepr(**FULL_REPORT)), db) == []

                async with journal.lease("run-1"):
                    await cancel(2)  # two renewals, each on a new connection's check
                    await renewals_open(journal)  # a third went through
        failed = [r.getMessage() for r in caplog.records if "could not renew" in r.getMessage()]
        assert len(failed) >= 2 and all("canceling statement" in line for line in failed)
        assert secrets_shown(caplog.text, db) == []
        assert secrets_shown("\n".join(heard), db) == []
        refused = "refused the journal's startup options" in caplog.text
        assert refused == (path == "refused")
    finally:
        await journal.aclose()


@pytest.mark.parametrize("path", PIN_PATHS)
async def test_no_tree_the_server_logs_holds_a_key_or_a_record(db, monkeypatch, caplog, path):
    """debug_print_plan (and debug_print_parse, debug_print_rewritten) makes the server log
    each statement's tree at LOG, which its log keeps, and any role may set it for itself.
    Postgres plans a statement sent with parameters when it binds it, with their values in
    the plan as constants. So until the fourth check a session of the application's role,
    with no tenant and no key, could make the server log every client's key, in every
    transaction, and every record appended, with no error at all (V2-2). Here it makes all
    three the default of its role's sessions. The test hears what the server logs on the
    connections it listens to (client_min_messages=log in their connection string): a plain
    connection of the role hears the plan of its statement, with the parameter's value in
    it, and a journal's connections, through a lease, its renewals, an append and its
    retry, and a load, hear neither the key nor the record, by each way of pinning alone."""
    await set_for_my_role(
        db, "debug_print_parse = on", "debug_print_rewritten = on", "debug_print_plan = on"
    )
    heard = observe(monkeypatch, path)
    value, control = "a value that only a logged plan shows", list[str]()
    async with asyncio.timeout(TIMEOUT_S):
        async with await psycopg.AsyncConnection.connect(
            db.as_app(options=LISTEN), autocommit=True
        ) as plain:
            plain.add_notice_handler(lambda d: control.append(f"{d.message_detail}"))
            await plain.execute("SELECT %s::text", (value,))
        assert secrets_shown("\n".join(control), db, value) == ["record 0"]  # it hears plans

        journal = PostgresJournal(
            db.as_app(options=LISTEN),
            schema=db.schema,
            tenant="acme",
            tenant_key=db.key("acme"),
            lease_ttl=3.0,
            renew_every=0.2,
            lock_timeout=0.5,
        )
        try:
            with caplog.at_level(logging.WARNING, logger="meshloop.journal_postgres"):
                async with journal.lease("run-1"):
                    await journal.append("run-1", RECORDS[0])
                    await journal.append("run-1", RECORDS[0])  # a retry: compared, not written
                    await renewals_open(journal)
                    assert await journal.load("run-1") == RECORDS[:1]
        finally:
            await journal.aclose()
    assert secrets_shown("\n".join(heard), db, dump_record(RECORDS[0])) == []
    if path in ("both", "startup"):
        assert heard == []  # the pins came with the connection: the server logs no tree
    refused = "refused the journal's startup options" in caplog.text
    assert refused == (path == "refused")


@pytest.mark.parametrize(
    "refusal",
    [
        pytest.param(REFUSED, id="FATAL"),
        pytest.param(REFUSED_AS_ERROR, id="ERROR"),
    ],
)
async def test_install_and_a_new_key_work_through_a_pooler_that_refuses_startup_options(
    db, monkeypatch, caplog, refusal
):
    """install() and new_tenant_key() send the pins at connect too, and connect again
    without them, as a journal does, when a pooler refuses startup options, with either
    severity: until the sixth check a refusal sent as an ERROR got no second try, and
    every connection failed (V4-1). The owner's own startup option (it becomes the owner
    with -c role=...) is kept on both tries. The journal after them goes through the same
    pooler."""
    observe(monkeypatch, "refused", refusal)
    tries: list[str] = []
    refusing = psycopg.AsyncConnection.connect.__func__

    async def connect(cls: Any, conninfo: str = "", **kwargs: Any) -> Any:
        tries.append(kwargs.get("options", ""))
        return await refusing(cls, conninfo, **kwargs)

    monkeypatch.setattr(psycopg.AsyncConnection, "connect", classmethod(connect))
    async with asyncio.timeout(TIMEOUT_S):
        with caplog.at_level(logging.WARNING, logger="meshloop.journal_postgres"):
            assert await install(db.as_owner(), db.schema, grant_to=db.app) == LAYOUT
            key = await new_tenant_key(db.as_owner(), "initech", db.schema)
        assert caplog.text.count("refused the journal's startup options") == 2
        becomes = f"-c role={db.owner}"
        assert tries == [f"{becomes} {module._PIN_OPTIONS}", becomes] * 2
        journal = PostgresJournal(db.as_app(), schema=db.schema, tenant="initech", tenant_key=key)
        try:
            await journal.append("run-1", RECORDS[0])
        finally:
            await journal.aclose()
        async with await db.admin() as admin:
            cur = await admin.execute(
                sql.SQL("SELECT tableowner FROM pg_tables WHERE schemaname = %s"), (db.schema,)
            )
            assert {row[0] for row in await cur.fetchall()} == {db.owner}


async def test_a_connection_refused_for_any_other_reason_is_tried_once(db, monkeypatch):
    """Only a refusal of startup options is tried again: a wrong database, or a wrong
    password, is one try, as it was."""
    journal = PostgresJournal(
        db.as_app(dbname=f"no_database_{db.tag}"),
        schema=db.schema,
        tenant="acme",
        tenant_key=db.key("acme"),
    )
    tries: list[str] = []
    real = psycopg.AsyncConnection.connect.__func__

    async def connect(cls: Any, conninfo: str = "", **kwargs: Any) -> Any:
        tries.append(kwargs.get("options", ""))
        return await real(cls, conninfo, **kwargs)

    monkeypatch.setattr(psycopg.AsyncConnection, "connect", classmethod(connect))
    async with asyncio.timeout(TIMEOUT_S):
        with pytest.raises(StorageError, match="could not read its log"):
            await journal.load("run-1")
    assert tries == [module._PIN_OPTIONS]
    await journal.aclose()


async def test_the_callers_startup_options_are_kept_and_the_pins_win(db, monkeypatch):
    """A connection string's startup options (options=...), or else PGOPTIONS, are sent
    as they are, with the pins after them: of two values for one setting, the later wins,
    so a caller's own option cannot undo a pin. The pins hold for the whole session, not
    only inside the journal's transactions, whatever the role's defaults."""
    await set_for_my_role(db, "log_parameter_max_length_on_error = -1", "debug_print_plan = on")
    look = (
        "SELECT current_setting('statement_timeout'), current_setting('application_name'),"
        " current_setting('log_parameter_max_length_on_error'),"
        " current_setting('debug_print_plan')"
    )
    given = {
        "the connection string": db.as_app(
            options="-c statement_timeout=12345 -c log_parameter_max_length_on_error=-1"
        ),
        "PGOPTIONS": db.as_app(),
    }
    monkeypatch.setenv("PGOPTIONS", "-c statement_timeout=54321 -c debug_print_plan=on")
    seen = {}
    async with asyncio.timeout(TIMEOUT_S):
        for where, conninfo in given.items():
            journal = PostgresJournal(
                conninfo, schema=db.schema, tenant="acme", tenant_key=db.key("acme")
            )
            try:
                await journal.load("run-1")
                assert journal._work.conn is not None
                seen[where] = await (await journal._work.conn.execute(look)).fetchone()
            finally:
                await journal.aclose()
    assert seen == {
        "the connection string": ("12345ms", "meshloop-journal", "0", "off"),
        "PGOPTIONS": ("54321ms", "meshloop-journal", "0", "off"),
    }


@pytest.mark.parametrize("path", PIN_PATHS)
async def test_an_error_in_a_transaction_that_writes_shows_neither_the_key_nor_the_record(
    db, monkeypatch, caplog, path
):
    """The same as the cancel above, in a transaction that writes, on a connection already
    checked: the statement that carries the key is cancelled while it runs in an append, and
    then an append waits for a row that another session inserted at its seq and has not
    committed, and gives up after lock_timeout, in the statement that carries the record.
    With the role's default of -1, each error would quote what its statement carries (the
    fifth check found no test of the pins of a transaction that writes, V3-3). Neither the
    key nor the record is in the errors, the lines the journal logs, or the notices."""
    await set_for_my_role(db, "log_parameter_max_length_on_error = -1")
    heard = observe(monkeypatch, path)
    settings, text = module._SETTINGS, dump_record(RECORDS[0])
    journal = PostgresJournal(
        db.as_app(options=LISTEN),
        schema=db.schema,
        tenant="acme",
        tenant_key=db.key("acme"),
        lock_timeout=0.5,
    )

    def shown(caught: pytest.ExceptionInfo[StorageError]) -> list[str]:
        """The secrets the error, its cause, and pytest's full report of it show. (That
        report shows each frame's locals, the record among them, so in it only the key,
        which a repr does not show, is looked for: ADR 0008, decision 5.)"""
        cause = caught.value.__cause__
        assert isinstance(cause, psycopg.Error)
        error = "".join(traceback.format_exception(caught.value)) + (cause.diag.context or "")
        return secrets_shown(error, db, text) + secrets_shown(
            str(caught.getrepr(**FULL_REPORT)), db
        )

    try:
        with caplog.at_level(logging.DEBUG, logger="meshloop.journal_postgres"):
            async with asyncio.timeout(TIMEOUT_S):
                assert await journal.load("run-1") == []  # the connection is open and checked
                # Long, so that the cancel lands in it even on a busy machine: a cancel ends it
                # at once, so it costs no time.
                monkeypatch.setattr(module, "_SETTINGS", settings + ", pg_catalog.pg_sleep(5)")
                async with cancelling_sleepers(db) as cancel:
                    appending = asyncio.create_task(journal.append("run-1", RECORDS[0]))
                    await cancel(1)
                    with pytest.raises(StorageError) as cancelled:
                        await appending
                monkeypatch.setattr(module, "_SETTINGS", settings)
                assert isinstance(cancelled.value.__cause__, psycopg.errors.QueryCanceled)
                assert shown(cancelled) == []

                async with await db.admin() as admin:
                    await admin.execute("BEGIN")
                    await admin.execute(
                        sql.SQL(
                            "INSERT INTO {} (tenant, run_id, seq, record) VALUES (%s, %s, 0, %s)"
                        ).format(db.table("records")),
                        ("acme", "run-1", "{}"),
                    )
                    with pytest.raises(StorageError) as waited:
                        await journal.append("run-1", RECORDS[0])
                    await admin.execute("ROLLBACK")
                assert isinstance(waited.value.__cause__, psycopg.errors.LockNotAvailable)
                assert shown(waited) == []
                await journal.append("run-1", RECORDS[0])  # and then it is stored
        assert secrets_shown(caplog.text, db, text) == []
        assert secrets_shown("\n".join(heard), db, text) == []
        refused = "refused the journal's startup options" in caplog.text
        assert refused == (path == "refused")
    finally:
        await journal.aclose()


# What the application's role may name as a library that every new session of its role loads
# (local_preload_libraries): a name that does not exist makes each connection of the role
# fail with a FATAL that quotes it, newlines and quotes and all.
LIBRARIES = [
    pytest.param("unsupported startup parameter", id="a name"),
    pytest.param("x\nFATAL:  unsupported startup parameter: options", id="a line of its own"),
    pytest.param("x\nERROR:  unsupported startup parameter: options", id="a line, as an ERROR"),
    pytest.param('x": y\nFATAL:  unsupported startup parameter: options', id="with a quote"),
]


@pytest.mark.parametrize("library", LIBRARIES)
async def test_a_role_cannot_pass_its_own_failure_off_as_a_pooler_refusing_startup_options(
    db, monkeypatch, caplog, library
):
    """Only a pooler's refusal of the startup options gets a second try without them. A
    session of the application's role, with no tenant and no key, can make every new
    connection of its role fail with a FATAL that quotes a name it chose (a default of
    local_preload_libraries). Until the fifth check, a name that said "startup parameter"
    made a journal take that for a pooler's refusal, connect again without the startup
    options, and log a warning that blamed a pooler (V3-2). The server's closing quote
    always follows the name, so even a name that holds a whole line of a pooler's refusal
    is no refusal: one try, and the server's error."""
    key = db.key("acme")
    async with await psycopg.AsyncConnection.connect(db.as_app(), autocommit=True) as app:
        await app.execute(
            sql.SQL("ALTER ROLE CURRENT_USER SET local_preload_libraries = {}").format(
                sql.Literal(library)
            )
        )
    tries: list[str] = []
    real = psycopg.AsyncConnection.connect.__func__

    async def connect(cls: Any, conninfo: str = "", **kwargs: Any) -> Any:
        tries.append(kwargs.get("options", ""))
        return await real(cls, conninfo, **kwargs)

    monkeypatch.setattr(psycopg.AsyncConnection, "connect", classmethod(connect))
    journal = PostgresJournal(db.as_app(), schema=db.schema, tenant="acme", tenant_key=key)
    try:
        with caplog.at_level(logging.WARNING, logger="meshloop.journal_postgres"):
            async with asyncio.timeout(TIMEOUT_S):
                with pytest.raises(StorageError, match="could not access file"):
                    await journal.load("run-1")
        assert tries == [module._PIN_OPTIONS]
        assert "refused the journal's startup options" not in caplog.text
    finally:
        await journal.aclose()
        async with await db.admin() as admin:
            await admin.execute(sql.SQL("ALTER ROLE {} RESET ALL").format(sql.Identifier(db.app)))


# How a caller gives its own startup options, and what the journal then passes to libpq on
# each try, through a pooler that refuses startup options (None: no options= at all).
NOWHERE = "host=127.0.0.1 port=1 dbname=nowhere user=nobody"  # never reached: see below
OWN_OPTIONS = [
    pytest.param(
        NOWHERE + " service=svc", {}, [None], id="a service, named in the connection string"
    ),
    pytest.param(
        NOWHERE,
        {"PGSERVICE": "svc", "PGOPTIONS": "-c statement_timeout=2"},
        [None],
        id="a service, named in PGSERVICE, and PGOPTIONS",
    ),
    pytest.param(
        NOWHERE + " service=svc options='-c statement_timeout=1'",
        {},
        ["-c statement_timeout=1 {pins}", "-c statement_timeout=1"],
        id="a service, and the string's own options",
    ),
    pytest.param(
        NOWHERE + " options=''",
        {"PGOPTIONS": "-c statement_timeout=2"},
        ["{pins}", None],
        id="an empty options= in the string, and PGOPTIONS",
    ),
    pytest.param(
        NOWHERE,
        {"PGOPTIONS": "-c statement_timeout=2"},
        ["-c statement_timeout=2 {pins}", "-c statement_timeout=2"],
        id="PGOPTIONS alone",
    ),
]


@pytest.mark.parametrize(("conninfo", "env", "expected"), OWN_OPTIONS)
async def test_libpq_reads_a_service_files_startup_options_as_it_would_without_the_journal(
    monkeypatch, conninfo, env, expected
):
    """libpq takes a connection's startup options from the connection string (an empty
    options= too), or else from the service it names (service=, or PGSERVICE), or else
    from PGOPTIONS, and any options= it is passed replaces all three. Until the fifth check
    the journal always passed one, so a service file's startup options were dropped, and
    PGOPTIONS used in their place (V3-1). Where a service is named and the string gives no
    options, the journal now passes none, and libpq reads the service file as it would; that
    connection has the per-transaction pins alone, which hold alone (the tests above, by
    path). A service's file is not read here: libpq looks for it in a folder fixed when it
    was built. The network guard allows no connection that names a service, so these
    connections stop at psycopg's connect(), each refused as a pooler refuses startup
    options: a second try comes only after a refusal of the pins."""
    monkeypatch.delenv("PGOPTIONS", raising=False)
    monkeypatch.delenv("PGSERVICE", raising=False)
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    tries: list[str | None] = []

    async def connect(cls: Any, conninfo: str = "", **kwargs: Any) -> Any:
        tries.append(kwargs.get("options"))
        raise psycopg.OperationalError(REFUSED)

    monkeypatch.setattr(psycopg.AsyncConnection, "connect", classmethod(connect))
    journal = PostgresJournal(conninfo, schema="mlt_nowhere", tenant="acme", tenant_key="k")
    with pytest.raises(StorageError, match="unsupported startup parameter"):
        await journal.load("run-1")
    await journal.aclose()
    with pytest.raises(StorageError, match="unsupported startup parameter"):
        await install(conninfo, "mlt_nowhere")
    pinned = [None if each is None else each.format(pins=module._PIN_OPTIONS) for each in expected]
    assert tries == pinned * 2


def attempts(*failures: str) -> str:
    """psycopg's message when a host's every address failed (localhost: ::1, then
    127.0.0.1): the last failure, then each, in the order they were tried."""
    tried = [
        f"- host: 'localhost', port: '6432', hostaddr: '{address}': {failure}"
        for address, failure in zip(["::1", "127.0.0.1"], failures, strict=True)
    ]
    return "\n".join(
        [failures[-1], "Multiple connection attempts failed. All failures were:", *tried]
    )


NOT_LISTENING = (
    'connection failed: connection to server at "::1", port 6432 failed: Connection refused'
    "\n\tIs the server running on that host and accepting TCP/IP connections?"
)
FAILED_AT = 'connection failed: connection to server at "127.0.0.1", port 5432 failed: FATAL:  '
# What a connection's failure may read like, and whether the journal takes it for a pooler
# refusing its startup options (a second try, without them).
FAILURES = [
    pytest.param(REFUSED, True, id="a pooler's refusal, FATAL"),
    pytest.param(REFUSED_AS_ERROR, True, id="a pooler's refusal, ERROR"),
    pytest.param(attempts(NOT_LISTENING, REFUSED_AS_ERROR), True, id="refused by the last address"),
    pytest.param(attempts(REFUSED, REFUSED), True, id="refused by both addresses"),
    # A limit (ADR 0008, decision 5): the next address's text follows the refusal, and a
    # role's name could be followed by text just like it.
    pytest.param(attempts(REFUSED, NOT_LISTENING), False, id="refused by an earlier address"),
    # The application's role names a library (local_preload_libraries) that holds a line
    # of a pooler's refusal; the server's closing quote follows the name, in each language.
    pytest.param(
        FAILED_AT + 'could not access file "$libdir/plugins/x\nERROR:  unsupported startup'
        ' parameter: options": No such file or directory',
        False,
        id="a role's library name, the server in English",
    ),
    pytest.param(
        FAILED_AT + "konnte nicht auf Datei »$libdir/plugins/x\nFATAL:  unsupported startup"
        " parameter: options« zugreifen: Datei oder Verzeichnis nicht gefunden",
        False,
        id="a role's library name, the server in German",
    ),
    pytest.param(
        FAILED_AT + "n'a pas pu accéder au fichier « $libdir/plugins/x\nERROR:  unsupported"
        " startup parameter: options » : Aucun fichier ou dossier de ce type",
        False,
        id="a role's library name, the server in French",
    ),
    pytest.param(FAILED_AT + 'password authentication failed for user "app"', False, id="other"),
    pytest.param(FAILED_AT + "sorry, too many clients already", False, id="other, no quote"),
]


@pytest.mark.parametrize(("failure", "refusal"), FAILURES)
async def test_a_second_try_comes_only_after_a_pooler_refused_the_startup_options(
    monkeypatch, failure, refusal
):
    """A journal, and install(), connect again without the startup options only when the
    text from the failure's last FATAL or ERROR on is plain ASCII, holds no quote mark, and
    names a startup parameter. Until the sixth check only a FATAL counted, so a pooler that
    sends its refusal as an ERROR (as PgBouncer has, by many reports) got no second try,
    and every connection failed (V4-1); and only an ASCII double quote ruled a text out,
    so a server whose messages are translated, with quote marks of their own, would have
    let a role's library name pass for a pooler's refusal again (V4-3). These connections
    stop at psycopg's connect(): each try fails with ``failure``."""
    monkeypatch.delenv("PGOPTIONS", raising=False)
    monkeypatch.delenv("PGSERVICE", raising=False)
    tries: list[str | None] = []

    async def connect(cls: Any, conninfo: str = "", **kwargs: Any) -> Any:
        tries.append(kwargs.get("options"))
        raise psycopg.OperationalError(failure)

    monkeypatch.setattr(psycopg.AsyncConnection, "connect", classmethod(connect))
    journal = PostgresJournal(NOWHERE, schema="mlt_nowhere", tenant="acme", tenant_key="k")
    with pytest.raises(StorageError):
        await journal.load("run-1")
    await journal.aclose()
    with pytest.raises(StorageError):
        await install(NOWHERE, "mlt_nowhere")
    expected = [module._PIN_OPTIONS, None] if refusal else [module._PIN_OPTIONS]
    assert tries == expected * 2


# ---- 10. Real processes -------------------------------------------------------------------------

# What every child process below runs first.
CHILD = """
import asyncio, os, sys
from meshloop import RunBusyError
from meshloop.events import Record, ToolFinished
from meshloop.journal_postgres import FencedError, PostgresJournal

# The connection string and the key come from the environment, never argv: ps shows argv
# to everyone.
CONNINFO, KEY = os.environ["MESHLOOP_TEST_CONNINFO"], os.environ["MESHLOOP_TEST_TENANT_KEY"]
SCHEMA, TENANT = sys.argv[1], sys.argv[2]


def record(seq):
    output = f"{seq}:" + "x" * (50_000 if seq % 3 == 0 else 10)
    event = ToolFinished(turn=1, call_id=f"c{seq}", name="read", output=output)
    return Record(seq=seq, at=float(seq), event=event)


def journal(**options):
    return PostgresJournal(CONNINFO, schema=SCHEMA, tenant=TENANT, tenant_key=KEY, **options)


async def line():
    return await asyncio.to_thread(sys.stdin.readline)
"""


class Child:
    """A second Python process that runs a script, talking over stdin and stdout."""

    def __init__(self, process: asyncio.subprocess.Process) -> None:
        self.process = process
        self.pid = process.pid

    async def line(self) -> str:
        assert self.process.stdout is not None and self.process.stderr is not None
        raw = await self.process.stdout.readline()
        if not raw:
            problem = (await self.process.stderr.read()).decode()
            raise AssertionError(f"process {self.pid} ended without a word:\n{problem}")
        return raw.decode().rstrip("\n")

    async def whole_lines(self) -> list[str]:
        """Every whole line it wrote until its stdout closed (a cut-off last one is left out)."""
        assert self.process.stdout is not None
        return (await self.process.stdout.read()).decode().split("\n")[:-1]

    async def send(self, text: str = "") -> None:
        assert self.process.stdin is not None
        self.process.stdin.write(text.encode() + b"\n")
        await self.process.stdin.drain()

    def signal(self, number: int) -> None:
        self.process.send_signal(number)


@contextlib.asynccontextmanager
async def child(
    db: Database, script: str, tenant: str = "acme", name: str = "meshloop-child"
) -> AsyncIterator[Child]:
    """Run CHILD + `script` in a new process, as the application's role on the test's
    schema. It gets the connection string and the tenant's key in its environment, and
    neither MESHLOOP_PG_DSN nor PGPASSWORD (the database's password): the application role's
    password is in the test's passfile, which the connection string names."""
    env = {
        key: value
        for key, value in os.environ.items()
        if key not in ("MESHLOOP_PG_DSN", "PGPASSWORD")
    }
    env["PYTHONPATH"] = shared.MESHLOOP_PATH
    env["MESHLOOP_TEST_CONNINFO"] = db.as_app(application_name=name)
    env["MESHLOOP_TEST_TENANT_KEY"] = db.key(tenant)
    process = await asyncio.create_subprocess_exec(
        sys.executable,
        "-c",
        CHILD + script,
        db.schema,
        tenant,
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        env=env,
    )
    try:
        yield Child(process)
    finally:
        if process.returncode is None:
            with contextlib.suppress(ProcessLookupError):
                process.kill()
        await process.wait()


RACE_FOR_THE_LEASE = """
async def main():
    mine = journal()
    await mine.load("run-1")  # connected
    print("ready", flush=True)
    await line()
    try:
        async with mine.lease("run-1"):
            print("won", flush=True)
            await line()  # held until the test says so
    except RunBusyError:
        print("busy", flush=True)
    await mine.aclose()

asyncio.run(main())
"""


@POSIX_SIGNALS
async def test_two_processes_racing_for_one_run_one_wins_the_other_is_busy(db):
    """Two workers reach for one run at the same moment: exactly one gets the lease, the
    other gets RunBusyError at once, and the winner's release leaves epoch 1 behind."""
    async with asyncio.timeout(2 * TIMEOUT_S):
        for round_ in range(2):
            tenant = f"round-{round_}"
            async with (
                child(db, RACE_FOR_THE_LEASE, tenant) as one,
                child(db, RACE_FOR_THE_LEASE, tenant) as two,
            ):
                assert [await one.line(), await two.line()] == ["ready", "ready"]
                await asyncio.gather(one.send(), two.send())  # go
                outcomes = {await one.line(): one, await two.line(): two}
                assert sorted(outcomes) == ["busy", "won"]
                await outcomes["won"].send()  # let go
                await asyncio.gather(one.process.wait(), two.process.wait())
            assert (await lease_of(db, tenant=tenant))[:2] == (1, None)


APPEND_FOREVER = """
async def main():
    mine = journal()
    seq = 0
    while True:
        await mine.append("run-1", record(seq))
        print(seq, flush=True)  # acknowledged
        seq += 1

asyncio.run(main())
"""


@POSIX_SIGNALS
async def test_kill_9_in_the_middle_of_an_append_leaves_no_part_of_it(db, new_journal):
    """The writer dies after its row of seq 3 was inserted and before the commit: the
    database rolls the transaction back, and the log is seqs 0 to 2, whole."""
    async with asyncio.timeout(2 * TIMEOUT_S):
        async with inserts_stall_at(db, 3), child(db, APPEND_FOREVER) as writer:
            assert [await writer.line() for _ in range(3)] == ["0", "1", "2"]
            backend = await waiting_session(db)  # seq 3: inserted, not committed
            writer.signal(signal.SIGKILL)
            await writer.process.wait()
        await session_gone(db, backend)
        journal = new_journal()
        assert await journal.load("run-1") == [appended(seq) for seq in range(3)]
        await journal.append("run-1", appended(3))  # the run goes on at seq 3


@POSIX_SIGNALS
async def test_kill_9_at_any_moment_leaves_a_clean_prefix(new_journal, db):
    """Killed at a random moment, mid-append or between appends: what is stored is a prefix
    of the run with no gap and no broken record, and it holds every acknowledged append."""
    async with asyncio.timeout(3 * TIMEOUT_S):
        for round_ in range(3):
            tenant = f"round-{round_}"
            async with child(db, APPEND_FOREVER, tenant) as writer:
                acknowledged = [await writer.line()]
                await asyncio.sleep(random.uniform(0.05, 0.3))
                writer.signal(signal.SIGKILL)
                acknowledged += await writer.whole_lines()
            for pid in await sessions_of(db, "meshloop-child"):
                await session_gone(db, pid)
            stored = await new_journal(tenant=tenant).load("run-1")
            assert stored == [appended(seq) for seq in range(len(stored))]
            assert len(stored) >= len(acknowledged) == int(acknowledged[-1]) + 1


FROZEN_WORKER = """
async def main():
    mine = journal(lease_ttl=1.0, renew_every=0.1, lock_timeout=0.4)
    async with mine.lease("run-1"):
        await mine.append("run-1", record(0))
        print("held", flush=True)
        await line()  # frozen with SIGSTOP in here, then woken
        try:
            await mine.append("run-1", record(1))
            print("wrote", flush=True)
        except FencedError:
            print("fenced", flush=True)

asyncio.run(main())
"""


async def lease_once_free(stack: contextlib.AsyncExitStack, journal: PostgresJournal) -> None:
    """Take the run's lease as soon as it is free, and hold it until `stack` closes."""
    while True:
        try:
            await stack.enter_async_context(journal.lease("run-1"))
            return
        except RunBusyError:
            await asyncio.sleep(0.1)


@POSIX_SIGNALS
async def test_a_worker_frozen_past_its_lease_wakes_up_fenced(db, new_journal):
    """SIGSTOP freezes the worker, renewals and all. Its lease runs out on the database's
    clock, another worker takes the run and writes seq 1, and the frozen worker, woken,
    cannot write its own seq 1."""
    driver = new_journal()
    theirs = Record(seq=1, event=ToolFinished(turn=1, call_id="d1", name="read", output="driver"))
    async with (
        asyncio.timeout(2 * TIMEOUT_S),
        child(db, FROZEN_WORKER) as worker,
        contextlib.AsyncExitStack() as stack,
    ):
        assert await worker.line() == "held"
        worker.signal(signal.SIGSTOP)
        try:
            await lease_once_free(stack, driver)  # once its lease ran out: epoch 2
            await driver.append("run-1", theirs)
        finally:
            worker.signal(signal.SIGCONT)
        await worker.send()
        assert await worker.line() == "fenced"
        assert await driver.load("run-1") == [appended(0), theirs]
        assert (await lease_of(db))[0] == 2


FORK_AFTER_USE = """
async def use(seq):
    await mine.append("run-1", record(seq))


async def ask(conn):
    return await (await conn.execute("SELECT 1")).fetchone()


mine = journal()
asyncio.run(use(0))  # its connection is open now
pid = os.fork()
if pid == 0:  # the child shares the parent's socket, so it must open a connection of its own
    import signal
    signal.alarm(10)  # a child that hangs ends anyway
    asyncio.run(use(1))
    sys.exit(0)  # a normal exit, which cleans up whatever the child holds
_, status = os.waitpid(pid, 0)
print("child exited", os.waitstatus_to_exitcode(status), flush=True)
print("parent's session", asyncio.run(ask(mine._work.conn)), flush=True)  # the one from before
asyncio.run(use(2))
"""


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs fork()")
async def test_a_journal_used_before_a_fork_works_in_the_child_and_spares_the_parent(
    db, new_journal
):
    """A server that forks its workers after the journal was used (a warm-up load) must not
    break them: the child opens a connection of its own and never closes the parent's,
    which still answers after the child is gone."""
    async with asyncio.timeout(2 * TIMEOUT_S), child(db, FORK_AFTER_USE) as script:
        assert await script.line() == "child exited 0"
        assert await script.line() == "parent's session (1,)"
        assert await script.process.wait() == 0
    assert await new_journal().load("run-1") == [appended(seq) for seq in range(3)]
