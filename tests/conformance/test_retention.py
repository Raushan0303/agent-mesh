"""The recipes of DESIGN.md, "Deleting old runs", run as they are written there.

A user copies them, and a wrong one deletes what a run still needs. So each is read out of the
document and run on a real store: it must take the runs that ended long ago, whole, and nothing
else: no open run, no recent one, and no child whose parent is still open.
"""

from __future__ import annotations

import os
import re
import sqlite3
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import closing
from pathlib import Path
from typing import Any

import pytest
import pytest_asyncio

from meshloop import JsonlJournal, MemoryJournal
from meshloop.events import Record
from meshloop.journal import LeasingJournal
from meshloop.journal_sqlite import SqliteJournal
from tests.conformance.test_recovery import make_agent, sent

pytestmark = pytest.mark.asyncio

ROOT = Path(__file__).resolve().parents[2]
DAY = 86400.0
DELETED = {"old", "older"}
KEPT = {"open", "child-of-open", "recent"}


def recipe(name: str) -> str:
    """The code block of DESIGN.md that starts with ``retention: <name>``."""
    text = (ROOT / "DESIGN.md").read_text(encoding="utf-8")
    (found,) = re.findall(rf"```\w+\n(?:--|#) retention: {name}\n(.*?)```", text, re.DOTALL)
    return str(found)


async def store(journal: LeasingJournal, run_id: str, ended_days_ago: float, keep: int = 99) -> int:
    """A run that ended then, one minute after it began, or its first ``keep`` records."""
    memory = MemoryJournal()
    await make_agent(memory).arun("email ada", run_id=run_id)
    records = (await memory.load(run_id))[:keep]
    end = time.time() - ended_days_ago * DAY
    for record in records:
        at = end if record is records[-1] else end - 60
        await journal.append(run_id, Record(seq=record.seq, at=at, event=record.event))
    return len(records)


async def fill(journal: LeasingJournal) -> None:
    """Two runs that are old enough. An open one, older than its child, which is old enough too.
    And one that ended yesterday."""
    sent.clear()
    await store(journal, "older", 300)
    await store(journal, "old", 200)
    await store(journal, "open", 150, keep=3)
    await store(journal, "child-of-open", 120)
    await store(journal, "recent", 1)


async def held(journal: LeasingJournal) -> set[str]:
    """The runs that still have a log, each of which must load."""
    return {run_id for run_id in sorted(DELETED | KEPT) if await journal.load(run_id)}


Clean = Callable[[], Awaitable[None]]


async def check(journal: LeasingJournal, clean: Clean) -> None:
    """The recipe's promise. The journal stays open meanwhile, as a worker's does."""
    assert await held(journal) == DELETED | KEPT
    await clean()
    assert await held(journal) == KEPT
    await clean()
    assert await held(journal) == KEPT
    # The open run goes on; and once it has ended, long ago, it held nothing back any more.
    sent.clear()
    assert (await make_agent(journal).arun(run_id="open")).finished
    await clean()
    assert await held(journal) == {"open", "recent"}


async def test_the_sqlite_recipe(tmp_path):
    path = tmp_path / "runs.db"
    async with SqliteJournal(path) as journal:
        await fill(journal)

        async def clean() -> None:
            with closing(sqlite3.connect(path)) as connection, connection:
                connection.execute(recipe("sqlite"))

        await check(journal, clean)
        with closing(sqlite3.connect(path)) as connection:  # the archive is a journal
            connection.execute("VACUUM INTO ?", (str(tmp_path / "archive.db"),))
    async with SqliteJournal(tmp_path / "archive.db") as archive:
        assert await held(archive) == {"open", "recent"}


async def test_the_json_lines_recipe(tmp_path):
    journal = JsonlJournal(tmp_path, full_fsync=False)
    await fill(journal)
    for run_id in DELETED | KEPT:  # the recipe goes by the time of the last write
        at = (await journal.load(run_id))[-1].at
        assert at is not None
        os.utime(journal.path(run_id), (at, at))
    torn = Path(f"{journal.path('old')}.torn")
    torn.write_text("half a line, with a customer's name in it")  # noqa: ASYNC240
    names: dict[str, Any] = {"JsonlJournal": JsonlJournal, "Path": Path, "time": time}
    exec(recipe("jsonl"), names)
    await check(journal, lambda: names["delete_old_runs"](journal))
    assert not torn.exists()  # noqa: ASYNC240
    journal.close()


async def test_a_run_id_whose_log_was_deleted_does_its_work_again(tmp_path):
    """Why a log must outlive its id: with the log, a repeat of the id is answered from it."""
    journal = JsonlJournal(tmp_path, full_fsync=False)
    sent.clear()
    await make_agent(journal).arun("email ada", run_id="order-1")
    await make_agent(journal).arun("email ada", run_id="order-1")
    assert sent == ["ada"]
    journal.path("order-1").unlink()
    await make_agent(journal).arun("email ada", run_id="order-1")
    assert sent == ["ada", "ada"]
    journal.close()


@pytest_asyncio.fixture
async def postgres() -> AsyncIterator[Any]:
    pytest.importorskip("psycopg")
    from tests.throwaway_postgres import fresh_database

    async with fresh_database() as db:
        yield db


@pytest.mark.integration("postgres")
async def test_the_postgres_recipe(postgres):
    """As the role the text describes, with exactly the rights it names. ``written_at`` is the
    database's own clock, so the superuser moves it to when each record says it was written."""
    import psycopg
    from psycopg import sql

    from meshloop.journal_postgres import PostgresJournal

    db = postgres
    cleaner = db.another_role("cleaner")
    names = {"schema": sql.Identifier(db.schema), "cleaner": sql.Identifier(cleaner)}
    async with (
        PostgresJournal(
            db.as_app(), schema=db.schema, tenant="t", tenant_key=db.key("t")
        ) as journal,
        await db.admin() as admin,
    ):
        await fill(journal)
        for statement in (
            "UPDATE {schema}.records SET written_at = to_timestamp((record::json->>'at')::float8)",
            "CREATE ROLE {cleaner} NOLOGIN BYPASSRLS",
            "GRANT USAGE ON SCHEMA {schema} TO {cleaner}",
            "GRANT SELECT, DELETE ON {schema}.records TO {cleaner}",
        ):
            await admin.execute(sql.SQL(statement).format(**names))

        async def clean() -> None:
            as_cleaner = db.as_superuser(options=f"-c role={cleaner}")
            async with await psycopg.AsyncConnection.connect(as_cleaner) as connection:
                await connection.execute(recipe("postgres").replace("meshloop.", f"{db.schema}."))

        await check(journal, clean)
