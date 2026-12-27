"""Damage in a stored log, and files that an older meshloop wrote.

A disk, a bad copy or a repair tool can change a bit of a file without any error. A resumed run
trusts its log with everything, so a log that says something else than what was written is worse
than one that is refused: "sent" could turn into "not sent". So each record is stored with a
checksum, in a JSONL log and, since layout 2, in a SQLite one. The promise is that a load gives
the log as it was, or its first records (a clean prefix, as after a crash), or a ``LogError``.

The checksum is also the first change of the SQLite file's layout. The second half of this file
holds the rule for every such change: it is a forward migration, tested on a file that the
version before it wrote.
"""

from __future__ import annotations

import asyncio
import contextlib
import os
import random
import shutil
import sqlite3
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest

from meshloop import Agent, JsonlJournal, StopReason, tool
from meshloop import journal_sqlite as sqlite_module
from meshloop.errors import LogError
from meshloop.events import CancelRequested, Record
from meshloop.journal import Journal
from meshloop.journal_sqlite import SqliteJournal
from meshloop.testing import FakeLLM, call, calls, reply

pytestmark = pytest.mark.asyncio

DATA = Path(__file__).parent / "data"
RUNS = ("ada", "bob")
# How many bits to flip, one at a time, in each file: a seeded sample. The nightly chaos job
# flips many more.
FLIPS = int(os.environ.get("MESHLOOP_FLIPS", "500"))
CLAIM = (
    "a flipped bit in a JSONL or SQLite log gives the log as it was, a clean prefix or a "
    "LogError, never a changed log"
)


@tool(requires_approval=True)
def send_email(to: str) -> str:
    """Send an email."""
    return f"sent to {to}"


def agent(journal: Journal, *replies: Any) -> Agent:
    return Agent("fake", provider=FakeLLM(*replies), tools=[send_email], journal=journal)


async def write_runs(journal: Journal) -> dict[str, list[Record]]:
    """Two runs, each with an approved email, so a changed log could send one again."""
    for run_id in RUNS:
        driver = agent(
            journal, calls(call("send_email", {"to": run_id}, id="c1")), reply(f"done {run_id}")
        )
        await driver.arun("go", run_id=run_id)
        await driver.arun(run_id=run_id, approvals={"c1": True})
    return {run_id: await journal.load(run_id) for run_id in RUNS}


@contextlib.contextmanager
def raw(path: Path) -> Iterator[sqlite3.Connection]:
    """The file as a program that is not meshloop sees it; each statement commits."""
    conn = sqlite3.connect(path, isolation_level=None)
    try:
        yield conn
    finally:
        conn.close()


# ---- one flipped bit ------------------------------------------------------------------------


def flips(size: int, seed: str) -> list[int]:
    """The bits to flip, by number, in a file of ``size`` bytes."""
    return random.Random(seed).sample(range(size * 8), min(FLIPS, size * 8))


async def jsonl_file(folder: Path) -> tuple[Path, dict[str, list[Record]], Callable[[], Journal]]:
    journal = JsonlJournal(folder, full_fsync=False)
    written = await write_runs(journal)
    return journal.path("ada"), written, lambda: JsonlJournal(folder, full_fsync=False)


async def sqlite_file(folder: Path) -> tuple[Path, dict[str, list[Record]], Callable[[], Journal]]:
    """The database file alone, in small pages, so that most of its bytes mean something."""
    path = folder / "runs.db"
    with raw(path) as conn:
        conn.execute("PRAGMA page_size = 512")
        conn.execute("VACUUM")
    async with SqliteJournal(path, full_fsync=False) as journal:
        written = await write_runs(journal)
    with raw(path) as conn:
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    return path, written, lambda: SqliteJournal(path, full_fsync=False)


async def sqlite_wal(folder: Path) -> tuple[Path, dict[str, list[Record]], Callable[[], Journal]]:
    """What a killed worker leaves: records in the ``-wal`` file that are not in the main one.
    Copied while the journal still has the file open, since the last close folds them in."""
    (folder / "live").mkdir()
    async with SqliteJournal(folder / "live" / "runs.db", full_fsync=False) as journal:
        written = await write_runs(journal)
        for name in ("runs.db", "runs.db-wal"):
            shutil.copyfile(folder / "live" / name, folder / name)
    path = folder / "runs.db"
    return folder / "runs.db-wal", written, lambda: SqliteJournal(path, full_fsync=False)


@pytest.mark.proof(CLAIM)
@pytest.mark.parametrize("make", [jsonl_file, sqlite_file, sqlite_wal])
async def test_a_flipped_bit_never_changes_what_a_log_says(make, tmp_path):
    """L-J1a: one bit of the file at a time, through the public ``load``. Before the SQLite
    records had a checksum, about 1 load in 20 after a flip in the database file gave a record
    with another text or another time; and some raised a UnicodeDecodeError."""
    damaged, written, open_journal = await make(tmp_path)
    journal = open_journal()
    original = damaged.read_bytes()
    refused = 0
    for bit in flips(len(original), make.__name__):
        data = bytearray(original)
        data[bit // 8] ^= 1 << (bit % 8)
        for left in tmp_path.glob("runs.db-shm"):
            left.unlink()  # SQLite's index of the -wal file, which would hide the damage
        damaged.write_bytes(data)
        for run_id in RUNS:
            try:
                loaded = await journal.load(run_id)
            except LogError:
                refused += 1
                continue
            assert loaded == written[run_id][: len(loaded)], f"bit {bit} changed run {run_id}"
    # SQLite's own checksums end the -wal file at the damage, which is a clean prefix.
    assert refused > 0 or make is sqlite_wal
    damaged.write_bytes(original)
    for left in tmp_path.glob("runs.db-shm"):
        left.unlink()
    assert {run_id: await open_journal().load(run_id) for run_id in RUNS} == written


@pytest.mark.proof(CLAIM)
@pytest.mark.parametrize(
    ("edit", "says"),
    [
        ("UPDATE records SET at = at + 1 WHERE run_id = 'ada' AND seq = 2", "checksum"),
        (
            "UPDATE records SET event_json = replace(event_json, 'sent', 'lost') "
            "WHERE run_id = 'ada' AND seq = 7",
            "checksum",
        ),
        ("UPDATE records SET crc = crc + 1 WHERE run_id = 'ada' AND seq = 2", "checksum"),
        ("UPDATE records SET crc = NULL WHERE run_id = 'ada' AND seq = 2", "has no checksum"),
        # A whole record in another run's place, as a damaged index hands it out.
        (
            "UPDATE records SET (at, event_json, crc) = (SELECT at, event_json, crc FROM records "
            "WHERE run_id = 'bob' AND seq = 2) WHERE run_id = 'ada' AND seq = 2",
            "checksum",
        ),
    ],
    ids=["time", "text", "checksum", "no-checksum", "another-runs-record"],
)
async def test_a_changed_sqlite_record_is_refused(edit, says, tmp_path):
    """Each record's checksum covers its text, its time, its place and its run. The damage in
    one run leaves the others readable."""
    _, written, open_journal = await sqlite_file(tmp_path)
    with raw(tmp_path / "runs.db") as conn:
        assert conn.execute(edit).rowcount == 1
    journal = open_journal()
    with pytest.raises(LogError, match=says):
        await journal.load("ada")
    assert await journal.load("bob") == written["bob"]


async def test_damage_that_garbles_sqlites_own_message_is_a_log_error(tmp_path):
    """SQLite quotes the broken name of a table in its message, and the ``sqlite3`` module
    raised UnicodeDecodeError for the bytes in it: an error no caller of a journal expects."""
    path, _, open_journal = await sqlite_file(tmp_path)
    schema = path.read_bytes()
    assert schema.count(b"recordsrecords") == 1  # sqlite_master's row for the table
    path.write_bytes(schema.replace(b"recordsrecords", b"r\xffcordsr\xffcords"))
    with pytest.raises(LogError, match="could not read"):
        await open_journal().load("ada")


# ---- files that an older version wrote ------------------------------------------------------


def golden(layout: int) -> Path:
    return DATA / f"golden-sqlite-layout-{layout}.sql"


def restore(layout: int, path: Path) -> None:
    """The golden file of a layout, as the SqliteJournal of that time left it."""
    with raw(path) as conn:
        conn.executescript(golden(layout).read_text(encoding="utf-8"))
        conn.execute("PRAGMA journal_mode = WAL")


def layout_of(path: Path) -> int:
    with raw(path) as conn:
        found: int = conn.execute("SELECT version FROM schema_version").fetchone()[0]
        return found


OLD_LAYOUTS = range(1, len(sqlite_module._MIGRATIONS))


async def test_every_layout_before_the_newest_has_a_golden_file():
    """The rule for a change of the layout (ADR 0003): with the migration comes a file that the
    version before it wrote, so this fails until it is there."""
    assert [layout for layout in OLD_LAYOUTS if not golden(layout).exists()] == []


@pytest.mark.parametrize("layout", OLD_LAYOUTS)
async def test_an_older_file_is_read_as_it_is_and_migrated_by_the_first_write(layout, tmp_path):
    """Reading changes nothing, so an older worker can still use the file. The first write
    brings it to the newest layout. The records already there keep no checksum: one made now
    would vouch for damage done before."""
    path = tmp_path / "runs.db"
    restore(layout, path)
    journal = SqliteJournal(path)
    waits, ended = await journal.load("golden-waits"), await journal.load("golden-ended")
    assert (len(waits), len(ended)) == (4, 4)
    assert await journal.load_after("golden-waits", 1) == waits[2:]
    assert await journal.unfinished(paused=True) == ["golden-waits"]
    assert layout_of(path) == layout

    decided = await agent(journal, reply("sent it")).arun(
        run_id="golden-waits", approvals={"c1": True}
    )
    assert (decided.stop_reason, decided.answer) == (StopReason.ANSWER, "sent it")
    assert layout_of(path) == len(sqlite_module._MIGRATIONS)
    assert (await journal.load("golden-waits"))[:4] == waits
    assert await journal.load("golden-ended") == ended
    with raw(path) as conn:
        checksummed = conn.execute(
            "SELECT seq >= 4, crc IS NOT NULL FROM records WHERE run_id = 'golden-waits'"
        ).fetchall()
    assert all(new == has for new, has in checksummed) and len(checksummed) > 4
    await journal.aclose()


async def test_a_retry_of_a_record_that_an_older_version_wrote_is_still_a_retry(tmp_path):
    """The write that migrates the file may be the retry of a record from before."""
    path = tmp_path / "runs.db"
    restore(1, path)
    async with SqliteJournal(path) as journal:
        waits = await journal.load("golden-waits")
        await journal.append("golden-waits", waits[3])
        assert await journal.load("golden-waits") == waits
        with pytest.raises(LogError, match="already"):
            await journal.append("golden-waits", Record(seq=3, event=CancelRequested()))


async def test_workers_that_start_on_an_older_file_at_once_migrate_it_once(tmp_path):
    path = tmp_path / "runs.db"
    restore(1, path)
    journals = [SqliteJournal(path) for _ in range(4)]
    results = await asyncio.gather(
        *(agent(j, reply("done")).arun("go", run_id=f"run-{n}") for n, j in enumerate(journals))
    )
    assert [result.answer for result in results] == ["done"] * 4
    assert layout_of(path) == 2
    for journal in journals:
        await journal.aclose()
