"""Tests for SqliteJournal (journal_sqlite.py): the journal protocol in one SQLite file that
the processes of one machine share, with leases that fence out a stale writer.

What these tests pin down
* The same rules as every journal. The tests that pin the write rule and the lease down for
  MemoryJournal and JsonlJournal run on SqliteJournal too: "sqlite" is one of the journals
  the fixtures of test_journal_events.py, test_durability.py, test_agent.py and
  tests/conformance/test_conformance.py hand them, and section 1 checks that each of those
  fixtures keeps it. This file tests what is SQLite's own.
* The file: WAL, synchronous=FULL, F_FULLFSYNC by default on macOS (as JsonlJournal), mode
  0600 in a 0700 folder, regular files only, a layout version whose migrations are all or
  nothing, and a reader that never writes and parses every record with
  events.load_record, so it refuses what it cannot read exactly (the version 1 golden logs
  load and round-trip through it).
* SQLite's locks hold. POSIX drops every lock a process holds on a file once the process
  closes any descriptor of it, and those locks are what keep another process from deleting
  the WAL under a writer. A journal never opens an existing file itself, so a second journal
  in a process, or a writer that connects while a load reads, leaves them in place.
* Failures: a failure of the storage (a full disk, a lock held too long, a file it may not
  write) is StorageError, caused by the sqlite3 or OS error; a write is rolled back first,
  and its retry stores the record once. A file SQLite cannot use as it is (damaged, or not a
  meshloop journal) is a plain LogError.
* Leases with fencing, the headline: a lease that ran out is taken over with the next epoch,
  and every append of the old holder, even a retry of a record the new holder also wrote, is
  refused with FencedError. So a worker that was paused never repeats a side effect that the
  run's new driver already ran. The agent's random attempt ids are a second guard: with the
  fence switched off they still stop the stale start, and with both switched off the email
  goes out twice.
* Real processes: kill -9 in the middle of appends leaves a clean prefix; two processes race
  for one run and the loser gets RunBusyError from Agent.arun; a worker frozen with SIGSTOP
  past its lease wakes up fenced; a lease dies with its process.

How to read them
* Every test is async (one pytestmark marks them all) and runs under asyncio.timeout.
  Journal work cannot be cancelled, so every stall a test sets up ends by itself.
* Lease times come from a fake clock (Clock below) that the journals of a test share, the way
  the processes of one machine share its clock. Moving it is how a test makes a lease run
  out; renewals still tick in real time.
* Faults come from sqlite3 itself (on_every_connection below): an authorizer that refuses a
  statement, a page limit that fills the "disk", a trace that stalls a statement.
* This process never opens a journal's file itself (that would drop its SQLite locks): the
  bytes of a file are read by another process (fingerprint below), or through sqlite3.
"""

from __future__ import annotations

import asyncio
import contextlib
import errno
import inspect
import json
import os
import random
import signal
import socket
import sqlite3
import stat
import sys
import threading
import time
import uuid
from collections.abc import AsyncIterator, Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pytest

import meshloop
import meshloop.errors
import meshloop.journal_sqlite as journal_sqlite
from meshloop import (
    Agent,
    ConfigError,
    Hooks,
    JsonlJournal,
    LogError,
    RunBusyError,
    StopReason,
    StorageError,
    tool,
)
from meshloop.events import ApprovalRequested, Event, Record, ToolFinished, ToolStarted
from meshloop.journal_sqlite import FencedError, SqliteJournal
from meshloop.state import RunState
from meshloop.testing import FakeLLM, call, calls, reply
from tests.conformance import test_conformance as conformance
from tests.conformance.test_conformance import assert_log_invariants
from tests.sdk import test_agent, test_durability
from tests.sdk import test_journal_events as shared
from tests.sdk import test_shared_shapes as shapes
from tests.sdk.test_journal_events import RECORDS, T0, TRICKY_TEXT, log_of, refused_at_once

pytestmark = pytest.mark.asyncio

TIMEOUT_S = 10  # generous: an fsync on a busy CI disk can be slow
FENCING = (
    "a worker paused past its lease is fenced out: none of its writes land, so it never "
    "repeats a side effect that the run's new driver already ran"
)
CRASH = "kill -9 in the middle of appends leaves the SQLite log a clean prefix that holds every acknowledged record"

_connect = sqlite3.connect  # the real one, for the tests' own connections


# ---- 1. The rules every journal keeps run in the shared suites ----------------------------
# The tests that pin the write rule and the lease down for every journal run on SqliteJournal
# in their own files, where "sqlite" is a param of the journal fixtures; this file keeps no
# copies of them. A fixture that lost the param would drop SQLite from those tests with every
# test still passing, so this test checks each one.

SHARED_FIXTURES = [
    pytest.param(shared.journal, id="test_journal_events.journal"),
    pytest.param(test_durability.journal, id="test_durability.journal"),
    pytest.param(test_agent.journals, id="test_agent.journals"),
    pytest.param(conformance.journals, id="test_conformance.journals"),
]


def fixture_params(fixture: object) -> tuple[object, ...]:
    """The params a pytest fixture was declared with: pytest 8.4 and later keep them on the
    object that @pytest.fixture returns, earlier versions on the function it marks."""
    for name in ("_fixture_function_marker", "_pytestfixturefunction"):
        marker = getattr(fixture, name, None)
        if marker is not None:
            return tuple(marker.params or ())
    raise AssertionError(f"pytest keeps the params of {fixture!r} elsewhere now: update this")


@pytest.mark.parametrize("fixture", SHARED_FIXTURES)
async def test_the_shared_journal_suites_still_run_on_sqlite(fixture):
    """Each journal fixture of the shared suites still hands its tests a SqliteJournal."""
    assert "sqlite" in fixture_params(fixture)


# ---- Helpers ----------------------------------------------------------------------------------


@pytest.fixture
def db(tmp_path: Path) -> Path:
    """The database file most tests share between their journals."""
    return tmp_path / "runs.db"


@pytest.fixture
def new_journal(db: Path) -> Iterator[Callable[..., SqliteJournal]]:
    """new_journal(**settings): one more SqliteJournal on the test's file, as another worker
    process would open it. Each one is closed when the test ends."""
    made: list[SqliteJournal] = []

    def make(path: Path | None = None, **settings: Any) -> SqliteJournal:
        made.append(SqliteJournal(path or db, **settings))
        return made[-1]

    yield make
    for journal in made:
        journal.close()


class Clock:
    """Lease time: a fake clock that moves only when the test moves it."""

    def __init__(self) -> None:
        self.now = T0

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


def query(path: Path, sql: str, *args: Any) -> list[tuple[Any, ...]]:
    """Read the file the way a person with the sqlite3 shell would, read-only."""
    conn = _connect(path.absolute().as_uri() + "?mode=ro", uri=True)
    try:
        return conn.execute(sql, args).fetchall()
    finally:
        conn.close()


def edit(path: Path, *statements: str) -> None:
    """Change the file behind the journal's back, as another program or a person would."""
    conn = _connect(path, isolation_level=None)
    try:
        for statement in statements:
            conn.execute(statement)
    finally:
        conn.close()


def lease_of(path: Path, run_id: str) -> tuple[Any, ...] | None:
    """(holder, epoch, expires_at) of the run's row in the leases table."""
    rows = query(path, "SELECT holder, epoch, expires_at FROM leases WHERE run_id = ?", run_id)
    return rows[0] if rows else None


async def eventually(check: Callable[[], bool], what: str) -> None:
    """Wait until check() holds, for work the journal does in the background in real time
    (a renewal, a connection closing). Polled, under a deadline."""
    deadline = time.monotonic() + TIMEOUT_S
    while not check():
        if time.monotonic() > deadline:
            pytest.fail(f"{what} did not happen within {TIMEOUT_S} s")
        await asyncio.sleep(0.01)


def on_every_connection(
    patch: pytest.MonkeyPatch, setup: Callable[[sqlite3.Connection, bool], None]
) -> None:
    """Call setup(conn, writer) for every connection a journal opens from now on, on the
    thread that opens it (a sqlite3 connection may only be used from its own thread).
    `writer` is True for the connection that writes (mode=rw), False for the read-only ones:
    each load's, and the one that checks what the file is before the writer connects.
    Statements are not cached, so an authorizer judges each one every time it runs."""

    def connect(database: Any, *args: Any, **kwargs: Any) -> sqlite3.Connection:
        conn = _connect(database, *args, cached_statements=0, **kwargs)
        setup(conn, str(database).endswith("?mode=rw"))
        return conn

    patch.setattr(sqlite3, "connect", connect)


class Stall:
    """Once armed, stops the next statement that starts with `prefix` until `release` is
    set: a disk that stalls in the middle of a write. Holds the thread, not the event loop."""

    def __init__(self, patch: pytest.MonkeyPatch, prefix: str) -> None:
        self.armed, self.reached, self.release = (threading.Event() for _ in range(3))
        self.released_in_time: list[bool] = []

        def trace(statement: str) -> None:
            if self.armed.is_set() and not self.reached.is_set() and statement.startswith(prefix):
                self.reached.set()
                self.released_in_time.append(self.release.wait(TIMEOUT_S))

        on_every_connection(patch, lambda conn, writer: conn.set_trace_callback(trace))

    async def wait(self) -> None:
        assert await asyncio.to_thread(self.reached.wait, TIMEOUT_S), "the statement never ran"


async def hold(lease: contextlib.AbstractAsyncContextManager[None]) -> None:
    """Enter `lease` and stay inside until cancelled."""
    async with lease:
        await asyncio.Event().wait()


def names_in(folder: Path) -> list[str]:
    return sorted(p.name for p in folder.iterdir())


FINGERPRINT = """
import hashlib, json, os, sys

folder, sums = sys.argv[1], {}
for name in sorted(os.listdir(folder)):
    if not name.endswith("-shm"):
        with open(os.path.join(folder, name), "rb") as file:
            sums[name] = hashlib.sha256(file.read()).hexdigest()
print(json.dumps(sums))
"""


async def fingerprint(folder: Path) -> dict[str, str]:
    """{name: SHA-256 of its bytes} for each file in `folder` but SQLite's -shm, the shared
    memory where every reader records what it reads. Another process reads the files: this
    one must not open a journal's file itself, or it drops its SQLite locks on it."""
    async with child(FINGERPRINT, folder) as reader:
        sums: dict[str, str] = json.loads(await reader.line())
    return sums


# ---- 2. Settings ---------------------------------------------------------------------------------

BAD_SETTINGS = [
    pytest.param(
        {"path": ""}, "must name a database file", id="an empty path (a temporary database)"
    ),
    pytest.param({"path": ":memory:"}, "in-memory", id="an in-memory database"),
    pytest.param({"path": "file:runs.db?mode=memory"}, "URI", id="a URI"),
    pytest.param({"path": b"runs.db"}, "not bytes", id="a bytes path"),
    pytest.param({"lease_ttl": 0}, "lease_ttl must be", id="a lease that lasts no time"),
    pytest.param({"lease_ttl": float("inf")}, "lease_ttl must be", id="a lease that never ends"),
    pytest.param({"lease_ttl": True}, "lease_ttl must be", id="True is not a number of seconds"),
    pytest.param({"renew_every": 0}, "renew_every must be", id="renewing without pause"),
    pytest.param({"busy_timeout": -1}, "busy_timeout must be", id="a negative wait"),
    pytest.param(
        {"lease_ttl": 10, "renew_every": 10}, "longer than renew_every", id="renewals too late"
    ),
    pytest.param(
        {"lease_ttl": 5}, "longer than renew_every", id="a lease shorter than a lock wait"
    ),
    pytest.param({"full_fsync": "yes"}, "True or False", id="a truthy string"),
    pytest.param({"clock": 5}, "clock must be", id="a clock that is not a function"),
]


@pytest.mark.parametrize(("settings", "says"), BAD_SETTINGS)
async def test_settings_that_cannot_work_fail_when_the_journal_is_made(tmp_path, settings, says):
    """A journal that could never keep its promises is refused at once, before any file
    exists, never at the first write of a run that has already started."""
    settings = dict(settings)
    path = settings.pop("path", tmp_path / "runs.db")
    with pytest.raises(ConfigError, match=says):
        SqliteJournal(path, **settings)
    assert list(tmp_path.iterdir()) == []


async def test_making_a_journal_touches_no_file(tmp_path):
    """The file and its folder appear with the first write. busy_timeout=0 (never wait for
    another writer) is a valid choice."""
    journal = SqliteJournal(tmp_path / "a" / "runs.db", busy_timeout=0)
    assert journal.path == (tmp_path / "a" / "runs.db").absolute()
    assert repr(journal) == f"SqliteJournal({str(journal.path)!r})"
    assert journal.renew_every == journal.lease_ttl / 3
    assert list(tmp_path.iterdir()) == []
    journal.close()


async def test_macos_commits_use_full_fsync_by_default_as_in_the_jsonl_journal(tmp_path):
    """A Mac's plain fsync leaves the data in the drive's own cache, which a power cut
    empties, so an acknowledged append could be lost. Like JsonlJournal, the journal asks
    for F_FULLFSYNC on macOS unless told otherwise; elsewhere fsync already reaches the
    disk. The two journals share the default, so switching journals keeps the promise."""
    on_macos = sys.platform == "darwin"
    default = inspect.signature(SqliteJournal).parameters["full_fsync"].default
    assert default is inspect.signature(JsonlJournal).parameters["full_fsync"].default
    assert default is on_macos
    assert SqliteJournal(tmp_path / "runs.db").full_fsync is on_macos
    assert SqliteJournal(tmp_path / "runs.db", full_fsync=False).full_fsync is False
    assert JsonlJournal(tmp_path).full_fsync is on_macos
    assert list(tmp_path.iterdir()) == []


# ---- 3. The file -----------------------------------------------------------------------------------


async def test_every_run_lives_in_one_wal_file_marked_as_a_meshloop_journal(new_journal, db):
    """One file for all runs, in WAL mode, with SQLite's own -wal and -shm beside it. The
    header says it is a meshloop journal (application_id), and schema_version says which
    layout its tables have, so another program's database is never mistaken for one."""
    journal = new_journal()
    async with asyncio.timeout(TIMEOUT_S):
        for record in log_of("alpha", 3):
            await journal.append("alpha", record)
        await journal.append("beta", log_of("beta", 1)[0])
    assert sorted(p.name for p in db.parent.iterdir()) == ["runs.db", "runs.db-shm", "runs.db-wal"]
    assert query(db, "PRAGMA journal_mode") == [("wal",)]
    assert query(db, "PRAGMA application_id") == [(0x6D6C6A6C,)]
    assert query(db, "SELECT id, version FROM schema_version") == [(1, 2)]
    rows = query(db, "SELECT run_id, seq, v, event_json FROM records ORDER BY run_id, seq")
    assert [(run, seq, v, json.loads(event)["type"]) for run, seq, v, event in rows] == [
        ("alpha", 0, 1, "run_started"),
        ("alpha", 1, 1, "model_responded"),
        ("alpha", 2, 1, "approval_requested"),
        ("beta", 0, 1, "run_started"),
    ]


@pytest.mark.parametrize(
    "full_fsync", [False, True, None], ids=["fsync", "full fsync", "the default"]
)
async def test_every_write_is_an_immediate_transaction_committed_with_a_full_sync(
    new_journal, monkeypatch, full_fsync
):
    """synchronous=FULL syncs the WAL at every commit. NORMAL would sync only at checkpoints,
    and a power cut could take back the last commits after the agent acted on them (sent the
    email a tool_started announced). F_FULLFSYNC is SQLite's fullfsync setting, on by default
    on macOS. Every write is BEGIN IMMEDIATE: it takes the write lock first, so its reads see
    the newest data. Every connection waits busy_timeout for a lock. The settings are checked
    twice: as the statements the writer's connection was sent, and as what it reads back."""
    writer_said: list[str] = []
    timeouts: list[tuple[bool, int]] = []

    def setup(conn: sqlite3.Connection, writer: bool) -> None:
        timeouts.append((writer, conn.execute("PRAGMA busy_timeout").fetchone()[0]))
        if writer:
            conn.set_trace_callback(writer_said.append)

    def read_back() -> list[Any]:  # on the writer's own thread, the only one that may use it
        conn = journal._writer()
        names = ("journal_mode", "synchronous", "fullfsync", "checkpoint_fullfsync")
        return [conn.execute(f"PRAGMA {name}").fetchone()[0] for name in names]

    on_every_connection(monkeypatch, setup)
    if full_fsync is None:
        journal = new_journal(busy_timeout=2.5)
        full_fsync = sys.platform == "darwin"
    else:
        journal = new_journal(busy_timeout=2.5, full_fsync=full_fsync)
    async with asyncio.timeout(TIMEOUT_S):
        async with journal.lease("run-1"):
            for record in RECORDS[:2]:
                await journal.append("run-1", record)
        assert await journal.load("run-1") == RECORDS[:2]
        took = await journal._call(journal_sqlite._WRITE, read_back)
    flag = "ON" if full_fsync else "OFF"
    settings = [s for s in writer_said[: writer_said.index("BEGIN IMMEDIATE")] if " = " in s]
    assert settings == [
        "PRAGMA journal_mode = WAL",
        "PRAGMA synchronous = FULL",
        f"PRAGMA fullfsync = {flag}",
        f"PRAGMA checkpoint_fullfsync = {flag}",
    ]
    assert took == ["wal", 2, int(full_fsync), int(full_fsync)]  # synchronous FULL is 2
    # One read of what the file is, then writes: the layout, the lease, 2 appends, the release.
    begins = [s for s in writer_said if s.startswith("BEGIN")]
    assert begins == ["BEGIN"] + ["BEGIN IMMEDIATE"] * 5
    assert writer_said.count("COMMIT") == 5
    # The read-only check of what the file is, the writer, the load.
    assert timeouts == [(False, 2500), (True, 2500), (False, 2500)]


@pytest.mark.skipif(os.name != "posix", reason="POSIX file modes")
async def test_the_files_are_readable_by_their_owner_only(new_journal, db):
    """Logs hold prompts and tool output, which can be secret. The journal creates the file
    0600, and SQLite gives its -wal and -shm the same mode."""
    async with asyncio.timeout(TIMEOUT_S):
        await new_journal().append("run-1", RECORDS[0])
    for name in ("runs.db", "runs.db-wal", "runs.db-shm"):
        assert stat.S_IMODE((db.parent / name).stat().st_mode) == 0o600, name


@pytest.mark.skipif(os.name != "posix", reason="POSIX file modes and symbolic links")
async def test_a_symbolic_link_to_a_file_not_made_yet_gets_that_file_made_private(tmp_path):
    """A deployment may point the journal's path at a disk that holds the data. The journal
    creates only a file that does not exist (it never opens an existing one itself, see the
    lock tests below), so for a link it creates the file the link names, mode 0600."""
    data = tmp_path / "data"
    data.mkdir()
    link = tmp_path / "runs.db"
    link.symlink_to(data / "runs.db")
    async with asyncio.timeout(TIMEOUT_S), SqliteJournal(link) as journal:
        await journal.append("run-1", RECORDS[0])
        assert await journal.load("run-1") == RECORDS[:1]
    assert link.is_symlink()
    assert stat.S_IMODE((data / "runs.db").stat().st_mode) == 0o600


CAN_SYNC_FOLDERS = pytest.mark.skipif(
    os.name != "posix", reason="Windows cannot open a folder to sync it"
)


def folder_syncs(patch: pytest.MonkeyPatch) -> list[tuple[int, str]]:
    """(inode, how) of each folder the journal syncs from Python, in order, where `how` is
    "fsync" or "F_FULLFSYNC". SQLite syncs its own files in C, out of sight."""
    synced: list[tuple[int, str]] = []
    real_fsync = os.fsync

    def fsync(fd: int) -> None:
        real_fsync(fd)
        if shared.is_directory(fd):
            synced.append((os.fstat(fd).st_ino, "fsync"))

    patch.setattr(os, "fsync", fsync)
    if shared.FULL_FSYNC is not None:
        real_fcntl = shared.FCNTL.fcntl

        def fcntl(fd: int, command: int, *args: Any) -> Any:
            result = real_fcntl(fd, command, *args)
            if command == shared.FULL_FSYNC and shared.is_directory(fd):
                synced.append((os.fstat(fd).st_ino, "F_FULLFSYNC"))
            return result

        patch.setattr(shared.FCNTL, "fcntl", fcntl)
    return synced


@CAN_SYNC_FOLDERS
@pytest.mark.parametrize("full_fsync", [False, None], ids=["fsync", "the default"])
async def test_new_folders_and_the_new_file_are_synced_into_their_parents(
    tmp_path, monkeypatch, full_fsync
):
    """A new name survives a power cut only once the folder that holds it is synced: each
    folder the journal creates is synced into its parent, then the file's own folder, with
    F_FULLFSYNC where the journal uses it (on macOS, by default). The new folders are 0700:
    like the file, they are nobody else's business."""
    synced = folder_syncs(monkeypatch)
    path = tmp_path / "a" / "b" / "runs.db"
    journal = SqliteJournal(path) if full_fsync is None else SqliteJournal(path, full_fsync=False)
    try:
        async with asyncio.timeout(TIMEOUT_S):
            await journal.append("run-1", RECORDS[0])
            await journal.append("run-1", RECORDS[1])  # an open file: nothing more to sync
    finally:
        journal.close()
    how = "F_FULLFSYNC" if journal.full_fsync and shared.FULL_FSYNC is not None else "fsync"
    folders = [tmp_path, tmp_path / "a", tmp_path / "a" / "b"]
    assert synced == [(p.stat().st_ino, how) for p in folders]
    for folder in folders[1:]:
        assert stat.S_IMODE(folder.stat().st_mode) == 0o700, folder


@CAN_SYNC_FOLDERS
async def test_a_folder_sync_that_fails_fails_the_write_and_its_retry_works(tmp_path, monkeypatch):
    """A new file's name survives a power cut only once its folder is synced. When that sync
    fails for real (EIO), the write must not report success: StorageError, caused by the
    OSError. The retry, on a healthy disk, works and syncs the file's own folder again. The
    new folder's name in its parent is not synced again (a limit in ADR 0003, shared with
    JsonlJournal)."""
    db = tmp_path / "runs" / "runs.db"
    async with asyncio.timeout(TIMEOUT_S), SqliteJournal(db) as journal:
        with monkeypatch.context() as patch:
            failed = shared.fail_syncs(patch, only=shared.is_directory)
            with pytest.raises(StorageError) as caught:
                await journal.append("run-1", RECORDS[0])
        assert failed and isinstance(caught.value.__cause__, OSError)
        assert caught.value.__cause__.errno == errno.EIO
        synced = folder_syncs(monkeypatch)
        await journal.append("run-1", RECORDS[0])  # the retry
        assert db.parent.stat().st_ino in [inode for inode, _ in synced]
        assert await journal.load("run-1") == RECORDS[:1]


@CAN_SYNC_FOLDERS
async def test_a_folder_the_file_system_cannot_sync_is_skipped(tmp_path, monkeypatch):
    """Some file systems answer a folder fsync with EINVAL: they cannot do it at all. That is
    no failure; SQLite syncs the file's own data."""
    async with asyncio.timeout(TIMEOUT_S):
        shared.fail_syncs(monkeypatch, errno.EINVAL, only=shared.is_directory)
        async with SqliteJournal(tmp_path / "a" / "runs.db") as journal:
            await journal.append("run-1", RECORDS[0])
            assert await journal.load("run-1") == RECORDS[:1]


@pytest.mark.skipif(shared.FCNTL is None, reason="no fcntl on this platform")
async def test_a_file_system_that_cannot_full_fsync_a_folder_gets_a_plain_fsync(
    tmp_path, monkeypatch
):
    """Network and FUSE file systems may answer F_FULLFSYNC with ENOTSUP. The folder is then
    synced as far as the file system can, with fsync, and the write succeeds. (SQLite falls
    back the same way for its own files.)"""
    command = shared.FULL_FSYNC if shared.FULL_FSYNC is not None else 51  # macOS's number
    monkeypatch.setattr(journal_sqlite, "_FULL_FSYNC", command)  # pretend, off macOS
    real_fcntl, real_fsync = shared.FCNTL.fcntl, os.fsync
    refused: list[int] = []
    fsynced: list[int] = []

    def fcntl(fd: int, cmd: int, *args: Any) -> Any:
        if cmd == command:
            refused.append(os.fstat(fd).st_ino)
            raise OSError(errno.ENOTSUP, "Operation not supported")
        return real_fcntl(fd, cmd, *args)

    def fsync(fd: int) -> None:
        fsynced.append(os.fstat(fd).st_ino)
        real_fsync(fd)

    monkeypatch.setattr(shared.FCNTL, "fcntl", fcntl)
    monkeypatch.setattr(os, "fsync", fsync)
    path = tmp_path / "a" / "runs.db"
    async with asyncio.timeout(TIMEOUT_S), SqliteJournal(path, full_fsync=True) as journal:
        await journal.append("run-1", RECORDS[0])
        assert await journal.load("run-1") == RECORDS[:1]
    assert refused == fsynced == [tmp_path.stat().st_ino, (tmp_path / "a").stat().st_ino]


async def test_a_retry_that_finds_its_record_commits_it_again_before_it_returns(new_journal, db):
    """An append is durable when it returns, a retried one too. A writer killed between
    writing a commit to the WAL and syncing it can leave a commit that the next opener's
    recovery reads back from the operating system's cache, though no fsync covered it. So a
    retry writes the stored copy again, unchanged: the WAL grows by a commit, the log does
    not change, and the first "at" is kept."""
    async with asyncio.timeout(TIMEOUT_S):
        first = new_journal()
        for record in RECORDS[:2]:
            await first.append("run-1", record)
        wal = db.with_name("runs.db-wal")
        before = wal.stat().st_size
        await new_journal().append("run-1", RECORDS[1].model_copy(update={"at": T0 + 3600}))
        assert wal.stat().st_size > before
        assert await new_journal().load("run-1") == RECORDS[:2]


# ---- 3c. Files it did not make, and storage that fails ---------------------------------------------
# The rules JsonlJournal keeps for its logs, for every file SQLite opens: the file, and its
# -wal, -shm and -journal (the rollback journal) beside it. Only regular files, each with one
# name (the three beside the file on a load too); to write, files that belong to this user,
# made 0600 first. A failure of the storage itself is StorageError, caused by the OSError or
# sqlite3 error, so callers can tell it from a bad log and retry once the cause is fixed. The
# checks look at the path with os.stat only: opening the file would drop this process's
# SQLite locks on it (see 3b).

POSIX_FILES = pytest.mark.skipif(os.name != "posix", reason="hard links, FIFOs and file modes")
NOT_ROOT = pytest.mark.skipif(
    os.name != "posix" or os.geteuid() == 0, reason="POSIX permissions, which root ignores"
)


def journal_path(tmp_path: Path, linked: bool) -> tuple[Path, Path]:
    """(the path a journal is given, the file SQLite opens for it), in tmp_path/data. When
    `linked`, the path is a symbolic link, and SQLite keeps -wal, -shm and -journal beside the
    file the link names: those are the names a planted file must take to be opened."""
    (tmp_path / "data").mkdir()
    db = tmp_path / "data" / "runs.db"
    if not linked:
        return db, db
    (tmp_path / "link.db").symlink_to(db)
    return tmp_path / "link.db", db


LINKED = pytest.mark.parametrize(
    "linked", [False, True], ids=["a path", "a path that is a symbolic link"]
)
# The names SQLite opens: the file, and beside it the WAL, the WAL's shared memory, and the
# rollback journal, which every new connection looks for at its first read.
PLANTED_AT = pytest.mark.parametrize(
    "where",
    ["", "-wal", "-shm", "-journal"],
    ids=["at the file's path", "at its WAL's", "at its -shm's", "at its rollback journal's"],
)


@POSIX_FILES
@LINKED
@PLANTED_AT
async def test_a_hard_link_planted_at_a_journal_path_is_refused_and_its_target_kept(
    tmp_path, where, linked
):
    """Whoever can write to the journal's folder could link one of its names to a file of
    yours, so that SQLite would write pages, WAL frames, its shared memory or a rollback
    journal into it, or play the file back as a rollback journal and delete its name. The
    journal lets SQLite open only files with one name beside the file: the target keeps
    every byte and its name, and nothing else is created. A load is no exception: its
    read-only connection opens -wal and -shm to write, and writes -shm, where every reader
    records what it reads."""
    path, db = journal_path(tmp_path, linked)
    if where:
        async with SqliteJournal(path) as seeded:  # a journal whose writer has gone: no WAL
            await seeded.append("run-1", RECORDS[0])
    victim = tmp_path / "git-credentials"
    victim.write_bytes(b"https://user:token123@example.com")
    os.link(victim, Path(f"{db}{where}"))
    async with asyncio.timeout(TIMEOUT_S), SqliteJournal(path) as journal:
        if where:
            with pytest.raises(StorageError, match="hard links") as caught:
                await journal.load("run-1")
            assert isinstance(caught.value.__cause__, OSError)
        with pytest.raises(StorageError, match="hard links") as caught:
            await journal.append("run-1", RECORDS[1 if where else 0])
        assert isinstance(caught.value.__cause__, OSError)
    assert victim.read_bytes() == b"https://user:token123@example.com"
    assert victim.stat().st_nlink == 2
    assert names_in(db.parent) == sorted({"runs.db", f"runs.db{where}"})


@POSIX_FILES
@pytest.mark.parametrize("gone_by", ["the look", "the chmod"])
@pytest.mark.parametrize("suffix", ["-wal", "-shm", "-journal"])
async def test_a_file_sqlite_deletes_while_the_journal_looks_at_it_is_no_error(
    tmp_path, monkeypatch, suffix, gone_by
):
    """SQLite deletes its rollback journal once a new file's first write is in, and the last
    connection to leave deletes the WAL. A worker that starts at that moment can see the file
    with no name left (a stat that says 0 links), or lose it before the chmod. Neither is a
    planted hard link: it is a missing file, which is fine. Eight workers starting on one new
    file met this once in many runs."""
    path = tmp_path / "runs.db"
    async with SqliteJournal(path) as seeded:
        await seeded.append("run-1", RECORDS[0])
    real_stat, real_chmod = os.stat, os.chmod
    looked = []

    def stat_as_it_goes(name, *args, **kwargs):
        if not str(name).endswith(f"runs.db{suffix}"):
            return real_stat(name, *args, **kwargs)
        looked.append(str(name))
        fields = list(real_stat(path))
        fields[0] = 0o100644  # st_mode: others may read it, so a write makes it 0600
        fields[3] = 0 if gone_by == "the look" else 1  # st_nlink
        return os.stat_result(fields)

    def chmod_too_late(name, *args, **kwargs):
        if str(name).endswith(f"runs.db{suffix}"):
            raise FileNotFoundError(2, "No such file or directory", str(name))
        return real_chmod(name, *args, **kwargs)

    monkeypatch.setattr(journal_sqlite.os, "stat", stat_as_it_goes)
    monkeypatch.setattr(journal_sqlite.os, "chmod", chmod_too_late)
    journal_sqlite._check_files(path, write=True)
    journal_sqlite._check_files(path, write=False)
    assert len(looked) == 2


@POSIX_FILES
@LINKED
@PLANTED_AT
async def test_a_fifo_planted_at_a_journal_path_is_refused_at_once(tmp_path, where, linked):
    """Opening a FIFO waits for a writer that never comes, and journal work cannot be
    cancelled: the run, and every load, would hang for good. The journal looks before
    SQLite opens anything, at the names SQLite opens, and refuses whatever is not a regular
    file."""
    path, db = journal_path(tmp_path, linked)
    if where:
        async with SqliteJournal(path) as seeded:
            await seeded.append("run-1", RECORDS[0])
    with shared.planted_fifo(Path(f"{db}{where}")):
        started = time.monotonic()
        async with asyncio.timeout(TIMEOUT_S), SqliteJournal(path) as journal:
            with pytest.raises(StorageError, match="not a regular file"):
                await journal.load("run-1")
            with pytest.raises(StorageError, match="not a regular file") as caught:
                await journal.append("run-1", RECORDS[1 if where else 0])
            assert isinstance(caught.value.__cause__, OSError)
            with pytest.raises(StorageError, match="not a regular file"):
                async with journal.lease("run-1"):
                    pass
        assert time.monotonic() - started < TIMEOUT_S / 4


@POSIX_FILES
@pytest.mark.parametrize(
    "where",
    ["-wal", "-shm", "-journal"],
    ids=["at its WAL's path", "at its -shm's", "at its rollback journal's"],
)
async def test_a_symbolic_link_planted_beside_the_file_is_refused_and_changes_nothing(
    tmp_path, where
):
    """SQLite never follows a symbolic link at -wal, -shm or -journal (it opens them with
    O_NOFOLLOW), and neither does the journal's check: the link is refused before SQLite
    opens anything, and nothing is changed through it, not even the mode of the file it
    names, which a write would make 0600 if it followed the link."""
    db = tmp_path / "runs.db"
    async with SqliteJournal(db) as seeded:  # a journal whose writer has gone: no WAL
        await seeded.append("run-1", RECORDS[0])
    notes = tmp_path / "notes.txt"
    notes.write_bytes(b"my notes")
    os.chmod(notes, 0o644)
    os.symlink(notes, f"{db}{where}")
    async with asyncio.timeout(TIMEOUT_S), SqliteJournal(db) as journal:
        with pytest.raises(StorageError, match="not a regular file"):
            await journal.load("run-1")
        with pytest.raises(StorageError, match="not a regular file") as caught:
            await journal.append("run-1", RECORDS[1])
        assert isinstance(caught.value.__cause__, OSError)
    assert notes.read_bytes() == b"my notes"
    assert stat.S_IMODE(notes.stat().st_mode) == 0o644


@POSIX_FILES
async def test_files_that_other_users_can_read_are_made_private_before_a_write(new_journal, db):
    """A file made before the first run with a mode that lets every user read it would leak
    the run's prompts and tool output, and so would the -wal and -shm that a read gives the
    file's mode. The journal makes each of them 0600 before it writes."""
    db.write_bytes(b"")  # an empty file is a new database
    os.chmod(db, 0o666)
    async with asyncio.timeout(TIMEOUT_S):
        async with SqliteJournal(db) as journal:
            await journal.append("run-1", RECORDS[0])
            assert stat.S_IMODE(db.stat().st_mode) == 0o600
        os.chmod(db, 0o644)
        assert await new_journal().load("run-1") == RECORDS[:1]  # makes -wal and -shm
        for name in ("runs.db-wal", "runs.db-shm"):
            assert stat.S_IMODE((db.parent / name).stat().st_mode) == 0o644, name
        async with SqliteJournal(db) as journal:
            await journal.append("run-1", RECORDS[1])
            for name in ("runs.db", "runs.db-wal", "runs.db-shm"):
                assert stat.S_IMODE((db.parent / name).stat().st_mode) == 0o600, name
        assert await new_journal().load("run-1") == RECORDS[:2]


@POSIX_FILES
async def test_a_file_that_belongs_to_another_user_is_never_written(tmp_path, monkeypatch):
    """Another local user could plant a journal, with a forged approval in it, in a shared
    folder. The journal writes, and leases, only files of the user it runs as. (Reading is
    still allowed: the strict reader and the fold judge what such a file says.)"""
    db = tmp_path / "runs.db"
    async with asyncio.timeout(TIMEOUT_S):
        async with SqliteJournal(db) as journal:
            await journal.append("run-1", RECORDS[0])
        stored = query(db, "SELECT * FROM records")
        owner = db.stat().st_uid
        monkeypatch.setattr(os, "geteuid", lambda: owner + 1)  # as if someone else made it
        async with SqliteJournal(db) as journal:
            with pytest.raises(StorageError, match="belongs to another user"):
                await journal.append("run-1", RECORDS[1])
            with pytest.raises(StorageError, match="belongs to another user"):
                async with journal.lease("run-1"):
                    pass
            assert await journal.load("run-1") == RECORDS[:1]
    assert query(db, "SELECT * FROM records") == stored


def pages_of(path: Path) -> bytes:
    """Every page of a journal's file, read through sqlite3: this process never opens a
    journal's file itself."""
    conn = _connect(path.absolute().as_uri() + "?mode=ro", uri=True)
    try:
        return conn.serialize()
    finally:
        conn.close()


def rollback_journal(pages: bytes) -> bytes:
    """A hot rollback journal that holds `pages` (a whole database) as the pages to put back,
    in SQLite's documented format (https://www.sqlite.org/fileformat.html, "The Rollback
    Journal"): a header padded to a sector, then each page's number, bytes and checksum."""
    page_size = int.from_bytes(pages[16:18], "big")
    page_size = 65536 if page_size == 1 else page_size  # how the header writes 64 KiB
    count, sector, nonce = len(pages) // page_size, 4096, 0x5EED5EED
    fields = (0xFFFFFFFF, nonce, count, sector, page_size)  # -1 records: up to the file's end
    header = bytes.fromhex("d9d505f920a163d7") + b"".join(f.to_bytes(4, "big") for f in fields)
    journal = bytearray(header.ljust(sector, b"\0"))
    for number in range(1, count + 1):
        page = pages[(number - 1) * page_size : number * page_size]
        checksum = nonce + sum(page[i] for i in range(page_size - 200, 0, -200))
        journal += number.to_bytes(4, "big") + page + (checksum % 2**32).to_bytes(4, "big")
    return bytes(journal)


@POSIX_FILES
async def test_another_users_rollback_journal_is_never_played_back_into_the_file(
    tmp_path, monkeypatch
):
    """SQLite plays a hot rollback journal it finds beside a database back into the file, as
    it would undo a write that a crash cut short. So whoever may create a file in the
    journal's folder could write the log through the journal's own writer, with no race and
    without ever opening the database: here another user's file holds every page of a log
    of its own, with a forged record at seq 1. The writer refuses it, as it refuses every
    file of another user, and nothing of it is read: a load may not undo a write, and says
    so. (A rollback journal of the journal's own user is still played back: a crash in a
    new file's first write leaves one, section 7.)"""
    db = tmp_path / "victim" / "runs.db"
    rollback = db.with_name("runs.db-journal")  # where SQLite looks for the file's journal
    planted = tmp_path / "planter" / "runs.db"
    real_stat = os.stat

    def another_users(path: Any, *args: Any, **kwargs: Any) -> os.stat_result:
        info = real_stat(path, *args, **kwargs)
        if not os.fspath(path).endswith("-journal"):
            return info
        fields = list(info)
        fields[4] = info.st_uid + 1  # st_uid
        return os.stat_result(fields)

    async with asyncio.timeout(TIMEOUT_S):
        async with SqliteJournal(db) as journal:
            await journal.append("run-1", RECORDS[0])
            await journal.append("run-1", RECORDS[1])
        async with SqliteJournal(planted) as journal:
            await journal.append("run-1", RECORDS[0])
            await journal.append("run-1", RECORDS[2].model_copy(update={"seq": 1}))
        before = await fingerprint(db.parent)
        rollback.write_bytes(rollback_journal(pages_of(planted)))  # all a planter needs
        with monkeypatch.context() as patch:
            patch.setattr(os, "stat", another_users)
            async with SqliteJournal(db) as journal:
                with pytest.raises(StorageError, match="belongs to another user") as caught:
                    await journal.append("run-1", RECORDS[2])
                assert isinstance(caught.value.__cause__, OSError)
                assert caught.value.__cause__.filename == str(rollback)
                with pytest.raises(StorageError, match="journal holds a write that did not"):
                    await journal.load("run-1")
        os.remove(rollback)
        assert await fingerprint(db.parent) == before
        async with SqliteJournal(db) as journal:
            assert await journal.load("run-1") == RECORDS[:2]


@NOT_ROOT
async def test_a_file_nobody_may_read_raises_storage_error_until_it_is_fixed(tmp_path):
    """A file the process may not open is a storage failure, not a bad log: StorageError,
    caused by SQLite's error, from load and from append, and the run reads again once the
    permission is fixed."""
    db = tmp_path / "runs.db"
    async with asyncio.timeout(TIMEOUT_S):
        async with SqliteJournal(db) as journal:
            await journal.append("run-1", RECORDS[0])
        os.chmod(db, 0)
        try:
            async with SqliteJournal(db) as journal:
                with pytest.raises(StorageError) as caught:
                    await journal.load("run-1")
                assert isinstance(caught.value.__cause__, sqlite3.OperationalError)
                assert caught.value.__cause__.sqlite_errorcode == sqlite3.SQLITE_CANTOPEN
                with pytest.raises(StorageError):
                    await journal.append("run-1", RECORDS[1])
        finally:
            os.chmod(db, 0o600)
        async with SqliteJournal(db) as journal:
            assert await journal.load("run-1") == RECORDS[:1]


@NOT_ROOT
async def test_a_file_that_may_only_be_read_is_read_and_a_write_raises_storage_error(tmp_path):
    """A journal file this process may only read (mode 0400, a read-only mount) still loads.
    A write or a lease fails with StorageError, caused by SQLite's SQLITE_READONLY, after a
    rollback: nothing was stored, and the same append works once the file may be written."""
    db = tmp_path / "runs.db"
    async with asyncio.timeout(TIMEOUT_S):
        async with SqliteJournal(db) as journal:
            await journal.append("run-1", RECORDS[0])
        os.chmod(db, 0o400)
        try:
            async with SqliteJournal(db) as journal:
                assert await journal.load("run-1") == RECORDS[:1]
                with pytest.raises(StorageError, match="can be retried") as caught:
                    await journal.append("run-1", RECORDS[1])
                cause = caught.value.__cause__
                assert isinstance(cause, sqlite3.OperationalError)
                assert cause.sqlite_errorcode & 0xFF == sqlite3.SQLITE_READONLY
                with pytest.raises(StorageError) as caught:
                    async with journal.lease("run-1"):
                        pass
                assert isinstance(caught.value.__cause__, sqlite3.OperationalError)
        finally:
            # The read made -wal and -shm with the file's mode, 0400: SQLite copies it.
            for name in ("runs.db", "runs.db-wal", "runs.db-shm"):
                if (tmp_path / name).exists():
                    os.chmod(tmp_path / name, 0o600)
        async with SqliteJournal(db) as journal:
            await journal.append("run-1", RECORDS[1])
            assert await journal.load("run-1") == RECORDS[:2]


STORAGE_CASES = [
    "a folder at the file's path",
    "a file nobody may read",
    "a folder it may not write",
]


@NOT_ROOT
@pytest.mark.parametrize("case", STORAGE_CASES)
async def test_storage_failures_raise_storage_error_from_the_journal_and_the_agent(tmp_path, case):
    """Whatever the storage does, the caller gets StorageError, caused by the OSError or the
    sqlite3 error, never a raw one: from load, and through the agent from aget and arun. A
    folder it may not write fails only when a run must be written: a run never written has
    nothing to read."""
    folder = tmp_path / "runs"
    db = folder / "runs.db"
    folder.mkdir()
    if case == "a folder at the file's path":
        db.mkdir()
    elif case == "a file nobody may read":
        async with SqliteJournal(db) as seeded:
            await seeded.append("run-1", log_of("run-1", 1)[0])
        os.chmod(db, 0)
    else:
        os.chmod(folder, 0o500)
    readable = case == "a folder it may not write"
    try:
        async with asyncio.timeout(TIMEOUT_S), SqliteJournal(db) as journal:
            agent = Agent("fake", provider=FakeLLM("hi"), journal=journal)
            if readable:
                assert await journal.load("run-1") == []
                assert await agent.aget("run-1") is None
            else:
                with pytest.raises(StorageError) as from_load:
                    await journal.load("run-1")
                assert isinstance(from_load.value.__cause__, OSError | sqlite3.Error)
                with pytest.raises(StorageError):
                    await agent.aget("run-1")
            with pytest.raises(StorageError) as from_arun:
                await agent.arun("hello", run_id="run-1")
            assert isinstance(from_arun.value.__cause__, OSError | sqlite3.Error)
    finally:
        os.chmod(folder, 0o700)
        if db.is_file():
            os.chmod(db, 0o600)


async def test_a_busy_run_is_refused_in_the_words_every_journal_uses(tmp_path):
    """RunBusyError reads the same whichever journal holds the run: who drives it, and that
    load() reads it with no lease. (SqliteJournal has its own copy of the words, so that it
    imports nothing private from journal.py; this keeps the two the same.)"""
    said: list[str] = []
    async with asyncio.timeout(TIMEOUT_S):
        for first, second in (
            (SqliteJournal(tmp_path / "runs.db"), SqliteJournal(tmp_path / "runs.db")),
            (JsonlJournal(tmp_path / "jsonl"), JsonlJournal(tmp_path / "jsonl")),
        ):
            async with first.lease("r"):
                busy = await refused_at_once(second.lease("r"))
                assert isinstance(busy, RunBusyError)
                said.append(str(busy))
            if isinstance(first, SqliteJournal) and isinstance(second, SqliteJournal):
                await first.aclose()
                await second.aclose()
    for text in said:
        assert text.startswith("run 'r' is being driven by "), text
        assert text.endswith(
            ". Wait until it is done, or read the run with load(), which needs no lease."
        ), text


# ---- 3b. SQLite's locks hold -------------------------------------------------------------------------
# Every connection to a WAL database holds SQLite's SHARED lock on the file for as long as it
# is open, so that no other process takes the file EXCLUSIVE (a connection in
# locking_mode=EXCLUSIVE, or the last one to close) and deletes the WAL that this process
# still writes into. POSIX drops every lock a process holds on a file as soon as the process
# closes any descriptor of that file (https://www.sqlite.org/howtocorrupt.html#posix_close_bug).
# A journal once opened the file itself on every connect, to create it with mode 0600, and
# closed it again: every lock of the process on the file was gone from then on.

POSIX_LOCKS = pytest.mark.skipif(os.name != "posix", reason="POSIX advisory locks")

# SQLite's unix VFS takes SHARED as a read lock on 510 bytes from PENDING_BYTE + 2, and
# EXCLUSIVE as a write lock on the same bytes. A process never conflicts with its own locks,
# so only another process can tell whether this one holds SHARED.
CAN_TAKE_EXCLUSIVE = """
import fcntl, os, sys

fd = os.open(sys.argv[1], os.O_RDWR)
try:
    fcntl.lockf(fd, fcntl.LOCK_EX | fcntl.LOCK_NB, 510, 0x40000000 + 2, 0)
except OSError:
    print("held")
else:
    print("free")
"""


async def shared_lock_held(db: Path) -> bool:
    """True while some process holds SQLite's SHARED lock on the file, as another process sees it."""
    async with child(CAN_TAKE_EXCLUSIVE, db) as probe:
        said = await probe.line()
    assert said in ("held", "free"), said
    return said == "held"


@POSIX_LOCKS
async def test_a_second_journal_in_the_process_leaves_the_first_ones_lock_alone(new_journal, db):
    """One Agent per request, each with its own journal on the file: the second journal's
    first write opens its connection while the first one's is open. The first one keeps its
    SHARED lock, as seen from another process."""
    async with asyncio.timeout(TIMEOUT_S):
        await new_journal().append("a", log_of("a", 1)[0])
        assert await shared_lock_held(db)
        await new_journal().append("b", log_of("b", 1)[0])
        assert await shared_lock_held(db)


@POSIX_LOCKS
@pytest.mark.parametrize("connects", ["its first write", "a write after close()", "a retry"])
async def test_a_writer_that_connects_while_a_load_reads_keeps_the_lock(
    new_journal, db, monkeypatch, connects
):
    """One journal is enough to meet it: a status page loads the run (its read connection
    holds SHARED) just when the journal's writer connects, for its first write, after
    close(), or for the retry of a write that failed. SQLite counts the process's SHARED lock
    as held by the load, so the writer's connection takes no lock of its own. Had the load's
    lock been dropped, the process would hold none once the load ends."""
    seeded = new_journal()
    for record in RECORDS[:2]:
        await seeded.append("run-1", record)
    await seeded.aclose()

    reading, release, refusing = threading.Event(), threading.Event(), threading.Event()

    def setup(conn: sqlite3.Connection, writer: bool) -> None:
        if writer:

            def authorize(action: int, table: str | None, *_: object) -> int:
                if refusing.is_set() and (action, table) == (sqlite3.SQLITE_INSERT, "records"):
                    refusing.clear()
                    return sqlite3.SQLITE_DENY
                return sqlite3.SQLITE_OK

            conn.set_authorizer(authorize)
            return

        def trace(statement: str) -> None:
            if statement.startswith("SELECT v, seq, at, event_json, crc FROM records"):
                reading.set()
                release.wait(TIMEOUT_S)

        conn.set_trace_callback(trace)

    on_every_connection(monkeypatch, setup)
    journal = new_journal()
    then = RECORDS[2]
    async with asyncio.timeout(TIMEOUT_S):
        if connects != "its first write":
            await journal.append("run-1", RECORDS[2])
            then = RECORDS[3]
            if connects == "a write after close()":
                await journal.aclose()
            else:
                refusing.set()
                with pytest.raises(LogError, match="not authorized"):
                    await journal.append("run-1", then)  # its connection is closed after this
        loading = asyncio.create_task(journal.load("run-1"))
        assert await asyncio.to_thread(reading.wait, TIMEOUT_S), "the load never started"
        await journal.append("run-1", then)  # the writer connects while the load holds SHARED
        release.set()
        assert len(await loading) >= 2
        assert await shared_lock_held(db)
        assert await journal.load("run-1") == RECORDS[: then.seq + 1]


EXCLUSIVE_WRITER = """
import sqlite3, sys

conn = sqlite3.connect(sys.argv[1], timeout=0.2, isolation_level=None)
try:
    conn.execute("PRAGMA locking_mode = EXCLUSIVE")
    conn.execute(
        "INSERT INTO records (run_id, seq, v, at, event_json) VALUES ('admin', 0, 1, NULL, ?)",
        (sys.argv[2],),
    )
    print("wrote")
except sqlite3.OperationalError as error:
    print("refused:", error)
conn.close()
"""


async def test_no_other_process_takes_the_file_exclusive_while_a_journal_has_it_open(
    new_journal, db
):
    """What the lock is for. A maintenance script or the sqlite3 shell in
    locking_mode=EXCLUSIVE skips the WAL's shared memory and only needs the file EXCLUSIVE.
    While a journal has the file open it is refused. When it got in (the lock was gone after
    a second journal's first write), its close deleted the WAL under this process, and
    either its commit or the journal's acknowledged append was lost."""
    holder, status = new_journal(), new_journal()
    event_json = RECORDS[0].event.model_dump_json()
    async with asyncio.timeout(TIMEOUT_S):
        await holder.append("run-1", RECORDS[0])
        await status.append("s", log_of("s", 1)[0])
        async with child(EXCLUSIVE_WRITER, db, event_json) as other:
            said = await other.line()
        assert said.startswith("refused") and "locked" in said, said
        await holder.append("run-1", RECORDS[1])
        await holder.aclose()
        await status.aclose()
    assert query(db, "SELECT run_id, seq FROM records ORDER BY run_id, seq") == [
        ("run-1", 0),
        ("run-1", 1),
        ("s", 0),
    ]


CLOSING_WORKER = """
import asyncio, sys
from meshloop.events import Record, ToolFinished
from meshloop.journal_sqlite import SqliteJournal

async def main():
    async with SqliteJournal(sys.argv[1]) as journal:
        event = ToolFinished(turn=1, call_id="x0", name="read", output="x")
        await journal.append("other-run", Record(seq=0, event=event))
    print("closed", flush=True)

asyncio.run(main())
"""

LOOKER = """
import asyncio, json, sys
from meshloop import RunBusyError
from meshloop.journal_sqlite import SqliteJournal

async def main():
    async with SqliteJournal(sys.argv[1]) as journal:
        seen = [record.seq for record in await journal.load("run-1")]
        try:
            async with journal.lease("run-1"):
                took = "took the run"
        except RunBusyError:
            took = "busy"
    print(json.dumps({"seen": seen, "lease": took}), flush=True)

asyncio.run(main())
"""


@pytest.mark.skipif(
    sqlite3.sqlite_version_info >= (3, 51, 0),
    reason="SQLite 3.51 and later will not delete a WAL that another process still maps",
)
async def test_before_sqlite_3_51_another_workers_close_leaves_the_wal_of_a_held_run(
    new_journal, db
):
    """Ubuntu 24.04 and Debian 12 Pythons link SQLite older than 3.51. There, once this
    process had lost its lock, an ordinary close in another worker believed it was the
    file's last user: it deleted the WAL that this process went on writing into. This
    process's acknowledged appends and lease renewals were invisible from then on, a third
    worker took the held run with the same epoch again, and this holder was not fenced."""
    settings = {"lease_ttl": 1.0, "renew_every": 0.2, "busy_timeout": 0.5}
    holder = new_journal(**settings)
    async with asyncio.timeout(4 * TIMEOUT_S), holder.lease("run-1"):
        await holder.append("run-1", RECORDS[0])
        await new_journal(**settings).append("s", log_of("s", 1)[0])  # a second journal
        async with child(CLOSING_WORKER, db) as worker:
            assert await worker.line() == "closed"
        wal_kept = db.with_name("runs.db-wal").exists()
        await holder.append("run-1", RECORDS[1])
        await asyncio.sleep(1.3)  # past lease_ttl: only renewals the others see keep the run
        async with child(LOOKER, db) as looker:
            third_worker = json.loads(await looker.line())
        assert (wal_kept, third_worker) == (True, {"seen": [0, 1], "lease": "busy"})
        await holder.append("run-1", RECORDS[2])
    assert await new_journal().load("run-1") == RECORDS[:3]
    assert lease_of(db, "run-1")[:2] == (None, 1)


# ---- 4. load only reads ------------------------------------------------------------------------------


async def test_load_writes_nothing_and_creates_nothing_where_no_file_exists(new_journal, tmp_path):
    """A status page may call load at any time: it reads on a read-only connection, so it
    changes no byte of the file or its WAL, and where no file exists it creates nothing."""
    path = tmp_path / "runs" / "journal.db"
    async with asyncio.timeout(TIMEOUT_S):
        assert await new_journal(path).load("run-1") == []
        assert not (tmp_path / "runs").exists()
        writer = new_journal(path)
        for record in RECORDS[:3]:
            await writer.append("run-1", record)
        before = await fingerprint(path.parent)
        assert sorted(before) == ["journal.db", "journal.db-wal"]
        assert await new_journal(path).load("run-1") == RECORDS[:3]
        assert await new_journal(path).load("never-written") == []
        assert await fingerprint(path.parent) == before


async def test_with_no_writer_connected_load_creates_sqlites_wal_files_and_leaves_them(
    new_journal, db
):
    """What no reader of a WAL database avoids. The last writer to close folded the WAL into
    the file and removed -wal and -shm. A read needs them (it records in -shm where it reads),
    so load creates them, empty, with the file's mode 0600, and leaves them for the next
    writer, whose last close removes them again. The file itself does not change."""
    writer = new_journal()
    async with asyncio.timeout(TIMEOUT_S):
        for record in RECORDS[:2]:
            await writer.append("run-1", record)
        await writer.aclose()
        assert names_in(db.parent) == ["runs.db"]
        before = await fingerprint(db.parent)
        assert await new_journal().load("run-1") == RECORDS[:2]
        assert names_in(db.parent) == ["runs.db", "runs.db-shm", "runs.db-wal"]
        after = await fingerprint(db.parent)
        assert after["runs.db"] == before["runs.db"]
        assert db.with_name("runs.db-wal").stat().st_size == 0
        if os.name == "posix":
            for name in ("runs.db-wal", "runs.db-shm"):
                assert stat.S_IMODE((db.parent / name).stat().st_mode) == 0o600, name
        async with SqliteJournal(db) as next_writer:
            await next_writer.append("run-1", RECORDS[2])
        assert names_in(db.parent) == ["runs.db"]


@pytest.mark.skipif(os.name != "posix", reason="POSIX folder modes")
@pytest.mark.skipif(hasattr(os, "geteuid") and os.geteuid() == 0, reason="root ignores modes")
@LINKED
async def test_a_reader_that_may_not_create_files_reads_only_while_a_writer_is_connected(
    new_journal, tmp_path, linked
):
    """A reader that may not create files in the folder (a read-only mount, a folder of
    another user) reads while a writer has the file open, since -wal and -shm exist then.
    With no writer connected, SQLite would have to create them first, and the StorageError
    says so instead of only "attempt to write a readonly database". It names the files and
    the folder where SQLite makes them: for a path that is a symbolic link, beside the file
    the link names."""
    path, db = journal_path(tmp_path, linked)
    folder = db.parent
    writer = new_journal(path)
    try:
        async with asyncio.timeout(TIMEOUT_S):
            await writer.append("run-1", RECORDS[0])
            folder.chmod(0o500)
            assert await new_journal(path).load("run-1") == RECORDS[:1]
            folder.chmod(0o700)
            await writer.aclose()
            assert names_in(folder) == ["runs.db"]
            folder.chmod(0o500)
            with pytest.raises(StorageError, match="may not create files in") as caught:
                await new_journal(path).load("run-1")
            assert (  # tmp_path has no symbolic link in it: pytest resolves its base
                "SQLite must create runs.db-wal and runs.db-shm beside the file to read it, "
                f"and this process may not create files in {folder}:"
            ) in str(caught.value)
            assert isinstance(caught.value.__cause__, sqlite3.OperationalError)
    finally:
        folder.chmod(0o700)
    assert names_in(folder) == ["runs.db"]


async def test_load_never_waits_for_a_write_in_progress(new_journal, monkeypatch):
    """WAL lets readers work while a writer holds the write lock: load answers at once with
    what is committed, and the write in progress shows up once it commits, never half."""
    stall = Stall(monkeypatch, "INSERT INTO records")
    writer = new_journal()
    async with asyncio.timeout(TIMEOUT_S):
        await writer.append("run-1", RECORDS[0])
        stall.armed.set()
        writing = asyncio.create_task(writer.append("run-1", RECORDS[1]))
        await stall.wait()  # inside its transaction, holding SQLite's write lock
        assert await new_journal().load("run-1") == RECORDS[:1]
        stall.release.set()
        await writing
        assert await new_journal().load("run-1") == RECORDS[:2]


# ---- 5. What is stored -----------------------------------------------------------------------------


async def test_text_that_tends_to_break_formats_reads_back_exactly(new_journal):
    """Newlines, quotes, NUL, Unicode line separators: the event is one JSON text in one
    column, so nothing can split or truncate it."""
    records = [
        Record(seq=i, event=ToolFinished(turn=1, call_id=f"c{i}", name="read", output=text))
        for i, text in enumerate(TRICKY_TEXT.values())
    ]
    async with asyncio.timeout(TIMEOUT_S):
        writer = new_journal()
        for record in records:
            await writer.append("run-1", record)
        assert await new_journal().load("run-1") == records


@pytest.mark.parametrize("at", [float("nan"), float("inf"), None], ids=["NaN", "infinity", "none"])
async def test_a_time_that_is_not_a_finite_number_is_stored_as_none(new_journal, at):
    """As in a JSON line, where such a number is written as null. "at" is for people and is
    never compared, so nothing else changes."""
    record = RECORDS[0].model_copy(update={"at": at})
    async with asyncio.timeout(TIMEOUT_S):
        await new_journal().append("run-1", record)
        assert await new_journal().load("run-1") == [record.model_copy(update={"at": None})]


async def test_text_that_utf8_cannot_encode_is_refused_and_nothing_is_written(new_journal, db):
    """A lone surrogate (what os.fsdecode gives for a file name that is not UTF-8) cannot be
    stored. A clear LogError that says what to do, and not one byte of the record stored."""
    journal = new_journal()
    listing = ToolFinished(turn=1, call_id="c1", name="list_files", output="report-\udcff.txt")
    async with asyncio.timeout(TIMEOUT_S):
        await journal.append("run-1", RECORDS[0])
        with pytest.raises(LogError, match="cannot encode") as caught:
            await journal.append("run-1", Record(seq=1, event=listing))
        assert "clean_text" in str(caught.value)
        assert caught.value.__cause__ is not None
        assert query(db, "SELECT count(*) FROM records") == [(1,)]
        await journal.append("run-1", RECORDS[1])  # the journal still works


async def test_a_run_id_that_utf8_cannot_encode_can_neither_be_written_nor_leased(new_journal):
    """SQLite stores text as UTF-8, so such an id could not be stored, or found again. Its
    run is refused before anything is written, and it reads as a run that was never written."""
    journal = new_journal()
    run_id = "run-\udcff"
    async with asyncio.timeout(TIMEOUT_S):
        assert await journal.load(run_id) == []
        with pytest.raises(LogError, match="cannot encode"):
            await journal.append(run_id, RECORDS[1])
        with pytest.raises(LogError, match="cannot encode"):
            async with journal.lease(run_id):
                pass


async def test_a_record_of_another_schema_version_is_never_written(new_journal, db):
    """A reader refuses any v but its own, so a writer never stores one: the run would be
    unreadable from then on. It is refused before the file is even created."""
    async with asyncio.timeout(TIMEOUT_S):
        with pytest.raises(LogError, match="schema version 2"):
            await new_journal().append("run-1", RECORDS[0].model_copy(update={"v": 2}))
    assert not db.exists()


@pytest.mark.parametrize(("event", "says"), shared.UNREADABLE_BACK)
async def test_a_record_that_would_not_read_back_as_given_is_never_written(
    new_journal, db, event, says
):
    """pydantic writes an int of any length, but json reads at most 4,300 digits, and NaN is
    written as null. Stored, such a record would make the run unreadable, or read back as
    something else, so the journal reads each row back before it stores it, as load would,
    and refuses it with a plain LogError. Nothing is written, and the journal goes on."""
    journal = new_journal()
    async with asyncio.timeout(TIMEOUT_S):
        await journal.append("run-1", RECORDS[0])
        with pytest.raises(LogError, match=says) as caught:
            await journal.append("run-1", Record(seq=1, at=T0, event=event))
        assert not isinstance(caught.value, StorageError)
        assert query(db, "SELECT seq FROM records") == [(0,)]
        await journal.append("run-1", RECORDS[1])
        assert await new_journal().load("run-1") == RECORDS[:2]


# ---- 6. A damaged log is refused, never guessed at -------------------------------------------------

DAMAGE = [
    pytest.param(
        "UPDATE records SET v = 2 WHERE seq = 1", "schema version 2", id="a newer meshloop's record"
    ),
    pytest.param(
        "UPDATE records SET v = 1.5 WHERE seq = 1", "schema version 1.5", id="a version of 1.5"
    ),
    pytest.param(
        """UPDATE records SET event_json = '{"type": "run_finished", "stop_reason": "answer",
        "mood": "happy"}' WHERE seq = 1""",
        "mood",
        id="a field this version does not know",
    ),
    pytest.param(
        """UPDATE records SET event_json = '{"type": "run_fin' WHERE seq = 1""",
        "not JSON",
        id="an event cut short",
    ),
    pytest.param(
        "UPDATE records SET event_json = x'7b7d' WHERE seq = 1",
        "not text",
        id="an event stored as bytes",
    ),
    pytest.param("DELETE FROM records WHERE seq = 1", "where seq 1 belongs", id="a deleted record"),
    pytest.param(
        "UPDATE records SET run_id = 'run-9' WHERE seq = 0",
        "where seq 0 belongs",
        id="a record moved to another run",
    ),
    pytest.param(
        """UPDATE records SET event_json = replace(event_json, '"run-1"', '"run-9"'),
        crc = NULL WHERE seq = 0""",
        "run_started of run 'run-9'",
        id="a run_started of another run",
    ),
]


@pytest.mark.parametrize(("damage", "says"), DAMAGE)
async def test_a_damaged_log_is_refused_by_load_and_left_as_it_is(new_journal, db, damage, says):
    """A record this version cannot read exactly, or a log with a hole, is LogError: a
    reader never guesses, and load repairs nothing (it only reads). It is a bad log, not a
    failure of the storage, so it is never StorageError: a retry would not help."""
    async with asyncio.timeout(TIMEOUT_S):
        writer = new_journal()
        for record in RECORDS[:3]:
            await writer.append("run-1", record)
        edit(db, damage)
        damaged = query(db, "SELECT * FROM records ORDER BY run_id, seq")
        with pytest.raises(LogError, match=says) as caught:
            await new_journal().load("run-1")
        assert not isinstance(caught.value, StorageError)
    assert query(db, "SELECT * FROM records ORDER BY run_id, seq") == damaged


def damage_pages(path: Path) -> None:
    """Overwrite every page of a database file but the first (its header and its list of
    tables) with 0xAA bytes, as a failing disk or a stray write would. Only for a file that
    no connection of this process has open: opening and closing a file whose SQLite locks
    this process holds would drop them."""
    data = bytearray(path.read_bytes())
    page_size = int.from_bytes(data[16:18], "big")
    page_size = 65536 if page_size == 1 else page_size  # how the header writes 64 KiB
    data[page_size:] = b"\xaa" * (len(data) - page_size)
    path.write_bytes(bytes(data))


@pytest.mark.parametrize(
    ("damage", "code"),
    [
        pytest.param("random bytes", sqlite3.SQLITE_NOTADB, id="a file of random bytes"),
        pytest.param("damaged pages", sqlite3.SQLITE_CORRUPT, id="a journal with damaged pages"),
    ],
)
async def test_a_file_sqlite_cannot_use_is_a_plain_log_error_and_is_left_as_it_is(
    tmp_path, damage, code
):
    """SQLite's own verdict on the file decides the error. A file that is not a database
    (SQLITE_NOTADB), or a journal whose pages are damaged (SQLITE_CORRUPT), cannot be used as
    it is: load and append raise a plain LogError caused by SQLite's error, never
    StorageError, because a retry would fail the same way and only a person can repair the
    file. Not a byte of it changes."""
    db = tmp_path / "runs.db"
    if damage == "random bytes":
        db.write_bytes(random.Random(20261225).randbytes(8192))
    else:
        async with SqliteJournal(db) as seeded:  # closed: its WAL is folded into the file
            for record in RECORDS[:3]:
                await seeded.append("run-1", record)
        damage_pages(db)
    async with asyncio.timeout(TIMEOUT_S):
        before = await fingerprint(tmp_path)
        async with SqliteJournal(db) as journal:
            for attempt in (
                lambda: journal.load("run-1"),
                lambda: journal.append("run-1", RECORDS[0]),
            ):
                with pytest.raises(LogError, match="cannot use the file as it is") as caught:
                    await attempt()
                assert not isinstance(caught.value, StorageError)
                cause = caught.value.__cause__
                assert isinstance(cause, sqlite3.DatabaseError)
                assert cause.sqlite_errorcode & 0xFF == code
        assert (await fingerprint(tmp_path))["runs.db"] == before["runs.db"]


def coerced_rows() -> list[tuple[Any, ...]]:
    """The 7 rows of test_shared_shapes' wrong-JSON-type test: an event, a field, and a value
    of the wrong JSON type for it ("1" for an int, "yes" for a bool). Taken from that test's
    own parametrize mark, so the two suites judge the same rows."""
    test = shapes.test_a_stored_value_of_the_wrong_json_type_is_refused_not_converted
    (mark,) = [m for m in test.pytestmark if m.name == "parametrize"]
    rows = [tuple(getattr(row, "values", row)) for row in mark.args[1]]
    assert len(rows) == 7
    return rows


def row_id(row: tuple[Any, ...]) -> str:
    event, field, value = row
    return f"{event.type}.{field}={value!r}"


@pytest.mark.parametrize("row", coerced_rows(), ids=row_id)
async def test_a_stored_value_of_the_wrong_json_type_is_refused_by_load_and_by_a_retry(
    new_journal, db, row
):
    """The rows of the schema policy, stored in SQLite: an edited or foreign row that holds
    "turn": "1" or "cache_safe": "yes" is refused by load, and by a retry of the record that
    seq held, never converted (a lax reader would have read "yes" as True). Each row is
    parsed with events.load_record, the strict reader every journal uses."""
    event: Event
    event, field, value = row
    record = Record(seq=1, at=T0, event=event)
    raw = json.loads(event.model_dump_json())
    raw[field] = value
    async with asyncio.timeout(TIMEOUT_S):
        writer = new_journal()
        await writer.append("run-1", RECORDS[0])
        await writer.append("run-1", record)
        set_event_json(db, "run-1", 1, json.dumps(raw))
        with pytest.raises(LogError, match="does not match schema version 1") as caught:
            await new_journal().load("run-1")
        assert not isinstance(caught.value, StorageError)
        with pytest.raises(LogError, match="does not match schema version 1"):
            await new_journal().append("run-1", record)
        set_event_json(db, "run-1", 1, event.model_dump_json())  # the stored value, put back
        assert await new_journal().load("run-1") == [RECORDS[0], record]


def set_event_json(path: Path, run_id: str, seq: int, event_json: str) -> None:
    """Replace one stored event's JSON in a run without checksums, as a writer of layout 1
    left them (beside a checksum, the edit alone would be refused)."""
    conn = _connect(path, isolation_level=None)
    try:
        conn.execute(
            "UPDATE records SET event_json = ? WHERE run_id = ? AND seq = ?",
            (event_json, run_id, seq),
        )
        conn.execute("UPDATE records SET crc = NULL WHERE run_id = ?", (run_id,))
    finally:
        conn.close()


ROW_DAMAGE = [
    pytest.param(
        "UPDATE records SET seq = 'two' WHERE seq = 2", "seq is not a whole number", id="text seq"
    ),
    pytest.param(
        "UPDATE records SET seq = 1.5 WHERE seq = 2", "seq is not a whole number", id="seq 1.5"
    ),
    pytest.param(
        "UPDATE records SET at = 'noon' WHERE seq = 1", "time is not a number", id="text time"
    ),
    pytest.param(
        "UPDATE records SET v = 'one' WHERE seq = 1", "schema version 'one'", id="text version"
    ),
    pytest.param(
        "UPDATE records SET event_json = '[]' WHERE seq = 1", "JSON object", id="an event list"
    ),
    pytest.param(
        # The event's text closes its object and goes on: a second "event" key in the line
        # that load_record parses. JSON parsers differ in which of two keys they keep
        # (pydantic 2.7 the first, 2.14 the last), so the row is refused, not read either way.
        """UPDATE records SET event_json = event_json || ', "event": {"type": "run_finished",
        "stop_reason": "answer"}' WHERE seq = 1""",
        "not JSON",
        id="an event that adds a second event to the record",
    ),
    pytest.param(
        """UPDATE records SET event_json = event_json || ', "seq": 1' WHERE seq = 2""",
        "not JSON",
        id="an event that adds a second seq to the record",
    ),
]


@pytest.mark.parametrize(("damage", "says"), ROW_DAMAGE)
async def test_a_row_whose_columns_do_not_make_one_record_is_refused(new_journal, db, damage, says):
    """SQLite keeps a value of another type in a column when it cannot convert it ('one' in
    an INTEGER column), and the event is text that an editor can change at will. load
    builds each record from the row's columns and its event's text, and refuses a row that
    does not make exactly one record of this version, whatever is in it."""
    async with asyncio.timeout(TIMEOUT_S):
        writer = new_journal()
        for record in RECORDS[:3]:
            await writer.append("run-1", record)
        edit(db, damage)
        with pytest.raises(LogError, match=says) as caught:
            await new_journal().load("run-1")
        assert not isinstance(caught.value, StorageError)


@pytest.mark.parametrize(
    ("damage", "says"),
    [
        pytest.param(DAMAGE[0].values[0], "schema version 2", id="the stored copy is unreadable"),
        pytest.param(DAMAGE[5].values[0], "has no seq 1", id="the stored copy is gone"),
    ],
)
async def test_a_retry_at_a_damaged_seq_is_refused(new_journal, db, damage, says):
    """A retry is judged against the stored copy, so a copy that cannot be read, or that is
    missing below the end, stops it: the journal cannot say the record is stored."""
    async with asyncio.timeout(TIMEOUT_S):
        writer = new_journal()
        for record in RECORDS[:3]:
            await writer.append("run-1", record)
        edit(db, damage)
        with pytest.raises(LogError, match=says):
            await new_journal().append("run-1", RECORDS[1])


# ---- 6b. The version 1 golden logs ------------------------------------------------------------------
# tests/sdk/data holds version 1 logs that are never edited: golden-v1.jsonl and the
# golden-v1-shapes-*.jsonl logs, which hold the other value of every optional and enum field
# and, between them, leave out every key that has a default. They are read through
# JsonlJournal.load, as runs are, and stored again in SQLite.

GOLDEN_LOGS = [shared.GOLDEN_V1, *shared.GOLDEN_SHAPES]


def without_defaults(event: Event) -> str:
    """The event's JSON with every key left out whose value is its default (but "type", which
    says what the event is), as a row written before those fields existed would hold it."""
    slim = json.loads(event.model_dump_json(exclude_defaults=True))
    return json.dumps({"type": event.type, **slim})


async def test_every_golden_log_is_here():
    """The logs are found by name, so a file that moved would leave nothing to round-trip:
    golden-v1.jsonl and the eleven shapes logs, and every one added since."""
    assert sorted(GOLDEN_LOGS) == sorted(shared.DATA.glob("golden-v1*.jsonl"))
    assert len(GOLDEN_LOGS) >= 12
    assert [path.stem for path in shared.GOLDEN_SHAPES] == sorted(shared.GOLDEN_ENDINGS)


@pytest.mark.parametrize("path", GOLDEN_LOGS, ids=lambda path: path.stem)
async def test_the_golden_logs_round_trip_through_sqlite_and_fold_the_same(
    new_journal, db, tmp_path, path
):
    """Every version 1 golden log, stored in SQLite under its own run id, loads back record
    for record from another journal, folds to the same state, and takes each record again
    as a retry that changes nothing. Rows that leave out every key with a default (as an
    older writer's would) load to the same records too. A log left open (a run that waits
    for its provider to come back) has no run_finished, and folds to no ending here too."""
    (tmp_path / "jsonl").mkdir()
    records = await shared.golden_records(path, tmp_path / "jsonl")
    run_id = path.stem
    state = RunState.from_events([r.event for r in records])
    assert (state.finished is not None) == (records[-1].event.type == "run_finished")
    if state.finished is not None and path.stem in shared.GOLDEN_ENDINGS:
        assert state.finished.stop_reason is shared.GOLDEN_ENDINGS[path.stem]
    async with asyncio.timeout(TIMEOUT_S):
        writer = new_journal()
        for record in records:
            await writer.append(run_id, record)
        loaded = await new_journal().load(run_id)
        assert loaded == records
        assert RunState.from_events([r.event for r in loaded]) == state
        for record in records:
            await writer.append(run_id, record)  # each one a retry
        assert query(db, "SELECT count(*) FROM records") == [(len(records),)]
        for record in records:
            set_event_json(db, run_id, record.seq, without_defaults(record.event))
        assert await new_journal().load(run_id) == records


# ---- 7. Layout versions and migrations -------------------------------------------------------------


async def test_a_file_with_a_newer_layout_is_refused_and_left_alone(new_journal, db):
    """A newer meshloop may change the tables. This one then neither reads the file nor
    writes it, and does not try to "fix" it: not even a journal that opened the file before
    the newer meshloop migrated it (a rolling deploy) writes another record."""
    async with asyncio.timeout(TIMEOUT_S):
        old = new_journal()
        await old.append("run-1", RECORDS[0])
        edit(db, "UPDATE schema_version SET version = 3")
        stored = query(db, "SELECT * FROM records")
        with pytest.raises(LogError, match="layout 3"):
            await new_journal().load("run-1")
        with pytest.raises(LogError, match="newer meshloop"):
            await new_journal().append("run-1", RECORDS[1])
        with pytest.raises(LogError, match="layout 3"):
            await old.append("run-1", RECORDS[1])
    assert query(db, "SELECT version FROM schema_version") == [(3,)]
    assert query(db, "SELECT * FROM records") == stored


@pytest.mark.parametrize(
    "made_by",
    ["CREATE TABLE notes (text TEXT)", "PRAGMA application_id = 42"],
    ids=["a database with tables of its own", "a file another program marked as its own"],
)
async def test_a_database_of_another_program_is_refused_and_left_alone(new_journal, db, made_by):
    """A journal pointed at the wrong file must not turn it into a journal: not one byte of
    it changes, not even its journal mode."""
    edit(db, made_by)
    async with asyncio.timeout(TIMEOUT_S):
        before = await fingerprint(db.parent)
        with pytest.raises(LogError, match="another program"):
            await new_journal().append("run-1", RECORDS[0])
        with pytest.raises(LogError, match="another program"):
            await new_journal().load("run-1")
        assert await fingerprint(db.parent) == before
    assert names_in(db.parent) == ["runs.db"]


FOREIGN_WAL_PROGRAM = """
import os, sqlite3, sys

conn = sqlite3.connect(sys.argv[1], isolation_level=None)
conn.execute("PRAGMA journal_mode = WAL")
conn.execute("PRAGMA wal_autocheckpoint = 0")
conn.execute("CREATE TABLE notes (text TEXT)")
conn.execute("INSERT INTO notes VALUES ('hello')")
print("written", flush=True)
os._exit(0)  # no checkpoint: its last commits are only in its WAL
"""


async def test_the_wal_of_another_programs_database_is_never_folded_into_it(new_journal, tmp_path):
    """Another program's WAL database whose WAL still holds commits: it was killed, or it
    never checkpoints because a replication tool reads its WAL. The journal reads what the
    file is on a read-only connection. Its writer connection, the last user of the file when
    it closed, would have checkpointed that WAL into the file and deleted it. Every byte of
    the file and of its WAL stays (only SQLite's shared memory, -shm, takes the reads)."""
    db = tmp_path / "notes.db"
    async with asyncio.timeout(TIMEOUT_S):
        async with child(FOREIGN_WAL_PROGRAM, db) as program:
            assert await program.line() == "written"
        before = await fingerprint(tmp_path)
        assert sorted(before) == ["notes.db", "notes.db-wal"]
        with pytest.raises(LogError, match="another program"):
            await new_journal(db).append("run-1", RECORDS[0])
        with pytest.raises(LogError, match="another program"):
            await new_journal(db).load("run-1")
        assert await fingerprint(tmp_path) == before
    assert names_in(tmp_path) == ["notes.db", "notes.db-shm", "notes.db-wal"]
    assert query(db, "SELECT text FROM notes") == [("hello",)]


DIES_IN_ITS_FIRST_WRITE = """
import os, sqlite3, sys

conn = sqlite3.connect(sys.argv[1], isolation_level=None)  # a new file: rollback journal mode
conn.execute("PRAGMA cache_size = 1")  # so the transaction spills into the file before COMMIT
conn.execute("BEGIN")
conn.execute("CREATE TABLE t (x)")
for _ in range(2000):
    conn.execute("INSERT INTO t VALUES (?)", ("x" * 500,))
print("inside", flush=True)
os._exit(0)  # a crash: the file holds half a transaction, its rollback journal the way back
"""
# What a load that meets a rollback journal says undoes it.
UNDOES_IT = "the first append or lease of a SqliteJournal that has the file to itself undoes it"


async def test_a_new_file_whose_first_writer_died_mid_transaction_is_rolled_back_and_used(
    new_journal, db
):
    """A crash in the middle of the first transaction on a new file leaves a hot rollback
    journal. A read-only connection cannot roll it back (SQLITE_READONLY_ROLLBACK), so the
    read-only check of what the file is leaves the file to the writer's connection: SQLite
    rolls the transaction back, as any program opening the file would, and the file is new
    and empty again, so the journal makes it a journal. A load before that cannot read the
    file, and its StorageError names the rollback journal and what undoes it."""
    db.parent.mkdir(parents=True, exist_ok=True)
    async with asyncio.timeout(TIMEOUT_S):
        async with child(DIES_IN_ITS_FIRST_WRITE, db) as program:
            assert await program.line() == "inside"
        assert names_in(db.parent) == ["runs.db", "runs.db-journal"]
        with pytest.raises(sqlite3.OperationalError) as refused:
            query(db, "SELECT count(*) FROM sqlite_master")  # read-only, as the check reads
        assert refused.value.sqlite_errorcode == sqlite3.SQLITE_READONLY_ROLLBACK
        journal = new_journal()
        with pytest.raises(StorageError, match=r"runs\.db-journal holds a write") as caught:
            await journal.load("run-1")
        assert UNDOES_IT in str(caught.value)
        cause = caught.value.__cause__
        assert isinstance(cause, sqlite3.OperationalError)
        assert cause.sqlite_errorcode == sqlite3.SQLITE_READONLY_ROLLBACK
        assert names_in(db.parent) == ["runs.db", "runs.db-journal"]
        await journal.append("run-1", RECORDS[0])
        assert await journal.load("run-1") == RECORDS[:1]
    assert "runs.db-journal" not in names_in(db.parent)


async def test_a_rollback_journal_beside_a_file_in_use_waits_for_a_journal_alone_on_it(
    new_journal, db
):
    """A crash leaves a rollback journal only before the file is in WAL mode, as above. One
    that appears beside a file in use (here this user's own, with the file's own pages, so
    undoing it changes no record) waits: the connected writer never looks for it again, and
    its shared lock stops another journal from undoing it, so that journal's write fails as
    busy and can be retried. Loads fail meanwhile, and their words say what undoes it."""
    rollback = db.with_name("runs.db-journal")
    async with asyncio.timeout(TIMEOUT_S):
        first, second = new_journal(), new_journal(busy_timeout=0.1)
        await first.append("run-1", RECORDS[0])
        await first.append("run-1", RECORDS[1])
        rollback.write_bytes(rollback_journal(pages_of(db)))
        with pytest.raises(StorageError, match=r"runs\.db-journal holds a write") as caught:
            await first.load("run-1")
        assert UNDOES_IT in str(caught.value)
        await first.append("run-1", RECORDS[1])  # a retry, on a connection that never looks
        assert rollback.exists()
        with pytest.raises(StorageError, match="database is locked"):
            await second.append("run-1", RECORDS[2])
        await first.aclose()
        await second.append("run-1", RECORDS[2])  # the same append: now it is alone
        assert not rollback.exists()
        assert await second.load("run-1") == RECORDS[:3]


async def test_a_migration_is_all_or_nothing(new_journal, db, monkeypatch):
    """The story for the next layout, run on a made-up layout 3 that adds a column. A
    migration runs in the transaction that records the new version, so one that fails half
    way leaves the file at layout 2, unchanged and still usable. One that works brings the
    file to layout 3, and its records read back. A meshloop that knows only layout 2 then
    refuses the file instead of misreading it."""
    async with asyncio.timeout(TIMEOUT_S):
        await new_journal().append("run-1", RECORDS[0])
        layout_2 = journal_sqlite._MIGRATIONS
        add_column = "ALTER TABLE records ADD COLUMN epoch INTEGER"

        monkeypatch.setattr(
            journal_sqlite, "_MIGRATIONS", (*layout_2, (add_column, "SELECT no_such_function()"))
        )
        with pytest.raises(LogError, match="no_such_function"):
            await new_journal().append("run-1", RECORDS[1])
        assert query(db, "SELECT version FROM schema_version") == [(2,)]
        assert "epoch" not in {row[1] for row in query(db, "PRAGMA table_info(records)")}

        monkeypatch.setattr(journal_sqlite, "_MIGRATIONS", (*layout_2, (add_column,)))
        monkeypatch.setitem(journal_sqlite._LOAD_QUERIES, 3, journal_sqlite._LOAD_QUERIES[2])
        await new_journal().append("run-1", RECORDS[1])
        assert query(db, "SELECT version FROM schema_version") == [(3,)]
        assert "epoch" in {row[1] for row in query(db, "PRAGMA table_info(records)")}
        assert await new_journal().load("run-1") == RECORDS[:2]

        monkeypatch.delitem(journal_sqlite._LOAD_QUERIES, 3)  # a meshloop that knows layout 2
        with pytest.raises(LogError, match="layout 3"):
            await new_journal().load("run-1")


# ---- 8. When a write fails ---------------------------------------------------------------------------

FAULTS = ["the insert is refused", "the commit is refused", "the disk is full"]


@pytest.mark.parametrize("fault", FAULTS)
async def test_a_failed_write_is_rolled_back_and_its_retry_stores_the_record_once(
    new_journal, monkeypatch, fault
):
    """journal.py promises a failed append raises StorageError (caused by the sqlite3 error)
    and can be retried. Here the database refuses the INSERT, or the COMMIT, or runs out of room:
    each time the transaction is rolled back, nothing of the record is stored, and the retry
    stores it exactly once."""
    failing = threading.Event()

    def setup(conn: sqlite3.Connection, writer: bool) -> None:
        if not writer:
            return
        if fault == "the disk is full":
            if failing.is_set():
                conn.execute("PRAGMA max_page_count = 1")  # no page beyond the ones in use
            return
        refused = (
            (sqlite3.SQLITE_INSERT, "records")
            if fault == "the insert is refused"
            else (sqlite3.SQLITE_TRANSACTION, "COMMIT")
        )

        def authorize(action: int, arg1: str | None, *_: object) -> int:
            if failing.is_set() and (action, arg1) == refused:
                return sqlite3.SQLITE_DENY
            return sqlite3.SQLITE_OK

        conn.set_authorizer(authorize)

    on_every_connection(monkeypatch, setup)
    big = Record(
        seq=1, at=T0, event=ToolFinished(turn=1, call_id="c1", name="read", output="x" * 200_000)
    )
    async with asyncio.timeout(TIMEOUT_S):
        journal = new_journal()
        await journal.append("run-1", RECORDS[0])  # its connection is open before the fault
        failing.set()
        if fault == "the disk is full":
            journal = new_journal()  # the page limit is set when a connection opens
        with pytest.raises(StorageError, match="can be retried") as caught:
            await journal.append("run-1", big)
        assert isinstance(caught.value.__cause__, sqlite3.Error)
        assert await new_journal().load("run-1") == RECORDS[:1]
        failing.clear()
        await journal.append("run-1", big)  # the retry, on a fresh connection
        await journal.append("run-1", big)  # and again: a no-op
        assert await new_journal().load("run-1") == [RECORDS[0], big]


DISK_THAT_REFUSES_WRITES = """
import asyncio, json, os, resource, signal, sys
from meshloop.events import Record, ToolFinished
from meshloop.journal_sqlite import SqliteJournal

path = sys.argv[1]
small = Record(seq=0, at=0.0, event=ToolFinished(turn=1, call_id="c0", name="read", output="hi"))
output = "x" * 300_000
big = Record(seq=1, at=1.0, event=ToolFinished(turn=1, call_id="c1", name="read", output=output))

async def main():
    said = {"raised": None}
    async with SqliteJournal(path) as journal:
        await journal.append("run-1", small)
        # From here no file of this process may grow past the WAL's size plus 64 KB: the big
        # record's WAL frames cannot all be written (EFBIG, since SIGXFSZ is ignored).
        signal.signal(signal.SIGXFSZ, signal.SIG_IGN)
        soft, hard = resource.getrlimit(resource.RLIMIT_FSIZE)
        resource.setrlimit(resource.RLIMIT_FSIZE, (os.stat(path + "-wal").st_size + 65536, hard))
        try:
            await journal.append("run-1", big)
        except Exception as exc:
            said["raised"] = type(exc).__name__
            said["cause"] = type(exc.__cause__).__name__
            said["code"] = getattr(exc.__cause__, "sqlite_errorcode", None)
        finally:
            resource.setrlimit(resource.RLIMIT_FSIZE, (soft, hard))
        said["stored after the failure"] = [r.seq for r in await journal.load("run-1")]
        await journal.append("run-1", big)  # the retry, on a disk that takes writes again
        said["stored after the retry"] = await journal.load("run-1") == [small, big]
    print(json.dumps(said), flush=True)

asyncio.run(main())
"""


@pytest.mark.skipif(os.name != "posix", reason="a file size limit (RLIMIT_FSIZE) and SIGXFSZ")
async def test_a_write_the_disk_refuses_is_storage_error_and_its_retry_stores_the_record(db):
    """The commonest failure of real storage: the disk refuses a write, and SQLite says
    SQLITE_IOERR. Here the operating system refuses it for real: a file size limit
    (RLIMIT_FSIZE, with SIGXFSZ ignored) fails the WAL write of a big record with EFBIG,
    which SQLite reports as SQLITE_IOERR_WRITE. The append raises StorageError caused by
    that error, after a rollback: nothing of the record is stored, and the same append
    works once the disk takes writes again. It runs in a second process, because the limit
    holds for every file a process writes."""
    async with asyncio.timeout(TIMEOUT_S), child(DISK_THAT_REFUSES_WRITES, db) as program:
        said = json.loads(await program.line())
    assert said["raised"] == "StorageError"
    assert said["cause"] == "OperationalError"
    assert said["code"] & 0xFF == sqlite3.SQLITE_IOERR
    assert said["stored after the failure"] == [0]
    assert said["stored after the retry"] is True


async def test_a_write_waits_busy_timeout_for_another_writer_then_fails_and_can_be_retried(
    new_journal, db
):
    """Another process holds SQLite's write lock (a long transaction). The append waits
    busy_timeout for it, then fails with StorageError, writing nothing; once the lock is free
    the retry works."""
    journal = new_journal(busy_timeout=0.2)
    async with asyncio.timeout(TIMEOUT_S):
        await journal.append("run-1", RECORDS[0])
        other = _connect(db, isolation_level=None)
        other.execute("BEGIN IMMEDIATE")
        try:
            started = time.monotonic()
            with pytest.raises(StorageError, match="locked") as caught:
                await journal.append("run-1", RECORDS[1])
            assert time.monotonic() - started >= 0.2
            assert isinstance(caught.value.__cause__, sqlite3.OperationalError)
        finally:
            other.execute("ROLLBACK")
            other.close()
        await journal.append("run-1", RECORDS[1])
        assert await journal.load("run-1") == RECORDS[:2]


async def test_the_first_switch_of_a_new_file_to_wal_waits_for_another_writer(new_journal, db):
    """Switching a new file to WAL is a write made while holding a read lock. While another
    connection holds the write lock, SQLite fails the switch at once instead of waiting (that
    could deadlock), which made one of two workers that opened a new file together fail. The
    journal tries the switch again until busy_timeout, and only then gives up."""
    db.parent.mkdir(parents=True, exist_ok=True)
    other = _connect(db, isolation_level=None)
    other.execute("BEGIN IMMEDIATE")  # a new file is in rollback mode: this is its write lock
    later: asyncio.TimerHandle | None = None
    try:
        async with asyncio.timeout(TIMEOUT_S):
            started = time.monotonic()
            with pytest.raises(StorageError, match="locked") as caught:
                await new_journal(busy_timeout=0.2).append("run-1", RECORDS[0])
            assert time.monotonic() - started >= 0.2
            assert isinstance(caught.value.__cause__, sqlite3.OperationalError)
            later = asyncio.get_running_loop().call_later(0.3, other.execute, "ROLLBACK")
            started = time.monotonic()
            await new_journal(busy_timeout=5).append("run-1", RECORDS[0])
            assert time.monotonic() - started >= 0.25
            assert await new_journal().load("run-1") == RECORDS[:1]
    finally:
        if later is not None:
            later.cancel()
        other.close()
    assert query(db, "PRAGMA journal_mode") == [("wal",)]


# ---- 9. Threads, cancels and close() ---------------------------------------------------------------


async def test_journal_work_never_waits_behind_asyncios_default_threads(new_journal, monkeypatch):
    """Sync tools that time out keep their threads in asyncio's default executor. If commits
    queued behind them, a hung tool would stop the log, so the journal has threads of its own."""
    names: set[str] = set()
    on_every_connection(
        monkeypatch,
        lambda conn, writer: conn.set_trace_callback(
            lambda _: names.add(threading.current_thread().name)
        ),
    )
    loop = asyncio.get_running_loop()
    loop.set_default_executor(ThreadPoolExecutor(max_workers=1))
    release = threading.Event()
    hung = loop.run_in_executor(None, release.wait, 3 * TIMEOUT_S)  # holds the only thread
    try:
        async with asyncio.timeout(TIMEOUT_S):
            journal = new_journal()
            async with journal.lease("run-1"):
                for record in RECORDS[:3]:
                    await journal.append("run-1", record)
                assert await journal.load("run-1") == RECORDS[:3]
    finally:
        release.set()
        await hung
    assert names == {"meshloop-journal-write_0", "meshloop-journal-read_0"}


async def test_a_cancelled_append_lands_before_the_cancel_does(new_journal, monkeypatch):
    """task.cancel() cannot stop a thread that is committing. The append waits for it, so
    when the CancelledError arrives the record is stored, and a run resumed right after the
    cancel never writes the same seq twice."""
    stall = Stall(monkeypatch, "COMMIT")
    journal = new_journal()
    async with asyncio.timeout(TIMEOUT_S):
        await journal.append("run-1", RECORDS[0])
        stall.armed.set()
        append = asyncio.create_task(journal.append("run-1", RECORDS[1]))
        await stall.wait()
        append.cancel()
        for _ in range(5):  # let the loop deliver the cancel
            await asyncio.sleep(0)
        assert not append.done()  # still waiting for its commit
        stall.release.set()
        with pytest.raises(asyncio.CancelledError):
            await append
        assert await new_journal().load("run-1") == RECORDS[:2]
        await journal.append("run-1", RECORDS[2])
        assert await new_journal().load("run-1") == RECORDS[:3]


async def test_a_cancel_while_the_lease_is_taken_still_frees_the_run(new_journal, db, monkeypatch):
    """The lease landed in the database just as its caller was cancelled. It is released on
    the way out all the same, so the run is not locked until it expires."""
    stall = Stall(monkeypatch, "INSERT OR REPLACE INTO leases")
    stall.armed.set()
    async with asyncio.timeout(TIMEOUT_S):
        attempt = asyncio.create_task(hold(new_journal().lease("run-1")))
        await stall.wait()
        attempt.cancel()
        stall.release.set()
        with pytest.raises(asyncio.CancelledError):
            await attempt
        assert lease_of(db, "run-1")[:2] == (None, 1)  # it was taken, then released
        async with new_journal().lease("run-1"):
            assert lease_of(db, "run-1")[1] == 2


async def test_close_does_not_wait_and_the_journal_keeps_working(new_journal, db, monkeypatch):
    """close() returns while a write is in progress; that write still lands, then the
    connection closes on its own thread (the last one to close folds the WAL into the file
    and removes it). A journal used after close() opens new threads and a new connection."""
    stall = Stall(monkeypatch, "COMMIT")
    journal = new_journal()
    async with asyncio.timeout(TIMEOUT_S):
        await journal.append("run-1", RECORDS[0])
        stall.armed.set()
        append = asyncio.create_task(journal.append("run-1", RECORDS[1]))
        await stall.wait()
        journal.close()  # returns while the commit waits
        stall.release.set()
        await append
        await journal.append("run-1", RECORDS[2])
        assert await journal.load("run-1") == RECORDS[:3]
        journal.close()
        await eventually(lambda: not db.with_name("runs.db-wal").exists(), "the last close")
    assert stall.released_in_time == [True]  # had close() waited, the stall would have timed out
    async with SqliteJournal(db) as reader:
        assert await reader.load("run-1") == RECORDS[:3]


async def test_async_with_closes_the_journal_and_waits_for_its_connection(db):
    """`async with SqliteJournal(path) as journal` ends with aclose(), which waits: once the
    block is over the connection is closed. It was the file's last one, so SQLite has folded
    the WAL into the file and removed -wal and -shm."""
    async with asyncio.timeout(TIMEOUT_S):
        async with SqliteJournal(db) as journal:
            await journal.append("run-1", RECORDS[0])
            assert names_in(db.parent) == ["runs.db", "runs.db-shm", "runs.db-wal"]
        assert names_in(db.parent) == ["runs.db"]
        await journal.aclose()  # again: nothing to close
    assert query(db, "SELECT count(*) FROM records") == [(1,)]


LEAVES_A_JOURNAL = """
import asyncio, sys
from meshloop.events import Record, ToolFinished
from meshloop.journal_sqlite import SqliteJournal

journal = SqliteJournal(sys.argv[1])
event = ToolFinished(turn=1, call_id="c0", name="read", output="x")
asyncio.run(journal.append("run-1", Record(seq=0, event=event)))
if sys.argv[2] == "close()":
    journal.close()  # does not wait
elif sys.argv[2] == "aclose()":
    asyncio.run(journal.aclose())
print("exiting", flush=True)
"""


@pytest.mark.parametrize("ends", ["close()", "aclose()", "never closed"])
async def test_a_closed_journal_leaves_no_open_connection_when_its_process_exits(db, ends):
    """close() returns at once, and the connection is still closed, on the writer thread,
    before the interpreter exits. Python 3.13 and later warn about a sqlite3 connection that
    is never closed (shown here with -X dev); a journal never closed is the control that
    shows this test would see the warning."""
    if ends == "never closed" and sys.version_info < (3, 13):
        pytest.skip("Python 3.13 added the warning for a sqlite3 connection never closed")
    async with asyncio.timeout(TIMEOUT_S):
        async with child(LEAVES_A_JOURNAL, db, ends, flags=("-X", "dev")) as script:
            assert await script.line() == "exiting"
            assert script.process.stderr is not None
            said = (await script.process.stderr.read()).decode()
            assert await script.process.wait() == 0, said
    assert ("unclosed database" in said) == (ends == "never closed"), said


async def test_eight_workers_starting_on_a_new_file_at_once_all_write_their_runs(new_journal):
    """Eight journals (eight worker processes) open a file that does not exist yet, at the
    same moment. One creates the tables, the others wait their turn, and every run is whole."""
    workers = [new_journal() for _ in range(8)]

    async def drive(number: int, journal: SqliteJournal) -> None:
        run_id = f"run-{number}"
        async with journal.lease(run_id):
            for record in log_of(run_id):
                await journal.append(run_id, record)

    async with asyncio.timeout(TIMEOUT_S):
        await asyncio.gather(*(drive(n, j) for n, j in enumerate(workers)))
        for number in range(8):
            assert await new_journal().load(f"run-{number}") == log_of(f"run-{number}")


async def test_two_journals_racing_for_one_seq_store_one_and_refuse_the_other(new_journal):
    """The check and the write are one transaction, so exactly one of two writers wins a
    seq, and the loser writes nothing."""
    contenders = [
        Record(seq=1, event=ToolFinished(turn=1, call_id="c1", name="read", output=text))
        for text in ("A", "B")
    ]
    async with asyncio.timeout(TIMEOUT_S):
        await new_journal().append("run-1", RECORDS[0])
        outcomes = await asyncio.gather(
            *(new_journal().append("run-1", r) for r in contenders), return_exceptions=True
        )
        assert sorted(type(o).__name__ for o in outcomes) == ["LogError", "NoneType"]
        winner = contenders[outcomes.index(None)]
        assert await new_journal().load("run-1") == [RECORDS[0], winner]


async def test_two_journals_can_take_turns_driving_a_run(new_journal):
    """A run can move between workers: each lease reads what the last holder wrote."""
    first, second = new_journal(), new_journal()
    async with asyncio.timeout(TIMEOUT_S):
        async with first.lease("run-1"):
            for record in RECORDS[:3]:
                await first.append("run-1", record)
        async with second.lease("run-1"):
            assert await second.load("run-1") == RECORDS[:3]
            for record in RECORDS[3:6]:
                await second.append("run-1", record)
        async with first.lease("run-1"):
            for record in RECORDS[6:]:
                await first.append("run-1", record)
        assert await new_journal().load("run-1") == RECORDS


@pytest.mark.parametrize("ending", ["paused", "raised", "crashed", "finished"])
async def test_a_run_is_free_again_however_arun_ends(new_journal, db, ending):
    """Whether arun pauses, raises on bad input, dies in a hook or finishes, its lease is
    released, so another worker (a second journal on the file) continues at once."""
    hooks = [test_durability.CrashAfter(ApprovalRequested)] if ending == "crashed" else []

    @tool(requires_approval=True)
    def pay(amount: int) -> str:
        """Pay an amount in USD."""
        return "paid"

    script = [calls(call("pay", {"amount": 5}, id="c1")), reply("Paid.")]
    first = Agent(
        "fake", provider=FakeLLM(*script), tools=[pay], journal=new_journal(), hooks=hooks
    )
    async with asyncio.timeout(TIMEOUT_S):
        if ending == "crashed":
            with pytest.raises(test_durability.Crash):
                await first.arun("pay 5", run_id="r")
        else:
            assert (await first.arun("pay 5", run_id="r")).paused
        if ending == "raised":
            with pytest.raises(ValueError):
                await first.arun(run_id="r", approvals={"no-such-call": True})
        if ending == "finished":
            assert (await first.arun(run_id="r", approvals={"c1": True})).ok
        assert lease_of(db, "r")[0] is None
        other = Agent("fake", provider=FakeLLM(*script[1:]), tools=[pay], journal=new_journal())
        assert (await other.arun(run_id="r", approvals={"c1": True})).ok


# ---- 10. Leases and fencing ----------------------------------------------------------------------


async def test_fenced_error_is_a_log_error_that_a_retry_cannot_fix():
    """A fenced write is not a storage failure: retrying it fails the same way, so it is a
    LogError and never a StorageError, which callers retry. It is the same class wherever it
    is imported from: meshloop.journal_sqlite, and meshloop.errors and meshloop once the
    shared modules export it."""
    assert issubclass(FencedError, LogError)
    assert not issubclass(FencedError, StorageError)
    assert getattr(meshloop.errors, "FencedError", FencedError) is FencedError
    assert getattr(meshloop, "FencedError", FencedError) is FencedError
    assert getattr(meshloop, "SqliteJournal", SqliteJournal) is SqliteJournal


async def test_each_lease_gets_the_next_epoch_and_a_release_keeps_it(new_journal, db):
    """The epoch counts the run's leases and never goes back, whoever held them: a release
    clears the holder and keeps the epoch, so the next holder gets a higher one."""
    first, second = new_journal(), new_journal()
    epochs = []
    async with asyncio.timeout(TIMEOUT_S):
        for journal in (first, second, first):
            async with journal.lease("run-1"):
                holder, epoch, _ = lease_of(db, "run-1")
                assert holder.startswith(f"{os.getpid()}@{socket.gethostname()}/")
                epochs.append(epoch)
            assert lease_of(db, "run-1")[:2] == (None, epoch)
    assert epochs == [1, 2, 3]
    assert query(db, "SELECT count(*) FROM leases") == [(1,)]


async def test_a_run_another_journal_holds_is_refused_at_once_and_names_its_holder(new_journal):
    """Two parts of one app, or two processes: the second is refused without waiting, told
    who holds the run and for how long, and other runs stay free."""
    clock = Clock()
    first, second = new_journal(clock=clock), new_journal(clock=clock)
    async with asyncio.timeout(TIMEOUT_S), first.lease("run-1"):
        busy = await refused_at_once(second.lease("run-1"))
        assert "another journal in this process" in str(busy)
        assert "epoch 1" in str(busy) and "30.0 s more" in str(busy)
        async with second.lease("run-2"):
            pass


async def test_a_lease_that_ran_out_is_taken_over_with_the_next_epoch(new_journal, db):
    """A holder that stops renewing (paused, hung) loses the run after lease_ttl, and the
    next caller takes it with epoch + 1. Until then, the run is busy."""
    clock = Clock()
    stale, fresh = new_journal(clock=clock), new_journal(clock=clock)
    async with asyncio.timeout(TIMEOUT_S), stale.lease("run-1"):
        clock.advance(stale.lease_ttl - 1)
        await refused_at_once(fresh.lease("run-1"))
        clock.advance(2)
        async with fresh.lease("run-1"):
            assert lease_of(db, "run-1")[1:] == (2, clock.now + fresh.lease_ttl)


@pytest.mark.proof(FENCING)
async def test_a_holder_whose_lease_ran_out_writes_nothing_not_even_a_retry(new_journal):
    """The fence at the journal's level. The stale holder wakes up and carries on where it
    was: its next record is exactly the one the new holder wrote. The seq rule alone takes
    that for a harmless retry; the epoch check refuses it, and every later record too."""
    clock = Clock()
    stale, fresh = new_journal(clock=clock), new_journal(clock=clock)
    async with asyncio.timeout(TIMEOUT_S):
        async with stale.lease("run-1"):
            for record in RECORDS[:3]:
                await stale.append("run-1", record)
            clock.advance(stale.lease_ttl + 1)  # the holder is paused past its lease...
            async with fresh.lease("run-1"):  # ...and another worker takes the run
                await fresh.append("run-1", RECORDS[3])
                with pytest.raises(FencedError, match=r"lease \(epoch 1\) ran out") as caught:
                    await stale.append("run-1", RECORDS[3])  # the same record: a "retry"
                assert "holds epoch 2" in str(caught.value)
                assert isinstance(caught.value, LogError)
                with pytest.raises(FencedError):
                    await stale.append("run-1", RECORDS[4])
        assert await new_journal().load("run-1") == RECORDS[:4]


async def test_a_stale_holders_release_leaves_the_new_holders_lease_alone(new_journal, db):
    """When the stale holder's block finally ends, its release names its own lease, which
    is gone: the new holder keeps the run."""
    clock = Clock()
    stale, fresh = new_journal(clock=clock), new_journal(clock=clock)
    async with asyncio.timeout(TIMEOUT_S), contextlib.AsyncExitStack() as stack:
        await stack.enter_async_context(stale.lease("run-1"))
        clock.advance(stale.lease_ttl + 1)
        async with fresh.lease("run-1"):
            held = lease_of(db, "run-1")
            await stack.aclose()  # the stale block ends, and releases what it thinks it holds
            assert lease_of(db, "run-1") == held
            await fresh.append("run-1", RECORDS[0])


async def test_a_holder_whose_lease_expired_keeps_writing_until_another_takes_the_run(new_journal):
    """Expiry alone fences nobody: a write is refused only once the run has a newer epoch.
    Until then the holder, slow as it was, is still the only writer, so its appends land."""
    clock = Clock()
    holder = new_journal(clock=clock)
    async with asyncio.timeout(TIMEOUT_S), holder.lease("run-1"):
        clock.advance(holder.lease_ttl * 10)
        for record in RECORDS[:2]:
            await holder.append("run-1", record)
        assert await new_journal().load("run-1") == RECORDS[:2]


async def test_an_append_without_the_lease_is_refused_while_another_caller_holds_it(new_journal):
    """A writer that holds no lease may write a run nobody holds, as with every journal. While
    another caller holds the run, it is fenced out; once that lease is released or has run
    out, it may write again."""
    clock = Clock()
    holder, outsider = new_journal(clock=clock), new_journal(clock=clock)
    async with asyncio.timeout(TIMEOUT_S):
        await outsider.append("run-1", RECORDS[0])
        async with holder.lease("run-1"):
            with pytest.raises(FencedError, match="holds no lease"):
                await outsider.append("run-1", RECORDS[1])
            await holder.append("run-1", RECORDS[1])
            clock.advance(holder.lease_ttl + 1)
            await outsider.append("run-1", RECORDS[2])  # the lease ran out
        await outsider.append("run-1", RECORDS[3])  # and now it is released
        assert await new_journal().load("run-1") == RECORDS[:4]


async def test_a_held_lease_is_renewed_and_outlives_its_ttl(new_journal, db):
    """While the block runs, the lease is renewed every renew_every seconds, so a run that
    takes longer than lease_ttl keeps its driver."""
    clock = Clock()
    holder = new_journal(clock=clock, lease_ttl=10, renew_every=0.02, busy_timeout=1)
    other = new_journal(clock=clock)
    async with asyncio.timeout(TIMEOUT_S):
        async with holder.lease("run-1"):
            assert lease_of(db, "run-1")[2] == T0 + 10
            clock.advance(6)
            await eventually(lambda: lease_of(db, "run-1")[2] == T0 + 16, "a renewal")
            clock.advance(6)  # past the first expiry, inside the renewed lease
            await refused_at_once(other.lease("run-1"))
        async with other.lease("run-1"):
            pass


async def test_a_renewal_that_fails_is_tried_again_soon_not_a_whole_interval_later(
    new_journal, monkeypatch, caplog
):
    """The lease runs out lease_ttl after the last renewal that worked, so each renewal is
    due renew_every after the start of that one, and one that fails is tried again after a
    tenth of renew_every. With the defaults (30 s, every 10 s, 5 s of waiting for a lock), a
    renewal that waits and fails at 15 s is tried again at 16 s. Waiting a whole interval
    would try at 25 s, and that try's own wait for the lock could run past 30 s."""
    attempts: list[float] = []
    renew = SqliteJournal._renew

    def failing_once(self: SqliteJournal, run_id: str, holder: str, epoch: int) -> bool:
        attempts.append(time.monotonic())
        if len(attempts) == 1:
            raise LogError("the disk said no")
        return renew(self, run_id, holder, epoch)

    monkeypatch.setattr(SqliteJournal, "_renew", failing_once)
    holder = new_journal(lease_ttl=10, renew_every=0.5, busy_timeout=1)
    async with asyncio.timeout(TIMEOUT_S), holder.lease("run-1"):
        await eventually(lambda: len(attempts) >= 3, "three renewals")
    failed, retried, next_one = attempts[:3]
    assert retried - failed < 0.3  # a tenth of renew_every later, not a whole one
    assert next_one - retried >= 0.4  # renew_every after the start of the one that worked
    assert "Trying again in 0.05 s" in caplog.text


@pytest.mark.skipif(os.name != "posix", reason="a holder is checked with os.kill(pid, 0)")
@pytest.mark.parametrize(
    ("holder", "taken"),
    [
        pytest.param("ended", True, id="its process has ended: taken at once"),
        pytest.param("alive", False, id="its process is alive: busy"),
        pytest.param("elsewhere", False, id="it names another machine: busy, pids say nothing"),
        pytest.param(
            "another namespace", False, id="another PID namespace on this host (a container): busy"
        ),
        pytest.param("unknown namespace", False, id="a PID space its holder could not name: busy"),
        pytest.param("another form", False, id="a name of another form: busy"),
    ],
)
async def test_a_lease_whose_holder_process_has_ended_is_taken_at_once(
    new_journal, db, holder, taken
):
    """A crash leaves the lease row behind, claiming the run until it expires. On this machine
    a holder whose pid no longer exists is gone for sure, so its run is taken at once. A
    reused pid looks alive, which only waits for the expiry, and a pid from another machine
    proves nothing either way. Neither does a pid from another PID namespace: two containers
    can share a host name and a volume, and a pid missing here may be alive there. So the
    holder's name says which pids it is one of, and only the same PID space frees a run."""
    space = journal_sqlite._pid_space()
    if space is None:
        pytest.skip("this platform's PID space is unknown, so the shortcut is never taken")
    ended = await asyncio.create_subprocess_exec(sys.executable, "-c", "pass")
    await ended.wait()  # reaped: its pid no longer exists
    host = socket.gethostname()
    name = {
        "ended": f"{ended.pid}@{host}/{space}/0",
        "alive": f"{os.getppid()}@{host}/{space}/0",
        "elsewhere": f"{ended.pid}@elsewhere.example/{space}/0",
        "another namespace": f"{ended.pid}@{host}/{'0' * 16}/0",
        "unknown namespace": f"{ended.pid}@{host}/-/0",
        "another form": f"{ended.pid}@{host}/0",
    }[holder]
    journal = new_journal()
    async with asyncio.timeout(TIMEOUT_S):
        await journal.append("run-1", RECORDS[0])
        edit(db, f"INSERT INTO leases VALUES ('run-1', '{name}', 4, {time.time() + 3600})")
        if taken:
            async with journal.lease("run-1"):
                assert lease_of(db, "run-1")[1] == 5
        else:
            busy = await refused_at_once(journal.lease("run-1"))
            if holder == "another namespace":
                assert f"process {ended.pid} in another PID namespace on {host}" in str(busy)


async def test_on_linux_a_pid_space_is_one_boot_and_one_pid_namespace(tmp_path, monkeypatch):
    """Processes see the same pids when they run in one boot of one kernel and in one PID
    namespace. Linux names the boot in /proc/sys/kernel/random/boot_id and the namespace by
    the device and inode of /proc/self/ns/pid; files in a temporary folder play both here.
    Whatever cannot be read leaves the space unknown, and unknown never frees a run early."""
    boot = tmp_path / "boot_id"
    boot.write_text("0b7c9a52-5a7e-4d6e-9d9f-3c2e1f0a9b8c\n")
    here, there = tmp_path / "pid-namespace-a", tmp_path / "pid-namespace-b"
    here.touch()
    there.touch()
    monkeypatch.setattr(journal_sqlite, "_BOOT_ID", str(boot))
    monkeypatch.setattr(journal_sqlite, "_PID_NAMESPACE", str(here))
    space = journal_sqlite._find_pid_space("linux")
    assert space is not None and space == journal_sqlite._find_pid_space("linux")

    monkeypatch.setattr(journal_sqlite, "_PID_NAMESPACE", str(there))
    assert journal_sqlite._find_pid_space("linux") not in (space, None)  # another container
    monkeypatch.setattr(journal_sqlite, "_PID_NAMESPACE", str(here))
    boot.write_text("5d1e0c3b-2f4a-4b8e-8a7d-6c5b4a392817\n")
    assert journal_sqlite._find_pid_space("linux") not in (space, None)  # after a reboot
    boot.write_text("\n")
    assert journal_sqlite._find_pid_space("linux") is None
    boot.unlink()
    assert journal_sqlite._find_pid_space("linux") is None  # no /proc to read
    assert journal_sqlite._find_pid_space("darwin") == "darwin"  # one PID space per Mac
    assert journal_sqlite._find_pid_space("freebsd14") is None  # jails hide pids: unknown

    # Found again in a fork() child, which may have been made in a new PID namespace.
    monkeypatch.setattr(journal_sqlite, "_space", (os.getpid() + 1, "the parent's"))
    assert journal_sqlite._pid_space() == journal_sqlite._find_pid_space()


# ---- 11. The headline, with agents ------------------------------------------------------------------


async def paused_worker_story(new_journal: Callable[..., SqliteJournal]) -> tuple[list[str], Any]:
    """Worker A decides to send an email and freezes right before it announces the send (its
    ToolStarted), for longer than its lease. Worker B takes the run over, sends the email and
    finishes. Then A wakes up and carries on. Returns the emails sent and how A ended."""
    clock = Clock()
    sent: list[str] = []
    frozen, wake = asyncio.Event(), asyncio.Event()

    @tool(side_effect=True)
    async def send_email(to: str) -> str:
        """Send an email."""
        sent.append(to)
        return "sent"

    class Freeze(Hooks):
        """Stops worker A between deciding and announcing, as a GC pause or SIGSTOP would."""

        async def before_tool(self, call, ctx):  # type: ignore[no-untyped-def]
            frozen.set()
            await wake.wait()
            return None

    a_journal = new_journal(clock=clock)
    worker_a = Agent(
        "fake",
        provider=FakeLLM(calls(call("send_email", {"to": "ops@example.com"}, id="e1"))),
        tools=[send_email],
        journal=a_journal,
        hooks=[Freeze()],
    )
    worker_b = Agent(
        "fake",
        provider=FakeLLM(reply("Sent.")),
        tools=[send_email],
        journal=new_journal(clock=clock),
    )
    async with asyncio.timeout(TIMEOUT_S):
        a = asyncio.create_task(worker_a.arun("Email ops.", run_id="r"))
        await frozen.wait()
        clock.advance(a_journal.lease_ttl + 1)
        done = await worker_b.arun(run_id="r")  # takes the run over: epoch 2
        assert done.stop_reason is StopReason.ANSWER and sent == ["ops@example.com"]
        records = await new_journal().load("r")
        assert_log_invariants(done, records)
        wake.set()
        a_ended = await asyncio.gather(a, return_exceptions=True)
    return sent, a_ended[0]


THE_STORY = [  # the log B leaves: A's start of the run, then B's takeover and answer
    "run_started",
    "model_requested",
    "model_responded",
    "tool_started",
    "tool_finished",
    "model_requested",
    "model_responded",
    "run_finished",
]
SAME_ATTEMPT = uuid.UUID(int=0x5EED)


def same_attempt_ids(patch: pytest.MonkeyPatch) -> None:
    """Make every attempt id the agent draws the same one, so that A's ToolStarted is the
    very record B wrote at its seq, field for field (same call, same idempotency key, same
    attempt id): what a journal meets when the agent's attempt ids cannot tell the two
    workers apart. The stored log shows the patch took (see attempt_ids)."""
    patch.setattr(uuid, "uuid4", lambda: SAME_ATTEMPT)


def attempt_ids(records: list[Record]) -> list[str]:
    return [r.event.attempt_id for r in records if isinstance(r.event, ToolStarted)]


@pytest.mark.proof(FENCING)
@pytest.mark.parametrize("attempts", ["random", "the same"], ids=lambda a: f"{a} attempt ids")
async def test_a_worker_paused_past_its_lease_cannot_send_the_email_again(
    new_journal, db, monkeypatch, attempts
):
    """A's next record is the ToolStarted of the call B already ran, at the seq where B wrote
    its own. The epoch check runs first in the write transaction and refuses it, so A's
    arun raises FencedError before the tool runs: the email went out once, and the log is
    B's, intact. It holds whether or not the attempt ids tell A's start from B's."""
    if attempts == "the same":
        same_attempt_ids(monkeypatch)
    sent, a_ended = await paused_worker_story(new_journal)
    assert sent == ["ops@example.com"]
    assert isinstance(a_ended, FencedError)
    records = await new_journal().load("r")
    assert [r.event.type for r in records] == THE_STORY
    assert (attempt_ids(records) == [SAME_ATTEMPT.hex]) is (attempts == "the same")


@pytest.mark.parametrize(
    ("attempts", "sends"),
    [("the same", 2), ("random", 1)],
    ids=["the same attempt ids: the email goes out twice", "random attempt ids: a conflict"],
)
async def test_without_the_fence_only_the_attempt_id_stands_between_the_workers(
    new_journal, monkeypatch, attempts, sends
):
    """The same story with the epoch check switched off, to show what each guard does. With
    the same attempt ids, the seq rule alone takes A's ToolStarted for a harmless retry of
    B's, and A sends the email a second time: the fence is what the test above proves. With
    the random attempt ids the agent writes, A's start is another record at a taken seq, a
    conflict (a plain LogError), and A stops before its tool runs: the second guard."""
    monkeypatch.setattr(SqliteJournal, "_fence", lambda self, conn, run_id, mine: None)
    if attempts == "the same":
        same_attempt_ids(monkeypatch)
    sent, a_ended = await paused_worker_story(new_journal)
    assert sent == ["ops@example.com"] * sends
    assert isinstance(a_ended, LogError | AssertionError)
    assert not isinstance(a_ended, FencedError)
    if attempts == "random":
        assert isinstance(a_ended, LogError)
        assert "already holds a different event" in str(a_ended)
    records = await new_journal().load("r")
    assert [r.event.type for r in records] == THE_STORY


async def stale_worker_first_story(
    new_journal: Callable[..., SqliteJournal],
) -> tuple[list[str], Any, Any]:
    """The race that attempt ids cannot settle. Worker A freezes right before it announces
    its send, for longer than its lease. Worker B takes the run over and freezes at the same
    point, before its own ToolStarted. A wakes first and carries on, then B. Returns the
    emails sent and how A and B ended."""
    clock = Clock()
    sent: list[str] = []
    gates = {worker: (asyncio.Event(), asyncio.Event()) for worker in ("a", "b")}

    @tool(side_effect=True)
    async def send_email(to: str) -> str:
        """Send an email."""
        sent.append(to)
        return "sent"

    class Freeze(Hooks):
        def __init__(self, worker: str) -> None:
            self.frozen, self.wake = gates[worker]

        async def before_tool(self, call, ctx):  # type: ignore[no-untyped-def]
            self.frozen.set()
            await self.wake.wait()
            return None

    a_journal = new_journal(clock=clock)
    worker_a = Agent(
        "fake",
        provider=FakeLLM(calls(call("send_email", {"to": "ops@example.com"}, id="e1"))),
        tools=[send_email],
        journal=a_journal,
        hooks=[Freeze("a")],
    )
    worker_b = Agent(
        "fake",
        provider=FakeLLM(reply("Sent.")),
        tools=[send_email],
        journal=new_journal(clock=clock),
        hooks=[Freeze("b")],
    )
    async with asyncio.timeout(TIMEOUT_S):
        a = asyncio.create_task(worker_a.arun("Email ops.", run_id="r"))
        await gates["a"][0].wait()
        clock.advance(a_journal.lease_ttl + 1)
        b = asyncio.create_task(worker_b.arun(run_id="r"))
        await gates["b"][0].wait()  # B holds the run (epoch 2), about to start the call
        gates["a"][1].set()
        (a_ended,) = await asyncio.gather(a, return_exceptions=True)
        gates["b"][1].set()
        (b_ended,) = await asyncio.gather(b, return_exceptions=True)
    return sent, a_ended, b_ended


@pytest.mark.proof(FENCING)
async def test_a_stale_worker_that_wakes_first_is_fenced_and_the_holder_finishes_the_run(
    new_journal,
):
    """A's ToolStarted would be the first record at its seq, so no seq rule and no attempt id
    can refuse it. The epoch can: A holds epoch 1 and the run is at epoch 2, so A's arun
    raises FencedError before its tool runs. B, the run's holder, sends the email and
    finishes the run, and the log holds no write of A's after the takeover."""
    sent, a_ended, b_ended = await stale_worker_first_story(new_journal)
    assert isinstance(a_ended, FencedError)
    assert not isinstance(b_ended, BaseException), b_ended
    assert b_ended.stop_reason is StopReason.ANSWER
    assert sent == ["ops@example.com"]
    records = await new_journal().load("r")
    assert [r.event.type for r in records] == THE_STORY


async def test_without_the_fence_a_stale_worker_that_wakes_first_takes_the_run_from_its_holder(
    new_journal, monkeypatch
):
    """The same race with the epoch check switched off. A's start lands, since its seq is
    free, and A, which holds no lease, sends the email; B, the run's holder, then finds a
    different record at its seq and fails with a conflict. Random attempt ids kept the
    email to one send, but the wrong worker drove the run: only the fence keeps one driver."""
    monkeypatch.setattr(SqliteJournal, "_fence", lambda self, conn, run_id, mine: None)
    sent, a_ended, b_ended = await stale_worker_first_story(new_journal)
    assert sent == ["ops@example.com"]
    assert not isinstance(a_ended, FencedError)
    assert isinstance(b_ended, LogError) and not isinstance(b_ended, FencedError)
    assert "already holds a different event" in str(b_ended)
    records = await new_journal().load("r")
    assert [r.event.type for r in records][:5] == THE_STORY[:5]


# ---- 12. Real processes -------------------------------------------------------------------------------

# Second Python processes import the meshloop these tests import.
MESHLOOP_PATH = shared.MESHLOOP_PATH
POSIX_SIGNALS = pytest.mark.skipif(
    not hasattr(signal, "SIGKILL") or not hasattr(signal, "SIGSTOP"), reason="POSIX signals"
)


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
        # The child prints in text mode, so on Windows its lines end in "\r\n".
        return raw.decode().rstrip("\r\n")

    async def send(self, text: str = "") -> None:
        assert self.process.stdin is not None
        self.process.stdin.write(text.encode() + b"\n")
        await self.process.stdin.drain()

    def signal(self, number: int) -> None:
        self.process.send_signal(number)


@contextlib.asynccontextmanager
async def child(script: str, *args: object, flags: tuple[str, ...] = ()) -> AsyncIterator[Child]:
    process = await asyncio.create_subprocess_exec(
        sys.executable,
        *flags,
        "-c",
        script,
        *map(str, args),
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        env={**os.environ, "PYTHONPATH": MESHLOOP_PATH},
    )
    try:
        yield Child(process)
    finally:
        if process.returncode is None:
            with contextlib.suppress(ProcessLookupError):
                process.kill()
        await process.wait()


def appended(seq: int) -> Record:
    """Record `seq` of the run the writer processes below append, the same as their record()."""
    output = f"{seq}:" + "x" * (50_000 if seq % 3 == 0 else 10)
    event = ToolFinished(turn=1, call_id=f"c{seq}", name="read", output=output)
    return Record(seq=seq, at=float(seq), event=event)


RECORD_SCRIPT = """
import asyncio, sqlite3, sys, threading
from meshloop.events import Record, ToolFinished
from meshloop.journal_sqlite import SqliteJournal

def record(seq):
    # Every third record is about 50 KB, a dozen pages, so many kills land in a long write.
    output = f"{seq}:" + "x" * (50_000 if seq % 3 == 0 else 10)
    event = ToolFinished(turn=1, call_id=f"c{seq}", name="read", output=output)
    return Record(seq=seq, at=float(seq), event=event)
"""

APPEND_FOREVER = (
    RECORD_SCRIPT
    + """
async def main():
    journal = SqliteJournal(sys.argv[1])
    seq = len(await journal.load("run-1"))
    while True:
        await journal.append("run-1", record(seq))
        print(seq, flush=True)  # acknowledged: append returned, so the record is durable
        seq += 1

asyncio.run(main())
"""
)


@pytest.mark.proof(CRASH)
@POSIX_SIGNALS
async def test_kill_9_in_the_middle_of_appends_leaves_a_clean_prefix(new_journal, db):
    """A writer process appends as fast as it can and is killed with SIGKILL at random
    moments, eight times, each new writer carrying on where the last one died. After every
    kill the log holds every record that was acknowledged (at most one more, committed just
    before the kill), each exactly as written, with no gap and nothing torn."""
    rng = random.Random(20261224)
    async with asyncio.timeout(6 * TIMEOUT_S):
        for _ in range(8):
            async with child(APPEND_FOREVER, db) as writer:
                acknowledged = [int(await writer.line()) for _ in range(rng.randint(1, 6))]
                await asyncio.sleep(rng.uniform(0, 0.004))
                writer.signal(signal.SIGKILL)
                assert writer.process.stdout is not None
                acknowledged += [int(n) for n in (await writer.process.stdout.read()).split()]
            records = await new_journal().load("run-1")
            assert acknowledged[-1] + 1 <= len(records) <= acknowledged[-1] + 2
            assert records == [appended(seq) for seq in range(len(records))]


STALLS_AT_THE_COMMIT_OF_SEQ_3 = (
    RECORD_SCRIPT
    + """
stall = threading.Event()
real_connect = sqlite3.connect

def connect(*args, **kwargs):
    conn = real_connect(*args, **kwargs)

    def trace(statement):
        if statement == "COMMIT" and stall.is_set():
            print("inside", flush=True)
            threading.Event().wait()  # killed here: the INSERT is done, the COMMIT never runs

    conn.set_trace_callback(trace)
    return conn

sqlite3.connect = connect

async def main():
    journal = SqliteJournal(sys.argv[1])
    for seq in range(3):
        await journal.append("run-1", record(seq))
    stall.set()
    await journal.append("run-1", record(3))

asyncio.run(main())
"""
)


@pytest.mark.proof(CRASH)
@POSIX_SIGNALS
async def test_kill_9_inside_a_transaction_leaves_nothing_of_it(new_journal, db):
    """The writer is killed at its COMMIT, after the INSERT ran: the half-done transaction
    is not in the log, and the next writer stores that seq as if nothing had happened."""
    async with asyncio.timeout(TIMEOUT_S):
        async with child(STALLS_AT_THE_COMMIT_OF_SEQ_3, db) as writer:
            assert await writer.line() == "inside"
            writer.signal(signal.SIGKILL)
        assert await new_journal().load("run-1") == [appended(seq) for seq in range(3)]
        await new_journal().append("run-1", appended(3))
        assert await new_journal().load("run-1") == [appended(seq) for seq in range(4)]


CONTENDER = """
import asyncio, sys
from meshloop import Agent, RunBusyError, tool
from meshloop.journal_sqlite import SqliteJournal
from meshloop.testing import FakeLLM, call, calls, reply

@tool(side_effect=True)
async def send_email(to: str) -> str:
    \"\"\"Send an email.\"\"\"
    print("sending", flush=True)
    await asyncio.to_thread(sys.stdin.readline)  # until the test lets it finish
    return "sent"

async def main():
    llm = FakeLLM(calls(call("send_email", {"to": "ops@example.com"}, id="e1")), reply("Sent."))
    agent = Agent("fake", provider=llm, tools=[send_email], journal=SqliteJournal(sys.argv[1]))
    print("ready", flush=True)
    await asyncio.to_thread(sys.stdin.readline)  # both processes start the run together
    try:
        result = await agent.arun("Email ops.", run_id="r")
    except RunBusyError as busy:
        print("busy", busy, flush=True)
        return
    print("done", result.stop_reason, flush=True)

asyncio.run(main())
"""


@tool(side_effect=True)
async def send_email(to: str) -> str:
    """Send an email."""
    raise AssertionError("the run's new driver must never send this email again")


async def test_two_processes_racing_for_one_run_leave_one_driver_and_a_valid_log(new_journal, db):
    """Two worker processes start the same run at the same moment. One drives it; the other
    gets RunBusyError from Agent.arun, which names the process that holds the run. While the
    winner sends, anyone can read the run, and the finished log keeps every rule."""
    async with asyncio.timeout(4 * TIMEOUT_S):
        async with child(CONTENDER, db) as one, child(CONTENDER, db) as two:
            assert [await one.line(), await two.line()] == ["ready", "ready"]
            await one.send("go")
            await two.send("go")
            said = {one: await one.line(), two: await two.line()}
            assert sorted(said.values())[1] == "sending", said
            winner = next(c for c, line in said.items() if line == "sending")
            loser = one if winner is two else two
            assert said[loser].startswith(f"busy run 'r' is being driven by process {winner.pid},")
            reader = Agent("fake", provider=FakeLLM(), tools=[send_email], journal=new_journal())
            peek = await reader.aget("r")
            assert peek is not None and peek.stop_reason is None
            assert [c.id for c in peek.unknown_outcomes] == ["e1"]  # started, no result yet
            await winner.send()
            assert await winner.line() == "done answer"
        result = await reader.aget("r")
        assert result is not None and result.stop_reason is StopReason.ANSWER
        assert_log_invariants(result, await new_journal().load("r"))


FROZEN_WORKER = """
import asyncio, sys
from meshloop import Agent, tool
from meshloop.journal_sqlite import SqliteJournal
from meshloop.testing import FakeLLM, call, calls, reply

@tool(side_effect=True)
async def send_email(to: str) -> str:
    \"\"\"Send an email.\"\"\"
    print("sending", flush=True)
    await asyncio.to_thread(sys.stdin.readline)  # frozen in here; the test wakes it later
    return "sent"

async def main():
    journal = SqliteJournal(sys.argv[1], lease_ttl=1.0, renew_every=0.2, busy_timeout=0.5)
    llm = FakeLLM(calls(call("send_email", {"to": "ops@example.com"}, id="e1")), reply("Sent."))
    agent = Agent("fake", provider=llm, tools=[send_email], journal=journal)
    try:
        result = await agent.arun("Email ops.", run_id="r")
    except Exception as error:
        print("raised", type(error).__name__, flush=True)
        return
    print("done", result.stop_reason, flush=True)

asyncio.run(main())
"""


def write_locked(db: Path) -> bool:
    """True while another connection holds SQLite's write lock on the file."""
    conn = _connect(db, timeout=0, isolation_level=None)
    try:
        conn.execute("BEGIN IMMEDIATE")
        conn.execute("ROLLBACK")
    except sqlite3.OperationalError:
        return True
    finally:
        conn.close()
    return False


async def freeze(process: Child, db: Path) -> None:
    """SIGSTOP the process at a moment it holds no lock on the database. Frozen inside a
    transaction, it would block every writer until it woke: SQLite's locks, unlike leases,
    never expire."""
    for _ in range(100):
        process.signal(signal.SIGSTOP)
        await asyncio.sleep(0.05)  # time for the signal to land
        if not write_locked(db):
            return
        process.signal(signal.SIGCONT)
        await asyncio.sleep(0.01)
    pytest.fail("the process kept the database locked")


@pytest.mark.proof(FENCING)
@POSIX_SIGNALS
async def test_a_worker_frozen_past_its_lease_wakes_up_fenced(new_journal, db):
    """A real process is frozen with SIGSTOP in the middle of sending an email (its
    ToolStarted is stored), for longer than its 1-second lease. Another worker takes the run
    over: the send's outcome is unknown, so it pauses for a person (outcome_requested). The
    frozen worker wakes while a third worker holds the run. Its renewal finds the lease gone,
    its result is refused (FencedError from its arun), and its release leaves the third
    worker's lease alone. The log holds no write of the stale worker after the takeover."""
    async with asyncio.timeout(4 * TIMEOUT_S):
        async with child(FROZEN_WORKER, db) as worker:
            assert await worker.line() == "sending"
            await freeze(worker, db)
            await asyncio.sleep(max(0.0, lease_of(db, "r")[2] - time.time()) + 0.05)

            other = Agent(
                "fake", provider=FakeLLM(reply("Sent.")), tools=[send_email], journal=new_journal()
            )
            paused = await other.arun(run_id="r")
            assert paused.stop_reason is StopReason.OUTCOME_UNKNOWN
            assert [c.id for c in paused.unknown_outcomes] == ["e1"]

            async with new_journal().lease("r"):
                held = lease_of(db, "r")
                assert held is not None and held[1] == 3
                worker.signal(signal.SIGCONT)
                await asyncio.sleep(0.1)  # its overdue renewal runs first
                await worker.send()  # the email call returns
                assert await worker.line() == "raised FencedError"
                assert await worker.process.wait() == 0
                assert lease_of(db, "r") == held
            assert worker.process.stderr is not None
            assert (
                "ran out and another caller took the run"
                in (await worker.process.stderr.read()).decode()
            )

        records = await new_journal().load("r")
        assert [r.event.type for r in records] == [
            "run_started",
            "model_requested",
            "model_responded",
            "tool_started",
            "outcome_requested",
            "run_paused",
        ]
        done = await other.arun(run_id="r", outcomes={"e1": "Sent: the mail server has it."})
        assert done.stop_reason is StopReason.ANSWER


HOLD_A_LEASE = """
import asyncio, sys
from meshloop.journal_sqlite import SqliteJournal

async def main():
    async with SqliteJournal(sys.argv[1]).lease("run-1"):
        print("held", flush=True)
        await asyncio.to_thread(sys.stdin.readline)

asyncio.run(main())
"""


@POSIX_SIGNALS
async def test_a_lease_dies_with_its_process(new_journal, db):
    """kill -9 runs no cleanup, so the row still claims the run for most of its 30 seconds.
    The holder's pid is gone, though, and on one machine that is proof enough: the run is
    taken over at once, as a lock file would be freed."""
    async with asyncio.timeout(TIMEOUT_S):
        async with child(HOLD_A_LEASE, db) as holder:
            assert await holder.line() == "held"
            busy = await refused_at_once(new_journal().lease("run-1"))
            assert f"process {holder.pid}," in str(busy)
            holder.signal(signal.SIGKILL)
        assert lease_of(db, "run-1")[2] > time.time() + 20  # the row still claims the run
        async with new_journal().lease("run-1"):
            assert lease_of(db, "run-1")[1] == 2


FORK_AFTER_USE = (
    RECORD_SCRIPT
    + """
import os, signal

journal = SqliteJournal(sys.argv[1])
asyncio.run(journal.append("run-1", record(0)))  # its writer thread and connection now exist
pid = os.fork()
if pid == 0:  # the child: the parent's threads did not come along
    signal.alarm(10)  # a child that hangs ends anyway
    asyncio.run(journal.append("run-1", record(1)))
    os._exit(0)
_, status = os.waitpid(pid, 0)
asyncio.run(journal.append("run-1", record(2)))
print("child exited", os.waitstatus_to_exitcode(status), flush=True)
"""
)


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs fork()")
async def test_a_journal_used_before_a_fork_works_in_the_child(new_journal, db):
    """A server that forks its workers after the journal was used (a warm-up load) must not
    hang them: a fork copies the journal but not its threads, so the child starts its own."""
    async with asyncio.timeout(2 * TIMEOUT_S):
        async with child(FORK_AFTER_USE, db) as script:
            assert await script.line() == "child exited 0"
        assert await new_journal().load("run-1") == [appended(seq) for seq in range(3)]
