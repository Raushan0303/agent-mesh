"""Every run's log in one SQLite file, shared by the processes of one machine.

``SqliteJournal`` keeps the promises of ``journal.py`` the way ``JsonlJournal`` does:

* appending the event already stored at ``seq`` changes nothing (a retried write); a
  different event there, a ``seq`` below 0, and one past the end (a gap) raise
  ``LogError``; a first ``run_started`` must name the run it is written to;
* an append is durable when it returns: it is one transaction, committed with
  ``synchronous=FULL``, so SQLite has fsynced it before ``append`` returns;
* ``load`` only reads, on a read-only connection: it writes no record and no lease, and
  refuses a record it cannot read exactly (the ``v`` policy of ``events.load_record``);
* a failed write is rolled back and raised as ``LogError``, with the ``sqlite3`` or ``OSError``
  as its ``__cause__``, so retrying the same append is safe.

What it adds is a lease that is safe against a stale writer. ``lease(run_id)`` takes a run
that is free (never leased, released, expired, or held by a process that has died) and
gives the new holder the run's next **epoch**. While the block runs, the lease is renewed in
the background. Every append checks, inside its own write transaction, that this journal
still holds the run at its epoch. A holder that was paused past its lease (a long GC pause,
``SIGSTOP``, a suspended laptop) and wakes up after another caller took the run gets
``FencedError``, and nothing is written: not even a retry of a record the new holder also
wrote, which would otherwise let both of them run the same side effect. The epoch is a
fencing token, as in Martin Kleppmann's "How to do distributed locking" (2016), and the
storage itself checks it.

Clocks. Lease times are seconds on ``clock`` (``time.time``), which every process on one
machine shares. The clock decides only *when* a run may be taken over; whether a write is
accepted is decided by the epoch, inside the transaction. So a clock that jumps forward can
cost a holder its run early (its next append is fenced), and one that jumps back delays a
takeover by the size of the jump. Neither can interleave two writers in one log.

One machine. A WAL database needs memory shared by every process that opens it, so the
file must be on a local disk (SQLite's WAL does not work over a network file system).

Only SQLite opens the file. On POSIX a process loses every lock it holds on a file as soon
as it closes any descriptor of that file, even one it opened for a moment, and SQLite's
locks are what stop another process from deleting the WAL under a writer. So the journal
opens the file itself only to create it, and code in the same process must not open it
either (``Path.read_bytes``, ``shutil.copy``): copy it with SQLite's backup API instead.

Design notes and the options considered: ``adr/0003-sqlite-journal.md``.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import contextlib
import functools
import hashlib
import json
import logging
import math
import os
import secrets
import socket
import sqlite3
import sys
import threading
import time
from collections.abc import AsyncIterator, Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Self, TypeVar

from pydantic import TypeAdapter, ValidationError
from pydantic_core import PydanticSerializationError

from .errors import ConfigError, LogError
from .events import SCHEMA_VERSION, Record, RunStarted
from .journal import _busy

try:
    import fcntl
except ImportError:  # Windows
    fcntl = None  # type: ignore[assignment]

T = TypeVar("T")

logger = logging.getLogger(__name__)

# The tables, one tuple of statements per layout version: _MIGRATIONS[n - 1] turns layout
# n - 1 into layout n (layout 0 is an empty file). A writer runs the missing steps and records
# the new version in the same transaction, so a crash during a migration leaves the old
# layout intact (SQLite's CREATE and ALTER are transactional). The layout version is about
# the tables; ``Record.v`` is about each record, and the two change independently.
_MIGRATIONS: tuple[tuple[str, ...], ...] = (
    (
        """CREATE TABLE schema_version (
            id INTEGER PRIMARY KEY CHECK (id = 1),
            version INTEGER NOT NULL
        )""",
        # A rowid table: an event can be many KB, and WITHOUT ROWID tables suit small rows.
        # The primary key's index keeps each run's records in seq order.
        """CREATE TABLE records (
            run_id TEXT NOT NULL,
            seq INTEGER NOT NULL CHECK (seq >= 0),
            v INTEGER NOT NULL,
            at REAL,
            event_json TEXT NOT NULL,
            PRIMARY KEY (run_id, seq)
        )""",
        # A row is never deleted: a released lease keeps its epoch, so epochs never repeat.
        """CREATE TABLE leases (
            run_id TEXT PRIMARY KEY,
            holder TEXT,
            epoch INTEGER NOT NULL CHECK (epoch >= 1),
            expires_at REAL NOT NULL
        ) WITHOUT ROWID""",
    ),
)
# How load reads each layout. load never migrates (it only reads), so a newer meshloop must
# keep a query for every older layout it can still meet in a file.
_LOAD_QUERIES = {1: "SELECT v, seq, at, event_json FROM records WHERE run_id = ? ORDER BY seq"}
# In the file header (PRAGMA application_id): this file is a meshloop journal. "mljl".
_APPLICATION_ID = 0x6D6C6A6C
_READERS = 4  # loads that run at once, each on its own read-only connection
_CLOEXEC = getattr(os, "O_CLOEXEC", 0)  # a program that a tool starts inherits no descriptor
_WRITE, _READ = "write", "read"
_RECORD = TypeAdapter(Record)
# Where Linux names this boot and this process's PID namespace (see _pid_space).
_BOOT_ID = "/proc/sys/kernel/random/boot_id"
_PID_NAMESPACE = "/proc/self/ns/pid"
_MAX_PID = 2**31 - 1  # pid_t; a larger number in a lease row was never a process

# Held while any SqliteJournal of this process opens a connection, or creates a database
# file. POSIX drops every lock a process holds on a file when the process closes any of its
# descriptors of that file, and _create must close the one it creates the file with: under
# this lock, no connection of this process can have opened the new file by then.
_OPENING = threading.Lock()


def _new_opening_lock() -> None:
    """After a fork(), in the child: a thread that held the lock did not come along."""
    global _OPENING
    _OPENING = threading.Lock()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_new_opening_lock)


class FencedError(LogError):
    """The journal refused a write because the caller does not hold the run's lease.

    Either this caller's lease ran out and another caller took the run (with the next
    epoch), or another caller holds the run's lease and this caller has none. Nothing was
    written, and retrying fails the same way: stop driving the run. It goes on under its
    current holder, and ``load`` still reads it.
    """


@dataclass(frozen=True, slots=True)
class _Lease:
    """A lease this journal holds or is taking: its holder name in the leases table, and
    the epoch it got (None until it is taken)."""

    holder: str
    epoch: int | None = None


@dataclass(frozen=True, slots=True)
class _Row:
    """A row of the leases table. ``holder`` is None once the lease was released."""

    holder: str | None
    epoch: int
    expires_at: float


class SqliteJournal:
    """Every run's log in one SQLite file, for every process on one machine.

    The file is in WAL mode, so readers never wait for the writer. Each append is one
    ``BEGIN IMMEDIATE`` transaction that checks the lease, applies the write rule and
    inserts the record, so no other writer, in any process, can come between the check and
    the write. It is committed with ``synchronous=FULL``: the WAL is fsynced at every commit,
    because the agent acts on a record (it sends the email a ``tool_started`` announced) as
    soon as ``append`` returns, and ``NORMAL`` may lose the last commits in a power cut.

    All database work runs on the journal's own threads, never on asyncio's default
    executor, where hung sync tools could hold up a commit: one writer thread owns the only
    connection that writes (SQLite admits one writer at a time anyway), and each ``load``
    opens a read-only connection on a reader thread.

    Close the journal when you are done with it: ``close()``, ``await aclose()``, or
    ``async with SqliteJournal(path) as journal``. That closes its connection on its own
    thread. A journal never closed keeps its connection until the interpreter exits, and
    Python 3.13 and later then warn (``ResourceWarning: unclosed database``). An ``Agent``
    never closes the journal it is given, because other agents may share it.

    The file is created with mode 0600 (SQLite gives its ``-wal`` and ``-shm`` files the
    same mode), because logs hold prompts and tool output. The journal refuses a SQLite
    file that another program made, and one written with a newer layout.
    """

    def __init__(
        self,
        path: str | os.PathLike[str],
        *,
        lease_ttl: float = 30.0,
        renew_every: float | None = None,
        busy_timeout: float = 5.0,
        full_fsync: bool = False,
        clock: Callable[[], float] = time.time,
    ) -> None:
        """
        Args:
            path: the database file. Its directory is created on the first write.
            lease_ttl: seconds a lease lasts without a renewal. A process that dies on this
                machine frees its runs at once; one that hangs, after this long.
            renew_every: seconds from one renewal of a held lease to the next. Default
                ``lease_ttl / 3``. A renewal that fails is tried again soon, not a whole
                ``renew_every`` later, so with the defaults a lease outlives a renewal that
                waited ``busy_timeout`` for another writer and failed.
            busy_timeout: seconds a write waits for another process's write to finish
                before it fails with ``LogError``.
            full_fsync: on macOS, make the drive flush its own cache at every commit
                (``F_FULLFSYNC``, a few milliseconds each), as ``JsonlJournal`` does.
            clock: seconds since the epoch, for lease times. Every journal on one file must
                read the same clock; tests pass a fake one.
        """
        location = os.fspath(path)
        if not isinstance(location, str):
            raise ConfigError("path must be a str or an os.PathLike[str], not bytes")
        if location in ("", ":memory:") or location.startswith("file:") or "\0" in location:
            raise ConfigError(
                f"path must name a database file on a local disk, not {location!r}: an "
                "in-memory or temporary database is lost when the process exits, and a URI "
                "would bypass the settings this journal needs"
            )
        self.lease_ttl = _seconds("lease_ttl", lease_ttl)
        self.renew_every = (
            self.lease_ttl / 3 if renew_every is None else _seconds("renew_every", renew_every)
        )
        self.busy_timeout = _seconds("busy_timeout", busy_timeout, zero_ok=True)
        if self.renew_every + self.busy_timeout >= self.lease_ttl:
            raise ConfigError(
                f"lease_ttl ({self.lease_ttl:g} s) must be longer than renew_every "
                f"({self.renew_every:g} s) plus busy_timeout ({self.busy_timeout:g} s): a "
                "renewal that waits busy_timeout for another writer must still land before "
                "the lease runs out. Raise lease_ttl, or lower renew_every or busy_timeout."
            )
        if not isinstance(full_fsync, bool):
            raise ConfigError(f"full_fsync must be True or False, not {full_fsync!r}")
        if not callable(clock):
            raise ConfigError("clock must be a function that returns the time in seconds")
        self.path = Path(location).absolute()
        self.full_fsync = full_fsync
        self._clock = clock
        self._read_uri = self.path.as_uri() + "?mode=ro"
        # mode=rw: the writer never creates the file (with SQLite's mode 0644); _create does.
        self._write_uri = self.path.as_uri() + "?mode=rw"
        self._guard = threading.Lock()  # for the four fields below; held only briefly
        self._pid = os.getpid()
        self._write_pool: ThreadPoolExecutor | None = None
        self._read_pool: ThreadPoolExecutor | None = None
        self._leases: dict[str, _Lease] = {}  # runs this journal holds or is taking
        self._local = threading.local()  # .conn: the writer connection, on the writer thread

    def __repr__(self) -> str:
        return f"SqliteJournal({os.fspath(self.path)!r})"

    # ---- the protocol ----------------------------------------------------------------

    @contextlib.asynccontextmanager
    async def lease(self, run_id: str) -> AsyncIterator[None]:
        """Hold the run until the block ends, against this process and every other one.

        A run held by a live holder whose lease has not run out raises ``RunBusyError`` at
        once, without waiting. Otherwise the lease is taken with the run's next epoch,
        renewed every ``renew_every`` seconds while the block runs, and released when it
        ends, however it ends. A release keeps the epoch, so the next holder's is higher.

        A lease that is lost all the same (this process was paused for longer than
        ``lease_ttl`` and another caller took the run) is not given back: this journal's
        appends to the run raise ``FencedError`` from then on, and its release leaves the
        new holder's lease alone.
        """
        _check_id(run_id)
        mine = _Lease(holder=_new_holder())
        with self._guard:
            self._check_pid()
            if run_id in self._leases:
                raise _busy(run_id, "another caller in this process")
            self._leases[run_id] = mine
        taken = False
        try:
            since = asyncio.get_running_loop().time()  # the lease runs lease_ttl from here on
            try:
                epoch = await self._call(_WRITE, self._take, run_id, mine.holder)
            except asyncio.CancelledError:
                taken = True  # the lease may have landed before the cancel did: release it
                raise
            taken = True
            with self._guard:
                self._leases[run_id] = _Lease(mine.holder, epoch)
            renewer = asyncio.create_task(
                self._keep(run_id, mine.holder, epoch, since), name=f"meshloop-lease-{run_id}"
            )
            try:
                yield
            finally:
                await _stop(renewer)
        finally:
            try:
                if taken:
                    await self._release(run_id, mine.holder)
            finally:
                with self._guard:
                    self._leases.pop(run_id, None)

    async def load(self, run_id: str) -> list[Record]:
        """Every record of the run, in ``seq`` order. An unknown run has none.

        A read on a read-only connection of its own: it writes no record and no lease,
        never waits for a write, and needs no lease, so it may run at any time, from any
        process, while others write. It creates nothing where no file exists yet.

        Like every reader of a WAL database, it needs SQLite's ``-wal`` and ``-shm`` files
        beside the file. While a writer has the file open they exist. When none has, the
        read creates them (mode 0600, like the file) and leaves them for the next writer, so
        the reader must then be allowed to create files in the folder; if it is not, the
        read fails with ``LogError``, which says so.

        A record this meshloop cannot read exactly (another ``v``, a field it does not
        know, an event that is not JSON) and a log with a hole in it are ``LogError``.
        """
        return await self._call(_READ, self._load, run_id)

    async def append(self, run_id: str, record: Record) -> None:
        """Store one record in one transaction that is durable when this returns.

        Raises ``FencedError`` (a ``LogError``) when the caller may not write the run: its
        lease was taken over, or another caller holds a lease and this one has none. Raises
        ``LogError`` when the write rule refuses the record, when the record holds text
        that UTF-8 cannot encode, or when the write fails; nothing is stored then, and the
        same append may be retried.
        """
        await self._call(_WRITE, self._append, run_id, record)

    def close(self) -> None:
        """Stop the journal's threads and close its connection, without waiting for them.

        Writes already queued still finish, then the connection is closed on its own
        thread, before the interpreter exits at the latest. The journal keeps working
        after ``close``: it opens new threads and a new connection when it is used again.
        A lease still held keeps being renewed that way.
        """
        self._shut()

    async def aclose(self) -> None:
        """``close()``, then wait until the writes queued before it have finished and the
        connection is closed."""
        dropped = self._shut()
        if dropped is not None:
            await _wait(dropped)

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.aclose()

    def _shut(self) -> concurrent.futures.Future[None] | None:
        """Hand the threads over to be stopped. Returns the closing of the connection, which
        runs on the writer thread after the writes already queued there."""
        with self._guard:
            self._check_pid()  # in a fork() child the parent's threads would never run it
            writes, self._write_pool = self._write_pool, None
            reads, self._read_pool = self._read_pool, None
        if reads is not None:
            reads.shutdown(wait=False)
        if writes is None:
            return None
        dropped = writes.submit(self._drop_writer)
        writes.shutdown(wait=False)
        return dropped

    # ---- threads ----------------------------------------------------------------------

    def _check_pid(self) -> None:
        """After a fork(), start over in the child: the parent's threads did not come along
        (work queued for them would wait forever), and its leases are the parent's. The
        caller holds ``_guard``."""
        if self._pid != os.getpid():
            self._pid = os.getpid()
            self._write_pool = self._read_pool = None
            self._leases.clear()

    def _submit(
        self, kind: str, work: Callable[..., T], *args: object
    ) -> concurrent.futures.Future[T]:
        with self._guard:
            self._check_pid()
            if kind == _WRITE:
                if self._write_pool is None:  # first use, or the first use after close()
                    self._write_pool = ThreadPoolExecutor(
                        1, thread_name_prefix="meshloop-journal-write"
                    )
                return self._write_pool.submit(work, *args)
            if self._read_pool is None:
                self._read_pool = ThreadPoolExecutor(
                    _READERS, thread_name_prefix="meshloop-journal-read"
                )
            return self._read_pool.submit(work, *args)

    async def _call(self, kind: str, work: Callable[..., T], *args: object) -> T:
        """Run ``work`` on the journal's threads and wait until it has finished.

        A thread cannot be stopped. So a cancelled caller still waits for its work to end
        before ``CancelledError`` is raised: a cancelled append has then committed or been
        rolled back, and a run resumed right after it reads a settled log.
        """
        return await _wait(self._submit(kind, work, *args))

    # ---- leases, on the event loop -----------------------------------------------------

    async def _keep(self, run_id: str, holder: str, epoch: int, since: float) -> None:
        """Renew the lease until the block ends (this task is cancelled) or another caller
        has taken the run.

        Each renewal is due ``renew_every`` seconds after the start of the last one that
        worked (``since``, on the loop's clock: when the lease was taken), because the lease
        runs out ``lease_ttl`` after that one, whatever the renewals in between did. A
        renewal that fails is tried again after a tenth of ``renew_every``, not a whole one.
        """
        loop = asyncio.get_running_loop()
        due = since + self.renew_every
        retry = self.renew_every / 10
        while True:
            await asyncio.sleep(max(0.0, due - loop.time()))
            started = loop.time()
            try:
                kept = await self._call(_WRITE, self._renew, run_id, holder, epoch)
            except LogError as exc:
                logger.warning(
                    "run %r: could not renew its lease (epoch %d): %s. Trying again in %g s.",
                    run_id,
                    epoch,
                    exc,
                    retry,
                )
                due = loop.time() + retry
                continue
            due = started + self.renew_every
            if not kept:
                logger.warning(
                    "run %r: its lease (epoch %d) ran out and another caller took the run; "
                    "appends from this journal to it will be refused",
                    run_id,
                    epoch,
                )
                return

    async def _release(self, run_id: str, holder: str) -> None:
        """Release the lease. A failure is logged, not raised: everything the run wrote is
        stored, and the lease frees itself when it expires."""
        try:
            await self._call(_WRITE, self._free, run_id, holder)
        except LogError as exc:
            logger.warning(
                "run %r: could not release its lease (%s); it frees itself within %g s",
                run_id,
                exc,
                self.lease_ttl,
            )

    def _lease_of(self, run_id: str) -> _Lease | None:
        with self._guard:
            return self._leases.get(run_id)

    # ---- the work, on the writer thread --------------------------------------------------

    @contextlib.contextmanager
    def _writing(self, failure: str, then: str = "") -> Iterator[sqlite3.Connection]:
        """The writer connection, for one piece of work. A ``sqlite3`` or OS error, raised
        after the transaction was rolled back, becomes a ``LogError`` caused by it, and the
        connection is closed, so the next write starts from a fresh one."""
        try:
            yield self._writer()
        except (sqlite3.Error, OSError) as exc:
            self._drop_writer()
            raise LogError(f"{failure} in {self.path}: {exc}.{self._hint(exc)}{then}") from exc

    def _writer(self) -> sqlite3.Connection:
        conn: sqlite3.Connection | None = getattr(self._local, "conn", None)
        if conn is None:
            conn = self._local.conn = self._connect()
        return conn

    def _drop_writer(self) -> None:
        conn: sqlite3.Connection | None = getattr(self._local, "conn", None)
        self._local.conn = None
        if conn is not None:
            with contextlib.suppress(sqlite3.Error):
                conn.close()

    def _connect(self) -> sqlite3.Connection:
        """Open the connection that writes, and bring the file to the newest layout."""
        _make_directory(self.path.parent, self.full_fsync)
        created = _create(self.path)  # 0600, so SQLite gives -wal and -shm the same mode
        self._check_file()
        conn = _open(self._write_uri, self.busy_timeout)
        try:
            # Again, on this connection: the file may have needed recovery (_check_file), or
            # changed since. Still before anything changes a file that is not ours.
            with _snapshot(conn):
                self._known(self._layout(conn))
            self._use_wal(conn)
            conn.execute("PRAGMA synchronous = FULL")
            flag = "ON" if self.full_fsync else "OFF"
            conn.execute(f"PRAGMA fullfsync = {flag}")
            conn.execute(f"PRAGMA checkpoint_fullfsync = {flag}")
            with _immediate(conn):
                self._migrate(conn)
        except BaseException:
            conn.close()
            raise
        # The file's name outlives a power cut. Synced by every writer that connects, not
        # only the one that created the file: its creator may have died before it synced.
        _sync_directory(created.parent, self.full_fsync)
        return conn

    def _check_file(self) -> None:
        """Refuse a file that is not a meshloop journal, or one at a newer layout, before
        anything can change it. The check reads on a read-only connection, which never
        checkpoints a WAL into the file and never deletes the WAL, as the writer's
        connection would when it closes as the file's last user: a database of another
        program is left as it was. A file that a crash left with a rollback journal to undo
        cannot be read read-only; the writer's connection checks it, after SQLite has rolled
        it back, as any program opening it would."""
        conn = _open(self._read_uri, self.busy_timeout)
        try:
            with _snapshot(conn):
                self._known(self._layout(conn))
        except sqlite3.OperationalError as exc:
            if _code(exc) != sqlite3.SQLITE_READONLY_ROLLBACK:
                raise
        finally:
            conn.close()

    def _hint(self, exc: BaseException) -> str:
        """What to do about an error that SQLite's message alone does not explain."""
        if isinstance(exc, sqlite3.Error) and _code(exc) == sqlite3.SQLITE_READONLY_DIRECTORY:
            return (
                f" With no writer connected, SQLite must create {self.path.name}-wal and "
                f"{self.path.name}-shm beside the file to read it, and this process may not "
                f"create files in {self.path.parent}: allow it, or read while a writer has "
                "the file open."
            )
        return ""

    def _use_wal(self, conn: sqlite3.Connection) -> None:
        """Put the file in WAL mode (a setting stored in the file). Only the first switch of
        a new file writes, and it writes while holding a read lock: when another connection
        holds the write lock then, SQLite fails the switch at once instead of waiting, since
        waiting there could deadlock. Two workers that open a new file together meet this,
        so a busy switch is tried again until ``busy_timeout`` has passed."""
        deadline = time.monotonic() + self.busy_timeout
        pause = 0.001
        while True:
            try:
                mode = conn.execute("PRAGMA journal_mode = WAL").fetchone()[0]
                break
            except sqlite3.OperationalError as exc:
                busy = (_code(exc) & 0xFF) == sqlite3.SQLITE_BUSY
                left = deadline - time.monotonic()
                if not busy or left <= 0:
                    raise
                time.sleep(min(pause, left))
                pause = min(2 * pause, 0.05)
        if mode != "wal":
            raise LogError(
                f"{self.path}: SQLite cannot use WAL for this file (journal_mode stays "
                f"{mode!r}). Keep the journal on a local disk."
            )

    def _migrate(self, conn: sqlite3.Connection) -> None:
        """Bring the file to the newest layout, inside the caller's transaction. A file of
        another program, or one at a layout newer than this meshloop knows, is refused and
        left as it is."""
        found = self._known(self._layout(conn))
        newest = len(_MIGRATIONS)
        start = found or 0
        if start == newest:
            return
        if found is None:
            conn.execute(f"PRAGMA application_id = {_APPLICATION_ID}")
        for statements in _MIGRATIONS[start:]:
            for statement in statements:
                conn.execute(statement)
        conn.execute("INSERT OR REPLACE INTO schema_version (id, version) VALUES (1, ?)", (newest,))

    def _layout(self, conn: sqlite3.Connection) -> int | None:
        """The file's layout version, or None for a new, empty file."""
        application_id = conn.execute("PRAGMA application_id").fetchone()[0]
        tables = conn.execute("SELECT count(*) FROM sqlite_master").fetchone()[0]
        if application_id == 0 and tables == 0:
            return None
        if application_id != _APPLICATION_ID:
            raise LogError(
                f"{self.path} is a SQLite database of another program, not a meshloop "
                "journal, so nothing was read or changed. Give the journal a file of its own."
            )
        row = conn.execute("SELECT version FROM schema_version WHERE id = 1").fetchone()
        version = row[0] if row is not None else None
        if type(version) is not int or version < 1:
            raise LogError(f"{self.path}: its schema_version table is damaged ({version!r})")
        return version

    def _known(self, found: int | None) -> int | None:
        """``found``, unless it is a layout newer than this meshloop knows."""
        if found is not None and found > len(_MIGRATIONS):
            raise LogError(
                f"{self.path} has journal layout {found}; this meshloop knows layouts up to "
                f"{len(_MIGRATIONS)}. A newer meshloop wrote it, so this one leaves it alone."
            )
        return found

    def _still_current(self, conn: sqlite3.Connection) -> None:
        """At the start of every write: refuse to write once a newer meshloop has migrated
        the file under this open connection (a rolling deploy), because this journal writes
        only the layout it knows."""
        row = conn.execute("SELECT version FROM schema_version WHERE id = 1").fetchone()
        version = row[0] if row is not None else None
        if version != len(_MIGRATIONS):
            raise LogError(
                f"{self.path} has journal layout {version!r} now, and this journal writes "
                f"layout {len(_MIGRATIONS)}, so it wrote nothing. A newer meshloop has "
                "migrated the file: run that one."
            )

    def _take(self, run_id: str, holder: str) -> int:
        """Take the run's lease for ``holder`` if it is free, and return the new epoch."""
        with (
            self._writing(f"run {run_id!r}: could not take its lease") as conn,
            _immediate(conn),
        ):
            self._still_current(conn)
            now = self._clock()
            row = _lease_row(conn, run_id, self.path)
            if row is not None and _held(row, now):
                raise _busy(
                    run_id,
                    f"{_describe(row.holder or '')}, whose lease (epoch {row.epoch}) runs "
                    f"{row.expires_at - now:.1f} s more unless it is renewed",
                )
            epoch = 1 if row is None else row.epoch + 1
            conn.execute(
                "INSERT OR REPLACE INTO leases (run_id, holder, epoch, expires_at) "
                "VALUES (?, ?, ?, ?)",
                (run_id, holder, epoch, now + self.lease_ttl),
            )
        return epoch

    def _renew(self, run_id: str, holder: str, epoch: int) -> bool:
        """Extend the lease if it is still this holder's at this epoch. False: it is not,
        and nothing was changed (a renewal never takes a run back)."""
        with (
            self._writing(f"run {run_id!r}: could not renew its lease") as conn,
            _immediate(conn),
        ):
            self._still_current(conn)
            renewed = conn.execute(
                "UPDATE leases SET expires_at = ? WHERE run_id = ? AND holder = ? AND epoch = ?",
                (self._clock() + self.lease_ttl, run_id, holder, epoch),
            )
            return renewed.rowcount == 1

    def _free(self, run_id: str, holder: str) -> None:
        """Release this holder's lease and keep its epoch. A lease that another caller has
        taken over is not this holder's, and is left alone."""
        with (
            self._writing(f"run {run_id!r}: could not release its lease") as conn,
            _immediate(conn),
        ):
            self._still_current(conn)
            conn.execute(
                "UPDATE leases SET holder = NULL, expires_at = ? WHERE run_id = ? AND holder = ?",
                (self._clock(), run_id, holder),
            )

    def _append(self, run_id: str, record: Record) -> None:
        _check_id(run_id)
        if record.seq < 0:
            raise LogError(f"run {run_id!r}: seq {record.seq} is negative; seqs count from 0")
        if type(record.v) is not int or record.v != SCHEMA_VERSION:
            raise LogError(
                f"run {run_id!r}: seq {record.seq} has schema version {record.v!r}; this "
                f"meshloop writes and reads version {SCHEMA_VERSION}, so nothing was written"
            )
        event_json = _encode(record, run_id)
        # As in a JSON line: a time that is not a finite number is stored as null.
        at = record.at if isinstance(record.at, int | float) and math.isfinite(record.at) else None
        mine = self._lease_of(run_id)
        with (
            self._writing(
                f"run {run_id!r}: could not store seq {record.seq}",
                then=" The transaction was rolled back, so nothing was stored and the same "
                "append can be retried once the cause is fixed.",
            ) as conn,
            _immediate(conn),
        ):
            self._still_current(conn)
            self._fence(conn, run_id, mine)
            count = _next_seq(conn, run_id, self.path)
            if record.seq < count:
                self._confirm(conn, run_id, record)
                return
            if record.seq > count:
                raise LogError(
                    f"run {run_id!r}: seq {record.seq} leaves a gap; the next seq is {count}"
                )
            event = record.event
            if record.seq == 0 and isinstance(event, RunStarted) and event.run_id != run_id:
                raise LogError(
                    f"run {run_id!r}: its run_started names run {event.run_id!r}. "
                    "A run's first event must name the run it is written to."
                )
            conn.execute(
                "INSERT INTO records (run_id, seq, v, at, event_json) VALUES (?, ?, ?, ?, ?)",
                (run_id, record.seq, record.v, at, event_json),
            )

    def _fence(self, conn: sqlite3.Connection, run_id: str, mine: _Lease | None) -> None:
        """Refuse the write unless this journal may write the run: it holds the run's lease
        at the epoch it got, or nobody else holds a lease on the run. It runs inside the
        write transaction, so nobody can take the run between this check and the write."""
        row = _lease_row(conn, run_id, self.path)
        if mine is not None and mine.epoch is not None:
            if row is not None and row.holder == mine.holder and row.epoch == mine.epoch:
                return
            if row is None:
                now = "the leases table no longer has the run"
            elif row.holder is None:
                now = f"epoch {row.epoch} was taken and released since"
            else:
                now = f"{_describe(row.holder)} holds epoch {row.epoch}"
            raise FencedError(
                f"run {run_id!r}: this journal's lease (epoch {mine.epoch}) ran out and "
                f"another caller took the run ({now}), so nothing was written. Stop driving "
                "the run; load() still reads it."
            )
        if (
            row is not None
            and row.holder is not None
            and row.holder != (mine.holder if mine is not None else None)
            and _held(row, self._clock())
        ):
            raise FencedError(
                f"run {run_id!r} is leased by {_describe(row.holder)} (epoch {row.epoch}), "
                "and this append holds no lease, so nothing was written. Hold "
                "journal.lease(run_id) while you write a run."
            )

    def _confirm(self, conn: sqlite3.Connection, run_id: str, record: Record) -> None:
        """A record at a taken seq: a retry if it is the stored event, else a conflict."""
        row = conn.execute(
            "SELECT v, seq, at, event_json FROM records WHERE run_id = ? AND seq = ?",
            (run_id, record.seq),
        ).fetchone()
        if row is None:
            raise LogError(
                f"{self.path}: run {run_id!r} has no seq {record.seq}, though a later one "
                "exists: its records were deleted or edited"
            )
        if _record(self.path, run_id, *row).event != record.event:
            raise LogError(
                f"run {run_id!r}: seq {record.seq} already holds a different event; "
                "another writer is appending to this run. Drive a run from one place at a "
                "time: hold journal.lease(run_id) while you write it."
            )
        # A retry. The stored copy is written again, unchanged, so that a commit this journal
        # syncs before append returns holds the record: a writer killed between writing a
        # commit and syncing it can leave one that the next opener's recovery reads back
        # from the operating system's cache, though no fsync ever covered it.
        conn.execute(
            "INSERT OR REPLACE INTO records (run_id, seq, v, at, event_json) "
            "SELECT run_id, seq, v, at, event_json FROM records WHERE run_id = ? AND seq = ?",
            (run_id, record.seq),
        )

    # ---- the work, on a reader thread ------------------------------------------------------

    def _load(self, run_id: str) -> list[Record]:
        if not _storable(run_id) or not os.path.exists(self.path):
            return []  # no record can be stored under this id, or nothing was ever written
        try:
            conn = _open(self._read_uri, self.busy_timeout)
            try:
                with _snapshot(conn):  # the checks and the rows see the same file
                    version = self._layout(conn)
                    if version is not None and version not in _LOAD_QUERIES:
                        raise LogError(
                            f"{self.path} has journal layout {version}; this meshloop reads "
                            f"layouts {sorted(_LOAD_QUERIES)}. A newer meshloop wrote it."
                        )
                    rows: list[Any] = []
                    if version is not None:
                        rows = conn.execute(_LOAD_QUERIES[version], (run_id,)).fetchall()
            finally:
                conn.close()
        except sqlite3.Error as exc:
            raise LogError(
                f"run {run_id!r}: could not read {self.path}: {exc}.{self._hint(exc)}"
            ) from exc
        return _records(self.path, run_id, rows)


# ---- records --------------------------------------------------------------------------------


def _encode(record: Record, run_id: str) -> str:
    """The event as JSON text that UTF-8 can encode, or LogError before anything is written."""
    try:
        text = record.event.model_dump_json()
        text.encode()
    except (PydanticSerializationError, UnicodeEncodeError) as exc:
        raise LogError(
            f"run {run_id!r}: seq {record.seq} ({record.event.type}) holds text that UTF-8 "
            f"cannot encode, such as a lone surrogate: {exc}. Nothing was written. Clean "
            "the text where it enters (meshloop.types.clean_text) before it is logged."
        ) from exc
    return text


def _record(path: Path, run_id: str, v: Any, seq: Any, at: Any, event_json: Any) -> Record:
    """One stored row as a Record, under the rules of ``events.load_record``: any ``v`` but
    this version's, and any field this version does not know, is a LogError, never a guess."""
    where = f"{path}: run {run_id!r}, seq {seq!r}"
    if type(v) is not int or v != SCHEMA_VERSION:
        raise LogError(
            f"{where}: the record has schema version {v!r}; this meshloop reads version "
            f"{SCHEMA_VERSION}. A newer meshloop wrote it, or it is not a meshloop log."
        )
    if not isinstance(event_json, str):
        raise LogError(f"{where}: the event is not text")
    try:
        event = json.loads(event_json)
    except (ValueError, RecursionError) as exc:
        raise LogError(f"{where}: the event is not JSON: {exc}") from exc
    try:
        return _RECORD.validate_python({"v": v, "seq": seq, "at": at, "event": event})
    except ValidationError as exc:
        raise LogError(
            f"{where}: the record does not match schema version {SCHEMA_VERSION}: {exc}"
        ) from exc


def _records(path: Path, run_id: str, rows: list[Any]) -> list[Record]:
    """The run's rows, in seq order, as records that belong together."""
    records: list[Record] = []
    for row in rows:
        record = _record(path, run_id, *row)
        if record.seq != len(records):
            raise LogError(
                f"{path}: run {run_id!r} has seq {record.seq} where seq {len(records)} "
                "belongs: its records were deleted or edited"
            )
        records.append(record)
    first = records[0].event if records else None
    if isinstance(first, RunStarted) and first.run_id != run_id:
        raise LogError(
            f"{path}: run {run_id!r} starts with the run_started of run {first.run_id!r}: "
            "its records were moved or edited"
        )
    return records


def _next_seq(conn: sqlite3.Connection, run_id: str, path: Path) -> int:
    """The seq the run's next record takes. Seqs have no holes, so it is the highest plus 1,
    which the primary key's index answers without reading the run."""
    last = conn.execute("SELECT MAX(seq) FROM records WHERE run_id = ?", (run_id,)).fetchone()[0]
    if last is None:
        return 0
    if type(last) is not int:
        raise LogError(f"{path}: run {run_id!r} has a seq that is not a number ({last!r})")
    return last + 1


def _check_id(run_id: str) -> None:
    if not isinstance(run_id, str):
        raise TypeError(f"run_id must be a str, not {type(run_id).__name__}")
    if not _storable(run_id):
        raise LogError(
            f"run id {run_id!r} holds text that UTF-8 cannot encode, such as a lone "
            "surrogate, and SQLite stores only UTF-8 text. Use an id of plain text."
        )


def _storable(run_id: str) -> bool:
    try:
        run_id.encode()
    except UnicodeEncodeError:
        return False
    return True


# ---- leases -----------------------------------------------------------------------------------


def _lease_row(conn: sqlite3.Connection, run_id: str, path: Path) -> _Row | None:
    row = conn.execute(
        "SELECT holder, epoch, expires_at FROM leases WHERE run_id = ?", (run_id,)
    ).fetchone()
    if row is None:
        return None
    holder, epoch, expires_at = row
    if (
        (holder is not None and not isinstance(holder, str))
        or type(epoch) is not int
        or not isinstance(expires_at, int | float)
    ):
        raise LogError(f"{path}: the lease of run {run_id!r} is damaged: {row!r}")
    return _Row(holder, epoch, float(expires_at))


def _held(row: _Row, now: float) -> bool:
    """True while the lease keeps others out: it has a holder, it has not expired, and its
    holder's process is not known to be gone."""
    return row.holder is not None and row.expires_at > now and not _gone(row.holder)


def _new_holder() -> str:
    """A name for one lease: ``<pid>@<host>/<space>/<random>``. The pid and host tell a
    person who holds a run. ``space`` names the set of processes whose pids this pid is
    one of (see ``_pid_space``; ``-`` when unknown), so that only a process that sees the
    same pids takes a missing pid for a dead holder. The random part makes the name unique."""
    return f"{os.getpid()}@{_hostname()}/{_pid_space() or '-'}/{secrets.token_hex(8)}"


def _parse_holder(holder: str) -> tuple[int | None, str | None, str | None]:
    """(pid, host, space) of a holder name; (None, None, None) for a name of another form."""
    parts = holder.rsplit("/", 2)
    if len(parts) != 3:
        return None, None, None
    who, space, _ = parts
    number, at, host = who.partition("@")
    if not at or not (number.isascii() and number.isdigit() and len(number) <= 10):
        return None, None, None
    pid = int(number)
    if not 0 < pid <= _MAX_PID:
        return None, None, None
    return pid, host, (None if space == "-" else space)


def _gone(holder: str) -> bool:
    """True only when the holder's process is known to have ended: it ran on this machine,
    in this process's PID space, and its pid no longer exists. A pid that was reused looks
    alive, which only delays a takeover until the lease expires. False whenever unsure: on
    Windows, where ``_pid_space`` is unknown, and for a holder in another container."""
    if os.name != "posix":  # on Windows os.kill(pid, 0) would end the process
        return False
    pid, host, space = _parse_holder(holder)
    here = _pid_space()
    if pid is None or host != _hostname() or here is None or space != here:
        return False
    if pid == os.getpid():
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return True
    except OSError:  # EPERM: the process exists and belongs to someone else
        return False
    return False


def _describe(holder: str) -> str:
    pid, host, space = _parse_holder(holder)
    if pid is None:
        return f"holder {holder!r}"
    if host != _hostname():
        return f"process {pid} on {host}"
    here = _pid_space()
    if space != here:  # its pid is not one of the pids this process sees
        if space is not None and here is not None:
            return f"process {pid} in another PID namespace on {host}"
        return f"process {pid} on {host}"
    if pid == os.getpid():
        return "another journal in this process"
    return f"process {pid}"


@functools.cache
def _hostname() -> str:
    return socket.gethostname()


_space: tuple[int, str | None] | None = None  # (the pid it was found for, the space)


def _pid_space() -> str | None:
    """Which pids this process sees, as a short name, or None when that is unknown.

    Two processes on one machine can see different pids: containers have PID namespaces
    of their own, and two containers can share a host name (Docker's network_mode host,
    Kubernetes' hostNetwork) and a volume. A pid that one of them cannot find may then be
    alive in the other. On Linux the name is a digest of the boot id and the PID namespace
    (``/proc/self/ns/pid``, the namespace's device and inode). macOS has one PID space per
    machine. Elsewhere it is unknown, and the dead-holder shortcut is never taken.

    Found once per process: a fork() child looks again, since it may be in a new namespace.
    """
    global _space
    pid = os.getpid()
    if _space is None or _space[0] != pid:
        _space = (pid, _find_pid_space())
    return _space[1]


def _find_pid_space(platform: str = sys.platform) -> str | None:
    if platform == "darwin":
        return "darwin"
    if not platform.startswith("linux"):
        return None
    try:
        with open(_BOOT_ID, encoding="ascii") as file:
            boot = file.read().strip()
        namespace = os.stat(_PID_NAMESPACE)
    except (OSError, ValueError):  # no /proc, or one this process may not read
        return None
    if not boot:
        return None
    named = f"{boot}/{namespace.st_dev}/{namespace.st_ino}".encode()
    return hashlib.sha256(named).hexdigest()[:16]


# ---- helpers ----------------------------------------------------------------------------------


def _create(path: Path) -> Path:
    """Create the database file, mode 0600, unless it exists, and return where it is.

    This is the only time the journal opens the file itself. POSIX drops every lock a
    process holds on a file when the process closes any descriptor of it
    (https://www.sqlite.org/howtocorrupt.html#posix_close_bug), and SQLite's locks are what
    keep another process from deleting the WAL that this process writes into. So an
    existing file is never opened here (``O_EXCL``), and a new one is created and closed
    under ``_OPENING``: no connection of this process can have opened it in between. A
    symbolic link to a file that does not exist yet creates that file."""
    target = Path(os.path.realpath(path))
    with _OPENING:
        try:
            fd = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_EXCL | _CLOEXEC, 0o600)
        except FileExistsError:
            return target
        os.close(fd)
    return target


def _open(uri: str, timeout: float) -> sqlite3.Connection:
    """A connection to a journal file, opened under ``_OPENING`` (see ``_create``)."""
    with _OPENING:
        return sqlite3.connect(uri, uri=True, timeout=timeout, isolation_level=None)


def _code(exc: sqlite3.Error) -> int:
    """SQLite's extended result code of an error, or 0."""
    code = getattr(exc, "sqlite_errorcode", 0)
    return code if isinstance(code, int) else 0


@contextlib.contextmanager
def _immediate(conn: sqlite3.Connection) -> Iterator[None]:
    """One write transaction. ``BEGIN IMMEDIATE`` takes SQLite's write lock first, waiting up
    to the busy timeout, so the reads inside it see the newest data and nothing can change it
    before the commit. (A deferred transaction would fail at once, without waiting, when it
    tries to write after another writer's commit.) Anything raised rolls it back."""
    conn.execute("BEGIN IMMEDIATE")
    try:
        yield
        conn.execute("COMMIT")
    except BaseException:
        if conn.in_transaction:
            with contextlib.suppress(sqlite3.Error):
                conn.execute("ROLLBACK")
        raise


@contextlib.contextmanager
def _snapshot(conn: sqlite3.Connection) -> Iterator[None]:
    """One read transaction: every read inside it sees the file as one commit left it.
    Two reads outside a transaction can fall on either side of another process's commit."""
    conn.execute("BEGIN")
    try:
        yield
    finally:
        if conn.in_transaction:
            with contextlib.suppress(sqlite3.Error):
                conn.execute("ROLLBACK")  # it read only, so there is nothing to keep


async def _wait(work: concurrent.futures.Future[T]) -> T:
    """The result of work on the journal's threads, once it has finished. A cancelled caller
    still waits for the work to end, then gets ``CancelledError``."""
    future = asyncio.wrap_future(work)
    if await _settle(future):
        if not future.cancelled():
            future.exception()  # read it, or asyncio reports it as never retrieved
        raise asyncio.CancelledError
    return future.result()


async def _settle(future: asyncio.Future[Any]) -> bool:
    """Wait until ``future`` is done, even through cancellations of the waiting task (unlike
    ``await``, ``asyncio.wait`` never cancels the work). True if the task was cancelled."""
    cancelled = False
    while not future.done():
        try:
            await asyncio.wait([future])
        except asyncio.CancelledError:
            cancelled = True
    return cancelled


async def _stop(task: asyncio.Task[None]) -> None:
    """Cancel a renewal task and wait until it has ended. A renewal on the writer thread
    finishes first, so a release queued after this never races it."""
    task.cancel()
    cancelled = await _settle(task)
    if not task.cancelled() and task.exception() is not None:
        logger.error("lease renewal failed", exc_info=task.exception())
    if cancelled:
        raise asyncio.CancelledError


def _seconds(name: str, value: object, *, zero_ok: bool = False) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, int | float)
        or not math.isfinite(value)
        or value < 0
        or (value == 0 and not zero_ok)
    ):
        bound = "0 or more" if zero_ok else "above 0"
        raise ConfigError(f"{name} must be a number of seconds {bound}, not {value!r}")
    return float(value)


def _make_directory(directory: Path, full_fsync: bool) -> None:
    """Create the directory if needed. A new directory survives a power cut only once the
    directory that holds it is synced, so each one created here is."""
    if directory.is_dir():
        return
    missing = [p for p in (directory, *directory.parents) if not p.exists()]
    directory.mkdir(parents=True, exist_ok=True)
    for created in reversed(missing):
        _sync_directory(created.parent, full_fsync)


def _sync_directory(directory: Path, full_fsync: bool) -> None:
    """fsync a directory, so the names in it survive a power cut. Best effort, as in SQLite:
    some platforms (Windows) cannot open a directory, and some file systems cannot sync one."""
    try:
        fd = os.open(directory, os.O_RDONLY | _CLOEXEC)
    except OSError:
        return
    try:
        with contextlib.suppress(OSError):
            if full_fsync and fcntl is not None and hasattr(fcntl, "F_FULLFSYNC"):
                fcntl.fcntl(fd, fcntl.F_FULLFSYNC)
            else:
                os.fsync(fd)
    finally:
        os.close(fd)
