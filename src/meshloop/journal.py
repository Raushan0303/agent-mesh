"""Where a run's event log is kept.

A journal stores records in order and gives them back. That is the whole durability story
for one process: the agent writes each event before it moves on, so after a crash the log
says exactly how far the run got (see ``events.py``).

* ``MemoryJournal`` keeps logs in a dict: tests, scripts, a run you never need to resume.
* ``JsonlJournal`` keeps one JSON-lines file per run and makes every append durable before
  it returns, so an event the agent has acted on survives a crash or a power cut. It calls
  ``fsync``, and on macOS ``F_FULLFSYNC``: there a plain ``fsync`` leaves the data in the
  drive's own cache, which a power cut empties.

Both follow the same write rule, so retries are safe:

* appending the event that is already stored at ``seq`` does nothing (a retried write);
* appending a different event at a taken ``seq`` raises ``LogError`` (two writers raced);
* a ``seq`` below 0, or one past the end (a gap), raises ``LogError``;
* a first record that is ``run_started`` must name the run it is written to;
* a record whose ``v`` is not ``SCHEMA_VERSION`` raises ``LogError``: a journal never
  stores what it could not read back.

The rule cannot tell a retry from a second writer that wrote the same event, and two
drivers of one run could both send the same email. So only one caller may drive a run at
a time. ``lease(run_id)`` holds a run until the block ends, and a second caller gets
``RunBusyError`` at once, without waiting. ``JsonlJournal``'s lease also stops other
processes. The agent holds the lease while it drives a run. Reading a run with ``load``
needs no lease, because ``load`` never changes anything.

Errors. ``StorageError``, a kind of ``LogError``, means the storage failed: a full disk, a
permission, a file at a log's path that the journal did not make. Its ``__cause__`` is the
``OSError``, and retrying once the cause is fixed is safe. Any other ``LogError`` means the
log cannot be used as it is.

Schema policy. Stored records are read strictly: a field this version does not know, a
value of the wrong JSON type, and any ``v`` other than ``SCHEMA_VERSION``, raise
``LogError``. A reader never guesses. So any change to what is stored bumps ``v``, even one
new optional field, and a newer meshloop keeps reading every older version by converting
it as it reads it. ``tests/sdk/data`` holds version 1 logs that are never edited:
``golden-v1.jsonl``, and the ``golden-v1-shapes-*.jsonl`` logs, which hold the other value
of every optional and enum field and, between them, leave out every key that has a
default. A change that stops one of them loading is a breaking change of the log format.
A snapshot of the record schema sits next to them, so that any change to the schema is
seen and decided on. Version 1 is not released yet, so
``RunStarted.nonce``, ``RunStarted.system``, ``ToolFinished.reported``, the
``outcome_requested`` event, the shapes of ADR 0007, the ``run_picked_up`` and
``run_resumed`` events and the verdict fields of ``ToolFinished`` and ``ToolOutputStored`` were
added to it in place.
"""

from __future__ import annotations

import asyncio
import contextlib
import errno
import hashlib
import json
import logging
import os
import re
import stat
import sys
import threading
import weakref
import zlib
from collections.abc import AsyncIterator, Callable, Iterable, Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import AbstractAsyncContextManager
from dataclasses import dataclass, field
from pathlib import Path
from typing import BinaryIO, Protocol, TypeVar, runtime_checkable

from pydantic_core import PydanticSerializationError

from .errors import LogError, RunBusyError, StorageError
from .events import (
    SCHEMA_VERSION,
    ApprovalRequested,
    Event,
    OutcomeRequested,
    Record,
    RunFinished,
    RunPaused,
    RunStarted,
    dump_record,
    load_record,
)

try:
    import fcntl
except ImportError:  # Windows, and platforms without POSIX file locks
    fcntl = None  # type: ignore[assignment]

if sys.platform == "win32":
    import msvcrt

T = TypeVar("T")

logger = logging.getLogger(__name__)

# Flags for every log, lock and torn file; 0 where a platform lacks one. O_BINARY: no newline
# translation on Windows. O_NOFOLLOW: a symbolic link planted at a log's path is refused,
# not followed. O_CLOEXEC: a program that a tool starts does not inherit the file.
# O_NONBLOCK: a FIFO planted at a log's path cannot hang the open (the check after it then
# refuses the FIFO); for a regular file it changes nothing.
# Directories are opened without O_NOFOLLOW: a journal directory may well be a link.
_FILE_FLAGS = (
    getattr(os, "O_BINARY", 0)
    | getattr(os, "O_NOFOLLOW", 0)
    | getattr(os, "O_CLOEXEC", 0)
    | getattr(os, "O_NONBLOCK", 0)
)
_WORKERS = 4  # appends to different runs sync in parallel; one run's appends take turns
_PREFIX_CHARS = 48
_NOT_IN_PREFIX = re.compile(r"[^a-z0-9._-]")
# Names that Windows gives to devices, with any extension: a file "nul.txt" is the null device.
_WINDOWS_DEVICES = frozenset(
    ["con", "prn", "aux", "nul", *(f"com{i}" for i in range(10)), *(f"lpt{i}" for i in range(10))]
)
_LOCK_BUSY = {errno.EAGAIN, errno.EWOULDBLOCK, errno.EACCES, errno.EDEADLK}
# What a lock answers on a file system that cannot lock files at all (an NFS mount without
# a lock service, some FUSE file systems).
_CANNOT_LOCK = {errno.ENOLCK, errno.ENOTSUP, errno.EOPNOTSUPP, errno.ENOSYS}
_LOCK_TRIES = 3  # times a lock file that keeps being replaced is locked again
# The lease also locks the log itself (its "pin"), and a writer without the lease locks the
# log while it writes, where locks belong to an open file, as flock's do. On Windows locks
# are mandatory byte locks, which would block the journal's own writes, and an open file
# cannot be deleted or replaced there anyway: a writer without the lease takes the lease's
# lock file for the length of the write instead (``_write_apart``).
_PINS = fcntl is not None and sys.platform != "win32"
_FULL_FSYNC: int | None = getattr(fcntl, "F_FULLFSYNC", None)  # macOS only
_NO_FULL_FSYNC = {errno.ENOTSUP, errno.EOPNOTSUPP, errno.EINVAL, errno.ENOTTY}
# What a directory fsync answers where directories cannot be synced at all; any other error
# is a real failure.
_NO_DIRECTORY_SYNC = {
    errno.EINVAL,
    errno.ENOTSUP,
    errno.EOPNOTSUPP,
    errno.EBADF,
    errno.ENOSYS,
    errno.EACCES,
}
# The checksum that ends each line: the JSON object's last key, a CRC-32 of the bytes before it.
_CRC_KEY = b',"crc":"'
_CRC_TAIL = len(_CRC_KEY) + 8 + len(b'"}')
_BLOCK = 1 << 16  # bytes read from the end of a log to find its last line
# A run whose last record is one of these waits for a person: run_paused, or in a log from before
# it (or when a crash fell just before it) the last request.
_PAUSES = (ApprovalRequested, OutcomeRequested, RunPaused)
# Log files whose sync failed while bytes it covered stayed in them, as (path, device,
# inode). A failed fsync may have dropped those bytes from the cache and marked them clean,
# so a later fsync can succeed without writing them (PostgreSQL's "fsyncgate"): nothing in
# this process may vouch for them again.
_FAILED_SYNCS: set[tuple[str, int, int]] = set()
# Every journal in this process, for the fork handler at the end of this module.
_JOURNALS: weakref.WeakSet[MemoryJournal | JsonlJournal] = weakref.WeakSet()
# Held while a file that may be locked is opened and recorded in its journal's ``_held``,
# and by fork() (see the end of this module), so a child never gets a copy of such a file
# that its journal does not know of. A fork waits for such an open to return (on a hung
# network mount, as long as it hangs). Reentrant: a signal handler that forks while its
# thread opens a file must not wait for itself.
_FORK_LOCK = threading.RLock()


@runtime_checkable
class Journal(Protocol):
    """Where an agent keeps its runs' logs. Write your own to keep them elsewhere (a
    database, an object store). It must keep the write rule of this module, and:

    * ``load`` parses each stored record with ``meshloop.events.load_record``, never with a
      looser parser of its own: it reads strictly, and refuses a version it does not know;
    * a failure of the storage itself (a full disk, a permission, a lost connection) raises
      ``StorageError`` with the original error as its ``__cause__``, and a log that cannot
      be used as it is raises a plain ``LogError``.

    ``check_append`` is the write rule as a function, and ``meshloop.journal_kit`` checks a
    journal of yours against every rule. Three methods are optional, and found by name: a
    journal that wraps another must pass them on.

    * ``lease(run_id)``: see ``LeasingJournal``.
    * ``async load_after(run_id, after_seq) -> list[Record]``: the records with a ``seq`` above
      ``after_seq`` (-1 or more), in order. ``read_after`` uses it instead of a whole ``load``.
    * ``async unfinished(limit=None, *, paused=False) -> list[str]``: the open runs, for
      ``meshloop.recovery`` (see ``MemoryJournal.unfinished``).
    """

    async def load(self, run_id: str) -> list[Record]:
        """Every record of the run, in ``seq`` order. An unknown run has none."""
        ...

    async def append(self, run_id: str, record: Record) -> None:
        """Store one record, at ``record.seq``. Must be durable when it returns.

        The same event again at a seq already taken is a harmless repeat (a retried write)
        and stores nothing; a different event there raises ``LogError``. When ``append``
        raises, the record may or may not be stored, so the caller writes nothing more for
        the run until it has called ``load()`` again.
        """
        ...


@runtime_checkable
class LeasingJournal(Journal, Protocol):
    """A journal that can stop two callers from driving the same run."""

    def lease(self, run_id: str) -> AbstractAsyncContextManager[None]:
        """Hold the right to write this run until the block ends. Raise ``RunBusyError`` at
        once, without waiting, when another caller holds it."""
        ...


def same_store(one: Journal, other: Journal) -> bool:
    """Whether two journals keep their runs in one place, so that what one has lost the other has
    lost too: one object, or two of meshloop's own on one directory, file or database schema. False
    when nothing says so, for a journal of your own say."""
    if one is other:
        return True
    shares = getattr(one, "_shares_store", None)
    return type(one) is type(other) and shares is not None and bool(shares(other))


def _check_version(record: Record, run_id: str) -> None:
    if type(record.v) is not int or record.v != SCHEMA_VERSION:  # True == 1: check the type
        raise LogError(
            f"run {run_id!r}: seq {record.seq} has schema version {record.v!r}; this meshloop "
            f"stores version {SCHEMA_VERSION} only, so nothing was written."
        )


def check_append(existing: list[Record], record: Record, run_id: str) -> bool:
    """The write rule every journal keeps, for one that has the run's records at hand:
    ``existing`` are all of them, in order. True: the record is new, so store it. False: it is
    a retry of the event already stored there, so store nothing. Raises ``LogError`` for a
    record that must not be stored (see the top of this module).

    Call it and store the record as one step that no other writer can come between (a lock, a
    transaction): two writers that both got True for one ``seq`` would both store."""
    _check_version(record, run_id)
    if record.seq < 0:
        raise LogError(f"run {run_id!r}: seq {record.seq} is negative; seqs count from 0")
    if record.seq < len(existing):
        if existing[record.seq].event != record.event:
            raise LogError(
                f"run {run_id!r}: seq {record.seq} already holds a different event; "
                "another writer is appending to this run. Drive a run from one place at a "
                "time: hold journal.lease(run_id) while you write it."
            )
        return False
    if record.seq > len(existing):
        raise LogError(
            f"run {run_id!r}: seq {record.seq} leaves a gap; the next seq is {len(existing)}"
        )
    event = record.event
    if record.seq == 0 and isinstance(event, RunStarted) and event.run_id != run_id:
        raise LogError(
            f"run {run_id!r}: its run_started names run {event.run_id!r}. "
            "A run's first event must name the run it is written to."
        )
    return True


async def read_after(journal: Journal, run_id: str, after_seq: int | None = None) -> list[Record]:
    """The records of a run whose ``seq`` is above ``after_seq``, in order: what a reader that
    has seen the log up to there has missed. None and -1 both mean every record. An unknown
    run has none.

    This is how a consumer of ``on_event`` catches up, since an event is shown at most once
    (a crash can fall between storing it and showing it): keep the ``seq`` of the last record
    you handled, and read on from it.

    Uses the journal's ``load_after`` where it has one, and a whole ``load`` where it has not.
    Raises ``ValueError`` for a number below -1, ``TypeError`` for anything but a whole number,
    and ``LogError`` for a log with a hole in it."""
    seen = -1 if after_seq is None else after_seq
    if isinstance(seen, bool) or not isinstance(seen, int):
        raise TypeError(f"after_seq must be a whole number or None, not {seen!r}")
    if seen < -1:
        raise ValueError(f"after_seq must be -1 (every record) or more, not {seen}")
    load_after = getattr(journal, "load_after", None)
    if load_after is None or after_seq is None:
        records = [record for record in await journal.load(run_id) if record.seq > seen]
    else:
        records = await load_after(run_id, seen)
    for seq, record in enumerate(records, start=seen + 1):
        if record.seq != seq:
            raise LogError(f"run {run_id!r} has seq {record.seq} where seq {seq} belongs")
    return records


def _check_limit(limit: int | None) -> None:
    if limit is None:
        return
    if isinstance(limit, bool) or not isinstance(limit, int):
        raise TypeError(f"limit must be a whole number or None, not {limit!r}")
    if limit < 0:
        raise ValueError(f"limit must be 0 or more, not {limit}")


def _open_runs(
    last: Iterable[tuple[str, Event | None]], limit: int | None, paused: bool
) -> list[str]:
    """``unfinished``, from each run's id and last event. None is a last event that cannot be
    read: nothing shows that such a run has ended, so it counts as open."""
    return sorted(
        run_id
        for run_id, event in last
        if not isinstance(event, RunFinished) and (paused or not isinstance(event, _PAUSES))
    )[:limit]


def _busy(run_id: str, holder: str) -> RunBusyError:
    return RunBusyError(
        f"run {run_id!r} is being driven by {holder}. Wait until it is done, or read the "
        "run with load(), which needs no lease."
    )


class MemoryJournal:
    """Logs in a dict. Lost when the process exits.

    Safe to share between threads: one lock covers the lease's check and its claim, and
    an append's read, check and store, so two threads cannot both win.
    """

    def __init__(self) -> None:
        self._runs: dict[str, list[Record]] = {}
        self._leased: set[str] = set()
        self._lock = threading.Lock()  # for the two fields above; held only briefly
        _JOURNALS.add(self)

    @contextlib.asynccontextmanager
    async def lease(self, run_id: str) -> AsyncIterator[None]:
        with self._lock:
            if run_id in self._leased:
                raise _busy(run_id, "another caller")
            self._leased.add(run_id)
        try:
            yield
        finally:
            with self._lock:
                self._leased.discard(run_id)

    async def load(self, run_id: str) -> list[Record]:
        return self._load(run_id)

    def _load(self, run_id: str) -> list[Record]:
        with self._lock:
            return list(self._runs.get(run_id, ()))

    async def append(self, run_id: str, record: Record) -> None:
        with self._lock:
            records = self._runs.get(run_id, [])  # not setdefault: a refused append adds no run
            if check_append(records, record, run_id):
                records.append(record)
                self._runs[run_id] = records

    def run_ids(self) -> list[str]:
        with self._lock:
            return list(self._runs)

    async def unfinished(self, limit: int | None = None, *, paused: bool = False) -> list[str]:
        """The ids of the runs that have not ended (their log has no ``run_finished``), in
        order, at most ``limit`` of them.

        A run whose last record says it waits for a person (``run_paused``, or
        ``approval_requested`` or ``outcome_requested`` in a log from before it) is left out
        unless ``paused`` is True: nothing but an answer moves it on. A run that some worker is driving right now is in the list, since only
        taking its lease can tell. ``meshloop.recovery.scan`` does that."""
        _check_limit(limit)
        with self._lock:
            last = [(run_id, records[-1].event) for run_id, records in self._runs.items()]
        return _open_runs(last, limit, paused)

    def _after_fork(self) -> None:
        """In a child of ``fork()``: a thread that held the lock did not survive the fork, so
        the lock is made new; and the child holds none of its parent's leases."""
        self._lock = threading.Lock()
        self._leased = set()


@dataclass(slots=True)
class _Writer:
    """What a journal knows about a run's file: its records, the bytes they take, and a last
    line a crash cut off, still in the file until the next write moves it aside (``tail``).
    ``synced``: this journal has synced the file and its directory."""

    records: list[Record]
    size: int = 0
    tail: bytes = b""
    synced: bool = False

    @property
    def end(self) -> int:
        """The file's size, as this journal knows it."""
        return self.size + len(self.tail)


@dataclass(slots=True)
class _Slot:
    """One run's lock, and the run's writer state while this journal writes the run."""

    lock: threading.Lock = field(default_factory=threading.Lock)
    users: int = 0  # threads that hold ``lock`` or wait for it
    writer: _Writer | None = None


@dataclass(slots=True, eq=False)
class _Lease:
    """One ``lease`` block of this journal: the locked ``<file>.lock`` once it is taken, and
    the run's log, locked as well (its pin) once it exists. The pin is what stops a second
    driver when someone deletes or replaces the lock file during the lease: the log cannot
    be swapped like that without losing the run.

    ``ended`` once the block has let go. Work for a lease can run late, after its block
    (see ``_call``), so taking and letting go act on this one lease only: a late take of an
    ended lease keeps nothing, and a late let-go never ends the run's next lease."""

    lock: int | None = None
    pin: int | None = None
    ended: bool = False

    @property
    def held(self) -> bool:
        return self.lock is not None and not self.ended


class JsonlJournal:
    """One JSON-lines file per run, synced to the disk after every append.

    A run's file is ``<prefix>-<hash>.jsonl`` (see ``path``). Next to it, ``lease`` keeps
    ``<file>.lock``, and a repair keeps the bytes it cut off in ``<file>.torn``. The journal
    uses a file at those paths only if it is a regular file, opened without following a
    symbolic link; and it writes one only if the file has no other name (a hard link would
    let the write change another file) and, on POSIX, belongs to the user the process runs
    as. Its files are 0600 and the directories it creates 0700.

    Each line is one JSON object whose last key, ``"crc"``, is a CRC-32 of the line's bytes
    before it. The journal checks it and takes it off before the record is parsed, so a
    flipped bit in a stored record is a ``LogError``, never a quietly different event.
    Lines without it, as in logs written before checksums, load as before, but once a log's
    first line has one, every line must.

    ``load`` only reads. A crash in the middle of an append can leave the last line cut
    off: it has no newline yet, or it holds zeros where the data never reached the disk.
    That write was never acknowledged, so nothing acted on it, and ``load`` leaves it out.
    Any other bad line is damage to a record that was acknowledged: ``LogError``.

    A journal remembers a run's records and the file's exact size while it writes the run,
    and from the ``load`` it makes while it holds the run's lease, so a resume reads the
    file once. The first write after a crash moves a cut-off last line to ``<file>.torn``
    and cuts it from the log, so the next record starts on a clean line. Before each append
    the journal checks that the file still has the size it remembers, and on POSIX a
    journal that writes without the lease locks the log while it writes (the lease keeps it
    locked already). If another writer has been at the file, or is at it right now:
    ``LogError``, and nothing is written. If a write or its sync fails, the
    journal takes back what it wrote and raises ``StorageError``, so retrying the same
    append is safe. It never syncs the same bytes again after a failed sync: a file whose
    sync failed, with bytes of it still unsynced, takes no more appends in this process. A
    finished run, and a run whose lease ends, is forgotten: memory does not grow with every
    run the process touches.

    Locks are ``flock`` locks on POSIX. A file system that cannot lock files at all leaves
    the size check alone to stop a second writer, and ``lease`` raises ``StorageError``
    there: it never pretends to hold a run. A Linux NFS client turns ``flock`` into a lock
    over the whole file, which needs the file open for writing, so the journal opens each
    file it locks for writing where it may. A Linux CIFS client (Linux 5.5 and later, see
    ``flock(2)``) makes the locks mandatory, so the pin would refuse the journal's own
    reads and writes of a leased log: a leased run cannot be driven from a CIFS mount.

    All file work runs on the journal's own threads, never on asyncio's default executor,
    where hung sync tools could hold up a sync. ``close()`` stops those threads. The child
    of a ``fork()`` starts with new threads, without its parent's leases, and without the
    files its parent had locked, or was locking, when it forked: the child closes them and
    never unlocks them. So a worker forked at any moment never keeps a run locked after its
    parent has died, and never frees a run its parent still holds.
    """

    def __init__(
        self, directory: str | os.PathLike[str], *, full_fsync: bool = sys.platform == "darwin"
    ) -> None:
        """``directory`` is made absolute at once, so a tool that changes the working
        directory in the middle of a run cannot move the run's log.

        ``full_fsync``: on macOS a plain ``fsync`` hands the data to the drive, but the drive
        may keep it in its own cache, and a power cut then loses an acknowledged write.
        ``F_FULLFSYNC`` makes the drive write it out, at a few milliseconds per append. On by
        default on macOS; turn it off for speed where losing the last writes to a power cut
        is acceptable. Elsewhere it changes nothing: ``fsync`` already empties the drive's
        cache on Linux, and so does ``FlushFileBuffers`` on Windows. A file system that
        cannot do ``F_FULLFSYNC`` gets a plain ``fsync``."""
        self.directory = Path(directory).absolute()
        self.full_fsync = full_fsync
        self._guard = threading.Lock()  # for the four fields below; held only briefly
        self._executor: ThreadPoolExecutor | None = None
        self._slots: dict[str, _Slot] = {}
        self._leases: dict[str, _Lease] = {}  # run -> the lease block open on it
        # Every open file of this journal that is locked, or may be locked soon: a lock
        # file, a pin, a log being written without the lease. See _open_held.
        self._held: set[int] = set()
        _JOURNALS.add(self)

    def _shares_store(self, other: JsonlJournal) -> bool:  # see same_store
        return os.path.realpath(self.directory) == os.path.realpath(other.directory)

    def path(self, run_id: str) -> Path:
        """The file for a run: ``<prefix>-<hash>.jsonl``.

        ``hash`` is the first 16 hex digits of the SHA-256 of the exact id, so two ids never
        share a file: not on disks that ignore case (macOS, Windows), and not when one id
        spells another id's file name. ``prefix`` only helps a person find a run: the id in
        lower case, each character outside ``a-z 0-9 . _ -`` replaced by ``_``, cut to 48
        characters, without dots at either end, and ``run`` when nothing is left. When the
        part before its first dot is a name Windows keeps for a device (``con``, ``nul``,
        ``com1``...), it starts with ``_``: Windows would open ``nul.txt-...`` as the null
        device.
        """
        prefix = _NOT_IN_PREFIX.sub("_", run_id.lower())[:_PREFIX_CHARS].strip(".") or "run"
        device, dot, _ = prefix.partition(".")
        if dot and device in _WINDOWS_DEVICES:
            prefix = "_" + prefix
        digest = hashlib.sha256(run_id.encode("utf-8", "surrogatepass")).hexdigest()[:16]
        return self.directory / f"{prefix}-{digest}.jsonl"

    @contextlib.asynccontextmanager
    async def lease(self, run_id: str) -> AsyncIterator[None]:
        """Hold the run until the block ends, against this process and every other one.

        A second caller gets ``RunBusyError`` at once. Across processes the lease is a lock
        on ``<file>.lock`` (``flock`` on POSIX, ``msvcrt.locking`` on Windows; in-process
        only where neither exists). The operating system drops that lock when its process
        ends, even after ``kill -9``, so a crash never leaves a run locked. The lock file is
        never deleted: two processes could otherwise lock two different files of one name.
        On POSIX the lease also locks the log itself once it exists, so a lock file that
        someone deletes or replaces anyway still lets no second driver in. On a file system
        that cannot lock files, the lease raises ``StorageError``.
        """
        lease = _Lease()
        with self._guard:
            if run_id in self._leases:
                raise _busy(run_id, "another caller in this process")
            self._leases[run_id] = lease
        try:
            await self._call(self._lock_run, run_id, lease)
            yield
        finally:
            await self._call(self._unlock_run, run_id, lease)

    async def load(self, run_id: str) -> list[Record]:
        """The run's records, in ``seq`` order, without a last line that was cut off.

        A read: it never changes a file, and anyone may call it at any time, with or
        without the lease, from this process or another one.
        """
        return await self._call(self._load, run_id)

    async def append(self, run_id: str, record: Record) -> None:
        await self._call(self._append, run_id, record)

    async def unfinished(self, limit: int | None = None, *, paused: bool = False) -> list[str]:
        """The ids of the runs that have not ended, as ``MemoryJournal.unfinished`` says.

        It only reads: the last line of each log in the folder, and the whole of each log that
        does not end with ``run_finished``. A log that is damaged further on is in the list,
        since nothing shows that its run ended. A log whose first line does not say which run
        it is (damaged, or a file that was renamed), or that cannot be opened, cannot be: it is
        named in a WARNING.
        """
        _check_limit(limit)
        return _open_runs(await self._call(self._last_events), limit, paused)

    def close(self) -> None:
        """Stop the journal's threads, without waiting for them.

        A write that is running still finishes. The journal keeps working after ``close``:
        it starts new threads when it is used again, and work that was still queued runs
        on them.
        """
        with self._guard:
            executor, self._executor = self._executor, None
        if executor is not None:
            executor.shutdown(wait=False, cancel_futures=True)

    # ---- threads ----------------------------------------------------------------------

    def _submit(self, work: Callable[..., T], *args: object) -> Future[T]:
        """Queue ``work`` on the journal's threads. Under ``_guard``, the lock ``close()``
        holds while it takes the pool away, so the pool cannot be shut down between being
        chosen and being given the work."""
        with self._guard:
            if self._executor is None:  # first use, or the first use after close()
                self._executor = ThreadPoolExecutor(_WORKERS, thread_name_prefix="meshloop-journal")
            return self._executor.submit(work, *args)

    async def _call(self, work: Callable[..., T], *args: object) -> T:
        """Run ``work`` on the journal's threads and wait until it has finished.

        A thread cannot be stopped. So a cancelled caller still waits for its work to end
        before ``CancelledError`` is raised: a cancelled append has then landed or been
        taken back, and a run resumed right after it reads a file that nobody is writing.
        Work that ``close()`` dropped before it started is run on new threads.

        When the pool cannot take the work (the interpreter is shutting down, or the system
        refuses a new thread), the work runs here: it may be the unlock at the end of a
        lease, which must not be skipped. A pool that could not start its thread has queued
        the work all the same, and a thread of it may run it later. That is safe: an
        append run twice is a retried write, a load only reads, and taking or letting go of
        a lease acts on that one lease (see ``_Lease``).
        """
        loop = asyncio.get_running_loop()
        cancelled = False
        while True:
            try:
                submitted = self._submit(work, *args)
            except RuntimeError:
                result = work(*args)
                if cancelled:
                    raise asyncio.CancelledError from None
                return result
            future = asyncio.wrap_future(submitted, loop=loop)
            while not future.done():
                try:
                    await asyncio.wait([future])  # unlike await, never cancels the work
                except asyncio.CancelledError:
                    cancelled = True
            if not future.cancelled():
                break
        if cancelled:
            future.exception()  # read it, or asyncio reports it as never retrieved
            raise asyncio.CancelledError
        return future.result()

    @contextlib.contextmanager
    def _hold(self, run_id: str) -> Iterator[_Slot]:
        """Hold the run's lock. A slot is dropped once nobody uses it and it keeps no
        writer state, so the slots never outnumber the runs in use."""
        with self._guard:
            slot = self._slots.get(run_id)
            if slot is None:
                slot = self._slots[run_id] = _Slot()
            slot.users += 1
        try:
            with slot.lock:
                yield slot
        finally:
            with self._guard:
                slot.users -= 1
                if not slot.users and slot.writer is None:
                    del self._slots[run_id]

    def _holds_lease(self, run_id: str) -> bool:
        with self._guard:
            lease = self._leases.get(run_id)
            return lease is not None and lease.held

    def _after_fork(self) -> None:
        """Start the child of a ``fork()`` without leases and without threads.

        The child has copies of the files its parent had locked or was about to lock (the
        lease's lock file and pin, a log being written without the lease: ``_held``), and
        with them the parent's locks. Kept open, they would keep the run locked after the
        parent dies, so they are closed, never unlocked: that would free the parent's lock
        too. The journal's threads did not survive the fork, and nor did any lock one of
        them held: the pool and the locks are made new, never waited for.
        """
        for fd in self._held:
            with contextlib.suppress(OSError):
                os.close(fd)
        self._guard = threading.Lock()
        self._executor = None
        self._slots = {}
        self._leases = {}
        self._held = set()

    # ---- the work, on the journal's threads -------------------------------------------

    def _load(self, run_id: str) -> list[Record]:
        path = self.path(run_id)
        try:
            with self._hold(run_id) as slot:
                writer = slot.writer
                if writer is not None and _size(path) == writer.end:
                    return list(writer.records)  # the file is exactly as this journal left it
                if self._holds_lease(run_id):
                    # The lease holder is the run's next writer: it keeps what it reads, so
                    # its first append does not read the whole file again.
                    slot.writer = None
                    writer = _read_writer(path, run_id)
                    if not writer.records or not isinstance(writer.records[-1].event, RunFinished):
                        slot.writer = writer
                    return list(writer.records)
            return _read_writer(path, run_id).records
        except OSError as exc:
            raise StorageError(f"run {run_id!r}: could not read {path}: {exc}") from exc

    def _last_events(self) -> list[tuple[str, Event | None]]:
        """The id and the last event of each run that does not end with ``run_finished``."""
        found = []
        try:
            for name in os.listdir(self.directory):
                run = self._last_event(self.directory / name) if name.endswith(".jsonl") else None
                if run is not None:
                    found.append(run)
        except FileNotFoundError:
            return []  # nothing was ever written
        except OSError as exc:
            raise StorageError(f"could not read the logs in {self.directory}: {exc}") from exc
        return found

    def _last_event(self, path: Path) -> tuple[str, Event | None] | None:
        try:
            file = os.fdopen(_open(path, os.O_RDONLY), "rb")
        except FileNotFoundError:
            return None  # deleted since the folder was listed
        except OSError as exc:  # one file must not hide every other run
            logger.warning(
                "%s: unfinished() leaves it out, because it cannot be read: %s", path, exc
            )
            return None
        with file:
            if _ends_finished(file):
                return None
            file.seek(0)
            head = file.readline()
        if not head.endswith(b"\n"):
            return None  # its first record was cut off, so nothing was ever acknowledged
        run_id = _run_named_by(head[:-1])
        if run_id is None or self.path(run_id) != path:
            logger.warning(
                "%s: unfinished() leaves it out, because its first line does not name the run "
                "this file belongs to: it is damaged, or the file was renamed or copied",
                path,
            )
            return None
        try:
            records = _read_writer(path, run_id).records
        except LogError:
            return run_id, None
        return (run_id, records[-1].event) if records else None

    def _append(self, run_id: str, record: Record) -> None:
        _check_version(record, run_id)
        line = _encode(record, run_id)
        path = self.path(run_id)
        with self._hold(run_id) as slot:
            # Taken out while it is used and put back only after a success: after any
            # failure the next append reads the file again instead of trusting it.
            writer, slot.writer = slot.writer, None
            try:
                if writer is None:
                    writer = _read_writer(path, run_id)
                else:  # if someone else wrote, the rule below would judge by an old view
                    _check_size(path, _size(path), writer.end)
                if check_append(writer.records, record, run_id):
                    with self._write_apart(run_id, path, writer):
                        self._write(run_id, path, writer, line)
                    writer.records.append(record)
                else:
                    self._confirm(path, writer)
            except OSError as exc:
                raise StorageError(
                    f"run {run_id!r}: could not store seq {record.seq} in {path}: {exc}. "
                    "What was written has been taken back as far as possible, so the same "
                    "append can be retried once the cause is fixed."
                ) from exc
            if not isinstance(writer.records[-1].event, RunFinished):
                slot.writer = writer  # a finished run is never written again: forget it

    @contextlib.contextmanager
    def _write_apart(self, run_id: str, path: Path, writer: _Writer) -> Iterator[None]:
        """Where the log itself cannot be locked (Windows, see ``_PINS``), hold the run's lock
        file during a write without the lease: the size check alone lets two writers that both
        passed it both write, and both would be told that their record is stored."""
        with self._guard:
            lease = self._leases.get(run_id)
            leased = lease is not None and lease.held
        if _PINS or leased:
            yield
            return
        if not writer.synced:
            self._make_directory()
        fd = None
        try:
            fd = self._lock_file(run_id, _beside(path, ".lock"))
        except RunBusyError:
            raise _written_elsewhere(path) from None
        except OSError as exc:
            if exc.errno not in _CANNOT_LOCK:
                raise  # else the size check alone, as for a log on such a file system
        try:
            yield
        finally:
            if fd is not None:
                self._close_held(fd)

    def _write(self, run_id: str, path: Path, writer: _Writer, line: bytes) -> None:
        """Append one line after the end this journal knows, and make it durable.

        On POSIX a journal without the run's lease locks the log for the length of the
        write, so two writers that both passed the size check cannot both write. It
        unlocks the log before it closes it: a child forked during the write shares the
        lock, and closing alone would leave the lock to the child. With the lease, the log
        stays locked (its pin) until the lease ends, and the lease's first write keeps the
        file it locked as the pin. (Windows has no pins: see ``_write_apart``.)
        """
        if not writer.synced:
            self._make_directory()
        with self._guard:
            lease = self._leases.get(run_id)
            if lease is not None and not lease.held:
                lease = None  # being taken or let go: this write has no lease yet
            locks = _PINS and (lease is None or lease.pin is None)
        flags = os.O_WRONLY | os.O_APPEND | os.O_CREAT
        fd = self._open_held(path, flags, write=True) if locks else _open(path, flags, write=True)
        pinned = False
        try:
            _refuse_failed_sync(path, fd)
            if locks:
                locked = _lock_if_possible(fd)
                if locked is False:
                    raise _written_elsewhere(path)
                if locked and lease is not None:  # the lease's first write made the log
                    with self._guard:
                        lease.pin = fd
                    pinned = True
            _check_size(path, os.fstat(fd).st_size, writer.end)
            if writer.tail:
                self._repair(path, fd, writer)
            self._write_line(path, fd, writer, line)
        finally:
            if pinned:  # the lease keeps it open, and locked, until the lease ends
                pass
            elif locks:
                self._close_held(fd)
            else:
                os.close(fd)
        writer.size += len(line)
        if not writer.synced:  # a new file's name is durable once its directory is synced
            self._sync_directory(self.directory)
            writer.synced = True

    def _repair(self, path: Path, fd: int, writer: _Writer) -> None:
        """Move the cut-off last line out of the log, so the next line starts clean: copy it
        to ``<file>.torn`` as evidence, make the copy durable, then cut it from the log."""
        torn = _open(_beside(path, ".torn"), os.O_WRONLY | os.O_APPEND | os.O_CREAT, write=True)
        try:
            _write_all(torn, writer.tail)
            self._sync(torn)
        finally:
            os.close(torn)
        self._sync_directory(self.directory)  # the copy, name and all, outlives the cut below
        os.ftruncate(fd, writer.size)
        writer.tail = b""
        try:
            self._sync(fd)
        except OSError:
            _mark_failed_sync(path, fd)
            raise

    def _write_line(self, path: Path, fd: int, writer: _Writer, line: bytes) -> None:
        written, syncing = 0, False
        try:
            view = memoryview(line)
            while view:  # os.write may write less than asked; loop until every byte is out
                count = os.write(fd, view)
                written += count
                view = view[count:]
            syncing = True
            self._sync(fd)
        except OSError:
            # Take the line back, unless someone wrote after it. After a failed fsync the
            # cached pages cannot be trusted (PostgreSQL's "fsyncgate"), so the fsync is
            # never retried: the line is cut off, and the next append reads the file again.
            # Bytes the failed fsync covered that stay in the file are never vouched for.
            kept = written
            with contextlib.suppress(OSError):
                if os.fstat(fd).st_size == writer.size + written:
                    os.ftruncate(fd, writer.size)
                    kept = 0
            if syncing and (kept or (writer.size and not writer.synced)):
                _mark_failed_sync(path, fd)
            raise

    def _confirm(self, path: Path, writer: _Writer) -> None:
        """A retried write stores nothing. Before it says the record is stored, check the
        file is as this journal knows it, and make durable what it found there: the writer
        before it may have died between its write and its fsync."""
        fd = _open(path, os.O_WRONLY | os.O_APPEND, write=True)
        try:
            _refuse_failed_sync(path, fd)
            _check_size(path, os.fstat(fd).st_size, writer.end)
            if not writer.synced:
                try:
                    self._sync(fd)
                except OSError:
                    _mark_failed_sync(path, fd)  # the bytes it covered stay in the file
                    raise
        finally:
            os.close(fd)
        if not writer.synced:
            self._sync_directory(self.directory)
            writer.synced = True

    def _lock_run(self, run_id: str, lease: _Lease) -> None:
        path = self.path(run_id)
        taken: list[int] = []  # what is still to be let go if the lease does not keep it
        try:
            self._make_directory()
            taken.append(self._lock_file(run_id, _beside(path, ".lock")))
            with self._hold(run_id) as slot:  # an append in flight finishes first
                pin = self._pin(run_id, path) if _PINS else None
                if pin is not None:
                    taken.append(pin)
                with self._guard:
                    if lease.ended or lease.lock is not None:
                        return  # late work for a lease that has ended (see _call)
                    lease.lock, lease.pin = taken[0], pin
                    taken.clear()
                    slot.writer = None  # the holder starts from the file, not older knowledge
        except OSError as exc:
            raise StorageError(
                f"run {run_id!r}: could not take the lease in {self.directory}: {exc}"
            ) from exc
        finally:
            for fd in reversed(taken):  # the pin first: the lock file is what others try
                self._close_held(fd)

    def _unlock_run(self, run_id: str, lease: _Lease) -> None:
        try:
            with self._hold(run_id) as slot:  # waits for an append in flight: none outlives it
                with self._guard:  # from here on no append can pin the log for this lease
                    if lease.ended:
                        return  # late work: this lease was let go already (see _call)
                    lease.ended = True
                    held = (lease.pin, lease.lock)  # the pin first: others try the lock file
                    lease.pin = lease.lock = None
                slot.writer = None
            for fd in held:
                if fd is not None:
                    self._close_held(fd)
        finally:
            with self._guard:
                if self._leases.get(run_id) is lease:
                    del self._leases[run_id]

    # ---- files --------------------------------------------------------------------------

    def _open_held(self, path: Path, flags: int, *, write: bool) -> int:
        """Open a file this journal may lock, as ``_open`` does, and keep it in ``_held``
        until ``_close_held``: the fork handler closes every file in ``_held`` in the child.

        The open and the note in ``_held`` happen under ``_FORK_LOCK``, which ``fork()``
        takes too. A child forked in between would have a copy that the journal does not
        know of, and a lock taken on the file after the fork would be the child's as well.
        No other lock is taken inside it: a thread that forks while it holds ``_guard`` (a
        signal handler that forks runs in the main thread, which holds ``_guard`` now and
        then) would wait for ``_FORK_LOCK`` while this thread waited for ``_guard``. A
        set's ``add`` needs no lock of its own.
        """
        with _FORK_LOCK:
            fd = os.open(path, flags | _FILE_FLAGS, 0o600)
            self._held.add(fd)
        try:
            _check_open(path, fd, write=write)
        except BaseException:
            self._close_held(fd)
            raise
        return fd

    def _close_held(self, fd: int) -> None:
        """Unlock and close a file from ``_open_held``. Unlocked first: a child forked while
        it was open shares its lock, and closing alone would leave the lock to the child.
        It leaves ``_held`` only once it is unlocked, so no child keeps a lock unknown."""
        with contextlib.suppress(OSError):  # a file that was never locked
            _unlock_file(fd)
        with self._guard:
            self._held.discard(fd)
        with contextlib.suppress(OSError):
            os.close(fd)

    def _lock_file(self, run_id: str, path: Path) -> int:
        """Open and lock a run's lock file, and check that the file locked still has the
        name. A lock on a file that someone deleted or replaced locks nothing the next
        driver sees, so the file there now is locked instead, a few times at most. A file
        system that cannot lock raises ``OSError``: the lease never pretends."""
        for _ in range(_LOCK_TRIES):
            fd = self._open_held(path, os.O_RDWR | os.O_CREAT, write=True)
            try:
                if not _try_lock_file(fd):
                    raise _busy(run_id, f"another process, which holds {path}")
                if _still_named(fd, path):
                    return fd
            except BaseException:
                self._close_held(fd)
                raise
            self._close_held(fd)
        raise OSError(errno.EAGAIN, "the lock file was replaced each time it was locked", str(path))

    def _pin(self, run_id: str, path: Path) -> int | None:
        """Lock the run's log itself, if it exists yet, for the length of the lease.

        Opened for writing where it may be: where ``flock`` becomes a lock over the whole
        file (Linux NFS), an exclusive lock needs a file open for writing. Nothing is ever
        written through the pin (each write opens the log, with a write's checks), so a
        log this process may only read is pinned open for reading, and its run can still
        be leased and read. Where such a log cannot be locked open for reading (EBADF, as
        on Linux NFS), it is not pinned: this process cannot write it anyway, and the lock
        file holds the lease. No pin where the file system cannot lock files.
        """
        read_only = False
        try:
            try:
                fd = self._open_held(path, os.O_RDWR, write=False)
            except PermissionError:  # a log this process may read but not write
                fd = self._open_held(path, os.O_RDONLY, write=False)
                read_only = True
        except FileNotFoundError:
            return None  # the lease's first write pins it
        try:
            try:
                locked = _lock_if_possible(fd)
            except OSError as exc:
                if not (read_only and exc.errno == errno.EBADF):
                    raise
                locked = None  # an exclusive lock needs it open for writing here
            if locked is False:
                raise _busy(run_id, f"another process, which holds {path}")
        except BaseException:
            self._close_held(fd)
            raise
        if locked is None:
            self._close_held(fd)
            return None
        return fd

    def _make_directory(self) -> None:
        """Create the journal's directory if needed, 0700. A new directory survives a power
        cut only once the directory that holds it is synced, so each one created here is."""
        if self.directory.is_dir():
            return
        missing = [p for p in (self.directory, *self.directory.parents) if not p.exists()]
        for directory in reversed(missing):
            with contextlib.suppress(FileExistsError):  # another writer made it first
                directory.mkdir(mode=0o700)
            self._sync_directory(directory.parent)

    def _sync_directory(self, directory: Path) -> None:
        """fsync a directory, so the names in it survive a power cut. Some platforms
        (Windows) cannot open a directory, and some file systems cannot sync one: there is
        nothing more to do, as in SQLite. Any other failure raises, as a file's does."""
        try:
            fd = os.open(directory, os.O_RDONLY | getattr(os, "O_CLOEXEC", 0))
        except OSError:
            return
        try:
            self._sync(fd)
        except OSError as exc:
            if exc.errno not in _NO_DIRECTORY_SYNC:
                raise
        finally:
            os.close(fd)

    def _sync(self, fd: int) -> None:
        if sys.platform != "win32" and self.full_fsync and _FULL_FSYNC is not None:
            try:
                fcntl.fcntl(fd, _FULL_FSYNC)
                return
            except OSError as exc:
                if exc.errno not in _NO_FULL_FSYNC:
                    raise
            # This file system cannot empty the drive's cache: a plain fsync is the most it can do.
        os.fsync(fd)


def _encode(record: Record, run_id: str) -> bytes:
    """One record as one line: its UTF-8 JSON with the checksum as a last key, and a newline.

    A record that would not read back as it was given is refused before anything is
    written: a log that its own reader refuses is lost, and one that reads back changed
    has silently changed what happened.
    """
    try:
        head = dump_record(record).encode()[:-1]  # the JSON without its closing brace
    except (PydanticSerializationError, UnicodeEncodeError) as exc:
        raise LogError(
            f"run {run_id!r}: seq {record.seq} ({record.event.type}) holds text that UTF-8 "
            f"cannot encode, such as a lone surrogate: {exc}. Nothing was written. Clean "
            "the text where it enters (meshloop.types.clean_text) before it is logged."
        ) from exc
    try:
        stored = load_record((head + b"}").decode())
    except LogError as exc:
        raise LogError(
            f"run {run_id!r}: seq {record.seq} ({record.event.type}) would be stored as a "
            f"line that this journal cannot read back ({exc}), so nothing was written."
        ) from exc
    if stored.seq != record.seq or stored.event != record.event:
        raise LogError(
            f"run {run_id!r}: seq {record.seq} ({record.event.type}) holds a value that JSON "
            "would store as another one (such as NaN), so nothing was written."
        )
    return b'%s%s%08x"}\n' % (head, _CRC_KEY, zlib.crc32(head))


def _decode(body: bytes) -> tuple[Record, bool]:
    """One stored line, without its newline: the record, and whether the line carried a
    checksum. Raises ``LogError`` or ``ValueError`` for a bad line."""
    if body[-_CRC_TAIL : -_CRC_TAIL + len(_CRC_KEY)] == _CRC_KEY and body.endswith(b'"}'):
        head = body[:-_CRC_TAIL]
        if body[-10:-2] != b"%08x" % zlib.crc32(head):
            raise LogError("its checksum does not match its bytes: the line has been damaged")
        return load_record((head + b"}").decode()), True
    return load_record(body.decode()), False


def _parse(path: Path, lines: Iterable[bytes], run_id: str) -> _Writer:
    """The complete records in ``lines`` (each with its newline, but maybe the last), the
    bytes they take, and a last line that was never acknowledged.

    That is a last line with no newline yet, or one holding zeros, as a power cut leaves
    them, that is not JSON. Any other bad line is damage to an acknowledged record.
    """
    writer = _Writer([])
    checksummed: bool | None = None  # line 1 decides
    for number, line, last in _numbered(lines):
        if not line.endswith(b"\n"):  # only ever the last line: a write cut off
            writer.tail = line
            break
        body = line[:-1]
        try:
            record, has_checksum = _decode(body)
        except (LogError, ValueError, RecursionError) as exc:  # a UnicodeDecodeError too
            if last and b"\x00" in body and _cut_off(body):
                writer.tail = line
                break
            raise LogError(f"{path}: line {number} is corrupt: {exc}") from None
        if record.seq != len(writer.records):
            raise LogError(
                f"{path}: line {number} has seq {record.seq}, expected {len(writer.records)}"
            )
        if checksummed is None:
            checksummed = has_checksum
        elif checksummed and not has_checksum:
            raise LogError(
                f"{path}: line {number} has no checksum, though line 1 has one: it was "
                "damaged, or written by something other than this journal"
            )
        writer.records.append(record)
        writer.size += len(line)
    first = writer.records[0].event if writer.records else None
    if isinstance(first, RunStarted) and first.run_id != run_id:
        raise LogError(
            f"{path}: line 1 starts run {first.run_id!r}, not {run_id!r}. The file was "
            "copied or renamed from another run's log; open it with the id it was written for."
        )
    return writer


def _numbered(lines: Iterable[bytes]) -> Iterator[tuple[int, bytes, bool]]:
    """Each line with its number, counted from 1, and whether it is the last one."""
    iterator = iter(lines)
    number, line = 1, next(iterator, None)
    while line is not None:
        following = next(iterator, None)
        yield number, line, following is None
        number, line = number + 1, following


def _cut_off(line: bytes) -> bool:
    """True when ``line`` is not JSON at all, as zeros from a power cut leave it. A line that
    is JSON was written whole, even when this version cannot read it (an int too long for
    ``json``, nesting too deep), so it is never left out: that would hide a record that a
    writer acknowledged."""
    try:
        json.loads(line.decode())
    except (json.JSONDecodeError, UnicodeDecodeError):
        return True
    except (ValueError, RecursionError):
        return False
    return False


def _ends_finished(file: BinaryIO) -> bool:
    """Whether a log's last complete line is a ``run_finished``, read from the end of the file:
    most logs in a folder are of runs that ended, and none of those need reading whole. False
    when the end alone cannot tell: the line is longer than what is read, cut off or damaged."""
    start = max(0, file.seek(0, os.SEEK_END) - _BLOCK)
    file.seek(start)
    lines = file.read().split(b"\n")  # the last one is what follows the last newline
    if len(lines) < (2 if start == 0 else 3):
        return False
    try:
        return isinstance(_decode(lines[-2])[0].event, RunFinished)
    except (LogError, ValueError, RecursionError):
        return False


def _run_named_by(line: bytes) -> str | None:
    """The run that a log's first line starts, or None when it does not say."""
    try:
        event = _decode(line)[0].event
    except (LogError, ValueError, RecursionError):
        return None
    return event.run_id if isinstance(event, RunStarted) else None


def _read_writer(path: Path, run_id: str) -> _Writer:
    """Read a run's file line by line. A run that was never written has no records."""
    try:
        fd = _open(path, os.O_RDONLY)
    except FileNotFoundError:
        return _Writer([])
    with os.fdopen(fd, "rb") as file:
        return _parse(path, file, run_id)


def _open(path: Path, flags: int, *, write: bool = False) -> int:
    """Open one of the journal's files (a log, its ``.lock`` or its ``.torn``), and check
    that it is one (see ``_check_open``). A file that may be locked is opened with
    ``JsonlJournal._open_held`` instead."""
    fd = os.open(path, flags | _FILE_FLAGS, 0o600)
    try:
        _check_open(path, fd, write=write)
    except BaseException:
        os.close(fd)
        raise
    return fd


def _check_open(path: Path, fd: int, *, write: bool) -> None:
    """Check that the file open at ``fd`` is one the journal may use: a regular file, and,
    to write, one with no other name that belongs to this user. A file to write that other
    users can read is made 0600 first."""
    info = os.fstat(fd)
    if not stat.S_ISREG(info.st_mode):
        raise OSError(errno.EINVAL, "not a regular file, so not one the journal made", str(path))
    if write:
        if info.st_nlink != 1:
            raise OSError(
                errno.EMLINK,
                f"has {info.st_nlink} names (hard links), so a write could change another file",
                str(path),
            )
        if sys.platform != "win32":
            if info.st_uid != os.geteuid():
                raise OSError(errno.EPERM, "belongs to another user", str(path))
            if info.st_mode & 0o077:
                os.fchmod(fd, 0o600)


def _still_named(fd: int, path: Path) -> bool:
    """Whether ``path`` still names the file open at ``fd``."""
    if sys.platform == "win32":  # an open file cannot be deleted or replaced there
        return True
    try:
        named = os.stat(path, follow_symlinks=False)
    except FileNotFoundError:
        return False
    opened = os.fstat(fd)
    return (named.st_dev, named.st_ino) == (opened.st_dev, opened.st_ino)


def _mark_failed_sync(path: Path, fd: int) -> None:
    with contextlib.suppress(OSError):
        info = os.fstat(fd)
        _FAILED_SYNCS.add((os.fspath(path), info.st_dev, info.st_ino))


def _refuse_failed_sync(path: Path, fd: int) -> None:
    info = os.fstat(fd)
    if (os.fspath(path), info.st_dev, info.st_ino) in _FAILED_SYNCS:
        raise OSError(
            errno.EIO,
            "an earlier sync of this file failed in this process, so it can no longer tell "
            "which of the file's bytes are on the disk. Check the disk; a new process reads "
            "the file again",
            str(path),
        )


def _beside(path: Path, suffix: str) -> Path:
    return path.with_name(path.name + suffix)


def _size(path: Path) -> int:
    try:
        return os.stat(path, follow_symlinks=False).st_size
    except FileNotFoundError:
        return 0


def _check_size(path: Path, size: int, expected: int) -> None:
    if size != expected:
        raise LogError(
            f"{path} has {size} bytes, not the {expected} this journal last saw: another "
            "writer has changed it, so nothing was written. Drive each run from one place "
            "at a time (journal.lease(run_id)); the next append reads the file again."
        )


def _written_elsewhere(path: Path) -> LogError:
    return LogError(
        f"{path} is being written by another writer right now, so nothing was written. Drive "
        "each run from one place at a time (journal.lease(run_id))."
    )


def _write_all(fd: int, data: bytes) -> None:
    view = memoryview(data)
    while view:  # os.write may write less than asked; loop until every byte is out
        view = view[os.write(fd, view) :]


def _try_lock_file(fd: int) -> bool:
    """Lock a file without waiting. False when another holder has it."""
    try:
        if sys.platform == "win32":
            msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
        elif fcntl is not None:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError as exc:
        if exc.errno in _LOCK_BUSY:
            return False
        raise
    return True


def _lock_if_possible(fd: int) -> bool | None:
    """Lock a file without waiting, as ``_try_lock_file`` does, or None where its file
    system cannot lock files at all."""
    try:
        return _try_lock_file(fd)
    except OSError as exc:
        if exc.errno in _CANNOT_LOCK:
            return None
        raise


def _unlock_file(fd: int) -> None:
    if sys.platform == "win32":
        os.lseek(fd, 0, os.SEEK_SET)  # msvcrt unlocks the bytes at the current position
        msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
    elif fcntl is not None:
        fcntl.flock(fd, fcntl.LOCK_UN)


def _before_fork() -> None:
    """Before ``fork()``: wait while a journal opens a file it may lock (see ``_open_held``)."""
    _FORK_LOCK.acquire()


def _after_fork_in_parent() -> None:
    _FORK_LOCK.release()


def _after_fork_in_child() -> None:
    """After ``fork()``, in the child: only the thread that forked lives on there, and it
    held ``_FORK_LOCK`` across the fork, so the lock is made new."""
    global _FORK_LOCK
    _FORK_LOCK = threading.RLock()
    for journal in list(_JOURNALS):
        journal._after_fork()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(
        before=_before_fork,
        after_in_parent=_after_fork_in_parent,
        after_in_child=_after_fork_in_child,
    )
