"""Where a run's event log is kept.

A journal stores records in order and gives them back. That is the whole durability story
for one process: the agent writes each event before it moves on, so after a crash the log
says exactly how far the run got (see ``events.py``).

* ``MemoryJournal`` keeps logs in a dict: tests, scripts, a run you never need to resume.
* ``JsonlJournal`` keeps one JSON-lines file per run and calls ``fsync`` after every write,
  so an event the agent has acted on survives a crash or a power cut.

Both follow the same write rule, so retries are safe:

* appending the event that is already stored at ``seq`` does nothing (a retried write);
* appending a different event at a taken ``seq`` raises ``LogError`` (two writers raced);
* a ``seq`` below 0, or one past the end (a gap), raises ``LogError``;
* a first record that is ``run_started`` must name the run it is written to.

The rule cannot tell a retry from a second writer that wrote the same event, and two
drivers of one run could both send the same email. So only one caller may drive a run at
a time. ``lease(run_id)`` holds a run until the block ends, and a second caller gets
``RunBusyError`` at once, without waiting. ``JsonlJournal``'s lease also stops other
processes. The agent holds the lease while it drives a run. Reading a run with ``load``
needs no lease, because ``load`` never changes anything.

Schema policy. Stored records are read strictly: a field this version does not know, and
any ``v`` other than ``SCHEMA_VERSION``, raise ``LogError``. A reader never guesses. So any
change to what is stored bumps ``v``, even one new optional field, and a newer meshloop
keeps reading every older version by converting it as it reads it. The file
``tests/sdk/data/golden-v1.jsonl`` holds a version 1 log that is never edited: a change
that stops it loading is a breaking change of the log format. Version 1 is not released
yet, so ``RunStarted.nonce``, ``RunStarted.system``, ``ToolFinished.reported`` and the
``outcome_requested`` event were added to it in place.
"""

from __future__ import annotations

import asyncio
import contextlib
import errno
import hashlib
import json
import os
import re
import sys
import threading
from collections.abc import AsyncIterator, Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import AbstractAsyncContextManager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol, TypeVar, runtime_checkable

from pydantic_core import PydanticSerializationError

from .errors import LogError, RunBusyError
from .events import Record, RunFinished, RunStarted, dump_record, load_record

try:
    import fcntl
except ImportError:  # Windows, and platforms without POSIX file locks
    fcntl = None  # type: ignore[assignment]

if sys.platform == "win32":
    import msvcrt

T = TypeVar("T")

# Flags for every log, lock and torn file; 0 where a platform lacks one. O_BINARY: no newline
# translation on Windows. O_NOFOLLOW: a symbolic link planted at a log's path is refused,
# not followed. O_CLOEXEC: a program that a tool starts does not inherit the file.
# Directories are opened without O_NOFOLLOW: a journal directory may well be a link.
_FILE_FLAGS = (
    getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_CLOEXEC", 0)
)
_WORKERS = 4  # appends to different runs sync in parallel; one run's appends take turns
_PREFIX_CHARS = 48
_NOT_IN_PREFIX = re.compile(r"[^a-z0-9._-]")
_LOCK_BUSY = {errno.EAGAIN, errno.EWOULDBLOCK, errno.EACCES, errno.EDEADLK}


@runtime_checkable
class Journal(Protocol):
    async def load(self, run_id: str) -> list[Record]:
        """Every record of the run, in ``seq`` order. An unknown run has none."""
        ...

    async def append(self, run_id: str, record: Record) -> None:
        """Store one record. Must be durable when it returns."""
        ...


@runtime_checkable
class LeasingJournal(Journal, Protocol):
    """A journal that can stop two callers from driving the same run."""

    def lease(self, run_id: str) -> AbstractAsyncContextManager[None]:
        """Hold the right to write this run until the block ends. Raise ``RunBusyError`` at
        once, without waiting, when another caller holds it."""
        ...


def _check_append(existing: list[Record], record: Record, run_id: str) -> bool:
    """Apply the write rule. True means the record is new and must be stored."""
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


def _busy(run_id: str, holder: str) -> RunBusyError:
    return RunBusyError(
        f"run {run_id!r} is being driven by {holder}. Wait until it is done, or read the "
        "run with load(), which needs no lease."
    )


class MemoryJournal:
    """Logs in a dict. Lost when the process exits."""

    def __init__(self) -> None:
        self._runs: dict[str, list[Record]] = {}
        self._leased: set[str] = set()

    @contextlib.asynccontextmanager
    async def lease(self, run_id: str) -> AsyncIterator[None]:
        if run_id in self._leased:
            raise _busy(run_id, "another caller")
        self._leased.add(run_id)
        try:
            yield
        finally:
            self._leased.discard(run_id)

    async def load(self, run_id: str) -> list[Record]:
        return list(self._runs.get(run_id, ()))

    async def append(self, run_id: str, record: Record) -> None:
        records = self._runs.get(run_id, [])  # not setdefault: a refused append adds no run
        if _check_append(records, record, run_id):
            records.append(record)
            self._runs[run_id] = records

    def run_ids(self) -> list[str]:
        return list(self._runs)


@dataclass(slots=True)
class _Writer:
    """What a journal knows about a run it writes: the records in its file and the file's
    exact size. ``synced``: this journal has fsynced the file and its directory."""

    records: list[Record]
    size: int
    synced: bool = False


@dataclass(slots=True)
class _Slot:
    """One run's lock, and the run's writer state while this journal writes the run."""

    lock: threading.Lock = field(default_factory=threading.Lock)
    users: int = 0  # threads that hold ``lock`` or wait for it
    writer: _Writer | None = None


class JsonlJournal:
    """One JSON-lines file per run, ``fsync``-ed after every append.

    A run's file is ``<prefix>-<hash>.jsonl`` (see ``path``). Next to it, ``lease`` keeps
    ``<file>.lock``, and a repair keeps the bytes it cut off in ``<file>.torn``.

    ``load`` only reads. A crash in the middle of an append can leave the last line cut
    off: it has no newline yet, or it is not JSON at all (zeros where the data never
    reached the disk). That write was never acknowledged, so nothing acted on it, and
    ``load`` leaves it out. A bad line anywhere else is real corruption: ``LogError``.

    The first append to a run reads its file once. From then on the journal remembers the
    run's records and the file's exact size. A cut-off last line is moved to
    ``<file>.torn`` and cut from the log, so the next record starts on a clean line. Before
    each append the journal checks that the file still has the size it remembers. If not,
    another writer has been at it: ``LogError``, and nothing is written. If a write or its
    fsync fails, the journal takes back what it wrote, forgets what it knew and raises
    ``LogError``, so retrying the same append is safe. A finished run, and a run whose
    lease ends, is forgotten: memory does not grow with every run the process touches.

    All file work runs on the journal's own threads, never on asyncio's default executor,
    where hung sync tools could hold up an fsync. ``close()`` stops those threads.
    """

    def __init__(self, directory: str | os.PathLike[str], *, full_fsync: bool = False) -> None:
        """``full_fsync``: on macOS, plain ``fsync`` hands data to the drive but does not make
        the drive flush its own cache; ``F_FULLFSYNC`` does, at a few milliseconds per write.
        SQLite makes the same trade-off (``PRAGMA fullfsync``, off by default)."""
        self.directory = Path(directory)
        self.full_fsync = full_fsync
        self._guard = threading.Lock()  # for the three fields below; held only briefly
        self._executor: ThreadPoolExecutor | None = None
        self._slots: dict[str, _Slot] = {}
        self._leases: dict[str, int | None] = {}  # leased run -> its lock file, once locked

    def path(self, run_id: str) -> Path:
        """The file for a run: ``<prefix>-<hash>.jsonl``.

        ``hash`` is the first 16 hex digits of the SHA-256 of the exact id, so two ids never
        share a file: not on disks that ignore case (macOS, Windows), and not when one id
        spells another id's file name. ``prefix`` only helps a person find a run: the id in
        lower case, each character outside ``a-z 0-9 . _ -`` replaced by ``_``, cut to 48
        characters, without dots at either end, and ``run`` when nothing is left.
        """
        prefix = _NOT_IN_PREFIX.sub("_", run_id.lower())[:_PREFIX_CHARS].strip(".") or "run"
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
        """
        with self._guard:
            if run_id in self._leases:
                raise _busy(run_id, "another caller in this process")
            self._leases[run_id] = None
        try:
            await self._call(self._lock_run, run_id)
            yield
        finally:
            await self._call(self._unlock_run, run_id)

    async def load(self, run_id: str) -> list[Record]:
        """The run's records, in ``seq`` order, without a last line that was cut off.

        A read: it never changes a file, and anyone may call it at any time, with or
        without the lease, from this process or another one.
        """
        return await self._call(self._load, run_id)

    async def append(self, run_id: str, record: Record) -> None:
        await self._call(self._append, run_id, record)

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

    def _pool(self) -> ThreadPoolExecutor:
        with self._guard:
            if self._executor is None:  # first use, or the first use after close()
                self._executor = ThreadPoolExecutor(_WORKERS, thread_name_prefix="meshloop-journal")
            return self._executor

    async def _call(self, work: Callable[..., T], *args: object) -> T:
        """Run ``work`` on the journal's threads and wait until it has finished.

        A thread cannot be stopped. So a cancelled caller still waits for its work to end
        before ``CancelledError`` is raised: a cancelled append has then landed or been
        taken back, and a run resumed right after it reads a file that nobody is writing.
        Work that ``close()`` dropped before it started is run on new threads.
        """
        loop = asyncio.get_running_loop()
        cancelled = False
        while True:
            future = loop.run_in_executor(self._pool(), work, *args)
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

    # ---- the work, on the journal's threads -------------------------------------------

    def _load(self, run_id: str) -> list[Record]:
        path = self.path(run_id)
        with self._hold(run_id) as slot:
            writer = slot.writer
            if writer is not None and _size(path) == writer.size:
                return list(writer.records)  # the file is exactly as this journal left it
        return _parse(path, _read(path), run_id)[0]

    def _append(self, run_id: str, record: Record) -> None:
        line = _encode(record, run_id)
        path = self.path(run_id)
        with self._hold(run_id) as slot:
            # Taken out while it is used and put back only after a success: after any
            # failure the next append reads the file again instead of trusting it.
            writer, slot.writer = slot.writer, None
            try:
                if writer is None:
                    writer = self._open_writer(path, run_id)
                else:  # if someone else wrote, the rule below would judge by an old view
                    _check_size(path, _size(path), writer.size)
                if _check_append(writer.records, record, run_id):
                    self._write(path, writer, line)
                    writer.records.append(record)
                else:
                    self._confirm(path, writer)
            except OSError as exc:
                raise LogError(
                    f"run {run_id!r}: could not store seq {record.seq} in {path}: {exc}. "
                    "What was written has been taken back as far as possible, so the same "
                    "append can be retried once the cause is fixed."
                ) from exc
            if not isinstance(writer.records[-1].event, RunFinished):
                slot.writer = writer  # a finished run is never written again: forget it

    def _open_writer(self, path: Path, run_id: str) -> _Writer:
        """Read the run's file once, as its writer. A cut-off last line is copied to
        ``<file>.torn`` as evidence and cut from the log, so the next line starts clean."""
        data = _read(path)
        records, size = _parse(path, data, run_id)
        if size < len(data):
            self._repair(path, data, size)
        return _Writer(records, size)

    def _repair(self, path: Path, data: bytes, size: int) -> None:
        torn = path.with_name(path.name + ".torn")
        fd = os.open(torn, os.O_WRONLY | os.O_APPEND | os.O_CREAT | _FILE_FLAGS, 0o600)
        try:
            _write_all(fd, data[size:])
            self._sync(fd)
        finally:
            os.close(fd)
        self._sync_directory(self.directory)  # the copy, name and all, outlives the cut below
        fd = os.open(path, os.O_WRONLY | _FILE_FLAGS)
        try:
            _check_size(path, os.fstat(fd).st_size, len(data))  # grown: a live writer's line
            os.ftruncate(fd, size)
            self._sync(fd)
        finally:
            os.close(fd)

    def _write(self, path: Path, writer: _Writer, line: bytes) -> None:
        """Append one line after the end this journal knows, and make it durable."""
        if not writer.synced:
            self._make_directory()
        fd = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT | _FILE_FLAGS, 0o600)
        try:
            _check_size(path, os.fstat(fd).st_size, writer.size)
            try:
                _write_all(fd, line)
                self._sync(fd)
            except OSError:
                # After a failed fsync the cached pages cannot be trusted (PostgreSQL's
                # "fsyncgate"), so the fsync is never retried: the line is cut off, and the
                # next append reads the file again.
                with contextlib.suppress(OSError):
                    os.ftruncate(fd, writer.size)
                raise
        finally:
            os.close(fd)
        writer.size += len(line)
        if not writer.synced:  # a new file's name is durable once its directory is synced
            self._sync_directory(self.directory)
            writer.synced = True

    def _confirm(self, path: Path, writer: _Writer) -> None:
        """A retried write stores nothing. Before it says the record is stored, check the
        file is as this journal knows it, and make durable what it found there: the writer
        before it may have died between its write and its fsync."""
        fd = os.open(path, os.O_WRONLY | os.O_APPEND | _FILE_FLAGS)
        try:
            _check_size(path, os.fstat(fd).st_size, writer.size)
            if not writer.synced:
                self._sync(fd)
        finally:
            os.close(fd)
        if not writer.synced:
            self._sync_directory(self.directory)
            writer.synced = True

    def _lock_run(self, run_id: str) -> None:
        path = self._lock_path(run_id)
        self._make_directory()
        fd = os.open(path, os.O_RDWR | os.O_CREAT | _FILE_FLAGS, 0o600)
        try:
            if not _try_lock_file(fd):
                raise _busy(run_id, f"another process, which holds {path}")
        except BaseException:
            os.close(fd)
            raise
        with self._guard:
            self._leases[run_id] = fd
        self._forget(run_id)  # the holder starts from the file, not from older knowledge

    def _unlock_run(self, run_id: str) -> None:
        try:
            self._forget(run_id)  # waits for an append in flight: none outlives the lease
            with self._guard:
                fd = self._leases[run_id]
            if fd is not None:
                with contextlib.suppress(OSError):  # closing the file drops the lock anyway
                    _unlock_file(fd)
                os.close(fd)
        finally:
            with self._guard:
                del self._leases[run_id]

    def _forget(self, run_id: str) -> None:
        with self._hold(run_id) as slot:
            slot.writer = None

    # ---- files --------------------------------------------------------------------------

    def _lock_path(self, run_id: str) -> Path:
        path = self.path(run_id)
        return path.with_name(path.name + ".lock")

    def _make_directory(self) -> None:
        """Create the journal's directory if needed. A new directory survives a power cut
        only once the directory that holds it is synced, so each one created here is."""
        if self.directory.is_dir():
            return
        missing = [p for p in (self.directory, *self.directory.parents) if not p.exists()]
        self.directory.mkdir(parents=True, exist_ok=True)
        for created in reversed(missing):
            self._sync_directory(created.parent)

    def _sync_directory(self, directory: Path) -> None:
        """fsync a directory, so the names in it survive a power cut. Best effort, as in
        SQLite: some platforms (Windows) cannot open a directory, some file systems cannot
        sync one, and the file's own data is already synced."""
        try:
            fd = os.open(directory, os.O_RDONLY | getattr(os, "O_CLOEXEC", 0))
        except OSError:
            return
        try:
            with contextlib.suppress(OSError):
                self._sync(fd)
        finally:
            os.close(fd)

    def _sync(self, fd: int) -> None:
        if self.full_fsync and fcntl is not None and hasattr(fcntl, "F_FULLFSYNC"):
            fcntl.fcntl(fd, fcntl.F_FULLFSYNC)
        else:
            os.fsync(fd)


def _encode(record: Record, run_id: str) -> bytes:
    """One record as one line of UTF-8 JSON, its newline included."""
    try:
        return (dump_record(record) + "\n").encode()
    except (PydanticSerializationError, UnicodeEncodeError) as exc:
        raise LogError(
            f"run {run_id!r}: seq {record.seq} ({record.event.type}) holds text that UTF-8 "
            f"cannot encode, such as a lone surrogate: {exc}. Nothing was written. Clean "
            "the text where it enters (meshloop.types.clean_text) before it is logged."
        ) from exc


def _parse(path: Path, data: bytes, run_id: str) -> tuple[list[Record], int]:
    """The complete records in ``data``, and how many bytes they take.

    The last line is left out when it was never acknowledged: it has no newline yet, or it
    is not JSON at all. A bad line anywhere before it is damage to an acknowledged record.
    """
    *lines, tail = data.split(b"\n")
    records: list[Record] = []
    size = 0
    for number, line in enumerate(lines, start=1):
        try:
            record = load_record(line.decode())
        except (LogError, ValueError, RecursionError) as exc:  # a UnicodeDecodeError too
            if number == len(lines) and not tail and _cut_off(line):
                break
            raise LogError(f"{path}: line {number} is corrupt: {exc}") from None
        if record.seq != len(records):
            raise LogError(f"{path}: line {number} has seq {record.seq}, expected {len(records)}")
        records.append(record)
        size += len(line) + 1
    first = records[0].event if records else None
    if isinstance(first, RunStarted) and first.run_id != run_id:
        raise LogError(
            f"{path}: line 1 starts run {first.run_id!r}, not {run_id!r}. The file was "
            "copied or renamed from another run's log; open it with the id it was written for."
        )
    return records, size


def _cut_off(line: bytes) -> bool:
    """True when ``line`` is not JSON at all, as a write cut off by a crash leaves it. A line
    that is JSON was written whole, even when this version cannot read it, so it is never
    left out: that would hide a record that a newer writer acknowledged."""
    try:
        json.loads(line.decode())
    except ValueError:  # not UTF-8, or not JSON
        return True
    except RecursionError:  # JSON, only nested too deeply to read
        return False
    return False


def _read(path: Path) -> bytes:
    """The file's bytes, or none for a run that was never written."""
    try:
        fd = os.open(path, os.O_RDONLY | _FILE_FLAGS)
    except FileNotFoundError:
        return b""
    with os.fdopen(fd, "rb") as file:
        return file.read()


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


def _write_all(fd: int, data: bytes) -> None:
    view = memoryview(data)
    while view:  # os.write may write less than asked; loop until every byte is out
        view = view[os.write(fd, view) :]


def _try_lock_file(fd: int) -> bool:
    """Lock a lock file without waiting. False when another holder has it."""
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


def _unlock_file(fd: int) -> None:
    if sys.platform == "win32":
        os.lseek(fd, 0, os.SEEK_SET)  # msvcrt unlocks the bytes at the current position
        msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
    elif fcntl is not None:
        fcntl.flock(fd, fcntl.LOCK_UN)
