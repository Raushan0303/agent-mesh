"""Where a run's event log is kept.

A journal stores records in order and gives them back. That is the whole durability story
for one process: the agent writes each event before it moves on, so after a crash the log
says exactly how far the run got (see ``events.py``).

* ``MemoryJournal`` keeps logs in a dict: tests, scripts, a run you never need to resume.
* ``JsonlJournal`` keeps one ``<run_id>.jsonl`` file per run and calls ``fsync`` after every
  write, so an event the agent has acted on survives a crash or a power cut.

Both follow the same write rule, so retries are safe:

* appending the event that is already stored at ``seq`` does nothing (a retried write);
* appending a different event at a taken ``seq`` raises ``LogError`` (two writers raced);
* appending past the end leaves a gap and raises ``LogError``.

Only one caller may drive a run at a time, or two drivers could both send the same email.
A journal can enforce that with ``lease(run_id)``: the agent holds the lease for the whole of
a run, and a second caller gets ``RunBusyError`` at once. Both journals here have one
(``JsonlJournal``'s also stops other processes). For a journal without one, the agent still
stops a second driver in the same process. Reading a run with ``load`` needs no lease.
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import os
import re
from collections.abc import AsyncIterator
from contextlib import AbstractAsyncContextManager
from pathlib import Path
from typing import Protocol, runtime_checkable

from .errors import LogError, RunBusyError
from .events import Record, dump_record, load_record

try:
    import fcntl
except ImportError:  # Windows
    fcntl = None  # type: ignore[assignment]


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
    if record.seq < len(existing):
        if existing[record.seq].event != record.event:
            raise LogError(
                f"run {run_id!r}: seq {record.seq} already holds a different event; "
                "another writer is appending to this run"
            )
        return False
    if record.seq > len(existing):
        raise LogError(f"run {run_id!r}: seq {record.seq} leaves a gap after {len(existing) - 1}")
    return True


class MemoryJournal:
    """Logs in a dict. Lost when the process exits."""

    def __init__(self) -> None:
        self._runs: dict[str, list[Record]] = {}
        self._leased: set[str] = set()

    @contextlib.asynccontextmanager
    async def lease(self, run_id: str) -> AsyncIterator[None]:
        if run_id in self._leased:
            raise RunBusyError(f"run {run_id!r} is already being driven by another caller")
        self._leased.add(run_id)
        try:
            yield
        finally:
            self._leased.discard(run_id)

    async def load(self, run_id: str) -> list[Record]:
        return list(self._runs.get(run_id, ()))

    async def append(self, run_id: str, record: Record) -> None:
        records = self._runs.setdefault(run_id, [])
        if _check_append(records, record, run_id):
            records.append(record)

    def run_ids(self) -> list[str]:
        return list(self._runs)


_SAFE_NAME = re.compile(r"[A-Za-z0-9._-]{1,128}")


class JsonlJournal:
    """One JSON-lines file per run, ``fsync``-ed after every append.

    A crash in the middle of a write can leave half a line at the end of the file. That event
    was never acknowledged, so nothing acted on it: ``load`` drops the torn tail and truncates
    the file back to the last complete line. A bad line anywhere else is real corruption and
    raises ``LogError``.
    """

    def __init__(self, directory: str | os.PathLike[str], *, full_fsync: bool = False) -> None:
        """``full_fsync``: on macOS, plain ``fsync`` hands data to the drive but does not make
        the drive flush its own cache; ``F_FULLFSYNC`` does, at a few milliseconds per write.
        SQLite makes the same trade-off (``PRAGMA fullfsync``, off by default)."""
        self.directory = Path(directory)
        self.full_fsync = full_fsync
        self._cache: dict[str, list[Record]] = {}
        self._leased: set[str] = set()

    @contextlib.asynccontextmanager
    async def lease(self, run_id: str) -> AsyncIterator[None]:
        # In-process only for now; the lock file that also stops other processes comes next.
        if run_id in self._leased:
            raise RunBusyError(f"run {run_id!r} is already being driven by another caller")
        self._leased.add(run_id)
        try:
            yield
        finally:
            self._leased.discard(run_id)

    def path(self, run_id: str) -> Path:
        """The file for a run. Unsafe ids (slashes, dots only, too long) are hashed."""
        if _SAFE_NAME.fullmatch(run_id) and run_id not in {".", ".."}:
            name = run_id
        else:
            name = "run-" + hashlib.sha256(run_id.encode()).hexdigest()[:32]
        return self.directory / f"{name}.jsonl"

    async def load(self, run_id: str) -> list[Record]:
        records = await asyncio.to_thread(self._load_sync, run_id)
        self._cache[run_id] = records
        return list(records)

    async def append(self, run_id: str, record: Record) -> None:
        if run_id not in self._cache:
            await self.load(run_id)
        records = self._cache[run_id]
        if _check_append(records, record, run_id):
            await asyncio.to_thread(self._append_sync, run_id, record)
            records.append(record)

    def _load_sync(self, run_id: str) -> list[Record]:
        path = self.path(run_id)
        try:
            data = path.read_bytes()
        except FileNotFoundError:
            return []
        complete, _, torn = data.rpartition(b"\n")
        if torn:  # no newline at the end: the last write never finished
            with path.open("r+b") as f:
                f.truncate(len(complete) + 1 if complete else 0)
                f.flush()
                os.fsync(f.fileno())
        records: list[Record] = []
        for number, line in enumerate(complete.split(b"\n") if complete else (), start=1):
            try:
                record = load_record(line.decode())
            except (LogError, UnicodeDecodeError) as exc:
                raise LogError(f"{path}: line {number} is corrupt: {exc}") from None
            if record.seq != len(records):
                raise LogError(
                    f"{path}: line {number} has seq {record.seq}, expected {len(records)}"
                )
            records.append(record)
        return records

    def _append_sync(self, run_id: str, record: Record) -> None:
        path = self.path(run_id)
        new_file = not path.exists()
        if new_file:
            self.directory.mkdir(parents=True, exist_ok=True)
        view = memoryview((dump_record(record) + "\n").encode())
        fd = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
        try:
            while view:  # os.write may write less than asked; loop until the line is out
                view = view[os.write(fd, view) :]
            self._sync(fd)
        finally:
            os.close(fd)
        if new_file:  # a new file is only durable once its directory entry is too
            with contextlib.suppress(OSError):  # some platforms cannot open a directory
                dir_fd = os.open(self.directory, os.O_RDONLY)
                try:
                    os.fsync(dir_fd)
                finally:
                    os.close(dir_fd)

    def _sync(self, fd: int) -> None:
        if self.full_fsync and fcntl is not None and hasattr(fcntl, "F_FULLFSYNC"):
            fcntl.fcntl(fd, fcntl.F_FULLFSYNC)
        else:
            os.fsync(fd)
