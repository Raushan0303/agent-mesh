"""Where an eval keeps what it must never pay for twice: its runs, and what each trial is.

A store has two parts. Its ``journal`` holds the logs of every run the eval makes, the
agent's and the judges', under ids derived from the suite, the case and the trial. Its
trial records hold, for each trial, a ``TrialRecord``: which case and which agent the trial
measures, which attempt it is on, and the result of that attempt once it has one,
including checks of the outside world that no log could answer again later.

* ``MemoryStore`` keeps both in memory: one process, nothing to resume.
* ``DirectoryStore(path)`` keeps the runs in ``path/runs`` (a ``JsonlJournal``, synced after
  every event) and one JSON file per trial in ``path/trials``. A record is replaced
  atomically: a crash leaves the old file or the new one, never part of either. Both are
  synced the way ``JsonlJournal`` syncs by default: on macOS that includes the drive's own
  cache (``F_FULLFSYNC``), so a power cut cannot take back a write it acknowledged.

A record is written before a trial's first run, and again whenever the trial moves on to a
new attempt and when an attempt ends. So a run in the store always has a record that says
what it measures, even when it was cut off: a later eval of a changed case or agent finds
out before it continues anything. An ``error`` is kept in its record as a note (it tells a
later eval which attempts ended without a result) but is never reused as a result.

A store holds one version of a suite. ``lock(suite)`` stops a second eval of the same suite
on the same store, in this process or another, with ``RunBusyError``. Records are read
strictly: a file that is not a record, a record from another version, or a record that
names another trial (a copied or renamed file) raises ``LogError``, and nothing is guessed.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
from collections.abc import AsyncIterator
from contextlib import AbstractAsyncContextManager
from pathlib import Path
from typing import Annotated, Protocol, runtime_checkable

from pydantic import Field, ValidationError, model_validator

from ..errors import ConfigError, LogError, RunBusyError
from ..journal import Journal, JsonlJournal, MemoryJournal
from ..types import Frozen
from ._util import Worker, check_id, read_file, write_atomically
from .report import TrialResult

RECORD_VERSION = 1

Count = Annotated[int, Field(ge=0)]


class TrialRecord(Frozen):
    """What a store knows about one trial.

    ``case_key`` and ``agent_key`` say what the trial measures: the case's input and
    settings, and the agent's configuration (see ``runner.agent_key``). ``attempt`` is the
    attempt the trial is on (``eval/<suite>/<case>/<trial>/restart-<attempt>``, the first
    without the suffix), and ``inconclusive`` the attempts that ended without a result (a
    failed model call, a side effect whose outcome is unknown, or an error whose world was
    lost). ``result`` is the current attempt's result, None until it has one. ``named_runs`` are
    the runs that tools of the trial's agents started under an id of their choice
    (``arun(run_id=..., parent=ctx)``), of every attempt: no other log need name them, and they
    are part of what the trial costs.
    """

    case: str
    trial: Count
    case_key: str
    agent_key: str
    attempt: Count = 0
    inconclusive: tuple[Count, ...] = ()
    named_runs: tuple[str, ...] = ()
    result: TrialResult | None = None

    @model_validator(mode="after")
    def _consistent(self) -> TrialRecord:
        if len(set(self.inconclusive)) != len(self.inconclusive) or any(
            n > self.attempt for n in self.inconclusive
        ):
            raise ValueError("inconclusive must name distinct attempts, none after the current")
        result = self.result
        if result is not None and (result.case, result.trial, result.attempt, result.case_key) != (
            self.case,
            self.trial,
            self.attempt,
            self.case_key,
        ):
            raise ValueError("the result is not of this trial's current attempt")
        return self


@runtime_checkable
class TrialStore(Protocol):
    """What an eval needs from a store. See ``MemoryStore`` and ``DirectoryStore``."""

    @property
    def journal(self) -> Journal:
        """Where every run of the eval is logged."""
        ...

    async def get(self, suite: str, case: str, trial: int) -> TrialRecord | None:
        """The trial's record, or None."""
        ...

    async def put(self, suite: str, record: TrialRecord) -> None:
        """Store a trial's record, durably, replacing the one before."""
        ...

    def lock(self, suite: str) -> AbstractAsyncContextManager[None]:
        """Hold the suite until the block ends. ``RunBusyError`` at once if another eval
        holds it."""
        ...


class _Record(Frozen):
    """How a trial record is stored."""

    v: int = RECORD_VERSION
    suite: str
    record: TrialRecord


class MemoryStore:
    """Runs and trial records in memory. Lost when the process ends."""

    def __init__(self, journal: Journal | None = None) -> None:
        self.journal: Journal = journal if journal is not None else MemoryJournal()
        self._trials: dict[tuple[str, str, int], TrialRecord] = {}
        self._locked: set[str] = set()

    async def get(self, suite: str, case: str, trial: int) -> TrialRecord | None:
        return self._trials.get((suite, case, trial))

    async def put(self, suite: str, record: TrialRecord) -> None:
        self._trials[(suite, record.case, record.trial)] = record

    @contextlib.asynccontextmanager
    async def lock(self, suite: str) -> AsyncIterator[None]:
        if suite in self._locked:
            raise RunBusyError(f"suite {suite!r} is already running on this store")
        self._locked.add(suite)
        try:
            yield
        finally:
            self._locked.discard(suite)


class DirectoryStore:
    """Runs in ``<directory>/runs``, trial records in ``<directory>/trials``."""

    def __init__(
        self, directory: str | os.PathLike[str], *, full_fsync: bool | None = None
    ) -> None:
        """``full_fsync``: whether every write also makes the drive flush its own cache, on
        macOS (``F_FULLFSYNC``; see ``JsonlJournal``), for the runs and the trial records
        alike. None, the default, keeps ``JsonlJournal``'s own default: True on macOS, False
        elsewhere. False is faster, where losing the last writes to a power cut is
        acceptable."""
        self.directory = Path(directory)
        if self.directory.exists() and not self.directory.is_dir():
            raise ConfigError(f"the eval store {self.directory} is a file, not a directory")
        runs = self.directory / "runs"
        if full_fsync is None:  # nothing passed on: the journal's default holds
            self.journal: JsonlJournal = JsonlJournal(runs)
        else:
            self.journal = JsonlJournal(runs, full_fsync=full_fsync)
        self.full_fsync: bool = self.journal.full_fsync  # the records follow the runs
        self._trials = self.directory / "trials"
        self._worker = Worker("meshloop-evals")

    def path(self, suite: str, case: str, trial: int) -> Path:
        """The file of one trial: ``trials/t-<suite>-<case>-<trial>-<hash>.json``.

        The hash is the first 16 hex digits of the SHA-256 of the exact ``[suite, case,
        trial]``, so two trials never share a file, not even on a disk that ignores case.
        """
        check_id("suite name", suite)
        check_id("case id", case)
        if isinstance(trial, bool) or not isinstance(trial, int) or trial < 0:
            raise ConfigError(f"a trial number is a whole number of 0 or more, not {trial!r}")
        key = hashlib.sha256(json.dumps([suite, case, trial]).encode()).hexdigest()[:16]
        return self._trials / f"t-{suite}-{case}-{trial}-{key}.json"

    async def get(self, suite: str, case: str, trial: int) -> TrialRecord | None:
        return await self._worker.call(self._get, suite, case, trial)

    async def put(self, suite: str, record: TrialRecord) -> None:
        path = self.path(suite, record.case, record.trial)
        # Without runs to name, the file is the one that a meshloop from before them reads.
        unset = None if record.named_runs else {"record": {"named_runs"}}
        file = _Record(suite=suite, record=record)
        data = file.model_dump_json(indent=1, exclude=unset).encode()
        await self._worker.call(self._put, path, data)

    @contextlib.asynccontextmanager
    async def lock(self, suite: str) -> AsyncIterator[None]:
        """A lease on a run id of its own in the store's journal: a lock file that the
        operating system releases when the process ends, even after ``kill -9``."""
        check_id("suite name", suite)
        async with contextlib.AsyncExitStack() as stack:
            try:
                await stack.enter_async_context(self.journal.lease(f"meshloop/eval-lock/{suite}"))
            except RunBusyError:
                raise RunBusyError(
                    f"suite {suite!r} is already running on the store in {self.directory}, "
                    "in this process or another. Wait for it, or use another store."
                ) from None
            yield

    def close(self) -> None:
        """Stop the store's threads. It starts new ones if it is used again."""
        self._worker.close()
        self.journal.close()

    # ---- on the store's thread ---------------------------------------------------------

    def _get(self, suite: str, case: str, trial: int) -> TrialRecord | None:
        path = self.path(suite, case, trial)
        try:
            data = read_file(path)
        except OSError as exc:
            raise LogError(f"cannot read the trial record {path}: {exc}") from exc
        if data is None:
            return None
        stored = _parse(path, data)
        named = (stored.suite, stored.record.case, stored.record.trial)
        if named != (suite, case, trial):
            raise LogError(
                f"{path} holds trial {named[2]} of case {named[1]!r} in suite {named[0]!r}, "
                f"not trial {trial} of {case!r} in {suite!r}: it was copied or renamed"
            )
        return stored.record

    def _put(self, path: Path, data: bytes) -> None:
        try:
            write_atomically(path, data, full_fsync=self.full_fsync)
        except OSError as exc:
            raise LogError(f"could not store the trial record {path}: {exc}") from exc


def _parse(path: Path, data: bytes) -> _Record:
    try:
        raw = json.loads(data)
    except (ValueError, RecursionError) as exc:
        raise LogError(f"{path} is not a trial record (not JSON: {exc})") from None
    version = raw.get("v") if isinstance(raw, dict) else None
    if type(version) is not int or version != RECORD_VERSION:  # True == 1, so check the type
        raise LogError(
            f"{path} has record version {version!r}; this meshloop reads version "
            f"{RECORD_VERSION}. A newer meshloop wrote it, or it is not a trial record."
        )
    try:
        return _Record.model_validate(raw)
    except ValidationError as exc:
        raise LogError(f"{path} does not match record version {RECORD_VERSION}: {exc}") from None


def as_store(store: TrialStore | str | os.PathLike[str] | None) -> tuple[TrialStore, bool]:
    """The store to use, and whether the caller made it (and so must close it)."""
    if store is None:
        return MemoryStore(), True
    if isinstance(store, str | os.PathLike):
        return DirectoryStore(store), True
    if not isinstance(store, TrialStore):
        raise ConfigError(
            f"store= takes a directory, a MemoryStore or a DirectoryStore, not {type(store).__name__}"
        )
    return store, False
