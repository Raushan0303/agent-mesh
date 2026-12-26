"""``meshloop.journal_kit``: the rules of a journal, as checks a product runs on its own.

Two things are tested. meshloop's own journals keep every rule (PostgresJournal's run is in
test_journal_postgres.py). And each check fails for a journal that breaks its rule: a kit that
says "kept" to everything would be worse than none.
"""

from __future__ import annotations

import asyncio
import contextlib
import typing
from collections.abc import AsyncIterator, Callable
from pathlib import Path

import pytest

from meshloop import JsonlJournal, MemoryJournal
from meshloop.errors import LogError
from meshloop.events import Event, Record, RunStarted, dump_record, load_record
from meshloop.journal import Journal, _open_runs, check_append
from meshloop.journal_kit import CHECKS, JournalKitError, _sample, check_journal
from meshloop.journal_sqlite import SqliteJournal

pytestmark = pytest.mark.asyncio

BY_NAME = {check.name: check for check in CHECKS}


class MyJournal:
    """What a product writes: a store of its own (here a dict of text), and the write rule."""

    store: typing.ClassVar[dict[str, list[str]]] = {}

    async def load(self, run_id: str) -> list[Record]:
        return [load_record(line) for line in self.store.get(run_id, [])]

    async def append(self, run_id: str, record: Record) -> None:
        if check_append(await self.load(run_id), record, run_id):
            self.store.setdefault(run_id, []).append(dump_record(record))


async def test_a_journal_of_your_own_passes_with_only_load_and_append():
    """The optional methods it lacks are reported, not demanded."""
    found = await check_journal(MyJournal)
    optional = {"lease", "load-after", "unfinished"}
    assert {name for name, result in found.items() if result == "not offered"} == optional
    assert {name for name, result in found.items() if result == "kept"} == set(BY_NAME) - optional


@pytest.mark.parametrize("check", CHECKS, ids=lambda check: check.name)
@pytest.mark.parametrize("kind", ["memory", "jsonl", "sqlite"])
async def test_every_journal_of_meshloop_keeps_every_rule(kind, check, tmp_path):
    """Each call opens another journal on the same store, as another worker would."""
    opened: list[SqliteJournal] = []
    memory = MemoryJournal()

    def open_journal() -> Journal:
        if kind == "memory":
            return memory  # its store is the object itself
        if kind == "jsonl":
            return JsonlJournal(tmp_path, full_fsync=False)
        opened.append(SqliteJournal(tmp_path / "runs.db", full_fsync=False))
        return opened[-1]

    # Only SQLite and Postgres have a load_after: the others hold or read the whole log anyway.
    assert check.offered(open_journal) or check.name == "load-after"
    await check.run(open_journal)
    for journal in opened:
        await journal.aclose()


async def test_the_sample_holds_every_kind_of_event():
    """A new event type that the kit does not write is one that no custom journal is tried on."""
    union = typing.get_args(typing.get_args(Event)[0])
    assert {type(record.event) for record in _sample("r")} == set(union)


# ---- journals that break one rule -----------------------------------------------------------


class Broken(MemoryJournal):
    """Each subclass breaks one rule. ``put`` stores with no rule at all."""

    def put(self, run_id: str, record: Record) -> None:
        self._runs.setdefault(run_id, []).append(record)


class GivesItsOwnList(Broken):
    async def load(self, run_id: str) -> list[Record]:
        return self._runs.get(run_id, [])


class StoresARetryTwice(Broken):
    async def append(self, run_id: str, record: Record) -> None:
        check_append(self._runs.get(run_id, []), record, run_id)
        self.put(run_id, record)


class RefusesALaterRetry(Broken):
    async def append(self, run_id: str, record: Record) -> None:
        stored = self._runs.get(run_id, [])
        if 0 <= record.seq < len(stored) and stored[record.seq] != record:  # ``at`` as well
            raise LogError("taken")
        await super().append(run_id, record)


class KeepsTheFirstQuietly(Broken):
    async def append(self, run_id: str, record: Record) -> None:
        if not 0 <= record.seq < len(self._runs.get(run_id, [])):
            await super().append(run_id, record)


class AcceptsAGap(Broken):
    async def append(self, run_id: str, record: Record) -> None:
        if record.seq > len(self._runs.get(run_id, [])):
            self.put(run_id, record)
        else:
            await super().append(run_id, record)


class AcceptsAnotherRunsStart(Broken):
    async def append(self, run_id: str, record: Record) -> None:
        if isinstance(record.event, RunStarted) and record.event.run_id != run_id:
            self.put(run_id, record)
        else:
            await super().append(run_id, record)


class AcceptsAnyVersion(Broken):
    async def append(self, run_id: str, record: Record) -> None:
        if record.v != 1:
            self.put(run_id, record)
        else:
            await super().append(run_id, record)


class ReplacesWhatItCannotEncode(Broken):
    async def append(self, run_id: str, record: Record) -> None:
        output = getattr(record.event, "output", "")
        with contextlib.suppress(AttributeError):
            safe = output.encode("utf-8", "replace").decode()
            if safe != output:
                event = record.event.model_copy(update={"output": safe})
                record = record.model_copy(update={"event": event})
        await super().append(run_id, record)


class IgnoresCase(Broken):
    async def load(self, run_id: str) -> list[Record]:
        return self._runs.get(run_id.lower(), [])[:]

    async def append(self, run_id: str, record: Record) -> None:
        if record.seq == 0 and run_id != run_id.lower():
            self._runs[run_id.lower()] = [record]  # as a file system without case would
        else:
            await super().append(run_id, record)


class ChecksThenStores(Broken):
    async def append(self, run_id: str, record: Record) -> None:
        new = check_append(self._runs.get(run_id, []), record, run_id)
        await asyncio.sleep(0.01)  # another writer comes between the check and the write
        if new:
            self.put(run_id, record)


class LosesACancelledWrite(Broken):
    def __init__(self) -> None:
        super().__init__()
        self.half: set[tuple[str, int]] = set()

    async def append(self, run_id: str, record: Record) -> None:
        if (run_id, record.seq) in self.half:
            return  # it takes the cut-off write for one that landed
        self.half.add((run_id, record.seq))
        await asyncio.sleep(0)
        self.half.discard((run_id, record.seq))
        await super().append(run_id, record)


class LosesThePause(Broken):
    async def load(self, run_id: str) -> list[Record]:
        records = await super().load(run_id)
        return [r for r in records if r.event.type != "approval_requested"]


class LetsEveryoneDrive(Broken):
    @contextlib.asynccontextmanager
    async def lease(self, run_id: str) -> AsyncIterator[None]:
        yield


class NeverFreesAFailedRun(Broken):
    @contextlib.asynccontextmanager
    async def lease(self, run_id: str) -> AsyncIterator[None]:
        lease = super().lease(run_id)
        await lease.__aenter__()
        yield  # an exception in the block skips the release
        await lease.__aexit__(None, None, None)


class ReadsFromTheSeqItself(Broken):
    async def load_after(self, run_id: str, after_seq: int) -> list[Record]:
        return [record for record in await self.load(run_id) if record.seq >= after_seq]


class ListsWaitingRuns(Broken):
    async def unfinished(self, limit: int | None = None, *, paused: bool = False) -> list[str]:
        return await super().unfinished(limit, paused=True)


class ListsThemInAnyOrder(Broken):
    async def unfinished(self, limit: int | None = None, *, paused: bool = False) -> list[str]:
        last = [(run_id, records[-1].event) for run_id, records in self._runs.items()]
        return _open_runs(last, None, paused)[::-1][:limit]


BROKEN: list[tuple[str, Callable[[], Journal]]] = [
    ("reads-back", GivesItsOwnList),
    ("repeat", StoresARetryTwice),
    ("repeat", RefusesALaterRetry),
    ("conflict", KeepsTheFirstQuietly),
    ("gap", AcceptsAGap),
    ("names-its-run", AcceptsAnotherRunsStart),
    ("version", AcceptsAnyVersion),
    ("exact", ReplacesWhatItCannotEncode),
    ("runs-apart", IgnoresCase),
    ("one-winner", ChecksThenStores),
    ("cancelled", LosesACancelledWrite),
    ("agent", LosesThePause),
    ("lease", LetsEveryoneDrive),
    ("lease", NeverFreesAFailedRun),
    ("load-after", ReadsFromTheSeqItself),
    ("unfinished", ListsWaitingRuns),
    ("unfinished", ListsThemInAnyOrder),
]


@pytest.mark.parametrize(
    ("name", "broken"), BROKEN, ids=[f"{name}-{broken.__name__}" for name, broken in BROKEN]
)
async def test_a_journal_that_breaks_a_rule_is_told_which(name, broken):
    journal = broken()
    with pytest.raises(JournalKitError) as caught:
        await check_journal(lambda: journal)
    assert f"\n{name}: {BY_NAME[name].rule}" in str(caught.value)


async def test_every_check_has_a_journal_that_fails_it():
    assert {name for name, _ in BROKEN} == set(BY_NAME)


async def test_a_journal_that_hangs_fails_the_check(monkeypatch):
    class Hangs(MemoryJournal):
        async def load(self, run_id: str) -> list[Record]:
            await asyncio.sleep(3600)
            return []

    monkeypatch.setattr("meshloop.journal_kit.DEADLINE_S", 0.05)
    with pytest.raises(TimeoutError):
        await BY_NAME["reads-back"].run(Hangs)


async def test_two_journals_that_share_nothing_are_told_so(tmp_path):
    """The usual mistake with the kit: a new, empty store on each call."""
    made: list[Path] = []

    def another_store() -> Journal:
        made.append(tmp_path / str(len(made)))
        return JsonlJournal(made[-1], full_fsync=False)

    with pytest.raises(JournalKitError, match="reads-back"):
        await check_journal(another_store)
