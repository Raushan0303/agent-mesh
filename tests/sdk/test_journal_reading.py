"""The parts of a journal that read across a log or across runs: ``read_after`` (what a consumer
missed), ``unfinished`` (which runs are open) and ``check_append`` (the write rule, for a
journal of your own).

Every test that takes ``open_journal`` runs on MemoryJournal, JsonlJournal and SqliteJournal
here, and on PostgresJournal in test_journal_postgres.py.
"""

from __future__ import annotations

import json
import logging
import sqlite3
from collections.abc import Callable
from pathlib import Path

import pytest

from meshloop import JsonlJournal, MemoryJournal, StopReason
from meshloop.errors import LogError, StorageError
from meshloop.events import (
    CancelRequested,
    Event,
    ModelRequested,
    Record,
    RunFinished,
    RunStarted,
    ToolFinished,
    load_record,
)
from meshloop.journal import Journal, check_append, read_after
from meshloop.journal_sqlite import SqliteJournal

pytestmark = pytest.mark.asyncio

DATA = Path(__file__).parent / "data"
OpenJournal = Callable[[], Journal]


@pytest.fixture(params=["memory", "jsonl", "sqlite"])
def open_journal(request, tmp_path) -> OpenJournal:
    """Opens the test's store, each time as another worker would."""
    if request.param == "memory":
        memory = MemoryJournal()
        return lambda: memory
    if request.param == "jsonl":
        return lambda: JsonlJournal(tmp_path / "runs")
    return lambda: SqliteJournal(tmp_path / "runs.db")


def log_of(run_id: str, *events: Event) -> list[Record]:
    started = RunStarted(run_id=run_id, input="go", model="m", fingerprint="f")
    return [Record(seq=seq, event=event) for seq, event in enumerate([started, *events])]


async def write(journal: Journal, run_id: str, *events: Event) -> list[Record]:
    records = log_of(run_id, *events)
    for record in records:
        await journal.append(run_id, record)
    return records


ASKED = ModelRequested(turn=1, reserved_usd=None, attempt_id="a1")
ENDED = RunFinished(stop_reason=StopReason.ANSWER, answer="done")


# ---- read_after -----------------------------------------------------------------------------


async def test_read_after_gives_the_records_a_consumer_has_not_seen(open_journal):
    """``on_event`` shows an event at most once, so a consumer that was down catches up from
    the last seq it handled."""
    records = await write(open_journal(), "run-1", ASKED, CancelRequested(), ENDED)
    await write(open_journal(), "run-2", ASKED)
    for seen, missed in ((None, 4), (-1, 4), (0, 3), (2, 1), (3, 0), (99, 0), (2**80, 0)):
        after = await read_after(open_journal(), "run-1", seen)
        assert after == records[4 - missed :], seen
    assert await read_after(open_journal(), "run-1") == records
    assert await read_after(open_journal(), "nobody", 3) == []


@pytest.mark.parametrize(
    ("after_seq", "error"),
    [(-2, ValueError), (True, TypeError), (1.0, TypeError), ("1", TypeError)],
)
async def test_read_after_refuses_a_place_that_is_not_one(after_seq, error):
    with pytest.raises(error, match="after_seq"):
        await read_after(MemoryJournal(), "run-1", after_seq)


@pytest.mark.parametrize("offers_load_after", [True, False])
async def test_read_after_never_hands_out_a_log_with_a_hole(offers_load_after):
    """A consumer keeps the last seq it saw, so a record that was left out would never be seen."""

    class Holed(MemoryJournal):
        async def load(self, run_id: str) -> list[Record]:
            return [r for r in await super().load(run_id) if r.seq != 1]

    if offers_load_after:

        async def load_after(self, run_id: str, after_seq: int) -> list[Record]:
            return [r for r in await self.load(run_id) if r.seq > after_seq]

        Holed.load_after = load_after
    journal = Holed()
    records = await write(journal, "run-1", ASKED, ENDED)
    with pytest.raises(LogError, match="seq 2 where seq 1 belongs"):
        await read_after(journal, "run-1", 0)
    assert await read_after(journal, "run-1", 1) == records[2:]


async def test_sqlite_reads_only_the_records_that_were_asked_for(tmp_path):
    """A long run is read once, not once per poll: damage before the place does not matter."""
    journal = SqliteJournal(tmp_path / "runs.db")
    records = await write(journal, "run-1", ASKED, CancelRequested(), ENDED)
    edit(tmp_path / "runs.db", "UPDATE records SET event_json = 'x' WHERE seq = 0")
    assert await read_after(journal, "run-1", 1) == records[2:]
    with pytest.raises(LogError):
        await read_after(journal, "run-1")


# ---- check_append ---------------------------------------------------------------------------


async def test_check_append_is_the_write_rule_for_a_journal_of_your_own():
    """True: store it. False: a retry, store nothing. LogError: never store it."""
    records = log_of("run-1", ASKED)
    assert check_append([], records[0], "run-1") is True
    assert check_append(records[:1], records[1], "run-1") is True
    assert check_append(records, records[1], "run-1") is False
    assert check_append(records, records[1].model_copy(update={"at": 1.0}), "run-1") is False
    for refused, run_id in (
        (Record(seq=1, event=CancelRequested()), "run-1"),  # another event there
        (Record(seq=3, event=ENDED), "run-1"),  # a gap
        (Record(seq=-1, event=ENDED), "run-1"),
        (records[1].model_copy(update={"v": 2}), "run-1"),
    ):
        with pytest.raises(LogError):
            check_append(records, refused, run_id)
    with pytest.raises(LogError, match="names run 'run-1'"):
        check_append([], records[0], "run-2")


# ---- unfinished -----------------------------------------------------------------------------


def golden_records(path: Path) -> list[Record]:
    """A JSON lines log's records, without the checksums, which belong to the line."""
    records = []
    for line in path.read_text("utf-8").splitlines():
        stored = json.loads(line)
        stored.pop("crc", None)
        records.append(load_record(json.dumps(stored)))
    return records


async def test_unfinished_agrees_with_every_golden_log(open_journal):
    """One of each way a run can stand: ended for each reason, waiting for a person, left open
    by a provider that was down. Only the last is a run to continue without an answer."""
    journal = open_journal()
    for path in sorted(DATA.glob("golden-*.jsonl")):
        records = golden_records(path)
        started = records[0].event
        assert isinstance(started, RunStarted)
        run_id = path.stem  # some of the logs share a run id
        records[0] = records[0].model_copy(
            update={"event": started.model_copy(update={"run_id": run_id})}
        )
        for record in records:
            await journal.append(run_id, record)
    waiting = ["golden-f4814ea-needs-approval", "golden-f4814ea-outcome-unknown"]
    unavailable = "golden-v1-shapes-provider-unavailable"
    assert await open_journal().unfinished() == [unavailable]
    assert await open_journal().unfinished(paused=True) == [*waiting, unavailable]


async def test_unfinished_is_in_order_and_takes_a_limit(open_journal):
    for run_id in ("c", "a", "b"):
        await write(open_journal(), run_id, ASKED)
    await write(open_journal(), "ended", ASKED, ENDED)
    journal = open_journal()
    assert await journal.unfinished() == ["a", "b", "c"]
    assert await journal.unfinished(2) == ["a", "b"]
    assert await journal.unfinished(0) == []
    with pytest.raises(ValueError, match="limit"):
        await journal.unfinished(-1)
    with pytest.raises(TypeError, match="limit"):
        await journal.unfinished(True)


async def test_unfinished_is_not_fooled_by_what_a_tool_returned(open_journal):
    """The text of an event is data: only the event itself says that a run has ended. The long
    one is longer than what the JSON lines journal reads from the end of a file."""
    fake = '{"type":"run_finished","stop_reason":"answer"}'
    for run_id, output in (("fake", fake), ("line", f"\n{fake}\n"), ("long", fake * 5000)):
        result = ToolFinished(turn=1, call_id="c", name="t", output=output)
        await write(open_journal(), run_id, result)
        await write(open_journal(), f"{run_id}-ended", result, ENDED)
    long_answer = RunFinished(stop_reason=StopReason.ANSWER, answer="x" * 200_000)
    await write(open_journal(), "long-answer", long_answer)
    assert await open_journal().unfinished(paused=True) == ["fake", "line", "long"]


async def test_unfinished_finds_nothing_where_nothing_was_written(open_journal, tmp_path):
    """It only reads: no folder and no file appears."""
    assert await open_journal().unfinished() == []
    assert list(tmp_path.iterdir()) == []


async def test_a_jsonl_run_whose_end_was_cut_off_is_unfinished(tmp_path, caplog):
    """The crash fell inside the write of ``run_finished``, so the run has not ended. A log
    whose very first line was cut off never started, which is nothing to warn about."""
    journal = JsonlJournal(tmp_path)
    await write(journal, "run-1", ASKED, ENDED)
    await write(journal, "run-2")
    for run_id in ("run-1", "run-2"):
        path = journal.path(run_id)
        path.write_bytes(path.read_bytes()[:-9])
    assert await JsonlJournal(tmp_path).unfinished() == ["run-1"]
    assert caplog.records == []


def edit(path: Path, statement: str) -> None:
    with sqlite3.connect(path) as conn:
        assert conn.execute(statement).rowcount == 1
    conn.close()


async def test_a_run_whose_last_record_is_damaged_counts_as_unfinished(tmp_path):
    """Nothing shows that such a run ended, and a person has to know of it."""
    jsonl, sqlite = JsonlJournal(tmp_path / "runs"), SqliteJournal(tmp_path / "runs.db")
    for journal in (jsonl, sqlite):
        await write(journal, "hurt", ASKED, ENDED)
        await write(journal, "well", ASKED, ENDED)
    path = jsonl.path("hurt")
    path.write_bytes(path.read_bytes().replace(b'"answer":"done"', b'"answer":"dona"'))
    edit(
        tmp_path / "runs.db",
        "UPDATE records SET event_json = ' ' || event_json WHERE run_id = 'hurt' AND seq = 2",
    )
    for journal in (JsonlJournal(tmp_path / "runs"), sqlite):
        assert await journal.unfinished() == ["hurt"]


async def test_a_sqlite_run_whose_damaged_last_record_is_a_run_finished_has_ended(tmp_path):
    """The damage is in the answer, past the start of the record that says the run ended. So
    there is nothing to continue and nothing a release could strand; load() still reports it.
    (JsonlJournal lists such a run: its checksum covers the whole line, the type included.)"""
    path = tmp_path / "runs.db"
    await write(SqliteJournal(path), "hurt", ASKED, ENDED)
    edit(path, "UPDATE records SET event_json = replace(event_json, 'done', 'dona') WHERE seq = 2")
    journal = SqliteJournal(path)
    assert await journal.unfinished(paused=True) == []
    with pytest.raises(LogError, match="checksum"):
        await journal.load("hurt")


async def test_a_jsonl_log_that_does_not_say_whose_it_is_is_named_in_a_warning(tmp_path, caplog):
    """A renamed or copied log is no run that ``arun`` could find, and one whose first line is
    damaged cannot be named. Neither may stop the scan, and neither may go unnoticed."""
    journal = JsonlJournal(tmp_path)
    for run_id in ("copied", "hurt", "well"):
        await write(journal, run_id, ASKED)
    copy = tmp_path / "copy-of-a-log.jsonl"
    copy.write_bytes(journal.path("copied").read_bytes())
    hurt = journal.path("hurt")
    hurt.write_bytes(hurt.read_bytes().replace(b"run_started", b"run_starded"))
    with caplog.at_level(logging.WARNING, logger="meshloop.journal"):
        assert await JsonlJournal(tmp_path).unfinished() == ["copied", "well"]
    said = [record.getMessage() for record in caplog.records]
    assert [path for path in (copy, hurt) if not any(str(path) in line for line in said)] == []
    assert len(said) == 2


async def test_a_jsonl_file_that_cannot_be_opened_hides_no_other_run(tmp_path, caplog):
    """Here it is a folder with a log's name, which nobody can read as a file, not even root."""
    journal = JsonlJournal(tmp_path)
    await write(journal, "run-1", ASKED)
    (tmp_path / "odd.jsonl").mkdir()
    with caplog.at_level(logging.WARNING, logger="meshloop.journal"):
        assert await JsonlJournal(tmp_path).unfinished() == ["run-1"]
    assert "odd.jsonl" in caplog.text and "cannot be read" in caplog.text


async def test_a_folder_that_cannot_be_read_is_a_storage_error(tmp_path):
    (tmp_path / "runs").write_text("not a folder")
    with pytest.raises(StorageError, match="could not read the logs"):
        await JsonlJournal(tmp_path / "runs").unfinished()
