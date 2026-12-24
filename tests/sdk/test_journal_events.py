"""Tests for how a run's event log is stored: events.py (the record format) and journal.py
(where the records are kept).

What these tests pin down
* A run is an append-only list of records. Each record is one JSON envelope,
  {"v": 1, "seq": N, "at": <unix seconds>, "event": {"type": ..., ...}}.
* Both journals keep the same write rule: the stored event again at its seq is a no-op (a
  retried write), a different event there is a conflict, and a seq past the end is a gap.
* JsonlJournal adds crash safety: one file per run, an fsync on every append, and a torn
  last line (a crash in the middle of a write) is dropped and cut off on the next load.

How to read them
* A test that takes the `journal` fixture runs twice, once per journal.
* xfail(strict=True) marks a test that shows a real bug in src/. It fails today and pytest
  reports XFAIL; the reason says what is wrong. Once the bug is fixed the test passes,
  strict=True turns that XPASS into a failure, and the mark must be removed.
* Every test is `async def`. pytest-asyncio runs in strict mode, where a coroutine test runs
  only if it is marked; the module-wide pytestmark marks them all, and it would warn about
  plain functions. Tests that touch the disk run under asyncio.timeout, so none can hang.
"""

from __future__ import annotations

import asyncio
import errno
import hashlib
import json
import os
import re
import stat
import typing
from pathlib import Path

import pytest
from pydantic import TypeAdapter, ValidationError

import meshloop.journal as journal_module
from meshloop.errors import LogError
from meshloop.events import (
    ApprovalDecided,
    ApprovalRequested,
    Event,
    ModelResponded,
    OutcomeRequested,
    Record,
    RunFinished,
    RunStarted,
    ToolFinished,
    ToolStarted,
    dump_record,
    load_record,
)
from meshloop.journal import Journal, JsonlJournal, MemoryJournal
from meshloop.tools import idempotency_key
from meshloop.types import AssistantMessage, StopReason, ToolCall, Usage

pytestmark = pytest.mark.asyncio

TIMEOUT_S = 10  # generous: an fsync on a busy CI disk can be slow
T0 = 1_798_070_400.0  # 2026-12-24 00:00 UTC, the kind of value time.time() puts in "at"


# ---- Test data ------------------------------------------------------------------------------

PRICE = ToolCall(id="call_1", name="get_price", arguments='{"item": "usb-c cable"}')
EMAIL = ToolCall(
    id="call_2", name="send_email", arguments='{"to": "ops@example.com", "body": "3 cables: $12"}'
)

NONCE = "0f1e2d3c4b5a69788796a5b4c3d2e1f0"  # what uuid4().hex puts in a run_started
SYSTEM = "You buy office supplies."

# A short run that uses every event type, in the order the agent writes them: the model asks
# for two tools, a person approves the email, both tools start, a crash cuts the email off,
# the resumed run asks a person what happened, the person reports it, and the model answers.
RUN_LOG: list[Event] = [
    RunStarted(
        run_id="run-1",
        input="Price 3 USB-C cables and email ops.",
        model="groq/llama-3.3-70b-versatile",
        fingerprint="3f" * 32,
        nonce=NONCE,
        system=SYSTEM,
    ),
    ModelResponded(
        turn=1,
        message=AssistantMessage(content="Checking the price first.", tool_calls=(PRICE, EMAIL)),
        usage=Usage(input_tokens=1200, output_tokens=40, cache_read_tokens=1024),
        cost_usd=0.00071,
        finish_reason="tool_calls",
        model="llama-3.3-70b-versatile",
        latency_ms=412.5,
        prefix_hash="ab" * 32,
        cache_safe=True,
    ),
    ApprovalRequested(turn=1, call=EMAIL),
    ApprovalDecided(call_id="call_2", approved=True),
    ToolStarted(
        turn=1,
        call_id="call_2",
        name="send_email",
        idempotency_key=idempotency_key("run-1", "call_2", NONCE),
    ),
    ToolFinished(turn=1, call_id="call_1", name="get_price", output="4.0", duration_ms=3.25),
    OutcomeRequested(turn=1, call=EMAIL),
    ToolFinished(
        turn=1,
        call_id="call_2",
        name="send_email",
        output="Sent: the mail server shows it was delivered.",
        reported=True,
    ),
    ModelResponded(
        turn=2,
        message=AssistantMessage(content="3 cables cost $12. Ops has the email."),
        usage=Usage(input_tokens=1350, output_tokens=12, cache_read_tokens=1280),
        cost_usd=0.00009,
        finish_reason="stop",
        model="llama-3.3-70b-versatile",
        latency_ms=250.0,
        prefix_hash="ab" * 32,
        cache_safe=True,
    ),
    RunFinished(stop_reason=StopReason.ANSWER, answer="3 cables cost $12. Ops has the email."),
]
RECORDS = [Record(seq=i, at=T0 + i, event=event) for i, event in enumerate(RUN_LOG)]

# Shapes RUN_LOG does not show: optional fields left empty, a failed call, other endings.
OTHER_SHAPES = [
    pytest.param(
        ModelResponded(
            turn=3,
            message=AssistantMessage(content=None, tool_calls=(PRICE,)),
            usage=Usage(),
            cost_usd=None,
            finish_reason=None,
            model=None,
            latency_ms=0.0,
            prefix_hash="cd" * 32,
            cache_safe=False,
        ),
        id="model_responded with no text, cost, finish reason or model",
    ),
    pytest.param(
        ToolFinished(
            turn=1,
            call_id="call_9",
            name="get_price",
            output="Error (bad_arguments): item: Field required.",
            error="bad_arguments",
        ),
        id="tool_finished that failed",
    ),
    pytest.param(ApprovalDecided(call_id="call_2", approved=False), id="approval denied"),
    pytest.param(
        RunFinished(stop_reason=StopReason.BUDGET, error="spent $0.051000 of the $0.05 budget"),
        id="run_finished on budget, with an error",
    ),
]

EVENT_CASES = [
    *(pytest.param(event, id=f"seq{i}-{event.type}") for i, event in enumerate(RUN_LOG)),
    *OTHER_SHAPES,
]

# Text that tends to break line-based formats.
TRICKY_TEXT = {
    "newline": "line one\nline two",
    "CRLF": "windows line\r\nending",
    "quotes and backslashes": 'say "hi" \\ C:\\temp\\new',
    "Hindi, Chinese and emoji": "नमस्ते दुनिया, 你好, 🙂",
    "Unicode line separators": "u2028[\u2028] u2029[\u2029] nel[\x85]",
    "NUL and other controls": "nul[\x00] bell[\x07] escape[\x1b]",
    "empty": "",
}


# ---- Helpers that change a log file the way a crash or another program would ---------------


def crash_mid_write(path: Path, partial: bytes) -> None:
    """Leave bytes with no newline after them, as a crash in the middle of an append does."""
    with path.open("ab") as f:
        f.write(partial)


def append_line(path: Path, line: bytes) -> None:
    """Add one complete line, as another program (or a newer meshloop) would."""
    with path.open("ab") as f:
        f.write(line + b"\n")


def replace_line(path: Path, number: int, new: bytes) -> None:
    """Overwrite line `number` (counted from 1) and keep every other byte."""
    lines = path.read_bytes().split(b"\n")
    lines[number - 1] = new
    path.write_bytes(b"\n".join(lines))


def hashed_name(run_id: str) -> str:
    """The file stem JsonlJournal.path() gives an unsafe run id today (see journal.py)."""
    return "run-" + hashlib.sha256(run_id.encode()).hexdigest()[:32]


# ---- events.py: the record format -----------------------------------------------------------


async def test_the_test_data_has_one_of_every_event_type():
    """Fails when events.py gains an event type that RUN_LOG lacks, so no type goes untested."""
    union = typing.get_args(Event)[0]  # Event is Annotated[A | B | ..., Field(discriminator=...)]
    tags = {member.model_fields["type"].default for member in typing.get_args(union)}
    assert tags == {event.type for event in RUN_LOG}


async def test_a_record_is_one_json_envelope_around_its_event():
    """This is the exact shape on disk; changing it would make every stored log unreadable."""
    record = Record(seq=0, at=T0, event=RUN_LOG[0])
    assert json.loads(dump_record(record)) == {
        "v": 1,
        "seq": 0,
        "at": T0,
        "event": {
            "type": "run_started",
            "run_id": "run-1",
            "input": "Price 3 USB-C cables and email ops.",
            "model": "groq/llama-3.3-70b-versatile",
            "fingerprint": "3f" * 32,
            "nonce": NONCE,
            "system": SYSTEM,
        },
    }


@pytest.mark.parametrize("event", EVENT_CASES)
async def test_dump_then_load_gives_back_an_equal_record(event):
    """Every event shape, nested messages, tool calls and usage included, reads back equal."""
    record = Record(seq=7, at=T0, event=event)
    assert load_record(dump_record(record)) == record


@pytest.mark.parametrize("text", [pytest.param(t, id=k) for k, t in TRICKY_TEXT.items()])
async def test_any_text_stays_on_one_line_and_reads_back_exactly(text):
    """JSONL means one record per line, so line breaks inside text must be escaped, never raw."""
    record = Record(seq=0, event=ToolFinished(turn=1, call_id="c1", name="read", output=text))
    line = dump_record(record)
    assert "\n" not in line
    assert "\r" not in line
    assert load_record(line) == record


@pytest.mark.xfail(
    strict=True,
    reason="BUG: dump_record raises PydanticSerializationError on a lone surrogate, so "
    "JsonlJournal.append fails on an event that MemoryJournal stores",
)
async def test_text_with_a_lone_surrogate_reads_back_exactly():
    """A tool can return a lone surrogate (from a non-UTF-8 file name); JSON can escape it."""
    file_name = "report-\udcff.txt"  # what os.fsdecode(b"report-\xff.txt") returns
    event = ToolFinished(turn=1, call_id="c1", name="list_files", output=file_name)
    record = Record(seq=0, event=event)
    assert load_record(dump_record(record)) == record


GOOD_LINE = dump_record(RECORDS[0])
GOOD_EVENT = json.loads(GOOD_LINE)["event"]

NOT_A_RECORD = [
    pytest.param("", "not JSON", id="empty line"),
    pytest.param("hello", "not JSON", id="plain text"),
    pytest.param(GOOD_LINE[:20], "not JSON", id="a record cut off"),
    pytest.param(GOOD_LINE + "junk", "not JSON", id="junk after a record"),
    pytest.param("[1, 2]", "schema version None", id="a JSON list"),
    pytest.param("null", "schema version None", id="JSON null"),
]


@pytest.mark.parametrize(("line", "message"), NOT_A_RECORD)
async def test_load_record_refuses_a_line_that_is_not_a_record(line, message):
    """Anything but one JSON object raises LogError, so a damaged line is never half-read."""
    with pytest.raises(LogError) as caught:
        load_record(line)
    assert message in str(caught.value)


NOT_VERSION_1 = [
    pytest.param({"v": 2, "seq": 0}, "schema version 2", id="v=2, from a newer meshloop"),
    pytest.param({"v": 0, "seq": 0}, "schema version 0", id="v=0"),
    pytest.param({"seq": 0}, "schema version None", id="no v at all"),
    pytest.param({"v": "1", "seq": 0}, "schema version '1'", id="v is the string '1'"),
    pytest.param(
        {"v": True, "seq": 0},
        "schema version True",
        id="v is true",  # Python's True == 1, so the check must look at the type too
    ),
]


@pytest.mark.parametrize(("envelope", "message"), NOT_VERSION_1)
async def test_load_record_refuses_every_version_but_1(envelope, message):
    """A log from another schema version is refused, not misread, and the error names it."""
    with pytest.raises(LogError) as caught:
        load_record(json.dumps({**envelope, "event": GOOD_EVENT}))
    assert message in str(caught.value)


WRONG_SHAPE = [
    pytest.param({"v": 1, "seq": 0}, id="no event"),
    pytest.param({"v": 1, "seq": "zero", "event": GOOD_EVENT}, id="seq is not a number"),
    pytest.param({"v": 1, "seq": 0, "event": GOOD_EVENT, "extra": 1}, id="unknown envelope field"),
    pytest.param({"v": 1, "seq": 0, "event": {**GOOD_EVENT, "extra": 1}}, id="unknown event field"),
    pytest.param(
        {"v": 1, "seq": 0, "event": {k: v for k, v in GOOD_EVENT.items() if k != "type"}},
        id="event without a type",
    ),
    pytest.param(
        {"v": 1, "seq": 0, "event": {"type": "run_finished", "stop_reason": "gave_up"}},
        id="unknown stop reason",
    ),
]


@pytest.mark.parametrize("raw", WRONG_SHAPE)
async def test_load_record_refuses_a_version_1_record_of_the_wrong_shape(raw):
    """Unknown or missing fields are errors, not ignored: a misread log is worse than none."""
    with pytest.raises(LogError) as caught:
        load_record(json.dumps(raw))
    assert "does not match schema version 1" in str(caught.value)


async def test_an_unknown_event_type_is_refused_not_guessed():
    """The union picks the class by the "type" tag; an unknown tag is an error, never a guess."""
    unknown = {"type": "model_streamed", "turn": 1, "delta": "Hel"}
    with pytest.raises(ValidationError) as caught:
        TypeAdapter(Event).validate_python(unknown)
    assert caught.value.errors()[0]["type"] == "union_tag_invalid"

    with pytest.raises(LogError) as caught_in_log:
        load_record(json.dumps({"v": 1, "seq": 0, "event": unknown}))
    assert "model_streamed" in str(caught_in_log.value)


async def test_a_record_cannot_be_edited_after_it_is_made():
    """MemoryJournal stores the caller's own objects, so records must be immutable throughout."""
    record = RECORDS[1].model_copy(deep=True)  # a copy, so a failure here cannot leak elsewhere
    with pytest.raises(ValidationError):
        record.seq = 99
    with pytest.raises(ValidationError):
        record.event.message.content = "edited"


# ---- Both journals: the write rule ----------------------------------------------------------


@pytest.fixture(params=["memory", "jsonl"])
def journal(request, tmp_path):
    """Tests that take this fixture run once per journal: both must keep the same rules."""
    if request.param == "memory":
        return MemoryJournal()
    return JsonlJournal(tmp_path / "runs")  # does not exist yet: the first append creates it


async def test_both_journals_satisfy_the_journal_protocol(journal):
    """The Agent accepts any object with async load() and append(); both built-ins qualify."""
    assert isinstance(journal, Journal)


async def test_a_run_never_written_loads_as_empty(journal):
    """No records means "start a new run", so an unknown run id is not an error."""
    async with asyncio.timeout(TIMEOUT_S):
        assert await journal.load("never-written") == []


async def test_append_then_load_gives_back_every_record_in_order(journal):
    """Every event type survives storage, nested messages, tool calls and usage included."""
    async with asyncio.timeout(TIMEOUT_S):
        for record in RECORDS:
            await journal.append("run-1", record)
        assert await journal.load("run-1") == RECORDS


@pytest.mark.parametrize("retry_at", [T0 + 60, None], ids=["later timestamp", "no timestamp"])
async def test_writing_a_stored_event_again_changes_nothing(journal, retry_at):
    """A retried write (same event, same seq) is a no-op even when "at" differs: the first wins."""
    async with asyncio.timeout(TIMEOUT_S):
        for record in RECORDS[:3]:
            await journal.append("run-1", record)
        for record in RECORDS[:3]:
            await journal.append("run-1", record.model_copy(update={"at": retry_at}))
        # Record equality includes "at", so this also proves the original timestamps were kept.
        assert await journal.load("run-1") == RECORDS[:3]


CONFLICTS = [
    pytest.param(
        RUN_LOG[0].model_copy(update={"input": "another question"}), id="one field differs"
    ),
    pytest.param(RunFinished(stop_reason=StopReason.CANCELLED), id="another event type"),
]


@pytest.mark.parametrize("other", CONFLICTS)
async def test_a_different_event_at_a_taken_seq_is_a_conflict(journal, other):
    """Two writers raced for one seq: refuse loudly, keep the stored event, stay usable."""
    async with asyncio.timeout(TIMEOUT_S):
        await journal.append("run-1", RECORDS[0])
        with pytest.raises(LogError) as caught:
            await journal.append("run-1", Record(seq=0, at=T0, event=other))
        assert "seq 0 already holds a different event" in str(caught.value)

        await journal.append("run-1", RECORDS[1])  # the journal still works
        assert await journal.load("run-1") == RECORDS[:2]


GAPS = [
    pytest.param(0, 1, id="empty run, seq 1"),
    pytest.param(2, 3, id="2 records, seq 3"),
    pytest.param(2, 8, id="2 records, seq 8"),
]


@pytest.mark.parametrize(("stored", "seq"), GAPS)
async def test_a_seq_past_the_end_is_a_gap_and_is_refused(journal, stored, seq):
    """Seqs have no holes; a record past the end means one went missing, so nothing is stored."""
    async with asyncio.timeout(TIMEOUT_S):
        for record in RECORDS[:stored]:
            await journal.append("run-1", record)
        with pytest.raises(LogError) as caught:
            await journal.append("run-1", RECORDS[seq])
        assert "leaves a gap" in str(caught.value)
        assert await journal.load("run-1") == RECORDS[:stored]


@pytest.mark.xfail(
    strict=True,
    reason="BUG: _check_append reads existing[record.seq] and Python counts a negative index "
    "from the end: IndexError on an empty run, a silent no-op when the last event matches",
)
@pytest.mark.parametrize("stored", [0, 1], ids=["empty run", "one record"])
async def test_a_negative_seq_is_refused(journal, stored):
    """seq counts from 0, so -1 must be refused, not read as "the last record" (list[-1])."""
    async with asyncio.timeout(TIMEOUT_S):
        for record in RECORDS[:stored]:
            await journal.append("run-1", record)
        with pytest.raises((LogError, ValidationError)):  # refused by append() or by Record itself
            await journal.append("run-1", Record(seq=-1, event=RUN_LOG[0]))


async def test_changing_the_list_load_returned_cannot_change_the_log(journal):
    """load() hands out a copy; handing out its own list would let a caller erase history."""
    async with asyncio.timeout(TIMEOUT_S):
        await journal.append("run-1", RECORDS[0])
        (await journal.load("run-1")).clear()
        await journal.append("run-1", RECORDS[1])  # still knows seq 0 is taken: no gap error
        assert await journal.load("run-1") == RECORDS[:2]


async def test_each_run_has_its_own_log(journal):
    """Seqs count per run, so writing one run never touches another, even interleaved."""
    async with asyncio.timeout(TIMEOUT_S):
        await journal.append("run-a", RECORDS[0])
        await journal.append("run-b", RECORDS[0])
        await journal.append("run-a", RECORDS[1])
        assert await journal.load("run-a") == RECORDS[:2]
        assert await journal.load("run-b") == RECORDS[:1]


@pytest.mark.xfail(
    strict=True,
    reason="BUG: MemoryJournal.append calls setdefault() before the write rule, so a refused "
    "append leaves an empty run in run_ids()",
)
async def test_memory_journal_lists_only_runs_that_hold_records():
    """run_ids() is how a script finds stored runs; a refused append must not add an empty one."""
    async with asyncio.timeout(TIMEOUT_S):
        journal = MemoryJournal()
        await journal.append("real", RECORDS[0])
        with pytest.raises(LogError):
            await journal.append("ghost", RECORDS[1])  # seq 1 on an empty run: a gap
        assert journal.run_ids() == ["real"]


# ---- JsonlJournal: the files on disk ---------------------------------------------------------


async def test_each_run_is_one_file_of_json_lines(tmp_path):
    """<run_id>.jsonl per run, one envelope per line, and every line ends with a newline."""
    async with asyncio.timeout(TIMEOUT_S):
        journal = JsonlJournal(tmp_path)
        for record in RECORDS[:3]:
            await journal.append("alpha", record)
        await journal.append("beta", RECORDS[0])

        assert sorted(p.name for p in tmp_path.iterdir()) == ["alpha.jsonl", "beta.jsonl"]
        data = (tmp_path / "alpha.jsonl").read_bytes()
        assert data.endswith(b"\n")  # the newline is what marks a write as complete
        lines = [json.loads(line) for line in data.splitlines()]
        assert [(line["v"], line["seq"], line["event"]["type"]) for line in lines] == [
            (1, 0, "run_started"),
            (1, 1, "model_responded"),
            (1, 2, "approval_requested"),
        ]


async def test_a_refused_first_append_creates_no_file(tmp_path):
    """The write rule runs before any write, so a refused append leaves no empty file behind."""
    async with asyncio.timeout(TIMEOUT_S):
        journal = JsonlJournal(tmp_path / "runs")
        with pytest.raises(LogError):
            await journal.append("run-1", RECORDS[1])  # seq 1 on a new run: a gap
        assert not (tmp_path / "runs").exists()


@pytest.mark.skipif(os.name != "posix", reason="POSIX file modes")
async def test_log_files_are_readable_by_their_owner_only(tmp_path):
    """Logs hold prompts and tool output, which can be secret, so files are created 0600."""
    async with asyncio.timeout(TIMEOUT_S):
        journal = JsonlJournal(tmp_path)
        await journal.append("run-1", RECORDS[0])
        assert stat.S_IMODE(journal.path("run-1").stat().st_mode) == 0o600


async def test_a_new_journal_on_the_same_directory_continues_the_log(tmp_path):
    """A restart means a new JsonlJournal: it reads what the old one wrote and appends after it."""
    async with asyncio.timeout(TIMEOUT_S):
        before_restart = JsonlJournal(tmp_path)
        for record in RECORDS[:4]:
            await before_restart.append("run-1", record)

        after_restart = JsonlJournal(tmp_path)
        assert await after_restart.load("run-1") == RECORDS[:4]

        another_process = JsonlJournal(tmp_path)
        await another_process.append("run-1", RECORDS[4])  # no load() first: append reads the file
        assert await JsonlJournal(tmp_path).load("run-1") == RECORDS[:5]


async def test_an_event_read_back_from_disk_still_matches_its_retry(tmp_path):
    """After a restart the stored copy comes from JSON; it must compare equal, or a retry conflicts."""
    async with asyncio.timeout(TIMEOUT_S):
        first = JsonlJournal(tmp_path)
        for record in RECORDS:
            await first.append("run-1", record)
        before = first.path("run-1").read_bytes()

        restarted = JsonlJournal(tmp_path)
        for record in RECORDS:  # every event type, retried an hour later
            await restarted.append("run-1", record.model_copy(update={"at": T0 + 3600}))
        assert first.path("run-1").read_bytes() == before


async def test_text_with_line_separators_never_splits_a_record(tmp_path):
    """The file splits on b"\\n" only; str.splitlines() would also split on U+2028 and NEL."""
    async with asyncio.timeout(TIMEOUT_S):
        records = [
            Record(seq=i, event=ToolFinished(turn=1, call_id=f"c{i}", name="read", output=text))
            for i, text in enumerate(TRICKY_TEXT.values())
        ]
        journal = JsonlJournal(tmp_path)
        for record in records:
            await journal.append("run-1", record)
        assert await JsonlJournal(tmp_path).load("run-1") == records


# ---- JsonlJournal: after a crash -------------------------------------------------------------

NEXT_LINE = dump_record(RECORDS[2]).encode()

TORN_TAILS = [
    pytest.param(NEXT_LINE[: len(NEXT_LINE) // 2], id="half a record"),
    pytest.param(NEXT_LINE[:1], id="one byte"),
    pytest.param(NEXT_LINE, id="a whole record whose newline never made it"),
    pytest.param(b"\x00" * 512, id="zeros a power cut can leave"),
]


@pytest.mark.parametrize("tail", TORN_TAILS)
async def test_a_torn_last_line_is_dropped_and_cut_off(tmp_path, tail):
    """A crash mid-append leaves a line with no newline; nothing acted on it, so drop it and truncate."""
    async with asyncio.timeout(TIMEOUT_S):
        journal = JsonlJournal(tmp_path)
        for record in RECORDS[:2]:
            await journal.append("run-1", record)
        path = journal.path("run-1")
        complete = path.read_bytes()
        crash_mid_write(path, tail)

        restarted = JsonlJournal(tmp_path)
        assert await restarted.load("run-1") == RECORDS[:2]
        assert path.read_bytes() == complete  # the torn bytes are gone from the file as well

        await restarted.append("run-1", RECORDS[2])  # so the next line starts clean
        assert await JsonlJournal(tmp_path).load("run-1") == RECORDS[:3]


async def test_a_file_holding_only_a_torn_line_loads_as_an_empty_run(tmp_path):
    """A crash during the very first append: no complete line, so no records, and the file is emptied."""
    async with asyncio.timeout(TIMEOUT_S):
        journal = JsonlJournal(tmp_path)
        path = journal.path("run-1")
        crash_mid_write(path, GOOD_LINE.encode()[:30])

        assert await journal.load("run-1") == []
        assert path.read_bytes() == b""

        await journal.append("run-1", RECORDS[0])
        assert await JsonlJournal(tmp_path).load("run-1") == RECORDS[:1]


CORRUPT_LINE_2 = [
    pytest.param(b"this is not json", "line 2 is corrupt", id="not JSON"),
    pytest.param(b"", "line 2 is corrupt", id="an empty line"),
    pytest.param(b"\xff\xfe", "line 2 is corrupt", id="not UTF-8"),
    pytest.param(b'{"v": 1, "seq": 1}', "line 2 is corrupt", id="a record with no event"),
    pytest.param(GOOD_LINE.encode(), "line 2 has seq 0, expected 1", id="line 1 again"),
    pytest.param(
        dump_record(RECORDS[1].model_copy(update={"seq": 7})).encode(),
        "line 2 has seq 7, expected 1",
        id="seq out of order",
    ),
]


@pytest.mark.parametrize(("bad", "message"), CORRUPT_LINE_2)
async def test_a_bad_line_before_the_last_is_refused_by_line_number(tmp_path, bad, message):
    """A crash only tears the last line, so damage elsewhere is real: refuse, name it, change nothing."""
    async with asyncio.timeout(TIMEOUT_S):
        journal = JsonlJournal(tmp_path)
        for record in RECORDS[:3]:
            await journal.append("run-1", record)
        path = journal.path("run-1")
        replace_line(path, 2, bad)
        damaged = path.read_bytes()

        with pytest.raises(LogError) as caught:
            await JsonlJournal(tmp_path).load("run-1")
        assert message in str(caught.value)
        assert path.read_bytes() == damaged  # load never "repairs" real corruption


async def test_a_record_from_a_newer_schema_version_is_refused_by_version(tmp_path):
    """An older meshloop must not misread a newer log: the error names the line and the version."""
    async with asyncio.timeout(TIMEOUT_S):
        journal = JsonlJournal(tmp_path)
        await journal.append("run-1", RECORDS[0])
        newer = {**json.loads(dump_record(RECORDS[1])), "v": 2}
        append_line(journal.path("run-1"), json.dumps(newer).encode())

        with pytest.raises(LogError) as caught:
            await JsonlJournal(tmp_path).load("run-1")
        assert "line 2" in str(caught.value)
        assert "schema version 2" in str(caught.value)


# ---- JsonlJournal: run ids become file names -------------------------------------------------

SAFE_RUN_IDS = [
    pytest.param("run-1", id="simple"),
    pytest.param("9b2d4c1e0f8a4e6b8c3d2a1f0e9d8c7b", id="uuid4 hex, the Agent's default"),
    pytest.param("order_7.retry-2", id="letters, digits, dot, underscore, dash"),
    pytest.param("a" * 128, id="128 chars, the longest kept as it is"),
]


@pytest.mark.parametrize("run_id", SAFE_RUN_IDS)
async def test_an_ordinary_run_id_is_its_own_file_name(tmp_path, run_id):
    """A person can find a run's log by its id, because the file is <run_id>.jsonl."""
    assert JsonlJournal(tmp_path).path(run_id) == tmp_path / f"{run_id}.jsonl"


UNSAFE_RUN_IDS = [
    pytest.param("../x", id="parent directory"),
    pytest.param("../../etc/passwd", id="deeper traversal"),
    pytest.param("a/b", id="slash"),
    pytest.param("/tmp/abs", id="absolute path"),
    pytest.param("a\\b", id="backslash"),
    pytest.param(".", id="dot"),
    pytest.param("..", id="dot dot"),
    pytest.param("a" * 129, id="129 chars, one over the limit"),
    pytest.param("x" * 200, id="200 chars"),
    pytest.param("x" * 250, id="250 chars, too long for a file name once .jsonl is added"),
    pytest.param("नमस्ते-🙂", id="unicode"),
    pytest.param("has space", id="space"),
    pytest.param("nul\x00byte", id="NUL byte"),
    pytest.param("", id="empty"),
]


@pytest.mark.parametrize("run_id", UNSAFE_RUN_IDS)
async def test_an_unsafe_run_id_becomes_a_safe_file_inside_the_directory(tmp_path, run_id):
    """A run id can come from a user; whatever it holds, its log stays one file inside the directory."""
    async with asyncio.timeout(TIMEOUT_S):
        directory = tmp_path / "runs"
        journal = JsonlJournal(directory)
        path = journal.path(run_id)
        assert path.parent == directory  # inside the directory, never above or beside it
        assert path.name != f"{run_id}.jsonl"  # the id was not used as it is
        assert re.fullmatch(r"[A-Za-z0-9._-]+\.jsonl", path.name)  # only plain characters
        assert len(path.name) <= 255  # the longest name APFS, ext4 and NTFS accept

        await journal.append(run_id, RECORDS[0])
        assert await JsonlJournal(directory).load(run_id) == RECORDS[:1]
        assert [p for p in tmp_path.rglob("*") if p.is_file()] == [path]  # nothing went elsewhere


DIFFERENT_RUN_IDS = [
    pytest.param("a/b", "a_b", id="slash vs underscore"),
    pytest.param(".", "..", id="dot vs dot dot"),
    pytest.param("x" * 200, "x" * 201, id="two long ids"),
    pytest.param(
        "Order-7",
        "order-7",
        id="ids that differ only in case",
        marks=pytest.mark.xfail(
            strict=True,
            reason="BUG: safe ids keep their case, but APFS (macOS) and NTFS (Windows) ignore "
            "case, so 'Order-7' and 'order-7' share one file",
        ),
    ),
    pytest.param(
        "a/b",
        hashed_name("a/b"),
        id="an id that spells another id's hashed name",
        marks=pytest.mark.xfail(
            strict=True,
            reason="BUG: a hashed name ('run-' + 32 hex) is also a valid safe id, so a chosen "
            "id can open another run's file",
        ),
    ),
]


@pytest.mark.parametrize(("first", "second"), DIFFERENT_RUN_IDS)
async def test_two_different_run_ids_never_share_a_file(tmp_path, first, second):
    """Runs that share a file mix their events; names are compared ignoring case, as macOS does."""
    journal = JsonlJournal(tmp_path)
    assert journal.path(first).name.casefold() != journal.path(second).name.casefold()


# ---- JsonlJournal: durability ----------------------------------------------------------------


async def test_every_append_is_fsynced_and_a_new_files_directory_once(tmp_path, monkeypatch):
    """Durable on return: fsync the file every time, and its directory once so the new name survives."""
    synced = []
    real_fsync = os.fsync

    def spy(fd):
        synced.append("dir" if stat.S_ISDIR(os.fstat(fd).st_mode) else "file")
        real_fsync(fd)

    monkeypatch.setattr(os, "fsync", spy)
    async with asyncio.timeout(TIMEOUT_S):
        journal = JsonlJournal(tmp_path)
        for record in RECORDS[:3]:
            await journal.append("run-1", record)
        assert synced == ["file", "dir", "file", "file"]

        await journal.append("run-1", RECORDS[2])  # a retried write stores nothing, syncs nothing
        assert synced == ["file", "dir", "file", "file"]


async def test_full_fsync_works_on_this_platform(tmp_path, monkeypatch):
    """full_fsync=True must not fail here; on macOS it must send F_FULLFSYNC, which empties the drive cache."""
    fcntl = journal_module.fcntl
    if fcntl is None:
        pytest.skip("this platform has no fcntl module")
    commands = []
    real_fcntl = fcntl.fcntl

    def spy(fd, command, *args):
        commands.append(command)
        return real_fcntl(fd, command, *args)

    monkeypatch.setattr(fcntl, "fcntl", spy)
    async with asyncio.timeout(TIMEOUT_S):
        journal = JsonlJournal(tmp_path, full_fsync=True)
        for record in RECORDS[:3]:
            await journal.append("run-1", record)
        assert await JsonlJournal(tmp_path).load("run-1") == RECORDS[:3]
    # Where F_FULLFSYNC does not exist (Linux), full_fsync falls back to a plain fsync.
    assert commands == ([fcntl.F_FULLFSYNC] * 3 if hasattr(fcntl, "F_FULLFSYNC") else [])


async def test_a_short_write_is_continued_until_the_line_is_complete(tmp_path, monkeypatch):
    """os.write may write fewer bytes than asked; without the loop a record would be torn."""
    real_write = os.write
    async with asyncio.timeout(TIMEOUT_S):
        journal = JsonlJournal(tmp_path)
        with monkeypatch.context() as patch:
            patch.setattr(os, "write", lambda fd, data: real_write(fd, bytes(data[:7])))
            for record in RECORDS[:2]:
                await journal.append("run-1", record)
        assert await JsonlJournal(tmp_path).load("run-1") == RECORDS[:2]


def disk_full_half_way(patch: pytest.MonkeyPatch) -> None:
    """os.write gets half the line onto the disk, then the disk is full."""
    real_write = os.write
    calls = []

    def write(fd, data):
        calls.append(fd)
        if len(calls) == 1:
            return real_write(fd, bytes(data[: len(data) // 2]))
        raise OSError(errno.ENOSPC, "No space left on device")

    patch.setattr(os, "write", write)


def fsync_fails(patch: pytest.MonkeyPatch) -> None:
    """The whole line is written, then fsync reports an I/O error."""

    def fsync(fd):
        raise OSError(errno.EIO, "Input/output error")

    patch.setattr(os, "fsync", fsync)


WRITE_FAULTS = [
    pytest.param(disk_full_half_way, id="disk full half-way through the line"),
    pytest.param(fsync_fails, id="fsync reports an I/O error"),
]


@pytest.mark.xfail(
    strict=True,
    reason="BUG: after a failed write JsonlJournal keeps its cached records and appends past "
    "the failed bytes, so retrying the append corrupts the file",
)
@pytest.mark.parametrize("fault", WRITE_FAULTS)
async def test_retrying_a_failed_append_leaves_a_loadable_log(tmp_path, monkeypatch, fault):
    """journal.py promises retries are safe: after an append raises, retrying it must not corrupt the log."""
    async with asyncio.timeout(TIMEOUT_S):
        journal = JsonlJournal(tmp_path)
        await journal.append("run-1", RECORDS[0])
        with monkeypatch.context() as patch:
            fault(patch)
            with pytest.raises(OSError):
                await journal.append("run-1", RECORDS[1])

        await journal.append("run-1", RECORDS[1])  # the retry, once the disk is healthy again
        assert await JsonlJournal(tmp_path).load("run-1") == RECORDS[:2]
