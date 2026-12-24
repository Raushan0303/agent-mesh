"""Tests for how a run's event log is stored: events.py (the record format) and journal.py
(where the records are kept).

What these tests pin down
* A run is an append-only list of records. Each record is one JSON envelope,
  {"v": 1, "seq": N, "at": <unix seconds>, "event": {"type": ..., ...}}.
* Both journals keep the same write rule: the stored event again at its seq is a no-op (a
  retried write), a different event there is a conflict, a seq below 0 or past the end is
  refused, and a first run_started must name its own run. Both have a lease, so only one
  caller drives a run at a time.
* JsonlJournal adds crash safety. One file per run, <prefix>-<hash>.jsonl, and an fsync on
  every append. load only reads: it leaves out a last line that a crash cut off. The
  journal that writes the run next moves that line to <file>.torn and cuts it from the log.
  The writer checks the file's size before each write, so a second writer cannot slip a
  line in. The lease is a lock file, so it also stops other processes.
* tests/sdk/data/golden-v1.jsonl is a version 1 log that must load in every later version.

How to read them
* A test that takes the `journal` fixture runs twice, once per journal.
* Every test is `async def`. pytest-asyncio runs in strict mode, where a coroutine test runs
  only if it is marked; the module-wide pytestmark marks them all, and it would warn about
  plain functions. Tests that touch the disk run under asyncio.timeout, and every stall a
  test sets up ends by itself: journal work cannot be cancelled, so a timeout alone could
  not end a hang.
* Tests that need two things to happen in a given order wait on events, never on time.
"""

from __future__ import annotations

import asyncio
import contextlib
import errno
import hashlib
import json
import os
import re
import shutil
import stat
import sys
import threading
import typing
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from pydantic import TypeAdapter, ValidationError

import meshloop.journal as journal_module
from meshloop.errors import LogError, RunBusyError
from meshloop.events import (
    ApprovalDecided,
    ApprovalRequested,
    CancelRequested,
    Event,
    ModelFailed,
    ModelRequested,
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
from meshloop.journal import Journal, JsonlJournal, LeasingJournal, MemoryJournal
from meshloop.state import RunState
from meshloop.tools import idempotency_key
from meshloop.types import AssistantMessage, RunLimits, StopReason, ToolCall, Usage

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

# A short run that uses almost every event type, in the order the agent writes them: the
# model asks for two tools, a person approves the email, both tools start, a crash cuts the
# email off, the resumed run asks a person what happened, the person reports it, the
# provider is down for the next call, and a later arun gets the answer. (OTHER_SHAPES has
# the rest: a cancel that waits for a cut-off call cannot end in an answer.)
RUN_LOG: list[Event] = [
    RunStarted(
        run_id="run-1",
        input="Price 3 USB-C cables and email ops.",
        model="groq/llama-3.3-70b-versatile",
        fingerprint="3f" * 32,
        nonce=NONCE,
        system=SYSTEM,
        limits=RunLimits(max_turns=10, budget_usd=0.05, loop_limit=3),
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
    ModelRequested(turn=2, reserved_usd=0.00215, attempt_id="5d1c" * 8),
    ModelFailed(
        turn=2,
        error="model call failed: HTTP 503 from https://api.groq.com/openai/v1: overloaded",
        status=503,
        retryable=True,
    ),
    ModelRequested(turn=2, reserved_usd=0.00215, attempt_id="9a7e" * 8),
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


def log_of(run_id: str, count: int = len(RECORDS)) -> list[Record]:
    """The first `count` records of RECORDS as the log of `run_id`. A run_started must name
    the run it is written to, so RECORDS itself only fits run "run-1"."""
    started = RECORDS[0].model_copy(
        update={"event": RUN_LOG[0].model_copy(update={"run_id": run_id})}
    )
    return [started, *RECORDS[1:]][:count]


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
        ModelRequested(turn=3, reserved_usd=None, attempt_id="c3" * 16),
        id="model_requested whose worst case cannot be bounded",
    ),
    pytest.param(
        ModelFailed(
            turn=3,
            error="model call failed: model call timed out (ReadTimeout)",
            retryable=True,
            lost_attempts=3,
        ),
        id="model_failed after attempts that may have been billed",
    ),
    pytest.param(
        ModelResponded(
            turn=3,
            message=AssistantMessage(content=None, refusal="I can't help with that."),
            usage=None,
            cost_usd=None,
            finish_reason="refusal",
            model="claude-opus-4-8",
            latency_ms=900.0,
            prefix_hash="cd" * 32,
            cache_safe=True,
            lost_attempts=1,
        ),
        id="model_responded refused, with no usage and a lost attempt",
    ),
    pytest.param(CancelRequested(), id="cancel_requested"),
    pytest.param(
        OutcomeRequested(turn=1, call=EMAIL, note="it passed its 30 s timeout"),
        id="outcome_requested with a note",
    ),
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


def beside(path: Path, suffix: str) -> Path:
    """A file the journal keeps next to a log: `.lock` for the lease, `.torn` for a repair."""
    return path.with_name(path.name + suffix)


def sha16(run_id: str) -> str:
    """The hash part of a run's file name (see JsonlJournal.path)."""
    return hashlib.sha256(run_id.encode("utf-8", "surrogatepass")).hexdigest()[:16]


def spy_on_fsync(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Record each fsync as "file" or "dir", in order."""
    synced: list[str] = []
    real_fsync = os.fsync

    def spy(fd):
        synced.append("dir" if stat.S_ISDIR(os.fstat(fd).st_mode) else "file")
        real_fsync(fd)

    monkeypatch.setattr(os, "fsync", spy)
    return synced


class GatedWrite:
    """Holds the next os.write call until `release` is set, as a slow or stalled disk does.

    `writing` is set once the write has started. With `half=True` the first half of the
    line reaches the file before the write stalls: what another reader sees of a large
    write in progress.
    """

    def __init__(self, patch: pytest.MonkeyPatch, *, half: bool = False) -> None:
        self.writing, self.release = threading.Event(), threading.Event()
        self.released_in_time: list[bool] = []
        real_write = os.write

        def write(fd, data):
            if self.writing.is_set():
                return real_write(fd, data)
            written = real_write(fd, bytes(data[: len(data) // 2])) if half else 0
            self.writing.set()
            self.released_in_time.append(self.release.wait(TIMEOUT_S))
            return written or real_write(fd, data)

        patch.setattr(os, "write", write)

    async def started(self) -> None:
        assert await asyncio.to_thread(self.writing.wait, TIMEOUT_S), "the write never started"


# ---- events.py: the record format -----------------------------------------------------------


async def test_the_test_data_has_one_of_every_event_type():
    """Fails when events.py gains an event type that the test data lacks, so no type goes
    untested. RUN_LOG holds every type a run that ends in an answer can have."""
    union = typing.get_args(Event)[0]  # Event is Annotated[A | B | ..., Field(discriminator=...)]
    tags = {member.model_fields["type"].default for member in typing.get_args(union)}
    assert tags == {case.values[0].type for case in EVENT_CASES}
    assert tags - {event.type for event in RUN_LOG} == {"cancel_requested"}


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
            "limits": {"max_turns": 10, "budget_usd": 0.05, "loop_limit": 3},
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


async def test_both_journals_satisfy_the_journal_protocols(journal):
    """The Agent accepts any object with async load() and append(); both built-ins also have
    the lease the agent holds while it drives a run."""
    assert isinstance(journal, Journal)
    assert isinstance(journal, LeasingJournal)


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
    """A retried write (same event, same seq) is a no-op even when "at" differs: the first wins.

    The journal cannot tell its own retry from a second writer that wrote the same event,
    and that stays true. The lease is what keeps a second writer out (see the lease tests).
    """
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


@pytest.mark.parametrize("stored", [0, 1], ids=["empty run", "one record"])
async def test_a_negative_seq_is_refused(journal, stored):
    """seq counts from 0, so -1 must be refused, not read as "the last record" (list[-1])."""
    async with asyncio.timeout(TIMEOUT_S):
        for record in RECORDS[:stored]:
            await journal.append("run-1", record)
        with pytest.raises((LogError, ValidationError)):  # refused by append() or by Record itself
            await journal.append("run-1", Record(seq=-1, event=RUN_LOG[0]))
        assert await journal.load("run-1") == RECORDS[:stored]


async def test_the_journal_itself_refuses_a_negative_seq(journal):
    """Defence in depth: a record built without validation (model_construct) is refused too."""
    async with asyncio.timeout(TIMEOUT_S):
        await journal.append("run-1", RECORDS[0])
        unchecked = Record.model_construct(v=1, seq=-1, at=None, event=RUN_LOG[0])
        with pytest.raises(LogError, match="seq -1 is negative"):
            await journal.append("run-1", unchecked)


async def test_a_run_started_that_names_another_run_is_refused(journal):
    """A run's first event names its run. Storing it under another id would mix two runs, and
    the log could never be read back (load refuses such a log)."""
    async with asyncio.timeout(TIMEOUT_S):
        with pytest.raises(LogError, match="names run 'run-1'"):
            await journal.append("run-2", RECORDS[0])
        assert await journal.load("run-2") == []
        await journal.append("run-2", log_of("run-2", 1)[0])  # its own run_started is fine


async def test_changing_the_list_load_returned_cannot_change_the_log(journal):
    """load() hands out a copy; handing out its own list would let a caller erase history."""
    async with asyncio.timeout(TIMEOUT_S):
        await journal.append("run-1", RECORDS[0])
        (await journal.load("run-1")).clear()
        await journal.append("run-1", RECORDS[1])  # still knows seq 0 is taken: no gap error
        assert await journal.load("run-1") == RECORDS[:2]


async def test_each_run_has_its_own_log(journal):
    """Seqs count per run, so writing one run never touches another, even interleaved."""
    run_a, run_b = log_of("run-a"), log_of("run-b")
    async with asyncio.timeout(TIMEOUT_S):
        await journal.append("run-a", run_a[0])
        await journal.append("run-b", run_b[0])
        await journal.append("run-a", run_a[1])
        assert await journal.load("run-a") == run_a[:2]
        assert await journal.load("run-b") == run_b[:1]


async def test_memory_journal_lists_only_runs_that_hold_records():
    """run_ids() is how a script finds stored runs; a refused append must not add an empty one."""
    async with asyncio.timeout(TIMEOUT_S):
        journal = MemoryJournal()
        await journal.append("real", log_of("real", 1)[0])
        with pytest.raises(LogError):
            await journal.append("ghost", RECORDS[1])  # seq 1 on an empty run: a gap
        assert journal.run_ids() == ["real"]


# ---- Both journals: the lease ---------------------------------------------------------------


async def refused_at_once(lease: contextlib.AbstractAsyncContextManager[None]) -> RunBusyError:
    """Take `lease`, which must fail with RunBusyError without waiting for its holder.

    The attempt runs in a task of its own. Journal work cannot be cancelled, by design, so a
    lease that waited would otherwise hang the test instead of failing it.
    """

    async def take() -> None:
        async with lease:
            pass

    attempt = asyncio.create_task(take())
    done, _ = await asyncio.wait([attempt], timeout=TIMEOUT_S / 2)
    assert done, "the lease waited for its holder instead of failing at once"
    with pytest.raises(RunBusyError) as caught:
        attempt.result()
    return caught.value


async def cancel_inside(lease: contextlib.AbstractAsyncContextManager[None]) -> None:
    """Enter `lease` in a task, cancel that task inside the block, and wait until it ends."""
    held = asyncio.Event()

    async def drive() -> None:
        async with lease:
            held.set()
            await asyncio.Event().wait()  # until cancelled

    driver = asyncio.create_task(drive())
    waiter = asyncio.create_task(held.wait())
    await asyncio.wait([driver, waiter], return_when=asyncio.FIRST_COMPLETED)
    waiter.cancel()
    if driver.done():
        driver.result()  # it never got the lease: raise the reason
    driver.cancel()
    with pytest.raises(asyncio.CancelledError):
        await driver


async def test_a_second_lease_on_a_run_is_refused_at_once(journal):
    """Two drivers of one run could both send the same email, so the second one is refused,
    at once rather than after a wait. Other runs stay free."""
    async with asyncio.timeout(TIMEOUT_S), journal.lease("run-1"):
        busy = await refused_at_once(journal.lease("run-1"))
        assert "run-1" in str(busy)
        async with journal.lease("run-2"):
            pass


async def test_a_lease_ends_with_its_block_after_an_error_or_a_cancel(journal):
    """A driver that fails or is cancelled must not leave its run locked for good."""
    async with asyncio.timeout(TIMEOUT_S):
        with pytest.raises(ValueError, match="a bug in the block"):
            async with journal.lease("run-1"):
                raise ValueError("a bug in the block")
        await cancel_inside(journal.lease("run-1"))
        async with journal.lease("run-1"):  # free again after both
            pass


# ---- JsonlJournal: leases across journals and processes -------------------------------------

# Run by a second Python process: take the lease, say so, hold it until stdin closes.
HOLD_A_LEASE = """
import asyncio, sys
from meshloop.journal import JsonlJournal

async def main():
    async with JsonlJournal(sys.argv[1]).lease(sys.argv[2]):
        print("held", flush=True)
        await asyncio.to_thread(sys.stdin.readline)

asyncio.run(main())
"""
# The second process imports the meshloop these tests import, wherever it is installed.
MESHLOOP_PATH = os.pathsep.join(
    filter(None, [str(Path(journal_module.__file__).resolve().parents[1]), os.getenv("PYTHONPATH")])
)


@contextlib.asynccontextmanager
async def lease_held_by_another_process(directory: Path, run_id: str):
    """A second process that holds the run's lease until the block ends (or it is killed)."""
    env = {**os.environ, "PYTHONPATH": MESHLOOP_PATH}
    process = await asyncio.create_subprocess_exec(
        sys.executable,
        "-c",
        HOLD_A_LEASE,
        str(directory),
        run_id,
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        env=env,
    )
    try:
        if await process.stdout.readline() != b"held\n":
            problem = (await process.stderr.read()).decode()
            raise AssertionError(f"the other process did not take the lease:\n{problem}")
        yield process
    finally:
        if process.returncode is None:
            process.stdin.close()  # tells it to let go
        await process.wait()


async def test_a_lease_held_by_another_process_is_refused_at_once(tmp_path):
    """Two worker processes must not drive one run: the lock file refuses the second one at
    once, and the run is free again once the first lets go."""
    async with asyncio.timeout(TIMEOUT_S):
        async with lease_held_by_another_process(tmp_path, "run-1"):
            busy = await refused_at_once(JsonlJournal(tmp_path).lease("run-1"))
            assert "another process" in str(busy)
            async with JsonlJournal(tmp_path).lease("run-2"):  # other runs stay free
                pass
        async with JsonlJournal(tmp_path).lease("run-1"):
            pass


async def test_a_lease_dies_with_its_process(tmp_path):
    """kill -9 runs no cleanup, yet the run must not stay locked: the operating system drops
    the lock when the process ends."""
    async with asyncio.timeout(TIMEOUT_S):
        async with lease_held_by_another_process(tmp_path, "run-1") as other:
            other.kill()
            await other.wait()
        async with JsonlJournal(tmp_path).lease("run-1"):
            pass


async def test_two_journals_on_one_directory_share_each_runs_lease(tmp_path):
    """Two JsonlJournal objects in one process (two parts of an app) are two drivers too.
    The lock file stops the second; an error or a cancel in the first still frees the run."""
    first, second = JsonlJournal(tmp_path), JsonlJournal(tmp_path)
    async with asyncio.timeout(TIMEOUT_S):
        async with first.lease("run-1"):
            await refused_at_once(second.lease("run-1"))

        with pytest.raises(ValueError, match="a bug in the block"):
            async with first.lease("run-1"):
                raise ValueError("a bug in the block")
        async with second.lease("run-1"):
            pass

        await cancel_inside(first.lease("run-1"))
        async with second.lease("run-1"):
            pass


@pytest.mark.skipif(os.name != "posix", reason="POSIX file modes")
async def test_the_lock_file_is_private_and_is_never_deleted(tmp_path):
    """0600 like the logs. Deleting it after use would race a process that is just opening
    it: the two could then lock two different files and both drive the run."""
    journal = JsonlJournal(tmp_path)
    lock = beside(journal.path("run-1"), ".lock")
    async with asyncio.timeout(TIMEOUT_S):
        async with journal.lease("run-1"):
            assert stat.S_IMODE(lock.stat().st_mode) == 0o600
        assert lock.exists()


async def test_two_journals_can_take_turns_driving_a_run(tmp_path):
    """A lease starts from the file, never from what a journal knew before another one wrote,
    so a run can move between workers."""
    first, second = JsonlJournal(tmp_path), JsonlJournal(tmp_path)
    async with asyncio.timeout(TIMEOUT_S):
        async with first.lease("run-1"):
            for record in RECORDS[:3]:
                await first.append("run-1", record)
        async with second.lease("run-1"):
            for record in RECORDS[3:6]:
                await second.append("run-1", record)
        async with first.lease("run-1"):
            assert await first.load("run-1") == RECORDS[:6]
            for record in RECORDS[6:]:
                await first.append("run-1", record)
        assert await JsonlJournal(tmp_path).load("run-1") == RECORDS


# ---- JsonlJournal: the files on disk ---------------------------------------------------------


async def test_each_run_is_one_file_of_json_lines(tmp_path):
    """One file per run, one envelope per line, and every line ends with a newline."""
    async with asyncio.timeout(TIMEOUT_S):
        journal = JsonlJournal(tmp_path)
        for record in log_of("alpha", 3):
            await journal.append("alpha", record)
        await journal.append("beta", log_of("beta", 1)[0])

        assert sorted(p.name for p in tmp_path.iterdir()) == [
            f"alpha-{sha16('alpha')}.jsonl",
            f"beta-{sha16('beta')}.jsonl",
        ]
        data = journal.path("alpha").read_bytes()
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


async def test_text_that_utf8_cannot_encode_is_refused_and_nothing_is_written(tmp_path):
    """A lone surrogate (what os.fsdecode gives for a non-UTF-8 file name) cannot be stored as
    UTF-8 JSON. The agent cleans text where it enters; this is the safety net behind that:
    a clear LogError, never a pydantic error, and not one byte of the record on disk."""
    async with asyncio.timeout(TIMEOUT_S):
        journal = JsonlJournal(tmp_path)
        await journal.append("run-1", RECORDS[0])
        before = journal.path("run-1").read_bytes()
        listing = ToolFinished(turn=1, call_id="c1", name="list_files", output="report-\udcff.txt")
        with pytest.raises(LogError, match="cannot encode") as caught:
            await journal.append("run-1", Record(seq=1, event=listing))
        assert "clean_text" in str(caught.value)  # it says what to do about it
        assert journal.path("run-1").read_bytes() == before
        await journal.append("run-1", RECORDS[1])  # the journal still works


# ---- JsonlJournal: after a crash -------------------------------------------------------------

NEXT_LINE = dump_record(RECORDS[2]).encode()

TORN_TAILS = [
    pytest.param(NEXT_LINE[: len(NEXT_LINE) // 2], id="half a record"),
    pytest.param(NEXT_LINE[:1], id="one byte"),
    pytest.param(NEXT_LINE, id="a whole record whose newline never made it"),
    pytest.param(b"\x00" * 512, id="zeros a power cut can leave"),
]


@pytest.mark.parametrize("tail", TORN_TAILS)
async def test_load_leaves_out_a_cut_off_last_line_and_changes_nothing(tmp_path, tail):
    """A crash mid-append leaves a line with no newline. Nothing acted on it, so load leaves it
    out. load never cuts it from the file: to a reader, a write in progress looks the same."""
    async with asyncio.timeout(TIMEOUT_S):
        journal = JsonlJournal(tmp_path)
        for record in RECORDS[:2]:
            await journal.append("run-1", record)
        path = journal.path("run-1")
        crash_mid_write(path, tail)
        on_disk = path.read_bytes()

        assert await JsonlJournal(tmp_path).load("run-1") == RECORDS[:2]
        assert path.read_bytes() == on_disk


@pytest.mark.parametrize("tail", TORN_TAILS)
async def test_the_next_writer_moves_a_cut_off_line_to_the_torn_file(tmp_path, tail):
    """The journal that writes the run next cuts the line off, so its record starts on a clean
    line, and keeps the cut-off bytes in <file>.torn as evidence."""
    async with asyncio.timeout(TIMEOUT_S):
        journal = JsonlJournal(tmp_path)
        for record in RECORDS[:2]:
            await journal.append("run-1", record)
        path = journal.path("run-1")
        complete = path.read_bytes()
        crash_mid_write(path, tail)

        await JsonlJournal(tmp_path).append("run-1", RECORDS[2])
        assert path.read_bytes() == complete + NEXT_LINE + b"\n"
        assert beside(path, ".torn").read_bytes() == tail
        assert await JsonlJournal(tmp_path).load("run-1") == RECORDS[:3]


async def test_a_repair_makes_its_copy_durable_before_it_cuts_the_log(tmp_path, monkeypatch):
    """The cut destroys bytes, so their copy in <file>.torn, and the copy's name in the
    directory, are synced first. A power cut in between then loses nothing."""
    async with asyncio.timeout(TIMEOUT_S):
        journal = JsonlJournal(tmp_path)
        await journal.append("run-1", RECORDS[0])
        path = journal.path("run-1")
        crash_mid_write(path, b"half a line")
        synced: list[int] = []
        real_fsync = os.fsync

        def spy(fd):
            synced.append(os.fstat(fd).st_ino)
            real_fsync(fd)

        monkeypatch.setattr(os, "fsync", spy)
        await JsonlJournal(tmp_path).append("run-1", RECORDS[1])

    names = {
        path.stat().st_ino: "log",
        beside(path, ".torn").stat().st_ino: "torn",
        tmp_path.stat().st_ino: "directory",
    }
    assert [names[inode] for inode in synced] == ["torn", "directory", "log", "log", "directory"]


async def test_a_file_holding_only_a_cut_off_line_is_an_empty_run(tmp_path):
    """A crash during the very first append: no complete line, so no records. The first real
    append moves the cut-off bytes aside and starts the file again."""
    async with asyncio.timeout(TIMEOUT_S):
        journal = JsonlJournal(tmp_path)
        path = journal.path("run-1")
        crash_mid_write(path, GOOD_LINE.encode()[:30])

        assert await journal.load("run-1") == []
        assert path.read_bytes() == GOOD_LINE.encode()[:30]  # load changed nothing

        await journal.append("run-1", RECORDS[0])
        assert await JsonlJournal(tmp_path).load("run-1") == RECORDS[:1]
        assert beside(path, ".torn").read_bytes() == GOOD_LINE.encode()[:30]


async def test_a_zero_filled_last_line_that_ends_in_a_newline_is_a_cut_off_write(tmp_path):
    """After a power cut some file systems keep a write's new file size but not its data
    (ext4 with data=writeback; Pillai et al., OSDI 2014), so the last line reads as zeros
    that do end in a newline. That write was never acknowledged either: load leaves it out,
    and the next writer moves it aside."""
    async with asyncio.timeout(TIMEOUT_S):
        journal = JsonlJournal(tmp_path)
        for record in RECORDS[:3]:
            await journal.append("run-1", record)
        path = journal.path("run-1")
        lines = path.read_bytes().split(b"\n")[:-1]
        zeroed = b"\x00" * 40 + lines[-1][40:]
        path.write_bytes(b"\n".join([*lines[:-1], zeroed]) + b"\n")

        assert await JsonlJournal(tmp_path).load("run-1") == RECORDS[:2]
        await JsonlJournal(tmp_path).append("run-1", RECORDS[2])
        assert await JsonlJournal(tmp_path).load("run-1") == RECORDS[:3]
        assert beside(path, ".torn").read_bytes() == zeroed + b"\n"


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
        assert str(path) in str(caught.value)
        assert path.read_bytes() == damaged  # load never "repairs" real corruption


WHOLE_BUT_UNREADABLE = [
    pytest.param(
        json.dumps({**json.loads(dump_record(RECORDS[2])), "v": 2}).encode(),
        "schema version 2",
        id="a record from a newer schema version",
    ),
    pytest.param(b'{"v": 1, "seq": 2}', "does not match schema version 1", id="no event"),
    pytest.param(b"[" * 1_000_000 + b"]" * 1_000_000, "line 3 is corrupt", id="nested too deep"),
]


@pytest.mark.parametrize(("last", "message"), WHOLE_BUT_UNREADABLE)
async def test_a_last_line_that_is_json_is_refused_never_left_out(tmp_path, last, message):
    """Only a line that is not JSON at all can be a write cut off by a crash. A JSON line was
    written whole, maybe by a newer meshloop: leaving it out would silently lose an event."""
    async with asyncio.timeout(TIMEOUT_S):
        journal = JsonlJournal(tmp_path)
        for record in RECORDS[:2]:
            await journal.append("run-1", record)
        append_line(journal.path("run-1"), last)

        with pytest.raises(LogError) as caught:
            await JsonlJournal(tmp_path).load("run-1")
        assert "line 3" in str(caught.value)
        assert message in str(caught.value)


async def test_a_field_this_version_does_not_know_is_refused_by_name(tmp_path):
    """The schema policy (journal.py): a new field needs a new schema version. A writer that
    adds one anyway, here a "v1.1" worker, gets its log refused with a message that names the
    field, not misread and not dropped as a cut-off line."""
    async with asyncio.timeout(TIMEOUT_S):
        journal = JsonlJournal(tmp_path)
        for record in RECORDS:
            await journal.append("run-1", record)
        path = journal.path("run-1")
        lines = path.read_bytes().split(b"\n")[:-1]
        lines[-1] = lines[-1].replace(b'"answer":', b'"reasoning_tokens":12,"answer":')
        path.write_bytes(b"\n".join(lines) + b"\n")

        with pytest.raises(LogError) as caught:
            await JsonlJournal(tmp_path).load("run-1")
        assert f"line {len(RECORDS)}" in str(caught.value)
        assert "reasoning_tokens" in str(caught.value)
        assert "Extra inputs are not permitted" in str(caught.value)


async def test_a_reader_never_cuts_off_a_line_that_is_being_written(tmp_path, monkeypatch):
    """Another process that reads mid-write sees half a line. If it cut that off, the rest of
    the line would land as garbage and a record the writer acknowledged, a ToolStarted the
    agent then acts on, would be lost."""
    writer = JsonlJournal(tmp_path)
    async with asyncio.timeout(TIMEOUT_S):
        await writer.append("run-1", RECORDS[0])
        gate = GatedWrite(monkeypatch, half=True)
        append = asyncio.create_task(writer.append("run-1", RECORDS[1]))
        await gate.started()

        assert await JsonlJournal(tmp_path).load("run-1") == RECORDS[:1]  # the other process
        gate.release.set()
        await append  # acknowledged
        assert await JsonlJournal(tmp_path).load("run-1") == RECORDS[:2]


async def test_a_log_copied_from_another_run_is_refused(tmp_path):
    """A log's run_started names its run. A file copied or renamed to another run's name would
    otherwise answer for that run, so load and the writer both refuse it."""
    async with asyncio.timeout(TIMEOUT_S):
        journal = JsonlJournal(tmp_path)
        for record in RECORDS[:2]:
            await journal.append("run-1", record)
        shutil.copyfile(journal.path("run-1"), journal.path("run-2"))

        with pytest.raises(LogError, match="copied or renamed"):
            await journal.load("run-2")
        with pytest.raises(LogError, match="copied or renamed"):
            await journal.append("run-2", RECORDS[2])


# ---- JsonlJournal: run ids become file names -------------------------------------------------

FILE_NAMES = [
    pytest.param("run-1", "run-1", id="a plain id is its own prefix"),
    pytest.param(
        "9b2d4c1e0f8a4e6b8c3d2a1f0e9d8c7b",
        "9b2d4c1e0f8a4e6b8c3d2a1f0e9d8c7b",
        id="uuid4 hex, the Agent's default, is its own prefix",
    ),
    pytest.param("Order-7", "order-7", id="upper case is lowered"),
    pytest.param("tenant/42", "tenant_42", id="a slash becomes an underscore"),
    pytest.param("..", "run", id="only dots: the prefix falls back to run"),
    pytest.param("", "run", id="empty"),
    pytest.param(".env.", "env", id="no dot at either end, so no hidden file"),
    pytest.param("x" * 200, "x" * 48, id="cut to 48 characters"),
    pytest.param("नमस्ते-🙂", "______-_", id="each character outside a-z 0-9 . _ - is replaced"),
    pytest.param("a\udcffb", "a_b", id="a lone surrogate is hashed, not refused"),
]


@pytest.mark.parametrize(("run_id", "prefix"), FILE_NAMES)
async def test_a_run_file_is_a_readable_prefix_and_a_hash_of_the_exact_id(tmp_path, run_id, prefix):
    """The hash keeps two ids apart; the prefix lets a person find a run by its id."""
    assert JsonlJournal(tmp_path).path(run_id) == tmp_path / f"{prefix}-{sha16(run_id)}.jsonl"


UNSAFE_RUN_IDS = [
    pytest.param("../x", id="parent directory"),
    pytest.param("../../etc/passwd", id="deeper traversal"),
    pytest.param("a/b", id="slash"),
    pytest.param("/tmp/abs", id="absolute path"),
    pytest.param("a\\b", id="backslash"),
    pytest.param(".", id="dot"),
    pytest.param("..", id="dot dot"),
    pytest.param("a" * 129, id="129 chars"),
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
        assert re.fullmatch(r"[a-z0-9._-]+-[0-9a-f]{16}\.jsonl", path.name)  # plain characters
        assert len(path.name) <= 255  # the longest name APFS, ext4 and NTFS accept

        await journal.append(run_id, log_of(run_id, 1)[0])
        assert await JsonlJournal(directory).load(run_id) == log_of(run_id, 1)
        assert [p for p in tmp_path.rglob("*") if p.is_file()] == [path]  # nothing went elsewhere


DIFFERENT_RUN_IDS = [
    pytest.param("a/b", "a_b", id="slash vs underscore"),
    pytest.param(".", "..", id="dot vs dot dot"),
    pytest.param("x" * 200, "x" * 201, id="two long ids"),
    pytest.param("Order-7", "order-7", id="ids that differ only in case"),
    pytest.param("a/b", JsonlJournal(".").path("a/b").stem, id="an id that spells another's file"),
]


@pytest.mark.parametrize(("first", "second"), DIFFERENT_RUN_IDS)
async def test_two_different_run_ids_never_share_a_file(tmp_path, first, second):
    """Runs that share a file mix their events; names are compared ignoring case, as macOS does."""
    journal = JsonlJournal(tmp_path)
    assert journal.path(first).name.casefold() != journal.path(second).name.casefold()


async def test_an_id_that_spells_another_runs_file_name_gets_its_own_log(tmp_path):
    """A client that picks run ids must not open another run's log by naming its file."""
    journal = JsonlJournal(tmp_path)
    victim = "tenant-a/lead-42"
    alias = journal.path(victim).stem
    async with asyncio.timeout(TIMEOUT_S):
        for record in log_of(victim, 3):
            await journal.append(victim, record)
        assert await journal.load(alias) == []
        await journal.append(alias, log_of(alias, 1)[0])
        assert await journal.load(victim) == log_of(victim, 3)
        assert await journal.load(alias) == log_of(alias, 1)


async def test_ids_that_differ_only_in_case_are_two_runs(tmp_path):
    """APFS (macOS) and NTFS (Windows) ignore case in file names. Run ids must not: order
    numbers, user names and emails often differ only in case."""
    journal = JsonlJournal(tmp_path)
    async with asyncio.timeout(TIMEOUT_S):
        await journal.append("CaseRun", log_of("CaseRun", 1)[0])
        await journal.append("caserun", log_of("caserun", 1)[0])
        assert await journal.load("CaseRun") == log_of("CaseRun", 1)
        assert await journal.load("caserun") == log_of("caserun", 1)


# ---- JsonlJournal: one writer's view of the file ----------------------------------------------


async def race_for_seq_1(journal: JsonlJournal) -> tuple[list[object], list[Record]]:
    """Two appends at seq 1 at once, with different events: what two drivers of one run do."""
    await journal.append("run-1", RECORDS[0])
    contenders = [
        Record(seq=1, event=RunFinished(stop_reason=StopReason.ANSWER, answer=answer))
        for answer in ("A", "B")
    ]
    outcomes = await asyncio.gather(
        *(journal.append("run-1", record) for record in contenders), return_exceptions=True
    )
    return outcomes, contenders


async def test_two_appends_racing_for_one_seq_store_one_and_refuse_the_other(tmp_path):
    """The check and the write happen together, under the run's lock: exactly one wins."""
    async with asyncio.timeout(TIMEOUT_S):
        outcomes, _ = await race_for_seq_1(JsonlJournal(tmp_path))
    assert sorted(type(outcome).__name__ for outcome in outcomes) == ["LogError", "NoneType"]


async def test_after_two_appends_race_for_one_seq_the_log_still_loads(tmp_path):
    """The loser writes nothing, so the run can still be read and resumed."""
    async with asyncio.timeout(TIMEOUT_S):
        outcomes, contenders = await race_for_seq_1(JsonlJournal(tmp_path))
        winner = contenders[outcomes.index(None)]
        assert await JsonlJournal(tmp_path).load("run-1") == [RECORDS[0], winner]


async def test_two_appends_to_one_run_in_one_process_take_turns(tmp_path, monkeypatch):
    """Two tasks that write one run without the lease still cannot interleave their appends:
    the second waits for the first, then finds its seq taken. Interleaved, both would pass
    the size check before either wrote, and the log would hold two lines with seq 1."""
    journal = JsonlJournal(tmp_path)
    first_says, second_says = (
        Record(seq=1, event=RunFinished(stop_reason=StopReason.ANSWER, answer=answer))
        for answer in ("first", "second")
    )
    async with asyncio.timeout(TIMEOUT_S):
        await journal.append("run-1", RECORDS[0])
        with monkeypatch.context() as patch:
            gate = GatedWrite(patch)
            first = asyncio.create_task(journal.append("run-1", first_says))
            await gate.started()
            second = asyncio.create_task(journal.append("run-1", second_says))
            # Not a synchronisation: while the first append holds the run, the second cannot
            # end however long it is given. The wait only gives a missing lock time to show.
            done, _ = await asyncio.wait([second], timeout=0.2)
            assert not done
            gate.release.set()
            await first
            with pytest.raises(LogError, match="already holds a different event"):
                await second
        assert await JsonlJournal(tmp_path).load("run-1") == [RECORDS[0], first_says]


async def test_a_second_journal_cannot_append_at_a_seq_the_first_took(tmp_path):
    """Two worker processes, modelled by two journals on one directory: the second one's first
    append reads the file, so it sees seq 1 is taken."""
    p1, p2 = JsonlJournal(tmp_path), JsonlJournal(tmp_path)
    p1_says = Record(seq=1, event=RunFinished(stop_reason=StopReason.ANSWER, answer="p1"))
    p2_says = Record(seq=1, event=RunFinished(stop_reason=StopReason.ANSWER, answer="p2"))
    async with asyncio.timeout(TIMEOUT_S):
        await p1.append("run-1", RECORDS[0])
        assert len(await p2.load("run-1")) == 1
        await p1.append("run-1", p1_says)
        with pytest.raises(LogError):
            await p2.append("run-1", p2_says)
        assert await JsonlJournal(tmp_path).load("run-1") == [RECORDS[0], p1_says]


@pytest.mark.parametrize("seq", [1, 2], ids=["the seq it thinks is next", "the seq after"])
async def test_a_journal_that_did_not_write_the_last_line_writes_nothing_after_it(tmp_path, seq):
    """Before each append the journal checks the file has the size it last saw. Here the
    second journal still believes seq 1 is free; without the check it would add a second
    seq 1 line, and the log could never be read again. The error names the real cause, not
    a gap that exists only in the second journal's old view."""
    first, second = JsonlJournal(tmp_path), JsonlJournal(tmp_path)
    async with asyncio.timeout(TIMEOUT_S):
        await first.append("run-1", RECORDS[0])
        await second.append("run-1", RECORDS[0])  # a retry: second now knows the file too
        await first.append("run-1", RECORDS[1])
        path = first.path("run-1")
        before = path.read_bytes()

        with pytest.raises(LogError, match="another writer has changed it"):
            await second.append("run-1", RECORDS[seq])
        assert path.read_bytes() == before

        for record in RECORDS[1:3]:  # reads the file again: seq 1 is now a no-op retry
            await second.append("run-1", record)
        assert await JsonlJournal(tmp_path).load("run-1") == RECORDS[:3]


async def test_the_writer_answers_load_from_memory_until_someone_else_writes(tmp_path, monkeypatch):
    """While a journal writes a run, load returns its own copy and leaves the file alone. Once
    the file holds something it did not write, load reads the file instead."""
    journal = JsonlJournal(tmp_path)
    path = journal.path("run-1")
    opened: list[str] = []
    real_open = os.open

    def spy(file, *args, **kwargs):
        opened.append(os.fspath(file))
        return real_open(file, *args, **kwargs)

    async with asyncio.timeout(TIMEOUT_S):
        for record in RECORDS[:2]:
            await journal.append("run-1", record)
        monkeypatch.setattr(os, "open", spy)
        assert await journal.load("run-1") == RECORDS[:2]
        assert os.fspath(path) not in opened

        await JsonlJournal(tmp_path).append("run-1", RECORDS[2])  # another writer
        assert await journal.load("run-1") == RECORDS[:3]


async def test_reading_a_run_while_it_is_written_does_not_break_the_writer(tmp_path, monkeypatch):
    """A status page that calls load() during an append must not change what the writer
    believes: the writer's next append still continues after its own last record."""
    journal = JsonlJournal(tmp_path)
    async with asyncio.timeout(TIMEOUT_S):
        await journal.append("run-1", RECORDS[0])
        with monkeypatch.context() as patch:
            gate = GatedWrite(patch)
            writer = asyncio.create_task(journal.append("run-1", RECORDS[1]))
            await gate.started()
            reader = asyncio.create_task(journal.load("run-1"))
            gate.release.set()
            await writer
        assert await reader == RECORDS[:2]  # with the append that was under way, never half
        await journal.append("run-1", RECORDS[2])
        assert await JsonlJournal(tmp_path).load("run-1") == RECORDS[:3]


async def test_a_cancelled_append_lands_before_the_cancel_does(tmp_path, monkeypatch):
    """task.cancel() cannot stop a thread that is writing. The append waits for it, so when the
    CancelledError arrives the record is on disk and the journal knows it: a run resumed
    straight after a cancel never writes the same seq twice."""
    journal = JsonlJournal(tmp_path)
    async with asyncio.timeout(TIMEOUT_S):
        await journal.append("run-1", RECORDS[0])
        with monkeypatch.context() as patch:
            gate = GatedWrite(patch)
            append = asyncio.create_task(journal.append("run-1", RECORDS[1]))
            await gate.started()
            append.cancel()
            for _ in range(5):  # let the loop deliver the cancel
                await asyncio.sleep(0)
            assert not append.done()  # still waiting for its write
            gate.release.set()
            with pytest.raises(asyncio.CancelledError):
                await append

        assert await JsonlJournal(tmp_path).load("run-1") == RECORDS[:2]
        await journal.append("run-1", RECORDS[2])  # continues after the record that landed
        assert await JsonlJournal(tmp_path).load("run-1") == RECORDS[:3]


async def test_a_finished_run_is_forgotten(tmp_path):
    """A long-lived server writes many runs; once a run_finished is stored, nothing of that run
    stays in memory. (The check reads a private field: memory is not visible through the API.)"""
    journal = JsonlJournal(tmp_path)
    async with asyncio.timeout(TIMEOUT_S):
        for i in range(20):
            for record in log_of(f"run-{i}"):
                await journal.append(f"run-{i}", record)
        assert journal._slots == {}


async def test_a_run_whose_lease_ended_is_forgotten(tmp_path):
    """A paused run has no run_finished yet, and may wait for a person for days. Its lease
    ending is enough: the next lease reads the file again anyway."""
    journal = JsonlJournal(tmp_path)
    async with asyncio.timeout(TIMEOUT_S):
        async with journal.lease("run-1"):
            for record in RECORDS[:3]:
                await journal.append("run-1", record)
        assert journal._slots == {}


# ---- JsonlJournal: when a write fails ---------------------------------------------------------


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


@pytest.mark.parametrize("fault", WRITE_FAULTS)
async def test_retrying_a_failed_append_leaves_a_loadable_log(tmp_path, monkeypatch, fault):
    """journal.py promises retries are safe: a failed append raises LogError (caused by the
    OSError), and retrying it stores the record exactly once."""
    async with asyncio.timeout(TIMEOUT_S):
        journal = JsonlJournal(tmp_path)
        await journal.append("run-1", RECORDS[0])
        with monkeypatch.context() as patch:
            fault(patch)
            with pytest.raises(LogError) as caught:
                await journal.append("run-1", RECORDS[1])
        assert isinstance(caught.value.__cause__, OSError)

        await journal.append("run-1", RECORDS[1])  # the retry, once the disk is healthy again
        assert await JsonlJournal(tmp_path).load("run-1") == RECORDS[:2]


async def test_a_failed_append_takes_back_the_part_it_wrote(tmp_path, monkeypatch):
    """Half a line glued to the front of the retry would corrupt the log for good, so a failed
    write is cut off again before the error is raised."""
    async with asyncio.timeout(TIMEOUT_S):
        journal = JsonlJournal(tmp_path)
        await journal.append("run-1", RECORDS[0])
        path = journal.path("run-1")
        before = path.read_bytes()
        with monkeypatch.context() as patch:
            disk_full_half_way(patch)
            with pytest.raises(LogError, match="No space left on device"):
                await journal.append("run-1", RECORDS[1])
        assert path.read_bytes() == before

        await journal.append("run-1", RECORDS[1])
        assert [r.seq for r in await JsonlJournal(tmp_path).load("run-1")] == [0, 1]


async def test_a_failed_fsync_is_never_retried(tmp_path, monkeypatch):
    """After a failed fsync the kernel may already have dropped the data it could not write,
    and a second fsync can then report success for it (PostgreSQL's "fsyncgate"). So the
    journal never syncs again and hopes: it cuts the line off and raises."""
    async with asyncio.timeout(TIMEOUT_S):
        journal = JsonlJournal(tmp_path)
        await journal.append("run-1", RECORDS[0])
        path = journal.path("run-1")
        before = path.read_bytes()
        attempts = []

        def fsync(fd):
            attempts.append(fd)
            raise OSError(errno.EIO, "Input/output error")

        with monkeypatch.context() as patch:
            patch.setattr(os, "fsync", fsync)
            with pytest.raises(LogError):
                await journal.append("run-1", RECORDS[1])
        assert len(attempts) == 1
        assert path.read_bytes() == before


# ---- JsonlJournal: durability ----------------------------------------------------------------


async def test_every_append_is_fsynced_and_a_new_files_directory_once(tmp_path, monkeypatch):
    """Durable on return: fsync the file every time, and its directory once so the new name survives."""
    synced = spy_on_fsync(monkeypatch)
    async with asyncio.timeout(TIMEOUT_S):
        journal = JsonlJournal(tmp_path)
        for record in RECORDS[:3]:
            await journal.append("run-1", record)
        assert synced == ["file", "dir", "file", "file"]

        await journal.append("run-1", RECORDS[2])  # a retried write stores nothing, syncs nothing
        assert synced == ["file", "dir", "file", "file"]


async def test_each_journal_syncs_the_directory_on_its_first_append_to_a_run(tmp_path, monkeypatch):
    """A writer that died between its file fsync and its directory fsync left a name that a
    power cut can still erase. So every journal syncs the directory on its first append to a
    run, not only the one that created the file."""
    async with asyncio.timeout(TIMEOUT_S):
        await JsonlJournal(tmp_path).append("run-1", RECORDS[0])
        synced = spy_on_fsync(monkeypatch)
        restarted = JsonlJournal(tmp_path)
        for record in RECORDS[1:3]:
            await restarted.append("run-1", record)
    assert synced == ["file", "dir", "file"]


async def test_a_retry_that_a_new_journal_confirms_is_made_durable_first(tmp_path, monkeypatch):
    """The writer before may have died between its write and its fsync, so a line can sit in
    the page cache only. A journal that confirms a retry of it syncs the file and the
    directory first, once, because the protocol says an append is durable when it returns."""
    async with asyncio.timeout(TIMEOUT_S):
        for record in RECORDS[:2]:
            await JsonlJournal(tmp_path).append("run-1", record)
        synced = spy_on_fsync(monkeypatch)
        restarted = JsonlJournal(tmp_path)
        for record in RECORDS[:2]:
            await restarted.append("run-1", record)  # retries: nothing new to store
    assert synced == ["file", "dir"]


async def test_new_directories_are_synced_into_their_parents(tmp_path, monkeypatch):
    """A new directory survives a power cut only once the directory holding it is synced, so
    each directory the journal creates is synced into its parent, then the new file's name."""
    synced_dirs: list[int] = []
    real_fsync = os.fsync

    def spy(fd):
        info = os.fstat(fd)
        if stat.S_ISDIR(info.st_mode):
            synced_dirs.append(info.st_ino)
        real_fsync(fd)

    monkeypatch.setattr(os, "fsync", spy)
    async with asyncio.timeout(TIMEOUT_S):
        await JsonlJournal(tmp_path / "a" / "b").append("run-1", RECORDS[0])
    inodes = [p.stat().st_ino for p in (tmp_path, tmp_path / "a", tmp_path / "a" / "b")]
    assert synced_dirs == inodes


async def test_full_fsync_works_on_this_platform(tmp_path, monkeypatch):
    """full_fsync=True must not fail here; on macOS it must send F_FULLFSYNC, which empties the
    drive cache, for every append and for the directory as well."""
    fcntl = journal_module.fcntl
    if fcntl is None:
        pytest.skip("this platform has no fcntl module")
    commands = []
    real_fcntl = fcntl.fcntl

    def spy(fd, command, *args):
        kind = "dir" if stat.S_ISDIR(os.fstat(fd).st_mode) else "file"
        commands.append((kind, command))
        return real_fcntl(fd, command, *args)

    monkeypatch.setattr(fcntl, "fcntl", spy)
    async with asyncio.timeout(TIMEOUT_S):
        journal = JsonlJournal(tmp_path, full_fsync=True)
        for record in RECORDS[:3]:
            await journal.append("run-1", record)
        assert await JsonlJournal(tmp_path).load("run-1") == RECORDS[:3]
    # Where F_FULLFSYNC does not exist (Linux), full_fsync falls back to a plain fsync.
    if hasattr(fcntl, "F_FULLFSYNC"):
        full = fcntl.F_FULLFSYNC
        assert commands == [("file", full), ("dir", full), ("file", full), ("file", full)]
    else:
        assert commands == []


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


@pytest.mark.skipif(not hasattr(os, "O_NOFOLLOW"), reason="needs O_NOFOLLOW")
async def test_a_symbolic_link_at_a_logs_path_is_refused_not_followed(tmp_path):
    """Whoever can write to the journal directory could plant a link to another file. An
    append must not write through it."""
    async with asyncio.timeout(TIMEOUT_S):
        journal = JsonlJournal(tmp_path / "runs")
        (tmp_path / "runs").mkdir()
        victim = tmp_path / "victim.txt"
        victim.write_bytes(b"keep me\n")
        journal.path("run-1").symlink_to(victim)

        with pytest.raises(LogError):
            await journal.append("run-1", RECORDS[0])
        assert victim.read_bytes() == b"keep me\n"


async def test_journal_files_are_opened_without_following_links_or_leaking_to_children(
    tmp_path, monkeypatch
):
    """Every log, lock and torn file is opened with O_NOFOLLOW and O_CLOEXEC (and O_BINARY on
    Windows), where the platform has them: a program a tool starts must not inherit them."""
    wanted = 0
    for name in ("O_BINARY", "O_NOFOLLOW", "O_CLOEXEC"):
        wanted |= getattr(os, name, 0)
    flags: list[int] = []
    real_open = os.open

    def spy(file, flag, *args, **kwargs):
        if not os.path.isdir(file):
            flags.append(flag)
        return real_open(file, flag, *args, **kwargs)

    monkeypatch.setattr(os, "open", spy)
    async with asyncio.timeout(TIMEOUT_S):
        journal = JsonlJournal(tmp_path)
        path = journal.path("run-1")
        await journal.append("run-1", RECORDS[0])
        crash_mid_write(path, b"half a line")
        async with JsonlJournal(tmp_path).lease("run-1"):
            await JsonlJournal(tmp_path).append("run-1", RECORDS[1])  # repairs: a torn file
        await JsonlJournal(tmp_path).load("run-1")
    assert len(flags) >= 6
    assert all(flag & wanted == wanted for flag in flags)


# ---- JsonlJournal: its own threads -----------------------------------------------------------


async def test_journal_work_never_waits_behind_asyncios_default_threads(tmp_path, monkeypatch):
    """Sync tools that time out keep their threads in asyncio's default executor. If fsyncs
    queued behind them, a hung tool would stop the log, so the journal has its own threads."""
    names = []
    real_fsync = os.fsync

    def spy(fd):
        names.append(threading.current_thread().name)
        real_fsync(fd)

    monkeypatch.setattr(os, "fsync", spy)
    loop = asyncio.get_running_loop()
    hung_tools = ThreadPoolExecutor(max_workers=1)
    loop.set_default_executor(hung_tools)
    release = threading.Event()
    hung = loop.run_in_executor(None, release.wait, 3 * TIMEOUT_S)  # holds the only thread
    try:
        async with asyncio.timeout(TIMEOUT_S):
            journal = JsonlJournal(tmp_path)
            for record in RECORDS[:3]:
                await journal.append("run-1", record)
            assert await journal.load("run-1") == RECORDS[:3]
    finally:
        release.set()
        await hung
    assert names and all(name.startswith("meshloop-journal") for name in names)


async def test_close_does_not_wait_and_the_journal_keeps_working(tmp_path, monkeypatch):
    """close() stops the journal's threads without waiting for a write in progress; that write
    still lands, and a journal used after close() starts new threads."""
    journal = JsonlJournal(tmp_path)
    async with asyncio.timeout(TIMEOUT_S):
        await journal.append("run-1", RECORDS[0])
        with monkeypatch.context() as patch:
            gate = GatedWrite(patch)
            append = asyncio.create_task(journal.append("run-1", RECORDS[1]))
            await gate.started()
            journal.close()  # returns while the write still waits
            gate.release.set()
            await append
        await journal.append("run-1", RECORDS[2])
        journal.close()
        assert await journal.load("run-1") == RECORDS[:3]
    assert gate.released_in_time == [True]  # had close() waited, the gate would have timed out


# ---- The golden log --------------------------------------------------------------------------

GOLDEN_V1 = Path(__file__).parent / "data" / "golden-v1.jsonl"


async def test_the_golden_v1_log_still_loads(tmp_path):
    """A log written by meshloop's schema version 1 must load, and fold, in every later version.

    NEVER EDIT tests/sdk/data/golden-v1.jsonl. If a change makes this test fail, that change
    breaks the log format: it needs a new schema version and a reader that converts version
    1 logs, not a new golden file. The log is one run that pauses for an approval, starts a
    side-effecting call (its ToolStarted carries the idempotency key), loses that call to a
    crash, pauses to ask a person what it did, gets its outcome reported, and finishes with
    an answer.
    """
    journal = JsonlJournal(tmp_path)
    shutil.copyfile(GOLDEN_V1, journal.path("golden-v1"))
    async with asyncio.timeout(TIMEOUT_S):
        records = await journal.load("golden-v1")
    state = RunState.from_events([r.event for r in records])

    assert [r.event.type for r in records] == [
        "run_started",
        "model_responded",
        "approval_requested",
        "approval_decided",
        "tool_started",
        "tool_finished",
        "outcome_requested",
        "tool_finished",
        "model_responded",
        "run_finished",
    ]
    assert state.started is not None
    assert state.started.input == "Refund order 7 if it arrived broken."
    assert state.started.system == "You handle refunds for a small shop."
    assert list(state.outcome_requests) == ["call_2"]
    nonce = state.started.nonce
    assert nonce == "5f0c6a2e9b7d4c18a3e1f2b4c6d8e0a1"
    assert list(state.requested) == ["call_2"] and state.decisions == {"call_2": True}
    key = state.started_calls["call_2"].idempotency_key
    assert key == idempotency_key("golden-v1", "call_2", nonce)  # a resumed call keeps its key
    refund = state.turns[0].results["call_2"]
    assert refund.reported and refund.output == "refund rf_7 was issued"
    assert state.turns[0].results["call_1"].reported is False
    assert len(state.turns) == 2
    assert state.usage == Usage(
        input_tokens=2000, output_tokens=80, cache_read_tokens=1408, cache_write_tokens=256
    )
    assert state.cost_usd == pytest.approx(0.0015) and state.cost_known
    assert state.finished is not None and state.finished.stop_reason is StopReason.ANSWER
    assert state.finished.answer == "Order 7 arrived broken, so I refunded $25."
    assert [r.at for r in records] == [T0 + 30 * seq for seq in range(10)]
