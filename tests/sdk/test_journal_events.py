"""Tests for how a run's event log is stored: events.py (the record format) and journal.py
(where the records are kept).

What these tests pin down
* A run is an append-only list of records. Each record is one JSON envelope,
  {"v": 1, "seq": N, "at": <unix seconds>, "event": {"type": ..., ...}}.
* Both journals keep the same write rule: the stored event again at its seq is a no-op (a
  retried write), a different event there is a conflict, a seq below 0 or past the end is
  refused, and a first run_started must name its own run. Both have a lease, so only one
  caller drives a run at a time.
* JsonlJournal adds crash safety. One file per run, <prefix>-<hash>.jsonl, and a sync on
  every append (F_FULLFSYNC on macOS). Each line ends with a CRC-32 of itself, so damage
  is an error, never a quietly different record. load only reads: it leaves out a last
  line that a crash cut off. The journal that writes the run next moves that line to
  <file>.torn and cuts it from the log. The writer checks the file's size before each
  write, and on POSIX a writer without the lease locks the log while it writes, so a
  second writer is refused instead of slipping a line in. The lease is a lock file, and on
  POSIX a lock on the log as well, so it also stops other processes. A storage failure is a
  StorageError, caused by the OSError; any other bad log is a plain LogError.
* tests/sdk/data holds version 1 logs that must load in every later version: golden-v1.jsonl
  and the golden-v1-shapes-*.jsonl logs, and a snapshot of the record schema.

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
import inspect
import io
import json
import math
import os
import re
import shutil
import signal
import stat
import sys
import threading
import time
import typing
import zlib
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from pydantic import TypeAdapter, ValidationError

import meshloop.journal as journal_module
from meshloop import Agent, tool
from meshloop.context import handle_for
from meshloop.errors import LogError, RunBusyError, StorageError
from meshloop.events import (
    AnswerRejected,
    ApprovalDecided,
    ApprovalRequested,
    CancelRequested,
    ChildrenWaiting,
    CompactionFailed,
    CompactionRequested,
    ContextCompacted,
    Event,
    LimitsRaised,
    ModelFailed,
    ModelRequested,
    ModelResponded,
    OutcomeRequested,
    Record,
    RunFinished,
    RunPaused,
    RunPickedUp,
    RunResumed,
    RunStarted,
    StopRequested,
    ToolErrorKind,
    ToolFinished,
    ToolOutputStored,
    ToolReserved,
    ToolSpent,
    ToolStarted,
    VerdictKind,
    WaitingChild,
    dump_record,
    load_record,
)
from meshloop.journal import Journal, JsonlJournal, LeasingJournal, MemoryJournal
from meshloop.journal_sqlite import SqliteJournal
from meshloop.state import RunState
from meshloop.testing import FakeLLM, call, calls
from meshloop.tools import idempotency_key
from meshloop.types import (
    AssistantMessage,
    OutsideSpan,
    RunLimits,
    StopReason,
    ToolCall,
    Usage,
)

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
    ToolOutputStored(
        turn=1,
        call_id="call_1",
        name="get_price",
        handle=handle_for("run-1", "call_1"),
        text="4.0",
        duration_ms=3.25,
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
    CompactionRequested(turn=2, through_turn=1, reserved_usd=0.00095, attempt_id="b2f0" * 8),
    CompactionFailed(
        turn=2,
        error="model call failed: HTTP 503 from https://api.groq.com/openai/v1: overloaded",
        status=503,
        retryable=True,
        lost_attempts=1,
        replied=False,
        usage=None,
        cost_usd=None,
        model=None,
    ),
    CompactionRequested(turn=2, through_turn=1, reserved_usd=0.00095, attempt_id="c4d8" * 8),
    ContextCompacted(
        turn=2,
        through_turn=1,
        summary="A cable costs $4.0. Ops was sent an email about 3 cables.",
        actions=("- turn 1: send_email({}) -> Sent",),
        usage=Usage(input_tokens=1500, output_tokens=30, cache_read_tokens=1280),
        cost_usd=0.00011,
        model="llama-3.3-70b-versatile",
        latency_ms=300.0,
        lost_attempts=0,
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
        cache_safe=False,  # the summary replaced the history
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
        ApprovalDecided(call_id="call_2", approved=False, note="too much", retry=True, by="ana"),
        id="approval denied, with why and by whom",
    ),
    pytest.param(
        RunPaused(turn=1, call_ids=("call_1", "call_2"), kind="approval"), id="run_paused"
    ),
    pytest.param(
        StopRequested(turn=1, stop_reason=StopReason.CANCELLED, reason="the desk is closed"),
        id="stop_requested",
    ),
    pytest.param(
        ToolFinished(
            turn=1,
            call_id="call_9",
            name="get_price",
            output="no money left",
            stop=StopReason.BUDGET,
        ),
        id="tool_finished that stopped the run",
    ),
    pytest.param(AnswerRejected(turn=3, feedback="Answer with JSON."), id="answer_rejected"),
    pytest.param(LimitsRaised(limits=RunLimits(budget_usd=2.5)), id="limits_raised"),
    pytest.param(
        LimitsRaised(limits=RunLimits(), by_parent=True, share_usd=0.25),
        id="limits_raised by the run that called this one",
    ),
    pytest.param(
        ToolReserved(turn=1, call_id="call_9", reserved_usd=0.25, attempt_id="d4" * 16),
        id="tool_reserved",
    ),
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
    pytest.param(
        ModelFailed(turn=3, error="too long", status=400, retryable=False, too_long=True),
        id="model_failed as too long",
    ),
    pytest.param(
        CompactionRequested(turn=3, through_turn=2, reserved_usd=None, attempt_id="d5" * 16),
        id="compaction_requested whose worst case cannot be bounded",
    ),
    pytest.param(
        CompactionFailed(
            turn=3,
            error="it has no text",
            status=None,
            retryable=False,
            lost_attempts=0,
            replied=True,
            usage=Usage(input_tokens=1500, output_tokens=1, cache_read_tokens=1280),
            cost_usd=0.00011,
            model="llama-3.3-70b-versatile",
        ),
        id="compaction_failed on an unusable reply",
    ),
    pytest.param(
        ContextCompacted(
            turn=3,
            through_turn=2,
            summary="Nothing yet.",
            actions=(),
            usage=None,
            cost_usd=None,
            model=None,
            latency_ms=0.0,
            lost_attempts=1,
        ),
        id="context_compacted with no actions, usage, cost or model",
    ),
    pytest.param(CancelRequested(), id="cancel_requested"),
    pytest.param(
        RunPickedUp(pickups=2, child_records=7, attempt_id="b7" * 16),
        id="run_picked_up for the second time in a row",
    ),
    pytest.param(RunResumed(attempt_id="c8" * 16), id="run_resumed"),
    pytest.param(
        ToolFinished(
            turn=1,
            call_id="call_2",
            name="send_email",
            output="Error (did_not_happen): the mail server refused it",
            error="did_not_happen",
            verdict="did_not_happen",
            verified=True,
        ),
        id="tool_finished whose result the tool's check gave",
    ),
    pytest.param(
        ToolSpent(turn=1, call_id="call_2", cost_usd=0.002, child_run_id=None),
        id="tool_spent by an attempt that was cut off",
    ),
    pytest.param(
        ToolSpent(turn=1, call_id="call_2", cost_usd=None, child_run_id="run-2"),
        id="tool_spent, an unknown amount, by a run it started",
    ),
    pytest.param(
        ChildrenWaiting(
            turn=1,
            children=(
                WaitingChild(
                    call_id="call_1",
                    run_id="run-2",
                    stop_reason=StopReason.NEEDS_APPROVAL,
                    note=None,
                ),
                WaitingChild(call_id="call_2", run_id="run-3", stop_reason=None, note="busy"),
            ),
        ),
        id="children_waiting",
    ),
    pytest.param(
        ToolFinished(
            turn=1,
            call_id="call_2",
            name="billing",
            output="Error (exception): the agent ended with budget and no answer.",
            error="exception",
            cost_usd=None,
            child_run_id="run-2",
            partly_done=True,
        ),
        id="tool_finished of an agent that failed after it had acted",
    ),
    pytest.param(
        RunStarted(
            run_id="run-2",
            input="Handle this: hello",
            model="fake",
            fingerprint="3f" * 32,
            limits=RunLimits(),
            parent_run_id="run-1",
            parent_call_id="call_2",
            outside=(OutsideSpan(start=13, end=18, source="email"),),
        ),
        id="run_started by a call of another run, with outside text",
    ),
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


def seal(record_json: bytes) -> bytes:
    """A record's JSON as JsonlJournal stores it, without the newline: still one JSON object,
    whose last key, "crc", is the CRC-32 of the bytes before it. Written here from that
    description, not taken from journal.py, so that the two have to agree."""
    head = record_json[:-1]  # without the closing brace
    return head + b',"crc":"' + f"{zlib.crc32(head):08x}".encode() + b'"}'


def unseal(line: bytes) -> bytes:
    """The record's JSON in a stored line: the checksum taken off."""
    head, key, _ = line.rpartition(b',"crc":"')
    assert key, f"no checksum in {line[:60]!r}"
    return head + b"}"


def stored_line(record: Record) -> bytes:
    """The line JsonlJournal writes for `record`, newline included."""
    return seal(dump_record(record).encode()) + b"\n"


FCNTL = journal_module.fcntl  # None on Windows
FULL_FSYNC = getattr(FCNTL, "F_FULLFSYNC", None)  # macOS only


def on_each_sync(monkeypatch: pytest.MonkeyPatch, note: Callable[[int], object]) -> list[object]:
    """Call note(fd) for each sync the journal makes, whether a plain fsync or F_FULLFSYNC (the
    default on macOS), and return what it said, in order."""
    noted: list[object] = []
    real_fsync = os.fsync

    def fsync(fd):
        real_fsync(fd)
        noted.append(note(fd))

    monkeypatch.setattr(os, "fsync", fsync)
    if FULL_FSYNC is not None:
        real_fcntl = FCNTL.fcntl

        def fcntl(fd, command, *args):
            result = real_fcntl(fd, command, *args)
            if command == FULL_FSYNC:
                noted.append(note(fd))
            return result

        monkeypatch.setattr(FCNTL, "fcntl", fcntl)
    return noted


def is_directory(fd: int) -> bool:
    return stat.S_ISDIR(os.fstat(fd).st_mode)


def spy_on_fsync(monkeypatch: pytest.MonkeyPatch) -> list[object]:
    """Record each sync as "file" or "dir", in order."""
    return on_each_sync(monkeypatch, lambda fd: "dir" if is_directory(fd) else "file")


def fail_syncs(
    patch: pytest.MonkeyPatch,
    error: int = errno.EIO,
    *,
    only: Callable[[int], bool] = lambda fd: True,
) -> list[int]:
    """Make each sync (fsync or F_FULLFSYNC) of a file for which only(fd) holds raise
    OSError(error), as a failing disk does. Returns the fds of the failed attempts."""
    attempts: list[int] = []
    real_fsync = os.fsync

    def fsync(fd):
        if only(fd):
            attempts.append(fd)
            raise OSError(error, os.strerror(error))
        real_fsync(fd)

    patch.setattr(os, "fsync", fsync)
    if FULL_FSYNC is not None:
        real_fcntl = FCNTL.fcntl

        def fcntl(fd, command, *args):
            if command == FULL_FSYNC and only(fd):
                attempts.append(fd)
                raise OSError(error, os.strerror(error))
            return real_fcntl(fd, command, *args)

        patch.setattr(FCNTL, "fcntl", fcntl)
    return attempts


def _directories_can_be_opened() -> bool:
    try:
        fd = os.open(Path(__file__).parent, os.O_RDONLY)
    except OSError:  # Windows: os.open cannot open a directory
        return False
    os.close(fd)
    return True


CAN_OPEN_DIRECTORIES = _directories_can_be_opened()


@pytest.fixture(params=["this platform", "a platform that cannot open a directory"])
def directory_syncs(request, monkeypatch) -> bool:
    """Whether the journal can sync a directory in this test. Windows cannot open one, so it
    never syncs one; the second run of each test makes this platform behave the same way,
    so the Windows rule is checked on every platform."""
    if request.param == "this platform":
        return CAN_OPEN_DIRECTORIES
    real_open = os.open

    def open_no_directories(file, flags, *args, **kwargs):
        if os.path.isdir(file):
            raise PermissionError(errno.EACCES, "Permission denied", os.fspath(file))
        return real_open(file, flags, *args, **kwargs)

    monkeypatch.setattr(os, "open", open_no_directories)
    return False


def without_directories(expected: list[typing.Any], directory_syncs: bool) -> list[typing.Any]:
    """`expected` as it is where directories cannot be synced: without them."""
    if directory_syncs:
        return expected
    return [entry for entry in expected if entry not in ("dir", "directory")]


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
    assert tags - {event.type for event in RUN_LOG} == {
        "cancel_requested",
        "run_paused",
        "stop_requested",
        "answer_rejected",
        "limits_raised",
        "run_picked_up",
        "run_resumed",
        "tool_reserved",
        "tool_spent",
        "children_waiting",
    }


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
            "limits": {
                "max_turns": 10,
                "budget_usd": 0.05,
                "loop_limit": 3,
                "max_context_tokens": None,
                "max_tool_calls": None,
            },
            "reset_tool_choice": False,
            "parent_run_id": None,
            "parent_call_id": None,
            "outside": [],
            "outside_tools": [],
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

# A value of the wrong JSON type is refused, never converted: "approved": "yes" must not
# approve a call. (JOURNAL-11: the journal reads strictly, so these stay unreadable.)
EVENT_JSON = {record.event.type: json.loads(dump_record(record))["event"] for record in RECORDS}
COERCED = [
    pytest.param(
        {"v": 1, "seq": 0, "event": {**EVENT_JSON["approval_decided"], "approved": "yes"}},
        id="approved is a string",
    ),
    pytest.param(
        {"v": 1, "seq": 0, "event": {**EVENT_JSON["approval_decided"], "approved": 1}},
        id="approved is a number",
    ),
    pytest.param({"v": 1, "seq": True, "event": GOOD_EVENT}, id="seq is true"),
    pytest.param({"v": 1, "seq": "0", "event": GOOD_EVENT}, id="seq is a string"),
    pytest.param({"v": 1, "seq": 0.0, "event": GOOD_EVENT}, id="seq is a float"),
    pytest.param({"v": 1, "seq": 0, "at": "12", "event": GOOD_EVENT}, id="at is a string"),
    pytest.param(
        {"v": 1, "seq": 0, "event": {**EVENT_JSON["model_responded"], "turn": "1"}},
        id="turn is a string",
    ),
    pytest.param(
        {"v": 1, "seq": 0, "event": {**EVENT_JSON["tool_finished"], "reported": "false"}},
        id="reported is a string",
    ),
    pytest.param(
        {"v": 1, "seq": 0, "event": {**EVENT_JSON["tool_finished"], "duration_ms": "5"}},
        id="duration_ms is a string",
    ),
]
WRONG_SHAPE += COERCED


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


@pytest.fixture(params=["memory", "jsonl", "sqlite"])
def journal(request, tmp_path):
    """Tests that take this fixture run once per journal: all must keep the same rules."""
    if request.param == "memory":
        yield MemoryJournal()
    elif request.param == "jsonl":
        yield JsonlJournal(tmp_path / "runs")  # does not exist yet: the first append creates it
    else:
        journal = SqliteJournal(tmp_path / "runs" / "journal.db")  # nor does this one
        yield journal
        journal.close()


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

# Run by a second Python process: take the lease, say so, hold it until stdin closes. It
# writes bytes, not print(): Windows' text stdout would end the line with \r\n.
HOLD_A_LEASE = """
import asyncio, sys
from meshloop.journal import JsonlJournal

async def main():
    async with JsonlJournal(sys.argv[1]).lease(sys.argv[2]):
        sys.stdout.buffer.write(b"held\\n")
        sys.stdout.flush()
        await asyncio.to_thread(sys.stdin.readline)

asyncio.run(main())
"""
# The second process imports the meshloop these tests import, wherever it is installed.
MESHLOOP_PATH = os.pathsep.join(
    filter(None, [str(Path(journal_module.__file__).resolve().parents[1]), os.getenv("PYTHONPATH")])
)


@contextlib.asynccontextmanager
async def another_process(script: str, *args: str):
    """A second Python process running `script`, which first prints one line. Yields the
    process and the words of that line.

    It cannot hang a test. A process that ends without a word is killed before its stderr
    is read (a live process never closes its stderr), and when the block ends the process
    gets a second to finish after its stdin closes, then it is killed.
    """
    env = {**os.environ, "PYTHONPATH": MESHLOOP_PATH}
    process = await asyncio.create_subprocess_exec(
        sys.executable,
        "-c",
        script,
        *args,
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        env=env,
    )
    try:
        words = (await process.stdout.readline()).split()  # split: Windows may add \r
        if not words:
            await stop(process)
            problem = (await process.stderr.read()).decode(errors="replace")
            raise AssertionError(f"the other process said nothing:\n{problem}")
        yield process, words
    finally:
        await stop(process)


async def stop(process: asyncio.subprocess.Process) -> None:
    """Close the process's stdin, which tells it to let go; kill it if it has not ended a
    second later."""
    if process.returncode is None:
        process.stdin.close()
        try:
            await asyncio.wait_for(process.wait(), 1)
        except TimeoutError:
            with contextlib.suppress(ProcessLookupError):
                process.kill()
            await process.wait()


@contextlib.asynccontextmanager
async def lease_held_by_another_process(directory: Path, run_id: str, script: str = HOLD_A_LEASE):
    """A second process that holds the run's lease until the block ends (or it is killed)."""
    async with another_process(script, str(directory), run_id) as (process, words):
        if words != [b"held"]:
            await stop(process)
            problem = (await process.stderr.read()).decode(errors="replace")
            raise AssertionError(f"the other process did not take the lease ({words}):\n{problem}")
        yield process


async def lease_soon(journal: JsonlJournal, run_id: str, within_s: float = 2.0) -> None:
    """Take and let go of the lease, trying again for up to `within_s`: Windows may close a
    killed process's files a moment after the process has ended."""
    deadline = time.monotonic() + within_s
    while True:
        try:
            async with journal.lease(run_id):
                return
        except RunBusyError:
            if time.monotonic() > deadline:
                raise
            await asyncio.sleep(0.05)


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
        await lease_soon(JsonlJournal(tmp_path), "run-1")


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


def files_in(directory: Path) -> list[Path]:
    """Every file under ``directory``, but for a lock file beside the log it belongs to, which a
    write without the lease makes on Windows. Any other lock file counts as a stray."""
    files = [p for p in directory.rglob("*") if p.is_file()]
    beside_a_log = {p.with_name(p.name + ".lock") for p in files if p.suffix == ".jsonl"}
    return [p for p in files if p not in beside_a_log]


async def test_each_run_is_one_file_of_json_lines(tmp_path):
    """One file per run, one envelope per line, and every line ends with a newline."""
    async with asyncio.timeout(TIMEOUT_S):
        journal = JsonlJournal(tmp_path)
        for record in log_of("alpha", 3):
            await journal.append("alpha", record)
        await journal.append("beta", log_of("beta", 1)[0])

        assert sorted(p.name for p in files_in(tmp_path)) == [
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

NEXT_LINE = stored_line(RECORDS[2])[:-1]  # without its newline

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


async def test_a_repair_makes_its_copy_durable_before_it_cuts_the_log(
    tmp_path, monkeypatch, directory_syncs
):
    """The cut destroys bytes, so their copy in <file>.torn, and the copy's name in the
    directory, are synced first. A power cut in between then loses nothing."""
    async with asyncio.timeout(TIMEOUT_S):
        journal = JsonlJournal(tmp_path)
        await journal.append("run-1", RECORDS[0])
        path = journal.path("run-1")
        crash_mid_write(path, b"half a line")
        synced = on_each_sync(monkeypatch, lambda fd: os.fstat(fd).st_ino)
        await JsonlJournal(tmp_path).append("run-1", RECORDS[1])

    names = {
        path.stat().st_ino: "log",
        beside(path, ".torn").stat().st_ino: "torn",
        tmp_path.stat().st_ino: "directory",
    }
    expected = ["torn", "directory", "log", "log", "directory"]
    assert [names[inode] for inode in synced] == without_directories(expected, directory_syncs)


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
    pytest.param(b"\x00" * 40, "line 2 is corrupt", id="zeros, which only a last line may hold"),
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
    pytest.param(
        seal(
            json.dumps({**json.loads(dump_record(RECORDS[2])), "seq": 2})
            .replace('"turn": 1', '"turn": ' + "9" * 5000, 1)
            .encode()
        ),
        "Exceeds the limit",
        id="an int too long for json (CHAOS-13)",
    ),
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
        newer = unseal(lines[-1]).replace(b'"answer":', b'"reasoning_tokens":12,"answer":')
        lines[-1] = seal(newer)  # a newer writer checksums its lines too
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
    pytest.param("NUL.txt", "_nul.txt", id="a Windows device name before a dot gets a _"),
    pytest.param("con", "con", id="a device name alone is safe: the hash follows it"),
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
        assert files_in(tmp_path) == [path]  # nothing went elsewhere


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
    fail_syncs(patch)


WRITE_FAULTS = [
    pytest.param(disk_full_half_way, id="disk full half-way through the line"),
    pytest.param(fsync_fails, id="fsync reports an I/O error"),
]


@pytest.mark.parametrize("fault", WRITE_FAULTS)
async def test_retrying_a_failed_append_leaves_a_loadable_log(tmp_path, monkeypatch, fault):
    """journal.py promises retries are safe: a failed append raises StorageError (caused by
    the OSError), and retrying it stores the record exactly once."""
    async with asyncio.timeout(TIMEOUT_S):
        journal = JsonlJournal(tmp_path)
        await journal.append("run-1", RECORDS[0])
        with monkeypatch.context() as patch:
            fault(patch)
            with pytest.raises(StorageError) as caught:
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
        with monkeypatch.context() as patch:
            attempts = fail_syncs(patch)
            with pytest.raises(StorageError):
                await journal.append("run-1", RECORDS[1])
        assert len(attempts) == 1
        assert path.read_bytes() == before


# ---- JsonlJournal: durability ----------------------------------------------------------------


async def test_every_append_is_fsynced_and_a_new_files_directory_once(
    tmp_path, monkeypatch, directory_syncs
):
    """Durable on return: sync the file every time, and its directory once so the new name
    survives (where a directory can be synced: not on Windows)."""
    synced = spy_on_fsync(monkeypatch)
    expected = without_directories(["file", "dir", "file", "file"], directory_syncs)
    async with asyncio.timeout(TIMEOUT_S):
        journal = JsonlJournal(tmp_path)
        for record in RECORDS[:3]:
            await journal.append("run-1", record)
        assert synced == expected

        await journal.append("run-1", RECORDS[2])  # a retried write stores nothing, syncs nothing
        assert synced == expected


async def test_each_journal_syncs_the_directory_on_its_first_append_to_a_run(
    tmp_path, monkeypatch, directory_syncs
):
    """A writer that died between its file fsync and its directory fsync left a name that a
    power cut can still erase. So every journal syncs the directory on its first append to a
    run, not only the one that created the file."""
    async with asyncio.timeout(TIMEOUT_S):
        await JsonlJournal(tmp_path).append("run-1", RECORDS[0])
        synced = spy_on_fsync(monkeypatch)
        restarted = JsonlJournal(tmp_path)
        for record in RECORDS[1:3]:
            await restarted.append("run-1", record)
    assert synced == without_directories(["file", "dir", "file"], directory_syncs)


async def test_a_retry_that_a_new_journal_confirms_is_made_durable_first(
    tmp_path, monkeypatch, directory_syncs
):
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
    assert synced == without_directories(["file", "dir"], directory_syncs)


async def test_new_directories_are_synced_into_their_parents(
    tmp_path, monkeypatch, directory_syncs
):
    """A new directory survives a power cut only once the directory holding it is synced, so
    each directory the journal creates is synced into its parent, then the new file's name.
    They are made 0700: like the logs, they are nobody else's business."""
    synced = on_each_sync(monkeypatch, lambda fd: os.fstat(fd).st_ino if is_directory(fd) else 0)
    async with asyncio.timeout(TIMEOUT_S):
        await JsonlJournal(tmp_path / "a" / "b").append("run-1", RECORDS[0])
    inodes = [p.stat().st_ino for p in (tmp_path, tmp_path / "a", tmp_path / "a" / "b")]
    assert [inode for inode in synced if inode] == (inodes if directory_syncs else [])
    if os.name == "posix":
        assert stat.S_IMODE((tmp_path / "a").stat().st_mode) == 0o700
        assert stat.S_IMODE((tmp_path / "a" / "b").stat().st_mode) == 0o700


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
    """Every log, lock and torn file is opened with O_NOFOLLOW, O_CLOEXEC and O_NONBLOCK (and
    O_BINARY on Windows), where the platform has them: a program a tool starts must not
    inherit them, and a FIFO planted at a log's path must not hang the open."""
    wanted = 0
    for name in ("O_BINARY", "O_NOFOLLOW", "O_CLOEXEC", "O_NONBLOCK"):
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
        restarted = JsonlJournal(tmp_path)
        async with restarted.lease("run-1"):
            await restarted.append("run-1", RECORDS[1])  # repairs: a torn file
        await JsonlJournal(tmp_path).load("run-1")
    assert len(flags) >= 6
    assert all(flag & wanted == wanted for flag in flags)


# ---- JsonlJournal: its own threads -----------------------------------------------------------


async def test_journal_work_never_waits_behind_asyncios_default_threads(tmp_path, monkeypatch):
    """Sync tools that time out keep their threads in asyncio's default executor. If fsyncs
    queued behind them, a hung tool would stop the log, so the journal has its own threads."""
    names = on_each_sync(monkeypatch, lambda fd: threading.current_thread().name)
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
    assert names and all(str(name).startswith("meshloop-journal") for name in names)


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


@pytest.mark.proof("every version 1 golden log still loads and folds")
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


# ---- JsonlJournal: checksums (JOURNAL-6, CHAOS-3, CHAOS-13) ---------------------------------


async def test_each_line_is_one_json_object_that_ends_with_its_checksum(tmp_path):
    """The checksum belongs to the file's line format, not to the record: a CRC-32 of the
    line's bytes before it, kept as the object's last key. A line stays one JSON object, and
    load_record never sees the key."""
    async with asyncio.timeout(TIMEOUT_S):
        journal = JsonlJournal(tmp_path)
        for record in RECORDS[:3]:
            await journal.append("run-1", record)
        lines = journal.path("run-1").read_bytes().split(b"\n")[:-1]
        assert lines == [stored_line(record)[:-1] for record in RECORDS[:3]]
        assert all(re.fullmatch(r"[0-9a-f]{8}", json.loads(line)["crc"]) for line in lines)
        assert await JsonlJournal(tmp_path).load("run-1") == RECORDS[:3]


def one_bit_flipped(line: bytes, old: bytes, new: bytes) -> bytes:
    """`line` with its first `old` replaced by `new`, which differs from it in one bit."""
    assert bin(int.from_bytes(old, "big") ^ int.from_bytes(new, "big")).count("1") == 1
    assert old in line
    return line.replace(old, new, 1)


@pytest.mark.proof("a flipped bit in a JSONL log is a LogError, never a different event")
async def test_a_flipped_bit_that_leaves_valid_json_is_caught(tmp_path):
    """CHAOS-3: "call_1" with one bit flipped is "call_3", still valid JSON. Without the
    checksum the run would read a tool_started for another call, and run its side effect
    again. With it, the damaged line is refused by number."""
    async with asyncio.timeout(TIMEOUT_S):
        journal = JsonlJournal(tmp_path)
        for record in RECORDS[:6]:
            await journal.append("run-1", record)
        path = journal.path("run-1")
        replace_line(path, 5, one_bit_flipped(stored_line(RECORDS[4]), b"call_2", b"call_3")[:-1])
        damaged = path.read_bytes()

        with pytest.raises(LogError, match="line 5 is corrupt: its checksum does not match"):
            await JsonlJournal(tmp_path).load("run-1")
        with pytest.raises(LogError, match="line 5 is corrupt"):
            await JsonlJournal(tmp_path).append("run-1", RECORDS[6])
        assert path.read_bytes() == damaged


async def test_a_damaged_last_line_that_ends_in_a_newline_is_refused_never_left_out(tmp_path):
    """A crash only ever cuts a line short or leaves zeros. A last line that is complete,
    newline and all, but whose bytes changed was acknowledged and then damaged: dropping it
    would forget the tool call it recorded, so it is refused."""
    async with asyncio.timeout(TIMEOUT_S):
        journal = JsonlJournal(tmp_path)
        for record in RECORDS[:5]:
            await journal.append("run-1", record)
        path = journal.path("run-1")
        last = stored_line(RECORDS[4])
        replace_line(path, 5, one_bit_flipped(last, b'"}\n', b'"|\n')[:-1])  # its final brace

        with pytest.raises(LogError, match="line 5 is corrupt"):
            await JsonlJournal(tmp_path).load("run-1")


async def test_once_line_1_has_a_checksum_every_line_must_have_one(tmp_path):
    """A line without a checksum in a checksummed log was damaged or written by something
    else, so it is refused. (Logs from before checksums have none, and load as before.)"""
    async with asyncio.timeout(TIMEOUT_S):
        journal = JsonlJournal(tmp_path)
        for record in RECORDS[:3]:
            await journal.append("run-1", record)
        path = journal.path("run-1")
        replace_line(path, 2, dump_record(RECORDS[1]).encode())

        with pytest.raises(LogError, match="line 2 has no checksum, though line 1 has one"):
            await JsonlJournal(tmp_path).load("run-1")


async def test_a_log_written_before_checksums_loads_and_gets_checksums_from_then_on(tmp_path):
    """golden-v1.jsonl and every log written before this change have no checksums. They load
    as they are, and what is appended to them is checksummed."""
    async with asyncio.timeout(TIMEOUT_S):
        journal = JsonlJournal(tmp_path)
        path = journal.path("run-1")
        path.write_bytes(b"".join(dump_record(record).encode() + b"\n" for record in RECORDS[:3]))
        assert await journal.load("run-1") == RECORDS[:3]

        await journal.append("run-1", RECORDS[3])
        assert path.read_bytes().endswith(stored_line(RECORDS[3]))
        assert await JsonlJournal(tmp_path).load("run-1") == RECORDS[:4]


def every_bit_flipped(data: bytes) -> typing.Iterator[bytes]:
    for index in range(len(data)):
        for bit in range(8):
            damaged = bytearray(data)
            damaged[index] ^= 1 << bit
            yield bytes(damaged)


@pytest.mark.proof("a flipped bit in a JSONL log is a LogError, never a different event")
async def test_no_single_flipped_bit_makes_a_log_say_something_else(tmp_path):
    """CHAOS-3: a flipped bit must never turn a log into another one that loads, or a side
    effect could run twice. Each bit of every byte of real logs is flipped in turn. Then the
    log reads as it was, or as the records before a last line it treats as cut off, or it
    is refused; never as anything else."""
    async with asyncio.timeout(TIMEOUT_S):
        journal = JsonlJournal(tmp_path)
        for record in RECORDS[:6]:
            await journal.append("run-1", record)
        for record in log_of("run-2", 3):
            await journal.append("run-2", record)
    for run_id, records in (("run-1", RECORDS[:6]), ("run-2", log_of("run-2", 3))):
        path = journal.path(run_id)
        tried = refused = 0
        for damaged in every_bit_flipped(path.read_bytes()):
            tried += 1
            try:
                loaded = journal_module._parse(path, io.BytesIO(damaged), run_id).records
            except LogError:
                refused += 1
                continue
            assert loaded == records[: len(loaded)], f"a flipped bit made {run_id} read differently"
        # Nearly every flip is refused. The rest make the last line look cut off: they flip its
        # newline, or turn one of its bytes into a zero, as a power cut leaves it.
        assert refused > 0.95 * tried


async def test_a_record_of_another_schema_version_is_never_stored(journal):
    """JOURNAL-11: a journal stores only what it can read back, and it reads version 1 only.
    A record that says v=2 is refused, and nothing is stored."""
    async with asyncio.timeout(TIMEOUT_S):
        for v in (2, 0, True):
            with pytest.raises(LogError, match="schema version"):
                await journal.append("run-1", RECORDS[0].model_copy(update={"v": v}))
        assert await journal.load("run-1") == []
        if isinstance(journal, JsonlJournal):
            assert not journal.path("run-1").exists()


UNREADABLE_BACK = [
    pytest.param(
        ModelResponded(
            turn=1,
            message=AssistantMessage(content="hi"),
            usage=Usage(input_tokens=10**5000),
            cost_usd=None,
            finish_reason="stop",
            model=None,
            latency_ms=1.0,
            prefix_hash="ab" * 32,
            cache_safe=True,
        ),
        "cannot read back",
        id="an int too long for json (CHAOS-13)",
    ),
    pytest.param(
        ModelResponded(
            turn=1,
            message=AssistantMessage(content="hi"),
            usage=None,
            cost_usd=math.nan,
            finish_reason="stop",
            model=None,
            latency_ms=1.0,
            prefix_hash="ab" * 32,
            cache_safe=True,
        ),
        "such as NaN",
        id="NaN, which JSON stores as null",
    ),
]


@pytest.mark.parametrize(("event", "message"), UNREADABLE_BACK)
async def test_a_record_that_would_not_read_back_as_given_is_never_written(
    tmp_path, event, message
):
    """pydantic writes an int of any length, but json reads at most 4,300 digits, and NaN
    is written as null. Once on disk, such a line would make the run unreadable, or read
    back as something else, so the journal refuses it first and writes nothing."""
    async with asyncio.timeout(TIMEOUT_S):
        journal = JsonlJournal(tmp_path)
        await journal.append("run-1", RECORDS[0])
        before = journal.path("run-1").read_bytes()
        with pytest.raises(LogError, match=message):
            await journal.append("run-1", Record(seq=1, event=event))
        assert journal.path("run-1").read_bytes() == before
        await journal.append("run-1", RECORDS[1])  # the journal still works


@pytest.mark.parametrize("raw", COERCED)
async def test_a_stored_value_of_the_wrong_type_makes_the_log_unreadable(tmp_path, raw):
    """JOURNAL-11, read side: through the journal too, a value of the wrong JSON type is
    refused, never converted, wherever the line is."""
    async with asyncio.timeout(TIMEOUT_S):
        journal = JsonlJournal(tmp_path)
        journal.path("run-1").write_bytes(json.dumps(raw).encode() + b"\n")
        with pytest.raises(LogError, match="line 1 is corrupt: log record does not match"):
            await journal.load("run-1")


# ---- JsonlJournal: files it did not make (JOURNAL-2), storage failures (JOURNAL-12) ----------

POSIX_ONLY = pytest.mark.skipif(os.name != "posix", reason="hard links, FIFOs and file modes")


@POSIX_ONLY
async def test_a_hard_link_planted_at_a_logs_path_is_refused_and_its_target_kept(tmp_path):
    """Whoever can write to the journal directory could link a run's path to a file of yours.
    The journal writes only a file with one name, so the target keeps every byte."""
    async with asyncio.timeout(TIMEOUT_S):
        journal = JsonlJournal(tmp_path / "runs")
        (tmp_path / "runs").mkdir()
        victim = tmp_path / "git-credentials"
        victim.write_bytes(b"https://user:token123@example.com")  # one line, no newline
        os.link(victim, journal.path("run-1"))

        with pytest.raises(StorageError, match="hard links") as caught:
            await journal.append("run-1", RECORDS[0])
        assert isinstance(caught.value.__cause__, OSError)
        assert victim.read_bytes() == b"https://user:token123@example.com"
        assert not beside(journal.path("run-1"), ".torn").exists()


@POSIX_ONLY
async def test_a_hard_link_planted_at_a_torn_files_path_is_refused_before_anything_is_cut(
    tmp_path,
):
    """The repair copies a cut-off line to <file>.torn before it cuts the log. A .torn that is
    a link to another file is refused, and then nothing is cut either."""
    async with asyncio.timeout(TIMEOUT_S):
        journal = JsonlJournal(tmp_path)
        await journal.append("run-1", RECORDS[0])
        path = journal.path("run-1")
        crash_mid_write(path, b"half a line")
        damaged = path.read_bytes()
        victim = tmp_path / "api-key"
        victim.write_bytes(b"sk-live-0123456789")
        os.link(victim, beside(path, ".torn"))

        with pytest.raises(StorageError, match="hard links"):
            await JsonlJournal(tmp_path).append("run-1", RECORDS[1])
        assert victim.read_bytes() == b"sk-live-0123456789"
        assert path.read_bytes() == damaged


@contextlib.contextmanager
def planted_fifo(path: Path) -> typing.Iterator[None]:
    """A FIFO at `path`. Opening one waits for its other end; should anything wait, the other
    end is opened after a few seconds, so a test fails instead of hanging."""
    os.mkfifo(path)
    done = threading.Event()

    def open_the_other_end() -> None:
        if not done.wait(TIMEOUT_S / 2):
            fd = os.open(path, os.O_RDWR | os.O_NONBLOCK)
            done.wait(TIMEOUT_S)
            os.close(fd)

    thread = threading.Thread(target=open_the_other_end)
    thread.start()
    try:
        yield
    finally:
        done.set()
        thread.join()


@POSIX_ONLY
@pytest.mark.parametrize("where", [".jsonl", ".lock"], ids=["at the log's path", "at the lock's"])
async def test_a_fifo_planted_at_a_journal_path_is_refused_at_once(tmp_path, where):
    """Opening a FIFO waits for a writer that never comes, and journal work cannot be
    cancelled: the run would hang for good. The journal opens without waiting and refuses
    anything that is not a regular file."""
    journal = JsonlJournal(tmp_path)
    path = journal.path("run-1")
    with planted_fifo(path if where == ".jsonl" else beside(path, ".lock")):
        started = time.monotonic()
        async with asyncio.timeout(TIMEOUT_S):
            if where == ".jsonl":
                with pytest.raises(StorageError, match="not a regular file"):
                    await journal.load("run-1")
                with pytest.raises(StorageError, match="not a regular file"):
                    await journal.append("run-1", RECORDS[0])
            else:
                with pytest.raises(StorageError, match="not a regular file"):
                    async with journal.lease("run-1"):
                        pass
        assert time.monotonic() - started < TIMEOUT_S / 4


@POSIX_ONLY
async def test_a_planted_file_that_other_users_can_read_is_made_private_first(tmp_path):
    """A log or .torn made before the run with a mode that lets every user read it would
    leak the run's prompts and tool output. The journal makes each file it writes 0600."""
    async with asyncio.timeout(TIMEOUT_S):
        journal = JsonlJournal(tmp_path)
        path, torn = journal.path("run-1"), beside(journal.path("run-1"), ".torn")
        path.write_bytes(b"half a line")  # so the first append repairs, into .torn
        torn.write_bytes(b"")
        for planted in (path, torn):
            os.chmod(planted, 0o666)

        await journal.append("run-1", RECORDS[0])
        assert stat.S_IMODE(path.stat().st_mode) == 0o600
        assert stat.S_IMODE(torn.stat().st_mode) == 0o600
        assert torn.read_bytes() == b"half a line"
        assert await JsonlJournal(tmp_path).load("run-1") == RECORDS[:1]


@POSIX_ONLY
async def test_a_log_that_belongs_to_another_user_is_never_written(tmp_path, monkeypatch):
    """Another local user could plant a log, with a forged approval in it, in a shared
    directory. The journal writes only files of the user it runs as. (Reading is still
    allowed: the strict reader and the fold judge what such a file says.)"""
    async with asyncio.timeout(TIMEOUT_S):
        journal = JsonlJournal(tmp_path)
        await journal.append("run-1", RECORDS[0])
        before = journal.path("run-1").read_bytes()
        owner = journal.path("run-1").stat().st_uid
        monkeypatch.setattr(os, "geteuid", lambda: owner + 1)  # as if someone else made it

        with pytest.raises(StorageError, match="belongs to another user"):
            await JsonlJournal(tmp_path).append("run-1", RECORDS[1])
        assert journal.path("run-1").read_bytes() == before
        assert await JsonlJournal(tmp_path).load("run-1") == RECORDS[:1]


NOT_ROOT = pytest.mark.skipif(
    os.name != "posix" or os.geteuid() == 0, reason="POSIX permissions, which root ignores"
)


@NOT_ROOT
async def test_a_log_that_cannot_be_read_raises_storage_error(tmp_path):
    """JOURNAL-12: a log the process may not read is a storage failure, not a bad log:
    StorageError, a LogError whose __cause__ is the OSError, so callers can tell the two
    apart and retry once the permission is fixed."""
    journal = JsonlJournal(tmp_path)
    async with asyncio.timeout(TIMEOUT_S):
        await journal.append("run-1", RECORDS[0])
        os.chmod(journal.path("run-1"), 0)
        try:
            with pytest.raises(StorageError) as caught:
                await JsonlJournal(tmp_path).load("run-1")
            assert isinstance(caught.value, LogError)
            assert isinstance(caught.value.__cause__, PermissionError)
        finally:
            os.chmod(journal.path("run-1"), 0o600)
        assert await JsonlJournal(tmp_path).load("run-1") == RECORDS[:1]  # fine once fixed


@NOT_ROOT
async def test_a_log_that_may_only_be_read_is_still_leased_and_read(tmp_path):
    """The lease's pin opens the log for writing where it may (an exclusive lock over NFS
    needs that), but nothing is written through it. So a log this process may only read is
    pinned open for reading: the run is leased, read, and kept from a second driver, and
    only a write fails, with StorageError."""
    journal = JsonlJournal(tmp_path)
    async with asyncio.timeout(TIMEOUT_S):
        await journal.append("run-1", RECORDS[0])
        os.chmod(journal.path("run-1"), 0o400)
        try:
            leased = JsonlJournal(tmp_path)
            async with leased.lease("run-1"):
                assert await leased.load("run-1") == RECORDS[:1]
                beside(leased.path("run-1"), ".lock").unlink()
                await refused_at_once(JsonlJournal(tmp_path).lease("run-1"))  # the pin holds
                with pytest.raises(StorageError) as caught:
                    await leased.append("run-1", RECORDS[1])
                assert isinstance(caught.value.__cause__, PermissionError)
        finally:
            os.chmod(journal.path("run-1"), 0o600)


def plant(directory: Path, case: str) -> None:
    """Set up one of the CHAOS-14 probe cases for run "run-1" in `directory`."""
    path = JsonlJournal(directory).path("run-1")
    directory.mkdir()
    if case == "a symbolic link at the log's path":
        (directory / "elsewhere.jsonl").write_bytes(b"")
        path.symlink_to(directory / "elsewhere.jsonl")
    elif case == "a directory at the log's path":
        path.mkdir()
    elif case == "a log nobody may read":
        path.write_bytes(stored_line(log_of("run-1", 1)[0]))
        os.chmod(path, 0)
    else:  # a journal directory the process may not write, for a run never written
        os.chmod(directory, 0o500)


STORAGE_CASES = [
    "a symbolic link at the log's path",
    "a directory at the log's path",
    "a log nobody may read",
    "a journal directory it may not write",
]


@NOT_ROOT
@pytest.mark.parametrize("case", STORAGE_CASES)
async def test_storage_failures_raise_storage_error_from_the_journal_and_the_agent(tmp_path, case):
    """CHAOS-14: whatever the storage does, the caller gets StorageError (caused by the
    OSError), never a raw OSError: from load, and through the agent from aget and arun. A
    directory it may not write only fails when a run must be written: there is nothing to
    read for a run that was never written."""
    directory = tmp_path / "runs"
    plant(directory, case)
    readable = case == "a journal directory it may not write"
    try:
        async with asyncio.timeout(TIMEOUT_S):
            journal = JsonlJournal(directory)
            agent = Agent("fake", provider=FakeLLM("hi"), journal=journal)
            if readable:
                assert await journal.load("run-1") == []
                assert await agent.aget("run-1") is None
            else:
                with pytest.raises(StorageError) as from_load:
                    await journal.load("run-1")
                assert isinstance(from_load.value.__cause__, OSError)
                with pytest.raises(StorageError):
                    await agent.aget("run-1")
            with pytest.raises(StorageError) as from_arun:
                await agent.arun("hello", run_id="run-1")
            assert isinstance(from_arun.value.__cause__, OSError)
    finally:
        os.chmod(directory, 0o700)
        path = JsonlJournal(directory).path("run-1")
        if path.exists() and not path.is_symlink():
            os.chmod(path, 0o700)


# ---- JsonlJournal: where the files are (JOURNAL-1, JOURNAL-7) --------------------------------


async def test_a_tool_that_changes_the_working_directory_cannot_move_the_log(tmp_path, monkeypatch):
    """JsonlJournal("runs") means runs/ where the program was when it made the journal. A tool
    that calls os.chdir must not send the rest of the run to runs/ somewhere else: the run
    would start over there and send its email again, under new idempotency keys."""
    first, elsewhere = tmp_path / "a", tmp_path / "b"
    first.mkdir()
    elsewhere.mkdir()
    monkeypatch.chdir(first)
    sent: list[str] = []

    @tool(side_effect=True)
    def send_email(to: str) -> str:
        """Send an email."""
        sent.append(to)
        os.chdir(elsewhere)
        return "sent"

    journal = JsonlJournal("runs")

    def agent() -> Agent:
        model = FakeLLM(calls(call("send_email", {"to": "ops@example.com"})), "Sent.")
        return Agent("fake", provider=model, tools=[send_email], journal=journal)

    async with asyncio.timeout(TIMEOUT_S):
        result = await agent().arun("Email ops.", run_id="run-1")
        assert result.stop_reason is StopReason.ANSWER
        again = await agent().arun(run_id="run-1")  # after the chdir: the same log answers
    assert again.stop_reason is StopReason.ANSWER and again.answer == "Sent."
    assert sent == ["ops@example.com"]
    logs = [p.name for p in (first / "runs").glob("*.jsonl")]
    assert logs == ["run-1-" + sha16("run-1") + ".jsonl"]
    assert not (elsewhere / "runs").exists()


WINDOWS_DEVICES = ["con", "prn", "aux", "nul", *(f"com{i}" for i in range(10))]
WINDOWS_DEVICES += [f"lpt{i}" for i in range(10)]


@pytest.mark.parametrize("device", WINDOWS_DEVICES)
async def test_no_run_file_is_named_like_a_windows_device(tmp_path, device):
    """Windows opens "nul.txt" or "COM1.log" as a device, whatever follows the first dot, so
    such a prefix gets a "_" in front. A bare "nul" is safe: the hash follows it."""
    journal = JsonlJournal(tmp_path)
    for run_id in (f"{device}.txt", f"{device.upper()}.example.com"):
        name = journal.path(run_id).name
        assert name.startswith("_")
        assert name.partition(".")[0].lower() not in WINDOWS_DEVICES
    assert journal.path(device).name == f"{device}-{sha16(device)}.jsonl"


async def test_runs_whose_ids_start_with_a_device_name_are_stored_and_read_back(tmp_path):
    """On Windows the old names opened the null device: the log was written nowhere."""
    journal = JsonlJournal(tmp_path)
    async with asyncio.timeout(TIMEOUT_S):
        for run_id in ("nul.txt", "con.example.com", "LPT1.queue"):
            for record in log_of(run_id, 2):
                await journal.append(run_id, record)
            assert await JsonlJournal(tmp_path).load(run_id) == log_of(run_id, 2)


# ---- JsonlJournal: leases and fork(), lock files that change (JOURNAL-3, CHAOS-4, CHAOS-8) ---

NEEDS_FORK = pytest.mark.skipif(not hasattr(os, "fork"), reason="needs fork()")

# For a forked worker: let go of the stdin, stdout and stderr it shares with its parent, as
# a background worker does, so the test's pipes close when the parent dies.
DETACH = """
def detach():
    devnull = os.open(os.devnull, os.O_RDWR)
    for fd in (0, 1, 2):
        os.dup2(devnull, fd)
"""

# A driver that forks a worker while it holds a lease, waits until the worker has run the
# fork handlers (they run before fork() returns in the child), says so, and waits to be
# killed.
FORK_WHILE_LEASED = (
    """
import asyncio, os, sys, time
from meshloop.journal import JsonlJournal
"""
    + DETACH
    + """
async def main():
    async with JsonlJournal(sys.argv[1]).lease(sys.argv[2]):
        handled, said = os.pipe()
        worker = os.fork()
        if worker == 0:  # a worker the driver started, which outlives the driver
            os.write(said, b"x")
            detach()
            time.sleep(5)
            os._exit(0)
        os.read(handled, 1)
        sys.stdout.buffer.write(b"held %d\\n" % worker)
        sys.stdout.flush()
        await asyncio.to_thread(sys.stdin.readline)

asyncio.run(main())
"""
)


def kill_quietly(pid: int) -> None:
    with contextlib.suppress(ProcessLookupError):
        os.kill(pid, signal.SIGKILL)


@NEEDS_FORK
async def test_a_child_forked_during_a_lease_neither_frees_it_nor_keeps_it(tmp_path):
    """A forked child shares its parent's open files, and so the lease's lock. While the
    parent lives, the run stays locked; once it is killed, the run is free at once, though
    the child lives on (it closed its copies; it never unlocked them, which would have freed
    the parent's lease too). The run is checked only once the child's fork handler has run,
    so a handler that unlocks is always caught (RC2)."""
    async with asyncio.timeout(TIMEOUT_S):
        async with another_process(FORK_WHILE_LEASED, str(tmp_path), "run-1") as (driver, words):
            worker = int(words[1])
            try:
                busy = await refused_at_once(JsonlJournal(tmp_path).lease("run-1"))
                assert "another process" in str(busy)
                driver.kill()
                await driver.wait()
                async with JsonlJournal(tmp_path).lease("run-1"):  # at once, not in 5 s
                    pass
            finally:
                kill_quietly(worker)


# A driver whose side-effecting tool starts a worker with fork(); the driver is killed while
# the tool runs. Run again with "resume", the same agent continues the run.
SPAWN_A_WORKER = (
    """
import asyncio, os, sys, time
from meshloop import Agent, JsonlJournal, tool
from meshloop.testing import FakeLLM, call, calls
"""
    + DETACH
    + """
@tool(side_effect=True)
def start_worker() -> str:
    '''Start a background worker.'''
    worker = os.fork()
    if worker == 0:  # the worker outlives the driver
        detach()
        time.sleep(5)
        os._exit(0)
    sys.stdout.buffer.write(b"%d\\n" % worker)
    sys.stdout.flush()
    sys.stdin.readline()  # the driver is killed while it waits here
    return "started"

agent = Agent(
    "fake",
    provider=FakeLLM(calls(call("start_worker")), "The worker is running."),
    tools=[start_worker],
    journal=JsonlJournal(sys.argv[1]),
)
if sys.argv[3] == "drive":
    asyncio.run(agent.arun("Start the worker.", run_id=sys.argv[2]))
else:
    result = asyncio.run(agent.arun(run_id=sys.argv[2]))
    sys.stdout.buffer.write(result.stop_reason.value.encode() + b"\\n")
"""
)


@NEEDS_FORK
async def test_a_run_resumes_at_once_after_its_driver_dies_though_a_tool_forked_a_worker(tmp_path):
    """CHAOS-4: a tool that starts a long-lived worker with fork() hands the worker a copy of
    the lease's lock. If the driver is then killed, the run must not stay locked for as
    long as the worker lives: the resume gets the lease at once, finds the side effect cut
    off, and pauses for a person (outcome_unknown) instead of failing with RunBusyError."""
    async with asyncio.timeout(TIMEOUT_S):
        directory = str(tmp_path)
        async with another_process(SPAWN_A_WORKER, directory, "run-1", "drive") as (driver, words):
            worker = int(words[0])
            try:
                driver.kill()
                await driver.wait()
                resume = another_process(SPAWN_A_WORKER, directory, "run-1", "resume")
                async with resume as (_, said):
                    assert said == [b"outcome_unknown"]
            finally:
                kill_quietly(worker)


# Uses a journal, which starts its threads, then forks; the child loads the run.
LOAD_AFTER_FORK = """
import asyncio, os, sys, time
from meshloop.events import CancelRequested, Record
from meshloop.journal import JsonlJournal

journal = JsonlJournal(sys.argv[1])
asyncio.run(journal.append("run-1", Record(seq=0, event=CancelRequested())))
child = os.fork()
if child == 0:
    os._exit(0 if len(asyncio.run(journal.load("run-1"))) == 1 else 1)
deadline = time.monotonic() + 5
while time.monotonic() < deadline:
    pid, status = os.waitpid(child, os.WNOHANG)
    if pid:
        said = b"loaded" if os.waitstatus_to_exitcode(status) == 0 else b"failed"
        break
    time.sleep(0.01)
else:
    os.kill(child, 9)
    said = b"hung"
sys.stdout.buffer.write(said + b"\\n")
"""


@NEEDS_FORK
async def test_a_child_of_fork_can_use_the_journal_its_parent_used(tmp_path):
    """CHAOS-8: a fork copies the journal's thread pool but none of its threads, so work sent
    to it would wait forever, and no cancel can end it. The child starts a pool of its own."""
    async with asyncio.timeout(TIMEOUT_S):
        async with another_process(LOAD_AFTER_FORK, str(tmp_path)) as (_, said):
            assert said == [b"loaded"]


# A driver whose journal is paused in the middle of some lease work (argv[3] says which)
# while a tool of another run forks a worker from a thread of its own. Then it holds the
# lease, says so, and waits to be killed.
FORK_DURING_LEASE_WORK = (
    """
import asyncio, os, sys, threading, time
import meshloop.journal as journal_module
from meshloop.events import Record, RunStarted
from meshloop.journal import JsonlJournal
"""
    + DETACH
    + """
directory, run_id, window = sys.argv[1:4]
journal = JsonlJournal(directory)
first = Record(seq=0, event=RunStarted(run_id=run_id, input="hi", model="m", fingerprint="f"))
paused, go_on, workers = threading.Event(), threading.Event(), []

def pause():  # on the journal's thread: the tool forks now, and the work goes on after
    paused.set()
    go_on.wait(5)

def tool():
    paused.wait(5)
    worker = os.fork()
    if worker == 0:  # the worker outlives the driver
        detach()
        time.sleep(5)
        os._exit(0)
    workers.append(worker)
    go_on.set()

def pause_during(window):
    if window == "the lease's first write":  # it locks the new log, and keeps it as the pin
        real_write = os.write
        def write(fd, data):
            if bytes(data[:6]) == b'{"v":1':
                os.write = real_write
                pause()
            return real_write(fd, data)
        os.write = write
    elif window == "taking the lease":  # the lock file is locked, the log open, not yet locked
        real_try_lock = journal_module._try_lock_file
        locks = []
        def try_lock(fd):
            locks.append(fd)
            if len(locks) == 2:
                pause()
            return real_try_lock(fd)
        journal_module._try_lock_file = try_lock
    else:  # opening the lock file: open, and not yet known to the journal
        real_open = os.open
        def open_(path, *args, **kwargs):
            fd = real_open(path, *args, **kwargs)
            if str(path).endswith(".lock") and not paused.is_set():
                pause()
            return fd
        os.open = open_
        os.register_at_fork(before=go_on.set)  # runs before meshloop's own: registered later

async def main():
    if window == "taking the lease":
        await journal.append(run_id, first)  # the log exists, so the lease pins it
    pause_during(window)
    forking = threading.Thread(target=tool, daemon=True)
    forking.start()
    async with journal.lease(run_id):
        if window == "the lease's first write":
            await journal.append(run_id, first)
        await asyncio.to_thread(forking.join, 5)  # the lease can come before the id is stored
        sys.stdout.buffer.write(b"held %d\\n" % workers[0])
        sys.stdout.flush()
        await asyncio.to_thread(sys.stdin.readline)

asyncio.run(main())
"""
)
FORK_WINDOWS = ["the lease's first write", "taking the lease", "opening the lock file"]


@NEEDS_FORK
@pytest.mark.parametrize("window", FORK_WINDOWS)
async def test_a_worker_forked_in_the_middle_of_lease_work_never_keeps_the_run_locked(
    tmp_path, window
):
    """CHAOS-4 at any moment: a worker forked while the journal is taking the lease, opening
    a file to lock, or making the lease's first write (which locks the new log) gets copies
    of those files, and with them their locks, even the locks the driver takes after the
    fork. The fork handler closes every such copy, so once the driver is killed the run is
    free at once, though the worker lives on. A fork waits for an open to be noted, else
    the child would have a copy that its journal does not know of."""
    async with asyncio.timeout(TIMEOUT_S):
        script = another_process(FORK_DURING_LEASE_WORK, str(tmp_path), "run-1", window)
        async with script as (driver, words):
            assert words[0] == b"held", words
            worker = int(words[1])
            try:
                driver.kill()
                await driver.wait()
                async with JsonlJournal(tmp_path).lease("run-1"):  # at once, not in 5 s
                    pass
            finally:
                kill_quietly(worker)


# One of the journal's threads is in the middle of opening a lock file (which a fork waits
# for) when a signal handler forks in the main thread, while the main thread holds the
# journal's _guard, as lease() and close() do for a moment. The handler runs inside that
# block: CPython runs a handler in the main thread, between any two bytecodes.
FORK_FROM_A_SIGNAL_HANDLER = """
import os, signal, sys, threading, time
from pathlib import Path
from meshloop.journal import JsonlJournal

directory = Path(sys.argv[1])
journal = JsonlJournal(directory)
inside_open, open_returns = threading.Event(), threading.Event()
real_open = os.open

def open_(path, *args, **kwargs):  # an open that takes a moment (a busy disk, a network mount)
    fd = real_open(path, *args, **kwargs)
    if str(path).endswith(".lock") and not open_returns.is_set():
        inside_open.set()
        open_returns.wait(5)
    return fd

def journal_thread():  # what taking a lease does first, on one of the journal's threads
    lock = directory / "run-1.jsonl.lock"
    journal._close_held(journal._open_held(lock, os.O_RDWR | os.O_CREAT, write=True))

def handler(signum, frame):  # a handler that starts a worker with fork()
    open_returns.set()  # the open returns, and the journal thread goes on to note the file
    time.sleep(0.1)
    worker = os.fork()
    if worker == 0:
        os._exit(0)
    os.waitpid(worker, 0)

def watchdog():
    time.sleep(5)
    os.write(1, b"stuck\\n")
    os._exit(1)

os.open = open_
signal.signal(signal.SIGUSR1, handler)
threading.Thread(target=watchdog, daemon=True).start()
opener = threading.Thread(target=journal_thread, daemon=True)
opener.start()
inside_open.wait(5)
with journal._guard:
    os.kill(os.getpid(), signal.SIGUSR1)
    time.sleep(0.01)
opener.join(5)
os.write(1, b"stuck\\n" if opener.is_alive() else b"forked\\n")
"""


@NEEDS_FORK
@pytest.mark.skipif(not hasattr(signal, "SIGUSR1"), reason="needs SIGUSR1")
async def test_a_fork_while_the_journal_opens_a_file_waits_for_the_open_alone(tmp_path):
    """RC1: a fork waits while a journal opens a file it may lock, so that the child knows
    of every such file. That wait must hold no other lock: a signal handler that forks
    while its thread holds the journal's _guard would wait for the open, while the open
    waited for _guard, and the process would hang for good."""
    async with asyncio.timeout(TIMEOUT_S):
        async with another_process(FORK_FROM_A_SIGNAL_HANDLER, str(tmp_path)) as (_, said):
            assert said == [b"forked"]


# A writer without the lease is killed in the middle of a write, the log locked by that
# write, after a tool thread forked a long-lived worker. Says the worker's pid once the
# worker has run the fork handlers, then waits to be killed.
KILLED_IN_THE_MIDDLE_OF_A_WRITE = (
    """
import asyncio, os, sys, threading, time
from meshloop.events import CancelRequested, Record
from meshloop.journal import JsonlJournal
"""
    + DETACH
    + """
journal = JsonlJournal(sys.argv[1])
writing, handled, workers = threading.Event(), threading.Event(), []
real_write = os.write

def write(fd, data):
    if bytes(data[:6]) == b'{"v":1':
        os.write = real_write
        writing.set()
        handled.wait(5)
        sys.stdout.buffer.write(b"writing %d\\n" % workers[0])
        sys.stdout.flush()
        time.sleep(30)  # killed here, in the middle of the write
    return real_write(fd, data)

def tool():
    writing.wait(5)
    ready, said = os.pipe()
    worker = os.fork()
    if worker == 0:  # the worker outlives the driver
        os.write(said, b"x")
        detach()
        time.sleep(5)
        os._exit(0)
    os.read(ready, 1)
    workers.append(worker)
    handled.set()

threading.Thread(target=tool, daemon=True).start()
os.write = write
asyncio.run(journal.append("run-1", Record(seq=0, event=CancelRequested())))
"""
)


@NEEDS_FORK
@pytest.mark.skipif(not journal_module._PINS, reason="writers lock the log on POSIX only")
async def test_a_writer_killed_in_the_middle_of_a_write_leaves_no_lock_to_a_worker_it_forked(
    tmp_path,
):
    """RC4: a journal that writes without the lease locks the log for the write, and a worker
    forked meanwhile gets a copy of that file, and with it the lock. A writer killed in the
    middle of the write never unlocks, so only the fork handler, which closed the worker's
    copy, frees the log: while the worker lives, the run is written and leased at once."""
    async with asyncio.timeout(TIMEOUT_S):
        script = another_process(KILLED_IN_THE_MIDDLE_OF_A_WRITE, str(tmp_path))
        async with script as (driver, words):
            assert words[0] == b"writing", words
            worker = int(words[1])
            try:
                driver.kill()
                await driver.wait()
                journal = JsonlJournal(tmp_path)
                await journal.append("run-1", Record(seq=0, event=CancelRequested()))
                async with journal.lease("run-1"):
                    assert len(await journal.load("run-1")) == 1
            finally:
                kill_quietly(worker)


# A writer without the lease forks a worker in the middle of its first write, then appends
# again and tries a lease while the worker lives. With "keeps", the worker keeps a copy of
# every file it was given, as a child forked from C code (which runs no fork handler) does.
FORK_DURING_AN_UNLEASED_WRITE = (
    """
import os, sys
if sys.argv[2] == "keeps":
    kept = []
    def keep_copies():
        for fd in range(3, 256):
            try:
                kept.append(os.dup(fd))
            except OSError:
                pass
    os.register_at_fork(after_in_child=keep_copies)  # registered first, so it runs first
import asyncio, threading, time
from meshloop.errors import LogError, RunBusyError
from meshloop.events import CancelRequested, Record
from meshloop.journal import JsonlJournal
"""
    + DETACH
    + """
journal = JsonlJournal(sys.argv[1])
paused, go_on, workers = threading.Event(), threading.Event(), []
real_write = os.write

def write(fd, data):
    if bytes(data[:6]) == b'{"v":1':
        os.write = real_write
        paused.set()
        go_on.wait(5)
    return real_write(fd, data)

def tool():
    paused.wait(5)
    worker = os.fork()
    if worker == 0:
        detach()
        time.sleep(5)
        os._exit(0)
    workers.append(worker)
    go_on.set()

async def main():
    threading.Thread(target=tool, daemon=True).start()
    os.write = write
    await journal.append("run-1", Record(seq=0, event=CancelRequested()))
    said = [b"%d" % workers[0]]
    try:
        await journal.append("run-1", Record(seq=1, event=CancelRequested()))
        said.append(b"stored")
    except LogError:
        said.append(b"refused")
    try:
        async with JsonlJournal(sys.argv[1]).lease("run-1"):
            said.append(b"free")
    except RunBusyError:
        said.append(b"busy")
    sys.stdout.buffer.write(b" ".join(said) + b"\\n")
    sys.stdout.flush()
    await asyncio.to_thread(sys.stdin.readline)

asyncio.run(main())
"""
)


@NEEDS_FORK
@pytest.mark.skipif(not journal_module._PINS, reason="writers lock the log on POSIX only")
@pytest.mark.parametrize(
    "child", ["runs", "keeps"], ids=["the worker runs the fork handler", "the worker keeps copies"]
)
async def test_a_worker_forked_during_a_write_without_the_lease_holds_up_no_later_write(
    tmp_path, child
):
    """A journal that writes without the lease locks the log while it writes, and a worker
    forked meanwhile shares that lock. The fork handler closes the worker's copy, and the
    writer unlocks the log before it closes it, so even a worker that keeps every copy holds
    no lock: while it lives, the next append is stored and the run can be leased."""
    async with asyncio.timeout(TIMEOUT_S):
        async with another_process(FORK_DURING_AN_UNLEASED_WRITE, str(tmp_path), child) as (
            _,
            said,
        ):
            worker = int(said[0])
            try:
                assert said[1:] == [b"stored", b"free"]
            finally:
                kill_quietly(worker)


@pytest.mark.skipif(not journal_module._PINS, reason="the lease locks the log on POSIX only")
async def test_an_append_while_a_lease_is_let_go_is_an_append_without_the_lease(
    tmp_path, monkeypatch
):
    """RC4: a lease is let go in steps: it is marked ended, its files are closed, then it
    leaves the journal. An append that lands in between (a late copy of a queued write,
    another task of the same journal) writes without the lease. Were it taken for the
    lease's first write, the log it locks would become the pin of an ended lease, which
    nothing closes: the run would stay locked until the process exits."""
    journal = JsonlJournal(tmp_path)
    real_close = journal._close_held
    appended: list[int] = []

    def close_then_append(fd: int) -> None:  # the lease has ended, and its slot is free
        real_close(fd)
        if not appended:
            appended.append(fd)
            journal._append("run-1", RECORDS[1])

    async with asyncio.timeout(TIMEOUT_S):
        await journal.append("run-1", RECORDS[0])
        async with journal.lease("run-1"):
            monkeypatch.setattr(journal, "_close_held", close_then_append)
        assert appended
        other = JsonlJournal(tmp_path)
        async with other.lease("run-1"):  # at once: nothing kept the log locked
            assert await other.load("run-1") == RECORDS[:2]
        assert journal._held == set()


@pytest.mark.skipif(not journal_module._PINS, reason="the lease locks the log on POSIX only")
@pytest.mark.parametrize(
    "log_first", [True, False], ids=["log written before the lease", "log made under the lease"]
)
async def test_a_deleted_lock_file_lets_no_second_driver_in(tmp_path, log_first):
    """Someone deletes <file>.lock while a run is driven (a cleanup script, a person). A
    second driver then locks a new lock file, but the lease also holds the log itself, and
    that cannot be swapped without losing the run: the second driver is still refused."""
    first, second = JsonlJournal(tmp_path), JsonlJournal(tmp_path)
    async with asyncio.timeout(TIMEOUT_S):
        if log_first:
            await first.append("run-1", RECORDS[0])
        async with first.lease("run-1"):
            if not log_first:
                await first.append("run-1", RECORDS[0])
            beside(first.path("run-1"), ".lock").unlink()
            busy = await refused_at_once(second.lease("run-1"))
            assert str(first.path("run-1")) in str(busy)
            await first.append("run-1", RECORDS[1])  # the first driver carries on
        async with second.lease("run-1"):  # and the run is free once it lets go
            assert await second.load("run-1") == RECORDS[:2]


@pytest.mark.skipif(sys.platform == "win32", reason="Windows cannot replace an open file")
async def test_a_lock_file_replaced_while_it_was_being_locked_is_locked_again(
    tmp_path, monkeypatch
):
    """Between opening <file>.lock and locking it, another process can delete it and make a
    new one. A lock on the old file locks nothing anyone else will open, so the lease checks
    that the file it locked still has the name, and locks the new one instead."""
    journal, other = JsonlJournal(tmp_path), JsonlJournal(tmp_path)
    lock = beside(journal.path("run-1"), ".lock")
    real_try_lock = journal_module._try_lock_file
    replaced: list[int] = []

    def try_lock_then_lose_the_race(fd: int) -> bool:
        locked = real_try_lock(fd)
        if not replaced:  # the first lock file only
            replaced.append(os.fstat(fd).st_ino)
            lock.unlink()
            lock.write_bytes(b"")
        return locked

    monkeypatch.setattr(journal_module, "_try_lock_file", try_lock_then_lose_the_race)
    async with asyncio.timeout(TIMEOUT_S), journal.lease("run-1"):
        assert replaced and lock.stat().st_ino != replaced[0]
        await refused_at_once(other.lease("run-1"))


@pytest.mark.parametrize("locks", ["the log", "the lock file"])
async def test_two_writers_without_the_lease_cannot_both_write(tmp_path, monkeypatch, locks):
    """JOURNAL-9: two journals (two workers) appending without the lease both pass the size
    check before either writes, so the size check alone lets both lines in. A journal that
    writes without the lease also locks the log while it writes, or the run's lock file where
    a log cannot be locked (Windows): the second one is refused, and the log holds one line
    per seq."""
    if locks == "the lock file":
        monkeypatch.setattr(journal_module, "_PINS", False)
    elif not journal_module._PINS:
        pytest.skip("Windows cannot lock the log itself")
    first, second = JsonlJournal(tmp_path), JsonlJournal(tmp_path)
    first_says, second_says = (
        Record(seq=1, event=RunFinished(stop_reason=StopReason.ANSWER, answer=answer))
        for answer in ("first", "second")
    )
    async with asyncio.timeout(TIMEOUT_S):
        await first.append("run-1", RECORDS[0])
        await second.append("run-1", RECORDS[0])  # a retry: the second knows the file too
        with monkeypatch.context() as patch:
            gate = GatedWrite(patch)  # holds the first write after its size check
            writing = asyncio.create_task(first.append("run-1", first_says))
            await gate.started()
            try:
                with pytest.raises(LogError, match="being written by another writer"):
                    await second.append("run-1", second_says)
            finally:
                gate.release.set()
                await writing
        assert await JsonlJournal(tmp_path).load("run-1") == [RECORDS[0], first_says]


async def test_a_writer_that_uses_the_lock_file_leaves_the_run_free_and_heeds_a_lease(
    tmp_path, monkeypatch
):
    """Where the log cannot be locked (Windows), a write without the lease holds the run's lock
    file for its own length only: the next write and the next lease get it. While another
    journal has the lease, the write is refused, and the holder's own writes go on."""
    monkeypatch.setattr(journal_module, "_PINS", False)
    holder, other = JsonlJournal(tmp_path), JsonlJournal(tmp_path)
    async with asyncio.timeout(TIMEOUT_S):
        await other.append("run-1", RECORDS[0])
        async with holder.lease("run-1"):
            with pytest.raises(LogError, match="being written by another writer") as refused:
                await other.append("run-1", RECORDS[1])
            assert not isinstance(refused.value, RunBusyError)  # as where the log is locked
            await holder.append("run-1", RECORDS[1])
        assert await JsonlJournal(tmp_path).load("run-1") == RECORDS[:2]


async def test_a_lock_file_that_cannot_be_locked_refuses_no_write(tmp_path, monkeypatch):
    """A file system without locks: a write without the lease has the size check alone, as it
    has where the log itself is locked. Any other failure to lock stops the write."""
    monkeypatch.setattr(journal_module, "_PINS", False)
    fails = errno.ENOLCK

    def cannot_lock(fd: int) -> bool:
        raise OSError(fails, os.strerror(fails))

    monkeypatch.setattr(journal_module, "_try_lock_file", cannot_lock)
    journal = JsonlJournal(tmp_path)
    async with asyncio.timeout(TIMEOUT_S):
        await journal.append("run-1", RECORDS[0])
        fails = errno.EIO
        with pytest.raises(StorageError):
            await journal.append("run-1", RECORDS[1])
        assert await JsonlJournal(tmp_path).load("run-1") == RECORDS[:1]


async def test_a_failed_write_never_cuts_off_what_another_writer_wrote_after_it(
    tmp_path, monkeypatch
):
    """JOURNAL-9: a failed append takes back what it wrote by cutting the file to its old
    size. If a writer that takes no lock (another program) appended meanwhile, that cut
    would take its acknowledged line too, so the cut is made only when the file has the
    size the failed write left."""
    journal = JsonlJournal(tmp_path)
    path = journal.path("run-1")
    foreign = stored_line(RECORDS[1])
    real_write = os.write

    def write_then_lose_the_disk(fd: int, data) -> int:
        real_write(fd, bytes(data[:10]))
        append_line(path, foreign[:-1])  # someone else's line lands after those 10 bytes
        raise OSError(errno.ENOSPC, "No space left on device")

    async with asyncio.timeout(TIMEOUT_S):
        await journal.append("run-1", RECORDS[0])
        with monkeypatch.context() as patch:
            patch.setattr(os, "write", write_then_lose_the_disk)
            with pytest.raises(StorageError):
                await journal.append("run-1", RECORDS[1])
        assert path.read_bytes().endswith(foreign)


def flock_as_on_nfs(patch: pytest.MonkeyPatch) -> None:
    """Make flock behave as on a Linux NFS client, which turns it into a lock over the whole
    file: an exclusive lock needs the file open for writing (flock(2)), and fails with EBADF
    on a file open only for reading."""
    real_flock = FCNTL.flock

    def flock(fd: int, operation: int) -> None:
        reading = FCNTL.fcntl(fd, FCNTL.F_GETFL) & os.O_ACCMODE == os.O_RDONLY
        if operation & FCNTL.LOCK_EX and reading:
            raise OSError(errno.EBADF, os.strerror(errno.EBADF))
        real_flock(fd, operation)

    patch.setattr(FCNTL, "flock", flock)


def flock_fails(patch: pytest.MonkeyPatch, only: Callable[[int], bool] = lambda fd: True) -> None:
    """Make flock fail with ENOLCK for each file for which only(fd) holds, as on a file system
    that cannot lock files (an NFS mount with no lock service)."""
    real_flock = FCNTL.flock

    def flock(fd: int, operation: int) -> None:
        if only(fd):
            raise OSError(errno.ENOLCK, os.strerror(errno.ENOLCK))
        real_flock(fd, operation)

    patch.setattr(FCNTL, "flock", flock)


@pytest.mark.skipif(not journal_module._PINS, reason="the lease locks the log on POSIX only")
async def test_on_an_nfs_mount_a_run_is_leased_and_its_log_pinned(tmp_path, monkeypatch):
    """A journal directory on a Linux NFS mount: there an exclusive flock needs a file open
    for writing, so the lease opens the log it pins for writing. A run whose log exists is
    leased and driven, and the pin still stops a second driver once the lock file is gone."""
    flock_as_on_nfs(monkeypatch)
    first, second = JsonlJournal(tmp_path), JsonlJournal(tmp_path)
    async with asyncio.timeout(TIMEOUT_S):
        await first.append("run-1", RECORDS[0])
        async with first.lease("run-1"):
            assert await first.load("run-1") == RECORDS[:1]
            beside(first.path("run-1"), ".lock").unlink()
            busy = await refused_at_once(second.lease("run-1"))
            assert str(first.path("run-1")) in str(busy)
            await first.append("run-1", RECORDS[1])
        async with second.lease("run-1"):
            assert await second.load("run-1") == RECORDS[:2]


@NOT_ROOT
@pytest.mark.skipif(not journal_module._PINS, reason="the lease locks the log on POSIX only")
async def test_on_an_nfs_mount_a_log_that_may_only_be_read_is_leased_by_its_lock_file(
    tmp_path, monkeypatch
):
    """RC3: on a Linux NFS mount a file open only for reading takes no exclusive lock
    (EBADF), so a log this process may only read cannot be pinned. The run is leased by its
    lock file alone: it is read, a second driver is refused, and a finished run kept there
    still gives its result to the agent that wrote it."""
    agent = Agent("fake", provider=FakeLLM("Done."), journal=JsonlJournal(tmp_path))
    async with asyncio.timeout(TIMEOUT_S):
        first = await agent.arun("Say done.", run_id="run-1")
        records = await JsonlJournal(tmp_path).load("run-1")
        log = JsonlJournal(tmp_path).path("run-1")
        os.chmod(log, 0o400)
        try:
            flock_as_on_nfs(monkeypatch)
            journal = JsonlJournal(tmp_path)
            async with journal.lease("run-1"):
                assert await journal.load("run-1") == records
                await refused_at_once(JsonlJournal(tmp_path).lease("run-1"))
            again = await agent.arun("Say done.", run_id="run-1")  # takes the lease
            assert (first.stop_reason, again.stop_reason) == (StopReason.ANSWER,) * 2
            assert again.answer == "Done." and again.events == first.events
        finally:
            os.chmod(log, 0o600)


@pytest.mark.skipif(not journal_module._PINS, reason="the lease locks the log on POSIX only")
async def test_an_ebadf_on_a_log_open_for_writing_is_a_lease_that_fails(tmp_path, monkeypatch):
    """V2-2: RC3 takes EBADF from locking the log as "no pin" only for a log open for reading,
    where Linux NFS gives it. From a log open for writing it is a storage failure: the lease
    raises StorageError, caused by the OSError, and never pretends to hold a run whose log it
    could not lock. The refused lease leaves nothing behind."""
    journal = JsonlJournal(tmp_path)
    log = journal.path("run-1")
    real_flock = FCNTL.flock

    def flock(fd: int, operation: int) -> None:
        writing = FCNTL.fcntl(fd, FCNTL.F_GETFL) & os.O_ACCMODE != os.O_RDONLY
        if operation & FCNTL.LOCK_EX and writing and os.fstat(fd).st_ino == log.stat().st_ino:
            raise OSError(errno.EBADF, os.strerror(errno.EBADF))
        real_flock(fd, operation)

    async with asyncio.timeout(TIMEOUT_S):
        await journal.append("run-1", RECORDS[0])
        with monkeypatch.context() as patch:
            patch.setattr(FCNTL, "flock", flock)
            with pytest.raises(StorageError) as caught:
                async with journal.lease("run-1"):
                    pass
        assert caught.value.__cause__.errno == errno.EBADF
        async with journal.lease("run-1"):
            assert await journal.load("run-1") == RECORDS[:1]


@pytest.mark.skipif(FCNTL is None, reason="no flock on this platform")
async def test_where_files_cannot_be_locked_appends_still_work_but_no_lease_is_given(
    tmp_path, monkeypatch
):
    """On a file system that cannot lock files at all (ENOLCK), a writer without the lease
    relies on the size check alone, so its appends still work. A lease is refused with
    StorageError, caused by the OSError: it never pretends to hold a run it cannot lock."""
    flock_fails(monkeypatch)
    journal = JsonlJournal(tmp_path)
    async with asyncio.timeout(TIMEOUT_S):
        for record in RECORDS[:2]:
            await journal.append("run-1", record)
        with pytest.raises(StorageError) as caught:
            async with journal.lease("run-1"):
                pass
        assert caught.value.__cause__.errno == errno.ENOLCK
        await journal.append("run-1", RECORDS[2])  # the refused lease left nothing behind
        assert await JsonlJournal(tmp_path).load("run-1") == RECORDS[:3]


@pytest.mark.skipif(not journal_module._PINS, reason="the lease locks the log on POSIX only")
async def test_a_log_that_cannot_be_locked_is_leased_by_its_lock_file_alone(tmp_path, monkeypatch):
    """Where the lock file can be locked but the log cannot, the lease holds the run by its
    lock file alone, with no pin, and writes under it still work."""
    first, second = JsonlJournal(tmp_path), JsonlJournal(tmp_path)
    log = first.path("run-1")
    flock_fails(monkeypatch, only=lambda fd: os.fstat(fd).st_ino == log.stat().st_ino)
    async with asyncio.timeout(TIMEOUT_S):
        await first.append("run-1", RECORDS[0])
        async with first.lease("run-1"):
            await refused_at_once(second.lease("run-1"))
            await first.append("run-1", RECORDS[1])
        async with second.lease("run-1"):
            assert await second.load("run-1") == RECORDS[:2]


SAYS_SOMETHING_ELSE = """
import sys
sys.stdout.buffer.write(b"busy\\n")
sys.stdout.flush()
sys.stdin.readline()  # stays alive, so its stderr never closes
"""

HELD_WITH_CRLF = """
import sys
sys.stdout.buffer.write(b"held\\r\\n")
sys.stdout.flush()
sys.stdin.readline()
"""


async def test_the_other_process_helper_fails_fast_when_the_child_misbehaves(tmp_path):
    """SURF-4: a child that says something else and stays alive would hang a helper that
    reads its stderr first (a live process never closes it). The helper kills it before
    reading, so it fails in a second or two instead."""
    started = time.monotonic()
    async with asyncio.timeout(TIMEOUT_S):
        with pytest.raises(AssertionError, match="did not take the lease"):
            async with lease_held_by_another_process(tmp_path, "run-1", SAYS_SOMETHING_ELSE):
                pass
    assert time.monotonic() - started < TIMEOUT_S / 2


async def test_the_other_process_helper_accepts_a_windows_line_ending(tmp_path):
    """SURF-4: a child whose stdout ends lines with \\r\\n (Windows text mode) said "held" too."""
    async with asyncio.timeout(TIMEOUT_S):
        async with lease_held_by_another_process(tmp_path, "run-1", HELD_WITH_CRLF) as other:
            assert other.returncode is None


# ---- Threads: close() races (JOURNAL-4), MemoryJournal across threads (JOURNAL-M2) -----------


async def test_close_from_another_thread_never_breaks_a_call_or_leaks_a_lease(tmp_path):
    """JOURNAL-4: close() takes the pool away. A call that picked the pool a moment before
    must still run, on new threads; a RuntimeError there would be worst in lease()'s
    finally, where it skips the unlock and leaves the run locked for good."""
    journal = JsonlJournal(tmp_path)
    runs = [f"run-{i}" for i in range(4)]
    stop = threading.Event()
    errors: list[BaseException] = []

    def keep_closing() -> None:
        while not stop.is_set():
            journal.close()
            time.sleep(0)  # let the drivers run between closes

    def drive(run_id: str) -> None:
        async def lease_and_load() -> None:
            for _ in range(60):
                async with journal.lease(run_id):
                    await journal.load(run_id)

        try:
            asyncio.run(lease_and_load())
        except BaseException as exc:
            errors.append(exc)

    closer = threading.Thread(target=keep_closing)
    drivers = [threading.Thread(target=drive, args=(run_id,)) for run_id in runs]
    closer.start()
    for thread in drivers:
        thread.start()
    for thread in drivers:
        thread.join(TIMEOUT_S)
    stop.set()
    closer.join(TIMEOUT_S)
    assert not any(thread.is_alive() for thread in drivers)
    assert errors == []
    async with asyncio.timeout(TIMEOUT_S):
        for run_id in runs:  # every lease was let go: in this process, and on disk
            async with journal.lease(run_id):
                pass
            async with JsonlJournal(tmp_path).lease(run_id):
                pass


def cannot_start_a_thread(self: threading.Thread) -> None:
    """What Thread.start raises when the system refuses a new thread."""
    raise RuntimeError("can't start new thread")


async def test_a_lease_is_taken_and_let_go_even_when_no_thread_can_start(tmp_path, monkeypatch):
    """JOURNAL-4: a journal's pool starts a thread when it has none free (its first call, the
    first after close()). If the system refuses one, the journal does the work in the caller
    instead: the lease is taken, written under and let go all the same. The pool has queued
    the work too, and runs it once threads start again; a late take of a lease that has
    ended keeps nothing, and a late let-go leaves the run's next lease alone."""
    journal, other = JsonlJournal(tmp_path), JsonlJournal(tmp_path)
    async with asyncio.timeout(TIMEOUT_S):
        with monkeypatch.context() as patch:
            patch.setattr(threading.Thread, "start", cannot_start_a_thread)
            async with journal.lease("run-1"):
                await refused_at_once(other.lease("run-1"))
                await journal.append("run-1", RECORDS[0])
        # Threads start again: each pool first runs the copies it queued.
        assert await journal.load("run-1") == RECORDS[:1]
        async with other.lease("run-1"):
            busy = await refused_at_once(other.lease("run-1"))
            assert "in this process" in str(busy)  # the late let-go left this lease in place
            await refused_at_once(journal.lease("run-1"))
        async with journal.lease("run-1"):
            pass


async def test_a_late_let_go_of_a_lease_never_ends_the_runs_next_lease(tmp_path, monkeypatch):
    """JOURNAL-4: the let-go of a lease that ran in the caller is still queued in the pool
    when the run's next lease begins. When the pool runs it, during that next lease, it
    acts on its own lease, which has ended, and the next lease still holds the run."""
    journal, other = JsonlJournal(tmp_path), JsonlJournal(tmp_path)
    async with asyncio.timeout(TIMEOUT_S):
        with monkeypatch.context() as patch:
            patch.setattr(threading.Thread, "start", cannot_start_a_thread)
            async with journal.lease("run-1"):
                pass
            async with journal.lease("run-1"):
                patch.undo()  # threads start again: the pool runs the copies it queued
                assert await journal.load("run-1") == []
                await refused_at_once(other.lease("run-1"))
                await refused_at_once(journal.lease("run-1"))
        async with other.lease("run-1"):
            pass


@contextlib.contextmanager
def fast_thread_switches() -> typing.Iterator[None]:
    """Switch threads as often as Python allows, so a race shows up in few rounds."""
    interval = sys.getswitchinterval()
    sys.setswitchinterval(1e-6)
    try:
        yield
    finally:
        sys.setswitchinterval(interval)


async def test_two_threads_appending_to_one_memory_run_never_both_win():
    """JOURNAL-M2: MemoryJournal is the Agent's default, and an Agent may serve threads. Two
    threads append a different first record to one run, 1000 times over: each time exactly
    one is stored and the other refused. (A stress test: the race is rare. The test after
    it pauses a thread inside append, so it shows the race every time.)"""
    journal = MemoryJournal()
    rounds = 1000
    start = threading.Barrier(2, timeout=TIMEOUT_S)
    stored: list[list[str]] = [[] for _ in range(rounds)]

    def append_all(name: str) -> None:
        record = Record(seq=0, event=RunFinished(stop_reason=StopReason.ANSWER, answer=name))
        for i in range(rounds):
            start.wait()
            append = journal.append(f"run-{i}", record)
            with contextlib.suppress(StopIteration, LogError):
                append.send(None)  # it never awaits, so this runs it to the end
            if journal._runs[f"run-{i}"][0] is record:
                stored[i].append(name)

    with fast_thread_switches():
        threads = [threading.Thread(target=append_all, args=(n,)) for n in ("first", "second")]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(TIMEOUT_S)
    assert [len(winners) for winners in stored] == [1] * rounds


def pause_once_at(function: typing.Any, text: str, paused: threading.Event, go_on: threading.Event):
    """A trace function for sys.settrace that pauses its thread once, at the first line of
    `function` that holds `text`, until `go_on` is set or 0.2 s have passed."""
    code = function.__code__
    lines, first_line = inspect.getsourcelines(function)
    target = first_line + next(i for i, line in enumerate(lines) if text in line)

    def trace(frame, event, arg):
        if frame.f_code is not code:
            return None

        def at_each_line(frame, event, arg):
            if event == "line" and frame.f_lineno == target and not paused.is_set():
                paused.set()
                go_on.wait(0.2)  # the other thread's chance to slip in
            return at_each_line

        return at_each_line

    return trace


async def test_a_memory_append_paused_between_its_read_and_its_store_still_wins_alone():
    """JOURNAL-M2: a thread paused after it read the run and before it stored its record
    must not let a second thread store a different record at the same seq meanwhile."""
    journal = MemoryJournal()
    paused, second_done = threading.Event(), threading.Event()
    trace = pause_once_at(MemoryJournal.append, "check_append(records", paused, second_done)
    says = {
        name: Record(seq=0, event=RunFinished(stop_reason=StopReason.ANSWER, answer=name))
        for name in ("first", "second")
    }
    outcome: dict[str, str] = {}

    def append(name: str) -> None:
        try:
            asyncio.run(journal.append("run-1", says[name]))
            outcome[name] = "stored"
        except LogError:
            outcome[name] = "refused"

    def first() -> None:
        sys.settrace(trace)
        try:
            append("first")
        finally:
            sys.settrace(None)

    def second() -> None:
        paused.wait(TIMEOUT_S)
        try:
            append("second")
        finally:
            second_done.set()

    threads = [threading.Thread(target=first), threading.Thread(target=second)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(TIMEOUT_S)
    assert outcome == {"first": "stored", "second": "refused"}
    assert await journal.load("run-1") == [says["first"]]


async def test_a_memory_lease_check_and_claim_cannot_be_split_by_another_thread():
    """JOURNAL-M2: a thread paused between seeing the run free and claiming it (here by a
    trace function, at the claim) must still keep a second thread out."""
    journal = MemoryJournal()
    paused, second_done = threading.Event(), threading.Event()
    trace = pause_once_at(MemoryJournal.lease.__wrapped__, "_leased.add", paused, second_done)  # type: ignore[attr-defined]
    outcome: dict[str, str] = {}

    async def hold() -> None:
        async with journal.lease("run-1"):
            outcome["first"] = "held"
            await asyncio.to_thread(second_done.wait, TIMEOUT_S)

    def first() -> None:
        sys.settrace(trace)
        try:
            asyncio.run(hold())
        finally:
            sys.settrace(None)

    async def take() -> None:
        async with journal.lease("run-1"):
            pass

    def second() -> None:
        paused.wait(TIMEOUT_S)
        try:
            asyncio.run(take())
            outcome["second"] = "took the lease too"
        except RunBusyError:
            outcome["second"] = "busy"
        finally:
            second_done.set()

    threads = [threading.Thread(target=first), threading.Thread(target=second)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(TIMEOUT_S)
    assert outcome == {"first": "held", "second": "busy"}


# ---- JsonlJournal: how it syncs (JOURNAL-5, JOURNAL-10) --------------------------------------


async def test_macos_appends_use_full_fsync_by_default(tmp_path, monkeypatch):
    """JOURNAL-5: a Mac's plain fsync leaves the data in the drive's own cache, which a power
    cut empties, so an acknowledged append could be lost. On macOS the journal uses
    F_FULLFSYNC unless told otherwise; elsewhere fsync already reaches the disk."""
    assert JsonlJournal(tmp_path).full_fsync is (sys.platform == "darwin")
    assert JsonlJournal(tmp_path, full_fsync=False).full_fsync is False
    if FULL_FSYNC is None:
        return
    plain = on_each_sync(monkeypatch, lambda fd: "sync")
    monkeypatch.setattr(os, "fsync", lambda fd: plain.append("plain fsync"))
    async with asyncio.timeout(TIMEOUT_S):
        for record in RECORDS[:2]:
            await JsonlJournal(tmp_path).append("run-1", record)
    assert "plain fsync" not in plain and plain.count("sync") >= 3  # file, dir, file


@pytest.mark.skipif(FCNTL is None, reason="no fcntl on this platform")
async def test_a_file_system_that_cannot_full_fsync_gets_a_plain_fsync(tmp_path, monkeypatch):
    """Network and FUSE file systems may answer F_FULLFSYNC with ENOTSUP. The append is still
    made durable as far as the file system can, with fsync, and succeeds."""
    command = FULL_FSYNC if FULL_FSYNC is not None else 51  # 51 is F_FULLFSYNC on macOS
    monkeypatch.setattr(journal_module, "_FULL_FSYNC", command)  # pretend, off macOS
    real_fcntl, real_fsync = FCNTL.fcntl, os.fsync
    refused: list[int] = []
    fsynced: list[int] = []

    def fcntl(fd, cmd, *args):
        if cmd == command:
            refused.append(fd)
            raise OSError(errno.ENOTSUP, "Operation not supported")
        return real_fcntl(fd, cmd, *args)

    def fsync(fd):
        fsynced.append(fd)
        real_fsync(fd)

    monkeypatch.setattr(FCNTL, "fcntl", fcntl)
    monkeypatch.setattr(os, "fsync", fsync)
    async with asyncio.timeout(TIMEOUT_S):
        journal = JsonlJournal(tmp_path, full_fsync=True)
        for record in RECORDS[:2]:
            await journal.append("run-1", record)
        assert await JsonlJournal(tmp_path).load("run-1") == RECORDS[:2]
    assert len(refused) >= 2 and fsynced == refused  # each refusal fell back, at once


@pytest.mark.skipif(not CAN_OPEN_DIRECTORIES, reason="this platform cannot sync a directory")
async def test_a_directory_sync_that_fails_fails_the_append(tmp_path, monkeypatch):
    """JOURNAL-10: a new file's name survives a power cut only once its directory is synced.
    When that sync fails for real (EIO), the append must not report success. The retry, on
    a healthy disk, makes it durable."""
    journal = JsonlJournal(tmp_path)
    async with asyncio.timeout(TIMEOUT_S):
        with monkeypatch.context() as patch:
            fail_syncs(patch, only=is_directory)
            with pytest.raises(StorageError) as caught:
                await journal.append("run-1", RECORDS[0])
        assert isinstance(caught.value.__cause__, OSError)
        synced = spy_on_fsync(monkeypatch)
        await journal.append("run-1", RECORDS[0])  # the retry
        assert synced == ["file", "dir"]
        assert await JsonlJournal(tmp_path).load("run-1") == RECORDS[:1]


@pytest.mark.skipif(not CAN_OPEN_DIRECTORIES, reason="this platform cannot sync a directory")
async def test_a_directory_the_file_system_cannot_sync_is_skipped(tmp_path, monkeypatch):
    """Some file systems answer a directory fsync with EINVAL: they cannot do it at all.
    That is no failure; the file's own data is synced."""
    async with asyncio.timeout(TIMEOUT_S):
        fail_syncs(monkeypatch, errno.EINVAL, only=is_directory)
        await JsonlJournal(tmp_path).append("run-1", RECORDS[0])
        assert await JsonlJournal(tmp_path).load("run-1") == RECORDS[:1]


async def test_bytes_a_failed_sync_covered_are_never_vouched_for_again(tmp_path, monkeypatch):
    """JOURNAL-10: after a failed fsync the kernel may have dropped the data it could not
    write and marked it clean, so a later fsync succeeds without writing it (fsyncgate). A
    journal that confirms a retry syncs bytes another writer left; when that sync fails, no
    later sync in this process may vouch for them: retries raise, in any journal."""
    async with asyncio.timeout(TIMEOUT_S):
        for record in RECORDS[:2]:
            await JsonlJournal(tmp_path).append("run-1", record)
        restarted = JsonlJournal(tmp_path)
        with monkeypatch.context() as patch:
            fail_syncs(patch)
            with pytest.raises(StorageError):
                await restarted.append("run-1", RECORDS[1])  # a retry, so it confirms
        for journal in (restarted, JsonlJournal(tmp_path)):
            for record in RECORDS[1:3]:  # a retry, and a new record
                with pytest.raises(StorageError, match="earlier sync of this file failed"):
                    await journal.append("run-1", record)
        assert await JsonlJournal(tmp_path).load("run-1") == RECORDS[:2]  # reading is fine


async def test_a_failed_sync_over_bytes_this_journal_never_synced_is_never_retried(
    tmp_path, monkeypatch
):
    """The same when the failed sync was an append's: it also covered the lines before,
    which this journal found in the file and never synced itself. (Lines it synced itself
    are safe: then the retry works, see test_retrying_a_failed_append_leaves_a_loadable_log.)"""
    async with asyncio.timeout(TIMEOUT_S):
        await JsonlJournal(tmp_path).append("run-1", RECORDS[0])
        restarted = JsonlJournal(tmp_path)
        with monkeypatch.context() as patch:
            fail_syncs(patch)
            with pytest.raises(StorageError):
                await restarted.append("run-1", RECORDS[1])
        with pytest.raises(StorageError, match="earlier sync of this file failed"):
            await restarted.append("run-1", RECORDS[1])
        assert await JsonlJournal(tmp_path).load("run-1") == RECORDS[:1]


async def test_a_failed_sync_after_a_repairs_cut_is_never_vouched_for_again(tmp_path, monkeypatch):
    """The same for the repair: the first write after a crash copies the cut-off line to
    <file>.torn, cuts it from the log, and syncs the log. When that sync fails, nobody can
    tell whether the cut reached the disk, so the append raises, nothing more is written,
    and every later append to the file, in any journal, is refused."""
    async with asyncio.timeout(TIMEOUT_S):
        for record in RECORDS[:2]:
            await JsonlJournal(tmp_path).append("run-1", record)
        path = JsonlJournal(tmp_path).path("run-1")
        complete = path.read_bytes()
        crash_mid_write(path, b"half a line")
        log = path.stat().st_ino
        restarted = JsonlJournal(tmp_path)
        with monkeypatch.context() as patch:
            failed = fail_syncs(patch, only=lambda fd: os.fstat(fd).st_ino == log)
            with pytest.raises(StorageError):
                await restarted.append("run-1", RECORDS[2])
        assert len(failed) == 1  # the log's sync after the cut; the .torn copy's sync worked
        assert beside(path, ".torn").read_bytes() == b"half a line"
        for journal in (restarted, JsonlJournal(tmp_path)):
            with pytest.raises(StorageError, match="earlier sync of this file failed"):
                await journal.append("run-1", RECORDS[2])
        assert path.read_bytes() == complete  # cut, and nothing written after the cut
        assert await JsonlJournal(tmp_path).load("run-1") == RECORDS[:2]


# ---- JsonlJournal: a resume reads the log once (JOURNAL-13) ----------------------------------


async def test_a_resume_parses_the_log_once(tmp_path, monkeypatch):
    """JOURNAL-13: a resume takes the lease, loads the run, then appends. The lease holder
    keeps what load parsed as its writer state, so the file is read and parsed once, not
    once by load and again by the first append."""
    async with asyncio.timeout(TIMEOUT_S):
        for record in RECORDS[:4]:
            await JsonlJournal(tmp_path).append("run-1", record)
        parsed: list[str] = []
        real_parse = journal_module._parse

        def spy(path, lines, run_id):
            parsed.append(run_id)
            return real_parse(path, lines, run_id)

        monkeypatch.setattr(journal_module, "_parse", spy)
        resumed = JsonlJournal(tmp_path)
        async with resumed.lease("run-1"):
            assert await resumed.load("run-1") == RECORDS[:4]
            for record in RECORDS[4:6]:
                await resumed.append("run-1", record)
            assert await resumed.load("run-1") == RECORDS[:6]
        assert parsed == ["run-1"]
        assert await JsonlJournal(tmp_path).load("run-1") == RECORDS[:6]


async def test_a_lease_holder_that_loaded_a_cut_off_line_repairs_it_on_its_first_write(tmp_path):
    """The writer state that load kept includes a cut-off last line still in the file. load
    changed nothing; the first append moves the line aside and writes after it."""
    async with asyncio.timeout(TIMEOUT_S):
        journal = JsonlJournal(tmp_path)
        for record in RECORDS[:2]:
            await journal.append("run-1", record)
        path = journal.path("run-1")
        crash_mid_write(path, b'{"v":1,"seq":2,')
        resumed = JsonlJournal(tmp_path)
        async with resumed.lease("run-1"):
            assert await resumed.load("run-1") == RECORDS[:2]
            await resumed.append("run-1", RECORDS[2])
        assert beside(path, ".torn").read_bytes() == b'{"v":1,"seq":2,'
        assert await JsonlJournal(tmp_path).load("run-1") == RECORDS[:3]


# ---- The golden shapes logs, and the schema snapshot (JOURNAL-8) -----------------------------

DATA = Path(__file__).parent / "data"
GOLDEN_SHAPES = sorted(DATA.glob("golden-v1-shapes-*.jsonl"))
# How each golden shapes log ends.
GOLDEN_ENDINGS = {
    "golden-v1-shapes-answer": StopReason.ANSWER,
    "golden-v1-shapes-max-turns": StopReason.MAX_TURNS,
    "golden-v1-shapes-max-tokens": StopReason.MAX_TOKENS,
    "golden-v1-shapes-budget": StopReason.BUDGET,
    "golden-v1-shapes-loop-detected": StopReason.LOOP_DETECTED,
    "golden-v1-shapes-cancelled": StopReason.CANCELLED,
    "golden-v1-shapes-error": StopReason.ERROR,
    "golden-v1-shapes-refusal": StopReason.ERROR,
    "golden-v1-shapes-content-filter": StopReason.ERROR,
    "golden-v1-shapes-defaults-answer": StopReason.ANSWER,
    "golden-v1-shapes-defaults-cancelled": StopReason.CANCELLED,
    # Stop reasons added in place since (ADR 0007 C and E), each with a golden log of its own.
    "golden-v1-shapes-refused": StopReason.REFUSED,
    "golden-v1-shapes-provider-unavailable": StopReason.PROVIDER_UNAVAILABLE,  # left open
    # The shapes of ADR 0009, written by tests/sdk/data/golden_loop_shapes.py.
    "golden-v1-shapes-tool-choice-reset": StopReason.ANSWER,
    "golden-v1-shapes-context-full": StopReason.CONTEXT_FULL,
    "golden-v1-shapes-context-window": StopReason.CONTEXT_FULL,
    "golden-v1-shapes-tool-output-stored": StopReason.ANSWER,
    # ADR 0001, amended 2026-12-27; written by tests/sdk/data/golden_cost_shapes.py.
    "golden-v1-shapes-cost-by-model": StopReason.ANSWER,
    "golden-v1-shapes-defaults-cost-by-model": StopReason.ANSWER,
    # The caller's controls, written by tests/sdk/data/golden_controls.py.
    "golden-v1-shapes-paused-and-decided": StopReason.ANSWER,
    "golden-v1-shapes-stop-requested": StopReason.CANCELLED,
    "golden-v1-shapes-tool-stopped-the-run": StopReason.ERROR,
    "golden-v1-shapes-rejected-answer": StopReason.ANSWER,
    "golden-v1-shapes-max-tool-calls": StopReason.MAX_TOOL_CALLS,
    "golden-v1-shapes-limits-raised": StopReason.ANSWER,
    "golden-v1-shapes-defaults-limits-raised": StopReason.ANSWER,
    # The shapes of ADR 0011, written by tests/sdk/data/golden_compaction.py.
    "golden-v1-shapes-compaction": StopReason.ANSWER,
    "golden-v1-shapes-defaults-compaction": StopReason.ANSWER,
    "golden-v1-shapes-too-long": StopReason.CONTEXT_FULL,
    # A repeat held back, and a limit the run never had: golden_held_back.py.
    "golden-v1-shapes-held-back": StopReason.ANSWER,
    # Written by tests/sdk/data/golden_recovery_shapes.py.
    "golden-v1-shapes-verified": StopReason.ANSWER,
    "golden-v1-shapes-picked-up": StopReason.ANSWER,
    "golden-v1-shapes-stored-verdict": StopReason.ANSWER,
    "golden-v1-shapes-resumed": StopReason.ANSWER,
    # Agents called by agents, a tool's cost and outside input: golden_agent_shapes.py.
    "golden-v1-shapes-tool-costs": StopReason.ANSWER,
    "golden-v1-shapes-child-run": StopReason.ANSWER,
    # A tool's own bound, and the shares of agents side by side: golden_money_shapes.py.
    "golden-v1-shapes-agents-share": StopReason.ANSWER,
    "golden-v1-shapes-child-share": StopReason.ANSWER,
    "golden-v1-shapes-share-raised": StopReason.ANSWER,
    "golden-v1-shapes-share-held": StopReason.ANSWER,
}


async def golden_records(path: Path, tmp_path: Path) -> list[Record]:
    """Load a golden log the way a run is loaded: through JsonlJournal, from its own file."""
    journal = JsonlJournal(tmp_path)
    shutil.copyfile(path, journal.path(path.stem))
    async with asyncio.timeout(TIMEOUT_S):
        return await journal.load(path.stem)


async def test_every_golden_shapes_log_is_here():
    assert [path.stem for path in GOLDEN_SHAPES] == sorted(GOLDEN_ENDINGS)


@pytest.mark.parametrize("path", GOLDEN_SHAPES, ids=lambda path: path.stem)
@pytest.mark.proof("every version 1 golden log still loads and folds")
async def test_the_golden_shapes_logs_still_load_and_fold(tmp_path, path):
    """NEVER EDIT tests/sdk/data/golden-v1-shapes-*.jsonl. golden-v1.jsonl holds one value per
    field, so a change that breaks only another value (cost_usd that must be a number, a
    tool error kind taken away) would pass it. These logs hold the other value of every
    optional and enum field, including those added in place since golden-v1 was written,
    each in a real run that ends its own way, with checksummed lines; the two "defaults"
    logs leave out every key that has a default. A change that makes one fail breaks the
    log format: it needs a new schema version, not a new golden file. A run left open for a
    provider to come back has no run_finished: its last event is the retryable failure, and
    the agent reads the run as provider_unavailable."""
    records = await golden_records(path, tmp_path)
    state = RunState.from_events([record.event for record in records])
    ending = GOLDEN_ENDINGS[path.stem]
    if ending is StopReason.PROVIDER_UNAVAILABLE:
        assert state.finished is None
        assert state.model_failure is not None and state.model_failure.retryable
        journal = JsonlJournal(tmp_path)
        agent = Agent("fake", provider=FakeLLM(), journal=journal)
        async with asyncio.timeout(TIMEOUT_S):
            result = await agent.aget(path.stem)
        assert result is not None
        assert (result.stop_reason, result.finished) == (ending, False)
    else:
        assert state.finished is not None
        assert state.finished.stop_reason is ending
    lines = path.read_bytes().split(b"\n")[:-1]
    assert all(line.endswith(b'"}') and b',"crc":"' in line for line in lines)
    started = state.started
    assert started is not None
    for record in records:  # every side effect kept the key its run gives it
        event = record.event
        if isinstance(event, ToolStarted):
            assert event.idempotency_key == idempotency_key(path.stem, event.call_id, started.nonce)


def values_at(records: list[Record], event_type: str, *fields: str) -> list[object]:
    """Each value stored at event.<fields...> in events of `event_type`. A record written
    before the field existed has none there, and is passed over, as is one whose value on
    the way there is null."""
    found: list[object] = []
    for record in records:
        if record.event.type != event_type:
            continue
        value: typing.Any = json.loads(dump_record(record))["event"]
        for name in fields:
            if not isinstance(value, dict) or name not in value:
                break
            value = value[name]
        else:
            found.append(value)
    return found


async def test_the_golden_logs_hold_every_value_version_1_can_store(tmp_path):
    """What the golden logs cover, written out, so a gap shows. The lists are version 1's,
    frozen: values added later get golden logs of their own."""
    records: list[Record] = []
    for path in [GOLDEN_V1, *GOLDEN_SHAPES]:
        records += await golden_records(path, tmp_path)

    def covers(event_type: str, *fields: str, values: typing.Iterable[object]) -> None:
        stored = values_at(records, event_type, *fields)
        missing = [v for v in values if v not in stored]
        assert not missing, f"no golden log holds {event_type}.{'.'.join(fields)} = {missing}"

    def kinds(event_type: str, *fields: str) -> set[str]:
        stored = values_at(records, event_type, *fields)
        return {"null" if value is None else type(value).__name__ for value in stored}

    assert {r.at is None for r in records} == {True, False}
    covers("run_started", "nonce", values=[""])
    assert kinds("run_started", "system") == {"null", "str"}
    no_limits = {
        "max_turns": None,
        "budget_usd": None,
        "loop_limit": None,
        "max_context_tokens": None,
        "max_tool_calls": None,
    }
    covers("run_started", "limits", values=[no_limits])
    assert kinds("run_started", "limits", "max_turns") == {"null", "int"}
    assert kinds("run_started", "limits", "budget_usd") == {"null", "float"}
    assert kinds("run_started", "limits", "loop_limit") == {"null", "int"}
    assert kinds("model_requested", "reserved_usd") == {"null", "float"}
    message = ("model_responded", "message")
    assert kinds(*message, "content") == {"null", "str"}
    assert kinds(*message, "refusal") == {"null", "str"}
    assert kinds(*message, "provider_state") == {"null", "dict"}
    covers(*message, "provider_state", "dialect", values=["openai-chat", "anthropic-messages"])
    assert {len(calls) > 0 for calls in values_at(records, *message, "tool_calls")} == {True, False}
    assert kinds("model_responded", "usage") == {"null", "dict"}
    assert kinds("model_responded", "cost_usd") == {"null", "float"}
    assert kinds("model_responded", "model") == {"null", "str"}
    covers(
        "model_responded",
        "finish_reason",
        values=[None, "stop", "tool_calls", "length", "content_filter", "refusal"],
    )
    covers("model_responded", "cache_safe", values=[True, False])
    covers("model_responded", "lost_attempts", values=[0, 1])
    assert kinds("model_failed", "status") == {"null", "int"}
    covers("model_failed", "retryable", values=[True, False])
    covers("model_failed", "lost_attempts", values=[0, 1])
    assert values_at(records, "cancel_requested")
    covers("tool_started", "attempt_id", values=[""])
    assert any(values_at(records, "tool_started", "attempt_id"))
    tool_errors = [None, *typing.get_args(ToolErrorKind)]
    covers("tool_finished", "error", values=tool_errors)
    covers("tool_finished", "reported", values=[True, False])
    covers("approval_decided", "approved", values=[True, False])
    assert kinds("outcome_requested", "note") == {"null", "str"}
    covers("run_finished", "stop_reason", values=STORED_STOP_REASONS_V1)
    covers("run_finished", "stop_reason", values=["refused"])  # added since, a log of its own
    # The shapes of ADR 0009, each added since with a log of its own.
    covers("run_finished", "stop_reason", values=["context_full"])
    covers("run_started", "reset_tool_choice", values=[True, False])
    assert kinds("run_started", "limits", "max_context_tokens") == {"null", "int"}
    covers("model_responded", "finish_reason", values=["context_window"])
    assert all(values_at(records, "tool_output_stored", "text"))
    # ADR 0001, amended: the other two parts of a request only a faulty provider can change.
    covers("model_responded", "prefix_break", values=[None, "settings", "tools"])
    split = [
        part for parts in values_at(records, "model_responded", "cost_by_model") for part in parts
    ]
    assert {part["cost_usd"] is None for part in split} == {True, False}
    # The caller's controls, each added since with a log of its own.
    covers("run_finished", "stop_reason", values=["max_tool_calls"])
    assert kinds("run_started", "limits", "max_tool_calls") == {"null", "int"}
    assert kinds("approval_decided", "note") == {"null", "str"}
    assert kinds("approval_decided", "by") == {"null", "str"}
    covers("approval_decided", "retry", values=[True, False])
    covers("run_paused", "kind", values=["approval", "outcome"])
    assert all(values_at(records, "stop_requested", "reason"))
    assert kinds("tool_finished", "stop") == {"null", "str"}
    assert all(values_at(records, "answer_rejected", "feedback"))
    for limit in ("budget_usd", "max_turns", "max_context_tokens", "max_tool_calls"):
        assert kinds("limits_raised", "limits", limit) - {"null"}, limit
    # The shapes of ADR 0011, the same way.
    covers("model_failed", "too_long", values=[True])  # False is never stored
    assert kinds("compaction_requested", "reserved_usd") == {"null", "float"}
    assert kinds("compaction_failed", "status") == {"null", "int"}
    covers("compaction_failed", "retryable", values=[True, False])
    covers("compaction_failed", "lost_attempts", values=[0, 1])
    covers("compaction_failed", "replied", values=[True, False])
    assert kinds("compaction_failed", "usage") == {"null", "dict"}
    assert kinds("compaction_failed", "cost_usd") == {"null", "float"}
    assert kinds("compaction_failed", "model") == {"null", "str"}
    assert kinds("context_compacted", "usage") == {"null", "dict"}
    assert kinds("context_compacted", "cost_usd") == {"null", "float"}
    assert kinds("context_compacted", "model") == {"null", "str"}
    covers("context_compacted", "lost_attempts", values=[0, 1])
    actions = values_at(records, "context_compacted", "actions")
    assert {bool(lines) for lines in actions} == {True, False}
    covers("tool_finished", "repeats", values=["m1"])  # None is never stored
    assert values_at(records, "compaction_failed", "request_hash")  # and so is this one's
    # A tool's check, and a recovery scan's pickups.
    covers("tool_finished", "verdict", values=[None, *typing.get_args(VerdictKind)])
    covers("tool_finished", "verified", values=[True, False])
    assert kinds("tool_finished", "verdict_note") == {"null", "str"}
    covers("tool_output_stored", "verdict", values=[None, "happened", "still_unknown"])
    covers("tool_output_stored", "verified", values=[True, False])
    assert kinds("tool_output_stored", "verdict_note") == {"null", "str"}
    covers("run_picked_up", "pickups", values=[0, 1, 2])
    # Agents called by agents, what tools spend, and outside text in the input.
    assert kinds("run_started", "parent_run_id") == {"null", "str"}
    assert kinds("run_started", "parent_call_id") == {"null", "str"}
    covers("run_started", "outside", values=[[], [{"start": 22, "end": 43, "source": "email"}]])
    assert kinds("tool_finished", "cost_usd") == {"null", "float"}
    assert kinds("tool_finished", "child_run_id") == {"null", "str"}
    covers("tool_finished", "partly_done", values=[True, False])
    covers("tool_output_stored", "cost_usd", values=[0.005])
    assert values_at(records, "tool_spent", "child_run_id")
    waiting = [c for found in values_at(records, "children_waiting", "children") for c in found]
    assert {c["stop_reason"] for c in waiting} == {"needs_approval", None, "budget"}
    # A tool's own bound, and what agents side by side may spend. False and null are not stored.
    assert all(values_at(records, "tool_reserved", "reserved_usd"))
    assert kinds("tool_started", "reserved_usd") == {"float"}
    assert kinds("run_started", "share_usd") == {"float"}
    covers("limits_raised", "by_parent", values=[True])
    assert kinds("limits_raised", "share_usd") == {"float"}
    assert {type(c["holds_usd"]) for c in waiting if "holds_usd" in c} == {float}
    assert kinds("run_finished", "answer") == {"null", "str"}
    assert kinds("run_finished", "error") == {"null", "str"}


def keys_a_line_may_leave_out() -> set[tuple[str, ...]]:
    """Each key that a version 1 line may leave out, read from the record's JSON schema: a
    property its object does not require, because the field has a default. As ("record",
    key) for the envelope, or (event type, key, key inside it...)."""
    schema = TypeAdapter(Record).json_schema()

    def resolve(node: dict[str, typing.Any]) -> dict[str, typing.Any]:
        while "$ref" in node:
            node = schema["$defs"][node["$ref"].rsplit("/", 1)[1]]
        return node

    found: set[tuple[str, ...]] = set()

    def walk(node: dict[str, typing.Any], where: tuple[str, ...]) -> None:
        node = resolve(node)
        for branch in node.get("anyOf", []) + node.get("oneOf", []):
            walk(branch, where)
        if "items" in node:
            walk(node["items"], where)
        for name, value in node.get("properties", {}).items():
            if name not in node.get("required", []):
                found.add((*where, name))
            walk(value, (*where, name))

    found |= {("record", name) for name in schema["properties"] if name not in schema["required"]}
    for branch in schema["properties"]["event"]["oneOf"]:
        event = resolve(branch)
        walk(event, (event["properties"]["type"]["const"],))
    return found


def objects_at(node: typing.Any, names: list[str]) -> typing.Iterator[dict[str, typing.Any]]:
    """The JSON objects at node.<names...>, going into every item of a list on the way."""
    if isinstance(node, list):
        for item in node:
            yield from objects_at(item, names)
    elif isinstance(node, dict):
        if not names:
            yield node
        elif names[0] in node:
            yield from objects_at(node[names[0]], names[1:])


async def test_the_golden_logs_leave_out_every_key_version_1_may_leave_out():
    """A field with a default may be missing from a stored line: a line written before the
    field was added in place has none. Only a line without the key shows that the default
    is still there to fill it in, so some golden line leaves out each key the record schema
    does not require. Two never go: "v", without which load_record refuses a line, and an
    event's "type", which says what the event is."""
    lines = []
    for path in [GOLDEN_V1, *GOLDEN_SHAPES]:
        for line in path.read_bytes().splitlines():
            raw = json.loads(line)
            raw.pop("crc", None)
            lines.append(raw)
    may_leave_out = keys_a_line_may_leave_out()
    assert {("record", "at"), ("run_started", "nonce"), ("model_failed", "status")} <= may_leave_out
    never_left_out = []
    for where, *names in sorted(may_leave_out):
        if names[-1] == "type" or (where, *names) == ("record", "v"):
            continue
        holders = [raw if where == "record" else raw["event"] for raw in lines]
        holders = [h for h in holders if where == "record" or h["type"] == where]
        parents = [parent for holder in holders for parent in objects_at(holder, names[:-1])]
        if all(names[-1] in parent for parent in parents):
            never_left_out.append(".".join([where, *names]))
    assert never_left_out == []


# The stop reasons a version 1 run_finished could hold when the golden logs were written (the
# two pauses never finish a run). Frozen: a stop reason added later gets a golden log of its own.
STORED_STOP_REASONS_V1 = [
    "answer",
    "max_turns",
    "max_tokens",
    "budget",
    "loop_detected",
    "cancelled",
    "error",
]


def normalized_schema(node: typing.Any, *, names: bool = False) -> typing.Any:
    """The record schema, without what changes between pydantic versions or does not change
    the format: titles and descriptions (class names and docstrings), an "enum" that repeats
    a "const", 0.0 written for 0 (pydantic 2.7 does both), and "additionalProperties": true,
    which says what its absence says (pydantic 2.7 leaves it out). `names`: `node` maps field
    or model names to schemas, and no name is dropped."""
    if isinstance(node, dict):
        kept = {}
        for key, value in node.items():
            if not names and key in ("title", "description"):
                continue
            if not names and key == "enum" and "const" in node and value == [node["const"]]:
                continue
            if not names and key == "additionalProperties" and value is True:
                continue
            kept[key] = normalized_schema(value, names=key in ("properties", "$defs"))
        return kept
    if isinstance(node, list):
        return [normalized_schema(value) for value in node]
    if isinstance(node, float) and node.is_integer():
        return int(node)
    return node


SCHEMA_SNAPSHOT = DATA / "record-schema-v1.json"


async def test_the_record_schema_is_the_snapshot():
    """Any change to what a record can hold shows up here, so it is decided on, not slipped
    in: is it compatible with every stored log (a new optional field, read with its default),
    or does it need a new schema version? Once decided, write the new snapshot with
        MESHLOOP_WRITE_SCHEMA_SNAPSHOT=1 python -m pytest tests/sdk/test_journal_events.py -k snapshot
    and review its diff. (Adding StopReason.REFUSED and PROVIDER_UNAVAILABLE is such a
    change: compatible, since old logs never hold them.)"""
    schema = normalized_schema(TypeAdapter(Record).json_schema())
    if os.environ.get("MESHLOOP_WRITE_SCHEMA_SNAPSHOT"):
        SCHEMA_SNAPSHOT.write_text(json.dumps(schema, indent=1, sort_keys=True) + "\n")
    assert schema == json.loads(SCHEMA_SNAPSHOT.read_text())
