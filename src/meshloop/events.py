"""The event log: the single source of truth for a run.

A run is an append-only list of events. The messages sent to the model, the cost, the stop
reason and the point to resume from are all computed from that list (see ``state.py``).
Two consequences carry the whole design:

* Durability is just persisting the list (see ``journal.py``).
* Resuming continues from the log: a model reply or tool result that is in the log is read
  back, never produced again. (What happens to a step that was cut off is in DESIGN.md.)

Each stored record is an envelope ``{"v": 1, "seq": 3, "at": ..., "event": {...}}``.
``seq`` numbers the events of one run from 0 with no gaps, so a retried write of the same
event is recognised and ignored, and a different event at a taken ``seq`` is a conflict.
``v`` is the schema version: later versions may add event types, and a log written by a
newer version is refused instead of being misread.
"""

from __future__ import annotations

import json
from typing import Annotated, Literal

from pydantic import Field, TypeAdapter, ValidationError

from .errors import LogError
from .types import AssistantMessage, Frozen, StopReason, ToolCall, Usage

SCHEMA_VERSION = 1

ToolErrorKind = Literal[
    "unknown_tool", "bad_arguments", "timeout", "exception", "denied", "blocked"
]


class RunStarted(Frozen):
    """First event of every run."""

    type: Literal["run_started"] = "run_started"
    run_id: str
    input: str
    model: str
    fingerprint: str  # hash of model + system prompt + tools and their rules; checked on resume
    # Random per run. It goes into every idempotency key, so a run id that is used again
    # (after its log was deleted) still gets new keys and the outside system does not drop
    # the new run's actions as repeats of the old one's.
    nonce: str = ""
    system: str | None = None  # the system prompt, so the log says what the model was told


class ModelResponded(Frozen):
    """The model answered call number ``turn`` (1-based)."""

    type: Literal["model_responded"] = "model_responded"
    turn: int
    message: AssistantMessage
    usage: Usage
    cost_usd: float | None
    finish_reason: str | None
    model: str | None
    latency_ms: float
    prefix_hash: str  # sha256 of the system prompt and tool schemas as sent
    cache_safe: bool  # this request began with the previous request, byte for byte


class ToolStarted(Frozen):
    """A tool call is about to run. Written before the call, so a crash leaves a trace."""

    type: Literal["tool_started"] = "tool_started"
    turn: int
    call_id: str
    name: str
    idempotency_key: str


class ToolFinished(Frozen):
    """A tool call ended. ``output`` is exactly the text the model will read."""

    type: Literal["tool_finished"] = "tool_finished"
    turn: int
    call_id: str
    name: str
    output: str
    error: ToolErrorKind | None = None  # None means the call succeeded
    duration_ms: float = 0.0
    # True: the call was cut off and a person reported what happened (``outcomes=``); the
    # tool itself never returned this output.
    reported: bool = False


class ApprovalRequested(Frozen):
    """The run paused because ``call`` needs a human decision."""

    type: Literal["approval_requested"] = "approval_requested"
    turn: int
    call: ToolCall


class OutcomeRequested(Frozen):
    """The run paused because ``call`` was cut off after it started, and only a person can
    say what it did. Continue the run with ``outcomes={call_id: "what happened"}``.

    Without this event a call that is running right now and one that a crash cut off look
    the same in the log; with it, a status check tells "working" from "waiting for you".
    """

    type: Literal["outcome_requested"] = "outcome_requested"
    turn: int
    call: ToolCall


class ApprovalDecided(Frozen):
    """A human (or the approve callback) decided on a call. Belongs to this run's log only."""

    type: Literal["approval_decided"] = "approval_decided"
    call_id: str
    approved: bool


class RunFinished(Frozen):
    """Last event of a run. A run with this event is never continued."""

    type: Literal["run_finished"] = "run_finished"
    stop_reason: StopReason
    answer: str | None = None
    error: str | None = None


Event = Annotated[
    RunStarted
    | ModelResponded
    | ToolStarted
    | ToolFinished
    | ApprovalRequested
    | ApprovalDecided
    | OutcomeRequested
    | RunFinished,
    Field(discriminator="type"),
]


class Record(Frozen):
    """How an event is stored: its position in the run, the schema version and a timestamp.

    ``at`` (Unix seconds) is for people reading the log. It never reaches the model, and it
    is ignored when a retried write is compared with the stored one.
    """

    v: int = SCHEMA_VERSION
    seq: int
    at: float | None = None
    event: Event


_RECORD = TypeAdapter(Record)


def dump_record(record: Record) -> str:
    """One record as one line of JSON."""
    return record.model_dump_json()


def load_record(line: str) -> Record:
    """Parse one stored line. Refuses unknown versions instead of guessing."""
    try:
        raw = json.loads(line)
    except json.JSONDecodeError as exc:
        raise LogError(f"log line is not JSON: {exc}") from None
    version = raw.get("v") if isinstance(raw, dict) else None
    if type(version) is not int or version != SCHEMA_VERSION:  # True == 1, so check the type
        raise LogError(
            f"log record has schema version {version!r}; this meshloop reads version "
            f"{SCHEMA_VERSION}. A newer meshloop wrote it, or it is not a meshloop log."
        )
    try:
        return _RECORD.validate_python(raw)
    except ValidationError as exc:
        raise LogError(
            f"log record does not match schema version {SCHEMA_VERSION}: {exc}"
        ) from None
