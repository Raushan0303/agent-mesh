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

from pydantic import Field, TypeAdapter, ValidationError, model_validator

from .errors import LogError
from .types import (
    AssistantMessage,
    Frozen,
    OutsideSpan,
    RunLimits,
    StopReason,
    ToolCall,
    Usage,
)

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
    # The limits the run started with. A resume runs under the stricter of these and its
    # own agent's limits, so it can never loosen them (ADR 0007).
    limits: RunLimits = Field(default_factory=RunLimits)
    # True: a forced tool_choice is sent only until a reply calls a tool, then "auto" (ADR
    # 0009). Kept here, so whoever continues the run sends what it would have sent. False in
    # logs written before the rule: those runs keep their forced choice.
    reset_tool_choice: bool = False
    # The run and the tool call that started this one (``arun(parent=...)``), or neither.
    parent_run_id: str | None = Field(default=None, min_length=1)
    parent_call_id: str | None = Field(default=None, min_length=1)
    # The parts of ``input`` the caller marked as text from outside, in order. The taint gate
    # reads them; the model reads ``input`` as it is.
    outside: tuple[OutsideSpan, ...] = ()

    @model_validator(mode="after")
    def _the_parent_and_the_outside_parts_make_sense(self) -> RunStarted:
        if (self.parent_run_id is None) != (self.parent_call_id is None):
            raise ValueError("parent_run_id and parent_call_id are set together or not at all")
        if self.parent_run_id == self.run_id:
            raise ValueError("a run cannot be its own parent")
        at = 0
        for span in self.outside:
            if span.start < at or span.end > len(self.input):
                raise ValueError("the outside parts of the input overlap, or end after it")
            at = span.end
        return self


class ModelRequested(Frozen):
    """A model call for ``turn`` is about to be sent. Written, and stored durably, before
    the request leaves, so a call whose reply never reaches the log is still counted.

    ``reserved_usd`` is the most the call can cost (``Price.ceiling``), or None when that
    cannot be bounded (no price for the model, or no ``max_output_tokens``). Until the reply
    is stored, the run counts the reservation as spent; the reply's real cost then replaces
    it. A request that never gets a reply stays counted at its reservation.

    ``attempt_id`` is random per request, so two drivers that both reach this point write
    different records: the second write conflicts, and its request is never sent.
    """

    type: Literal["model_requested"] = "model_requested"
    turn: int
    reserved_usd: float | None = Field(ge=0, allow_inf_nan=False)
    attempt_id: str = Field(min_length=1)


class ModelResponded(Frozen):
    """The model answered call number ``turn`` (1-based)."""

    type: Literal["model_responded"] = "model_responded"
    turn: int
    message: AssistantMessage
    usage: Usage | None  # None: the provider reported no token counts
    cost_usd: float | None
    finish_reason: str | None
    model: str | None
    latency_ms: float
    # sha256 of the system prompt, the tool schemas and the reply-shaping settings, as sent
    prefix_hash: str
    cache_safe: bool  # this request began with the previous request, byte for byte
    # Attempts within the call, before the one that answered, that may have been billed
    # (``ModelResponse.lost_attempts``). Each counts at the call's reservation.
    lost_attempts: int = Field(default=0, ge=0)


class ModelFailed(Frozen):
    """The model call for ``turn`` failed after the provider's own retries.

    Retryable (an outage, a rate limit): the run is left open with
    ``stop_reason="provider_unavailable"``, and ``arun(run_id=...)`` tries again later.
    Not retryable (a bad key, a request the server refuses): the run finishes with
    ``error``. ``lost_attempts`` counts the attempts that may have been billed, the last
    one included. ``status`` is the HTTP status of the failed attempt, when it had one; the
    agent records None for any value that is not a three-digit status.
    """

    type: Literal["model_failed"] = "model_failed"
    turn: int
    error: str
    status: int | None = None
    retryable: bool
    lost_attempts: int = Field(default=0, ge=0)


class CancelRequested(Frozen):
    """The caller asked the run to stop (``cancel``) when it could not stop at once: a side
    effect was cut off and its outcome is unknown. The run finishes with ``cancelled`` as
    soon as every such call has a result, without the caller asking again."""

    type: Literal["cancel_requested"] = "cancel_requested"


class ToolStarted(Frozen):
    """A tool call is about to run. Written before the call, so a crash leaves a trace."""

    type: Literal["tool_started"] = "tool_started"
    turn: int
    call_id: str
    name: str
    idempotency_key: str
    # Random per start. Two drivers that both reach this call write different records, so
    # the second write conflicts before its tool runs. Empty in logs written before it.
    attempt_id: str = ""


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
    # What the call says it spent, in USD, beyond any ``tool_spent`` before it. None: an amount
    # it does not know, which makes the run's cost unknown. 0.0: nothing, or it did not say.
    # With ``child_run_id``, a run the call started or continued, it is all that run has cost.
    cost_usd: float | None = Field(default=0.0, ge=0, allow_inf_nan=False)
    child_run_id: str | None = Field(default=None, min_length=1)
    # True: the call failed after it had changed the outside world (an agent that paid, then
    # ran out of budget), so asking for it again could do that twice.
    partly_done: bool = False


class ToolOutputStored(Frozen):
    """A tool returned a text too long to show the model whole (``offload_over_chars``, ADR
    0009). ``text`` is that text, as the hooks left it; the call's ``tool_finished``, written
    right after, holds the preview the model reads, which names ``handle``. The tool has
    returned once this is stored, so after a crash between the two records the result is
    finished from here and the tool does not run again."""

    type: Literal["tool_output_stored"] = "tool_output_stored"
    turn: int
    call_id: str
    name: str
    handle: str  # what read_result takes: context.handle_for(run_id, call_id)
    text: str
    duration_ms: float = Field(ge=0)  # the call's own, for the tool_finished that follows
    cost_usd: float | None = Field(default=0.0, ge=0, allow_inf_nan=False)  # as there
    child_run_id: str | None = Field(default=None, min_length=1)


class ToolSpent(Frozen):
    """Money a tool call spent that no result of it holds: its attempt was cut off, or the agent
    it runs waits, or it spent on more than one thing, or a hook spent it. Written as soon as the
    agent hears of it, so the budget counts it whatever becomes of the call. That can be in a
    later turn, when a thread that passed its timeout goes on.

    ``cost_usd`` is added to what the run has spent. With ``child_run_id`` it is all that run
    has cost so far, and replaces what was counted for it before. None: an unknown amount."""

    type: Literal["tool_spent"] = "tool_spent"
    turn: int
    call_id: str
    cost_usd: float | None = Field(ge=0, allow_inf_nan=False)
    child_run_id: str | None = Field(min_length=1)


class WaitingChild(Frozen):
    """A run that a tool call started (``Agent.as_tool``) and that is not over. ``stop_reason``
    is why it waits, as its own ``RunResult`` says: ``needs_approval``, ``outcome_unknown``,
    ``provider_unavailable``. None: nobody knows, since another caller is driving it or going on
    with it raised an exception, and ``note`` says which."""

    call_id: str  # the call, in this run
    run_id: str = Field(min_length=1)  # the run it started
    stop_reason: StopReason | None
    note: str | None


class ChildrenWaiting(Frozen):
    """The run paused because agents that its tool calls run (``Agent.as_tool``) are waiting.
    Continue each child, then this run: the calls run again, and each one reads how its child
    ended. One record for all of them, and none when a later ``arun`` finds nothing changed."""

    type: Literal["children_waiting"] = "children_waiting"
    turn: int
    children: tuple[WaitingChild, ...] = Field(min_length=1)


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
    # What the person should know before checking, such as "it passed its 30 s timeout and
    # its thread was still running in this process when the run paused".
    note: str | None = None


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
    | ModelRequested
    | ModelResponded
    | ModelFailed
    | ToolStarted
    | ToolFinished
    | ToolOutputStored
    | ToolSpent
    | ChildrenWaiting
    | ApprovalRequested
    | ApprovalDecided
    | OutcomeRequested
    | CancelRequested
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
    """Parse one stored line. Refuses unknown versions instead of guessing.

    Reading is strict: a value of the wrong JSON type is refused, never converted, so
    ``"approved": "yes"`` or ``"turn": "1"`` makes the log unreadable instead of approving a
    call. (JSON arrays still read as tuples, and integers as floats: neither loses meaning.)
    """
    try:
        raw = json.loads(line)
    except (ValueError, RecursionError) as exc:  # bad JSON, a 4,300+ digit int, deep nesting
        raise LogError(f"log line is not JSON: {exc}") from None
    version = raw.get("v") if isinstance(raw, dict) else None
    if type(version) is not int or version != SCHEMA_VERSION:  # True == 1, so check the type
        raise LogError(
            f"log record has schema version {version!r}; this meshloop reads version "
            f"{SCHEMA_VERSION}. A newer meshloop wrote it, or it is not a meshloop log."
        )
    try:
        return _RECORD.validate_json(line, strict=True)
    except ValidationError as exc:
        raise LogError(
            f"log record does not match schema version {SCHEMA_VERSION}: {exc}"
        ) from None


__all__ = [
    "SCHEMA_VERSION",
    "ApprovalDecided",
    "ApprovalRequested",
    "CancelRequested",
    "ChildrenWaiting",
    "Event",
    "ModelFailed",
    "ModelRequested",
    "ModelResponded",
    "OutcomeRequested",
    "Record",
    "RunFinished",
    "RunStarted",
    "ToolErrorKind",
    "ToolFinished",
    "ToolOutputStored",
    "ToolSpent",
    "ToolStarted",
    "WaitingChild",
    "dump_record",
    "load_record",
]
