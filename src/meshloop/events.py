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
from typing import Annotated, Any, Literal

from pydantic import (
    Field,
    SerializerFunctionWrapHandler,
    TypeAdapter,
    ValidationError,
    model_serializer,
    model_validator,
)

from .errors import LogError
from .types import (
    STOP_RUN_REASONS,
    AssistantMessage,
    Frozen,
    ModelCost,
    OutsideSpan,
    PrefixPart,
    RunLimits,
    StopReason,
    ToolCall,
    Usage,
)

SCHEMA_VERSION = 1

ToolErrorKind = Literal[
    "unknown_tool", "bad_arguments", "timeout", "exception", "denied", "blocked", "did_not_happen"
]
VerdictKind = Literal["happened", "did_not_happen", "still_unknown"]


def _check_stop_run(reason: StopReason) -> None:
    if reason not in STOP_RUN_REASONS:
        raise ValueError(f"a hook or a tool cannot stop a run with {reason.value!r}")


def _without_defaults(fields: dict[str, Any], **values: object) -> dict[str, Any]:
    """``fields`` as they are stored, without each of these that has no value. A record that does
    not use a field added later keeps the bytes it had, so an older meshloop still reads it."""
    unused = {name for name, value in values.items() if value is None}
    return {name: value for name, value in fields.items() if name not in unused}


class OutsideTool(Frozen):
    """A tool whose definition somebody else can change (an MCP server's), as it was when the
    run started: what the model was told, its flags, ``source``, which says whose tool it is (the
    MCP client's name), and ``version``, which names the whole definition
    (``MCPTool.fingerprint``). The run goes on under it after the server changed."""

    source: str = Field(min_length=1)
    name: str = Field(min_length=1)
    description: str
    parameters: dict[str, Any]
    requires_approval: bool
    side_effect: bool
    idempotent: bool
    version: str = Field(min_length=1)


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

    # Empty in logs written before it: such a run cannot go on once its server has changed.
    outside_tools: tuple[OutsideTool, ...] = ()
    # The run's part of what was left of its parent's budget, when other agents ran beside it. It
    # makes no call that could take its cost past this, so that together they cannot pass it
    # (DESIGN.md, "Agents that call agents"). None: it had no such part, and nothing is stored.
    share_usd: float | None = Field(default=None, ge=0, allow_inf_nan=False)

    @model_serializer(mode="wrap")
    def _store_a_share_only_when_there_is_one(
        self, stored: SerializerFunctionWrapHandler
    ) -> dict[str, Any]:
        return _without_defaults(stored(self), share_usd=self.share_usd)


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
    # With ``cache_safe`` False: the first part of the request that changed. None when nothing
    # did, when it cannot be told, and in logs written before it (ADR 0001).
    prefix_break: PrefixPart | None = None
    # When more than one model served the call (a server-side fallback): what each attempt
    # used and cost, in the order they ran. Empty when ``model`` served it alone, and in logs
    # written before it. ``cost_usd`` is their sum, or None when one of them is unknown.
    cost_by_model: tuple[ModelCost, ...] = ()


class ModelFailed(Frozen):
    """The model call for ``turn`` failed after the provider's own retries.

    Retryable (an outage, a rate limit): the run is left open with
    ``stop_reason="provider_unavailable"``, and ``arun(run_id=...)`` tries again later.
    Not retryable (a bad key, a request the server refuses): the run finishes with
    ``error``. ``lost_attempts`` counts the attempts that may have been billed, the last
    one included. ``status`` is the HTTP status of the failed attempt, when it had one; the
    agent records None for any value that is not a three-digit status.

    ``too_long``: the server refused the request because it does not fit the model's window
    (``ProviderError.too_long``). The run then compacts, or ends with ``context_full``. It is
    stored only when true, so every other failure keeps the form it had before ADR 0011.
    """

    type: Literal["model_failed"] = "model_failed"
    turn: int
    error: str
    status: int | None = None
    retryable: bool
    lost_attempts: int = Field(default=0, ge=0)
    too_long: bool = False

    @model_serializer(mode="wrap")
    def _store_too_long_only_when_true(
        self, stored: SerializerFunctionWrapHandler
    ) -> dict[str, Any]:
        fields: dict[str, Any] = stored(self)
        if not self.too_long:
            fields.pop("too_long", None)
        return fields


class CompactionRequested(Frozen):
    """The run is about to ask the model for a summary of its turns 1 to ``through_turn``
    (``Agent(compaction=...)``), before the model call for ``turn``. Written before the call
    leaves, as ``model_requested`` is, and counted the same way: ``reserved_usd`` is spent
    until the summary's cost replaces it, and ``attempt_id`` keeps two drivers apart."""

    type: Literal["compaction_requested"] = "compaction_requested"
    turn: int = Field(ge=1)
    through_turn: int = Field(ge=1)
    reserved_usd: float | None = Field(ge=0, allow_inf_nan=False)
    attempt_id: str = Field(min_length=1)


class ContextCompacted(Frozen):
    """From the model call for ``turn`` on, ``summary`` and ``actions`` stand in the prompt for
    turns 1 to ``through_turn``. Only the prompt changes: those turns stay in the log.

    ``actions`` comes from the log, not from the model: one line for each side effect those
    turns did, so the model is told of it whatever the summary left out. The other fields
    describe the summary call, as in ``model_responded``."""

    type: Literal["context_compacted"] = "context_compacted"
    turn: int = Field(ge=1)
    through_turn: int = Field(ge=1)
    summary: str = Field(min_length=1)
    actions: tuple[str, ...]
    usage: Usage | None
    cost_usd: float | None
    model: str | None
    latency_ms: float
    lost_attempts: int = Field(ge=0)


class CompactionFailed(Frozen):
    """The summary call for ``turn`` failed, or its reply was not usable (no text, a tool call,
    a refusal, cut off), which is never retryable: it does not pause the run. The run goes on
    without the summary while the next request fits, and may ask again when it does not. ``error``
    says why in fixed words, since that decides what is asked next.

    The first fields are those of ``model_failed``. ``replied``: a reply did come, so what it
    cost is known as for any reply: ``usage``, ``cost_usd`` and ``model`` describe it, as in
    ``context_compacted``, and ``lost_attempts`` counts only the attempts before it. Without a
    reply those three are None."""

    type: Literal["compaction_failed"] = "compaction_failed"
    turn: int = Field(ge=1)
    error: str
    status: int | None
    retryable: bool
    lost_attempts: int = Field(ge=0)
    replied: bool
    usage: Usage | None
    cost_usd: float | None
    model: str | None
    # A hash of the whole call that failed, so that the same ``raise_limits=`` sent twice does not
    # pay twice for a reply that was no use (ADR 0011, 14). None (a log from before it) is not stored.
    request_hash: str | None = Field(default=None, min_length=1)

    @model_serializer(mode="wrap")
    def _store_hash_only_when_set(self, stored: SerializerFunctionWrapHandler) -> dict[str, Any]:
        fields: dict[str, Any] = stored(self)
        if self.request_hash is None:
            fields.pop("request_hash", None)
        return fields


class CancelRequested(Frozen):
    """The caller asked the run to stop (``cancel``) when it could not stop at once: a step was
    at work, or a side effect was cut off and its outcome is unknown. Nothing new starts, and the
    run finishes with ``cancelled`` as soon as no such call is left, without the caller asking
    again."""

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
    # The most this attempt can cost, when its tool says so (``tool_reserved`` says what for).
    # None is not stored, so other records keep the bytes they had.
    reserved_usd: float | None = Field(default=None, ge=0, allow_inf_nan=False)

    @model_serializer(mode="wrap")
    def _store_a_reservation_only_when_there_is_one(
        self, stored: SerializerFunctionWrapHandler
    ) -> dict[str, Any]:
        return _without_defaults(stored(self), reserved_usd=self.reserved_usd)


class ToolReserved(Frozen):
    """A read-only call of a tool that says what one call can cost at most
    (``tool(max_cost_usd=...)``) is about to run. Written before it runs, so that a process that
    dies in the middle of it leaves the amount behind. (A side effect has its ``tool_started`` for
    that, which holds the amount.)

    Until the call has a result of its own, the run counts ``reserved_usd`` as spent, or what the
    call has reported since when that is more. An attempt whose end nobody saw stays counted so.
    ``attempt_id`` is random per attempt, as in ``tool_started``."""

    type: Literal["tool_reserved"] = "tool_reserved"
    turn: int
    call_id: str
    reserved_usd: float = Field(ge=0, allow_inf_nan=False)
    attempt_id: str = Field(min_length=1)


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
    # The tool returned StopRun: the run ends with this stop reason, and ``output`` says why.
    # Here and not in a record of its own, so no crash can keep the result and lose the stop.
    stop: StopReason | None = None

    @model_validator(mode="after")
    def _a_tool_may_ask_for_this_stop(self) -> ToolFinished:
        if self.stop is not None:
            _check_stop_run(self.stop)
        return self

    # What the tool's own check said of the call (``tool(verify=...)``), or None: it has no
    # check, or the call never ran. ``verdict_note`` is the check's text when it is not the output.
    verdict: VerdictKind | None = None
    verdict_note: str | None = None
    # True: the check gave this output. The call was cut off, or its tool failed although the
    # action took effect; the tool itself never returned this output.
    verified: bool = False
    # What the call says it spent, in USD, beyond any ``tool_spent`` before it. None: an amount
    # it does not know, which makes the run's cost unknown. 0.0: nothing, or it did not say.
    # With ``child_run_id``, a run the call started or continued, it is all that run has cost.
    cost_usd: float | None = Field(default=0.0, ge=0, allow_inf_nan=False)
    child_run_id: str | None = Field(default=None, min_length=1)
    # True: the call failed after it had changed the outside world (an agent that paid, then
    # ran out of budget), so asking for it again could do that twice.
    partly_done: bool = False
    # The call was not run: a summary had taken the same action out of the conversation, and
    # ``output`` repeats the result of the call with this id (ADR 0011). None is not stored, so a
    # log without such a call is one that an older meshloop reads.
    repeats: str | None = Field(default=None, min_length=1)

    @model_serializer(mode="wrap")
    def _store_repeats_only_when_set(self, stored: SerializerFunctionWrapHandler) -> dict[str, Any]:
        fields: dict[str, Any] = stored(self)
        if self.repeats is None:
            fields.pop("repeats", None)
        return fields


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
    # The verdict of the tool's check, for the tool_finished that follows: see there. A crash
    # between the two records must not lose it, or whose text this is.
    verdict: VerdictKind | None = None
    verdict_note: str | None = None
    verified: bool = False
    cost_usd: float | None = Field(default=0.0, ge=0, allow_inf_nan=False)  # as there
    child_run_id: str | None = Field(default=None, min_length=1)


class ToolSpent(Frozen):
    """Money a tool call spent that no result of it holds: it was reported while the call was
    running, or its attempt was cut off, or the agent it runs waits, or it spent on more than one
    thing, or a hook spent it. Written as soon as the agent hears of it, so the budget counts it
    whatever becomes of the call. That can be in a later turn, when a thread that passed its
    timeout goes on.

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
    ``provider_unavailable``. ``budget``: it has used up what this run gave it, and goes on when
    this run has more to give, which needs nobody. None: nobody knows, since another caller is
    driving it or going on with it raised an exception, and ``note`` says which.

    ``holds_usd``: what that run may still spend of what it was given, when this run has other agents
    that are not over. They are not given it. None, and not stored, when there is no other."""

    call_id: str  # the call, in this run
    run_id: str = Field(min_length=1)  # the run it started
    stop_reason: StopReason | None
    note: str | None
    holds_usd: float | None = Field(default=None, ge=0, allow_inf_nan=False)

    @model_serializer(mode="wrap")
    def _store_what_it_holds_only_when_it_does(
        self, stored: SerializerFunctionWrapHandler
    ) -> dict[str, Any]:
        return _without_defaults(stored(self), holds_usd=self.holds_usd)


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
    # The three below come from Deny and Approve. The model reads ``note`` in the call's result;
    # ``by`` is for an audit and never reaches it.
    note: str | None = Field(default=None, min_length=1)
    retry: bool = False  # the person asked for a changed call
    by: str | None = Field(default=None, min_length=1)

    @model_validator(mode="after")
    def _only_a_no_has_a_note(self) -> ApprovalDecided:
        if self.approved and (self.note is not None or self.retry):
            raise ValueError("an approval has no note and no retry: only a denial has them")
        return self


class RunPaused(Frozen):
    """The run stopped to wait for a person. The last record of a pause, after the requests it
    waits on, and written again when a resume settled only some of them: so every pause is one
    record, and a reader need not work it out from the requests. Logs written before it have
    the requests alone.

    ``kind`` "approval": the calls need a decision (``approvals=``); "outcome": a person must
    say what they did (``outcomes=``)."""

    type: Literal["run_paused"] = "run_paused"
    turn: int
    call_ids: tuple[str, ...] = Field(min_length=1)  # the calls that wait, in call order
    kind: Literal["approval", "outcome"]


class StopRequested(Frozen):
    """A ``before_tool`` hook ended the run (``StopRun``) before any call of ``turn`` started.
    Stored at once, so the stop holds whoever continues the run: it ends with ``stop_reason``
    as soon as no call is cut off. (A tool's ``StopRun`` is in its ``tool_finished``.)"""

    type: Literal["stop_requested"] = "stop_requested"
    turn: int
    stop_reason: StopReason
    reason: str = Field(min_length=1)

    @model_validator(mode="after")
    def _a_hook_may_ask_for_this_stop(self) -> StopRequested:
        _check_stop_run(self.stop_reason)
        return self


class AnswerRejected(Frozen):
    """The answer of ``turn`` does not match ``Agent(output_type=...)``, and the model gets
    another try (``output_retries``): ``feedback`` is the user message it reads next."""

    type: Literal["answer_rejected"] = "answer_rejected"
    turn: int
    feedback: str = Field(min_length=1)


class LimitsRaised(Frozen):
    """The caller raised limits of this run (``arun(raise_limits=...)``). ``limits`` holds the
    new values; None means that limit was left alone. From here on they are the run's limits,
    whoever continues it. The one event that may follow ``run_finished``, when a limit ended the
    run: the run is open again, with its log, its call ids and its idempotency keys.

    ``by_parent``: the run whose tool call started this one says what it gives it from here on, so
    that it goes on. That can be less than before, when other agents have spent the rest since.
    ``share_usd`` is then what ``run_started.share_usd`` was, and None ends the share. Both are
    stored only for such a raise."""

    type: Literal["limits_raised"] = "limits_raised"
    limits: RunLimits
    by_parent: bool = False
    share_usd: float | None = Field(default=None, ge=0, allow_inf_nan=False)

    @model_validator(mode="after")
    def _raises_something(self) -> LimitsRaised:
        if self.limits == RunLimits() and not self.by_parent:
            raise ValueError("limits_raised names no limit")
        return self

    @model_serializer(mode="wrap")
    def _store_what_a_parent_gave_only_when_it_did(
        self, stored: SerializerFunctionWrapHandler
    ) -> dict[str, Any]:
        return _without_defaults(
            stored(self), by_parent=self.by_parent or None, share_usd=self.share_usd
        )


class RunPickedUp(Frozen):
    """A recovery scan is about to go on with this run (``meshloop.recovery.scan``). Written
    before anything else, so a run that kills its process each time leaves a count behind.

    ``pickups`` counts the pickups in a row, this one included, with nothing done in between: no
    reply, no result, no decision (``state.is_progress``). A record that only says that something
    starts, or what it costs, does not start the count again. The pickup that would set the run
    aside is not counted while its scan drives other runs too, since one of those may end the
    process: the number then stays as it was. The same goes for one whose request leaves the model a
    last one, since a crash after that sets the run aside too. A scan whose process
    survived the pickup (the run raised, or the scan was cancelled) writes a second one that sets the
    count back. 0: that, or somebody put a run that had been set aside back
    (``recovery.try_again``).
    """

    type: Literal["run_picked_up"] = "run_picked_up"
    pickups: int = Field(ge=0)
    # How many records of something done the runs that its cut-off calls had started held: a child
    # run that got further is progress too, although its parent's log cannot show it.
    child_records: int = Field(ge=0)
    # Random per pickup, so two scans that both reach this point write different records.
    attempt_id: str = Field(min_length=1)


class RunResumed(Frozen):
    """Another ``arun`` goes on with the run here, though its last reply still has calls without a
    result. The process that ran them may have died, or their agents were waiting. Written right
    before the first thing that the new ``arun`` stores, so one that stores nothing leaves none.

    It is left out where the log says the same already (after ``run_paused`` and ``run_picked_up``,
    and where ``limits_raised`` opens a run that had ended), and before a ``run_paused`` that is all
    the new ``arun`` writes. Nothing in the run depends on it. It
    tells a reader, and a replay (``meshloop.evals.replay``), what one process did.
    """

    type: Literal["run_resumed"] = "run_resumed"
    # Random, so two writers that both reach this point write different records.
    attempt_id: str = Field(min_length=1)


class RunFinished(Frozen):
    """Last event of a run. A run with this event is never continued, unless one of its limits
    ended it and the caller raises that limit (``limits_raised``)."""

    type: Literal["run_finished"] = "run_finished"
    stop_reason: StopReason
    answer: str | None = None
    error: str | None = None


Event = Annotated[
    RunStarted
    | ModelRequested
    | ModelResponded
    | ModelFailed
    | CompactionRequested
    | ContextCompacted
    | CompactionFailed
    | ToolStarted
    | ToolReserved
    | ToolFinished
    | ToolOutputStored
    | ToolSpent
    | ChildrenWaiting
    | ApprovalRequested
    | ApprovalDecided
    | OutcomeRequested
    | CancelRequested
    | RunPaused
    | StopRequested
    | AnswerRejected
    | LimitsRaised
    | RunPickedUp
    | RunResumed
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
    "AnswerRejected",
    "ApprovalDecided",
    "ApprovalRequested",
    "CancelRequested",
    "ChildrenWaiting",
    "CompactionFailed",
    "CompactionRequested",
    "ContextCompacted",
    "Event",
    "LimitsRaised",
    "ModelFailed",
    "ModelRequested",
    "ModelResponded",
    "OutcomeRequested",
    "Record",
    "RunFinished",
    "RunPaused",
    "RunPickedUp",
    "RunResumed",
    "RunStarted",
    "StopRequested",
    "ToolErrorKind",
    "ToolFinished",
    "ToolOutputStored",
    "ToolReserved",
    "ToolSpent",
    "ToolStarted",
    "VerdictKind",
    "WaitingChild",
    "dump_record",
    "load_record",
]
