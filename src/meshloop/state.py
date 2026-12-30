"""What a run knows, computed from its event log.

``RunState.apply`` is the only place that turns events into state, and the agent uses it
both when it loads a log and after every new event. So a resumed run and a run that never
stopped are in the same state by construction: there is no separate "replay mode".

``apply`` keeps two rules:

* Data that came from the model never makes it raise. A tool call with arguments that do
  not parse is still a tool call; the tool reports the problem to the model.
* A log that breaks the shape every run has (it starts with ``run_started``, nothing but a
  raised limit follows ``run_finished``, results belong to calls of the current turn, every
  call id is used once in the run, a ``tool_started`` carries the key this run gives that call, and so on) raises
  ``LogError``. Such a log was edited, or written by something else, and continuing from it
  could repeat or skip work.
"""

from __future__ import annotations

import itertools
import json
import math
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType

from .context import COMPACTION_ATTEMPTS, handle_for, with_summary
from .errors import LogError
from .events import (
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
    ToolFinished,
    ToolOutputStored,
    ToolReserved,
    ToolSpent,
    ToolStarted,
    WaitingChild,
)
from .prompt import canonical_json
from .tools import idempotency_key
from .types import (
    AssistantMessage,
    Message,
    RunLimits,
    StopReason,
    ToolCall,
    ToolMessage,
    Usage,
    UserMessage,
)

# The limit that ended a run, by its stop reason: raising that limit can open the run again
# (``limits_raised``). ``loop_limit`` is not one: the same call with the same result, once more,
# is not progress, and a run that needs it can be started without the limit.
LIMIT_BEHIND: dict[StopReason, str] = {
    StopReason.BUDGET: "budget_usd",
    StopReason.MAX_TURNS: "max_turns",
    StopReason.CONTEXT_FULL: "max_context_tokens",
    StopReason.MAX_TOOL_CALLS: "max_tool_calls",
}


# Records that a run writes before it has done anything: that something starts, what it costs on
# the way, or that it goes on. A run that kills its process writes the same ones each time.
_NOT_YET_DONE = (
    RunStarted,
    ModelRequested,
    CompactionRequested,
    ToolStarted,
    ToolReserved,
    ToolSpent,
    ChildrenWaiting,
    RunPickedUp,
    RunResumed,
)


def is_progress(event: Event) -> bool:
    """Whether ``event`` says that something came of the work before it: a reply, a result, what
    a person decided, a failure that the process outlived."""
    if isinstance(event, LimitsRaised):  # a parent gives a child its part each time it goes on
        return not event.by_parent
    return not isinstance(event, _NOT_YET_DONE)


def last_pickup(events: Sequence[Event]) -> RunPickedUp | None:
    """The last pickup by a recovery scan, or None when the run got something done since."""
    for event in reversed(events):
        if isinstance(event, RunPickedUp):
            return event
        if is_progress(event):
            return None
    return None


def call_signature(call: ToolCall) -> str:
    """Tool name plus normalised arguments, so {"a":1,"b":2} and {"b": 2, "a": 1} match.

    Arguments that cannot be parsed are compared as raw text: bad JSON, a number too long
    for ``int()`` (Python refuses more than 4,300 digits) or nesting too deep to recurse.
    """
    try:
        args = canonical_json(json.loads(call.arguments or "{}"))
    except (ValueError, RecursionError):  # json.JSONDecodeError is a ValueError
        args = call.arguments
    return f"{call.name}\x00{args}"


def _keys_for(started: RunStarted, turn: Turn, call: ToolCall) -> set[str]:
    """The keys a start of ``call`` may carry: its own, or, for a copy of an earlier call of
    the same reply, that first copy's once it has a result (HN1: copies of an idempotent call
    share the first copy's key, and start only after it has ended).

    Which calls are copies depends on what the tool makes of their arguments (N7: 10 and
    10.0 are one call), and the fold cannot see the tool or its flags. So it takes the key of
    any earlier call to the same tool that has ended, and the agent picks the one that
    applies."""
    earlier = itertools.takewhile(lambda c: c.id != call.id, turn.calls)
    owners = [c for c in earlier if c.name == call.name and c.id in turn.results]
    return {idempotency_key(started.run_id, c.id, started.nonce) for c in [call, *owners]}


def _index_of_reply(messages: list[Message], number: int) -> int:
    """Where reply ``number`` (from 1) stands in ``messages``; the end when it is not there."""
    replies = (i for i, m in enumerate(messages) if isinstance(m, AssistantMessage))
    return next(itertools.islice(replies, number - 1, None), len(messages))


@dataclass
class _Hold:
    """What the last attempt of a call whose tool said its most (``max_cost_usd``) counts for."""

    reserved: float
    reported: float = 0.0  # by the call itself, since this attempt began

    @property
    def left(self) -> float:
        """The part of the reservation that no report has taken the place of."""
        return max(0.0, self.reserved - self.reported)


# What a run that is not over can be waiting for, the one that needs a person first.
_WAITS = (
    StopReason.OUTCOME_UNKNOWN,
    StopReason.NEEDS_APPROVAL,
    StopReason.PROVIDER_UNAVAILABLE,
)


def waiting_reason(children: Iterable[WaitingChild]) -> StopReason | None:
    """Why a run with these waiting children waits, or None when nobody can say."""
    reasons = [child.stop_reason for child in children]
    return next((reason for reason in _WAITS if reason in reasons), None)


@dataclass
class Turn:
    """One model reply and the results of the tool calls it asked for."""

    number: int
    response: ModelResponded
    results: dict[str, ToolFinished] = field(default_factory=dict)
    # Outputs too long to show whole, by call id. Each is stored just before its result.
    stored: dict[str, ToolOutputStored] = field(default_factory=dict)
    # The answer was not accepted, and this is the user message sent back for it
    # (``answer_rejected``): the reply ends no run, and the model is asked again.
    feedback: str | None = None

    @property
    def calls(self) -> tuple[ToolCall, ...]:
        return self.response.message.tool_calls

    @property
    def pending(self) -> tuple[ToolCall, ...]:
        """Calls of this turn that have no result yet, in the order the model asked."""
        return tuple(c for c in self.calls if c.id not in self.results)

    @property
    def cut_short(self) -> bool:
        """The reply was cut off, by the output-token limit or by the model's context window:
        what it was writing last (its text, or its last tool call) may be incomplete."""
        return self.response.finish_reason in ("length", "context_window")

    def call(self, call_id: str) -> ToolCall | None:
        return next((c for c in self.calls if c.id == call_id), None)

    def outputs(self, signature: str) -> tuple[str, ...]:
        """The results of this reply's calls with ``signature``, in the order asked; a call
        with no result yet is left out. A stored output counts as its whole text: its
        preview names a handle of its own, so two equal results would look different."""
        return tuple(
            self.stored[c.id].text if c.id in self.stored else self.results[c.id].output
            for c in self.calls
            if call_signature(c) == signature and c.id in self.results
        )


@dataclass
class RunState:
    """The fold of a run's events.

    Money (ADR 0001, ADR 0007): ``cost_usd`` is every reply's cost, plus the reservation of
    every model call that has no reply in the log: one still in flight, one cut off by a
    crash, and each attempt a provider reported as lost. A reply replaces its call's
    reservation, so nothing is counted twice. What tool calls report is in it too
    (``tool_cost_usd``), and what a call that has no end yet can cost, when its tool says so
    (``reserved_usd`` of ``tool_started`` and ``tool_reserved``). ``cost_known`` is False once any
    of those amounts is unknown. The call that writes a summary (ADR 0011) counts like any other,
    but it is no turn.

    Loops (CORE-8, CORE-M3): ``signatures`` counts the replies that asked for each call
    signature (tool and arguments), once per reply however often the reply asks for it, and
    ``signature_turns`` lists those replies' turn numbers. ``repeats`` reads the turns, and
    counts a request only when the model could still see the result of the one before it, or
    when that one did something in the outside world.
    """

    started: RunStarted | None = None
    turns: list[Turn] = field(default_factory=list)
    started_calls: dict[str, ToolStarted] = field(default_factory=dict)
    attempts: Counter[str] = field(default_factory=Counter)  # ToolStarted events per call
    # When each idempotency key was first used (``Record.at``; None: the log does not say).
    # Only a state made from records has it: it is about time, which the events do not hold.
    key_first_used: dict[str, float | None] = field(default_factory=dict, repr=False, compare=False)
    # When each start of a call was written, by call id, and from the same records.
    start_times: dict[str, list[float | None]] = field(
        default_factory=dict, repr=False, compare=False
    )
    # For a cut-off call that runs an agent: how many of its starts, the last ones in a row, came to
    # nothing. That is in the agent's log, so whoever drives the run looks it up and keeps it here.
    in_vain: dict[str, int] = field(default_factory=dict, repr=False, compare=False)
    # The starts of a call (the first is 1) that ended because an agent it had asked was not over.
    waited_starts: dict[str, set[int]] = field(default_factory=dict)
    requested: dict[str, ApprovalRequested] = field(default_factory=dict)
    decisions: dict[str, bool] = field(default_factory=dict)
    decided: dict[str, ApprovalDecided] = field(default_factory=dict)  # with note, retry, by
    outcome_requests: dict[str, OutcomeRequested] = field(default_factory=dict)
    stored_outputs: dict[str, ToolOutputStored] = field(default_factory=dict)  # by handle
    # The agents the current turn's calls run (``Agent.as_tool``) that are waiting, by call id.
    child_waits: dict[str, WaitingChild] = field(default_factory=dict)
    # What such an agent may still spend, by call id, until the call has a result (holds_usd).
    child_holds: dict[str, float] = field(default_factory=dict)
    # Tools with a call that failed after it had changed the outside world: the turn of the
    # first one, by tool name.
    half_done: dict[str, int] = field(default_factory=dict)
    signatures: Counter[str] = field(default_factory=Counter)  # replies asking for each one
    signature_turns: dict[str, list[int]] = field(default_factory=dict)
    call_ids: set[str] = field(default_factory=set)  # every call id the replies used
    usage: Usage = field(default_factory=Usage)  # summed over the replies that reported it
    usage_known: bool = True  # False once a reply came without token counts
    # The model call that has neither a reply nor a failure yet: in flight right now, or
    # cut off by a crash. Its reservation counts as spent.
    pending_request: ModelRequested | None = None
    # model_requested events for the turn that has no reply yet: the crash-loop breaker
    # (and the cap on provider outages) counts these.
    unanswered_requests: int = 0
    # The last model call's failure, until the next request or reply. A retryable one
    # leaves the run open ("provider_unavailable"); any other one finishes it.
    model_failure: ModelFailed | None = None
    # Compaction (ADR 0011). The latest summary is the one requests are built from.
    compactions: list[ContextCompacted] = field(default_factory=list)
    pending_compaction: CompactionRequested | None = None  # as pending_request, for a summary
    compaction_failure: CompactionFailed | None = None  # as model_failure, for a summary
    # Those since the last reply, summary or raise that made room.
    failed_summaries: list[CompactionFailed] = field(default_factory=list)
    compaction_tries: int = 0  # summary calls asked for since the last reply, or such a raise
    # Turns in a row that got no summary: one failed for good, or each try failed in some way.
    failed_compactions: int = 0
    cancel_requested: bool = False  # a cancel that waits for cut-off calls to get a result
    # The pause the log ends with; None once anything follows it, and in a log written before
    # run_paused (its pause is in the requests).
    pause: RunPaused | None = None
    stop_request: StopRequested | None = None  # the first StopRun of a hook or a tool
    raised: RunLimits = field(default_factory=RunLimits)  # limits raised since (limits_raised)
    # The run's part of its parent's budget while other agents run beside it (run_started).
    share_usd: float | None = None
    prefix_breaks: int = 0  # requests that did not repeat the one before, and should have
    planned_breaks: int = 0  # the same, for the first request after a compaction
    finished: RunFinished | None = None
    events: list[Event] = field(default_factory=list)
    # What ``_repeats.py`` has read of the turns so far: a cache, and no part of the state.
    action_index: object = field(default=None, repr=False, compare=False)
    _reply_cost: float = field(default=0.0, repr=False)  # replies whose cost is known
    _lost_cost: float = field(default=0.0, repr=False)  # reservations of lost calls
    _unknown_costs: int = field(default=0, repr=False)  # replies or lost calls of unknown cost
    _tool_cost: float = field(default=0.0, repr=False)  # what tools spent themselves
    _tool_cost_unknown: bool = field(default=False, repr=False)
    _tool_holds: dict[str, _Hold] = field(default_factory=dict, repr=False)  # by call id
    _lost_tool_cost: float = field(default=0.0, repr=False)  # of earlier attempts nobody saw end
    # What each run a tool call started has cost so far (None: unknown), by that run's id.
    _child_costs: dict[str, float | None] = field(default_factory=dict, repr=False)

    @classmethod
    def from_events(cls, events: list[Event]) -> RunState:
        state = cls()
        for event in events:
            state.apply(event)
        return state

    @classmethod
    def from_records(cls, records: Iterable[Record]) -> RunState:
        """The state of a stored run, with the times its records hold."""
        state = cls()
        for record in records:
            state.apply_record(record)
        return state

    def apply_record(self, record: Record) -> None:
        self.apply(record.event)
        if isinstance(record.event, ToolStarted):
            self.key_first_used.setdefault(record.event.idempotency_key, record.at)
            self.start_times.setdefault(record.event.call_id, []).append(record.at)

    @property
    def cost_usd(self) -> float:
        """What the run has spent, as far as the log can tell (see the class docstring).
        Meaningful only while ``cost_known`` is True."""
        return self._reply_cost + self.reserved_usd + self.tool_cost_usd

    @property
    def tool_cost_usd(self) -> float:
        """The part of ``cost_usd`` that tool calls reported, the runs they started included."""
        return self._tool_cost + sum(cost or 0.0 for cost in self._child_costs.values())

    @property
    def tool_cost_unknown(self) -> bool:
        """Whether a tool call reported that it, or a run it started, spent an unknown amount."""
        return self._tool_cost_unknown or None in self._child_costs.values()

    @property
    def child_costs(self) -> Mapping[str, float | None]:
        """What each run that a tool call started has cost, as far as this log says, by run id.
        It is in ``cost_usd`` and in that run's own log, so a reader that adds runs up counts
        it in one of them only."""
        return MappingProxyType(self._child_costs)

    @property
    def reserved_usd(self) -> float:
        """The part of ``cost_usd`` that is reservations rather than reported or priced
        costs: model calls whose replies the log does not have, and tool calls that said what
        they can cost at most and whose end it does not have."""
        calls = sum(call.reserved_usd or 0.0 for call in self._pending_calls)
        return self._lost_cost + calls + self.tool_reserved_usd

    @property
    def tool_reserved_usd(self) -> float:
        """The part of ``reserved_usd`` that is for tool calls (``tool(max_cost_usd=...)``)."""
        return self._lost_tool_cost + sum(hold.left for hold in self._tool_holds.values())

    def reported_by(self, call_id: str) -> tuple[float | None, float]:
        """The most the running attempt of a call can cost, when its tool says so, and what that
        attempt has reported so far."""
        hold = self._tool_holds.get(call_id)
        return (None, 0.0) if hold is None else (hold.reserved, hold.reported)

    @property
    def _pending_calls(self) -> list[ModelRequested | CompactionRequested]:
        """The paid call that has no end in the log yet. The fold keeps at most one."""
        return [c for c in (self.pending_request, self.pending_compaction) if c is not None]

    @property
    def cost_known(self) -> bool:
        """False once a reply had no reported or priced cost, a call without a reply has no
        reservation (its worst case could not be bounded), or a tool spent an unknown amount."""
        pending_unknown = any(call.reserved_usd is None for call in self._pending_calls)
        return self._unknown_costs == 0 and not self.tool_cost_unknown and not pending_unknown

    @property
    def short_children(self) -> frozenset[str]:
        """The calls whose agent used up what this run gave it, and goes on once it gets more."""
        waits = self.child_waits.values()
        return frozenset(w.call_id for w in waits if w.stop_reason is StopReason.BUDGET)

    @property
    def tool_calls_asked(self) -> int:
        """How many tool calls the model has asked for, whatever became of each."""
        return len(self.call_ids)

    def limits_under(self, own: RunLimits) -> RunLimits:
        """The limits of a run driven by an agent whose own are ``own``: each at the stricter of
        the logged value and the agent's (ADR 0007 B), but for one the caller raised, which is
        what the log says. The agent's own setting is what stopped the run, so it would stop it
        again, also after a crash, when nobody is there to repeat the raise."""
        logged = self.started.limits if self.started is not None else RunLimits()
        return logged.stricter(own).replaced_by(self.raised)

    def apply(self, event: Event) -> None:
        self._check(event)
        self.events.append(event)
        self.pause = event if isinstance(event, RunPaused) else None
        match event:
            case RunStarted():
                self.started = event
                self.share_usd = event.share_usd
            case ModelRequested():
                self._give_up_pending()
                self.pending_request = event
                self.unanswered_requests += 1
                self.model_failure = None
                self.compaction_failure = None
            case ModelResponded():
                self.turns.append(Turn(number=event.turn, response=event))
                self._charge_reply(event, self.pending_request)
                self.pending_request = None
                self.unanswered_requests = 0
                self.model_failure = None
                self.failed_summaries = []
                self.compaction_tries = 0
                if not event.cache_safe:
                    if self.is_planned_break(event.turn):
                        self.planned_breaks += 1
                    else:
                        self.prefix_breaks += 1
                for call in event.message.tool_calls:
                    self.call_ids.add(call.id)
                # Once per reply: four dice rolled at once are one request, not a loop.
                for signature in dict.fromkeys(map(call_signature, event.message.tool_calls)):
                    self.signatures[signature] += 1
                    self.signature_turns.setdefault(signature, []).append(event.turn)
            case ModelFailed():
                self._charge_lost(event.lost_attempts, self.pending_request)
                self.pending_request = None
                self.model_failure = event
            case CompactionRequested():
                self._give_up_pending()
                self.pending_compaction = event
                self.compaction_tries += 1
                self.compaction_failure = None
            case ContextCompacted():
                self._charge_reply(event, self.pending_compaction)
                self.pending_compaction = None
                self.compactions.append(event)
                self.failed_compactions = 0
                self.failed_summaries = []
                self.model_failure = None  # the next request is not the one that failed
            case CompactionFailed():
                if event.replied:  # not usable, but paid for like any reply
                    self._charge_reply(event, self.pending_compaction)
                else:
                    self._charge_lost(event.lost_attempts, self.pending_compaction)
                self.pending_compaction = None
                self.compaction_failure = event
                self._end_failed_try(for_good=not event.retryable)
                self.failed_summaries = [*self.failed_summaries, event]
            case ToolStarted():
                self.started_calls[event.call_id] = event
                self.attempts[event.call_id] += 1
                self.in_vain.pop(event.call_id, None)  # it was counted without this one
                self._hold(event.call_id, event.reserved_usd)
            case ToolReserved():
                self._hold(event.call_id, event.reserved_usd)
            case ToolFinished():
                if event.call_id not in self.turns[-1].stored:  # else counted with its output
                    self._spend(event)
                    self._settle_hold(event)
                self.turns[-1].results[event.call_id] = event
                if event.stop is not None and self.stop_request is None:
                    self.stop_request = StopRequested(
                        turn=event.turn,
                        stop_reason=event.stop,
                        reason=event.output or f"the tool {event.name} stopped the run",
                    )
                self.child_waits.pop(event.call_id, None)
                self.child_holds.pop(event.call_id, None)
                if event.partly_done:
                    self.half_done.setdefault(event.name, event.turn)
            case ToolOutputStored():
                self._spend(event)
                self._settle_hold(event)
                self.turns[-1].stored[event.call_id] = event
                self.stored_outputs[event.handle] = event
            case ToolSpent():
                self._spend(event)
            case ChildrenWaiting():
                self.child_waits = {child.call_id: child for child in event.children}
                for child in event.children:
                    if start := self.attempts[child.call_id]:
                        self.waited_starts.setdefault(child.call_id, set()).add(start)
                    self.child_holds.pop(child.call_id, None)
                    if child.holds_usd is not None:
                        self.child_holds[child.call_id] = child.holds_usd
            case ApprovalRequested():
                self.requested[event.call.id] = event
            case ApprovalDecided():
                self.decisions[event.call_id] = event.approved
                self.decided[event.call_id] = event
            case OutcomeRequested():
                self.outcome_requests[event.call.id] = event
                self.child_waits.pop(event.call.id, None)  # it waits for a person now
            case CancelRequested():
                self.cancel_requested = True
            case RunPaused():
                pass  # set above: any other event ends the pause
            case StopRequested():
                self.stop_request = event
            case AnswerRejected():
                self.turns[-1].feedback = event.feedback
            case LimitsRaised():
                if self._is_full:  # a caller made room, so the turn has all its tries again
                    self.unanswered_requests = self.compaction_tries = 0
                    self.compaction_failure = None
                    self.failed_summaries = []
                self.raised = self.raised.replaced_by(event.limits)
                self.finished = None
                if event.by_parent or event.limits.budget_usd is not None:
                    self.share_usd = event.share_usd  # a person's own number ends a share
            case RunPickedUp():
                pass  # ``pickups`` reads it
            case RunResumed():
                pass  # for a reader, and a replay
            case RunFinished():
                self.finished = event

    def _spend(self, event: ToolFinished | ToolOutputStored | ToolSpent) -> None:
        """Count what a call says it spent. A run it started is counted at its latest total,
        however many records (or copies of the call) report it."""
        if event.child_run_id is not None:
            self._take_from_hold(event)
            self._child_costs[event.child_run_id] = event.cost_usd
        elif event.cost_usd is None or not math.isfinite(self._tool_cost + event.cost_usd):
            self._tool_cost_unknown = True  # each amount is a number, and their sum may be none
        else:
            self._tool_cost += event.cost_usd
            if event.call_id in self._tool_holds:
                self._tool_holds[event.call_id].reported += event.cost_usd

    def _take_from_hold(self, event: ToolFinished | ToolOutputStored | ToolSpent) -> None:
        """What a waiting agent has spent since comes out of what it may still spend. The next
        ``children_waiting`` says what is left, but a crash can fall before that one, and the money
        would then count twice: as spent, and as still to be spent."""
        held = self.child_holds.get(event.call_id)
        if held is not None and event.cost_usd is not None:
            more = event.cost_usd - (self._child_costs.get(event.child_run_id or "") or 0.0)
            self.child_holds[event.call_id] = max(0.0, held - max(0.0, more))

    def _settle_hold(self, event: ToolFinished | ToolOutputStored) -> None:
        """The call ended. When its tool said how, all it spent is reported, and nothing is held
        for it any more. A call that was cut off, by its timeout or by a crash after which a
        person or the tool's check gave the result, may have spent what nobody heard of."""
        cut_off = event.verified or (
            isinstance(event, ToolFinished) and (event.reported or event.error == "timeout")
        )
        if not cut_off:
            self._tool_holds.pop(event.call_id, None)

    def _hold(self, call_id: str, reserved: float | None) -> None:
        """An attempt of the call begins, which can cost ``reserved`` (None: nobody said). If there
        was one before it, nobody saw how that ended, unless it ended in a wait for an agent: then
        what it had spent is in the log. That wait is over."""
        lost = self._tool_holds.pop(call_id, None)
        waited = self.child_waits.pop(call_id, None) is not None
        self.child_holds.pop(call_id, None)
        if lost is not None and not waited:
            self._lost_tool_cost += lost.left
        if reserved is not None:
            self._tool_holds[call_id] = _Hold(reserved)

    def _charge_reply(
        self,
        event: ModelResponded | ContextCompacted | CompactionFailed,
        request: ModelRequested | CompactionRequested | None,
    ) -> None:
        """Count what a reply cost, the one to a summary call included, with the attempts lost
        before it."""
        if event.usage is None:
            self.usage_known = False
        else:
            self.usage = self.usage + event.usage
        if event.cost_usd is None:
            self._unknown_costs += 1
        else:
            self._reply_cost += event.cost_usd
        self._charge_lost(event.lost_attempts, request)

    def _give_up_pending(self) -> None:
        """Another call is asked for, so the one before it never gets its end (a crash cut it
        off): it stays counted at its reservation."""
        for call in self._pending_calls:
            self._charge_lost(1, call)
        if self.pending_compaction is not None:
            self._end_failed_try()
        self.pending_request = self.pending_compaction = None

    @property
    def gave_up_summary(self) -> bool:
        """Whether a summary call of this turn failed in a way that does not pass by itself: an
        unusable reply, or a call that the server refused. The run asks again in this turn only
        when it would end otherwise."""
        return any(not failure.retryable for failure in self.failed_summaries)

    def _end_failed_try(self, *, for_good: bool = False) -> None:
        """A summary call ended without a summary: with an error, an unusable reply, or a crash.
        The last try a turn has, or the first that failed for good, makes it a turn that failed,
        so an outage of the summary call alone is not paid for again on every turn of a long run.
        A turn counts once."""
        last = for_good or self.compaction_tries >= COMPACTION_ATTEMPTS
        if last and not self.gave_up_summary:
            self.failed_compactions += 1

    def _charge_lost(
        self, count: int, request: ModelRequested | CompactionRequested | None
    ) -> None:
        """Count ``count`` attempts that may have been billed and left no reply, each at
        ``request``'s reservation. Without a reservation (none was bounded, or the log
        predates them) their cost is unknown."""
        if count == 0:
            return
        if request is None or request.reserved_usd is None:
            self._unknown_costs += 1
        else:
            self._lost_cost += count * request.reserved_usd

    def _check(self, event: Event) -> None:
        """Refuse an event that cannot follow the ones before it. It changes nothing, so the
        agent asks it before it stores an event as well (``_Run.append``): an event refused
        after it was stored would leave a log that could never be folded again."""
        if self.started is None and not isinstance(event, RunStarted):
            raise LogError(f"the log starts with {event.type}, not run_started")
        if self.started is not None and isinstance(event, RunStarted):
            raise LogError("the log has a second run_started")
        if self.finished is not None and not isinstance(event, LimitsRaised):
            raise LogError(f"the log has {event.type} after run_finished")
        turn = self.last_turn
        match event:
            case ModelRequested() | ModelResponded():
                # A reply may stand alone: logs written before model_requested existed have
                # replies with no request before them.
                what = "model request" if isinstance(event, ModelRequested) else "model reply"
                expected = len(self.turns) + 1
                if event.turn != expected:
                    raise LogError(f"{what} for turn {event.turn}, expected turn {expected}")
                if turn is not None and turn.pending:
                    raise LogError(
                        f"{what} for turn {event.turn} while tool calls of turn "
                        f"{turn.number} have no result"
                    )
                if isinstance(event, ModelResponded):
                    self._check_call_ids(event)
            case ModelFailed():
                request = self.pending_request
                if request is None or request.turn != event.turn:
                    raise LogError(
                        f"model_failed for turn {event.turn}, which has no model request open"
                    )
            case CompactionRequested():
                self._check_compaction(event)
            case ContextCompacted() | CompactionFailed():
                asked = self.pending_compaction
                if asked is None or asked.turn != event.turn:
                    raise LogError(
                        f"{event.type} for turn {event.turn}, which asked for no summary"
                    )
                if isinstance(event, ContextCompacted) and event.through_turn != asked.through_turn:
                    raise LogError(
                        f"context_compacted for turns 1-{event.through_turn}, but the summary "
                        f"was asked for turns 1-{asked.through_turn}"
                    )
            case ChildrenWaiting():
                self._check_children(event)
            case ToolSpent():
                self._check_spent(event)
            case ToolReserved():
                self._check_call(event.turn, event.call_id, event.type)
                if event.call_id in self.outcome_requests:
                    raise LogError(f"{event.type} for {event.call_id!r}, which waits for a person")
            case ToolStarted() | ToolFinished() | ToolOutputStored():
                self._check_call(event.turn, event.call_id, event.type)
                if isinstance(event, ToolStarted):
                    self._check_start(event)
                elif isinstance(event, ToolOutputStored):
                    self._check_handle(event)
            case ApprovalRequested():
                self._check_call(event.turn, event.call.id, event.type)
            case OutcomeRequested():
                self._check_call(event.turn, event.call.id, event.type)
                if event.call.id not in self.started_calls:
                    raise LogError(f"outcome_requested for {event.call.id!r}, which never started")
            case ApprovalDecided():
                if turn is None or turn.call(event.call_id) is None:
                    raise LogError(f"approval_decided for {event.call_id!r}, not a current call")
                if event.call_id in self.decisions:
                    raise LogError(f"call {event.call_id!r} was decided twice")
            case RunPaused():
                self._check_pause(event)
            case StopRequested():
                if turn is None or turn.number != event.turn or not turn.calls:
                    raise LogError(f"stop_requested for turn {event.turn}, which has no calls now")
                if self.stop_request is not None:
                    raise LogError("the log has a second stop_requested")
            case AnswerRejected():
                if turn is None or turn.number != event.turn or turn.calls:
                    raise LogError(f"answer_rejected for turn {event.turn}, which gave no answer")
                if turn.feedback is not None:
                    raise LogError(f"the answer of turn {event.turn} was rejected twice")
            case LimitsRaised():
                self._check_raise(event)
            case RunPickedUp():
                if event.pickups > self.pickups + 1:
                    raise LogError(f"run_picked_up counts {event.pickups} after {self.pickups}")
            case RunResumed():
                if turn is None or not turn.pending:
                    raise LogError("run_resumed, and no call of the last reply is open")

    def _check_pause(self, event: RunPaused) -> None:
        """A pause names calls of the current turn that really wait for what it says."""
        if len(set(event.call_ids)) != len(event.call_ids):
            raise LogError("run_paused names a call twice")
        for call_id in event.call_ids:
            self._check_call(event.turn, call_id, event.type)
            if event.kind == "approval":
                waits = call_id in self.requested and call_id not in self.decisions
            else:
                waits = call_id in self.outcome_requests
            if not waits:
                raise LogError(f"run_paused for {call_id!r}, which waits for no {event.kind}")

    @property
    def _is_full(self) -> bool:
        """Whether the run ended because its conversation did not fit."""
        return self.finished is not None and self.finished.stop_reason is StopReason.CONTEXT_FULL

    def _check_raise(self, event: LimitsRaised) -> None:
        """A raise only goes up, and opens only a run that one of the raised limits ended. The
        one limit that may be named again as it is: ``max_context_tokens``, by an agent that has
        compaction since, for a run whose conversation did not fit. What a parent gives can be
        less than it was: others may have spent the rest."""
        full = self._is_full
        for name, value in event.limits:
            if value is None:
                continue
            before = None if event.by_parent else getattr(self.raised, name)
            again = full and name == LIMIT_BEHIND[StopReason.CONTEXT_FULL] and value == before
            if name not in LIMIT_BEHIND.values() or not (value > (before or 0) or again):
                raise LogError(f"limits_raised does not raise {name} (to {value!r})")
        if self.finished is None:
            return
        limit = LIMIT_BEHIND.get(self.finished.stop_reason)
        if event.by_parent and limit == "budget_usd":
            return  # its share ended it: having it alone is enough to go on
        if limit is None or getattr(event.limits, limit) is None:
            raise LogError(
                f"limits_raised after a run that ended with {self.finished.stop_reason}, which "
                "it cannot open again"
            )

    def _check_compaction(self, event: CompactionRequested) -> None:
        """A summary is asked for between two model calls, and covers more turns than the last
        one did: one that covered fewer would bring turns back into the prompt."""
        turn, count = self.last_turn, len(self.turns)
        if event.turn != count + 1:
            raise LogError(f"compaction_requested for turn {event.turn}, expected turn {count + 1}")
        if turn is not None and turn.pending:
            raise LogError(
                f"compaction_requested while tool calls of turn {turn.number} have no result"
            )
        if not self.compacted_through < event.through_turn <= count:
            raise LogError(
                f"compaction_requested for turns 1-{event.through_turn}, but the run has {count} "
                f"turns and a summary of {self.compacted_through} of them"
            )

    def _check_call(self, turn_number: int, call_id: str, kind: str) -> None:
        turn = self.last_turn
        if turn is None or turn.number != turn_number:
            raise LogError(f"{kind} for turn {turn_number}, but the current turn is not that one")
        if turn.call(call_id) is None:
            raise LogError(f"{kind} for {call_id!r}, which turn {turn_number} did not ask for")
        if call_id in turn.results:
            raise LogError(f"{kind} for {call_id!r}, which already has a result")
        if call_id in turn.stored and kind != "tool_finished":
            raise LogError(f"{kind} for {call_id!r}, whose output is already stored")

    def _check_spent(self, event: ToolSpent) -> None:
        """Money can come in long after its call has a result, and in a later turn: the thread
        of a call that timed out goes on, and spends."""
        turn = self.turns[event.turn - 1] if 0 < event.turn <= len(self.turns) else None
        if turn is None or turn.call(event.call_id) is None:
            raise LogError(f"{event.type} for {event.call_id!r}, which turn {event.turn} never had")

    def _check_children(self, event: ChildrenWaiting) -> None:
        for child in event.children:
            self._check_call(event.turn, child.call_id, event.type)
            known = (None, *_WAITS, StopReason.BUDGET)
            if child.stop_reason not in known:
                raise LogError(f"{event.type} for a run that stopped with {child.stop_reason}")
        if len({child.call_id for child in event.children}) != len(event.children):
            raise LogError(f"{event.type} names one call twice")

    def _check_handle(self, event: ToolOutputStored) -> None:
        """The handle is how the model asks for the text, so it must be the one this run
        gives that call, and no other call's (two would hide one text behind the other)."""
        started = self.started
        assert started is not None  # checked by _check
        if event.handle != handle_for(started.run_id, event.call_id):
            raise LogError(
                f"tool_output_stored for {event.call_id!r} has the handle {event.handle!r}, "
                "which this run does not give that call"
            )
        if event.handle in self.stored_outputs:
            raise LogError(f"handle {event.handle!r} was stored twice")

    def _check_call_ids(self, event: ModelResponded) -> None:
        """Results, approvals and outcome reports are keyed by call id, so a reply whose ids
        are empty, repeated, or taken from an earlier turn could pin one call's result on
        another. The agent renames such ids before it stores a reply (CORE-12)."""
        seen: set[str] = set()
        for call in event.message.tool_calls:
            if not call.id:
                raise LogError(f"model reply for turn {event.turn} has a tool call with no id")
            if call.id in seen:
                raise LogError(f"model reply for turn {event.turn} uses call id {call.id!r} twice")
            if call.id in self.call_ids:
                raise LogError(
                    f"model reply for turn {event.turn} reuses call id {call.id!r} of an "
                    "earlier turn"
                )
            seen.add(call.id)

    def _check_start(self, event: ToolStarted) -> None:
        """A ``tool_started`` must be the one this run writes for that call: the key is what
        an outside system dedupes on, so a start under another key or another tool's name
        (a flipped byte, a hand edit) would run the call again unprotected (CHAOS-3)."""
        if event.call_id in self.outcome_requests:
            raise LogError(f"tool_started for {event.call_id!r}, which is waiting for a person")
        turn, started = self.last_turn, self.started
        call = turn.call(event.call_id) if turn is not None else None
        # checked by _check and _check_call
        assert turn is not None and call is not None and started is not None
        if event.name != call.name:
            raise LogError(
                f"tool_started for {event.call_id!r} names tool {event.name!r}, but the call "
                f"is to {call.name!r}"
            )
        if event.idempotency_key not in _keys_for(started, turn, call):
            raise LogError(
                f"tool_started for {event.call_id!r} has an idempotency key this run does not "
                "give that call"
            )

    @property
    def pickups(self) -> int:
        """How many times in a row a recovery scan picked the run up and nothing came of it: 0
        as soon as the run gets something done (``is_progress``)."""
        last = last_pickup(self.events)
        return last.pickups if last is not None else 0

    @property
    def last_turn(self) -> Turn | None:
        return self.turns[-1] if self.turns else None

    def repeats(self, call: ToolCall, limit: int) -> int | None:
        """For a call of the last reply: how many replies have asked for it (same tool, same
        arguments), this one included, when the ``limit`` replies before this one that asked
        for it all got the same result. None when it was asked for fewer times, or when its
        result changed: then the model is making progress (run the tests, edit, run them
        again), not going round in a circle (CORE-M3).

        Only requests made with the earlier result in view count, and every one for a side
        effect that was started (``_asked_in_view``). One more loop: the last ``limit`` replies
        or more did nothing but ask for what was held back, this call each time."""
        signature = call_signature(call)
        held = self._held_in_a_row(signature)
        if held >= limit:
            return held + 1
        asked = self._asked_in_view(signature)
        current = self.last_turn.number if self.last_turn is not None else None
        earlier = [n for n in asked if n != current]
        if len(earlier) < limit:
            return None
        results = {self.turns[n - 1].outputs(signature) for n in earlier[-limit:]}
        return len(asked) if len(results) == 1 else None

    def _asked_in_view(self, signature: str) -> list[int]:
        """The turns that asked for ``signature``, from the last one that had to: its earlier
        result had gone into a summary (ADR 0011), so the model could not see it any more. A
        run that reads its rules again after each summary is not going round in a circle; one
        that asks for what stands in its prompt is, whatever was summarized between.

        No summary starts the count of a side effect again, or a run could make the same payment
        once in every window without end. An ask that was held back (``_repeats.py``) is not
        counted: it did nothing, and the model could not know that it was a repeat."""
        asked = [
            n
            for n in self.signature_turns.get(signature, [])
            if not self._held_back(self.turns[n - 1], signature)
        ]
        start = 0
        for i, (before, after) in enumerate(itertools.pairwise(asked), start=1):
            compacted = self.compaction_for(after)
            if compacted is None or compacted.through_turn < before:
                continue
            if not self._acted(self.turns[before - 1], signature):
                start = i
        return asked[start:]

    def _held_in_a_row(self, signature: str) -> int:
        """How many of the replies right before the last one asked for ``signature`` and had it
        held back, as far back as every call of every reply was. Nothing happens in such turns,
        and when a summary hides the answer each time, the run would pay for one after another."""
        count = 0
        for turn in reversed(self.turns[:-1]):
            if not turn.calls or any(
                (r := turn.results.get(c.id)) is None or r.repeats is None for c in turn.calls
            ):
                break
            count += self._held_back(turn, signature)
        return count

    def _held_back(self, turn: Turn, signature: str) -> bool:
        """Whether a call of ``turn`` with ``signature`` was answered with the result of the
        same call before a summary, and not run."""
        return any(
            r.repeats is not None and call_signature(c) == signature
            for c in turn.calls
            if (r := turn.results.get(c.id)) is not None
        )

    def _acted(self, turn: Turn, signature: str) -> bool:
        """Whether a call of ``turn`` with ``signature`` was started: ``tool_started`` is
        written for side effects only."""
        return any(
            c.id in self.started_calls and call_signature(c) == signature for c in turn.calls
        )

    def starts_without_a_wait(self, call_id: str) -> int:
        """How many starts of a call did not end in a wait for an agent that it had asked."""
        return self.attempts[call_id] - len(self.waited_starts.get(call_id, ()))

    def starts_in_vain(self, call_id: str) -> int:
        """How many starts of a cut-off call count toward the limit: every one that did not end in a
        wait for an agent, but for an agent only those since it last got something done
        (``in_vain``)."""
        return self.in_vain.get(call_id, self.starts_without_a_wait(call_id))

    def cut_off_calls(self) -> tuple[ToolCall, ...]:
        """Calls that were started but have no result: a crash or a timeout cut them off,
        so whether they took effect is unknown. A call whose output is stored is not one: its
        tool returned."""
        turn = self.last_turn
        if turn is None:
            return ()
        return tuple(
            c for c in turn.pending if c.id in self.started_calls and c.id not in turn.stored
        )

    def unfinished_outputs(self) -> tuple[ToolOutputStored, ...]:
        """Stored outputs whose call has no result yet: a crash fell between the two records."""
        turn = self.last_turn
        if turn is None:
            return ()
        return tuple(turn.stored[c.id] for c in turn.pending if c.id in turn.stored)

    def messages(self) -> list[Message]:
        """The whole conversation, without the system prompt: the input, then each reply
        followed by its tool results in the order the model asked for them. What is sent is
        ``request_messages``: a compacted run sends a summary for its oldest turns."""
        if self.started is None:
            return []
        out: list[Message] = [UserMessage(content=self.started.input)]
        for turn in self.turns:
            out.append(turn.response.message)
            for call in turn.calls:
                result = turn.results.get(call.id)
                if result is not None:
                    out.append(ToolMessage(tool_call_id=call.id, content=result.output))
            if turn.feedback is not None:
                out.append(UserMessage(content=turn.feedback))
        return out

    def messages_before_last_turn(self) -> list[Message]:
        """What the last model call was sent (minus the system prompt)."""
        if self.started is None or not self.turns:
            return []
        return self.request_messages(len(self.turns))

    def compaction_for(self, turn: int) -> ContextCompacted | None:
        """The summary that the model call for ``turn`` is built from, or None."""
        return next((c for c in reversed(self.compactions) if c.turn <= turn), None)

    def is_planned_break(self, turn: int) -> bool:
        """Whether the model call for ``turn`` is the first one built from the last summary: it
        does not repeat the call before it, on purpose."""
        return bool(self.compactions) and self.compactions[-1].turn == turn

    @property
    def compacted_through(self) -> int:
        """The last turn that has a summary in its place in the next request; 0 for none."""
        return self.compactions[-1].through_turn if self.compactions else 0

    def request_messages(
        self,
        turn: int | None = None,
        *,
        through: int | None = None,
        shown: Callable[[str, ContextCompacted], str] | None = None,
    ) -> list[Message]:
        """What the model call for ``turn`` (the next one by default) is sent, without the
        system prompt: the input, the summary the run was compacted to by then, if any, and the
        turns after it. Read from the log alone, so a resumed run builds the same messages
        whether or not its agent compacts.

        ``through``: only the turns up to this one (what a summary is asked about). ``shown``
        changes the summary's text on its way in (the taint gate marks it)."""
        turn = len(self.turns) + 1 if turn is None else turn
        messages = self.messages()
        end = _index_of_reply(messages, (turn - 1 if through is None else through) + 1)
        compacted = self.compaction_for(turn)
        if compacted is None or self.started is None:
            return messages[:end]
        # One user message, not two in a row: the chat templates that want user and assistant
        # to take turns (Mistral's, Gemma's) refuse a second one there.
        content = with_summary(self.started.input, compacted, shown)
        unanswered = self.turns[compacted.through_turn - 1].feedback
        if unanswered is not None:  # what was wrong with that turn's answer, still to be put right
            content = f"{content}\n\n{unanswered}"
        first = UserMessage(content=content)
        return [first, *messages[_index_of_reply(messages, compacted.through_turn + 1) : end]]

    @property
    def last_answer(self) -> AssistantMessage | None:
        return self.turns[-1].response.message if self.turns else None
