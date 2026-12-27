"""What a run knows, computed from its event log.

``RunState.apply`` is the only place that turns events into state, and the agent uses it
both when it loads a log and after every new event. So a resumed run and a run that never
stopped are in the same state by construction: there is no separate "replay mode".

``apply`` keeps two rules:

* Data that came from the model never makes it raise. A tool call with arguments that do
  not parse is still a tool call; the tool reports the problem to the model.
* A log that breaks the shape every run has (it starts with ``run_started``, nothing follows
  ``run_finished``, results belong to calls of the current turn, every call id is used once
  in the run, a ``tool_started`` carries the key this run gives that call, and so on) raises
  ``LogError``. Such a log was edited, or written by something else, and continuing from it
  could repeat or skip work.
"""

from __future__ import annotations

import itertools
import json
from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from types import MappingProxyType

from .context import handle_for
from .errors import LogError
from .events import (
    ApprovalDecided,
    ApprovalRequested,
    CancelRequested,
    ChildrenWaiting,
    Event,
    ModelFailed,
    ModelRequested,
    ModelResponded,
    OutcomeRequested,
    RunFinished,
    RunStarted,
    ToolFinished,
    ToolOutputStored,
    ToolSpent,
    ToolStarted,
    WaitingChild,
)
from .prompt import canonical_json
from .tools import idempotency_key
from .types import (
    AssistantMessage,
    Message,
    StopReason,
    ToolCall,
    ToolMessage,
    Usage,
    UserMessage,
)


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
    (``tool_cost_usd``). ``cost_known`` is False once any of those amounts is unknown.

    Loops (CORE-8, CORE-M3): ``signatures`` counts the replies that asked for each call
    signature (tool and arguments), once per reply however often the reply asks for it, and
    ``signature_turns`` lists those replies' turn numbers. ``repeats`` uses both.
    """

    started: RunStarted | None = None
    turns: list[Turn] = field(default_factory=list)
    started_calls: dict[str, ToolStarted] = field(default_factory=dict)
    attempts: Counter[str] = field(default_factory=Counter)  # ToolStarted events per call
    requested: dict[str, ApprovalRequested] = field(default_factory=dict)
    decisions: dict[str, bool] = field(default_factory=dict)
    outcome_requests: dict[str, OutcomeRequested] = field(default_factory=dict)
    stored_outputs: dict[str, ToolOutputStored] = field(default_factory=dict)  # by handle
    # The agents the current turn's calls run (``Agent.as_tool``) that are waiting, by call id.
    child_waits: dict[str, WaitingChild] = field(default_factory=dict)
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
    cancel_requested: bool = False  # a cancel that waits for cut-off calls to get a result
    prefix_breaks: int = 0
    finished: RunFinished | None = None
    events: list[Event] = field(default_factory=list)
    _reply_cost: float = field(default=0.0, repr=False)  # replies whose cost is known
    _lost_cost: float = field(default=0.0, repr=False)  # reservations of lost calls
    _unknown_costs: int = field(default=0, repr=False)  # replies or lost calls of unknown cost
    _tool_cost: float = field(default=0.0, repr=False)  # what tools spent themselves
    _tool_cost_unknown: bool = field(default=False, repr=False)
    # What each run a tool call started has cost so far (None: unknown), by that run's id.
    _child_costs: dict[str, float | None] = field(default_factory=dict, repr=False)

    @classmethod
    def from_events(cls, events: list[Event]) -> RunState:
        state = cls()
        for event in events:
            state.apply(event)
        return state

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
        costs: model calls whose replies the log does not have."""
        pending = self.pending_request.reserved_usd if self.pending_request is not None else None
        return self._lost_cost + (pending or 0.0)

    @property
    def cost_known(self) -> bool:
        """False once a reply had no reported or priced cost, a call without a reply has no
        reservation (its worst case could not be bounded), or a tool spent an unknown amount."""
        pending_unknown = (
            self.pending_request is not None and self.pending_request.reserved_usd is None
        )
        return self._unknown_costs == 0 and not self.tool_cost_unknown and not pending_unknown

    def apply(self, event: Event) -> None:
        self._check(event)
        self.events.append(event)
        match event:
            case RunStarted():
                self.started = event
            case ModelRequested():
                if self.pending_request is not None:  # the last request never got a reply
                    self._charge_lost(1, self.pending_request)
                self.pending_request = event
                self.unanswered_requests += 1
                self.model_failure = None
            case ModelResponded():
                self.turns.append(Turn(number=event.turn, response=event))
                if event.usage is None:
                    self.usage_known = False
                else:
                    self.usage = self.usage + event.usage
                if event.cost_usd is None:
                    self._unknown_costs += 1
                else:
                    self._reply_cost += event.cost_usd
                self._charge_lost(event.lost_attempts, self.pending_request)
                self.pending_request = None
                self.unanswered_requests = 0
                self.model_failure = None
                if not event.cache_safe:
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
            case ToolStarted():
                self.started_calls[event.call_id] = event
                self.attempts[event.call_id] += 1
                self.child_waits.pop(event.call_id, None)
            case ToolFinished():
                if event.call_id not in self.turns[-1].stored:  # else counted with its output
                    self._spend(event)
                self.turns[-1].results[event.call_id] = event
                self.child_waits.pop(event.call_id, None)
                if event.partly_done:
                    self.half_done.setdefault(event.name, event.turn)
            case ToolOutputStored():
                self._spend(event)
                self.turns[-1].stored[event.call_id] = event
                self.stored_outputs[event.handle] = event
            case ToolSpent():
                self._spend(event)
            case ChildrenWaiting():
                self.child_waits = {child.call_id: child for child in event.children}
            case ApprovalRequested():
                self.requested[event.call.id] = event
            case ApprovalDecided():
                self.decisions[event.call_id] = event.approved
            case OutcomeRequested():
                self.outcome_requests[event.call.id] = event
                self.child_waits.pop(event.call.id, None)  # it waits for a person now
            case CancelRequested():
                self.cancel_requested = True
            case RunFinished():
                self.finished = event

    def _spend(self, event: ToolFinished | ToolOutputStored | ToolSpent) -> None:
        """Count what a call says it spent. A run it started is counted at its latest total,
        however many records (or copies of the call) report it."""
        if event.child_run_id is not None:
            self._child_costs[event.child_run_id] = event.cost_usd
        elif event.cost_usd is None:
            self._tool_cost_unknown = True
        else:
            self._tool_cost += event.cost_usd

    def _charge_lost(self, count: int, request: ModelRequested | None) -> None:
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
        if self.finished is not None:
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
            case ChildrenWaiting():
                self._check_children(event)
            case ToolSpent():
                self._check_spent(event)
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
            if child.stop_reason is not None and child.stop_reason not in _WAITS:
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
    def last_turn(self) -> Turn | None:
        return self.turns[-1] if self.turns else None

    def repeats(self, call: ToolCall, limit: int) -> int | None:
        """For a call of the last reply: how many replies have asked for it (same tool, same
        arguments), this one included, when the ``limit`` replies before this one that asked
        for it all got the same result. None when it was asked for fewer times, or when its
        result changed: then the model is making progress (run the tests, edit, run them
        again), not going round in a circle (CORE-M3)."""
        signature = call_signature(call)
        asked = self.signature_turns.get(signature, [])
        current = self.last_turn.number if self.last_turn is not None else None
        earlier = [n for n in asked if n != current]
        if len(earlier) < limit:
            return None
        results = {self.turns[n - 1].outputs(signature) for n in earlier[-limit:]}
        return len(asked) if len(results) == 1 else None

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
        """The conversation so far, without the system prompt: the input, then each reply
        followed by its tool results in the order the model asked for them."""
        if self.started is None:
            return []
        out: list[Message] = [UserMessage(content=self.started.input)]
        for turn in self.turns:
            out.append(turn.response.message)
            for call in turn.calls:
                result = turn.results.get(call.id)
                if result is not None:
                    out.append(ToolMessage(tool_call_id=call.id, content=result.output))
        return out

    def messages_before_last_turn(self) -> list[Message]:
        """What the last model call was sent (minus the system prompt)."""
        if self.started is None or not self.turns:
            return []
        return self.messages()[: self._index_of_last_reply()]

    def _index_of_last_reply(self) -> int:
        count = 1  # the user message
        for turn in self.turns[:-1]:
            count += 1 + sum(1 for c in turn.calls if c.id in turn.results)
        return count

    @property
    def last_answer(self) -> AssistantMessage | None:
        return self.turns[-1].response.message if self.turns else None
