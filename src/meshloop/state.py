"""What a run knows, computed from its event log.

``RunState.apply`` is the only place that turns events into state, and the agent uses it
both when it loads a log and after every new event. So a resumed run and a run that never
stopped are in the same state by construction: there is no separate "replay mode".

``apply`` keeps two rules:

* Data that came from the model never makes it raise. A tool call with arguments that do
  not parse is still a tool call; the tool reports the problem to the model.
* A log that breaks the shape every run has (it starts with ``run_started``, nothing follows
  ``run_finished``, results belong to calls of the current turn, and so on) raises
  ``LogError``. Such a log was edited, or written by something else, and continuing from it
  could repeat or skip work.
"""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass, field

from .errors import LogError
from .events import (
    ApprovalDecided,
    ApprovalRequested,
    CancelRequested,
    Event,
    ModelFailed,
    ModelRequested,
    ModelResponded,
    OutcomeRequested,
    RunFinished,
    RunStarted,
    ToolFinished,
    ToolStarted,
)
from .prompt import canonical_json
from .types import AssistantMessage, Message, ToolCall, ToolMessage, Usage, UserMessage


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


@dataclass
class Turn:
    """One model reply and the results of the tool calls it asked for."""

    number: int
    response: ModelResponded
    results: dict[str, ToolFinished] = field(default_factory=dict)

    @property
    def calls(self) -> tuple[ToolCall, ...]:
        return self.response.message.tool_calls

    @property
    def pending(self) -> tuple[ToolCall, ...]:
        """Calls of this turn that have no result yet, in the order the model asked."""
        return tuple(c for c in self.calls if c.id not in self.results)

    def call(self, call_id: str) -> ToolCall | None:
        return next((c for c in self.calls if c.id == call_id), None)


@dataclass
class RunState:
    """The fold of a run's events.

    Money (ADR 0001, ADR 0007): ``cost_usd`` is every reply's cost, plus the reservation of
    every model call that has no reply in the log: one still in flight, one cut off by a
    crash, and each attempt a provider reported as lost. A reply replaces its call's
    reservation, so nothing is counted twice. ``cost_known`` is False once any of those
    amounts is unknown.
    """

    started: RunStarted | None = None
    turns: list[Turn] = field(default_factory=list)
    started_calls: dict[str, ToolStarted] = field(default_factory=dict)
    attempts: Counter[str] = field(default_factory=Counter)  # ToolStarted events per call
    requested: dict[str, ApprovalRequested] = field(default_factory=dict)
    decisions: dict[str, bool] = field(default_factory=dict)
    outcome_requests: dict[str, OutcomeRequested] = field(default_factory=dict)
    signatures: Counter[str] = field(default_factory=Counter)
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
        return self._reply_cost + self.reserved_usd

    @property
    def reserved_usd(self) -> float:
        """The part of ``cost_usd`` that is reservations rather than reported or priced
        costs: model calls whose replies the log does not have."""
        pending = self.pending_request.reserved_usd if self.pending_request is not None else None
        return self._lost_cost + (pending or 0.0)

    @property
    def cost_known(self) -> bool:
        """False once a reply had no reported or priced cost, or a call without a reply has
        no reservation (its worst case could not be bounded)."""
        pending_unknown = (
            self.pending_request is not None and self.pending_request.reserved_usd is None
        )
        return self._unknown_costs == 0 and not pending_unknown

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
                    self.signatures[call_signature(call)] += 1
            case ModelFailed():
                self._charge_lost(event.lost_attempts, self.pending_request)
                self.pending_request = None
                self.model_failure = event
            case ToolStarted():
                self.started_calls[event.call_id] = event
                self.attempts[event.call_id] += 1
            case ToolFinished():
                self.turns[-1].results[event.call_id] = event
            case ApprovalRequested():
                self.requested[event.call.id] = event
            case ApprovalDecided():
                self.decisions[event.call_id] = event.approved
            case OutcomeRequested():
                self.outcome_requests[event.call.id] = event
            case CancelRequested():
                self.cancel_requested = True
            case RunFinished():
                self.finished = event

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
        """Refuse an event that cannot follow the ones before it."""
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
            case ModelFailed():
                request = self.pending_request
                if request is None or request.turn != event.turn:
                    raise LogError(
                        f"model_failed for turn {event.turn}, which has no model request open"
                    )
            case ToolStarted() | ToolFinished():
                self._check_call(event.turn, event.call_id, event.type)
                if isinstance(event, ToolStarted) and event.call_id in self.outcome_requests:
                    raise LogError(
                        f"tool_started for {event.call_id!r}, which is waiting for a person"
                    )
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

    @property
    def last_turn(self) -> Turn | None:
        return self.turns[-1] if self.turns else None

    @property
    def call_ids(self) -> set[str]:
        return {c.id for t in self.turns for c in t.calls}

    def cut_off_calls(self) -> tuple[ToolCall, ...]:
        """Calls that were started but have no result: a crash or a timeout cut them off,
        so whether they took effect is unknown."""
        turn = self.last_turn
        if turn is None:
            return ()
        return tuple(c for c in turn.pending if c.id in self.started_calls)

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
