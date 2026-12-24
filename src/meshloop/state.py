"""What a run knows, computed from its event log.

``RunState.apply`` is the only place that turns events into state, and the agent uses it
both when it loads a log and after every new event. So a resumed run and a run that never
stopped are in the same state by construction: there is no separate "replay mode".
"""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass, field

from .events import (
    ApprovalDecided,
    ApprovalRequested,
    Event,
    ModelResponded,
    RunFinished,
    RunStarted,
    ToolFinished,
    ToolStarted,
)
from .prompt import canonical_json
from .types import AssistantMessage, Message, ToolCall, ToolMessage, Usage, UserMessage


def call_signature(call: ToolCall) -> str:
    """Tool name plus normalised arguments, so {"a":1,"b":2} and {"b": 2, "a": 1} match."""
    try:
        args = canonical_json(json.loads(call.arguments or "{}"))
    except json.JSONDecodeError:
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


@dataclass
class RunState:
    started: RunStarted | None = None
    turns: list[Turn] = field(default_factory=list)
    started_calls: dict[str, ToolStarted] = field(default_factory=dict)
    requested: dict[str, ApprovalRequested] = field(default_factory=dict)
    decisions: dict[str, bool] = field(default_factory=dict)
    signatures: Counter[str] = field(default_factory=Counter)
    usage: Usage = field(default_factory=Usage)
    cost_usd: float = 0.0
    cost_known: bool = True  # False once any call had no reported or priced cost
    prefix_breaks: int = 0
    finished: RunFinished | None = None
    events: list[Event] = field(default_factory=list)

    @classmethod
    def from_events(cls, events: list[Event]) -> RunState:
        state = cls()
        for event in events:
            state.apply(event)
        return state

    def apply(self, event: Event) -> None:
        self.events.append(event)
        match event:
            case RunStarted():
                self.started = event
            case ModelResponded():
                self.turns.append(Turn(number=event.turn, response=event))
                self.usage = self.usage + event.usage
                if event.cost_usd is None:
                    self.cost_known = False
                else:
                    self.cost_usd += event.cost_usd
                if not event.cache_safe:
                    self.prefix_breaks += 1
                for call in event.message.tool_calls:
                    self.signatures[call_signature(call)] += 1
            case ToolStarted():
                self.started_calls[event.call_id] = event
            case ToolFinished():
                turn = self._turn(event.turn)
                turn.results[event.call_id] = event
            case ApprovalRequested():
                self.requested[event.call.id] = event
            case ApprovalDecided():
                self.decisions[event.call_id] = event.approved
            case RunFinished():
                self.finished = event

    def _turn(self, number: int) -> Turn:
        for turn in reversed(self.turns):
            if turn.number == number:
                return turn
        raise ValueError(f"log refers to turn {number}, which has no model reply")

    @property
    def last_turn(self) -> Turn | None:
        return self.turns[-1] if self.turns else None

    @property
    def call_ids(self) -> set[str]:
        return {c.id for t in self.turns for c in t.calls}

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
