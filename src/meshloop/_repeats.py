"""A side effect that a summary took out of the conversation, asked for again (ADR 0011, 13).

A model that no longer sees that it paid an order may pay it once more, in good faith: a new call
has a new idempotency key, so nothing outside would stop it. The log knows. So the first time
the same call comes again, it does not run: its result is what the earlier one returned. That
stands in the conversation from then on, so a model that asks once more has read it, and the call
runs, as it would in a run that never compacts.

"The same" is loose on purpose: two calls to a tool are, unless they give one argument two different
values. ``_copies.py`` is strict, because a match there drops an action, and a tool may treat a null
note and a missing one as two orders. Here a match costs one turn, and a miss pays twice.

Everything here is pure: it reads the run's log and how the tools read their arguments, so a
resumed run holds back the same calls.
"""

from __future__ import annotations

import dataclasses
import json
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from itertools import takewhile
from typing import Any

from pydantic import BaseModel

from ._compaction import _short
from .context import _careful
from .events import ToolFinished
from .state import RunState, Turn, call_signature
from .tools import FunctionTool, Tool, Toolbox
from .types import ToolCall

# What the model reads in the place of a second action: what became of the first one, and how to
# repeat it on purpose. Some work is done twice for a reason (run the tests again after a change).
HELD_BACK = (
    "Error (blocked): this call was not run. In turn {turn} of this run, {before} A summary has "
    "taken that turn out of the conversation since. {advice}\n\n{output}"
)
_DONE = (
    "{call} was done.",
    "Use the result it had, which is below. Make this same call again only if the task needs it "
    "as well: it runs then.",
)
_HALF_DONE = (
    "{call} failed after it had done a part of its work.",
    "What is known of it is below. Make this same call again only if the task needs it as well.",
)
_REPORTED = (
    "{call} was cut off, and a person found out what became of it.",
    "What the person reported is below. Make this same call again only if that says that nothing "
    "was done, or if the task needs it as well: it runs then.",
)
# An earlier result that is too long to stand here again is cut to its two ends.
_ENDS_CHARS = 2_000  # of both together, at most
_LEAST_CHARS = 200
_LEFT_OUT = "[{count:,} characters of it are left out here: it is too long for this conversation.]"


@dataclass(frozen=True, slots=True)
class Earlier:
    """A side effect that was done, or done in part, or that was held back (``result.repeats``)."""

    turn: int
    call: ToolCall
    result: ToolFinished
    asks: Sequence[Any]  # what the call gives for its arguments (``_asks``)


@dataclass(slots=True)
class ActionIndex:
    """The side effects of a run's settled turns, oldest first, by tool. Kept beside the state
    it was read from, so a long run reads each of its calls once."""

    tools: Toolbox
    turns: int = 0  # how many of the run's turns are in here
    actions: dict[str, list[Earlier]] = field(default_factory=dict)

    def read(self, state: RunState, before: int) -> None:
        """Take in the turns up to the one ``before``. Each has all its results by then."""
        for turn in state.turns[self.turns : before - 1]:
            self._read_turn(turn)
            self.turns = turn.number

    def _read_turn(self, turn: Turn) -> None:
        for call in turn.calls:
            tool, result = self.tools.get(call.name), turn.results.get(call.id)
            if tool is None or not tool.side_effect or result is None:
                continue
            if result.error is None or result.partly_done or result.repeats is not None:
                earlier = Earlier(turn.number, call, result, _asks(tool, call))
                self.actions.setdefault(call.name, []).append(earlier)


def out_of_view(state: RunState, call: ToolCall, tools: Toolbox) -> Earlier | None:
    """The last action that did what ``call``, a call of the last reply, asks for, and that the
    model cannot see: a summary stands in the place of it, and no answer since then has told of
    it. None for any other call, for one whose twin is in view, and for one the log has already
    gone on with: it started, or a person was asked about it (a log from before this rule)."""
    turn = state.last_turn
    if not state.compactions or turn is None:
        return None
    if call.id in state.started_calls or call.id in state.requested or call.id in state.decisions:
        return None
    index = _index(state, tools)
    index.read(state, turn.number)
    actions, tool = index.actions.get(call.name), tools.get(call.name)
    if not actions or tool is None:
        return None
    in_view = list(takewhile(lambda one: one.turn > state.compacted_through, reversed(actions)))
    signature = call_signature(call)
    if any(call_signature(one.call) == signature for one in in_view):
        return None
    told = {one.result.repeats for one in in_view}
    asks = _asks(tool, call)
    for one in reversed(actions[: len(actions) - len(in_view)]):
        acted = one.result.repeats is None
        if acted and one.result.call_id not in told and _same_ask(asks, one.asks):
            return one
    return None


def held_back(turn: int, call: ToolCall, earlier: Earlier, *, room: int | None) -> ToolFinished:
    """The result of a call that is not run, because ``earlier`` did the same. ``room``: how many
    tokens it may take, so that it stays in the conversation and the next ask can run; None for
    a run without a limit."""
    result = earlier.result
    before, advice = _DONE
    if result.partly_done:
        before, advice = _HALF_DONE
    elif result.reported:
        before, advice = _REPORTED
    return ToolFinished(
        turn=turn,
        call_id=call.id,
        name=call.name,
        output=HELD_BACK.format(
            turn=earlier.turn,
            before=before.format(call=f"{call.name}({_short(earlier.call.arguments)})"),
            advice=advice,
            output=_that_fits(result.output, room),
        ),
        error="blocked",
        repeats=result.call_id,
    )


def _that_fits(text: str, room: int | None) -> str:
    """``text`` whole when it takes at most ``room`` tokens, else its two ends."""
    if room is None or _careful(text.encode("utf-8", "surrogatepass")) <= room:
        return text
    keep = max(_LEAST_CHARS, min(_ENDS_CHARS, room))
    if len(text) <= keep:
        return text
    tail = keep // 4
    note = _LEFT_OUT.format(count=len(text) - keep)
    return f"{text[: keep - tail]}\n{note}\n{text[-tail:]}"


def _asks(tool: Tool, call: ToolCall) -> tuple[Any, ...]:
    """What ``call`` gives for its arguments: as the model wrote them, and as the tool reads them
    (7.0 is 7 for an integer), without what it left out. Empty when they cannot be read."""
    return tuple(_readings(tool, call))


def _readings(tool: Tool, call: ToolCall) -> Iterator[Any]:
    try:
        yield json.loads(call.arguments or "{}")
        if isinstance(tool, FunctionTool):
            yield _sent(tool._validated(call.arguments))
    except Exception:  # bad JSON, or a validator with a bug: running the call will say so
        return


def _sent(value: Any) -> Any:
    """``value`` with its models as dicts of the fields that were sent."""
    if isinstance(value, BaseModel):
        return {k: _sent(v) for k, v in dict(value).items() if k in value.model_fields_set}
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {f.name: _sent(getattr(value, f.name)) for f in dataclasses.fields(value)}
    if isinstance(value, dict):
        return {k: _sent(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_sent(item) for item in value]
    return value


def _same_ask(asks: Sequence[Any], others: Sequence[Any]) -> bool:
    try:
        return any(_agree(a, b) for a, b in zip(asks, others, strict=False))
    except Exception:  # values that cannot be compared: a turn is cheaper than a payment
        return True


def _agree(one: Any, other: Any) -> bool:
    """Whether nothing is said about the same thing in two ways. What only one of them says, and
    a null, contradicts nothing."""
    if one is None or other is None:
        return True
    if isinstance(one, dict) and isinstance(other, dict):
        return all(_agree(one[name], other[name]) for name in one.keys() & other.keys())
    if isinstance(one, list) and isinstance(other, list):
        return len(one) == len(other) and all(map(_agree, one, other))
    return bool(one == other)


def _index(state: RunState, tools: Toolbox) -> ActionIndex:
    index = state.action_index
    if not isinstance(index, ActionIndex) or index.tools is not tools:
        index = state.action_index = ActionIndex(tools)
    return index
