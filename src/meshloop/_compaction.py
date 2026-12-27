"""Compaction in the loop (ADR 0011): whether to ask for a summary now, and of which turns.

Everything here is pure and reads the run's log and the agent's settings, so a run that crashed
between any two records asks for the same summary again when it goes on. The agent makes the call
(``Agent._compact``) and the fold puts the summary into the prompt
(``RunState.request_messages``); neither changes a turn in the log.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass

from .context import COMPACTION_ATTEMPTS, Compaction
from .prompt import render_messages
from .state import RunState
from .tools import Toolbox
from .types import ModelResponse, ToolCall

# The turns a summary replaces must be about this many times its largest size: fewer would not
# free enough to pay for the call, and a run whose fixed part fills the window would ask for a
# summary on every turn.
WORTH = 2
_BYTES_PER_TOKEN = 4  # as TokenEstimate.typical
# The list of side effects already done: whole lines for the latest ones, a count for the rest.
_ACTIONS_SHOWN = 20
_ACTION_CHARS = 200  # of a call's arguments, and of its result


@dataclass(frozen=True, slots=True)
class Compact:
    """The next step: replace turns 1 to ``through`` with a summary. ``estimate``: the call that
    asks for it is sent on a careful estimate of this many tokens (as ``CallModel.estimate``)."""

    through: int
    estimate: int | None = None


def next_compaction(
    settings: Compaction,
    state: RunState,
    *,
    summary_tokens: int,
    fires: Callable[[], bool],
    ask: Callable[[int], Compact | None],
    too_long: bool,
    refused: bool,
) -> Compact | str:
    """The summary to ask for before the next model call, or why there is none to ask for.

    ``summary_tokens``: its largest size. ``too_long``: without one the run would end with
    ``context_full``. ``refused``: it would because the model itself had no room (not because of
    an estimate), so a call that holds the whole conversation would be refused as well.
    ``fires``: the policy says to compact early. ``ask(n)``: the call for a summary of turns 1
    to n, or None when it does not fit."""
    if state.compaction_tries >= COMPACTION_ATTEMPTS:  # this turn has had its tries
        failure = state.compaction_failure
        return failure.error if failure is not None else "each try was cut off"
    if not too_long:
        if state.failed_compactions >= COMPACTION_ATTEMPTS:
            # Stop paying for summaries that do not come. A run that would end without one
            # still asks: that turn is its last, or has the summary that starts the count again.
            return f"{COMPACTION_ATTEMPTS} turns in a row did not get one"
        if not fires():
            return "it is not time for one"
    why = "no turn is left to summarize"
    for through in _choices(settings, state, too_long=too_long):
        if refused and through == len(state.turns):
            why = "it would need the whole conversation, which was just shown not to fit"
        elif not _worth_it(state, through, summary_tokens):
            why = (
                f"the turns it would replace are under {WORTH} times its largest size "
                f"(max_summary_tokens: {summary_tokens:,})"
            )
        elif (compact := ask(through)) is not None:
            return compact
        else:
            why = "the call that asks for it would not fit either"
    return why


def _choices(settings: Compaction, state: RunState, *, too_long: bool) -> Iterator[int]:
    """How far a summary could reach, the policy's own choice first. When the run cannot go on
    otherwise, the turns the policy would keep may go too."""
    chosen = settings.through_turn(state)
    if chosen > state.compacted_through:
        yield chosen
    if too_long and max(chosen, state.compacted_through) < len(state.turns):
        yield len(state.turns)


def _worth_it(state: RunState, through: int, summary_tokens: int) -> bool:
    """Whether the turns that would newly be summarized outweigh the summary."""
    added = state.request_messages(through=through)[1:]
    replaced = len(render_messages(added)) // _BYTES_PER_TOKEN
    return replaced >= WORTH * summary_tokens


def why_unusable(reply: ModelResponse) -> str | None:
    """Why a reply cannot be the summary, or None. Half a summary could leave out what the run
    needs most, and a tool call in it is never run."""
    message = reply.message
    if message.tool_calls:
        return "the model asked for a tool call"
    if reply.finish_reason == "content_filter":
        return "the provider's content filter stopped it"
    if message.refusal is not None or reply.finish_reason == "refusal":
        return "the model declined"
    if reply.finish_reason in ("length", "context_window"):
        return "it was cut off (Compaction(max_summary_tokens=...) bounds it)"
    if not (message.content or "").strip():
        return "it has no text"
    return None


def actions_done(state: RunState, through: int, tools: Toolbox) -> tuple[str, ...]:
    """One line for each side effect that turns 1 to ``through`` started, from the log: what was
    asked, and what came back. The oldest are only counted, by tool. A call that never started (a
    person said no, a hook blocked it) did nothing and is left out.

    All of the run's, not only those since the last summary: a summary replaces that one too."""
    lines: list[str] = []
    names: list[str] = []
    for turn in state.turns[:through]:
        for call in turn.calls:
            result = turn.results.get(call.id)
            if result is None or call.id not in state.started_calls or not _acts(call, tools):
                continue
            names.append(call.name)
            lines.append(
                f"- turn {turn.number}: {call.name}({_short(call.arguments)}) -> "
                f"{_short(result.output)}"
            )
    older = names[:-_ACTIONS_SHOWN]
    counted = [f"- earlier: {name}, {older.count(name)} times" for name in dict.fromkeys(older)]
    return (*counted, *lines[-_ACTIONS_SHOWN:])


def _acts(call: ToolCall, tools: Toolbox) -> bool:
    tool = tools.get(call.name)
    return tool is not None and tool.side_effect


def _short(text: str) -> str:
    """``text`` on one line, its middle left out when it is long: an id often stands at an end."""
    line = " ".join(text.split())
    if len(line) <= _ACTION_CHARS:
        return line
    half = _ACTION_CHARS // 2
    return f"{line[:half]} ... {line[-half:]}"
