"""Compaction in the loop (ADR 0011): whether to ask for a summary now, and of which turns.

Everything here is pure and reads the run's log and the agent's settings, so a run that crashed
between any two records asks for the same summary again when it goes on. The agent makes the call
(``Agent._compact``) and the fold puts the summary into the prompt
(``RunState.request_messages``); neither changes a turn in the log.
"""

from __future__ import annotations

import hashlib
from collections import Counter
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass

from .context import COMPACTION_ATTEMPTS, Compaction
from .prompt import render, render_messages
from .state import RunState
from .tools import Toolbox
from .types import Message, ModelRequest, ModelResponse, ToolCall, ToolMessage

# The turns a summary replaces must be about this many times its largest size: fewer would not
# free enough to pay for the call, and a run whose fixed part fills the window would ask for a
# summary on every turn.
WORTH = 2
_BYTES_PER_TOKEN = 4  # as TokenEstimate.typical
# The list of side effects already done: the latest ones with what came back, older ones with what
# was asked, and a count for those there is no room for.
_ACTIONS_SHOWN = 20
_ACTION_CHARS = 200  # of a call's arguments, and of its result
_ACTIONS_SHARE = 2  # older ones are listed while the list is under this part of a summary
# What a summary call shows of a last result that the whole conversation does not fit with. Its
# ends stay, and with them the taint gate's marks, which stand there.
_CUT_HEAD = 1500
_CUT_TAIL = 500
_CUT_LEAST = 1000  # a shorter cut would not make room
_CUT_NOTE = (
    "[{left_out:,} characters of this result are left out here: the conversation does not fit "
    "with them. Say so in the summary, and that asking for the same whole result would not fit "
    "again.]"
)


@dataclass(frozen=True, slots=True)
class Compact:
    """The next step: replace turns 1 to ``through`` with a summary. ``estimate``: the call that
    asks for it is sent on a careful estimate of this many tokens (as ``CallModel.estimate``).
    ``cut``: the last results in that call are cut to their ends (``cut_last_results``)."""

    through: int
    estimate: int | None = None
    cut: bool = False


def next_compaction(
    settings: Compaction,
    state: RunState,
    *,
    summary_tokens: int,
    fires: Callable[[], bool],
    ask: Callable[[int, bool], Compact | None],
    too_long: bool,
    refused: bool,
) -> Compact | str:
    """The summary to ask for before the next model call, or why there is none to ask for.

    ``summary_tokens``: its largest size. ``too_long``: without one the run would end with
    ``context_full``. ``refused``: it would because the model itself had no room (not because of
    an estimate), so a call that holds the whole conversation would be refused as well.
    ``fires``: the policy says to compact early. ``ask(n, cut)``: the call for a summary of turns
    1 to n, with the last results cut or whole, or None when it does not fit.

    A run that would end asks for the whole conversation with its last results cut when it does
    not fit as it is: often one long result is all that is too much, and nothing the model
    signed comes after it."""
    if state.compaction_tries >= COMPACTION_ATTEMPTS:  # this turn has had its tries
        failure = state.failed_summary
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
        everything = through == len(state.turns)
        shown_too_long = refused and everything
        if not _worth_it(state, through, summary_tokens):
            why = (
                f"the turns it would replace are under {WORTH} times its largest size "
                f"(max_summary_tokens: {summary_tokens:,})"
            )
        elif compact := (
            (None if shown_too_long else ask(through, False))
            or (ask(through, True) if too_long and everything else None)
        ):
            return compact
        elif shown_too_long:
            why = "it would need the whole conversation, which was just shown not to fit"
        else:
            why = "the call that asks for it would not fit either"
    return why


def cut_last_results(messages: Sequence[Message]) -> list[Message] | None:
    """``messages`` with the tool results at their end cut to their first and last part, or None
    when none of them is long. For a summary call only: the log and the run's own requests keep
    them whole. All that came before stays as it was, so signed reasoning still holds."""
    shown = list(messages)
    changed = False
    for at in range(len(shown) - 1, -1, -1):
        message = shown[at]
        if not isinstance(message, ToolMessage):
            break
        text = message.content
        left_out = len(text) - _CUT_HEAD - _CUT_TAIL
        if left_out > _CUT_LEAST:
            note = _CUT_NOTE.format(left_out=left_out)
            text = f"{text[:_CUT_HEAD]}\n{note}\n{text[-_CUT_TAIL:]}"
            shown[at] = message.model_copy(update={"content": text})
            changed = True
    return shown if changed else None


def call_hash(request: ModelRequest) -> str:
    """A name for a summary call: the same for the same words, model and largest size."""
    asked = hashlib.sha256(f"{request.model}\0{request.max_output_tokens}\0".encode())
    asked.update(render(request))
    return asked.hexdigest()


def _choices(settings: Compaction, state: RunState, *, too_long: bool) -> Iterator[int]:
    """How far a summary could reach, the policy's own choice first. When the run cannot go on
    otherwise, the turns the policy would keep may go too, and last, all turns but the newest:
    that call holds no more than the request the newest turn answered, which did fit."""
    turns = len(state.turns)
    chosen = settings.through_turn(state)
    if chosen > state.compacted_through:
        yield chosen
    if not too_long:
        return
    if max(chosen, state.compacted_through) < turns:
        yield turns
    if state.compacted_through < turns - 1 != chosen:
        newest = state.turns[-1].response.message
        if newest.provider_state is None:  # else it may not follow a summary (through_turn)
            yield turns - 1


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


def actions_done(
    state: RunState, through: int, tools: Toolbox, *, summary_tokens: int
) -> tuple[str, ...]:
    """One line for each side effect that turns 1 to ``through`` started, from the log: what was
    asked, and what came back. Of all but the latest, only what was asked, and of the oldest only
    how many, by tool, once the list has taken its share of ``summary_tokens`` (a summary's
    largest size). A call that never started (a person said no, a hook blocked it) did nothing and
    is left out.

    All of the run's, not only those since the last summary: a summary replaces that one too."""
    asked: list[str] = []
    results: list[str] = []
    names: list[str] = []
    for turn in state.turns[:through]:
        for call in turn.calls:
            result = turn.results.get(call.id)
            if result is None or call.id not in state.started_calls or not _acts(call, tools):
                continue
            names.append(call.name)
            asked.append(f"- turn {turn.number}: {call.name}({_short(call.arguments)})")
            results.append(_short(result.output))
    recent = max(0, len(asked) - _ACTIONS_SHOWN)  # from here on with the result
    latest = [f"{a} -> {r}" for a, r in zip(asked[recent:], results[recent:], strict=True)]
    room = summary_tokens * _BYTES_PER_TOKEN // _ACTIONS_SHARE - _size(latest)
    listed = _latest_that_fit(asked[:recent], room)
    counted = Counter(names[:listed])
    return (
        *(f"- earlier: {name}, {count} times" for name, count in counted.items()),
        *asked[listed:recent],
        *latest,
    )


def _size(lines: list[str]) -> int:
    return sum(len(line.encode("utf-8", "surrogatepass")) + 1 for line in lines)


def _latest_that_fit(lines: list[str], room: int) -> int:
    """Where to start in ``lines`` so that the rest of them hold at most ``room`` bytes."""
    start = len(lines)
    while start and (room := room - _size([lines[start - 1]])) >= 0:
        start -= 1
    return start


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
