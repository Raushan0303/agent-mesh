"""Replay a recorded run, for free, against the agent of today.

A run's log holds everything that came from outside: the model's replies, what each tool
returned, what a person decided. ``replay`` runs today's agent on the recorded input and gives
it those answers back. The loop, the prompt, the tools' schemas and the settings are today's;
nothing is sent, no tool runs and nobody is asked. Two things can come out differently, and
each one fails the replay:

* **What it sends.** A changed prompt, tool schema, setting or message is reported as that: which
  part, in which model calls, at which byte (``RequestChange``).
* **What it does.** A tool that is now started without approval, a stop at another limit, a call
  that now runs, or an extra one: the first step that is not the recorded one (``Divergence``).

    replayed = replay(agent, "run-42")   # a run of the agent's journal, or a list of records
    assert replayed.ok, replayed.text()

**What a replay cannot show: how a real model reacts to a change.** The replies are the ones it
gave to the old prompt. When the prompt changed, a replay says so, and says whether the loop
still does the same with the old replies. Whether the model now answers better or worse takes a
real run (``Suite.run``).

Nor does it run what it stands in for: a tool's code, a hook, the ``approve`` function, a
tool's check (``verify``), an agent run as a tool, and the provider (its translation of the
request into its server's JSON, its retries). A tool's text comes from the log, as its hooks left
it, cut at today's ``max_output_chars`` when that is less. Times, random ids, costs and the wording of a run's final error are not compared; a call that had a worst
case reserved for it, and now has none, is. Nor is what a person was told about a call that was
cut off: its failure and its check's words are not all in the log.

One kind of run may come out as changed when it is not: calls that act on the outside world ran
side by side (``sequential_side_effects=False``) while the run was cancelled, or while its process
died. Which of them had already begun is then not in the log.

A bare log does not hold the requests, only the system prompt and one hash for the prompt, the
tools and the reply settings of each call. So a replay of a bare log can say that the tools
changed, not which one, and cannot see a change of ``temperature`` or of ``prices``. A golden case
(``Golden``) keeps the requests' bytes and the agent's other settings next to the log, and says
all of it: a new price is then charged for the recorded tokens, so a budget that would now stop
the run does stop it.
"""

from __future__ import annotations

import asyncio
import copy
import dataclasses
import functools
import itertools
import uuid
from collections import Counter
from collections.abc import Awaitable, Callable, Coroutine, Iterable, Iterator, Sequence
from typing import Any, NoReturn, TypeVar

from .._controls import HookTimeout
from .._copies import first_copies
from .._shares import Share
from .._subagent import AgentTool
from ..agent import (
    _MAX_COUNT,
    _OLD_COPY,
    _STILL_RUNNING,
    CANCELLED_INSIDE,
    CUT_BY_LIMIT,
    CUT_BY_WINDOW,
    Agent,
    Hooks,
    SendBack,
    _finished_from,
    _plausible,
    _Run,
)
from ..errors import ProviderError, ReplayError
from ..events import (
    AnswerRejected,
    ApprovalDecided,
    ApprovalRequested,
    CancelRequested,
    CompactionFailed,
    CompactionRequested,
    ContextCompacted,
    Event,
    LimitsRaised,
    ModelRequested,
    ModelResponded,
    OutcomeRequested,
    Record,
    RunFinished,
    RunStarted,
    StopRequested,
    ToolFinished,
    ToolOutputStored,
    ToolReserved,
    ToolSpent,
    ToolStarted,
)
from ..guard import Outside, RunInput
from ..journal import MemoryJournal
from ..prompt import prefix_hash
from ..state import RunState, Turn
from ..testing import recorded_answers, recorded_steps
from ..tools import (
    Tool,
    Toolbox,
    ToolContext,
    ToolOutcome,
    _failed,
    cap,
    idempotency_key,
)
from ..types import (
    Approve,
    Deny,
    Frozen,
    ModelRequest,
    ModelResponse,
    RunLimits,
    StopReason,
    StopRun,
    SystemMessage,
    ToolCall,
)
from ..verify import Verdict
from . import _requests
from ._requests import RequestChange, hidden, lines_of
from ._settings import Settings, cut_as_today

T = TypeVar("T")

# Where each parameter of ``Agent.__init__`` stands in a replay. Kept: it is today's, and what a
# replay checks (of ``tools``: their schemas, flags and limits). Replaced: it reaches the outside
# world or is code of the caller's, so the log answers for it. A test walks the signature, so a
# setting added to the Agent is placed here on purpose: one that calls out and was missed would
# act on the real world in a replay. Another test changes each kept one: a golden case must say
# so. One that shows neither in the log nor in a request belongs in ``_settings.Settings``.
KEPT: tuple[str, ...] = (
    "model",
    "tools",
    "system",
    "max_turns",
    "budget_usd",
    "prices",
    "loop_limit",
    "max_context_tokens",
    "max_tool_calls",
    "compaction",
    "offload_over_chars",
    "max_output_tokens",
    "temperature",
    "tool_choice",
    "reset_tool_choice",
    "parallel_tool_calls",
    "sequential_side_effects",
    "max_parallel_tools",
    "output_type",
    "output_retries",
    "reasoning_effort",
    "metadata",
    "guard",
)
REPLACED: tuple[str, ...] = (
    "provider",
    "base_url",
    "api_key",
    "provider_options",
    "approve",
    "journal",
    "hooks",
    "hook_timeout_s",
    "on_event",
    "on_delta",
)
# The same for each parameter of ``Tool.__init__``: all but its check only describe the tool.
TOOL_KEPT: tuple[str, ...] = (
    "name",
    "description",
    "parameters",
    "requires_approval",
    "side_effect",
    "idempotent",
    "key_valid_s",
    "timeout_s",
    "max_output_chars",
    "max_cost_usd",
)
TOOL_REPLACED: tuple[str, ...] = ("verify",)
# The events a replay can bring about again, and compares. A test checks that every event of the
# log is in one of these three lists; a log with any other is refused.
COMPARED: frozenset[str] = frozenset(
    {
        "run_started",
        "model_requested",
        "model_responded",
        "model_failed",
        "tool_started",
        "tool_finished",
        "tool_output_stored",
        "approval_requested",
        "approval_decided",
        "outcome_requested",
        "cancel_requested",
        "stop_requested",
        "answer_rejected",
        "limits_raised",
        "compaction_requested",
        "context_compacted",
        "compaction_failed",
        "run_finished",
    }
)
# Events that only say again what the others show. A replay skips them in both logs, so a log
# from before one existed still replays.
# (What a call spent beside its result is given back all the same: a budget counts it.
# ``tool_reserved`` follows from the tool's own ``max_cost_usd``, so today's loop writes its own.)
NOT_COMPARED: frozenset[str] = frozenset(
    {"run_paused", "run_picked_up", "tool_reserved", "tool_spent"}
)
# Events of a run that no replay can play: what an agent run as a tool did meanwhile is in that
# agent's log, not in this one.
REFUSED: frozenset[str] = frozenset({"children_waiting"})

# What is never compared: times, random ids, what follows from today's prices, and texts of
# another library (pydantic words an answer that does not fit its own way in each version).
# ``run_started`` is compared apart, setting by setting, and requests by their bytes.
_IGNORED: dict[str, frozenset[str]] = {
    "run_started": frozenset(RunStarted.model_fields) - {"type", "input"},
    "model_requested": frozenset({"reserved_usd", "attempt_id"}),
    "model_responded": frozenset(
        {
            "usage",
            "cost_usd",
            "cost_by_model",
            "latency_ms",
            "prefix_hash",
            "prefix_break",
            "cache_safe",
        }
    ),
    "compaction_requested": frozenset({"reserved_usd", "attempt_id"}),
    "context_compacted": frozenset({"usage", "cost_usd", "latency_ms"}),
    "compaction_failed": frozenset({"usage", "cost_usd", "error"}),
    "answer_rejected": frozenset({"feedback"}),  # the next request shows it
    "outcome_requested": frozenset({"note"}),
    "tool_started": frozenset({"idempotency_key", "attempt_id", "reserved_usd"}),
    "tool_finished": frozenset({"duration_ms", "cost_usd", "verdict_note"}),
    "tool_output_stored": frozenset({"duration_ms", "cost_usd", "verdict_note"}),
    "run_finished": frozenset({"error"}),
}
# Results the loop itself writes for a call it did not run.
_NEVER_RAN = frozenset({CUT_BY_LIMIT, CUT_BY_WINDOW, _OLD_COPY})
_BLOCKED = "Error (blocked): "
# How the loop begins a question to a person, or a part of one (``outcome_requested.note``).
_OLD_KEY = "its idempotency key was first used"
_DISPUTED = "the tool returned, but its check says"


class Divergence(Frozen):
    """The first step at which today's loop does not do what the log says. ``step`` counts the
    log's records from 1, and ``after_calls`` the model replies before it."""

    step: int
    after_calls: int
    recorded: str
    now: str

    def text(self) -> str:
        where = f"step {self.step}, after {self.after_calls} model replies"
        return (
            f"{where}: the loop decides differently\n  recorded: {self.recorded}\n  now: {self.now}"
        )


class Replay(Frozen):
    """What a replay found. ``ok``: today's agent sends the same bytes and does the same.

    ``notes`` are differences this run does not depend on, such as a limit it did not reach.
    ``not_checked`` is what this recording cannot tell (see the module's docstring)."""

    name: str
    calls: int  # model calls replayed
    requests: tuple[RequestChange, ...] = ()
    decision: Divergence | None = None
    notes: tuple[str, ...] = ()
    not_checked: tuple[str, ...] = ()

    @property
    def ok(self) -> bool:
        return not self.requests and self.decision is None

    def text(self) -> str:
        """The result for a person: every change, then what it does not say."""
        head = f"{self.name}: {'OK' if self.ok else 'CHANGED'} (model calls replayed: {self.calls})"
        lines = [head, *(change.text() for change in self.requests)]
        if self.decision is not None:
            lines.append(self.decision.text())
        elif self.requests:
            lines.append("with the recorded replies, the loop still does the same")
        lines += [f"note: {note}" for note in self.notes]
        lines += [f"not checked: {what}" for what in self.not_checked]
        if self.requests:
            lines.append(
                "a replay cannot show how a real model answers a changed request: run the "
                "suite with the real model for that"
            )
        first, *rest = "\n".join(lines).split("\n")
        return "\n".join([first, *(f"  {line}" for line in rest)])


def replay(agent: Agent, log: str | Iterable[Record], *, name: str | None = None) -> Replay:
    """Blocking version of ``areplay``, for a test or a script."""
    return blocking(lambda: areplay(agent, log, name=name), "replay")


async def areplay(agent: Agent, log: str | Iterable[Record], *, name: str | None = None) -> Replay:
    """Run ``agent`` again on a recorded run, with the log in the place of the outside world.

    ``log`` is a run id in the agent's own journal, or the run's records, from any journal
    (``await journal.load(run_id)``). The agent itself is not used or changed: a copy of it
    runs, on a journal in memory. Nothing is written to the agent's.

    Raises ``ReplayError`` for a log that cannot be replayed (an unknown run, a tool call that
    outlived its timeout inside its process, a restart that a hook blocked), and ``LogError``
    for one that no run could have written.
    """
    records = await records_of(agent, log)
    played = await play(agent, records)
    return played.result(name or played.recorded.run_id)


async def records_of(agent: Agent, log: str | Iterable[Record]) -> list[Record]:
    if not isinstance(log, str):
        return list(log)
    records = await agent.journal.load(log)
    if not records:
        raise ReplayError(f"the agent's journal has no run {log!r} to replay")
    return records


async def play(agent: Agent, records: Sequence[Record], was: Settings | None = None) -> Played:
    """The replay itself, before anything is said about it. ``was``: the settings of the agent
    that made the run, which a golden case holds and a log does not."""
    recording = _Recording(records)
    player = _Player(agent, recording, was)
    note = await player.run()
    return Played(
        agent,
        recording,
        player.requests,
        player.tape.events,
        note,
        was,
        tuple(player.unpriced),
        player.counted,
    )


@dataclasses.dataclass(frozen=True)
class Played:
    """One replay: the recording, and what today's agent sent and did."""

    agent: Agent
    recorded: _Recording
    sent: list[ModelRequest]
    events: list[Event]
    note: str | None  # what the loop asked for that the log cannot answer
    was: Settings | None  # of the agent that made the run, when that is known
    unpriced: tuple[int, ...]  # model calls whose cost at today's prices nobody can tell
    counted: bool  # the size of a request came from the provider's own count

    @property
    def lines(self) -> list[tuple[str, ...]]:
        """Each request that was sent, as the lines a golden case keeps."""
        return [lines_of(request) for request in self.sent]

    def result(
        self,
        name: str,
        *,
        calls: Sequence[Sequence[str]] | None = None,
        fingerprint: str | None = None,
    ) -> Replay:
        """What is different. ``calls`` and ``fingerprint``: the requests a golden case holds,
        and the agent they are of; without them, the log's hashes are all there is to compare."""
        found = [*self._model(), *(self._from_the_log() if calls is None else ())]
        if calls is not None:
            found += _requests.changes(calls, self.lines)
        decision = self._decision()
        return Replay(
            name=name,
            calls=len(self.sent),
            requests=tuple(found),
            decision=decision,
            notes=tuple(
                hidden(note)
                for note in self._notes(
                    fingerprint or self.recorded.started.fingerprint,
                    changed=bool(found) or decision is not None,
                )
            ),
            not_checked=(*(_BARE if calls is None else ()), *self._not_checked()),
        )

    def _model(self) -> Iterator[RequestChange]:
        was, now = self.recorded.started.model, self.agent.model
        if was != now and self.sent:
            calls = tuple(range(1, len(self.sent) + 1))
            yield RequestChange(
                calls=calls, part="the model", change="changed", was=hidden(was), now=hidden(now)
            )

    def _from_the_log(self) -> Iterator[RequestChange]:
        """What a bare log can tell of the requests: its system prompt, and for each reply the
        hash of the prompt, the tools and the reply settings that were sent for it."""
        system = self.recorded.started.system
        lines: dict[tuple[str | None, str | None], list[int]] = {}
        others: list[int] = []
        for number, (request, hashed) in enumerate(
            zip(self.sent, self.recorded.prefix_hashes(), strict=False), start=1
        ):
            if hashed is None or prefix_hash(request) == hashed:
                continue
            before = _with_system(request, system)
            was, now = _system_line(before), _system_line(request)
            if was != now:
                lines.setdefault((was, now), []).append(number)
            if prefix_hash(before) != hashed:
                others.append(number)
        for (was, now), calls in lines.items():
            yield _requests.change("the system prompt", was, now, calls=tuple(calls), start=0)
        if others:
            yield RequestChange(
                calls=tuple(others),
                part="the tools or the reply settings (the log has only their hash; a golden "
                "case names them)",
                change="changed",
            )

    def _decision(self) -> Divergence | None:
        """The first step that is another one: in the logs, or in which calls run together."""
        found, together = self._first_difference(), self._running_together()
        if together is not None and (found is None or together.step <= found.step):
            return together
        return found

    def _running_together(self) -> Divergence | None:
        """The first reply whose calls took turns and would now run at the same time, or the
        other way round. Asked of the setting, since the logs may not show it: of two quick
        calls that may run together, one can end before the other starts."""
        if self.was is None:
            return None
        before, now = self.was.sequential_side_effects, self.agent.sequential_side_effects
        if before == now:
            return None
        for turn in self.recorded.state.turns:
            calls = self._that_take_turns(turn)
            if not calls:
                continue
            names = ", ".join(map(_name, calls))
            apart, at_once = f"runs one after another: {names}", f"runs at the same time: {names}"
            return Divergence(
                step=self._first_step_of(calls),
                after_calls=turn.number,
                recorded=hidden(apart if before else at_once),
                now=hidden(apart if now else at_once) + " (sequential_side_effects)",
            )
        return None

    def _that_take_turns(self, turn: Turn) -> list[ToolCall]:
        """The calls of a reply that ``sequential_side_effects`` runs in more than one batch,
        when any of them ran at all. Copies of one idempotent call take turns either way."""
        agent, results = self.agent, turn.results
        calls = [call for call in turn.calls if not self.recorded.never_ran(call)]
        if not any(call.id in results or call.id in self.recorded.started_calls for call in calls):
            return []
        in_turns = copy.copy(agent)
        object.__setattr__(in_turns, "sequential_side_effects", True)
        firsts = first_copies(turn.calls, agent.toolbox)
        keys = {firsts.get(c.id, c).id if agent._idempotent(c) else c.id for c in calls}
        return calls if len(keys) > 1 and len(in_turns._batches(calls)) > 1 else []

    def _first_step_of(self, calls: Sequence[ToolCall]) -> int:
        ids = {call.id for call in calls}
        return next(
            step
            for step, event in enumerate(self._in_order(self.recorded.events), start=1)
            if isinstance(event, _OF_A_CALL) and event.call_id in ids
        )

    def _first_difference(self) -> Divergence | None:
        recorded, now = self._in_order(self.recorded.events), self._in_order(self.events)
        for index in range(max(len(recorded), len(now))):
            old = recorded[index] if index < len(recorded) else None
            new = now[index] if index < len(now) else None
            if old is not None and new is not None and self._same(old, new):
                continue
            was, is_now = self._said(old, new)
            before = recorded[:index]
            if self.note is not None and (new is None or self._is_missing(old)):
                is_now = self.note
            return Divergence(
                step=index + 1,
                after_calls=sum(isinstance(event, ModelResponded) for event in before),
                recorded=hidden(was),
                now=hidden(is_now),
            )
        return None

    def _is_missing(self, old: Event | None) -> bool:
        """The replay stopped in this call, and holds only what other calls next to it did."""
        return isinstance(old, _OF_A_CALL) and not any(
            type(event) is type(old) and event.call_id == old.call_id
            for event in self.events
            if isinstance(event, _OF_A_CALL)
        )

    def _same(self, old: Event, new: Event) -> bool:
        return _shape(old, self.recorded.events) == _shape(new, self.events)

    def _said(self, old: Event | None, new: Event | None) -> tuple[str, str]:
        """Both steps in words; for two of a kind, the fields that differ."""
        if old is None or new is None or old.type != new.type:
            return _words(old), _words(new)
        was, now = _shape(old, self.recorded.events), _shape(new, self.events)
        fields = [name for name in dict.fromkeys([*was, *now]) if was.get(name) != now.get(name)]
        pairs = {name: _requests.shown(str(was.get(name)), str(now.get(name))) for name in fields}
        return (
            f"{_words(old)}: " + ", ".join(f"{name}={pair[0]}" for name, pair in pairs.items()),
            f"{_words(new)}: " + ", ".join(f"{name}={pair[1]}" for name, pair in pairs.items()),
        )

    def _in_order(self, events: Sequence[Event]) -> list[Event]:
        """The events with the results that came in together in the order of their calls. Calls
        that run at the same time end in any order, and the model reads them in call order."""
        together: tuple[type, ...] = (ToolFinished, ToolOutputStored)
        if not self.agent.sequential_side_effects:
            together = (*together, ToolStarted)
        places = {
            call.id: place
            for event in events
            if isinstance(event, ModelResponded)
            for place, call in enumerate(event.message.tool_calls)
        }
        ordered: list[Event] = []
        group: list[Any] = []
        for event in [*events, None]:
            if isinstance(event, together) or _is_disputed(event):
                group.append(event)
                continue
            ordered += sorted(group, key=lambda e: places[_call_of(e)])
            group = []
            if event is not None:
                ordered.append(event)
        return ordered

    def _notes(self, fingerprint: str, *, changed: bool) -> Iterator[str]:
        started, agent = self.recorded.started, self.agent
        was, now = started.limits.model_dump(), agent.limits.model_dump()
        if (
            started.parent_run_id is not None
            and agent.limits.budget_usd != started.limits.budget_usd
        ):
            now["budget_usd"] = started.limits.stricter(agent.limits).budget_usd
        for name in was:
            if was[name] != now.get(name):
                yield f"{name} was {was[name]} and is {now.get(name)}"
        if self.was is not None:
            yield from self.was.changes(Settings.of(agent))
        if not changed and fingerprint != agent.fingerprint:
            yield (
                "the agent's fingerprint changed in a way this run does not show (a tool's flag, "
                "the taint gate): runs that are open now cannot go on with this agent"
            )

    def _not_checked(self) -> Iterator[str]:
        """What even a golden case cannot tell of this change."""
        if self.counted:
            yield (
                "whether each request still fits max_context_tokens: the provider counted its "
                "tokens, and the log does not hold the count, only what the run then did"
            )
        limits = self.recorded.started.limits.stricter(self.agent.limits)
        if self.unpriced and limits.budget_usd is not None:
            calls = ", ".join(map(str, self.unpriced))
            yield (
                f"the budget at today's prices: what model call {calls} cost did not come from "
                "the old prices alone, so it counts as recorded"
            )


# The events of one call.
_OF_A_CALL = (ToolStarted, ToolFinished, ToolOutputStored)
_ENDS_A_CALL = (ToolFinished, ToolOutputStored, OutcomeRequested)
# What only a golden case can tell: the settings of the requests, and those of ``Settings``.
_BARE = (
    "temperature, max_output_tokens, prices, metadata, sequential_side_effects, "
    "max_parallel_tools, offload_over_chars, reset_tool_choice, output_retries, compaction, a "
    "tool's timeout_s, key_valid_s and max_output_chars, and the bytes of the messages: this log "
    "does not hold them (a golden case does)",
)


class _Recording:
    """A recorded run, as the answers it holds for a loop that runs it again."""

    def __init__(self, records: Sequence[Record]) -> None:
        events = [record.event for record in records]
        self.state = RunState.from_events(events)  # refuses a log no run could have written
        if self.state.started is None:
            raise ReplayError("there is nothing to replay: the log is empty")
        self.started = self.state.started
        self.run_id = self.started.run_id
        _refuse_what_cannot_be_replayed(self.run_id, events)
        self.steps = recorded_steps(events)
        self._answers = recorded_answers(events)
        # A log from before model calls were written down has replies and no requests.
        self.announced = any(isinstance(event, ModelRequested) for event in events)
        self.events: list[Event] = []
        # What calls spent beside their results, each with how many compared events it follows.
        self.spent: list[tuple[int, ToolSpent]] = []
        # How many attempts of each read-only call set aside what they can cost.
        self.reserved = Counter(e.call_id for e in events if isinstance(e, ToolReserved))
        for event in events:
            if self.compares(event):
                self.events.append(event)
            elif isinstance(event, ToolSpent):
                self.spent.append((len(self.events), event))
        self.results = {
            call_id: result for turn in self.state.turns for call_id, result in turn.results.items()
        }
        self.stored = {
            call_id: text for turn in self.state.turns for call_id, text in turn.stored.items()
        }
        self.started_calls = self.state.started_calls
        self.blocked = _blocked_by_a_hook(events)
        self._new_drives = _new_drives(self.events)

    def result(self, call: ToolCall) -> ToolFinished | None:
        """How the call ended. A crash can fall between a stored output and its result: the
        tool returned, so that is a result too."""
        found, stored = self.results.get(call.id), self.stored.get(call.id)
        return _finished_from(stored) if found is None and stored is not None else found

    def never_ran(self, call: ToolCall) -> bool:
        """Whether the loop itself wrote the call's result, for a call it did not run. A tool
        may give a result of these kinds too (an MCP server's that is no longer allowed says
        "blocked"), and then it ran."""
        result = self.result(call)
        return result is not None and (
            call.id in self.blocked
            or self.state.decisions.get(call.id) is False
            or result.output in _NEVER_RAN
        )

    def cut_off(self, call: ToolCall, attempt: int, done: int) -> bool:
        """Whether this attempt left no result: its process died, or nobody knew what it did
        and a person, or the loop itself, gave it one later. It holds whatever today's tool
        makes of the arguments: what a call that was cut off did, only the log can say.
        ``done``: how many of the log's records the replay has behind it."""
        result, starts = self.result(call), self.state.attempts[call.id]
        if (starts and attempt < starts) or self._died_first(call, done):
            return True
        if result is None:  # the log ends while it runs, or a cancelled run did
            return bool(starts) or not self.finished or self._cancelled
        return result.reported or _is_settled(result) or result.output == CANCELLED_INSIDE

    def next_of(self, call_id: str, done: Sequence[Event]) -> Event | None:
        """What the log says next of a call: that it starts, ends, or that a person is asked
        what it did. ``done``: what the replay has written so far. Counted by the call's own
        records, since calls next to each other end in another order here."""
        place = self._next_place(call_id, done)
        return None if place is None else self.events[place]

    def _next_place(self, call_id: str, done: Sequence[Event]) -> int | None:
        behind = sum(_is_about(event, call_id) for event in done)
        places = (at for at, event in enumerate(self.events) if _is_about(event, call_id))
        return next(itertools.islice(places, behind, None), None)

    def waits_for(self, call_id: str, begun: set[str], done: Sequence[Event]) -> bool:
        """Whether a call next to this one still has to end: one that has ``begun`` or that the
        log says had started, and that ended there before what comes next of this one."""
        place = self._next_place(call_id, done)
        if place is None:
            return False
        others = begun | {e.call_id for e in self.events[:place] if isinstance(e, ToolStarted)}
        before, now = (
            Counter(
                _call_of(event)
                for event in events
                if isinstance(event, _ENDS_A_CALL) and _call_of(event) in others - {call_id}
            )
            for events in (self.events[:place], done)
        )
        return any(now[other] < count for other, count in before.items())

    def _died_first(self, call: ToolCall, done: int) -> bool:
        """Whether the process died while this call ran next to others: a new drive takes the
        run up later on, and only there, run again, did this one end."""
        end = next((place for place in self._new_drives if place > done), None)
        if end is None or not all(isinstance(e, _OF_A_CALL) for e in self.events[done:end]):
            return False
        return any(
            isinstance(event, ToolFinished) and event.call_id == call.id and not event.reported
            for event in self.events[end:]
        )

    def new_drive_at(self, done: int) -> bool:
        return done in self._new_drives

    def ends_before(self, event: Event, before: Sequence[Event]) -> bool:
        """Whether the process died just before it would have written this: the result of an
        output it had stored, or one more start of a call it had started. The calls next to
        it went on for a moment, so their records may still follow. ``before``: what the
        replay has written so far."""
        if self.finished:
            return False
        if isinstance(event, ToolFinished):
            return event.call_id in self.stored and event.call_id not in self.results
        if not isinstance(event, ToolStarted):
            return False
        known = self.state.attempts[event.call_id]
        if not known:  # it may have been about to start for the first time
            after = self.events[len(before) :]
            of_the_reply = (*_OF_A_CALL, OutcomeRequested)
            return all(isinstance(e, of_the_reply) and e.turn == event.turn for e in after)
        starts = sum(isinstance(e, ToolStarted) and e.call_id == event.call_id for e in before)
        return known <= starts

    def compares(self, event: Event) -> bool:
        if isinstance(event, ModelRequested) and not self.announced:
            return False
        return event.type not in NOT_COMPARED

    @property
    def finished(self) -> bool:
        return self.state.finished is not None

    @property
    def _cancelled(self) -> bool:
        ended = self.state.finished
        return ended is not None and ended.stop_reason is StopReason.CANCELLED

    def prefix_hashes(self) -> list[str | None]:
        """For each model call, the hash its reply holds; None for a call without a reply, and
        for one that asked for a summary."""
        return [
            answer.prefix_hash if isinstance(answer, ModelResponded) else None
            for answer in self._answers
        ]


def _refuse_what_cannot_be_replayed(run_id: str, events: Sequence[Event]) -> None:
    for event in events:
        if event.type in REFUSED:
            raise ReplayError(
                f"run {run_id!r} cannot be replayed: it waited for an agent that one of its calls "
                "runs, and what that agent did meanwhile is in its own log"
            )
        if event.type not in COMPARED | NOT_COMPARED:
            raise ReplayError(f"run {run_id!r} holds {event.type}, which a replay does not know")
    asked = {event.call.id for event in events if isinstance(event, OutcomeRequested)}
    for event in events:
        if isinstance(event, ToolFinished) and event.call_id in asked and not event.reported:
            _no_replay(run_id, event.call_id, "how it ended came after a person was asked")
        if isinstance(event, OutcomeRequested) and event.note is not None:
            if event.note.startswith((_STILL_RUNNING, "its thread ended")):
                _no_replay(run_id, event.call.id, "its thread outlived its timeout")
            if event.note.startswith("a hook blocked running it again"):
                _no_replay(run_id, event.call.id, "a hook blocked its second attempt")
            if event.note.startswith("the log of the run it started"):
                _no_replay(run_id, event.call.id, "the log of the agent it runs was gone")


def _new_drives(events: Sequence[Event]) -> list[int]:
    """The places in a log where a new step may be another process's: before a person decides
    what the run had paused for, before one, or the tool's check, says what a call did that was
    cut off, before the limits are raised (only a new ``arun`` does that, and the run may have been
    cut off in the middle of a step), and before a call starts again that started since the last
    such place. A hook is asked before anything of a step runs, so the calls that are open when one
    ends the run were cut off too."""
    places: list[int] = []
    started: set[str] = set()
    requested = {event.call.id for event in events if isinstance(event, ApprovalRequested)}
    for place, event in enumerate(events):
        again = isinstance(event, ToolStarted) and event.call_id in started
        asked = isinstance(event, OutcomeRequested) and not _is_disputed(event)
        told = (
            asked
            or _is_settled(event)
            or isinstance(event, LimitsRaised)
            or (isinstance(event, ToolFinished) and event.reported)
            or (isinstance(event, ApprovalDecided) and event.call_id in requested)
        )
        if again or told or isinstance(event, StopRequested):
            places.append(place)
            started = set()
        if isinstance(event, ToolStarted):
            started.add(event.call_id)
    return places


def _ended_by_itself(event: Event) -> bool:
    return (
        isinstance(event, ToolFinished | ToolOutputStored)
        and not getattr(event, "reported", False)
        and not _is_settled(event)
    )


def _is_about(event: Event, call_id: str) -> bool:
    return isinstance(event, (*_OF_A_CALL, OutcomeRequested)) and _call_of(event) == call_id


def _call_of(event: Any) -> str:
    """The id of the call that an event of one is about."""
    return event.call.id if isinstance(event, OutcomeRequested) else event.call_id


def _is_settled(event: Event) -> bool:
    """Whether the tool's check said what a call did that was cut off. Nobody knows how long
    such a call took, so its duration is 0; one that failed, and that the check found to have
    happened, has the tool's."""
    return isinstance(event, ToolFinished | ToolOutputStored) and (
        event.verified and event.duration_ms == 0
    )


def _is_disputed(event: Event | None) -> bool:
    """Whether a person is asked because the tool returned and its check says that nothing
    happened. The process that ran the tool asks at once: no crash comes before it."""
    note = event.note if isinstance(event, OutcomeRequested) else None
    return note is not None and note.startswith(_DISPUTED)


def _blocked_by_a_hook(events: Sequence[Event]) -> set[str]:
    """The calls that a ``before_tool`` hook blocked. The loop asks the hooks before it runs
    anything of a reply, so a "blocked" that comes after a call that ran is a tool's own."""
    blocked: set[str] = set()
    ran = False
    for event in events:
        if isinstance(event, ModelResponded):
            ran = False
        elif isinstance(event, ToolStarted | ToolOutputStored):
            ran = True
        elif isinstance(event, ToolFinished):
            if event.error == "denied" or event.output in _NEVER_RAN:
                continue
            if event.error == "blocked" and event.output.startswith(_BLOCKED) and not ran:
                blocked.add(event.call_id)
            else:
                ran = True
    return blocked


def _no_replay(run_id: str, call_id: str, why: str) -> NoReturn:
    raise ReplayError(
        f"run {run_id!r} cannot be replayed: what happened to call {call_id!r} came from the "
        f"process it ran in ({why}), and the log does not hold enough to do it again"
    )


# ---- playing it --------------------------------------------------------------------------------


class _Stop(BaseException):
    """Ends a replayed ``arun`` from inside. Not an ``Exception``, so nothing on the way out
    takes it for a tool's or a provider's failure."""


class _Cut(_Stop):
    """The recorded process may have died here, or was told to stop: the replay goes on in a
    new drive of the same log."""


class _End(_Stop):
    """The log holds nothing more."""


class _Diverged(_Stop):
    """The loop asks for something that did not happen when the run was recorded."""


class _Tape(MemoryJournal):
    """The replay's own journal. After each record it looks at what the recording holds next: a
    cancel that came there comes again, and where an open log ends, so does the replay."""

    def __init__(self, recorded: _Recording, cancel: asyncio.Event, begun: set[str]) -> None:
        super().__init__()
        self._begun = begun  # the calls that have run here
        self._recorded = recorded
        self._cancel = cancel
        self.events: list[Event] = []

    async def append(self, run_id: str, record: Record) -> None:
        await super().append(run_id, record)
        event, recorded = record.event, self._recorded
        if not recorded.compares(event) or recorded.ends_before(event, self.events):
            return
        self.events.append(event)
        after = recorded.events[len(self.events) :]
        cancelled = bool(after) and _is_a_cancel(after[0])
        if isinstance(event, ToolStarted):
            self._begun.add(event.call_id)
        if cancelled or self._only_ends_come_before_a_cancel(after):
            self._cancel.set()
        if isinstance(event, ModelRequested | CompactionRequested):
            return  # let through: what it holds is worth comparing even if no reply came
        if cancelled or recorded.new_drive_at(len(self.events)):
            # The next step reads only the log and the cancel, so it is the same one in
            # whichever process it runs. Going on in a new one also leaves behind what was
            # still running next to it when the recorded process died.
            raise _Cut
        if not after and not recorded.finished:
            raise _End

    def _only_ends_come_before_a_cancel(self, after: Sequence[Event]) -> bool:
        """Whether the calls that run now are the last ones that did. The cancel has come by
        then, or one that waits for a free place (``max_parallel_tools``) would start."""
        ends = list(itertools.takewhile(lambda event: not _is_a_cancel(event), after))
        return len(ends) < len(after) and all(
            _ended_by_itself(event) and _call_of(event) in self._begun for event in ends
        )


class _Player(Hooks):
    """Drives a copy of today's agent, and answers from the recording where the agent would
    call the model, run a tool, or ask a hook or a person."""

    reports_cost = True  # as a provider: the replies carry the cost the log holds

    def __init__(self, agent: Agent, recorded: _Recording, was: Settings | None) -> None:
        self._recorded = recorded
        self._was = was
        self._hooks_rewrite = any(map(_rewrites_results, agent.hooks))
        self._steps = list(recorded.steps)
        self._cancel = asyncio.Event()
        self._tools = agent.toolbox
        self._begun: set[str] = set()  # the calls that have run here
        self.tape = _Tape(recorded, self._cancel, self._begun)
        self.requests: list[ModelRequest] = []
        self.unpriced: list[int] = []
        self.counted = False
        self._unspent = list(recorded.spent)
        self._reserved = Counter[str]()  # by call: see _announce
        self._asked_hooks = False  # since costs were last stored
        if agent._can_count:  # only then is the replay a provider that can count, too
            self.count_tokens = self._fits_as_then
        self._agent = self._stand_in(agent)

    def _stand_in(self, agent: Agent) -> Agent:
        """The agent with everything that reaches outside replaced (``REPLACED``). A copy: its
        settings are fixed, so they are set past ``Agent.__setattr__``."""
        tools = copy.copy(agent.toolbox)
        for name, value in {
            "run": self._run_tool,
            "verify": self._verdict,
            "_tools": {tool.name: _described(tool) for tool in tools.tools()},
        }.items():
            object.__setattr__(tools, name, value)
        twin = copy.copy(agent)
        for name, value in {
            "provider": self,
            "_owns_provider": False,
            "toolbox": tools,
            "approve": self._approve if agent.approve is not None else None,
            "journal": self.tape,
            "hooks": (self,),
            "on_event": None,
            "on_delta": None,
            "_back_off": _no_wait,
            "_toolbox_for": self._toolbox_for,
            "_shown": self._shown,
            "_look": self._look,
            "_key_too_old": self._key_too_old,
            "_send_back": self._send_back,
            "_store_late_costs": self._store_late_costs,
            "_announce": self._announce,
        }.items():
            object.__setattr__(twin, name, value)
        return twin

    async def run(self) -> str | None:
        """Play the run to its end, pauses and restarts included. Returns what the loop asked
        for that the log has no answer to, if it did."""
        recorded, said = self._recorded, dict[str, Any]()
        while True:
            done = len(self.tape.events)
            try:
                await self._agent.arun(
                    _input_of(recorded.started) if not done else None,
                    run_id=recorded.run_id,
                    cancel=self._cancel,
                    parent=self._parent(done),
                    **said,
                )
            except BaseException as raised:
                stop = _the_stop(raised)
                if isinstance(raised, ValueError) and said.get("raise_limits") is not None:
                    return f"the limits cannot be raised: {raised}"
                if stop is None:
                    refused = _the_refusal(raised)
                    if refused is not None:
                        raise refused from None
                    raise
                if not isinstance(stop, _Cut):
                    return str(stop) or None
            else:
                now = len(self.tape.events)
                if now == done or now >= len(recorded.events) or self._off_the_recording():
                    return None
            said = self._what_was_said_next()

    def _off_the_recording(self) -> bool:
        """What was done is not what the log holds up to there, in any order: nothing in it
        answers this."""
        done = self.tape.events
        then = self._recorded.events[: len(done)]
        return Counter(event.type for event in done) != Counter(event.type for event in then)

    def _what_was_said_next(self) -> dict[str, Any]:
        """What a person told the paused run, or one that a limit had ended: the limits raised,
        the decisions and the reports the log holds next."""
        raised = None
        approvals: dict[str, Approve | Deny] = {}
        outcomes: dict[str, str] = {}
        asked = {e.call.id for e in self.tape.events if isinstance(e, ApprovalRequested)}
        for event in self._recorded.events[len(self.tape.events) :]:
            if isinstance(event, LimitsRaised) and event.by_parent:
                continue  # _parent
            if isinstance(event, LimitsRaised) and not (raised or approvals or outcomes):
                raised = event.limits
            elif isinstance(event, ApprovalDecided) and event.call_id in asked and not outcomes:
                approvals[event.call_id] = _as_said(event)  # any other was approve()'s
            elif isinstance(event, ToolFinished) and event.reported:
                outcomes[event.call_id] = event.output
            else:
                break
        return {"raise_limits": raised, "approvals": approvals, "outcomes": outcomes}

    def _parent(self, done: int) -> ToolContext | None:
        """The call that runs this agent, where it gives the run something: at its start, and
        where it raised its limits. The person who raised them may have been that call too."""
        event = self._recorded.events[done] if done < len(self._recorded.events) else None
        if not done:
            return _parent_of(self._recorded.started)
        if not isinstance(event, LimitsRaised):
            return None
        given = event.share_usd if event.by_parent else None
        budget = event.limits.budget_usd or self._agent._limits(self._state()).budget_usd
        return _parent_of(self._recorded.started, budget, given, raised=event.by_parent)

    def _state(self) -> RunState:
        return RunState.from_events(self.tape.events)

    def _next(self) -> Event | None:
        """What the log says happened after all that the replay has done."""
        after = self._recorded.events[len(self.tape.events) :]
        return after[0] if after else None

    # ---- the model

    async def complete(self, request: ModelRequest) -> ModelResponse:
        self.requests.append(request)
        if not self._steps:
            raise _Diverged(f"calls the model again (model call {len(self.requests)})")
        step = self._steps.pop(0)
        if step is None:
            raise _Cut if len(self.tape.events) < len(self._recorded.events) else _End
        if isinstance(step, ProviderError):
            raise step
        return self._at_todays_prices(step)

    async def _fits_as_then(self, request: ModelRequest) -> int:
        """In the place of the provider's ``count_tokens``. The log does not hold the count,
        only what the run did about it: it sent the request, or did not."""
        self.counted = True
        event = self._next()
        full = isinstance(event, RunFinished) and event.stop_reason is StopReason.CONTEXT_FULL
        return _MAX_COUNT if full or isinstance(event, CompactionRequested) else 1

    def _at_todays_prices(self, reply: ModelResponse) -> ModelResponse:
        """The recorded reply, without its cost when that was worked out from prices that are
        not today's: the agent then works it out again, and its budget counts the new one. A
        cost that the old prices do not give came from the provider, or from another model
        that served a part of the call. It stays."""
        if self._was is None or self._was.prices == dict(self._agent.prices):
            return reply
        before = copy.copy(self._agent)
        object.__setattr__(before, "prices", self._was.prices)
        unpriced = reply.model_copy(update={"cost_usd": None})
        if before._cost(unpriced, _plausible(reply.usage)) == reply.cost_usd:
            return unpriced
        self.unpriced.append(len(self.requests))
        return reply

    # ---- a person, and the agent's own hooks

    def _approve(self, call: ToolCall, ctx: ToolContext) -> Approve | Deny | Awaitable[Any]:
        event = self._next()
        if isinstance(event, ApprovalRequested) and event.call.id == call.id:
            return _no_answer()
        decided = self._recorded.state.decided.get(call.id)
        if decided is None:
            raise _Diverged(f"asks a person about {_name(call)}")
        return _as_said(decided)

    def before_tool(self, call: ToolCall, ctx: ToolContext) -> str | StopRun | None:
        self._asked_hooks = True
        event = self._next()
        if isinstance(event, StopRequested):
            return StopRun(event.reason, stop_reason=event.stop_reason)
        if call.id not in self._recorded.blocked:
            return None
        return self._recorded.results[call.id].output.removeprefix(_BLOCKED)

    async def _verdict(self, call: ToolCall, ctx: ToolContext) -> Verdict | None:
        """In the place of ``Toolbox.verify``: what the tool's check found then. None where the
        log holds no verdict (nobody asked, or a person had to say) and when today's tool has no
        check. The words do not count: the text of a result comes from the log (``_shown``)."""
        result = self._recorded.result(call)
        if self._tools.verifier(call.name) is None:
            return None
        if _is_disputed(self._recorded.next_of(call.id, self.tape.events)):
            return Verdict(kind="did_not_happen", text="as recorded")
        if result is None or result.verdict is None:
            return None
        return Verdict(kind=result.verdict, text=result.verdict_note or "as recorded")

    def _send_back(
        self, state: RunState, turn: Turn, limits: RunLimits, *, cancelled: bool
    ) -> SendBack | None:
        """In the place of ``Agent._send_back``. A run that was told to stop gives the model no
        other try, and nothing else in its log says that it was told so."""
        again = Agent._send_back(self._agent, state, turn, limits, cancelled=cancelled)
        if again is None or not isinstance(self._next(), RunFinished):
            return again
        tried = sum(earlier.feedback is not None for earlier in state.turns)
        # The agent had no try left, and today's has: that is a difference.
        return again if self._was is not None and tried >= self._was.output_retries else None

    def _key_too_old(self, state: RunState, call: ToolCall, key: str, now: float | None) -> bool:
        """In the place of ``Agent._key_too_old``. The clock of the recorded run is gone, so
        what the loop then did about the key says how old it was."""
        tool = self._agent.toolbox.get(call.name)
        event = self._recorded.next_of(call.id, self.tape.events)
        copied = isinstance(event, ToolFinished) and event.output == _OLD_COPY
        if copied and isinstance(self._tools.get(call.name), AgentTool):
            return True  # a copy of a call whose agent's run was gone, whatever its key
        if tool is None or tool.key_valid_s is None:
            return False
        if isinstance(event, OutcomeRequested):
            return _OLD_KEY in (event.note or "")
        if copied:
            return True
        if isinstance(self._next(), StopRequested):
            return False  # it was about to run again when a hook ended the run
        # Only the check of a call that may not simply run again is asked before it does.
        found = isinstance(event, ToolFinished | ToolOutputStored) and event.verified
        return found and self._tools.verifier(call.name) is not None

    # ---- the tools

    async def _run_tool(self, call: ToolCall, ctx: ToolContext) -> ToolOutcome:
        """In the place of ``Toolbox.run``: what the call gave when the run was recorded, once
        the calls next to it have ended that ended before it then."""
        self._begun.add(call.id)
        outcome = await self._outcome_of(call, ctx)
        patience = _PATIENCE
        while patience and self._recorded.waits_for(call.id, self._begun, self.tape.events):
            before = len(self.tape.events)
            await asyncio.sleep(0)
            patience = _PATIENCE if len(self.tape.events) > before else patience - 1
        return outcome

    async def _outcome_of(self, call: ToolCall, ctx: ToolContext) -> ToolOutcome:
        tool = self._tools.get(call.name)
        if tool is None:  # today's agent has no such tool: its own error, and nothing runs
            return await self._answer_of_the_loop(self._tools, call, ctx)
        if _is_disputed(self._recorded.next_of(call.id, self.tape.events)):
            spent = self._spent_before_the_result(call)
            return _Logged(output="", error=None, duration_ms=0.0, spent_before=spent)
        if self._recorded.cut_off(call, ctx.attempt, len(self.tape.events)):
            return _CUT_OFF
        result = self._recorded.result(call)
        refused = _refused(tool, call, ctx)
        if refused is not None and (result is None or result.error != "bad_arguments"):
            return refused
        if result is None and self._recorded.state.stop_request is not None:
            _no_replay(ctx.run_id, call.id, "it waited for a free place when another ended the run")
        if result is None or self._recorded.never_ran(call) or result.error == "unknown_tool":
            raise _Diverged(f"runs {_name(call)}, which did not run")
        ended = dataclasses.replace(
            self._as_it_ended(tool, call, result), spent_before=self._spent_before_the_result(call)
        )
        if not result.verified:
            return ended
        # The tool failed, and its check found that the call had happened. It is asked again.
        return ToolOutcome(
            output="Error (exception): as recorded",
            error="exception",
            duration_ms=ended.duration_ms,
            cost_usd=ended.cost_usd,
            child_run_id=ended.child_run_id,
            spent_before=ended.spent_before,
        )

    def _toolbox_for(self, call: ToolCall, state: RunState) -> Toolbox:
        """In the place of ``Agent._toolbox_for``. ``read_result`` only reads what the run has
        stored, so it runs as it is."""
        tools = Agent._toolbox_for(self._agent, call, state)
        if tools is self._agent.toolbox:
            return tools
        reads = copy.copy(tools)
        object.__setattr__(reads, "run", functools.partial(self._answer_of_the_loop, tools))
        return reads

    async def _answer_of_the_loop(
        self, tools: Toolbox, call: ToolCall, ctx: ToolContext
    ) -> ToolOutcome:
        """A result that needs nothing from outside: the error for a tool that does not exist,
        or a page of a stored output. It is today's, unless a hook may have rewritten it: no
        hook runs here, so the text is then the one it left in the log."""
        if self._recorded.cut_off(call, ctx.attempt, len(self.tape.events)):
            return _CUT_OFF
        outcome = await Toolbox.run(tools, call, ctx)
        result = self._recorded.result(call)
        if not self._hooks_rewrite or result is None or result.error != outcome.error:
            return outcome
        return _Logged(result.output, result.error, result.duration_ms)

    def _as_it_ended(self, tool: Tool, call: ToolCall, result: ToolFinished) -> _Logged:
        """The outcome the agent was given: every field that the log's record of it holds too,
        so one that both gain later is given back as well. A text that was stored whole is
        given whole: today's agent makes its own preview of it."""
        shared = {field.name for field in dataclasses.fields(ToolOutcome)} & set(
            ToolFinished.model_fields
        )
        given = _Logged(**{name: getattr(result, name) for name in shared})
        stored, now = self._recorded.stored.get(call.id), tool.max_output_chars
        if stored is not None:
            shown = cap(stored.text, now)
            return dataclasses.replace(given, output=shown, full_output=stored.text)
        was = None if self._was is None else self._was.max_output_chars(tool.name)
        if was is None and result.error is not None:
            return given  # its secrets went after the cut, so its length says nothing
        cut = cut_as_today(result.output, was, now)
        if cut is None:
            raise _Diverged(
                f"shows the model more of the result of {_name(call)}: up to {now:,} "
                f"characters, and the log holds {was:,}"
            )
        if cut == result.output:
            return given
        whole = result.output if result.error is None else None
        return dataclasses.replace(given, output=cut, full_output=whole)

    async def _look(self, call: ToolCall, ctx: ToolContext) -> ToolOutcome | None:
        """In the place of ``Agent._look``: how the run of an agent stood that ``call`` had
        started. When it had ended, the log holds that as the call's result."""
        tool = self._tools.get(call.name)
        if not isinstance(tool, AgentTool):
            return None
        event = self._recorded.next_of(call.id, self.tape.events)
        result = self._recorded.result(call)
        if isinstance(event, ToolStarted | OutcomeRequested) or result is None or result.reported:
            return None
        return self._as_it_ended(tool, call, result)

    async def _shown(self, call: ToolCall, outcome: ToolOutcome, ctx: ToolContext) -> str:
        """In the place of ``Agent._shown``, which redacts a text and shows it to the hooks: a
        text from the log has been through both."""
        if not isinstance(outcome, _Logged):
            result, tool = self._recorded.result(call), self._tools.get(call.name)
            if outcome.unknown or result is None or result.error != outcome.error:
                return await Agent._shown(self._agent, call, outcome, ctx)
            if result.verified and tool is not None:  # the words of the check
                outcome = self._as_it_ended(tool, call, result)
            elif self._hooks_rewrite:  # an error the loop wrote itself
                return result.output
            else:
                return await Agent._shown(self._agent, call, outcome, ctx)
        if self._agent._offload_over(call, outcome) is None:
            return outcome.output
        return outcome.full_output or outcome.output

    # ---- what the tools spent

    def _spent_before_the_result(
        self, call: ToolCall
    ) -> tuple[tuple[float | None, str | None], ...]:
        """What the call reported beside the cost in its result, and before that was stored."""
        done = len(self.tape.events)
        ends = next(
            place
            for place, event in enumerate([*self._recorded.events[done:], None], start=done)
            if event is None
            or (isinstance(event, ToolFinished | ToolOutputStored) and event.call_id == call.id)
        )
        return tuple(
            (event.cost_usd, event.child_run_id)
            for event in self._now_spent(ends, lambda event: event.call_id == call.id)
        )

    async def _store_late_costs(self, run: _Run, errors: list[Exception] | None = None) -> None:
        """In the place of ``Agent._store_late_costs``: what the log says was spent by now, by an
        attempt that was cut off or by a hook, so the budget counts it here too.

        What the log holds right before a call runs may be what a hook spent once it was decided
        to run it. The next decision did not count that, so it waits for the hooks here too.
        Or it is what the call itself reported while it ran. Of a read-only one the log does not
        say which, but it says that the call ran: so its amounts keep no call from starting here,
        and are counted with its result."""
        turns, place, event = run.state.turns, len(self.tape.events), self._next()
        deciding = errors is None and not self._asked_hooks
        ran = event is not None and (isinstance(event, ToolStarted) or _ended_by_itself(event))
        if deciding and (ran or isinstance(event, StopRequested)):
            place -= 1
        after_hooks = errors is None and self._asked_hooks
        self._asked_hooks = False

        def is_due(spent: ToolSpent) -> bool:
            if spent.turn > len(turns) or turns[spent.turn - 1].call(spent.call_id) is None:
                return False
            following = self._recorded.next_of(spent.call_id, self.tape.events)
            return not (after_hooks and following is not None and _ended_by_itself(following))

        for event in self._now_spent(place, is_due):
            cost = (event.cost_usd, event.child_run_id)
            await run.spend(event.turn, event.call_id, [cost], errors)

    async def _announce(
        self,
        run: _Run,
        call: ToolCall,
        turn: int,
        halted: Callable[[], bool],
        errors: list[Exception],
        started: ToolStarted | None = None,
    ) -> bool:
        """Around ``Agent._announce``: a read-only call that a crash cut off leaves nothing in the
        log but what it had set aside, and that stays counted. A replay runs the call once, so it
        sets as much aside here as the log says, before the call has its result."""
        agent = self._agent
        if not await Agent._announce(agent, run, call, turn, halted, errors, started):
            return False
        most = agent._most_of_tool(run.state, call)
        if started is not None or not most:
            return True
        self._reserved[call.id] += 1
        while self._reserved[call.id] < self._recorded.reserved[call.id]:
            self._reserved[call.id] += 1
            again = ToolReserved(
                turn=turn, call_id=call.id, reserved_usd=most, attempt_id=uuid.uuid4().hex
            )
            await run.append(again, hook_errors=errors)
        return True

    def _now_spent(self, place: int, wanted: Callable[[ToolSpent], bool]) -> list[ToolSpent]:
        """Takes the wanted amounts that the log holds before its compared event ``place``."""
        now = [(at, event) for at, event in self._unspent if at <= place and wanted(event)]
        self._unspent = [amount for amount in self._unspent if amount not in now]
        return [event for _, event in now]


class _Logged(ToolOutcome):
    """An outcome whose text is the log's."""


# How often a call lets the others go on before it ends out of turn: when today's agent runs them
# another way, what it waits for never comes.
_PATIENCE = 50
_CUT_OFF = ToolOutcome(output="", error=None, duration_ms=0.0, unknown=True)


async def _no_wait(*_: object) -> None:
    """In the place of ``Agent._back_off``: nobody is waiting at the other end."""


async def _no_answer() -> NoReturn:
    """A person who did not answer in time: the run paused, and the log says so."""
    raise HookTimeout("nobody answered when the run was recorded")


def _as_said(decided: ApprovalDecided) -> Approve | Deny:
    if decided.approved:
        return Approve(by=decided.by)
    return Deny(decided.note, retry=decided.retry, by=decided.by)


def _input_of(started: RunStarted) -> RunInput:
    """The input as the run was given it, with the parts that came from outside marked."""
    if not started.outside:
        return started.input
    parts: list[str | Outside] = []
    end = 0
    for span in started.outside:
        parts += [started.input[end : span.start]]
        parts += [Outside(started.input[span.start : span.end], span.source)]
        end = span.end
    return [*parts, started.input[end:]]


def _parent_of(
    started: RunStarted,
    budget: float | None = None,
    share: float | None = None,
    *,
    raised: bool | None = None,
) -> ToolContext | None:
    """The call that started the run, when an agent used as a tool made it. The run got a part
    of what was left of the other run's budget, and only its log says how much: at its start, or,
    with ``raised``, in the raise that comes next."""
    if started.parent_run_id is None or started.parent_call_id is None:
        return None
    if raised is None:
        budget, share = started.limits.budget_usd, started.share_usd
    return ToolContext(
        run_id=started.parent_run_id,
        call_id=started.parent_call_id,
        turn=1,
        idempotency_key=started.run_id,
        budget_left_usd=budget if share is None else share,
        _share=Share(0.0, share is not None, False, bool(raised)),
    )


class _AgentAsDescribed(Tool):
    """In the place of an agent used as a tool, which would read that agent's journal: it says
    and takes the same, and runs nothing."""

    def __init__(self, tool: AgentTool) -> None:
        super().__init__(
            name=tool.name,
            description=tool.description,
            parameters=tool.parameters,
            requires_approval=tool.requires_approval,
            side_effect=tool.side_effect,
            idempotent=tool.idempotent,
            key_valid_s=tool.key_valid_s,
            timeout_s=tool.timeout_s,
            max_output_chars=tool.max_output_chars,
            max_cost_usd=tool.max_cost_usd,
        )
        self._parse = tool.parse

    def parse(self, arguments: str) -> dict[str, Any]:
        return self._parse(arguments)


def _described(tool: Tool) -> Tool:
    return _AgentAsDescribed(tool) if isinstance(tool, AgentTool) else tool


def _refused(tool: Tool, call: ToolCall, ctx: ToolContext) -> ToolOutcome | None:
    """The result of a call whose arguments the tool, as it is today, does not take."""
    try:
        tool.parse(call.arguments)
    except Exception as exc:
        output, error, unknown = _failed(call.name, tool, exc, ctx)
        return ToolOutcome(output, error, 0.0, unknown)
    return None


def _rewrites_results(hook: Hooks) -> bool:
    return getattr(hook.on_tool_result, "__func__", None) is not Hooks.on_tool_result


def _the_stop(raised: BaseException) -> _Stop | None:
    """The replay's own way out of ``arun``, also when calls that ran together each raised one
    (a divergence says more than an end). None for anything else, which is a real error."""
    if not isinstance(raised, BaseExceptionGroup):
        return raised if isinstance(raised, _Stop) else None
    stops = [_the_stop(inner) for inner in raised.exceptions]
    if any(stop is None for stop in stops):
        return None
    return next((s for s in stops if isinstance(s, _Diverged)), stops[0])


def _the_refusal(raised: BaseException) -> ReplayError | None:
    """The refusal to replay that a call next to others raised."""
    inner = raised.exceptions if isinstance(raised, BaseExceptionGroup) else ()
    return next((exc for exc in inner if isinstance(exc, ReplayError)), None)


# ---- comparing and saying it -------------------------------------------------------------------


def _is_a_cancel(event: Event) -> bool:
    return isinstance(event, CancelRequested) or (
        isinstance(event, RunFinished) and event.stop_reason is StopReason.CANCELLED
    )


def _shape(event: Event, events: Sequence[Event]) -> dict[str, Any]:
    """What an event says, without what no two runs share. A key is random in each run, so it is
    compared as the call it belongs to."""
    ignored = _IGNORED.get(event.type, frozenset())
    shape = event.model_dump(mode="json", exclude=set(ignored))
    if isinstance(event, ModelRequested | CompactionRequested):
        shape["worst case"] = "unknown" if event.reserved_usd is None else "reserved"
    if isinstance(event, ToolStarted):
        shape["key of"] = _key_owner(event, events)
    return shape


def _key_owner(started: ToolStarted, events: Sequence[Event]) -> str | None:
    """The call whose idempotency key this start carries: its own, or that of its first copy."""
    first = events[0]
    if not isinstance(first, RunStarted):
        return None
    calls = (c for e in events if isinstance(e, ModelResponded) for c in e.message.tool_calls)
    return next(
        (
            call.id
            for call in calls
            if idempotency_key(first.run_id, call.id, first.nonce) == started.idempotency_key
        ),
        None,
    )


def _words(event: Event | None) -> str:
    """One step, for a person."""
    match event:
        case None:
            return "nothing more"
        case ModelRequested():
            return f"calls the model (turn {event.turn})"
        case ModelResponded():
            return f"the model replies (turn {event.turn})"
        case ToolStarted():
            return f"starts {event.name} ({event.call_id})"
        case ToolFinished():
            how = f" with the error {event.error}" if event.error is not None else ""
            return f"{event.name} ({event.call_id}) ends{how}"
        case ToolOutputStored():
            return f"keeps the long result of {event.name} ({event.call_id})"
        case ApprovalRequested():
            return f"asks a person about {_name(event.call)}"
        case ApprovalDecided():
            return f"a person {'approves' if event.approved else 'declines'} {event.call_id}"
        case OutcomeRequested():
            return f"asks a person what {_name(event.call)} did"
        case CompactionRequested():
            return f"asks for a summary of turns 1 to {event.through_turn}"
        case ContextCompacted():
            return f"a summary takes the place of turns 1 to {event.through_turn}"
        case CompactionFailed():
            return f"no summary came (turn {event.turn})"
        case AnswerRejected():
            return f"sends the answer of turn {event.turn} back"
        case StopRequested():
            return f"a hook stops the run: {event.stop_reason}"
        case LimitsRaised():
            return "the limits of the run are raised"
        case RunFinished():
            return f"the run ends: {event.stop_reason}"
        case _:
            return event.type


def _name(call: ToolCall) -> str:
    return f"{call.name} ({call.id})"


def _with_system(request: ModelRequest, system: str | None) -> ModelRequest:
    """``request`` with the system prompt the recorded run was started with."""
    rest = tuple(m for m in request.messages if not isinstance(m, SystemMessage))
    head = (SystemMessage(content=system),) if system else ()
    return request.model_copy(update={"messages": (*head, *rest)})


def _system_line(request: ModelRequest) -> str | None:
    if not isinstance(request.messages[0], SystemMessage):
        return None
    return lines_of(request)[0]


def blocking(work: Callable[[], Coroutine[Any, Any, T]], name: str) -> T:
    """``work`` run to its end from code that is not async."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(work())
    raise RuntimeError(
        f"{name}() was called inside a running event loop. Use `await a{name}(...)` instead."
    )


__all__ = ["Divergence", "Replay", "RequestChange", "areplay", "replay"]
