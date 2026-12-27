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

Nor does it run what it stands in for: a tool's code, a hook, the ``approve`` function and the
provider (its translation of the request into its server's JSON, its retries). A tool's text comes
from the log, as its hooks left it, cut at today's ``max_output_chars`` when that is less. Times,
random ids, costs and the wording of a run's final error are not compared; a call that had a worst
case reserved for it, and now has none, is.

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
from collections.abc import Callable, Coroutine, Iterable, Iterator, Sequence
from typing import Any, NoReturn, TypeVar

from .._copies import first_copies
from ..agent import (
    _STILL_RUNNING,
    CANCELLED_INSIDE,
    CUT_BY_LIMIT,
    CUT_BY_WINDOW,
    Agent,
    Hooks,
    _finished_from,
    _plausible,
)
from ..errors import ProviderError, ReplayError
from ..events import (
    ApprovalDecided,
    ApprovalRequested,
    CancelRequested,
    Event,
    ModelRequested,
    ModelResponded,
    OutcomeRequested,
    Record,
    RunFinished,
    RunStarted,
    ToolFinished,
    ToolOutputStored,
    ToolStarted,
)
from ..journal import MemoryJournal
from ..prompt import prefix_hash
from ..state import RunState, Turn
from ..testing import recorded_steps
from ..tools import (
    Tool,
    Toolbox,
    ToolContext,
    ToolOutcome,
    _failed,
    cap,
    idempotency_key,
)
from ..types import Frozen, ModelRequest, ModelResponse, StopReason, SystemMessage, ToolCall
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
    "offload_over_chars",
    "max_output_tokens",
    "temperature",
    "tool_choice",
    "reset_tool_choice",
    "parallel_tool_calls",
    "sequential_side_effects",
    "output_type",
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
    "on_event",
    "on_delta",
)
# The same for each parameter of ``Tool.__init__``: all of them only describe the tool.
TOOL_KEPT: tuple[str, ...] = (
    "name",
    "description",
    "parameters",
    "requires_approval",
    "side_effect",
    "idempotent",
    "timeout_s",
    "max_output_chars",
)
# The events a replay can bring about again, and compares. A test checks that every event of the
# log is in one of these two lists; a log with any other is refused.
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
        "run_finished",
    }
)
# Events that only say again what the others show. A replay skips them in both logs, so a log
# from before one existed still replays.
NOT_COMPARED: frozenset[str] = frozenset()

# What is never compared: times, random ids, what follows from today's prices, and texts of
# another library (pydantic words an answer that does not fit its own way in each version).
# ``run_started`` is compared apart, setting by setting, and requests by their bytes.
_IGNORED: dict[str, frozenset[str]] = {
    "run_started": frozenset(RunStarted.model_fields) - {"type", "input"},
    "model_requested": frozenset({"reserved_usd", "attempt_id"}),
    "model_responded": frozenset({"usage", "cost_usd", "latency_ms", "prefix_hash", "cache_safe"}),
    "tool_started": frozenset({"idempotency_key", "attempt_id"}),
    "tool_finished": frozenset({"duration_ms"}),
    "tool_output_stored": frozenset({"duration_ms"}),
    "run_finished": frozenset({"error"}),
}
# Results the loop itself writes for a call it did not run.
_NEVER_RAN = frozenset({CUT_BY_LIMIT, CUT_BY_WINDOW})
_BLOCKED = "Error (blocked): "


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
        agent, recording, player.requests, player.tape.events, note, was, tuple(player.unpriced)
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
            not_checked=tuple(self._not_checked()) if calls is not None else _BARE,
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
            if isinstance(event, together):
                group.append(event)
                continue
            ordered += sorted(group, key=lambda e: places[e.call_id])
            group = []
            if event is not None:
                ordered.append(event)
        return ordered

    def _notes(self, fingerprint: str, *, changed: bool) -> Iterator[str]:
        started, agent = self.recorded.started, self.agent
        was, now = started.limits.model_dump(), agent.limits.model_dump()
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
        limits = self.recorded.started.limits.stricter(self.agent.limits)
        if self.unpriced and limits.budget_usd is not None:
            calls = ", ".join(map(str, self.unpriced))
            yield (
                f"the budget at today's prices: what model call {calls} cost did not come from "
                "the old prices alone, so it counts as recorded"
            )


# The events of one call.
_OF_A_CALL = (ToolStarted, ToolFinished, ToolOutputStored)
# What only a golden case can tell: the settings of the requests, and those of ``Settings``.
_BARE = (
    "temperature, max_output_tokens, prices, metadata, sequential_side_effects, "
    "offload_over_chars, reset_tool_choice, a tool's timeout_s and max_output_chars, and the "
    "bytes of the messages: this log does not hold them (a golden case does)",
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
        # A log from before model calls were written down has replies and no requests.
        self.announced = any(isinstance(event, ModelRequested) for event in events)
        self.events = [event for event in events if self.compares(event)]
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
        return result.reported or result.output == CANCELLED_INSIDE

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
        starts = sum(isinstance(e, ToolStarted) and e.call_id == event.call_id for e in before)
        return 0 < self.state.attempts[event.call_id] <= starts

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
        """For each model call, the hash its reply holds; None for a call without a reply."""
        replies = iter(self.state.turns)
        return [
            next(replies).response.prefix_hash if isinstance(step, ModelResponse) else None
            for step in self.steps
        ]


def _refuse_what_cannot_be_replayed(run_id: str, events: Sequence[Event]) -> None:
    for event in events:
        if event.type not in COMPARED | NOT_COMPARED:
            raise ReplayError(f"run {run_id!r} holds {event.type}, which a replay does not know")
    asked = {event.call.id for event in events if isinstance(event, OutcomeRequested)}
    for event in events:
        if isinstance(event, ToolFinished) and event.call_id in asked and not event.reported:
            _no_replay(run_id, event.call_id, "its thread outlived its timeout, then ended")
        if isinstance(event, OutcomeRequested) and event.note is not None:
            if event.note == _STILL_RUNNING or event.note.startswith("its thread ended"):
                _no_replay(run_id, event.call.id, "its thread outlived its timeout")
            if event.note.startswith("a hook blocked running it again"):
                _no_replay(run_id, event.call.id, "a hook blocked its second attempt")


def _new_drives(events: Sequence[Event]) -> list[int]:
    """The places in a log where a new step may be another process's: before a person is asked
    what a call did, and before a call starts again that started since the last such place."""
    places: list[int] = []
    started: set[str] = set()
    for place, event in enumerate(events):
        again = isinstance(event, ToolStarted) and event.call_id in started
        if again or isinstance(event, OutcomeRequested):
            places.append(place)
            started = set()
        if isinstance(event, ToolStarted):
            started.add(event.call_id)
    return places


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
            if event.error == "blocked" and event.output.startswith(_BLOCKED) and not ran:
                blocked.add(event.call_id)
            elif event.error != "denied" and event.output not in _NEVER_RAN:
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

    def __init__(self, recorded: _Recording, cancel: asyncio.Event) -> None:
        super().__init__()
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
        if cancelled:
            self._cancel.set()
        if isinstance(event, ModelRequested):
            return  # let through: what it holds is worth comparing even if no reply came
        if cancelled or recorded.new_drive_at(len(self.events)):
            # The next step reads only the log and the cancel, so it is the same one in
            # whichever process it runs. Going on in a new one also leaves behind what was
            # still running next to it when the recorded process died.
            raise _Cut
        if not after and not recorded.finished:
            raise _End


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
        self.tape = _Tape(recorded, self._cancel)
        self.requests: list[ModelRequest] = []
        self.unpriced: list[int] = []
        self._agent = self._stand_in(agent)

    def _stand_in(self, agent: Agent) -> Agent:
        """The agent with everything that reaches outside replaced (``REPLACED``). A copy: its
        settings are fixed, so they are set past ``Agent.__setattr__``."""
        tools = copy.copy(agent.toolbox)
        object.__setattr__(tools, "run", self._run_tool)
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
        }.items():
            object.__setattr__(twin, name, value)
        return twin

    async def run(self) -> str | None:
        """Play the run to its end, pauses and restarts included. Returns what the loop asked
        for that the log has no answer to, if it did."""
        recorded, said = self._recorded, dict[str, dict[str, Any]]()
        while True:
            done = len(self.tape.events)
            try:
                await self._agent.arun(
                    recorded.started.input if not done else None,
                    run_id=recorded.run_id,
                    cancel=self._cancel,
                    **said,
                )
            except BaseException as raised:
                stop = _the_stop(raised)
                if stop is None:
                    raise
                if not isinstance(stop, _Cut):
                    return str(stop) or None
            else:
                now = len(self.tape.events)
                if now == done or now >= len(recorded.events) or self._off_the_recording():
                    return None
            said = self._what_was_said_next()

    def _off_the_recording(self) -> bool:
        """The last thing done is not what the log holds there: nothing in it answers this."""
        place = len(self.tape.events) - 1
        return self.tape.events[place].type != self._recorded.events[place].type

    def _what_was_said_next(self) -> dict[str, dict[str, Any]]:
        """What a person told the paused run: the decisions and reports the log holds next."""
        approvals: dict[str, bool] = {}
        outcomes: dict[str, str] = {}
        for event in self._recorded.events[len(self.tape.events) :]:
            if isinstance(event, ApprovalDecided) and not outcomes:
                approvals[event.call_id] = event.approved
            elif isinstance(event, ToolFinished) and event.reported:
                outcomes[event.call_id] = event.output
            else:
                break
        return {"approvals": approvals, "outcomes": outcomes}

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

    def _approve(self, call: ToolCall, ctx: ToolContext) -> bool:
        decided = self._recorded.state.decisions.get(call.id)
        if decided is None:
            raise _Diverged(f"asks a person about {_name(call)}")
        return decided

    def before_tool(self, call: ToolCall, ctx: ToolContext) -> str | None:
        if call.id not in self._recorded.blocked:
            return None
        return self._recorded.results[call.id].output.removeprefix(_BLOCKED)

    # ---- the tools

    async def _run_tool(self, call: ToolCall, ctx: ToolContext) -> ToolOutcome:
        """In the place of ``Toolbox.run``: what the call gave when the run was recorded."""
        tool = self._tools.get(call.name)
        if tool is None:  # today's agent has no such tool: its own error, and nothing runs
            return await self._answer_of_the_loop(self._tools, call, ctx)
        if self._recorded.cut_off(call, ctx.attempt, len(self.tape.events)):
            return _CUT_OFF
        result = self._recorded.result(call)
        refused = _refused(tool, call)
        if refused is not None and (result is None or result.error != "bad_arguments"):
            return refused
        if result is None or self._recorded.never_ran(call) or result.error == "unknown_tool":
            raise _Diverged(f"runs {_name(call)}, which did not run")
        return self._as_it_ended(tool, call, result)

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

    async def _shown(self, call: ToolCall, outcome: ToolOutcome, ctx: ToolContext) -> str:
        """In the place of ``Agent._shown``, which redacts a text and shows it to the hooks: a
        text from the log has been through both."""
        if not isinstance(outcome, _Logged):
            return await Agent._shown(self._agent, call, outcome, ctx)
        if self._agent._offload_over(call, outcome) is None:
            return outcome.output
        return outcome.full_output or outcome.output


class _Logged(ToolOutcome):
    """An outcome whose text is the log's."""


_CUT_OFF = ToolOutcome(output="", error=None, duration_ms=0.0, unknown=True)


async def _no_wait(*_: object) -> None:
    """In the place of ``Agent._back_off``: nobody is waiting at the other end."""


def _refused(tool: Tool, call: ToolCall) -> ToolOutcome | None:
    """The result of a call whose arguments the tool, as it is today, does not take."""
    try:
        tool.parse(call.arguments)
    except Exception as exc:
        output, error, unknown = _failed(call.name, tool, exc)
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
    if isinstance(event, ModelRequested):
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
