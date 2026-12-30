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
tool's check (``verify``), an agent run as a tool (it has a log of its own to replay), and the
provider (its translation of the request into its server's JSON, its retries). A tool's text comes
from the log, as its hooks left it, cut at today's ``max_output_chars`` when that is less. Times,
random ids, costs and the wording of a run's final error are not compared; a call that had a worst
case reserved for it, and now has none, is. Nor is what a person was told about a call that was
cut off: its failure and its check's words are not all in the log.

A run that its process left, by a crash or a pause, is replayed one ``arun`` after another. The log
says where another one went on (``run_resumed``), so what each did, and which calls it never came
to, is what the log holds between two such places. Three things the log does not say, and there a
run can be called changed when nothing did: where a crash was, in a log from before that event
existed; when a read without ``max_cost_usd`` reports a cost beside other calls and it ends the
budget, whether the read had begun by then or a hook had spent it; and, with
``sequential_side_effects=False``, how far each of the calls side by side had come when the budget,
a cancel, a hook's stop or a crash ended the others.

A bare log does not hold the requests, only the system prompt and one hash for the prompt, the
tools and the reply settings of each call. So a replay of a bare log can say that the tools
changed, not which one, and cannot see a change of ``temperature`` or of ``prices``. A changed
``max_cost_usd`` is a note, by what the calls of that tool had set aside before they ran, and a
difference when other calls would run because of it. A golden case (``Golden``) keeps the requests'
bytes and the agent's other settings next to the log, and says all of it: a new price is then
charged for the recorded tokens, so a budget that would now stop the run does stop it.
"""

from __future__ import annotations

import asyncio
import copy
import dataclasses
import functools
import itertools
from collections import Counter
from collections.abc import Callable, Coroutine, Iterable, Iterator, Sequence
from typing import Any, NamedTuple, NoReturn, TypeVar

from .._controls import HookTimeout
from .._copies import first_copies
from .._shares import NOTHING, Share
from .._subagent import AgentTool, _cancelled
from ..agent import (
    _CALLED_ANOTHER,
    _MAX_COUNT,
    _OLD_COPY,
    _STILL_RUNNING,
    CANCELLED_INSIDE,
    CUT_BY_LIMIT,
    CUT_BY_WINDOW,
    IDEMPOTENT_ATTEMPTS,
    Agent,
    AwaitOutcome,
    CallModel,
    Hooks,
    RunTools,
    SendBack,
    _finished_from,
    _plausible,
    _Run,
    _RunUnusable,
)
from ..errors import LogError, ProviderError, ReplayError
from ..events import (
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
from ..guard import Outside, RunInput
from ..journal import MemoryJournal
from ..prompt import prefix_hash
from ..state import RunState, Turn
from ..testing import recorded_answers, recorded_steps
from ..tools import (
    ChildWaits,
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
    "acts_last",
    "key_valid_s",
    "timeout_s",
    "max_output_chars",
    "max_cost_usd",
)
TOOL_REPLACED: tuple[str, ...] = ("verify",)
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
        "stop_requested",
        "answer_rejected",
        "limits_raised",
        "children_waiting",
        "compaction_requested",
        "context_compacted",
        "compaction_failed",
        "run_finished",
    }
)
# Events that only say again what the others show. A replay skips them in both logs, so a log
# from before one existed still replays.
# (What a call spent beside its result is given back all the same: a budget counts it.
# ``tool_reserved`` follows from the tool's own ``max_cost_usd``, so today's loop writes its own,
# and ``Played._notes`` says when that is another amount. ``cancel_requested`` is written the moment
# the cancel comes, whatever is at work then, so where it is means nothing. Whether today's loop writes
# it too is looked at: see ``_Player._told_to_stop`` and ``_Tape.append``.)
NOT_COMPARED: frozenset[str] = frozenset(
    {
        "cancel_requested",
        "run_paused",
        "run_picked_up",
        "run_resumed",
        "tool_reserved",
        "tool_spent",
    }
)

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
_SHOWN_RUNS = 3  # runs of an agent below, named in one line
# How the loop begins a question to a person, or a part of one (``outcome_requested.note``).
_OLD_KEY = "its idempotency key was first used"
_DISPUTED = "the tool returned, but its check says"
_LEADS_NOWHERE = "internal error: "  # how it ends a run whose next step leads nowhere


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
    outlived its timeout inside its process, a restart that a hook blocked), and ``LogError`` for
    one that no run could have written.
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

    def _agents_that_ran(self) -> dict[str, list[str]]:
        """The runs of other agents that the run started, by the name of today's tool."""
        state, found = self.recorded.state, dict[str, list[str]]()
        started = self.recorded.started
        for turn in state.turns:
            for call in turn.calls:
                key = idempotency_key(started.run_id, call.id, started.nonce)
                ran = key in state.child_costs  # stored before the run waits, and with a result
                if ran and isinstance(self.agent.toolbox.get(call.name), AgentTool):
                    found.setdefault(call.name, []).append(key)
        return found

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
        if self.note is None:
            return None
        return Divergence(
            step=len(recorded) + 1,
            after_calls=sum(isinstance(event, ModelResponded) for event in recorded),
            recorded=_words(None),
            now=hidden(self.note),
        )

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
        if new is not None and _lost_its_place(new):
            return _words(old), _LOST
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
        else:
            for tool, most in self.recorded.other_mosts(agent.toolbox):
                yield f"tools[{tool.name!r}].max_cost_usd was {most} and is {tool.max_cost_usd}"
        if not changed and fingerprint != agent.fingerprint:
            yield (
                "the agent's fingerprint changed in a way this run does not show (a tool's flag, "
                "the taint gate): runs that are open now cannot go on with this agent"
            )

    def _not_checked(self) -> Iterator[str]:
        """What even a golden case cannot tell of this change."""
        for name, runs in self._agents_that_ran().items():
            more = f" and {len(runs) - _SHOWN_RUNS} more" if len(runs) > _SHOWN_RUNS else ""
            yield (
                f"what the agent behind {name!r} does today: its answers are the recorded ones. "
                f"Replay its own runs too: {', '.join(runs[:_SHOWN_RUNS])}{more}"
            )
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
    "tool's timeout_s, key_valid_s, max_output_chars and acts_last, the max_cost_usd of a tool "
    "that this run never called, and the bytes of the messages: this log does not hold them (a "
    "golden case does)",
)


class _Place(NamedTuple):
    """A place in a log: how many records are before it, and how many of those are compared."""

    records: int
    compared: int


class _Drive(NamedTuple):
    """What one ``arun`` did: the records between two places."""

    start: _Place
    end: _Place
    died: bool  # nothing says that it came to an end: its process may have died there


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
        # What calls spent beside their results.
        self.spent: list[tuple[_Place, ToolSpent]] = []
        # Where each read-only call set aside what it can cost, once each time it started.
        self.reserved: dict[str, list[_Place]] = {}
        self.drives: list[_Drive] = []
        self.cancelled_from: set[int] = set()  # see look_for_cancels
        # Where the log holds a cancel, and where what was decided on after it begins at the latest:
        # the step that was at work when it came goes on to its end.
        self.cancel: tuple[_Place, int] | None = None
        cancelled_at: _Place | None = None
        # The calls that an earlier drive had started, and that no run of an agent waits for.
        started, cut_off = set[str](), set[str]()
        self._next_start = _Place(0, 0)
        for at, event in enumerate(events):
            place = _Place(at, len(self.events))
            begins = _begins_a_drive(event, events[at - 1] if at else None)
            if begins:
                self._end_drive(place, died=not isinstance(events[at - 1], RunPaused | RunFinished))
                cut_off |= started
            if isinstance(event, ToolStarted):
                started.add(event.call_id)
                cut_off.discard(event.call_id)
            elif isinstance(event, ChildrenWaiting):  # it goes on with these without a new start
                started -= (waits := {child.call_id for child in event.children})
                cut_off -= waits
            elif isinstance(event, CancelRequested):
                cancelled_at = place
            new = begins or _is_a_new_step(event, cut_off)
            if new and cancelled_at is not None and self.cancel is None:
                self.cancel = cancelled_at, place.compared
            if isinstance(event, ToolReserved):
                self.reserved.setdefault(event.call_id, []).append(place)
            if self.compares(event):
                self.events.append(event)
            elif isinstance(event, ToolSpent):
                self.spent.append((place, event))
        self._end_drive(
            _Place(len(events), len(self.events)),
            died=not isinstance(events[-1], RunPaused | RunFinished),
        )
        self.results = {
            call_id: result for turn in self.state.turns for call_id, result in turn.results.items()
        }
        self.stored = {
            call_id: text for turn in self.state.turns for call_id, text in turn.stored.items()
        }
        self.started_calls = self.state.started_calls
        self.blocked = _blocked_by_a_hook(events)

    def _end_drive(self, end: _Place, *, died: bool) -> None:
        """A drive ends at ``end``. One that did nothing which a replay has to do is left out."""
        start = self._next_start
        self._next_start = end
        drive = _Drive(start, end, died)
        if end.compared > start.compared or self.set_aside_in(drive):
            self.drives.append(drive)

    def reserved_in(self, drive: _Drive, call_id: str) -> _Place | None:
        """Where a read-only call that says what it can cost started in a drive."""
        starts = self.reserved.get(call_id, ())
        return next((at for at in starts if drive.start <= at < drive.end), None)

    def set_aside_in(self, drive: _Drive) -> set[str]:
        """The read-only calls that set aside what they can cost in a drive. It counts as spent when
        the process dies in such a call."""
        return {call_id for call_id in self.reserved if self.reserved_in(drive, call_id)}

    def look_for_cancels(self, agent: Agent) -> None:
        """Find the steps before which the run was told to stop. One is where a cancel ended it: before
        the ends of agents that only read, when those come right before that. It ended them, or found
        them over (``Agent._end_agents``). So until then the calls that run them have no end.

        A cancel in the log is read by the first step after the one at work, which first looks how
        agents that act have ended, in the order of their calls (``Agent._await_outcome``). They can
        also have ended just before: the log does not say, and the replay is then the same."""
        if self.cancel is not None:
            came, at = self.cancel
            while at > came.compared and self._looks_there(agent, self.events[at - 1 : at + 1]):
                at -= 1
            self.cancel = came, at
            self.cancelled_from.add(at)
        ends = 0
        for place, event in enumerate(self.events):
            tool = agent.toolbox.get(event.name) if isinstance(event, ToolFinished) else None
            if isinstance(tool, AgentTool) and not tool.side_effect:
                ends += 1
                continue
            if isinstance(event, RunFinished) and event.stop_reason is StopReason.CANCELLED:
                self.cancelled_from.add(place - ends)
            ends = 0

    def _looks_there(self, agent: Agent, events: Sequence[Event]) -> bool:
        """Whether the first of ``events`` can be a look at an agent that acts, before the second."""
        ended, then = events[0], events[1] if len(events) > 1 else None
        if not isinstance(ended, ToolFinished):
            return False
        tool = agent.toolbox.get(ended.name)
        if not isinstance(tool, AgentTool) or not tool.side_effect:
            return False
        calls = [call.id for call in self.state.turns[ended.turn - 1].calls]
        after = _call_of(then) if isinstance(then, ToolFinished | OutcomeRequested) else None
        return after not in calls or calls.index(ended.call_id) < calls.index(after)

    def result(self, call: ToolCall) -> ToolFinished | None:
        """How the call ended. A crash can fall between a stored output and its result: the
        tool returned, so that is a result too."""
        found, stored = self.results.get(call.id), self.stored.get(call.id)
        return _finished_from(stored) if found is None and stored is not None else found

    def most_of_tools(self) -> list[tuple[str, float | None]]:
        """The most that a call of each tool could cost (``max_cost_usd``), by what its calls set
        aside before they ran. None: nothing. Only of the tools that ran."""
        found: dict[tuple[str, float | None], None] = {}
        names = {call.id: call.name for turn in self.state.turns for call in turn.calls}
        for event in self.state.events:
            if isinstance(event, ToolReserved | ToolStarted):
                found[names[event.call_id], event.reserved_usd] = None
            elif isinstance(event, ToolFinished) and self._ran_unbounded(event):
                found[event.name, None] = None
        return list(found)

    def other_mosts(self, toolbox: Toolbox) -> list[tuple[Tool, float | None]]:
        """The tools whose ``max_cost_usd`` is not what the log shows today, and what it was."""
        found = [(toolbox.get(name), most) for name, most in self.most_of_tools()]
        return [(t, most) for t, most in found if t and (t.max_cost_usd or None) != most]

    def _ran_unbounded(self, result: ToolFinished) -> bool:
        """Whether a read-only call ran, and had set nothing aside."""
        call = self.state.turns[result.turn - 1].call(result.call_id)
        return (
            call is not None
            and call.id not in self.reserved
            and call.id not in self.started_calls
            and result.error not in ("unknown_tool", "denied")
            and not self.never_ran(call)
        )

    def never_ran(self, call: ToolCall) -> bool:
        """Whether the loop itself wrote the call's result, for a call it did not run. A tool
        may give a result of these kinds too (an MCP server's that is no longer allowed says
        "blocked"), and then it ran."""
        result = self.result(call)
        return result is not None and (
            call.id in self.blocked
            or self.state.decisions.get(call.id) is False
            or result.output in _NEVER_RAN
            or result.repeats is not None  # held back after a summary (_repeats.py)
        )

    def next_place(self, call_id: str, done: Sequence[Event], drive: _Drive) -> int | None:
        """Where the log says next, of what this drive did, something about a call: that it starts,
        ends or waits, or that a person is asked what it did. ``done``: what the replay has written so
        far. Counted by the call's own records, since calls next to each other end in another order
        here."""
        behind = sum(_is_about(event, call_id) for event in done)
        places = (at for at, event in enumerate(self.events) if _is_about(event, call_id))
        place = next(itertools.islice(places, behind, None), None)
        return None if place is None or place >= drive.end.compared else place

    def waits_for(self, place: int | None, done: Sequence[Event]) -> bool:
        """Whether a call still has to end that ended in the log before ``place``. It may still wait
        for a free place."""
        if place is None:
            return False
        before, now = (
            Counter(_call_of(event) for event in events if isinstance(event, _ENDS_A_CALL))
            for events in (self.events[:place], done)
        )
        return any(now[call_id] < count for call_id, count in before.items())

    def compares(self, event: Event) -> bool:
        if isinstance(event, ModelRequested) and not self.announced:
            return False
        return event.type not in NOT_COMPARED

    @property
    def finished(self) -> bool:
        return self.state.finished is not None

    @property
    def cancelled(self) -> bool:
        ended = self.state.finished
        return self.state.cancel_requested or (
            ended is not None and ended.stop_reason is StopReason.CANCELLED
        )

    def prefix_hashes(self) -> list[str | None]:
        """For each model call, the hash its reply holds; None for a call without a reply, and
        for one that asked for a summary."""
        return [
            answer.prefix_hash if isinstance(answer, ModelResponded) else None
            for answer in self._answers
        ]


def _refuse_what_cannot_be_replayed(run_id: str, events: Sequence[Event]) -> None:
    for event in events:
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


def _begins_a_drive(event: Event, before: Event | None) -> bool:
    """Whether another ``arun`` than the one that wrote ``before`` wrote this. The log says so
    (``RunResumed``), and it shows where one was given something: raised limits, or what a person
    said. (A raise, decisions and reports that one ``arun`` was given together are one place.)"""
    if before is None:
        return False
    if isinstance(event, RunResumed | RunPickedUp | LimitsRaised):
        return True
    return isinstance(before, RunPaused)


def _is_a_new_step(event: Event, cut_off: set[str]) -> bool:
    """Whether what ``event`` says was decided on, after a cancel, and is not how the step ended that
    was at work when it came. ``cut_off``: the calls that an earlier ``arun`` had started, and that
    would have started again."""
    if isinstance(event, ToolFinished | ToolOutputStored):  # looked up, or the check said it
        return event.call_id in cut_off or _is_settled(event)
    return isinstance(event, OutcomeRequested | RunFinished) and not _is_disputed(event)


def _is_about(event: Event, call_id: str) -> bool:
    if isinstance(event, ChildrenWaiting):
        return _wait_of(event, call_id) is not None
    return isinstance(event, (*_OF_A_CALL, OutcomeRequested)) and _call_of(event) == call_id


def _wait_of(event: Event | None, call_id: str) -> WaitingChild | None:
    """The agent that ``call_id`` waits for, when that is what the event says."""
    children = event.children if isinstance(event, ChildrenWaiting) else ()
    return next((child for child in children if child.call_id == call_id), None)


def _waits_so(ours: WaitingChild | None, recorded: WaitingChild) -> bool:
    """Whether an agent waits in the replay as the log says. Its run has another id here."""
    return ours is not None and ours == recorded.model_copy(update={"run_id": ours.run_id})


def _call_of(event: Any) -> str:
    """The id of the call that an event of one is about."""
    return event.call.id if isinstance(event, OutcomeRequested) else event.call_id


def _has_started(call_id: str, events: Iterable[Event]) -> bool:
    return any(isinstance(event, ToolStarted) and event.call_id == call_id for event in events)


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
        elif isinstance(event, ToolReserved | ToolStarted | ToolOutputStored):
            ran = True
        elif isinstance(event, ToolFinished):
            if event.error == "denied" or event.output in _NEVER_RAN or event.repeats is not None:
                continue
            by_a_hook = event.error == "blocked" and event.output.startswith(_BLOCKED)
            if by_a_hook and not ran and not event.cost_usd:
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
    """The recorded ``arun`` ended here, or was told to stop: the replay goes on in a new one."""


class _End(_Stop):
    """The log holds nothing more."""


class _Diverged(_Stop):
    """The loop asks for something that did not happen when the run was recorded."""


class _Tape(MemoryJournal):
    """The replay's own journal. After each record it looks at what the recording holds next: a
    cancel that came there comes again, and where an open log ends, so does the replay."""

    def __init__(self, recorded: _Recording, cancel: asyncio.Event) -> None:
        super().__init__()
        self.drive = recorded.drives[0]
        self._to_set_aside: set[str] = set()
        self.lost = False  # a result that this arun wrote is not in the log
        self._stored = 0  # so the replay's own log has fewer records than the arun thinks
        self.told = False  # the replay's own log says that the run was told to stop
        self.waits_next: Callable[[], bool] = lambda: False  # see _Player._waits_next
        self._recorded = recorded
        self._cancel = cancel
        self.events: list[Event] = []
        self.spent: list[ToolSpent] = []

    def begin(self, drive: _Drive, to_set_aside: set[str]) -> None:
        self.drive, self._to_set_aside = drive, to_set_aside
        if self.told:
            self._cancel.clear()  # whoever goes on with the run has nothing but its log
        elif drive.start.compared in self._recorded.cancelled_from and not self._comes_later():
            self._cancel.set()

    @property
    def drive_is_over(self) -> bool:
        """Whether all is done that the recorded drive did."""
        return len(self.events) >= self.drive.end.compared and not self._to_set_aside

    def left_of_the_step(self) -> list[Event] | None:
        """What the log still holds of the step that was at work when the cancel came. None: that is
        not now, or the replay's own log says already that it came."""
        if self.told or self._recorded.cancel is None:
            return None
        came, at = self._recorded.cancel
        now = self.drive.start <= came < self.drive.end and len(self.events) <= at
        return self._recorded.events[len(self.events) : at] if now else None

    def _comes_later(self) -> bool:
        """Whether the cancel comes while the next step waits for something, and not before it. The
        log is the same."""
        return bool(self.events) and self.left_of_the_step() == [] and self.waits_next()

    async def append(self, run_id: str, record: Record) -> None:
        event, recorded = record.event, self._recorded
        reads_it = recorded.cancel is not None and recorded.cancel[1] == len(self.events)
        if isinstance(event, OutcomeRequested) and reads_it and not self.told:
            raise _Diverged(_NOT_TOLD)  # whoever goes on once a person answered has only the log
        if isinstance(event, RunPaused) and self.told:  # the replay ends before one of the log
            raise _Diverged("pauses, though it was told to stop")
        if isinstance(event, ToolFinished) and self.never_does(event.call_id, event.turn):
            self.lost = True  # it had not come that far
            return
        if self.lost and isinstance(event, ModelRequested | CompactionRequested):
            raise _Cut  # nor did it ask the model with a call still open
        await super().append(run_id, record.model_copy(update={"seq": self._stored}))
        self._stored += 1
        if isinstance(event, ToolSpent):
            self.spent.append(event)
        if isinstance(event, ToolReserved):
            self._to_set_aside.discard(event.call_id)
        self.told = self.told or isinstance(event, CancelRequested)
        if not recorded.compares(event):
            return
        self.events.append(event)
        if self.left_of_the_step() == [] and (isinstance(event, ToolStarted) or self.waits_next()):
            return  # let through: the cancel came while that was at work (_Player._told_to_stop)
        after = recorded.events[len(self.events) : self.drive.end.compared]
        cancelled = bool(after) and len(self.events) in recorded.cancelled_from and not self.told
        if cancelled:
            self._cancel.set()
        if isinstance(event, ModelRequested | CompactionRequested):
            return  # let through: what it holds is worth comparing even if no reply came
        if cancelled or self.drive_is_over:
            # The next step reads only the log and the cancel, so it is the same one in
            # whichever process it runs. Going on in a new one also leaves behind what was
            # still running next to it when the recorded process died.
            raise _Cut

    def sets_aside(self, place: int | None) -> bool:
        """Whether a paid read still has to set its most aside that did so in the log before
        ``place``: a call that gets the free place of the one that ends there counts it."""
        began = (self._recorded.reserved_in(self.drive, call_id) for call_id in self._to_set_aside)
        return place is not None and any(at and at.compared <= place for at in began)

    def next_place(self, call_id: str) -> int | None:
        """Where the log says next, of this drive, something about a call. None: nothing more."""
        return self._recorded.next_place(call_id, self.events, self.drive)

    def next_of(self, call_id: str) -> Event | None:
        place = self.next_place(call_id)
        return None if place is None else self._recorded.events[place]

    def never_does(self, call_id: str, turn: int) -> bool:
        """Whether this drive did nothing more about a call that had its turn, as its process died.
        A call that made the run ask a person first is not in the log either. But where calls that
        act side by side with this one did start, it did not ask: they come after the answers."""
        if self.next_place(call_id) is not None:
            return False
        did = self._recorded.events[self.drive.start.compared : self.drive.end.compared]
        beside = any(isinstance(event, ToolStarted) and event.turn == turn for event in did)
        return self.drive.died or beside

    def found_no_place(self, call_id: str, turn: int) -> bool:
        """Whether the log has nothing more of a call, and calls beside it still end there. It waited
        for a free place, and when it got one the run was over: its budget was spent, say. The
        log does not tell when each of the others spent what, and need not."""
        if self.drive.died or self.next_place(call_id) is not None:
            return False
        to_come = self._recorded.events[len(self.events) : self.drive.end.compared]
        return any(isinstance(event, _ENDS_A_CALL) and event.turn == turn for event in to_come)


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
        # Of these the log no longer says which calls fit beside the others.
        self._fits_anew = {tool.name for tool, _ in recorded.other_mosts(agent.toolbox)}
        if was is not None and was.max_parallel_tools != agent.max_parallel_tools:
            self._fits_anew.update(tool.name for tool in agent.toolbox.tools())
        self.tape = _Tape(recorded, self._cancel)
        self.tape.waits_next = self._waits_next
        self.requests: list[ModelRequest] = []
        self.unpriced: list[int] = []
        self.counted = False
        self._unspent = self._not_stored()
        self._set_aside: set[str] = set()  # the paid reads that started in this drive
        self._came_back: dict[str, WaitingChild] = {}  # the agents that ran in it and wait
        self._asked: dict[str, str] = {}  # the first agent that a call waited for, by the log
        self._asked_hooks = False  # since costs were last stored
        if agent._can_count:  # only then is the replay a provider that can count, too
            self.count_tokens = self._fits_as_then
        recorded.look_for_cancels(agent)
        self._agent = self._stand_in(agent)

    def _stand_in(self, agent: Agent) -> Agent:
        """The agent with everything that reaches outside replaced (``REPLACED``). A copy: its
        settings are fixed, so they are set past ``Agent.__setattr__``."""
        tools = copy.copy(agent.toolbox)
        for name, value in {
            "run": self._run_tool,
            "verify": self._verdict,
            "_tools": {
                tool.name: _AgentOfTheLog(tool) if isinstance(tool, AgentTool) else tool
                for tool in tools.tools()
            },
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
            "_back_off": self._back_off,
            "_toolbox_for": self._toolbox_for,
            "_shown": self._shown,
            "_look": self._look,
            "_note_open_agents": self._note_open_agents,
            "_stays_open": self._stays_open,
            "_leave_agent": _no_wait,  # what it counted is in the log
            "_put_off_again": _no_wait,  # it writes to the agent's own log
            "_key_too_old": self._key_too_old,
            "_starts_over": self._starts_over,
            "_still_waits": _no_wait,  # the log says when it went on
            "_count_starts": self._count_starts,
            "_send_back": self._send_back,
            "_store_late_costs": self._store_late_costs,
            "_announce": self._announce,
            "_until_set": lambda _: self._cancel.wait(),  # it is the replay's own: no need to look
        }.items():
            object.__setattr__(twin, name, value)
        return twin

    async def run(self) -> str | None:
        """Play the run to its end, pauses and restarts included. Returns what the loop asked
        for that the log has no answer to, if it did."""
        recorded, said = self._recorded, dict[str, Any]()
        drives = list(recorded.drives)
        self._begin(drives.pop(0))
        while True:
            done = len(self.tape.events)
            while self.tape.drive_is_over:
                if not drives:
                    return None
                self._begin(drives.pop(0))
            self.tape.lost = False
            self._unspent = self._not_stored()
            try:
                result = await self._agent.arun(
                    _input_of(recorded.started) if not done else None,
                    run_id=recorded.run_id,
                    cancel=self._cancel,
                    parent=self._parent(done),
                    **said,
                )
            except BaseException as raised:
                stop = _the_stop(raised)
                if isinstance(raised, ValueError) and any(said.values()):
                    return f"what the run was told next does not fit it: {raised}"
                if stop is None:
                    refused = _the_refusal(raised)
                    if refused is not None:
                        raise refused from None
                    if _breaks_the_log(raised):
                        return _LOST
                    raise
                if not isinstance(stop, _Cut):
                    return str(stop) or None
                if not self._ended_as_recorded():
                    return "goes no further: a call that the log holds next is not made"
            else:
                if self.tape.told and not (result.finished or self.tape.drive_is_over):
                    return "leaves the run open, though it was told to stop"
                if len(self.tape.events) == done:
                    return None
            said = self._what_was_said_next()

    def _begin(self, drive: _Drive) -> None:
        bounded = {
            call.id
            for turn in self._recorded.state.turns
            for call in turn.calls
            if getattr(self._tools.get(call.name), "max_cost_usd", None)
        }
        self.tape.begin(drive, self._recorded.set_aside_in(drive) & bounded)
        self._set_aside.clear()
        self._came_back.clear()

    def _ended_as_recorded(self) -> bool:
        """Whether the replay stopped where the log has a place for it: at the end of a drive, for a
        cancel, or in a model call without a reply."""
        return (
            self.tape.drive_is_over
            or len(self.tape.events) in self._recorded.cancelled_from
            or isinstance(self.tape.events[-1], ModelRequested | CompactionRequested)
        )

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
            elif isinstance(event, ApprovalDecided) and event.call_id in asked:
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
        return next(iter(self._recorded.events[len(self.tape.events) :]), None)

    # ---- a cancel

    async def _told_to_stop(self, *, call: ToolCall | None = None, answers: int = 1) -> None:
        """The cancel of the log comes again while the same step is at work: before the last thing that
        this step waits for. All that the log shows has started by then, so what starts after it, and a
        loop that does not write the cancel down, are differences. ``answers``: how many records what
        the step waits for leads to, for all but a ``call``.

        A cancel that came where the step waited for nothing comes before the next step
        (``_Tape.append``), and then only an ``outcome_requested`` tells whether it was written."""
        left = self.tape.left_of_the_step()
        if left is None:
            return
        if len(left) > answers if call is None else not self._ends_with(call, left):
            return
        self._cancel.set()
        await self._let_the_others_end(lambda: not self.tape.told)
        if not self.tape.told:
            raise _Diverged(_NOT_TOLD)

    def _ends_with(self, call: ToolCall, left: Sequence[Event]) -> bool:
        """Whether the log holds all of ``left`` once ``call`` has ended, though no other call starts
        any more: its result, and then which agents wait. Each of the others has come back by then, or
        waits as it did before. More than that comes of a later step."""
        waits = left[-1] if left and isinstance(left[-1], ChildrenWaiting) else None
        ends = left if waits is None else left[:-1]
        if not all(
            isinstance(e, ToolFinished | ToolOutputStored) and e.call_id == call.id for e in ends
        ):
            return False
        if waits is None:
            return True
        known = self._came_back, self._state().child_waits
        return all(
            any(_waits_so(waiting.get(child.call_id), child) for waiting in known)
            for child in waits.children
        )

    def _waits_next(self, *, again: ToolCall | None = None) -> bool:
        """Whether the next step waits for something that no log says: for the provider to count a
        request, for a tool's check, or to start the call ``again``. A run that knows of the cancel
        asks about all its cut-off calls, in order: so a check counts only when the log says next what it
        found."""
        state = self._state()
        action = self._agent._decide(state, cancelled=False)
        if isinstance(action, AwaitOutcome):
            first = action.calls[0]
            checks = self._tools.verifier(first.name) is not None
            was_next = self.tape.next_place(first.id) == len(self.tape.events)
            return checks and was_next and first.id not in state.outcome_requests
        if isinstance(action, RunTools):
            return again in action.calls
        return isinstance(action, CallModel) and action.count

    # ---- the model

    async def complete(self, request: ModelRequest) -> ModelResponse:
        self.requests.append(request)
        if not self._steps:
            raise _Diverged(f"calls the model again (model call {len(self.requests)})")
        step = self._steps.pop(0)
        await self._told_to_stop()
        if step is None:
            raise _Cut if len(self.tape.events) < len(self._recorded.events) else _End
        if isinstance(step, ProviderError):
            raise step
        return self._at_todays_prices(step)

    async def _fits_as_then(self, request: ModelRequest) -> int:
        """In the place of the provider's ``count_tokens``. The log does not hold the count,
        only what the run did about it: it sent the request, or did not."""
        self.counted = True
        await self._told_to_stop(answers=0)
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

    async def _approve(self, call: ToolCall, ctx: ToolContext) -> Approve | Deny:
        await self._told_to_stop()
        done, events = len(self.tape.events), self._recorded.events
        decided = self._recorded.state.decided.get(call.id)
        # The log says once that nobody answered: here, or in an earlier drive that asked too.
        asked = [e.call.id for e in events[: done + 1] if isinstance(e, ApprovalRequested)]
        if call.id in asked and decided not in events[done : self.tape.drive.end.compared]:
            raise HookTimeout("nobody answered when the run was recorded")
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
        if not self._cancel.is_set():  # one that came before this step, the step writes first
            await self._told_to_stop(call=call)
        result = self._recorded.result(call)
        if self._tools.verifier(call.name) is None:
            return None
        if _is_disputed(self.tape.next_of(call.id)):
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

    def _starts_over(self, run: _Run, call: ToolCall) -> bool:
        """In the place of ``Agent._starts_over``. Logs written before a waiting call went on with a
        start of its own do not have one."""
        if isinstance(self._tools.get(call.name), AgentTool):
            return False
        if isinstance(self.tape.next_of(call.id), ToolStarted | OutcomeRequested):
            return True
        return self._recorded.reserved_in(self.tape.drive, call.id) is not None

    def _key_too_old(self, state: RunState, call: ToolCall, key: str, now: float | None) -> bool:
        """In the place of ``Agent._key_too_old``. The clock of the recorded run is gone, so
        what the loop then did about the key says how old it was."""
        tool = self._agent.toolbox.get(call.name)
        event = self.tape.next_of(call.id)
        copied = isinstance(event, ToolFinished) and event.output == _OLD_COPY
        if copied and isinstance(self._tools.get(call.name), AgentTool):
            return True  # a copy of a call whose agent's run was gone, whatever its key
        if tool is None or tool.key_valid_s is None:
            return False
        if isinstance(event, OutcomeRequested):
            return _OLD_KEY in (event.note or "")
        if copied:
            return True
        if isinstance(self._next(), StopRequested | ChildrenWaiting):
            return False  # it was about to run again when a hook ended the run, or had to wait
        # Only the check of a call that may not simply run again is asked before it does.
        found = isinstance(event, ToolFinished | ToolOutputStored) and event.verified
        return found and self._tools.verifier(call.name) is not None

    async def _count_starts(self, state: RunState) -> None:
        """In the place of ``Agent._count_starts``, which reads the logs of agents: whether the run
        asked a person about one that was started so often says what it had found there."""
        for call in state.cut_off_calls():
            often = state.attempts[call.id] >= IDEMPOTENT_ATTEMPTS
            if often and isinstance(self._tools.get(call.name), AgentTool):
                asked = isinstance(self.tape.next_of(call.id), OutcomeRequested)
                state.in_vain[call.id] = IDEMPOTENT_ATTEMPTS if asked else 0

    # ---- the tools

    async def _run_tool(self, call: ToolCall, ctx: ToolContext) -> ToolOutcome:
        """In the place of ``Toolbox.run``: what the call gave when the run was recorded, once
        the calls next to it have ended that ended before it then."""
        if self.tape.drive.died and self.tape.next_place(call.id) is None:
            # The process died in it, or it had ended before that and nobody knew how. What the
            # log still holds of this drive the others do.
            await self._told_to_stop(call=call)
            if self.tape.drive_is_over:
                raise _Cut
            return _CUT_OFF
        drive = self.tape.drive
        spent = [at.compared for at, e in self._unspent if e.call_id == call.id and at < drive.end]
        outcome = await self._outcome_of(call, ctx)
        ends = self.tape.next_place(call.id)
        if outcome.unknown:
            # The log does not say when, only what it had spent by then. It waits for no more than
            # that: another call may have started in its place (``max_parallel_tools``).
            ends = max(spent, default=None)
        await self._let_the_others_end(
            lambda: self._recorded.waits_for(ends, self.tape.events) or self.tape.sets_aside(ends)
        )
        if outcome.waiting is not None:
            self._came_back[call.id] = outcome.waiting.child
        elif (
            outcome.unknown and self.tape.left_of_the_step() == [] and self._waits_next(again=call)
        ):
            return outcome  # the cancel comes then
        await self._told_to_stop(call=call)
        return outcome

    async def _back_off(self, run: _Run, call: ToolCall) -> None:
        """In the place of ``Agent._back_off``: nobody is waiting at the other end, but a cancel can
        come before the call starts again."""
        await self._told_to_stop(call=call)

    async def _let_the_others_end(self, waits: Callable[[], bool]) -> None:
        """Let the calls that run next to this one go on while it ``waits`` and they do."""
        patience = _PATIENCE
        while patience and waits():
            before = len(self.tape.events)
            await asyncio.sleep(0)
            patience = _PATIENCE if len(self.tape.events) > before else patience - 1

    def _cut_off(self, call: ToolCall) -> bool:
        """Whether this attempt left no result: nobody knew what it did, and then it ran again, or a
        person or the tool's check said it. It holds whatever today's tool makes of the arguments."""
        event = self.tape.next_of(call.id)
        if event is None:  # the run ended, or paused, without an end of the call
            return self._recorded.cancelled or _has_started(call.id, self.tape.events)
        if isinstance(event, ToolStarted) and not _has_started(call.id, self.tape.events):
            return False  # it was a side effect then, and is none today
        if not isinstance(event, ToolFinished | ToolOutputStored):
            return True
        by_a_person = isinstance(event, ToolFinished) and event.reported
        inside = isinstance(event, ToolFinished) and event.output == CANCELLED_INSIDE
        return by_a_person or inside or _is_settled(event)

    async def _outcome_of(self, call: ToolCall, ctx: ToolContext) -> ToolOutcome:
        tool = self._tools.get(call.name)
        if tool is None:  # today's agent has no such tool: its own error, and nothing runs
            return await self._answer_of_the_loop(self._tools, call, ctx)
        if _is_disputed(self.tape.next_of(call.id)):
            spent = self._spent_before_the_result(call)
            return _Logged(output="", error=None, duration_ms=0.0, spent_before=spent)
        event = self.tape.next_of(call.id)
        waits = _wait_of(event, call.id)
        if event is None:  # it still waits as it did
            waits = self._state().child_waits.get(call.id)
        if waits is not None:
            # Under its key's name. A tool that asks two agents waits for the second one after that.
            again = self._asked.setdefault(call.id, waits.run_id) != waits.run_id
            run_id = waits.run_id if again else ctx.idempotency_key
            ours = waits.model_copy(update={"run_id": run_id})
            spent = self._spent_before_the_result(call)
            return dataclasses.replace(_CUT_OFF, waiting=ChildWaits(ours), spent_before=spent)
        if self._cut_off(call):
            # Another tool that it had called may not run twice, so it was not started again.
            asks = isinstance(event, OutcomeRequested) and _CALLED_ANOTHER in (event.note or "")
            return dataclasses.replace(_CUT_OFF, asks=asks)
        result = self._recorded.result(call)
        refused = _refused(tool, call, ctx)
        if refused is not None and (result is None or result.error != "bad_arguments"):
            return refused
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
        if self._cut_off(call):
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
        result = self._recorded.result(call)
        if result is None or result.reported:
            return None
        return self._as_it_ended(tool, call, result)

    async def _note_open_agents(
        self,
        run: _Run,
        turn: int,
        calls: Sequence[ToolCall],
        errors: list[Exception],
        *,
        ends: bool = False,
    ) -> None:
        """In the place of ``Agent._note_open_agents``, which reads the logs of the agents a crash
        cut off. What it wrote down is what the log holds here."""
        run.cut_off_turn = None
        await self._wait_as_recorded(run, turn, errors)
        run.unasked = self._agent._waits_for_others(run.state)
        run.ended = self._agents_that_were_over(run, calls)

    def _agents_that_were_over(self, run: _Run, calls: Sequence[ToolCall]) -> set[str]:
        """The calls whose agent had ended when the recorded ``arun`` read its log. That was not
        written down, but it shows: their results come before anything else, in the order asked.

        Where an agent begins in its turn, both ways look the same. One that waited could have gone
        on just then too, so it is taken for over only when the next agent comes before its turn:
        the loop goes from one to the other past a call between them only when both were over. Or
        when the run goes on where it would else have ended, for want of money."""
        order = [call.id for call in calls]
        agents = {call.id for call in calls if isinstance(self._tools.get(call.name), AgentTool)}
        waited: set[str] = set()  # had been waiting, and ended before any other began
        begun: set[str] = set()
        ended: set[str] = set()
        over: set[str] = set()
        last = -1
        events, done = self._recorded.events, len(self.tape.events)
        for at, event in enumerate(events[done : self.tape.drive.end.compared], start=done):
            if waited and not begun and self._would_have_ended(events[:at], event):
                return waited
            if not isinstance(event, _OF_A_CALL) or event.call_id not in agents:
                return over
            ends = isinstance(event, ToolFinished)
            if event.call_id in run.state.child_waits:
                if begun or not ends:
                    return over
                waited.add(event.call_id)
                continue
            if event.call_id not in begun:
                place = order.index(event.call_id)
                in_turns = self._agent.sequential_side_effects and isinstance(event, ToolStarted)
                if in_turns and place < last:
                    return over
                passed = in_turns and not waited.union(begun).issuperset(order[:place])
                if waited and not passed:
                    return over
                last = place if in_turns else last
                begun.add(event.call_id)
            if ends:
                ended.add(event.call_id)
            if begun == ended:
                over = ended | waited
        # The process died before one that had begun could end.
        return begun | waited if begun and self.tape.drive.died else over

    def _would_have_ended(self, events: list[Event], following: Event) -> bool:
        """Whether the run had to end after ``events``, had the loop decided there: it has only a
        share, and what is left of the reply needs more. ``following`` says that it did not end, so
        nothing was decided there."""
        if isinstance(following, RunFinished):
            return False
        state = RunState.from_events(events)
        pending = state.last_turn.pending if state.last_turn is not None else ()
        return bool(pending) and self._agent._reply_needs_more(state, pending) is not None

    async def _stays_open(
        self,
        run: _Run,
        call: ToolCall,
        turn: int,
        child: AgentTool,
        ctx: ToolContext,
        errors: list[Exception],
    ) -> bool:
        """In the place of ``Agent._stays_open``, which asks an agent whether it only ran short."""
        waits = _wait_of(self._next(), call.id)
        if waits is None or waits.stop_reason is not StopReason.BUDGET:
            return False
        await self._wait_as_recorded(run, turn, errors)
        return True

    async def _wait_as_recorded(self, run: _Run, turn: int, errors: list[Exception]) -> None:
        """Write down what the log says next of agents that wait, if it does, and what they had
        spent by then."""
        event = self._next()
        if not isinstance(event, ChildrenWaiting):
            return
        for spent in self._now_spent(len(self.tape.events), lambda _, spent: spent.turn == turn):
            cost = (spent.cost_usd, spent.child_run_id)
            await run.spend(turn, spent.call_id, [cost], errors)
        now = run.state.turns[turn - 1]
        keys = {call.id: run.key_of(call, turn) for call in now.calls if call.id not in now.results}
        waits = {
            child.call_id: child.model_copy(update={"run_id": keys[child.call_id]})
            for child in event.children
            if child.call_id in keys
        }
        await self._agent._write_waits(run, turn, waits, errors)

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
        """What the call reported beside the cost in its result, and before that was stored, or
        before the log says that its agent waits."""
        place = self.tape.next_place(call.id)
        ends = self.tape.drive.end.compared if place is None else place
        return tuple(
            (event.cost_usd, event.child_run_id)
            for event in self._now_spent(ends, lambda _, e: e.call_id == call.id)
        )

    async def _store_late_costs(self, run: _Run, errors: list[Exception] | None = None) -> None:
        """In the place of ``Agent._store_late_costs``: what the log says was spent by now, by an
        attempt that was cut off or by a hook, so the budget counts it here too.

        What the log holds right before a call's result was spent after the decision to run that
        call, which did not count it: by a hook, or by the call itself while it ran. Of a read-only
        call the log says which only if the call set aside what it can cost: a hook is asked before
        that. Of any other it says no more than that the call ran: so its amounts keep no call from
        starting here, and are counted with its result. A result that the tool's check gave is not
        the call's own: what the call spent was there when it was decided to ask the check."""
        place, event = len(self.tape.events), self._next()
        deciding = errors is None and not self._asked_hooks
        ends = isinstance(event, ToolFinished | ToolOutputStored) and not _is_settled(event)
        if deciding and ends:
            place -= 1
        self._asked_hooks = False
        # An earlier arun had left an amount that this one stored first, and that ended the run
        # before it went on with the agent. It only wrote down how that stood.
        kinds = [type(e) for e in self._recorded.events[len(self.tape.events) :][:2]]
        at_its_end = kinds == [ChildrenWaiting, RunFinished] and run.cut_off_turn is not None

        def is_due(at: _Place, spent: ToolSpent) -> bool:
            began = self._recorded.reserved_in(self.tape.drive, spent.call_id)
            if began is not None:  # by a hook before that, or by the call once it has started here
                return at < began or spent.call_id in self._set_aside
            following = self.tape.next_of(spent.call_id)
            if isinstance(following, ToolFinished | ToolOutputStored):
                return deciding
            return at_its_end or not isinstance(following, ChildrenWaiting)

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
        """Around ``Agent._announce``: a call that did not fit beside the others, by what its tool
        says it can cost, ran after them or never. How long the others ran is gone, so what the log
        says of the call decides. It also says which calls a cancel, or the end of the process, kept
        from starting."""
        agent, tool = self._agent, self._tools.get(call.name)
        as_then = call.name not in self._fits_anew
        acts = tool is not None and tool.side_effect and (as_then or self.tape.drive.died)
        # Once the cancel is written, the loop has to keep them from starting by itself.
        if acts and not self.tape.told and self.tape.never_does(call.id, turn):
            return False
        if as_then and agent._most_of_tool(run.state, call) and self._came_later(call):
            async with run.reserving:  # as it did then, after the calls that were asked before it
                return False
        places = agent.max_parallel_tools
        crowded = places is not None and len(run.state.turns[turn - 1].calls) > places
        if as_then and crowded and self.tape.found_no_place(call.id, turn):
            return False
        told = self.tape.told
        if not await Agent._announce(agent, run, call, turn, halted, errors, started):
            return False
        if told and not isinstance(tool, AgentTool):  # that one first looks at its agent's log
            raise _Diverged(f"starts {_name(call)}, though it was told to stop")
        if started is None and agent._most_of_tool(run.state, call):
            self._set_aside.add(call.id)
        return True

    def _next_start(self, call: ToolCall) -> int | None:
        """Where the log says that a call starts next in this drive."""
        tool, drive = self._tools.get(call.name), self.tape.drive
        if tool is not None and tool.side_effect:
            return self.tape.next_place(call.id)
        began = self._recorded.reserved_in(drive, call.id)
        return None if began is None else began.compared

    def _came_later(self, call: ToolCall) -> bool:
        """Whether the log says that a paid call ran only after agents did, which start once the
        paid calls beside them are over, or never."""
        place, tool = self._next_start(call), self._tools.get(call.name)
        if place is None:
            if call.id not in self._recorded.reserved and not (tool and tool.side_effect):
                return self._recorded.result(call) is None  # else it said no most when it ran
            return True
        return any(
            isinstance(event, ToolStarted | ToolFinished)
            and isinstance(self._tools.get(event.name), AgentTool)
            for event in self._recorded.events[len(self.tape.events) : place]
        )

    def _not_stored(self) -> list[tuple[_Place, ToolSpent]]:
        """The amounts of the log that are not in the replay's own yet. A call that was given one
        may have been cut off before it was stored."""

        def what(spent: ToolSpent) -> tuple[Any, ...]:
            return spent.turn, spent.call_id, spent.cost_usd, spent.child_run_id

        stored = Counter(map(what, self.tape.spent))
        left: list[tuple[_Place, ToolSpent]] = []
        for place, spent in self._recorded.spent:
            if stored[what(spent)]:
                stored[what(spent)] -= 1
            else:
                left.append((place, spent))
        return left

    def _now_spent(
        self, place: int, wanted: Callable[[_Place, ToolSpent], bool]
    ) -> list[ToolSpent]:
        """Takes the wanted amounts that this drive spent before the log's compared event ``place``,
        and all that were spent before it."""
        start, end, _ = self.tape.drive
        now = [
            event
            for at, event in self._unspent
            if at < start or (at < end and at.compared <= place and wanted(at, event))
        ]
        taken = {id(event) for event in now}
        self._unspent = [each for each in self._unspent if id(each[1]) not in taken]
        return now


class _Logged(ToolOutcome):
    """An outcome whose text is the log's."""


# How often a call lets the others go on before it ends out of turn: when today's agent runs them
# another way, what it waits for never comes.
_PATIENCE = 50
_NOT_TOLD = "does not write down that it was told to stop"
_CUT_OFF = ToolOutcome(output="", error=None, duration_ms=0.0, unknown=True)


async def _no_wait(*_: object) -> None:
    """In the place of what waits for others, or writes to their logs."""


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
    never = share == NOTHING
    return ToolContext(
        run_id=started.parent_run_id,
        call_id=started.parent_call_id,
        turn=1,
        idempotency_key=started.run_id,
        budget_left_usd=budget if share is None or never else share,
        _cancel=_cancelled() if never else None,  # one that had begun was ended for good
        _share=Share(0.0, share is not None, False, bool(raised), never=never),
    )


class _AgentOfTheLog(AgentTool):
    """In the place of an agent used as a tool. The loop treats it as one, and asks the ``_Player``
    how its run stood: here it reads no journal and drives nothing."""

    def __init__(self, tool: AgentTool) -> None:
        vars(self).update(vars(tool))  # past Tool.__setattr__: its flags are fixed
        self.agent = copy.copy(tool.agent)
        object.__setattr__(self.agent, "journal", MemoryJournal())

    async def started(self, ctx: ToolContext) -> bool:
        return True  # a run whose log was gone is refused, or shows in _key_too_old

    async def stop(self, ctx: ToolContext) -> None:
        """The cancel reached it when the run was recorded, or did not: the log says which."""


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
    (a divergence says more than an end), and a write after it was refused. None for anything
    else, which is a real error."""
    if not isinstance(raised, BaseExceptionGroup):
        return raised if isinstance(raised, _Stop) else None
    stops = [_the_stop(e) for e in raised.exceptions if not isinstance(e, _RunUnusable)]
    if not stops or any(stop is None for stop in stops):
        return None
    return next((s for s in stops if isinstance(s, _Diverged)), stops[0])


def _the_refusal(raised: BaseException) -> ReplayError | None:
    """The refusal to replay that a call next to others raised."""
    inner = raised.exceptions if isinstance(raised, BaseExceptionGroup) else ()
    return next((exc for exc in inner if isinstance(exc, ReplayError)), None)


def _breaks_the_log(raised: BaseException) -> bool:
    """Whether today's agent was about to store what cannot follow the replay's own log."""
    inner = raised.exceptions if isinstance(raised, BaseExceptionGroup) else (raised,)
    return any(isinstance(exc, LogError) for exc in inner)


# ---- comparing and saying it -------------------------------------------------------------------

# In the place of an error that the loop ends with, or raises, when what the replay gives it leads
# nowhere. It calls that a bug of meshloop, and in a replay it is none.
_LOST = (
    "nothing that fits the log: the replay lost its place here (the agent decides otherwise, or "
    "the log does not say enough)"
)


def _lost_its_place(event: Event) -> bool:
    return isinstance(event, RunFinished) and (event.error or "").startswith(_LEADS_NOWHERE)


def _shape(event: Event, events: Sequence[Event]) -> dict[str, Any]:
    """What an event says, without what no two runs share. A key is random in each run, so it is
    compared as the call it belongs to."""
    ignored = _IGNORED.get(event.type, frozenset())
    shape = event.model_dump(mode="json", exclude=set(ignored))
    if isinstance(event, ModelRequested | CompactionRequested):
        shape["worst case"] = "unknown" if event.reserved_usd is None else "reserved"
    if isinstance(event, ToolStarted):
        shape["key of"] = _key_owner(event, events)
    if isinstance(event, ChildrenWaiting):  # a run's id is the key of its call
        shape["children"] = [child.model_dump(exclude={"run_id"}) for child in event.children]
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
        case ChildrenWaiting():
            waits = ", ".join(
                f"{child.call_id} ({child.stop_reason or 'unknown why'})"
                for child in event.children
            )
            return f"waits for the agents of {waits}"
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
