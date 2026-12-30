"""The runs behind one trial: its agent's own, and those of every agent that one runs.

An agent used as a tool (``Agent.as_tool``, or ``arun(parent=ctx)`` in a tool of your own) has a
run and a log of its own. The log of its caller learns what it cost when the call ends, or waits.
Until then only the child's log knows. So a reader that has the caller's log alone takes a trial
that was cut off inside a child (a budget stop, a timeout, SIGKILL) for one that cost next to
nothing, and an eval that runs again would spend its whole budget once more.

``family`` therefore starts from the trial's run and follows every call to the run it may have
started. That needs no agent and no index: the run's id is the call's idempotency key, which is
worked out from the log. Each run is counted from its own log, without the runs it started, and so
once. A run whose log is somewhere else is counted at what its caller last heard of it.

A tool of your own may start a run under an id of its choice (``arun(run_id=..., parent=ctx)``).
No log but that run's own then says whose it is, so the eval keeps those ids beside the trial
(``TrialRecord.named_runs``) and gives them to ``family``.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field

from ..events import (
    ContextCompacted,
    ModelResponded,
    Record,
    RunStarted,
    ToolFinished,
    ToolOutputStored,
    ToolSpent,
)
from ..journal import Journal
from ..state import RunState
from ..tools import idempotency_key
from ..types import Usage


@dataclass(frozen=True, slots=True)
class Call:
    """The tool call that started a run, or may have."""

    run_id: str  # of the caller
    call_id: str
    turn: int


@dataclass(frozen=True, slots=True)
class Member:
    """One run of a trial."""

    run_id: str
    part: str  # "agent", and "agent/helper" for the agent behind its tool ``helper``
    cost_usd: float | None  # without the runs it started; None: unknown
    call: Call | None = None  # none: the trial's own run
    state: RunState | None = None  # none: its log is not in this journal
    records: Sequence[Record] = ()
    usage: Usage = field(default_factory=Usage)
    usage_known: bool = False


async def family(
    journal: Journal, run_id: str, part: str, named: Sequence[str] = ()
) -> list[Member]:
    """The run and every run below it, callers first. Empty for a run that never started.
    ``named``: runs with an id of their own that may be among them."""
    own_ids = await _by_caller(journal, named)
    found: dict[str, Member] = {}
    ahead = [_Ahead(run_id, part)]
    for each in ahead:  # grows while it is read
        if each.run_id in found:
            continue
        records = await journal.load(each.run_id)
        if records:
            state = RunState.from_events([record.event for record in records])
            found[each.run_id] = _member(each, state, records)
            ahead += _calls(state, each.part, own_ids.get(each.run_id, {}))
        elif each.reported:
            found[each.run_id] = Member(each.run_id, each.part, each.cost_usd, each.call)
    return list(found.values())


def own_cost(state: RunState) -> float:
    """What a run spent itself, without the runs its tools started."""
    return state.cost_usd - sum(cost or 0.0 for cost in state.child_costs.values())


def is_named(started: RunStarted, caller: RunState | None) -> bool:
    """Whether a run has a caller and an id that does not follow from the caller's log."""
    if started.parent_run_id is None or started.parent_call_id is None:
        return False
    if caller is None or caller.started is None:
        return True  # nobody here can work the id out
    nonce = caller.started.nonce
    return started.run_id != idempotency_key(started.parent_run_id, started.parent_call_id, nonce)


def lost_below(runs: Sequence[Member]) -> float:
    """How much of the cost of ``runs[0]`` is calls without a reply in the runs below it. Only what
    it was charged for counts: a run that its caller never heard of (a tool cut off by its timeout)
    is no part of the caller's cost, and one it did hear of may have gone on since."""
    lost: dict[str, float] = {}  # of each run, those below it included
    below = 0.0
    for run in reversed(runs):  # callers come first, so those below are done by then
        if run.state is None:
            continue
        below = 0.0
        for child, heard in run.state.child_costs.items():
            if lost.get(child):
                below += min(lost[child], max(0.0, (heard or 0.0) - _answered(runs, child, lost)))
        lost[run.run_id] = run.state.reserved_usd + below
    return below


def _answered(runs: Sequence[Member], run_id: str, lost: dict[str, float]) -> float:
    """What a run cost without the calls that got no reply."""
    state = next(run.state for run in runs if run.run_id == run_id)
    assert state is not None  # it is in ``lost``
    return state.cost_usd - lost[run_id]


def active_ms(runs: Sequence[Member]) -> float:
    """How long ``runs[0]`` was at work, from the logs: the model's time on every call, plus the
    slowest tool call of each turn (the calls of a turn run at once). A call that runs an agent
    took at least as long as that agent was at work: its own log says less when it was cut off
    (nothing) or started again (the last part alone). A result a person reported took no time."""
    slowest: dict[str, dict[int, float]] = {}  # of each run, by turn
    worked = 0.0
    for run in reversed(runs):  # callers come first, so those below are done by then
        turns = slowest.setdefault(run.run_id, {})
        worked = 0.0
        for event in (record.event for record in run.records):
            if isinstance(event, ModelResponded | ContextCompacted):
                worked += event.latency_ms
            elif isinstance(event, ToolFinished) and not event.reported:
                turns[event.turn] = max(turns.get(event.turn, 0.0), event.duration_ms)
        worked += sum(turns.values())
        if run.call is not None:
            above = slowest.setdefault(run.call.run_id, {})
            above[run.call.turn] = max(above.get(run.call.turn, 0.0), worked)
    return worked


def reported_without_a_name(runs: Sequence[Member]) -> Iterator[Member]:
    """The runs that may be counted twice: the call that started one reported a cost and did not
    say whose it was (``child_run_id``). It counts as a fee of the caller's own, beside the run."""
    states = {run.run_id: run.state for run in runs}
    for run in runs:
        caller = states.get(run.call.run_id) if run.call is not None else None
        if run.call is None or caller is None or run.run_id in caller.child_costs:
            continue
        for event in caller.events:
            if (
                isinstance(event, ToolFinished | ToolOutputStored | ToolSpent)
                and event.call_id == run.call.call_id
                and event.child_run_id is None
                and event.cost_usd
            ):
                yield run
                break


@dataclass(frozen=True, slots=True)
class _Ahead:
    """A run that a tool call started, or may have."""

    run_id: str
    part: str
    call: Call | None = None
    reported: bool = False  # the caller's log names the run, with what it cost by then
    cost_usd: float | None = None


def _member(each: _Ahead, state: RunState, records: Sequence[Record]) -> Member:
    return Member(
        each.run_id,
        each.part,
        own_cost(state) if state.cost_known else None,
        each.call,
        state,
        records,
        usage=state.usage,
        usage_known=state.usage_known,
    )


async def _by_caller(journal: Journal, named: Sequence[str]) -> dict[str, dict[str, str]]:
    """For each caller, its runs with an id of their own, and the call that started each. Their own
    logs say so. One without a log never started."""
    callers: dict[str, dict[str, str]] = {}
    for run_id in named:
        records = await journal.load(run_id)
        started = records[0].event if records else None
        if isinstance(started, RunStarted) and started.parent_run_id and started.parent_call_id:
            callers.setdefault(started.parent_run_id, {})[run_id] = started.parent_call_id
    return callers


def _calls(state: RunState, part: str, own_ids: dict[str, str]) -> list[_Ahead]:
    """The runs that the calls of a run started or may have started. Every call is asked about,
    not only those of ``as_tool`` or those still open: a tool that runs an agent by itself need
    not have said what it cost, and one cut off never could."""
    assert state.started is not None  # the fold refuses a log that starts otherwise
    started = state.started
    asked = {call.id: (call.name, turn.number) for turn in state.turns for call in turn.calls}
    by_run = {idempotency_key(started.run_id, call_id, started.nonce): call_id for call_id in asked}
    for event in state.events:  # a tool of your own may name a run by another id
        if isinstance(event, ToolFinished | ToolOutputStored | ToolSpent) and event.child_run_id:
            by_run.setdefault(event.child_run_id, event.call_id)
    for run_id, call_id in own_ids.items():
        if call_id in asked:
            by_run.setdefault(run_id, call_id)
    costs = state.child_costs
    found = []
    for run_id, call_id in by_run.items():
        name, turn = asked[call_id]
        call = Call(started.run_id, call_id, turn)
        found.append(_Ahead(run_id, f"{part}/{name}", call, run_id in costs, costs.get(run_id)))
    return found
