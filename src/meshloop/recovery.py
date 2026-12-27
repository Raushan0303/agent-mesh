"""After a crash, find the runs that were left in the middle and continue each one. Before a
deploy, find the runs that the new code could not continue.

A log makes a run *able* to go on; somebody still has to call ``arun`` again. ``scan`` is that
somebody, once per call: run it when a worker starts, and then every minute, say.

    journal = SqliteJournal("runs.db")
    agents = [support_agent, refund_agent]          # each made with journal=journal
    results = await recovery.scan(journal, agents)  # continues what a crash cut off

When a tool of one agent runs another agent on the same journal, that child run belongs to the
tool. ``scan`` leaves it to the tool if its run id is the call's idempotency key: see ``scan``.

``deploy_check`` is for a release. A run continues only with the configuration it started with
(``Agent.fingerprint``), so a release that changes a prompt or a tool strands every open run,
unless the old configuration stays available until those runs have ended.

    stranded = await recovery.deploy_check(journal, new_agents)  # [] means go ahead

Give ``deploy_check`` every agent of the release. It finds those behind ``Agent.as_tool`` by
itself; an agent that a tool of your own runs must be in the list.

What this is not: a queue, a timer or a scheduler. meshloop is a durable log with resume and
this scan; who calls it, when, and on how many machines is the application's choice.
"""

from __future__ import annotations

import asyncio
import logging
import math
import time
import traceback
from collections.abc import Awaitable, Callable, Sequence
from typing import Protocol, cast

from ._copies import first_copies
from .agent import MODEL_ATTEMPTS, Agent, AwaitOutcome, Finish
from .errors import ConfigError, LogError, RunBusyError
from .events import ModelFailed, ModelRequested, Record, RunStarted, WaitingChild
from .journal import Journal, LeasingJournal
from .result import RunResult
from .state import RunState
from .tools import _exception_text, _redact_urls, idempotency_key
from .types import StopReason

logger = logging.getLogger(__name__)

__all__ = ["deploy_check", "scan"]

# How much longer scan waits after each further failure of the same model call. With the default
# outage_wait: 1, 6, 36 and 216 minutes, so the last of the MODEL_ATTEMPTS requests goes out
# more than four hours after the first.
_WAIT_GROWTH = 6

_FOR_A_PERSON = (StopReason.NEEDS_APPROVAL, StopReason.OUTCOME_UNKNOWN)
_NOT_CONTINUED = "run %r was not continued: %s"  # the run id, what went wrong


class _Unfinished(Protocol):
    def __call__(self, limit: int | None = None, *, paused: bool = False) -> Awaitable[list[str]]:
        """The optional journal method ``unfinished`` (see ``MemoryJournal.unfinished``)."""


async def scan(
    journal: Journal,
    agents: Sequence[Agent],
    *,
    at_once: int = 4,
    where: Callable[[RunStarted], bool] | None = None,
    outage_wait: float = 60.0,
) -> list[RunResult]:
    """Continue every run of ``journal`` that was left in the middle, each once, and return
    the results in the order of the run ids.

    A run that waits for a person is not one of them, whatever its last record is: only an
    answer (``approvals=``, ``outcomes=``) moves it on. A run left open by an outage
    (``provider_unavailable``) is: calling the model again is how it goes on.

    But a run ends with ``error`` after ``MODEL_ATTEMPTS`` (5) requests for one turn without a
    reply, so scans that asked again every minute would end every open run within minutes of
    an outage. A scan therefore leaves such a run alone until ``outage_wait`` seconds after its
    last failure, and six times longer after each further one. By default an outage has to last
    more than four hours to end a run that only scans continue. The log holds the failures and
    their times, so this holds across restarts and between workers. It can also mean that a run
    waits on for a while after the provider is back: ``outage_wait=0`` continues it now.

    When a tool of one agent runs another agent on this journal, a crash leaves the child run
    open too, and the parent's tool is what continues it and takes its answer. A scan that
    drove the child itself would hold its lease just when the tool asks for it: the parent
    would get ``RunBusyError`` as the tool's result, and might finish with a wrong answer. So a
    run whose id is the idempotency key of a call cut off in another open run
    (``run_id=ctx.idempotency_key``) is left to that call, whatever kind of tool it is, until
    the call has a result or a person is asked what it did, since it never runs again then:
    also when this scan does not continue the parent, because no agent here has its
    configuration or ``where`` leaves it out. A child run with any other id looks like a run
    of its own: do not pass its agent, or leave it out with ``where=``.

    The lease of a worker that died can outlive it, and its lease on the child can outlive the
    one on the parent. The parent's tool would get ``RunBusyError`` then too, so the parent
    waits for a scan that finds the child free. It waits as well while the child's log cannot
    be read, with a WARNING: that error would be the tool's result. A parent that would not
    call its tool again does not wait: one whose tool is a side effect and not idempotent
    pauses at once, to ask a person what the call did. From then on the child is continued as
    a run of its own.

    A run that paused because an agent it runs (``Agent.as_tool``) waits is continued once that
    child's log says that it no longer does: a person decided and the child went on, or the
    ``outage_wait`` of the child's own failures is over.

    Each run is continued by the agent whose fingerprint is the one its log stores, under the
    run's lease. So two scans at the same moment, or a scan beside a worker that is still
    alive, never drive one run twice: a run whose lease is taken is left alone.

    One run cannot stop the others. A run that no agent here can continue, one whose log
    cannot be read, and one whose continuation raises (a bug in a hook, a full disk) is
    logged as a WARNING, with no secret of a URL in it, and has no result; it stays as it is
    for the next scan. A run that is left to its parent, to another worker or to the end of an
    outage is named in an INFO line, with the reason.

    Args:
        journal: the journal the runs are in: it must have ``unfinished()`` and ``lease()``.
        agents: the agents that may continue a run, each made with ``journal=journal``.
        at_once: how many runs are driven at the same time, 1 or more.
        where: called with a run's first event; the run is skipped when it returns False.
        outage_wait: how many seconds to leave a run alone after its first failed model call,
            0 or more. 0: never wait, for a caller that knows the provider is back.
    """
    if isinstance(at_once, bool) or not isinstance(at_once, int) or at_once < 1:
        raise ConfigError(f"at_once must be a whole number, 1 or more, not {at_once!r}")
    if (
        isinstance(outage_wait, bool)
        or not isinstance(outage_wait, int | float)
        or not 0 <= outage_wait < math.inf
    ):
        raise ConfigError(
            f"outage_wait must be a number of seconds, 0 or more, not {outage_wait!r}"
        )
    if not isinstance(journal, LeasingJournal):
        raise ConfigError(
            f"{type(journal).__name__} has no lease(), so a scan could drive a run that another "
            "worker is driving right now. Give the journal a lease() (see LeasingJournal)."
        )
    for agent in agents:
        if agent.journal is not journal:
            raise ConfigError(
                f"the agent for {agent.model!r} keeps its runs in another journal object, so it "
                "could not continue the runs of this one. Make it with journal= this journal."
            )
    run_ids = await _unfinished(journal)()
    slots = asyncio.Semaphore(at_once)

    async def cut_off(run_id: str) -> set[str] | None:
        async with slots:
            try:
                return _cut_off_calls(await journal.load(run_id), agents)
            except Exception as exc:
                _warn(_NOT_CONTINUED, run_id, exc)
                return None

    async def one(run_id: str) -> RunResult | None:
        async with slots:
            return await _continue(journal, agents, run_id, where, outage_wait)

    # Every log is read for its cut-off calls before any run goes on: once a parent has gone on,
    # its log no longer says whose child the other run was. A run whose log could not be read is
    # not continued, even if a second read would work: nobody knows which runs are its children,
    # so this scan may be driving one of them.
    async with asyncio.TaskGroup() as group:
        reads = {run_id: group.create_task(cut_off(run_id)) for run_id in run_ids}
    calls = {run_id: keys for run_id, read in reads.items() if (keys := read.result()) is not None}
    parents = {key: run_id for run_id, keys in calls.items() for key in keys}
    for run_id in run_ids:
        if run_id in parents:
            logger.info(
                "run %r is left to run %r: a tool call of that run started it and was cut off",
                run_id,
                parents[run_id],
            )
    async with asyncio.TaskGroup() as group:
        tasks = [group.create_task(one(run_id)) for run_id in calls if run_id not in parents]
    return [result for task in tasks if (result := task.result()) is not None]


async def deploy_check(journal: Journal, agents: Sequence[Agent]) -> list[str]:
    """The ids of the open runs that none of ``agents`` could continue, in order: the runs a
    deploy of these agents would strand. Runs that wait for a person count too, since the
    answer may come after the deploy, and so does a run whose log cannot be read.

    Pass every agent of the release, also one that only a tool of your own runs: a child run it
    cannot continue would fail inside its parent's tool. (The agents behind ``Agent.as_tool`` are
    found through the agents that have them.) Make the agents as the new release will (they need
    no ``journal=``) and run this against the live journal before the release. When it lists
    runs, let them finish on the old version first, or give the new release an agent with the old
    configuration as well. It only reads, so a run that starts after it is not covered: start
    none on the old version once you have checked."""
    known = {agent.fingerprint for agent in _with_their_agents(agents)}
    stranded = []
    for run_id in await _unfinished(journal)(paused=True):
        try:
            started = _started(await journal.load(run_id))
        except LogError as exc:
            _warn("run %r cannot be read: %s", run_id, exc)
            stranded.append(run_id)
            continue
        if started is None or started.fingerprint not in known:
            stranded.append(run_id)
    return stranded


def _with_their_agents(agents: Sequence[Agent]) -> list[Agent]:
    """``agents``, and every agent behind a tool of one of them, however deep."""
    found = list(agents)
    for agent in found:  # it grows while it is read; an agent cannot be a tool of itself
        found += [tool.agent for tool in agent._agent_tools()]
    return found


def _unfinished(journal: Journal) -> _Unfinished:
    found = getattr(journal, "unfinished", None)
    if found is None:
        raise ConfigError(
            f"{type(journal).__name__} has no unfinished(), so nothing can say which of its runs "
            "are open. Every journal of meshloop has one; a journal that wraps another must "
            "pass it on."
        )
    return cast(_Unfinished, found)


def _started(records: Sequence[Record]) -> RunStarted | None:
    """A log's first event, or None when the log is empty or starts with another one."""
    first = records[0].event if records else None
    return first if isinstance(first, RunStarted) else None


def _cut_off_calls(records: Sequence[Record], agents: Sequence[Agent]) -> set[str]:
    """The idempotency keys of the run's tool calls that a crash may have cut off: every call
    of the last reply that has no result. Not only the ones with a ``tool_started``, which is
    written for a side effect alone: a plain ``@tool`` that was running leaves no trace. A
    call that a person was asked about is not one of them: it never runs again, and its
    result will be the answer. Its key still counts when a copy of it has yet to run."""
    state = _state(records)
    started, turn = state.started, state.last_turn
    if started is None or turn is None or state.finished is not None:
        return set()
    agent = _agent_for(started, agents)
    keys: set[str] = set()
    for call in turn.pending:
        if call.id in state.outcome_requests:
            continue
        if (begun := state.started_calls.get(call.id)) is not None:
            keys.add(begun.idempotency_key)
            continue
        # A copy of an idempotent call will start under the key of the first copy, and so go on
        # with the child run that one left open, also when a person was asked about the first.
        if agent is not None:
            firsts = first_copies(turn.calls, agent.toolbox) if agent._idempotent(call) else {}
            owners = [firsts.get(call.id, call)]
        else:
            # Without the run's agent nobody can say which calls are idempotent, or what a tool
            # makes of its arguments, so any earlier call to the same tool may be the first copy.
            upto = turn.calls[: turn.calls.index(call) + 1]
            owners = [c for c in upto if c.name == call.name]
        keys |= {idempotency_key(started.run_id, c.id, started.nonce) for c in owners}
    return keys


def _calls_to_repeat(records: Sequence[Record], agents: Sequence[Agent]) -> set[str]:
    """The keys of the cut-off calls whose tools run again when this run goes on: none when
    its agent would first ask a person what a call did, or end the run. A run that none of
    ``agents`` can continue may be one that a tool continues, so all of its calls count."""
    keys = _cut_off_calls(records, agents)
    agent = _agent_for(_started(records), agents)
    if not keys or agent is None:
        return keys
    # The agent's own decision, so that this can never disagree with what arun does.
    action = agent._decide(_state(records), cancelled=False)
    return set() if isinstance(action, AwaitOutcome | Finish) else keys


def _state(records: Sequence[Record]) -> RunState:
    return RunState.from_events([record.event for record in records])


def _agent_for(started: RunStarted | None, agents: Sequence[Agent]) -> Agent | None:
    """The agent that can continue the run: the one with the configuration it started with."""
    if started is None:
        return None
    return next((a for a in agents if a.fingerprint == started.fingerprint), None)


async def _check_free(journal: LeasingJournal, agents: Sequence[Agent], run_id: str) -> None:
    """Raise ``RunBusyError`` when somebody holds the lease of this run, or of a run that a
    call it will repeat may have started, or of one that such a run started in its turn.

    Each lease is taken for a moment, since a journal has no other way to say that it is free,
    and the parent's is held meanwhile: nobody can then drive the parent, so no tool of it can
    find its child busy because of this check. A call that started no run is checked like one
    that did. A worker that died before the child's first record left a lease and no log."""
    async with journal.lease(run_id):
        for key in sorted(_calls_to_repeat(await journal.load(run_id), agents)):
            await _check_free(journal, agents, key)


def _outage_left(records: Sequence[Record], outage_wait: float) -> float:
    """How many seconds a run must still be left alone, because its last model call failed in a
    way that may pass and asking again too soon would waste one of its attempts. 0: go on."""
    last = records[-1]
    if not isinstance(last.event, ModelFailed) or not last.event.retryable or last.at is None:
        return 0.0
    turn = last.event.turn
    requests = sum(isinstance(r.event, ModelRequested) and r.event.turn == turn for r in records)
    if requests >= MODEL_ATTEMPTS:
        return 0.0  # no request is left to save: going on only writes how the run ended
    # abs: the failure may have been written by a machine whose clock is ahead. A little ahead,
    # it is a recent failure; a year ahead, it must not hold the run for a year.
    elapsed = abs(time.time() - last.at)
    return max(0.0, outage_wait * _WAIT_GROWTH ** (requests - 1) - elapsed)


async def _children_left(journal: Journal, state: RunState, outage_wait: float) -> float:
    """How many seconds a run that waits for its agents must still be left alone: until the
    first of them may go on, by its own log. 0: go on now. Infinite: they all wait for a person."""
    if not state.child_waits:
        return 0.0
    return min([await _child_left(journal, w, outage_wait) for w in state.child_waits.values()])


async def _child_left(journal: Journal, child: WaitingChild, outage_wait: float) -> float:
    records = await journal.load(child.run_id)
    if not records:  # in a journal of its own: only what the parent last heard is known here
        return math.inf if child.stop_reason in _FOR_A_PERSON else 0.0
    state = _state(records)
    if state.finished is not None:
        return 0.0
    if state.child_waits:
        return await _children_left(journal, state, outage_wait)
    undecided = any(call_id not in state.decisions for call_id in state.requested)
    if undecided or any(c.id in state.outcome_requests for c in state.cut_off_calls()):
        return math.inf
    return _outage_left(records, outage_wait)


def _warn(message: str, run_id: str, exc: BaseException) -> None:
    """Log what went wrong with a run, under this module's name. The secrets of a URL in the
    error are redacted, and the traceback, redacted too, goes out at DEBUG only: Python prints
    a WARNING to stderr even when nothing set logging up."""
    logger.warning(message, run_id, _redact_urls(_exception_text(exc)))
    if logger.isEnabledFor(logging.DEBUG):
        trace = "".join(traceback.format_exception(exc))
        logger.debug("the traceback of that failure:\n%s", _redact_urls(trace))


async def _continue(
    journal: LeasingJournal,
    agents: Sequence[Agent],
    run_id: str,
    where: Callable[[RunStarted], bool] | None,
    outage_wait: float,
) -> RunResult | None:
    """Continue one run, or return None when there is nothing to do or it cannot be done."""
    try:
        records = await journal.load(run_id)
        started = _started(records)
        if started is None or (where is not None and not where(started)):
            return None
        agent = _agent_for(started, agents)
        if agent is None:
            logger.warning(
                "run %r was started with a configuration that none of the %d agents has, so it "
                "was not continued (see deploy_check)",
                run_id,
                len(agents),
            )
            return None
        state = _state(records)
        if (left := await _children_left(journal, state, outage_wait)) == math.inf:
            return None  # an agent it runs waits for a person
        if (left := max(left, _outage_left(records, outage_wait))) > 0:
            logger.info("run %r waits %.0f s more after an outage of its model", run_id, left)
            return None
        # Its last record need not be the pause: another call of the turn may have ended after
        # it, or a person may have decided only some of the calls.
        found = await agent.aget(run_id)
        waits = found is not None and found.paused and not state.child_waits
        if found is None or waits or found.finished:
            return None  # finished: by another worker, since this scan listed it
        if _calls_to_repeat(records, agents):
            await _check_free(journal, agents, run_id)
        return await agent.arun(run_id=run_id)
    except RunBusyError as exc:
        # Another worker drives it, or a child of it, right now, or died so lately that its
        # lease still runs: the next scan looks again.
        logger.info("run %r is left alone: %s", run_id, exc)
        return None
    except Exception as exc:
        _warn(_NOT_CONTINUED, run_id, exc)
        return None
