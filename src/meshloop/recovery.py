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

A run whose own work kills the process (a segmentation fault, the out-of-memory killer) would
kill every scan that picks it up. So ``scan`` counts its pickups in the run's log, drives the
runs that may be to blame last, one after another, and sets a run aside after ``PICKUP_LIMIT`` pickups
with nothing done: no reply, no result, no decision of a person. A pickup that the process
survived is taken back: it does not count.
``set_aside`` lists those runs, and ``try_again`` puts one back:

    for run in await recovery.set_aside(journal):
        print(run.run_id, run.pickups, run.last_at)
    await recovery.try_again(journal, run_id)  # once the cause is fixed

What this is not: a queue, a timer or a scheduler. meshloop is a durable log with resume and
this scan; who calls it, when, and on how many machines is the application's choice.
"""

from __future__ import annotations

import asyncio
import contextlib
import functools
import logging
import math
import time
import traceback
import uuid
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from typing import Protocol, cast

from ._copies import first_copies
from ._shares import left_for_agents, stopped_by_its_caller
from ._subagent import NOT_STARTED, AgentTool
from .agent import MODEL_ATTEMPTS, Action, Agent, AwaitOutcome, Finish, _Run
from .context import COMPACTION_ATTEMPTS
from .errors import ConfigError, LogError, RunBusyError, StorageError
from .events import (
    CompactionFailed,
    CompactionRequested,
    Event,
    ModelFailed,
    ModelRequested,
    Record,
    RunPickedUp,
    RunStarted,
    ToolSpent,
    WaitingChild,
)
from .journal import Journal, LeasingJournal
from .result import RunResult
from .state import RunState, is_progress, last_pickup
from .tools import _exception_text, _redact_urls, idempotency_key
from .types import StopReason, ToolCall

logger = logging.getLogger(__name__)

__all__ = ["PICKUP_LIMIT", "SetAside", "deploy_check", "scan", "set_aside", "try_again"]

# How many times in a row scan picks a run up that gets nothing done before it is set aside
# (default taken 2026-12-27, owner to confirm). One is too few: a deploy can kill a scan too.
PICKUP_LIMIT = 3

# How often a scan looks whether a run that may have killed one has got something done.
_LOOK_S = 1.0

# How long those runs wait at most for the healthy ones to get something done first. Longer than most
# model calls take to answer, and short beside a tool that works for hours.
_HEAD_START_S = 10.0

# How long, once those runs have their turn, the ones that the next crash would set aside wait at most
# for all others of the scan to end. Alone, such a run is to blame for a crash; beside another, nobody
# can say, so that pickup does not count. A run that kills its process then does so again. This is
# long enough for most runs to end first, so the others get on with their work between two crashes.
_ALONE_S = 600.0

# How long the runs whose model has few requests left may hold up the healthy ones, all of them together.
_FEW_LEFT_S = 60.0

# How long the journal that an agent has for itself may take over one read.
_OWN_JOURNAL_S = 5.0

# How long a scan that is being stopped may take to write that its pickup does not count.
_TAKE_BACK_S = 5.0

# How much longer scan waits after each further failure of the same model call. With the default
# outage_wait: 1, 6, 36 and 216 minutes, so the last of the MODEL_ATTEMPTS requests goes out
# more than four hours after the first. A call that a dead process cut off waits one step less.
_WAIT_GROWTH = 6

_FOR_A_PERSON = (StopReason.NEEDS_APPROVAL, StopReason.OUTCOME_UNKNOWN)
_NOT_CONTINUED = "run %r was not continued: %s"  # the run id, what went wrong


@dataclass(frozen=True, slots=True)
class SetAside:
    """A run that ``scan`` no longer picks up: it did so ``pickups`` times in a row, and each
    time the process ended before the run got anything done. ``pickups`` can be under the limit, when
    one more request to the model would have been the last. ``last_at``: when the last pickup was
    (Unix seconds), or None when its record has no time."""

    run_id: str
    pickups: int
    last_at: float | None


class _Log:
    """A run's records, and the state they add up to, worked out once and only when asked for: with
    a thousand open runs that is most of a scan's work."""

    def __init__(self, records: Sequence[Record]) -> None:
        self.records = records

    @functools.cached_property
    def state(self) -> RunState:
        return RunState.from_records(self.records)

    @property
    def started(self) -> RunStarted | None:
        """The first event, or None when the log is empty or starts with another one."""
        first = self.records[0].event if self.records else None
        return first if isinstance(first, RunStarted) else None

    @functools.cached_property
    def last_pickup(self) -> RunPickedUp | None:
        return last_pickup([record.event for record in self.records])

    @property
    def pickups(self) -> int:
        """How many pickups in a row came to nothing, by this log alone (``RunState.pickups``)."""
        return self.last_pickup.pickups if self.last_pickup is not None else 0


async def _read(journal: Journal, run_id: str) -> _Log:
    return _Log(await journal.load(run_id))


class _OwnJournals:
    """The journals that agents have for themselves, as a scan of ``scanned`` reads them. One that does
    not answer in time is taken for one that cannot be read, and this scan does not ask it again: the
    runs of others must not wait for it."""

    def __init__(self, scanned: Journal) -> None:
        self.scanned = scanned
        self.silent: list[Journal] = []

    def limit(self, journal: Journal) -> float | None:
        """How long a read there may take."""
        return None if journal is self.scanned else _OWN_JOURNAL_S

    async def read(self, journal: Journal, run_id: str) -> _Log:
        if not any(journal is silent for silent in self.silent):
            try:
                async with asyncio.timeout(self.limit(journal)):
                    return await _read(journal, run_id)
            except TimeoutError:
                if journal is self.scanned:
                    raise  # its own: the driver of a database, say
                self.silent.append(journal)
                logger.warning(
                    "run %r cannot be read: the journal that its agent has for itself did not answer "
                    "in %.0f s. This scan goes on without it",
                    run_id,
                    _OWN_JOURNAL_S,
                )
        raise StorageError(f"the journal of run {run_id!r} does not answer")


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
    pickup_limit: int | None = PICKUP_LIMIT,
) -> list[RunResult]:
    """Continue every run of ``journal`` that was left in the middle, each once, and return
    the results in the order of the run ids.

    A run that waits for a person is not one of them, whatever its last record is: only an
    answer (``approvals=``, ``outcomes=``) moves it on. But one that only asks what agents of it did
    (``Agent.as_tool``) goes on once the runs of all of them have ended: it reads there what they
    did. A run left open by an outage (``provider_unavailable``) is continued: calling the model
    again is how it goes on. A run whose log says that it was cancelled (``cancel_requested``) ends
    as cancelled, and starts nothing new.

    But a run ends with ``error`` after ``MODEL_ATTEMPTS`` (5) requests for one turn without a
    reply, so scans that asked again every minute would end every open run within minutes of
    an outage. A scan therefore leaves such a run alone until ``outage_wait`` seconds after its
    last failure, and six times longer after each further one. By default an outage has to last
    more than four hours to end a run that only scans continue. The log holds the failures and
    their times, so this holds across restarts and between workers. It can also mean that a run
    waits on for a while after the provider is back: ``outage_wait=0`` continues it now.

    A model call that ended with its process is such a request too, and a worker that dies again
    soon after each start would use them up as fast. The first one is asked again at once, since
    most crashes happen once. After the next one a scan waits ``outage_wait`` from that request,
    and then six times longer each time. A run whose cut-off tool call started another run waits
    for as long as that one has to.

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

    A run can kill the process that drives it, whatever Python does: a tool that crashes the
    interpreter, or that uses all the memory. So before a run goes on, its log gets a record of
    the pickup (``run_picked_up``). Only something done starts the count again: a model's reply, a
    tool's result, a person's decision. That a call starts, or what it has spent, does not: a run
    that kills its process can write that each time. The runs whose last pickup came to nothing
    go on one after another, the next one once the one before has got something done. They start once
    each of the other runs has got something done, or after 10 seconds. One that the next crash would
    set aside waits until no other run of the scan is at work. After 10 minutes it goes on beside
    them (10 minutes for all such runs of the scan together), and then that pickup does not count,
    since another run may cause the crash. Before all of these, one at a time, come the runs whose
    model has one of its ``MODEL_ATTEMPTS`` requests left, or two when the last pickup came to nothing:
    a crash of another run must not use those up. They hold up the others for 60 seconds, all of them
    together, and a WARNING names the one that is busy then. (With ``at_once=1`` a model call that never
    returns has the only place, so the others wait until it times out.) One with a single request left never
    starts beside others, and may have to wait for the next scan. After
    ``pickup_limit`` pickups in a row that count, a run is set aside: no scan picks it up, a WARNING
    names it each time, and ``set_aside`` lists it. ``try_again`` puts it back, and
    ``arun(run_id=...)`` drives it at any time. A pickup counts only when nobody came back from it:
    when the continuation raises (a service that a hook needs is down, say), or the scan is
    cancelled, the process is alive, so the scan takes the pickup back and the next one goes on
    with the run as before. What is left cannot be told apart: a crash, and a deploy that kills the
    process. A run whose process died under a pickup that counts is also set aside, whatever the count,
    when ``MODEL_ATTEMPTS`` leaves its model one last request: a crash in that one would end it for
    good. Something done in a child run, of the kind described above, counts for its parent too. When
    the child has a journal of its own, this holds for an ``Agent.as_tool`` only: that one is read
    there, and left out with a WARNING when a read takes longer than 5 seconds. A run that waits for
    an agent whose configuration a deploy changed goes on with the other agents it waits for. When
    none can go on, it is tried once, and after that only named in a WARNING.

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
        outage_wait: how many seconds to leave a run alone after its first failed model call, or
            the second one that ended with its process, 0 or more. 0: never wait, for a caller
            that knows the provider is back.
        pickup_limit: how many pickups in a row with nothing done set a run aside, 1 or more.
            None: never set one aside.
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
    if pickup_limit is not None:
        _check_pickup_limit(pickup_limit)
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
    # A run that waits for a person is not continued, but its log is read too: once it has its
    # answers, a call of it that a crash cut off goes on with the child run it had started.
    waiting = set(await _unfinished(journal)(paused=True)) - set(run_ids)
    slots = asyncio.Semaphore(at_once)
    suspects: dict[str, int] = {}  # the runs whose last pickup came to nothing, and their counts
    answered: set[str] = set()  # those of ``waiting`` that nobody needs to answer any more
    short: set[str] = set()  # the runs that go on before all others (_few_requests_left)
    late: list[str] = []  # those of them that could not
    own = _OwnJournals(journal)

    async def cut_off(run_id: str) -> set[str] | None:
        async with slots:
            try:
                log = await _read(journal, run_id)
                if run_id in waiting:
                    if not await _needs_a_person(log.state, agents, own):
                        answered.add(run_id)
                elif await _is_short_of_requests(journal, agents, log, own):
                    short.add(run_id)
                return _cut_off_calls(log, agents)
            except Exception as exc:
                _warn(_NOT_CONTINUED, run_id, exc)
                return None

    async def one(run_id: str, pickup: _Pickup) -> RunResult | None:
        async with slots:
            try:
                return await _continue(journal, agents, run_id, where, outage_wait, pickup)
            except _IsSuspect as exc:
                suspects[run_id] = exc.args[0]
                return None
            finally:
                pickup.seen.set()

    # Every log is read for its cut-off calls before any run goes on: once a parent has gone on,
    # its log no longer says whose child the other run was. A run whose log could not be read is
    # not continued, even if a second read would work: nobody knows which runs are its children,
    # so this scan may be driving one of them.
    async with asyncio.TaskGroup() as group:
        reads = {
            run_id: group.create_task(cut_off(run_id)) for run_id in [*run_ids, *sorted(waiting)]
        }
    calls = {run_id: keys for run_id, read in reads.items() if (keys := read.result()) is not None}
    parents = {key: run_id for run_id, keys in calls.items() for key in keys}
    for run_id in run_ids:
        if run_id in parents:
            logger.info(
                "run %r is left to run %r: a tool call of that run started it and was cut off",
                run_id,
                parents[run_id],
            )
    mine = sorted(calls.keys() - parents.keys() - (waiting - answered))
    tasks: dict[str, asyncio.Task[RunResult | None]] = {}

    def beside(run_id: str) -> list[asyncio.Task[RunResult | None]]:
        """The other runs that this scan drives right now."""
        return [task for other, task in tasks.items() if other != run_id and not task.done()]

    def pickup_of(run_id: str, *, suspect: bool) -> _Pickup:
        at_work = functools.partial(beside, run_id)
        return _Pickup(pickup_limit, suspect=suspect, beside=at_work, own=own, agents=agents)

    async def behind(run_id: str, pickup: _Pickup, until: float | None) -> None:
        """Wait until the run has got something done, or until the time is over, if there is one."""
        try:
            async with asyncio.timeout_at(until):
                await pickup.came_to_something(journal, agents, run_id, tasks[run_id])
        except TimeoutError:
            logger.warning(
                "run %r has got nothing done yet, and the runs behind it have waited long enough, so "
                "they go on beside it now. When one of them ends the process, that can use up a "
                "request of its model, which may have few left",
                run_id,
            )

    firsts = {run_id: pickup_of(run_id, suspect=False) for run_id in mine if run_id not in short}
    async with asyncio.TaskGroup() as group:
        # First the runs whose model has one or two requests left, each alone: a crash of another run
        # must not use those up. What they do next is ask, so the rest waits for one model call each,
        # but not for long: a model may never answer. Once one of them goes on beyond its call, or the
        # time is over, those behind it get a turn at the end.
        first_by = asyncio.get_running_loop().time() + _FEW_LEFT_S
        for run_id in mine:
            if run_id not in short:
                continue
            if beside(run_id) or asyncio.get_running_loop().time() > first_by:
                late.append(run_id)
            else:
                pickup = pickup_of(run_id, suspect=True)
                tasks[run_id] = group.create_task(one(run_id, pickup))
                await behind(run_id, pickup, first_by)
        tasks |= {run_id: group.create_task(one(run_id, firsts[run_id])) for run_id in firsts}
        # Then the runs that may have killed a scan, which are left out above, so that they take no
        # healthy one down with them: once each of those has got something done, or has had a while
        # to. The one with the fewest pickups goes first, and the next one once that has got something
        # done. So a run that takes hours does not hold up the rest. One that the next crash would set
        # aside waits longer, until it is alone, since that crash has to be its own. When it cannot
        # be alone in time, its pickup does not count (``_Pickup.count``). They share that time: with
        # many of them, each of its own would hold the last one up for hours.
        for pickup in firsts.values():
            await pickup.seen.wait()

        async def ahead() -> None:
            for run_id, pickup in firsts.items():
                if run_id not in suspects:
                    await pickup.came_to_something(journal, agents, run_id, tasks[run_id])

        order = [*sorted(suspects, key=lambda r: (suspects[r], r)), *late]
        if order:
            others = group.create_task(ahead())
            await asyncio.wait({others}, timeout=_HEAD_START_S)
        alone_by = asyncio.get_running_loop().time() + _ALONE_S
        for run_id in order:
            pickup = pickup_of(run_id, suspect=True)
            decides = run_id in late or pickup.is_last(suspects[run_id])
            if decides and (at_work := beside(run_id)):
                left = alone_by - asyncio.get_running_loop().time()
                await asyncio.wait(at_work, timeout=max(0.0, left))
            alone = decides and run_id not in late and not beside(run_id)
            tasks[run_id] = group.create_task(one(run_id, pickup))
            # Those that are late do not wait for ever for a model that never answers. But a run that
            # is alone because the next crash sets it aside has a minute, however late its turn came:
            # one that starts beside it could be the cause of that crash.
            soon = asyncio.get_running_loop().time() + (_FEW_LEFT_S if alone else _LOOK_S)
            limited = late and run_id != order[-1]
            await behind(run_id, pickup, max(alone_by, soon) if limited else None)
    return [result for run_id in mine if (result := tasks[run_id].result()) is not None]


async def set_aside(journal: Journal, *, pickup_limit: int = PICKUP_LIMIT) -> list[SetAside]:
    """The runs that ``scan`` with this ``pickup_limit`` no longer picks up, in order: each was
    picked up that many times in a row and got nothing done, or its process died until its model had
    one request left. A run that a worker drives right now is not one of them: to see that, this
    takes the lease of each for a moment. It writes nothing. A run whose log cannot be read is not
    one of them either: ``scan`` names it in a WARNING.

    It does not read the journal that an agent of the run has for itself, and ``scan`` does. So it can
    list a run whose agent there has got further since, which ``scan`` does go on with. And with a high
    limit it can miss one that ``scan`` sets aside, with a WARNING, for the requests of that agent."""
    _check_pickup_limit(pickup_limit)
    found = []
    for run_id in await _unfinished(journal)():
        try:
            log = await _read(journal, run_id)
            pickups, tries, counted = await _came_to_nothing(journal, log)
        except LogError as exc:
            _warn("run %r cannot be read: %s", run_id, exc)
            continue
        stopped = pickups >= pickup_limit or (counted and _has_one_try(pickups, tries))
        if stopped and not await _is_driven(journal, run_id):
            last = next(r for r in reversed(log.records) if isinstance(r.event, RunPickedUp))
            found.append(SetAside(run_id, pickups, last.at))
    return found


async def try_again(journal: Journal, run_id: str) -> None:
    """Put a run that was set aside back, so the next ``scan`` picks it up again: for once the
    cause is fixed (the tool, or the memory it may use). The run's count starts again from 0,
    in its log. (Not that of its model's requests: one that is set aside with its fifth cut off too
    ends with ``error`` when it goes on.) A run that has got something done since its last pickup, or that has ended, stays
    as it is. When its model calls were cut off, ``outage_wait`` still holds it back for a while:
    ``scan(..., outage_wait=0)`` goes on with it now.

    Raises ``ValueError`` for a run that does not exist, ``RunBusyError`` while somebody drives
    it, and ``ConfigError`` for a journal without ``lease()``."""
    if not isinstance(journal, LeasingJournal):
        raise ConfigError(f"{type(journal).__name__} has no lease(), so a run cannot be put back")
    if not await journal.load(run_id):  # read first: a lease can create a lock file
        raise ValueError(f"run {run_id!r} does not exist")
    async with journal.lease(run_id):
        log = await _read(journal, run_id)
        if log.pickups:
            put_back = RunPickedUp(pickups=0, child_records=0, attempt_id=uuid.uuid4().hex)
            record = Record(seq=len(log.records), at=time.time(), event=put_back)
            await journal.append(run_id, record)


async def deploy_check(journal: Journal, agents: Sequence[Agent]) -> list[str]:
    """The ids of the open runs that none of ``agents`` could continue, in order: the runs a
    deploy of these agents would strand. Runs that wait for a person count too, since the
    answer may come after the deploy, and so does a run whose log cannot be read.

    Pass every agent of the release, also one that only a tool of your own runs: a child run it
    cannot continue would fail inside its parent's tool. (The agents behind ``Agent.as_tool`` are
    found through the agents that have them.) Make the agents as the new release will (they need
    no ``journal=``) and run this against the live journal before the release. When it lists
    runs, let them finish on the old version first, or give the new release an agent with the old
    configuration as well. A run that waits for an agent whose run ended for want of budget, and
    that the new release could not open again, is listed too. A run is not listed because an agent
    that it calls lost its gate or an approval: until that agent's own run has begun, the rules of
    the new release hold for it. It only reads, so a run that starts after it is not covered: start
    none on the old version once you have checked."""
    every = _with_their_agents(agents)
    stranded = []
    for run_id in await _unfinished(journal)(paused=True):
        try:
            log = await _read(journal, run_id)
            agent = _agent_for(log.started, every)
            # An open run of an agent is in this list itself. One that has ended is not.
            fits = agent is not None and not await _strands(journal, agent, log)
        except LogError as exc:
            _warn("run %r cannot be read: %s", run_id, exc)
            fits = False
        if not fits:
            stranded.append(run_id)
    return stranded


def _check_pickup_limit(limit: int) -> None:
    if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
        raise ConfigError(f"pickup_limit must be a whole number, 1 or more, not {limit!r}")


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


def _cut_off_calls(log: _Log, agents: Sequence[Agent]) -> set[str]:
    """The idempotency keys of the calls that ``_cut_off`` finds."""
    return set(_cut_off(log, agents))


def _cut_off(log: _Log, agents: Sequence[Agent]) -> dict[str, ToolCall]:
    """The run's tool calls that a crash may have cut off, by idempotency key: every call
    of the last reply that has no result. Not only the ones with a ``tool_started``, which is
    written for a side effect alone: a plain ``@tool`` that was running leaves no trace. A
    call that a person was asked about is not one of them: it never runs again, and its
    result will be the answer. Its key still counts when a copy of it has yet to run."""
    state = log.state
    started, turn = state.started, state.last_turn
    if started is None or turn is None or state.finished is not None:
        return {}
    agent = _agent_for(started, agents)
    keys: dict[str, ToolCall] = {}
    for call in turn.pending:
        if call.id in state.outcome_requests:
            continue
        if (begun := state.started_calls.get(call.id)) is not None:
            keys[begun.idempotency_key] = call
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
        keys |= {idempotency_key(started.run_id, c.id, started.nonce): c for c in owners}
    return keys


async def _calls_to_repeat(log: _Log, agents: Sequence[Agent]) -> set[str]:
    """The keys of the cut-off calls whose tools run again when this run goes on: none when
    its agent would first ask a person what a call did, or end the run. A run that none of
    ``agents`` can continue may be one that a tool continues, so all of its calls count. A run that
    was cancelled goes on with those of its agents, to end them."""
    calls = _cut_off(log, agents)
    keys = set(calls)
    agent = _agent_for(log.started, agents)
    if not keys or agent is None:
        return keys
    if log.state.cancel_requested:
        toolbox = agent.toolbox
        return {key for key in keys if isinstance(toolbox.get(calls[key].name), AgentTool)}
    # The agent's own decision, so that this can never disagree with what arun does.
    action = await _next_step(agent, log.state)
    if isinstance(action, AwaitOutcome) and any(
        agent.toolbox.verifier(c.name) for c in action.calls
    ):
        return keys  # a tool's check may settle those calls, and then the others run
    return set() if isinstance(action, AwaitOutcome | Finish) else keys


async def _next_step(agent: Agent, state: RunState) -> Action:
    """What ``arun`` would do next with a run in this state."""
    with contextlib.suppress(TimeoutError):  # then every start of an agent counts
        async with asyncio.timeout(_OWN_JOURNAL_S):
            await agent._count_starts(state)
    return agent._decide(state, cancelled=False, now=time.time())


async def _only_asks(agent: Agent, state: RunState) -> bool:
    """Whether all that the run does next is to ask a person, for the first time, about agents that got
    nothing done in their last starts. Nothing that may have killed the process runs again then."""
    action = await _next_step(agent, state)
    return isinstance(action, AwaitOutcome) and all(
        isinstance(agent.toolbox.get(call.name), AgentTool)
        and call.id not in state.outcome_requests
        for call in action.calls
    )


async def _needs_a_person(
    state: RunState,
    agents: Sequence[Agent],
    own: _OwnJournals | None,
    *,
    cancelled: bool = False,
) -> bool:
    """Whether only a person can say something that the run itself waits for. A run that was
    cancelled waits for no approval any more: it ends. What an agent of it did
    (``Agent.as_tool``) needs no person once that agent's run has ended: its log says it, and the run
    reads it there when it goes on."""
    if any(call_id not in state.decisions for call_id in state.requested) and not (
        cancelled or state.cancel_requested
    ):
        return True
    asked = [call for call in state.cut_off_calls() if call.id in state.outcome_requests]
    if not asked:
        return False
    agent = _agent_for(state.started, _with_their_agents(agents))
    for call in asked:
        tool = agent.toolbox.get(call.name) if agent is not None else None
        if own is None or not isinstance(tool, AgentTool):
            return True
        try:
            its = await own.read(tool.agent.journal, state.started_calls[call.id].idempotency_key)
            if its.state.finished is None:
                return True
        except LogError:
            return True  # nobody can say
    return False


def _agent_for(started: RunStarted | None, agents: Sequence[Agent]) -> Agent | None:
    """The agent that can continue the run: the one with the configuration it started with. Only
    when no agent has it, one whose MCP servers changed since, with their tools as they were."""
    if started is None:
        return None
    for agent in agents:
        if agent.fingerprint == started.fingerprint:
            return agent
    fitting = (agent._as_started(started) for agent in agents)
    return next((agent for agent in fitting if agent is not None), None)


async def _strands(journal: Journal, agent: Agent, log: _Log) -> bool:
    """Whether the run waits for one that has ended because it had used up what its caller gave it,
    and that ``agent``, or an agent below it, could not open again: a deploy changed its
    configuration."""
    for key, call in _cut_off(log, [agent]).items():
        tool = agent.toolbox.get(call.name)
        if not isinstance(tool, AgentTool):
            continue
        try:
            child = await _read(journal, key)
        except LogError:
            continue  # nobody can say
        if child.started is None or _has_result(child, tool.agent):
            continue
        if tool.agent._as_started(child.started) is None:
            if child.state.finished is not None:
                return True
        elif await _strands(journal, tool.agent, child):
            return True
    return False


async def _held_by(
    journal: Journal,
    agents: Sequence[Agent],
    agent: Agent,
    log: _Log,
    outage_wait: float,
    own: _OwnJournals,
) -> str | None:
    """The id of a run that a deploy has left without an agent, when no cut-off call of this run can go
    on now: each waits for such a run, itself or through an agent below, or for a person, a provider,
    more budget, or its turn after such a call. None when one can, or when none waits for such a run."""
    held_by, turn = None, log.state.last_turn
    waits = {wait.run_id: wait for wait in log.state.child_waits.values()}
    pending = list(turn.pending) if turn is not None else []
    next_up = agent._batches(pending)[0] if pending else []  # these start before any other
    for key, call in _cut_off(log, [agent]).items():
        tool = agent.toolbox.get(call.name)
        if not isinstance(tool, AgentTool):
            if call in next_up:
                return None
            continue
        its_journal = tool.agent.journal
        try:
            child = await own.read(its_journal, key)
        except LogError:
            return None  # nobody can say
        if _has_result(child, tool.agent):
            return None  # it is stored before anything starts
        if call not in next_up:
            continue
        if child.started is None:
            return None
        if tool.agent._as_started(child.started) is None:
            found: str | None = key
        else:
            found = await _held_by(its_journal, agents, tool.agent, child, outage_wait, own)
            # One that ended for want of budget stays so while the caller has no more to give it.
            limits = agent._limits(log.state)
            ended = child.state.finished is not None
            if not found and not (ended and left_for_agents(log.state, limits, call.id, 1) == 0):
                wait = waits.get(key)
                async with asyncio.timeout(own.limit(journal)):
                    if not wait or not await _child_left(journal, agents, wait, outage_wait, own):
                        return None
        held_by = held_by or found
    return held_by


async def _held_for_good(
    journal: Journal,
    agents: Sequence[Agent],
    agent: Agent,
    log: _Log,
    outage_wait: float,
    own: _OwnJournals,
) -> str | None:
    """``_held_by`` for a run that a scan would go on with, whose next step may be to stop. A cancel
    goes through. At a spent budget it ends too, but for one thing: an agent that was kept from acting
    has to be told so again (``Agent._put_off_again``), and a changed one refuses."""
    if log.state.cancel_requested or await agent._caller_stopped(log.state):
        return None
    if isinstance(await _next_step(agent, log.state), Finish):
        kept = {w.run_id for w in log.state.child_waits.values() if w.note == NOT_STARTED}
        for key, call in _cut_off(log, [agent]).items():
            tool = agent.toolbox.get(call.name)
            if key in kept and isinstance(tool, AgentTool):
                child = (await own.read(tool.agent.journal, key)).started
                if child is not None and tool.agent._as_started(child) is None:
                    return key
        return None
    return await _held_by(journal, agents, agent, log, outage_wait, own)


def _has_result(child: _Log, agent: Agent) -> bool:
    """Whether the run is over for the call that started it, and not only out of money."""
    ended = child.state.finished is not None
    return ended and not stopped_by_its_caller(child.state, agent.limits)


async def _check_free(journal: LeasingJournal, agents: Sequence[Agent], run_id: str) -> None:
    """Raise ``RunBusyError`` when somebody holds the lease of this run, or of a run that a
    call it will repeat may have started, or of one that such a run started in its turn.

    Each lease is taken for a moment, since a journal has no other way to say that it is free,
    and the parent's is held meanwhile: nobody can then drive the parent, so no tool of it can
    find its child busy because of this check. A call that started no run is checked like one
    that did. A worker that died before the child's first record left a lease and no log."""
    async with journal.lease(run_id):
        log = await _read(journal, run_id)
        for key in sorted(await _calls_to_repeat(log, agents)):
            try:
                await _check_free(journal, agents, key)
            except LogError:  # a cancelled run ends all the same: it asks a person about that call
                if not log.state.cancel_requested:
                    raise


async def _is_driven(journal: Journal, run_id: str) -> bool:
    """Whether somebody holds the run's lease right now. False when nobody can say, as for a process
    that may only read the store."""
    if not isinstance(journal, LeasingJournal):
        return False
    try:
        async with journal.lease(run_id):
            return False
    except RunBusyError:
        return True
    except StorageError:
        return False


class _IsSetAside(Exception):
    """The run was picked up too many times in a row, or has one request to its model left at most, so
    this scan does not go on with it. Its argument: the reason."""


class _IsSuspect(Exception):
    """An earlier scan picked the run up, or another one just now, and the run itself has got nothing
    done since. (Or the first crash would set it aside already.) So this scan goes on with it last,
    with the others that may kill it. Its argument: how many pickups in a row came to nothing."""


class _Pickup:
    """One pickup of one run by this scan: counted before the run goes on, and taken back when
    the run stopped without stopping the process. ``beside``: the other runs that the scan drives
    right now. ``suspect``: the scan drives the run as one that may kill it, so it starts no other
    one until this one has got something done."""

    def __init__(
        self,
        limit: int | None,
        *,
        suspect: bool,
        own: _OwnJournals | None = None,
        beside: Callable[[], Sequence[object]] = tuple,
        agents: Sequence[Agent] = (),
    ) -> None:
        self.limit, self.suspect, self.own, self.beside = limit, suspect, own, beside
        self.agents = agents
        self.child_records = 0  # see _below
        self.child_tries = 0
        self.before = 0  # how many pickups in a row had come to nothing before this one
        self.only_asks = False  # see _only_asks
        self.written: RunPickedUp | None = None
        self.seen = asyncio.Event()  # the scan has gone on with the run by now, or left it

    async def count(self, run: _Run) -> None:
        """Count this pickup in the run's log, before anything else happens. Called under the
        run's lease, so no two scans count at the same moment, and none passes the limit.

        One that could set the run aside counts only when no other run is at work: a crash would else
        be held against this run alone. That is the last one before the limit, and one whose request
        leaves the model a last one. The record is written all the same. When its request would be the
        last, the run does not go on beside others at all: a later scan begins with it."""
        if run.state.finished is not None:
            return  # another worker drove it that far since this scan read it: nothing goes on
        # (A run that waits for its agents goes on: it asks them again.)
        if not run.state.child_waits and await _needs_a_person(run.state, self.agents, self.own):
            return  # the same
        last = last_pickup(run.state.events)
        self.before = before = _in_a_row(last, self.child_records)
        tries = max(run.state.unanswered_requests, self.child_tries)
        self.check(last, before, tries, _counted(run.state.events))
        # The runs that start first do not have the time to themselves: others join them.
        beside = bool(self.beside()) or not self.suspect
        if beside and tries >= MODEL_ATTEMPTS - 1:
            raise RunBusyError(
                "its model has one request left at most, which a crash of another run must not use "
                "up, so it goes on only while no other run does: the next scan begins with it"
            )
        counts = not (beside and (self.is_last(before) or tries >= MODEL_ATTEMPTS - 2))
        self.written = self._event(before + 1 if counts else before)
        await run.append(self.written)
        self.seen.set()

    def is_last(self, before: int) -> bool:
        """Whether one more pickup after ``before`` that came to nothing would set the run aside."""
        return self.limit is not None and before + 1 >= self.limit

    def check(self, last: RunPickedUp | None, before: int, tries: int, counted: bool) -> None:
        """Whether the run may go on now, when ``before`` pickups in a row came to nothing and
        ``last`` was the last one. Raises ``_IsSetAside`` or ``_IsSuspect`` when not. (A child of the
        run may have got something done since ``last``: then ``before`` is 0.) ``tries``: how many
        requests in a row its model, or that of a child run, has not answered. ``counted``:
        whether ``last`` was.

        A run that only asks a person now (``only_asks``) goes on once more than the limit says."""
        if self.limit is not None and not (self.only_asks and before <= self.limit):
            left = ""
            if tries >= MODEL_ATTEMPTS:
                left = (
                    f"its model did not answer {tries} requests in a row and has none left, so it "
                    "ends with an error once somebody goes on with it"
                )
            elif tries == MODEL_ATTEMPTS - 1:
                left = (
                    f"its model did not answer {tries} requests in a row and has one left: if that "
                    "is cut off too, the run ends with an error for good"
                )
            if before >= self.limit:
                raise _IsSetAside(
                    f"it was picked up {before} times in a row and the process ended each time "
                    "before it got anything done, so it may be what killed it"
                    + (left and f"; {left}")
                )
            if counted and _has_one_try(before, tries):
                raise _IsSetAside(
                    "the process ended when a scan last went on with it, before it got anything "
                    f"done, and {left}"
                )
        if self.suspect:
            return
        if (last is not None and last.pickups) or self.is_last(before):
            raise _IsSuspect(before)

    async def came_to_something(
        self,
        journal: Journal,
        agents: Sequence[Agent],
        run_id: str,
        drive: asyncio.Task[RunResult | None],
    ) -> None:
        """Wait until the logs say that the run got something done since this pickup, itself or in a
        child run, or until ``drive`` is over."""
        while not (await asyncio.wait({drive}, timeout=_LOOK_S))[0]:
            try:
                # The count in the record does not tell: a pickup that is not counted can say 0.
                log = await _read(journal, run_id)
                last = log.last_pickup
                if self.written and (
                    last is None
                    or _got_further(last, (await _below(journal, log, agents, self.own))[0])
                ):
                    return
            except Exception as exc:  # what is wrong with it, its drive says
                logger.debug("run %r cannot be read: %s", run_id, _redact_urls(str(exc)))

    async def take_back(self, journal: LeasingJournal, run_id: str) -> None:
        """Set the count back to what it was, unless the run got something done since, or
        somebody else has it: then there is nothing to take back. It never raises for a
        journal that fails (a full disk): the pickup counts then, which only delays the run."""
        counted = self.written
        if counted is None or counted.pickups == self.before:
            return  # it was never counted
        try:
            async with asyncio.timeout(_TAKE_BACK_S), journal.lease(run_id):
                log = await _read(journal, run_id)
                if log.last_pickup == counted:  # its attempt_id is this pickup's
                    event = self._event(self.before)
                    await journal.append(
                        run_id, Record(seq=len(log.records), at=time.time(), event=event)
                    )
        except RunBusyError:
            pass
        except Exception as exc:
            _warn("the pickup of run %r counts, though it only stopped: %s", run_id, exc)

    def _event(self, pickups: int) -> RunPickedUp:
        return RunPickedUp(
            pickups=pickups, child_records=self.child_records, attempt_id=uuid.uuid4().hex
        )


def _in_a_row(last: RunPickedUp | None, child_records: int) -> int:
    """How many pickups in a row came to nothing, when ``last`` was the last one. The count starts
    again when a child run that the run waits for got further since."""
    if last is None or _got_further(last, child_records):
        return 0
    return last.pickups


def _got_further(last: RunPickedUp, child_records: int) -> bool:
    """Whether a child run that the run waits for got something done since ``last``. (Fewer records
    than then: some of them are in the journal of an agent, which the caller has not read.)"""
    return child_records > last.child_records


def _has_one_try(pickups: int, tries: int) -> bool:
    """Whether ``pickups`` in a row came to nothing, and ``tries`` requests in a row, of the run or of
    a child run, have left its model one last one. A crash in that one would end the run with
    ``error``, which nobody can open again. A high limit does not stop the run before that."""
    return pickups > 0 and tries >= MODEL_ATTEMPTS - 1


def _counted(events: Sequence[Event]) -> bool:
    """Whether the last pickup counts, when nothing was done since: its number is above that of the
    one before. One beside other runs repeats the number, and one that was taken back lowers it."""
    last = last_pickup(events)
    if last is None:
        return False
    for event in reversed(
        events[: events.index(last)]
    ):  # its attempt_id makes it unlike the others
        if is_progress(event):
            break
        if isinstance(event, RunPickedUp):
            if event.child_records != last.child_records:
                break  # something was done in a child run: the count had started again
            return last.pickups > event.pickups
    return last.pickups > 0


def _few_requests_left(last: RunPickedUp | None, child_records: int, tries: int) -> bool:
    """Whether a scan begins with the run, alone, since the requests of its model are nearly used up:
    before the last one, and before the one ahead of that when ``last`` came to nothing, counted or
    not. (After failures that the process outlived, as in an outage, there can be many such runs. So
    those go on side by side until the last request.)"""
    if tries >= MODEL_ATTEMPTS - 1:
        return True
    came_to_nothing = last is not None and not _got_further(last, child_records)
    return came_to_nothing and tries >= MODEL_ATTEMPTS - 2


async def _is_short_of_requests(
    journal: Journal, agents: Sequence[Agent], log: _Log, own: _OwnJournals
) -> bool:
    """``_few_requests_left`` of a run as its log and those of its child runs are now."""
    child_records, tries = await _below(journal, log, agents, own)
    tries = max(tries, log.state.unanswered_requests)
    return _few_requests_left(log.last_pickup, child_records, tries)


async def _came_to_nothing(
    journal: Journal, log: _Log, agents: Sequence[Agent] = (), own: _OwnJournals | None = None
) -> tuple[int, int, bool]:
    """How many pickups in a row came to nothing (``_in_a_row``), how many requests in a row had no
    answer, and ``_counted``, of a run as its log and those of its child runs are now."""
    if not log.pickups:
        return 0, 0, False
    child_records, tries = await _below(journal, log, agents, own)
    pickups = _in_a_row(log.last_pickup, child_records)
    tries = max(log.state.unanswered_requests, tries)
    return pickups, tries, _counted(log.state.events)


async def _below(
    journal: Journal, log: _Log, agents: Sequence[Agent] = (), own: _OwnJournals | None = None
) -> tuple[int, int]:
    """What the logs say of the runs that this run's cut-off calls may have started, and of the runs
    that those started in their turn: how many records say that something was done (``is_progress``),
    and the most requests in a row that a model of theirs has not answered. A log that cannot be read
    is left out: ``scan`` warns of it. ``agents``: those of the scan, and the run of one behind an
    ``Agent.as_tool`` that has a journal of its own is looked up there. ``set_aside`` has none."""
    done = tries = 0
    own = own or _OwnJournals(journal)
    agent = _agent_for(log.started, agents)
    for key, call in sorted(_cut_off(log, agents).items()):
        tool = agent.toolbox.get(call.name) if agent is not None else None
        behind = [tool.agent] if isinstance(tool, AgentTool) else []
        its_journal = behind[0].journal if behind else journal
        try:
            child = await own.read(its_journal, key)
            below = await _below(its_journal, child, [*behind, *agents] if agents else (), own)
            done += sum(is_progress(record.event) for record in child.records) + below[0]
            tries = max(tries, child.state.unanswered_requests, below[1])
        except LogError:
            continue
    return done, tries


def _outage_left(log: _Log, outage_wait: float) -> float:
    """How many seconds a run must still be left alone, because its last model call failed in a
    way that may pass, or ended with its process, and asking again too soon would waste one of
    its attempts. 0: go on."""
    beside = RunPickedUp | ToolSpent  # a thread of an earlier turn can report a cost at any time
    last = next((r for r in reversed(log.records) if not isinstance(r.event, beside)), None)
    if last is None or last.at is None:
        return 0.0
    cut_off = isinstance(last.event, ModelRequested | CompactionRequested)
    failed = isinstance(last.event, ModelFailed | CompactionFailed) and last.event.retryable
    if not (cut_off or failed):
        return 0.0
    state = log.state
    requests, attempts = state.unanswered_requests, MODEL_ATTEMPTS
    if isinstance(last.event, CompactionRequested | CompactionFailed):
        # asked for a number of times of its own (ADR 0011)
        requests, attempts = state.compaction_tries, COMPACTION_ATTEMPTS
    if requests >= attempts:
        return 0.0  # no request is left to save: going on only writes how the run ended
    waits = requests - 1 if cut_off else requests
    if waits == 0:
        return 0.0  # one crash: most happen once, and the run should not wait for it
    # abs: the record may have been written by a machine whose clock is ahead. A little ahead,
    # it is a recent one; a year ahead, it must not hold the run for a year.
    elapsed = abs(time.time() - last.at)
    return max(0.0, outage_wait * _WAIT_GROWTH ** (waits - 1) - elapsed)


async def _asks_left(
    journal: Journal, agents: Sequence[Agent], log: _Log, outage_wait: float
) -> float:
    """``_outage_left`` of the run, or of a run that a call it will repeat had started, if that
    has to wait longer: it asks its model again as soon as its parent goes on. The agents that the
    run waits for are not looked at: ``_children_left`` has."""
    if log.state.cancel_requested:
        return 0.0  # it asks no model again
    left = _outage_left(log, outage_wait)
    waits = {child.run_id for child in log.state.child_waits.values()}
    for key in sorted(await _calls_to_repeat(log, agents) - waits):
        child = await _read(journal, key)
        left = max(left, await _asks_left(journal, agents, child, outage_wait))
    return left


async def _children_left(
    journal: Journal,
    agents: Sequence[Agent],
    state: RunState,
    outage_wait: float,
    own: _OwnJournals,
    *,
    cancelled: bool = False,
) -> float:
    """How many seconds a run that waits for its agents must still be left alone: until the
    first of them may go on, by its own log. 0: go on now. Infinite: they all wait for a person.
    ``cancelled``: a run above was cancelled, so its agents end as soon as they can."""
    ends = cancelled or state.cancel_requested
    left = [
        await _child_left(journal, agents, wait, outage_wait, own, cancelled=ends)
        for wait in state.child_waits.values()
    ]
    return min(left, default=0.0)


async def _child_left(
    journal: Journal,
    agents: Sequence[Agent],
    child: WaitingChild,
    outage_wait: float,
    own: _OwnJournals,
    *,
    cancelled: bool = False,
) -> float:
    log = await _read(journal, child.run_id)
    if not log.records:  # in a journal of its own: only what the parent last heard is known here
        ends = cancelled and child.stop_reason is StopReason.NEEDS_APPROVAL
        return math.inf if child.stop_reason in _FOR_A_PERSON and not ends else 0.0
    state = log.state
    if state.finished is not None:
        return 0.0
    left = await _children_left(journal, agents, state, outage_wait, own, cancelled=cancelled)
    if not state.child_waits and await _needs_a_person(state, agents, own, cancelled=cancelled):
        left = math.inf
    if left == math.inf or cancelled:
        return left  # it waits for a person, whatever its other agents do
    return max(left, await _asks_left(journal, agents, log, outage_wait))


async def _check_pickups(
    journal: LeasingJournal, agents: Sequence[Agent], run_id: str, pickup: _Pickup, log: _Log
) -> None:
    """``pickup.check`` for a run as it is in ``log``. A worker that drives the run right now has
    counted its own pickup, and got nothing done yet: so a run is set aside only when its lease is
    free. Raises ``RunBusyError`` when it is not."""
    try:
        pickup.check(log.last_pickup, *await _came_to_nothing(journal, log, agents, pickup.own))
    except _IsSetAside:
        async with journal.lease(run_id):
            log = await _read(journal, run_id)
            pickup.check(log.last_pickup, *await _came_to_nothing(journal, log, agents, pickup.own))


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
    pickup: _Pickup,
) -> RunResult | None:
    """Continue one run, or return None when there is nothing to do or it cannot be done. Raises
    ``_IsSuspect`` when it can, but not now. Most open runs wait, so what they wait for is looked at
    before anything that takes longer."""
    try:
        log = await _read(journal, run_id)
        started = log.started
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
        own = pickup.own or _OwnJournals(journal)
        left = await _children_left(journal, agents, log.state, outage_wait, own)
        if left == math.inf:
            return None  # an agent it runs waits for a person
        if log.pickups:  # a run that is set aside is named now, not after its wait
            pickup.only_asks = await _only_asks(agent, log.state)
            await _check_pickups(journal, agents, run_id, pickup, log)
        if (left := max(left, await _asks_left(journal, agents, log, outage_wait))) > 0:
            logger.info("run %r waits %.0f s more before its model is asked again", run_id, left)
            return None
        # Its last record need not be the pause: another call of the turn may have ended after
        # it, or a person may have decided only some of the calls.
        if log.state.finished is not None:
            return None  # by another worker, since this scan listed it
        if not log.state.child_waits and await _needs_a_person(log.state, agents, own):
            return None
        if isinstance(log.records[-1].event, RunPickedUp) and (
            held_by := await _held_for_good(journal, agents, agent, log, outage_wait, own)
        ):
            # Another try would only leave two records more in its log, at each scan.
            logger.warning(
                "run %r was not continued: it waits for run %r, and the agent that its tool runs no "
                "longer has the configuration which that one started with (see deploy_check). Only a "
                "version that has it can go on with that run, or end it if it is open. Until it is "
                "over, a cancel does not end this run either",
                run_id,
                held_by,
            )
            return None
        pickup.child_records, pickup.child_tries = await _below(journal, log, agents, pickup.own)
        if await _calls_to_repeat(log, agents):
            await _check_free(journal, agents, run_id)
        try:
            result = await agent._drive(run_id, opened=pickup.count)
            if pickup.written is not None and last_pickup(result.events) == pickup.written:
                # It came back with nothing done, as when an agent it runs, with a journal of
                # its own, still waits for its provider: no reason to set it aside.
                await pickup.take_back(journal, run_id)
            return result
        except (Exception, asyncio.CancelledError):
            # This process is alive, so the run did not kill it. (A SystemExit is not caught:
            # it is about to end the process, like a crash.)
            await pickup.take_back(journal, run_id)
            raise
    except _IsSuspect:
        raise
    except _IsSetAside as exc:
        logger.warning(
            "run %r is set aside: %s. Look at the last call in its log, then put it back with "
            "recovery.try_again",
            run_id,
            exc.args[0],
        )
        return None
    except RunBusyError as exc:
        # Another worker drives it, or a child of it, right now, or died so lately that its
        # lease still runs: the next scan looks again.
        logger.info("run %r is left alone: %s", run_id, exc)
        return None
    except Exception as exc:
        _warn(_NOT_CONTINUED, run_id, exc)
        return None
