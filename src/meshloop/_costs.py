"""What tool calls say they spent, from the moment they say it until it is in the run's log.

A tool reports from its own thread, and that thread can outlive the call: Python cannot stop one
that passed its timeout. A hook reports beside the call, and a task that a tool left behind
reports whenever it likes. So each run has one ``RunCosts`` per process, which hears of every
amount, and ``Agent.arun`` writes down what no result holds before it decides on the next step. An
amount that comes in while no ``arun`` drives the run waits here for the next one.

An amount leaves this list only once the log holds it. Reading it (``take``) is not enough: the
write can fail, or be cancelled. Then the next ``arun`` writes it. A write that failed may have
landed all the same, so each amount remembers the records that were to hold it, and the next
``arun`` looks for them in the log first: nothing is lost, and nothing is counted twice.

While a call runs, the run's log gets what it reports at once (``AtOnce``), and not only with the
call's result: a process that is killed in between would take the amount with it (COST-N2).

Once the run has ended its log takes nothing more: a later amount is refused, and the caller logs
it, so that money never goes missing without a word. A run that ended at a limit and goes on
because somebody raised that limit takes amounts again (``go_on``). Only the log says which of the
two it is: another process may have raised the limit, or a write that failed here may have landed.
So each ``arun`` that reads the log says what it found.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import contextlib
import decimal
import logging
import math
import os
import threading
import weakref
from collections.abc import Awaitable, Callable, Generator, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .events import Record, ToolFinished, ToolOutputStored, ToolSpent

logger = logging.getLogger("meshloop.tools")

# What a call says it spent: USD (None: an amount it does not know), and the run it started
# that spent it (None: the call itself).
ToolCost = tuple[float | None, str | None]

# How many runs with an amount that is not in their log are remembered. Each is one that stopped
# in this process and did not go on here, so the oldest is the least likely to.
_MOST_WAITING = 50_000

# How long a tool's thread waits for the log to hold what it has reported. A disk that takes longer
# must not hold the tool up: the amount is kept here meanwhile, as before.
_STORE_WAIT_S = 5.0
# The least time between two writes of what async code reports without waiting for it. What comes
# meanwhile goes into one record, so a tool that reports in a loop does not flood the log.
_STORE_PAUSE_S = 0.05

# One lock for all of it. It is held for a few instructions, by the event loop and by the tools'
# threads, so an amount is never between two owners.
_lock = threading.Lock()


@dataclass(slots=True, eq=False)
class Amount:
    """One amount that was taken to be written down, until the log holds it."""

    turn: int
    call_id: str
    usd: float | None
    child_run_id: str | None
    tried: list[Record] = field(default_factory=list)  # the records that were to hold it


class CallCosts:
    """What one call has reported and nobody has read yet: ``take`` hands each amount out once,
    whichever thread reported it. Without a ``run``, only its owner reads it. ``at_once``: what
    stores a report right away, while the call runs; None at any other time."""

    __slots__ = ("_copy", "_own", "_run", "_runs", "at_once", "call_id", "turn")

    def __init__(
        self, run: RunCosts | None = None, turn: int = 0, call_id: str = "", *, copy: bool = False
    ) -> None:
        self.turn, self.call_id = turn, call_id
        self._run = run
        self._copy = copy  # of a context: nobody will ever read it
        self._own: float | None = 0.0
        self._runs: dict[str, float | None] = {}
        self.at_once: AtOnce | None = None

    @property
    def is_copy(self) -> bool:
        """Whether this belongs to a copy of a call's context, which is tied to no run."""
        return self._copy

    def add(self, usd: float | None, child_run_id: str | None) -> bool:
        """Note an amount. False: too late, or on a copy, so nobody will count it."""
        with _lock:
            if self._copy or (self._run is not None and self._run.ended):
                return False
            if child_run_id is not None:
                self._runs[child_run_id] = usd  # all that run has cost: the last report counts
            else:
                self._own = _sum(self._own, usd)
            dropped = self._run._hear(self) if self._run is not None else []
        _log_dropped(dropped, "too many runs stopped in this process and never went on")
        return True

    def take(self) -> tuple[ToolCost, ...]:
        with _lock:
            costs = self._take()
            if self._run is not None:
                self._run._taken(self, costs)
            return costs

    def _take(self) -> tuple[ToolCost, ...]:
        own, runs = self._own, self._runs
        self._own, self._runs = 0.0, {}
        costs: list[ToolCost] = [(own, None)] if own != 0.0 else []
        return (*costs, *((usd, run_id) for run_id, usd in runs.items()))


class Stored:
    """What ``report_cost`` returns. A tool's thread need not look at it: by then the log holds the
    amount. Async code cannot be held up that way, so there the write starts at once and
    ``await ctx.report_cost(...)`` goes on when it is done. It never raises: a log that cannot be
    written is the run's problem, and the amount is kept for the next ``arun``."""

    __slots__ = ("_at_once",)

    def __init__(self, at_once: AtOnce | None = None) -> None:
        self._at_once = at_once

    def __await__(self) -> Generator[Any, None, None]:
        if self._at_once is not None:
            yield from asyncio.wrap_future(self._at_once.now()).__await__()


class AtOnce:
    """Stores what running calls report as soon as they report it, one write after another. It
    belongs to one step of one run, on that run's event loop; ``soon``, ``now`` and ``wait`` may be
    called from any thread. ``write`` stores every amount that nobody has taken yet."""

    def __init__(self, write: Callable[[], Awaitable[None]]) -> None:
        self.failed: BaseException | None = None  # the first write that failed: no other is tried
        self._write = write
        self._loop = asyncio.get_running_loop()
        self._task: asyncio.Task[None] | None = None
        self._waiting: list[concurrent.futures.Future[None]] = []
        self._more = False
        self._hurry = asyncio.Event()  # somebody waits, so the pause between writes ends
        self._closed = False
        self._slow = False  # a write took too long for a thread that waited: the next one does not

    def soon(self) -> None:
        """Have what was reported stored, without waiting for it."""
        with contextlib.suppress(RuntimeError):  # the loop is closed, and the run with it
            self._loop.call_soon_threadsafe(self._begin, None)

    def now(self) -> concurrent.futures.Future[None]:
        """Done once what was reported before this call is stored, or cannot be."""
        done: concurrent.futures.Future[None] = concurrent.futures.Future()
        try:
            self._loop.call_soon_threadsafe(self._begin, done)
        except RuntimeError:
            done.set_result(None)
        return done

    def wait(self) -> None:
        """``now``, for a thread that has no event loop to hold up."""
        done = self.now()
        if self._slow:
            return
        try:
            done.result(timeout=_STORE_WAIT_S)
        except TimeoutError:
            self._slow = True

    async def close(self) -> None:
        """No more after this. What is being written now is written to its end; an amount that
        nobody has taken by then waits for whoever stores the costs of the step."""
        self._closed = True
        self._hurry.set()
        if self._task is not None:
            try:
                await asyncio.wait({self._task})
            except asyncio.CancelledError:  # a second cancel: do not wait for a slow disk
                if self._task is not None:
                    self._task.cancel()
                raise

    # These run on the event loop.

    def _begin(self, done: concurrent.futures.Future[None] | None) -> None:
        if self._closed or self.failed is not None:
            _settle([done] if done is not None else [])
            return
        if done is None:
            self._more = True
        else:
            self._waiting.append(done)
            self._hurry.set()
        if self._task is None:
            self._task = self._loop.create_task(self._store())

    async def _store(self) -> None:
        batch: list[concurrent.futures.Future[None]] = []
        try:
            while (self._waiting or self._more) and self.failed is None and not self._closed:
                batch, self._waiting, self._more = self._waiting, [], False
                self._hurry.clear()
                try:
                    await self._write()
                except Exception as exc:
                    self.failed = exc
                _settle(batch)
                if not self._waiting and not self._closed:
                    with contextlib.suppress(TimeoutError):
                        async with asyncio.timeout(_STORE_PAUSE_S):
                            await self._hurry.wait()
        finally:
            _settle([*batch, *self._waiting])
            self._waiting, self._task = [], None


def _settle(waiting: Sequence[concurrent.futures.Future[None]]) -> None:
    for done in waiting:
        # Already done: whoever waited gave up, or it was settled before.
        with contextlib.suppress(concurrent.futures.InvalidStateError):
            done.set_result(None)


class RunCosts:
    """Every amount of one run that its log does not hold yet."""

    def __init__(self) -> None:
        self.ended = False
        self._open_at = 0  # how many records the log had when it was last open, or may have been
        self._unread: dict[CallCosts, None] = {}  # in the order they first reported
        self._unstored: list[Amount] = []  # taken, and in no record yet: oldest first

    def call(self, turn: int, call_id: str) -> CallCosts:
        """Where one context of a call reports to."""
        return CallCosts(self, turn, call_id)

    def take_all(self) -> tuple[Amount, ...]:
        """Every amount there is at this moment. What a thread reports while they are being
        written waits for the next time, so a tool that never stops reporting cannot hold up
        the run. Only for a time when no call holds an outcome that it has yet to store."""
        with _lock:
            for costs in list(self._unread):
                self._taken(costs, costs._take())
            return tuple(self._unstored)

    def take_unread(self) -> tuple[Amount, ...]:
        """What was reported and nobody has taken, and only that: a call that has ended may hold an
        outcome with an amount in it, which its result will store."""
        with _lock:
            before = len(self._unstored)
            for costs in list(self._unread):
                self._taken(costs, costs._take())
            return tuple(self._unstored[before:])

    def writing(self, record: Record, event: ToolFinished | ToolOutputStored | ToolSpent) -> None:
        """``record`` is about to be written, and holds what ``event`` says was spent."""
        said = (event.turn, event.call_id, event.cost_usd, event.child_run_id)
        with _lock:
            for amount in self._unstored:
                if (amount.turn, amount.call_id, amount.usd, amount.child_run_id) == said:
                    amount.tried.append(record)
                    return

    def stored(self, records: Sequence[Record]) -> None:
        """The log holds these records: forget the amounts that are in them."""
        with _lock:
            if any(amount.tried for amount in self._unstored):
                log = {record.seq: record for record in records}
                for amount in list(self._unstored):
                    if any(log.get(record.seq) == record for record in amount.tried):
                        self._drop(amount)

    def known(self, child_run_id: str, total: float | None) -> None:
        """The log says that this run has cost ``total``: forget what says the same, or less. A
        run's cost only grows, so less is older, and written now it would take money back."""
        with _lock:
            for amount in list(self._unstored):
                usd = amount.usd
                older = usd is not None and total is not None and usd < total
                if amount.child_run_id == child_run_id and (usd == total or older):
                    self._drop(amount)

    def end(self, records: int, *, sure: bool = False) -> None:
        """The log, of so many records, takes no more: name what is not in it, and refuse what
        still comes. Not when it was open with more records than that: who only asks about a run
        that has ended holds no lease, so somebody may have raised its limits and gone on
        meanwhile. ``sure``: nobody can have."""
        with _lock:
            if records < self._open_at and not sure:
                return
            self.ended = True
            dropped = self._forget()
        _log_dropped(dropped, "its run has ended")

    def go_on(self, records: int) -> None:
        """The log, of so many records, is open: it takes amounts, also if the run had ended."""
        with _lock:
            self.ended, self._open_at = False, records

    # These hold ``_lock`` already.

    def _hear(self, costs: CallCosts) -> list[_Dropped]:
        self._unread[costs] = None
        _waiting[self] = None
        return next(iter(_waiting))._forget() if len(_waiting) > _MOST_WAITING else []

    def _taken(self, costs: CallCosts, amounts: tuple[ToolCost, ...]) -> None:
        self._unread.pop(costs, None)
        if not self.ended:
            self._unstored += [Amount(costs.turn, costs.call_id, *amount) for amount in amounts]
        self._rest()

    def _drop(self, amount: Amount) -> None:
        self._unstored.remove(amount)
        self._rest()

    def _rest(self) -> None:
        if not self._unread and not self._unstored:
            _waiting.pop(self, None)

    def _forget(self) -> list[_Dropped]:
        dropped = [(amount.call_id, amount.usd) for amount in self._unstored]
        dropped += [(c.call_id, usd) for c in self._unread for usd, _run_id in c._take()]
        self._unstored, self._unread = [], {}
        _waiting.pop(self, None)
        return dropped


_Dropped = tuple[str, float | None]  # a call's id, and the amount

# ``_runs`` finds a run's costs again for as long as somebody can still report to them: a context
# that a thread holds keeps them alive. ``_waiting`` keeps those with an amount that is in no log.
_runs: weakref.WeakValueDictionary[tuple[str, str], RunCosts] = weakref.WeakValueDictionary()
_waiting: dict[RunCosts, None] = {}  # insertion order: oldest first


def costs_of(run_id: str, nonce: str) -> RunCosts:
    """The costs of this run in this process, the same object for every ``arun`` of it. Two
    journals over the same files are common, so the journal is no part of the key: copies of one
    log that go on side by side in one process share their costs (DESIGN.md, "Usage and cost")."""
    with _lock:
        found = _runs.get((run_id, nonce))
        if found is None:
            found = _runs[run_id, nonce] = RunCosts()
        return found


def _after_fork_in_child() -> None:
    """In a child made by ``os.fork()``: a lock that another thread held at the fork would never be
    released there. The amounts stay the parent's, which writes them. A context that came along
    reports to no run here, so what it reports is logged (CHAOS-8)."""
    global _lock, _runs, _waiting
    _lock = threading.Lock()
    for costs in [*_runs.values(), *_waiting]:
        costs.ended = True
    _runs, _waiting = weakref.WeakValueDictionary(), {}


if hasattr(os, "register_at_fork"):  # not on Windows
    os.register_at_fork(after_in_child=_after_fork_in_child)


def _log_dropped(dropped: list[_Dropped], why: str) -> None:
    for call_id, usd in dropped:
        log_uncounted(usd, call_id, why)


def log_uncounted(usd: float | None, call_id: str, why: str) -> None:
    logger.warning(
        "call %r reported a cost of %s that no run counts: %s", call_id, _shown(usd), why
    )


def log_unstored(amount: Amount, run_id: str) -> None:
    logger.warning(
        "run %r stopped before its log held a cost of %s that call %r reported. This process "
        "keeps the amount, and writes it down when the run goes on here. If the run goes on in "
        "another process, it is not counted",
        run_id,
        _shown(amount.usd),
        amount.call_id,
    )


def _shown(usd: float | None) -> str:
    return "an unknown amount" if usd is None else f"${usd:g}"


def _sum(before: float | None, usd: float | None) -> float | None:
    """The two together. A sum past what a float can hold is unknown, as an infinite cost is."""
    if before is None or usd is None:
        return None
    total = before + usd
    return total if math.isfinite(total) else None


def checked_cost(usd: object) -> float | None:
    """``usd`` as a cost, or None (unknown) for what cannot be one: a negative number, NaN, a
    text. It does not raise: the money is spent, and an exception here would tell the model
    that the call failed, so it would ask for it again."""
    if usd is None:
        return None
    if isinstance(usd, int | float | decimal.Decimal) and not isinstance(usd, bool):
        with contextlib.suppress(OverflowError, ValueError):
            cost = float(usd)
            if math.isfinite(cost) and cost >= 0:
                return cost
    logger.warning(
        "a tool reported a cost of type %s that is no amount of money (a number of 0 or more); "
        "the run's cost is now unknown",
        type(usd).__name__,
    )
    return None
