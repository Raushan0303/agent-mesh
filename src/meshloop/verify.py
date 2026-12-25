"""Checks that look at the outside world instead of taking a tool's or a model's word for it.

**Verifiers.** A side-effecting call can be cut off with its outcome unknown: a crash, a
timeout or a dropped connection stopped it after its request may have left. Before a person
is asked what it did, the call's tool can answer with a verifier: a function that asks the
outside system "did this call happen?" and gives one of three verdicts:

* ``happened(output)``: it took effect; ``output`` becomes the call's result.
* ``did_not_happen(reason)``: it certainly did not; the model reads it as a known failure
  and decides what to do (the agent never runs the call again by itself).
* ``still_unknown(note)``: the verifier cannot tell; a person is asked, and reads the note.

``run_verifier`` calls one under a time limit and never raises for what the verifier does:
an exception, a timeout or a value that is not a ``Verdict`` is ``still_unknown``, with a
note that says which. "Cannot tell" is the safe answer, because a wrong "did not happen"
can make the model do the thing twice. Only a cancel goes through.

**done_when checks.** A final answer is the model's claim that the work is done; a check
looks at the world to see whether it is (``passed()`` or ``failed(reason)``).
``run_check`` calls one, and refuses a value that is not a ``CheckResult``.

A sync verifier or check runs on the tools' own threads, as a sync tool does (see
``meshloop.tools``): never on the event loop, which it would block, and never on asyncio's
default pool, which ``asyncio.run()`` waits for when it closes the loop. Python cannot stop a
thread, so when the caller stops waiting (a deadline, a cancel), a thread that never started
is dropped and one that runs on is counted as late, the way a tool's is, so it cannot take
the threads of the calls behind it.

These names stay in ``meshloop.verify``: none of them is exported from ``meshloop`` itself
(ADR 0009, R-9).
"""

from __future__ import annotations

import asyncio
import contextvars
import functools
import inspect
import logging
import math
import numbers
from collections.abc import Awaitable, Callable
from dataclasses import KW_ONLY, dataclass
from typing import TYPE_CHECKING, Any, ForwardRef, Literal, TypeAlias

# The module object only: tools.py may import this module at its top, so nothing in it is
# read until a verifier or a check runs, when both modules are fully loaded.
from . import tools as _tools
from .types import clean_text

if TYPE_CHECKING:
    from .tools import ToolContext

logger = logging.getLogger("meshloop.verify")

_KINDS = ("happened", "did_not_happen", "still_unknown")


# ---- Verdicts ----------------------------------------------------------------------------


@dataclass(frozen=True)
class Verdict:
    """What a verifier found out about a call that was cut off. Make one with ``happened``,
    ``did_not_happen`` or ``still_unknown``.

    ``text`` is the call's result for ``happened`` (the text the model reads), the reason for
    ``did_not_happen`` (never empty), and the note for the person who is asked for
    ``still_unknown`` (or None). A verdict that breaks these rules cannot be made, and
    ``run_verifier`` checks again one that was made around them (a subclass, say), so none
    can reach the agent.
    """

    kind: Literal["happened", "did_not_happen", "still_unknown"]
    text: str | None

    def __post_init__(self) -> None:
        if self.kind not in _KINDS:
            raise ValueError(
                f"a verdict's kind is one of {', '.join(map(repr, _KINDS))}, not {self.kind!r}"
            )
        if self.text is not None and not isinstance(self.text, str):
            raise TypeError(f"a verdict's text is a str or None, not {type(self.text).__name__}")
        if self.kind == "happened" and self.text is None:
            raise ValueError(
                "happened() needs the call's result: the text the model reads as what the "
                "call returned"
            )
        if self.kind == "did_not_happen" and not (self.text or "").strip():
            raise ValueError(
                "did_not_happen() needs a reason: the model reads it as the call's error, so "
                "say what the check found (for example 'no charge with this key')"
            )


def happened(output: str) -> Verdict:
    """The call took effect. ``output`` is stored as its result: what the model reads, as if
    the tool had returned it (the agent cleans and caps it like any result)."""
    return Verdict(kind="happened", text=output)


def did_not_happen(reason: str) -> Verdict:
    """The call certainly did not take effect. The model reads
    ``Error (did_not_happen): <reason>`` and decides whether to try again. ``reason`` must
    not be empty (ValueError): the model has to know what was checked."""
    return Verdict(kind="did_not_happen", text=reason)


def still_unknown(note: str | None = None) -> Verdict:
    """The verifier cannot tell either. A person is asked, as without a verifier; the note
    tells them what the verifier saw."""
    return Verdict(kind="still_unknown", text=note)


# A tool's verifier: it gets the call's parsed arguments and the same ToolContext the call
# had (its idempotency_key and attempt), and gives a Verdict, or an awaitable of one.
if TYPE_CHECKING:
    Verifier: TypeAlias = Callable[[dict[str, Any], ToolContext], Verdict | Awaitable[Verdict]]
else:
    # ToolContext is named, not imported, so that tools.py can import this module at its top
    # without an import cycle. The name carries its module, so typing.get_type_hints finds
    # the class for a function annotated with Verifier, wherever that function lives.
    Verifier = Callable[
        [dict[str, Any], ForwardRef("ToolContext", module=_tools.__name__)],
        Verdict | Awaitable[Verdict],
    ]


async def run_verifier(
    verifier: Verifier, arguments: dict[str, Any], ctx: ToolContext, *, timeout_s: float
) -> Verdict:
    """Ask ``verifier`` about the call with ``arguments`` and ``ctx``, under a time limit of
    ``timeout_s`` seconds (the tool's own timeout; its limits are below).

    A sync verifier runs on a tool thread; an async one runs on the event loop, and a sync
    one may return an awaitable, which is awaited there, all within the one deadline. The
    verdict it gives comes back as it is (a subclass's as a plain Verdict). Anything else is
    ``still_unknown``, with a note that says what happened, so a person can be asked:

    * an exception, or any other ``BaseException`` (a ``SystemExit``, a ``GeneratorExit``,
      one the verifier defines): ``"it raised ValueError: ..."``;
    * a timeout: ``"it did not finish within 5 seconds"``, or ``"it could not start within 5
      seconds: ..."`` when every tool thread was busy until the deadline;
    * a value that is not a Verdict: ``"it returned None, not a Verdict"``, and a Verdict
      that was made around its rules: ``"it returned a Verdict that breaks its rules: ..."``.

    It never raises, except on a cancel. A cancel of the task that awaits it (someone
    stopping the run) raises ``asyncio.CancelledError``, as it should; a ``CancelledError``
    from inside the verifier, while nobody cancels the run, is the verifier's failure. (A
    coroutine's ``close()``, which throws ``GeneratorExit`` into this one, is no answer
    either: it goes through, since a closed coroutine cannot return one.) A ``timeout_s``
    that cannot work (not a positive number of seconds; a tool's own timeout always can) is
    still_unknown too, without calling the verifier: nothing could bound it.

    The time limit has the limits a tool's has. At the deadline, a sync verifier's thread is
    left to run on (Python cannot stop a thread; it is counted late), and an async one is
    cancelled. An async verifier that catches its cancel again and again, or blocks the
    event loop, cannot be stopped that way: it holds the run, as such an async tool does.
    """
    seconds = _seconds(timeout_s)
    if seconds is None:
        shown = clean_text(repr(timeout_s))[:80]
        logger.error(
            "%s was not called: timeout_s=%s is not a positive number of seconds",
            _verifier_label(ctx),
            shown,
        )
        return still_unknown(
            f"it was not called: its time limit, {shown}, is not a positive number of seconds"
        )
    cancels = _Cancels()
    thread = _ToolThread()
    deadline = asyncio.timeout(seconds)
    try:
        async with deadline:
            value = await _result_of(verifier, (arguments, ctx), thread)
    except asyncio.CancelledError:
        if cancels.arrived():
            thread.stop_waiting("the run was cancelled", _verifier_label(ctx))
            raise  # someone is stopping the run: no verdict, the call stays unknown
        thread.stop_waiting("a CancelledError came out of it", _verifier_label(ctx))
        logger.warning("%s raised CancelledError", _verifier_label(ctx), exc_info=True)
        return still_unknown(_CANCELLED_INSIDE)
    except BaseException as exc:  # every other BaseException is the verifier's failure
        if cancels.closing(exc):
            # Not the verifier's: this coroutine is being closed (a task that was destroyed
            # while it waited, say). A closed coroutine must not answer.
            thread.stop_waiting("it was closed", _verifier_label(ctx))
            raise
        if cancels.arrived():
            # The verifier turned the cancel into another exception: the cancel still holds.
            thread.stop_waiting("the run was cancelled", _verifier_label(ctx))
            raise asyncio.CancelledError() from exc
        if deadline.expired():
            return _past_deadline(thread, seconds, ctx, exc)
        return _raised(ctx, exc)
    if cancels.arrived():  # it caught the cancel and answered anyway: the run still stops
        if inspect.iscoroutine(value):
            value.close()
        raise asyncio.CancelledError()
    if deadline.expired():
        # It ignored its cancel and answered anyway, after its caller stopped trusting it.
        # Such an answer is often a fallback ("it probably failed"): a person is asked.
        logger.warning(
            "%s answered only after its timeout of %g s, so its answer does not count",
            _verifier_label(ctx),
            seconds,
        )
        if inspect.iscoroutine(value):
            value.close()
        return still_unknown(f"it did not finish within {seconds:g} seconds")
    return _verdict_of(value, ctx)


_CANCELLED_INSIDE = (
    "it raised CancelledError, but the run was not cancelled: something it awaited was cancelled"
)


def _past_deadline(
    thread: _ToolThread, seconds: float, ctx: ToolContext, exc: BaseException
) -> Verdict:
    """The verdict once the deadline passed and ``exc`` came out: the deadline's own
    TimeoutError, or what the verifier raised once it was cancelled."""
    label = _verifier_label(ctx)
    job = thread.job
    left = thread.stop_waiting(f"its timeout of {seconds:g} s passed", label)
    if left == "unstarted" and job is not None:  # every thread was busy: it never ran
        threads, late = job.pool.load()
        logger.warning(
            "%s could not start within %g s: all %d tool threads were busy, %d of them with "
            "calls past their timeout",
            label,
            seconds,
            threads,
            late,
        )
        return still_unknown(
            f"it could not start within {seconds:g} seconds: all {threads} tool threads were "
            f"busy, {late} of them with calls past their timeout"
        )
    if left == "finished" and job is not None:
        # Its thread finished, but the event loop was busy until after the deadline: its own
        # answer counts, as if it had been on time. Only an awaitable it returned had no time.
        error = job.future.exception()
        if error is not None:
            return _raised(ctx, error)
        value = job.future.result()
        if not inspect.isawaitable(value):
            return _verdict_of(value, ctx)
        if inspect.iscoroutine(value):
            value.close()  # cancelled while it ran, or never started: either way, it is over
    if not (isinstance(exc, TimeoutError) and isinstance(exc.__cause__, asyncio.CancelledError)):
        logger.warning(
            "%s raised %s once its deadline passed", label, type(exc).__name__, exc_info=exc
        )
    return still_unknown(f"it did not finish within {seconds:g} seconds")


def _raised(ctx: ToolContext, exc: BaseException) -> Verdict:
    shown = exc.original if isinstance(exc, _tools._Escaped) else exc
    logger.warning("%s raised %s", _verifier_label(ctx), type(shown).__name__, exc_info=exc)
    return still_unknown(f"it raised {_error_text(exc)}")


def _verdict_of(value: object, ctx: ToolContext) -> Verdict:
    if isinstance(value, Verdict):
        return _checked(value, ctx)
    if inspect.iscoroutine(value):
        value.close()  # nobody will await it: close it, so Python does not warn
    what = _described(value)
    logger.warning("%s returned %s, not a Verdict", _verifier_label(ctx), what)
    return still_unknown(f"it returned {what}, not a Verdict")


def _checked(verdict: Verdict, ctx: ToolContext) -> Verdict:
    """``verdict`` checked against the rules once more, for one that was made around them: a
    subclass that skips ``__post_init__``, or one changed with ``object.__setattr__``. A
    subclass comes back as a plain Verdict with its kind and text read once, so the agent
    never sees a property or a method of the verifier's own."""
    try:
        plain = Verdict(kind=verdict.kind, text=verdict.text)
    except BaseException as exc:  # reading a subclass's fields runs its code: its failure
        logger.warning(
            "%s returned a Verdict that breaks its rules", _verifier_label(ctx), exc_info=exc
        )
        return still_unknown(f"it returned a Verdict that breaks its rules: {_error_text(exc)}")
    return verdict if type(verdict) is Verdict else plain


def _verifier_label(ctx: object) -> str:
    """Who is talking, for a log line: never raises, whatever ``ctx`` is."""
    call_id = getattr(ctx, "call_id", "?")
    run_id = getattr(ctx, "run_id", "?")
    return f"the verifier for call {call_id!r} (run {run_id!r})"


# ---- done_when checks ---------------------------------------------------------------------


@dataclass(frozen=True)
class CheckResult:
    """What a ``done_when`` check found: whether the answer's claim holds in the world, and
    if not, why. Make one with ``passed`` or ``failed``.

    A failed check always has a reason (the model reads it when its answer is sent back)
    and a passed one never has. ``cost_usd`` is what the check spent, a judge model's calls
    for example: 0.0 for a check that spends nothing, None when it spent an unknown amount.
    It is never negative, infinite or NaN.
    """

    passed: bool
    reason: str | None
    _: KW_ONLY
    cost_usd: float | None = 0.0

    def __post_init__(self) -> None:
        if not isinstance(self.passed, bool):  # a truthy string must not pass a check
            raise TypeError(f"passed is True or False, not {self.passed!r}")
        if self.reason is not None and not isinstance(self.reason, str):
            raise TypeError(f"a check's reason is a str or None, not {type(self.reason).__name__}")
        if self.passed and self.reason is not None:
            raise ValueError("a passed check has no reason: use passed(), or failed(reason)")
        if not self.passed and not (self.reason or "").strip():
            raise ValueError(
                "failed() needs a reason: the model reads it when its answer is sent back, so "
                "say what the check found (for example 'the file is still missing')"
            )
        object.__setattr__(self, "cost_usd", _cost(self.cost_usd))


def passed(*, cost_usd: float | None = 0.0) -> CheckResult:
    """The world agrees with the answer. ``cost_usd``: what the check spent (None: unknown)."""
    return CheckResult(True, None, cost_usd=cost_usd)


def failed(reason: str, *, cost_usd: float | None = 0.0) -> CheckResult:
    """The world does not agree with the answer. ``reason`` says what the check found, and
    must not be empty (ValueError). ``cost_usd``: what the check spent (None: unknown)."""
    return CheckResult(False, reason, cost_usd=cost_usd)


@dataclass(frozen=True)
class CheckContext:
    """Facts about the answer being checked.

    ``turn`` is the model call that gave the answer. ``attempt`` is 1 for the run's first
    check and counts up by one for each time an answer was sent back. ``output`` is the
    answer parsed into ``Agent(output_type=...)``, or None without one.
    """

    run_id: str
    turn: int
    attempt: int
    output: Any


# A done_when check: it gets the answer's text and a CheckContext, and gives a CheckResult,
# or an awaitable of one.
DoneWhen: TypeAlias = Callable[[str, CheckContext], CheckResult | Awaitable[CheckResult]]


async def run_check(done_when: DoneWhen, answer: str, ctx: CheckContext) -> CheckResult:
    """Run the check ``done_when`` on ``answer`` and return what it found.

    A sync check runs on a tool thread (it may read files or call a judge model, and the
    event loop must stay free, so that an interrupt can still stop the run); an async one
    runs on the event loop, and a sync one may return an awaitable, which is awaited there.
    There is no time limit: a check that hangs holds the run until it is cancelled.

    A check that raises sends its exception out unchanged, with three exceptions, each a
    ``RuntimeError``:

    * a ``SystemExit`` or ``KeyboardInterrupt`` from the check's own code, with the original
      as its ``__cause__``: raised on the event loop, it would stop the loop and every run
      on it, not only this one (a tool's is caught the same way);
    * a ``StopIteration``, which Python itself lets out of no coroutine;
    * a ``CancelledError`` from inside the check while nobody cancels the run: it is the
      check's failure, not someone stopping the run.

    A value that is not a ``CheckResult`` raises ``TypeError``. A cancel of the task that
    awaits it raises ``asyncio.CancelledError``, even when the check turns it into another
    exception.
    """
    cancels = _Cancels()
    thread = _ToolThread()
    try:
        value = await _result_of(done_when, (answer, ctx), thread)
    except asyncio.CancelledError:
        if cancels.arrived():
            thread.stop_waiting("the run was cancelled", _check_label(ctx))
            raise  # someone is stopping the run: nothing is stored
        thread.stop_waiting("a CancelledError came out of it", _check_label(ctx))
        raise RuntimeError(
            "the done_when check raised CancelledError, but the run was not cancelled: "
            "something the check awaited was cancelled"
        ) from None
    except BaseException as exc:
        if cancels.closing(exc):  # this coroutine is being closed: not the check's error
            thread.stop_waiting("it was closed", _check_label(ctx))
            raise
        if cancels.arrived():  # the check turned the cancel into another error: it still holds
            thread.stop_waiting("the run was cancelled", _check_label(ctx))
            raise asyncio.CancelledError() from exc
        original = exc.original if isinstance(exc, _tools._Escaped) else exc
        if isinstance(original, (SystemExit, KeyboardInterrupt)):
            # The check's own code raised it (argparse exits on a bad flag). Raised on the
            # event loop, it would stop the loop and every run on it, not only this one, so it
            # goes out as an ordinary error, as a tool's does (meshloop.tools).
            raise RuntimeError(f"the done_when check raised {_error_text(original)}") from original
        if original is not exc:  # a GeneratorExit or StopIteration on its thread: the check's own
            raise original from None
        raise
    if cancels.arrived():  # it caught the cancel and answered anyway: the run still stops
        if inspect.iscoroutine(value):
            value.close()
        raise asyncio.CancelledError()
    if not isinstance(value, CheckResult):
        if inspect.iscoroutine(value):
            value.close()
        raise TypeError(
            f"the done_when check returned {_described(value)}, not a CheckResult: return "
            "passed() or failed(reason) from meshloop.verify"
        )
    return value


def _check_label(ctx: object) -> str:
    """Who is talking, for a log line: never raises, whatever ``ctx`` is."""
    turn = getattr(ctx, "turn", "?")
    run_id = getattr(ctx, "run_id", "?")
    return f"the done_when check for turn {turn} (run {run_id!r})"


# ---- Shared parts ---------------------------------------------------------------------------


class _Cancels:
    """Whether someone cancelled the task that awaits a verifier or a check while it ran.

    It counts the task's cancel requests (``Task.cancelling``) when the call starts, so a
    request that some outer code caught long before, and never took back, is not taken for
    a new one. The deadline's own cancel is taken back when its block ends, so it never
    counts."""

    def __init__(self) -> None:
        self._task = asyncio.current_task()
        self._before = self._task.cancelling() if self._task is not None else 0

    def arrived(self) -> bool:
        return self._task is not None and self._task.cancelling() > self._before

    def closing(self, exc: BaseException) -> bool:
        """Whether ``exc`` is a GeneratorExit thrown into the awaiting coroutine by its
        ``close()``, not one raised by the code it awaits. Code it awaits runs only in a step
        of the task that awaits it, while ``close()`` comes from elsewhere: the garbage
        collector, or another task (a coroutine cannot close itself while it runs)."""
        if not isinstance(exc, GeneratorExit) or self._task is None:
            return isinstance(exc, GeneratorExit)  # without a task, nothing tells them apart
        try:
            return asyncio.current_task() is not self._task
        except RuntimeError:  # no event loop runs: the garbage collector closes it
            return True


class _ToolThread:
    """One run of a sync verifier or check on the tools' threads, with the caller's context
    variables, as ``meshloop.tools`` runs a sync tool. ``job`` stays None for an async
    callable, which needs no thread."""

    def __init__(self) -> None:
        self.job: _tools._Job | None = None

    async def run(self, call: Callable[[], Any]) -> Any:
        loop = asyncio.get_running_loop()
        # _guarded turns a SystemExit or StopIteration from the callable's own code into an
        # ordinary exception: a StopIteration cannot be put in an asyncio future at all.
        job = _tools._tool_threads().submit(
            functools.partial(contextvars.copy_context().run, _tools._guarded, call)
        )
        self.job = job
        return await asyncio.wrap_future(job.future, loop=loop)

    def stop_waiting(
        self, why: str, label: str
    ) -> Literal["no thread", "unstarted", "finished", "running"]:
        """The caller stops waiting for the thread. A job that never started never will; one
        that runs on is counted as past its deadline, so a new call can get a thread."""
        job = self.job
        if job is None:
            return "no thread"
        if job.future.cancel():  # it never started, and now never will
            job.pool.discard(job)
            return "unstarted"
        if job.future.done():
            return "finished"
        late = job.pool.late(job)
        logger.warning(
            "%s stopped waiting for its thread (%s), but the thread runs on: Python cannot stop "
            "a thread. Tool threads running calls past their deadline: %d.",
            label,
            why,
            late,
        )
        return "running"


async def _result_of(fn: Callable[..., Any], args: tuple[Any, ...], thread: _ToolThread) -> Any:
    """``fn(*args)``: on the event loop when it is async, else on a tool thread; an awaitable
    it returns is awaited, once, on the event loop."""
    if _is_async(fn):
        value = fn(*args)
    else:
        value = await thread.run(functools.partial(fn, *args))
    if inspect.isawaitable(value):
        value = await value
    return value


def _is_async(fn: object) -> bool:
    """Whether calling ``fn`` only makes a coroutine: an async function, a partial of one, or
    an object whose ``__call__`` is one, decided as ``FunctionTool`` decides it for a tool.
    Anything else runs on a thread, and an awaitable it returns is awaited afterwards, so a
    wrong guess costs a thread hop, never a blocked loop. Something that cannot be called
    is not async: on its thread, the call raises, and that is the callable's failure."""
    if not callable(fn):
        return False
    return inspect.iscoroutinefunction(fn) or inspect.iscoroutinefunction(_tools._hint_source(fn))


def _seconds(timeout_s: object) -> float | None:
    """``timeout_s`` as a float, or None when it cannot work, by the rules a tool's own
    timeout_s follows (``Tool.__init__``): a positive number of seconds, infinity included.
    NaN cannot work, since asyncio.timeout(nan) would never fire; a bool is no number here."""
    if isinstance(timeout_s, bool) or not isinstance(timeout_s, numbers.Real):
        return None
    try:
        seconds = float(timeout_s)
    except (OverflowError, ValueError):
        return None
    return seconds if seconds > 0 else None


def _cost(cost_usd: object) -> float | None:
    """A check's cost as a float, or None (unknown). A value that is no number of dollars,
    or a negative, infinite or NaN one, is refused: the log could not store it."""
    if cost_usd is None:
        return None
    if isinstance(cost_usd, bool) or not isinstance(cost_usd, numbers.Real):
        raise TypeError(f"cost_usd is a number of US dollars or None, not {cost_usd!r}")
    try:
        cost = float(cost_usd)
    except (OverflowError, ValueError):
        cost = math.nan
    if not (math.isfinite(cost) and cost >= 0):
        raise ValueError(f"cost_usd must be 0 or more, and finite, not {cost_usd!r}")
    return cost


def _described(value: object) -> str:
    """What a callable returned, for a message: its type, never its repr (which can be long,
    or hold a secret)."""
    if value is None:
        return "None"
    return f"a value of type {type(value).__qualname__}"


def _error_text(exc: BaseException) -> str:
    """``Type: message``, as a tool's error shows it (the message cleaned and cut to 2,000
    characters), without a dangling colon when the message is empty."""
    text = _tools._exception_text(exc)
    return clean_text(text[:-2] if text.endswith(": ") else text)


__all__ = [
    "CheckContext",
    "CheckResult",
    "DoneWhen",
    "Verdict",
    "Verifier",
    "did_not_happen",
    "failed",
    "happened",
    "passed",
    "run_check",
    "run_verifier",
    "still_unknown",
]
