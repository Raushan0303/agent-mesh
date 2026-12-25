"""Tests for done_when checks (meshloop.verify, ADR 0009 section M).

A done_when check looks at the world to see whether a final answer's claim holds. These tests
prove the module's half of that, with fakes of their own; the agent's half
(``Agent(done_when=)``, the ``check_answer`` step, ``answer_checked``) lands with the train,
at M25:

 1. Results    passed() and failed(reason), what each holds, and the ones that cannot be made
 2. Costs      0.0 is a check that spent nothing, None one that spent an unknown amount, and
               a cost the log could not store is refused
 3. Shapes     CheckContext and DoneWhen
 4. Running    a sync check runs on a tool thread, an async one on the event loop, and the
               result comes back as it is
 5. Mistakes   a value that is not a CheckResult is a TypeError; a check's own error goes
               out unchanged, but an exit as a RuntimeError, which cannot stop the loop
 6. Cancels    a cancel goes through, and a check has no time limit

Each test that blocks a thread installs a pool of its own and releases what it blocked, so
no thread of one test meets another test. Async tests are marked one by one with
@pytest.mark.asyncio, and every await is bounded by asyncio.timeout.
"""

import asyncio
import contextlib
import contextvars
import dataclasses
import functools
import gc
import inspect
import logging
import math
import threading
import time
import typing
import warnings
from collections.abc import Awaitable, Callable, Iterator
from decimal import Decimal
from fractions import Fraction
from typing import Any

import pytest

import meshloop
from meshloop import tools as tools_module
from meshloop import verify
from meshloop.verify import (
    CheckContext,
    CheckResult,
    DoneWhen,
    failed,
    happened,
    passed,
    run_check,
)

NOT_A_CHECK_RESULT = (
    "the done_when check returned {}, not a CheckResult: return passed() or failed(reason) "
    "from meshloop.verify"
)


def context(turn: int = 1, attempt: int = 1, output: Any = None) -> CheckContext:
    return CheckContext(run_id="run-1", turn=turn, attempt=attempt, output=output)


async def check_with(done_when: Any, answer: str = "the total is 12") -> CheckResult:
    """``run_check`` on one answer, bounded so that a test fails instead of hanging."""
    async with asyncio.timeout(10):
        return await run_check(done_when, answer, context())


@pytest.fixture
def pool(monkeypatch: pytest.MonkeyPatch) -> Callable[..., Any]:
    """Install a fresh tool pool for this test, of the default size unless asked otherwise."""

    def install(
        size: int = tools_module._TOOL_THREADS, limit: int = tools_module._TOOL_THREADS_LIMIT
    ) -> Any:
        threads = tools_module._ToolThreads(size, limit)
        monkeypatch.setattr(tools_module, "_tool_pool", threads)
        return threads

    return install


@pytest.fixture
def release() -> Iterator[threading.Event]:
    """The event every blocked check waits on. It is set when the test ends, so no thread
    outlives its test by more than a moment."""
    event = threading.Event()
    yield event
    event.set()


def eventually(condition: Callable[[], bool], timeout_s: float = 5.0) -> bool:
    """Wait for a condition another thread makes true, without a fixed sleep."""
    deadline = time.monotonic() + timeout_s
    while not condition():
        if time.monotonic() > deadline:
            return False
        time.sleep(0.005)
    return True


# ---------------------------------------------------------------------------------------
# 1. Results: what each holds, and the ones that cannot be made
# ---------------------------------------------------------------------------------------


def test_passed_and_failed():
    """passed() has no reason; failed(reason) keeps the reason the model reads when its answer is sent back."""
    assert passed() == CheckResult(True, None, cost_usd=0.0)
    assert failed("the file is still missing") == CheckResult(
        False, "the file is still missing", cost_usd=0.0
    )
    result = failed("the total is wrong", cost_usd=0.004)
    assert (result.passed, result.reason, result.cost_usd) == (False, "the total is wrong", 0.004)


@pytest.mark.parametrize("reason", ["", "   ", "\t\n"], ids=["empty", "spaces", "blank lines"])
def test_failed_needs_a_reason(reason):
    """The model reads the reason when its answer is sent back: a blank one would tell it nothing to fix."""
    with pytest.raises(ValueError, match=r"failed\(\) needs a reason"):
        failed(reason)


def test_a_check_result_that_breaks_its_rules_cannot_be_made():
    """Made directly, a CheckResult keeps the rules answer_checked stores (a failed check has a reason, and a passed check has none), so none that breaks them reaches the agent."""
    with pytest.raises(ValueError, match=r"failed\(\) needs a reason"):
        CheckResult(False, None)
    with pytest.raises(ValueError, match="a passed check has no reason"):
        CheckResult(True, "all good")
    with pytest.raises(TypeError, match="a str or None, not int"):
        failed(42)  # type: ignore[arg-type]


@pytest.mark.parametrize("flag", ["yes", 1, 0, None], ids=repr)
def test_passed_is_true_or_false(flag):
    """A truthy string or a 1 must not pass a check, and a 0 must not fail one: a check says which, as a bool."""
    with pytest.raises(TypeError, match="passed is True or False, not"):
        CheckResult(flag, None if flag else "x")


def test_the_reason_is_kept_as_the_check_gave_it():
    """The agent cleans the reason and cuts it to 2,000 characters when it stores the check (answer_checked), as it does a tool's result; the value holds what the check said."""
    reason = "row 7: " + "x" * 5_000
    assert failed(reason).reason == reason


def test_a_check_result_is_a_value():
    """Frozen, compared by value and hashable, like the other values meshloop hands around."""
    result = failed("the file is still missing")
    with pytest.raises(dataclasses.FrozenInstanceError):
        result.passed = True  # type: ignore[misc]
    assert result == failed("the file is still missing") and result != passed()
    assert len({passed(), passed(), failed("x"), passed(cost_usd=None)}) == 3


# ---------------------------------------------------------------------------------------
# 2. Costs: 0.0 is free, None is unknown, and a cost the log could not store is refused
# ---------------------------------------------------------------------------------------


def test_a_check_that_spends_nothing_costs_0_and_one_that_cannot_say_costs_none():
    """TF-10: two different facts. A check that reads a file spends nothing; one that calls a judge model at an unknown price makes the run's cost unknown, so None must never be read as free."""
    assert passed().cost_usd == 0.0 and failed("x").cost_usd == 0.0
    # The class's own default too (ADR 0009 2.6: cost_usd: float | None = 0.0), not only the
    # helpers' (I-7).
    assert CheckResult(True, None).cost_usd == 0.0
    assert CheckResult(False, "the file is missing").cost_usd == 0.0
    assert passed(cost_usd=None).cost_usd is None
    assert failed("x", cost_usd=None).cost_usd is None
    assert passed(cost_usd=None) != passed()
    assert passed(cost_usd=0.25).cost_usd == 0.25


def test_the_cost_is_keyword_only():
    """So a cost can never be read as the reason, or the reason as the cost."""
    with pytest.raises(TypeError):
        CheckResult(True, None, 0.0)  # type: ignore[misc]
    with pytest.raises(TypeError):
        passed(0.1)  # type: ignore[misc]
    with pytest.raises(TypeError):
        failed("x", 0.1)  # type: ignore[misc]


def test_a_whole_or_exact_number_of_dollars_is_kept_as_a_float():
    """So the stored cost reads the same, however the check counted it."""
    for cost, expected in ((1, 1.0), (Fraction(1, 4), 0.25), (0, 0.0)):
        result = passed(cost_usd=cost)
        assert result.cost_usd == expected and type(result.cost_usd) is float


@pytest.mark.parametrize("cost", [-0.01, math.nan, math.inf, -math.inf], ids=repr)
def test_a_cost_the_log_could_not_store_is_refused(cost):
    """answer_checked stores a cost that is 0 or more and finite. Refused here, the error points at the check that gave it, not at the log later."""
    with pytest.raises(ValueError, match="cost_usd must be 0 or more, and finite"):
        passed(cost_usd=cost)
    with pytest.raises(ValueError, match="cost_usd must be 0 or more, and finite"):
        CheckResult(False, "x", cost_usd=cost)


@pytest.mark.parametrize("cost", [True, "0.1", Decimal("0.1")], ids=repr)
def test_a_cost_that_is_not_a_number_of_dollars_is_refused(cost):
    """A bool is no amount, a string is not counted, and a Decimal is not mixed with floats unasked."""
    with pytest.raises(TypeError, match="cost_usd is a number of US dollars or None"):
        failed("x", cost_usd=cost)


# ---------------------------------------------------------------------------------------
# 3. Shapes: CheckContext and DoneWhen
# ---------------------------------------------------------------------------------------


def test_a_check_context_says_which_answer_is_checked():
    """The turn of the answer, which check of the run this is, and the answer parsed into output_type (None without one)."""
    ctx = CheckContext(run_id="run-1", turn=3, attempt=2, output={"total": 12})
    assert (ctx.run_id, ctx.turn, ctx.attempt, ctx.output) == ("run-1", 3, 2, {"total": 12})
    assert [f.name for f in dataclasses.fields(CheckContext)] == [
        "run_id",
        "turn",
        "attempt",
        "output",
    ]
    with pytest.raises(dataclasses.FrozenInstanceError):
        ctx.attempt = 3  # type: ignore[misc]


def test_a_check_takes_the_answer_and_the_check_context():
    parameters, returns = typing.get_args(DoneWhen)
    assert parameters == [str, CheckContext]
    assert returns == CheckResult | Awaitable[CheckResult]


def test_the_check_names_stay_in_their_own_module():
    """ADR 0009 R-9: meshloop's top level does not grow."""
    names = {"CheckResult", "CheckContext", "DoneWhen", "passed", "failed", "run_check"}
    assert names <= set(verify.__all__)
    assert not names & set(meshloop.__all__)
    assert not any(hasattr(meshloop, name) for name in names)


# ---------------------------------------------------------------------------------------
# 4. Running: the result comes back as it is
# ---------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "result",
    [passed(), failed("the file is still missing", cost_usd=0.004), passed(cost_usd=None)],
    ids=["passed", "failed", "unknown cost"],
)
@pytest.mark.parametrize("kind", ["sync", "async"])
@pytest.mark.asyncio
async def test_each_result_comes_back_as_it_was_given(result, kind):
    if kind == "sync":

        def check(answer: str, ctx: CheckContext) -> CheckResult:
            return result

    else:

        async def check(answer: str, ctx: CheckContext) -> CheckResult:
            return result

    assert await check_with(check) is result


@pytest.mark.asyncio
async def test_a_sync_check_gets_the_answer_and_its_context_on_a_tool_thread():
    """It may read files or call a judge model. On a meshloop-tool thread, as a sync tool runs, the event loop stays free, so an interrupt can still stop the run."""
    seen = []

    def check(answer: str, ctx: CheckContext) -> CheckResult:
        seen.append((answer, ctx, threading.current_thread().name))
        return passed()

    ctx = context(turn=2, attempt=1, output={"total": 12})
    async with asyncio.timeout(5):
        assert await run_check(check, "the total is 12", ctx) == passed()
    [(answer, got, thread)] = seen
    assert answer == "the total is 12" and got is ctx
    assert thread.startswith("meshloop-tool-")


@pytest.mark.asyncio
async def test_an_async_check_runs_on_the_event_loop():
    loop = asyncio.get_running_loop()
    seen = []

    async def check(answer: str, ctx: CheckContext) -> CheckResult:
        seen.append(asyncio.get_running_loop())
        await asyncio.sleep(0)
        return failed("the total is wrong")

    assert await check_with(check) == failed("the total is wrong")
    assert seen == [loop]


@pytest.mark.parametrize("kind", ["async def", "a partial of one", "an async __call__"])
@pytest.mark.asyncio
async def test_an_async_check_needs_no_tool_thread(pool, release, kind):
    """Every tool thread is busy, with other runs' calls say: an async check still answers at once, since it runs on the event loop and never waits for a thread. Sent to a thread, it would wait for one, with no time limit."""
    threads = pool(size=1, limit=1)
    blocker = threads.submit(lambda: release.wait(timeout=10))
    assert eventually(lambda: blocker.future.running())

    async def judge(answer: str, ctx: CheckContext) -> CheckResult:
        await asyncio.sleep(0)
        return passed()

    class Judge:
        async def __call__(self, answer: str, ctx: CheckContext) -> CheckResult:
            return await judge(answer, ctx)

    checks = {
        "async def": judge,
        "a partial of one": functools.partial(judge),
        "an async __call__": Judge(),
    }
    async with asyncio.timeout(5):
        assert await run_check(checks[kind], "12", context()) == passed()
    assert not threads._queue  # nothing was sent to the pool


@pytest.mark.asyncio
async def test_a_sync_check_sees_the_callers_context_variables():
    """As a sync tool does: contextvars set by the caller (a request id, a trace) reach the thread."""
    request_id: contextvars.ContextVar[str] = contextvars.ContextVar("request_id")
    request_id.set("req-42")
    assert await check_with(lambda answer, ctx: failed(request_id.get())) == failed("req-42")


@pytest.mark.asyncio
async def test_a_sync_check_may_return_an_awaitable():
    """A lambda around an async judge, for example: its awaitable is awaited on the event loop."""

    async def judge(answer: str) -> CheckResult:
        await asyncio.sleep(0)
        return failed(f"{answer!r} has no total", cost_usd=0.002)

    assert await check_with(lambda answer, ctx: judge(answer), "done") == failed(
        "'done' has no total", cost_usd=0.002
    )


# ---------------------------------------------------------------------------------------
# 5. Mistakes: a value that is not a CheckResult, and a check's own error
# ---------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("returned", "described"),
    [
        (True, "a value of type bool"),
        (None, "None"),
        ("passed", "a value of type str"),
        (happened("ok"), "a value of type Verdict"),
        ({"passed": True}, "a value of type dict"),
    ],
    ids=["True", "None", "str", "Verdict", "dict"],
)
@pytest.mark.parametrize("kind", ["sync", "async"])
@pytest.mark.asyncio
async def test_a_value_that_is_not_a_check_result_is_a_type_error(returned, described, kind):
    """TF-13: a check that returns True, or forgot its return, must not pass an answer. The message names the type, never the value, which could be long or hold a secret."""
    if kind == "sync":

        def check(answer: str, ctx: CheckContext) -> Any:
            return returned

    else:

        async def check(answer: str, ctx: CheckContext) -> Any:
            return returned

    with pytest.raises(TypeError) as info:
        await check_with(check)
    assert str(info.value) == NOT_A_CHECK_RESULT.format(described)


@pytest.mark.asyncio
async def test_an_awaitable_that_gives_another_awaitable_is_a_type_error_and_is_closed():
    """An awaitable is awaited once. One that gives a coroutine is a mistake: the coroutine is closed, so Python never warns that it was not awaited."""

    async def inner() -> CheckResult:
        return passed()

    async def check(answer: str, ctx: CheckContext) -> Any:
        return inner()

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with pytest.raises(TypeError) as info:
            await check_with(check)
        gc.collect()
    assert str(info.value) == NOT_A_CHECK_RESULT.format("a value of type coroutine")
    assert not [w for w in caught if "never awaited" in str(w.message)]


@pytest.mark.parametrize("kind", ["sync", "async"])
@pytest.mark.asyncio
async def test_a_check_that_raises_sends_its_error_out_unchanged(kind):
    """The agent stores nothing, and the next arun runs the check again, so the caller sees the check's own error, the same object with its traceback."""
    error = FileNotFoundError("report.csv")
    if kind == "sync":

        def check(answer: str, ctx: CheckContext) -> CheckResult:
            raise error

    else:

        async def check(answer: str, ctx: CheckContext) -> CheckResult:
            raise error

    with pytest.raises(FileNotFoundError) as info:
        await check_with(check)
    assert info.value is error


class Boom(BaseException):
    """A BaseException that the check defines itself: no Exception, no exit."""


@pytest.mark.parametrize("exc_type", [GeneratorExit, Boom])
@pytest.mark.parametrize("kind", ["sync", "async"])
@pytest.mark.asyncio
async def test_a_check_that_exits_sends_the_exit_out_unchanged(exc_type, kind):
    """A check is not a tool: its errors are not results the model reads. Even from a tool thread, which itself does not die of it, a GeneratorExit or a BaseException of the check's own goes out as it was raised: neither stops the event loop."""
    exit_ = exc_type(3)
    if kind == "sync":

        def check(answer: str, ctx: CheckContext) -> CheckResult:
            raise exit_

    else:

        async def check(answer: str, ctx: CheckContext) -> CheckResult:
            raise exit_

    with pytest.raises(exc_type) as info:
        await check_with(check)
    assert info.value is exit_


@pytest.mark.parametrize(
    ("exit_", "text"),
    [
        (SystemExit(2), "SystemExit: 2"),
        (SystemExit(), "SystemExit"),
        (KeyboardInterrupt(), "KeyboardInterrupt"),
        (KeyboardInterrupt("pressed"), "KeyboardInterrupt: pressed"),
    ],
    ids=["exit 2", "exit", "interrupt", "interrupt with a message"],
)
@pytest.mark.parametrize("kind", ["sync", "async"])
@pytest.mark.asyncio
async def test_a_check_that_exits_raises_an_ordinary_error_with_the_exit_as_its_cause(
    exit_, text, kind
):
    """argparse in a check exits on a bad flag. A SystemExit or KeyboardInterrupt let out of a task stops the event loop itself, and every run on it, so it goes out of arun as a RuntimeError, as a tool's is caught (M-3). The original is its cause, so nothing is lost."""
    if kind == "sync":

        def check(answer: str, ctx: CheckContext) -> CheckResult:
            raise exit_

    else:

        async def check(answer: str, ctx: CheckContext) -> CheckResult:
            raise exit_

    try:
        await check_with(check)
    except BaseException as exc:  # caught here, so that a regression cannot end the session
        error = exc
    else:
        pytest.fail("the check's exit went nowhere")
    assert type(error) is RuntimeError, f"{type(error).__name__} came out"
    assert str(error) == f"the done_when check raised {text}"
    assert error.__cause__ is exit_


@pytest.mark.parametrize("exc_type", [SystemExit, KeyboardInterrupt])
@pytest.mark.parametrize("kind", ["sync", "async"])
def test_a_check_that_exits_stops_only_its_own_run(exc_type, kind):
    """The other runs on the same event loop go on (M-3): the check's run gets the error, and asyncio.run returns."""
    if kind == "sync":

        def check(answer: str, ctx: CheckContext) -> CheckResult:
            raise exc_type(2)

    else:

        async def check(answer: str, ctx: CheckContext) -> CheckResult:
            raise exc_type(2)

    async def other() -> str:
        for _ in range(3):
            await asyncio.sleep(0)
        return "other run done"

    async def main() -> list[Any]:
        async with asyncio.timeout(10):
            return await asyncio.gather(
                run_check(check, "12", context()), other(), return_exceptions=True
            )

    try:
        error, done = asyncio.run(main())
    except BaseException as exc:  # what the loop does without the fix: it stops
        pytest.fail(f"asyncio.run raised {type(exc).__name__}: the check stopped the event loop")
    assert isinstance(error, RuntimeError) and isinstance(error.__cause__, exc_type)
    assert done == "other run done"


@pytest.mark.parametrize("kind", ["sync", "async"])
@pytest.mark.asyncio
async def test_a_stop_iteration_from_a_check_is_a_runtime_error(kind):
    """Python lets no StopIteration out of a coroutine: it comes out as the RuntimeError Python makes of it, with the StopIteration as its cause, never as a hang."""
    stop = StopIteration()
    if kind == "sync":

        def check(answer: str, ctx: CheckContext) -> CheckResult:
            raise stop

    else:

        async def check(answer: str, ctx: CheckContext) -> CheckResult:
            raise stop

    with pytest.raises(RuntimeError, match="raised StopIteration") as info:
        await check_with(check)
    assert info.value.__cause__ is stop


@pytest.mark.parametrize("kind", ["sync", "async"])
@pytest.mark.asyncio
async def test_a_cancelled_error_from_inside_the_check_is_its_failure(kind):
    """Something the check awaited was cancelled; the run was not. Let out as it is, it would look like someone stopping the run, which would end cancelled."""
    if kind == "sync":

        def check(answer: str, ctx: CheckContext) -> CheckResult:
            raise asyncio.CancelledError()

    else:

        async def check(answer: str, ctx: CheckContext) -> CheckResult:
            raise asyncio.CancelledError()

    with pytest.raises(RuntimeError) as info:
        await check_with(check)
    assert str(info.value) == (
        "the done_when check raised CancelledError, but the run was not cancelled: something "
        "the check awaited was cancelled"
    )


@pytest.mark.asyncio
async def test_something_that_cannot_be_called_is_a_type_error():
    with pytest.raises(TypeError, match="callable"):
        await check_with(None)


# ---------------------------------------------------------------------------------------
# 6. Cancels: a cancel goes through, and a check has no time limit
# ---------------------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_a_cancel_goes_through_a_sync_check(pool, release, caplog):
    """An interrupt cancels a check: nothing is stored, and the run ends cancelled. Python cannot stop the check's thread, so it runs on, counted as late, as a sync tool's does."""
    threads = pool()
    started = threading.Event()

    def check(answer: str, ctx: CheckContext) -> CheckResult:
        started.set()
        release.wait(timeout=10)
        return passed()

    with caplog.at_level(logging.WARNING, logger="meshloop.verify"):
        async with asyncio.timeout(10):
            task = asyncio.create_task(run_check(check, "12", context(turn=4)))
            assert await asyncio.to_thread(started.wait, 5)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
    assert threads.load() == (1, 1)
    [record] = [r for r in caplog.records if r.name == "meshloop.verify"]
    assert record.getMessage().startswith(
        "the done_when check for turn 4 (run 'run-1') stopped waiting for its thread (the run "
        "was cancelled), but the thread runs on"
    )
    release.set()
    assert eventually(lambda: threads.load()[1] == 0)


@pytest.mark.asyncio
async def test_a_cancel_goes_through_an_async_check():
    entered = asyncio.Event()
    cancelled = asyncio.Event()

    async def check(answer: str, ctx: CheckContext) -> CheckResult:
        entered.set()
        try:
            await asyncio.sleep(60)
        except asyncio.CancelledError:
            cancelled.set()
            raise
        return passed()

    async with asyncio.timeout(10):
        task = asyncio.create_task(run_check(check, "12", context()))
        await entered.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    assert cancelled.is_set()


TURNED_INTO = {
    "raises": lambda: RuntimeError("the judge's connection closed"),
    "exits": lambda: SystemExit(1),
    "generator exit": GeneratorExit,
    "own base exception": lambda: Boom("the judge's connection closed"),
}


@pytest.mark.parametrize("answer", [*TURNED_INTO, "returns"])
@pytest.mark.asyncio
async def test_a_check_cannot_swallow_a_cancel(answer):
    """It turns the cancel into another error, whatever BaseException it is, or into a result: the run is still being stopped, so the cancel goes on and nothing is stored (I-7)."""
    entered = asyncio.Event()

    async def check(answer_: str, ctx: CheckContext) -> CheckResult:
        entered.set()
        try:
            await asyncio.sleep(60)
        except asyncio.CancelledError:
            if answer in TURNED_INTO:
                raise TURNED_INTO[answer]() from None
            return passed()
        return failed("too late")

    async with asyncio.timeout(10):
        task = asyncio.create_task(run_check(check, "12", context()))
        await entered.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task


@pytest.mark.parametrize("kind", ["sync", "async"])
@pytest.mark.asyncio
async def test_a_cancel_that_was_caught_before_the_check_ran_is_not_a_new_one(kind):
    """Task.cancelling() counts every cancel request the task ever got that nobody took back. One that outer code caught before run_check started is no cancel of this check: its result comes back (I-7)."""
    if kind == "sync":

        def check(answer: str, ctx: CheckContext) -> CheckResult:
            return failed("the file is missing")

    else:

        async def check(answer: str, ctx: CheckContext) -> CheckResult:
            return failed("the file is missing")

    async def stale_then_check() -> CheckResult:
        task = asyncio.current_task()
        assert task is not None
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):  # caught, and never uncancel()ed
            await asyncio.sleep(0)
        assert task.cancelling() == 1
        return await run_check(check, "12", context())

    async with asyncio.timeout(10):
        assert await asyncio.create_task(stale_then_check()) == failed("the file is missing")


@pytest.mark.parametrize("cancelled_first", [False, True], ids=["closed", "cancelled, then closed"])
@pytest.mark.asyncio
async def test_closing_the_runner_is_not_the_checks_error(cancelled_first):
    """A GeneratorExit thrown into run_check by close() (a task destroyed while it waits, say) is not the check's, and not a cancel either, even with a cancel requested: it goes through as it is, so close() itself raises nothing."""
    entered = asyncio.Event()
    closed = asyncio.Event()

    async def check(answer: str, ctx: CheckContext) -> CheckResult:
        entered.set()
        try:
            await asyncio.sleep(60)
        except GeneratorExit:
            closed.set()
            raise
        return passed()

    async with asyncio.timeout(10):
        task = asyncio.create_task(run_check(check, "12", context()))
        await entered.wait()
        if cancelled_first:
            task.cancel()
        task.get_coro().close()  # from this task, not the check's: raises nothing
        assert closed.is_set()
        task.cancel()  # its coroutine is closed under it: the task ends with an error
        with pytest.raises((asyncio.CancelledError, RuntimeError)):
            await task


@pytest.mark.asyncio
async def test_a_cancel_of_a_check_that_never_started_drops_it(pool, release):
    threads = pool(size=1, limit=1)
    blocker = threads.submit(lambda: release.wait(timeout=10))
    assert eventually(lambda: blocker.future.running())
    ran = threading.Event()

    def check(answer: str, ctx: CheckContext) -> CheckResult:
        ran.set()
        return passed()

    async with asyncio.timeout(10):
        task = asyncio.create_task(run_check(check, "12", context()))
        await asyncio.sleep(0.05)
        assert len(threads._queue) == 1  # it waits for the one thread
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    assert not threads._queue  # dropped from the queue at once, not left for a thread to skip
    release.set()
    assert eventually(lambda: blocker.future.done())
    assert eventually(lambda: threads.load() == (1, 0))
    assert not ran.is_set()


def test_a_check_has_no_time_limit():
    """Wave L leaves a check unbounded (owner question 7, default yes): a check that hangs holds the run, and an interrupt still stops it. So run_check takes no timeout_s."""
    assert list(inspect.signature(run_check).parameters) == ["done_when", "answer", "ctx"]
