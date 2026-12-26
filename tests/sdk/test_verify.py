"""Tests for the verdicts and the verifier runner (meshloop.verify, ADR 0009 section L).

A verifier asks the outside system whether a cut-off side effect happened. These tests prove
the module's half of that, with fakes of their own; the agent's half (``Tool(verify=)``, the
``verify_cut_off`` step) lands with the train, at M24:

 1. Verdicts      the three verdicts, what each holds, and the ones that cannot be made
 2. Answers       a verifier's own verdict comes back as it is, sync or async
 3. Failures      an exception or a value that is not a Verdict is still_unknown, with a
                  note that says which
 4. Hangs         so is a verifier past its timeout; a sync one runs on the tools' threads
                  and is handled like a sync tool when its caller stops waiting: dropped if
                  it never started, counted late if it runs on
 5. Cancels       a cancel goes through, and nothing else does
 6. Time limits   a timeout_s that cannot work leaves the call to a person, unverified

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
import logging
import math
import os
import subprocess
import sys
import threading
import time
import typing
import warnings
from collections.abc import Awaitable, Callable, Iterator
from pathlib import Path
from typing import Any

import pytest

import meshloop
from meshloop import tools as tools_module
from meshloop import verify
from meshloop.tools import ToolContext, idempotency_key
from meshloop.verify import (
    Verdict,
    Verifier,
    did_not_happen,
    happened,
    run_verifier,
    still_unknown,
)

CANCELLED_INSIDE = (
    "it raised CancelledError, but the run was not cancelled: something it awaited was cancelled"
)


def context(call_id: str = "c1", attempt: int = 1) -> ToolContext:
    return ToolContext(
        run_id="run-1",
        call_id=call_id,
        turn=1,
        idempotency_key=idempotency_key("run-1", call_id),
        attempt=attempt,
    )


async def ask(
    verifier: Any, arguments: dict[str, Any] | None = None, *, timeout_s: float = 5.0
) -> Verdict:
    """``run_verifier`` on one call, bounded so that a test fails instead of hanging."""
    async with asyncio.timeout(10):
        return await run_verifier(verifier, arguments or {}, context(), timeout_s=timeout_s)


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
    """The event every blocked verifier waits on. It is set when the test ends, so no thread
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
# 1. Verdicts: what each holds, and the ones that cannot be made
# ---------------------------------------------------------------------------------------


def test_the_three_verdicts():
    """happened carries the call's result, did_not_happen its reason, still_unknown a note for the person who is asked (or none)."""
    assert happened("paid, receipt 7") == Verdict(kind="happened", text="paid, receipt 7")
    assert did_not_happen("no charge") == Verdict(kind="did_not_happen", text="no charge")
    assert still_unknown() == Verdict(kind="still_unknown", text=None)
    assert still_unknown("the bank is slow") == Verdict(
        kind="still_unknown", text="the bank is slow"
    )


def test_an_empty_result_is_still_a_result():
    """A tool may return an empty string, so a call that happened may have one as its result."""
    assert happened("") == Verdict(kind="happened", text="")


@pytest.mark.parametrize("reason", ["", "   ", "\n\t"], ids=["empty", "spaces", "blank lines"])
def test_did_not_happen_needs_a_reason(reason):
    """The model reads the reason as the call's error and decides whether to try again: a blank one would tell it nothing."""
    with pytest.raises(ValueError, match=r"did_not_happen\(\) needs a reason"):
        did_not_happen(reason)


def test_a_verdict_that_breaks_its_rules_cannot_be_made():
    """Made directly, a Verdict keeps the same rules as the three functions, so none that breaks them can reach the agent."""
    with pytest.raises(ValueError, match="kind is one of"):
        Verdict(kind="maybe", text=None)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match=r"happened\(\) needs the call's result"):
        Verdict(kind="happened", text=None)
    with pytest.raises(ValueError, match=r"did_not_happen\(\) needs a reason"):
        Verdict(kind="did_not_happen", text=None)
    with pytest.raises(TypeError, match="a str or None, not int"):
        happened(42)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="a str or None, not bytes"):
        still_unknown(b"the bank is slow")  # type: ignore[arg-type]


@dataclasses.dataclass(frozen=True)
class SkipsItsRules(Verdict):
    """A subclass whose __post_init__ checks nothing."""

    def __post_init__(self) -> None:
        pass


class ReadsLate(Verdict):
    """A subclass whose kind is worked out each time it is read."""

    reads = 0

    @property  # type: ignore[override]
    def kind(self) -> str:  # type: ignore[override]
        ReadsLate.reads += 1
        return "happened" if ReadsLate.reads == 1 else "did_not_happen"

    @kind.setter
    def kind(self, value: str) -> None:
        pass


def _changed(kind: str, text: str | None) -> Verdict:
    verdict = happened("paid")
    object.__setattr__(verdict, "kind", kind)
    object.__setattr__(verdict, "text", text)
    return verdict


@pytest.mark.parametrize(
    ("made", "note"),
    [
        (
            lambda: SkipsItsRules(kind="bogus", text=None),  # type: ignore[arg-type]
            "a verdict's kind is one of 'happened', 'did_not_happen', 'still_unknown', not 'bogus'",
        ),
        (
            lambda: _changed("bogus", "x"),
            "a verdict's kind is one of 'happened', 'did_not_happen', 'still_unknown', not 'bogus'",
        ),
        (
            lambda: _changed("did_not_happen", "  "),
            "did_not_happen() needs a reason: the model reads it as the call's error, so say "
            "what the check found (for example 'no charge with this key')",
        ),
        (
            lambda: _changed("happened", None),
            "happened() needs the call's result: the text the model reads as what the call "
            "returned",
        ),
    ],
    ids=["subclass skips its rules", "changed kind", "changed reason", "changed result"],
)
@pytest.mark.parametrize("kind", ["sync", "async"])
@pytest.mark.asyncio
async def test_a_verdict_made_around_its_rules_cannot_tell(made, note, kind, caplog):
    """__post_init__ is not the only way to make a Verdict: a subclass can skip it, and object.__setattr__ can change a frozen one. run_verifier checks again, so a verdict that breaks the rules never reaches the agent (I-6)."""
    verdict = made()
    if kind == "sync":

        def check(args: dict[str, Any], ctx: ToolContext) -> Verdict:
            return verdict

    else:

        async def check(args: dict[str, Any], ctx: ToolContext) -> Verdict:
            return verdict

    with caplog.at_level(logging.WARNING, logger="meshloop.verify"):
        answer = await ask(check)
    error = "TypeError" if "kind" not in note and "needs" not in note else "ValueError"
    assert answer == still_unknown(f"it returned a Verdict that breaks its rules: {error}: {note}")
    assert type(answer) is Verdict
    [record] = [r for r in caplog.records if r.name == "meshloop.verify"]
    assert record.getMessage() == (
        "the verifier for call 'c1' (run 'run-1') returned a Verdict that breaks its rules: "
        f"{error}: {note}"
    )
    assert record.exc_info is None


@pytest.mark.asyncio
async def test_a_subclass_comes_back_as_a_plain_verdict_read_once():
    """A good subclass's verdict counts, as a plain Verdict: its fields are read once, so a property cannot say "happened" to the check and "did_not_happen" to the agent."""
    late = ReadsLate(kind="happened", text="paid")
    ReadsLate.reads = 0  # its own __post_init__ read it once already
    answer = await ask(lambda args, ctx: late)
    assert answer == happened("paid") and type(answer) is Verdict
    assert answer.kind == answer.kind == "happened"

    class Good(Verdict):
        pass

    good = Good(kind="did_not_happen", text="no charge")
    answer = await ask(lambda args, ctx: good)
    assert answer == did_not_happen("no charge") and type(answer) is Verdict


@pytest.mark.asyncio
async def test_a_verdict_whose_fields_cannot_be_read_cannot_tell():
    class Broken(Verdict):
        def __post_init__(self) -> None:
            pass

        @property  # type: ignore[override]
        def text(self) -> str:  # type: ignore[override]
            raise Boom("no text for you")

        @text.setter
        def text(self, value: str) -> None:
            pass

    answer = await ask(lambda args, ctx: Broken(kind="still_unknown", text=None))
    assert answer == still_unknown(
        "it returned a Verdict that breaks its rules: Boom: no text for you"
    )


def test_a_verdict_is_a_value():
    """Frozen, compared by value and hashable, like the other values meshloop hands around."""
    verdict = happened("paid")
    with pytest.raises(dataclasses.FrozenInstanceError):
        verdict.text = "refunded"  # type: ignore[misc]
    assert verdict == happened("paid") and verdict != did_not_happen("paid")
    assert len({happened("paid"), happened("paid"), still_unknown()}) == 2


def test_the_verify_names_stay_in_their_own_module():
    """ADR 0009 R-9: feature modules keep their names; meshloop's top level does not grow. (The done_when names join at M25: test_done_when.py checks those.)"""
    names = {"Verdict", "Verifier", "did_not_happen", "happened", "run_verifier", "still_unknown"}
    assert names <= set(verify.__all__)
    assert not names & set(meshloop.__all__)
    assert not any(hasattr(meshloop, name) for name in names)


def test_a_verifier_takes_the_arguments_and_the_tool_context():
    """The context is named, not imported, so that tools.py can import this module at its top without an import cycle; the name says its module, so it still resolves to the class."""
    parameters, returns = typing.get_args(Verifier)
    assert parameters[0] == dict[str, Any]
    assert typing.get_args(typing.get_type_hints(register)["verifier"])[0] == [
        dict[str, Any],
        ToolContext,
    ]
    assert returns == Verdict | Awaitable[Verdict]


def register(verifier: Verifier) -> None:
    """A user's function, in a module that never imports ToolContext under that name."""


def test_a_function_annotated_with_verifier_can_be_read_in_another_module():
    """typing.get_type_hints, as pydantic and the docs tools call it, must find ToolContext from wherever the annotated function lives (I-5)."""
    code = (
        "import typing\n"
        "from meshloop.verify import Verifier\n"
        "def register(v: Verifier) -> None: ...\n"
        "hints = typing.get_type_hints(register)\n"
        "print(typing.get_args(hints['v'])[0][1].__module__, "
        "typing.get_args(hints['v'])[0][1].__qualname__)\n"
    )
    src = str(Path(meshloop.__file__).parents[1])
    env = {**os.environ, "PYTHONPATH": src + os.pathsep + os.environ.get("PYTHONPATH", "")}
    done = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=60, env=env
    )
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip() == "meshloop.tools ToolContext"


# ---------------------------------------------------------------------------------------
# 2. Answers: a verifier's own verdict comes back as it is
# ---------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "verdict",
    [
        happened("paid"),
        did_not_happen("no charge with this key"),
        still_unknown("the bank is slow"),
    ],
    ids=["happened", "did_not_happen", "still_unknown"],
)
@pytest.mark.parametrize("kind", ["sync", "async"])
@pytest.mark.asyncio
async def test_each_verdict_comes_back_as_it_was_given(verdict, kind):
    if kind == "sync":

        def check(args: dict[str, Any], ctx: ToolContext) -> Verdict:
            return verdict

    else:

        async def check(args: dict[str, Any], ctx: ToolContext) -> Verdict:
            return verdict

    assert await ask(check) is verdict


@pytest.mark.asyncio
async def test_a_sync_verifier_gets_the_calls_arguments_and_context_on_a_tool_thread():
    """The same arguments and ToolContext the call had, so the verifier can look the call up by its idempotency key. It runs on a meshloop-tool thread, as a sync tool does: never on the event loop, which it would block."""
    seen = []

    def check(args: dict[str, Any], ctx: ToolContext) -> Verdict:
        seen.append((args, ctx, threading.current_thread().name))
        return happened(f"paid under key {ctx.idempotency_key}")

    ctx = context("c7", attempt=2)
    async with asyncio.timeout(5):
        verdict = await run_verifier(check, {"amount": 5}, ctx, timeout_s=5)
    [(args, got, thread)] = seen
    assert args == {"amount": 5} and got is ctx and got.attempt == 2
    assert thread.startswith("meshloop-tool-")
    assert verdict == happened(f"paid under key {idempotency_key('run-1', 'c7')}")


@pytest.mark.asyncio
async def test_an_async_verifier_runs_on_the_event_loop():
    loop = asyncio.get_running_loop()
    seen = []

    async def check(args: dict[str, Any], ctx: ToolContext) -> Verdict:
        seen.append(asyncio.get_running_loop())
        await asyncio.sleep(0)
        return happened("paid")

    assert await ask(check) == happened("paid")
    assert seen == [loop]


@pytest.mark.asyncio
async def test_a_sync_verifier_sees_the_callers_context_variables():
    """As a sync tool does: contextvars set by the caller (a request id, a trace) reach the thread."""
    request_id: contextvars.ContextVar[str] = contextvars.ContextVar("request_id")
    request_id.set("req-42")
    assert await ask(lambda args, ctx: happened(request_id.get())) == happened("req-42")


@pytest.mark.asyncio
async def test_a_sync_verifier_may_return_an_awaitable():
    """A lambda around an async function, for example: its awaitable is awaited, within the same deadline."""

    async def look_up(args: dict[str, Any]) -> Verdict:
        await asyncio.sleep(0)
        return did_not_happen(f"no charge of {args['amount']}")

    assert await ask(lambda args, ctx: look_up(args), {"amount": 5}) == did_not_happen(
        "no charge of 5"
    )


@pytest.mark.asyncio
async def test_a_callable_object_with_an_async_call_runs_on_the_event_loop():
    """Decided as FunctionTool decides it for a tool: the object's __call__ is what runs."""

    class Ledger:
        def __init__(self) -> None:
            self.threads: list[str] = []

        async def __call__(self, args: dict[str, Any], ctx: ToolContext) -> Verdict:
            self.threads.append(threading.current_thread().name)
            return happened("in the ledger")

    ledger = Ledger()
    assert await ask(ledger) == happened("in the ledger")
    assert ledger.threads == [threading.current_thread().name]


@pytest.mark.parametrize("kind", ["async def", "a partial of one", "an async __call__"])
@pytest.mark.asyncio
async def test_an_async_verifier_needs_no_tool_thread(pool, release, kind):
    """Every tool thread is busy, with other runs' calls say: an async verifier still answers at once, since it runs on the event loop and never waits for a thread. Sent to a thread, it would not start before its deadline."""
    threads = pool(size=1, limit=1)
    blocker = threads.submit(lambda: release.wait(timeout=10))
    assert eventually(lambda: blocker.future.running())

    async def look_up(args: dict[str, Any], ctx: ToolContext) -> Verdict:
        await asyncio.sleep(0)
        return happened("paid")

    class Ledger:
        async def __call__(self, args: dict[str, Any], ctx: ToolContext) -> Verdict:
            return await look_up(args, ctx)

    verifiers = {
        "async def": look_up,
        "a partial of one": functools.partial(look_up),
        "an async __call__": Ledger(),
    }
    assert await ask(verifiers[kind], timeout_s=5) == happened("paid")
    assert not threads._queue  # nothing was sent to the pool


# ---------------------------------------------------------------------------------------
# 3. Failures: still_unknown, with a note that says which
# ---------------------------------------------------------------------------------------


@pytest.mark.parametrize("kind", ["sync", "async"])
@pytest.mark.asyncio
async def test_a_verifier_that_raises_cannot_tell(kind, caplog):
    """An exception from the verifier says nothing about the call, so a person is asked; the note quotes the error, and so does the log, without the traceback (N5: it could quote a secret)."""
    if kind == "sync":

        def check(args: dict[str, Any], ctx: ToolContext) -> Verdict:
            raise ConnectionError("the bank's API is down")

    else:

        async def check(args: dict[str, Any], ctx: ToolContext) -> Verdict:
            raise ConnectionError("the bank's API is down")

    with caplog.at_level(logging.WARNING, logger="meshloop.verify"):
        verdict = await ask(check)
    assert verdict == still_unknown("it raised ConnectionError: the bank's API is down")
    [record] = [r for r in caplog.records if r.name == "meshloop.verify"]
    assert record.getMessage() == (
        "the verifier for call 'c1' (run 'run-1') raised ConnectionError: the bank's API is down"
    )
    assert record.exc_info is None and "Traceback" not in caplog.text


LEAKY = "403 for https://bank.example/bot9:SEKRET/charges?key=SEKRET with Bearer SEKRET1"


def _raises_it(args: dict[str, Any], ctx: ToolContext) -> Verdict:
    raise RuntimeError(LEAKY)


async def _raises_it_late(args: dict[str, Any], ctx: ToolContext) -> Verdict:
    try:
        await asyncio.sleep(5)
    except asyncio.CancelledError:
        raise RuntimeError(LEAKY) from None
    return still_unknown()


async def _raises_it_as_a_cancel(args: dict[str, Any], ctx: ToolContext) -> Verdict:
    raise asyncio.CancelledError(LEAKY)


class _RaisesItWhenRead(Verdict):
    def __post_init__(self) -> None: ...

    def __getattribute__(self, name: str) -> Any:
        if name == "text":
            raise RuntimeError(LEAKY)
        return super().__getattribute__(name)


@pytest.mark.parametrize(
    ("verifier", "says"),
    [
        (_raises_it, "raised RuntimeError"),
        (_raises_it_late, "once its deadline passed"),
        (_raises_it_as_a_cancel, "raised CancelledError"),
        (lambda args, ctx: _RaisesItWhenRead("still_unknown", None), "breaks its rules"),
        (lambda args, ctx: did_not_happen(LEAKY), None),
        (lambda args, ctx: still_unknown(LEAKY), None),
    ],
    ids=["an error", "a late error", "a cancel", "a verdict that raises", "a reason", "a note"],
)
@pytest.mark.parametrize("level", [logging.WARNING, logging.DEBUG], ids=["WARNING", "DEBUG"])
@pytest.mark.proof("a secret in a verifier's error reaches neither its verdict nor the log")
@pytest.mark.asyncio
async def test_a_secret_in_a_verifiers_error_reaches_neither_the_log_nor_the_verdict(
    verifier, says, level, caplog
):
    """N5, SEC-2: verifiers call the same HTTP APIs as tools, but their errors were logged raw with a traceback, and quoted raw in the note a person reads and the log stores. Each line is now one redacted line without its traceback (redacted too, at DEBUG only), and so is the verdict's text, the verifier's own reasons and notes included."""
    caplog.set_level(level, logger="meshloop.verify")
    verdict = await ask(verifier, timeout_s=0.05)
    assert "SEKRET" not in caplog.text and "SEKRET" not in (verdict.text or "")
    if says is None:
        assert verdict.text == "403 for https://bank.example/bot***/charges?key=*** with Bearer ***"
        return
    [line, *trace] = [r for r in caplog.records if r.name == "meshloop.verify"]
    assert says in line.getMessage() and line.levelno == logging.WARNING
    assert line.exc_info is None
    assert [r.levelno for r in trace] == ([logging.DEBUG] if level == logging.DEBUG else [])


@pytest.mark.asyncio
async def test_a_result_the_verifier_found_is_kept_exactly():
    """happened()'s text is the call's output, not an error: the model may need the URL in it, so no shape rule touches it."""
    found = happened("receipt: https://bank.example/r?id=42")
    assert await ask(lambda args, ctx: found) is found


class Unprintable(Exception):
    def __str__(self) -> str:
        raise RuntimeError("no str for you")


class Boom(BaseException):
    """A BaseException that the verifier defines itself: no Exception, no exit."""


def _raise(exc: BaseException) -> Callable[[dict[str, Any], ToolContext], Verdict]:
    def check(args: dict[str, Any], ctx: ToolContext) -> Verdict:
        raise exc

    return check


@pytest.mark.parametrize(
    ("raised", "note"),
    [
        (ValueError(), "it raised ValueError"),
        (KeyError("charge_7"), "it raised KeyError: 'charge_7'"),
        # Raised by the verifier itself, before its deadline: an error, not a timeout.
        (TimeoutError("read timed out"), "it raised TimeoutError: read timed out"),
        (Unprintable(), "it raised Unprintable: Unprintable()"),
        (ValueError("bad \udcff byte"), "it raised ValueError: bad \\udcff byte"),
        # A command-line library inside the verifier exits: its thread turns that into an error.
        (SystemExit(2), "it raised SystemExit: 2"),
        (KeyboardInterrupt(), "it raised KeyboardInterrupt"),
        (StopIteration(), "it raised StopIteration"),
        (GeneratorExit(), "it raised GeneratorExit"),
        (Boom("the vault is sealed"), "it raised Boom: the vault is sealed"),
    ],
    ids=[
        "no message",
        "key error",
        "its own timeout",
        "str raises",
        "lone surrogate",
        "system exit",
        "keyboard interrupt",
        "stop iteration",
        "generator exit",
        "own base exception",
    ],
)
@pytest.mark.asyncio
async def test_the_note_says_what_the_verifier_raised(raised, note):
    """The note is Type: message, as a tool's error shows it: cleaned, so the log can store it, with no dangling colon."""
    assert await ask(_raise(raised)) == still_unknown(note)


@pytest.mark.asyncio
async def test_a_long_error_is_cut_to_2000_characters():
    verdict = await ask(_raise(ValueError("x" * 5_000)))
    assert verdict.text == "it raised ValueError: " + "x" * 2_000


@pytest.mark.parametrize("exc_type", [SystemExit, KeyboardInterrupt, GeneratorExit, Boom])
@pytest.mark.asyncio
async def test_an_async_verifier_that_exits_cannot_tell(exc_type):
    """On the event loop, a SystemExit or KeyboardInterrupt from the verifier's own code would stop the loop. It is the verifier's failure, as it is a tool's. So is a GeneratorExit or a BaseException of its own: run_verifier never raises except on a cancel (ADR 0009 2.5), and one that got out would leave the cut-off call with no verdict and no person (I-1)."""

    async def check(args: dict[str, Any], ctx: ToolContext) -> Verdict:
        raise exc_type()

    assert await ask(check) == still_unknown(f"it raised {exc_type.__name__}")


@pytest.mark.parametrize("exc_type", [GeneratorExit, Boom])
@pytest.mark.asyncio
async def test_an_awaitable_that_raises_a_base_exception_cannot_tell(exc_type):
    """A sync verifier's awaitable runs on the event loop too, so the same holds for it."""

    class Lookup:
        def __await__(self) -> Any:
            raise exc_type()
            yield  # a generator, as __await__ must be

    assert await ask(lambda args, ctx: Lookup()) == still_unknown(f"it raised {exc_type.__name__}")


@pytest.mark.parametrize("cancelled_first", [False, True], ids=["closed", "cancelled, then closed"])
@pytest.mark.asyncio
async def test_closing_the_runner_is_not_an_answer(cancelled_first):
    """A GeneratorExit thrown into run_verifier by close() (a task destroyed while it waits, say) is not the verifier's, and not a cancel either, even with a cancel requested: it goes through, and the verifier is closed with it. A closed coroutine that answered, or raised CancelledError, would make close() itself raise."""
    entered = asyncio.Event()
    closed = asyncio.Event()

    async def check(args: dict[str, Any], ctx: ToolContext) -> Verdict:
        entered.set()
        try:
            await asyncio.sleep(60)
        except GeneratorExit:
            closed.set()
            raise
        return happened("too late")

    async with asyncio.timeout(10):
        task = asyncio.create_task(run_verifier(check, {}, context(), timeout_s=30))
        await entered.wait()
        if cancelled_first:
            task.cancel()
        task.get_coro().close()  # from this task, not the verifier's: raises nothing
        assert closed.is_set()
        task.cancel()  # its coroutine is closed under it: the task ends with an error
        with pytest.raises((asyncio.CancelledError, RuntimeError)):
            await task


@pytest.mark.parametrize(
    ("returned", "note"),
    [
        (None, "it returned None, not a Verdict"),
        (True, "it returned a value of type bool, not a Verdict"),
        ("happened", "it returned a value of type str, not a Verdict"),
        ({"kind": "happened", "text": "paid"}, "it returned a value of type dict, not a Verdict"),
    ],
    ids=["None", "bool", "str", "dict"],
)
@pytest.mark.parametrize("kind", ["sync", "async"])
@pytest.mark.asyncio
async def test_a_value_that_is_not_a_verdict_cannot_tell(returned, note, kind, caplog):
    """A verifier that forgot its return, or returned a flag: the note names the type, never the value, which could be long or hold a secret."""
    if kind == "sync":

        def check(args: dict[str, Any], ctx: ToolContext) -> Any:
            return returned

    else:

        async def check(args: dict[str, Any], ctx: ToolContext) -> Any:
            return returned

    with caplog.at_level(logging.WARNING, logger="meshloop.verify"):
        assert await ask(check) == still_unknown(note)
    assert [r.getMessage() for r in caplog.records if r.name == "meshloop.verify"] == [
        f"the verifier for call 'c1' (run 'run-1') {note.removeprefix('it ')}"
    ]


@pytest.mark.asyncio
async def test_an_awaitable_that_gives_another_awaitable_is_not_a_verdict_and_is_closed():
    """An awaitable is awaited once. One that gives a coroutine is a mistake: the coroutine is closed, so Python never warns that it was not awaited."""

    async def inner() -> Verdict:
        return happened("paid")

    async def check(args: dict[str, Any], ctx: ToolContext) -> Any:
        return inner()

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        verdict = await ask(check)
        gc.collect()
    assert verdict == still_unknown("it returned a value of type coroutine, not a Verdict")
    assert not [w for w in caught if "never awaited" in str(w.message)]


@pytest.mark.asyncio
async def test_something_that_cannot_be_called_cannot_tell():
    assert await ask(None) == still_unknown(
        "it raised TypeError: the first argument must be callable"
    )


@pytest.mark.asyncio
async def test_a_cancelled_error_from_inside_the_verifier_is_its_failure():
    """Something the verifier awaited was cancelled; the run was not. Left to propagate, it would look like someone stopping the run."""

    async def check(args: dict[str, Any], ctx: ToolContext) -> Verdict:
        raise asyncio.CancelledError()

    assert await ask(check) == still_unknown(CANCELLED_INSIDE)


# ---------------------------------------------------------------------------------------
# 4. Hangs: a verifier past its timeout cannot tell either
# ---------------------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_a_sync_verifier_that_hangs_past_its_timeout_cannot_tell(pool, release, caplog):
    """Python cannot stop a thread: the verifier keeps its thread until it returns. Its caller stops waiting at the deadline, and the thread counts as late, as a sync tool's does, so it takes no thread from the calls behind it."""
    threads = pool()
    started = threading.Event()

    def check(args: dict[str, Any], ctx: ToolContext) -> Verdict:
        started.set()
        release.wait(timeout=10)
        return happened("too late")

    began = time.monotonic()
    with caplog.at_level(logging.WARNING, logger="meshloop.verify"):
        verdict = await ask(check, timeout_s=0.05)
    assert verdict == still_unknown("it did not finish within 0.05 seconds")
    assert time.monotonic() - began < 5  # it did not wait for the thread
    assert started.is_set() and threads.load() == (1, 1)  # one thread, running late
    assert any("stopped waiting for its thread" in r.getMessage() for r in caplog.records)
    release.set()
    assert eventually(lambda: threads.load()[1] == 0)


@pytest.mark.asyncio
async def test_an_async_verifier_that_hangs_is_cancelled_at_its_timeout():
    cancelled = asyncio.Event()

    async def check(args: dict[str, Any], ctx: ToolContext) -> Verdict:
        try:
            await asyncio.sleep(60)
        except asyncio.CancelledError:
            cancelled.set()
            raise
        return happened("too late")

    assert await ask(check, timeout_s=0.05) == still_unknown(
        "it did not finish within 0.05 seconds"
    )
    assert cancelled.is_set()


@pytest.mark.asyncio
async def test_a_verdict_given_only_after_the_deadline_does_not_count():
    """A verifier that ignores its cancel and answers anyway gave that answer after its caller stopped trusting it, often a fallback such as "did not happen". A person is asked instead."""

    async def check(args: dict[str, Any], ctx: ToolContext) -> Verdict:
        try:
            await asyncio.sleep(60)
        except asyncio.CancelledError:
            return did_not_happen("no answer in time, so it probably failed")
        return happened("on time")

    assert await ask(check, timeout_s=0.05) == still_unknown(
        "it did not finish within 0.05 seconds"
    )


@pytest.mark.asyncio
async def test_an_awaitable_from_a_sync_verifier_shares_the_deadline():
    async def slow() -> Verdict:
        await asyncio.sleep(60)
        return happened("too late")

    assert await ask(lambda args, ctx: slow(), timeout_s=0.05) == still_unknown(
        "it did not finish within 0.05 seconds"
    )


@pytest.mark.asyncio
async def test_a_verifier_that_could_not_start_never_ran(pool, release):
    """Every tool thread was busy until the deadline: the verifier never ran, and never will. The note says why, with the counts an operator needs."""
    threads = pool(size=1, limit=1)
    blocker = threads.submit(lambda: release.wait(timeout=10))
    assert eventually(lambda: blocker.future.running())
    ran = threading.Event()

    def check(args: dict[str, Any], ctx: ToolContext) -> Verdict:
        ran.set()
        return happened("paid")

    verdict = await ask(check, timeout_s=0.1)
    assert verdict == still_unknown(
        "it could not start within 0.1 seconds: all 1 tool threads were busy, 0 of them with "
        "calls past their timeout"
    )
    assert not threads._queue  # dropped from the queue at once, not left for a thread to skip
    release.set()
    assert eventually(lambda: blocker.future.done())
    assert eventually(lambda: threads.load() == (1, 0))
    assert not ran.is_set()  # dropped, not run late


@pytest.mark.asyncio
async def test_a_verifier_whose_thread_finished_while_the_loop_was_busy_keeps_its_verdict(
    pool, monkeypatch
):
    """The thread answered in time, but the event loop was busy (a slow sync hook, a long JSON encode) until after the deadline. The deadline won the race, and the verdict the thread had already given counts."""
    threads = pool()
    finished = threading.Event()
    deadlines: list[str | None] = []
    past_deadline = verify._past_deadline

    def spy(*args: Any) -> Verdict:
        verdict = past_deadline(*args)
        deadlines.append(verdict.text)
        return verdict

    monkeypatch.setattr(verify, "_past_deadline", spy)

    def check(args: dict[str, Any], ctx: ToolContext) -> Verdict:
        finished.set()
        return happened("paid, receipt 7")

    async with asyncio.timeout(10):
        task = asyncio.create_task(run_verifier(check, {}, context(), timeout_s=0.1))
        await asyncio.sleep(0)  # the verifier hands its work to a thread, and waits
        # The loop is busy: the thread finishes, and then the deadline passes.
        assert finished.wait(timeout=5)
        # Its job is done, however loaded the machine is: the pool counts a job as busy until
        # its result is set.
        assert eventually(lambda: threads._busy == 0)
        time.sleep(0.3)  # noqa: ASYNC251  blocking the loop is the point
        verdict = await task
    assert verdict == happened("paid, receipt 7")
    assert deadlines == ["paid, receipt 7"]  # the deadline fired, and the thread's answer won


# ---------------------------------------------------------------------------------------
# 5. Cancels: a cancel goes through, and nothing else does
# ---------------------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_a_cancel_goes_through_a_sync_verifier(pool, release):
    """Someone stopping the run is not the verifier's failure: no verdict, the call stays unknown. The thread runs on, counted as late."""
    threads = pool()
    started = threading.Event()

    def check(args: dict[str, Any], ctx: ToolContext) -> Verdict:
        started.set()
        release.wait(timeout=10)
        return happened("too late")

    async with asyncio.timeout(10):
        task = asyncio.create_task(run_verifier(check, {}, context(), timeout_s=30))
        assert await asyncio.to_thread(started.wait, 5)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    assert threads.load() == (1, 1)
    release.set()
    assert eventually(lambda: threads.load()[1] == 0)


@pytest.mark.asyncio
async def test_a_cancel_goes_through_an_async_verifier():
    entered = asyncio.Event()
    cancelled = asyncio.Event()

    async def check(args: dict[str, Any], ctx: ToolContext) -> Verdict:
        entered.set()
        try:
            await asyncio.sleep(60)
        except asyncio.CancelledError:
            cancelled.set()
            raise
        return happened("too late")

    async with asyncio.timeout(10):
        task = asyncio.create_task(run_verifier(check, {}, context(), timeout_s=30))
        await entered.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    assert cancelled.is_set()


TURNED_INTO = {
    "raises": lambda: RuntimeError("cleanup failed"),
    "exits": lambda: SystemExit(1),
    "generator exit": GeneratorExit,
    "own base exception": lambda: Boom("cleanup failed"),
}


@pytest.mark.parametrize("answer", [*TURNED_INTO, "returns"])
@pytest.mark.asyncio
async def test_a_verifier_cannot_swallow_a_cancel(answer):
    """It turns the cancel into another error, whatever BaseException it is, or into an answer: the run is still being stopped, so the cancel goes on."""
    entered = asyncio.Event()

    async def check(args: dict[str, Any], ctx: ToolContext) -> Verdict:
        entered.set()
        try:
            await asyncio.sleep(60)
        except asyncio.CancelledError:
            if answer in TURNED_INTO:
                raise TURNED_INTO[answer]() from None
            return did_not_happen("stopped before it could check")
        return happened("too late")

    async with asyncio.timeout(10):
        task = asyncio.create_task(run_verifier(check, {}, context(), timeout_s=30))
        await entered.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task


@pytest.mark.parametrize("kind", ["sync", "async"])
@pytest.mark.asyncio
async def test_a_cancel_that_was_caught_before_the_verifier_ran_is_not_a_new_one(kind):
    """Task.cancelling() counts every cancel request the task ever got that nobody took back. One that outer code caught before run_verifier started is no cancel of this verifier: its verdict comes back."""
    if kind == "sync":

        def check(args: dict[str, Any], ctx: ToolContext) -> Verdict:
            return happened("paid")

    else:

        async def check(args: dict[str, Any], ctx: ToolContext) -> Verdict:
            return happened("paid")

    async def stale_then_verify() -> Verdict:
        task = asyncio.current_task()
        assert task is not None
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):  # caught, and never uncancel()ed
            await asyncio.sleep(0)
        assert task.cancelling() == 1
        return await run_verifier(check, {}, context(), timeout_s=5)

    async with asyncio.timeout(10):
        assert await asyncio.create_task(stale_then_verify()) == happened("paid")


@pytest.mark.asyncio
async def test_a_cancel_of_a_verifier_that_never_started_drops_it(pool, release):
    threads = pool(size=1, limit=1)
    blocker = threads.submit(lambda: release.wait(timeout=10))
    assert eventually(lambda: blocker.future.running())
    ran = threading.Event()

    async with asyncio.timeout(10):
        task = asyncio.create_task(
            run_verifier(lambda args, ctx: ran.set(), {}, context(), timeout_s=30)
        )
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


# ---------------------------------------------------------------------------------------
# 6. Time limits: one that cannot work leaves the call to a person
# ---------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("timeout_s", "shown"),
    [(0, "0"), (-1.0, "-1.0"), (math.nan, "nan"), (True, "True"), ("5", "'5'"), (None, "None")],
    ids=repr,
)
@pytest.mark.asyncio
async def test_a_time_limit_that_cannot_work_leaves_the_call_to_a_person(timeout_s, shown, caplog):
    """run_verifier never raises except on a cancel (ADR 0009, 2.5), so a person is asked, and the log says why at error level. The verifier is never called: nothing could bound it, since asyncio.timeout(nan) never fires. The agent passes the tool's own timeout_s, which Tool checked by the same rules, so only direct misuse gets here."""
    called = []
    with caplog.at_level(logging.ERROR, logger="meshloop.verify"):
        verdict = await run_verifier(
            lambda args, ctx: called.append(1), {}, context(), timeout_s=timeout_s
        )
    assert verdict == still_unknown(
        f"it was not called: its time limit, {shown}, is not a positive number of seconds"
    )
    assert called == []
    [record] = [r for r in caplog.records if r.name == "meshloop.verify"]
    assert record.levelno == logging.ERROR
    assert record.getMessage() == (
        f"the verifier for call 'c1' (run 'run-1') was not called: timeout_s={shown} is not a "
        "positive number of seconds"
    )


@pytest.mark.asyncio
async def test_an_unbounded_time_limit_works():
    assert await ask(lambda args, ctx: happened("paid"), timeout_s=math.inf) == happened("paid")


def test_the_module_imports_first_in_a_fresh_interpreter():
    """``import meshloop.verify`` before anything else works: the package loads its tools first, and this module reads nothing from them until a verifier runs."""
    src = str(Path(meshloop.__file__).parents[1])
    env = {**os.environ, "PYTHONPATH": src + os.pathsep + os.environ.get("PYTHONPATH", "")}
    code = "import meshloop.verify as v; print(v.__file__); print(v.happened('ok').kind)"
    done = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=60, env=env
    )
    assert done.returncode == 0, done.stderr
    assert done.stdout.split() == [verify.__file__, "happened"]
