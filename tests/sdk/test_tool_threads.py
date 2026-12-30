"""Tests for the tools' own threads: how sync tools run, and what happens to a call that
outlives its deadline.

Python cannot stop a thread, so a sync tool that passes its timeout keeps its thread until
it returns. These tests prove what the runner does about that:

 1. The pool      hung calls cannot take the threads of the calls behind them
 2. In flight     a side effect left running is recorded until its thread ends
 3. Races         a thread that finished just before the deadline keeps its own outcome
 4. Fork          a forked child gets threads of its own

Each test installs a pool of its own and releases every tool it hangs, so the hung threads
of one test never meet the calls of another. Async tests are marked one by one with
@pytest.mark.asyncio, and every await is bounded by asyncio.timeout.
"""

import asyncio
import contextlib
import json
import logging
import os
import signal
import sys
import threading
import time
import traceback
import warnings
from collections.abc import Callable, Iterator
from typing import Any

import httpx
import pytest

from meshloop import Agent, JsonlJournal, OutcomeRequested, StopReason, ToolFinished, tool
from meshloop import agent as agent_module
from meshloop import tools as tools_module
from meshloop.testing import FakeLLM, call, calls, reply
from meshloop.tools import (
    FunctionTool,
    InFlight,
    Tool,
    Toolbox,
    ToolCall,
    ToolContext,
    ToolOutcome,
    idempotency_key,
    in_flight,
)

MAY_HAVE_HAPPENED = (
    "Its action may have happened anyway, or may still happen, so do not repeat it until "
    "someone has checked."
)


def context(call_id: str) -> ToolContext:
    return ToolContext(
        run_id="run-1", call_id=call_id, turn=1, idempotency_key=idempotency_key("run-1", call_id)
    )


async def run(t: Tool, arguments: dict[str, Any], call_id: str = "c1") -> ToolOutcome:
    """Run one call the way the agent does, through a Toolbox, bounded so it cannot hang."""
    call = ToolCall(id=call_id, name=t.name, arguments=json.dumps(arguments))
    async with asyncio.timeout(5):
        return await Toolbox([t]).run(call, context(call_id))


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
def registry(monkeypatch: pytest.MonkeyPatch) -> dict[str, InFlight]:
    """An empty in-flight registry, for this test alone."""
    fresh: dict[str, InFlight] = {}
    monkeypatch.setattr(tools_module, "_in_flight", fresh)
    return fresh


@pytest.fixture
def release() -> Iterator[threading.Event]:
    """The event every hung tool waits on. It is set when the test ends, so no thread
    outlives its test by more than a moment."""
    event = threading.Event()
    yield event
    event.set()


@pytest.fixture
def fetch(release: threading.Event) -> FunctionTool[..., str]:
    """A read-only sync tool whose server never answers. Its timeout is long enough for a slow
    machine to start the thread first: these tests need the call hung on it, not in the queue."""

    def fetch(url: str) -> str:
        """Fetch a URL."""
        release.wait(timeout=5)
        return "late"

    return FunctionTool(fetch, timeout_s=0.5)


# ---------------------------------------------------------------------------------------
# 1. The pool: hung calls cannot take the threads of the calls behind them
# ---------------------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_calls_stuck_past_their_deadline_do_not_take_the_threads_of_the_calls_behind_them(
    pool, fetch
):
    """A sync tool that hangs keeps its thread. In a pool of fixed size, once hung calls filled it, every later sync tool timed out without ever starting. A call past its deadline stops counting against the pool's size, so the next call gets a thread of its own at once. (Its timeout is far shorter than the hang, so it cannot pass by waiting for a hung thread to come free.)"""
    threads = pool(size=2, limit=4)

    def add(a: int, b: int) -> int:
        """Add two numbers."""
        return a + b

    hung = await asyncio.gather(*(run(fetch, {"url": url}, f"c{n}") for n, url in enumerate("ab")))
    assert [outcome.error for outcome in hung] == ["timeout", "timeout"]
    assert threads.load() == (2, 2)  # two threads, both still busy with calls past their deadline
    outcome = await run(FunctionTool(add, timeout_s=1), {"a": 2, "b": 3})
    assert (outcome.output, outcome.error) == ("5", None)
    assert threads.load() == (3, 2)  # a third thread, started for the call behind the hung ones


@pytest.mark.asyncio
async def test_a_side_effect_that_never_started_is_a_known_failure(
    pool, fetch, registry, release, caplog
):
    """With every thread taken (here the pool's hard limit is one thread, and a hung call has it), a call waits in the queue until its deadline. It never started, so nothing can have happened: it is a timeout the model can read, not an unknown outcome that pauses the run for a person. It never starts later either. An operator sees why at WARNING: the model's text alone would not reach the logs."""
    pool(size=1, limit=1)
    caplog.set_level(logging.WARNING, logger="meshloop.tools")
    sent: list[str] = []

    def send_email(to: str) -> str:
        """Send an email."""
        sent.append(to)
        return "sent"

    await run(fetch, {"url": "a"}, "c1")  # holds the only thread past its deadline
    outcome = await run(
        FunctionTool(send_email, side_effect=True, timeout_s=0.05), {"to": "a"}, "c2"
    )
    assert (outcome.error, outcome.unknown) == ("timeout", False)
    assert outcome.output == (
        "Error (timeout): the tool could not start within 0.05 seconds: all 1 tool threads "
        "were busy, 1 of them with calls past their timeout."
    )
    starts = [r for r in caplog.records if "could not start" in r.getMessage()]
    assert [(r.levelno, r.getMessage()) for r in starts] == [
        (
            logging.WARNING,
            "tool 'send_email' (run run-1, call c2) could not start within 0.05 s: all 1 tool "
            "threads were busy, 1 of them with calls past their timeout",
        )
    ]
    release.set()  # the thread comes free; the dropped call must not run on it now
    assert (await run(tool(send_email), {"to": "b"}, "c3")).output == "sent"
    assert (sent, registry) == (["b"], {})


@pytest.mark.parametrize(
    ("settings", "unknown"),
    [
        pytest.param({}, False, id="read-only"),
        pytest.param({"side_effect": True}, True, id="side effect"),
    ],
)
@pytest.mark.asyncio
async def test_an_async_tool_whose_result_could_not_be_drained_in_time_was_cut_off(
    pool, fetch, registry, settings, unknown, caplog
):
    """An async tool's own code runs on the event loop; only the generator it returns is drained on a tool thread. With every thread taken, the drain waited out the deadline in the queue, and the call was reported as one that never started: a known failure, which the model could send again under a new key, although the email had already gone. The tool's code ran, so the call was cut off: unknown for a side effect, a plain timeout for a read."""
    pool(size=1, limit=1)
    caplog.set_level(logging.WARNING, logger="meshloop.tools")
    sent: list[str] = []

    def rows() -> Iterator[str]:
        yield "row 1"
        yield "row 2"

    async def send_report(to: str) -> Iterator[str]:
        """Email a report, then list the rows that went into it."""
        sent.append(to)
        return rows()

    await run(fetch, {"url": "a"}, "c1")  # holds the only thread past its deadline
    t = FunctionTool(send_report, timeout_s=0.05, **settings)
    outcome = await run(t, {"to": "boss@example.com"}, "c2")
    assert sent == ["boss@example.com"]
    assert (outcome.error, outcome.unknown) == ("timeout", unknown)
    assert outcome.output.startswith("Error (timeout): the tool did not finish within 0.05 s")
    assert outcome.output.endswith(MAY_HAVE_HAPPENED) is unknown
    assert registry == {}  # the drain never started, so no thread of the call runs on
    busy = [r.getMessage() for r in caplog.records if "were busy" in r.getMessage()]
    assert busy == [
        "tool 'send_report' (run run-1, call c2) ran, but its result could not be collected "
        "within 0.05 s: all 1 tool threads were busy, 1 of them with calls past their timeout"
    ]


@pytest.mark.parametrize(
    ("settings", "unknown"),
    [
        pytest.param({}, False, id="read-only"),
        pytest.param({"side_effect": True}, True, id="side effect"),
    ],
)
@pytest.mark.asyncio
async def test_a_sync_tool_whose_result_could_not_be_drained_in_time_was_cut_off(
    pool, fetch, registry, settings, unknown, caplog
):
    """TOOLS N1, the same for a sync tool: its own code runs in the call's first job on a tool thread, and an awaitable it returns is finished on the event loop. A generator that gives is drained in a second job. With every thread taken by then, the drain waits out the deadline in the queue, but the tool's code ran: the call was cut off, unknown for a side effect, not a call that could not start."""
    pool(size=1, limit=1)
    caplog.set_level(logging.WARNING, logger="meshloop.tools")
    sent: list[str] = []

    def rows() -> Iterator[str]:
        yield "row 1"
        yield "row 2"

    async def rows_once_the_thread_is_taken() -> Iterator[str]:
        await run(fetch, {"url": "a"}, "c1")  # meanwhile a hung call takes the only thread
        return rows()

    def send_report(to: str) -> Any:
        """Email a report, then list the rows that went into it."""
        sent.append(to)
        return rows_once_the_thread_is_taken()

    t = FunctionTool(send_report, timeout_s=1.5, **settings)
    outcome = await run(t, {"to": "boss@example.com"}, "c2")
    assert sent == ["boss@example.com"]
    assert (outcome.error, outcome.unknown) == ("timeout", unknown)
    assert outcome.output.startswith("Error (timeout): the tool did not finish within 1.5 s")
    assert outcome.output.endswith(MAY_HAVE_HAPPENED) is unknown
    assert registry == {}  # the drain never started, so no thread of the call runs on
    busy = [r.getMessage() for r in caplog.records if "were busy" in r.getMessage()]
    assert busy == [
        "tool 'send_report' (run run-1, call c2) ran, but its result could not be collected "
        "within 1.5 s: all 1 tool threads were busy, 1 of them with calls past their timeout"
    ]


@pytest.mark.asyncio
async def test_a_run_whose_side_effect_never_started_goes_on_without_a_person(pool, fetch):
    """The same case, through the agent: the model reads the timeout and answers, instead of the run pausing with outcome_unknown over a call that never ran."""
    pool(size=1, limit=1)

    @tool(side_effect=True, timeout_s=0.05)
    def send_email(to: str) -> str:
        """Send an email."""
        return "sent"

    llm = FakeLLM(
        calls(call("fetch", {"url": "a"}, id="c1")),
        calls(call("send_email", {"to": "a@example.com"}, id="c2")),
        reply("The mail server was busy; nothing was sent."),
    )
    agent = Agent("fake", provider=llm, tools=[fetch, send_email])
    async with asyncio.timeout(5):
        result = await agent.arun("fetch, then email", run_id="r")
    assert result.stop_reason is StopReason.ANSWER
    finished = [(e.call_id, e.error) for e in result.events if isinstance(e, ToolFinished)]
    assert finished == [("c1", "timeout"), ("c2", "timeout")]


@pytest.mark.parametrize(
    "drain",
    [
        pytest.param("queued", id="its drain waited for a thread until the deadline"),
        pytest.param("slow", id="its rows were still coming at the deadline"),
    ],
)
@pytest.mark.asyncio
async def test_a_run_whose_side_effect_ran_but_whose_result_was_not_drained_in_time_pauses(
    pool, fetch, registry, release, drain
):
    """TOOLS request 5, through the agent: an async tool emails a report and returns a generator of its rows, which a tool thread drains. The drain did not end by the deadline, because a hung call had the only thread, or because the rows came slowly. The email had gone, so a timeout result would let the model send the report again under a new key. The run pauses for a person instead: the call gets no result, and the model is not asked again. A drain still running is in the in-flight registry, and the person is told so."""
    pool(size=1, limit=1)
    sent: list[str] = []

    def rows() -> Iterator[str]:
        if drain == "slow":
            release.wait(timeout=5)
        yield "row 1"

    @tool(side_effect=True, timeout_s=0.05)
    async def send_report(to: str) -> Iterator[str]:
        """Email a report, then list the rows that went into it."""
        sent.append(to)
        return rows()

    hung = [calls(call("fetch", {"url": "a"}, id="c1"))] if drain == "queued" else []
    llm = FakeLLM(*hung, calls(call("send_report", {"to": "boss@example.com"}, id="c2")))
    agent = Agent("fake", provider=llm, tools=[fetch, send_report])
    async with asyncio.timeout(5):
        result = await agent.arun("Email the report.", run_id="r")
    assert result.stop_reason is StopReason.OUTCOME_UNKNOWN
    assert [c.id for c in result.unknown_outcomes] == ["c2"]
    finished = [e.call_id for e in result.events if isinstance(e, ToolFinished)]
    assert finished == ["c1" for _ in hung]  # the hung fetch timed out; the email has no result
    assert sent == ["boss@example.com"] and llm.calls_made == len(hung) + 1
    (asked,) = [e for e in result.events if isinstance(e, OutcomeRequested)]
    left_running = [(entry.call_id, entry.done()) for entry in registry.values()]
    if drain == "slow":
        assert left_running == [("c2", False)] and "still running" in (asked.note or "")
    else:
        assert left_running == [] and (asked.note or "").startswith("Error (timeout): ")


@pytest.mark.asyncio
async def test_forty_side_effects_at_once_all_run_and_none_has_an_unknown_outcome(pool, registry):
    """asyncio's default pool has min(32, CPUs + 4) threads, so in one reply of 40 sync side effects the last ones waited out their timeout in the queue and came back unknown: the run paused for a person over calls that had never run. The pool is sized for tools that wait on I/O. The barrier passes only if all 40 run at once."""
    pool()
    together = threading.Barrier(40)

    def notify(user: str) -> str:
        """Notify a user."""
        together.wait(timeout=2)
        return f"notified {user}"

    t = FunctionTool(notify, side_effect=True, timeout_s=1)
    outcomes = await asyncio.gather(*(run(t, {"user": f"u{n}"}, f"c{n}") for n in range(40)))
    assert [outcome.unknown for outcome in outcomes] == [False] * 40
    assert sorted(o.output for o in outcomes) == sorted(f"notified u{n}" for n in range(40))
    assert registry == {}


@pytest.mark.asyncio
async def test_a_call_left_running_is_logged_with_how_many_threads_run_late(pool, fetch, caplog):
    """An operator sees each thread that outlives its call, and how many do so now: a number that keeps growing means a hung dependency."""
    pool()
    caplog.set_level(logging.WARNING, logger="meshloop.tools")
    await asyncio.gather(*(run(fetch, {"url": url}, f"c{n}") for n, url in enumerate("ab")))
    messages = [r.getMessage() for r in caplog.records if r.name == "meshloop.tools"]
    assert len(messages) == 2
    for message in messages:
        assert "stopped waiting for its thread (its timeout of 0.5 s passed)" in message
        assert "but the thread runs on: Python cannot stop a thread." in message
    counts = sorted(m.removesuffix(".").rsplit(" ", 1)[1] for m in messages)
    assert counts == ["1", "2"]


# ---------------------------------------------------------------------------------------
# 2. In flight: a side effect left running is recorded until its thread ends
# ---------------------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_a_side_effect_left_running_is_in_flight_until_its_thread_ends(
    pool, registry, caplog
):
    """While the thread runs, the agent must neither run the call again nor accept a person's word for what it did: the call is recorded under its idempotency key. When the thread ends, the record holds the outcome the call would have had on time: the same text, escaped and capped the same way. An operator sees it end at WARNING, with the run and the call it belongs to."""
    pool()
    caplog.set_level(logging.WARNING, logger="meshloop.tools")
    release = threading.Event()

    def wire_money(cents: int) -> str:
        """Wire money to a supplier."""
        release.wait(timeout=5)
        return "wired to report-\udc80.txt, " * 5

    t = FunctionTool(wire_money, side_effect=True, timeout_s=0.05, max_output_chars=30)
    try:
        cut = await run(t, {"cents": 100}, "c7")
        entry = in_flight(context("c7").idempotency_key)
        assert cut.unknown and entry is not None
        assert (entry.call_id, entry.name, entry.done()) == ("c7", "wire_money", False)
        async with asyncio.timeout(1):
            assert await entry.wait(0) is None  # still running
    finally:
        release.set()
    async with asyncio.timeout(5):
        settled = await entry.wait(2)
    on_time = await run(t, {"cents": 100}, "c8")  # the same call, now that it returns at once
    assert settled is not None and entry.done()
    assert (settled.output, settled.error, settled.unknown) == (on_time.output, None, False)
    # escaped first ("\udc80" is six characters of text), then capped
    assert (
        settled.output
        == "wired to report-\\udc80.txt, wi\n[truncated: showing 30 of 140 characters]"
    )
    assert settled.duration_ms >= 50
    ended = [r for r in caplog.records if "past its deadline:" in r.getMessage()]
    assert [r.levelno for r in ended] == [logging.WARNING]
    assert ended[0].getMessage().startswith("tool 'wire_money' (run run-1, call c7) ended ")
    assert ended[0].getMessage().endswith(" after it started, past its deadline: it succeeded")


@pytest.mark.parametrize(
    ("error", "output", "unknown"),
    [
        pytest.param(
            ConnectionRefusedError("the bank is closed"),
            "Error (exception): ConnectionRefusedError: the bank is closed",
            False,
            id="a refused connection: nothing was done",
        ),
        pytest.param(
            TimeoutError("the bank did not answer"),
            f"Error (exception): TimeoutError: the bank did not answer. {MAY_HAVE_HAPPENED}",
            True,
            id="a read timeout: still unknown",
        ),
    ],
)
@pytest.mark.asyncio
async def test_a_side_effect_left_running_settles_with_its_failure(
    pool, registry, error, output, unknown
):
    """A thread that ends with an exception settles the record as an on-time call would end: an ordinary failure, or, when the failure leaves the outcome open, an unknown outcome the agent must not treat as known."""
    pool()
    release = threading.Event()

    def wire_money(cents: int) -> str:
        """Wire money to a supplier."""
        release.wait(timeout=5)
        raise error

    try:
        await run(FunctionTool(wire_money, acts_last=True, timeout_s=0.05), {"cents": 1}, "c1")
        entry = in_flight(context("c1").idempotency_key)
        assert entry is not None
    finally:
        release.set()
    async with asyncio.timeout(5):
        settled = await entry.wait(2)
    assert settled is not None
    assert (settled.output, settled.error, settled.unknown) == (output, "exception", unknown)


@pytest.mark.asyncio
async def test_a_read_only_call_left_running_is_never_tracked(pool, fetch, registry):
    """Only a side effect needs a record: a read-only call can simply be made again."""
    pool()
    outcome = await run(fetch, {"url": "a"}, "c3")
    assert (outcome.error, outcome.unknown, registry) == ("timeout", False, {})


@pytest.mark.asyncio
async def test_cancelling_the_run_leaves_a_running_side_effect_in_flight(pool, registry):
    """A run cancelled while a sync side effect runs stops waiting, but the thread runs on all the same. It is recorded too, so that a resume in this process does not start the call again while it runs."""
    pool()
    started, release = threading.Event(), threading.Event()

    def wire_money(cents: int) -> str:
        """Wire money to a supplier."""
        started.set()
        release.wait(timeout=5)
        return "wired"

    box = Toolbox([FunctionTool(wire_money, side_effect=True)])
    call_9 = ToolCall(id="c9", name="wire_money", arguments='{"cents": 1}')
    async with asyncio.timeout(5):
        task = asyncio.create_task(box.run(call_9, context("c9")))
        assert await asyncio.to_thread(started.wait, 2)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        entry = in_flight(context("c9").idempotency_key)
        assert entry is not None and not entry.done()
        release.set()
        settled = await entry.wait(2)
    assert settled is not None
    assert (settled.output, settled.error, settled.unknown) == ("wired", None, False)


# ---------------------------------------------------------------------------------------
# 3. Races: a thread that finished just before the deadline keeps its own outcome
# ---------------------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_a_call_whose_thread_finished_before_the_deadline_was_handled_keeps_its_outcome(
    pool, registry
):
    """The thread finished in time, but the event loop was busy (a slow sync hook, a long JSON encode) until after the deadline. The deadline won, and a side effect that had succeeded came back unknown and paused the run. Its real outcome counts."""
    pool()

    def send_email(to: str) -> str:
        """Send an email."""
        return f"sent to {to}"

    box = Toolbox([FunctionTool(send_email, side_effect=True, timeout_s=0.05)])
    call_1 = ToolCall(id="c1", name="send_email", arguments='{"to": "a@example.com"}')
    async with asyncio.timeout(5):
        task = asyncio.create_task(box.run(call_1, context("c1")))
        await asyncio.sleep(0)  # the call hands its work to a thread, and waits
        time.sleep(0.3)  # noqa: ASYNC251  the loop is busy past the deadline; the thread is done
        outcome = await task
    assert (outcome.output, outcome.error, outcome.unknown) == (
        "sent to a@example.com",
        None,
        False,
    )
    assert registry == {}


@pytest.mark.asyncio
async def test_a_failure_from_before_the_deadline_was_handled_is_judged_like_any_other(pool):
    """The same, for a call that failed: its KeyError came after the email had gone."""
    pool()

    def send_email(to: str) -> str:
        """Send an email."""
        raise KeyError("id")

    box = Toolbox([FunctionTool(send_email, side_effect=True, timeout_s=0.05)])
    call_1 = ToolCall(id="c1", name="send_email", arguments='{"to": "a@example.com"}')
    async with asyncio.timeout(5):
        task = asyncio.create_task(box.run(call_1, context("c1")))
        await asyncio.sleep(0)
        time.sleep(0.3)  # noqa: ASYNC251  as above
        outcome = await task
    assert outcome.output.startswith("Error (exception): KeyError: 'id'")
    assert outcome.unknown


# ---------------------------------------------------------------------------------------
# 4. Fork: a forked child gets threads of its own
# ---------------------------------------------------------------------------------------

needs_fork = pytest.mark.skipif(
    sys.platform == "win32" or not hasattr(os, "fork"), reason="os.fork is POSIX-only"
)


def in_forked_child(work: Callable[[], str], timeout_s: float = 3.0) -> str:
    """Run ``work()`` in a child made by ``os.fork()``, and return the text it reports. A
    child still running after ``timeout_s`` is ended by an alarm signal, however it is
    stuck (a cancelled run can wait for good on a journal write), so the test fails with an
    AssertionError instead of hanging."""
    read_end, write_end = os.pipe()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)  # 3.12+: this process has threads
        pid = os.fork()
    if pid == 0:  # the child: report, then leave at once, skipping pytest's own exit
        code = 1
        try:
            signal.signal(signal.SIGALRM, signal.SIG_DFL)  # the alarm ends the process
            signal.setitimer(signal.ITIMER_REAL, timeout_s)
            os.close(read_end)
            os.write(write_end, work().encode())
            code = 0
        except BaseException:
            traceback.print_exc()
        finally:
            os._exit(code)
    os.close(write_end)
    deadline = time.monotonic() + timeout_s + 2  # a backstop: the child's alarm comes first
    while (waited := os.waitpid(pid, os.WNOHANG))[0] == 0:
        if time.monotonic() > deadline:
            os.kill(pid, signal.SIGKILL)
            os.waitpid(pid, 0)
            os.close(read_end)
            pytest.fail(f"the forked child did not finish within {timeout_s} s")
        time.sleep(0.01)
    with os.fdopen(read_end, "rb") as pipe:
        report = pipe.read().decode()
    code = os.waitstatus_to_exitcode(waited[1])
    assert code == 0, (
        f"the forked child ended with code {code} (-{signal.SIGALRM:d}: its time ran out): {report}"
    )
    return report


def lookup(sku: str) -> str:
    """Look up an item by its stock keeping unit."""
    return f"{sku}: in stock"


def grow_the_pool() -> None:
    """Run four sync calls at once, so the pool has four threads, idle by the end."""

    async def four_at_once() -> list[ToolOutcome]:
        together = threading.Barrier(4)

        def meet(n: int) -> int:
            """Wait until four calls run at once."""
            together.wait(timeout=2)
            return n

        return await asyncio.gather(*(run(tool(meet), {"n": n}, f"c{n}") for n in range(4)))

    assert [o.output for o in asyncio.run(four_at_once())] == ["0", "1", "2", "3"]


@contextlib.contextmanager
def held_by_another_thread(*locks: Any) -> Iterator[None]:
    """Each lock held by another thread while the block runs, as a lock can be held by some
    thread of a server at the moment it forks: the child gets a copy of the lock, still
    held, and no thread that could ever release it."""
    holding, done = threading.Event(), threading.Event()

    def hold() -> None:
        with contextlib.ExitStack() as stack:
            for lock in locks:
                stack.enter_context(lock)
            holding.set()
            done.wait(timeout=10)

    holder = threading.Thread(target=hold, daemon=True)
    holder.start()
    assert holding.wait(timeout=2)
    try:
        yield
    finally:
        done.set()
        holder.join(timeout=2)


@needs_fork
def test_a_forked_child_runs_sync_tools_on_threads_of_its_own(pool, registry):
    """After os.fork() only the forking thread exists in the child, but the child kept the parent's pool, which believed it had idle threads: every sync tool waited for a thread that was not there, until its timeout. It kept the parent's in-flight records too, of threads it does not have, and a lock some parent thread held at the fork stayed held in it for good. The child starts with no pool, no records and new locks, and makes its own."""
    pool()
    grow_the_pool()
    parents = context("c0").idempotency_key
    tools_module._track(parents, "c0", "wire_money")  # a side effect the parent left running

    def in_child() -> str:
        outcome = asyncio.run(asyncio.wait_for(run(tool(lookup), {"sku": "usb-c"}), 1))
        inherited = in_flight(parents)
        own = tools_module._track(context("c1").idempotency_key, "c1", "wire_money")
        own._settle(ToolOutcome(output="wired", error=None, duration_ms=1.0))
        settled = in_flight(context("c1").idempotency_key)
        return f"{outcome.output}; the parent's record: {inherited}; its own: {settled is own}"

    with held_by_another_thread(tools_module._tool_pool_lock, tools_module._in_flight_lock):
        report = in_forked_child(in_child)
    assert report == "usb-c: in stock; the parent's record: None; its own: True"


class Leaseless:
    """A journal with only load and append, as one written for a database may be: the agent
    then keeps a run from being driven twice by a guard of its own, by run id."""

    def __init__(self, inner: JsonlJournal) -> None:
        self.inner = inner

    async def load(self, run_id: str) -> Any:
        return await self.inner.load(run_id)

    async def append(self, run_id: str, record: Any) -> None:
        await self.inner.append(run_id, record)


@needs_fork
@pytest.mark.parametrize(
    "leased", [True, False], ids=["the journal's lease", "the agent's guard for a leaseless one"]
)
def test_a_forked_child_runs_an_agent_with_a_journal_and_a_sync_tool(pool, tmp_path, leased):
    """A server that has run agents with a JsonlJournal and sync tools forks a worker (CHAOS-8). The worker's run must answer, and not wait forever on threads it did not inherit, or on a lock that some thread of the parent held at the fork. Each part starts the child afresh: the journal its threads and locks (JOURNAL-3), the tools their pool and records (TOOLS-12), and the agent the guard it keeps for a journal without a lease, and its lock (CORE-2). The three fork handlers run together here, as they do in a real worker."""
    pool()
    journal = JsonlJournal(tmp_path)
    store = journal if leased else Leaseless(journal)

    def agent() -> Agent:
        llm = FakeLLM(calls(call("lookup", {"sku": "usb-c"})), reply("It is in stock."))
        return Agent("fake", provider=llm, tools=[lookup], journal=store)

    async def first_run() -> StopReason:
        async with asyncio.timeout(5):
            return (await agent().arun("is usb-c in stock?", run_id="parent")).stop_reason

    assert asyncio.run(first_run()) is StopReason.ANSWER  # the journal and the pool have threads

    def in_child() -> str:
        result = asyncio.run(agent().arun("and now?", run_id="child"))
        return f"{result.stop_reason.value}: {result.answer}"

    locks = (
        journal._guard,
        tools_module._tool_pool_lock,
        tools_module._in_flight_lock,
        agent_module._local_leases_lock,
        agent_module._warned_lock,
    )
    with held_by_another_thread(*locks):
        assert in_forked_child(in_child, timeout_s=1.5) == "answer: It is in stock."


@pytest.mark.asyncio
async def test_a_copy_never_takes_another_copys_attempt_as_its_own(registry):
    """HN1: copies of an idempotent call share the first copy's key, and the record of an attempt left running is filed by key. A copy that was cut off must not read the first copy's record as its own outcome, or it would report what another call did and never run. Here a settled record of copy p0 sits under the shared key when copy p1 is retried: p1 runs again itself."""
    attempts: list[str] = []

    @tool(idempotent=True)
    def charge_card(cents: int, ctx: ToolContext) -> str:
        """Charge the customer's card."""
        attempts.append(f"{ctx.call_id}#{ctx.attempt}")
        if attempts[-1] == "p1#1":
            first = tools_module._track(ctx.idempotency_key, "p0", "charge_card")
            first._settle(ToolOutcome(output="p0's late outcome", error=None, duration_ms=1.0))
            raise httpx.ReadTimeout("the payment API did not answer")
        return f"charged {cents} cents"

    llm = FakeLLM(
        calls(*[call("charge_card", {"cents": 500}, id=f"p{i}") for i in range(2)]),
        reply("Charged."),
    )
    agent = Agent("fake", provider=llm, tools=[charge_card])
    async with asyncio.timeout(5):
        result = await agent.arun("Charge $5.")

    outputs = {e.call_id: e.output for e in result.events if isinstance(e, ToolFinished)}
    assert result.stop_reason is StopReason.ANSWER
    assert attempts == ["p0#1", "p1#1", "p1#2"]
    assert outputs == {"p0": "charged 500 cents", "p1": "charged 500 cents"}
