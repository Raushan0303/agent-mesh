"""Layer 1 headline proof: every failure case ends in a defined stop reason.

The claim in the plan: "30/30 failure cases end in a defined stop reason; 0 hangs, 0 crashes".

Each row of ``CASES`` is one way an agent run can go wrong. The model writes broken JSON, a
tool hangs, the budget runs out, a person says no, the process dies in the middle of a tool
call, the HTTP server sends garbage... A row scripts the model (``FakeLLM`` or a fake HTTP
server: no network, no API key, no cost), runs the agent, and names the one stop reason the
run must end in. Then, for every row, the same runner proves the same four things:

1. ``agent.arun`` returned: no exception (0 crashes), inside a 5-second deadline (0 hangs).
2. The run's log keeps every rule in ``assert_log_invariants``, and every model call was
   written down (``model_requested``) before it was sent.
3. Every request to the model began with the previous request, byte for byte, so the
   provider's prompt cache never broke (``assert_cache_safe``).
4. Opening the run again returns the same result and calls nothing: no model call, no tool,
   no new event. A run left open for a provider to come back (``provider_unavailable``) is
   read with ``aget``, since ``arun`` would rightly ask the model again.

Every row runs twice: once with the log in memory, once in JSON-lines files on disk, where
each resume reads the log back from the file as a restarted process would.

A row with ``bug=...`` is a failure case the SDK gets wrong today. It stays in the table as a
strict xfail: it reports "xfailed" while the bug is there, and fails loudly as "XPASS" once it
is fixed, so the marker gets removed and the case starts counting. It may fail only the way
the bug fails (``bug_raises``, an AssertionError unless the row says otherwise): a setup
that breaks some other way fails the test instead of passing for the known bug.

Read the file top to bottom: the log rules, the tools, the table, then the runner.
"""

from __future__ import annotations

import asyncio
import contextlib
import itertools
import random
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import KW_ONLY, dataclass, field
from pathlib import Path
from typing import Any

import httpx
import pytest
from pydantic import BaseModel

from meshloop import (
    Agent,
    AssistantMessage,
    Hooks,
    Journal,
    JsonlJournal,
    MemoryJournal,
    ModelFailed,
    ModelRequest,
    ModelRequested,
    ModelResponded,
    ModelResponse,
    OpenAICompatible,
    Price,
    Provider,
    ProviderError,
    Record,
    RunFinished,
    RunResult,
    RunStarted,
    StopReason,
    ToolCall,
    ToolContext,
    ToolFinished,
    ToolMessage,
    ToolStarted,
    Usage,
    tool,
)
from meshloop.context import DEFAULT_INSTRUCTION, Compaction
from meshloop.events import (
    ApprovalDecided,
    ApprovalRequested,
    CompactionFailed,
    CompactionRequested,
    ContextCompacted,
)
from meshloop.journal_sqlite import SqliteJournal
from meshloop.prompt import prefix_hash, render
from meshloop.testing import FakeLLM, Step, call, calls, refusal, reply
from meshloop.tools import idempotency_key
from meshloop.types import UserMessage
from meshloop.verify import Verdict, did_not_happen, happened, still_unknown

pytestmark = pytest.mark.asyncio

SYSTEM = "You are a careful assistant. Use a tool when it helps."
INPUT = "Please take care of it."
DEADLINE_S = 5.0  # a run that has not returned by then counts as a hang

# The plan's Layer 1 headline. scripts/proofs.py lists it in PROOFS.md with the tests marked
# below as evidence. It "holds" only when every case passes, so a known bug (a strict xfail)
# keeps it at "not proven" until the bug is fixed.
HEADLINE = "30+ failure cases end in a defined stop reason; 0 hangs, 0 crashes"


# ---- 1. The rules every run log keeps ---------------------------------------------------


def assert_log_invariants(result: RunResult, records: Sequence[Record]) -> None:
    """The rules every run log keeps, whatever went wrong. Checked after every run here."""
    events = [r.event for r in records]

    # 1. The journal holds exactly the events the result reports, numbered 0, 1, 2... no gaps.
    assert [r.seq for r in records] == list(range(len(records))), "seq must count up from 0"
    assert tuple(events) == result.events, "the result must report exactly what was stored"

    # 2. The first event is RunStarted, and there is only one.
    assert isinstance(events[0], RunStarted), "a log starts with RunStarted"
    assert sum(isinstance(e, RunStarted) for e in events) == 1

    # 3. A finished run ends with exactly one RunFinished, as its very last event. A paused
    #    run has none: it waits for a person (a decision, or what a cut-off call did). Nor
    #    does a run waiting for its provider: its last event is the failure that may pass.
    finishes = [e for e in events if isinstance(e, RunFinished)]
    if result.paused:
        assert finishes == [], "a paused run must not have a RunFinished"
        waiting = (
            result.pending_approvals
            if result.stop_reason is StopReason.NEEDS_APPROVAL
            else result.unknown_outcomes
        )
        assert waiting, "a paused run must say which calls wait for a person"
    elif result.stop_reason is StopReason.PROVIDER_UNAVAILABLE:
        assert finishes == [] and not result.finished, "the run stays open for a retry"
        last = events[-1]
        assert isinstance(last, ModelFailed) and last.retryable, "it ends with the failure"
    else:
        assert len(finishes) == 1, f"expected exactly one RunFinished, found {len(finishes)}"
        assert isinstance(events[-1], RunFinished), "nothing may be written after RunFinished"
        assert finishes[0].stop_reason is result.stop_reason

    # 4. Each tool call of a reply gets exactly one ToolFinished before the next reply. The
    #    last reply's calls get at most one: the run may have stopped before running them.
    reply_at = [i for i, e in enumerate(events) if isinstance(e, ModelResponded)]
    for n, start in enumerate(reply_at):
        end = reply_at[n + 1] if n + 1 < len(reply_at) else len(events)
        reply_event = events[start]
        assert isinstance(reply_event, ModelResponded)
        asked = [c.id for c in reply_event.message.tool_calls]
        results = [e for e in events[start + 1 : end] if isinstance(e, ToolFinished)]
        finished = [e.call_id for e in results]
        assert reply_event.turn == n + 1, "model replies are numbered 1, 2, 3..."
        assert all(e.turn == reply_event.turn for e in results), "a result names its own turn"
        assert len(finished) == len(set(finished)), "no call may finish twice"
        assert set(finished) <= set(asked), "a result must answer a call of the reply before it"
        if n + 1 < len(reply_at):
            assert sorted(finished) == sorted(asked), "every call finishes before the next reply"

    # 5. Tool messages appear in the order the model asked for the calls, whatever order the
    #    calls finished in, and each carries exactly the text its ToolFinished recorded.
    output = {e.call_id: e.output for e in events if isinstance(e, ToolFinished)}
    messages = list(result.messages)
    for i, message in enumerate(messages):
        if isinstance(message, AssistantMessage):
            expected = [(c.id, output[c.id]) for c in message.tool_calls if c.id in output]
            following = []
            for later in messages[i + 1 :]:
                if not isinstance(later, ToolMessage):
                    break
                following.append((later.tool_call_id, later.content))
            assert following == expected, "tool messages must follow the model's order"
    assert sum(isinstance(m, ToolMessage) for m in messages) == len(output)

    # 6. result.turns counts the model replies in the log.
    assert result.turns == len(reply_at), "result.turns must equal the ModelResponded count"

    # 7. A failed call tells the model so, in a form it can read: "Error (<kind>): ...".
    for e in events:
        if isinstance(e, ToolFinished) and e.error is not None:
            assert e.output.startswith(f"Error ({e.error}):"), e.output

    # 8. A side effect is announced before it runs: ToolStarted comes before its result and
    #    carries the key made from what the log holds (run id, the run's nonce, call id), so
    #    it is the same across resumes.
    nonce = events[0].nonce if isinstance(events[0], RunStarted) else ""
    for i, e in enumerate(events):
        if isinstance(e, ToolStarted):
            key = idempotency_key(result.run_id, e.call_id, nonce)
            assert e.idempotency_key == key
            assert not any(
                isinstance(x, ToolFinished) and x.call_id == e.call_id for x in events[:i]
            ), "ToolStarted must come before the call's result"

    # 9. The run itself saw no prompt-cache break, and one fixed prefix (system + tools).
    assert result.prefix_breaks == 0
    assert len({e.prefix_hash for e in events if isinstance(e, ModelResponded)}) <= 1

    # 10. Every model call is written down before it is sent (model_requested), and every
    #     reply or failure answers the request just before it. No story here dies during a
    #     model call, so each request is answered by the very next event.
    for i, e in enumerate(events):
        if isinstance(e, ModelResponded | ModelFailed):
            before = events[i - 1]
            assert isinstance(before, ModelRequested), f"{e.type} without a request before it"
            assert before.turn == e.turn, "a reply answers its own turn's request"
        if isinstance(e, ModelRequested):
            after = events[i + 1] if i + 1 < len(events) else None
            assert isinstance(after, ModelResponded | ModelFailed), "a request left unanswered"
        if isinstance(e, ContextCompacted | CompactionFailed):
            before = events[i - 1]
            assert isinstance(before, CompactionRequested), f"{e.type} without a request before it"
            assert (before.turn, True) == (e.turn, e.turn <= result.turns + 1)


def assert_cache_safe(requests: Sequence[ModelRequest]) -> None:
    """The prompt-cache rule, checked on the requests the model really got: each one starts
    with the previous one byte for byte, under a system prompt and tool list that never change.
    The request after a call for a summary is the one exception: the summary stands in it for the
    old turns, which is what the call was paid for (ADR 0011)."""
    for before, after in itertools.pairwise(requests):
        if before.messages[-1] == UserMessage(content=DEFAULT_INSTRUCTION):
            continue
        assert render(after).startswith(render(before)), "a request rewrote an earlier part"
    assert len({prefix_hash(r) for r in requests}) <= 1, "system prompt or tools changed mid-run"


def tool_results(result: RunResult) -> list[ToolFinished]:
    """Every tool result of the run, in the order the model asked for the calls."""
    by_id = {e.call_id: e for e in result.events if isinstance(e, ToolFinished)}
    return [
        by_id[c.id]
        for e in result.events
        if isinstance(e, ModelResponded)
        for c in e.message.tool_calls
        if c.id in by_id
    ]


# ---- 2. Tools that each misbehave in one specific way -------------------------------------


class Probe:
    """What happened during one test: which tool bodies really ran, plus the few shared
    objects some cases need. Reset before every test, so nothing leaks between cases."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.ran: list[str] = []  # the name of every tool body that actually executed
        self.cancel = asyncio.Event()  # the cooperative cancel passed to every arun
        self.in_tool = asyncio.Event()  # set by a tool that hangs, so the test can crash it
        self.barrier = asyncio.Barrier(3)  # three calls get through only if they run at once
        self.http_attempts = 0  # HTTP requests the fake server received, retries included
        self.sleeps: list[float] = []  # backoff waits the provider asked for
        self.keys: list[str] = []  # idempotency keys an idempotent tool was called with


PROBE = Probe()


@pytest.fixture(autouse=True)
def _fresh_probe() -> None:
    PROBE.reset()


class Item(BaseModel):
    name: str
    qty: int


@tool
def add(a: int, b: int) -> int:
    """Add two integers."""
    PROBE.ran.append("add")
    return a + b


@tool
def explode() -> str:
    """A tool with a bug: it always raises."""
    PROBE.ran.append("explode")
    raise ValueError("disk on fire")


@tool(timeout_s=0.05)
async def hang() -> str:
    """An async tool that needs far longer than its 0.05 s timeout."""
    PROBE.ran.append("hang")
    await asyncio.sleep(10)
    return "finished"  # never reached: the timeout cancels the sleep


@tool(timeout_s=0.05)
def hang_sync() -> str:
    """A plain function that sleeps past its timeout. It runs in a worker thread, which Python
    cannot stop, so the agent has to stop *waiting* for it instead."""
    PROBE.ran.append("hang_sync")
    time.sleep(0.3)
    return "woke up"  # too late: the model was already told the call timed out


@tool(max_output_chars=100)
def flood() -> str:
    """Returns 10,000 characters, far more than the 100 the model may read."""
    PROBE.ran.append("flood")
    return "x" * 10_000


@tool
def long_report() -> str:
    """Returns 5,000 characters, more than an agent that offloads shows whole."""
    PROBE.ran.append("long_report")
    return "y" * 5_000


@tool
def structured(kind: str) -> Any:
    """Returns a dict, None or a pydantic model instead of a string."""
    PROBE.ran.append("structured")
    return {"dict": {"a": 1}, "none": None, "model": Item(name="cable", qty=2)}[kind]


@tool(requires_approval=True)
def send_email(to: str) -> str:
    """Send an email. A person must approve each call first."""
    PROBE.ran.append("send_email")
    return f"sent to {to}"


@tool
def delete_file(path: str) -> str:
    """Delete a file. The NoDeletes hook blocks every call."""
    PROBE.ran.append("delete_file")
    return f"deleted {path}"


@tool
async def stop_button() -> str:
    """Sets the run's cancel event, like a Stop button pressed while tools are running."""
    PROBE.ran.append("stop_button")
    PROBE.cancel.set()
    return "stop requested"


@tool(timeout_s=0.5)
async def meet(name: str) -> str:
    """Waits until three calls are inside it at the same moment. Calls run one at a time
    would each wait until their timeout instead."""
    PROBE.ran.append("meet")
    await PROBE.barrier.wait()
    return f"{name} met the others"


@tool
async def nap(seconds: float) -> str:
    """Sleeps briefly, then succeeds: the slow call in a parallel batch."""
    PROBE.ran.append("nap")
    await asyncio.sleep(seconds)
    return f"rested {seconds}s"


@tool
async def lookup(q: str) -> str:
    """Read-only. The first time it runs, it hangs until the test crashes the run."""
    PROBE.ran.append("lookup")
    if PROBE.ran.count("lookup") == 1:
        PROBE.in_tool.set()
        await asyncio.sleep(60)  # cancelled by the test long before this ends
    return f"found {q}"


@tool(side_effect=True)
async def charge_card(cents: int) -> str:
    """Changes the outside world (takes money). The first time, it hangs until the crash."""
    PROBE.ran.append("charge_card")
    if PROBE.ran.count("charge_card") == 1:
        PROBE.in_tool.set()
        await asyncio.sleep(60)
    return f"charged {cents} cents"


def ask_the_bank(arguments: dict[str, Any], ctx: ToolContext) -> Verdict:
    """The check of ``wire_money``: the bank's books show 500 cents, refused 1, and is unsure of
    anything else."""
    verdicts = {
        500: happened("Wired: the bank shows the transfer."),
        1: did_not_happen("the bank refused the transfer"),
    }
    return verdicts.get(arguments["cents"], still_unknown("the bank is slow"))


HANGS_S = 60.0  # wire_money, long enough for the crash that every row with it has


@tool(side_effect=True, verify=ask_the_bank)
async def wire_money(cents: int) -> str:
    """Changes the outside world (moves money), and hangs until the crash."""
    PROBE.ran.append("wire_money")
    PROBE.in_tool.set()
    await asyncio.sleep(HANGS_S)
    return f"wired {cents} cents"


@tool(side_effect=True, timeout_s=0.05)
async def send_invoice(to: str) -> str:
    """Changes the outside world, and takes longer than its 0.05 s timeout. When the agent
    stops waiting, nobody knows whether the invoice went out: the request may have left."""
    PROBE.ran.append("send_invoice")
    await asyncio.sleep(10)
    return f"sent to {to}"


@tool(idempotent=True)
async def refund(cents: int, ctx: ToolContext) -> str:
    """Changes the outside world, but the payment API drops a repeat of the same idempotency
    key, so a cut-off refund may simply be sent again. The first time, it hangs until the crash."""
    PROBE.ran.append("refund")
    PROBE.keys.append(ctx.idempotency_key)
    if PROBE.ran.count("refund") == 1:
        PROBE.in_tool.set()
        await asyncio.sleep(60)
    return f"refunded {cents} cents"


@tool
async def await_cancelled_work() -> str:
    """Awaits work that other code cancelled, so CancelledError comes out of the tool although
    nobody cancelled the run (awaiting a shared task that something else cancelled does this)."""
    PROBE.ran.append("await_cancelled_work")
    work: asyncio.Future[str] = asyncio.get_running_loop().create_future()
    work.cancel()
    return await work


@tool
def list_files() -> str:
    """Returns a file name that is not valid UTF-8. On Linux, os.listdir() hands such names
    back with 'surrogateescape', so a real directory listing can contain one."""
    PROBE.ran.append("list_files")
    return "notes.txt\nreport-\udc80.txt"


class BrokenError(Exception):
    """An exception whose message cannot be built: str(error) itself raises."""

    def __str__(self) -> str:
        raise AttributeError("BrokenError has no 'detail'")


@tool
def raise_broken_error() -> str:
    """Raises an exception whose __str__ is broken, as some library exceptions are."""
    PROBE.ran.append("raise_broken_error")
    raise BrokenError()


TOOLS = [
    add,
    explode,
    hang,
    hang_sync,
    flood,
    long_report,
    structured,
    send_email,
    delete_file,
    stop_button,
    meet,
    nap,
    lookup,
    charge_card,
    wire_money,
    send_invoice,
    refund,
    await_cancelled_work,
    list_files,
    raise_broken_error,
]


class NoDeletes(Hooks):
    """A policy hook: the model may never delete files."""

    def before_tool(self, call: ToolCall, ctx: ToolContext) -> str | None:
        return "deleting files is not allowed" if call.name == "delete_file" else None


async def approve_and_note(call: ToolCall, ctx: ToolContext) -> bool:
    """An async approve callback that notes when it was asked, then says yes."""
    PROBE.ran.append(f"approve:{call.name}")
    return True


# ---- 3. Models: scripted, stuck in a loop, or a real provider on a fake HTTP server -------


class Forever:
    """A model stuck in a rut: the same reply on every call, for as long as it is asked."""

    def __init__(self, response: ModelResponse) -> None:
        self.response = response

    async def complete(self, request: ModelRequest) -> ModelResponse:
        return self.response


class Recorder:
    """Sits between the agent and the case's model and keeps every request, so the runner can
    count model calls and check the prompt-cache rule on what was really sent."""

    def __init__(self, inner: Provider) -> None:
        self.inner = inner
        self.requests: list[ModelRequest] = []

    async def complete(self, request: ModelRequest) -> ModelResponse:
        self.requests.append(request)
        return await self.inner.complete(request)

    async def aclose(self) -> None:
        close = getattr(self.inner, "aclose", None)
        if close is not None:
            await close()


def add_call(a: int, b: int) -> ModelResponse:
    """A model reply that asks for add(a, b)."""
    return calls(call("add", {"a": a, "b": b}))


def answer_with_last_tool_result(request: ModelRequest) -> ModelResponse:
    """A script step that is a function: it reads the request it was sent and answers with
    the last tool result in it."""
    last = request.messages[-1]
    assert isinstance(last, ToolMessage), "the tool result should be the newest message"
    return reply(f"the sum is {last.content}")


async def record_sleep(seconds: float) -> None:
    """The provider's backoff wait, made instant: the test only records how long it would be."""
    PROBE.sleeps.append(seconds)


def ok(text: str) -> httpx.Response:
    """A normal 200 from an OpenAI-compatible server."""
    return httpx.Response(
        200,
        json={
            "choices": [
                {"message": {"role": "assistant", "content": text}, "finish_reason": "stop"}
            ],
            "usage": {"prompt_tokens": 12, "completion_tokens": 3},
        },
    )


def refuse(attempt: int) -> httpx.Response:
    """Every attempt fails to connect, as when the server is down."""
    raise httpx.ConnectError("connection refused")


def time_out(attempt: int) -> httpx.Response:
    """Every attempt reaches the server, but its reply never comes in time: the server may
    have done the work (and billed it) each time."""
    raise httpx.ReadTimeout("the reply did not come in time")


# OpenRouter's mid-generation failure: a 200 whose choice failed part way, with the code
# of what failed upstream.
FAILED_PART_WAY = {
    "choices": [
        {
            "message": {"role": "assistant", "content": "The refund policy says customers can"},
            "finish_reason": "error",
            "error": {"code": 502, "message": "Provider disconnected mid-stream"},
        }
    ]
}


def http_model(answer: Callable[[int], httpx.Response]) -> Callable[[], Provider]:
    """The real OpenAICompatible provider, talking to a fake server. ``answer(n)`` is the
    server's response to HTTP attempt n (1, 2, 3...; retries count). Up to 2 retries."""

    def build() -> Provider:
        def handle(request: httpx.Request) -> httpx.Response:
            PROBE.http_attempts += 1
            return answer(PROBE.http_attempts)

        return OpenAICompatible(
            base_url="http://model.test/v1",
            transport=httpx.MockTransport(handle),
            max_retries=2,
            sleep=record_sleep,
            rng=random.Random(0),
        )

    return build


# ---- 4. Case-specific checks ---------------------------------------------------------------


@dataclass
class Outcome:
    """What a case's extra checks can look at."""

    result: RunResult  # what the last arun returned
    results: list[RunResult]  # every arun of the case, in order (resumes add more)
    requests: list[ModelRequest]  # every request the model was sent


Check = Callable[[Outcome], None]


def tool_says(text: str) -> Check:
    """Some tool result, the text the model reads, contains ``text``."""

    def check(o: Outcome) -> None:
        outputs = [r.output for r in tool_results(o.result)]
        assert any(text in out for out in outputs), f"no tool result mentions {text!r}: {outputs}"

    return check


# Asks for a summary once one turn is finished and another is kept.
COMPACTS: dict[str, Any] = {
    "max_context_tokens": 100_000,
    "compaction": Compaction(trigger=0.01, keep_turns=1, max_summary_tokens=200),
}


def stop_says(text: str) -> Check:
    """The run's own explanation of why it stopped (``result.error``) mentions ``text``."""

    def check(o: Outcome) -> None:
        assert text in (o.result.error or ""), f"{o.result.error!r} does not mention {text!r}"

    return check


def answer_is(text: str) -> Check:
    def check(o: Outcome) -> None:
        assert o.result.answer == text

    return check


def cost_is(usd: float) -> Check:
    def check(o: Outcome) -> None:
        assert o.result.cost_usd == pytest.approx(usd)

    return check


def call_ids_are(*ids: str) -> Check:
    """The call ids as logged, in order: after the agent rewrote missing or duplicate ones."""

    def check(o: Outcome) -> None:
        logged = [
            c.id
            for e in o.result.events
            if isinstance(e, ModelResponded)
            for c in e.message.tool_calls
        ]
        assert logged == list(ids)

    return check


def first_paused_on(*ids: str) -> Check:
    """The first arun paused and listed exactly these calls as waiting for a person."""

    def check(o: Outcome) -> None:
        assert o.results[0].paused
        assert [c.id for c in o.results[0].pending_approvals] == list(ids)

    return check


def model_was_called(times: int) -> Check:
    def check(o: Outcome) -> None:
        assert len(o.requests) == times

    return check


def first_waited_for_the_provider(o: Outcome) -> None:
    """The first arun left the run open for the provider to come back, said why, and a
    later arun took it from there."""
    first = o.results[0]
    assert first.stop_reason is StopReason.PROVIDER_UNAVAILABLE and not first.finished
    assert "upstream went away" in (first.error or "")


def http_attempts(count: int) -> Check:
    """The provider sent ``count`` HTTP requests, retries included, waiting between each two."""

    def check(o: Outcome) -> None:
        assert PROBE.http_attempts == count
        assert len(PROBE.sleeps) == count - 1, "one backoff wait between two attempts"

    return check


def lost_attempts_are(count: int) -> Check:
    """The failed call is recorded as one that may pass, with ``count`` attempts the server
    may have done the work for: each is charged at the call's reservation (ADR 0007 A)."""

    def check(o: Outcome) -> None:
        (failed,) = [e for e in o.result.events if isinstance(e, ModelFailed)]
        assert (failed.retryable, failed.lost_attempts) == (True, count)

    return check


def waited(*seconds: float) -> Check:
    def check(o: Outcome) -> None:
        assert PROBE.sleeps == list(seconds)

    return check


def output_is_capped(o: Outcome) -> None:
    (result,) = tool_results(o.result)
    assert result.output == "x" * 100 + "\n[truncated: showing 100 of 10000 characters]"


def outputs_are_json(o: Outcome) -> None:
    outputs = [r.output for r in tool_results(o.result)]
    assert outputs == ['{"a": 1}', "null", '{"name": "cable", "qty": 2}']


def slow_call_logged_last_but_read_first(o: Outcome) -> None:
    logged = [e.name for e in o.result.events if isinstance(e, ToolFinished)]
    assert logged[-1] == "nap", "the slow call should finish (and be logged) last"
    assert tool_results(o.result)[0].name == "nap", "the model still reads it first"


def text_beside_tool_calls_is_kept(o: Outcome) -> None:
    first_reply = next(m for m in o.result.messages if isinstance(m, AssistantMessage))
    assert first_reply.content == "Let me add those."
    assert first_reply.tool_calls


def decided_by_callback_without_pausing(o: Outcome) -> None:
    decisions = [e for e in o.result.events if isinstance(e, ApprovalDecided)]
    assert [d.approved for d in decisions] == [False]
    assert not any(isinstance(e, ApprovalRequested) for e in o.result.events)


def approval_came_before_any_call_ran(o: Outcome) -> None:
    assert PROBE.ran[0] == "approve:send_email", PROBE.ran


def second_pause_waits_only_for_e2(o: Outcome) -> None:
    assert [c.id for c in o.results[1].pending_approvals] == ["e2"]


def charge_started_but_never_rerun(o: Outcome) -> None:
    started = [e for e in o.result.events if isinstance(e, ToolStarted)]
    assert [e.name for e in started] == ["charge_card"]
    assert not any(isinstance(e, ToolFinished) for e in o.result.events)


def waits_for_outcome_of(*call_ids: str) -> Check:
    """The run paused on exactly these cut-off calls, and says so in the result."""

    def check(o: Outcome) -> None:
        assert o.result.paused
        assert [c.id for c in o.result.unknown_outcomes] == list(call_ids)

    return check


def charge_reported_by_a_person(o: Outcome) -> None:
    """The charge started once; its result is the person's report, marked as such."""
    started = [e for e in o.result.events if isinstance(e, ToolStarted)]
    assert [e.call_id for e in started] == ["charge-1"]
    [finished] = [e for e in o.result.events if isinstance(e, ToolFinished)]
    assert finished.reported and finished.output == "Charged: the bank shows the payment."


def refund_resent_with_the_same_key(o: Outcome) -> None:
    """The refund started twice under one key, and the tool saw that key both times."""
    started = [e for e in o.result.events if isinstance(e, ToolStarted)]
    assert [e.call_id for e in started] == ["refund-1", "refund-1"]
    assert PROBE.keys == [started[0].idempotency_key] * 2


# ---- 5. The table ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Resume:
    """A later arun on a paused run: a person's decisions, and maybe a Stop press first."""

    approvals: Mapping[str, bool] = field(default_factory=dict)
    outcomes: Mapping[str, str] = field(default_factory=dict)  # what cut-off calls really did
    cancel: bool = False


@dataclass(frozen=True)
class Case:
    """One failure case: the story to play, and what must be true when it ends."""

    id: str  # the name pytest shows
    why: str  # one line: what this case proves
    _: KW_ONLY
    expect: StopReason = StopReason.ANSWER  # the stop reason the run must end in
    script: tuple[Step, ...] = ()  # the model's replies, one per model call (FakeLLM)
    provider: Callable[[], Provider] | None = None  # or build another model instead
    agent: Mapping[str, Any] = field(default_factory=dict)  # extra Agent(...) options
    tool_errors: tuple[str | None, ...] | None = None  # each result's error kind, model order
    ran: tuple[str, ...] | None = None  # the tool bodies that really executed, any order
    turns: int | None = None  # model replies in the log
    resume: tuple[Resume, ...] = ()  # later aruns on the paused run
    cancel_first: bool = False  # set the cancel event before the run starts
    crash_in_tool: bool = False  # kill the run while a tool runs, then resume it
    checks: tuple[Check, ...] = ()  # anything else this case must prove
    deadline_s: float = DEADLINE_S  # the whole story must finish within this
    bug: str | None = None  # "BUG: ...": the SDK gets this case wrong today
    # How the bug fails: a wrong stop reason or a broken rule is an AssertionError (so is a
    # runaway loop, ScriptExhausted), a hang is TimeoutError. Nothing else may pass for it.
    bug_raises: type[BaseException] | tuple[type[BaseException], ...] = AssertionError


CASES: list[Case] = [
    # -- The model sends arguments the tool cannot take ----------------------------------
    Case(
        "malformed-json-arguments",
        "broken JSON from the model becomes an error it can read, and the tool never runs",
        script=(calls(call("add", '{"a": 1, "b": ')), reply("Sorry, I could not add them.")),
        tool_errors=("bad_arguments",),
        ran=(),
        turns=2,
        checks=(tool_says("not valid JSON"),),
    ),
    Case(
        "arguments-are-a-json-array",
        "valid JSON that is not an object is refused the same way",
        script=(calls(call("add", "[1, 2]")), reply("Done.")),
        tool_errors=("bad_arguments",),
        ran=(),
        checks=(tool_says("must be a JSON object"),),
    ),
    Case(
        "wrong-argument-type",
        "a value of the wrong type is caught by the schema check, before the function runs",
        script=(calls(call("add", {"a": "one", "b": 2})), reply("Done.")),
        tool_errors=("bad_arguments",),
        ran=(),
        checks=(tool_says("a: Input should be a valid integer"),),
    ),
    Case(
        "missing-required-argument",
        "a missing argument is named in the error, so the model knows what to add",
        script=(calls(call("add", {"a": 1})), reply("Done.")),
        tool_errors=("bad_arguments",),
        ran=(),
        checks=(tool_says("b: Field required"),),
    ),
    Case(
        "extra-argument",
        "an argument the tool does not have is refused, not silently dropped",
        script=(calls(call("add", {"a": 1, "b": 2, "c": 3})), reply("Done.")),
        tool_errors=("bad_arguments",),
        ran=(),
        checks=(tool_says("c: Extra inputs are not permitted"),),
    ),
    Case(
        "unknown-tool",
        "a call to a tool that does not exist lists the real tools for the model",
        script=(calls(call("multiply", {"a": 2, "b": 3})), reply("Done.")),
        tool_errors=("unknown_tool",),
        ran=(),
        checks=(tool_says("no tool named 'multiply'"), tool_says("add")),
    ),
    Case(
        "model-fixes-its-call-after-an-error",
        "after an error result the loop goes on, and the model's corrected call works",
        script=(calls(call("add", {"a": "one", "b": 2})), add_call(1, 2), reply("1 + 2 = 3.")),
        tool_errors=("bad_arguments", None),
        ran=("add",),
        turns=3,
    ),
    Case(
        "huge-integer-in-arguments",
        "a 5,000-digit number (a model stuck repeating a digit) is a bad argument, not a crash",
        script=(calls(call("add", '{"a": ' + "9" * 5000 + ', "b": 1}')), reply("Done.")),
        tool_errors=("bad_arguments",),
        ran=(),
    ),
    # -- The tool misbehaves --------------------------------------------------------------
    Case(
        "tool-raises",
        "an exception inside a tool becomes an error result; the run goes on",
        script=(calls(call("explode")), reply("The tool failed.")),
        tool_errors=("exception",),
        ran=("explode",),
        checks=(tool_says("ValueError: disk on fire"),),
    ),
    Case(
        "async-tool-times-out",
        "an async tool that overruns timeout_s is cancelled and reported as a timeout",
        script=(calls(call("hang")), reply("Done.")),
        tool_errors=("timeout",),
        ran=("hang",),
        checks=(tool_says("did not finish within 0.05 seconds"),),
    ),
    Case(
        "sync-tool-sleeps-past-its-timeout",
        "a blocking sync tool cannot be killed, but the run stops waiting for it at timeout_s",
        script=(calls(call("hang_sync")), reply("Done.")),
        tool_errors=("timeout",),
        ran=("hang_sync",),
    ),
    Case(
        "huge-tool-output-is-capped",
        "a flood of output is cut to max_output_chars, with a note saying so",
        script=(calls(call("flood")), reply("Done.")),
        tool_errors=(None,),
        ran=("flood",),
        checks=(output_is_capped,),
    ),
    Case(
        "tool-returns-dict-none-and-model",
        "non-string results (dict, None, a pydantic model) are turned into JSON text",
        script=(
            calls(
                call("structured", {"kind": "dict"}),
                call("structured", {"kind": "none"}),
                call("structured", {"kind": "model"}),
            ),
            reply("Done."),
        ),
        tool_errors=(None, None, None),
        ran=("structured",) * 3,
        checks=(outputs_are_json,),
    ),
    Case(
        "tool-raises-cancelled-error",
        "CancelledError from inside a tool (not from cancelling the run) is a tool failure",
        script=(calls(call("await_cancelled_work")), reply("The tool failed.")),
        tool_errors=("exception",),
        ran=("await_cancelled_work",),
        deadline_s=1.0,  # the bug is a hang; a second is plenty to see it
    ),
    Case(
        "tool-output-not-valid-utf8",
        "a result with an unpaired surrogate (an undecodable file name) cannot crash the run",
        script=(calls(call("list_files")), reply("There are two files.")),
        tool_errors=(None,),
        ran=("list_files",),
    ),
    Case(
        "tool-exception-whose-str-raises",
        "an exception that cannot even describe itself is still just a tool failure",
        script=(calls(call("raise_broken_error")), reply("The tool failed.")),
        tool_errors=("exception",),
        ran=("raise_broken_error",),
    ),
    # -- Parallel calls and call ids ---------------------------------------------------------
    Case(
        "parallel-calls-one-fails-others-succeed",
        "one failing call in a batch does not cancel its siblings; results keep the model's order",
        script=(
            calls(call("nap", {"seconds": 0.2}), call("explode"), call("add", {"a": 1, "b": 2})),
            reply("Two of three worked."),
        ),
        tool_errors=(None, "exception", None),
        ran=("nap", "explode", "add"),
        checks=(slow_call_logged_last_but_read_first,),
    ),
    Case(
        "parallel-calls-run-at-the-same-time",
        "calls of one reply really run concurrently: all three meet at a 3-party barrier",
        script=(
            calls(
                call("meet", {"name": "a"}),
                call("meet", {"name": "b"}),
                call("meet", {"name": "c"}),
            ),
            reply("All three met."),
        ),
        tool_errors=(None, None, None),
        ran=("meet",) * 3,
    ),
    Case(
        "duplicate-call-ids-in-one-reply",
        "two calls sharing an id get distinct ids before logging, so each keeps its own result",
        script=(
            calls(call("add", {"a": 1, "b": 2}, id="dup"), call("add", {"a": 3, "b": 4}, id="dup")),
            reply("Done."),
        ),
        tool_errors=(None, None),
        ran=("add", "add"),
        checks=(call_ids_are("dup", "call_1_1"),),
    ),
    Case(
        "call-id-reused-on-the-next-turn",
        "a server that restarts ids every turn ('call_0' again) cannot mix up two turns",
        script=(
            calls(call("add", {"a": 1, "b": 2}, id="call_0")),
            calls(call("add", {"a": 3, "b": 4}, id="call_0")),
            reply("Done."),
        ),
        tool_errors=(None, None),
        ran=("add", "add"),
        checks=(call_ids_are("call_0", "call_2_0"),),
    ),
    Case(
        "missing-call-id",
        "a call with no id is given one (call_<turn>_<index>), so its result can be matched",
        script=(calls(ToolCall(id="", name="add", arguments='{"a": 1, "b": 2}')), reply("Done.")),
        tool_errors=(None,),
        ran=("add",),
        checks=(call_ids_are("call_1_0"),),
    ),
    # -- The model's reply itself is unusable ---------------------------------------------
    Case(
        "empty-reply",
        "a reply with no text and no tool call is an error, never an empty 'answer'",
        script=(reply(None),),
        expect=StopReason.ERROR,
        turns=1,
        checks=(stop_says("empty reply"),),
    ),
    Case(
        "whitespace-only-reply",
        "a reply of only spaces and newlines counts as empty too",
        script=(reply("  \n\t  "),),
        expect=StopReason.ERROR,
        turns=1,
    ),
    Case(
        "cut-off-by-output-token-limit",
        "finish_reason 'length' is MAX_TOKENS, and the partial text is still returned",
        script=(reply("The answer is", finish_reason="length"),),
        expect=StopReason.MAX_TOKENS,
        checks=(answer_is("The answer is"),),
    ),
    Case(
        "content-filter",
        "a reply blocked by the provider's content filter is refused, never an answer",
        script=(reply("[removed]", finish_reason="content_filter"),),
        expect=StopReason.REFUSED,
        checks=(stop_says("content filter"),),
    ),
    Case(
        "content-filter-with-tool-calls",
        "tool calls inside a content-filtered reply are not run",
        script=(calls(call("add", {"a": 1, "b": 2}), finish_reason="content_filter"),),
        expect=StopReason.REFUSED,
        ran=(),
        turns=1,
    ),
    Case(
        "model-refuses",
        "a model that declines ends REFUSED, with its own words as the reason, not as an answer",
        script=(refusal("I can't help with that request."),),
        expect=StopReason.REFUSED,
        turns=1,
        checks=(stop_says("I can't help with that request."),),
    ),
    Case(
        "refusal-with-tool-calls",
        "a reply marked as a refusal is not acted on, even when it carries tool calls",
        script=(calls(call("add", {"a": 1, "b": 2}), finish_reason="refusal"),),
        expect=StopReason.REFUSED,
        ran=(),
        turns=1,
        checks=(stop_says("declined"),),
    ),
    Case(
        "cut-off-in-the-middle-of-a-tool-call",
        "'length' while writing a call leaves half-written arguments: a bad call, then go on",
        script=(
            calls(call("add", '{"a": 1, "b'), finish_reason="length"),
            reply("I ran out of room."),
        ),
        tool_errors=("bad_arguments",),
        ran=(),
        checks=(tool_says("output-token limit"),),
    ),
    Case(
        "cut-off-right-after-a-whole-tool-call",
        "the last call of a 'length' reply never runs, even when its arguments read as whole",
        script=(
            calls(call("add", {"a": 1, "b": 2}), call("add", "{}"), finish_reason="length"),
            reply("1 + 2 = 3; the second sum was cut off."),
        ),
        tool_errors=(None, "bad_arguments"),
        ran=("add",),
        checks=(tool_says("output-token limit"),),
    ),
    Case(
        "reply-with-text-and-tool-calls",
        "text next to tool calls is kept in the log but is not the answer; the tools run",
        script=(
            calls(call("add", {"a": 1, "b": 2}), text="Let me add those."),
            reply("1 + 2 = 3."),
        ),
        tool_errors=(None,),
        ran=("add",),
        checks=(answer_is("1 + 2 = 3."), text_beside_tool_calls_is_kept),
    ),
    # -- Loops and turn limits ---------------------------------------------------------------
    Case(
        "same-call-repeated-forever",
        "a model that asks for the same call forever is stopped at the 4th request",
        provider=lambda: Forever(add_call(1, 2)),
        agent={"max_turns": 50},
        expect=StopReason.LOOP_DETECTED,
        turns=4,
        ran=("add",) * 3,
        checks=(stop_says("4 times"),),
    ),
    Case(
        "same-call-with-reordered-json-keys",
        "the same arguments written differently (key order, spaces) count as the same call",
        script=(
            calls(call("add", '{"a": 1, "b": 2}')),
            calls(call("add", '{"b": 2, "a": 1}')),
            calls(call("add", '{"b":2,"a":1}')),
            calls(call("add", '{ "a" : 1 ,  "b" : 2 }')),
        ),
        expect=StopReason.LOOP_DETECTED,
        turns=4,
        ran=("add",) * 3,
    ),
    Case(
        "ping-pong-loop",
        "alternating between two calls (A, B, A, B...) is caught too, at A's 4th request",
        script=(add_call(1, 2), add_call(3, 4)) * 3 + (add_call(1, 2),),
        expect=StopReason.LOOP_DETECTED,
        turns=7,
        ran=("add",) * 6,
    ),
    Case(
        "same-broken-call-repeated",
        "repeating a call that keeps failing (bad JSON) is a loop as well",
        provider=lambda: Forever(calls(call("add", "{oops"))),
        agent={"max_turns": 50},
        expect=StopReason.LOOP_DETECTED,
        turns=4,
        ran=(),
        tool_errors=("bad_arguments",) * 3,
    ),
    Case(
        "loop-detection-off-max-turns-still-stops",
        "with loop_limit=None, max_turns is the backstop that still ends an endless loop",
        provider=lambda: Forever(add_call(1, 2)),
        agent={"loop_limit": None, "max_turns": 5},
        expect=StopReason.MAX_TURNS,
        turns=5,
        ran=("add",) * 5,
    ),
    Case(
        "max-turns-reached-mid-tool-loop",
        "the calls of the last allowed reply still run, then the run stops without a new call",
        script=(add_call(1, 2), add_call(3, 4)),
        agent={"max_turns": 2},
        expect=StopReason.MAX_TURNS,
        turns=2,
        ran=("add", "add"),
        tool_errors=(None, None),
        checks=(stop_says("used all 2 model calls"),),
    ),
    Case(
        "a-reply-that-asks-for-too-many-calls",
        "max_tool_calls ends the run before any call of the reply that passes it runs",
        script=(add_call(1, 2), calls(*(call("add", {"a": n, "b": n}) for n in range(9)))),
        agent={"max_tool_calls": 9},
        expect=StopReason.MAX_TOOL_CALLS,
        turns=2,
        ran=("add",),
        checks=(stop_says("asked for 10 tool calls"),),
    ),
    # -- The conversation gets too long ----------------------------------------------------
    Case(
        "next-request-over-the-context-limit",
        "the run stops before the provider is sent a request that could be too long",
        script=(calls(call("long_report")),),
        agent={"max_context_tokens": 10_000},
        expect=StopReason.CONTEXT_FULL,
        turns=1,
        ran=("long_report",),
        checks=(model_was_called(1), stop_says("max_context_tokens=10,000")),
    ),
    Case(
        "provider-says-the-request-is-too-long",
        "a request the server refuses as too long is the context limit, not a broken setup",
        script=(
            calls(call("long_report")),
            ProviderError("prompt is too long: 9 tokens > 8 maximum", status=400, too_long=True),
        ),
        expect=StopReason.CONTEXT_FULL,
        turns=1,
        ran=("long_report",),
        checks=(model_was_called(2), stop_says("prompt is too long")),
    ),
    Case(
        "old-turns-replaced-by-a-summary",
        "a run near its limit asks for a summary and goes on with it",
        script=(
            calls(call("long_report", id="c1")),
            calls(call("long_report", id="c2")),
            reply("One report was read: it is all y."),
            reply("Both reports are read."),
        ),
        agent=COMPACTS,
        turns=3,
        ran=("long_report",) * 2,
        checks=(model_was_called(4), answer_is("Both reports are read.")),
    ),
    Case(
        "summary-with-a-tool-call-in-it",
        "a reply that is no summary is not used, its tool call never runs, and the run goes on",
        script=(
            calls(call("long_report", id="c1")),
            calls(call("long_report", id="c2")),
            calls(call("add", {"a": 1, "b": 2}, id="c3")),
            reply("Both reports are read."),
        ),
        agent=COMPACTS,
        turns=3,
        ran=("long_report",) * 2,
        checks=(model_was_called(4), answer_is("Both reports are read.")),
    ),
    Case(
        "model-context-window-full",
        "a reply cut by the model's own window is not reported as the output-token limit",
        script=(reply("The answer is", finish_reason="context_window"),),
        expect=StopReason.CONTEXT_FULL,
        turns=1,
        checks=(answer_is("The answer is"), stop_says("context window")),
    ),
    Case(
        "stored-result-asked-for-by-a-wrong-handle",
        "a long result is stored, and a page asked for under a handle nobody gave is an error "
        "the model can read",
        script=(
            calls(call("long_report")),
            calls(call("read_result", {"handle": "r-000000000000"})),
            reply("I could not read the rest."),
        ),
        agent={"offload_over_chars": 2_500},
        tool_errors=(None, "bad_arguments"),
        ran=("long_report",),
        turns=3,
        checks=(tool_says("no stored result has the handle"),),
    ),
    # -- Money -----------------------------------------------------------------------------
    Case(
        "budget-exhausted-after-a-costly-reply",
        "a reply that spends the budget stops the run before its tool calls run",
        script=(calls(call("add", {"a": 1, "b": 2}), cost_usd=0.02),),
        agent={"budget_usd": 0.01},
        expect=StopReason.BUDGET,
        turns=1,
        ran=(),
        checks=(cost_is(0.02),),
    ),
    Case(
        "budget-spent-exactly",
        "a reply that spends exactly the budget stops the run: the budget is reached (C-14)",
        script=(calls(call("add", {"a": 1, "b": 2}), cost_usd=0.01),),
        agent={"budget_usd": 0.01},
        expect=StopReason.BUDGET,
        turns=1,
        ran=(),
        checks=(cost_is(0.01),),
    ),
    Case(
        "budget-spent-across-turns",
        "cost adds up over turns; the run stops at the turn that reaches the budget",
        script=(
            calls(call("add", {"a": 1, "b": 2}), cost_usd=0.02),
            calls(call("add", {"a": 3, "b": 4}), cost_usd=0.02),
            calls(call("add", {"a": 5, "b": 6}), cost_usd=0.02),
        ),
        agent={"budget_usd": 0.05},
        expect=StopReason.BUDGET,
        turns=3,
        ran=("add", "add"),
        checks=(cost_is(0.06),),
    ),
    Case(
        "final-answer-over-budget-is-kept",
        "an answer that overshoots the budget is still returned: the money is already spent",
        script=(reply("It is 42.", cost_usd=0.5),),
        agent={"budget_usd": 0.01},
        expect=StopReason.ANSWER,
        checks=(answer_is("It is 42."), cost_is(0.5)),
    ),
    Case(
        "budget-set-but-cost-unknown",
        "a budget cannot be enforced on unpriced calls, so the run stops before any tool runs",
        script=(calls(call("add", {"a": 1, "b": 2})),),
        agent={"budget_usd": 0.01},
        expect=StopReason.ERROR,
        ran=(),
        checks=(stop_says("unknown"),),
    ),
    Case(
        "budget-priced-from-token-counts",
        "with prices=, cost comes from token counts when the provider reports none",
        script=(
            calls(call("add", {"a": 1, "b": 2}), usage=Usage(input_tokens=1000, output_tokens=500)),
        ),
        agent={"budget_usd": 0.001, "prices": {"fake": Price(input=1.0, output=2.0)}},
        expect=StopReason.BUDGET,
        ran=(),
        checks=(cost_is(0.002),),
    ),
    # -- People: approvals and policy hooks ---------------------------------------------
    Case(
        "approval-denied-by-callback",
        "a callback's 'no' is logged, the tool never runs, and the model is told why",
        script=(
            calls(call("send_email", {"to": "boss@example.com"})),
            reply("I did not send it."),
        ),
        agent={"approve": lambda call, ctx: False},
        tool_errors=("denied",),
        ran=(),
        checks=(decided_by_callback_without_pausing,),
    ),
    Case(
        "approval-needed-with-no-callback-pauses",
        "with no approve callback the run pauses: no RunFinished, and the waiting call is listed",
        script=(calls(call("send_email", {"to": "boss@example.com"}, id="email-1")),),
        expect=StopReason.NEEDS_APPROVAL,
        turns=1,
        ran=(),
        checks=(first_paused_on("email-1"),),
    ),
    Case(
        "approval-paused-then-approved",
        "approving the paused call later runs it, and the run finishes",
        script=(
            calls(call("send_email", {"to": "boss@example.com"}, id="email-1")),
            reply("Sent."),
        ),
        resume=(Resume(approvals={"email-1": True}),),
        tool_errors=(None,),
        ran=("send_email",),
        checks=(first_paused_on("email-1"),),
    ),
    Case(
        "approval-paused-then-denied",
        "denying a paused call gives the model an 'Error (denied)' result and the run goes on",
        script=(
            calls(call("send_email", {"to": "boss@example.com"}, id="email-1")),
            reply("I did not send it."),
        ),
        resume=(Resume(approvals={"email-1": False}),),
        tool_errors=("denied",),
        ran=(),
        checks=(first_paused_on("email-1"),),
    ),
    Case(
        "approval-paused-then-cancelled",
        "a paused run that is cancelled instead of decided ends CANCELLED; the call never runs",
        script=(calls(call("send_email", {"to": "boss@example.com"}, id="email-1")),),
        resume=(Resume(cancel=True),),
        expect=StopReason.CANCELLED,
        ran=(),
        checks=(first_paused_on("email-1"),),
    ),
    Case(
        "approval-decided-before-any-call-runs",
        "every approval of a turn is decided before any call of that turn starts",
        script=(
            calls(call("add", {"a": 1, "b": 2}), call("send_email", {"to": "boss@example.com"})),
            reply("Done."),
        ),
        agent={"approve": approve_and_note},
        tool_errors=(None, None),
        ran=("approve:send_email", "add", "send_email"),
        checks=(approval_came_before_any_call_ran,),
    ),
    Case(
        "two-approvals-decided-one-at-a-time",
        "deciding one of two paused calls keeps the run paused on the other",
        script=(
            calls(
                call("send_email", {"to": "a@example.com"}, id="e1"),
                call("send_email", {"to": "b@example.com"}, id="e2"),
            ),
            reply("Sent one, skipped one."),
        ),
        resume=(Resume(approvals={"e1": True}), Resume(approvals={"e2": False})),
        tool_errors=(None, "denied"),
        ran=("send_email",),
        checks=(first_paused_on("e1", "e2"), second_pause_waits_only_for_e2),
    ),
    Case(
        "hook-blocks-a-call",
        "a policy hook's reason reaches the model as 'Error (blocked)'; the tool never runs",
        script=(
            calls(call("delete_file", {"path": "/etc/hosts"})),
            reply("I may not delete files."),
        ),
        agent={"hooks": (NoDeletes(),)},
        tool_errors=("blocked",),
        ran=(),
        checks=(tool_says("deleting files is not allowed"),),
    ),
    # -- Stopping: the cancel event, and a crash ---------------------------------------------
    Case(
        "cancel-set-before-start",
        "a run cancelled before it starts ends CANCELLED without calling the model",
        cancel_first=True,
        expect=StopReason.CANCELLED,
        turns=0,
        checks=(model_was_called(0),),
    ),
    Case(
        "cancel-set-by-a-tool",
        "Stop pressed mid-batch lets running calls finish, then stops before the next model call",
        script=(calls(call("stop_button"), call("nap", {"seconds": 0.05})),),
        expect=StopReason.CANCELLED,
        turns=1,
        ran=("stop_button", "nap"),
        tool_errors=(None, None),
        checks=(model_was_called(1),),
    ),
    Case(
        "crash-in-a-read-only-tool-then-resume",
        "after a crash, an unfinished read-only call is simply run again and the run finishes",
        script=(calls(call("lookup", {"q": "invoice 7"})), reply("Found invoice 7.")),
        crash_in_tool=True,
        tool_errors=(None,),
        ran=("lookup", "lookup"),
    ),
    Case(
        "crash-in-a-side-effect-then-resume",
        "a cut-off side effect (money!) is never run twice: the resumed run waits for a person",
        script=(calls(call("charge_card", {"cents": 500}, id="charge-1")),),
        crash_in_tool=True,
        expect=StopReason.OUTCOME_UNKNOWN,
        ran=("charge_card",),
        checks=(waits_for_outcome_of("charge-1"), charge_started_but_never_rerun),
    ),
    Case(
        "crash-in-a-side-effect-then-a-person-reports-it",
        "after a person reports what the cut-off charge did, the run goes on without charging again",
        script=(
            calls(call("charge_card", {"cents": 500}, id="charge-1")),
            reply("The card was charged $5."),
        ),
        crash_in_tool=True,
        resume=(Resume(outcomes={"charge-1": "Charged: the bank shows the payment."}),),
        ran=("charge_card",),
        tool_errors=(None,),
        checks=(answer_is("The card was charged $5."), charge_reported_by_a_person),
    ),
    Case(
        "crash-in-a-side-effect-that-its-check-finds",
        "a cut-off side effect whose check finds it needs no person, and is not run again",
        script=(
            calls(call("wire_money", {"cents": 500}, id="wire-1")),
            reply("The money was sent."),
        ),
        crash_in_tool=True,
        ran=("wire_money",),
        tool_errors=(None,),
        checks=(tool_says("the bank shows the transfer"),),
    ),
    Case(
        "crash-in-a-side-effect-that-its-check-rules-out",
        "a cut-off side effect that certainly did not happen is an error the model reads",
        script=(calls(call("wire_money", {"cents": 1}, id="wire-1")), reply("It was refused.")),
        crash_in_tool=True,
        ran=("wire_money",),
        tool_errors=("did_not_happen",),
        checks=(tool_says("the bank refused the transfer"),),
    ),
    Case(
        "crash-in-a-side-effect-that-its-check-cannot-tell",
        "a check that cannot tell leaves the question to a person",
        script=(calls(call("wire_money", {"cents": 7}, id="wire-1")),),
        crash_in_tool=True,
        expect=StopReason.OUTCOME_UNKNOWN,
        ran=("wire_money",),
        checks=(waits_for_outcome_of("wire-1"),),
    ),
    Case(
        "side-effect-times-out",
        "a side effect that passes its timeout may still have happened: the run waits for a person",
        script=(calls(call("send_invoice", {"to": "acme"}, id="inv-1")),),
        expect=StopReason.OUTCOME_UNKNOWN,
        ran=("send_invoice",),
        checks=(waits_for_outcome_of("inv-1"),),
    ),
    Case(
        "side-effect-times-out-then-a-person-reports-it",
        "once a person says what the timed-out call did, the run goes on and never sends it again",
        script=(
            calls(call("send_invoice", {"to": "acme"}, id="inv-1")),
            reply("The invoice went out."),
        ),
        resume=(Resume(outcomes={"inv-1": "Sent: acme has the invoice."}),),
        ran=("send_invoice",),
        tool_errors=(None,),
        checks=(answer_is("The invoice went out."),),
    ),
    Case(
        "crash-in-an-idempotent-call-then-resume",
        "a cut-off idempotent call is sent again under the same key, which the receiver drops",
        script=(calls(call("refund", {"cents": 500}, id="refund-1")), reply("Refunded $5.")),
        crash_in_tool=True,
        ran=("refund", "refund"),
        tool_errors=(None,),
        checks=(refund_resent_with_the_same_key,),
    ),
    # -- The provider fails ---------------------------------------------------------------
    Case(
        "provider-error-on-the-first-call",
        "a ProviderError ends the run with ERROR and the reason, not an exception",
        script=(ProviderError("invalid API key", status=401),),
        expect=StopReason.ERROR,
        turns=0,
        checks=(stop_says("invalid API key"),),
    ),
    Case(
        "provider-error-mid-run",
        "a failure that may pass (a 502) keeps the work in the log and the run open",
        script=(add_call(1, 2), ProviderError("upstream went away", status=502, retryable=True)),
        expect=StopReason.PROVIDER_UNAVAILABLE,
        turns=1,
        ran=("add",),
        tool_errors=(None,),
        checks=(stop_says("upstream went away"),),
    ),
    Case(
        "provider-back-after-an-outage",
        "once the provider is back, continuing the open run finishes it from where it stopped",
        script=(
            add_call(1, 2),
            ProviderError("upstream went away", status=502, retryable=True),
            reply("1 + 2 = 3."),
        ),
        resume=(Resume(),),
        turns=2,
        ran=("add",),
        tool_errors=(None,),
        checks=(answer_is("1 + 2 = 3."), first_waited_for_the_provider, model_was_called(3)),
    ),
    Case(
        "provider-never-comes-back",
        "a provider that fails every retry for one turn ends the run after 5 requests",
        script=(ProviderError("rate limited", status=429, retryable=True),) * 5,
        resume=(Resume(),) * 4,
        expect=StopReason.ERROR,
        turns=0,
        checks=(model_was_called(5), stop_says("sent 5 times"), stop_says("rate limited")),
    ),
    Case(
        "fake-model-step-is-a-callable",
        "a script step can be a function of the request: it sees the tool result it was sent",
        script=(add_call(2, 3), answer_with_last_tool_result),
        tool_errors=(None,),
        ran=("add",),
        checks=(answer_is("the sum is 5"),),
    ),
    Case(
        "http-401-fails-at-once",
        "a rejected API key will not get better, so it is not retried",
        provider=http_model(lambda n: httpx.Response(401, json={"error": "invalid api key"})),
        expect=StopReason.ERROR,
        turns=0,
        checks=(http_attempts(1), stop_says("HTTP 401")),
    ),
    Case(
        "http-503-on-every-attempt",
        "a server that stays down is retried with backoff, then the run waits, open, for it",
        provider=http_model(lambda n: httpx.Response(503, text="overloaded")),
        expect=StopReason.PROVIDER_UNAVAILABLE,
        turns=0,
        checks=(http_attempts(3), stop_says("HTTP 503"), lost_attempts_are(0)),
    ),
    Case(
        "http-read-timeout-on-every-attempt",
        "a reply that never comes in time is retried, each attempt charged, then the run waits",
        provider=http_model(time_out),
        expect=StopReason.PROVIDER_UNAVAILABLE,
        turns=0,
        checks=(http_attempts(3), stop_says("timed out"), lost_attempts_are(3)),
    ),
    Case(
        "http-429-then-success",
        "a rate limit is waited out (Retry-After: 2 is obeyed) and the retry succeeds",
        provider=http_model(
            lambda n: (
                httpx.Response(429, headers={"Retry-After": "2"}) if n == 1 else ok("Recovered.")
            )
        ),
        checks=(http_attempts(2), waited(2.0), answer_is("Recovered.")),
    ),
    Case(
        "http-connection-refused",
        "a server that cannot be reached is retried, then the run waits, open, for it",
        provider=http_model(refuse),
        expect=StopReason.PROVIDER_UNAVAILABLE,
        turns=0,
        checks=(http_attempts(3), stop_says("could not reach"), lost_attempts_are(0)),
    ),
    Case(
        "http-200-with-an-error-body",
        "a 200 with an error object and no code is a failure that no retry is known to fix",
        provider=http_model(
            lambda n: httpx.Response(200, json={"error": {"message": "overloaded"}})
        ),
        expect=StopReason.ERROR,
        turns=0,
        checks=(http_attempts(1), stop_says("overloaded")),
    ),
    Case(
        "http-200-with-an-error-code-that-may-pass",
        "a 200 whose error object says 503 is retried by that code, then the run waits, open",
        provider=http_model(
            lambda n: httpx.Response(200, json={"error": {"message": "overloaded", "code": 503}})
        ),
        expect=StopReason.PROVIDER_UNAVAILABLE,
        turns=0,
        checks=(http_attempts(3), stop_says("overloaded"), lost_attempts_are(0)),
    ),
    Case(
        "http-200-that-failed-part-way",
        "a reply that failed part way (code 502) is never the answer: retried, charged, open",
        provider=http_model(lambda n: httpx.Response(200, json=FAILED_PART_WAY)),
        expect=StopReason.PROVIDER_UNAVAILABLE,
        turns=0,
        checks=(http_attempts(3), stop_says("failed part way"), lost_attempts_are(3)),
    ),
    Case(
        "http-200-refusal",
        "a server's refusal (message.refusal) ends the run REFUSED, its words the reason",
        provider=http_model(
            lambda n: httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "content": None,
                                "refusal": "I can't help with that request.",
                            },
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {"prompt_tokens": 12, "completion_tokens": 3},
                },
            )
        ),
        expect=StopReason.REFUSED,
        turns=1,
        checks=(http_attempts(1), stop_says("I can't help with that request.")),
    ),
    Case(
        "http-200-content-filter",
        "a reply a server's content filter stopped ends the run REFUSED, never an answer",
        provider=http_model(
            lambda n: httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "message": {"role": "assistant", "content": "[removed]"},
                            "finish_reason": "content_filter",
                        }
                    ],
                    "usage": {"prompt_tokens": 12, "completion_tokens": 3},
                },
            )
        ),
        expect=StopReason.REFUSED,
        turns=1,
        checks=(http_attempts(1), stop_says("content filter")),
    ),
    Case(
        "http-200-without-choices",
        "a 200 with no choices is a failure, not an empty reply",
        provider=http_model(lambda n: httpx.Response(200, json={"choices": []})),
        expect=StopReason.ERROR,
        turns=0,
        checks=(http_attempts(1), stop_says("no choices")),
    ),
    Case(
        "http-200-message-is-not-an-object",
        "a 200 whose message is a bare string (a broken gateway) ends in ERROR, not a crash",
        provider=http_model(
            lambda n: httpx.Response(
                200, json={"choices": [{"message": "hi", "finish_reason": "stop"}]}
            )
        ),
        expect=StopReason.ERROR,
        turns=0,
    ),
    Case(
        "http-corrupt-gzip-body",
        "a body that claims gzip but is not ends in ERROR, not a crash",
        provider=http_model(  # stream=: the client reads (and fails to unzip) the body itself
            lambda n: httpx.Response(
                200, headers={"Content-Encoding": "gzip"}, stream=httpx.ByteStream(b"not gzip")
            )
        ),
        expect=StopReason.ERROR,
        turns=0,
    ),
]


def as_param(case: Case) -> Any:
    """One table row as a pytest parameter. A row with a known bug is a strict xfail that
    only the bug's own failure satisfies (``bug_raises``)."""
    marks = (
        [pytest.mark.xfail(strict=True, reason=case.bug, raises=case.bug_raises)]
        if case.bug
        else []
    )
    return pytest.param(case, id=case.id, marks=marks)


# ---- 6. The runner ----------------------------------------------------------------------------


@pytest.fixture(params=["memory", "jsonl", "sqlite"])
def journals(request: pytest.FixtureRequest, tmp_path: Path) -> Iterator[Callable[[], Journal]]:
    """Where the log lives. Each call gives the journal for the next step of the run: in memory
    the same one; on disk a NEW journal on the same folder or file, so every resume and reopen
    reads the log back from storage, the way a restarted process would. Each SqliteJournal is
    closed at the end, so no test leaves threads or connections behind."""
    if request.param == "memory":
        journal = MemoryJournal()
        yield lambda: journal
    elif request.param == "jsonl":
        yield lambda: JsonlJournal(tmp_path)
    else:
        made: list[SqliteJournal] = []

        def new() -> Journal:
            made.append(SqliteJournal(tmp_path / "runs.db"))
            return made[-1]

        yield new
        for each in made:
            each.close()


async def crash_inside_a_tool(agent: Agent, run_id: str) -> None:
    """Start the run and cancel its task while a tool runs. To the log this looks exactly
    like the process dying mid-call: no RunFinished, so the run can be picked up later."""
    task = asyncio.create_task(agent.arun(INPUT, run_id=run_id))
    await PROBE.in_tool.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    log = await agent.journal.load(run_id)
    assert not any(isinstance(r.event, RunFinished) for r in log), "a crash leaves the run open"


async def drive(
    case: Case, new_agent: Callable[[], Agent], journals: Callable[[], Journal], run_id: str
) -> list[RunResult]:
    """Play the case's story: start the run (or start it and crash it), then each resume.
    Returns every result, in order."""
    if case.cancel_first:
        PROBE.cancel.set()
    if case.crash_in_tool:
        await crash_inside_a_tool(new_agent(), run_id)
        result = await new_agent().arun(run_id=run_id)  # a new process picks the run up
    else:
        result = await new_agent().arun(INPUT, run_id=run_id, cancel=PROBE.cancel)
    results = [result]
    for step in case.resume:
        waiting = result.paused or result.stop_reason is StopReason.PROVIDER_UNAVAILABLE
        assert waiting, f"only an open run can be continued; it ended {result.stop_reason}"
        assert_log_invariants(result, await journals().load(run_id))
        if step.cancel:
            PROBE.cancel.set()
        result = await new_agent().arun(
            run_id=run_id, approvals=step.approvals, outcomes=step.outcomes, cancel=PROBE.cancel
        )
        results.append(result)
    return results


@pytest.mark.proof(HEADLINE)
@pytest.mark.parametrize("case", [as_param(c) for c in CASES])
async def test_failure_case_ends_in_a_defined_stop_reason(
    case: Case, journals: Callable[[], Journal]
) -> None:
    """Every failure ends in its stop reason with an intact log, so callers can handle it."""
    model = Recorder(case.provider() if case.provider else FakeLLM(*case.script))
    run_id = f"conf-{case.id}"

    def new_agent() -> Agent:
        # A new Agent for every step: all state of a run must live in its log, so a fresh
        # Agent (as in a fresh process) has to carry on exactly where the last one stopped.
        return Agent(
            "fake", provider=model, tools=TOOLS, system=SYSTEM, journal=journals(), **case.agent
        )

    try:
        async with asyncio.timeout(case.deadline_s):  # 0 hangs
            results = await drive(case, new_agent, journals, run_id)  # 0 crashes: no exception
        result = results[-1]

        # The headline: the run ended in the stop reason this failure case must end in.
        assert result.stop_reason is case.expect, (
            f"{case.why}\nexpected {case.expect}, got {result.stop_reason}: {result.error}"
        )
        records = await journals().load(run_id)
        assert_log_invariants(result, records)
        assert_cache_safe(model.requests)
        requested = sum(isinstance(r.event, ModelRequested | CompactionRequested) for r in records)
        assert requested == len(model.requests), "each model call is in the log before it is sent"

        # What this row says about its tool calls and turns.
        if case.tool_errors is not None:
            assert tuple(r.error for r in tool_results(result)) == case.tool_errors
        if case.ran is not None:
            assert sorted(PROBE.ran) == sorted(case.ran), "these tool bodies should have run"
        if case.turns is not None:
            assert result.turns == case.turns
        outcome = Outcome(result=result, results=results, requests=list(model.requests))
        for check in case.checks:
            check(outcome)

        # Opening the run again changes nothing: same result, no model call, no tool, no event.
        # A run open for its provider is read with aget: arun would rightly ask the model again.
        calls_before, ran_before = len(model.requests), list(PROBE.ran)
        async with asyncio.timeout(case.deadline_s):
            if result.stop_reason is StopReason.PROVIDER_UNAVAILABLE:
                again = await new_agent().aget(run_id)
            else:
                again = await new_agent().arun(run_id=run_id)
        assert again == result, "reopening a run must return the same result"
        assert len(model.requests) == calls_before, "reopening must not call the model"
        assert PROBE.ran == ran_before, "reopening must not run a tool"
        assert await journals().load(run_id) == records, "reopening must not write to the log"
    finally:
        await model.aclose()


# ---- 7. Outside the table -----------------------------------------------------------------


async def test_a_late_approval_cannot_change_a_finished_run(
    journals: Callable[[], Journal],
) -> None:
    """A late Approve must not write past RunFinished: readers rely on it being the end."""
    model = FakeLLM(calls(call("send_email", {"to": "boss@example.com"}, id="email-1")))
    agent = Agent("fake", provider=model, tools=TOOLS, system=SYSTEM, journal=journals())
    async with asyncio.timeout(DEADLINE_S):
        paused = await agent.arun(INPUT, run_id="late-approval")
        assert paused.paused
        PROBE.cancel.set()
        cancelled = await agent.arun(run_id="late-approval", cancel=PROBE.cancel)
        assert cancelled.stop_reason is StopReason.CANCELLED
        with contextlib.suppress(ValueError):  # refusing the late decision loudly is fine too
            await agent.arun(run_id="late-approval", approvals={"email-1": True})
        records = await journals().load("late-approval")
    assert isinstance(records[-1].event, RunFinished), "nothing may follow RunFinished"
    assert [r.event for r in records] == list(cancelled.events)
    assert PROBE.ran == []


async def test_a_bug_row_passes_only_for_its_own_failure() -> None:
    """A known-bug row is a strict xfail that names the failure it expects, so a case whose setup breaks some other way (a TypeError, a missing fixture) fails loudly instead of counting as the documented bug."""
    plain = Case("x", "a row with no known bug")
    assert list(as_param(plain).marks) == []
    for raises in (AssertionError, TimeoutError):
        row = Case("y", "a row with a known bug", bug="BUG: it hangs", bug_raises=raises)
        (mark,) = as_param(row).marks
        assert mark.name == "xfail"
        assert mark.kwargs == {"strict": True, "reason": "BUG: it hangs", "raises": raises}
    (default,) = as_param(Case("z", "a row with a known bug", bug="BUG: wrong stop")).marks
    assert default.kwargs["raises"] is AssertionError


@pytest.mark.proof(HEADLINE)
async def test_the_table_has_at_least_30_cases() -> None:
    """The headline checks itself: 30+ unique cases, and every stop reason is reached today."""
    # (async only because the whole module carries the asyncio mark)
    assert len(CASES) >= 30, f"the plan promises 30 failure cases; the table has {len(CASES)}"
    ids = [c.id for c in CASES]
    assert len(ids) == len(set(ids)), "two cases share an id"
    reached = {c.expect for c in CASES if c.bug is None}
    assert reached == set(StopReason), f"no passing case ends in {set(StopReason) - reached}"
