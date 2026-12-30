"""Layer 8, observability: every run is a trace in any OpenTelemetry backend (meshloop.otel).

The promise under all of it: a run's trace is a function of its log. ``OpenTelemetryHooks``
turns records into spans as they are stored, ``export_run`` turns a stored log into spans, and
both run the same pure fold. So they give the same spans. The headline proof checks that through
the real OpenTelemetry SDK, across a pause and a resume in a new process.

How to read this file: each numbered section is one promise, and every test's docstring says
what it proves. Sections 1 to 3 test the pure parts (the trace id, the fold, the content limits)
and need no OpenTelemetry package. Sections 4 to 9 send spans through the OpenTelemetry SDK's
in-memory exporters, and skip when the SDK is not installed. Section 10 checks settings and the
optional dependency itself. Every await sits under asyncio.timeout, and threads are joined with
a timeout, so a bug fails instead of hanging.
"""

import ast
import asyncio
import contextlib
import dataclasses
import functools
import hashlib
import json
import logging
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import types
import typing
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx
import pytest

import meshloop
import meshloop.otel as otel
from meshloop import (
    Agent,
    ApprovalDecided,
    ApprovalRequested,
    CancelRequested,
    ConfigError,
    Hooks,
    JsonlJournal,
    LogError,
    MemoryJournal,
    ModelFailed,
    ModelRequested,
    ModelResponded,
    ModelResponse,
    ModelUsage,
    OpenAICompatible,
    OutcomeRequested,
    Price,
    Provider,
    ProviderError,
    Record,
    RunFinished,
    RunResult,
    RunStarted,
    StopReason,
    ToolCall,
    ToolFinished,
    ToolStarted,
    Usage,
    tool,
)
from meshloop.agent import CANCELLED_INSIDE, MODEL_ATTEMPTS
from meshloop.events import (
    ChildrenWaiting,
    CompactionFailed,
    CompactionRequested,
    ContextCompacted,
    Event,
    LimitsRaised,
    RunPaused,
    ToolSpent,
    WaitingChild,
)
from meshloop.journal_sqlite import SqliteJournal
from meshloop.otel import (
    DEFAULT_MAX_CONTENT_CHARS,
    DURATION_BUCKETS,
    FAILED_STOPS,
    SCHEMA_URL,
    TOKEN_BUCKETS,
    OpenTelemetryHooks,
    _check_settings,
    _Close,
    _cut,
    _json_newest,
    _Leaf,
    _Mark,
    _message,
    _Open,
    _run_ids,
    _RunSpan,
    _sent_newest_first,
    _Settings,
    _span_id,
    _split_model,
    _Trace,
    export_run,
    export_with_children,
    run_trace_id,
)
from meshloop.providers import PRESETS, resolve
from meshloop.state import RunState
from meshloop.testing import FakeLLM, call, calls, refusal, reply
from meshloop.tools import ToolContext, ToolResult, idempotency_key
from meshloop.types import AssistantMessage, ModelCost, RunLimits

TIMEOUT_S = 5.0  # every test takes well under a second; this only turns a hang into a failure
HEADLINE = (
    "an exported run log gives the same OpenTelemetry spans as the live hook, "
    "across a pause and a resume in a new process"
)
DATA = Path(__file__).parent / "data"
GOLDEN = DATA / "golden-v1.jsonl"
# Every log the fix round can write, in the frozen goldens: golden-v1 holds one value of each
# field, and the golden-v1-shapes logs (JOURNAL-8) the other value of every optional and enum
# field, each in a real run that ends its own way.
GOLDENS = [GOLDEN, *sorted(DATA.glob("golden-v1-shapes-*.jsonl"))]
EXAMPLE = Path(__file__).resolve().parents[2] / "examples" / "otel_trace.py"
MODEL = "groq/llama-3.3-70b-versatile"  # a preset: provider groq, model sent without "groq/"
SYSTEM = "You handle refunds for a small shop."
QUESTION = "Refund order 7 if it arrived broken."
ANSWER = "Order 7 arrived broken, so I refunded $25."
T0 = 1_798_070_400.0  # 2026-12-24, the golden log's first timestamp
TURN_1 = Usage(input_tokens=900, output_tokens=60, cache_read_tokens=512, cache_write_tokens=256)
TURN_2 = Usage(input_tokens=1100, output_tokens=20, cache_read_tokens=896)
CONTENT_KEYS = {
    "gen_ai.input.messages",
    "gen_ai.output.messages",
    "gen_ai.system_instructions",
    "gen_ai.tool.call.arguments",
    "gen_ai.tool.call.result",
}
CONTENT_ON = _Settings(True, DEFAULT_MAX_CONTENT_CHARS, None, None)


@tool
def lookup_order(order: int) -> str:
    """Look up an order."""
    return json.dumps({"order": order, "status": "arrived broken"})


@tool(requires_approval=True)
def refund(order: int, amount_usd: float) -> str:
    """Refund an order."""
    return f"refund rf_{order} was issued"


def refund_script(runs: int = 1) -> FakeLLM:
    """For each run, turn 1 asks to look the order up and to refund it; turn 2 answers."""
    steps = [
        calls(
            call("lookup_order", {"order": 7}, id="c1"),
            call("refund", {"order": 7, "amount_usd": 25}, id="c2"),
            usage=TURN_1,
            cost_usd=0.0011,
            model="llama-3.3-70b",
        ),
        reply(ANSWER, usage=TURN_2, cost_usd=0.0004, model="llama-3.3-70b"),
    ]
    return FakeLLM(*steps * runs)


def refund_agent(script: Provider, journal: Any, *hooks: Hooks, **options: Any) -> Agent:
    tools = options.pop("tools", [lookup_order, refund])
    return Agent(
        MODEL,
        provider=script,
        system=SYSTEM,
        tools=tools,
        journal=journal,
        hooks=hooks,
        **options,
    )


def gated_lookup() -> tuple[Any, asyncio.Queue[int], asyncio.Event]:
    """A read-only tool that waits for a gate, and puts each call on a queue as it enters: by
    then the reply that asked for it is stored, and every hook has seen it."""
    inside: asyncio.Queue[int] = asyncio.Queue()
    gate = asyncio.Event()

    @tool
    async def slow_lookup(order: int) -> str:
        """Look an order up, once the gate opens."""
        inside.put_nowait(order)
        await gate.wait()
        return "arrived broken"

    return slow_lookup, inside, gate


class FailsOnce(Hooks):
    """An audit hook placed before the tracing one, whose sink times out once, on the first
    tool result: the agent still shows the record to every other observer, then raises."""

    def __init__(self) -> None:
        self.failed = False

    def on_event(self, run_id, record):
        if isinstance(record.event, ToolFinished) and not self.failed:
            self.failed = True
            raise ConnectionError("the audit sink timed out")


# ---- logs built by hand, for the pure tests ----------------------------------------------------

C1 = ToolCall(id="c1", name="lookup_order", arguments='{"order": 7}')
C2 = ToolCall(id="c2", name="refund", arguments='{"order": 7, "amount_usd": 25}')
C3 = ToolCall(id="c3", name="charge", arguments='{"cents": 2500}')
C4 = ToolCall(id="c4", name="charge", arguments='{"cents": 2500}')
SETTINGS = _Settings(
    capture_content=False,
    max_content_chars=DEFAULT_MAX_CONTENT_CHARS,
    agent_name=None,
    provider_name=None,
)


def started(run_id: str = "r1", nonce: str = "n1") -> RunStarted:
    return RunStarted(
        run_id=run_id,
        input=QUESTION,
        model=MODEL,
        fingerprint="f" * 64,
        nonce=nonce,
        system=SYSTEM,
    )


def replied(
    turn: int,
    *tool_calls: ToolCall,
    text: str | None = None,
    usage: Usage | None = TURN_1,
    cost: float | None = 0.0011,
    lost: int = 0,
) -> ModelResponded:
    return ModelResponded(
        turn=turn,
        message=AssistantMessage(content=text, tool_calls=tool_calls),
        usage=usage,
        cost_usd=cost,
        finish_reason="tool_calls" if tool_calls else "stop",
        model="llama-3.3-70b",
        latency_ms=250.0,
        prefix_hash="p" * 64,
        cache_safe=True,
        lost_attempts=lost,
    )


def requested(turn: int, reserved: float | None = None) -> ModelRequested:
    """The record the agent writes before it sends a model call (ADR 0007 A)."""
    return ModelRequested(turn=turn, reserved_usd=reserved, attempt_id=f"attempt-{turn}")


def failed(
    turn: int, status: int | None = 503, *, retryable: bool = True, lost: int = 0
) -> ModelFailed:
    """A model call that failed after the provider's own retries."""
    error = f"HTTP {status}: overloaded" if status is not None else "ConnectError: reset"
    return ModelFailed(
        turn=turn, error=error, status=status, retryable=retryable, lost_attempts=lost
    )


def tool_started(
    call: ToolCall, turn: int = 1, run_id: str = "r1", nonce: str = "n1"
) -> ToolStarted:
    """A start as the agent writes it, with the key this run gives the call: the fold
    refuses any other (CHAOS-3)."""
    key = idempotency_key(run_id, call.id, nonce)
    return ToolStarted(turn=turn, call_id=call.id, name=call.name, idempotency_key=key)


def tool_finished(call: ToolCall, turn: int = 1, **fields: Any) -> ToolFinished:
    fields.setdefault("output", "ok")
    fields.setdefault("duration_ms", 10.0)
    return ToolFinished(turn=turn, call_id=call.id, name=call.name, **fields)


def records(*events: Any, step: float = 30.0) -> list[Record]:
    """A log: one record every ``step`` seconds from T0."""
    return [Record(seq=i, at=T0 + i * step, event=e) for i, e in enumerate(events)]


def read_log(path: Path) -> list[Record]:
    """A stored log, read the way a run is read (rule R8): through ``JsonlJournal.load``, which
    checks the checksum each line ends with and takes it off (``load_record`` alone refuses
    it), and reads a log written before checksums, as golden-v1 is, as before. On a thread
    with an event loop of its own, so a test running inside one can call it too."""

    def load() -> list[Record]:
        with tempfile.TemporaryDirectory() as folder:
            return asyncio.run(stored(path, Path(folder)))

    with ThreadPoolExecutor(1) as pool:
        return pool.submit(load).result(timeout=TIMEOUT_S)


@functools.cache
def _golden_v1() -> tuple[Record, ...]:
    return tuple(read_log(GOLDEN))  # records are frozen, so one read serves every test


def golden() -> list[Record]:
    """The version 1 golden log: a run that pauses for an approval, has a side effect cut off,
    pauses for its outcome, and answers once a person reports it."""
    return list(_golden_v1())


def golden_as(run_id: str, nonce: str) -> list[Record]:
    """The golden log as another run would have written it: its own id and nonce, so its own
    trace, and the idempotency key that run gives the side effect it starts."""
    log = golden()
    log[0] = log[0].model_copy(update={"event": started(run_id, nonce)})
    for index, record in enumerate(log):
        if isinstance(record.event, ToolStarted):
            key = idempotency_key(run_id, record.event.call_id, nonce)
            event = record.event.model_copy(update={"idempotency_key": key})
            log[index] = record.model_copy(update={"event": event})
    return log


async def stored(path: Path, folder: Path) -> list[Record]:
    """A golden log read the way a run is read: through JsonlJournal, from its own file (the
    golden-v1-shapes lines carry a checksum, which load_record alone refuses). The run's id is
    the file's name, as in every golden."""
    journal = JsonlJournal(folder)
    try:
        shutil.copyfile(path, journal.path(path.stem))
        async with asyncio.timeout(TIMEOUT_S):
            return await journal.load(path.stem)
    finally:
        journal.close()


async def reported(run_id: str, folder: Path) -> RunResult:
    """What the SDK itself reports for a stored run: Agent.aget reads it without driving it,
    so its stop reason and cost are the ones a caller sees."""
    reader = Agent("fake", provider=FakeLLM(), journal=JsonlJournal(folder))
    async with asyncio.timeout(TIMEOUT_S):
        result = await reader.aget(run_id)
    assert result is not None
    return result


def fold(log: list[Record], settings: _Settings = SETTINGS) -> list[Any]:
    """Every operation the fold emits for a whole log, as an export does."""
    trace = _Trace(log[0].event.run_id, settings)
    return [op for record in log for op in trace.apply(record, emit=True)] + trace.finish()


def ns(seconds: float) -> int:
    return round(seconds * 1e9)


# ---------------------------------------------------------------------------------------------
# 1. The trace id comes from the run
# ---------------------------------------------------------------------------------------------


def test_the_trace_id_is_derived_from_the_run_id_and_nonce():
    """The same run gives the same trace id in every process and export; another run, or the same id reused with a new nonce (its log was deleted), gives another trace."""
    assert run_trace_id("order-7", "n1") == run_trace_id("order-7", "n1")
    assert run_trace_id("order-7", "n1") != run_trace_id("order-7", "n2")
    assert run_trace_id("order-7", "n1") != run_trace_id("order-8", "n1")
    assert len(run_trace_id("order-7", "n1")) == 32
    assert int(run_trace_id("order-7", "n1"), 16) != 0  # zero is not a valid trace id


def test_no_two_runs_share_a_trace_id_by_how_their_parts_split():
    """The parts are JSON-encoded, so ("ab", "c") and ("a", "bc") hash different bytes, as with idempotency keys."""
    assert run_trace_id("ab", "c") != run_trace_id("a", "bc")


def test_the_trace_id_takes_any_run_id():
    """A run id with a lone surrogate (a file name that is not UTF-8) or a quote still gets an id."""
    assert len(run_trace_id('run "\udc80"', "")) == 32


def test_the_trace_id_derivation_is_pinned():
    """A changed derivation would split every run in progress during a deploy over two traces, so these values are fixed. They follow the recipe in run_trace_id's docstring, restated here as code another language could copy: compact JSON with every character outside ASCII escaped (here an accent and an emoji), SHA-256, the first 16 bytes for the trace and the next 8 for the run's context."""

    def recipe(run_id: str, nonce: str) -> tuple[str, str]:
        text = json.dumps(
            ["meshloop/otel/trace/v1", run_id, nonce], separators=(",", ":"), ensure_ascii=True
        )
        digest = hashlib.sha256(text.encode("ascii")).digest()
        return digest[:16].hex(), digest[16:24].hex()

    pinned = {
        ("golden-v1", "5f0c6a2e9b7d4c18a3e1f2b4c6d8e0a1"): (
            "a744d50822be8ec54c9fee98d6c04ec1",
            "40b1322e4c385141",
        ),
        ("order-7", "n1"): ("ec135c8fb9e908d25d2f94a7508d617c", "8a6a1e577cd81a35"),
        ("café-7 \U0001f600", "n1"): ("172887cc9e60e426b9701da612793a6d", "d1d2b498dfa67ef7"),
    }
    for (run_id, nonce), (trace_id, span_id) in pinned.items():
        assert run_trace_id(run_id, nonce) == trace_id == recipe(run_id, nonce)[0]
        assert f"{_run_ids(run_id, nonce)[1]:016x}" == span_id == recipe(run_id, nonce)[1]
    escaped = json.dumps(["café-7 \U0001f600"], separators=(",", ":"))
    assert escaped == '["caf\\u00e9-7 \\ud83d\\ude00"]'  # lowercase hex, a surrogate pair


def test_the_trace_id_needs_the_runs_nonce():
    """Every run the agent starts has a random nonce, so an id made without one belongs to no run: there is no default to fall into."""
    with pytest.raises(TypeError):
        run_trace_id("order-7")


# ---------------------------------------------------------------------------------------------
# 2. The fold: segments, spans and events from records alone
# ---------------------------------------------------------------------------------------------


def kinds(ops: list[Any]) -> list[str]:
    """Each operation as a short label: open, close, chat, tool name, or event name. The run
    span is left out: the tests that are about it look at it themselves."""
    labels = []
    for op in ops:
        match op:
            case _RunSpan():
                pass
            case _Open():
                labels.append("open")
            case _Close():
                labels.append("close")
            case _Leaf():
                labels.append(op.name)
            case _Mark():
                labels.append(op.name.removeprefix("meshloop."))
    return labels


def test_a_run_that_never_pauses_is_one_segment():
    """No pause, one root: invoke_agent holds the model call and ends with the run's stop reason and its usage."""
    log = records(
        started(), replied(1, text=ANSWER), RunFinished(stop_reason="answer", answer=ANSWER)
    )
    ops = fold(log)
    assert kinds(ops) == ["open", "chat llama-3.3-70b-versatile", "close"]
    run, opened, chat, closed = ops
    assert isinstance(run, _RunSpan) and run.at_ns == opened.start_ns
    assert opened.name == "invoke_agent" and opened.start_ns == ns(T0)
    assert opened.attributes["gen_ai.provider.name"] == "groq"
    assert opened.attributes["gen_ai.request.model"] == "llama-3.3-70b-versatile"
    assert (chat.start_ns, chat.end_ns) == (ns(T0 + 30) - ns(0.25), ns(T0 + 30))
    assert closed.end_ns == ns(T0 + 60) and closed.error is None
    assert closed.attributes["meshloop.run.stop_reason"] == "answer"
    assert closed.attributes["gen_ai.usage.input_tokens"] == 900
    assert closed.attributes["meshloop.usage.cost_usd"] == pytest.approx(0.0011)


def test_a_provider_named_by_hand_keeps_the_model_as_written():
    """An agent given base_url= (or provider=) sends its model string whole, so with provider_name= the model is recorded whole: "openai/gpt-4o" sent to OpenRouter is not OpenAI's gpt-4o. Without it, a preset prefix names the provider, as providers.resolve reads it."""
    run = RunStarted(run_id="r1", input=QUESTION, model="openai/gpt-4o", fingerprint="f", nonce="n")
    log = records(run, replied(1, text=ANSWER), RunFinished(stop_reason="answer", answer=ANSWER))
    by_hand = fold(log, _Settings(False, DEFAULT_MAX_CONTENT_CHARS, None, "openrouter"))
    assert kinds(by_hand)[1] == "chat openai/gpt-4o"
    assert by_hand[0].attributes["gen_ai.provider.name"] == "openrouter"
    assert by_hand[0].attributes["gen_ai.request.model"] == "openai/gpt-4o"
    from_preset = fold(log)
    assert kinds(from_preset)[1] == "chat gpt-4o"
    assert from_preset[0].attributes["gen_ai.provider.name"] == "openai"
    unknown = fold(records(started().model_copy(update={"model": "my-model"})))
    assert unknown[0].attributes["gen_ai.provider.name"] == "_OTHER"


def test_each_pause_ends_a_segment_and_its_resume_starts_the_next():
    """The golden log pauses twice (an approval, then an unknown outcome), so it is three segments. Requests and answers are events; the refund cut off before it finished is a tool span with error cut_off."""
    ops = fold(golden())
    assert kinds(ops) == [
        "open",
        "chat fake/golden",
        "approval.requested",
        "close",
        "open",
        "approval.decided",
        "execute_tool lookup_order",
        "execute_tool refund",
        "outcome.requested",
        "close",
        "open",
        "outcome.reported",
        "chat fake/golden",
        "close",
    ]
    closes = [op for op in ops if isinstance(op, _Close)]
    reasons = [c.attributes["meshloop.run.stop_reason"] for c in closes]
    assert reasons == ["needs_approval", "outcome_unknown", "answer"]
    opens = [op for op in ops if isinstance(op, _Open)]
    assert [o.attributes["meshloop.run.segment"] for o in opens] == [1, 2, 3]
    assert [(o.start_ns, c.end_ns) for o, c in zip(opens, closes, strict=True)] == [
        (ns(T0), ns(T0 + 60)),  # run_started .. approval_requested
        (ns(T0 + 90), ns(T0 + 180)),  # approval_decided .. outcome_requested
        (ns(T0 + 210), ns(T0 + 270)),  # the reported outcome .. run_finished
    ]
    cut = next(op for op in ops if isinstance(op, _Leaf) and op.error == "cut_off")
    assert cut.start_ns == cut.end_ns == ns(T0 + 120)  # when it started; its end is unknown
    assert cut.attributes["meshloop.tool.attempt"] == 1


def test_the_requests_of_one_pause_stay_in_one_segment():
    """The agent asks about all of a turn's calls at once. Two requests end one segment, at the second, not two."""
    log = records(
        started(),
        replied(1, C1, C2),
        ApprovalRequested(turn=1, call=C1),
        ApprovalRequested(turn=1, call=C2),
    )
    trace = _Trace("r1", SETTINGS)
    ops = [op for record in log for op in trace.apply(record, emit=True)]
    assert kinds(ops) == [
        "open",
        "chat llama-3.3-70b-versatile",
        "approval.requested",
        "approval.requested",
        "close",
    ]
    assert ops[-1].end_ns == ns(T0 + 90)
    assert trace.finish() == []


def test_a_pause_the_log_cannot_yet_see_ending_ends_at_the_next_record():
    """After a request for c2, a later call (c1) could still be asked about; only the next record tells. The segment then ends at the request's time, so the content is the same as if the end had been known at once."""
    log = records(
        started(),
        replied(1, C2, C1),  # the refund first, then a call that needs no approval
        ApprovalRequested(turn=1, call=C2),
        ApprovalDecided(call_id="c2", approved=True),
    )
    trace = _Trace("r1", SETTINGS)
    before = [op for record in log[:3] for op in trace.apply(record, emit=True)]
    assert kinds(before)[-1] == "approval.requested"  # not closed yet: more may follow
    after = trace.apply(log[3], emit=True)
    assert kinds(after) == ["close", "open", "approval.decided"]
    assert after[0].end_ns == ns(T0 + 60)
    assert after[0].attributes["meshloop.run.stop_reason"] == "needs_approval"


def test_the_end_of_a_log_ends_a_pause_that_was_not_yet_complete():
    """An export of a log that stops inside such a pause ends the segment at the request, with its reason."""
    log = records(started(), replied(1, C2, C1), ApprovalRequested(turn=1, call=C2))
    last = fold(log)[-1]
    assert isinstance(last, _Close) and last.end_ns == ns(T0 + 60)
    assert last.attributes["meshloop.run.stop_reason"] == "needs_approval"


@pytest.mark.parametrize("reason", [StopReason.NEEDS_APPROVAL, StopReason.PROVIDER_UNAVAILABLE])
def test_a_run_that_waits_for_an_agent_ends_its_segment_with_that_agents_reason(reason):
    """The wait of a child's run is the wait of its caller: the segment ends there, with the reason and with what the child has cost, and the next one starts when the run goes on."""
    log = records(
        started(),
        replied(1, C2, cost=0.25),
        tool_started(C2),
        ToolSpent(turn=1, call_id=C2.id, cost_usd=0.5, child_run_id="child"),
        ChildrenWaiting(
            turn=1,
            children=(WaitingChild(call_id=C2.id, run_id="child", stop_reason=reason, note=None),),
        ),
        tool_finished(C2, output="refunded"),
        replied(2, text=ANSWER, cost=0.25),
        RunFinished(stop_reason="answer", answer=ANSWER),
    )
    waited, done = closes(fold(log))
    assert waited.attributes["meshloop.run.stop_reason"] == reason.value
    assert waited.end_ns == ns(T0 + 120)
    assert waited.attributes["meshloop.usage.cost_usd"] == pytest.approx(0.75)
    assert done.attributes["meshloop.run.stop_reason"] == "answer"


def test_a_second_start_of_a_call_shows_the_first_was_cut_off():
    """An idempotent call started again after a crash: its first attempt gets a zero-length span with error cut_off at the time it started, and the attempt that finished says it was the second."""
    log = records(
        started(),
        replied(1, C3),
        tool_started(C3),
        tool_started(C3),
        tool_finished(C3, output="charged"),
    )
    ops = fold(log)
    tools = [op for op in ops if isinstance(op, _Leaf) and op.name == "execute_tool charge"]
    assert [(t.error, t.attributes["meshloop.tool.attempt"]) for t in tools] == [
        ("cut_off", 1),
        (None, 2),
    ]
    assert tools[0].start_ns == tools[0].end_ns == ns(T0 + 60)
    assert (tools[1].start_ns, tools[1].end_ns) == (ns(T0 + 120) - ns(0.010), ns(T0 + 120))


def test_each_cut_off_attempt_is_placed_at_its_own_start():
    """An idempotent call started three times and never finished, then asked about: three cut_off spans, each at the time its own attempt started (30 s apart here)."""
    log = records(
        started(),
        replied(1, C3),
        tool_started(C3),
        tool_started(C3),
        tool_started(C3),
        OutcomeRequested(turn=1, call=C3),
    )
    spans = [op for op in fold(log) if isinstance(op, _Leaf) and op.name == "execute_tool charge"]
    assert [
        (s.attributes["meshloop.tool.attempt"], s.start_ns, s.end_ns, s.error) for s in spans
    ] == [
        (1, ns(T0 + 60), ns(T0 + 60), "cut_off"),
        (2, ns(T0 + 90), ns(T0 + 90), "cut_off"),
        (3, ns(T0 + 120), ns(T0 + 120), "cut_off"),
    ]


def test_a_run_that_stops_with_a_call_in_the_air_marks_it_cut_off():
    """A cancel or a budget stop with a side effect started and no result: the call is cut off for good, and its span says so before the segment ends."""
    log = records(started(), replied(1, C3), tool_started(C3), RunFinished(stop_reason="cancelled"))
    assert kinds(fold(log))[-2:] == ["execute_tool charge", "close"]


def test_a_failed_run_ends_its_segment_in_error():
    """A run that stops without doing its job (error, budget, loops...) has status ERROR and the stop reason as error.type. A cancel by the caller is not an error."""
    failed = fold(records(started(), RunFinished(stop_reason="error", error="model call failed")))
    assert failed[-1].error == "error" and failed[-1].attributes["error.type"] == "error"
    assert failed[-1].description is None  # error texts are content: opt-in
    cancelled = fold(records(started(), RunFinished(stop_reason="cancelled")))
    assert cancelled[-1].error is None and "error.type" not in cancelled[-1].attributes


def test_records_folded_from_history_give_the_run_span_and_the_segments_but_no_call():
    """A process that goes on with a run folds the records another process already traced. It gets the run span and the segments back, with their events, exactly as an export has them, and no model or tool call: those carry the cost, and are sent once."""
    log = records(
        started(), replied(1, C2), ApprovalRequested(turn=1, call=C2),
        ApprovalDecided(call_id=C2.id, approved=True), tool_started(C2), tool_finished(C2),
        replied(2), RunFinished(stop_reason=StopReason.ANSWER, answer="ok"),
    )  # fmt: skip
    exported = fold(log)
    calls_made = [op for op in exported if isinstance(op, _Leaf)]
    assert len(calls_made) == 3
    for taken_over_at in range(1, len(log)):
        trace = _Trace("r1", SETTINGS)
        before = [op for r in log[:taken_over_at] for op in trace.apply(r, emit=False)]
        assert not any(isinstance(op, _Leaf) for op in before)
        after = [op for r in log[taken_over_at:] for op in trace.apply(r, emit=True)]
        ops = before + after
        assert [op for op in ops if isinstance(op, _Leaf)] == [
            op for op in after if isinstance(op, _Leaf)
        ]

        def segments(ops: list[Any]) -> list[Any]:  # live_ns is this process's own part
            return [
                dataclasses.replace(op, live_ns=None) if isinstance(op, _Close) else op
                for op in ops
                if not isinstance(op, _Leaf)
            ]

        assert segments(ops) == segments(exported)


def test_every_span_of_a_run_has_an_id_its_log_gives():
    """The recipe for span ids is pinned, as the trace id's is: a changed one would tear a run in progress in two during a deploy. Restated here as code another language could copy: SHA-256 over compact ASCII JSON, the first 8 bytes. A segment is named by its first record, a model call by its request (by its reply in an older log), a tool call by its call id and attempt."""

    def recipe(*key: Any) -> int:
        text = json.dumps(["meshloop/otel/span/v1", "r1", "n1", *key], separators=(",", ":"))
        return int.from_bytes(hashlib.sha256(text.encode("ascii")).digest()[:8], "big")

    assert _span_id("r1", "n1", "segment", 0) == 737805140301668134
    log = records(
        started(), replied(1, C1, C3), tool_finished(C1), tool_started(C3), tool_started(C3),
        tool_finished(C3), requested(2), requested(2), replied(2),
    )  # fmt: skip
    opened = [op.span_id for op in fold(log) if isinstance(op, _Open)]
    assert opened == [recipe("segment", 0)]
    assert [op.span_id for op in fold(log) if isinstance(op, _Leaf)] == [
        recipe("chat", 1),  # no request before it
        recipe("tool", C1.id, 1),  # a tool whose starts are not logged
        recipe("tool", C3.id, 1),  # cut off
        recipe("tool", C3.id, 2),
        recipe("chat", 6),  # a request that got no reply
        recipe("chat", 7),
    ]
    blocked = records(
        started(), replied(1, C3), tool_started(C3), tool_finished(C3, error="blocked")
    )
    assert [op.span_id for op in fold(blocked) if isinstance(op, _Leaf)][1:] == [
        recipe("tool", C3.id, 1),
        recipe("tool", C3.id, 0),  # the result of a call that did not run
    ]


@pytest.mark.parametrize("path", GOLDENS, ids=lambda path: path.stem)
def test_no_two_spans_of_a_run_share_an_id(path: Path):
    """Over every golden log: an id that two spans shared would make a backend lose one."""
    ops = fold(read_log(path))
    ids = [op.span_id for op in ops if isinstance(op, _Open | _Leaf)]
    assert len(set(ids)) == len(ids) and 0 not in ids


def test_a_clock_that_steps_back_never_ends_a_segment_before_its_children():
    """Each record's time is the clock at its write, and a clock can step back (NTP). The model call's record says T0+30, the finish after it T0+20: the segment ends at the latest time it holds, so no span ends after the segment that holds it."""
    log = [
        Record(seq=0, at=T0, event=started()),
        Record(seq=1, at=T0 + 30, event=replied(1, text=ANSWER)),
        Record(seq=2, at=T0 + 20, event=RunFinished(stop_reason="answer", answer=ANSWER)),
    ]
    _, opened, chat, closed = fold(log)
    assert opened.start_ns == ns(T0)
    assert chat.end_ns == ns(T0 + 30) == closed.end_ns


@pytest.mark.parametrize(
    "case",
    [
        "gap",
        "a time before 1970",
        "a time that is not a number",
        "NaN latency",
        "negative duration",
        "after the finish",
        "other run",
    ],
)
def test_a_record_the_log_cannot_hold_is_refused_before_anything_changes(case: str):
    """Bad input from outside raises LogError, and the fold is left as it was: the right next record is still taken."""
    log = records(started(), replied(1, C1))
    trace = _Trace("r1", SETTINGS)
    for record in log:
        trace.apply(record, emit=True)
    good = Record(seq=2, at=T0 + 60, event=tool_finished(C1))
    bad = {
        "gap": good.model_copy(update={"seq": 3}),
        "a time before 1970": good.model_copy(update={"at": -1.0}),
        "a time that is not a number": good.model_copy(update={"at": math.nan}),
        "NaN latency": Record(
            seq=2, at=T0 + 60, event=replied(1).model_copy(update={"latency_ms": math.nan})
        ),
        "negative duration": Record(seq=2, at=T0 + 60, event=tool_finished(C1, duration_ms=-1.0)),
        "after the finish": None,
        "other run": Record(seq=0, at=T0, event=started("r2")),
    }[case]
    if case == "after the finish":
        finished = Record(seq=2, at=T0 + 60, event=RunFinished(stop_reason="cancelled"))
        trace.apply(finished, emit=True)
        bad, good = good.model_copy(update={"seq": 3}), None
    if case == "other run":
        trace = _Trace("r1", SETTINGS)
    with pytest.raises(LogError):
        trace.apply(bad, emit=True)
    if good is not None and case != "other run":
        assert kinds(trace.apply(good, emit=True)) == ["execute_tool lookup_order"]


@pytest.mark.parametrize("value", [1e308, 1e17], ids=["overflows a float", "past 64-bit ns"])
@pytest.mark.parametrize("field", ["latency_ms", "duration_ms"])
def test_a_duration_no_clock_can_hold_is_a_log_error(field: str, value: float):
    """A stored latency or duration too long for 64-bit nanoseconds (or for a float, once in nanoseconds) is a log no run could write: LogError, as for a negative or NaN one, not an OverflowError from deep inside."""
    log = golden()
    index = 1 if field == "latency_ms" else 5  # a model reply; a tool result
    event = log[index].event.model_copy(update={field: value})
    log[index] = log[index].model_copy(update={"event": event})
    with pytest.raises(LogError, match=field):
        fold(log)


@pytest.mark.parametrize(
    ("error", "output", "span_name"),
    [
        (None, "ok", "execute_tool lookup_order"),
        ("timeout", "ok", "execute_tool lookup_order"),
        ("exception", "ok", "execute_tool lookup_order"),
        ("bad_arguments", "ok", "execute_tool lookup_order"),
        ("denied", "ok", "execute_tool lookup_order"),
        ("unknown_tool", "ok", "execute_tool"),
        ("blocked", "ok", "execute_tool"),
        ("exception", CANCELLED_INSIDE, "execute_tool"),
    ],
)
def test_a_tool_name_enters_a_span_name_only_when_the_log_shows_the_agent_has_it(
    error: str | None, output: str, span_name: str
):
    """Backends index span names, so a name the model made up must not make new ones. Only a tool the agent has can return a result, time out, raise, refuse its arguments or be denied by a person. An unknown tool, a call a before_tool hook blocked (hooks run before the name is looked up), and the agent's own record of a task that ended without a result keep the bare name; gen_ai.tool.name still says what was asked for."""
    log = records(started(), replied(1, C1), tool_finished(C1, error=error, output=output))
    (span,) = [op for op in fold(log) if isinstance(op, _Leaf) and op.kind == "internal"]
    assert span.name == span_name
    assert span.attributes["gen_ai.tool.name"] == "lookup_order"


def test_the_call_the_output_token_limit_cut_off_proves_no_tool():
    """The output-token limit cut a reply off (finish_reason "length"). Its last call may be cut short, name and all, so the agent never runs it and records a bad_arguments result of its own, whatever the name says: that result proves no tool, and its span is named execute_tool. The same result for an earlier call of that reply, written whole, came from the toolbox and keeps the tool's name."""
    cut_short = ToolCall(id="c9", name="lookup_ord", arguments='{"ord')
    reply_cut = replied(1, C1, cut_short).model_copy(update={"finish_reason": "length"})
    refused = "Error (bad_arguments): the arguments are not valid JSON."
    log = records(
        started(),
        reply_cut,
        tool_finished(C1, error="bad_arguments", output=refused),
        tool_finished(cut_short, error="bad_arguments", output=refused),
    )
    spans = [op for op in fold(log) if isinstance(op, _Leaf) and op.kind == "internal"]
    assert [op.name for op in spans] == ["execute_tool lookup_order", "execute_tool"]
    assert spans[1].attributes["gen_ai.tool.name"] == "lookup_ord"


def test_a_blocked_retry_of_a_call_a_crash_cut_off_ends_the_attempt_that_started():
    """An idempotent call started, a crash cut it off, and a hook blocked its retry. The start proves the tool is real, so the span keeps its name; the attempt that started never finished, so it gets its cut_off span; the blocked result, which never ran, claims no attempt."""
    log = records(started(), replied(1, C3), tool_started(C3), tool_finished(C3, error="blocked"))
    tools = [op for op in fold(log) if isinstance(op, _Leaf) and op.kind == "internal"]
    assert [(t.name, t.error, t.attributes.get("meshloop.tool.attempt")) for t in tools] == [
        ("execute_tool charge", "cut_off", 1),
        ("execute_tool charge", "blocked", None),
    ]


def test_the_input_is_on_the_first_segment_and_a_request_carries_its_calls_arguments():
    """With content on, the run's input is recorded once, on its first segment (later ones go on with the same conversation), and an approval request carries the arguments the person is asked about. Without content, neither."""
    ops = fold(golden(), CONTENT_ON)
    opens = [op for op in ops if isinstance(op, _Open)]
    assert json.loads(opens[0].attributes["gen_ai.input.messages"]) == [
        {"role": "user", "parts": [{"type": "text", "content": QUESTION}]}
    ]
    assert ["gen_ai.input.messages" in o.attributes for o in opens] == [True, False, False]
    request = next(op for op in ops if op.name == "meshloop.approval.requested")
    assert request.attributes["gen_ai.tool.call.arguments"] == '{"order": 7, "amount_usd": 25}'
    plain = next(op for op in fold(golden()) if isinstance(op, _Mark))
    assert "gen_ai.tool.call.arguments" not in plain.attributes


# ---- what the fix round writes: requests, failures, outages, cancels, money, labels --------


def chats(ops: list[Any]) -> list[_Leaf]:
    return [op for op in ops if isinstance(op, _Leaf) and op.kind == "client"]


def closes(ops: list[Any]) -> list[_Close]:
    return [op for op in ops if isinstance(op, _Close)]


def usage_keys(attributes: dict[str, Any]) -> set[str]:
    return {key for key in attributes if key.startswith("gen_ai.usage.")}


def test_a_reply_without_token_counts_records_none_and_its_segment_no_totals():
    """usage None means the provider reported no counts, which is not zero. That chat span has no token attributes (and no token metric point), and its segment leaves its totals out rather than show a sum that passes for the whole. A later segment whose replies all have counts has its own totals."""
    log = records(
        started(),
        replied(1, C2, usage=None, cost=None),
        ApprovalRequested(turn=1, call=C2),
        ApprovalDecided(call_id="c2", approved=False),
        tool_finished(C2, error="denied", output="Error (denied): no.", duration_ms=0.0),
        replied(2, text=ANSWER, usage=TURN_2),
        RunFinished(stop_reason="answer", answer=ANSWER),
    )
    ops = fold(log)
    first, second = chats(ops)
    assert usage_keys(first.attributes) == set() and first.tokens is None
    assert "meshloop.usage.cost_usd" not in first.attributes
    assert second.attributes["gen_ai.usage.input_tokens"] == 1100 and second.tokens == (1100, 20)
    paused, done = closes(ops)
    assert usage_keys(paused.attributes) == set()
    assert done.attributes["gen_ai.usage.input_tokens"] == 1100
    # The fold cannot tell what the run cost (RunResult.cost_usd is None), so no segment says.
    assert not {"meshloop.usage.cost_usd", "meshloop.usage.reserved_usd"} & set(done.attributes)


def test_a_model_call_starts_at_its_request():
    """The agent writes model_requested before it sends a call, so its chat span runs from that record to the reply's. A log written before requests existed has none: the span then starts latency_ms before the reply."""
    done = RunFinished(stop_reason="answer", answer=ANSWER)
    (chat,) = chats(fold(records(started(), requested(1), replied(1, text=ANSWER), done)))
    assert (chat.start_ns, chat.end_ns) == (ns(T0 + 30), ns(T0 + 60))
    (old,) = chats(fold(records(started(), replied(1, text=ANSWER), done)))
    assert (old.start_ns, old.end_ns) == (ns(T0 + 30) - ns(0.25), ns(T0 + 30))


def test_a_request_without_a_time_gives_its_call_no_start():
    """A request record without a time (the golden logs hold some) says that a call was sent, not when, so neither where it is placed nor an earlier request's time is the call's start. A reply's span then ends at the reply and lasts latency_ms, as in a log written before requests existed. A failure has no latency: its span is an instant at the failure, and records no duration point, since its length is unknown."""
    turn_1 = [started(), requested(1), replied(1, C1), tool_finished(C1), requested(2)]
    answered = records(
        *turn_1, replied(2, text=ANSWER), RunFinished(stop_reason="answer", answer=ANSWER)
    )
    failing = records(
        *turn_1,
        failed(2, 401, retryable=False),
        RunFinished(stop_reason="error", error="model call failed"),
    )
    for log in (answered, failing):
        log[4] = log[4].model_copy(update={"at": None})  # the second request, placed at T0+90
    first, second = chats(fold(answered))
    assert (first.start_ns, first.end_ns, first.measured) == (ns(T0 + 30), ns(T0 + 60), True)
    assert (second.start_ns, second.end_ns) == (ns(T0 + 150) - ns(0.25), ns(T0 + 150))
    assert second.measured
    _, failure = chats(fold(failing))
    assert (failure.start_ns, failure.end_ns) == (ns(T0 + 150), ns(T0 + 150))
    assert not failure.measured and failure.error == "401"
    assert failure.attributes["meshloop.turn"] == 2
    # The frozen golden-v1-shapes-answer: two untimed requests, each followed by a timed reply.
    log = read_log(DATA / "golden-v1-shapes-answer.jsonl")
    assert [r.at for r in log if isinstance(r.event, ModelRequested)] == [None, None]
    replies = [r for r in log if isinstance(r.event, ModelResponded)]
    expected = [(ns(r.at) - round(r.event.latency_ms * 1e6), ns(r.at)) for r in replies]
    assert [(c.start_ns, c.end_ns) for c in chats(fold(log))] == expected


@pytest.mark.parametrize(
    ("status", "error_type"),
    [(401, "401"), (None, "provider_error"), (42, "provider_error")],
    ids=["HTTP status", "no status", "not an HTTP status"],
)
def test_a_model_call_that_failed_is_a_chat_span_in_error(status: int | None, error_type: str):
    """model_failed ends its call's chat span, from the request to the failure: status ERROR, error.type the HTTP status (provider_error without one), its turn, whether trying again may help, and the attempts that may be billed. A failure that will not pass leaves the run to finish in error. What was sent and the error text are content, recorded only when asked for: the system prompt and the messages, as on a reply's span, and the text in the status."""
    log = records(
        started(),
        requested(1, reserved=0.01),
        failed(1, status, retryable=False, lost=1),
        RunFinished(stop_reason="error", error="model call failed"),
    )
    ops = fold(log)
    assert kinds(ops) == ["open", "chat llama-3.3-70b-versatile", "close"]
    (chat,) = chats(ops)
    assert (chat.start_ns, chat.end_ns) == (ns(T0 + 30), ns(T0 + 60))
    assert chat.error == chat.attributes["error.type"] == error_type
    assert chat.attributes["gen_ai.request.model"] == "llama-3.3-70b-versatile"
    assert chat.attributes["meshloop.turn"] == 1
    assert chat.attributes["meshloop.model.retryable"] is False
    assert chat.attributes["meshloop.model.lost_attempts"] == 1
    assert usage_keys(chat.attributes) == {"gen_ai.usage.cost"} and chat.tokens is None
    assert chat.attributes["gen_ai.usage.cost"] == pytest.approx(0.01)  # its reservation
    assert chat.description is None and chat.measured
    assert not CONTENT_KEYS & set(chat.attributes)
    assert ops[-1].error == "error"
    (with_content,) = chats(fold(log, CONTENT_ON))
    assert with_content.description == log[2].event.error
    sent = with_content.attributes
    assert json.loads(sent["gen_ai.system_instructions"]) == [{"type": "text", "content": SYSTEM}]
    assert json.loads(sent["gen_ai.input.messages"]) == [
        {"role": "user", "parts": [{"type": "text", "content": QUESTION}]}
    ]
    assert "gen_ai.output.messages" not in sent  # nothing came back


def test_a_failure_that_may_pass_ends_the_segment_and_the_next_request_opens_another():
    """A retryable failure leaves the run open (provider_unavailable): the agent writes nothing more until a later arun asks again, maybe hours later in another process. So the segment ends at the failure, in ERROR with error.type provider_unavailable, nothing stays open meanwhile, and the next request opens the next segment of the same trace."""
    log = records(
        started(),
        requested(1),
        failed(1, 503),
        requested(1),
        replied(1, text=ANSWER),
        RunFinished(stop_reason="answer", answer=ANSWER),
    )
    chat = "chat llama-3.3-70b-versatile"
    ops = fold(log)
    assert kinds(ops) == ["open", chat, "close", "open", chat, "close"]
    outage, answered = closes(ops)
    assert outage.end_ns == ns(T0 + 60)
    assert outage.attributes["meshloop.run.stop_reason"] == "provider_unavailable"
    assert outage.error == outage.attributes["error.type"] == "provider_unavailable"
    assert answered.error is None and answered.attributes["meshloop.run.stop_reason"] == "answer"
    assert [o.attributes["meshloop.run.segment"] for o in ops if isinstance(o, _Open)] == [1, 2]
    trace = _Trace("r1", SETTINGS)
    for record in log[:3]:
        trace.apply(record, emit=True)
    assert trace.phase == "none"  # nothing is held open while the provider is down


def test_the_failure_that_trips_the_breaker_stays_in_the_segment_the_run_ends():
    """After MODEL_ATTEMPTS requests for one turn with no reply, the agent ends the run in error rather than leave it open (the breaker, ADR 0007 A), so that last failure is no outage: its segment goes on to run_finished, as the agent does."""
    events: list[Any] = [started()]
    for _ in range(MODEL_ATTEMPTS):
        events += [requested(1), failed(1, 429)]
    events.append(RunFinished(stop_reason="error", error="sent 5 times and no reply"))
    ended = [
        (c.attributes["meshloop.run.stop_reason"], c.error) for c in closes(fold(records(*events)))
    ]
    outage = ("provider_unavailable", "provider_unavailable")
    assert ended == [outage] * (MODEL_ATTEMPTS - 1) + [("error", "error")]


def test_a_request_the_log_shows_was_cut_off_is_a_zero_length_chat_span():
    """A request with neither a reply nor a failure: a crash cut it off, and the agent asked again. Its chat span has zero length at the time it was written, the model and turn it was for, error.type cut_off and one lost attempt (the fold counts its reservation as spent). A run that ends with a request in the air gets the same. A request still in the air at the end of the log has no span yet, like a running tool: the log does not say how it ends."""
    log = records(
        started(),
        requested(1, reserved=0.01),
        requested(1, reserved=0.01),
        replied(1, text=ANSWER),
        RunFinished(stop_reason="answer", answer=ANSWER),
    )
    cut, answered = chats(fold(log))
    assert (cut.start_ns, cut.end_ns, cut.error) == (ns(T0 + 30), ns(T0 + 30), "cut_off")
    assert cut.attributes["meshloop.model.lost_attempts"] == 1 and not cut.measured
    assert cut.attributes["error.type"] == "cut_off"
    assert cut.attributes["gen_ai.request.model"] == "llama-3.3-70b-versatile"
    assert cut.attributes["meshloop.turn"] == 1
    assert (answered.start_ns, answered.end_ns, answered.error) == (ns(T0 + 60), ns(T0 + 90), None)
    later = records(started(), replied(1, C1), tool_finished(C1), requested(2), requested(2))
    spans = [(c.error, c.attributes["meshloop.turn"]) for c in chats(fold(later))]
    assert spans == [(None, 1), ("cut_off", 2)]
    ended = records(started(), requested(1, reserved=0.01), RunFinished(stop_reason="cancelled"))
    assert [c.error for c in chats(fold(ended))] == ["cut_off"]
    in_the_air = fold(records(started(), requested(1, reserved=0.01)))
    assert chats(in_the_air) == []
    assert in_the_air[-1].attributes["meshloop.usage.reserved_usd"] == pytest.approx(0.01)


def summarized(turn: int, through: int, **fields: Any) -> ContextCompacted:
    made: dict[str, Any] = {
        "summary": "Order 7 arrived broken.",
        "actions": ("- turn 1: refund({}) -> ok",),
        "usage": TURN_2,
        "cost_usd": 0.0002,
        "model": "llama-3.3-70b",
        "latency_ms": 100.0,
        "lost_attempts": 0,
    }
    return ContextCompacted(turn=turn, through_turn=through, **{**made, **fields})


def no_summary(turn: int, **fields: Any) -> CompactionFailed:
    made: dict[str, Any] = {
        "error": "the reply was not a usable summary: it has no text",
        "status": None,
        "retryable": False,
        "lost_attempts": 0,
        "replied": False,
        "usage": None,
        "cost_usd": None,
        "model": None,
    }
    return CompactionFailed(turn=turn, **{**made, **fields})


def test_the_call_for_a_summary_is_a_chat_span_of_its_own_and_the_next_one_shows_what_it_sent():
    """Compaction (ADR 0011). A summary is a paid model call, so it is a chat span with its cost and tokens, marked with what it is, and it ends an outage's segment as any call does. With content on, each span shows what its call was sent: the summary's, the turns it covers; the next call's, the summary in their place."""
    log = records(
        started(),
        requested(1, 0.002),
        replied(1, C1),
        tool_finished(C1, output="the first page"),
        requested(2, 0.002),
        replied(2, C2),
        tool_finished(C2, turn=2, output="the second page"),
        CompactionRequested(turn=3, through_turn=1, reserved_usd=0.001, attempt_id="s1"),
        no_summary(3, error="down", status=503, retryable=True, lost_attempts=1),
        CompactionRequested(turn=3, through_turn=1, reserved_usd=0.001, attempt_id="s2"),
        summarized(3, 1),
        requested(3, 0.002),
        replied(3, text=ANSWER),
        RunFinished(stop_reason=StopReason.ANSWER, answer=ANSWER),
    )
    ops = fold(log, CONTENT_ON)
    outage, last = closes(ops)
    assert outage.attributes["meshloop.run.stop_reason"] == "provider_unavailable"
    asked = [c for c in chats(ops) if c.attributes.get("meshloop.compaction")]
    down, made = asked
    assert down.error == "503" and down.attributes["gen_ai.usage.cost"] == pytest.approx(0.001)
    assert made.error is None and "meshloop.prompt.cache_safe" not in made.attributes
    assert made.attributes["meshloop.compaction.through_turn"] == 1
    assert made.attributes["gen_ai.usage.input_tokens"] == TURN_2.input_tokens
    assert made.attributes["gen_ai.usage.cost"] == pytest.approx(0.0002)
    sent = made.attributes["gen_ai.input.messages"]
    assert "the first page" in sent and "the second page" not in sent
    assert "Order 7 arrived broken." in made.attributes["gen_ai.output.messages"]
    after = chats(ops)[-1].attributes["gen_ai.input.messages"]
    assert "Order 7 arrived broken." in after and "- turn 1: refund({}) -> ok" in after
    assert "the first page" not in after and "the second page" in after
    spent = (
        outage.attributes["meshloop.usage.cost_usd"] + last.attributes["meshloop.usage.cost_usd"]
    )
    assert spent == pytest.approx(3 * 0.0011 + 0.0002 + 0.001)


def test_a_reply_that_was_no_usable_summary_shows_what_it_cost():
    """The call failed, and it was answered and paid for: its span is in error and has the reply's model, tokens and cost, and the segment's totals hold them. Without a price its cost is unknown, not zero."""
    paid: dict[str, Any] = {"replied": True, "usage": TURN_2, "model": "llama-3.3-70b"}

    def spans(cost_usd: float | None) -> tuple[Any, Any]:
        log = records(
            started(),
            requested(1, 0.002),
            replied(1, C1),
            tool_finished(C1),
            CompactionRequested(turn=2, through_turn=1, reserved_usd=0.001, attempt_id="s1"),
            no_summary(2, cost_usd=cost_usd, **paid),
            requested(2, 0.002),
            replied(2, text=ANSWER),
            RunFinished(stop_reason=StopReason.ANSWER, answer=ANSWER),
        )
        ops = fold(log)
        (summary,) = [c for c in chats(ops) if c.attributes.get("meshloop.compaction")]
        (end,) = closes(ops)
        return summary, end

    summary, end = spans(0.0002)
    assert summary.error == "provider_error"
    assert summary.attributes["gen_ai.response.model"] == "llama-3.3-70b"
    assert summary.attributes["gen_ai.usage.input_tokens"] == TURN_2.input_tokens
    assert summary.attributes["gen_ai.usage.cost"] == pytest.approx(0.0002)
    assert end.attributes["meshloop.usage.cost_usd"] == pytest.approx(2 * 0.0011 + 0.0002)
    free, _ = spans(None)
    assert "gen_ai.usage.cost" not in free.attributes


def test_a_summary_request_that_a_crash_cut_off_is_a_zero_length_chat_span():
    log = records(
        started(),
        replied(1, C1),
        tool_finished(C1),
        CompactionRequested(turn=2, through_turn=1, reserved_usd=0.001, attempt_id="s1"),
        CompactionRequested(turn=2, through_turn=1, reserved_usd=0.001, attempt_id="s2"),
        summarized(2, 1),
    )
    cut, made = [c for c in chats(fold(log)) if c.attributes.get("meshloop.compaction")]
    assert cut.start_ns == cut.end_ns and cut.error == "cut_off"
    assert made.error is None


def test_a_cancel_that_must_wait_is_an_event_on_its_segment():
    """A cancel that cannot stop at once (a side effect was cut off, so its outcome is unknown) leaves a cancel_requested record. It is an event on the segment, at its time, before the outcome request it waits for."""
    log = records(
        started(),
        replied(1, C3),
        tool_started(C3),
        CancelRequested(),
        OutcomeRequested(turn=1, call=C3),
    )
    ops = fold(log)
    assert kinds(ops) == [
        "open",
        "chat llama-3.3-70b-versatile",
        "cancel.requested",
        "execute_tool charge",
        "outcome.requested",
        "close",
    ]
    (cancel,) = [
        op for op in ops if isinstance(op, _Mark) and op.name == "meshloop.cancel.requested"
    ]
    assert (cancel.time_ns, cancel.attributes) == (ns(T0 + 90), {"meshloop.turn": 1})


def test_a_segment_costs_what_the_fold_counts_reservations_included():
    """Rule R5: money comes from the SDK's fold, never from sums of this module's own. A crash cut off a request, the next one failed after two attempts that may be billed (an outage), and the resume's reply came after one lost attempt. Each segment carries what the run spent during it (RunState.cost_usd at its end minus at its start), the part of it that is reservations, and its lost attempts; the segments add up to the fold's cost, and each lost attempt shows on its chat span."""
    log = records(
        started(),
        requested(1, reserved=0.01),
        requested(1, reserved=0.01),  # the first was cut off by a crash
        failed(1, 500, lost=2),
        requested(1, reserved=0.01),
        replied(1, text=ANSWER, cost=0.002, lost=1),
        RunFinished(stop_reason="answer", answer=ANSWER),
    )
    ops = fold(log)
    state = RunState.from_events([record.event for record in log])
    segments = closes(ops)
    spent = [c.attributes["meshloop.usage.cost_usd"] for c in segments]
    reserved = [c.attributes["meshloop.usage.reserved_usd"] for c in segments]
    assert spent == pytest.approx([0.03, 0.012]) and sum(spent) == pytest.approx(state.cost_usd)
    assert reserved == pytest.approx([0.03, 0.01])
    assert sum(reserved) == pytest.approx(state.reserved_usd)
    assert [c.attributes["meshloop.model.lost_attempts"] for c in segments] == [3, 1]
    assert [c.attributes["meshloop.model.lost_attempts"] for c in chats(ops)] == [1, 2, 1]
    assert chats(ops)[-1].attributes["meshloop.usage.cost_usd"] == pytest.approx(0.002)
    for key in ("gen_ai.usage.cost", "operation.cost"):
        # The cut-off request, the failure and the answered call, each with its reservations.
        assert [c.attributes[key] for c in chats(ops)] == pytest.approx([0.01, 0.02, 0.012])
        assert not any(key in c.attributes for c in segments)  # or a backend would count twice
    unbounded = closes(fold(records(started(), requested(1))))  # no reservation, in the air
    assert "meshloop.usage.cost_usd" not in unbounded[-1].attributes


def test_a_model_call_whose_cost_the_log_cannot_tell_has_no_backend_cost():
    """Absent means unknown, 0 means free: a backend that finds no cost may estimate one, and one that finds 0 believes it. So a reply without a price, a lost attempt without a reservation and a request cut off without one have no backend cost key, a failure that surely was not billed costs 0, and a call after an unknown one still has its own."""
    log = records(
        started(),
        requested(1),
        requested(1, reserved=0.01),  # the first was cut off, with no reservation
        failed(1, 500, lost=1),
        requested(1),
        failed(1, 500, lost=1),
        requested(1),
        failed(1, 429, lost=0),
        requested(1),
        replied(1, C3, cost=None),
        tool_finished(C3),
        requested(2),
        replied(2, text=ANSWER, cost=0.002),
        RunFinished(stop_reason="answer", answer=ANSWER),
    )
    for key in ("gen_ai.usage.cost", "operation.cost"):
        costs = [c.attributes.get(key) for c in chats(fold(log))]
        assert costs == [None, pytest.approx(0.01), None, 0.0, None, pytest.approx(0.002)]


def test_lost_attempts_are_on_every_failure_and_elsewhere_only_when_attempts_were_lost():
    """meshloop.model.lost_attempts as ADR 0004's span table says: a failed call always carries it, 0 included (the failure's own count of attempts that may be billed); a reply and a segment carry it only when attempts were lost, so a run that lost none sends none. (A request cut off carries 1: see above.)"""
    log = records(
        started(),
        requested(1, reserved=0.01),
        failed(1, 429, lost=0),  # refused before any work was done: an outage, nothing billed
        requested(1, reserved=0.01),
        replied(1, text=ANSWER),
        RunFinished(stop_reason="answer", answer=ANSWER),
    )
    ops = fold(log)
    failure, answer = chats(ops)
    assert failure.error == "429" and failure.attributes["meshloop.model.lost_attempts"] == 0
    assert "meshloop.model.lost_attempts" not in answer.attributes
    outage, answered = closes(ops)
    assert outage.attributes["meshloop.run.stop_reason"] == "provider_unavailable"
    assert "meshloop.model.lost_attempts" not in outage.attributes
    assert "meshloop.model.lost_attempts" not in answered.attributes


def test_a_hand_made_start_carries_the_key_the_run_gives_its_call():
    """The fold runs the SDK's own checks, so a test log must be one the agent could write, as a real run's trace only ever sees those: a tool_started under any key but idempotency_key(run_id, call_id, nonce) is refused (CHAOS-3), and so is a reply that reuses the call id of an earlier turn (CORE-12). Every hand-made log in this file is folded, so none does either."""
    good = tool_started(C3)
    assert good.idempotency_key == idempotency_key("r1", "c3", "n1")
    forged = good.model_copy(update={"idempotency_key": "k" * 32})
    with pytest.raises(LogError, match="idempotency key"):
        fold(records(started(), replied(1, C3), forged))
    ops = fold(records(started(), replied(1, C3), good, tool_finished(C3, output="charged")))
    assert kinds(ops)[-2:] == ["execute_tool charge", "close"]
    with pytest.raises(LogError, match="reuses call id"):
        fold(records(started(), replied(1, C1), tool_finished(C1), replied(2, C1)))


def test_a_record_without_a_time_is_placed_at_the_latest_time_before_it():
    """at is optional in the log (the agent always writes it; the golden logs hold records without it). Records are written in order, so one without a time happened no earlier than any record before it: it is placed at the latest time they give, even when the clock stepped back in between, and what it ends has no duration of its own, so none is measured. A log with no time at all is placed at 0."""
    log = records(
        started(), requested(1), replied(1, C1), tool_finished(C1), replied(2, text=ANSWER)
    )
    log[2] = log[2].model_copy(update={"at": None})  # the first reply
    log[3] = log[3].model_copy(update={"at": None})  # the tool result
    ops = fold(log)
    first, second = chats(ops)
    (lookup,) = [op for op in ops if isinstance(op, _Leaf) and op.kind == "internal"]
    assert (first.start_ns, first.end_ns, first.measured) == (ns(T0 + 30), ns(T0 + 30), False)
    assert (lookup.start_ns, lookup.end_ns, lookup.measured) == (ns(T0 + 30), ns(T0 + 30), False)
    assert (second.start_ns, second.end_ns, second.measured) == (
        ns(T0 + 120) - ns(0.25),
        ns(T0 + 120),
        True,
    )
    untimed = [record.model_copy(update={"at": None}) for record in log]
    assert {(op.start_ns, op.end_ns) for op in chats(fold(untimed))} == {(0, 0)}
    # A clock can step back (NTP): the tool result says T0+40, after the reply at T0+60. The
    # untimed reply after it is placed at T0+60, never earlier than a record written before it.
    stepped = records(
        started(), requested(1), replied(1, C1), tool_finished(C1), replied(2, text=ANSWER)
    )
    stepped[3] = stepped[3].model_copy(update={"at": T0 + 40})
    stepped[4] = stepped[4].model_copy(update={"at": None})
    *_, last = chats(fold(stepped))
    assert (last.start_ns, last.end_ns, last.measured) == (ns(T0 + 60), ns(T0 + 60), False)


def test_an_anthropic_model_is_labelled_as_its_provider_sends_it():
    """ "anthropic/<model>" is Claude through Anthropic's own Messages API: not a preset, but providers.resolve reads the prefix all the same and sends the model without it. So the provider is anthropic and the model the rest, as for a preset."""
    run = started().model_copy(update={"model": "anthropic/claude-sonnet-5"})
    done = RunFinished(stop_reason="answer", answer=ANSWER)
    ops = fold(records(run, replied(1, text=ANSWER), done))
    assert kinds(ops)[1] == "chat claude-sonnet-5"
    assert ops[0].attributes["gen_ai.provider.name"] == "anthropic"
    assert ops[0].attributes["gen_ai.request.model"] == "claude-sonnet-5"


@pytest.mark.parametrize("prefix", [*PRESETS, "anthropic"])
def test_provider_labels_split_the_model_as_providers_resolve_does(prefix: str):
    """For every prefix providers.resolve knows (its presets, and anthropic/), the label is the prefix and the model is what resolve sends. A string it does not know is recorded whole."""
    if prefix == "anthropic":
        pytest.importorskip("anthropic")
    _, sent = resolve(f"{prefix}/some-model-1", api_key="sk-test")
    assert _split_model(f"{prefix}/some-model-1") == (prefix, sent) == (prefix, "some-model-1")
    assert _split_model("fake/golden") == (None, "fake/golden")


# How a segment that ends for each stop reason is marked: its error.type, or None. Every
# StopReason must be here, so one added later fails the test below until it is placed (R4).
STOP_STATUS: dict[StopReason, str | None] = {
    StopReason.ANSWER: None,
    StopReason.CANCELLED: None,
    StopReason.NEEDS_APPROVAL: None,
    StopReason.OUTCOME_UNKNOWN: None,
    StopReason.ERROR: "error",
    StopReason.MAX_TURNS: "max_turns",
    StopReason.MAX_TOKENS: "max_tokens",
    StopReason.BUDGET: "budget",
    StopReason.LOOP_DETECTED: "loop_detected",
    StopReason.REFUSED: "refused",
    StopReason.PROVIDER_UNAVAILABLE: "provider_unavailable",
    StopReason.CONTEXT_FULL: "context_full",
    StopReason.MAX_TOOL_CALLS: "max_tool_calls",
}

# What each event becomes in a trace. Every event type must be here (R4): one added later fails
# the test below, and mypy fails _Trace._record until it has a case for it.
EVENT_SPANS = {
    "run_started": "opens the first segment",
    "model_requested": "starts a chat span, and shows the request before it was cut off",
    "model_responded": "a chat span",
    "model_failed": "a chat span in error; one that may pass ends the segment",
    "compaction_requested": "starts a chat span of its own, marked meshloop.compaction",
    "context_compacted": "that chat span, with the turns the summary replaces in the prompt",
    "compaction_failed": "that chat span in error; one that may pass ends the segment",
    "tool_started": "starts an execute_tool span, and shows the attempt before it was cut off",
    "tool_finished": "an execute_tool span, or a reported or verified outcome on the segment",
    "tool_output_stored": "nothing of its own: the tool_finished after it is the tool's span",
    "tool_reserved": "as tool_started, for a paid read",
    "tool_spent": "on the call's next span, or on one of its own once the call has its result",
    "children_waiting": "ends the segment: the run waits for agents its tools run",
    "approval_requested": "an event; the last of a pause ends the segment",
    "approval_decided": "an event",
    "outcome_requested": "an event; the last of a pause ends the segment",
    "cancel_requested": "an event",
    "run_paused": "ends the segment, unless the last request of the pause already did",
    "stop_requested": "nothing of its own: the run_finished after it says why",
    "answer_rejected": "nothing of its own: the chat span after it shows the message",
    "limits_raised": "opens a segment, as any record after an end does",
    "run_picked_up": "opens a segment, or goes on with the one a crash cut off",
    "run_resumed": "opens a segment, or goes on with the one a crash cut off",
    "run_finished": "ends the last segment, with the stop reason",
}


# Every field of every event is on one of these two lists, by the event that has it: a name that is
# traced for one event says nothing about another. So a field that somebody adds to the log fails
# the test below until it is placed.
TRACED = {
    "run_started": "input model nonce parent_call_id parent_run_id run_id system",
    "model_requested": "reserved_usd turn",
    "model_responded": "cache_safe cost_by_model cost_usd finish_reason latency_ms lost_attempts "
    "message model prefix_break turn usage",
    "model_failed": "error lost_attempts retryable status turn",
    "compaction_requested": "reserved_usd through_turn turn",
    "context_compacted": "cost_usd latency_ms lost_attempts model summary through_turn turn usage",
    "compaction_failed": "cost_usd error lost_attempts model replied retryable status turn usage",
    "tool_started": "call_id reserved_usd turn",
    "tool_reserved": "call_id reserved_usd",
    "tool_finished": "call_id child_run_id cost_usd duration_ms error name output partly_done "
    "repeats reported turn verdict verdict_note verified",
    "tool_output_stored": "call_id child_run_id cost_usd",
    "tool_spent": "call_id child_run_id cost_usd",
    "children_waiting": "children",
    "approval_requested": "call turn",
    "approval_decided": "approved by call_id note retry",
    "outcome_requested": "call turn",
    "cancel_requested": "",
    "run_paused": "kind",
    "stop_requested": "",
    "answer_rejected": "",
    "limits_raised": "",
    "run_picked_up": "",
    "run_resumed": "",
    "run_finished": "answer error stop_reason",
}
THE_RESULT_HAS_IT = "the tool_finished that follows holds it"
BETWEEN = "the spans on both sides of it say which turn it is"
UNTRACED = {
    "run_started.fingerprint": "a hash of the agent's settings: it says nothing to a person",
    "run_started.limits": "the stop reason names the limit that ended a run",
    "run_started.reset_tool_choice": "a setting",
    "run_started.outside": "which parts of the input came from outside: an audit reads the log",
    "run_started.outside_tools": "the definitions of an MCP server's tools",
    "model_requested.attempt_id": "random, to keep two writers apart",
    "model_responded.prefix_hash": "cache_safe and prefix_break say what it is for",
    "model_failed.too_long": "the stop reason, or the summary call that follows, says it",
    "compaction_requested.attempt_id": "random, to keep two writers apart",
    "compaction_failed.request_hash": "a hash: it says nothing to a person",
    "context_compacted.actions": "what a summary adds from the log itself: those calls have spans",
    "tool_started.attempt_id": "random, to keep two writers apart",
    "tool_started.name": "the model's call, and the result, have the same",
    "tool_started.idempotency_key": "whoever has it could repeat the call",
    "tool_finished.stop": "the stop reason of the segment it ends",
    "tool_output_stored.duration_ms": THE_RESULT_HAS_IT,
    "tool_output_stored.handle": "names a stored output, which the log holds",
    "tool_output_stored.name": THE_RESULT_HAS_IT,
    "tool_output_stored.text": "the log holds it; the tool span has its preview",
    "tool_output_stored.turn": THE_RESULT_HAS_IT,
    "tool_output_stored.verdict": THE_RESULT_HAS_IT,
    "tool_output_stored.verdict_note": THE_RESULT_HAS_IT,
    "tool_output_stored.verified": THE_RESULT_HAS_IT,
    "tool_spent.turn": "the span of the call has it",
    "children_waiting.turn": BETWEEN,
    "outcome_requested.note": "for the person who is asked: RunResult.unknown_outcomes has it",
    "run_paused.turn": BETWEEN,
    "run_paused.call_ids": "the events of the requests name the calls",
    "stop_requested.reason": "the run_finished that follows holds it as its error",
    "stop_requested.stop_reason": "the run_finished that follows has the same",
    "stop_requested.turn": BETWEEN,
    "answer_rejected.turn": BETWEEN,
    "answer_rejected.feedback": "the next chat span shows it as a message, with content",
    "limits_raised.limits": "the stop reason names the limit that ended a run",
    "limits_raised.by_parent": "who raised a limit: a new segment shows that the run went on",
    "limits_raised.share_usd": "as run_started.share_usd",
    "run_started.share_usd": "its part of its caller's budget: the stop reason says it ran out",
    "tool_reserved.attempt_id": "random, to keep two writers apart",
    "tool_reserved.turn": "the span of the call has it",
    "run_picked_up.attempt_id": "random, to keep two writers apart",
    "run_picked_up.pickups": "how often a recovery scan tried: recovery.set_aside reads it",
    "run_picked_up.child_records": "as pickups",
    "run_resumed.attempt_id": "random, to keep two writers apart",
}


def test_every_field_of_the_log_is_in_the_trace_or_left_out_for_a_reason():
    """Fields that others added to the log once stayed out of the trace unnoticed (cost_by_model, prefix_break, verdict). So each field of each event is on one of the two lists above, and nothing listed is a field that is gone. The names on the first list are read in otel.py, as an attribute, in a pattern or by name; that each is read for that very event is what the tests of the spans check."""
    union, _ = typing.get_args(Event)
    fields = {
        f"{member.model_fields['type'].default}.{name}"
        for member in typing.get_args(union)
        for name in set(member.model_fields) - {"type"}
    }
    traced = {f"{event}.{name}" for event, names in TRACED.items() for name in names.split()}
    assert fields - traced - set(UNTRACED) == set()  # new: place it on a span, or say why not
    assert (traced | set(UNTRACED)) - fields == set()
    assert traced & set(UNTRACED) == set()

    nodes = list(ast.walk(ast.parse(Path(otel.__file__).read_text(encoding="utf-8"))))
    # A method, or a field of the module's own classes, may share an event field's name.
    called = {id(node.func) for node in nodes if isinstance(node, ast.Call)}
    read: set[Any] = set()
    for node in nodes:
        match node:
            case ast.Attribute(value=ast.Name(id="self")):
                pass
            case ast.Attribute() if id(node) in called:
                pass
            case ast.Attribute(attr=name) | ast.Constant(value=str(name)):
                read.add(name)
            case ast.MatchClass(kwd_attrs=names):
                read.update(names)
    assert {name for name in traced if name.split(".")[1] not in read} == set()


def event_types() -> set[str]:
    """The type of every event a log can hold, read from the Event union itself."""
    union, _ = typing.get_args(Event)
    return {member.model_fields["type"].default for member in typing.get_args(union)}


def test_every_stop_reason_is_classified():
    """Rule R4: a reader classifies every stop reason. A run that did not do its job ends its segment in ERROR with the reason as error.type: an error or a limit, a refusal (no answer; error.type tells it from a failure) and a provider outage. An answer, a cancel by the caller and a pause do not."""
    assert set(STOP_STATUS) == set(StopReason)
    assert {reason for reason, error in STOP_STATUS.items() if error} == FAILED_STOPS
    for reason, error in STOP_STATUS.items():
        (closed,) = closes(fold(records(started(), RunFinished(stop_reason=reason))))
        assert closed.error == closed.attributes.get("error.type") == error, reason
        assert closed.attributes["meshloop.run.stop_reason"] == reason.value


@pytest.mark.asyncio
async def test_every_event_type_is_traced_and_the_golden_logs_hold_them_all(tmp_path):
    """Rule R4: a reader classifies every event. Every type in the Event union has a meaning in the trace, and the frozen golden logs hold every type, so the golden tests below trace each one."""
    assert set(EVENT_SPANS) == event_types()
    held = set()
    for path in GOLDENS:
        held |= {record.event.type for record in await stored(path, tmp_path)}
    assert held == event_types()


@pytest.mark.asyncio
async def test_a_second_pause_of_a_turn_is_a_segment_of_its_own(tmp_path):
    """O-5: a person decides one of two calls and the run waits on. The time until the second answer is a pause, not work: run_paused ends the segment that the first answer opened, and a pause whose last request ended its segment already gets no second one."""
    log = await stored(DATA / "golden-v1-shapes-paused-and-decided.jsonl", tmp_path)
    kinds = [r.event.kind for r in log if r.event.type == "run_paused"]
    assert kinds == ["approval", "approval", "outcome"]
    ended = [op.attributes["meshloop.run.stop_reason"] for op in closes(fold(log))]
    assert ended == ["needs_approval", "needs_approval", "outcome_unknown", "answer"]
    # A lookup after the refund: only run_paused says that no further question follows.
    asks = calls(
        call("refund", {"order": 1, "amount_usd": 2.0}), call("lookup_order", {"order": 1})
    )
    journal = MemoryJournal()
    agent = Agent(MODEL, provider=FakeLLM(asks), tools=[refund, lookup_order], journal=journal)
    async with asyncio.timeout(TIMEOUT_S):
        await agent.arun(QUESTION, run_id="r1")
    (segment,) = closes(fold(await journal.load("r1")))
    assert segment.attributes["meshloop.run.stop_reason"] == "needs_approval"


@pytest.mark.asyncio
async def test_the_logs_this_file_reads_are_read_the_way_a_run_is_read(tmp_path):
    """Rule R8: a stored log is read with JsonlJournal.load, never line by line with load_record, which refuses the checksum every line a journal writes now ends with. golden-v1 was written before checksums; a copy of it that a JsonlJournal writes today has one on every line. The helpers read both as the same records."""
    journal = JsonlJournal(tmp_path / "journal", full_fsync=False)
    try:
        async with asyncio.timeout(TIMEOUT_S):
            for record in golden():
                await journal.append("golden-v1", record)
    finally:
        journal.close()
    today = tmp_path / "golden-v1.jsonl"
    shutil.copyfile(journal.path("golden-v1"), today)
    lines = today.read_bytes().splitlines()
    assert len(lines) == len(golden()) and all(b',"crc":"' in line for line in lines)
    assert b',"crc":"' not in GOLDEN.read_bytes()
    assert read_log(today) == golden() == await stored(GOLDEN, tmp_path)


def model_calls(log: list[Record]) -> int:
    """How many model calls a finished log holds: each request (answered, failed or cut off),
    for a reply or for a summary, and each reply written before requests existed, which has
    none."""
    count, pending = 0, False
    for record in log:
        match record.event:
            case ModelRequested() | CompactionRequested():
                count, pending = count + 1, True
            case ModelResponded():
                count, pending = count + (0 if pending else 1), False
            case ModelFailed() | ContextCompacted() | CompactionFailed():
                pending = False
    return count


@pytest.mark.asyncio
@pytest.mark.parametrize("path", GOLDENS, ids=lambda path: path.stem)
async def test_every_golden_log_folds_into_segments_that_add_up_to_its_cost(tmp_path, path: Path):
    """The fold, with content and without, over every frozen golden log, finished or not: every segment it opens it ends, the last with the stop reason the SDK reports for the run (Agent.aget), in ERROR exactly when that reason is a failure; each model call is one chat span; and the segments' costs add up to the run's RunResult.cost_usd, reservations included (rule R5), whenever the SDK can tell it."""
    log = await stored(path, tmp_path)
    result = await reported(path.stem, tmp_path)
    stop = result.stop_reason.value if result.stop_reason is not None else None
    reserved_usd = RunState.from_events([record.event for record in log]).reserved_usd
    for settings in (SETTINGS, CONTENT_ON):
        ops = fold(log, settings)
        segments = closes(ops)
        assert len(segments) == sum(isinstance(op, _Open) for op in ops) >= 1
        last = segments[-1]
        assert last.attributes.get("meshloop.run.stop_reason") == stop
        assert (last.error is not None) == (result.stop_reason in FAILED_STOPS)
        assert len(chats(ops)) == model_calls(log)
        spent = [c.attributes.get("meshloop.usage.cost_usd") for c in segments]
        if result.cost_usd is not None:
            assert sum(spent) == pytest.approx(result.cost_usd, rel=1e-12, abs=1e-15)
            reserved = sum(c.attributes["meshloop.usage.reserved_usd"] for c in segments)
            assert reserved == pytest.approx(reserved_usd, rel=1e-12, abs=1e-15)
        else:
            assert spent[-1] is None


# ---------------------------------------------------------------------------------------------
# 3. Content: off unless asked for, and bounded when it is
# ---------------------------------------------------------------------------------------------


def test_no_content_is_recorded_unless_asked_for():
    """By default no span or event carries a prompt, a reply, a tool's arguments or result, or an error text: they may hold personal data."""
    for op in fold(golden()):
        assert not CONTENT_KEYS & set(op.attributes), op
        assert getattr(op, "description", None) is None


def test_asked_for_content_follows_the_genai_message_shapes():
    """With capture_content=True a model call records what was sent (system prompt apart) and what came back, in the GenAI JSON shapes; tool arguments stay the exact text the model wrote."""
    chat = next(op for op in fold(golden(), CONTENT_ON) if isinstance(op, _Leaf))
    assert json.loads(chat.attributes["gen_ai.system_instructions"]) == [
        {"type": "text", "content": "You handle refunds for a small shop."}
    ]
    assert json.loads(chat.attributes["gen_ai.input.messages"]) == [
        {"role": "user", "parts": [{"type": "text", "content": QUESTION}]}
    ]
    (output,) = json.loads(chat.attributes["gen_ai.output.messages"])
    assert output["role"] == "assistant" and output["finish_reason"] == "tool_calls"
    assert output["parts"] == [
        {"type": "text", "content": "Let me check the order."},
        {"type": "tool_call", "id": "call_1", "name": "lookup_order", "arguments": '{"order": 7}'},
        {
            "type": "tool_call",
            "id": "call_2",
            "name": "refund",
            "arguments": '{"order": 7, "amount_usd": 25}',
        },
    ]
    assert "meshloop.content.truncated" not in chat.attributes


@pytest.mark.parametrize("limit", [128, 300, 1000, 5000])
def test_every_content_attribute_fits_its_limit_and_the_messages_stay_json(limit: int):
    """Huge prompts and tool outputs are cut to max_content_chars characters, the message attributes still parse as JSON, and the span says it was cut."""
    huge = "x" * 50_000
    log = records(
        RunStarted(run_id="r1", input=huge, model=MODEL, fingerprint="f", nonce="n", system=huge),
        replied(1, C1, text=huge),
        tool_finished(C1, output=huge),
        replied(2, text=huge),
        RunFinished(stop_reason="answer", answer=huge),
    )
    for op in fold(log, _Settings(True, limit, None, None)):
        for key in CONTENT_KEYS & set(op.attributes):
            value = op.attributes[key]
            assert len(value) <= limit, (key, len(value))
            if key not in ("gen_ai.tool.call.arguments", "gen_ai.tool.call.result"):
                json.loads(value)
        if CONTENT_KEYS & set(op.attributes):
            assert op.attributes.get("meshloop.content.truncated") is True


def test_tool_arguments_and_results_are_plain_text_cut_with_a_note():
    """The message attributes are JSON, but a tool's arguments and result are the exact text the model wrote or the tool returned. A cut one is the start of that text and a note of its full length, exactly at the limit, so it is no longer JSON even when the text was."""
    arguments = json.dumps({"note": "z" * 5000})
    big = ToolCall(id="c1", name="lookup_order", arguments=arguments)
    result = "w" * 5000
    log = records(started(), replied(1, big), tool_finished(big, output=result))
    (span,) = [op for op in fold(log, _Settings(True, 200, None, None)) if isinstance(op, _Leaf)][
        1:
    ]
    for key, text in (
        ("gen_ai.tool.call.arguments", arguments),
        ("gen_ai.tool.call.result", result),
    ):
        value = span.attributes[key]
        note = f"...[{len(text)} characters, cut]"
        assert len(value) == 200 and value.endswith(note)
        assert text.startswith(value.removesuffix(note))
    assert span.attributes["meshloop.content.truncated"] is True


def test_a_bounded_list_keeps_the_newest_items_whole():
    """When a conversation is too long, the oldest messages go first: the newest ones are what this call added, and the older ones are in earlier spans. A list that fits is the plain JSON array."""
    items = [
        {"role": "user", "parts": [{"type": "text", "content": str(i) * 40}]} for i in range(10)
    ]
    text, cut = _json_newest(reversed(items), 200)
    kept = json.loads(text)
    assert cut and kept == items[-len(kept) :] and len(text) <= 200
    whole = json.dumps(items, separators=(",", ":"), ensure_ascii=False)
    assert _json_newest(reversed(items), len(whole)) == (whole, False)


def test_a_long_conversation_is_read_only_as_far_as_the_limit():
    """Content costs what fits in the limit, not the whole conversation: items are read newest first, and reading stops at the first that does not fit."""
    read = 0

    def conversation():
        nonlocal read
        for _ in range(10_000):
            read += 1
            yield {"role": "user", "parts": [{"type": "text", "content": "x" * 100}]}

    text, cut = _json_newest(conversation(), 1000)
    assert cut and len(json.loads(text)) == read - 1 and read < 10


def test_a_huge_old_message_is_left_out_without_being_encoded(monkeypatch):
    """One 2,000,000-character tool result early in a run is too long by its length alone, so the later model calls leave it out of their input without encoding it to find out (and the call right after it cuts it before encoding). Content costs what fits in the limit, not the size of the largest message."""
    encoded: list[int] = []
    real_dump = otel._dump

    def counting_dump(value: Any) -> str:
        text = real_dump(value)
        encoded.append(len(text))
        return text

    monkeypatch.setattr(otel, "_dump", counting_dump)
    events: list[Any] = [started(), replied(1, C1), tool_finished(C1, output="y" * 2_000_000)]
    for turn in range(2, 12):
        later = ToolCall(id=f"k{turn}", name="lookup_order", arguments="{}")
        events += [replied(turn, later), tool_finished(later, turn=turn, output="small")]
    events += [replied(12, text="done"), RunFinished(stop_reason="answer", answer="done")]
    fold(records(*events, step=1.0), CONTENT_ON)
    assert encoded and max(encoded) < 2 * DEFAULT_MAX_CONTENT_CHARS


def test_the_system_prompt_is_encoded_once_per_run(monkeypatch):
    """A run's system prompt cannot change, so its attribute is made once, however many model calls the run makes."""
    system = "Refunds need a reason and an order number. " * 20
    encodings = 0
    real_dump = otel._dump

    def counting_dump(value: Any) -> str:
        nonlocal encodings
        text = real_dump(value)
        encodings += system[:40] in text
        return text

    monkeypatch.setattr(otel, "_dump", counting_dump)

    def run_with(turns: int) -> int:
        nonlocal encodings
        encodings = 0
        first = RunStarted(
            run_id="r1", input=QUESTION, model=MODEL, fingerprint="f", nonce="n", system=system
        )
        events: list[Any] = [first]
        for turn in range(1, turns + 1):
            asked = ToolCall(id=f"k{turn}", name="lookup_order", arguments="{}")
            events += [replied(turn, asked), tool_finished(asked, turn=turn)]
        events += [replied(turns + 1, text="done"), RunFinished(stop_reason="answer", answer="d")]
        fold(records(*events), CONTENT_ON)
        return encodings

    assert run_with(1) == run_with(8) == 1


def test_the_messages_a_chat_span_shows_are_the_ones_the_model_was_sent():
    """The trace builds a call's messages newest first, as far as the limit reads; at every point of the golden log they are exactly what RunState.messages() gives the model."""
    state = RunState()
    for record in golden():
        sent = [_message(m) for m in state.messages()]
        assert list(_sent_newest_first(state))[::-1] == sent
        state.apply(record.event)


def test_a_bounded_list_never_exceeds_its_limit():
    """For every limit, the result is valid JSON within the limit, or None when not even the bare shape of the last item fits."""
    items = [
        {
            "role": "assistant",
            "parts": [{"type": "tool_call", "id": "c", "name": "n", "arguments": "a" * n}],
        }
        for n in (0, 5, 50, 500)
    ]
    for limit in range(0, 700, 7):
        text, _ = _json_newest(reversed(items), limit)
        assert text is None or (len(text) <= limit and isinstance(json.loads(text), list))


def test_cutting_never_grows_as_the_limit_grows():
    """The cut length rises with the cap and never passes it, so a search for the longest fit is sound. That holds for text that must be escaped to be encodable too."""
    for text in ("y" * 100, "y\udc80" * 50):
        lengths = [len(_cut(text, cap)[0]) for cap in range(0, 400)]
        assert lengths == sorted(lengths) and all(n <= cap for cap, n in enumerate(lengths))


def test_text_that_cannot_be_encoded_is_escaped():
    """A lone surrogate in a hand-made log cannot crash an exporter: every recorded string is encodable."""
    log = records(
        RunStarted(run_id="r1", input="bad \udc80", model=MODEL, fingerprint="f", nonce="n"),
        RunFinished(stop_reason="answer", answer="also \udc81"),
    )
    for op in fold(log, CONTENT_ON):
        for value in op.attributes.values():
            if isinstance(value, str):
                value.encode("utf-8")


# ---------------------------------------------------------------------------------------------
# OpenTelemetry SDK fixtures (every test below needs the SDK)
# ---------------------------------------------------------------------------------------------


@dataclass
class Sink:
    """One OpenTelemetry SDK setup: a tracer provider and a meter provider, kept in memory."""

    provider: Any
    exporter: Any
    meters: Any
    reader: Any

    def spans(self) -> list[Any]:
        return list(self.exporter.get_finished_spans())

    def points(self, name: str) -> list[Any]:
        data = self.reader.get_metrics_data()
        if data is None:
            return []
        return [
            point
            for resource in data.resource_metrics
            for scope in resource.scope_metrics
            for metric in scope.metrics
            if metric.name == name
            for point in metric.data.data_points
        ]

    def hook(self, **settings: Any) -> OpenTelemetryHooks:
        return OpenTelemetryHooks(
            tracer_provider=self.provider, meter_provider=self.meters, **settings
        )


@pytest.fixture
def no_pause_record(monkeypatch):
    """The agent writes no run_paused: what a log from before that record holds, and what a process leaves that is stopped just before it."""

    async def nothing(self, kind, turn, calls):
        return None

    monkeypatch.setattr("meshloop.agent._Run.pause", nothing)


@pytest.fixture
def sinks():
    """Makes independent SDK setups: one for live spans, one for an export, and so on."""
    pytest.importorskip("opentelemetry.sdk")
    from opentelemetry.sdk.metrics import MeterProvider
    from opentelemetry.sdk.metrics.export import InMemoryMetricReader
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

    made: list[Sink] = []

    def make() -> Sink:
        exporter = InMemorySpanExporter()
        provider = TracerProvider(shutdown_on_exit=False)
        provider.add_span_processor(SimpleSpanProcessor(exporter))
        reader = InMemoryMetricReader()
        meters = MeterProvider(metric_readers=[reader], shutdown_on_exit=False)
        made.append(Sink(provider, exporter, meters, reader))
        return made[-1]

    yield make
    for sink in made:
        sink.provider.shutdown()
        sink.meters.shutdown()


def shape(spans: list[Any]) -> list[dict[str, Any]]:
    """Spans as plain data, comparable across exporters, ids included: they come from the log.
    A parent is named by its position in a stable order; the run's own context by its ids."""
    order = sorted(
        spans,
        key=lambda s: (s.start_time, s.end_time, s.name, repr(sorted(s.attributes.items()))),
    )
    position = {s.context.span_id: i for i, s in enumerate(order)}
    out = []
    for s in order:
        parent = s.parent
        if parent is None:
            link: Any = None
        elif parent.span_id in position:
            link = ("span", position[parent.span_id])
        else:
            link = (
                "context",
                f"{parent.trace_id:032x}",
                f"{parent.span_id:016x}",
                parent.is_remote,
            )
        scope = s.instrumentation_scope
        out.append(
            {
                "name": s.name,
                "id": f"{s.context.span_id:016x}",
                "kind": s.kind.name,
                "trace": f"{s.context.trace_id:032x}",
                "sampled": s.context.trace_flags.sampled,
                "parent": link,
                "start": s.start_time,
                "end": s.end_time,
                "attributes": dict(s.attributes),
                "events": [(e.name, e.timestamp, dict(e.attributes)) for e in s.events],
                "status": (s.status.status_code.name, s.status.description),
                "links": [(k.context.trace_id, k.context.span_id) for k in s.links],
                "scope": (scope.name, scope.version, scope.schema_url),
            }
        )
    return out


def children(spans: list[Any]) -> list[dict[str, Any]]:
    """The model and tool spans, as ``shape`` gives them but without their parents (whose
    position moves when a segment was sent twice)."""
    return [
        {key: value for key, value in item.items() if key != "parent"}
        for item in shape([s for s in spans if not s.name.startswith("invoke_agent")])
    ]


def roots(spans: list[Any]) -> list[Any]:
    return sorted(
        (s for s in spans if s.name.startswith("invoke_agent")), key=lambda s: s.start_time
    )


def run_spans(spans: list[Any]) -> list[Any]:
    """The spans sent with no parent: the trace's roots. A run's trace has exactly one."""
    return [s for s in spans if s.parent is None]


def received(spans: list[Any]) -> list[Any]:
    """The spans as a backend that keeps the last copy of each id holds them. Two copies of a span must be equal, unless the first is a segment that said it was still in progress: then the later one replaces it. A model or tool call must arrive once: its cost would count twice where copies are kept."""
    kept: dict[tuple[int, int], Any] = {}
    for span in spans:
        key = (span.context.trace_id, span.context.span_id)
        if key in kept:
            assert span.name.startswith(("run", "invoke_agent")), "a call was sent twice"
            unfinished = kept[key].attributes.get("meshloop.run.in_progress")
            assert unfinished or shape([kept[key]]) == shape([span])
        kept[key] = span
    return list(kept.values())


def named(spans: list[Any], name: str) -> list[Any]:
    return [s for s in spans if s.name == name]


def of_run(spans: list[Any], run_id: str) -> list[Any]:
    return [s for s in spans if s.attributes["meshloop.run.id"] == run_id]


def warnings_from_otel(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [
        r.getMessage()
        for r in caplog.records
        if r.name == "meshloop.otel" and r.levelno >= logging.WARNING
    ]


def trace_ids(spans: list[Any]) -> set[str]:
    return {f"{s.context.trace_id:032x}" for s in spans}


# ---------------------------------------------------------------------------------------------
# 4. Live and after the fact: the same spans (the headline proof)
# ---------------------------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.proof(HEADLINE)
async def test_an_exported_log_gives_the_same_spans_as_the_live_hook_across_processes(
    sinks, tmp_path, caplog
):
    """A run pauses for an approval in one process and is resumed by a new process that shares only the journal folder. The spans both live hooks emitted equal, field for field, the spans an export of the stored log gives: names, kinds, parents, times, attributes, events, statuses, and one trace id derived from the run."""
    live, after = sinks(), sinks()
    script = refund_script()
    first_journal = JsonlJournal(tmp_path)
    first = refund_agent(script, first_journal, live.hook(journal=first_journal))
    async with asyncio.timeout(TIMEOUT_S):
        paused = await first.arun(QUESTION, run_id="order-7")
    # A new process: new journal and hook objects over the same folder, nothing in memory.
    later_journal = JsonlJournal(tmp_path)
    later = refund_agent(script, later_journal, live.hook(journal=later_journal))
    async with asyncio.timeout(TIMEOUT_S):
        done = await later.arun(run_id="order-7", approvals={"c2": True})
        log = await later_journal.load("order-7")
    trace_id = export_run(log, tracer_provider=after.provider)

    assert paused.stop_reason is StopReason.NEEDS_APPROVAL and done.ok
    # The second process cannot know that the first one's spans arrived, so it sends the run
    # span and the first segment again: equal copies, under the same ids.
    assert len(live.spans()) == len(after.spans()) + 2
    assert shape(received(live.spans())) == shape(after.spans())
    assert trace_id == run_trace_id("order-7", log[0].event.nonce)
    assert trace_ids(live.spans()) == {trace_id}
    assert [s.name for s in roots(after.spans())] == ["invoke_agent", "invoke_agent"]
    assert len(after.spans()) == 7  # the run span, 2 segments, 2 model calls, 2 tool calls
    (run,) = run_spans(received(live.spans()))
    assert all(s.parent.span_id == run.context.span_id for s in roots(live.spans()))
    assert warnings_from_otel(caplog) == []


@pytest.mark.asyncio
@pytest.mark.proof(HEADLINE)
async def test_a_run_that_comes_back_after_another_process_drove_it_gives_the_export_spans(
    sinks, tmp_path, caplog, no_pause_record
):
    """Process A pauses on a refund asked for before a lookup, and writes no run_paused, so A's hook cannot yet tell that the pause is complete and keeps the segment open. Process B resumes the run, which pauses again. When the run comes back to A, A's hook finds that the log went on without it: it ends its open segment at the time of the last record it saw, with the pause's reason, and reads the rest from the journal. Together the two hooks emit the export's spans, each segment that the other process may have lost in equal copies, and nothing is warned."""
    live, after = sinks(), sinks()
    script = FakeLLM(
        calls(
            call("refund", {"order": 7, "amount_usd": 25}, id="c2"),
            call("lookup_order", {"order": 7}, id="c1"),
            usage=TURN_1,
        ),
        calls(call("refund", {"order": 8, "amount_usd": 5}, id="c3"), usage=TURN_1),
        reply(ANSWER, usage=TURN_2),
    )
    journal_a, journal_b = JsonlJournal(tmp_path), JsonlJournal(tmp_path)
    hook_a, hook_b = live.hook(journal=journal_a), live.hook(journal=journal_b)
    agent_a = refund_agent(script, journal_a, hook_a)
    agent_b = refund_agent(script, journal_b, hook_b)
    with caplog.at_level(logging.INFO, logger="meshloop.otel"):
        async with asyncio.timeout(TIMEOUT_S):
            first = await agent_a.arun(QUESTION, run_id="r")
            assert roots(live.spans()) == [] and "r" in hook_a._runs  # the pause may still grow
            second = await agent_b.arun(run_id="r", approvals={"c2": True})
            done = await agent_a.arun(run_id="r", approvals={"c3": True})
            log = await journal_a.load("r")
    export_run(log, tracer_provider=after.provider)
    assert first.paused and second.paused and done.ok
    assert shape(received(live.spans())) == shape(after.spans())
    assert [r.attributes["meshloop.run.stop_reason"] for r in roots(received(live.spans()))] == [
        "needs_approval",
        "needs_approval",
        "answer",
    ]
    assert warnings_from_otel(caplog) == []
    assert hook_a._runs == {} and hook_b._runs == {}


@pytest.mark.asyncio
@pytest.mark.proof(HEADLINE)
@pytest.mark.parametrize("refund_first", [True, False], ids=["refund first", "refund last"])
async def test_a_pause_resumed_in_the_same_process_gives_the_same_spans_too(sinks, refund_first):
    """Without journal= the hook keeps a paused run in memory. With the refund asked for last, the request ends the segment. Asked for first, the call after it might need approval too, and run_paused says that it does not. Either way the segment is sent while the run waits, it ends at the request, and the spans equal the export's."""
    live, after = sinks(), sinks()
    refund_call = call("refund", {"order": 7, "amount_usd": 25}, id="c2")
    lookup_call = call("lookup_order", {"order": 7}, id="c1")
    asked = (refund_call, lookup_call) if refund_first else (lookup_call, refund_call)
    script = FakeLLM(calls(*asked, usage=TURN_1), reply(ANSWER, usage=TURN_2))
    journal = MemoryJournal()
    agent = refund_agent(script, journal, live.hook())
    async with asyncio.timeout(TIMEOUT_S):
        paused = await agent.arun(QUESTION, run_id="r1")
        (waiting,) = roots(live.spans())
        done = await agent.arun(run_id="r1", approvals={"c2": True})
        log = await journal.load("r1")
        export_run(log, tracer_provider=after.provider)
    (request,) = (r for r in log if isinstance(r.event, ApprovalRequested))
    assert waiting.end_time == ns(request.at)
    assert paused.paused and done.ok
    assert shape(live.spans()) == shape(after.spans())
    assert [r.attributes["meshloop.run.stop_reason"] for r in roots(live.spans())] == [
        "needs_approval",
        "answer",
    ]


@pytest.mark.asyncio
@pytest.mark.proof(HEADLINE)
async def test_close_ends_an_open_pause_as_the_export_of_that_log_does(sinks, no_pause_record):
    """A process that stops while a pause is open, before run_paused is written, calls close(): the segment it ends is exactly the one an export of the log so far gives."""
    live, after = sinks(), sinks()
    script = FakeLLM(
        calls(
            call("refund", {"order": 7, "amount_usd": 25}, id="c2"),
            call("lookup_order", {"order": 7}, id="c1"),
        )
    )
    journal = MemoryJournal()
    hook = live.hook()
    async with asyncio.timeout(TIMEOUT_S):
        await refund_agent(script, journal, hook).arun(QUESTION, run_id="r1")
        hook.close()
        export_run(await journal.load("r1"), tracer_provider=after.provider)
    assert shape(live.spans()) == shape(after.spans())
    assert roots(live.spans())[0].attributes["meshloop.run.stop_reason"] == "needs_approval"


def partial_decisions_script() -> FakeLLM:
    """Turn 1 asks for two refunds, so a person is asked about both; turn 2 answers."""
    return FakeLLM(
        calls(
            call("refund", {"order": 7, "amount_usd": 25}, id="c2"),
            call("refund", {"order": 8, "amount_usd": 10}, id="c3"),
        ),
        reply(ANSWER),
    )


def root_summary(spans: list[Any]) -> list[tuple[Any, Any, Any]]:
    return [
        (
            r.attributes["meshloop.run.segment"],
            r.attributes.get("meshloop.run.in_progress"),
            r.attributes.get("meshloop.run.stop_reason"),
        )
        for r in roots(spans)
    ]


@pytest.mark.asyncio
async def test_a_resume_that_decides_only_some_calls_ends_its_segment_when_it_pauses(
    sinks, tmp_path
):
    """O-5: a resume that decides one of two requested refunds pauses again, and run_paused ends its segment there, so the wait for the second answer is in no segment. In one process and in three, what a backend keeps and what an export sends agree."""
    for one_process in (True, False):
        live, after = sinks(), sinks()
        script = partial_decisions_script()
        folder = tmp_path / str(one_process)
        journal = JsonlJournal(folder)
        hook = live.hook(journal=journal)
        async with asyncio.timeout(TIMEOUT_S):
            await refund_agent(script, journal, hook).arun(QUESTION, run_id="r1")
            for decision in ({"c2": True}, {"c3": False}):
                if not one_process:
                    hook.close()
                    journal = JsonlJournal(folder)
                    hook = live.hook(journal=journal)
                done = await refund_agent(script, journal, hook).arun(
                    run_id="r1", approvals=decision
                )
            log = await journal.load("r1")
        export_run(log, tracer_provider=after.provider)
        kept = received(live.spans())
        assert done.ok and shape(kept) == shape(after.spans())
        assert root_summary(kept) == [
            (1, None, "needs_approval"),
            (2, None, "needs_approval"),
            (3, None, "answer"),
        ]
        paused_again = [r for r in log if isinstance(r.event, RunPaused)][1]
        assert roots(kept)[1].end_time == ns(paused_again.at)


@pytest.mark.asyncio
async def test_run_paused_costs_the_hook_no_read_of_the_journal(sinks):
    """With journal= the hook lets go of a run at a pause's last request. The run_paused that follows holds nothing it needs, so it does not read the log back for it: only the resume does."""

    live, journal = sinks(), MemoryJournal()

    class ReadByTheHook(MemoryJournal):
        loads = 0

        async def load(self, run_id):
            self.loads += 1
            return await journal.load(run_id)

    read_by_hook = ReadByTheHook()
    agent = refund_agent(refund_script(), journal, live.hook(journal=read_by_hook))
    async with asyncio.timeout(TIMEOUT_S):
        assert (await agent.arun(QUESTION, run_id="r1")).paused
        assert read_by_hook.loads == 0
        assert (await agent.arun(run_id="r1", approvals={"c2": True})).ok
    assert read_by_hook.loads == 1
    assert [stop for _, _, stop in root_summary(live.spans())] == ["needs_approval", "answer"]


@pytest.mark.asyncio
async def test_a_pause_written_down_by_the_next_process_is_no_work_of_its_own(
    sinks, tmp_path, monkeypatch
):
    """A process is killed between a pause's request and run_paused, and the next one, which only asks how the run is, writes that record. It did no work, so it adds no segment of its own. It sends the run span and the first process's segment again, since both may have died with that process."""
    script = FakeLLM(
        calls(
            call("refund", {"order": 7, "amount_usd": 25}, id="c2"),
            call("lookup_order", {"order": 7}, id="c1"),
        ),
        reply(ANSWER),
    )
    first, live = JsonlJournal(tmp_path), sinks()
    async with asyncio.timeout(TIMEOUT_S):
        with monkeypatch.context() as patch:

            async def killed(self, kind, turn, calls):
                raise RuntimeError("killed")

            patch.setattr("meshloop.agent._Run.pause", killed)
            with pytest.raises(RuntimeError, match="killed"):
                await refund_agent(script, first).arun(QUESTION, run_id="r1")
        second = JsonlJournal(tmp_path)
        agent = refund_agent(script, second, live.hook(journal=second))
        assert (await agent.arun(run_id="r1")).paused
        assert isinstance((await second.load("r1"))[-1].event, RunPaused)
        assert root_summary(live.spans()) == [(1, None, "needs_approval")]
        assert len(run_spans(live.spans())) == 1
        assert (await agent.arun(run_id="r1", approvals={"c2": True})).ok
    assert root_summary(live.spans()) == [(1, None, "needs_approval"), (2, None, "answer")]
    assert len(run_spans(live.spans())) == 1


@pytest.mark.asyncio
async def test_without_run_paused_a_resume_that_decides_some_calls_keeps_its_segment_open(
    sinks, no_pause_record
):
    """A known limit of older logs, pinned: a resume that decides one of two requested refunds pauses again without writing a record, so the log cannot show that pause. Its segment stays open until the next resume and ends with the run. In one process, live and export still agree."""
    live, after = sinks(), sinks()
    journal = MemoryJournal()
    agent = refund_agent(partial_decisions_script(), journal, live.hook())
    async with asyncio.timeout(TIMEOUT_S):
        await agent.arun(QUESTION, run_id="r1")
        again = await agent.arun(run_id="r1", approvals={"c2": True})
        done = await agent.arun(run_id="r1", approvals={"c3": False})
        export_run(await journal.load("r1"), tracer_provider=after.provider)
    assert again.stop_reason is StopReason.NEEDS_APPROVAL and done.ok
    assert shape(live.spans()) == shape(after.spans())
    first, second = roots(live.spans())
    assert [e.name for e in first.events] == ["meshloop.approval.requested"] * 2
    assert [e.name for e in second.events] == ["meshloop.approval.decided"] * 2
    assert [r.attributes["meshloop.run.stop_reason"] for r in (first, second)] == [
        "needs_approval",
        "answer",  # the second pause is inside this segment: the log has no record of it
    ]


@pytest.mark.asyncio
async def test_without_run_paused_such_a_resume_splits_its_segment_across_processes(
    sinks, tmp_path, no_pause_record
):
    """The same limit across three processes, each calling close() as it stops. The process that paused again ends its open segment at its last record, with no stop reason (the log shows none), and says that it was still in progress. The next process sends that segment whole, the wait included, under the same id: a backend that keeps the last copy holds the export."""
    live, after = sinks(), sinks()
    script = partial_decisions_script()
    results = []
    async with asyncio.timeout(TIMEOUT_S):
        for inputs in (
            {"input": QUESTION},
            {"approvals": {"c2": True}},
            {"approvals": {"c3": False}},
        ):
            journal = JsonlJournal(tmp_path)  # a new process: new objects, the same folder
            hook = live.hook(journal=journal)
            results.append(await refund_agent(script, journal, hook).arun(run_id="r1", **inputs))
            hook.close()
        log = await journal.load("r1")
    export_run(log, tracer_provider=after.provider)
    assert [r.stop_reason for r in results] == [
        StopReason.NEEDS_APPROVAL,
        StopReason.NEEDS_APPROVAL,
        StopReason.ANSWER,
    ]
    assert shape(received(live.spans())) == shape(after.spans())
    first, again, once_more, cut, whole = root_summary(live.spans())
    assert first == again == once_more == (1, None, "needs_approval")
    assert cut == (2, True, None)  # sent at close(): its pause left no record
    assert whole == (2, None, "answer")
    assert root_summary(after.spans()) == [(1, None, "needs_approval"), (2, None, "answer")]


@pytest.mark.asyncio
@pytest.mark.parametrize("with_journal", [False, True], ids=["no journal", "journal"])
async def test_a_record_delivered_twice_is_traced_once(sinks, caplog, with_journal):
    """The same hook given twice to one agent (hooks=[h] and on_event=h.on_event) gets every record twice. A record it already handled is a repeat, including the last one, after the run paused or finished and the hook let go of it: the spans equal the export's, with no warning."""
    live, after = sinks(), sinks()
    journal = MemoryJournal()
    hook = live.hook(journal=journal) if with_journal else live.hook()
    agent = refund_agent(refund_script(), journal, hook, on_event=hook.on_event)
    with caplog.at_level(logging.WARNING, logger="meshloop.otel"):
        async with asyncio.timeout(TIMEOUT_S):
            paused = await agent.arun(QUESTION, run_id="r1")
            done = await agent.arun(run_id="r1", approvals={"c2": True})
            log = await journal.load("r1")
    export_run(log, tracer_provider=after.provider)
    assert paused.paused and done.ok
    assert shape(live.spans()) == shape(after.spans())
    assert warnings_from_otel(caplog) == [] and hook._runs == {}


class StopsAfterStoring:
    """The agent's journal: the first tool result is stored, then the run is stopped (Crash)
    before the agent can show that record to any hook, as a signal landing right after the
    write would. ``Hooks.on_event`` is at most once: such a record reaches no hook."""

    def __init__(self, store: MemoryJournal) -> None:
        self.store, self.stopped = store, False

    async def load(self, run_id):
        return await self.store.load(run_id)

    async def append(self, run_id, record):
        await self.store.append(run_id, record)
        if isinstance(record.event, ToolFinished) and not self.stopped:
            self.stopped = True
            raise Crash()


@pytest.mark.asyncio
async def test_an_earlier_hook_that_raises_keeps_no_record_from_this_one(sinks, caplog):
    """An audit hook placed before this one fails on a tool result. The agent still shows that record to every other observer before it raises, and the caller retries. So this hook saw every record: its spans equal the export's, one segment, nothing warned."""
    live, after = sinks(), sinks()
    journal = MemoryJournal()
    script = FakeLLM(
        calls(call("lookup_order", {"order": 7}, id="c1"), usage=TURN_1), reply(ANSWER)
    )
    agent = refund_agent(script, journal, FailsOnce(), live.hook(journal=journal))
    with caplog.at_level(logging.WARNING, logger="meshloop.otel"):
        async with asyncio.timeout(TIMEOUT_S):
            with pytest.raises(ConnectionError):
                await agent.arun(QUESTION, run_id="r1")
            done = await agent.arun(run_id="r1")  # the caller retries
            log = await journal.load("r1")
    export_run(log, tracer_provider=after.provider)
    assert done.ok and warnings_from_otel(caplog) == []
    assert shape(live.spans()) == shape(after.spans())
    assert len(roots(live.spans())) == 1


@pytest.mark.asyncio
async def test_a_record_stored_but_shown_to_no_hook_costs_only_its_own_span(sinks, caplog):
    """The run stops between storing a tool result and showing it to the hooks, and the caller resumes it in the same process. At the next record the hook sees the gap: it ends its open segment at the last record it saw and reads the rest from journal=. Only the result that never reached it has no span: another process may have sent it, and its cost must not count twice. The segment is sent again whole, under the same id. Every span matches the export, and nothing is warned."""
    live, after = sinks(), sinks()
    store = MemoryJournal()
    script = FakeLLM(
        calls(call("lookup_order", {"order": 7}, id="c1"), usage=TURN_1), reply(ANSWER)
    )
    agent = refund_agent(script, StopsAfterStoring(store), live.hook(journal=store))
    with caplog.at_level(logging.WARNING, logger="meshloop.otel"):
        async with asyncio.timeout(TIMEOUT_S):
            with pytest.raises(Crash):
                await agent.arun(QUESTION, run_id="r1")
            done = await agent.arun(run_id="r1")  # the caller resumes
            log = await store.load("r1")
    export_run(log, tracer_provider=after.provider)
    assert done.ok and warnings_from_otel(caplog) == []
    lost = named(after.spans(), "execute_tool lookup_order")
    assert len(lost) == 1
    assert shape(received(live.spans())) == shape([s for s in after.spans() if s not in lost])
    first = next(s for s in roots(live.spans()) if "meshloop.run.in_progress" in s.attributes)
    replied_at = next(r.at for r in log if isinstance(r.event, ModelResponded))
    assert first.end_time == ns(replied_at) and "meshloop.run.stop_reason" not in first.attributes
    assert first.attributes["gen_ai.usage.input_tokens"] == 900  # what it knew, not a bare end
    assert trace_ids(live.spans()) == {run_trace_id("r1", log[0].event.nonce)}


@pytest.mark.asyncio
async def test_a_write_that_lands_while_the_run_is_cancelled_still_reaches_the_hook(sinks, caplog):
    """The caller cancels the task while a tool result is being written. The write lands anyway, and the agent shows it to the hooks before it lets the cancellation through. A resume in the same process goes on from that record, so the hook saw every record: its spans equal the export's."""
    store = MemoryJournal()
    writing, gate = asyncio.Event(), asyncio.Event()

    class SlowWrites:
        """The agent's journal: the first tool result waits for the gate before it lands."""

        async def load(self, run_id):
            return await store.load(run_id)

        async def append(self, run_id, record):
            if isinstance(record.event, ToolFinished) and not gate.is_set():
                writing.set()
                await gate.wait()
            await store.append(run_id, record)

    journal = SlowWrites()
    live, after = sinks(), sinks()
    script = FakeLLM(calls(call("lookup_order", {"order": 7}, id="c1")), reply(ANSWER))
    agent = refund_agent(script, journal, live.hook(journal=journal))
    with caplog.at_level(logging.WARNING, logger="meshloop.otel"):
        async with asyncio.timeout(TIMEOUT_S):
            task = asyncio.create_task(agent.arun(QUESTION, run_id="r1"))
            await writing.wait()
            task.cancel()  # a request timeout, say
            for _ in range(5):  # the cancellation reaches the tool's task, which waits
                await asyncio.sleep(0)
            gate.set()  # the write lands anyway
            with pytest.raises(asyncio.CancelledError):
                await task
            done = await agent.arun(run_id="r1")
            log = await store.load("r1")
    export_run(log, tracer_provider=after.provider)
    assert done.ok and warnings_from_otel(caplog) == []
    landed = [r.event for r in log if isinstance(r.event, ToolFinished)]
    assert [e.call_id for e in landed] == ["c1"]  # it landed once, and the resume went on from it
    assert shape(live.spans()) == shape(after.spans())


@pytest.mark.asyncio
async def test_without_a_journal_a_gap_ends_the_open_segment_as_the_fold_knows_it(sinks, caplog):
    """The same record stored but shown to no hook, without journal=: the hook cannot read what it missed, so it ends its open segment as the fold knows it (at the last record it saw, with that stretch's usage), says so once, and records nothing more for the run."""
    live = sinks()
    store = MemoryJournal()
    script = FakeLLM(
        calls(call("lookup_order", {"order": 7}, id="c1"), usage=TURN_1), reply(ANSWER)
    )
    agent = refund_agent(script, StopsAfterStoring(store), live.hook())
    with caplog.at_level(logging.WARNING, logger="meshloop.otel"):
        async with asyncio.timeout(TIMEOUT_S):
            with pytest.raises(Crash):
                await agent.arun(QUESTION, run_id="r1")
            assert (await agent.arun(run_id="r1")).ok
            log = await store.load("r1")
    (root,) = roots(live.spans())
    replied_at = next(r.at for r in log if isinstance(r.event, ModelResponded))
    assert root.end_time == ns(replied_at)
    assert root.attributes["gen_ai.usage.input_tokens"] == 900
    assert sorted(s.name for s in live.spans()) == [
        "chat llama-3.3-70b-versatile",
        "invoke_agent",
        "run",
    ]
    warnings = warnings_from_otel(caplog)
    assert len(warnings) == 1 and "went on without this hook" in warnings[0]


@pytest.mark.asyncio
async def test_two_runs_with_one_id_in_one_hook_are_reported_not_mixed(sinks, caplog):
    """Two agents with journals of their own both run "order-7" through one hook, at the same time. The hook tells runs apart by id, so it cannot trace both: when the second run's start arrives, it ends the first run's open segment, warns once, and sends nothing more for that id, so no span lands in the other run's trace."""
    slow_lookup, inside, gate = gated_lookup()
    live = sinks()
    hook = live.hook()

    def agent() -> Agent:
        script = FakeLLM(calls(call("slow_lookup", {"order": 7}, id="s1")), reply(ANSWER))
        return refund_agent(script, MemoryJournal(), hook, tools=[slow_lookup])

    first, second = agent(), agent()
    with caplog.at_level(logging.WARNING, logger="meshloop.otel"):
        async with asyncio.timeout(TIMEOUT_S):
            one = asyncio.create_task(first.arun(QUESTION, run_id="order-7"))
            await inside.get()  # the first run works
            two = asyncio.create_task(second.arun(QUESTION, run_id="order-7"))
            await inside.get()  # and so does the second
            gate.set()
            assert (await one).ok and (await two).ok
            nonce = (await first.journal.load("order-7"))[0].event.nonce
    warnings = warnings_from_otel(caplog)
    assert len(warnings) == 1 and "two different runs with the id 'order-7'" in warnings[0]
    assert trace_ids(live.spans()) == {run_trace_id("order-7", nonce)}  # the first run's only
    assert sorted(s.name for s in live.spans()) == [
        "chat llama-3.3-70b-versatile",
        "invoke_agent",
        "run",
    ]
    assert hook._runs == {}


@pytest.mark.asyncio
async def test_a_run_that_takes_the_id_while_the_hook_reads_the_journal_is_a_conflict(
    sinks, caplog
):
    """The hook reads its journal to pick up a run resumed in this process, and meanwhile an agent with a journal of its own starts a run with the same id through the same hook. One run's records reach a hook one at a time, so a run that appears under the id during the read is another run: the hook warns once and traces that id no further, rather than let one run's records into the other's fold and trace."""
    store, elsewhere = MemoryJournal(), MemoryJournal()
    reading, gate = asyncio.Event(), asyncio.Event()

    class SlowStore:
        """The hook's view of the store: reading waits for the gate."""

        async def load(self, run_id):
            reading.set()
            await gate.wait()
            return await store.load(run_id)

        async def append(self, run_id, record):
            await store.append(run_id, record)

    live = sinks()
    hook = live.hook(journal=SlowStore())
    slow_lookup, inside, lookup_gate = gated_lookup()
    script = refund_script()
    other_script = FakeLLM(calls(call("slow_lookup", {"order": 7}, id="s1")), reply(ANSWER))
    with caplog.at_level(logging.WARNING, logger="meshloop.otel"):
        async with asyncio.timeout(TIMEOUT_S):
            await refund_agent(script, store).arun(QUESTION, run_id="r")  # paused, untraced
            resumed = refund_agent(script, store, hook).arun(run_id="r", approvals={"c2": True})
            resuming = asyncio.create_task(resumed)
            await reading.wait()  # the hook reads the store for the resumed run
            other = refund_agent(other_script, elsewhere, hook, tools=[slow_lookup])
            starting = asyncio.create_task(other.arun(QUESTION, run_id="r"))
            await inside.get()  # the other run started, and works
            gate.set()
            assert (await resuming).ok
            lookup_gate.set()
            assert (await starting).ok
            nonce = (await elsewhere.load("r"))[0].event.nonce
    (warning,) = warnings_from_otel(caplog)
    assert "two different runs with the id 'r'" in warning
    assert trace_ids(live.spans()) == {run_trace_id("r", nonce)}  # the other run's only
    assert sorted(s.name for s in live.spans()) == [
        "chat llama-3.3-70b-versatile",
        "invoke_agent",
        "run",
    ]
    assert hook._runs == {}


@pytest.mark.asyncio
async def test_the_golden_log_exports_to_one_trace_with_three_segments(sinks):
    """The version 1 golden log (written by hand, never edited) becomes one trace: three invoke_agent segments hanging from the run's context, which is remote and sampled, with the chat and tool spans under them. The run span is that context, sent: the trace's one root, with the run context's ids."""
    after = sinks()
    log = golden()
    trace_id = export_run(log, tracer_provider=after.provider, capture_content=True)
    spans = after.spans()
    assert trace_ids(spans) == {trace_id}
    assert trace_id == run_trace_id("golden-v1", log[0].event.nonce)
    segments = roots(spans)
    assert [s.attributes["meshloop.run.segment"] for s in segments] == [1, 2, 3]
    assert {(s.parent.span_id, s.parent.is_remote) for s in segments} == {
        (segments[0].parent.span_id, True)
    }
    (run,) = run_spans(spans)
    run_context = _run_ids("golden-v1", log[0].event.nonce)[1]
    assert run.context.span_id == segments[0].parent.span_id == run_context
    assert all(s.context.trace_flags.sampled for s in spans)
    by_id = {s.context.span_id: s for s in spans}
    for child in spans:
        if child not in segments and child is not run:
            assert by_id[child.parent.span_id] in segments
    events = [e.name for s in segments for e in s.events]
    assert events == [
        "meshloop.approval.requested",
        "meshloop.approval.decided",
        "meshloop.outcome.requested",
        "meshloop.outcome.reported",
    ]
    scope = spans[0].instrumentation_scope
    assert (scope.name, scope.version, scope.schema_url) == (
        "meshloop",
        meshloop.__version__,
        SCHEMA_URL,
    )


@pytest.mark.asyncio
@pytest.mark.proof(
    "every log the fix round can write exports without error: golden-v1 and golden-v1-shapes"
)
@pytest.mark.parametrize("path", GOLDENS, ids=lambda path: path.stem)
async def test_every_log_the_fix_round_can_write_exports_without_error(sinks, tmp_path, path):
    """Each frozen golden log (golden-v1, and the golden-v1-shapes logs that hold the other value of every optional and enum field) exports through the OpenTelemetry SDK, with content off and on: into one trace, the run's own; every chat and tool span under one of its segments; one chat span for each model call the log shows, and one event for each cancel request; and each segment ended, the last with the stop reason the SDK reports for the run."""
    log = await stored(path, tmp_path)
    result = await reported(path.stem, tmp_path)
    for capture in (False, True):
        after = sinks()
        trace_id = export_run(log, tracer_provider=after.provider, capture_content=capture)
        spans = after.spans()
        start = log[0].event
        assert trace_ids(spans) == {trace_id} == {run_trace_id(start.run_id, start.nonce)}
        segments = roots(spans)
        assert segments and all(s.end_time is not None for s in spans)
        by_id = {s.context.span_id: s for s in spans}
        for child in spans:
            if child not in segments and child.parent is not None:  # the run span has none
                assert by_id[child.parent.span_id] in segments, child.name
        assert sum(s.name.startswith("chat") for s in spans) == model_calls(log)
        cancels = [e for s in segments for e in s.events if e.name == "meshloop.cancel.requested"]
        assert len(cancels) == sum(isinstance(r.event, CancelRequested) for r in log)
        stop = segments[-1].attributes.get("meshloop.run.stop_reason")
        assert stop == (result.stop_reason.value if result.stop_reason is not None else None)


ROOT_CLAIM = (
    "every exported trace has exactly one root, the run span, and every other span hangs "
    "from it; the backend cost keys add up to what the run's model calls cost"
)
TOOL_COST_CLAIM = (
    "what a tool call spent is on its spans: each attempt has its own part, what stays reserved for it "
    "is marked, and what it reports after its last span has a span of its own; the backend cost keys "
    "hold none of it"
)
# The W3C Trace Context level 2 flag that says the trace id's right 7 bytes are random
# (TraceFlags.RANDOM_TRACE_ID from SDK 1.37; older SDKs never set it).
RANDOM_TRACE_ID_FLAG = 0x02


def ancestors(span: Any, by_id: dict[int, Any]) -> list[Any]:
    """The spans above ``span``, nearest first, as far as the sent spans reach."""
    chain = []
    while span.parent is not None and span.parent.span_id in by_id:
        span = by_id[span.parent.span_id]
        chain.append(span)
    return chain


@pytest.mark.asyncio
@pytest.mark.proof(ROOT_CLAIM)
@pytest.mark.parametrize("path", GOLDENS, ids=lambda path: path.stem)
async def test_every_trace_has_one_root_that_every_span_hangs_from(sinks, tmp_path, path):
    """Langfuse builds a trace from its root span, and LangSmith drops a span whose parent never arrives. So each frozen golden log exports with exactly one span that has no parent: the run span, zero-length at the run's start, with the run context's ids and langsmith.is_root, named for the run. Every other span reaches it through sent parents. The cost goes out under gen_ai.usage.cost and operation.cost on the generations (the chat spans) only, the spans Langfuse documents a cost for, each with its call's cost, reservations included. So either key summed over the trace is what the run's model calls cost, and a call whose cost the log cannot tell has neither. What tools reported that they spent is on their own spans, under meshloop's name: the two together are RunResult.cost_usd (ADR 0004)."""
    log = await stored(path, tmp_path)
    state = RunState.from_events([record.event for record in log])
    result = await reported(path.stem, tmp_path)
    after = sinks()
    export_run(log, tracer_provider=after.provider, agent_name="refunds")
    spans = after.spans()
    start = log[0].event
    (run,) = run_spans(spans)
    assert run.name == "run refunds" and run.attributes["langsmith.is_root"] is True
    assert run.start_time == run.end_time == roots(spans)[0].start_time  # where the run began
    assert (run.context.trace_id, run.context.span_id) == _run_ids(start.run_id, start.nonce)
    # The trace id is a hash of the run, not random bits, so no span of the trace may carry the
    # W3C "random trace id" flag; and the root says what its segments say, whoever sent them.
    assert {int(s.context.trace_flags) for s in spans} == {int(run.context.trace_flags)}
    assert not int(run.context.trace_flags) & RANDOM_TRACE_ID_FLAG
    assert run.attributes["meshloop.run.id"] == start.run_id
    assert run.attributes["gen_ai.agent.name"] == "refunds"
    by_id = {s.context.span_id: s for s in spans}
    for span in spans:
        if span is not run:
            assert ancestors(span, by_id)[-1] is run, span.name
    for key in ("gen_ai.usage.cost", "operation.cost"):
        costed = [s for s in spans if key in s.attributes]
        assert all(s.attributes["gen_ai.operation.name"] == "chat" for s in costed)
        if result.cost_usd is None and not state.tool_cost_unknown:
            assert len(costed) < model_calls(log)
        else:
            assert len(costed) == model_calls(log)
            total = sum(s.attributes[key] for s in costed)
            models = state.cost_usd - state.tool_cost_usd
            assert total == pytest.approx(models, rel=1e-12, abs=1e-15)
    assert spent_by_tools(spans) == pytest.approx(state.tool_cost_usd, rel=1e-12, abs=1e-15)


def spent_by_tools(spans: list[Any]) -> float:
    """What the tool spans say that tools spent."""
    tools = [s for s in spans if s.name.startswith("execute_tool")]
    return sum(tool.attributes.get("meshloop.usage.cost_usd", 0.0) for tool in tools)


@pytest.mark.asyncio
@pytest.mark.proof(TOOL_COST_CLAIM)
async def test_the_span_of_a_tool_says_what_it_spent_and_no_backend_key_does(sinks):
    """A run whose tools spend money: one pays for a search twice within a call, one runs another agent, one cannot say what it spent, one is free. Each amount is on the span of its call, under meshloop.usage.cost_usd, so a trace says which tool spent the money. The backends' keys stay on the model calls: their sum is what those cost, not the run's cost. The two together are the run's cost as far as it is known. The agent's own calls are in its own trace, where a backend counts them once."""

    @tool
    async def search(ctx: ToolContext) -> str:
        """Search twice."""
        ctx.report_cost(0.5)
        ctx.report_cost(1.5)
        return "found"

    @tool
    async def guess(ctx: ToolContext) -> str:
        """Spend something."""
        ctx.report_cost(None)
        return "maybe"

    @tool
    def free() -> str:
        """Cost nothing."""
        return "ok"

    live, journal = sinks(), MemoryJournal()
    options: dict[str, Any] = {
        "journal": journal, "hooks": [live.hook(journal=journal)], "max_output_tokens": 100,
        "prices": {"m": Price(input=100.0, output=200.0)},
    }  # fmt: skip
    child = Agent("m", provider=FakeLLM(reply("checked", usage=USED)), **options)
    asks = [call("search", id="c1"), call("ask", {"input": "x"}, id="c2"), call("free", id="c3")]
    script = FakeLLM(
        calls(*asks, usage=USED), calls(call("guess", id="c4"), usage=USED), reply("ok", usage=USED)
    )
    tools = [search, guess, free, child.as_tool("ask", "Ask.")]
    async with asyncio.timeout(TIMEOUT_S):
        assert (await Agent("m", provider=script, tools=tools, **options).arun("x", run_id="r1")).ok
    per_call = options["prices"]["m"].cost(USED)
    spans = of_run(live.spans(), "r1")
    spent = {
        s.attributes["gen_ai.tool.name"]: s.attributes.get("meshloop.usage.cost_usd")
        for s in spans
        if s.name.startswith("execute_tool")
    }
    assert spent == {"search": 2.0, "ask": pytest.approx(per_call), "free": None, "guess": None}
    unknown = [s.name for s in spans if "meshloop.tool.cost_unknown" in s.attributes]
    assert unknown == ["execute_tool guess"]
    state = RunState.from_events([record.event for record in await journal.load("r1")])
    for key in ("gen_ai.usage.cost", "operation.cost"):
        assert {s.name for s in live.spans() if key in s.attributes} == {"chat m"}
        models = sum(s.attributes.get(key, 0.0) for s in spans)
        assert models == pytest.approx(3 * per_call)
        assert models + spent_by_tools(spans) == pytest.approx(state.cost_usd)
        everything = sum(s.attributes.get(key, 0.0) for s in live.spans())
        assert everything == pytest.approx(4 * per_call)  # both traces: each call once


@pytest.mark.proof(TOOL_COST_CLAIM)
def test_what_a_cut_off_attempt_spent_is_on_the_span_of_that_attempt():
    """A paid call is cut off after it had spent $1, and made again for $2; the run it started reports a total that grows. Each span has what was spent since the call's last one, so the spans add up to what the run counts, and a total that is replaced is not counted twice. What comes after the call's result has a span of its own, which says so."""

    def spent(call: ToolCall, cost: float | None, child: str | None = None) -> ToolSpent:
        return ToolSpent(turn=1, call_id=call.id, cost_usd=cost, child_run_id=child)

    log = records(
        started(), replied(1, C1, C3),
        tool_started(C3), spent(C3, 1.0), tool_started(C3), tool_finished(C3, cost_usd=2.0),
        spent(C1, None, "kid"), spent(C1, 0.25, "kid"),
        tool_finished(C1, cost_usd=0.75, child_run_id="kid"),
        replied(2), spent(C1, 4.0), RunFinished(stop_reason=StopReason.ANSWER, answer="ok"),
    )  # fmt: skip
    for emit_from in (0, 5, 8):  # a process that takes the run over counts what came before
        trace = _Trace("r1", SETTINGS)
        ops = [op for r in log for op in trace.apply(r, emit=r.seq >= emit_from)]
        found = [o for o in ops if isinstance(o, _Leaf) and o.name.startswith("execute_tool")]
        assert [o.attributes["meshloop.usage.cost_usd"] for o in found] == {
            0: [1.0, 2.0, 0.75, 4.0], 5: [2.0, 0.75, 4.0], 8: [0.75, 4.0],
        }[emit_from]  # fmt: skip
        assert all("meshloop.tool.cost_unknown" not in o.attributes for o in found)
        late = [o for o in found if "meshloop.tool.late_cost" in o.attributes]
        assert late == found[-1:] and "error.type" not in late[0].attributes
        assert len({o.span_id for o in found}) == len(found)
        (segment,) = closes(ops)
        state = RunState.from_events([record.event for record in log])
        assert state.tool_cost_usd == 7.75
        assert segment.attributes["meshloop.usage.cost_usd"] == pytest.approx(state.cost_usd)


@pytest.mark.proof(TOOL_COST_CLAIM)
@pytest.mark.parametrize("error", [None, "exception"])
def test_a_call_asked_about_and_then_found_in_its_runs_log_is_one_attempt(sinks, error):
    """A call to another agent is cut off, a person is asked, and then that agent's run ends by itself. The call had its span, as cut off. Its result came as a second one with the same id, and a backend that keeps one span for each id showed $0.25 of the $0.75 that the tool had spent. Now the result is an event, and what was spent meanwhile has a span with an id of its own."""
    outcome = {"cost_usd": 0.75, "child_run_id": "kid", "error": error}
    log = records(
        started(), replied(1, C1), tool_started(C1),
        ToolSpent(turn=1, call_id=C1.id, cost_usd=0.5, child_run_id="kid"),
        OutcomeRequested(turn=1, call=C1), tool_finished(C1, **outcome),
        RunFinished(stop_reason=StopReason.ANSWER, answer="ok"),
    )  # fmt: skip
    after = sinks()
    export_run(log, tracer_provider=after.provider)
    spans = after.spans()
    assert len({span.context.span_id for span in spans}) == len(spans)
    tools = [s.attributes for s in spans if s.name.startswith("execute_tool")]
    assert [tool["meshloop.usage.cost_usd"] for tool in tools] == [0.5, 0.25]
    assert ["meshloop.tool.attempt" in tool for tool in tools] == [True, False]
    (found,) = [e for s in spans for e in s.events if e.name == "meshloop.outcome.found"]
    assert "meshloop.usage.cost_usd" not in found.attributes
    assert found.attributes.get("error.type") == error


def test_the_newer_fields_of_the_log_are_on_the_spans():
    """OB-X4: which part of the request broke the prompt cache, what each of two models that served a call used and cost, and what a tool's check said, its note only with content; that a failed call had already changed the outside world, and which earlier call one repeats that a summary had hidden."""
    parts = (
        ModelCost(model="opus", usage=Usage(input_tokens=5, output_tokens=1), cost_usd=0.5),
        ModelCost(model="sonnet", usage=None, cost_usd=None),
    )
    two = replied(1, C1, C3, C4).model_copy(
        update={"cache_safe": False, "prefix_break": "tools", "cost_by_model": parts}
    )
    checked = {"verdict": "still_unknown", "verdict_note": "the ledger is down"}
    log = records(
        started(), two, tool_started(C3), tool_finished(C3, **checked),
        tool_finished(C1, error="exception", partly_done=True),
        tool_finished(C4, error="blocked", repeats=C3.id),
    )  # fmt: skip
    for settings in (SETTINGS, CONTENT_ON):
        (chat,) = chats(fold(log, settings))
        assert chat.attributes["meshloop.prompt.break"] == "tools"
        first, second = json.loads(str(chat.attributes["meshloop.usage.by_model"]))
        assert first == {
            "gen_ai.response.model": "opus",
            "gen_ai.usage.input_tokens": 5,
            "gen_ai.usage.output_tokens": 1,
            "gen_ai.usage.cache_read.input_tokens": 0,
            "gen_ai.usage.cache_creation.input_tokens": 0,
            "meshloop.usage.cost_usd": 0.5,
        }
        assert second == {"gen_ai.response.model": "sonnet"}  # unknown is left out, never 0
        charge, lookup, again = [
            o for o in fold(log, settings) if isinstance(o, _Leaf) and "tool" in o.name
        ]
        assert charge.attributes["meshloop.tool.verdict"] == "still_unknown"
        note = charge.attributes.get("meshloop.tool.verdict_note")
        assert note == ("the ledger is down" if settings.capture_content else None)
        assert lookup.attributes["meshloop.tool.partly_done"] is True
        assert "meshloop.tool.partly_done" not in charge.attributes
        assert again.attributes["meshloop.tool.repeats"] == C3.id
        assert "meshloop.tool.repeats" not in charge.attributes


@pytest.mark.proof(ROOT_CLAIM)
def test_a_run_exported_inside_an_application_span_still_has_its_own_root(sinks):
    """An export (or a run) made while the application has a span of its own open: the run span is still a root of the run's own trace, never a child of the caller's span, and the caller's span keeps its own trace."""
    after = sinks()
    app = after.provider.get_tracer("app")
    with app.start_as_current_span("handle request") as outer:
        trace_id = export_run(golden(), tracer_provider=after.provider)
    (run,) = [s for s in after.spans() if s.name == "run"]
    assert run.parent is None and f"{run.context.trace_id:032x}" == trace_id
    assert outer.get_span_context().trace_id != run.context.trace_id


def test_a_span_a_processor_starts_inside_the_run_span_gets_ids_of_its_own(sinks):
    """The run span's ids are planted for that one span. A span processor that starts a span of its own on meshloop's tracer while the run span starts (from on_start, on the same thread) gets fresh ids, so it can never pass for the run span."""
    from opentelemetry.sdk.trace import SpanProcessor

    after = sinks()
    inner: list[Any] = []

    class StartsOne(SpanProcessor):
        def on_start(self, span: Any, parent_context: Any = None) -> None:
            if span.name == "run" and not inner:
                tracer = after.provider.get_tracer("meshloop", meshloop.__version__, SCHEMA_URL)
                inner.append(tracer.start_span("from a processor"))
                inner[0].end()

    after.provider.add_span_processor(StartsOne())
    export_run(golden(), tracer_provider=after.provider)
    (run,) = run_spans([s for s in after.spans() if s.name != "from a processor"])
    (made,) = named(after.spans(), "from a processor")
    assert made.context.span_id != run.context.span_id


@pytest.mark.parametrize("has_ids", [False, True], ids=["no id_generator", "one it ignores"])
def test_a_tracer_whose_ids_cannot_be_chosen_sends_no_run_span_and_no_second_trace(
    sinks, has_ids: bool
):
    """A tracer that is not the SDK's (here one that forwards to it) cannot give the run span the run context's ids, whether it has no id_generator or one it never draws from. Then no run span is sent, rather than one in a trace of its own: the segments hang from the run's context as before, and every span stays in the run's one trace."""
    from opentelemetry.sdk.trace.id_generator import RandomIdGenerator

    after = sinks()

    class Forwarding:
        def __init__(self, provider: Any) -> None:
            self.provider = provider

        def get_tracer(self, *args: Any, **kwargs: Any) -> Any:
            tracer = BrokenTracer(self.provider.get_tracer(*args, **kwargs), lambda name: False)
            if has_ids:
                tracer.id_generator = RandomIdGenerator()
            return tracer

    trace_id = export_run(golden(), tracer_provider=Forwarding(after.provider))
    spans = after.spans()
    assert run_spans(spans) == [] and trace_ids(spans) == {trace_id}
    assert [s.attributes["meshloop.run.segment"] for s in roots(spans)] == [1, 2, 3]


@pytest.mark.asyncio
async def test_a_hook_made_before_the_global_tracer_provider_is_set_still_sends_the_run_span(
    sinks, monkeypatch
):
    """The usual order in an application: the hook is made at import, with no tracer_provider, so it holds the global provider's ProxyTracer, and the SDK provider is set as the global one later. The run span is still sent, with the run context's ids, through the tracer the proxy now forwards to, and the segment hangs from it."""
    from opentelemetry import trace

    live = sinks()
    monkeypatch.setattr(trace, "_TRACER_PROVIDER", None)  # no global provider yet
    hook = OpenTelemetryHooks(meter_provider=live.meters)
    monkeypatch.setattr(trace, "_TRACER_PROVIDER", live.provider)  # the app sets it later
    journal = MemoryJournal()
    agent = refund_agent(FakeLLM(reply(ANSWER)), journal, hook)
    async with asyncio.timeout(TIMEOUT_S):
        assert (await agent.arun(QUESTION, run_id="r1")).ok
    nonce = (await journal.load("r1"))[0].event.nonce
    (run,) = run_spans(live.spans())
    assert (run.context.trace_id, run.context.span_id) == _run_ids("r1", nonce)
    (segment,) = roots(live.spans())
    assert segment.parent.span_id == run.context.span_id


def test_sampling_on_the_trace_id_keeps_or_drops_a_run_whole():
    """A tracer provider of the hook's own with TraceIdRatioBased(0.5) keeps about half of 60 runs, each with its run span and all its segments or nothing, and another provider makes the same choice: the trace id decides. remote_parent_sampled=TraceIdRatioBased(0.5) does the same. A known limit, pinned: a plain ParentBased(TraceIdRatioBased) keeps every segment, since the run's context is sampled, but samples the run span, which is a root, by the ratio, so about half the runs lose it."""
    pytest.importorskip("opentelemetry.sdk")
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
    from opentelemetry.sdk.trace.sampling import ParentBased, TraceIdRatioBased

    half = TraceIdRatioBased(0.5)

    def kept(sampler: Any) -> list[int]:
        """Spans sent for each of 60 runs."""
        exporter = InMemorySpanExporter()
        provider = TracerProvider(sampler=sampler, shutdown_on_exit=False)
        provider.add_span_processor(SimpleSpanProcessor(exporter))
        counts = []
        for i in range(60):
            log = golden_as(f"run-{i}", "n")
            exporter.clear()
            export_run(log, tracer_provider=provider)
            counts.append(len(exporter.get_finished_spans()))
        provider.shutdown()
        return counts

    own, remote = kept(half), kept(ParentBased(half, remote_parent_sampled=half))
    assert own == remote and set(own) == {0, 8} and 15 < own.count(8) < 45
    assert set(kept(ParentBased(half))) == {7, 8}


# ---------------------------------------------------------------------------------------------
# 5. Every time comes from the log
# ---------------------------------------------------------------------------------------------


@pytest.mark.proof(
    "a run's trace comes from its log alone: exporting it later gives the same spans"
)
def test_an_export_a_year_later_gives_the_same_spans(sinks, monkeypatch):
    """The clock moves a year between two exports of the golden log, for Python and for the OpenTelemetry SDK, which took its own reference to time_ns at import (a span started without a time shows that the move took). Every span and event keeps the time the log records."""
    from opentelemetry.sdk import trace as sdk_trace

    first, later = sinks(), sinks()
    export_run(golden(), tracer_provider=first.provider)
    year_ns = 365 * 24 * 3600 * 10**9
    real_time, real_time_ns = time.time, time.time_ns
    monkeypatch.setattr(time, "time", lambda: real_time() + year_ns / 1e9)
    monkeypatch.setattr(time, "time_ns", lambda: real_time_ns() + year_ns)
    monkeypatch.setattr(sdk_trace, "time_ns", lambda: real_time_ns() + year_ns)
    probe = later.provider.get_tracer("probe").start_span("probe")
    probe.end()
    assert probe.start_time > real_time_ns() + year_ns - 60 * 10**9  # the SDK's clock moved
    later.exporter.clear()
    export_run(golden(), tracer_provider=later.provider)
    assert shape(first.spans()) == shape(later.spans())
    chat = named(first.spans(), "chat fake/golden")[0]
    assert (chat.start_time, chat.end_time) == (ns(T0 + 30) - ns(0.4205), ns(T0 + 30))


@pytest.mark.asyncio
async def test_live_spans_take_their_times_from_the_records(sinks):
    """A model call's span starts at its request's record and ends at its reply's; a tool's ends at its result's record and lasts its recorded duration."""
    live = sinks()
    journal = MemoryJournal()
    async with asyncio.timeout(TIMEOUT_S):
        await refund_agent(refund_script(), journal, live.hook(), approve=lambda c, ctx: True).arun(
            QUESTION, run_id="r1"
        )
        log = await journal.load("r1")
    sent = [r.at for r in log if isinstance(r.event, ModelRequested)]
    replies = [r.at for r in log if isinstance(r.event, ModelResponded)]
    spans = sorted(named(live.spans(), "chat llama-3.3-70b-versatile"), key=lambda s: s.start_time)
    assert len(spans) == len(sent) == len(replies) == 2
    for start, end, span in zip(sent, replies, spans, strict=True):
        assert (span.start_time, span.end_time) == (ns(start), ns(end))
    results = {r.event.call_id: (r.at, r.event) for r in log if isinstance(r.event, ToolFinished)}
    for span in live.spans():
        if span.name.startswith("execute_tool"):
            at, event = results[span.attributes["gen_ai.tool.call.id"]]
            assert span.end_time == ns(at)
            assert span.end_time - span.start_time == round(event.duration_ms * 1e6)


# ---------------------------------------------------------------------------------------------
# 6. What each kind of span says
# ---------------------------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_spans_follow_the_genai_conventions(sinks):
    """Span names, kinds and attributes as the GenAI conventions (1.41.0) define them: chat <model> is a CLIENT span with tokens, cache reads and writes, finish reasons and the response model; execute_tool <name> is INTERNAL with the tool's name, call id and type; every span names the run."""
    from opentelemetry.trace import SpanKind

    live = sinks()
    agent = refund_agent(
        refund_script(), MemoryJournal(), live.hook(agent_name="refunds"), approve=lambda c, x: True
    )
    async with asyncio.timeout(TIMEOUT_S):
        result = await agent.arun(QUESTION, run_id="r1")
    assert result.ok
    spans = live.spans()
    (root,) = roots(spans)
    assert root.name == "invoke_agent refunds" and root.kind is SpanKind.INTERNAL
    assert root.attributes["gen_ai.agent.name"] == "refunds"
    assert root.attributes["gen_ai.operation.name"] == "invoke_agent"
    assert root.attributes["gen_ai.usage.input_tokens"] == 2000  # both calls
    assert root.attributes["gen_ai.usage.cache_read.input_tokens"] == 512 + 896
    assert root.attributes["meshloop.usage.cost_usd"] == pytest.approx(0.0015)
    first, second = sorted(named(spans, "chat llama-3.3-70b-versatile"), key=lambda s: s.start_time)
    assert first.kind is SpanKind.CLIENT
    assert {k: first.attributes[k] for k in first.attributes if k.startswith("gen_ai.")} == {
        "gen_ai.operation.name": "chat",
        "gen_ai.provider.name": "groq",
        "gen_ai.request.model": "llama-3.3-70b-versatile",
        "gen_ai.response.model": "llama-3.3-70b",
        "gen_ai.response.finish_reasons": ("tool_calls",),
        "gen_ai.conversation.id": "r1",
        "gen_ai.usage.input_tokens": 900,
        "gen_ai.usage.output_tokens": 60,
        "gen_ai.usage.cache_read.input_tokens": 512,
        "gen_ai.usage.cache_creation.input_tokens": 256,
        "gen_ai.usage.cost": pytest.approx(first.attributes["meshloop.usage.cost_usd"]),
    }
    assert first.attributes["meshloop.turn"] == 1 and second.attributes["meshloop.turn"] == 2
    assert first.attributes["meshloop.prompt.cache_safe"] is True
    (lookup,) = named(spans, "execute_tool lookup_order")
    assert lookup.kind is SpanKind.INTERNAL
    assert {k: lookup.attributes[k] for k in lookup.attributes if k.startswith("gen_ai.tool")} == {
        "gen_ai.tool.name": "lookup_order",
        "gen_ai.tool.call.id": "c1",
        "gen_ai.tool.type": "function",
    }
    (approved,) = [e for e in root.events if e.name == "meshloop.approval.decided"]
    assert approved.attributes["meshloop.approval.approved"] is True  # the callback decided
    for span in spans:
        assert span.attributes["meshloop.run.id"] == "r1"


# Every name meshloop sends, on spans, span events and metric points. A name here is a promise to
# dashboards: before changing one, read "The names and their versions" in ADR 0004.
CONVENTION_NAMES = {
    "error.type",
    "gen_ai.agent.name",
    "gen_ai.conversation.id",
    "gen_ai.input.messages",
    "gen_ai.operation.name",
    "gen_ai.output.messages",
    "gen_ai.provider.name",
    "gen_ai.request.model",
    "gen_ai.response.finish_reasons",
    "gen_ai.response.model",
    "gen_ai.system_instructions",
    "gen_ai.token.type",
    "gen_ai.tool.call.arguments",
    "gen_ai.tool.call.id",
    "gen_ai.tool.call.result",
    "gen_ai.tool.name",
    "gen_ai.tool.type",
    "gen_ai.usage.cache_creation.input_tokens",
    "gen_ai.usage.cache_read.input_tokens",
    "gen_ai.usage.input_tokens",
    "gen_ai.usage.output_tokens",
}
OWN_NAMES = {
    "meshloop.approval.approved",
    "meshloop.approval.by",
    "meshloop.approval.note",
    "meshloop.approval.retry",
    "meshloop.approval.decided",
    "meshloop.approval.requested",
    "meshloop.cancel.requested",
    "meshloop.compaction",
    "meshloop.compaction.through_turn",
    "meshloop.content.truncated",
    "meshloop.model.lost_attempts",
    "meshloop.model.retryable",
    "meshloop.outcome.found",
    "meshloop.outcome.reported",
    "meshloop.outcome.requested",
    "meshloop.outcome.verified",
    "meshloop.prompt.break",
    "meshloop.prompt.cache_safe",
    "meshloop.run.id",
    "meshloop.run.in_progress",
    "meshloop.run.parent_call_id",
    "meshloop.run.parent_id",
    "meshloop.run.segment",
    "meshloop.run.stop_reason",
    "meshloop.tool.attempt",
    "meshloop.tool.child_run_id",
    "meshloop.tool.cost_unknown",
    "meshloop.tool.late_cost",
    "meshloop.tool.partly_done",
    "meshloop.tool.repeats",
    "meshloop.tool.verdict",
    "meshloop.tool.verdict_note",
    "meshloop.tool.waited",
    "meshloop.turn",
    "meshloop.usage.by_model",
    "meshloop.usage.cost_usd",
    "meshloop.usage.reserved_usd",
}
METRIC_NAMES = {"gen_ai.client.operation.duration", "gen_ai.client.token.usage"}
BACKEND_NAMES = {"gen_ai.usage.cost", "operation.cost", "langsmith.is_root"}


def names_written_in(source: str) -> set[str]:
    """Every string in ``source`` that is a dotted name with one of our prefixes, or begins one
    (a part of an f-string), wherever it is written: in a constant or inside a function."""
    dotted = re.compile(r"(gen_ai|meshloop|error|operation|langsmith)\.[\w.]*")
    strings = (n.value for n in ast.walk(ast.parse(source)) if isinstance(n, ast.Constant))
    return {value for value in strings if isinstance(value, str) and dotted.fullmatch(value)}


def test_the_names_sent_are_the_ones_the_version_policy_covers():
    """ADR 0004's version policy: the convention names are those of the one version SCHEMA_URL states, meshloop.* names change only with a changelog line and an overlap, and the backends' keys are listed apart. Any name added, renamed or dropped in the module's source, in a constant or inline, fails here until it is placed in a list. The version itself is pinned: moving to another is a decision, not a side effect."""
    logger = {"meshloop.otel"}
    written = names_written_in(Path(otel.__file__).read_text(encoding="utf-8")) - logger
    assert written == CONVENTION_NAMES | METRIC_NAMES | OWN_NAMES | BACKEND_NAMES
    assert SCHEMA_URL == "https://opentelemetry.io/schemas/1.41.0"


def test_every_name_on_an_exported_trace_is_one_the_policy_lists(sinks):
    """The other half of the check on the source: whatever prefix a name has and however it was put together, the spans and span events of every golden log, content included, carry only listed names."""
    after = sinks()
    for path in GOLDENS:
        export_run(
            read_log(path), tracer_provider=after.provider, capture_content=True, agent_name="a"
        )
    spans = after.spans()
    events = [event for span in spans for event in span.events]
    sent = {key for item in [*spans, *events] for key in item.attributes}
    assert sent | {event.name for event in events} <= CONVENTION_NAMES | OWN_NAMES | BACKEND_NAMES


def test_the_convention_names_are_in_the_published_conventions():
    """Each gen_ai.* name meshloop sends is one OpenTelemetry's own semantic-conventions package defines, and neither backend cost key is: the conventions have no name for money, so those two are what Langfuse and Logfire document, not a standard."""
    names = pytest.importorskip("opentelemetry.semconv._incubating.attributes.gen_ai_attributes")
    defined = {value for value in vars(names).values() if isinstance(value, str)}
    if "gen_ai.usage.cache_creation.input_tokens" not in defined:
        pytest.skip("this semantic-conventions package is older than 1.41.0")
    assert {name for name in CONVENTION_NAMES if name.startswith("gen_ai.")} <= defined
    assert not BACKEND_NAMES & defined


@pytest.mark.asyncio
async def test_denied_and_blocked_calls_are_error_spans_that_ran_for_no_time(sinks):
    """A call a person denied, or a hook blocked, never ran: its span has zero length, status ERROR and error.type denied or blocked. Only a tool the agent has can be denied, so that span keeps its tool's name; a blocked one may carry any name (hooks run before the name is looked up), so it keeps the bare name, and gen_ai.tool.name says which."""

    class NoLookups(Hooks):
        def before_tool(self, call, ctx):
            return "lookups are off today" if call.name == "lookup_order" else None

    live = sinks()
    agent = refund_agent(
        refund_script(), MemoryJournal(), live.hook(), NoLookups(), approve=lambda c, x: False
    )
    async with asyncio.timeout(TIMEOUT_S):
        await agent.arun(QUESTION, run_id="r1")
    spans = live.spans()
    for name, tool_name, kind in (
        ("execute_tool refund", "refund", "denied"),
        ("execute_tool", "lookup_order", "blocked"),
    ):
        (span,) = named(spans, name)
        assert span.attributes["gen_ai.tool.name"] == tool_name
        assert span.attributes["error.type"] == kind
        assert span.status.status_code.name == "ERROR" and span.status.description is None
        assert span.end_time == span.start_time


@pytest.mark.asyncio
@pytest.mark.parametrize("capture", [False, True], ids=["content off", "content on"])
async def test_a_model_call_that_fails_for_good_is_an_error_span_and_ends_the_run_in_error(
    sinks, capture
):
    """The provider refuses the call for good (HTTP 401: no retry fixes a bad key). The call is a chat span in ERROR with the HTTP status as error.type, under a segment that ends in ERROR with the run. Both error texts are content, so they appear only when asked for."""
    live = sinks()
    journal = MemoryJournal()
    script = FakeLLM(ProviderError("HTTP 401: invalid API key", status=401))
    agent = refund_agent(script, journal, live.hook(capture_content=capture))
    async with asyncio.timeout(TIMEOUT_S):
        result = await agent.arun(QUESTION, run_id="r1")
        log = await journal.load("r1")
    assert result.stop_reason is StopReason.ERROR and result.finished
    (failure,) = [r.event for r in log if isinstance(r.event, ModelFailed)]
    assert (failure.status, failure.retryable) == (401, False)
    (root,) = roots(live.spans())
    (chat,) = named(live.spans(), "chat llama-3.3-70b-versatile")
    assert chat.parent.span_id == root.context.span_id
    assert (root.attributes["meshloop.run.stop_reason"], root.attributes["error.type"]) == (
        "error",
        "error",
    )
    assert chat.attributes["error.type"] == "401"
    assert chat.attributes["meshloop.model.retryable"] is False
    root_text, chat_text = (result.error, failure.error) if capture else (None, None)
    assert (root.status.status_code.name, root.status.description) == ("ERROR", root_text)
    assert (chat.status.status_code.name, chat.status.description) == ("ERROR", chat_text)


class RateLimited:
    """An OpenAI-compatible server in memory, reached through httpx.MockTransport (no socket):
    HTTP 429 to every request until it is up again, then a reply with token counts."""

    def __init__(self) -> None:
        self.up, self.attempts = False, 0
        self.transport = httpx.MockTransport(self.handle)

    def handle(self, request: httpx.Request) -> httpx.Response:
        self.attempts += 1
        if not self.up:
            return httpx.Response(429, json={"error": {"message": "rate limit reached"}})
        message = {"role": "assistant", "content": ANSWER}
        body = {
            "id": "chatcmpl-1",
            "object": "chat.completion",
            "model": "llama-3.3-70b",
            "choices": [{"index": 0, "message": message, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 900, "completion_tokens": 60},
        }
        return httpx.Response(200, json=body)


async def no_wait(seconds: float) -> None:
    """The provider's backoff sleep, skipped: the test needs its retries, not its waits."""


@pytest.mark.asyncio
@pytest.mark.parametrize("capture", [False, True], ids=["content off", "content on"])
async def test_a_rate_limit_that_outlasts_the_retries_ends_the_segment_and_the_run_waits(
    sinks, caplog, capture
):
    """The OpenAI-compatible provider meets HTTP 429 on every attempt. Its retry table says a 429 may pass and was refused before any work was done, so after its own retries it fails with retryable=True and no lost attempt. The run then waits for its provider (provider_unavailable): the failed call is a chat span in ERROR with error.type 429, and its segment ends in ERROR, so nothing stays open while the run waits. A later arun, once the provider is back, opens the next segment of the same trace, and the spans equal the export's."""
    server = RateLimited()
    provider = OpenAICompatible(
        base_url="http://llm.test/v1", api_key="sk-test", transport=server.transport, sleep=no_wait
    )
    live, after = sinks(), sinks()
    journal = MemoryJournal()
    hook = live.hook(journal=journal, capture_content=capture)
    agent = refund_agent(provider, journal, hook)
    with caplog.at_level(logging.WARNING, logger="meshloop.otel"):
        async with asyncio.timeout(TIMEOUT_S):
            waiting = await agent.arun(QUESTION, run_id="r1")
            tried = server.attempts
            sent_while_waiting = len(roots(live.spans()))
            server.up = True
            done = await agent.arun(run_id="r1")
            log = await journal.load("r1")
            await provider.aclose()
    export_run(log, tracer_provider=after.provider, capture_content=capture)
    assert (waiting.stop_reason, waiting.finished) == (StopReason.PROVIDER_UNAVAILABLE, False)
    assert done.ok and (tried, server.attempts) == (1 + provider.max_retries, tried + 1)
    (failure,) = [r.event for r in log if isinstance(r.event, ModelFailed)]
    assert (failure.status, failure.retryable, failure.lost_attempts) == (429, True, 0)
    assert sent_while_waiting == 1 and warnings_from_otel(caplog) == []
    assert shape(live.spans()) == shape(after.spans())
    outage, answered = roots(live.spans())
    assert outage.attributes["meshloop.run.stop_reason"] == "provider_unavailable"
    assert outage.attributes["error.type"] == "provider_unavailable"
    assert outage.status.status_code.name == "ERROR"
    assert answered.attributes["meshloop.run.stop_reason"] == "answer"
    assert answered.attributes["meshloop.run.segment"] == 2
    failed_chat, replied_chat = sorted(
        named(live.spans(), "chat llama-3.3-70b-versatile"), key=lambda s: s.start_time
    )
    assert failed_chat.parent.span_id == outage.context.span_id
    assert failed_chat.attributes["error.type"] == "429"
    assert failed_chat.attributes["meshloop.model.retryable"] is True
    assert failed_chat.attributes["meshloop.model.lost_attempts"] == 0
    assert failed_chat.status.description == (failure.error if capture else None)
    assert outage.status.description == (failure.error if capture else None)
    assert replied_chat.attributes["gen_ai.usage.input_tokens"] == 900
    failures = [
        p.attributes.get("error.type")
        for p in live.points("gen_ai.client.operation.duration")
        if p.attributes["gen_ai.operation.name"] == "chat"
    ]
    assert sorted(failures, key=str) == ["429", None]


@pytest.mark.asyncio
async def test_a_reply_without_token_counts_sends_no_token_attributes_and_no_token_points(sinks):
    """A provider that reports no token counts (usage None, which is not zero): no span says how many tokens the run used, no token point is recorded, and the run's usage is unknown too."""
    live = sinks()
    silent = ModelResponse(message=AssistantMessage(content=ANSWER), finish_reason="stop")
    agent = refund_agent(FakeLLM(silent), MemoryJournal(), live.hook())
    async with asyncio.timeout(TIMEOUT_S):
        result = await agent.arun(QUESTION, run_id="r1")
    assert result.ok and result.usage is None
    assert len(live.spans()) == 3  # the run span, the segment and the model call
    for span in live.spans():
        assert usage_keys(dict(span.attributes)) == set(), span.name
    assert live.points("gen_ai.client.token.usage") == []


@pytest.mark.asyncio
async def test_a_refused_reply_is_a_chat_span_that_worked_and_a_segment_in_error(sinks):
    """The model declines to answer. The call itself worked, so its chat span is UNSET with the finish reason refusal; the run did not do its job, so its segment ends in ERROR with error.type refused, which tells it from a failure."""
    live = sinks()
    agent = refund_agent(FakeLLM(refusal("I can't issue refunds.")), MemoryJournal(), live.hook())
    async with asyncio.timeout(TIMEOUT_S):
        result = await agent.arun(QUESTION, run_id="r1")
    assert result.stop_reason is StopReason.REFUSED
    (root,) = roots(live.spans())
    (chat,) = named(live.spans(), "chat llama-3.3-70b-versatile")
    assert (root.status.status_code.name, root.attributes["error.type"]) == ("ERROR", "refused")
    assert chat.status.status_code.name == "UNSET" and "error.type" not in chat.attributes
    assert chat.attributes["gen_ai.response.finish_reasons"] == ("refusal",)


@pytest.mark.asyncio
async def test_a_reply_two_models_served_is_one_chat_span_with_the_tokens_of_both(sinks):
    """Anthropic's server-side fallback: the model asked for began the reply and another finished it, and the provider reports each one's tokens (usage_by_model). The log keeps their sum and the agent's cost, each part priced at its own model's price, so the call is one chat span with the answering model, the summed tokens and that cost. What each of the two used and cost is on the span as well (meshloop.usage.by_model)."""
    opus = Usage(input_tokens=1500, output_tokens=10)
    sonnet = Usage(input_tokens=500, output_tokens=40)
    both = ModelResponse(
        message=AssistantMessage(content=ANSWER),
        usage=opus + sonnet,
        finish_reason="stop",
        model="claude-sonnet-5",
        usage_by_model=(
            ModelUsage(model="claude-opus-5", usage=opus),
            ModelUsage(model="claude-sonnet-5", usage=sonnet),
        ),
    )
    prices = {
        "claude-opus-5": Price(input=5.0, output=25.0),
        "claude-sonnet-5": Price(input=3.0, output=15.0),
    }
    live = sinks()
    agent = Agent(
        "anthropic/claude-opus-5",
        provider=FakeLLM(both),
        journal=MemoryJournal(),
        hooks=[live.hook()],
        prices=prices,
    )
    async with asyncio.timeout(TIMEOUT_S):
        result = await agent.arun(QUESTION, run_id="r1")
    expected = prices["claude-opus-5"].cost(opus) + prices["claude-sonnet-5"].cost(sonnet)
    assert result.ok and result.cost_usd == pytest.approx(expected)
    (chat,) = named(live.spans(), "chat claude-opus-5")
    assert chat.attributes["gen_ai.provider.name"] == "anthropic"
    assert chat.attributes["gen_ai.response.model"] == "claude-sonnet-5"
    assert (
        chat.attributes["gen_ai.usage.input_tokens"],
        chat.attributes["gen_ai.usage.output_tokens"],
    ) == (2000, 50)
    assert chat.attributes["meshloop.usage.cost_usd"] == pytest.approx(expected)
    split = json.loads(chat.attributes["meshloop.usage.by_model"])
    assert [part["gen_ai.response.model"] for part in split] == list(prices)
    assert sum(part["meshloop.usage.cost_usd"] for part in split) == pytest.approx(expected)
    (root,) = roots(live.spans())
    assert root.attributes["meshloop.usage.cost_usd"] == pytest.approx(result.cost_usd)


@pytest.mark.asyncio
async def test_a_tool_that_times_out_is_an_error_span_with_its_measured_duration(sinks):
    """A read-only tool passes its timeout: its span has error.type timeout and lasts as long as the toolbox measured."""

    @tool(timeout_s=0.05)
    async def slow_lookup(order: int) -> str:
        """Look up an order, slowly."""
        await asyncio.sleep(5)
        return "never"

    live = sinks()
    script = FakeLLM(calls(call("slow_lookup", {"order": 7}, id="c1")), reply("sorry"))
    agent = refund_agent(script, MemoryJournal(), live.hook(), tools=[slow_lookup])
    async with asyncio.timeout(TIMEOUT_S):
        await agent.arun(QUESTION)
    (span,) = named(live.spans(), "execute_tool slow_lookup")
    assert span.attributes["error.type"] == "timeout"
    assert 0.04 <= (span.end_time - span.start_time) / 1e9 < 1.0


@pytest.mark.asyncio
async def test_a_tool_name_a_model_made_up_stays_out_of_span_names(sinks):
    """A model asks for a tool that does not exist, with a 5,000-character name. The span name stays "execute_tool" (backends index span names) and the attribute is cut to 256 characters."""
    live = sinks()
    script = FakeLLM(calls(call("x" * 5000, {}, id="c1")), reply("ok"))
    async with asyncio.timeout(TIMEOUT_S):
        await refund_agent(script, MemoryJournal(), live.hook()).arun(QUESTION)
    (span,) = named(live.spans(), "execute_tool")
    assert span.attributes["error.type"] == "unknown_tool"
    assert len(span.attributes["gen_ai.tool.name"]) == 256


@pytest.mark.asyncio
async def test_a_made_up_name_in_a_reply_the_token_limit_cut_off_stays_out_of_span_names(sinks):
    """A reply that the output-token limit cut off ends in a call to a tool that does not exist, with a 300-character name. However the agent records that call (an unknown tool, or a call it never runs because the limit may have cut it short), its span is "execute_tool", and gen_ai.tool.name is cut to 256 characters."""
    live = sinks()
    made_up = "lookup_" + "x" * 300
    script = FakeLLM(calls(call(made_up, {}, id="c1"), finish_reason="length"), reply("ok"))
    async with asyncio.timeout(TIMEOUT_S):
        await refund_agent(script, MemoryJournal(), live.hook()).arun(QUESTION)
    (span,) = [s for s in live.spans() if s.name.startswith("execute_tool")]
    assert span.name == "execute_tool"
    assert len(span.attributes["gen_ai.tool.name"]) == 256


@pytest.mark.asyncio
async def test_a_made_up_tool_name_an_allow_list_blocks_stays_out_of_span_names(sinks):
    """The most natural before_tool hook is an allow-list, and it blocks a call before the toolbox looks its name up, so a blocked call may carry any name the model (or a prompt injection) chose. Its span is "execute_tool", like an unknown tool's."""

    class AllowList(Hooks):
        def before_tool(self, call, ctx):
            return None if call.name in {"lookup_order", "refund"} else "not on the allow list"

    live = sinks()
    made_up = "drop_table_" + "x" * 300
    script = FakeLLM(calls(call(made_up, {}, id="c1")), reply("ok"))
    async with asyncio.timeout(TIMEOUT_S):
        await refund_agent(script, MemoryJournal(), live.hook(), AllowList()).arun(QUESTION)
    (span,) = [s for s in live.spans() if s.name.startswith("execute_tool")]
    assert span.name == "execute_tool" and span.attributes["error.type"] == "blocked"
    name = span.attributes["gen_ai.tool.name"]
    assert len(name) == 256 and name.startswith("drop_table_") and name.endswith("cut]")


@pytest.mark.asyncio
async def test_captured_content_reaches_the_spans_bounded(sinks):
    """With capture_content=True and a small limit, every content attribute on every span is within the limit, and the JSON ones parse."""
    live = sinks()
    big = "lorem ipsum " * 2000
    script = FakeLLM(calls(call("lookup_order", {"order": 7}, id="c1"), text=big), reply(big))
    hook = live.hook(capture_content=True, max_content_chars=500)
    async with asyncio.timeout(TIMEOUT_S):
        await refund_agent(script, MemoryJournal(), hook).arun(big)
    seen = 0
    for span in live.spans():
        for key in CONTENT_KEYS & set(span.attributes):
            seen += 1
            assert len(span.attributes[key]) <= 500
            if key.endswith("messages") or key.endswith("instructions"):
                json.loads(span.attributes[key])
    assert seen >= 6


# ---------------------------------------------------------------------------------------------
# 7. Failure injection: crashes, timeouts, cancellation, broken telemetry, bad input
# ---------------------------------------------------------------------------------------------


class Crash(BaseException):
    """The process dying at this exact point (as in test_durability.py)."""


class CrashAfter(Hooks):
    """Kills the "process" right after the first event of one type is stored."""

    def __init__(self, event_type: type) -> None:
        self.event_type, self.fired = event_type, False

    def on_event(self, run_id, record):
        if isinstance(record.event, self.event_type) and not self.fired:
            self.fired = True
            raise Crash()


@pytest.mark.asyncio
async def test_after_a_crash_the_resumed_process_continues_the_same_trace(sinks, tmp_path):
    """A process dies while an idempotent charge runs. The span it had open is lost with it, as a crash loses any unsent telemetry. The new process continues the same trace: it sends the run span and the whole segment under the ids the lost ones had, a cut_off span for the first attempt, then the second. Together the spans equal the export's."""

    @tool(idempotent=True)
    def charge(cents: int) -> str:
        """Charge a card; a repeat with the same key is dropped."""
        return "charged"

    live, after = sinks(), sinks()
    script = FakeLLM(calls(call("charge", {"cents": 2500}, id="c3")), reply("Charged."))
    first_journal = JsonlJournal(tmp_path)
    first = refund_agent(
        script,
        first_journal,
        live.hook(journal=first_journal),
        CrashAfter(ToolStarted),
        tools=[charge],
    )
    async with asyncio.timeout(TIMEOUT_S):
        with pytest.raises(Crash):
            await first.arun(QUESTION, run_id="r1")
    later_journal = JsonlJournal(tmp_path)
    later = refund_agent(script, later_journal, live.hook(journal=later_journal), tools=[charge])
    async with asyncio.timeout(TIMEOUT_S):
        done = await later.arun(run_id="r1")
        log = await later_journal.load("r1")
    trace_id = export_run(log, tracer_provider=after.provider)

    assert done.ok
    assert trace_ids(live.spans()) == {trace_id}
    (segment,) = roots(live.spans())
    assert "meshloop.run.in_progress" not in segment.attributes
    attempts = sorted(
        (s.attributes["meshloop.tool.attempt"], s.attributes.get("error.type"))
        for s in named(live.spans(), "execute_tool charge")
    )
    assert attempts == [(1, "cut_off"), (2, None)]
    assert len(run_spans(live.spans())) == 2  # the resume cannot know the first one was sent
    assert shape(received(live.spans())) == shape(after.spans())


@pytest.mark.asyncio
async def test_a_crash_while_a_model_call_is_in_the_air_leaves_a_cut_off_chat_span(sinks, tmp_path):
    """A process dies after it wrote a model request and before any reply. The resumed process asks again, and the log shows the first request got nothing: a zero-length chat span in ERROR (cut_off) at the time it was sent, one lost attempt. The fold charges that attempt its reservation, so the export's one segment costs what the run cost, and says which part of that was reserved. Every span equals the export's."""
    priced: dict[str, Any] = {
        "prices": {MODEL: Price(input=1.0, output=2.0)},
        "max_output_tokens": 100,
    }
    live, after = sinks(), sinks()
    script = FakeLLM(reply(ANSWER, usage=TURN_2))
    first_journal = JsonlJournal(tmp_path)
    hooks = (live.hook(journal=first_journal), CrashAfter(ModelRequested))
    first = refund_agent(script, first_journal, *hooks, **priced)
    async with asyncio.timeout(TIMEOUT_S):
        with pytest.raises(Crash):
            await first.arun(QUESTION, run_id="r1")
    later_journal = JsonlJournal(tmp_path)
    later = refund_agent(script, later_journal, live.hook(journal=later_journal), **priced)
    async with asyncio.timeout(TIMEOUT_S):
        done = await later.arun(run_id="r1")
        log = await later_journal.load("r1")
    export_run(log, tracer_provider=after.provider)

    assert done.ok and done.cost_usd is not None
    sent = [r for r in log if isinstance(r.event, ModelRequested)]
    assert len(sent) == 2 and sent[0].event.reserved_usd is not None
    assert shape(received(live.spans())) == shape(after.spans())
    cut, answered = sorted(
        named(after.spans(), "chat llama-3.3-70b-versatile"), key=lambda s: s.start_time
    )
    assert cut.start_time == cut.end_time == ns(sent[0].at)
    assert cut.attributes["error.type"] == "cut_off"
    assert cut.attributes["meshloop.model.lost_attempts"] == 1
    assert answered.start_time == ns(sent[1].at) and "error.type" not in answered.attributes
    (whole,) = roots(after.spans())
    assert whole.attributes["meshloop.usage.cost_usd"] == pytest.approx(done.cost_usd, rel=1e-12)
    reserved = whole.attributes["meshloop.usage.reserved_usd"]
    assert reserved == pytest.approx(sent[0].event.reserved_usd, rel=1e-12)
    assert whole.attributes["meshloop.model.lost_attempts"] == 1


def decided(call_id: str, approved: bool, **said: Any) -> ApprovalDecided:
    """A person's decision with who made it and what they wrote. An ApprovalDecided that has no
    such fields yet gets them from a subclass."""
    if set(said) <= set(ApprovalDecided.model_fields):
        return ApprovalDecided(call_id=call_id, approved=approved, **said)

    class Decided(ApprovalDecided):
        by: str | None = None
        note: str | None = None
        retry: bool = False

    return Decided(call_id=call_id, approved=approved, **said)


@pytest.mark.parametrize("capture_content", [False, True])
def test_a_decision_says_who_made_it_only_with_content(sinks, capture_content):
    """A person says no to a call, says why and asks for another one. The event says it was a no and that a changed call was asked for. The person's name and note are personal data and free text, so they are there only with capture_content, cut like all content."""
    note = "Refund the shipping only. " * 20
    asked = ApprovalRequested(turn=1, call=C2)
    log = records(started("r1", "n1"), replied(1, C2), asked, decided(C2.id, False, by="Asha", note=note, retry=True))  # fmt: skip
    sent = sinks()
    export_run(
        log,
        tracer_provider=sent.provider,
        capture_content=capture_content,
        max_content_chars=128,
    )
    (event,) = [e for s in sent.spans() for e in s.events if e.name == "meshloop.approval.decided"]
    said = dict(event.attributes)
    assert said["meshloop.approval.approved"] is False
    assert said["meshloop.approval.retry"] is True
    if capture_content:
        assert said["meshloop.approval.by"] == "Asha"
        assert said["meshloop.approval.note"].startswith("Refund the shipping only.")
        assert len(said["meshloop.approval.note"]) <= 128
        assert said["meshloop.content.truncated"] is True
    else:
        assert "Asha" not in str(said) and "shipping" not in str(said)


def test_a_decision_from_before_it_named_anyone_says_only_yes_or_no(sinks):
    """An older record holds the yes or no alone, and so does its event, content or not."""
    log = records(started("r1", "n1"), replied(1, C2), ApprovalRequested(turn=1, call=C2), ApprovalDecided(call_id=C2.id, approved=True))  # fmt: skip
    sent = sinks()
    export_run(log, tracer_provider=sent.provider, capture_content=True)
    (event,) = [e for s in sent.spans() for e in s.events if e.name == "meshloop.approval.decided"]
    names = {name for name in event.attributes if name.startswith("meshloop.approval.")}
    assert names == {"meshloop.approval.approved"}


LINKED_CLAIM = (
    "a run that another run's tool call started links to that call's span in the other's trace"
)


def child_started(parent: str, call_id: str) -> RunStarted:
    """The start of a run that a tool call of ``parent`` made, as Agent.as_tool writes it."""
    links = {"parent_run_id": parent, "parent_call_id": call_id}
    return started("child", "n2").model_copy(update=links)


def family() -> tuple[list[Record], list[Record]]:
    """The logs of a run whose first call of the tool ``charge`` was cut off and made again, and
    of the run that call started."""
    parent = records(
        started("parent", "n1"), replied(1, C3), tool_started(C3, run_id="parent"),
        tool_started(C3, run_id="parent"), tool_finished(C3), replied(2),
        RunFinished(stop_reason=StopReason.ANSWER, answer="ok"),
    )  # fmt: skip
    child = records(
        child_started("parent", C3.id), replied(1),
        RunFinished(stop_reason=StopReason.ANSWER, answer="ok"),
    )  # fmt: skip
    return parent, child


def parent_link(sink: Sink) -> tuple[int, int]:
    """What the child's run span links to, after checking what it says of its parent."""
    (run,) = run_spans(received(of_run(sink.spans(), "child")))
    assert run.attributes["meshloop.run.parent_id"] == "parent"
    assert run.attributes["meshloop.run.parent_call_id"] == C3.id
    (link,) = run.links
    return link.context.trace_id, link.context.span_id


@pytest.mark.proof(LINKED_CLAIM)
def test_an_exported_child_run_links_to_the_call_that_started_it(sinks):
    """Two runs, two traces. The child's run span links to the span of the parent's tool call, the first attempt of it, by ids that the two logs give; and it names the parent run and the call. Without the parent's log there is no link, since a trace id needs the parent's nonce, but the names stay. The log of another run as parent= is refused before anything is sent."""
    parent, child = family()
    after = sinks()
    export_run(parent, tracer_provider=after.provider)
    export_run(child, tracer_provider=after.provider, parent=parent)
    attempts = named(after.spans(), "execute_tool charge")
    first = min(attempts, key=lambda s: s.start_time)
    assert len(attempts) == 2 and first.attributes["meshloop.tool.attempt"] == 1
    assert parent_link(after) == (first.context.trace_id, first.context.span_id)
    assert len(trace_ids(after.spans())) == 2

    alone = sinks()
    export_run(child, tracer_provider=alone.provider)
    (run,) = run_spans(alone.spans())
    assert not run.links and run.attributes["meshloop.run.parent_id"] == "parent"
    with pytest.raises(LogError, match="was started by run 'parent'"):
        export_run(child, tracer_provider=alone.provider, parent=child)
    with pytest.raises(LogError, match="started by no other run"):
        export_run(parent, tracer_provider=alone.provider, parent=parent)
    assert len(alone.spans()) == 3


@pytest.mark.asyncio
@pytest.mark.proof(LINKED_CLAIM)
async def test_a_live_child_run_links_to_the_call_that_started_it(sinks, caplog):
    """Live, the child begins while the parent's call runs. A hook that traces both knows the parent; one that sees only the child, or that goes on with the child in another process, finds the parent in journal=. Each sends the same run span as the export. With neither, the child is traced without a link; and a journal that cannot give the parent's log costs the link alone."""
    parent, child = family()
    store = MemoryJournal()
    after = sinks()
    export_run(child, tracer_provider=after.provider, parent=parent)
    exported = shape(run_spans(after.spans()))
    both, only_child, resumed, unknown, broken = (sinks() for _ in range(5))

    class NoParent(MemoryJournal):
        async def load(self, run_id):
            raise LogError("disk on fire")

    with caplog.at_level(logging.WARNING, logger="meshloop.otel"):
        async with asyncio.timeout(4 * TIMEOUT_S):
            for run_id, log in (("parent", parent), ("child", child)):
                for record in log:
                    await store.append(run_id, record)
            hook = both.hook()
            for run_id, part in (("parent", parent[:3]), ("child", child), ("parent", parent[3:])):
                for record in part:
                    await hook.on_event(run_id, record)
            for sink, part, journal in (
                (only_child, child, store),
                (resumed, child[1:], store),
                (unknown, child, None),
                (broken, child, NoParent()),
            ):
                hook = sink.hook(journal=journal)
                for record in part:
                    await hook.on_event("child", record)
    for sink in (both, only_child, resumed):
        assert shape(run_spans(of_run(sink.spans(), "child"))) == exported
    tool_spans = {s.context.span_id for s in named(both.spans(), "execute_tool charge")}
    assert parent_link(both)[1] in tool_spans
    for sink in (unknown, broken):
        (run,) = run_spans(sink.spans())
        assert not run.links and len(sink.spans()) == 3
    (warning,) = warnings_from_otel(caplog)
    assert "the log of run 'parent'" in warning and "no link" in warning


def test_a_tool_span_names_the_run_its_call_started():
    """The other way round: when a tool's result says which run the call started (child_run_id), its span does too."""

    class Finished(ToolFinished):
        child_run_id: str | None = None

    log = records(started(), replied(1, C1))
    trace = _Trace("r1", SETTINGS)
    for record in log:
        trace.apply(record, emit=True)
    result = Finished(**tool_finished(C1).model_dump(exclude={"child_run_id"}), child_run_id="kid")
    (span,) = trace.apply(Record(seq=2, at=T0 + 60, event=result), emit=True)
    assert span.attributes["meshloop.tool.child_run_id"] == "kid"


@pytest.mark.proof(LINKED_CLAIM)
@pytest.mark.asyncio
async def test_an_agent_used_as_a_tool_is_linked_to_the_call(sinks):
    """End to end, with a real child agent (Agent.as_tool) on the same journal and hook."""
    live, journal = sinks(), MemoryJournal()
    hook = live.hook(journal=journal)
    child = Agent("m", provider=FakeLLM(reply("checked")), journal=journal, hooks=[hook])
    script = FakeLLM(calls(call("check", {"input": "order 7"}, id="c1")), reply(ANSWER))
    tools = [child.as_tool("check", "Check an order.")]
    async with asyncio.timeout(TIMEOUT_S):
        agent = refund_agent(script, journal, hook, tools=tools)
        assert (await agent.arun(QUESTION, run_id="parent")).ok
    (called,) = named(live.spans(), "execute_tool check")
    (run,) = [s for s in run_spans(live.spans()) if s.links]
    (link,) = run.links
    assert link.context.span_id == called.context.span_id
    assert run.attributes["meshloop.run.parent_id"] == "parent"
    assert called.attributes["meshloop.tool.child_run_id"] == run.attributes["meshloop.run.id"]


KILLED_CLAIM = (
    "whenever a run's process is killed, the process that goes on with the run leaves a trace "
    "with one root and no orphan, and an export of the log completes it: each span under one id, "
    "the run's cost once"
)
# A run and its deaths, as a service sets tracing up: the SDK's BatchSpanProcessor holds the spans
# until it is flushed, and the exporter writes them to a file. argv: a folder, and the cases, each
# the lives of one run's processes: [[sent, dies], ...]. A process flushes its spans once record
# ``sent`` was traced and kills itself with SIGKILL once record ``dies`` was; the last one of a
# case lives and ends the run. The processes are forks of this one, so a case takes milliseconds.
# The story: a lookup, a provider outage, a payment a person approves at once, an answer. So every
# kind of segment end is in it, and most kills follow one within the batch processor's delay.
KILLED_RUNS = """
import asyncio, json, os, signal, sys
from pathlib import Path
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor, SpanExporter, SpanExportResult
from meshloop import Agent, Hooks, JsonlJournal, Price, ProviderError, Usage, tool
from meshloop.otel import OpenTelemetryHooks, export_run
from meshloop.testing import FakeLLM, call, calls, reply

class ToFile(SpanExporter):
    def __init__(self, file):
        self.file = file

    def export(self, spans):
        with open(self.file, "a") as out:
            out.writelines(span.to_json(indent=None) + "\\n" for span in spans)
        return SpanExportResult.SUCCESS

def tracing(file):
    provider = TracerProvider(shutdown_on_exit=False)
    slow = 600_000  # so that a slow machine sends nothing on its own
    provider.add_span_processor(BatchSpanProcessor(ToFile(file), schedule_delay_millis=slow))
    return provider

class Dies(Hooks):
    "Placed after the tracing hook, so the record it dies at was traced."
    def __init__(self, provider, sent, dies):
        self.provider, self.sent, self.dies = provider, sent, dies

    def on_event(self, run_id, record):
        if record.seq == self.sent:
            self.provider.force_flush()
        if record.seq == self.dies:
            os.kill(os.getpid(), signal.SIGKILL)

@tool
def look() -> str:
    "Look at the order."
    return "it is broken"

@tool(idempotent=True, requires_approval=True)
def pay() -> str:
    "Pay the money back."
    return "paid"

def process(folder, sent, dies):
    provider, journal = tracing(folder / "live"), JsonlJournal(folder / "runs", full_fsync=False)
    log = asyncio.run(journal.load("r1"))
    outages = [] if any(r.event.type == "model_failed" for r in log) else [
        ProviderError("HTTP 503", status=503, retryable=True)]
    usage = Usage(input_tokens=1000, output_tokens=50)
    def model(request):
        said = sum(message.role == "assistant" for message in request.messages)
        if said == 1 and outages:
            raise outages.pop()
        return [calls(call("look", id="c1"), usage=usage), calls(call("pay", id="c2"), usage=usage),
                reply("Refunded.", usage=usage)][said]
    hook = OpenTelemetryHooks(tracer_provider=provider, journal=journal, agent_name="refunds")
    agent = Agent("m", provider=FakeLLM(*[model] * 9), tools=[look, pay], journal=journal,
                  hooks=[hook, Dies(provider, sent, dies)], max_output_tokens=100,
                  prices={"m": Price(input=1.0, output=2.0)})
    result = agent.run(None if log else "Refund order 7.", run_id="r1")
    while not result.finished:
        approvals = {c.id: True for c in result.pending_approvals} or None
        result = agent.run(run_id="r1", approvals=approvals)
    provider.shutdown()
    (folder / "result").write_text(json.dumps([result.stop_reason.value, result.cost_usd]))

def forked(*args):
    child = os.fork()
    if child == 0:
        code = 1
        try:
            process(*args)
            code = 0
        finally:
            os._exit(code)
    return os.waitstatus_to_exitcode(os.waitpid(child, 0)[1])

folders = []
for lives in json.loads(sys.argv[2]):
    folder = Path(sys.argv[1]) / "-".join(f"{sent}.{dies}" for sent, dies in lives)
    folder.mkdir()
    folders.append(folder)
    for sent, dies in lives:
        assert forked(folder, sent, dies) == -signal.SIGKILL, (lives, dies)
    assert forked(folder, None, None) == 0, lives
lengths = []
for folder in folders:  # after the last fork: an exporter starts a thread
    provider = tracing(folder / "exported")
    log = asyncio.run(JsonlJournal(folder / "runs").load("r1"))
    export_run(log, tracer_provider=provider, agent_name="refunds")
    provider.shutdown()
    lengths.append(len(log))
print(lengths[0])
"""


def run_child(script: str, *args: object) -> subprocess.CompletedProcess[str]:
    """Runs a script in a second Python that imports the meshloop these tests import."""
    source = Path(meshloop.__file__).resolve().parent.parent
    environment = {**os.environ, "PYTHONPATH": str(source), "PYTHONDONTWRITEBYTECODE": "1"}
    return subprocess.run(
        [sys.executable, "-c", script, *map(str, args)],
        capture_output=True,
        text=True,
        env=environment,
        timeout=180,
    )


def spans_in(file: Path) -> list[dict[str, Any]]:
    """The spans a process exported, as the SDK writes them, without what names the process."""
    return [{**json.loads(line), "resource": None} for line in file.read_text().splitlines()]


def call_costs(spans: Iterable[dict[str, Any]]) -> list[float]:
    return [s["attributes"]["gen_ai.usage.cost"] for s in spans if s["name"].startswith("chat")]


# The place of the last model reply: only run_finished follows it. A meshloop that writes a record
# of its own for each pause (run_paused) has one record more.
LAST_WORK = 14 if hasattr(meshloop.events, "RunPaused") else 13


@pytest.mark.proof(KILLED_CLAIM)
@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs POSIX processes and signals")
def test_a_kill_at_any_record_leaves_one_root_no_orphan_and_the_cost_once(sinks, tmp_path):
    """A process is killed with SIGKILL right after each record of a run in turn: in a model call, in a payment, just after a clean pause, just after an outage. Each time either nothing it traced had been sent, or the first model call alone, or everything. In five more cases the next process is killed too, with nothing sent. A last process ends the run. What the file then holds: one root, no span whose parent never came, every copy of a span equal to the first, no model or tool call twice, and so no cost twice. With the spans of an export of the log, whatever a kill lost is there: exactly the export's spans, id for id, and the run's cost."""
    lives = [[[sent, dies]] for dies in range(LAST_WORK + 1) for sent in sorted({-1, 2, dies})]
    lives += [[[2, dies], [-1, dies + 1]] for dies in (3, 6, 8, 9, 11)]
    done = run_child(KILLED_RUNS, tmp_path, json.dumps(lives))
    assert (done.returncode, done.stdout.strip()) == (0, str(LAST_WORK + 2)), done.stderr
    short = 0
    for folder in tmp_path.iterdir():
        live, exported = spans_in(folder / "live"), spans_in(folder / "exported")
        stop_reason, cost = json.loads((folder / "result").read_text())
        assert stop_reason == "answer"
        by_id: dict[str, dict[str, Any]] = {}
        for span in live:
            seen = by_id.setdefault(span["context"]["span_id"], span)
            assert seen == span, (folder.name, "two copies of one span differ")
        (root,) = [s for s in by_id.values() if s["parent_id"] is None]
        assert root["name"] == "run refunds"
        orphans = [s["name"] for s in live if s["parent_id"] and s["parent_id"] not in by_id]
        assert orphans == [], folder.name
        work = [s for s in live if not s["name"].startswith(("run", "invoke_agent"))]
        assert len({s["context"]["span_id"] for s in work}) == len(work), folder.name
        paid = sum(call_costs(live))
        short += paid < cost - 1e-12
        assert paid <= cost + 1e-12
        for span in exported:
            assert by_id.setdefault(span["context"]["span_id"], span) == span, folder.name
        assert len(by_id) == len(exported)
        assert sum(call_costs(by_id.values())) == pytest.approx(cost, rel=1e-12)
    assert short > 0  # some kills did lose a model call that only the export brought back


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs POSIX processes and signals")
def test_an_export_repairs_the_trace_of_a_run_killed_right_after_it_ended(sinks, tmp_path):
    """The kill lands just after run_finished. Nobody goes on with a finished run, so nothing sends its structure again: the calls that had been sent hang from a segment that never came, or no span came at all. This is a stated limit, and an export of the log repairs it."""
    end = LAST_WORK + 1
    done = run_child(KILLED_RUNS, tmp_path, json.dumps([[[sent, end]] for sent in (-1, 2)]))
    assert done.returncode == 0, done.stderr
    lost = []
    for sent in (-1, 2):
        folder = tmp_path / f"{sent}.{end}"
        live = spans_in(folder / "live") if (folder / "live").exists() else []
        exported = spans_in(folder / "exported")
        lost.append(live == [] or any(s["name"].startswith("chat") for s in live))
        assert not [s for s in live if s["name"].startswith("invoke_agent")]
        by_id = {s["context"]["span_id"]: s for s in exported}
        assert all(by_id[s["context"]["span_id"]] == s for s in live)
        assert sum(s["parent_id"] is None for s in exported) == 1
        assert all(s["parent_id"] in by_id for s in exported if s["parent_id"])
    assert lost == [True, True]


@pytest.mark.asyncio
@pytest.mark.proof(KILLED_CLAIM)
@pytest.mark.parametrize("path", GOLDENS, ids=lambda path: path.stem)
async def test_a_process_that_takes_over_any_run_anywhere_sends_its_whole_structure(
    sinks, tmp_path, path
):
    """Every golden log, cut at every record: a hook that sees only the records from there on, and reads the ones before from journal=, sends the run span and every segment exactly as an export has them, and no model or tool call that ended before it. So whatever the process before had sent, no span of the run is left without its parent."""
    log = await stored(path, tmp_path)
    run_id = log[0].event.run_id
    journal = MemoryJournal()
    after = sinks()
    export_run(log, tracer_provider=after.provider)
    whole = {s["id"]: {**s, "parent": None} for s in shape(after.spans())}
    structure = {i for i, s in whole.items() if s["name"].startswith(("run", "invoke_agent"))}
    async with asyncio.timeout(4 * TIMEOUT_S):
        for record in log:
            await journal.append(run_id, record)
        for taken_over_at in range(1, len(log)):
            live = sinks()
            hook = live.hook(journal=journal)
            for record in log[taken_over_at:]:
                await hook.on_event(run_id, record)
            hook.close()
            sent = {s["id"]: {**s, "parent": None} for s in shape(received(live.spans()))}
            assert structure <= set(sent) and sent.items() <= whole.items(), taken_over_at


@pytest.mark.asyncio
@pytest.mark.proof(KILLED_CLAIM)
async def test_a_hook_sends_again_only_what_another_process_may_have_lost(sinks, tmp_path, caplog):
    """The same hook traces a run across its pauses and lets go of it at each one. It is alive, so what it sent arrives: it sends nothing twice. When another process drives one stretch, only the segment of that stretch is sent again here, not the run span and not the first segment."""
    live, after = sinks(), sinks()
    script = FakeLLM(
        *[calls(call("refund", {"order": n, "amount_usd": 25}, id=f"c{n}")) for n in (1, 2, 3)],
        reply(ANSWER),
    )
    mine, other = JsonlJournal(tmp_path), JsonlJournal(tmp_path)
    here = refund_agent(script, mine, live.hook(journal=mine))
    elsewhere = refund_agent(script, other, sinks().hook(journal=other))  # killed: none arrive
    with caplog.at_level(logging.WARNING, logger="meshloop.otel"):
        async with asyncio.timeout(TIMEOUT_S):
            await here.arun(QUESTION, run_id="r1")
            await here.arun(run_id="r1", approvals={"c1": True})
            assert [s.name for s in live.spans() if s in run_spans(live.spans())] == ["run"]
            assert len(roots(live.spans())) == 2  # one each: nothing was sent again
            await elsewhere.arun(run_id="r1", approvals={"c2": True})
            assert (await here.arun(run_id="r1", approvals={"c3": True})).ok
            export_run(await mine.load("r1"), tracer_provider=after.provider)
    assert [s.attributes["meshloop.run.segment"] for s in roots(live.spans())] == [1, 2, 3, 4]
    assert len(run_spans(live.spans())) == 1 and warnings_from_otel(caplog) == []
    missing = [s for s in after.spans() if s.context.span_id not in {
        sent.context.span_id for sent in live.spans()
    }]  # fmt: skip
    assert sorted(s.name for s in missing) == [
        "chat llama-3.3-70b-versatile",
        "execute_tool refund",
    ]


KILLED_CHILDREN_CLAIM = (
    "whenever a process is killed, the one that goes on with a run also leaves the traces of the "
    "agents it ran as tools with one root and no orphan, whether it had met them before or not, and "
    "export_with_children brings back every call and the run's whole cost"
)
OWN_SETTINGS_CLAIM = (
    "a run is traced only as its own agent would trace it: a takeover and an export send each run "
    "through its agent's hook, refuse a run of another agent, and leave out a child run whose agent "
    "has changed"
)
# A run whose agent runs another agent as a tool, which runs a third: each with a tracing hook of
# its own, and only the first one's hook records content.


class Killed(BaseException):
    """The process is gone: no code of it runs any more."""


class DiesAt(Hooks):
    """Placed after each tracing hook, one for the whole process: it dies at its nth record.
    With another ``how`` than ``Killed``, only the task that drives the run ends there."""

    def __init__(self, dies: int | None = None) -> None:
        self.left, self.seen = dies, 0
        self.how: type[BaseException] = Killed

    def on_event(self, run_id, record):
        self.seen += 1
        if self.seen == self.left:
            raise self.how


class Office:
    """The world that the processes of these tests share: the journal. ``open`` is a new
    process: its first agent, and what it sends its spans to."""

    names = ("boss", "clerk", "scout")

    def __init__(self, make_sink: Any) -> None:
        self.make_sink = make_sink
        self.journal = MemoryJournal()
        self.sent: list[Any] = []  # what reached the backend
        self.asks_a_person = False  # before the scout looks

    def open(self, dies: int | None = None, **settings: Any) -> tuple[Agent, Any, DiesAt]:
        sink, death = self.make_sink(), DiesAt(dies)

        @tool(requires_approval=self.asks_a_person)
        def look(place: str) -> ToolResult:
            """Look somewhere, for a cent."""
            return ToolResult(f"nothing in {place}", cost_usd=0.01)

        @tool(idempotent=True)
        def write_down(what: str) -> str:
            """Write something down. It changes the world, so each start of the agent that has
            this tool is in the log of the run that asks it, before that agent goes on."""
            return "written"

        def make(name: str, tools: list[Any], calls_first: list[ToolCall]) -> Agent:
            def model(request):
                turn = sum(message.role == "assistant" for message in request.messages)
                asks = calls_first[turn : turn + 1]
                return calls(*asks, usage=USED) if asks else reply(f"{name} is done", usage=USED)

            journal = self.journal
            content = {"capture_content": name == "boss"}
            hook = sink.hook(journal=journal, agent_name=name, **content, **settings)
            return Agent(
                name, provider=FakeLLM(*[model] * 9), tools=tools, journal=journal,
                hooks=[hook, death], max_output_tokens=100,
                prices={name: Price(input=1.0, output=2.0)},
            )  # fmt: skip

        scout = make("scout", [look], [call("look", {"place": "attic"}, id="s1")])
        clerk = make(
            "clerk", [scout.as_tool("send_scout", "Send a scout."), write_down],
            [call("send_scout", {"input": "secret place"}, id="k1"),
             call("write_down", {"what": "nothing"}, id="k2")],
        )  # fmt: skip
        boss = make(
            "boss", [clerk.as_tool("ask_clerk", "Ask the clerk.")],
            [call("ask_clerk", {"input": "secret task"}, id="b1"),
             call("ask_clerk", {"input": "secret again"}, id="b2")],
        )  # fmt: skip
        return boss, sink, death

    async def die(self, dies: int, arrives: Any, **settings: Any) -> None:
        """A process begins the run and is killed at its record number ``dies``. Of its spans only
        those ``arrives`` says true of had been sent."""
        boss, sink, _ = self.open(dies, **settings)
        try:
            await boss.arun("Find it.", run_id="r1")
        except BaseException as gone:
            if not isinstance(gone, Killed | BaseExceptionGroup):
                raise
        self.sent += [span for span in sink.spans() if arrives(span)]

    async def finish(self, **settings: Any) -> tuple[RunResult, Any]:
        """Another process goes on with the run and ends it."""
        boss, sink, _ = self.open(**settings)
        result = await boss.arun(run_id="r1")
        self.sent += sink.spans()
        return result, sink

    async def go_on(self, boss: Agent) -> str | None:
        """Drive the run that was started last of those still open, in the process of ``boss``,
        until it ends or waits: the answer of a person included. Its id, or None at the end."""
        logs = self.journal._runs
        still_open = [i for i, log in logs.items() if not isinstance(log[-1].event, RunFinished)]
        if not still_open:
            return None
        run_id = still_open[-1]
        agent = {a.model: a for a in agents_of(boss)}[logs[run_id][0].event.model]
        events = [record.event for record in logs[run_id]]
        waits = [e.call.id for e in events if isinstance(e, ApprovalRequested)]
        unsure = [e.call.id for e in events if isinstance(e, OutcomeRequested)]
        answers = {"approvals": dict.fromkeys(waits, True), "outcomes": dict.fromkeys(unsure, "ok")}
        await agent.arun(run_id=run_id, **answers)
        return run_id

    def make_older(self, seconds: float) -> None:
        """What the logs hold happened that much earlier."""
        for log in self.journal._runs.values():
            log[:] = [r.model_copy(update={"at": r.at - seconds}) for r in log]

    def replies(self) -> int:
        """How many model replies the logs hold."""
        logs = self.journal._runs.values()
        return sum(isinstance(record.event, ModelResponded) for log in logs for record in log)

    async def exported(self) -> list[Any]:
        """The whole of every trace, as an export of the logs has it."""
        boss, sink, _ = self.open()
        await export_with_children(boss, "r1")
        return list(sink.spans())


USED = Usage(input_tokens=1000, output_tokens=50)


def agents_of(boss: Agent) -> list[Agent]:
    """The three agents of a process, the first one first."""
    clerk = boss.toolbox.get("ask_clerk").agent
    return [boss, clerk, clerk.toolbox.get("send_scout").agent]


async def assert_whole(office: Office, note: object) -> None:
    """What reached the backend: five traces, each with one root and no loose span, every copy
    equal to the export's, and no call twice. Only the first agent's hook recorded texts."""
    exported = {span["id"]: span | {"parent": None} for span in shape(await office.exported())}
    kept = received(office.sent)
    assert orphans(kept) == [], note
    assert len(run_spans(kept)) == len(trace_ids(kept)) == 5, note
    for span in shape(kept):
        assert exported[span["id"]] == span | {"parent": None}, (note, span["name"])
    assert {s.attributes["gen_ai.agent.name"] for s in roots(kept)} == set(office.names)
    for span in roots(kept):
        if span.attributes["gen_ai.agent.name"] != "boss":
            assert "secret" not in span.to_json(), note


def without_parent(span: Any) -> bool:
    """Whether this span hangs from nothing by itself: a model or a tool call."""
    return span.name.startswith(("chat", "execute_tool"))


def orphans(spans: list[Any]) -> list[str]:
    ids = {span.context.span_id for span in spans}
    return [s.name for s in spans if s.parent is not None and s.parent.span_id not in ids]


async def records_of_a_whole_run(sinks: Any) -> int:
    """How many records the three agents write when nobody is killed. All spans are sent once."""
    office = Office(sinks)
    boss, sink, death = office.open()
    assert (await boss.arun("Find it.", run_id="r1")).ok
    ids = [span.context.span_id for span in sink.spans()]
    assert len(set(ids)) == len(ids)
    return death.seen


@pytest.mark.asyncio
@pytest.mark.proof(KILLED_CHILDREN_CLAIM)
async def test_a_kill_at_any_record_orphans_no_span_of_an_agent_run_as_a_tool(sinks):
    """An agent asks another twice, and that one asks a third each time. The process is killed after each record of the five runs in turn, but the very last, and of all its spans only the model and tool calls had arrived. So every run that ended before the kill has lost its root and its segments, and no record of it will ever come again. The process that goes on with the first run sends them all the same: no span of any of the five traces hangs from nothing, each trace has one root, every copy equals the export's, and no call is sent twice. Each run is sent by its own agent's hook: under that agent's name, and without the texts that only the first one may record."""
    async with asyncio.timeout(20 * TIMEOUT_S):
        whole = await records_of_a_whole_run(sinks)
        for dies in range(1, whole):
            office = Office(sinks)
            await office.die(dies, without_parent)
            result, _ = await office.finish()
            assert result.ok
            await assert_whole(office, dies)


@pytest.mark.asyncio
@pytest.mark.proof(KILLED_CHILDREN_CLAIM)
async def test_a_process_that_lives_repairs_what_a_killed_one_did_with_its_agents(sinks):
    """The process that began the runs is alive all the time. The third agent waits for a person, and so do the two above it. Another worker takes the answer, goes on with the third agent's run and then with the second's, and is killed after each of its records in turn, with only its model and tool calls sent. The first process has met every one of these runs, up to its pause, and goes on with whatever is still open. It sends what ended behind its back: all five traces are whole."""
    async with asyncio.timeout(20 * TIMEOUT_S):
        for dies in range(1, 100):
            office = Office(sinks)
            office.asks_a_person = True
            boss, sink, _ = office.open()
            assert (await boss.arun("Find it.", run_id="r1")).waiting_children
            other, lost, death = office.open(dies)
            with contextlib.suppress(Killed):
                for _ in ("scout", "clerk"):
                    await office.go_on(other)
            office.sent += filter(without_parent, lost.spans())
            for _ in range(20):
                if await office.go_on(boss) is None:
                    break
            office.sent += sink.spans()
            await assert_whole(office, dies)
            if death.seen < dies:
                break  # the other worker did all of its part
        assert 10 < dies < 99


@pytest.mark.asyncio
@pytest.mark.proof(KILLED_CHILDREN_CLAIM)
async def test_a_run_lost_from_sight_in_the_middle_is_repaired_as_well(sinks):
    """As above, but the first process loses its runs while they work: the task that drives them fails after each record in turn, so its hooks still have every open run open. Another worker ends the innermost of these and is killed. The first process goes on with the first run, which only gets the result of that one. No record of it will come here again, and still its segments arrive, whole."""
    async with asyncio.timeout(20 * TIMEOUT_S):
        whole = await records_of_a_whole_run(sinks)
        for fails in range(2, whole - 1):
            office = Office(sinks)
            boss, sink, trouble = office.open(fails)
            trouble.how = RuntimeError
            with contextlib.suppress(RuntimeError, ExceptionGroup):
                await boss.arun("Find it.", run_id="r1")
            other, lost, _ = office.open()
            if not isinstance(list(office.journal._runs.values())[-1][-1].event, RunFinished):
                await office.go_on(other)
            office.sent += filter(without_parent, lost.spans())
            if not isinstance(office.journal._runs["r1"][-1].event, RunFinished):
                assert (await boss.arun(run_id="r1")).ok
                office.sent += sink.spans()
                await assert_whole(office, fails)


@pytest.mark.asyncio
async def test_a_run_that_is_only_behind_loses_nothing_when_it_is_sent_again(sinks):
    """A tool's run is driven in this process by itself, while the first run asks for what is missing of it. Its last records are stored and have not reached the hook. The hook sends the segments that ended, and when the records arrive it handles them as ever: each call is sent and measured once."""
    agent = Agent(MODEL, provider=FakeLLM())
    log = records(
        started().model_copy(update={"fingerprint": agent.fingerprint}),
        requested(1), replied(1, C1), ApprovalRequested(turn=1, call=C1),
        RunPaused(turn=1, call_ids=("c1",), kind="approval"),
        ApprovalDecided(call_id="c1", approved=True), tool_finished(C1), requested(2),
        replied(2), RunFinished(stop_reason=StopReason.ANSWER, answer="ok"),
    )  # fmt: skip
    later = time.monotonic() + 1000
    for seen in range(1, len(log)):
        live, journal = sinks(), MemoryJournal()
        hook = live.hook(journal=journal)
        for record in log:
            await journal.append("r1", record)
        for record in log[:seen]:
            await hook.on_event("r1", record)
        for _ in range(2):  # the second time there is nothing left to send
            before = len(live.spans())
            await hook._send_run_again("r1", agent, None, later)
        assert len(live.spans()) == before
        for record in log[seen:]:
            await hook.on_event("r1", record)
        assert sum(s.name.startswith("chat") for s in live.spans()) == 2, seen
        kept = received(live.spans())
        whole = sinks()
        export_run(log, tracer_provider=whole.provider)
        assert shape(kept) == shape(whole.spans()), seen


@pytest.mark.asyncio
async def test_a_run_that_was_opened_again_after_its_end_is_sent_again_too(sinks):
    """This process saw an agent's run end at its limit of turns. Another one raised the limit, went on with the run to its answer, and was killed with only its calls sent. So the end seen here was not the last one: the hook reads the log once more, and no call hangs from nothing. A run that ended with an answer cannot be opened again, and its log is not read."""
    agent = Agent(MODEL, provider=FakeLLM())
    log = records(
        started().model_copy(update={"fingerprint": agent.fingerprint}),
        requested(1), replied(1, C1), tool_finished(C1),
        RunFinished(stop_reason=StopReason.MAX_TURNS), LimitsRaised(limits=RunLimits(max_turns=20)),
        requested(2), replied(2), RunFinished(stop_reason=StopReason.ANSWER, answer="ok"),
    )  # fmt: skip
    reads: list[str] = []

    class Counts(MemoryJournal):
        async def load(self, run_id):
            reads.append(run_id)
            return await super().load(run_id)

    live, other, journal = sinks(), sinks(), Counts()
    hook = live.hook(journal=journal)
    for record in log:
        await journal.append("r1", record)
        if record.seq < 5:
            await hook.on_event("r1", record)
    export_run(log, tracer_provider=other.provider)
    calls_of_other = [s for s in other.spans() if s.name.startswith("chat")][1:]
    assert orphans(live.spans() + calls_of_other) != []
    await hook._send_run_again("r1", agent, None, time.monotonic() + 1000)
    assert orphans(live.spans() + calls_of_other) == []
    assert reads == ["r1"]

    answered = [records(started("r2"))[0], *log[1:4], log[-1].model_copy(update={"seq": 4})]
    for record in answered:
        await journal.append("r2", record)
        await hook.on_event("r2", record)
    await hook._send_run_again("r2", agent, None, time.monotonic() + 1000)
    assert reads == ["r1"]


@pytest.mark.asyncio
async def test_the_first_run_waits_for_all_its_agents_runs_together_one_timeout(
    sinks, monkeypatch, caplog
):
    """Eight runs of the agent behind a tool ended in the process that was killed. The first run's hook has 50 s to have them sent, and that agent's exporter takes 20 s for each (on a clock of this test). Three begin within the time. The other five do not, and one warning names the function that sends them. That agent's own hook would have given each of them 1,000 s."""
    clock = [0.0]
    monkeypatch.setattr(otel, "time", types.SimpleNamespace(monotonic=lambda: clock[0]))

    def slow(span):
        if span.name.startswith("run"):
            clock[0] += 20.0

    result, child, _, _ = await run_with_ended_children(sinks, 8, slow, first=50.0, own=1000.0)
    assert result.ok
    assert len(run_spans(child.spans())) == 3 + 1  # and the one that began here
    (warning,) = warnings_from_otel(caplog)
    assert "export_with_children" in warning


@pytest.mark.asyncio
@pytest.mark.parametrize(("first", "own"), [(0.2, 1000.0), (1000.0, 0.2)])
async def test_an_exporter_that_hangs_on_an_agents_run_costs_the_first_run_little(
    sinks, caplog, first, own
):
    """The exporter of the agent behind the tool hangs for good while the first run, which was taken over, has its runs sent. The first run ends all the same: after its own timeout when that is the shorter one, whatever the other hook would wait. When the other hook has waited its own whole timeout, it gets no more work: neither for the runs still to send nor for the one that starts now."""
    free = threading.Event()
    try:
        result, _, hook, worked = await run_with_ended_children(
            sinks, 2, lambda span: free.wait(), first=first, own=own, asks_again=own < first
        )
        assert result.ok
    finally:
        free.set()
    assert len([w for w in warnings_from_otel(caplog) if "export_with_children" in w]) == 1
    if own < first:  # did it see that run end, and then its past, which hangs
        assert len(worked) <= 2
    else:  # the time that ran out was not that hook's: it skips no record of other runs for it
        assert hook._held is None


async def run_with_ended_children(
    sinks: Any, count: int, on_end: Any, *, first: float, own: float, asks_again: bool = True
) -> tuple[RunResult, Any, OpenTelemetryHooks, list[Any]]:
    """A run asks another agent ``count`` times at once, and (``asks_again``) once more later. Its
    process is killed between the two, and another one ends the run. ``on_end`` is called there with each
    span of the other agent. ``first`` and ``own``: the ``timeout_s`` of the first run's hook and
    of that agent's. Returns the result, where that agent's spans went, its hook, and each piece
    of work that hook was given."""
    from opentelemetry.sdk.trace import SpanProcessor

    journal = MemoryJournal()

    def process(dies: int | None, first_hooks: list[Any], own_hooks: list[Any]) -> Agent:
        death = DiesAt(dies)
        options: dict[str, Any] = {"journal": journal, "max_output_tokens": 100}
        script = FakeLLM(*[reply("ok")] * (count + 1))
        child = Agent("child", provider=script, hooks=[*own_hooks, death], **options)

        def model(request):
            turn = sum(message.role == "assistant" for message in request.messages)
            asks = [call("ask", {"input": f"{turn} {i}"}, id=f"c{turn}-{i}") for i in range(count)]
            later = [calls(asks[0]), reply("done")] if asks_again else [reply("done")]
            return [calls(*asks), *later][turn]

        return Agent(
            "first", provider=FakeLLM(*[model] * 3), tools=[child.as_tool("ask", "Ask.")],
            hooks=[*first_hooks, death], **options,
        )  # fmt: skip

    with contextlib.suppress(Killed):  # after the first reply, each child's four records and
        await process(3 + count * 5, [], []).arun("go", run_id="r1")  # its result
    ended = [log for log in journal._runs.values() if isinstance(log[-1].event, RunFinished)]
    assert len(ended) == count

    processor = SpanProcessor()
    processor.on_end = on_end
    child_sink, first_sink = sinks(), sinks()
    child_sink.provider.add_span_processor(processor)
    hook = child_sink.hook(journal=journal, timeout_s=own)
    worked: list[Any] = []
    submit = hook._worker.submit
    hook._worker.submit = lambda work: (worked.append(work), submit(work))[1]
    agent = process(None, [first_sink.hook(journal=journal, timeout_s=first)], [hook])
    async with asyncio.timeout(6 * TIMEOUT_S):
        return await agent.arun(run_id="r1"), child_sink, hook, worked


@pytest.mark.asyncio
async def test_a_childs_log_that_never_loads_costs_the_first_run_its_own_timeout(sinks):
    """The other hook would wait 1,000 s for its journal. The first run's hook has 0.2 s."""
    free = asyncio.Event()

    class Stuck(MemoryJournal):
        async def load(self, run_id):
            await free.wait()
            return []

    agent = Agent(MODEL, provider=FakeLLM())
    hook = sinks().hook(journal=Stuck(), timeout_s=1000.0)
    async with asyncio.timeout(TIMEOUT_S):
        with contextlib.suppress(Exception):
            await hook._send_run_again("k1", agent, None, time.monotonic() + 0.2)
    free.set()


@pytest.mark.asyncio
async def test_two_agents_alike_that_trace_differently_are_refused(sinks):
    """One agent for each tenant, with the same model, prompt and tools, and only the first one's hook records texts. The log cannot say whose run it is, and the first one's backend was sent the second one's texts."""
    journal, first, second = MemoryJournal(), sinks(), sinks()

    def tenant(sink: Any, content: bool) -> Agent:
        hook = sink.hook(journal=journal, capture_content=content)
        return Agent(MODEL, provider=FakeLLM(reply("ok")), journal=journal, hooks=[hook])

    loud, quiet = tenant(first, True), tenant(second, False)
    assert (await quiet.arun("secret", run_id="k1")).ok
    with pytest.raises(ConfigError, match="pass the run's own agent alone"):
        await export_with_children([loud, quiet], "k1")
    assert first.spans() == []
    assert list(await export_with_children(quiet, "k1")) == ["k1"]
    assert list(await export_with_children([quiet, tenant(second, False)], "k1")) == ["k1"]


@pytest.mark.asyncio
@pytest.mark.proof(OWN_SETTINGS_CLAIM)
async def test_a_run_is_sent_only_under_the_settings_of_its_own_agent(sinks, caplog):
    """Two agents on one journal, and only the first one's hook records texts. A run of the second is refused under the first one's settings, and nothing of it is sent. Given both, as to a scan, the export takes the run's own agent. A process that takes over a run of the first agent, which asked the second one, sends each of the two runs through its own agent's hook. The agent behind a tool is checked too: when it is another one by now, the runs of the old one are left out, with a warning, by the export and by the process that takes the first run over."""
    journal = MemoryJournal()

    def make(
        name: str, sink: Any, content: bool, *tools: Any, script: Any = (), dies: int | None = None
    ) -> Agent:
        hook = sink.hook(journal=journal, agent_name=name, capture_content=content)
        hooks = [hook, DiesAt(dies)]
        return Agent(name, provider=FakeLLM(*script), tools=tools, journal=journal, hooks=hooks)

    open_sink, private_sink = sinks(), sinks()
    private = make("private", private_sink, False, script=[reply("ok")] * 3)
    asks = calls(call("ask", {"input": "secret"}, id="c1"))
    ask_private = private.as_tool("ask", "Ask.")
    async with asyncio.timeout(TIMEOUT_S):
        assert (await private.arun("secret", run_id="k1")).ok
        for run_id in ("r0", "r1"):  # each dies at the tool's result: the private run has ended
            with contextlib.suppress(Killed):
                boss = make("boss", sinks(), True, ask_private, script=[asks], dies=4)
                await boss.arun("go", run_id=run_id)
        already = len(private_sink.spans())
        nosy = make("nosy", open_sink, True, script=[reply("ok")])
        with pytest.raises(ConfigError, match=r"no agent given .* configuration that run 'k1'"):
            await export_with_children(nosy, "k1")
        assert open_sink.spans() == [] and len(private_sink.spans()) == already
        assert list(await export_with_children([nosy, private], "k1")) == ["k1"]
        assert open_sink.spans() == [] and len(private_sink.spans()) == already + 3
        with pytest.raises(ConfigError, match="share one journal"):
            other = Agent("other", provider=FakeLLM(), hooks=[sinks().hook()])
            await export_with_children([private, other], "k1")
        same_sink, already = sinks(), len(private_sink.spans())
        asks_again = make("private", private_sink, False).as_tool("ask", "Ask.")  # a new process
        same = make("boss", same_sink, True, asks_again, script=[reply("done")])
        assert (await same.arun(run_id="r0")).ok
        assert {s.attributes["meshloop.run.id"] for s in same_sink.spans()} == {"r0"}
        assert len(private_sink.spans()) == already + 2  # the run span and the segment
        assert "secret" not in "".join(s.to_json() for s in private_sink.spans())
        assert warnings_from_otel(caplog) == []
        # The same tool runs the nosy agent now.
        after = make("boss", sinks(), True, nosy.as_tool("ask", "Ask."), script=[reply("done")])
        assert (await after.arun(run_id="r1")).ok
        assert list(await export_with_children(after, "r1")) == ["r1"]
    assert open_sink.spans() == []
    taken_over, exported = warnings_from_otel(caplog)
    assert "has other settings now" in taken_over and "has other settings now" in exported


@pytest.mark.asyncio
@pytest.mark.proof(KILLED_CHILDREN_CLAIM)
async def test_an_export_with_children_brings_back_every_call_a_kill_lost(sinks):
    """The kill lands after any record, the last one too, and nothing the process did had arrived. export_with_children sends the run and the four that its tools and theirs started, each whole and linked to its call. Then the cost keys of the five traces, with what the tools say that they spent themselves, are the cost of the first run, which holds the others' cost."""
    async with asyncio.timeout(20 * TIMEOUT_S):
        whole = await records_of_a_whole_run(sinks)
        for dies in range(2, whole + 1, 5):
            office = Office(sinks)
            await office.die(dies, lambda span: False)
            result, _ = await office.finish()
            kept = {span.context.span_id: span for span in office.sent + await office.exported()}
            spans = list(kept.values())
            assert orphans(spans) == [] and len(run_spans(spans)) == len(trace_ids(spans)) == 5
            linked = [
                link.context.span_id in kept for run in run_spans(spans) for link in run.links
            ]
            assert linked == [True] * 4
            models = sum(s.attributes.get("gen_ai.usage.cost", 0) for s in spans)
            looks = sum(s.attributes["meshloop.usage.cost_usd"] for s in spans if "look" in s.name)
            assert models + looks == pytest.approx(result.cost_usd, rel=1e-12)


@pytest.mark.asyncio
async def test_with_resend_calls_a_trace_repairs_itself_when_its_run_goes_on(sinks):
    """For a backend that keeps one span for each id. Whatever the killed process had sent, the process that goes on sends the calls of the past too, those of the children included, so the trace is the export's, call for call, with no export. The metrics hold only the calls this process made and the time it took."""
    async with asyncio.timeout(20 * TIMEOUT_S):
        whole = await records_of_a_whole_run(sinks)
        for dies in range(1, whole, 3):
            office = Office(sinks)
            await office.die(dies, lambda span: False, resend_calls=True)
            office.make_older(1000.0)  # so what the killed process took cannot be missed below
            before = office.replies()
            result, sink = await office.finish(resend_calls=True)
            assert result.ok
            sent = {s["id"]: s | {"parent": None} for s in shape(office.sent)}
            assert sent == {s["id"]: s | {"parent": None} for s in shape(await office.exported())}
            measured = sum(
                point.count
                for point in sink.points("gen_ai.client.token.usage")
                if point.attributes["gen_ai.token.type"] == "input"
            )
            assert measured == office.replies() - before
            took = sum(p.sum for p in sink.points("gen_ai.client.operation.duration"))
            assert took < 500, dies


@pytest.mark.asyncio
async def test_a_childs_log_that_cannot_be_read_costs_the_run_nothing(sinks, caplog):
    """The process that goes on with a run cannot read the log of an agent its tool ran: the disk fails, or does not answer. The run ends all the same, its own trace is whole, the other child's structure is sent, and one warning names the function that sends the rest."""

    async def fails(run_id):
        raise LogError("disk on fire")

    async def hangs(run_id):
        await asyncio.Event().wait()

    for broken in (fails, hangs):
        caplog.clear()
        office = Office(sinks)
        async with asyncio.timeout(4 * TIMEOUT_S):
            whole = await records_of_a_whole_run(sinks)
            await office.die(whole - 2, without_parent)  # both children have ended
            boss, sink, _ = office.open(timeout_s=1.0 if broken is hangs else TIMEOUT_S)
            behind = boss.toolbox.get("ask_clerk").agent
            journal = behind.hooks[0]._journal
            first = list(journal._runs)[1]  # after r1: the first run of the clerk
            real = journal.load

            class Partly(MemoryJournal):
                async def load(self, run_id, broken=broken, first=first, real=real):
                    return await (broken if run_id == first else real)(run_id)

            behind.hooks[0]._journal = Partly()
            with caplog.at_level(logging.WARNING, logger="meshloop.otel"):
                assert (await boss.arun(run_id="r1")).ok
        (warning,) = warnings_from_otel(caplog)
        assert "export_with_children" in warning
        spans = received(sink.spans())
        assert orphans(spans) == []
        clerks = [s for s in run_spans(spans) if s.attributes["gen_ai.agent.name"] == "clerk"]
        assert len(clerks) == (1 if broken is fails else 0)


@pytest.mark.asyncio
async def test_an_agent_that_is_not_traced_is_not_traced_by_the_one_that_runs_it(sinks):
    """The agent behind a tool has no tracing hook, or one with no journal=. A process that takes the first run over sends nothing of the other's run, and an export leaves it out. An export for an agent with no hook at all, or of a run nobody knows, says so."""
    journal = MemoryJournal()
    for hooks in ([], [sinks().hook()]):
        child = Agent("m", provider=FakeLLM(*[reply("ok")] * 2), journal=journal, hooks=hooks)
        tools = [child.as_tool("ask", "Ask.")]
        script = [calls(call("ask", {"input": "x"}, id="c1")), reply("done")]
        run_id = f"r{len(hooks)}"
        async with asyncio.timeout(TIMEOUT_S):
            with contextlib.suppress(Killed):
                dying = Agent(
                    "m", provider=FakeLLM(*script), tools=tools, journal=journal, hooks=[DiesAt(5)]
                )
                await dying.arun("go", run_id=run_id)
            live = sinks()
            agent = Agent(
                "m", provider=FakeLLM(script[-1]), tools=tools, journal=journal,
                hooks=[live.hook(journal=journal)],
            )  # fmt: skip
            assert (await agent.arun(run_id=run_id)).ok
        assert len(trace_ids(live.spans())) == 1
        if not hooks:
            assert list(await export_with_children(agent, run_id)) == [run_id]
            with pytest.raises(ConfigError, match="no agent here has one"):
                await export_with_children(child, run_id)
        with pytest.raises(ValueError, match="no run 'nobody'"):
            await export_with_children(agent, "nobody")


@pytest.mark.asyncio
@pytest.mark.parametrize("new_process", [True, False])
async def test_each_process_that_takes_over_after_an_outage_sends_one_more_equal_root(
    sinks, tmp_path, new_process: bool
):
    """What ADR 0004 says a backend may receive. A run meets four outages and is then answered. When each retry is a new process (a cron job, say), every one sends the run span: five copies, not two, and all are one span (same ids, time, name and attributes; the resource is each process's own), with no cost on any. When one process with one hook makes all the tries, it sends one."""
    down = ProviderError("HTTP 503", status=503, retryable=True)
    live, copies = sinks(), []
    hook = live.hook(journal=JsonlJournal(tmp_path))
    async with asyncio.timeout(TIMEOUT_S):
        for attempt, says in enumerate([down] * 4 + [reply(ANSWER)]):
            if new_process:
                live = sinks()
                hook = live.hook(journal=JsonlJournal(tmp_path))
            agent = refund_agent(FakeLLM(says), JsonlJournal(tmp_path), hook)
            done = await agent.arun(QUESTION if attempt == 0 else None, run_id="r1")
            assert done.ok is (attempt == 4)
            if new_process or done.ok:
                copies += run_spans(live.spans())
    assert len(copies) == (5 if new_process else 1)
    assert len({span.to_json() for span in copies}) == 1
    assert not {"gen_ai.usage.cost", "operation.cost"} & set(copies[0].attributes)


@pytest.mark.asyncio
async def test_a_side_effect_cut_off_by_its_timeout_pauses_and_resumes_in_one_trace(sinks):
    """A side-effecting call passes its timeout: nobody knows whether it took effect. The segment ends with outcome_unknown and a cut_off span, sent at the pause (no other call of the turn could still be asked about); a person's report starts the next segment, and the spans equal the export's."""

    @tool(side_effect=True, timeout_s=0.05)
    async def send_email(to: str) -> str:
        """Send an email."""
        await asyncio.sleep(5)
        return "sent"

    live, after = sinks(), sinks()
    script = FakeLLM(calls(call("send_email", {"to": "a@example.com"}, id="c1")), reply("Sent."))
    journal = MemoryJournal()
    agent = refund_agent(script, journal, live.hook(), tools=[send_email])
    async with asyncio.timeout(TIMEOUT_S):
        paused = await agent.arun(QUESTION, run_id="r1")
        assert len(roots(live.spans())) == 1  # the pause's segment is sent at the pause
        done = await agent.arun(run_id="r1", outcomes={"c1": "Sent: message id 4711"})
        export_run(await journal.load("r1"), tracer_provider=after.provider)
    assert paused.stop_reason is StopReason.OUTCOME_UNKNOWN and done.ok
    assert shape(live.spans()) == shape(after.spans())
    first, second = roots(live.spans())
    assert first.attributes["meshloop.run.stop_reason"] == "outcome_unknown"
    assert [e.name for e in first.events] == ["meshloop.outcome.requested"]
    assert [e.name for e in second.events] == ["meshloop.outcome.reported"]
    (cut,) = named(live.spans(), "execute_tool send_email")
    assert cut.attributes["error.type"] == "cut_off" and cut.end_time == cut.start_time


@pytest.mark.asyncio
@pytest.mark.parametrize("in_turn", [True, False], ids=["one at a time", "at once"])
@pytest.mark.parametrize("email_first", [True, False], ids=["email first", "charge first"])
async def test_an_outcome_pause_is_sent_while_the_run_waits(sinks, email_first, in_turn):
    """An email (a side effect) and a charge (an idempotent side effect) both pass their timeouts in one turn. Only the email needs a person; the charge will simply run again. With the charge asked for after the email, the log cannot show at the email's request that no request follows for the charge, and run_paused does. In every order the segment is sent at the pause and ends at the request's time, and live and export agree."""
    attempts = 0

    @tool(side_effect=True, timeout_s=0.05)
    async def send_email(to: str) -> str:
        """Send an email."""
        await asyncio.sleep(5)
        return "sent"

    @tool(side_effect=True, idempotent=True, timeout_s=0.05)
    async def charge(cents: int) -> str:
        """Charge a card; a repeat with the same key is dropped."""
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            await asyncio.sleep(5)
        return "charged"

    email = call("send_email", {"to": "a@example.com"}, id="e1")
    card = call("charge", {"cents": 2500}, id="k1")
    script = FakeLLM(calls(*((email, card) if email_first else (card, email))), reply("Done."))
    live, after = sinks(), sinks()
    journal = MemoryJournal()
    agent = refund_agent(
        script,
        journal,
        live.hook(journal=journal),
        tools=[send_email, charge],
        sequential_side_effects=in_turn,
    )
    async with asyncio.timeout(TIMEOUT_S):
        paused = await agent.arun(QUESTION, run_id="r1")
        sent_at_pause = len(roots(live.spans()))
        done = await agent.arun(run_id="r1", outcomes={"e1": "Sent: message id 4711"})
        log = await journal.load("r1")
    export_run(log, tracer_provider=after.provider)
    assert paused.stop_reason is StopReason.OUTCOME_UNKNOWN and done.ok
    assert sent_at_pause == 1
    assert shape(live.spans()) == shape(after.spans())
    request = next(r for r in log if isinstance(r.event, OutcomeRequested))
    assert roots(live.spans())[0].end_time == ns(request.at)


@pytest.mark.asyncio
async def test_cancelling_a_run_while_the_hook_reads_history_cancels_it(sinks):
    """The hook reads a resumed run's log, and the caller cancels the task meanwhile. The CancelledError goes through (a hook must never swallow it), the hook keeps nothing half made, and a later resume still traces the run."""
    live = sinks()
    store = MemoryJournal()
    reading, gate = asyncio.Event(), asyncio.Event()

    class SlowHistory:
        """The hook's view of the journal: reading waits for the gate."""

        async def load(self, run_id):
            reading.set()
            await gate.wait()
            return await store.load(run_id)

        async def append(self, run_id, record):
            await store.append(run_id, record)

    script = refund_script()
    async with asyncio.timeout(TIMEOUT_S):
        await refund_agent(script, store).arun(QUESTION, run_id="r1")  # paused, untraced
        hook = live.hook(journal=SlowHistory())
        agent = refund_agent(script, store, hook)
        task = asyncio.create_task(agent.arun(run_id="r1", approvals={"c2": True}))
        await reading.wait()  # the decision is stored, and the hook is reading the log
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert hook._runs == {} and live.spans() == []
        gate.set()
        done = await refund_agent(script, store, hook).arun(run_id="r1")
    assert done.ok
    first, second = roots(live.spans())  # both sent here: nothing traced the first one before
    assert [s.attributes["meshloop.run.segment"] for s in (first, second)] == [1, 2]
    assert sorted(s.name for s in live.spans() if s not in (first, second)) == [
        "chat llama-3.3-70b-versatile",
        "execute_tool lookup_order",
        "execute_tool refund",
        "run",
    ]


class BrokenTracing:
    """A tracer provider whose tracer raises when it starts the spans ``breaks`` picks, as a
    broken SDK or exporter can. (A span processor that raises no longer shows the hook a
    failure: newer SDKs, 1.46 among them, catch and log it themselves.)"""

    def __init__(self, provider: Any, breaks: Any) -> None:
        self.provider, self.breaks = provider, breaks

    def get_tracer(self, *args: Any, **kwargs: Any) -> Any:
        return BrokenTracer(self.provider.get_tracer(*args, **kwargs), self.breaks)


class BrokenTracer:
    def __init__(self, tracer: Any, breaks: Any) -> None:
        self.tracer, self.breaks = tracer, breaks

    def start_span(self, name: str, *args: Any, **kwargs: Any) -> Any:
        if self.breaks(name):
            raise RuntimeError("the exporter is down")
        return self.tracer.start_span(name, *args, **kwargs)


@pytest.mark.asyncio
async def test_broken_telemetry_never_stops_a_run(sinks, caplog):
    """A tracer that raises on every span: the run still finishes with its answer, the hook logs one warning, and stays quiet for the rest of that run."""
    live = sinks()
    broken = BrokenTracing(live.provider, lambda name: True)
    hook = OpenTelemetryHooks(tracer_provider=broken, meter_provider=live.meters)
    agent = refund_agent(refund_script(), MemoryJournal(), hook, approve=lambda c, x: True)
    with caplog.at_level(logging.WARNING, logger="meshloop.otel"):
        async with asyncio.timeout(TIMEOUT_S):
            result = await agent.arun(QUESTION, run_id="r1")
    assert result.ok and result.answer == ANSWER
    warnings = warnings_from_otel(caplog)
    assert len(warnings) == 1 and "tracing run 'r1' failed" in warnings[0]


@pytest.mark.asyncio
async def test_a_failure_ends_the_open_segment_as_the_fold_knows_it(sinks, caplog):
    """The tracer fails on the first tool span. The hook gives up on the run, but first ends its segment as the fold knows it: at the time of the failing record, with the usage of the model call before it, not a bare end. One warning, and the run finishes."""
    live = sinks()
    broken = BrokenTracing(live.provider, lambda name: name.startswith("execute_tool"))
    hook = OpenTelemetryHooks(tracer_provider=broken, meter_provider=live.meters)
    journal = MemoryJournal()
    script = FakeLLM(
        calls(call("lookup_order", {"order": 7}, id="c1"), usage=TURN_1), reply(ANSWER)
    )
    agent = refund_agent(script, journal, hook)
    with caplog.at_level(logging.WARNING, logger="meshloop.otel"):
        async with asyncio.timeout(TIMEOUT_S):
            assert (await agent.arun(QUESTION, run_id="r1")).ok
            log = await journal.load("r1")
    (root,) = roots(live.spans())
    failing = next(r for r in log if isinstance(r.event, ToolFinished))
    assert root.end_time == ns(failing.at)
    assert root.attributes["gen_ai.usage.input_tokens"] == 900
    assert len(warnings_from_otel(caplog)) == 1


@pytest.mark.asyncio
async def test_a_journal_that_cannot_be_read_costs_the_spans_not_the_run(sinks, caplog):
    """The hook must read a resumed run's log and the read fails: the run still finishes, and the warning says why there are no spans."""

    class Unreadable(MemoryJournal):
        async def load(self, run_id):
            raise LogError("disk on fire")

    live = sinks()
    store = MemoryJournal()
    script = refund_script()
    async with asyncio.timeout(TIMEOUT_S):
        await refund_agent(script, store).arun(QUESTION, run_id="r1")
        agent = refund_agent(script, store, live.hook(journal=Unreadable()))
        with caplog.at_level(logging.WARNING, logger="meshloop.otel"):
            done = await agent.arun(run_id="r1", approvals={"c2": True})
    assert done.ok and live.spans() == []
    assert len(warnings_from_otel(caplog)) == 1


HUNG_S = 0.5  # what a hook waits for something that never answers, in the tests below


HANG_CLAIM = (
    "tracing that hangs, once or again and again, costs a run one timeout for its exporter and one "
    "for its journal, a hundredth of one for each hang after that, and never the run"
)


@pytest.mark.proof(HANG_CLAIM)
@pytest.mark.asyncio
async def test_a_journal_that_hangs_costs_the_spans_not_the_run(sinks, caplog):
    """The hook's read of a resumed run's log never returns: a hung disk, say. The hook waits for it timeout_s and gives up on tracing the run, with one warning that says why, and the run finishes."""

    class Hangs(MemoryJournal):
        async def load(self, run_id):
            await asyncio.Event().wait()

    live = sinks()
    store, script = MemoryJournal(), refund_script()
    async with asyncio.timeout(4 * TIMEOUT_S):
        await refund_agent(script, store).arun(QUESTION, run_id="r1")
        agent = refund_agent(script, store, live.hook(journal=Hangs(), timeout_s=HUNG_S))
        with caplog.at_level(logging.WARNING, logger="meshloop.otel"):
            done = await agent.arun(run_id="r1", approvals={"c2": True})
    assert done.ok and live.spans() == []
    (warning,) = warnings_from_otel(caplog)
    assert "tracing run 'r1' failed" in warning
    assert "the journal did not answer within 0.5 s" in caplog.text


class HangingExporter:
    """An exporter that does not come back until it is let go: a backend that takes the
    connection and never answers, behind a SimpleSpanProcessor."""

    def __init__(self) -> None:
        self.free, self.names = threading.Event(), []

    def export(self, spans):
        self.free.wait()
        self.names += [span.name for span in spans]

    def shutdown(self):
        self.free.set()


@pytest.mark.proof(HANG_CLAIM)
@pytest.mark.asyncio
async def test_an_exporter_that_hangs_holds_the_hooks_thread_and_not_the_run(sinks, caplog):
    """The first span never comes back from its exporter. The run waits for it once, at most timeout_s, and goes on; the hook warns once, and until the exporter answers it holds up no other run and no close(). When it answers, the hook traces again: the run it lost sight of is read back from journal=, and its trace is whole but for the calls it could not show."""
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor

    live, exporter = sinks(), HangingExporter()
    live.provider.add_span_processor(SimpleSpanProcessor(exporter))
    journal = MemoryJournal()
    hook = live.hook(journal=journal, timeout_s=HUNG_S)
    script = FakeLLM(
        *[calls(call("refund", {"order": 7, "amount_usd": 25}, id="c2"))] * 2, *[reply(ANSWER)] * 2
    )
    agent = refund_agent(script, journal, hook)
    try:
        with caplog.at_level(logging.WARNING, logger="meshloop.otel"):
            async with asyncio.timeout(4 * TIMEOUT_S):
                assert (await agent.arun(QUESTION, run_id="a")).paused
                assert (await agent.arun(QUESTION, run_id="b")).paused
                (warning,) = warnings_from_otel(caplog)
                assert "did not answer within 0.5 s at record 0 of run 'a'" in warning
                hook.close()
        assert "close() gave up after 0.5 s" in warnings_from_otel(caplog)[1]
    finally:
        exporter.free.set()
    hook._timeout_s = TIMEOUT_S  # from here on nothing hangs, and a slow machine is no failure
    hook._wary.clear()
    async with asyncio.timeout(4 * TIMEOUT_S):
        await asyncio.wrap_future(hook._held)
        for run_id in ("a", "b"):
            assert (await agent.arun(run_id=run_id, approvals={"c2": True})).ok
        for run_id in ("a", "b"):
            after = sinks()
            export_run(await journal.load(run_id), tracer_provider=after.provider)
            sent = {
                s["id"]: {**s, "parent": None}
                for s in shape(received(of_run(live.spans(), run_id)))
            }
            whole = {s["id"]: {**s, "parent": None} for s in shape(after.spans())}
            assert sent.items() <= whole.items()
            # The first model call was made while the exporter hung: only the export has it.
            assert [whole[i]["name"] for i in whole.keys() - sent.keys()] == [
                "chat llama-3.3-70b-versatile"
            ]
    assert len(warnings_from_otel(caplog)) == 2


@pytest.mark.proof(HANG_CLAIM)
@pytest.mark.asyncio
async def test_an_exporter_that_hangs_again_and_again_costs_a_run_one_timeout(sinks, caplog):
    """An exporter behind a dead backend gives up after a while and hangs again on the next span, so each hang ends before the run's next record. The run waits timeout_s for the first and a hundredth of it for each later one, and the warnings thin out. The next run has its own patience: nothing says that the backend is still down."""
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor

    class GivesUp:
        """Answers each span only once the hook has stopped waiting for it."""

        def __init__(self) -> None:
            self.given_up = threading.Semaphore(0)

        def export(self, spans):
            self.given_up.acquire(timeout=2 * TIMEOUT_S)

        def shutdown(self):
            pass

    live, exporter, waits = sinks(), GivesUp(), []
    live.provider.add_span_processor(SimpleSpanProcessor(exporter))
    journal = MemoryJournal()

    class Watched(OpenTelemetryHooks):
        def _warn_of_hang(self, run_id, record, waited_s):
            waits.append((run_id, waited_s))
            super()._warn_of_hang(run_id, record, waited_s)
            exporter.given_up.release()

    hook = Watched(tracer_provider=live.provider, journal=journal, timeout_s=HUNG_S)

    def hang_again() -> None:
        while exporter.given_up.acquire(blocking=False):
            pass  # one too many on a slow machine, and the next span would not hang

    async def until_it_gave_up() -> None:
        while hook._held is not None and not hook._held.done():
            exporter.given_up.release()  # a job can send more than one span
            await asyncio.sleep(0.001)
        hang_again()

    @tool
    async def slow_lookup(order: int) -> str:
        """Look an order up, which takes longer than the exporter needs to give up."""
        await until_it_gave_up()
        return f"order {order}"

    steps = [calls(call("slow_lookup", {"order": n}, id=f"c{n}")) for n in range(6)]
    agent = refund_agent(FakeLLM(*[*steps, reply(ANSWER)] * 3), journal, hook, tools=[slow_lookup])
    total = 0
    with caplog.at_level(logging.WARNING, logger="meshloop.otel"):
        async with asyncio.timeout(8 * TIMEOUT_S):
            for run_id in ("a", "b", "a"):  # the last one takes the id of a run that was deleted
                journal._runs.pop(run_id, None)
                assert (await agent.arun(QUESTION, run_id=run_id)).ok
                await until_it_gave_up()
                assert {run for run, _ in waits} == {run_id}
                first, *later = [waited for _, waited in waits]
                assert first == HUNG_S and len(later) >= 3, waits
                assert later == [pytest.approx(HUNG_S / 100)] * len(later)
                total += len(waits)
                waits.clear()
                # A hang may have hidden the run's end from the hook, which then holds the run
                # open, and rightly refuses another one with its id. So it lets go of it here.
                exporter.given_up.release(1000)
                hook.close()
                hang_again()
    assert len(warnings_from_otel(caplog)) == total.bit_length()  # the 1st, 2nd, 4th...
    exporter.given_up.release(1000)


def slow_to_load(kind: str, folder: Path, free: threading.Event, asked: list[str]) -> Any:
    """A journal of files whose disk does not answer a read until ``free`` is set."""
    if kind == "jsonl":
        base, where = JsonlJournal, folder
    else:
        base, where = SqliteJournal, folder / "runs.db"

    class Stuck(base):
        def _load(self, run_id, *after):
            asked.append(run_id)
            free.wait()
            return super()._load(run_id, *after)

    return Stuck(where)


@pytest.mark.proof(HANG_CLAIM)
@pytest.mark.parametrize("kind", ["jsonl", "sqlite"])
@pytest.mark.parametrize("how", ["agent.run", "asyncio.run"])
def test_a_disk_that_hangs_holds_neither_agent_run_nor_asyncio_run(sinks, tmp_path, kind, how):
    """The hook reads its journal's files on another disk, which stops answering. asyncio.run, and agent.run on it, wait for every task that is left, and a file journal's own load waits for its thread even when it is cancelled. So the hook does not leave such a load behind: the caller has the answer while the read still hangs."""
    store, free, asked, late = MemoryJournal(), threading.Event(), [], []
    script = refund_script()
    refund_agent(script, store).run(QUESTION, run_id="r1")
    stuck = slow_to_load(kind, tmp_path, free, asked)
    agent = refund_agent(script, store, sinks().hook(journal=stuck, timeout_s=HUNG_S))
    # Only so that a hook that does wait fails this test, instead of holding it up for ever.
    rescue = threading.Timer(2 * TIMEOUT_S, lambda: (late.append(True), free.set()))
    rescue.start()
    try:
        if how == "agent.run":
            done = agent.run(run_id="r1", approvals={"c2": True})
        else:
            done = asyncio.run(agent.arun(run_id="r1", approvals={"c2": True}))
        assert done.ok and asked == ["r1"]
        assert late == []
    finally:
        rescue.cancel()
        free.set()
        if kind == "sqlite":
            stuck.close()


@pytest.mark.asyncio
async def test_a_disk_that_never_answers_does_not_collect_threads(sinks, tmp_path, caplog):
    """Each run that is resumed asks the hook to read its log. With four reads stuck the hook starts no fifth, and that run waits for nothing. Once the disk answers, the hook reads again."""
    store, free, asked = MemoryJournal(), threading.Event(), []
    script = FakeLLM(
        *[calls(call("refund", {"order": 7, "amount_usd": 25}, id="c2"))] * 7, *[reply(ANSWER)] * 7
    )
    before = refund_agent(script, store, on_event=None)
    stuck = slow_to_load("jsonl", tmp_path, free, asked)
    live = sinks()
    hook = live.hook(journal=stuck, timeout_s=HUNG_S)
    agent = refund_agent(script, store, hook)
    try:
        with caplog.at_level(logging.WARNING, logger="meshloop.otel"):
            async with asyncio.timeout(4 * TIMEOUT_S):
                for n in range(7):
                    await before.arun(QUESTION, run_id=f"r{n}")
                    for record in await store.load(f"r{n}"):
                        await stuck.append(f"r{n}", record)
                asked.clear()
                for n in range(6):
                    assert (await agent.arun(run_id=f"r{n}", approvals={"c2": True})).ok
        assert asked == ["r0", "r1", "r2", "r3"]
        assert "the journal has not answered 4 earlier reads" in caplog.text
    finally:
        free.set()
    for thread in hook._reader._late:
        thread.join(TIMEOUT_S)
    hook._timeout_s = TIMEOUT_S
    async with asyncio.timeout(4 * TIMEOUT_S):
        assert (await hook._read(stuck, "r6", TIMEOUT_S))[0].event.run_id == "r6"
        assert await hook._read(stuck, "nobody", TIMEOUT_S) == []


@pytest.mark.asyncio
async def test_a_journal_with_a_load_of_its_own_is_read_through_it(sinks, tmp_path):
    """A subclass of a file journal may do more in load than read a file: here it takes a prefix off the run id. The hook uses that load, not the file reader under it."""

    class Prefixed(JsonlJournal):
        async def load(self, run_id):
            return await super().load(run_id.removeprefix("shop/"))

    plain = JsonlJournal(tmp_path, full_fsync=False)
    async with asyncio.timeout(TIMEOUT_S):
        for record in golden():
            await plain.append("golden-v1", record)
        hook = sinks().hook(journal=Prefixed(tmp_path))
        log = await hook._read(hook._journal, "shop/golden-v1", TIMEOUT_S)
    assert len(log) == len(golden())


def test_a_process_whose_journal_hangs_can_still_exit(tmp_path):
    """The read that hangs is on a daemon thread, not on the journal's own threads, which the interpreter waits for when it exits."""
    pytest.importorskip("opentelemetry.sdk")
    done = run_child(
        """
import sys, threading
from opentelemetry.sdk.trace import TracerProvider
from meshloop import Agent, JsonlJournal, MemoryJournal, tool
from meshloop.otel import OpenTelemetryHooks
from meshloop.testing import FakeLLM, call, calls, reply

class Hangs(JsonlJournal):
    def _load(self, run_id):
        threading.Event().wait()

@tool(requires_approval=True)
def pay() -> str:
    "Pay."
    return "paid"

store, script = MemoryJournal(), FakeLLM(calls(call("pay", id="c1")), reply("done"))
Agent("m", provider=script, tools=[pay], journal=store).run("go", run_id="r1")
hook = OpenTelemetryHooks(
    tracer_provider=TracerProvider(), journal=Hangs(sys.argv[1]), timeout_s=0.2)
agent = Agent("m", provider=script, tools=[pay], journal=store, hooks=[hook])
print(agent.run(run_id="r1", approvals={"c1": True}).answer)
""",
        tmp_path,
    )
    assert (done.returncode, done.stdout.strip()) == (0, "done"), done.stderr


# ---- a hook that lost its run ---------------------------------------------------------------


class LoopJournal:
    """A journal that can only be read on the event loop, as one over a network is."""

    def __init__(self, inner: Any) -> None:
        self.inner = inner

    async def load(self, run_id):
        return await self.inner.load(run_id)

    async def append(self, run_id, record):
        await self.inner.append(run_id, record)

    def lease(self, run_id):
        return self.inner.lease(run_id)


async def run_that_moved_on(live, journal: Any, hook: Any, *, finish: bool = True) -> None:
    """``hook``'s process loses run r1 in the middle of a tool call (its task is cancelled, as when
    a lease is lost), and another process finishes the run unless ``finish`` is False."""
    slow_lookup, inside, gate = gated_lookup()
    ask = calls(call("slow_lookup", {"order": 7}, id="c1"), usage=TURN_1, cost_usd=0.0011)
    mine = refund_agent(FakeLLM(ask), journal, hook, tools=[slow_lookup])
    lost = asyncio.create_task(mine.arun(QUESTION, run_id="r1"))
    await inside.get()
    lost.cancel()
    with contextlib.suppress(asyncio.CancelledError):
        await lost
    assert "r1" in hook._runs  # it does not know yet
    if finish:
        gate.set()
        script = FakeLLM(reply(ANSWER, usage=TURN_2, cost_usd=0.0004))
        other = refund_agent(script, journal, live.hook(journal=journal), tools=[slow_lookup])
        assert (await other.arun(run_id="r1")).ok


@pytest.mark.asyncio
@pytest.mark.parametrize("how", ["close", "aclose", "aclose on the loop", "max_runs"])
async def test_a_hook_that_lost_its_run_never_ends_a_finished_segment_short(sinks, how, caplog):
    """A process loses a run in the middle and stays alive. Another one finishes the run and sends the whole segment. Later the first one closes its hook, or needs the room for another run. It has the segment open as it last saw it, and a backend that keeps the last copy of a span would show that one. So the hook reads the log first, and what it sends equals what the other process sent: with the answer, the whole time and the whole cost, and no call that the other one made."""
    live, after = sinks(), sinks()
    journal = MemoryJournal() if "loop" not in how else LoopJournal(MemoryJournal())
    # Generous: a hook that needs the room gives the read a hundredth of this.
    hook = live.hook(journal=journal, max_runs=1, timeout_s=40 * TIMEOUT_S)
    with caplog.at_level(logging.WARNING, logger="meshloop.otel"):
        async with asyncio.timeout(4 * TIMEOUT_S):
            await run_that_moved_on(live, journal, hook)
            sent = len(live.spans())
            if how == "close":
                hook.close()
            elif how == "max_runs":
                other = refund_agent(FakeLLM(reply(ANSWER)), journal, hook)
                assert (await other.arun(QUESTION, run_id="r2")).ok
            else:
                await hook.aclose()
            export_run(await journal.load("r1"), tracer_provider=after.provider)
    (last,) = shape(of_run(live.spans()[sent:], "r1"))
    whole = {s["id"]: s for s in shape(after.spans())}
    assert last["attributes"]["meshloop.run.stop_reason"] == "answer"
    assert {**last, "parent": None} == {**whole[last["id"]], "parent": None}
    assert len(warnings_from_otel(caplog)) == (how == "max_runs")  # that max_runs is too low


@pytest.mark.asyncio
async def test_a_hook_that_closes_on_a_run_in_the_middle_says_its_segment_is_not_whole(sinks):
    """The same, but nobody went on with the run: there is no whole segment to spoil, and the calls that were sent need their parent. The hook sends the segment as far as the log goes, marked."""
    live = sinks()
    async with asyncio.timeout(TIMEOUT_S):
        journal = MemoryJournal()
        hook = live.hook(journal=journal)
        await run_that_moved_on(live, journal, hook, finish=False)
        hook.close()
    (segment,) = roots(live.spans())
    assert segment.attributes["meshloop.run.in_progress"] is True
    assert "meshloop.run.stop_reason" not in segment.attributes


@pytest.mark.asyncio
async def test_each_process_measures_only_its_own_part_of_a_segment(sinks):
    """The hook that lost its run measured the part it saw, and the other process the rest. Reading the log to the segment's end does not add the other's part to the first one's."""
    mine, other = sinks(), sinks()
    async with asyncio.timeout(TIMEOUT_S):
        journal = MemoryJournal()
        hook = mine.hook(journal=journal)
        await run_that_moved_on(other, journal, hook)
        log = await journal.load("r1")
        seen = len(hook._runs["r1"].trace.state.events)
        hook.close()
    (segment,) = roots(mine.spans())
    lived = (ns(log[seen - 1].at) - segment.start_time) / 1e9
    points = [
        point
        for point in mine.points("gen_ai.client.operation.duration")
        if point.attributes["gen_ai.operation.name"] == "invoke_agent"
    ]
    assert [(p.count, p.sum) for p in points] == [(1, pytest.approx(lived))]
    assert lived < (segment.end_time - segment.start_time) / 1e9


@pytest.mark.asyncio
async def test_a_close_whose_journal_hangs_still_sends_what_is_open(sinks, tmp_path, caplog):
    """The disk stops answering while the service stops. close() gives the read half of its time and sends the open segment as the hook saw it, with a warning that an export repairs it."""
    live, free, asked = sinks(), threading.Event(), []
    journal = MemoryJournal()
    hook = live.hook(journal=slow_to_load("jsonl", tmp_path, free, asked), timeout_s=TIMEOUT_S)
    try:
        async with asyncio.timeout(4 * TIMEOUT_S):
            await run_that_moved_on(sinks(), journal, hook)
        hook._timeout_s = 2 * HUNG_S
        with caplog.at_level(logging.WARNING, logger="meshloop.otel"):
            hook.close()
    finally:
        free.set()
    (segment,) = roots(live.spans())
    assert segment.attributes["meshloop.run.in_progress"] is True and asked == ["r1"]
    (warning,) = warnings_from_otel(caplog)
    assert "the log of run 'r1' could not be read" in warning
    # A run whose turn comes after the time is up is said, not dropped quietly.
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="meshloop.otel"):
        assert hook._log_now("r2", 0) == []
    assert len(warnings_from_otel(caplog)) == 1 and asked == ["r1"]


def test_a_close_at_exit_reads_the_log_too(tmp_path):
    """close() registered with atexit runs after the main thread is done, when a thread pool takes no more work, so a journal's own load may not. It still reads the log of the run it has open, and sends the segment as another process finished it."""
    pytest.importorskip("opentelemetry.sdk")
    done = run_child(
        """
import asyncio, atexit, sys
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import ConsoleSpanExporter, SimpleSpanProcessor
from meshloop import Agent, JsonlJournal, tool
from meshloop.otel import OpenTelemetryHooks
from meshloop.testing import FakeLLM, call, calls, reply

def shown(span):
    return f"{span.name} {span.attributes.get('meshloop.run.stop_reason')}\\n"

provider = TracerProvider(shutdown_on_exit=False)
provider.add_span_processor(SimpleSpanProcessor(ConsoleSpanExporter(formatter=shown)))
journal = JsonlJournal(sys.argv[1], full_fsync=False)
hook = OpenTelemetryHooks(tracer_provider=provider, journal=journal)
atexit.register(hook.close)
entered = asyncio.Event()

@tool
async def look() -> str:
    "Look."
    if not entered.is_set():
        entered.set()
        await asyncio.Event().wait()
    return "x"

async def main():
    lost = asyncio.create_task(Agent("m", provider=FakeLLM(calls(call("look", id="c1"))),
        tools=[look], journal=journal, hooks=[hook]).arun("go", run_id="r1"))
    await entered.wait()
    lost.cancel()
    await asyncio.wait([lost])
    other = Agent("m", provider=FakeLLM(reply("done")), tools=[look], journal=journal)
    print((await other.arun(run_id="r1")).answer)

asyncio.run(main())
""",
        tmp_path,
    )
    assert done.returncode == 0 and done.stderr == "", done.stderr
    assert done.stdout.splitlines()[-2:] == ["done", "invoke_agent answer"]


def test_a_process_whose_exporter_hangs_can_still_exit():
    """The hook's thread is a daemon: an exporter that never answers does not keep the process alive after the run gave its answer."""
    pytest.importorskip("opentelemetry.sdk")
    done = run_child(
        """
import threading
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor, SpanExporter
from meshloop import Agent
from meshloop.otel import OpenTelemetryHooks
from meshloop.testing import FakeLLM, reply

class Hangs(SpanExporter):
    def export(self, spans):
        threading.Event().wait()

provider = TracerProvider(shutdown_on_exit=False)
provider.add_span_processor(SimpleSpanProcessor(Hangs()))
hook = OpenTelemetryHooks(tracer_provider=provider, timeout_s=0.2)
print(Agent("m", provider=FakeLLM(reply("done")), hooks=[hook]).run("go").answer)
"""
    )
    assert (done.returncode, done.stdout.strip()) == (0, "done"), done.stderr


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs os.fork")
def test_a_hook_made_before_a_fork_traces_in_the_child():
    """A server forks its workers after the hook has traced something, so the hook's thread stays behind in the parent. The child starts one of its own."""
    pytest.importorskip("opentelemetry.sdk")
    done = run_child(
        """
import os
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import ConsoleSpanExporter, SimpleSpanProcessor
from meshloop import Agent
from meshloop.otel import OpenTelemetryHooks
from meshloop.testing import FakeLLM, reply

provider = TracerProvider(shutdown_on_exit=False)
provider.add_span_processor(SimpleSpanProcessor(ConsoleSpanExporter(formatter=lambda s: s.name + " ")))
hook = OpenTelemetryHooks(tracer_provider=provider, timeout_s=30)
agent = Agent("m", provider=FakeLLM(reply("one"), reply("two")), hooks=[hook])
agent.run("go")
child = os.fork()
if child == 0:
    agent.run("go")
    os._exit(0)
assert os.waitpid(child, 0)[1] == 0
"""
    )
    assert done.returncode == 0, done.stderr
    assert done.stdout.split().count("run") == 2, done.stdout


@pytest.mark.asyncio
@pytest.mark.parametrize("journal", ["none", "another"])
async def test_a_run_begun_elsewhere_without_its_journal_is_skipped_with_a_warning(
    sinks, caplog, journal
):
    """Without the agent's journal the hook cannot know the run's start (its nonce, hence its trace), so it records nothing for the run rather than spans in a wrong trace, and says so once."""
    live = sinks()
    store = MemoryJournal()
    script = refund_script()
    hook = live.hook() if journal == "none" else live.hook(journal=MemoryJournal())
    async with asyncio.timeout(TIMEOUT_S):
        await refund_agent(script, store).arun(QUESTION, run_id="r1")
        with caplog.at_level(logging.WARNING, logger="meshloop.otel"):
            done = await refund_agent(script, store, hook).arun(run_id="r1", approvals={"c2": True})
    assert done.ok and live.spans() == []
    assert len(warnings_from_otel(caplog)) == 1


@pytest.mark.asyncio
async def test_a_journal_that_holds_another_record_at_that_position_is_refused(sinks, caplog):
    """The hook's journal has a record at the right position, but another one: a second run with the same id lives there, and a person denied what this run's person approved. The hook records nothing for this run rather than rebuild it from the other's log, and says so once."""
    live = sinks()
    store, other = MemoryJournal(), MemoryJournal()
    async with asyncio.timeout(TIMEOUT_S):
        await refund_agent(refund_script(), store).arun(QUESTION, run_id="r1")
        elsewhere = refund_agent(refund_script(), other)
        await elsewhere.arun(QUESTION, run_id="r1")
        await elsewhere.arun(run_id="r1", approvals={"c2": False})
        hook = live.hook(journal=other)
        with caplog.at_level(logging.WARNING, logger="meshloop.otel"):
            agent = refund_agent(FakeLLM(reply(ANSWER)), store, hook)
            done = await agent.arun(run_id="r1", approvals={"c2": True})
        log = await store.load("r1")
    assert done.ok and live.spans() == []
    (warning,) = warnings_from_otel(caplog)
    resumed = next(r.seq for r in log if isinstance(r.event, ApprovalDecided))
    assert f"does not hold record {resumed} " in warning


@pytest.mark.asyncio
async def test_a_journal_that_holds_another_run_with_this_id_is_refused(sinks, caplog):
    """The hook traced this run from its start, so it knows the run's nonce. When it must read the rest from journal= and finds there the log of another run with this id, it refuses it even where the records match (a person made the same decision in both), rather than send this run's spans into the other run's trace."""
    live = sinks()
    store, other = MemoryJournal(), MemoryJournal()
    hook = live.hook(journal=other)
    async with asyncio.timeout(TIMEOUT_S):
        mine = refund_agent(refund_script(), store, hook)
        assert (await mine.arun(QUESTION, run_id="r1")).paused  # traced from its start
        elsewhere = refund_agent(refund_script(), other)
        await elsewhere.arun(QUESTION, run_id="r1")
        await elsewhere.arun(run_id="r1", approvals={"c2": True})
        with caplog.at_level(logging.WARNING, logger="meshloop.otel"):
            done = await mine.arun(run_id="r1", approvals={"c2": True})
        log = await store.load("r1")
    assert done.ok
    (warning,) = warnings_from_otel(caplog)
    resumed = next(r.seq for r in log if isinstance(r.event, ApprovalDecided))
    assert f"does not hold record {resumed} " in warning
    nonce = log[0].event.nonce
    assert trace_ids(live.spans()) == {run_trace_id("r1", nonce)}
    assert len(roots(live.spans())) == 1  # the segment before the pause, and nothing after


@pytest.mark.asyncio
async def test_a_runs_start_delivered_again_after_its_pause_is_a_repeat(sinks):
    """A caller that feeds on_event from a queue may deliver records again, late, after the hook let go of the run. The hook knows the run by its nonce, so its first record is a repeat, not a new run that took the id, and an earlier record is a repeat too: no segment opens."""
    live = sinks()
    journal = MemoryJournal()
    hook = live.hook(journal=journal)
    async with asyncio.timeout(TIMEOUT_S):
        agent = refund_agent(refund_script(), journal, hook)
        assert (await agent.arun(QUESTION, run_id="r1")).paused
        log = await journal.load("r1")
        for record in log[:2]:
            await hook.on_event("r1", record)
    assert hook._runs == {} and len(live.spans()) == 3  # the run span, the paused segment, a call


@pytest.mark.asyncio
async def test_a_different_record_where_the_hook_handled_one_is_a_conflict_after_it_let_go(
    sinks, caplog
):
    """The hook keeps a note of the last record of a run it let go of (here at close()). A different record at that position is another run with the id, or a rewritten log: the warning says so, rather than that the run reached the hook in the middle."""
    hook = sinks().hook()
    log = golden()
    async with asyncio.timeout(TIMEOUT_S):
        for record in log[:3]:  # up to the approval request
            await hook.on_event("golden-v1", record)
        hook.close()
        assert "golden-v1" in hook._done
        other = tool_finished(C1).model_copy(update={"call_id": "call_1", "output": "else"})
        with caplog.at_level(logging.WARNING, logger="meshloop.otel"):
            await hook.on_event("golden-v1", log[2].model_copy(update={"event": other}))
    (warning,) = warnings_from_otel(caplog)
    assert "two different runs with the id 'golden-v1'" in warning


@pytest.mark.asyncio
async def test_on_event_given_something_that_is_not_a_record_warns_and_goes_on(sinks, caplog):
    """on_event is public, and a caller may feed it from a queue: something that is not a Record is ignored with a warning, instead of an AttributeError from the hook that never raises."""
    hook = sinks().hook()
    with caplog.at_level(logging.WARNING, logger="meshloop.otel"):
        await hook.on_event("r1", {"seq": 0})
    (warning,) = warnings_from_otel(caplog)
    assert "not a Record" in warning and hook._runs == {}


def test_export_run_given_a_load_that_was_not_awaited_says_so():
    """export_run(journal.load(run_id)) without await is an easy slip: a TypeError says to await it, instead of "'coroutine' object is not iterable", and the coroutine is closed, so it does not warn later that it was never awaited."""
    pending = MemoryJournal().load("r1")
    with pytest.raises(TypeError, match=r"await journal\.load"):
        export_run(pending)
    assert pending.cr_frame is None  # closed


def test_export_refuses_bad_input_before_sending_anything(sinks):
    """Results instead of records, an empty log, a log that starts mid-run, or one that breaks halfway: TypeError or LogError, and not one span is sent."""
    after = sinks()
    log = golden()
    stranger = log[5].event.model_copy(update={"call_id": "call_9"})  # a call nobody asked for
    broken = [*log[:5], log[5].model_copy(update={"event": stranger}), *log[6:]]
    with pytest.raises(TypeError, match="records of a stored log"):
        export_run([r.event for r in log], tracer_provider=after.provider)
    with pytest.raises(LogError, match="empty"):
        export_run([], tracer_provider=after.provider)
    with pytest.raises(LogError, match="starts with"):
        export_run(log[1:], tracer_provider=after.provider)
    with pytest.raises(LogError):
        export_run(broken, tracer_provider=after.provider)
    gap = [log[0], log[2]]
    with pytest.raises(LogError, match="seq"):
        export_run(gap, tracer_provider=after.provider)
    huge = log[1].event.model_copy(update={"latency_ms": 1e308})
    with pytest.raises(LogError, match="latency_ms"):
        export_run(
            [log[0], log[1].model_copy(update={"event": huge})], tracer_provider=after.provider
        )
    assert after.spans() == []


# ---------------------------------------------------------------------------------------------
# 8. Metrics
# ---------------------------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_token_usage_and_durations_are_recorded_as_genai_histograms(sinks):
    """gen_ai.client.token.usage gets each model call's input and output tokens; gen_ai.client.operation.duration gets each model call, tool run and segment, with the conventions' bucket boundaries."""
    live = sinks()
    agent = refund_agent(refund_script(), MemoryJournal(), live.hook(), approve=lambda c, x: True)
    async with asyncio.timeout(TIMEOUT_S):
        await agent.arun(QUESTION)
    tokens = {
        (p.attributes["gen_ai.token.type"], p.attributes["gen_ai.request.model"]): (p.count, p.sum)
        for p in live.points("gen_ai.client.token.usage")
    }
    model = "llama-3.3-70b-versatile"
    assert tokens == {("input", model): (2, 2000), ("output", model): (2, 80)}
    durations = {
        p.attributes["gen_ai.operation.name"]: p
        for p in live.points("gen_ai.client.operation.duration")
    }
    assert durations["chat"].count == 2 and durations["execute_tool"].count == 2
    assert durations["invoke_agent"].count == 1
    assert all(p.attributes["gen_ai.provider.name"] == "groq" for p in durations.values())
    assert tuple(durations["chat"].explicit_bounds) == DURATION_BUCKETS
    token_points = live.points("gen_ai.client.token.usage")
    assert tuple(token_points[0].explicit_bounds) == tuple(float(b) for b in TOKEN_BUCKETS)


@pytest.mark.asyncio
async def test_metric_points_carry_only_attributes_with_few_values(sinks):
    """A metric point keeps the operation, the provider and the models, plus error.type on a failure, and never a run or call id: every distinct set of attributes is a new series in the backend."""

    @tool(timeout_s=0.05)
    async def slow_lookup(order: int) -> str:
        """Look up an order, slowly."""
        await asyncio.sleep(5)
        return "never"

    live = sinks()
    script = FakeLLM(
        calls(call("slow_lookup", {"order": 7}, id="c1"), usage=TURN_1, model="llama-3.3-70b"),
        reply(ANSWER, usage=TURN_2, model="llama-3.3-70b"),
    )
    agent = refund_agent(script, MemoryJournal(), live.hook(), tools=[slow_lookup])
    async with asyncio.timeout(TIMEOUT_S):
        await agent.arun(QUESTION, run_id="r1")
    model = {"gen_ai.request.model": "llama-3.3-70b-versatile"}
    chat = {
        "gen_ai.operation.name": "chat",
        "gen_ai.provider.name": "groq",
        **model,
        "gen_ai.response.model": "llama-3.3-70b",
    }
    durations = [dict(p.attributes) for p in live.points("gen_ai.client.operation.duration")]
    assert sorted(durations, key=repr) == sorted(
        [
            chat,
            {
                "gen_ai.operation.name": "execute_tool",
                "gen_ai.provider.name": "groq",
                "error.type": "timeout",
            },
            {"gen_ai.operation.name": "invoke_agent", "gen_ai.provider.name": "groq", **model},
        ],
        key=repr,
    )
    tokens = [dict(p.attributes) for p in live.points("gen_ai.client.token.usage")]
    assert sorted(tokens, key=repr) == sorted(
        [chat | {"gen_ai.token.type": kind} for kind in ("input", "output")], key=repr
    )


@pytest.mark.asyncio
async def test_metrics_skip_what_was_not_measured(sinks):
    """No usage reported (all zero) records no token counts; a denied call never ran, so it has no duration; an export records no metrics at all, since a measurement has no time of its own."""
    live, after = sinks(), sinks()
    script = FakeLLM(calls(call("refund", {"order": 7, "amount_usd": 25}, id="c2")), reply("ok"))
    journal = MemoryJournal()
    agent = refund_agent(script, journal, live.hook(), approve=lambda c, x: False)
    async with asyncio.timeout(TIMEOUT_S):
        await agent.arun(QUESTION, run_id="r1")
        export_run(await journal.load("r1"), tracer_provider=after.provider)
    assert live.points("gen_ai.client.token.usage") == []
    operations = [
        p.attributes["gen_ai.operation.name"]
        for p in live.points("gen_ai.client.operation.duration")
    ]
    assert "execute_tool" not in operations
    assert after.points("gen_ai.client.operation.duration") == []


# ---------------------------------------------------------------------------------------------
# 9. Memory stays bounded, and threads stay apart
# ---------------------------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_finished_runs_and_paused_runs_with_a_journal_leave_nothing_in_memory(sinks):
    """A finished run is dropped at once; with journal=, a paused run is too (its resume reads the journal)."""
    live = sinks()
    journal = MemoryJournal()
    hook = live.hook(journal=journal)
    script = refund_script()
    async with asyncio.timeout(TIMEOUT_S):
        await refund_agent(script, journal, hook).arun(QUESTION, run_id="r1")
        assert hook._runs == {}
        await refund_agent(script, journal, hook).arun(run_id="r1", approvals={"c2": True})
    assert hook._runs == {}
    assert len(roots(live.spans())) == 2


class CountsReads:
    """The hook's view of the agent's journal: the same records, and a count of the reads."""

    def __init__(self, store: MemoryJournal) -> None:
        self.store, self.reads = store, 0

    async def load(self, run_id):
        self.reads += 1
        return await self.store.load(run_id)

    async def append(self, run_id, record):
        await self.store.append(run_id, record)


@pytest.mark.asyncio
@pytest.mark.parametrize("with_journal", [False, True], ids=["no journal", "journal"])
async def test_a_run_that_waits_for_its_provider_leaves_nothing_in_memory_with_a_journal(
    sinks, caplog, with_journal
):
    """A model call fails in a way that may pass (HTTP 503), so the run waits for its provider (provider_unavailable), maybe for hours. Its segment is already ended. With journal=, the hook keeps only a note of the run's last record, as for a complete pause: the later arun's first record finds no fold, and the hook rebuilds it with one read of the journal. Without one, the hook must keep the fold, or it could not trace the rest. Either way nothing is warned and the spans equal the export's."""
    live, after = sinks(), sinks()
    store = MemoryJournal()
    reads = CountsReads(store)
    hook = live.hook(journal=reads) if with_journal else live.hook()
    script = FakeLLM(
        ProviderError("HTTP 503: overloaded", status=503, retryable=True),
        reply(ANSWER, usage=TURN_2),
    )
    agent = refund_agent(script, store, hook)
    with caplog.at_level(logging.WARNING, logger="meshloop.otel"):
        async with asyncio.timeout(TIMEOUT_S):
            waiting = await agent.arun(QUESTION, run_id="r1")
            held, noted = list(hook._runs), "r1" in hook._done
            done = await agent.arun(run_id="r1")
            log = await store.load("r1")
    export_run(log, tracer_provider=after.provider)
    assert (waiting.stop_reason, waiting.finished) == (StopReason.PROVIDER_UNAVAILABLE, False)
    assert done.ok and hook._runs == {}
    if with_journal:
        assert (held, noted, reads.reads) == ([], True, 1)
    else:
        assert (held, noted) == (["r1"], False)
    assert warnings_from_otel(caplog) == []
    assert shape(live.spans()) == shape(after.spans())
    outage, answered = roots(live.spans())
    assert outage.attributes["meshloop.run.stop_reason"] == "provider_unavailable"
    assert "meshloop.run.in_progress" not in answered.attributes  # a segment of its own, whole
    assert answered.attributes["meshloop.run.segment"] == 2


@pytest.mark.asyncio
async def test_the_least_recently_used_run_is_ended_and_dropped_past_max_runs(
    sinks, no_pause_record
):
    """With max_runs=1, a second run pushes out the first, whose open pause is ended (at its log's time) so no span is lost."""
    live = sinks()
    hook = live.hook(max_runs=1)
    script = FakeLLM(
        *[
            calls(
                call("refund", {"order": 7, "amount_usd": 25}, id=f"c{i}"),
                call("lookup_order", {}, id=f"d{i}"),
            )
            for i in (1, 2)
        ]
    )
    async with asyncio.timeout(TIMEOUT_S):
        await refund_agent(script, MemoryJournal(), hook).arun(QUESTION, run_id="a")
        assert roots(live.spans()) == []  # its pause may still grow
        await refund_agent(script, MemoryJournal(), hook).arun(QUESTION, run_id="b")
    assert list(hook._runs) == ["b"]
    (ended,) = roots(live.spans())
    assert ended.attributes["meshloop.run.id"] == "a"
    assert ended.attributes["meshloop.run.stop_reason"] == "needs_approval"


@pytest.mark.asyncio
async def test_runs_waiting_for_a_person_are_let_go_before_runs_in_flight(sinks, caplog):
    """max_runs=2: a run is in flight (its tool is slow), and a later one waits for a person (kept: no journal=). The run in flight is the least recently used, but when a third run starts the hook lets go of the waiting run, whose segment is already complete in time. Nothing is warned, and the run in flight matches its export."""
    slow_lookup, inside, gate = gated_lookup()
    live, after = sinks(), sinks()
    journal = MemoryJournal()
    hook = live.hook(max_runs=2)
    waiting = refund_agent(
        FakeLLM(calls(call("refund", {"order": 7, "amount_usd": 25}, id="c2"))), journal, hook
    )
    busy_script = FakeLLM(calls(call("slow_lookup", {"order": 7}, id="c1")), reply(ANSWER))
    busy = refund_agent(busy_script, journal, hook, tools=[slow_lookup])
    third = refund_agent(FakeLLM(reply("done")), journal, hook)
    with caplog.at_level(logging.WARNING, logger="meshloop.otel"):
        async with asyncio.timeout(TIMEOUT_S):
            task = asyncio.create_task(busy.arun(QUESTION, run_id="f"))
            await inside.get()  # run f works
            assert (await waiting.arun(QUESTION, run_id="w")).paused
            assert list(hook._runs) == ["f", "w"]  # the run in flight is the older
            await third.arun(QUESTION, run_id="n")
            assert "w" not in hook._runs and "f" in hook._runs
            gate.set()
            assert (await task).ok
            export_run(await journal.load("f"), tracer_provider=after.provider)
    assert warnings_from_otel(caplog) == []
    assert shape(of_run(live.spans(), "f")) == shape(after.spans())


@pytest.mark.asyncio
async def test_a_pause_the_log_shows_complete_is_let_go_before_one_still_being_written(
    sinks, caplog
):
    """max_runs=2 and no journal. Run p is between the two approval requests of one pause (both of its calls need a person); run c's pause is complete. A third run starts: the hook lets go of c, not of p, although p is older, so p's pause stays one segment with both requests, as in the export."""
    live, after = sinks(), sinks()
    hook = live.hook(max_runs=2)
    second_refund = ToolCall(id="c4", name="refund", arguments='{"order": 8, "amount_usd": 5}')
    p = records(
        started("p"),
        replied(1, C2, second_refund),
        ApprovalRequested(turn=1, call=C2),
        ApprovalRequested(turn=1, call=second_refund),
    )
    c = records(started("c"), replied(1, C1, C2), ApprovalRequested(turn=1, call=C2))
    with caplog.at_level(logging.WARNING, logger="meshloop.otel"):
        async with asyncio.timeout(TIMEOUT_S):
            for run_id, record in [*(("p", r) for r in p[:3]), *(("c", r) for r in c)]:
                await hook.on_event(run_id, record)
            await hook.on_event("n", records(started("n"))[0])  # one run too many
            assert list(hook._runs) == ["p", "n"]
            await hook.on_event("p", p[3])
    export_run(p, tracer_provider=after.provider)
    assert shape(of_run(live.spans(), "p")) == shape(after.spans())
    assert warnings_from_otel(caplog) == []


@pytest.mark.asyncio
@pytest.mark.parametrize("with_journal", [True, False], ids=["journal", "no journal"])
async def test_letting_go_of_a_run_in_flight_warns(sinks, caplog, with_journal):
    """max_runs=1, and a second run starts while the first one's tool runs, so the hook must let the first go while it works. It warns, naming max_runs. With journal= the hook picks the first run up again and sends its segment whole, under the same id, so the spans still match the export; without one, the rest of it is lost and a second warning says so."""
    slow_lookup, inside, gate = gated_lookup()
    live, after = sinks(), sinks()
    journal = MemoryJournal()
    hook = live.hook(max_runs=1, journal=journal) if with_journal else live.hook(max_runs=1)
    first_script = FakeLLM(calls(call("slow_lookup", {"order": 7}, id="c1")), reply(ANSWER))
    first = refund_agent(first_script, journal, hook, tools=[slow_lookup])
    second = refund_agent(FakeLLM(reply("done")), journal, hook, tools=[slow_lookup])
    with caplog.at_level(logging.WARNING, logger="meshloop.otel"):
        async with asyncio.timeout(TIMEOUT_S):
            task = asyncio.create_task(first.arun(QUESTION, run_id="a"))
            await inside.get()  # run a works
            await second.arun(QUESTION, run_id="b")  # pushes out run a, which is working
            gate.set()
            assert (await task).ok
            for run_id in ("a", "b"):
                export_run(await journal.load(run_id), tracer_provider=after.provider)
    warnings = warnings_from_otel(caplog)
    assert "max_runs=1" in warnings[0] and "run 'a'" in warnings[0]
    assert shape(of_run(live.spans(), "b")) == shape(of_run(after.spans(), "b"))
    if with_journal:
        assert len(warnings) == 1
        assert shape(received(of_run(live.spans(), "a"))) == shape(of_run(after.spans(), "a"))
        assert root_summary(of_run(live.spans(), "a")) == [(1, True, None), (1, None, "answer")]
        assert len(run_spans(of_run(live.spans(), "a"))) == 1  # this hook sent it, and is alive
    else:
        assert len(warnings) == 2 and "no journal=" in warnings[1]


@pytest.mark.asyncio
async def test_runs_this_hook_cannot_trace_never_push_out_traced_runs(
    sinks, caplog, no_pause_record
):
    """max_runs=1, and a traced run waits for a person. Another run, begun before the hook existed, is resumed through it without a journal: the hook cannot trace that one, and the note it keeps of it lives apart, so the traced run stays and no segment ends early."""
    live = sinks()
    store = MemoryJournal()
    hook = live.hook(max_runs=1)
    script = FakeLLM(
        calls(
            call("refund", {"order": 7, "amount_usd": 25}, id="c2"),
            call("lookup_order", {}, id="c1"),
        ),
        calls(
            call("refund", {"order": 8, "amount_usd": 25}, id="x2"),
            call("lookup_order", {}, id="x1"),
        ),
        reply("ok"),
    )
    async with asyncio.timeout(TIMEOUT_S):
        await refund_agent(script, store).arun(QUESTION, run_id="u")  # before the hook
        await refund_agent(script, store, hook).arun(QUESTION, run_id="t")  # its pause may grow
        with caplog.at_level(logging.WARNING, logger="meshloop.otel"):
            done = await refund_agent(script, store, hook).arun(run_id="u", approvals={"c2": True})
    assert done.ok
    assert list(hook._runs) == ["t"] and roots(live.spans()) == []
    assert "u" in hook._skipped and len(warnings_from_otel(caplog)) == 1


@pytest.mark.asyncio
async def test_the_notes_of_runs_this_hook_cannot_trace_stay_within_max_runs(sinks, caplog):
    """Each run the hook cannot trace leaves a note, so it is warned about once, not at every record. The notes are bounded like the runs, and a finished one leaves no fold behind."""
    live = sinks()
    store = MemoryJournal()
    hook = live.hook(max_runs=2)
    script = refund_script(5)
    with caplog.at_level(logging.WARNING, logger="meshloop.otel"):
        async with asyncio.timeout(TIMEOUT_S):
            for i in range(5):
                await refund_agent(script, store).arun(QUESTION, run_id=f"u{i}")  # untraced
                resumed = refund_agent(script, store, hook)
                assert (await resumed.arun(run_id=f"u{i}", approvals={"c2": True})).ok
    assert len(warnings_from_otel(caplog)) == 5  # one per run, of five records each
    assert hook._runs == {} and list(hook._skipped) == ["u3", "u4"]


def test_one_hook_serves_many_threads_at_once(sinks, caplog):
    """Eight threads each drive five runs through one hook at the same time (agent.run starts an event loop per thread). Every run's spans equal the export of its own log, and nothing is logged."""
    live, after = sinks(), sinks()
    hook = live.hook()
    logs: dict[str, list[Record]] = {}
    failures: list[BaseException] = []

    def drive(worker: int) -> None:
        try:
            journal = MemoryJournal()
            agent = refund_agent(refund_script(5), journal, hook, approve=lambda c, x: True)
            for i in range(5):
                run_id = f"w{worker}-r{i}"
                assert agent.run(QUESTION, run_id=run_id).ok
                logs[run_id] = asyncio.run(journal.load(run_id))
        except BaseException as error:  # reported below, in the test's own thread
            failures.append(error)

    workers = [threading.Thread(target=drive, args=(n,), daemon=True) for n in range(8)]
    with caplog.at_level(logging.WARNING, logger="meshloop.otel"):
        for worker in workers:
            worker.start()
        for worker in workers:
            worker.join(timeout=4 * TIMEOUT_S)  # daemon threads: a deadlock fails, not hangs
    assert not any(worker.is_alive() for worker in workers), "a thread is stuck"
    assert failures == []
    assert len(logs) == 40 and hook._runs == {}
    for log in logs.values():
        export_run(log, tracer_provider=after.provider)
    for run_id in logs:
        assert shape(of_run(live.spans(), run_id)) == shape(of_run(after.spans(), run_id)), run_id
    assert len(live.spans()) == 40 * 6  # the run span, a segment, two model and two tool calls
    assert warnings_from_otel(caplog) == []


def test_one_hook_stays_whole_while_threads_make_it_let_go_of_runs(sinks, caplog):
    """Eight threads drive five runs each through one hook with max_runs=2, and a span processor that gives up the GIL inside every span, so the hook keeps letting go of runs that other threads are tracing. The lock keeps each record whole: no record fails, the only warnings are about max_runs (and they stay few however often it happens), and every run's spans equal its export's, in its own trace."""
    from opentelemetry.sdk.trace import SpanProcessor

    class GivesUpTheGil(SpanProcessor):
        def on_start(self, span, parent_context=None):
            time.sleep(0.0005)

        def on_end(self, span):
            time.sleep(0.0005)

    live, after = sinks(), sinks()
    live.provider.add_span_processor(GivesUpTheGil())
    journal = MemoryJournal()  # one store for every thread, as the hook's journal=
    hook = live.hook(max_runs=2, journal=journal)
    logs: dict[str, list[Record]] = {}
    failures: list[BaseException] = []
    ready = threading.Barrier(8)

    def drive(worker: int) -> None:
        try:
            agent = refund_agent(refund_script(5), journal, hook, approve=lambda c, x: True)
            ready.wait(timeout=TIMEOUT_S)
            for i in range(5):
                run_id = f"w{worker}-r{i}"
                assert agent.run(QUESTION, run_id=run_id).ok
                logs[run_id] = asyncio.run(journal.load(run_id))
        except BaseException as error:  # reported below, in the test's own thread
            failures.append(error)

    workers = [threading.Thread(target=drive, args=(n,), daemon=True) for n in range(8)]
    with caplog.at_level(logging.WARNING, logger="meshloop.otel"):
        for worker in workers:
            worker.start()
        for worker in workers:
            worker.join(timeout=6 * TIMEOUT_S)
    assert not any(worker.is_alive() for worker in workers), "a thread is stuck"
    assert failures == [] and len(logs) == 40 and hook._runs == {}
    warnings = warnings_from_otel(caplog)
    assert warnings and all("max_runs=2" in warning for warning in warnings)
    assert len(warnings) <= 10  # the 1st, 2nd, 4th... of at most a few hundred
    for log in logs.values():
        export_run(log, tracer_provider=after.provider)
    for run_id, log in logs.items():
        spans = of_run(live.spans(), run_id)
        assert shape(received(spans)) == shape(of_run(after.spans(), run_id)), run_id
        assert trace_ids(spans) == {run_trace_id(run_id, log[0].event.nonce)}


def test_close_called_on_the_thread_inside_the_hook_waits_for_the_record(sinks):
    """A signal handler that calls close() can land while its own thread is inside the hook; a span processor stands in for it here. close() must not wait for the lock that thread holds (it would wait forever): it is put off until the record is done, then ends the open segment at the time of its last record. The run goes on, read from journal=, and its segment is sent whole."""
    from opentelemetry.sdk.trace import SpanProcessor

    live = sinks()
    journal = MemoryJournal()
    hook = live.hook(journal=journal)

    class ClosesOnTheFirstReply(SpanProcessor):
        fired = False

        def on_end(self, span):
            if span.name.startswith("chat") and not self.fired:
                self.fired = True
                hook.close()  # this thread holds the hook's lock right now

    live.provider.add_span_processor(ClosesOnTheFirstReply())
    outcome: dict[str, Any] = {}

    def drive() -> None:
        agent = refund_agent(refund_script(), journal, hook, approve=lambda c, x: True)
        outcome["result"] = agent.run(QUESTION, run_id="r1")

    worker = threading.Thread(target=drive, daemon=True)
    worker.start()
    worker.join(timeout=4 * TIMEOUT_S)
    assert not worker.is_alive(), "close() waited for a lock its own thread holds"
    assert outcome["result"].ok
    log = asyncio.run(journal.load("r1"))
    after = sinks()
    export_run(log, tracer_provider=after.provider)
    # approve= decides at once, so the run is one segment, and nothing of it is lost
    assert shape(received(live.spans())) == shape(after.spans())
    closed, whole = roots(live.spans())
    reply_at = next(r.at for r in log if isinstance(r.event, ModelResponded))
    assert closed.end_time == ns(reply_at)  # the first reply: the record being handled
    assert closed.attributes["meshloop.run.in_progress"] is True
    assert whole.attributes["meshloop.run.stop_reason"] == "answer"


# ---------------------------------------------------------------------------------------------
# 10. Settings, the optional dependency, and the example
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("setting", "value", "message"),
    [
        ("capture_content", "yes", "capture_content must be True or False"),
        ("capture_content", 1, "capture_content must be True or False"),
        ("max_content_chars", 10, "max_content_chars must be a whole number of at least 128"),
        ("max_content_chars", True, "max_content_chars must be a whole number"),
        ("max_content_chars", "8192", "max_content_chars must be a whole number"),
        ("agent_name", "", "agent_name must be a non-empty string"),
        ("agent_name", 7, "agent_name must be a non-empty string"),
        ("provider_name", "   ", "provider_name must be a non-empty string"),
    ],
)
def test_settings_that_cannot_work_are_refused_up_front(setting: str, value: object, message: str):
    """ConfigError before anything is traced, saying what is wrong without quoting the value back (a misplaced secret could be one). Checked on the settings themselves, so it holds without OpenTelemetry installed too; the hook and export_run check them first."""
    settings: dict[str, object] = {
        "capture_content": False,
        "max_content_chars": DEFAULT_MAX_CONTENT_CHARS,
        "agent_name": None,
        "provider_name": None,
    }
    settings[setting] = value
    with pytest.raises(ConfigError, match=message) as caught:
        _check_settings(**settings)
    if isinstance(value, str) and value.strip():
        assert value not in str(caught.value)
    with pytest.raises(ConfigError, match=message):
        export_run([], **{setting: value})


@pytest.mark.parametrize(
    ("setting", "value"),
    [
        ("journal", object()),
        ("max_runs", 0),
        ("max_runs", True),
        ("timeout_s", 0),
        ("timeout_s", True),
        ("resend_calls", 1),
        ("timeout_s", float("inf")),
        ("tracer_provider", object()),
        ("meter_provider", object()),
    ],
)
def test_hook_settings_that_cannot_work_are_refused_up_front(setting: str, value: object):
    """The hook checks its own settings, and the providers it is given, when it is made."""
    pytest.importorskip("opentelemetry")
    with pytest.raises(ConfigError):
        OpenTelemetryHooks(**{setting: value})


def test_without_opentelemetry_the_module_imports_and_making_a_hook_says_what_to_install():
    """meshloop.otel imports in a Python that has no opentelemetry package (core meshloop never needs it); a hook or an export then raises ConfigError naming the extra."""
    code = (
        "import sys\n"
        "sys.modules['opentelemetry'] = None\n"
        "import meshloop.otel as otel\n"
        "print(otel.run_trace_id('r', 'n'))\n"
        "for make in (otel.OpenTelemetryHooks, lambda: otel.export_run([])):\n"
        "    try:\n"
        "        make()\n"
        "    except otel.ConfigError as error:\n"
        "        print(error)\n"
    )
    done = run_child(code)
    assert done.returncode == 0, done.stderr
    lines = done.stdout.splitlines()
    assert lines[0] == run_trace_id("r", "n")
    assert (
        lines[1:] == ["meshloop.otel needs the OpenTelemetry API: pip install 'meshloop[otel]'"] * 2
    )


def test_an_opentelemetry_api_too_old_for_bucket_advice_is_refused(monkeypatch):
    """opentelemetry-api before 1.30 cannot take the histograms' bucket boundaries: ConfigError says which version is needed."""
    version = pytest.importorskip("opentelemetry.version")
    monkeypatch.setattr(version, "__version__", "1.29.0")
    with pytest.raises(ConfigError, match=r"1\.30 or newer, found 1\.29\.0"):
        OpenTelemetryHooks()


def test_the_example_traces_a_pause_and_a_resume_like_its_export():
    """examples/otel_trace.py runs as documented, without a network or a key: two "processes" over one journal folder, and the trees it prints from the live hooks and from the export are the same."""
    pytest.importorskip("opentelemetry.sdk")
    if not EXAMPLE.exists():
        pytest.skip("examples/otel_trace.py is not in this tree")
    source = Path(meshloop.__file__).resolve().parent.parent
    environment = {**os.environ, "PYTHONPATH": str(source), "PYTHONDONTWRITEBYTECODE": "1"}
    done = subprocess.run(
        [sys.executable, str(EXAMPLE)], capture_output=True, text=True, env=environment, timeout=60
    )
    assert done.returncode == 0, done.stderr
    assert "the same spans: True" in done.stdout
    assert "chat scripted-model" in done.stdout  # provider_name= keeps the model as written
