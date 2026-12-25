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

import asyncio
import hashlib
import json
import logging
import math
import os
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

import meshloop
import meshloop.otel as otel
from meshloop import (
    Agent,
    ApprovalDecided,
    ApprovalRequested,
    ConfigError,
    Hooks,
    JsonlJournal,
    LogError,
    MemoryJournal,
    ModelResponded,
    OutcomeRequested,
    ProviderError,
    Record,
    RunFinished,
    RunStarted,
    StopReason,
    ToolCall,
    ToolFinished,
    ToolStarted,
    Usage,
    tool,
)
from meshloop.agent import CANCELLED_INSIDE
from meshloop.events import load_record
from meshloop.otel import (
    DEFAULT_MAX_CONTENT_CHARS,
    DURATION_BUCKETS,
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
    _sent_newest_first,
    _Settings,
    _Trace,
    export_run,
    run_trace_id,
)
from meshloop.state import RunState
from meshloop.testing import FakeLLM, call, calls, reply
from meshloop.types import AssistantMessage

TIMEOUT_S = 5.0  # every test takes well under a second; this only turns a hang into a failure
HEADLINE = (
    "an exported run log gives the same OpenTelemetry spans as the live hook, "
    "across a pause and a resume in a new process"
)
GOLDEN = Path(__file__).parent / "data" / "golden-v1.jsonl"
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


def refund_agent(script: FakeLLM, journal: Any, *hooks: Hooks, **options: Any) -> Agent:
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
    tool result: the agent raises, and the tracing hook never gets that record."""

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


def replied(turn: int, *tool_calls: ToolCall, text: str | None = None) -> ModelResponded:
    return ModelResponded(
        turn=turn,
        message=AssistantMessage(content=text, tool_calls=tool_calls),
        usage=TURN_1,
        cost_usd=0.0011,
        finish_reason="tool_calls" if tool_calls else "stop",
        model="llama-3.3-70b",
        latency_ms=250.0,
        prefix_hash="p" * 64,
        cache_safe=True,
    )


def tool_started(call: ToolCall, turn: int = 1) -> ToolStarted:
    return ToolStarted(turn=turn, call_id=call.id, name=call.name, idempotency_key="k" * 32)


def tool_finished(call: ToolCall, turn: int = 1, **fields: Any) -> ToolFinished:
    fields.setdefault("output", "ok")
    fields.setdefault("duration_ms", 10.0)
    return ToolFinished(turn=turn, call_id=call.id, name=call.name, **fields)


def records(*events: Any, step: float = 30.0) -> list[Record]:
    """A log: one record every ``step`` seconds from T0."""
    return [Record(seq=i, at=T0 + i * step, event=e) for i, e in enumerate(events)]


def golden() -> list[Record]:
    """The version 1 golden log: a run that pauses for an approval, has a side effect cut off,
    pauses for its outcome, and answers once a person reports it."""
    return [load_record(line) for line in GOLDEN.read_text().splitlines()]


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
    """Each operation as a short label: open, close, chat, tool name, or event name."""
    labels = []
    for op in ops:
        match op:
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
    opened, chat, closed = ops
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


def test_records_folded_from_history_emit_nothing_and_a_continuation_is_marked():
    """A process that resumes a run folds its earlier records silently (another process traced them), and the segment it continues gets its own root, marked continued."""
    log = records(started(), replied(1, C3), tool_started(C3), tool_started(C3))
    trace = _Trace("r1", SETTINGS)
    assert [op for record in log[:3] for op in trace.apply(record, emit=False)] == []
    ops = trace.apply(log[3], emit=True)
    assert kinds(ops) == ["open", "execute_tool charge"]
    assert ops[0].attributes["meshloop.run.continued"] is True
    assert ops[0].attributes["meshloop.run.segment"] == 1


def test_a_clock_that_steps_back_never_ends_a_segment_before_its_children():
    """Each record's time is the clock at its write, and a clock can step back (NTP). The model call's record says T0+30, the finish after it T0+20: the segment ends at the latest time it holds, so no span ends after the segment that holds it."""
    log = [
        Record(seq=0, at=T0, event=started()),
        Record(seq=1, at=T0 + 30, event=replied(1, text=ANSWER)),
        Record(seq=2, at=T0 + 20, event=RunFinished(stop_reason="answer", answer=ANSWER)),
    ]
    opened, chat, closed = fold(log)
    assert opened.start_ns == ns(T0)
    assert chat.end_ns == ns(T0 + 30) == closed.end_ns


@pytest.mark.parametrize(
    "case",
    ["gap", "no timestamp", "NaN latency", "negative duration", "after the finish", "other run"],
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
        "no timestamp": good.model_copy(update={"at": None}),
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
    """Spans as plain data, comparable across exporters. Span ids are random, so a parent is
    named by its position in a stable order; the run's own context is named by its ids."""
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
                "kind": s.kind.name,
                "trace": f"{s.context.trace_id:032x}",
                "sampled": s.context.trace_flags.sampled,
                "parent": link,
                "start": s.start_time,
                "end": s.end_time,
                "attributes": dict(s.attributes),
                "events": [(e.name, e.timestamp, dict(e.attributes)) for e in s.events],
                "status": (s.status.status_code.name, s.status.description),
                "links": len(s.links),
                "scope": (scope.name, scope.version, scope.schema_url),
            }
        )
    return out


def children(spans: list[Any]) -> list[dict[str, Any]]:
    """The model and tool spans, as ``shape`` gives them but without their parents: a segment
    that a process lost (a crash) or ended early has another root, but the same children."""
    return [
        {key: value for key, value in item.items() if key != "parent"}
        for item in shape([s for s in spans if not s.name.startswith("invoke_agent")])
    ]


def roots(spans: list[Any]) -> list[Any]:
    return sorted(
        (s for s in spans if s.name.startswith("invoke_agent")), key=lambda s: s.start_time
    )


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
    assert shape(live.spans()) == shape(after.spans())
    assert trace_id == run_trace_id("order-7", log[0].event.nonce)
    assert trace_ids(live.spans()) == {trace_id}
    assert [s.name for s in roots(after.spans())] == ["invoke_agent", "invoke_agent"]
    assert len(after.spans()) == 6  # 2 segments, 2 model calls, 2 tool calls
    assert warnings_from_otel(caplog) == []


@pytest.mark.asyncio
@pytest.mark.proof(HEADLINE)
async def test_a_run_that_comes_back_after_another_process_drove_it_gives_the_export_spans(
    sinks, tmp_path, caplog
):
    """Process A pauses on a refund asked for before a lookup, so A's hook cannot yet tell that the pause is complete and keeps the segment open. Process B resumes the run, which pauses again. When the run comes back to A, A's hook finds that the log went on without it: it ends its open segment at the time of the last record it saw, with the pause's reason, and reads the rest from the journal. Together the two hooks emit exactly the export's spans, and nothing is warned."""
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
    assert shape(live.spans()) == shape(after.spans())
    assert [r.attributes["meshloop.run.stop_reason"] for r in roots(live.spans())] == [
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
    """Without journal= the hook keeps a paused run in memory. With the refund asked for last, the request ends the segment at once. Asked for first, the hook cannot tell at the request that the pause is complete (the call after it might need approval too), so the segment ends when the resume arrives. Either way the spans equal the export's."""
    live, after = sinks(), sinks()
    refund_call = call("refund", {"order": 7, "amount_usd": 25}, id="c2")
    lookup_call = call("lookup_order", {"order": 7}, id="c1")
    asked = (refund_call, lookup_call) if refund_first else (lookup_call, refund_call)
    script = FakeLLM(calls(*asked, usage=TURN_1), reply(ANSWER, usage=TURN_2))
    journal = MemoryJournal()
    agent = refund_agent(script, journal, live.hook())
    async with asyncio.timeout(TIMEOUT_S):
        paused = await agent.arun(QUESTION, run_id="r1")
        assert len(roots(live.spans())) == (0 if refund_first else 1)  # 0: still open
        done = await agent.arun(run_id="r1", approvals={"c2": True})
        export_run(await journal.load("r1"), tracer_provider=after.provider)
    assert paused.paused and done.ok
    assert shape(live.spans()) == shape(after.spans())
    assert [r.attributes["meshloop.run.stop_reason"] for r in roots(live.spans())] == [
        "needs_approval",
        "answer",
    ]


@pytest.mark.asyncio
@pytest.mark.proof(HEADLINE)
async def test_close_ends_an_open_pause_as_the_export_of_that_log_does(sinks):
    """A process that stops while such a pause is open calls close(): the segment it ends is exactly the one an export of the log so far gives."""
    live, after = sinks(), sinks()
    script = FakeLLM(
        calls(call("refund", {"order": 7}, id="c2"), call("lookup_order", {"order": 7}, id="c1"))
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
            r.attributes.get("meshloop.run.continued"),
            r.attributes.get("meshloop.run.stop_reason"),
        )
        for r in roots(spans)
    ]


@pytest.mark.asyncio
async def test_a_resume_that_decides_only_some_calls_keeps_its_segment_open(sinks):
    """A known limit, pinned: a resume that decides one of two requested refunds pauses again without writing a record, so the log cannot show that pause. Its segment stays open until the next resume and ends with the run. In one process, live and export still agree."""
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
async def test_across_processes_a_resume_that_decides_only_some_calls_splits_its_segment(
    sinks, tmp_path
):
    """The same limit across three processes, each calling close() as it stops. The process that paused again ends its open segment at its last record, with no stop reason (the log shows none), and the next process continues the segment in a new root. The model and tool spans still equal the export's; the roots do not, since the export has one for the whole segment, the wait included."""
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
    assert children(live.spans()) == children(after.spans())
    assert root_summary(live.spans()) == [
        (1, None, "needs_approval"),
        (2, None, None),  # ended at close(): its pause left no record
        (2, True, "answer"),
    ]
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


@pytest.mark.asyncio
async def test_a_record_an_earlier_hook_kept_from_this_one_costs_only_its_own_span(sinks, caplog):
    """An audit hook placed before this one fails on a tool result, so this hook never gets that record; the caller retries and the run goes on. At the next record the hook sees the gap: it ends its open segment at the last record it saw and reads the rest from journal=. Only the result that never reached it has no span. Every other span matches the export, all in the run's one trace, and nothing is warned."""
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
    lost = named(after.spans(), "execute_tool lookup_order")
    assert children(live.spans()) == children([s for s in after.spans() if s not in lost])
    first, rest = roots(live.spans())
    assert first.end_time == ns(log[1].at) and "meshloop.run.stop_reason" not in first.attributes
    assert first.attributes["gen_ai.usage.input_tokens"] == 900  # what it knew, not a bare end
    assert rest.attributes["meshloop.run.continued"] is True
    assert rest.attributes["meshloop.run.stop_reason"] == "answer"
    assert trace_ids(live.spans()) == {run_trace_id("r1", log[0].event.nonce)}


@pytest.mark.asyncio
async def test_a_cancelled_write_that_landed_costs_only_its_own_span(sinks, caplog):
    """The caller cancels the task while a tool result is being written. The write still lands, but the agent lets the cancellation through without telling the hooks. A resume in the same process goes on from that record: the hook sees the gap, as above, and every span but that result's matches the export."""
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
    assert isinstance(log[2].event, ToolFinished)  # it landed, and the resume went on from it
    lost = named(after.spans(), "execute_tool lookup_order")
    assert children(live.spans()) == children([s for s in after.spans() if s not in lost])


@pytest.mark.asyncio
async def test_without_a_journal_a_gap_ends_the_open_segment_as_the_fold_knows_it(sinks, caplog):
    """The same lost record without journal=: the hook cannot read what it missed, so it ends its open segment as the fold knows it (at the last record it saw, with that stretch's usage), says so once, and records nothing more for the run."""
    live = sinks()
    journal = MemoryJournal()
    script = FakeLLM(
        calls(call("lookup_order", {"order": 7}, id="c1"), usage=TURN_1), reply(ANSWER)
    )
    agent = refund_agent(script, journal, FailsOnce(), live.hook())
    with caplog.at_level(logging.WARNING, logger="meshloop.otel"):
        async with asyncio.timeout(TIMEOUT_S):
            with pytest.raises(ConnectionError):
                await agent.arun(QUESTION, run_id="r1")
            assert (await agent.arun(run_id="r1")).ok
            log = await journal.load("r1")
    (root,) = roots(live.spans())
    assert root.end_time == ns(log[1].at)
    assert root.attributes["gen_ai.usage.input_tokens"] == 900
    assert sorted(s.name for s in live.spans()) == ["chat llama-3.3-70b-versatile", "invoke_agent"]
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
    assert sorted(s.name for s in live.spans()) == ["chat llama-3.3-70b-versatile", "invoke_agent"]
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
    assert sorted(s.name for s in live.spans()) == ["chat llama-3.3-70b-versatile", "invoke_agent"]
    assert hook._runs == {}


@pytest.mark.asyncio
async def test_the_golden_log_exports_to_one_trace_with_three_segments(sinks):
    """The version 1 golden log (written by hand, never edited) becomes one trace: three invoke_agent segments hanging from the run's context, which is remote and sampled, with the chat and tool spans under them."""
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
    assert all(s.context.trace_flags.sampled for s in spans)
    by_id = {s.context.span_id: s for s in spans}
    for child in spans:
        if child not in segments:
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


def test_sampling_on_the_trace_id_keeps_or_drops_a_run_whole():
    """A tracer provider of the hook's own with TraceIdRatioBased(0.5) keeps about half of 60 runs, each with all its segments or none, and another provider makes the same choice: the trace id decides. remote_parent_sampled=TraceIdRatioBased(0.5) does the same; a plain ParentBased(TraceIdRatioBased) keeps every run, since the run's context is sampled."""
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
            log = golden()
            log[0] = log[0].model_copy(update={"event": started(f"run-{i}", "n")})
            exporter.clear()
            export_run(log, tracer_provider=provider)
            counts.append(len(exporter.get_finished_spans()))
        provider.shutdown()
        return counts

    own, remote = kept(half), kept(ParentBased(half, remote_parent_sampled=half))
    assert own == remote and set(own) == {0, 7} and 15 < own.count(7) < 45
    assert set(kept(ParentBased(half))) == {7}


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
    """A model call's span ends at its record's time and lasts its recorded latency; a tool's lasts its recorded duration."""
    live = sinks()
    journal = MemoryJournal()
    async with asyncio.timeout(TIMEOUT_S):
        await refund_agent(refund_script(), journal, live.hook(), approve=lambda c, ctx: True).arun(
            QUESTION, run_id="r1"
        )
        log = await journal.load("r1")
    replies = [(r.at, r.event) for r in log if isinstance(r.event, ModelResponded)]
    chats = sorted(named(live.spans(), "chat llama-3.3-70b-versatile"), key=lambda s: s.start_time)
    for (at, event), span in zip(replies, chats, strict=True):
        assert span.end_time == ns(at)
        assert span.end_time - span.start_time == round(event.latency_ms * 1e6)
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
async def test_a_failed_model_call_ends_the_run_in_error(sinks):
    """The provider fails for good: no reply was recorded, so there is no chat span, and the segment ends with status ERROR. Its description (the error text) is content, so it appears only when asked for."""
    for capture, description in ((False, None), (True, "model call failed: rate limited")):
        live = sinks()
        script = FakeLLM(ProviderError("rate limited", status=429))
        agent = refund_agent(script, MemoryJournal(), live.hook(capture_content=capture))
        async with asyncio.timeout(TIMEOUT_S):
            result = await agent.arun(QUESTION)
        assert result.stop_reason is StopReason.ERROR
        (root,) = live.spans()
        assert root.attributes["error.type"] == "error"
        assert (root.status.status_code.name, root.status.description) == ("ERROR", description)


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
    """A process dies while an idempotent charge runs. The span it had open is lost with it, as a crash loses any unsent telemetry. The new process continues the same trace: a root marked continued, a cut_off span for the first attempt, then the second. Every other span equals the export's."""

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
    (continued,) = roots(live.spans())
    assert continued.attributes["meshloop.run.continued"] is True
    (whole,) = roots(after.spans())
    assert "meshloop.run.continued" not in whole.attributes
    attempts = sorted(
        (s.attributes["meshloop.tool.attempt"], s.attributes.get("error.type"))
        for s in named(live.spans(), "execute_tool charge")
    )
    assert attempts == [(1, "cut_off"), (2, None)]
    assert children(live.spans()) == children(after.spans())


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
@pytest.mark.parametrize("email_first", [True, False], ids=["email first", "charge first"])
async def test_an_outcome_pause_ends_late_only_when_a_later_cut_off_call_will_be_retried(
    sinks, email_first
):
    """A known limit, pinned. An email (a side effect) and a charge (an idempotent side effect) both pass their timeouts in one turn. Only the email needs a person; the charge will simply run again. With the charge asked for after the email, the log cannot show at the email's request that no request follows for the charge, so the segment stays open until the person's report, then ends at the request's time. With the charge first, it is sent at the pause. Either way live and export agree."""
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
    agent = refund_agent(script, journal, live.hook(journal=journal), tools=[send_email, charge])
    async with asyncio.timeout(TIMEOUT_S):
        paused = await agent.arun(QUESTION, run_id="r1")
        sent_at_pause = len(roots(live.spans()))
        done = await agent.arun(run_id="r1", outcomes={"e1": "Sent: message id 4711"})
        log = await journal.load("r1")
    export_run(log, tracer_provider=after.provider)
    assert paused.stop_reason is StopReason.OUTCOME_UNKNOWN and done.ok
    assert sent_at_pause == (0 if email_first else 1)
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
    (root,) = roots(live.spans())
    assert root.attributes["meshloop.run.continued"] is True
    assert sorted(s.name for s in live.spans() if s is not root) == [
        "chat llama-3.3-70b-versatile",
        "execute_tool lookup_order",
        "execute_tool refund",
    ]


@pytest.mark.asyncio
async def test_broken_telemetry_never_stops_a_run(sinks, caplog):
    """A span processor that raises on every span: the run still finishes with its answer, the hook logs one warning, and stays quiet for the rest of that run."""
    from opentelemetry.sdk.trace import SpanProcessor

    class Broken(SpanProcessor):
        def on_start(self, span, parent_context=None):
            raise RuntimeError("the exporter is down")

    live = sinks()
    live.provider.add_span_processor(Broken())
    agent = refund_agent(refund_script(), MemoryJournal(), live.hook(), approve=lambda c, x: True)
    with caplog.at_level(logging.WARNING, logger="meshloop.otel"):
        async with asyncio.timeout(TIMEOUT_S):
            result = await agent.arun(QUESTION, run_id="r1")
    assert result.ok and result.answer == ANSWER
    warnings = warnings_from_otel(caplog)
    assert len(warnings) == 1 and "tracing run 'r1' failed" in warnings[0]


@pytest.mark.asyncio
async def test_a_failure_ends_the_open_segment_as_the_fold_knows_it(sinks, caplog):
    """A span processor fails on the first tool span. The hook gives up on the run, but first ends its segment as the fold knows it: at the time of the failing record, with the usage of the model call before it, not a bare end. One warning, and the run finishes."""
    from opentelemetry.sdk.trace import SpanProcessor

    class FailsOnTools(SpanProcessor):
        def on_start(self, span, parent_context=None):
            if span.name.startswith("execute_tool"):
                raise RuntimeError("the exporter is down")

    live = sinks()
    live.provider.add_span_processor(FailsOnTools())
    journal = MemoryJournal()
    script = FakeLLM(
        calls(call("lookup_order", {"order": 7}, id="c1"), usage=TURN_1), reply(ANSWER)
    )
    agent = refund_agent(script, journal, live.hook())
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
    assert done.ok and live.spans() == []
    (warning,) = warnings_from_otel(caplog)
    assert "does not hold record 3" in warning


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
        nonce = (await store.load("r1"))[0].event.nonce
    assert done.ok
    (warning,) = warnings_from_otel(caplog)
    assert "does not hold record 3" in warning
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
    assert hook._runs == {} and len(live.spans()) == 2  # the paused segment and its model call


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
    script = FakeLLM(calls(call("refund", {"order": 7}, id="c2")), reply("ok"))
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


@pytest.mark.asyncio
async def test_the_least_recently_used_run_is_ended_and_dropped_past_max_runs(sinks):
    """With max_runs=1, a second run pushes out the first, whose open pause is ended (at its log's time) so no span is lost."""
    live = sinks()
    hook = live.hook(max_runs=1)
    script = FakeLLM(
        *[
            calls(call("refund", {"order": 7}, id=f"c{i}"), call("lookup_order", {}, id=f"d{i}"))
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
    waiting = refund_agent(FakeLLM(calls(call("refund", {"order": 7}, id="c2"))), journal, hook)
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
    """max_runs=1, and a second run starts while the first one's tool runs, so the hook must let the first go while it works. It warns, naming max_runs. With journal= the first run goes on in a continued segment and all its model and tool spans still match the export; without one, the rest of it is lost and a second warning says so."""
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
        assert children(of_run(live.spans(), "a")) == children(of_run(after.spans(), "a"))
        ended, rest = roots(of_run(live.spans(), "a"))
        assert "meshloop.run.continued" not in ended.attributes
        assert rest.attributes["meshloop.run.continued"] is True
    else:
        assert len(warnings) == 2 and "no journal=" in warnings[1]


@pytest.mark.asyncio
async def test_runs_this_hook_cannot_trace_never_push_out_traced_runs(sinks, caplog):
    """max_runs=1, and a traced run waits for a person. Another run, begun before the hook existed, is resumed through it without a journal: the hook cannot trace that one, and the note it keeps of it lives apart, so the traced run stays and no segment ends early."""
    live = sinks()
    store = MemoryJournal()
    hook = live.hook(max_runs=1)
    script = FakeLLM(
        calls(call("refund", {"order": 7}, id="c2"), call("lookup_order", {}, id="c1")),
        calls(call("refund", {"order": 8}, id="x2"), call("lookup_order", {}, id="x1")),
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
    assert len(live.spans()) == 40 * 5  # a segment, two model calls and two tool calls each
    assert warnings_from_otel(caplog) == []


def test_one_hook_stays_whole_while_threads_make_it_let_go_of_runs(sinks, caplog):
    """Eight threads drive five runs each through one hook with max_runs=2, and a span processor that gives up the GIL inside every span, so the hook keeps letting go of runs that other threads are tracing. The lock keeps each record whole: no record fails, the only warnings are about max_runs (and they stay few however often it happens), and every run's model and tool spans equal its export's, in its own trace."""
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
        assert children(spans) == children(of_run(after.spans(), run_id)), run_id
        assert trace_ids(spans) == {run_trace_id(run_id, log[0].event.nonce)}


def test_close_called_on_the_thread_inside_the_hook_waits_for_the_record(sinks):
    """A signal handler that calls close() can land while its own thread is inside the hook; a span processor stands in for it here. close() must not wait for the lock that thread holds (it would wait forever): it is put off until the record is done, then ends the open segment at the time of its last record. The run goes on in a continued segment, read from journal=."""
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
    assert children(live.spans()) == children(after.spans())  # nothing lost, nothing twice
    closed, continued = roots(live.spans())  # approve= decides at once: one segment
    assert closed.end_time == ns(log[1].at)  # the first reply: the record being handled
    assert "meshloop.run.stop_reason" not in closed.attributes
    assert continued.attributes["meshloop.run.continued"] is True
    assert continued.attributes["meshloop.run.stop_reason"] == "answer"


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
    source = Path(meshloop.__file__).resolve().parent.parent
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
    environment = {**os.environ, "PYTHONPATH": str(source), "PYTHONDONTWRITEBYTECODE": "1"}
    done = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, env=environment, timeout=60
    )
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
