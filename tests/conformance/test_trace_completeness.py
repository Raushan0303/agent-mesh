"""Layer 8 proof: every conformance run gives one complete OpenTelemetry trace, counted.

A trace that misses a call is worse than no trace: it looks whole. So this file plays every
failure case of ``test_conformance.py`` again, on every journal, with the live hook watching,
and counts. For each run it lists, from the log's records alone (never through
``meshloop.otel``'s own fold), everything a reader of the trace must find:

* each model call: one per ``model_requested`` and ``compaction_requested``, answered, failed or
  cut off;
* each tool call: one per result, and one per attempt that was cut off with none;
* each pause for a person, one per call it asks about, and one for the segment it ends;
* each stop: ``run_finished``, or a provider outage that leaves the run open.

Each must be in the trace exactly once, at the time its record gives, and the trace must hold
nothing else: one root, no span whose parent was not sent, no span left open. The live spans
and an export of the log are both held to it. Each model call whose cost the log tells carries that
cost under the backends' keys, and no other span has one. When the log tells them all, they add
up to ``RunResult.cost_usd``; the totals say for how many runs it did, and how many cost money.

The rows and the runner are the conformance suite's own, so a case added there is counted here
too. Most rows say nothing about money, so here their model has a price (``Counted``, ``PRICED``);
the rows about a budget keep their own. One story is this file's: a run that loses model calls in
every way the log can record. When the file is done it prints the totals, and PROOFS.md says how
many runs passed.
"""

from __future__ import annotations

import asyncio
from collections import Counter
from collections.abc import Callable, Iterator, Sequence
from typing import Any

import pytest

pytest.importorskip("opentelemetry.sdk")  # the otel-test group; other CI jobs skip this file

from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from meshloop import (
    Agent,
    ApprovalRequested,
    Journal,
    ModelFailed,
    ModelRequest,
    ModelRequested,
    ModelResponded,
    ModelResponse,
    OutcomeRequested,
    Price,
    Provider,
    ProviderError,
    Record,
    RunFinished,
    RunResult,
    RunStarted,
    StopReason,
    ToolFinished,
    ToolStarted,
    Usage,
)
from meshloop.events import CompactionFailed, CompactionRequested, ContextCompacted, RunPaused
from meshloop.otel import OpenTelemetryHooks, export_run, run_trace_id
from meshloop.testing import FakeLLM, reply
from tests.conformance import test_conformance as suite

CLAIM = (
    "the trace of every conformance run is complete, live and exported: each model call, tool "
    "call, pause and stop in its log has exactly one span, under one root, and nothing else has"
)

# The suite's own fixtures: the journals each case runs on, and a clean probe for each test.
journals = suite.journals
_fresh_probe = suite._fresh_probe

# What a log or a trace holds: ("model call", start), ("tool call", call id, end)... -> how often
Items = Counter[tuple[Any, ...]]

BACKEND_COSTS = ("gen_ai.usage.cost", "operation.cost")
# What a row that sets no budget runs with, so that its calls cost money.
PRICED: dict[str, Any] = {
    "prices": {"fake": Price(input=1.0, output=2.0)},
    "max_output_tokens": 100,
}


class Counted(suite.Recorder):
    """The row's model, with token counts on the replies the row wrote without any."""

    async def complete(self, request: ModelRequest) -> ModelResponse:
        response = await super().complete(request)
        if response.usage != Usage() or response.cost_usd is not None:
            return response
        return response.model_copy(update={"usage": Usage(input_tokens=1000, output_tokens=50)})


def ns(record: Record) -> int:
    assert record.at is not None, "the agent writes the time of every record"
    return round(record.at * 1e9)


def items_in_log(records: Sequence[Record]) -> Items:
    """Everything the trace must show, read from the records in one pass."""
    items: Items = Counter()
    running: dict[str, int] = {}  # call id -> when its attempt that has no result yet started
    asking: type | None = None  # the kind of request the pause being written consists of

    def cut_off(call_id: str) -> None:
        if call_id in running:
            items["cut-off attempt", call_id, running.pop(call_id)] += 1

    for i, record in enumerate(records):
        event, at = record.event, ns(record)
        if isinstance(event, ApprovalRequested | OutcomeRequested):
            if asking is not type(event):  # the first request of a pause
                approval = isinstance(event, ApprovalRequested)
                stop = StopReason.NEEDS_APPROVAL if approval else StopReason.OUTCOME_UNKNOWN
                items["segment", stop.value] += 1
            asking = type(event)
            items["question", event.call.id, at] += 1
        else:
            if isinstance(event, RunPaused) and asking is None:  # a pause that asks nothing new
                approval = event.kind == "approval"
                stop = StopReason.NEEDS_APPROVAL if approval else StopReason.OUTCOME_UNKNOWN
                items["segment", stop.value] += 1
            asking = None
        match event:
            case ModelRequested() | CompactionRequested():
                items["model call", at] += 1
            case ModelFailed(retryable=True) | CompactionFailed(retryable=True):
                after = records[i + 1].event if i + 1 < len(records) else None
                if not isinstance(after, RunFinished):  # the run waits for its provider
                    items["segment", StopReason.PROVIDER_UNAVAILABLE.value] += 1
            case ToolStarted():
                cut_off(event.call_id)
                running[event.call_id] = at
            case OutcomeRequested():
                cut_off(event.call.id)
            case ToolFinished():
                told = event.reported or event.verified  # by a person, or by the tool's check
                if told or event.error in ("denied", "blocked"):
                    cut_off(event.call_id)  # not the result of the attempt that started
                running.pop(event.call_id, None)
                if not told:  # what somebody else said of the call is no run of the tool
                    items["tool call", event.call_id, at] += 1
            case RunFinished():
                for call_id in list(running):
                    cut_off(call_id)
                items["segment", event.stop_reason.value] += 1
    return items


def items_in_trace(spans: Sequence[ReadableSpan]) -> Items:
    """The same items, read from the spans. Every span is one, except the root."""
    items: Items = Counter()
    for span in spans:
        if span.parent is None:
            continue
        attributes = span.attributes or {}
        operation = attributes["gen_ai.operation.name"]
        if operation == "chat":
            items["model call", span.start_time] += 1
        elif operation == "execute_tool":
            call_id = attributes["gen_ai.tool.call.id"]
            cut = attributes.get("error.type") == "cut_off"
            kind, when = (
                ("cut-off attempt", span.start_time) if cut else ("tool call", span.end_time)
            )
            items[kind, call_id, when] += 1
        else:
            items["segment", attributes.get("meshloop.run.stop_reason")] += 1
        for event in span.events:
            if event.name in ("meshloop.approval.requested", "meshloop.outcome.requested"):
                call_id = (event.attributes or {})["gen_ai.tool.call.id"]
                items["question", call_id, event.timestamp] += 1
    return items


def costs_in_log(records: Sequence[Record]) -> list[float | None]:
    """What each model call cost the run, in the order they ended: its reply's cost, and its
    reservation for each attempt that got no reply. None when the log cannot tell."""
    costs: list[float | None] = []
    pending: ModelRequested | CompactionRequested | None = None

    def ended(reply_cost: float | None, lost: int) -> None:
        reserved = pending.reserved_usd if pending is not None else None
        if reply_cost is None or (lost and reserved is None):
            costs.append(None)
        else:
            costs.append(reply_cost + lost * (reserved or 0.0))

    for record in records:
        match record.event:
            case (ModelRequested() | CompactionRequested()) as request:
                if pending is not None:
                    ended(0.0, 1)  # it was cut off
                pending = request
            case (ModelResponded() | ContextCompacted()) as response:
                ended(response.cost_usd, response.lost_attempts)
                pending = None
            case CompactionFailed(replied=True) as reply:  # paid for, and no summary
                ended(reply.cost_usd, reply.lost_attempts)
                pending = None
            case (ModelFailed() | CompactionFailed()) as failure:
                ended(0.0, failure.lost_attempts)
                pending = None
            case RunFinished() if pending is not None:
                ended(0.0, 1)
    return costs


def assert_one_tree(spans: Sequence[ReadableSpan], trace_id: str) -> None:
    """One trace with one root, every other span under a span that was sent, each ended."""
    assert {f"{span.context.trace_id:032x}" for span in spans} == {trace_id}
    ids = Counter(span.context.span_id for span in spans)
    assert set(ids.values()) == {1}, "two spans share an id"
    assert sum(span.parent is None for span in spans) == 1, "a trace has one root"
    orphans = [s.name for s in spans if s.parent is not None and s.parent.span_id not in ids]
    assert orphans == [], "a backend never finds the parent of these"
    assert all(span.end_time is not None for span in spans)


class Sink:
    """An SDK tracer provider that keeps its spans in memory."""

    def __init__(self) -> None:
        self.exporter = InMemorySpanExporter()
        self.provider = TracerProvider(shutdown_on_exit=False)
        self.provider.add_span_processor(SimpleSpanProcessor(self.exporter))

    def spans(self) -> tuple[ReadableSpan, ...]:
        return self.exporter.get_finished_spans()


@pytest.fixture(scope="module")
def totals(request: pytest.FixtureRequest) -> Iterator[Counter[str]]:
    """What the runs of this file held, printed once they are done, past pytest's capture."""
    count: Counter[str] = Counter()
    yield count
    capture = request.config.pluginmanager.getplugin("capturemanager")
    line = (
        "\ntrace completeness: {complete}/{runs} runs complete, live and exported: "
        "{model call} model calls, {tool call} tool calls, {cut-off attempt} cut-off attempts, "
        "{question} questions to a person, {segment} pauses and stops, each in exactly one span; "
        "the calls' costs add up to the run's in the {cost known} runs whose cost is known "
        "({cost money} of them cost money)"
    ).format_map(count)
    with capture.global_and_fixture_disabled():
        print(line)


@pytest.mark.asyncio
@pytest.mark.proof(CLAIM)
@pytest.mark.parametrize("case", [suite.as_param(case) for case in suite.CASES])
async def test_the_trace_of_every_conformance_run_is_complete(
    case: suite.Case, journals: Callable[[], Journal], totals: Counter[str]
) -> None:
    """The case's story, played with the live hook in the agent; then its log, exported. Both traces hold exactly what the log holds, and each model call has the cost the log gives it, or none when the log cannot tell."""
    totals["runs"] += 1
    live, after = Sink(), Sink()
    hook = OpenTelemetryHooks(tracer_provider=live.provider, journal=journals())
    # A row about the context limit depends on its replies' own counts: made-up ones would
    # tell the agent that the next request fits.
    recorder = suite.Recorder if "max_context_tokens" in case.agent else Counted
    model = recorder(case.provider() if case.provider else FakeLLM(*case.script))
    priced = {} if "budget_usd" in case.agent else PRICED
    options = {**priced, **case.agent, "hooks": [*case.agent.get("hooks", ()), hook]}
    run_id = f"trace-{case.id}"

    def new_agent() -> Agent:
        return Agent(
            "fake",
            provider=model,
            tools=suite.TOOLS,
            system=suite.SYSTEM,
            journal=journals(),
            **options,
        )

    try:
        # At least the suite's own deadline: one row gives itself 1 s, which a loaded machine can
        # take for a log on disk that is also traced. A hang still runs past DEADLINE_S.
        async with asyncio.timeout(max(case.deadline_s, suite.DEADLINE_S)):
            result = (await suite.drive(case, new_agent, journals, run_id))[-1]
            records = await journals().load(run_id)
    finally:
        await model.aclose()
    hook.close()
    export_run(records, tracer_provider=after.provider)
    count(totals, assert_complete((live, after), records, result), result)


def assert_complete(sinks: Sequence[Sink], records: Sequence[Record], result: RunResult) -> Items:
    """Each sink holds the run's whole trace and nothing else. Returns what the log holds."""
    start = records[0].event
    assert isinstance(start, RunStarted)
    expected = items_in_log(records)
    for sink in sinks:
        spans = sink.spans()
        assert_one_tree(spans, run_trace_id(start.run_id, start.nonce))
        assert items_in_trace(spans) == expected
        assert_costs(spans, costs_in_log(records), result)
    return expected


def assert_costs(
    spans: Sequence[ReadableSpan], costs: Sequence[float | None], result: RunResult
) -> None:
    """The model calls whose cost the log tells carry it, under both keys, and nothing else has
    either: a missing cost is unknown, never 0. All known, they add up to the run's."""
    told = [cost for cost in costs if cost is not None]
    assert (len(told) == len(costs)) is (result.cost_usd is not None)
    for key in BACKEND_COSTS:
        costed = [span.attributes or {} for span in spans if key in (span.attributes or {})]
        assert all(attributes["gen_ai.operation.name"] == "chat" for attributes in costed)
        sent = sorted(attributes[key] for attributes in costed)
        assert sent == pytest.approx(sorted(told), rel=1e-12, abs=1e-15)
        if result.cost_usd is not None:
            assert sum(sent) == pytest.approx(result.cost_usd, rel=1e-12, abs=1e-15)


def count(totals: Counter[str], items: Items, result: RunResult) -> None:
    """Add one complete run to the totals."""
    totals["complete"] += 1
    totals["cost known"] += result.cost_usd is not None
    totals["cost money"] += bool(result.cost_usd)
    for item, times in items.items():
        totals[item[0]] += times


@pytest.mark.asyncio
@pytest.mark.proof(CLAIM)
async def test_the_trace_of_a_run_that_lost_model_calls_is_complete(
    journals: Callable[[], Journal], totals: Counter[str]
) -> None:
    """The ways a model call is lost that no row of the table has: its process dies while the call is in the air, it fails after two attempts that may be billed (the run waits for its provider), and it answers after one lost attempt. Each request has its one span, and with a price known, the reservation of each lost attempt is in the cost of the call that lost it."""
    totals["runs"] += 1
    live, after = Sink(), Sink()
    hook = OpenTelemetryHooks(tracer_provider=live.provider, journal=journals())
    in_the_air = asyncio.Event()

    class Hangs:
        async def complete(self, request: ModelRequest) -> ModelResponse:
            in_the_air.set()
            await asyncio.Event().wait()
            raise AssertionError("unreachable")

    def new_agent(model: Provider) -> Agent:
        price = {"fake": Price(input=1.0, output=2.0)}
        return Agent(
            "fake", provider=model, journal=journals(), hooks=[hook], prices=price,
            max_output_tokens=100,
        )  # fmt: skip

    outage = ProviderError("HTTP 500: overloaded", status=500, retryable=True, lost_attempts=2)
    late = reply("done", usage=Usage(input_tokens=10, output_tokens=5), lost_attempts=1)
    model = FakeLLM(outage, late)
    async with asyncio.timeout(suite.DEADLINE_S):
        task = asyncio.create_task(new_agent(Hangs()).arun(suite.INPUT, run_id="lost"))
        await in_the_air.wait()
        task.cancel()  # to the log, the process died
        with pytest.raises(asyncio.CancelledError):
            await task
        waits = await new_agent(model).arun(run_id="lost")
        result = await new_agent(model).arun(run_id="lost")
        records = await journals().load("lost")
    assert waits.stop_reason is StopReason.PROVIDER_UNAVAILABLE and result.ok
    hook.close()
    export_run(records, tracer_provider=after.provider)
    items = assert_complete((live, after), records, result)
    assert sum(times for item, times in items.items() if item[0] == "model call") == 3
    reserved = [r.event.reserved_usd for r in records if isinstance(r.event, ModelRequested)]
    assert result.cost_usd is not None and None not in reserved
    assert result.cost_usd > sum(r for r in reserved if r is not None)  # 4 were lost, of 3 calls
    count(totals, items, result)
