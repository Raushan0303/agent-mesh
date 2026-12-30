"""The modules together, in the shapes the products use them (gap X5).

Each module's own tests import only that module. A product does not: DOS keeps its runs in a
database journal and sends traces to OpenTelemetry, runs its suites through meshloop.evals
over MCP tools, and recalls facts from memory in traced runs. A promise one module makes can
lean on another (a trace is read from the journal; an eval's store key walks every tool's
settings; recalled facts enter through the run's log), so each shape gets one test here:

1. OpenTelemetry over the SQLite journal: a run that pauses and is resumed through a second
   journal object, as a second process would, gives live spans equal to an export of its
   stored log.
2. An eval over MCP tools: a suite whose agent's tools come from an MCP server over stdio
   runs, grades and stores its trials; run again, it reads them back without a model call or
   a tool call on the server.
3. Memory under OpenTelemetry: a run that recalls facts at its start is traced live and
   exported, the two agree, and the recalled fact is in the trace's input.

Every await sits under asyncio.timeout, so a bug fails instead of hanging. The OpenTelemetry
tests skip without its SDK installed (the otel extra).
"""

from __future__ import annotations

import asyncio
import json
import sys
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from meshloop import Agent, StopReason, tool
from meshloop.evals import Case, Outcome, Setup, Suite, called, contains
from meshloop.journal_sqlite import SqliteJournal
from meshloop.mcp import MCPClient, Stdio
from meshloop.memory import InMemoryMemory, MemoryContext
from meshloop.otel import OpenTelemetryHooks, export_run
from meshloop.testing import FakeLLM, call, calls, reply
from meshloop.types import ModelRequest, ModelResponse, Usage

pytestmark = pytest.mark.asyncio

TIMEOUT_S = 20.0  # an MCP server process starts well within this; it turns a hang into a fail
SERVER = Path(__file__).parent / "data" / "mcp_server.py"
TURN = Usage(input_tokens=200, output_tokens=20)
LEARNED = datetime(2026, 12, 1, tzinfo=UTC)  # when the remembered facts were learned


@pytest.fixture
def tracers() -> Iterator[Any]:
    """Makes in-memory OpenTelemetry tracer setups: one for live spans, one for an export."""
    pytest.importorskip("opentelemetry.sdk")
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

    made: list[tuple[Any, Any]] = []

    def make() -> tuple[Any, Any]:
        exporter = InMemorySpanExporter()
        provider = TracerProvider(shutdown_on_exit=False)
        provider.add_span_processor(SimpleSpanProcessor(exporter))
        made.append((provider, exporter))
        return provider, exporter

    yield make
    for provider, _ in made:
        provider.shutdown()


def spans_as_data(spans: Any) -> list[dict[str, Any]]:
    """Finished spans as plain data that two tracer setups can compare. Of two with one id the
    later counts, as in a backend: a process that goes on with a run sends its run span again.
    A parent is named by its place in a stable order."""
    kept = {s.context.span_id: s for s in spans}.values()
    order = sorted(kept, key=lambda s: (s.start_time, s.end_time, s.name))
    place = {s.context.span_id: n for n, s in enumerate(order)}
    return [
        {
            "name": s.name,
            "trace": s.context.trace_id,
            "parent": None if s.parent is None else place.get(s.parent.span_id, "outside"),
            "times": (s.start_time, s.end_time),
            "attributes": dict(s.attributes),
            "events": [(e.name, e.timestamp, dict(e.attributes)) for e in s.events],
            "status": s.status.status_code.name,
        }
        for s in order
    ]


# ---------------------------------------------------------------------------------------------
# 1. OpenTelemetry over the SQLite journal
# ---------------------------------------------------------------------------------------------


@tool
def lookup_order(order: int) -> str:
    """Look up an order."""
    return json.dumps({"order": order, "status": "arrived broken"})


@tool(requires_approval=True)
def refund(order: int, amount_usd: float) -> str:
    """Refund an order."""
    return f"refund rf_{order} was issued"


def refund_agent(journal: SqliteJournal, hook: OpenTelemetryHooks, llm: FakeLLM) -> Agent:
    return Agent("fake", provider=llm, tools=[lookup_order, refund], journal=journal, hooks=[hook])


async def test_a_traced_run_on_the_sqlite_journal_exports_the_spans_it_sent_live(tracers, tmp_path):
    """The shape DOS runs: runs in a database journal, traced live. The run looks an order up, asks to refund it and pauses for the approval; a second SqliteJournal on the same file, with a hook of its own, resumes it, as another worker process would. Every span the two live hooks sent equals, field for field, the spans an export of the stored log gives, under one trace."""
    (live, live_spans), (after, after_spans) = tracers(), tracers()
    llm = FakeLLM(
        calls(
            call("lookup_order", {"order": 7}, id="c1"),
            call("refund", {"order": 7, "amount_usd": 25}, id="c2"),
            usage=TURN,
            cost_usd=0.001,
        ),
        reply("Refunded $25.", usage=TURN, cost_usd=0.001),
    )
    database = tmp_path / "runs.db"
    first, later = SqliteJournal(database), SqliteJournal(database)
    try:
        async with asyncio.timeout(TIMEOUT_S):
            hook = OpenTelemetryHooks(tracer_provider=live, journal=first)
            paused = await refund_agent(first, hook, llm).arun("Refund order 7.", run_id="r")
            hook = OpenTelemetryHooks(tracer_provider=live, journal=later)
            done = await refund_agent(later, hook, llm).arun(run_id="r", approvals={"c2": True})
            log = await later.load("r")
    finally:
        first.close()
        later.close()
    trace_id = export_run(log, tracer_provider=after)
    assert paused.stop_reason is StopReason.NEEDS_APPROVAL and done.ok
    sent = spans_as_data(live_spans.get_finished_spans())
    assert sent and sent == spans_as_data(after_spans.get_finished_spans())
    assert {f"{span['trace']:032x}" for span in sent} == {trace_id}


# ---------------------------------------------------------------------------------------------
# 2. An eval over MCP tools
# ---------------------------------------------------------------------------------------------


def emails_through_the_server(request: ModelRequest) -> ModelResponse:
    """A model at temperature 0: send the email through the server, then say what it said."""
    results = [m for m in request.messages if getattr(m, "role", "") == "tool"]
    if not results:
        email = {"to": "ada@example.com", "body": "Your order shipped."}
        return calls(call("test__send_email", email, id="c1"), usage=TURN, cost_usd=0.001)
    return reply(results[0].content, usage=TURN, cost_usd=0.001)


def emails_sent(log: Path) -> int:
    """The emails the server really sent: it logs each side effect it performs."""
    if not log.exists():
        return 0
    lines = [json.loads(line) for line in log.read_text().splitlines() if line.strip()]
    return sum(line.get("tool") == "send_email" for line in lines)


def always(call: Any, ctx: Any) -> bool:
    return True  # the suite approves every send: what it grades is that the agent sends


async def test_an_eval_whose_agent_uses_mcp_tools_runs_grades_and_reads_back_for_free(tmp_path):
    """The shape DOS's suites take: an eval over an agent whose tools come from an MCP server. The eval's store key walks every tool's settings, so an MCP tool must be placed like any other; each trial sends its email through the server, passes its graders and is stored. A second run of the eval on the same store reads every trial back: no model call, and no email sent again."""
    log = tmp_path / "server.jsonl"
    model_calls = 0

    def answer(request: ModelRequest) -> ModelResponse:
        nonlocal model_calls
        model_calls += 1
        return emails_through_the_server(request)

    server = MCPClient("test", Stdio(sys.executable, str(SERVER), "--log", str(log)), backoff_s=0.0)
    async with asyncio.timeout(TIMEOUT_S), server:
        tools = await server.tools()

        def agent(setup: Setup) -> Agent:
            llm = FakeLLM(*[answer] * 4)
            return Agent("fake", provider=llm, tools=tools, approve=always, journal=setup.journal)

        expect = [called("test__send_email"), contains("Sent to ada@example.com")]
        suite = Suite(
            "mcp", [Case("email", "Tell Ada her order shipped.", expect=expect)], agent=agent
        )
        first = await suite.arun(trials=2, store=tmp_path / "store")
        paid, sent = model_calls, emails_sent(log)
        again = await suite.arun(trials=2, store=tmp_path / "store")
    assert first.passed == first.finished == 2 and first.complete, first.table()
    assert [r.outcome for r in first.cases[0].results] == [Outcome.PASSED] * 2
    assert (paid, sent) == (4, 2)  # each trial: two model calls and one email
    assert again == first and (model_calls, emails_sent(log)) == (paid, sent)


# ---------------------------------------------------------------------------------------------
# 3. Memory under OpenTelemetry
# ---------------------------------------------------------------------------------------------


async def test_a_run_that_recalls_facts_is_traced_and_its_export_agrees(tracers, tmp_path):
    """The shape of a product that remembers its customers: facts recalled when the run starts enter through the run's log (its input), so the live trace and an export of the log agree, and the trace's input holds the recalled fact (with content capture on). A fact of another group never reaches the model or the trace."""
    (live, live_spans), (after, after_spans) = tracers(), tracers()
    memory = InMemoryMemory()
    async with asyncio.timeout(TIMEOUT_S):
        await memory.remember("Orders ship to 9 Oak Ave.", group="acme", at=LEARNED, source="s")
        await memory.remember("Orders ship to 1 Elm St.", group="globex", at=LEARNED, source="s")
        journal = SqliteJournal(tmp_path / "runs.db")
        try:
            hook = OpenTelemetryHooks(tracer_provider=live, journal=journal, capture_content=True)
            llm = FakeLLM(reply("Your orders go to 9 Oak Ave.", usage=TURN, cost_usd=0.001))
            agent = Agent("fake", provider=llm, journal=journal, hooks=[hook])
            result = await MemoryContext(memory, limit=5).arun(
                agent, "Where do my orders ship?", group="acme"
            )
            log = await journal.load(result.run_id)
        finally:
            journal.close()
    export_run(log, tracer_provider=after, capture_content=True)
    assert result.ok and "9 Oak Ave." in llm.requests[0].messages[0].content
    sent = spans_as_data(live_spans.get_finished_spans())
    assert sent and sent == spans_as_data(after_spans.get_finished_spans())
    traced = json.dumps([span["attributes"] for span in sent])
    assert "9 Oak Ave." in traced and "Elm St." not in traced
