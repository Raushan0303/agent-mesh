"""Look at three traces in a real tracing backend: a normal, a paused and a killed run.

The tests check what meshloop sends, not what a backend shows. This plays the runs that matter and
says what to expect, so that a person can look once. No model key is needed. It sends the spans to
the OTLP endpoint that OpenTelemetry's own variables name:

    pip install 'meshloop[otel]' opentelemetry-sdk opentelemetry-exporter-otlp-proto-http
    export OTEL_EXPORTER_OTLP_ENDPOINT=http://localhost:4318
    python examples/otel_backend_check.py runs            # play the runs, traced live
    python examples/otel_backend_check.py runs --export   # later: send the stored logs, whole

``runs`` is a new folder for the logs. Each run is driven by processes of its own. In the killed run
the first one stops itself with SIGKILL, with some spans sent and some not (so this needs macOS or
Linux). adr/0004 says what to look for.
"""

from __future__ import annotations

import argparse
import asyncio
import os
import signal
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path

try:
    from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
    from opentelemetry.sdk.resources import Resource
    from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
    from opentelemetry.sdk.trace.export import (
        BatchSpanProcessor,
        SimpleSpanProcessor,
        SpanExportResult,
    )
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
except ImportError as missing:
    raise SystemExit(
        "this check needs: pip install 'meshloop[otel]' opentelemetry-sdk "
        "opentelemetry-exporter-otlp-proto-http"
    ) from missing

from meshloop import Agent, Hooks, JsonlJournal, Price, Record, Usage, tool
from meshloop.otel import OpenTelemetryHooks, export_run
from meshloop.state import RunState
from meshloop.testing import FakeLLM, call, calls, reply

RUNS = ("normal", "paused", "killed")
AGENT_NAME = "check"
SENT_UP_TO, KILLED_AT = 2, 4  # the first model call gets out; the second dies in the air
USAGE = Usage(input_tokens=1000, output_tokens=50)


class Counted(OTLPSpanExporter):
    """Writes down the id of each span the backend accepted."""

    accepted: Path

    def export(self, spans: Sequence[ReadableSpan]) -> SpanExportResult:
        result = super().export(spans)
        if result is SpanExportResult.SUCCESS:
            with self.accepted.open("a") as out:
                out.writelines(f"{s.context.span_id:016x}\n" for s in spans if s.context)
        return result


def tracing(folder: Path, name: str) -> TracerProvider:
    exporter = Counted()
    exporter.accepted = folder / f"{name}.sent"
    provider = TracerProvider(resource=Resource({"service.name": "meshloop-check"}))
    # A batch goes out when it is asked to, so that the kill loses the same spans each time.
    provider.add_span_processor(BatchSpanProcessor(exporter, schedule_delay_millis=600_000))
    return provider


class Dies(Hooks):
    """Kills this process at one record, with the spans of the first ones sent."""

    def __init__(self, provider: TracerProvider) -> None:
        self.provider = provider

    def on_event(self, run_id: str, record: Record) -> None:
        if record.seq == SENT_UP_TO:
            self.provider.force_flush()
        if record.seq == KILLED_AT:
            os.kill(os.getpid(), signal.SIGKILL)


@tool
def lookup_order(order: int) -> str:
    """Look up an order."""
    return f"order {order} arrived broken"


@tool
def refund(order: int) -> str:
    """Refund an order."""
    return f"refund rf_{order} was issued"


@tool(requires_approval=True)
def refund_with_approval(order: int) -> str:
    """Refund an order. A person approves every refund."""
    return f"refund rf_{order} was issued"


def drive(folder: Path, name: str, dies: bool) -> None:
    """One process: start the run ``name``, or go on with it."""
    provider, journal = tracing(folder, name), JsonlJournal(folder)
    log = asyncio.run(journal.load(name))
    pay = refund_with_approval if name == "paused" else refund
    script = [
        calls(call("lookup_order", {"order": 7}, id="c1"), usage=USAGE),
        calls(call(pay.name, {"order": 7}, id="c2"), usage=USAGE),
        reply("Order 7 arrived broken, so I refunded it.", usage=USAGE),
    ]
    said = sum(record.event.type == "model_responded" for record in log)
    hook = OpenTelemetryHooks(tracer_provider=provider, journal=journal, agent_name=AGENT_NAME)
    agent = Agent(
        "scripted-model",
        provider=FakeLLM(*script[said:]),
        tools=[lookup_order, pay],
        journal=journal,
        hooks=[hook, Dies(provider)] if dies else [hook],
        prices={"scripted-model": Price(input=1.0, output=2.0)},
        max_output_tokens=100,
    )
    approvals = {"c2": True} if name == "paused" and log else None
    agent.run(None if log else "Refund order 7 if it is broken.", run_id=name, approvals=approvals)
    hook.close()
    provider.shutdown()


def play(folder: Path, name: str) -> None:
    """Play a run with as many processes as it needs."""
    me = [sys.executable, __file__, str(folder), "--process", name]
    first = subprocess.run([*me, "--dies"] if name == "killed" else me)
    if name == "killed" and first.returncode != -signal.SIGKILL:
        raise SystemExit("the first process of the killed run was not killed")
    if name != "normal":
        subprocess.run(me, check=True)


def report(folder: Path, name: str) -> None:
    """What the backend should show for a run, from its log and the spans it accepted."""
    log = asyncio.run(JsonlJournal(folder).load(name))
    memory, provider = InMemorySpanExporter(), TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(memory))
    trace_id = export_run(log, tracer_provider=provider, agent_name=AGENT_NAME)
    whole = len(memory.get_finished_spans())
    sent = folder / f"{name}.sent"
    ids = sent.read_text().split() if sent.exists() else []
    state = RunState.from_events([record.event for record in log])
    print(f"{name}: trace {trace_id}")
    print(f"  the whole trace: {whole} spans, {state.cost_usd:.6f} USD")
    print(
        f"  accepted so far: {len(set(ids))} spans, {len(ids) - len(set(ids))} more copies, "
        f"{whole - len(set(ids))} missing"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Three runs to look at in a tracing backend.")
    parser.add_argument("folder", type=Path, help="a new folder for the runs' logs")
    parser.add_argument("--export", action="store_true", help="send the stored logs, whole")
    parser.add_argument("--process", choices=RUNS, help=argparse.SUPPRESS)
    parser.add_argument("--dies", action="store_true", help=argparse.SUPPRESS)
    given = parser.parse_args()
    folder: Path = given.folder
    if given.process:
        drive(folder, given.process, given.dies)
        return
    if given.export:
        for name in RUNS:
            provider = tracing(folder, name)
            log = asyncio.run(JsonlJournal(folder).load(name))
            export_run(log, tracer_provider=provider, agent_name=AGENT_NAME)
            provider.shutdown()
    else:
        folder.mkdir(parents=True)  # a folder that is there holds other runs
        for name in RUNS:
            play(folder, name)
    for name in RUNS:
        report(folder, name)


if __name__ == "__main__":
    main()
