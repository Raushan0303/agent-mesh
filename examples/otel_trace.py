"""Trace a run that pauses for an approval and is resumed by another "process".

Needs the OpenTelemetry API and SDK, and nothing else (no API key, no network):

    pip install 'meshloop[otel]' opentelemetry-sdk
    python examples/otel_trace.py

It prints the spans twice: as the live hooks sent them, and as ``export_run`` rebuilds them
from the stored log. The two are the same, field for field and id for id, in one trace. The
second process sends the run span and the first segment again, since it cannot know that the
first process got them out: equal copies under the same ids, which this example counts once.

The agent is given its model with ``provider=``, so it sends the model string as written.
The log cannot show that, so the hook and the export are told with ``provider_name=``, and
the model is recorded as written too. (With a preset such as ``"groq/..."`` and no
``provider=``, leave ``provider_name`` out: the prefix names the provider.)

To see the trace in Jaeger, Tempo, Honeycomb or any other OTLP backend, replace the
in-memory exporter with ``OTLPSpanExporter()`` from ``opentelemetry-exporter-otlp`` in a
``BatchSpanProcessor``, and call ``provider.shutdown()`` before the process exits.
"""

import asyncio
import json
import tempfile

try:
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
except ImportError as missing:
    raise SystemExit(
        "this example needs: pip install 'meshloop[otel]' opentelemetry-sdk"
    ) from missing

from meshloop import Agent, JsonlJournal, tool
from meshloop.otel import OpenTelemetryHooks, export_run, run_trace_id
from meshloop.testing import FakeLLM, call, calls, reply


@tool
def lookup_order(order: int) -> str:
    """Look up an order."""
    return json.dumps({"order": order, "status": "arrived broken"})


@tool(requires_approval=True)
def refund(order: int, amount_usd: float) -> str:
    """Refund an order. A person approves every refund."""
    return f"refund rf_{order} was issued"


# A scripted model: turn 1 asks for both tools, turn 2 answers.
SCRIPTED = FakeLLM(
    calls(
        call("lookup_order", {"order": 7}, id="c1"),
        call("refund", {"order": 7, "amount_usd": 25}, id="c2"),
    ),
    reply("Order 7 arrived broken, so I refunded $25."),
)
# The settings the hooks and the export share: the same settings give the same spans.
SETTINGS = {"agent_name": "refunds", "provider_name": "scripted"}


def agent(folder: str, tracer_provider: TracerProvider) -> tuple[Agent, OpenTelemetryHooks]:
    """What one process builds at start-up: a journal over the shared folder and a hook."""
    journal = JsonlJournal(folder)
    hook = OpenTelemetryHooks(tracer_provider=tracer_provider, journal=journal, **SETTINGS)
    built = Agent(
        "scripted-model",
        provider=SCRIPTED,
        tools=[lookup_order, refund],
        journal=journal,
        hooks=[hook],
    )
    return built, hook


def tree(spans) -> list[str]:
    """Spans as indented lines, parents first, in time order."""
    children: dict[int | None, list] = {}
    ids = {s.context.span_id for s in spans}
    for s in spans:
        parent = s.parent.span_id if s.parent is not None and s.parent.span_id in ids else None
        children.setdefault(parent, []).append(s)
    lines: list[str] = []

    def walk(parent: int | None, depth: int) -> None:
        for s in sorted(children.get(parent, []), key=lambda s: s.start_time):
            seconds = (s.end_time - s.start_time) / 1e9
            note = s.attributes.get("meshloop.run.stop_reason") or s.attributes.get("error.type")
            lines.append(
                f"{'  ' * depth}{s.name}  {seconds:.3f}s" + (f"  [{note}]" if note else "")
            )
            lines.extend(f"{'  ' * (depth + 1)}* {e.name}" for e in s.events)
            walk(s.context.span_id, depth + 1)

    walk(None, 0)
    return lines


def by_id(spans) -> list:
    """One span for each id: the last copy that arrived."""
    return list({s.context.span_id: s for s in spans}.values())


def fields(spans) -> list[tuple]:
    """What a span says, for comparing two sets of spans."""
    return sorted(
        (
            s.name,
            s.kind.name,
            s.context.trace_id,
            s.context.span_id,
            s.parent.span_id if s.parent is not None else None,
            s.start_time,
            s.end_time,
            sorted(s.attributes.items()),
            [(e.name, e.timestamp, sorted(e.attributes.items())) for e in s.events],
            s.status.status_code.name,
        )
        for s in spans
    )


async def main() -> None:
    live = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(live))

    with tempfile.TemporaryDirectory() as folder:
        # Process 1 starts the run. The refund needs a person, so the run pauses.
        first, first_hook = agent(folder, provider)
        paused = await first.arun("Refund order 7 if it arrived broken.", run_id="order-7")
        print("process 1:", paused.stop_reason, [c.name for c in paused.pending_approvals])
        first_hook.close()  # what a process does when it stops

        # Process 2, later: new objects over the same folder. A person approved the refund.
        second, second_hook = agent(folder, provider)
        done = await second.arun(run_id="order-7", approvals={"c2": True})
        print("process 2:", done.stop_reason, done.answer)
        second_hook.close()

        # Any time later: rebuild the trace from the stored log alone.
        log = await second.journal.load("order-7")

    exported = InMemorySpanExporter()
    replay = TracerProvider()
    replay.add_span_processor(SimpleSpanProcessor(exported))
    trace_id = export_run(log, tracer_provider=replay, **SETTINGS)

    sent, rebuilt = by_id(live.get_finished_spans()), exported.get_finished_spans()
    print(f"\ntrace {trace_id} (run_trace_id gives {run_trace_id('order-7', log[0].event.nonce)})")
    print("\nlive:")
    print("\n".join(tree(sent)))
    print("\nexported from the log:")
    print("\n".join(tree(rebuilt)))
    print("\nthe same spans:", fields(sent) == fields(rebuilt) and tree(sent) == tree(rebuilt))
    provider.shutdown()
    replay.shutdown()


if __name__ == "__main__":
    asyncio.run(main())
