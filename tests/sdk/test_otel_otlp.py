"""What a tracing backend gets: real OTLP requests, over HTTP, decoded as a backend decodes them.

The tests of test_otel.py read the SDK's own span objects. Here three processes trace a run with
the exporter a service uses (``OTLPSpanExporter``, protobuf over HTTP, in a
``BatchSpanProcessor``), and a small receiver on this machine takes the requests as a collector
does and decodes them with OpenTelemetry's own protobuf classes. So ids, times, statuses, links
and money are checked after they were encoded, sent and decoded. No backend is asked and nothing
leaves the machine: what a certain product shows is not tested here (adr/0004 has the steps to
look at that by hand).

They need ``opentelemetry-exporter-otlp-proto-http`` (the ``otel-test`` group has it), and skip
without it.
"""

from __future__ import annotations

import asyncio
import gzip
import re
import signal
import subprocess
import sys
import threading
from collections import Counter
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("opentelemetry.exporter.otlp.proto.http")
pytest.importorskip("opentelemetry.sdk")

from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import (
    ExportTraceServiceRequest,
    ExportTraceServiceResponse,
)
from opentelemetry.proto.trace.v1.trace_pb2 import Span, Status
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor

import meshloop
from meshloop import JsonlJournal, Record
from meshloop.otel import SCHEMA_URL, export_run, run_trace_id
from meshloop.state import RunState
from tests.sdk.test_docs_examples import (
    NOT_RUN,
    GroqServer,
    groq,  # noqa: F401  (a fixture: importing it makes it available here)
    readme_examples,
)
from tests.sdk.test_otel import family, run_child

SERVICE = "refund-service"
ROOT = Path(__file__).resolve().parents[2]


class Receiver:
    """An OTLP/HTTP endpoint on this machine that keeps every span it is sent."""

    def __init__(self) -> None:
        self.spans: list[Span] = []
        self.scopes: set[tuple[str, str]] = set()  # (name, schema URL)
        self.services: set[str] = set()
        receiver = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                body = self.rfile.read(int(self.headers["Content-Length"]))
                if self.headers.get("Content-Encoding") == "gzip":
                    body = gzip.decompress(body)
                good = self.path == "/v1/traces"
                good = good and self.headers["Content-Type"] == "application/x-protobuf"
                if good:
                    receiver.take(ExportTraceServiceRequest.FromString(body))
                self.send_response(200 if good else 400)
                self.send_header("Content-Type", "application/x-protobuf")
                self.end_headers()
                self.wfile.write(ExportTraceServiceResponse().SerializeToString())

            def log_message(self, *args: object) -> None:
                """Say nothing on stderr."""

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_port}/v1/traces"

    def take(self, request: ExportTraceServiceRequest) -> None:
        for of_resource in request.resource_spans:
            self.services.add(values(of_resource.resource)["service.name"])
            for of_scope in of_resource.scope_spans:
                self.scopes.add((of_scope.scope.name, of_scope.schema_url))
                self.spans += of_scope.spans

    def of_trace(self, trace_id: str) -> list[Span]:
        return [span for span in self.spans if span.trace_id.hex() == trace_id]


@pytest.fixture
def receiver() -> Iterator[Receiver]:
    made = Receiver()
    thread = threading.Thread(target=made.server.serve_forever, daemon=True)
    thread.start()
    yield made
    made.server.shutdown()
    made.server.server_close()
    thread.join()


def values(holder: Any) -> dict[str, Any]:
    """The attributes of a decoded span, event or resource, as Python values."""
    return {a.key: getattr(a.value, a.value.WhichOneof("value")) for a in holder.attributes}


# One process of the service: it starts or goes on with run "r1", and dies after a record if told.
PROCESS = """
import asyncio, os, signal, sys
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor
from meshloop import Agent, Hooks, JsonlJournal, Price, Usage, tool
from meshloop.otel import OpenTelemetryHooks
from meshloop.testing import FakeLLM, call, calls, reply

url, folder, service, sent, dies = sys.argv[1:4] + [int(n) for n in sys.argv[4:]]
provider = TracerProvider(resource=Resource({"service.name": service}))
slow = 600_000  # a batch goes out when it is told to, never because the machine was slow
provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter(url), schedule_delay_millis=slow))

class Dies(Hooks):
    def on_event(self, run_id, record):
        if record.seq == sent:
            provider.force_flush()
        if record.seq == dies:
            os.kill(os.getpid(), signal.SIGKILL)

@tool
def look() -> str:
    "Look at the order."
    return "it is broken"

@tool(idempotent=True, requires_approval=True)
def pay() -> str:
    "Pay the money back."
    return "paid"

usage = Usage(input_tokens=1000, output_tokens=50)
def model(request):
    said = sum(message.role == "assistant" for message in request.messages)
    return [calls(call("look", id="c1"), usage=usage), calls(call("pay", id="c2"), usage=usage),
            reply("Refunded.", usage=usage)][said]

journal = JsonlJournal(folder, full_fsync=False)
hook = OpenTelemetryHooks(tracer_provider=provider, journal=journal, agent_name="refunds")
agent = Agent("m", provider=FakeLLM(*[model] * 9), tools=[look, pay], journal=journal,
              hooks=[hook, Dies()], max_output_tokens=100, prices={"m": Price(input=1.0, output=2.0)})
log = asyncio.run(journal.load("r1"))
paused = bool(log) and log[-1].event.type in ("approval_requested", "run_paused")
result = agent.run(None if log else "Refund order 7.", run_id="r1",
                   approvals={"c2": True} if paused else None)
hook.close()
provider.shutdown()
print(result.stop_reason.value)
"""


def play(receiver: Receiver, folder: Path, *, sent: int = -1, dies: int = -1) -> str:
    """Run one process of the service; what it stopped for, or ``killed``."""
    done = run_child(PROCESS, receiver.url, folder, SERVICE, sent, dies)
    if dies >= 0:
        assert done.returncode == -signal.SIGKILL, done.stderr
        return "killed"
    assert done.returncode == 0, done.stderr
    return done.stdout.strip()


def export(receiver: Receiver, log: list[Record], **settings: Any) -> str:
    provider = TracerProvider(resource=Resource({"service.name": SERVICE}))
    provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter(receiver.url)))
    trace_id = export_run(log, tracer_provider=provider, **settings)
    provider.shutdown()
    return trace_id


def exporter_sends_schema_urls(receiver: Receiver) -> bool:
    """Whether the installed exporter sends a tracer's schema URL: the oldest one allowed (1.30)
    leaves it out for every tracer. That ours has it is checked in test_otel.py."""
    receiver.scopes.clear()
    provider = TracerProvider()
    provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter(receiver.url)))
    tracer = provider.get_tracer("another library", schema_url="https://example.com/schema")
    tracer.start_span("anything").end()
    provider.shutdown()
    [(_, schema_url)] = receiver.scopes
    return bool(schema_url)


def stored_by_id(spans: list[Span]) -> dict[bytes, Span]:
    """What a backend that keeps one span for each id holds. Every copy says the same, so it does
    not matter which one it keeps."""
    kept: dict[bytes, Span] = {}
    for span in spans:
        assert kept.setdefault(span.span_id, span) == span, f"two copies of {span.name} differ"
    return kept


def cost(spans: Any) -> float:
    return sum(values(span).get("gen_ai.usage.cost", 0.0) for span in spans)


def assert_is_one_whole_tree(kept: dict[bytes, Span], agent: str = "refunds") -> None:
    (root,) = [span for span in kept.values() if not span.parent_span_id]
    assert (root.name, values(root)["langsmith.is_root"]) == (f"run {agent}", True)
    for span in kept.values():
        assert (len(span.trace_id), len(span.span_id)) == (16, 8)
        assert 0 < span.start_time_unix_nano <= span.end_time_unix_nano
        if span is root:
            continue
        parent = kept[span.parent_span_id]
        assert (parent is root) == (span.name == f"invoke_agent {agent}")
        if parent is not root:
            assert parent.start_time_unix_nano <= span.start_time_unix_nano
            assert span.end_time_unix_nano <= parent.end_time_unix_nano


# The records of the run these tests play: 0 run_started, 1 and 2 the first model call, 3 the
# result of look, 4 and 5 the second model call, 6 the question to a person, 7 the answer, 8 the
# start of the payment. Each pair is a process that is killed: the record up to which its spans
# were sent (-1: none were), and the record it dies at.
STORIES = {
    "normal": [],
    "killed in the middle of a segment": [(2, 3)],
    "killed in a model call with nothing sent": [(-1, 4)],
    "killed just after a clean pause": [(-1, 6)],
    "killed after a pause and in the payment": [(-1, 6), (7, 8)],
}


@pytest.mark.asyncio
@pytest.mark.skipif(not hasattr(signal, "SIGKILL"), reason="needs POSIX signals")
@pytest.mark.parametrize("kills", STORIES.values(), ids=STORIES)
async def test_a_backend_gets_one_whole_trace_with_the_cost_once(receiver, tmp_path, kills):
    """A run that pauses for an approval, traced by a process for each stretch, some of them killed. Decoded from the OTLP requests, the live trace is one tree with one root, every parent there, in the trace id the log gives, and no cost counted twice. An export of the log sends the same spans under the same ids and adds only what a kill lost: a backend that keeps one span for each id then has the run's cost exactly."""
    for sent, dies in kills:
        play(receiver, tmp_path, sent=sent, dies=dies)
    stops = [play(receiver, tmp_path)]
    if stops == ["needs_approval"]:
        stops.append(play(receiver, tmp_path))
    assert stops[-1] == "answer"
    async with asyncio.timeout(60):
        log = await JsonlJournal(tmp_path).load("r1")
    spent = RunState.from_events([record.event for record in log]).cost_usd
    assert spent > 0

    trace_id = run_trace_id("r1", log[0].event.nonce)
    live = receiver.of_trace(trace_id)
    assert len(live) == len(receiver.spans)
    assert_is_one_whole_tree(stored_by_id(live))
    calls = Counter(s.span_id for s in live if s.name.startswith(("chat", "execute_tool")))
    assert set(calls.values()) == {1}  # so not even a backend that keeps every copy doubles it
    if kills:
        assert cost(live) < spent + 1e-12
    else:
        assert cost(live) == pytest.approx(spent, rel=1e-12)

    receiver.spans.clear()
    assert export(receiver, log, agent_name="refunds") == trace_id
    exported = receiver.of_trace(trace_id)
    kept = stored_by_id(live + exported)
    assert set(kept) == {span.span_id for span in exported}
    assert len(kept) == len(exported)
    assert_is_one_whole_tree(kept)
    assert cost(kept.values()) == pytest.approx(spent, rel=1e-12)

    assert receiver.services == {SERVICE}
    scopes = set(receiver.scopes)
    assert scopes == {("meshloop", SCHEMA_URL if exporter_sends_schema_urls(receiver) else "")}
    kinds = {span.name.split()[0]: span.kind for span in kept.values()}
    internal, client = Span.SPAN_KIND_INTERNAL, Span.SPAN_KIND_CLIENT
    assert kinds == {
        "run": internal,
        "invoke_agent": internal,
        "chat": client,
        "execute_tool": internal,
    }
    asked = [e.name for s in kept.values() for e in s.events]
    assert asked == ["meshloop.approval.requested", "meshloop.approval.decided"]
    for span in kept.values():
        cut_off = values(span).get("error.type") == "cut_off"
        assert (span.status.code == Status.STATUS_CODE_ERROR) == cut_off


def test_a_backend_gets_the_link_from_a_child_run_to_the_call(receiver):
    """The link a backend draws from a child run to the tool call that started it arrives as the parent's trace id and the id of a span that is in the parent's trace."""
    parent, child = family()
    parent_trace = export(receiver, parent)
    child_trace = export(receiver, child, parent=parent)
    (root,) = [s for s in receiver.of_trace(child_trace) if not s.parent_span_id]
    (link,) = root.links
    assert link.trace_id.hex() == parent_trace
    (called,) = [s for s in receiver.of_trace(parent_trace) if s.span_id == link.span_id]
    assert called.name == "execute_tool charge"


def test_the_tracing_examples_of_the_readme_run_as_written(
    receiver,
    monkeypatch,
    groq: GroqServer,  # noqa: F811
):
    """The two examples of the README's section on tracing, run in order as they are written, against a collector on this machine and a scripted model server. The first sends a whole trace. The second sends the stored run again, under the same ids: every span equals the one that is there."""
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_ENDPOINT", receiver.url.removesuffix("/v1/traces"))
    live_example, export_example = (
        code for _, code in readme_examples() if any(piece in code for piece in NOT_RUN)
    )
    ran: dict[str, Any] = {"__name__": "__docs_example__"}
    exec(compile(live_example, "<README tracing>", "exec"), ran)
    assert ran["result"].ok and len(groq.requests) == 2
    live = list(receiver.spans)
    names = Counter(span.name for span in live)
    assert names == {
        "run prices": 1,
        "invoke_agent prices": 1,
        "chat llama-3.3-70b-versatile": 2,
        "execute_tool get_price": 1,
    }

    ran = {"__name__": "__docs_example__"}
    exec(compile(export_example, "<README export>", "exec"), ran)
    assert {span.trace_id.hex() for span in receiver.spans} == {ran["trace_id"]}
    assert len(receiver.spans) == 2 * len(live)
    assert len(stored_by_id(receiver.spans)) == len(live)
    assert receiver.services == {"shop"}


@pytest.mark.skipif(not hasattr(signal, "SIGKILL"), reason="needs POSIX signals")
def test_the_check_for_a_real_backend_says_what_the_backend_got(receiver, tmp_path):
    """The script a person runs once against a real backend, here against the receiver. What it prints for the live runs and after the export is what arrived: the number of spans, of copies, and of spans still missing."""

    def check(*options: str) -> dict[str, tuple[str, list[int]]]:
        done = subprocess.run(
            [
                sys.executable,
                ROOT / "examples" / "otel_backend_check.py",
                tmp_path / "runs",
                *options,
            ],
            capture_output=True,
            text=True,
            timeout=180,
            env={
                "PATH": "",
                "PYTHONPATH": str(Path(meshloop.__file__).resolve().parents[1]),
                "PYTHONDONTWRITEBYTECODE": "1",
                "OTEL_EXPORTER_OTLP_ENDPOINT": receiver.url.removesuffix("/v1/traces"),
            },
        )
        assert done.returncode == 0, done.stderr
        lines = done.stdout.splitlines()
        assert len(lines) == 9
        found = {}
        for run, whole, accepted in zip(lines[::3], lines[1::3], lines[2::3], strict=True):
            name, _, trace_id = run.partition(": trace ")
            counts = [int(n) for n in re.findall(r"(\d+) (?:spans|more|missing)", whole + accepted)]
            found[name] = (trace_id, counts)
        return found

    for options in ((), ("--export",)):
        told = check(*options)
        assert list(told) == ["normal", "paused", "killed"]
        for name, (trace_id, (whole, unique, copies, missing)) in told.items():
            arrived = receiver.of_trace(trace_id)
            assert (unique, copies) == (len(stored_by_id(arrived)), len(arrived) - unique)
            assert missing == whole - unique
            assert missing == (1 if name == "killed" and not options else 0), name
            assert_is_one_whole_tree(stored_by_id(arrived), "check")
