"""What tracing costs a run: the time ``meshloop.otel``'s live hook adds, with its spread (L-B5).

    python -m pip install -e ".[otel]" --group otel-test
    python benchmarks/otel_overhead.py                       # print the table
    python benchmarks/otel_overhead.py --out result.json     # and write every number

Free, and it needs no network: a scripted model (``FakeLLM``) answers at once, so what is left is
meshloop's own work. One run is ``--turns`` model calls that each ask for one tool, then an
answer, with its log in memory (a journal on disk syncs every record, which would hide the hook).

Each round plays the same run once in each arm, in an order that turns from round to round, so a
machine that slows down slows every arm alike:

* ``off``: no hook. What the others are compared with.
* ``off again``: the same once more. Its difference from ``off`` is the noise of this machine: an
  overhead smaller than that spread is not measured here.
* ``live``: the hook with its defaults (no content), a ``BatchSpanProcessor`` as a service has,
  and an exporter that drops the spans. Metrics are on, read by an in-memory reader.
* ``live, content``: the same with ``capture_content=True``.

Two times for each arm. **Wall** is how much longer the run takes for its caller. **CPU** is the
whole process's, the batch processor's thread and the hand-over to the exporter included. What a
real exporter spends on encoding and sending is not in either: that is the exporter's cost.

The overhead of an arm is the median, over the rounds, of its time minus ``off``'s in the same
round; its spread is the 10th to the 90th percentile of those differences.
"""

from __future__ import annotations

import argparse
import asyncio
import gc
import json
import os
import platform
import statistics
import sys
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.metrics.export import InMemoryMetricReader
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor, SpanExporter, SpanExportResult
from opentelemetry.version import __version__ as OTEL_VERSION

import meshloop
from meshloop import Agent, Hooks, MemoryJournal, tool
from meshloop.otel import OpenTelemetryHooks
from meshloop.testing import FakeLLM, call, calls, reply

OFF, AGAIN, LIVE, CONTENT = "off", "off again", "live", "live, content"
ARMS = (OFF, AGAIN, LIVE, CONTENT)
WARM_UP = 5  # rounds played first and thrown away: imports, caches, the first span
TOOL_OUTPUT = '{"item": "usb-c cable", "price_usd": 4.0, "note": "' + "x" * 250 + '"}'
ANSWER = "Three cables cost $12.00 in all, and they are in stock. " * 8


@tool
def look_up(item: int) -> str:
    """Look up an item's price and stock."""
    return TOOL_OUTPUT


class Drops(SpanExporter):
    """Takes every span and does nothing with it, so no exporter's cost is measured."""

    def __init__(self) -> None:
        self.spans = 0

    def export(self, spans: Sequence[ReadableSpan]) -> SpanExportResult:
        self.spans += len(spans)
        return SpanExportResult.SUCCESS


@dataclass(frozen=True)
class Times:
    """One run's time in milliseconds: its caller's, and the whole process's CPU."""

    wall_ms: float
    cpu_ms: float


@dataclass(frozen=True)
class Spread:
    """The middle of some numbers, and where 8 in 10 of them lie."""

    median: float
    p10: float
    p90: float

    @classmethod
    def of(cls, values: Sequence[float]) -> Spread:
        tenths = statistics.quantiles(values, n=10, method="inclusive")
        return cls(*(round(v, 4) for v in (statistics.median(values), tenths[0], tenths[-1])))

    def __str__(self) -> str:
        return f"{self.median:.3f} ({self.p10:.3f} to {self.p90:.3f})"


class Bench:
    """The arms, each with tracing set up once, as a service does."""

    def __init__(self, turns: int) -> None:
        self.turns = turns
        self.exporter = Drops()
        self.tracers = TracerProvider(shutdown_on_exit=False)
        self.tracers.add_span_processor(BatchSpanProcessor(self.exporter))
        self.meters = MeterProvider(metric_readers=[InMemoryMetricReader()], shutdown_on_exit=False)
        self.hooks: dict[str, tuple[Hooks, ...]] = {
            OFF: (),
            AGAIN: (),
            LIVE: (self._hook(capture_content=False),),
            CONTENT: (self._hook(capture_content=True),),
        }
        self.count = 0
        self.records = 0  # in one run's log

    def _hook(self, *, capture_content: bool) -> OpenTelemetryHooks:
        return OpenTelemetryHooks(
            tracer_provider=self.tracers,
            meter_provider=self.meters,
            capture_content=capture_content,
        )

    async def play(self, arm: str) -> Times:
        """One run in one arm, timed. What is made for the run is made before the clock starts."""
        self.count += 1
        run_id = f"bench-{self.count}"
        # A new item each turn: the same call again and again would be a loop, and stop the run.
        asks = [calls(call("look_up", {"item": n}, id=f"c{n}")) for n in range(self.turns)]
        journal = MemoryJournal()
        agent = Agent(
            "bench/model",
            provider=FakeLLM(*asks, reply(ANSWER)),
            tools=[look_up],
            system="You buy office supplies. " * 20,
            journal=journal,
            hooks=self.hooks[arm],
            max_turns=self.turns + 1,
        )
        gc.collect()  # so no arm pays for another's garbage
        cpu, wall = time.process_time(), time.perf_counter()
        result = await agent.arun("Price 3 USB-C cables.", run_id=run_id)
        wall = time.perf_counter() - wall
        self.tracers.force_flush()  # the batch thread's work belongs to the run that made it
        cpu = time.process_time() - cpu
        if not result.ok:
            raise RuntimeError(f"the bench's run ended with {result.stop_reason}: {result.error}")
        self.records = len(await journal.load(run_id))
        return Times(wall * 1e3, cpu * 1e3)

    def close(self) -> None:
        self.tracers.shutdown()
        self.meters.shutdown()


async def measure(turns: int, rounds: int) -> dict[str, Any]:
    """Every number of the result file."""
    bench = Bench(turns)
    times: dict[str, list[Times]] = {arm: [] for arm in ARMS}
    try:
        for n in range(WARM_UP + rounds):
            first = n % len(ARMS)
            for arm in ARMS[first:] + ARMS[:first]:
                taken = await bench.play(arm)
                if n >= WARM_UP:
                    times[arm].append(taken)
        spans = bench.exporter.spans / (2 * (WARM_UP + rounds))  # two of the arms send spans
    finally:
        bench.close()

    def column(arm: str, clock: str) -> list[float]:
        return [getattr(taken, clock) for taken in times[arm]]

    def added(arm: str, clock: str) -> list[float]:
        pairs = zip(column(arm, clock), column(OFF, clock), strict=True)
        return [traced - plain for traced, plain in pairs]

    return {
        "what": "time the live OpenTelemetry hook adds to one run, in milliseconds",
        "command": f"python benchmarks/otel_overhead.py --turns {turns} --rounds {rounds}",
        "turns": turns,
        "rounds": rounds,
        "records_per_run": bench.records,
        "spans_per_run": spans,
        "meshloop": meshloop.__version__,
        "opentelemetry": OTEL_VERSION,
        "python": platform.python_version(),
        "machine": f"{platform.system()} {platform.machine()}, {os.cpu_count()} CPUs",
        "load_average": [round(v, 1) for v in os.getloadavg()] if hasattr(os, "getloadavg") else [],
        "run_ms": {
            arm: {c: asdict(Spread.of(column(arm, c))) for c in ("wall_ms", "cpu_ms")}
            for arm in ARMS
        },
        "added_ms": {
            arm: {c: asdict(Spread.of(added(arm, c))) for c in ("wall_ms", "cpu_ms")}
            for arm in ARMS
            if arm != OFF
        },
    }


def table(result: dict[str, Any]) -> str:
    """The result as the Markdown table ADR 0004 shows."""
    lines = [
        "| Arm | Run, wall ms | Added, wall ms | Added, CPU ms | Added per record, wall µs |",
        "|---|---|---|---|---|",
    ]
    for arm in ARMS:
        run = Spread(**result["run_ms"][arm]["wall_ms"])
        if arm == OFF:
            lines.append(f"| {arm} | {run} | - | - | - |")
            continue
        wall, cpu = (Spread(**result["added_ms"][arm][c]) for c in ("wall_ms", "cpu_ms"))
        each = 1e3 * wall.median / result["records_per_run"]
        lines.append(f"| {arm} | {run} | {wall} | {cpu} | {round(each, 1) + 0.0:.1f} |")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Measure what meshloop.otel adds to a run.")
    parser.add_argument("--turns", type=int, default=20, help="model calls that ask for a tool")
    parser.add_argument("--rounds", type=int, default=300, help="runs measured in each arm")
    parser.add_argument("--out", type=Path, help="write the result here, as JSON")
    args = parser.parse_args(argv)
    if args.turns < 1 or args.rounds < 2:
        parser.error("--turns must be at least 1, and --rounds at least 2")
    result = asyncio.run(measure(args.turns, args.rounds))
    print(
        f"{result['rounds']} rounds; one run is {result['records_per_run']} records and "
        f"{result['spans_per_run']:g} spans; median (10th to 90th percentile)\n"
    )
    print(table(result))
    if args.out is not None:
        args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
