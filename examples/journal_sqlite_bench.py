"""How fast SqliteJournal appends and loads, next to JsonlJournal, on this machine.

Every append is one durable commit (an fsync before it returns), so append speed is mostly
the speed of the disk's sync: the numbers say more about the machine than about the code.
Each journal runs with its own default for ``full_fsync`` (on macOS that is F_FULLFSYNC,
which makes the drive empty its cache at every commit, a few milliseconds each), unless
told otherwise. Run it on the disk where the journal will live:

    python examples/journal_sqlite_bench.py --records 1000     # the defaults, a temp folder
    python examples/journal_sqlite_bench.py --no-full-fsync    # 10,000 records, plain fsync
    python examples/journal_sqlite_bench.py --dir /var/lib/myapp

What it measures, each journal on new files:

* one run of ``--records`` records appended one after another under a lease, the way an
  agent writes: appends per second, and the time of one append (median and 99th percentile);
* ``--runs`` runs appended at the same time through one journal: appends per second in all;
* loading the run back: the first load on a new journal object (which opens the file), and
  the median of five more.
"""

from __future__ import annotations

import argparse
import asyncio
import platform
import sqlite3
import statistics
import tempfile
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from meshloop import JsonlJournal
from meshloop.events import Event, Record, RunStarted, ToolFinished, ToolStarted
from meshloop.journal_sqlite import SqliteJournal

Journal = SqliteJournal | JsonlJournal

# A tool's output of about 300 bytes, so a tool_finished record is about 400 bytes of JSON.
OUTPUT = '{"item": "usb-c cable", "price_usd": 4.0, "in_stock": 112, "note": "' + "x" * 220 + '"}'


def run_log(run_id: str, count: int) -> list[Record]:
    """A run as the agent writes it: a run_started, then tool calls that start and finish.
    Each start carries a random attempt id, as the agent's do."""
    events: list[Event] = [
        RunStarted(
            run_id=run_id,
            input="Price 3 USB-C cables and email ops.",
            model="bench/model",
            fingerprint="3f" * 32,
            nonce="0f1e2d3c4b5a69788796a5b4c3d2e1f0",
            system="You buy office supplies.",
        )
    ]
    for seq in range(1, count):
        turn, call = seq // 2, f"call_{(seq + 1) // 2}"
        if seq % 2:
            attempt = uuid.uuid4().hex
            events.append(
                ToolStarted(
                    turn=turn, call_id=call, name="price", idempotency_key=call, attempt_id=attempt
                )
            )
        else:
            events.append(ToolFinished(turn=turn, call_id=call, name="price", output=OUTPUT))
    now = time.time()
    return [Record(seq=seq, at=now + seq, event=event) for seq, event in enumerate(events)]


@dataclass(frozen=True)
class Result:
    full_fsync: bool  # what the journal used
    appends_per_s: float
    p50_ms: float
    p99_ms: float
    at_once_per_s: float
    first_load_ms: float
    load_ms: float


async def measure(make: Callable[[Path], Journal], folder: Path, records: int, runs: int) -> Result:
    # One run, one append after another, under a lease.
    journal = make(folder / "one")
    full_fsync = journal.full_fsync
    log = run_log("bench", records)
    took: list[float] = []
    async with journal.lease("bench"):
        started = time.perf_counter()
        for record in log:
            before = time.perf_counter()
            await journal.append("bench", record)
            took.append(time.perf_counter() - before)
        one_by_one = time.perf_counter() - started
    journal.close()

    # Several runs at the same time, through one journal.
    journal = make(folder / "many")
    each = max(records // runs, 2)
    logs = {f"run-{n}": run_log(f"run-{n}", each) for n in range(runs)}

    async def drive(run_id: str) -> None:
        async with journal.lease(run_id):
            for record in logs[run_id]:
                await journal.append(run_id, record)

    started = time.perf_counter()
    await asyncio.gather(*(drive(run_id) for run_id in logs))
    at_once = time.perf_counter() - started
    journal.close()

    # The first run, loaded back: on a new journal object, then five more times.
    reader = make(folder / "one")
    loads: list[float] = []
    for _ in range(6):
        started = time.perf_counter()
        loaded = await reader.load("bench")
        loads.append(time.perf_counter() - started)
        if loaded != log:
            raise SystemExit(f"{type(reader).__name__}: the run loaded is not the run written")
    reader.close()

    took.sort()
    return Result(
        full_fsync=full_fsync,
        appends_per_s=records / one_by_one,
        p50_ms=1000 * statistics.median(took),
        p99_ms=1000 * took[int(0.99 * (len(took) - 1))],
        at_once_per_s=runs * each / at_once,
        first_load_ms=1000 * loads[0],
        load_ms=1000 * statistics.median(loads[1:]),
    )


async def main() -> None:
    parser = argparse.ArgumentParser(description="Time SqliteJournal and JsonlJournal.")
    parser.add_argument("--records", type=int, default=10_000, help="records in the run")
    parser.add_argument("--runs", type=int, default=8, help="runs appended at the same time")
    parser.add_argument("--dir", type=Path, help="folder for the files (default: a temp one)")
    parser.add_argument(
        "--full-fsync",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="F_FULLFSYNC at every commit (macOS). Default: each journal's own default",
    )
    args = parser.parse_args()
    if args.records < 2 or args.runs < 1:
        parser.error("--records must be 2 or more, and --runs 1 or more")
    full: bool | None = args.full_fsync

    def sqlite_journal(folder: Path) -> SqliteJournal:
        path = folder / "runs.db"
        return SqliteJournal(path) if full is None else SqliteJournal(path, full_fsync=full)

    def jsonl_journal(folder: Path) -> JsonlJournal:
        return JsonlJournal(folder) if full is None else JsonlJournal(folder, full_fsync=full)

    journals: dict[str, Callable[[Path], Journal]] = {
        "SqliteJournal": sqlite_journal,
        "JsonlJournal": jsonl_journal,
    }
    setting = "each journal's default" if full is None else f"full_fsync={full}"
    print(
        f"{platform.system()} {platform.machine()}, Python {platform.python_version()}, "
        f"SQLite {sqlite3.sqlite_version}, {setting}: a run of {args.records:,} records, "
        f"and {args.runs} runs at the same time"
    )
    results: dict[str, Result] = {}
    with tempfile.TemporaryDirectory(dir=args.dir, prefix="meshloop-bench-") as folder:
        for name, make in journals.items():
            results[name] = await measure(make, Path(folder) / name, args.records, args.runs)

    header = (
        f"{'':<15}{'full fsync':>11}{'appends/s':>10}{'p50 ms':>9}{'p99 ms':>9}"
        f"{'at once/s':>11}{'1st load ms':>13}{'load ms':>9}"
    )
    print(f"\n{header}\n{'-' * len(header)}")
    for name, r in results.items():
        print(
            f"{name:<15}{'on' if r.full_fsync else 'off':>11}{r.appends_per_s:>10,.0f}"
            f"{r.p50_ms:>9.3f}{r.p99_ms:>9.3f}{r.at_once_per_s:>11,.0f}"
            f"{r.first_load_ms:>13.1f}{r.load_ms:>9.1f}"
        )


if __name__ == "__main__":
    asyncio.run(main())
