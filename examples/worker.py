"""A worker process to copy: it takes new work, continues what a crash cut off, and stops cleanly.

Needs nothing but meshloop: no API key, no network. In one terminal, and in as many more as you
like (every worker on the same folder):

    python examples/worker.py /tmp/shop work

and in another:

    python examples/worker.py /tmp/shop add order-1 ada@example.com

Then kill a worker with ``kill -9`` while it works, and start it again: the run goes on, and no
email is sent twice. Stop it with ``kill`` (SIGTERM), or Ctrl-C: it takes no new work, finishes
the runs it has, and exits.

What each part does, and why:

* **New work.** The task's id is the run's id. So a task that is handed over twice, or that two
  workers take at once, is one run. Once its run has a log, only ``scan`` goes on with it: a run
  that kills its worker would otherwise be started again for ever, since only ``scan`` counts how
  often that happened. A task that cannot be started or read is logged, and the next one is taken.
* **Answers.** A task leaves the list only after ``report`` has stored its answer. So a worker that
  dies between the run's end and ``report`` loses nothing: the next look finds the ended run and
  reports it. It also means that ``report`` can see one run twice (a worker that dies right after
  it stored the answer): store the answer under the run's id, so the second time changes nothing.
* **Old work.** ``recovery.scan`` as the worker starts, and then every ``SCAN_EVERY_S``, beside
  the new work. A run that another worker is driving, or this one, is left alone: it has a lease.
* **Runs that need you.** A run that waits for a person, and a run that ``scan`` has set aside
  because it was picked up 3 times and got nothing done, are named. ``recovery.try_again``
  puts a run of the second kind back.
* **Stopping.** A deploy sends SIGTERM, waits, and then sends SIGKILL. A run that is still going
  after ``--grace`` seconds is left open, and the next worker continues it. Set the grace a
  little below what your platform waits (Kubernetes: 30 seconds).

A worker does not restart itself: run it under something that does (systemd, Kubernetes, Docker).
Replace ``Tasks`` with your queue or table, and ``ScriptedModel`` and ``send_email`` with yours.
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import signal
import sqlite3
from contextlib import closing, suppress
from pathlib import Path
from types import FrameType

from meshloop import Agent, ModelRequest, ModelResponse, RunBusyError, RunResult, tool
from meshloop.journal_sqlite import SqliteJournal
from meshloop.recovery import scan, set_aside
from meshloop.testing import call, calls, reply

AT_ONCE = 4  # how many new runs one worker drives at the same time
LOOK_EVERY_S = 0.2  # how often it looks for new tasks
SCAN_EVERY_S = 60.0  # how often it looks for runs that a crash left open

logger = logging.getLogger("worker")


class Worker:
    def __init__(
        self, agent: Agent, journal: SqliteJournal, tasks: Tasks, *, grace_s: float
    ) -> None:
        self.agent, self.journal, self.tasks, self.grace_s = agent, journal, tasks, grace_s
        self.stopping = asyncio.Event()
        self.running: dict[str, asyncio.Task[None]] = {}
        self.seen: set[str] = set()  # tasks it has looked at since its last scan
        self.told: set[str] = set()  # what it has already told you about runs that need you

    async def work(self) -> None:
        """Until somebody sets ``stopping``."""
        scanning = asyncio.create_task(self.continue_old_work())
        while not self.stopping.is_set():
            try:
                await self.take_new_work()
            except Exception:  # a full disk, say: one bad look must not end the worker
                logger.exception("could not look for new work")
            await self.wait(LOOK_EVERY_S)
        await self.drain([scanning, *self.running.values()])

    async def take_new_work(self) -> None:
        for run_id, email in self.tasks.waiting():
            if self.stopping.is_set() or len(self.running) >= AT_ONCE:
                return
            if run_id in self.running or run_id in self.seen:
                continue
            self.seen.add(run_id)
            try:
                found = await self.agent.aget(run_id)
                if found is None:
                    self.running[run_id] = asyncio.create_task(self.start(run_id, email))
                elif found.finished or found.paused:  # and maybe nobody has reported that yet
                    self.report(found)
                # Else it was cut off, or another worker drives it: scan looks after it.
            except Exception:  # a damaged log, say: it must not stop the tasks behind it
                logger.exception("task %s is left alone until the next scan", run_id)

    async def start(self, run_id: str, email: str) -> None:
        try:
            self.report(await self.agent.arun(f"Send the receipt to {email}", run_id=run_id))
        except RunBusyError:
            pass  # another worker was faster
        except Exception:
            logger.exception("run %s stopped; the next scan tries again", run_id)
        finally:
            del self.running[run_id]

    async def continue_old_work(self) -> None:
        while not self.stopping.is_set():
            try:
                # ``where`` is asked before each run goes on: once we stop, no other one does.
                for result in await scan(
                    self.journal, [self.agent], where=lambda _: not self.stopping.is_set()
                ):
                    self.report(result)
                for run in await set_aside(self.journal):
                    self.tell(f"{run.run_id}: set aside after {run.pickups} pickups")
            except Exception:
                logger.exception("the scan failed; the next one tries again")
            self.seen.clear()  # look at every task again: what ended, and what failed
            await self.wait(SCAN_EVERY_S)

    def report(self, result: RunResult) -> None:
        """What became of a run. The order matters: first the answer, then the task."""
        if result.paused:
            self.tell(f"{result.run_id}: {result.stop_reason} (waits for a person)")
        elif not result.finished:
            print(f"{result.run_id}: {result.stop_reason}, goes on later", flush=True)
        elif self.tasks.has(result.run_id):  # else somebody has reported it
            store_answer(result)
            self.tasks.remove(result.run_id)

    def tell(self, line: str) -> None:
        """Say it once, not after every scan. Yours would ask the person."""
        if line not in self.told:
            self.told.add(line)
            print(line, flush=True)

    async def wait(self, seconds: float) -> None:
        """Sleep, but wake up at once when the worker is told to stop."""
        with suppress(TimeoutError):
            await asyncio.wait_for(self.stopping.wait(), seconds)

    async def drain(self, work: list[asyncio.Task[None]]) -> None:
        """Let the runs that are going end. One that takes too long is cancelled, which leaves it
        open in its log. (Not ``arun(cancel=...)``: that ends the run for good.)"""
        print(f"stopping; {len(self.running)} new runs are still going", flush=True)
        _, late = await asyncio.wait(work, timeout=self.grace_s)
        for task in late:
            task.cancel()
        await asyncio.gather(*late, return_exceptions=True)
        print("stopped", flush=True)


# ---- what you replace with your own -----------------------------------------------------------


def store_answer(result: RunResult) -> None:
    """Yours would write it to a table, under ``result.run_id``. When this raises, or the worker
    dies in it, the task stays, and it is called again for the same run."""
    print(f"{result.run_id}: {result.stop_reason}", flush=True)


class Tasks:
    """The work to do, in a table that your web application, say, writes to."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._run("CREATE TABLE IF NOT EXISTS tasks (run_id TEXT PRIMARY KEY, email TEXT)")

    def add(self, run_id: str, email: str) -> None:
        self._run("INSERT OR IGNORE INTO tasks VALUES (?, ?)", run_id, email)

    def waiting(self) -> list[tuple[str, str]]:
        return self._run("SELECT run_id, email FROM tasks ORDER BY rowid")

    def has(self, run_id: str) -> bool:
        return bool(self._run("SELECT run_id, email FROM tasks WHERE run_id = ?", run_id))

    def remove(self, run_id: str) -> None:
        self._run("DELETE FROM tasks WHERE run_id = ?", run_id)

    def _run(self, sql: str, *values: str) -> list[tuple[str, str]]:
        with closing(sqlite3.connect(self.path, timeout=10)) as connection, connection:
            return connection.execute(sql, values).fetchall()


@tool(side_effect=True)
def send_email(to: str) -> str:
    """Send the order's receipt."""
    print(f"  email sent to {to}", flush=True)
    return f"sent to {to}"


class ScriptedModel:
    """Stands in for a real model: it asks for one email, thinks for a while, and answers."""

    def __init__(self, thinks_s: float) -> None:
        self.thinks_s = thinks_s

    async def complete(self, request: ModelRequest) -> ModelResponse:
        email = str(request.messages[0].content).split()[-1]
        if request.messages[-1].role != "tool":
            return calls(call("send_email", {"to": email}, id="email"))
        print(f"  the model thinks about {email}", flush=True)
        await asyncio.sleep(self.thinks_s)
        return reply(f"The receipt went to {email}.")


async def work(folder: Path, grace_s: float, thinks_s: float) -> None:
    async with SqliteJournal(folder / "runs.db") as journal:
        agent = Agent(
            "scripted", provider=ScriptedModel(thinks_s), tools=[send_email], journal=journal
        )
        worker = Worker(agent, journal, Tasks(folder / "tasks.db"), grace_s=grace_s)
        loop = asyncio.get_running_loop()

        def stop(number: int, frame: FrameType | None) -> None:
            loop.call_soon_threadsafe(worker.stopping.set)

        for number in (signal.SIGTERM, signal.SIGINT):
            signal.signal(number, stop)
        print("working", flush=True)
        await worker.work()


def main() -> None:
    parser = argparse.ArgumentParser(description="A meshloop worker, and a way to give it work.")
    parser.add_argument("folder", type=Path, help="where the tasks and the runs are kept")
    commands = parser.add_subparsers(dest="command", required=True)
    working = commands.add_parser("work", help="take tasks and continue open runs")
    working.add_argument("--grace", type=float, default=25.0, help="seconds to finish in")
    working.add_argument("--thinks", type=float, default=2.0, help="seconds the model takes")
    adding = commands.add_parser("add", help="add a task")
    adding.add_argument("run_id")
    adding.add_argument("email")
    options = parser.parse_args()
    options.folder.mkdir(parents=True, exist_ok=True)
    if options.command == "add":
        Tasks(options.folder / "tasks.db").add(options.run_id, options.email)
    else:
        logging.basicConfig(level=logging.WARNING)
        asyncio.run(work(options.folder, options.grace, options.thinks))


if __name__ == "__main__":
    main()
