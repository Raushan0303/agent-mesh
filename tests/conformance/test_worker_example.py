"""examples/worker.py, as a user runs it: real processes, a real SIGKILL and a real SIGTERM.

A user copies that file, so what its docstring promises is tested here: new work is taken, a
killed worker's runs go on in the next one without a second email, a run that kills its worker
stops nobody else's, a worker that is told to stop finishes what it has and starts nothing new, and
no answer is lost, wherever the worker dies.
"""

from __future__ import annotations

import asyncio
import os
import signal
import sqlite3
import sys
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager, closing
from pathlib import Path

import pytest

from meshloop.events import RunFinished
from meshloop.journal_sqlite import SqliteJournal

pytestmark = [
    pytest.mark.asyncio,
    pytest.mark.skipif(sys.platform == "win32", reason="SIGKILL and SIGTERM are POSIX"),
]

ROOT = Path(__file__).resolve().parents[2]
WORKER = ROOT / "examples" / "worker.py"
HANG_S = 60.0  # nothing here takes long; a wait this long means that it never comes
FOREVER = "3600"  # a model that thinks this long is still thinking when the worker is stopped


async def start(folder: Path, *arguments: str, script: Path = WORKER) -> asyncio.subprocess.Process:
    return await asyncio.create_subprocess_exec(
        *(sys.executable, str(script), str(folder), *arguments),
        env={**os.environ, "PYTHONPATH": str(ROOT / "src")},
        stdout=asyncio.subprocess.PIPE,
    )


async def add(folder: Path, *run_ids: str) -> None:
    for run_id in run_ids:
        assert await (await start(folder, "add", run_id, f"{run_id}@example.com")).wait() == 0


class Running:
    """A worker process, and every line it has printed."""

    def __init__(self, process: asyncio.subprocess.Process) -> None:
        self.process, self.lines = process, list[str]()

    async def until(self, text: str, times: int = 1) -> None:
        """Read until ``times`` lines hold ``text``."""
        assert self.process.stdout is not None
        async with asyncio.timeout(HANG_S):
            while self.count(text) < times:
                line = await self.process.stdout.readline()
                assert line, f"it ended before it printed {text!r}: {self.lines}"
                self.lines.append(line.decode().strip())

    def count(self, text: str) -> int:
        return sum(text in line for line in self.lines)

    async def end(self) -> int:
        """Wait for it to end, and read what it still printed."""
        assert self.process.stdout is not None
        async with asyncio.timeout(HANG_S):
            rest = await self.process.stdout.read()
            self.lines += [line.strip() for line in rest.decode().splitlines()]
            return await self.process.wait()

    async def stop(self) -> None:
        self.process.send_signal(signal.SIGTERM)
        assert await self.end() == 0
        assert self.lines[-1] == "stopped"


@asynccontextmanager
async def worker(folder: Path, *options: str, script: Path = WORKER) -> AsyncIterator[Running]:
    process = await start(folder, "work", *options, script=script)
    running = Running(process)
    try:
        await running.until("working")
        yield running
    finally:
        if process.returncode is None:
            process.kill()
            await process.wait()


async def edited(folder: Path, *edits: tuple[str, str]) -> Path:
    """A copy of the worker with each old text replaced by a new one, and ``os`` imported."""
    text = WORKER.read_text(encoding="utf-8")
    for old, new in (*edits, ("import logging\n", "import logging\nimport os\n")):
        assert text.count(old) == 1, old
        text = text.replace(old, new)
    copied = folder / "worker.py"
    copied.write_text(text, encoding="utf-8")
    return copied


def tasks_left(folder: Path) -> list[str]:
    with closing(sqlite3.connect(folder / "tasks.db")) as connection:
        return [run_id for (run_id,) in connection.execute("SELECT run_id FROM tasks")]


async def endings(folder: Path) -> dict[str, bool]:
    """Every run of the folder, and whether it has ended."""
    async with SqliteJournal(folder / "runs.db") as journal:
        found = {}
        for run_id in ("a", "b", "c", "late", "deadly"):
            if records := await journal.load(run_id):
                found[run_id] = isinstance(records[-1].event, RunFinished)
        return found


async def test_the_next_worker_continues_what_a_killed_one_left(tmp_path):
    """Three runs have sent their email when the worker is killed. The next worker finishes them
    without a second email, and takes a new task at the same time."""
    await add(tmp_path, "a", "b", "c")
    async with worker(tmp_path, "--thinks", FOREVER) as first:
        await first.until("the model thinks", times=3)
        first.process.kill()
        assert await first.end() == -signal.SIGKILL
    assert first.count("email sent") == 3
    assert await endings(tmp_path) == {"a": False, "b": False, "c": False}

    async with worker(tmp_path, "--thinks", "0") as second:
        await add(tmp_path, "late")
        await second.until(": answer", times=4)
        await second.stop()
    assert second.count("email sent") == second.count("email sent to late@example.com") == 1
    assert await endings(tmp_path) == dict.fromkeys(("a", "b", "c", "late"), True)


async def test_a_worker_that_is_told_to_stop_finishes_its_runs_and_takes_no_new_one(tmp_path):
    await add(tmp_path, "a")
    async with worker(tmp_path, "--thinks", "1") as only:
        await only.until("the model thinks")
        only.process.send_signal(signal.SIGTERM)
        await only.until("stopping; 1 new runs")
        await add(tmp_path, "late")
        assert await only.end() == 0
    assert only.count("a: answer") == 1
    assert await endings(tmp_path) == {"a": True}  # the late task waits for the next worker


async def test_a_run_that_takes_longer_than_the_grace_goes_on_in_the_next_worker(tmp_path):
    await add(tmp_path, "a")
    async with worker(tmp_path, "--thinks", FOREVER, "--grace", "0.1") as first:
        await first.until("the model thinks")
        await first.stop()
    assert await endings(tmp_path) == {"a": False}  # open, not ended as cancelled
    async with worker(tmp_path, "--thinks", "0") as second:
        await second.until("a: answer")
        await second.stop()
    assert first.count("email sent") == 1 and second.count("email sent") == 0


async def test_a_task_two_workers_take_at_once_is_one_run(tmp_path):
    async with (
        worker(tmp_path, "--thinks", "0.3") as one,
        worker(tmp_path, "--thinks", "0.3") as other,
    ):
        await add(tmp_path, "a", "b", "c")
        async with asyncio.timeout(HANG_S):
            while await endings(tmp_path) != dict.fromkeys(("a", "b", "c"), True):  # noqa: ASYNC110
                await asyncio.sleep(0.05)
        await one.stop()
        await other.stop()
    assert one.count("email sent") + other.count("email sent") == 3


async def test_a_task_that_kills_its_worker_does_not_stop_the_others(tmp_path):
    """The same file with a tool that kills the process for one task, restarted after each death
    as a supervisor would. The list never starts that run again, so scan's count holds."""
    sends = '    """Send the order\'s receipt."""\n'
    dies = '    if to.startswith("deadly"):\n        os.kill(os.getpid(), signal.SIGKILL)\n'
    copied = await edited(tmp_path, (sends, sends + dies), ("@tool(side_effect=True)", "@tool"))
    await add(tmp_path, "deadly", "a", "b")
    deaths = 0
    while True:
        async with worker(tmp_path, "--thinks", "0", script=copied) as running:
            try:
                await running.until("deadly: set aside after 3 pickups")
            except AssertionError:  # it ended first
                assert await running.end() == -signal.SIGKILL
                deaths += 1
                assert deaths <= 4, "nothing sets the run aside"
                continue
            await running.stop()
            break
    assert deaths == 4  # the first start, and three pickups
    assert await endings(tmp_path) == {"a": True, "b": True, "deadly": False}


async def test_a_task_whose_log_cannot_be_read_does_not_stop_the_ones_behind_it(tmp_path):
    """Task a is handed over again after its log was damaged, and b waits behind it. Every look
    for new work used to end at a, so b was never taken."""
    await add(tmp_path, "a")
    async with worker(tmp_path, "--thinks", "0") as first:
        await first.until("a: answer")
        await first.stop()
    with closing(sqlite3.connect(tmp_path / "runs.db")) as connection, connection:
        damaged = "UPDATE records SET event_json = replace(event_json, 'receipt', 'rexeipt')"
        assert connection.execute(f"{damaged} WHERE run_id = 'a' AND seq = 0").rowcount == 1
    await add(tmp_path, "a", "b")
    async with worker(tmp_path, "--thinks", "0") as second:
        await second.until("b: answer")
        await second.stop()
    assert tasks_left(tmp_path) == ["a"]  # and it is named in the worker's error log
    assert second.count("email sent to a@") == 0


@pytest.mark.parametrize("when", ["before", "after"])
async def test_an_answer_survives_a_worker_that_dies_while_it_stores_it(tmp_path, when):
    """The run has ended in its log, so no scan goes on with it. The worker dies in
    ``store_answer``, before the answer is stored or right after. The next one finds the ended
    run by its task and stores the answer, for the second time in the second case."""
    stores = '    print(f"{result.run_id}: {result.stop_reason}", flush=True)\n'
    dies = "    os.kill(os.getpid(), signal.SIGKILL)\n"
    copied = await edited(tmp_path, (stores, dies + stores if when == "before" else stores + dies))
    await add(tmp_path, "a")
    async with worker(tmp_path, "--thinks", "0", script=copied) as first:
        assert await first.end() == -signal.SIGKILL
    assert first.count("a: answer") == (0 if when == "before" else 1)
    assert (await endings(tmp_path), tasks_left(tmp_path)) == ({"a": True}, ["a"])
    async with worker(tmp_path, "--thinks", "0") as second:
        await second.until("a: answer")
        await second.stop()
    assert (second.count("a: answer"), second.count("email sent")) == (1, 0)
    assert tasks_left(tmp_path) == []


async def test_a_run_that_waits_for_a_person_is_reported_and_its_answer_too(tmp_path):
    """The worker dies while the email is on its way, so the next one asks a person. The person
    answers from another program, which ends the run; a later worker stores that answer."""
    sends = '    print(f"  email sent to {to}", flush=True)\n'
    copied = await edited(tmp_path, (sends, sends + "    os.kill(os.getpid(), signal.SIGKILL)\n"))
    await add(tmp_path, "a")
    async with worker(tmp_path, "--thinks", "0", script=copied) as first:
        assert await first.end() == -signal.SIGKILL
    async with worker(tmp_path, "--thinks", "0") as second:
        await second.until("a: outcome_unknown (waits for a person)")
        await second.stop()
    assert (second.count("a: "), tasks_left(tmp_path)) == (1, ["a"])
    answers = """
import asyncio, sys
from pathlib import Path
from worker import *

async def main(folder):
    async with SqliteJournal(folder / "runs.db") as journal:
        agent = Agent("scripted", provider=ScriptedModel(0), tools=[send_email], journal=journal)
        await agent.arun(run_id="a", outcomes={"email": "It was sent."})

asyncio.run(main(Path(sys.argv[1])))
"""
    person = await asyncio.create_subprocess_exec(
        *(sys.executable, "-c", answers, str(tmp_path)),
        env={**os.environ, "PYTHONPATH": f"{ROOT / 'src'}{os.pathsep}{ROOT / 'examples'}"},
        stdout=asyncio.subprocess.DEVNULL,
    )
    assert await person.wait() == 0
    async with worker(tmp_path, "--thinks", "0") as third:
        await third.until("a: answer")
        await third.stop()
    assert (third.count("email sent"), tasks_left(tmp_path)) == (0, [])
