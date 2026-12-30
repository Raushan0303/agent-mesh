"""Kill a worker in the middle of its runs, let the next one continue them, and check a release.

Needs nothing but meshloop: no API key, no network.

    python examples/recovery.py

1. A worker drives three runs. Each one sends an email, and the worker is killed while the
   model works on the answers. (Killed between an email and the record of its result, a run
   would pause and ask a person whether the email left: see "Side effects" in the README.)
2. The next worker calls ``recovery.scan`` as it starts. Each run goes on from its log: no
   email is sent again, and the model is asked only for what was missing.
3. Before a release with another prompt, ``recovery.deploy_check`` lists the runs that the new
   agent could not continue: here one that waits for a person's approval.

meshloop has no queue and no timer: when to scan (at the start of a worker, then every minute,
say) and on how many machines is up to you. Scans at the same moment are safe, since each run is
driven under its lease. So are scans during an outage of the model's provider: a run gets 5
requests for a turn before it ends with an error, and ``scan`` spreads them over four hours
(``outage_wait``).

When a tool of one agent runs another agent, give the child ``run_id=ctx.idempotency_key``: ``scan``
then leaves the child run to that tool, which continues it when the parent goes on. A plain
``@tool`` will do. One with ``side_effect=True`` that is not idempotent is never run again by
itself: the parent pauses, and the child goes on as a run of its own. Mark an idempotent one
``key_valid_s=None``: a run id is never forgotten, and the default is a day.
"""

import asyncio
import subprocess
import sys
import tempfile
from pathlib import Path

from meshloop import Agent, ModelRequest, ModelResponse, tool
from meshloop.journal_sqlite import SqliteJournal
from meshloop.recovery import deploy_check, scan
from meshloop.testing import call, calls, reply


@tool(side_effect=True)
def send_email(to: str) -> str:
    """Send the order's receipt."""
    print(f"  email sent to {to}", flush=True)
    return f"sent to {to}"


@tool(requires_approval=True)
def refund(to: str) -> str:
    """Refund a customer. A person approves every refund."""
    return f"refunded {to}"


class ScriptedModel:
    """Stands in for a real model: one tool call, then an answer. ``stuck``: it takes an hour
    to answer, so that the worker can be killed while it waits."""

    def __init__(self, stuck: bool = False) -> None:
        self.stuck = stuck

    async def complete(self, request: ModelRequest) -> ModelResponse:
        task = str(next(m.content for m in request.messages if m.role == "user"))
        if any(message.role == "tool" for message in request.messages):
            if self.stuck:
                print(f"  the model works on: {task}", flush=True)
                await asyncio.sleep(3600)
            return reply(f"done: {task}")
        name, _, to = task.partition(" ")
        return calls(call(name, {"to": to}, id="c1"))


def make_agent(journal: SqliteJournal, system: str, *, stuck: bool = False) -> Agent:
    return Agent(
        "scripted",
        system=system,
        tools=[send_email, refund],
        provider=ScriptedModel(stuck),
        journal=journal,
    )


async def worker(path: Path) -> None:
    """The process that gets killed."""
    agent = make_agent(SqliteJournal(path), "Be brief.", stuck=True)
    people = ("ada", "bob", "cyd")
    await asyncio.gather(*(agent.arun(f"send_email {who}", run_id=f"run-{who}") for who in people))


def start_and_kill_a_worker(path: Path) -> None:
    print("a worker starts three runs, and is killed while the model works on them:")
    with subprocess.Popen(
        [sys.executable, __file__, "--worker", str(path)], stdout=subprocess.PIPE, text=True
    ) as process:
        assert process.stdout is not None
        for _ in range(6):  # three emails, three models at work
            print(process.stdout.readline(), end="")
        process.kill()


async def main(path: Path) -> None:
    start_and_kill_a_worker(path)
    async with SqliteJournal(path) as journal:
        print("open runs:", await journal.unfinished())
        agent = make_agent(journal, "Be brief.")
        print("the next worker scans (no email is sent again):")
        for result in await scan(journal, [agent]):
            print(f"  {result.run_id}: {result.stop_reason}, {result.answer!r}")
        print("open runs:", await journal.unfinished())

        await agent.arun("refund ada", run_id="run-refund")  # waits for a person
        release = make_agent(journal, "Be brief and kind.")
        print("the release would strand:", await deploy_check(journal, [release]))
        print("with the old agent beside it:", await deploy_check(journal, [release, agent]))


if __name__ == "__main__":
    if sys.argv[1:2] == ["--worker"]:
        asyncio.run(worker(Path(sys.argv[2])))
    else:
        with tempfile.TemporaryDirectory() as folder:
            asyncio.run(main(Path(folder) / "runs.db"))
