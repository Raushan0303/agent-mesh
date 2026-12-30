"""Four runs that a crash left open, one of which kills whatever process drives it.

The harness (``--scans``) starts a recovery scan in a process of its own, again after each death,
as a supervisor restarts a worker. Without the pickup count of ``meshloop.recovery``, each of
those scans dies in the same run, and no other run is ever finished.
"""

from __future__ import annotations

import os
import signal

from meshloop import Agent, ModelRequest, ModelResponse, tool
from meshloop.journal import LeasingJournal, MemoryJournal
from meshloop.recovery import PICKUP_LIMIT, scan
from meshloop.testing import call, calls, reply

DEADLY = "a-deadly"  # it sorts first, so a scan that takes the runs in order meets it first
RUNS = (DEADLY, "b", "c", "d")
MOST_SCANS = 2 * PICKUP_LIMIT + 2  # by then a scan that sets runs aside has long survived
_ASKED = 3  # a log cut here (started, requested, responded) ends with the tool call still open


class _Model:
    async def complete(self, request: ModelRequest) -> ModelResponse:
        if request.messages[-1].role == "tool":
            return reply("read")
        return calls(call("parse", {"file": request.messages[-1].content}))


@tool
def parse(file: str) -> str:
    """Read a file, with a library that crashes on one of them."""
    if file == DEADLY:
        os.kill(os.getpid(), signal.SIGKILL)  # as the out-of-memory killer does
    return "read"


@tool(name="parse")
def harmless(file: str) -> str:
    """Read a file, with a library that crashes on one of them."""
    return "read"


async def leave_open(journal: LeasingJournal) -> None:
    """Write the four logs as a worker that died inside ``parse`` left them."""
    for run_id in RUNS:
        memory = MemoryJournal()
        await Agent("m", provider=_Model(), tools=[harmless], journal=memory).arun(
            run_id, run_id=run_id
        )
        for record in (await memory.load(run_id))[:_ASKED]:
            await journal.append(run_id, record)


async def scan_once(journal: LeasingJournal) -> None:
    """One at a time: the order of the runs then decides which of them a death stops."""
    agent = Agent("m", provider=_Model(), tools=[parse], journal=journal)
    await scan(journal, [agent], at_once=1)


async def still_open(journal: LeasingJournal) -> list[str]:
    found: list[str] = await journal.unfinished()  # type: ignore[attr-defined]
    return found
