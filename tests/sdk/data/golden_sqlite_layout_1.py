"""Write golden-sqlite-layout-1.sql: a SqliteJournal file of layout 1, as SQL text.

Layout 1 is what every meshloop before the record checksums wrote (up to 8d07bc4). A file like
it can hold a run that waits for a person, so today's meshloop must read it as it is, bring it
to the newest layout on the first write, and finish that run: test_journal_damage.py does. This
script is how the file was made; it never runs in the tests. To make it again (only if it is
lost: a golden file is never edited or remade on purpose):

    mkdir /tmp/layout1 && git archive 8d07bc4 src | tar -x -C /tmp/layout1
    PYTHONPATH=/tmp/layout1/src python tests/sdk/data/golden_sqlite_layout_1.py tests/sdk/data

The next layout needs the same: a golden file written by the last version before it. The agent
here must stay the same as the one in test_journal_damage.py: a run's fingerprint covers it.
"""

from __future__ import annotations

import asyncio
import sqlite3
import sys
import tempfile
from pathlib import Path

from meshloop import Agent, StopReason, tool
from meshloop.journal_sqlite import SqliteJournal
from meshloop.testing import FakeLLM, call, calls, reply


@tool(requires_approval=True)
def send_email(to: str) -> str:
    """Send an email."""
    return f"sent to {to}"


async def write(out: Path) -> None:
    with tempfile.TemporaryDirectory() as scratch:
        path = Path(scratch) / "runs.db"
        journal = SqliteJournal(path)
        asks = calls(call("send_email", {"to": "ada@example.com"}, id="c1"))
        agent = Agent(
            "fake", provider=FakeLLM(asks, reply("done")), tools=[send_email], journal=journal
        )
        paused = await agent.arun("Email Ada.", run_id="golden-waits")
        assert paused.stop_reason is StopReason.NEEDS_APPROVAL, paused.stop_reason
        ended = await agent.arun("Say done.", run_id="golden-ended")
        assert ended.answer == "done", ended.stop_reason
        await journal.aclose()
        conn = sqlite3.connect(path)
        (mark,) = conn.execute("PRAGMA application_id").fetchone()  # iterdump leaves it out
        text = "\n".join([*conn.iterdump(), f"PRAGMA application_id={mark};"]) + "\n"
        conn.close()
    (out / "golden-sqlite-layout-1.sql").write_text(text, encoding="utf-8")


if __name__ == "__main__":
    asyncio.run(write(Path(sys.argv[1])))
