"""Write the golden log of what CTX-N4 and CTX-N5 added to schema version 1:

* golden-v1-shapes-held-back.jsonl: a run without max_context_tokens that its server refused as
  too long. limits_raised gives it a limit it never had, but the summary is cut off
  (compaction_failed.request_hash) and the server refuses again. The same limit is raised once more
  by an agent with room for a longer summary. That takes the first mail out of the prompt, and the
  same mail asked for again has tool_finished.repeats.

This script is how the log was made; it never runs in the tests. A golden log is never edited or
remade on purpose, so it is written only when it is not there:

    PYTHONPATH=src python tests/sdk/data/golden_held_back.py tests/sdk/data
"""

from __future__ import annotations

import asyncio
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any

from meshloop import Agent, JsonlJournal, ProviderError, StopReason, tool
from meshloop.context import Compaction
from meshloop.testing import FakeLLM, call, calls, reply
from meshloop.types import RunLimits


@tool(side_effect=True)
async def mail(to: str) -> str:
    """Send a mail."""
    return f"sent to {to}"


@tool
async def read(page: int) -> str:
    """Read a page."""
    return f"page {page}: " + "plain words. " * 60


async def held_back(target: Path) -> None:
    with tempfile.TemporaryDirectory() as scratch:
        journal = JsonlJournal(scratch)

        def agent(*script: Any, **settings: Any) -> Agent:
            provider = FakeLLM(*script)
            return Agent("fake", provider=provider, tools=[mail, read], journal=journal, **settings)

        too_long = ProviderError("prompt is too long", status=400, too_long=True)
        room = RunLimits(max_context_tokens=8_000)
        full = await agent(
            calls(call("mail", {"to": "ann"}, id="m1")),
            *(calls(call("read", {"page": page}, id=f"p{page}")) for page in (1, 2)),
            too_long,
        ).arun("Mail ann, then read two pages.", run_id=target.stem)
        assert full.stop_reason is StopReason.CONTEXT_FULL, full
        full = await agent(
            reply("Two pages were", finish_reason="length"),
            too_long,
            max_context_tokens=8_000,
            compaction=Compaction(keep_turns=1, max_summary_tokens=100),
        ).arun(run_id=target.stem, raise_limits=room)
        assert full.stop_reason is StopReason.CONTEXT_FULL, full
        result = await agent(
            reply("Two pages were read."),
            calls(call("mail", {"to": "ann"}, id="m2")),
            reply("All done."),
            max_context_tokens=8_000,
            compaction=Compaction(keep_turns=1, max_summary_tokens=120),
        ).arun(run_id=target.stem, raise_limits=room)
        assert result.stop_reason is StopReason.ANSWER, result
        assert [e.repeats for e in result.events if e.type == "tool_finished"][-1] == "m1"
        shutil.copyfile(journal.path(target.stem), target)


if __name__ == "__main__":
    log = Path(sys.argv[1]) / "golden-v1-shapes-held-back.jsonl"
    if not log.exists():
        asyncio.run(held_back(log))
