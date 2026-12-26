"""Write the two paused golden logs, golden-f4814ea-*.jsonl, with meshloop as of f4814ea.

Video Studio and DOS pin meshloop at f4814ea, so their stores hold runs that this version
paused. Moving the pin must not strand them: test_upgrade.py continues each log with the
SDK of today. This script is how the logs were made; it never runs in the tests. To make
them again (only if they are lost: a golden log is never edited or remade on purpose):

    mkdir /tmp/f4814ea && git archive f4814ea src | tar -x -C /tmp/f4814ea
    PYTHONPATH=/tmp/f4814ea/src python tests/sdk/data/golden_f4814ea.py tests/sdk/data

The agent and its tools here must stay byte for byte the same as in test_upgrade.py: the
run's fingerprint covers the model, the system prompt and the tool schemas and rules.
"""

from __future__ import annotations

import asyncio
import shutil
import sys
import tempfile
import time
from pathlib import Path

from meshloop import Agent, JsonlJournal, Price, StopReason, tool
from meshloop.testing import FakeLLM, call, calls
from meshloop.types import Usage

MODEL = "fake"
SYSTEM = "You help with orders."
PRICES = {MODEL: Price(input=1.0, output=2.0)}
USAGE = Usage(input_tokens=100, output_tokens=10)


@tool(requires_approval=True)
def send_email(to: str) -> str:
    """Send an email.

    Args:
        to: the address.
    """
    return f"sent to {to}"


@tool(side_effect=True, timeout_s=0.05)
def charge(cents: int) -> str:
    """Charge the card on file.

    Args:
        cents: the amount.
    """
    time.sleep(0.5)  # longer than its timeout: the call is cut off, its outcome unknown
    return "charged"


def agent(journal: JsonlJournal, *replies: object) -> Agent:
    return Agent(
        MODEL,
        provider=FakeLLM(*replies),
        tools=[send_email, charge],
        system=SYSTEM,
        prices=PRICES,
        budget_usd=1.0,
        max_output_tokens=50,
        journal=journal,
    )


async def write(out: Path) -> None:
    with tempfile.TemporaryDirectory() as scratch:
        journal = JsonlJournal(scratch)
        approval = agent(
            journal, calls(call("send_email", {"to": "ada@example.com"}, id="c1"), usage=USAGE)
        )
        paused = await approval.arun("Email Ada.", run_id="golden-f4814ea-needs-approval")
        assert paused.stop_reason is StopReason.NEEDS_APPROVAL, paused.stop_reason
        unknown = agent(journal, calls(call("charge", {"cents": 500}, id="c1"), usage=USAGE))
        paused = await unknown.arun("Charge $5.", run_id="golden-f4814ea-outcome-unknown")
        assert paused.stop_reason is StopReason.OUTCOME_UNKNOWN, paused.stop_reason
        for run_id in ("golden-f4814ea-needs-approval", "golden-f4814ea-outcome-unknown"):
            shutil.copyfile(journal.path(run_id), out / f"{run_id}.jsonl")


if __name__ == "__main__":
    asyncio.run(write(Path(sys.argv[1])))
