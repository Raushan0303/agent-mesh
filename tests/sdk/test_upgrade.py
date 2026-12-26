"""Moving a product's pin: a run that an older meshloop paused, today's meshloop continues.

Video Studio and DOS pin meshloop at f4814ea. Their stores hold runs that version paused: one
waiting for a person's approval, one waiting for a person to say what a cut-off side effect
did. When the pin moves, those people answer through today's SDK, so today's SDK must load
each log, accept the answer and finish the run, without asking the model again for anything
the log holds and without running a side effect twice (gap X4).

The two logs were written by f4814ea itself (tests/sdk/data/golden_f4814ea.py says how) and,
like every golden log, are never edited: a change that breaks this test strands paused runs
in the products, so it needs a migration, not a new golden file. The agent below must stay
the same as the one in that script, since the run's fingerprint covers it.
"""

from __future__ import annotations

import asyncio
import shutil
import time
from pathlib import Path

import pytest

from meshloop import (
    Agent,
    ApprovalDecided,
    JsonlJournal,
    ModelResponded,
    Price,
    StopReason,
    ToolFinished,
    ToolStarted,
    tool,
)
from meshloop.testing import FakeLLM, reply
from meshloop.types import Usage

pytestmark = pytest.mark.asyncio

TIMEOUT_S = 10.0
DATA = Path(__file__).parent / "data"
MODEL = "fake"
SYSTEM = "You help with orders."
PRICES = {MODEL: Price(input=1.0, output=2.0)}
USAGE = Usage(input_tokens=100, output_tokens=10)
sent: list[str] = []
charged: list[int] = []


@tool(requires_approval=True)
def send_email(to: str) -> str:
    """Send an email.

    Args:
        to: the address.
    """
    sent.append(to)
    return f"sent to {to}"


@tool(side_effect=True, timeout_s=0.05)
def charge(cents: int) -> str:
    """Charge the card on file.

    Args:
        cents: the amount.
    """
    charged.append(cents)
    time.sleep(0.5)  # longer than its timeout: the call is cut off, its outcome unknown
    return "charged"


def agent(journal: JsonlJournal, llm: FakeLLM) -> Agent:
    return Agent(
        MODEL,
        provider=llm,
        tools=[send_email, charge],
        system=SYSTEM,
        prices=PRICES,
        budget_usd=1.0,
        max_output_tokens=50,
        journal=journal,
    )


def journal_with(name: str, tmp_path: Path) -> JsonlJournal:
    """A journal whose store holds the golden log, as a product's store would."""
    journal = JsonlJournal(tmp_path)
    shutil.copyfile(DATA / f"{name}.jsonl", journal.path(name))
    return journal


@pytest.fixture(autouse=True)
def _nothing_ran_yet() -> None:
    sent.clear()
    charged.clear()


@pytest.mark.proof("a run that meshloop f4814ea paused, today's meshloop continues to its end")
async def test_an_approval_pause_written_by_f4814ea_continues_today(tmp_path):
    """The f4814ea run asked for an approval and paused. Today the person approves: the email goes out once, the model is asked only for the next step (its first reply is read from the log), and the run answers."""
    run_id = "golden-f4814ea-needs-approval"
    journal = journal_with(run_id, tmp_path)
    llm = FakeLLM(reply("Sent.", usage=USAGE))
    async with asyncio.timeout(TIMEOUT_S):
        paused = await agent(journal, llm).aget(run_id)
        assert paused is not None and paused.stop_reason is StopReason.NEEDS_APPROVAL
        result = await agent(journal, llm).arun(run_id=run_id, approvals={"c1": True})
    assert (result.stop_reason, result.answer) == (StopReason.ANSWER, "Sent.")
    assert sent == ["ada@example.com"] and llm.calls_made == 1
    events = result.events
    assert [e.approved for e in events if isinstance(e, ApprovalDecided)] == [True]
    assert sum(isinstance(e, ModelResponded) for e in events) == 2
    assert result.cost_usd == pytest.approx(2 * 0.00012)  # both replies, the old one included


@pytest.mark.proof("a run that meshloop f4814ea paused, today's meshloop continues to its end")
async def test_an_outcome_unknown_pause_written_by_f4814ea_continues_today_without_a_repeat(
    tmp_path,
):
    """The f4814ea run cut off a charge by its timeout and paused: nobody knew whether the card was charged. Today a person says what happened: the charge is never run again, its stated outcome is the call's result, and the run answers."""
    run_id = "golden-f4814ea-outcome-unknown"
    journal = journal_with(run_id, tmp_path)
    llm = FakeLLM(reply("Charged $5.", usage=USAGE))
    async with asyncio.timeout(TIMEOUT_S):
        paused = await agent(journal, llm).aget(run_id)
        assert paused is not None and paused.stop_reason is StopReason.OUTCOME_UNKNOWN
        outcome = "charged once: receipt 81"
        result = await agent(journal, llm).arun(run_id=run_id, outcomes={"c1": outcome})
    assert (result.stop_reason, result.answer) == (StopReason.ANSWER, "Charged $5.")
    assert charged == [] and llm.calls_made == 1  # the side effect was not run again
    assert sum(isinstance(e, ToolStarted) for e in result.events) == 1  # f4814ea's own start
    (finished,) = [e for e in result.events if isinstance(e, ToolFinished)]
    assert outcome in finished.output


async def test_the_golden_logs_were_written_by_f4814ea():
    """What marks these logs as f4814ea's: no model_requested events and no line checksums (both came later), and no limits in run_started. If a log here ever looks newer, it was remade with another version and proves nothing about the pin."""
    for name in ("golden-f4814ea-needs-approval", "golden-f4814ea-outcome-unknown"):
        text = (DATA / f"{name}.jsonl").read_text(encoding="utf-8")
        assert '"model_requested"' not in text and '"crc"' not in text
        assert '"limits":{"max_turns":null,"budget_usd":null,"loop_limit":null}' in text
