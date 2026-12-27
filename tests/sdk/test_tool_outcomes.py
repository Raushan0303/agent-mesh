"""Tests of what an agent does with a tool's outcome: the agent's side of the tools' rules.

test_tools.py proves what Toolbox.run returns. These prove what a run then does with it,
through FakeLLM:

 1. Unknown outcomes   a side effect whose request may have left is run again under the
                       same key, or waits for a person; it is never sent as a new call
 2. Exits              a tool that exits like a command-line program ends with an error the
                       model reads, and the run, and the event loop it runs on, go on
 3. Fixed flags        a tool's flags cannot change under an agent, so what the agent does
                       always matches the fingerprint its runs record

Async tests are marked one by one with @pytest.mark.asyncio, and every await is bounded.
"""

import argparse
import asyncio
import sys
from typing import Any

import pytest

import meshloop.agent
from meshloop import (
    Agent,
    OutcomeRequested,
    OutcomeUnknown,
    RunResult,
    StopReason,
    ToolContext,
    ToolFinished,
    ToolStarted,
    tool,
)
from meshloop.testing import FakeLLM, call, calls, reply
from meshloop.tools import FunctionTool


@pytest.fixture(autouse=True)
def back_offs(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    """The waits the agent makes before it runs a call again (``meshloop.agent._sleep``, 0.25
    to 0.5 s the first time), recorded instead of slept, so no test here waits for real.
    test_durability.py checks the waits themselves."""
    waits: list[float] = []

    async def recorded(seconds: float) -> None:
        waits.append(seconds)

    monkeypatch.setattr(meshloop.agent, "_sleep", recorded)
    return waits


async def drive(agent: Agent, *args: Any, **kwargs: Any) -> RunResult:
    """``agent.arun(...)``, bounded so that a test fails instead of hanging."""
    async with asyncio.timeout(5):
        return await agent.arun(*args, **kwargs)


def last_tool_result(llm: FakeLLM) -> str:
    """The text the model read last as a tool's result."""
    message = llm.requests[-1].messages[-1]
    assert message.role == "tool"
    return message.content


def started(result: RunResult) -> list[str]:
    return [e.idempotency_key for e in result.events if isinstance(e, ToolStarted)]


def finished(result: RunResult) -> list[tuple[str, str]]:
    return [(e.call_id, e.output) for e in result.events if isinstance(e, ToolFinished)]


# ---------------------------------------------------------------------------------------
# 1. Unknown outcomes: a request that may have left is never sent as a new call
# ---------------------------------------------------------------------------------------


class PaymentAPI:
    """A payment server that honours idempotency keys: a charge sent again under a key it
    has seen is the same charge. Its first ``lost`` replies never reach the client."""

    def __init__(self, lost: int) -> None:
        self.ledger: dict[str, int] = {}
        self.keys_seen: list[str] = []
        self.lost = lost

    def charge(self, cents: int, key: str) -> str:
        self.keys_seen.append(key)
        self.ledger.setdefault(key, cents)  # the charge is made...
        if self.lost:
            self.lost -= 1
            raise TimeoutError("The read operation timed out")  # ...and its reply is lost
        return f"charged {cents} cents"


def charge_card_for(api: PaymentAPI, **flags: Any) -> FunctionTool[..., str]:
    async def charge_card(cents: int, ctx: ToolContext) -> str:
        """Charge the customer's card."""
        return api.charge(cents, ctx.idempotency_key)

    return FunctionTool(charge_card, **flags)


@pytest.mark.asyncio
async def test_an_idempotent_charge_whose_reply_was_lost_is_made_again_under_the_same_key(
    back_offs: list[float],
):
    """The payment API made the charge, then the client's read timed out. That was an ordinary error: the model read it and charged again, as a new call under a new key, and the customer paid twice. The request may have landed, so the outcome is unknown, and an idempotent tool runs again under the same key: the server sees one charge."""
    api = PaymentAPI(lost=1)
    llm = FakeLLM(calls(call("charge_card", {"cents": 500}, id="c1")), reply("Charged $5."))
    agent = Agent("fake", provider=llm, tools=[charge_card_for(api, idempotent=True)])
    result = await drive(agent, "charge $5", run_id="r1")
    assert result.stop_reason is StopReason.ANSWER
    [key] = set(started(result))
    assert (api.keys_seen, api.ledger) == ([key, key], {key: 500})
    assert finished(result) == [("c1", "charged 500 cents")]
    assert (last_tool_result(llm), llm.calls_made) == ("charged 500 cents", 2)
    assert len(back_offs) == 1  # it waited before the second attempt, as a retry must


@pytest.mark.asyncio
async def test_a_charge_whose_reply_was_lost_waits_for_a_person_and_is_never_sent_again():
    """A tool that cannot be run again safely leaves the question to a person: the run pauses with outcome_unknown, and what the person found is what the model reads."""
    api = PaymentAPI(lost=1)
    llm = FakeLLM(calls(call("charge_card", {"cents": 500}, id="c1")), reply("You paid $5."))
    agent = Agent("fake", provider=llm, tools=[charge_card_for(api, side_effect=True)])
    paused = await drive(agent, "charge $5", run_id="r1")
    assert paused.stop_reason is StopReason.OUTCOME_UNKNOWN
    assert ([c.id for c in paused.unknown_outcomes], finished(paused)) == (["c1"], [])
    found = "Charged: the bank shows one charge of $5.00."
    resumed = await drive(agent, run_id="r1", outcomes={"c1": found})
    assert (resumed.stop_reason, resumed.answer) == (StopReason.ANSWER, "You paid $5.")
    assert (len(api.keys_seen), last_tool_result(llm)) == (1, found)


@pytest.mark.parametrize(
    ("flags", "stop_reason", "attempts"),
    [
        pytest.param({"idempotent": True}, StopReason.ANSWER, 2, id="idempotent: made again"),
        pytest.param(
            {"side_effect": True}, StopReason.OUTCOME_UNKNOWN, 1, id="not idempotent: paused"
        ),
    ],
)
@pytest.mark.asyncio
async def test_a_tool_that_raises_outcome_unknown_is_treated_as_a_call_cut_off(
    flags, stop_reason, attempts, back_offs
):
    """A tool knows best when its request may have landed: a connection dropped mid-reply, a 409 idempotency_key_in_use. It had no way to say so: OutcomeUnknown is that way, and the agent treats it like any call cut off."""
    keys: list[str] = []

    async def submit_order(sku: str, ctx: ToolContext) -> str:
        """Submit an order to the warehouse."""
        keys.append(ctx.idempotency_key)
        if len(keys) == 1:
            raise OutcomeUnknown("the warehouse dropped the connection after the order was sent")
        return "order 4711 submitted"

    llm = FakeLLM(calls(call("submit_order", {"sku": "usb-c"}, id="o1")), reply("Ordered."))
    agent = Agent("fake", provider=llm, tools=[FunctionTool(submit_order, **flags)])
    result = await drive(agent, "order a usb-c cable", run_id="r1")
    assert result.stop_reason is stop_reason
    assert (len(keys), len(set(keys))) == (attempts, 1)
    assert len(back_offs) == attempts - 1  # a wait before each attempt after the first


@pytest.mark.asyncio
async def test_a_side_effect_that_turns_the_deadline_into_its_own_error_waits_for_a_person():
    """At the deadline the runner cancels the tool. An HTTP client that turns that cancel into its own error (request aborted) made it an ordinary failure, and the model sent the invoice again. The deadline passed while the request was out, so its outcome is unknown."""

    class RequestAborted(Exception):
        pass

    async def send_invoice(customer: str) -> str:
        """Send an invoice."""
        try:
            await asyncio.sleep(10)  # the server never answers
        except asyncio.CancelledError:
            raise RequestAborted("the request was aborted") from None
        return "sent"

    llm = FakeLLM(calls(call("send_invoice", {"customer": "acme"}, id="i1")))
    agent = Agent(
        "fake", provider=llm, tools=[FunctionTool(send_invoice, side_effect=True, timeout_s=0.05)]
    )
    result = await drive(agent, "invoice acme", run_id="r1")
    assert result.stop_reason is StopReason.OUTCOME_UNKNOWN
    assert [c.id for c in result.unknown_outcomes] == ["i1"]


@pytest.mark.asyncio
async def test_a_read_only_tool_that_timed_out_on_its_own_is_an_error_the_model_reads():
    """Only a side effect can have happened anyway. A read that timed out changed nothing, and the model may simply try again."""

    async def exchange_rate(currency: str) -> str:
        """Look up today's exchange rate."""
        raise TimeoutError("The read operation timed out")

    llm = FakeLLM(calls(call("exchange_rate", {"currency": "EUR"}, id="x1")), reply("No rate."))
    result = await drive(Agent("fake", provider=llm, tools=[exchange_rate]), "EUR rate?")
    assert result.stop_reason is StopReason.ANSWER
    assert last_tool_result(llm) == "Error (exception): TimeoutError: The read operation timed out"


# ---------------------------------------------------------------------------------------
# 2. Exits: a tool that exits like a command-line program is an error the model reads
# ---------------------------------------------------------------------------------------


def lint(path: str) -> str:
    """Lint a file with the team's command-line linter."""
    parser = argparse.ArgumentParser(prog="lint")
    parser.add_argument("path")
    parser.parse_args(["--colour", path])  # a flag the linter does not know: sys.exit(2)
    return "clean"


@pytest.mark.asyncio
async def test_a_sync_tool_whose_command_line_program_exits_lets_the_run_go_on(capsys):
    """argparse exits with SystemExit(2) on a flag it does not know. That went out of agent.run(), the script exited with status 2, and every resume ran the call and exited again: the run could never finish. It is now the tool's error, and the model reads it."""
    llm = FakeLLM(calls(call("lint", {"path": "app.py"}, id="l1")), reply("The flag is wrong."))
    result = await drive(Agent("fake", provider=llm, tools=[lint]), "lint app.py")
    assert (result.stop_reason, result.answer) == (StopReason.ANSWER, "The flag is wrong.")
    assert last_tool_result(llm) == "Error (exception): SystemExit: 2"
    assert "unrecognized arguments: --colour" in capsys.readouterr().err


@pytest.mark.asyncio
async def test_an_async_tool_that_calls_sys_exit_leaves_every_run_on_its_loop_running():
    """click and typer commands raise SystemExit even when they succeed. From an async tool it went through the event loop itself: in a server, every run on that loop died with it, and the deploy, a side effect, and a run waiting on the same loop at the time never finished. Now that run finishes, and the deploy pauses with what the tool said: exit code 0 read as an ordinary error made the model deploy again."""
    deployed = asyncio.Event()

    async def deploy(service: str) -> str:
        """Deploy a service with the team's command-line tool."""
        deployed.set()
        sys.exit(0)  # click's standalone mode, after a successful deploy

    async def wait_for_deploy() -> str:
        """Wait until the next deploy is done."""
        await deployed.wait()
        return "a deploy finished"

    deploy_llm = FakeLLM(calls(call("deploy", {"service": "api"}, id="d1")), reply("Done."))
    watch_llm = FakeLLM(calls(call("wait_for_deploy", {}, id="w1")), reply("It deployed."))
    deployer = Agent("fake", provider=deploy_llm, tools=[FunctionTool(deploy, side_effect=True)])
    watcher = Agent("fake", provider=watch_llm, tools=[wait_for_deploy])
    async with asyncio.timeout(5):
        deployed_run, watched_run = await asyncio.gather(
            deployer.arun("deploy the api"), watcher.arun("tell me when a deploy is done")
        )
    assert watched_run.stop_reason is StopReason.ANSWER
    assert deployed_run.stop_reason is StopReason.OUTCOME_UNKNOWN
    [asked] = [e for e in deployed_run.events if isinstance(e, OutcomeRequested)]
    assert asked.note is not None and asked.note.startswith("Error (exception): SystemExit: 0.")
    assert last_tool_result(watch_llm) == "a deploy finished"


# ---------------------------------------------------------------------------------------
# 3. Fixed flags: what the agent does matches the fingerprint its runs record
# ---------------------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_a_payment_tool_cannot_be_taken_out_of_approval_under_an_agent():
    """An Agent's settings are fixed and its fingerprint records each tool's flags, but the flags lived on the tool, which stayed mutable: pay.requires_approval = False after Agent(...) paid with no approval, under the same fingerprint. The flag cannot change now: the agent asks, writes the intent record once approved, pays once, and its fingerprint is the one a new Agent computes."""
    paid: list[int] = []

    @tool(requires_approval=True)
    def pay(cents: int) -> str:
        """Pay an invoice."""
        paid.append(cents)
        return "paid"

    llm = FakeLLM(calls(call("pay", {"cents": 500}, id="p1")), reply("Paid."))
    agent = Agent("fake", provider=llm, tools=[pay])
    for flag in ("requires_approval", "side_effect", "idempotent"):
        with pytest.raises(AttributeError, match="a tool's flags are fixed when it is made"):
            setattr(pay, flag, False)
    paused = await drive(agent, "pay the invoice", run_id="r1")
    assert paused.stop_reason is StopReason.NEEDS_APPROVAL
    assert ([c.id for c in paused.pending_approvals], paid) == (["p1"], [])
    done = await drive(agent, run_id="r1", approvals={"p1": True})
    assert (done.stop_reason, paid, len(started(done))) == (StopReason.ANSWER, [500], 1)
    assert agent.fingerprint == Agent("fake", provider=FakeLLM(), tools=[pay]).fingerprint


@pytest.mark.asyncio
async def test_a_side_effect_keeps_its_intent_record_whoever_tries_to_turn_it_off():
    """The intent record (tool_started) is what stops a crash from running a side effect twice. A test or a feature flag that set send.side_effect = False after agents existed turned it off for them, with no new fingerprint. The assignment fails now, and the record is written."""

    @tool(side_effect=True)
    def send(to: str) -> str:
        """Send a message."""
        return "sent"

    agent = Agent(
        "fake", provider=FakeLLM(calls(call("send", {"to": "a"})), reply("Sent.")), tools=[send]
    )
    with pytest.raises(AttributeError):
        send.side_effect = False  # type: ignore[misc]
    result = await drive(agent, "send it")
    assert (result.stop_reason, len(started(result))) == (StopReason.ANSWER, 1)
