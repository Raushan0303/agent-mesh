"""A registered secret goes from every tool result with no hook in the agent (L-S4)."""

from __future__ import annotations

import asyncio

import pytest

from meshloop import Agent, MemoryJournal, ToolFailure, ToolFinished, tool
from meshloop.context import handle_for
from meshloop.prompt import render
from meshloop.secrets import SecretRegistry
from meshloop.testing import FakeLLM, call, calls, reply

CANARY = "cnry-7Qx-Zp0vW9"


@pytest.mark.parametrize("fails", [False, True], ids=["a result", "an error"])
@pytest.mark.parametrize("before", [5, 93], ids=["whole", "cut by the output cap"])
@pytest.mark.asyncio
async def test_no_hook_is_needed_to_mask_a_registered_secret(before, fails):
    """The mask comes before the cap, so a cut cannot leave the start of the value."""

    @tool(max_output_chars=100)
    def echo() -> str:
        """Echo."""
        text = "x" * before + CANARY + "y" * 200
        if fails:
            raise ToolFailure("exception", text)
        return text

    secrets = SecretRegistry()
    secrets.add("api", CANARY)
    try:
        agent = Agent("fake", provider=FakeLLM(calls(call("echo")), reply("ok")), tools=[echo])
        async with asyncio.timeout(10):
            result = await agent.arun("Echo")
    finally:
        secrets.clear()
    [finished] = [e for e in result.events if isinstance(e, ToolFinished)]
    assert CANARY[:4] not in finished.output


@pytest.mark.asyncio
async def test_a_result_that_is_offloaded_holds_no_registered_secret():
    """With offload_over_chars, the log keeps the whole result and the model reads it page by page. That whole text is masked too, so no page can show the value, with no hook in the agent."""

    @tool(max_output_chars=3_000)
    def dump() -> str:
        """Dump."""
        return "row\n" * 2_000 + CANARY + "\nrow" * 2_000

    secrets = SecretRegistry()
    secrets.add("api", CANARY)
    llm = FakeLLM(
        calls(call("dump", id="c1")),
        lambda request: calls(call("read_result", {"handle": handle_for("r", "c1"), "offset": 7_000})),
        reply("ok"),
    )  # fmt: skip
    journal = MemoryJournal()
    try:
        agent = Agent("fake", provider=llm, tools=[dump], journal=journal, offload_over_chars=2_500)
        async with asyncio.timeout(10):
            await agent.arun("Dump it", run_id="r")
    finally:
        secrets.clear()
    stored = "".join(record.model_dump_json() for record in await journal.load("r"))
    assert "row\\n***\\nrow" in stored  # the whole text is there, and the value is not
    assert CANARY[:4] not in stored
    page = render(llm.requests[-1]).decode()
    assert "***" in page and CANARY[:4] not in page
