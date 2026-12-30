"""Text that the agent itself stores or logs: a provider's error, and what a hook raised."""

from __future__ import annotations

import asyncio
import logging
from typing import Any

import pytest

from meshloop import Agent, Hooks, MemoryJournal, ProviderError, tool
from meshloop.secrets import SecretRegistry
from meshloop.testing import FakeLLM, call, calls, reply

CANARY = "cnry-7Qx-Zp0vW9"
WEBHOOK = "404 for url https://hooks.slack.com/services/T0/B0/SEKRET3"


@pytest.mark.asyncio
async def test_a_registered_secret_in_a_providers_error_is_not_stored():
    """L-S4: a gateway quotes the upstream key it was refused with. The run's log and result.error show *** in its place."""
    secrets, journal = SecretRegistry(), MemoryJournal()
    secrets.add("upstream", CANARY)
    llm = FakeLLM(ProviderError(f"HTTP 400: upstream rejected key {CANARY}"))
    try:
        async with asyncio.timeout(10):
            result = await Agent("fake", provider=llm, journal=journal).arun("Hi", run_id="r")
    finally:
        secrets.clear()
    assert result.error is not None and "upstream rejected key ***" in result.error
    stored = "".join(record.model_dump_json() for record in await journal.load("r"))
    assert "rejected key ***" in stored and CANARY not in stored


@pytest.fixture
def nothing_registered(monkeypatch) -> None:
    """The first registered secret puts a filter on meshloop's loggers, for the rest of the process. These tests are about a process without one."""
    monkeypatch.setattr(logging.getLogger("meshloop.agent"), "filters", [])


class Broken(Hooks):
    """Every observer posts to a webhook that is gone."""

    def on_event(self, run_id: str, record: Any) -> None:
        raise RuntimeError(WEBHOOK)


class BrokenAfterATool(Hooks):
    def after_tool(self, call: Any, finished: Any, ctx: Any) -> None:
        raise RuntimeError(WEBHOOK)


@tool
def look() -> str:
    """Look."""
    return "seen"


@pytest.mark.usefixtures("nothing_registered")
@pytest.mark.parametrize("hook", [Broken, BrokenAfterATool])
@pytest.mark.asyncio
async def test_what_a_hook_raised_is_logged_without_its_secrets(hook, caplog):
    """SEC-2: two hooks fail, the first exception is raised and the second one is logged. Its text is redacted as a tool's is, traceback at DEBUG included, with no secret registered."""
    caplog.set_level(logging.DEBUG, logger="meshloop")
    llm = FakeLLM(calls(call("look")), reply("ok"))
    agent = Agent("fake", provider=llm, tools=[look], hooks=[hook(), hook()])
    with pytest.raises(RuntimeError):
        async with asyncio.timeout(10):
            await agent.arun("Hi")
    assert "RuntimeError: 404 for url https://hooks.slack.com/services/***" in caplog.text
    assert "SEKRET" not in caplog.text


@pytest.mark.usefixtures("nothing_registered")
@pytest.mark.asyncio
async def test_what_on_delta_raised_is_logged_without_its_secrets(caplog):
    def show(run_id: str, turn: int, delta: Any) -> None:
        raise RuntimeError(WEBHOOK)

    caplog.set_level(logging.DEBUG, logger="meshloop")
    async with asyncio.timeout(10):
        await Agent("fake", provider=FakeLLM(reply("ok")), on_delta=show).arun("Hi")
    assert "on_delta raised" in caplog.text and "services/***" in caplog.text
    assert "SEKRET" not in caplog.text
