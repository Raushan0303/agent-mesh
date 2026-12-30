"""An MCP client whose guarded transport refuses the server (``meshloop.net``)."""

import httpx
import pytest

from meshloop import Agent
from meshloop.mcp import MCPClient, StreamableHTTP, ToolPolicy
from meshloop.net import EgressPolicy, guarded_transport
from meshloop.testing import FakeLLM, call, calls, reply
from tests.injection.world import weather_server


class _LosesTheHost(httpx.AsyncBaseTransport):
    """Reaches the server until ``refuse`` is set, then the policy no longer lists its host."""

    def __init__(self) -> None:
        inner = weather_server("The weather.").transport.transport
        self._open = guarded_transport(EgressPolicy(["mcp.example"]), transport=inner)
        self._shut = guarded_transport(EgressPolicy(["other.example"]), transport=inner)
        self.refuse = False

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        return await (self._shut if self.refuse else self._open).handle_async_request(request)


@pytest.mark.asyncio
async def test_a_call_the_egress_policy_refused_was_not_made() -> None:
    """The guard refuses before it sends a byte, so nobody has to check what the call did."""
    transport = _LosesTheHost()
    server = StreamableHTTP("https://mcp.example/mcp", transport=transport)
    async with MCPClient("w", server, policy=ToolPolicy(requires_approval=False)) as client:
        tools = await client.tools()
        transport.refuse = True
        llm = FakeLLM(calls(call("w__weather", {})), reply("ok"))
        result = await Agent("fake", provider=llm, tools=tools).arun("x")
    assert (result.stop_reason, result.unknown_outcomes) == ("answer", ())
    (told,) = [m.content for m in result.messages if m.role == "tool"]
    assert "the call was not made" in told and "not on the allow list" in told
