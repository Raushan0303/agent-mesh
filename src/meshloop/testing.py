"""Test helpers: a scripted model, so agents can be tested without a network or an API key.

    llm = FakeLLM(
        calls(call("get_price", {"item": "cable"})),  # turn 1: ask for a tool
        reply("3 cables cost $12."),                  # turn 2: answer
    )
    agent = Agent("fake", provider=llm, tools=[get_price])

Each model call takes the next step of the script. A step can be a ``ModelResponse``, a
string (a plain reply), an exception (raised from the call, e.g. ``ProviderError``) or a
function of the request. A call after the script ran out fails the test loudly, which is
also how "resuming a finished run calls nothing" is checked.
"""

from __future__ import annotations

import inspect
import itertools
import json
from collections.abc import Awaitable, Callable
from typing import Any

from .types import AssistantMessage, ModelRequest, ModelResponse, ToolCall, Usage

Step = (
    ModelResponse
    | str
    | BaseException
    | Callable[[ModelRequest], "ModelResponse | Awaitable[ModelResponse]"]
)

_ids = itertools.count(1)


class ScriptExhausted(AssertionError):
    """The agent made more model calls than the script has steps."""


class FakeLLM:
    def __init__(self, *script: Step) -> None:
        self._script: list[Step] = list(script)
        self.requests: list[ModelRequest] = []

    @property
    def calls_made(self) -> int:
        return len(self.requests)

    @property
    def remaining(self) -> int:
        return len(self._script)

    def extend(self, *steps: Step) -> None:
        self._script.extend(steps)

    async def complete(self, request: ModelRequest) -> ModelResponse:
        self.requests.append(request)
        if not self._script:
            raise ScriptExhausted(
                f"model call #{len(self.requests)} was not expected: the script has no steps left"
            )
        step = self._script.pop(0)
        if isinstance(step, BaseException):
            raise step
        if isinstance(step, str):
            return reply(step)
        if isinstance(step, ModelResponse):
            return step
        result = step(request)
        if inspect.isawaitable(result):
            result = await result
        return result


def call(
    name: str, arguments: dict[str, Any] | str | None = None, *, id: str | None = None
) -> ToolCall:
    """A tool call as a model would send it. A dict is encoded as JSON; a string is sent
    as is (useful for malformed arguments)."""
    if arguments is None:
        text = "{}"
    elif isinstance(arguments, str):
        text = arguments
    else:
        text = json.dumps(arguments)
    return ToolCall(id=id or f"call_fake_{next(_ids)}", name=name, arguments=text)


def calls(
    *tool_calls: ToolCall,
    text: str | None = None,
    usage: Usage | None = None,
    cost_usd: float | None = None,
    finish_reason: str = "tool_calls",
    model: str | None = None,
) -> ModelResponse:
    """A reply that asks for one or more tools."""
    return ModelResponse(
        message=AssistantMessage(content=text, tool_calls=tuple(tool_calls)),
        usage=usage or Usage(),
        finish_reason=finish_reason,
        cost_usd=cost_usd,
        model=model,
    )


def reply(
    text: str | None,
    *,
    usage: Usage | None = None,
    cost_usd: float | None = None,
    finish_reason: str = "stop",
    model: str | None = None,
) -> ModelResponse:
    """A plain text reply with no tool calls."""
    return ModelResponse(
        message=AssistantMessage(content=text),
        usage=usage or Usage(),
        finish_reason=finish_reason,
        cost_usd=cost_usd,
        model=model,
    )


__all__ = ["FakeLLM", "ScriptExhausted", "Step", "call", "calls", "reply"]
