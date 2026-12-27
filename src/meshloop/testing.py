"""Test helpers: a scripted model, so agents can be tested without a network or an API key.

    llm = FakeLLM(
        calls(call("get_price", {"item": "cable"})),  # turn 1: ask for a tool
        reply("3 cables cost $12."),                  # turn 2: answer
    )
    agent = Agent("fake", provider=llm, tools=[get_price])

Each model call takes the next step of the script. A step can be a ``ModelResponse``, a
string (a plain reply), an exception (raised from the call, e.g. ``ProviderError``) or a
function of the request. A call after the script ran out fails the test loudly, which is
also how "resuming a finished run calls nothing" is checked. ``reply``, ``calls`` and
``refusal`` build the usual responses.

``FakeLLM.from_records`` takes the script from a stored run's log: the replies its model gave.
(``meshloop.evals.replay`` goes further: it also answers for the tools and the people of the
run, and says what today's agent does differently.)

``FakeLLM`` can also stream (``StreamingProvider``): ``stream`` takes the same next step and
yields the reply's text a word at a time, then each tool call, then the response.
"""

from __future__ import annotations

import inspect
import itertools
import json
import re
from collections.abc import AsyncIterator, Awaitable, Callable, Iterable
from typing import Any

from .errors import ProviderError
from .events import Event, ModelFailed, ModelRequested, ModelResponded, Record
from .types import (
    AssistantMessage,
    ModelRequest,
    ModelResponse,
    StreamDelta,
    TextDelta,
    ToolCall,
    ToolCallDelta,
    Usage,
)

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

    @classmethod
    def from_records(cls, records: Iterable[Record]) -> FakeLLM:
        """The model of a stored run (``await journal.load(run_id)``): it gives the replies, and
        fails with the errors, that the log holds, in order and for free. Each reply keeps its
        tokens, its cost and its call ids. A call that a crash cut off left no reply, so it is
        left out: a new run is not cut off there. It never looks at what it is asked."""
        steps = recorded_steps(record.event for record in records)
        return cls(*[step for step in steps if step is not None])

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

    async def stream(self, request: ModelRequest) -> AsyncIterator[StreamDelta | ModelResponse]:
        """``complete``, as it would stream: the text a word at a time, then each tool call
        whole, then the response. A step that raises does so before anything is yielded."""
        response = await self.complete(request)
        for piece in re.findall(r"\S+\s*|\s+", response.message.content or ""):
            yield TextDelta(text=piece)
        for index, c in enumerate(response.message.tool_calls):
            yield ToolCallDelta(index=index, id=c.id, name=c.name, arguments=c.arguments)
        yield response


def recorded_steps(events: Iterable[Event]) -> list[ModelResponse | ProviderError | None]:
    """What came back for each model call a log holds, in order: the reply, the provider's
    failure, or None for a call that was sent and whose reply never reached the log."""
    steps: list[ModelResponse | ProviderError | None] = []
    waiting = False  # a request has gone out, and nothing has come back yet
    for event in events:
        if isinstance(event, ModelRequested):
            if waiting:
                steps.append(None)
            waiting = True
        elif isinstance(event, ModelResponded | ModelFailed):
            steps.append(_as_it_came(event))
            waiting = False
    return [*steps, None] if waiting else steps


def _as_it_came(event: ModelResponded | ModelFailed) -> ModelResponse | ProviderError:
    """The provider's answer that the agent wrote down as ``event``. The cost the log holds is
    given as one the provider reported, so it is not worked out again from today's prices."""
    if isinstance(event, ModelFailed):
        return ProviderError(
            event.error,
            status=event.status,
            retryable=event.retryable,
            lost_attempts=event.lost_attempts,
        )
    return ModelResponse(
        message=event.message,
        usage=event.usage,
        finish_reason=event.finish_reason,
        model=event.model,
        cost_usd=event.cost_usd,
        lost_attempts=event.lost_attempts,
    )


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
    lost_attempts: int = 0,
) -> ModelResponse:
    """A reply that asks for one or more tools. ``lost_attempts``: attempts the provider
    says it sent before this reply and got nothing usable for (timeouts), so may have been
    billed; the agent charges each at the call's reservation."""
    return ModelResponse(
        message=AssistantMessage(content=text, tool_calls=tuple(tool_calls)),
        usage=usage or Usage(),
        finish_reason=finish_reason,
        cost_usd=cost_usd,
        model=model,
        lost_attempts=lost_attempts,
    )


def reply(
    text: str | None,
    *,
    usage: Usage | None = None,
    cost_usd: float | None = None,
    finish_reason: str = "stop",
    model: str | None = None,
    lost_attempts: int = 0,
) -> ModelResponse:
    """A plain text reply with no tool calls. ``lost_attempts`` as for ``calls``."""
    return ModelResponse(
        message=AssistantMessage(content=text),
        usage=usage or Usage(),
        finish_reason=finish_reason,
        cost_usd=cost_usd,
        model=model,
        lost_attempts=lost_attempts,
    )


def refusal(
    reason: str | None = "I can't help with that.",
    *,
    usage: Usage | None = None,
    cost_usd: float | None = None,
    model: str | None = None,
) -> ModelResponse:
    """A reply in which the model declines to answer, as a provider reports it:
    ``finish_reason="refusal"``, the model's explanation (if any) in ``message.refusal``.
    The agent ends the run with ``stop_reason="refused"``."""
    return ModelResponse(
        message=AssistantMessage(refusal=reason),
        usage=usage or Usage(),
        finish_reason="refusal",
        cost_usd=cost_usd,
        model=model,
    )


__all__ = [
    "FakeLLM",
    "ScriptExhausted",
    "Step",
    "call",
    "calls",
    "recorded_steps",
    "refusal",
    "reply",
]
