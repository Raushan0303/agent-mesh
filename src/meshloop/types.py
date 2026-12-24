"""Value types shared by every module: messages, tool calls, usage, prices, stop reasons.

Everything here is an immutable pydantic model. That matters because the messages sent to
the model are rebuilt from the run's event log on every turn (see ``events.py``): frozen
values guarantee that nothing edits a message after it was recorded.
"""

from __future__ import annotations

from enum import StrEnum
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class Frozen(BaseModel):
    """Base for every value type: immutable, and unknown fields are an error, not ignored."""

    model_config = ConfigDict(frozen=True, extra="forbid")


class StopReason(StrEnum):
    """Why a run stopped. Every run ends in exactly one of these, never in an exception."""

    ANSWER = "answer"  # the model replied without asking for a tool
    MAX_TURNS = "max_turns"  # Agent(max_turns=...) model calls were used up
    MAX_TOKENS = "max_tokens"  # the reply was cut off by the output-token limit
    BUDGET = "budget"  # Agent(budget_usd=...) was spent
    NEEDS_APPROVAL = "needs_approval"  # paused: a tool call waits for a human decision
    LOOP_DETECTED = "loop_detected"  # the model asked for the same call too many times
    CANCELLED = "cancelled"  # the caller set the cancel event
    ERROR = "error"  # the provider failed for good, or the model sent nothing usable


class ToolCall(Frozen):
    """One tool call the model asked for.

    ``arguments`` is the JSON text exactly as the model wrote it. It is never parsed and
    re-encoded in place: re-encoding can change bytes (key order, spaces, escapes), and the
    next request must repeat this message byte for byte or the provider's prompt cache misses.
    """

    id: str
    name: str
    arguments: str


class SystemMessage(Frozen):
    role: Literal["system"] = "system"
    content: str


class UserMessage(Frozen):
    role: Literal["user"] = "user"
    content: str


class AssistantMessage(Frozen):
    role: Literal["assistant"] = "assistant"
    content: str | None = None
    tool_calls: tuple[ToolCall, ...] = ()


class ToolMessage(Frozen):
    role: Literal["tool"] = "tool"
    tool_call_id: str
    content: str


Message = Annotated[
    SystemMessage | UserMessage | AssistantMessage | ToolMessage,
    Field(discriminator="role"),
]


class Usage(Frozen):
    """Token counts for one call, or summed over a run.

    ``input_tokens`` counts every prompt token, including the ones the provider served from
    its prompt cache; ``cached_input_tokens`` is the cached part of it.
    """

    input_tokens: int = 0
    output_tokens: int = 0
    cached_input_tokens: int = 0

    def __add__(self, other: Usage) -> Usage:
        return Usage(
            input_tokens=self.input_tokens + other.input_tokens,
            output_tokens=self.output_tokens + other.output_tokens,
            cached_input_tokens=self.cached_input_tokens + other.cached_input_tokens,
        )


class Price(Frozen):
    """What a model costs, in USD per million tokens."""

    input: float
    output: float
    cached_input: float | None = None  # None: cached tokens cost the same as fresh ones

    def cost(self, usage: Usage) -> float:
        cached = usage.cached_input_tokens
        fresh = usage.input_tokens - cached
        cached_rate = self.input if self.cached_input is None else self.cached_input
        total = fresh * self.input + cached * cached_rate + usage.output_tokens * self.output
        return total / 1_000_000


class ToolSchema(Frozen):
    """What the model sees of a tool: its name, its description and its JSON schema."""

    name: str
    description: str
    parameters: dict[str, Any]


class ModelRequest(Frozen):
    """One call to a model. Built from the run's log by ``prompt.build_request``."""

    model: str
    messages: tuple[Message, ...]
    tools: tuple[ToolSchema, ...] = ()
    max_output_tokens: int | None = None
    temperature: float | None = None


class ModelResponse(Frozen):
    """What a provider returned for one call."""

    message: AssistantMessage
    usage: Usage = Field(default_factory=Usage)
    finish_reason: str | None = None  # the provider's own value: "stop", "tool_calls", "length"
    model: str | None = None  # the model that actually answered (a router may pick another)
    cost_usd: float | None = None  # the cost the provider reported, when it reports one
