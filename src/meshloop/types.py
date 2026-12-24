"""Value types shared by every module: messages, tool calls, usage, prices, stop reasons.

Everything here is an immutable pydantic model. That matters because the messages sent to
the model are rebuilt from the run's event log on every turn (see ``events.py``): frozen
values guarantee that nothing edits a message after it was recorded.
"""

from __future__ import annotations

from enum import StrEnum
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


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
    # paused: a call that changes the outside world was cut off (a crash or a timeout), so
    # nobody knows whether it took effect. Check, then continue with ``outcomes=``.
    OUTCOME_UNKNOWN = "outcome_unknown"


def clean_text(text: str) -> str:
    """``text`` as something UTF-8 can encode.

    A lone surrogate (``os.listdir`` returns them for file names that are not valid UTF-8; a
    broken JSON escape produces them too) can be held in a Python string but cannot be
    encoded, so it would crash the request or the log write. Each one becomes a visible
    ``\\udcxx`` escape instead. Text without one comes back unchanged.
    """
    try:
        text.encode("utf-8")
    except UnicodeEncodeError:
        return text.encode("utf-8", "backslashreplace").decode("utf-8")
    return text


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
    """Token counts for one call, or summed over a run (ADR 0001).

    ``input_tokens`` counts every prompt token, the cached ones included, as the
    OpenTelemetry GenAI conventions define it. ``cache_read_tokens`` and
    ``cache_write_tokens`` are the parts of it that the provider read from, or wrote to, its
    prompt cache, so together they can never exceed ``input_tokens``.
    """

    input_tokens: int = Field(default=0, ge=0)
    output_tokens: int = Field(default=0, ge=0)
    cache_read_tokens: int = Field(default=0, ge=0)
    cache_write_tokens: int = Field(default=0, ge=0)

    @model_validator(mode="after")
    def _cache_parts_fit(self) -> Usage:
        if self.cache_read_tokens + self.cache_write_tokens > self.input_tokens:
            raise ValueError(
                "cache_read_tokens + cache_write_tokens cannot exceed input_tokens: "
                f"{self.cache_read_tokens} + {self.cache_write_tokens} > {self.input_tokens}"
            )
        return self

    @property
    def uncached_input_tokens(self) -> int:
        """Prompt tokens the provider computed from scratch."""
        return self.input_tokens - self.cache_read_tokens - self.cache_write_tokens

    def __add__(self, other: Usage) -> Usage:
        return Usage(
            input_tokens=self.input_tokens + other.input_tokens,
            output_tokens=self.output_tokens + other.output_tokens,
            cache_read_tokens=self.cache_read_tokens + other.cache_read_tokens,
            cache_write_tokens=self.cache_write_tokens + other.cache_write_tokens,
        )


class Price(Frozen):
    """What a model costs, in USD per million tokens (ADR 0001).

    ``cache_read``: a prompt token read from the cache. None charges the input price, which
    can only overcount. ``cache_write``: a prompt token written to the cache (Anthropic
    charges 1.25x input for a 5-minute write). None means unknown: a call that wrote to the
    cache then has no cost (None), rather than a guessed one.
    """

    input: float = Field(ge=0, allow_inf_nan=False)
    output: float = Field(ge=0, allow_inf_nan=False)
    cache_read: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    cache_write: float | None = Field(default=None, ge=0, allow_inf_nan=False)

    def cost(self, usage: Usage) -> float | None:
        """USD for one call, or None when this price cannot tell."""
        if usage.cache_write_tokens and self.cache_write is None:
            return None
        read_rate = self.input if self.cache_read is None else self.cache_read
        total = (
            usage.uncached_input_tokens * self.input
            + usage.cache_read_tokens * read_rate
            + usage.cache_write_tokens * (self.cache_write or 0.0)
            + usage.output_tokens * self.output
        )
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
    max_output_tokens: int | None = Field(default=None, ge=1)
    temperature: float | None = Field(default=None, ge=0, allow_inf_nan=False)


class ModelResponse(Frozen):
    """What a provider returned for one call."""

    message: AssistantMessage
    usage: Usage = Field(default_factory=Usage)
    finish_reason: str | None = None  # the provider's own value: "stop", "tool_calls", "length"
    model: str | None = None  # the model that actually answered (a router may pick another)
    cost_usd: float | None = None  # the cost the provider reported, when it reports one
