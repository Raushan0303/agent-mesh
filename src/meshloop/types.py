"""Value types shared by every module: messages, tool calls, usage, prices, stop reasons.

Everything here is immutable: a pydantic model, or a frozen dataclass for the few that are never
stored (``Approve``, ``Deny``, ``StopRun``). That matters because the messages sent to
the model are rebuilt from the run's event log on every turn (see ``events.py``): frozen
values guarantee that nothing edits a message after it was recorded.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Annotated, Any, Literal, TypeVar

from pydantic import BaseModel, ConfigDict, Field, model_validator

_N = TypeVar("_N", int, float)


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
    # the model declined to answer (a refusal), or the provider's content filter stopped the
    # reply. Final, like ``error``, but a caller can tell "declined" from "broken".
    REFUSED = "refused"
    # not final, and not a pause either: the provider still failed after its own retries,
    # in a way that may pass (an outage, a rate limit). The log stays open, and a later
    # ``arun(run_id=...)`` calls the model again (``RunResult.finished`` is False).
    PROVIDER_UNAVAILABLE = "provider_unavailable"
    # the conversation no longer fits: the next request and its reply could pass
    # Agent(max_context_tokens=...), and it was not sent, the server refused it as too long, or
    # the model's own window filled up. Agent(compaction=...) goes on with a summary instead.
    # Final. A new run with a shorter input can go on; more output tokens cannot help.
    CONTEXT_FULL = "context_full"
    # the model asked for more tool calls than Agent(max_tool_calls=...) allows in one run; the
    # calls of the reply that passed the limit did not run.
    MAX_TOOL_CALLS = "max_tool_calls"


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


class ProviderState(Frozen):
    """Data a provider gave with a reply and needs back, unchanged, on every later turn.

    DeepSeek's thinking mode returns ``reasoning_content``, Gemini returns thought
    signatures and Anthropic returns signed thinking blocks; each provider refuses the next
    request, or quietly loses the model's reasoning, when they are not sent back. meshloop
    stores this with the message, in the log, and never reads it. ``dialect`` names the wire
    format that wrote it ("openai-chat", "anthropic-messages"). A provider sends ``data``
    back only when it speaks that dialect; any other provider ignores it.

    ``data`` is JSON text kept exactly as the provider wrote it, for the same reason as
    ``ToolCall.arguments``: parsing and re-encoding it could change it.
    """

    dialect: str = Field(min_length=1)
    data: str


class AssistantMessage(Frozen):
    role: Literal["assistant"] = "assistant"
    content: str | None = None
    tool_calls: tuple[ToolCall, ...] = ()
    # Set when the model declined to answer: the provider's explanation, or a short note
    # when it gave none. OpenAI sends it as ``message.refusal``; the Anthropic provider
    # fills it from a ``refusal`` stop and its ``stop_details``.
    refusal: str | None = None
    provider_state: ProviderState | None = None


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


class _Rates(Frozen):
    """USD per million tokens, by kind of token (ADR 0001). See ``Price``."""

    input: float = Field(ge=0, allow_inf_nan=False)
    output: float = Field(ge=0, allow_inf_nan=False)
    cache_read: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    cache_write: float | None = Field(default=None, ge=0, allow_inf_nan=False)

    def _charge(self, usage: Usage) -> float | None:
        """USD for one call at these rates, or None when they cannot tell."""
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

    def _most(self, input_tokens: int, output_tokens: int) -> float:
        """The most a call of this many tokens can cost at these rates: every prompt token at
        the dearest rate it could be charged at."""
        input_rate = max(self.input, self.cache_read or 0.0, self.cache_write or 0.0)
        return (input_tokens * input_rate + output_tokens * self.output) / 1_000_000


class PriceTier(_Rates):
    """The rates of a call whose prompt holds more than ``above_input_tokens`` tokens, the
    cached ones included. They apply to the whole call, its reply too, not only to the tokens
    past the step. A rate left out means here what it means in ``Price``; it is never taken
    from the price below the step."""

    above_input_tokens: int = Field(ge=1)


class Price(_Rates):
    """What a model costs, in USD per million tokens (ADR 0001).

    ``cache_read``: a prompt token read from the cache. None charges the input price, which
    can only overcount. ``cache_write``: a prompt token written to the cache (Anthropic
    charges 1.25x input for a 5-minute write). None means unknown: a call that wrote to the
    cache then has no cost (None), rather than a guessed one.

    ``tiers``: the rates for longer prompts, for a model that charges by prompt size, in
    rising order. Claude Haiku 5.5 costs five times more once a prompt passes 100,000 tokens::

        Price(
            input=0.10,
            output=0.50,
            tiers=(PriceTier(above_input_tokens=100_000, input=0.50, output=2.50),),
        )

    None: one price for every prompt. (``PriceTier`` is imported from ``meshloop.types``.)
    """

    tiers: tuple[PriceTier, ...] | None = None

    @model_validator(mode="after")
    def _tiers_rise(self) -> Price:
        steps = [tier.above_input_tokens for tier in self.tiers or ()]
        if any(low >= high for low, high in itertools.pairwise(steps)):
            raise ValueError(f"tiers must have rising above_input_tokens, not {steps}")
        return self

    def rates(self, input_tokens: int) -> Price | PriceTier:
        """The rates a call is charged at when its whole prompt holds ``input_tokens``."""
        reached = [t for t in self.tiers or () if input_tokens > t.above_input_tokens]
        return reached[-1] if reached else self

    def cost(self, usage: Usage) -> float | None:
        """USD for one call, or None when this price cannot tell. ``usage`` is one call's: a
        sum over calls says nothing about how long each prompt was."""
        return self.rates(usage.input_tokens)._charge(usage)

    def ceiling(self, input_tokens: int, output_tokens: int) -> float:
        """The most one call can cost with at most this many tokens in and out: every input
        token at the dearest rate it could have, since a cache write can cost more than a
        fresh token, on the dearest tier a prompt of up to that size can reach. The agent
        reserves this before each model call (``model_requested``, ADR 0007)."""
        if input_tokens < 0 or output_tokens < 0:
            raise ValueError("token counts cannot be negative")
        reached: list[_Rates] = [self]
        longest: list[int] = []  # the longest prompt each of them can be charged for
        for tier in self.tiers or ():
            if input_tokens <= tier.above_input_tokens:
                break
            reached.append(tier)
            longest.append(tier.above_input_tokens)
        longest.append(input_tokens)
        return max(
            rates._most(tokens, output_tokens)
            for rates, tokens in zip(reached, longest, strict=True)
        )


class RunLimits(Frozen):
    """The limits a run started with, kept in its ``run_started`` event (ADR 0007).

    None means no limit (or, in a log written before limits were recorded, none known). A
    run is continued under the stricter of these and the limits of the agent that continues
    it: a resume can tighten a limit, never loosen one.
    """

    max_turns: int | None = Field(default=None, ge=1)
    budget_usd: float | None = Field(default=None, gt=0, allow_inf_nan=False)
    loop_limit: int | None = Field(default=None, ge=1)
    max_context_tokens: int | None = Field(default=None, ge=1)
    max_tool_calls: int | None = Field(default=None, ge=1)

    def stricter(self, other: RunLimits) -> RunLimits:
        """Each limit at the stricter of the two values; no limit loses to any limit."""
        return RunLimits(
            max_turns=_stricter(self.max_turns, other.max_turns),
            budget_usd=_stricter(self.budget_usd, other.budget_usd),
            loop_limit=_stricter(self.loop_limit, other.loop_limit),
            max_context_tokens=_stricter(self.max_context_tokens, other.max_context_tokens),
            max_tool_calls=_stricter(self.max_tool_calls, other.max_tool_calls),
        )

    def replaced_by(self, raised: RunLimits) -> RunLimits:
        """These limits, with each one that ``raised`` names (not None) at its value there."""
        named = {name: value for name, value in raised if value is not None}
        return self.model_copy(update=named)


def _stricter(a: _N | None, b: _N | None) -> _N | None:
    if a is None:
        return b
    if b is None:
        return a
    return min(a, b)


def _text_or_none(owner: str, name: str, value: object) -> None:
    if value is None:
        return
    if not isinstance(value, str):
        raise TypeError(f"{owner}({name}=...) takes text or None, not {value!r}")
    if not value.strip():
        raise ValueError(f"{owner}({name}=...) must not be empty: leave it out instead")


@dataclass(frozen=True, slots=True)
class Approve:
    """A "yes" for one tool call that says who gave it: ``approvals={call_id: Approve(by=...)}``,
    or what ``approve()`` returns. ``True`` is the same without a name."""

    by: str | None = None  # stored in the log (approval_decided.by), never sent to the model

    def __post_init__(self) -> None:
        _text_or_none("Approve", "by", self.by)


@dataclass(frozen=True, slots=True)
class Deny:
    """A "no" for one tool call, with the reason: ``approvals={call_id: Deny("max is 100")}``,
    or what ``approve()`` returns. ``False`` is the same without a reason."""

    note: str | None = None  # the reason: stored, and the model reads it
    # True: "change the call and ask again". False: the model is told not to try it again.
    retry: bool = field(default=False, kw_only=True)
    by: str | None = field(default=None, kw_only=True)  # who said no; never sent to the model

    def __post_init__(self) -> None:
        _text_or_none("Deny", "note", self.note)
        _text_or_none("Deny", "by", self.by)
        if not isinstance(self.retry, bool):
            raise TypeError(f"Deny(retry=...) must be True or False, not {self.retry!r}")


# How a hook or a tool may end a run. The other stop reasons name a rule meshloop checks itself.
STOP_RUN_REASONS = (StopReason.CANCELLED, StopReason.BUDGET, StopReason.ERROR)


@dataclass(frozen=True, slots=True)
class StopRun:
    """End the run cleanly, with a reason. A ``before_tool`` hook returns it instead of a text:
    no call of the reply starts. A tool returns it as its result: the call is done and has its
    result, and no other call starts. A generator can yield it, and ends there; one inside a list or
    another value counts as well. The run then ends with ``stop_reason``, and ``result.error`` is
    ``reason``."""

    reason: str
    stop_reason: StopReason = field(default=StopReason.CANCELLED, kw_only=True)

    def __post_init__(self) -> None:
        if not isinstance(self.reason, str) or not self.reason.strip():
            raise ValueError(f"StopRun needs a reason, as text, not {self.reason!r}")
        if self.stop_reason not in STOP_RUN_REASONS:
            raise ValueError(
                "StopRun(stop_reason=...) must be StopReason.CANCELLED, BUDGET or ERROR, not "
                f"{self.stop_reason!r}"
            )


class OutsideSpan(Frozen):
    """A part of a run's input that came from outside (``guard.Outside``): the characters from
    ``start`` up to ``end``, and ``source``, the caller's name for where they came from."""

    start: int = Field(ge=0)
    end: int = Field(ge=1)
    source: str = Field(min_length=1)

    @model_validator(mode="after")
    def _holds_some_text(self) -> OutsideSpan:
        if self.end <= self.start:
            raise ValueError(f"an outside part ends after it starts, not at {self.end}")
        return self


class ToolSchema(Frozen):
    """What the model sees of a tool: its name, its description and its JSON schema."""

    name: str
    description: str
    parameters: dict[str, Any]


class NamedToolChoice(Frozen):
    """``tool_choice`` that makes the model call this one tool. On the OpenAI wire it is
    ``{"type": "function", "function": {"name": name}}``. (Claude Opus 5.5, Sonnet 5.5 and
    Fable 5.1 and later refuse a forced tool with HTTP 400.)"""

    name: str = Field(min_length=1)


# "auto": the model decides; "none": no tool calls; "required": at least one tool call.
ToolChoice = Literal["auto", "none", "required"] | NamedToolChoice
# OpenAI's values plus Anthropic's "xhigh" and "max". A provider that cannot honour a
# value refuses the request (a ProviderError that is not retryable) rather than guess.
ReasoningEffort = Literal["none", "minimal", "low", "medium", "high", "xhigh", "max"]


class ResponseFormat(Frozen):
    """Structured output: the reply must be JSON that matches ``json_schema``.

    On the OpenAI wire: ``{"type": "json_schema", "json_schema": {"name": name, "schema":
    json_schema, "strict": strict}}``. The Anthropic provider sends it as
    ``output_config.format``. ``Agent(output_type=...)`` builds one from a pydantic model.
    """

    name: str = Field(pattern=r"^[a-zA-Z0-9_-]{1,64}$")
    json_schema: dict[str, Any]
    strict: bool = True


class ModelRequest(Frozen):
    """One call to a model. Built from the run's log by ``prompt.build_request``.

    The fields after ``temperature`` use the OpenAI request names. None (or an empty
    ``metadata``) means "send nothing": the provider's own default applies.
    """

    model: str
    messages: tuple[Message, ...]
    tools: tuple[ToolSchema, ...] = ()
    max_output_tokens: int | None = Field(default=None, ge=1)
    temperature: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    tool_choice: ToolChoice | None = None
    parallel_tool_calls: bool | None = None  # False: at most one tool call per reply
    response_format: ResponseFormat | None = None
    reasoning_effort: ReasoningEffort | None = None
    # String pairs for the provider or gateway to attribute cost (OpenAI and InferRoute
    # read them; Anthropic keeps only ``user_id``). They never change what the model does.
    metadata: dict[str, str] = Field(default_factory=dict)


class ModelUsage(Frozen):
    """The tokens one model used, within a call that more than one model served."""

    model: str
    usage: Usage


class ModelCost(Frozen):
    """What one model used and cost: its part of a call that more than one model served
    (``ModelResponded.cost_by_model``), or of a whole run (``RunResult.cost_by_model``).
    None: not known, never zero."""

    model: str
    usage: Usage | None
    cost_usd: float | None


# The parts of a request in the order the model reads them. ``ModelResponded.prefix_break``
# names the first one that no longer repeated the last request.
PrefixPart = Literal["system", "tools", "settings", "history"]


class ModelResponse(Frozen):
    """What a provider returned for one call."""

    message: AssistantMessage
    # None: the provider reported no token counts. Such a reply is never priced from
    # ``prices=``, where it would look free; its cost is unknown unless one was reported.
    usage: Usage | None = None
    # Normalised where the provider has an equivalent: "stop", "tool_calls", "length" (the
    # output-token limit), "context_window" (the model's own window filled up; many servers
    # report that as "length"), "content_filter", "refusal". Anything else is passed on as the provider sent it.
    finish_reason: str | None = None
    # The model that actually answered: a router or a server-side fallback may pick another.
    model: str | None = None
    cost_usd: float | None = None  # the cost the provider reported, when it reports one
    # More than one model served this call (Anthropic's server-side fallback): each one's
    # tokens, so each is priced at its own model's price. ``usage`` is then their sum.
    usage_by_model: tuple[ModelUsage, ...] = ()
    # Attempts within this call that sent the request and got no usable reply, so may have
    # been billed: a timeout after sending, a dropped connection, a 5xx from a gateway.
    # The agent charges each one at the call's reservation (ADR 0007).
    lost_attempts: int = Field(default=0, ge=0)

    @model_validator(mode="after")
    def _parts_add_up(self) -> ModelResponse:
        if self.usage_by_model:
            total = sum((part.usage for part in self.usage_by_model), Usage())
            if self.usage != total:
                raise ValueError(f"usage must be the sum of usage_by_model: {total!r}")
        return self


class TextDelta(Frozen):
    """A piece of the reply's text, as it streams in."""

    type: Literal["text"] = "text"
    text: str


class ReasoningDelta(Frozen):
    """A piece of the model's visible reasoning (a thinking summary), as it streams in."""

    type: Literal["reasoning"] = "reasoning"
    text: str


class ToolCallDelta(Frozen):
    """A piece of a tool call, as it streams in. The first piece of each call carries its
    id and name; later pieces add to its arguments text. A piece with an id starts a call
    at its index: a new id at an index already used replaces the call there (as after a
    server-side fallback), so a display that adds the pieces up must start that call
    afresh."""

    type: Literal["tool_call"] = "tool_call"
    index: int = Field(ge=0)  # the call's position in the reply
    id: str | None = None
    name: str | None = None
    arguments: str = ""


# What a streaming provider yields before the full ModelResponse (see providers/base.py).
# Deltas are for showing a reply as it is written; they are never stored in the log.
StreamDelta = Annotated[TextDelta | ReasoningDelta | ToolCallDelta, Field(discriminator="type")]
