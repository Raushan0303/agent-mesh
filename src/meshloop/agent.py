"""The agent loop.

A run is one question asked over and over: given the log so far, what happens next?

    decide(state) ->  CallModel     ask the model; record its reply
                      RunTools      run the calls the last reply asked for; record each result
                      FinishStored  a crash fell between a long output and its result: write
                                    the result from the log
                      AskApproval   some of those calls need a person's decision first
                      AwaitOutcome  a call that changes the outside world was cut off and
                                    nobody knows whether it took effect: a person must say
                      Finish        record why the run stopped

``decide`` reads the state and the Agent's fixed settings, nothing else, so the same log
always leads to the same next step. Only two steps touch the outside world, the model call
and the tool calls, and each is written down before it acts and recorded after it: a model
call is announced (``model_requested``, with its worst-case cost) before it is sent, and a
side effect (``tool_started``) before it runs. That is why a resumed run continues where a
crashed one stopped, why a call lost in a crash still counts against the budget, and why a
finished run, opened again, returns its result without calling anything.

One caller drives a run at a time: ``arun`` holds the run's lease, and a second caller gets
``RunBusyError`` instead of racing the first. ``aget`` reads a run without driving it.
"""

from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import inspect
import logging
import math
import os
import random
import re
import threading
import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable, Iterable, Mapping
from contextlib import AbstractAsyncContextManager
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Literal, TypeVar, get_args

from pydantic import BaseModel, ValidationError

from ._copies import first_copies
from ._costs import RunCosts, ToolCost, costs_of, log_unstored
from ._offload import OFFLOAD_LEAST, ReadResult
from ._redact import mask_known
from ._subagent import AgentTool, NoBudgetLeft
from .context import (
    _MARGIN_TOKENS,
    READ_RESULT,
    READ_RESULT_SCHEMA,
    TokenEstimate,
    _last_call,
    estimate_tokens,
    handle_for,
    preview,
)
from .errors import ConfigError, LogError, ProviderError, ReplayError, RunBusyError
from .events import (
    SCHEMA_VERSION,
    ApprovalDecided,
    ApprovalRequested,
    CancelRequested,
    ChildrenWaiting,
    Event,
    ModelFailed,
    ModelRequested,
    ModelResponded,
    OutcomeRequested,
    Record,
    RunFinished,
    RunStarted,
    ToolErrorKind,
    ToolFinished,
    ToolOutputStored,
    ToolSpent,
    ToolStarted,
    WaitingChild,
)
from .guard import RunInput, TaintGate, add_note, split_outside
from .journal import Journal, LeasingJournal, MemoryJournal
from .prompt import (
    build_request,
    fingerprint,
    is_cache_safe,
    prefix_hash,
    render,
    response_format_for,
)
from .providers import Provider, StreamingProvider, resolve
from .result import RunResult
from .state import RunState, Turn, waiting_reason
from .tools import (
    DEFAULT_MAX_OUTPUT_CHARS,
    OFFLOAD_CEILING,
    InFlight,
    Tool,
    Toolbox,
    ToolContext,
    ToolOutcome,
    _log_failure,
    _redact_urls,
    cap,
    idempotency_key,
    in_flight,
)
from .types import (
    AssistantMessage,
    ModelRequest,
    ModelResponse,
    NamedToolChoice,
    OutsideSpan,
    Price,
    ReasoningEffort,
    RunLimits,
    StopReason,
    StreamDelta,
    SystemMessage,
    ToolCall,
    ToolChoice,
    Usage,
    clean_text,
)

logger = logging.getLogger("meshloop.agent")

T = TypeVar("T")
Approve = Callable[[ToolCall, ToolContext], bool | Awaitable[bool]]
OnEvent = Callable[[str, Record], Awaitable[None] | None]
# Called with (run_id, turn, delta) for each piece of a reply as it streams in (ADR 0007 G).
OnDelta = Callable[[str, int, StreamDelta], Awaitable[None] | None]

DENIED = (
    "Error (denied): a person declined this call, so it did not run. "
    "Do not try it again; carry on without it or explain what you could not do."
)
CANCELLED_INSIDE = "Error (exception): the tool's task was cancelled before it returned a result."
CUT_BY_LIMIT = (
    "Error (bad_arguments): the output-token limit cut the reply off while this call was "
    "being written, so its arguments may be incomplete, and it did not run. Make the call "
    "again, whole, if it is still needed."
)
CUT_BY_WINDOW = (
    "Error (bad_arguments): the model's context window filled up while this call was being "
    "written, so its arguments may be incomplete, and it did not run."
)
# How many times an idempotent call that keeps being cut off is started before a person has
# to look at it. Each start is a ToolStarted event, so the count survives crashes.
IDEMPOTENT_ATTEMPTS = 3
# How many times one turn's model call is sent with no reply reaching the log (a provider
# that stays down, or a crash on every attempt) before the run ends with ``error``. Each
# request is a model_requested event, so the count survives the crashes it counts.
MODEL_ATTEMPTS = 5
# In every reservation: the tokens a server puts around what it was sent (a chat template, a
# tool-use system prompt). One number with the context limit's, so the two agree.
RESERVATION_SLACK_TOKENS = _MARGIN_TOKENS
# A count beyond any real call (a petatoken). A usage holding one is read as unknown: such
# a number could overflow a cost, and one of over 4,300 digits makes the log unreadable,
# since Python refuses to parse it (CHAOS-13).
_MAX_COUNT = 10**15
_WINDOW = "context_window"  # the finish_reason of a reply that filled the model's window
_NO_GATE = TaintGate()  # what counts as outside text for an agent without a gate
_TOOL_CHOICES = ("auto", "none", "required")
_EFFORTS: tuple[str, ...] = get_args(ReasoningEffort)
# A cache write's price as a multiple of input, by the lifetime a provider's ``cache_ttl``
# names (Anthropic's pricing).
_CACHE_WRITE_RATES = {"5m": 1.25, "1h": 2.0}
# Models whose list price rises once a prompt passes a number of tokens: the model, the
# last prompt size at the lower rate, and the rate above it (the Claude API reference,
# models.md, read 2026-12-26). A Price is flat (ADR 0001), so such a prompt is priced at the
# Price given; the agent warns when that is below the rate above the tier (cost.md C-5).
_PRICE_TIERS: tuple[tuple[str, int, Price], ...] = (
    ("claude-haiku-5-5", 100_000, Price(input=0.50, output=2.50)),
)
# Before an idempotent call that this process already started is started again, the agent
# waits: 0.5 s, then twice as long each time, at most 30 s, with jitter. The receiver may
# still be working on the last attempt and would answer "key in use" (TOOLS-18).
_RETRY_FIRST_S = 0.5
_RETRY_MAX_S = 30.0
_sleep = asyncio.sleep  # how the agent waits between attempts; tests replace it
_STILL_RUNNING = (
    "still running in this process: it passed its timeout, and Python cannot stop a thread, "
    "so it may still take effect. A report is refused until it ends; the next arun after "
    "that records how it ended"
)
# The steps of the decision order (DESIGN.md, "The decision order"), in the order
# ``Agent._decide`` checks them: when two could decide, the earlier one does. The Literal's own
# order is the order. A test reaches every step, and pins the order of the pairs that can hold
# at once, so a step nobody reaches, or two steps swapped, fails CI.
_DecisionStep = Literal[
    "refused",  # 1  the model declined, or the content filter stopped the reply
    "final",  # 2  a reply with no calls: answer, max_tokens, or error
    "model_failed",  # 3  a model failure that will not pass
    "finish_stored",  # 3b an output is stored, and a crash took the call's result
    "cut_off",  # 4  a cut-off call only a person can settle
    "cost_unknown",  # 5  a budget is set and a cost is unknown
    "cancelled",  # 6  a cancel, asked for now or in the log
    "budget",  # 7  the budget is spent
    "loop",  # 8  the same call, with the same result, again
    "approval",  # 9  a call needs a person's decision
    "run_tools",  # 10 calls wait for their results
    "max_turns",  # 11 max_turns model calls were made
    "breaker",  # 12 MODEL_ATTEMPTS requests of one turn got no reply
    "context_full",  # 13 the next request could be too long
    "call_model",  # 14 otherwise
]
_DECISION_ORDER: tuple[_DecisionStep, ...] = get_args(_DecisionStep)
# Why a cut-off call that could run again (idempotent) waits for a person instead, by the
# stop the run is waiting to make.
_STOPPING = {
    StopReason.ERROR: "not run again, because the run is stopping: its budget can no longer "
    "be measured",
    StopReason.CANCELLED: "not run again, because the run is stopping: it was cancelled",
    StopReason.BUDGET: "not run again, because the run is stopping: its budget is spent",
}


class Hooks:
    """Extension points. Subclass and override what you need; methods may be sync or async.

    An exception in a hook propagates: a bug in a hook is a bug, not a tool failure. One
    from ``after_tool`` or ``on_event`` waits until the turn's other calls have finished
    and their results are stored, so a bug in an observer cuts no side effect off; every
    observer still sees each event, the first exception is raised after them, and each
    later one is logged. A ``BaseException`` (``KeyboardInterrupt``) stops at once."""

    def before_tool(self, call: ToolCall, ctx: ToolContext) -> str | Awaitable[str | None] | None:
        """Return a reason to block the call. The model sees it as ``Error (blocked): ...``.
        Runs for every call of a turn before any of them starts.

        A call that started before and is run again (``ctx.attempt`` above 1: an idempotent
        call cut off by a crash or a timeout) may already have taken effect. Blocking it
        stores no result: the run pauses for a person to say what the first attempt did."""
        return None

    def on_tool_result(
        self, call: ToolCall, outcome: ToolOutcome, ctx: ToolContext
    ) -> str | Awaitable[str | None] | None:
        """Return the text to store and send instead of ``outcome.output``; None keeps it.
        Runs before the result is stored, so it can take a secret out of a tool's error
        text, which the model provider and the log would otherwise both receive.

        ``outcome.output`` already has the secrets URLs tend to carry redacted from error
        text (a user and password before the host, every query value), since HTTP clients
        quote the whole URL in their errors. Each hook gets the text the one before it
        returned. With ``Agent(offload_over_chars=...)`` a long result comes here whole, up
        to 1,000,000 characters, since the whole of it is stored."""
        return None

    def after_tool(
        self, call: ToolCall, result: ToolFinished, ctx: ToolContext
    ) -> Awaitable[None] | None:
        """Called once a call's result is stored."""
        return None

    def on_event(self, run_id: str, record: Record) -> Awaitable[None] | None:
        """Called for every event, in log order, right after it is stored. Keep it fast.

        At most once: a crash after an event is stored and before this is called loses that
        call, and a resumed run does not repeat it. A consumer that must see every event
        dedupes on ``(run_id, record.seq)`` and reads the journal to catch up."""
        return None


@dataclass(frozen=True, slots=True)
class CallModel:
    pass


@dataclass(frozen=True, slots=True)
class RunTools:
    turn: int
    calls: tuple[ToolCall, ...]


@dataclass(frozen=True, slots=True)
class FinishStored:
    outputs: tuple[ToolOutputStored, ...]


@dataclass(frozen=True, slots=True)
class AskApproval:
    turn: int
    calls: tuple[ToolCall, ...]


@dataclass(frozen=True, slots=True)
class AwaitOutcome:
    turn: int
    calls: tuple[ToolCall, ...]
    cancel: bool = False  # write cancel_requested first: a cancel waits for these calls
    stopping: str | None = None  # why a call that could run again does not: the run stops


@dataclass(frozen=True, slots=True)
class Finish:
    reason: StopReason
    answer: str | None = None
    error: str | None = None


Action = CallModel | RunTools | FinishStored | AskApproval | AwaitOutcome | Finish


class Agent:
    """A model, its tools and the rules of the loop. One Agent can serve many runs at once:
    everything about a run lives in that run's log, never on the Agent.

    Settings are fixed once the Agent is made; make a new Agent instead. A run that is
    continued (after a pause or a crash, possibly by another Agent) keeps some of them from
    its start and takes the others from the Agent that continues it:

    * The fingerprint covers the model, the system prompt, the tool schemas and their safety
      flags, the taint gate's settings (when there is one), and the request settings that
      decide what a reply means (``tool_choice``, ``parallel_tool_calls``, ``output_type``).
      A resume with any of them changed raises
      ``ReplayError``.
    * The limits (``max_turns``, ``budget_usd``, ``loop_limit``) are recorded when the run
      starts. A resume runs under the stricter of those and its own: it can tighten a limit,
      never loosen one.
    * Everything else comes from the Agent that continues the run: ``prices``,
      ``temperature``, ``max_output_tokens``, ``reasoning_effort``, ``metadata``,
      ``approve``, hooks and callbacks.
    """

    def __init__(
        self,
        model: str,
        *,
        tools: Tool | Callable[..., Any] | Iterable[Tool | Callable[..., Any]] | Toolbox = (),
        system: str | None = None,
        provider: Provider | None = None,
        base_url: str | None = None,
        api_key: str | None = None,
        provider_options: Mapping[str, Any] | None = None,
        max_turns: int = 10,
        budget_usd: float | None = None,
        prices: Mapping[str, Price] | None = None,
        approve: Approve | None = None,
        loop_limit: int | None = 3,
        max_context_tokens: int | None = None,
        offload_over_chars: int | None = None,
        max_output_tokens: int | None = None,
        temperature: float | None = None,
        tool_choice: ToolChoice | None = None,
        reset_tool_choice: bool = True,
        parallel_tool_calls: bool | None = None,
        sequential_side_effects: bool = True,
        output_type: type[BaseModel] | None = None,
        reasoning_effort: ReasoningEffort | None = None,
        metadata: Mapping[str, str] | None = None,
        journal: Journal | None = None,
        guard: TaintGate | None = None,
        hooks: Iterable[Hooks] = (),
        on_event: OnEvent | None = None,
        on_delta: OnDelta | None = None,
    ) -> None:
        """
        Args:
            model: ``"provider/model"`` (``"groq/llama-3.3-70b-versatile"``), or any model
                name together with ``base_url=`` or ``provider=``.
            tools: one tool or function, a list of them, or a ``Toolbox``. A function becomes
                a tool through ``tool()``.
            system: the system prompt. It is sent first and must not change during a run.
            provider: a provider you made. The Agent never closes it (``aclose``, ``async
                with`` and ``run`` leave it open), because other agents may share it: close
                it yourself when you are done. Without it, the Agent makes a provider from
                ``model`` and closes that one.
            provider_options: options for the provider the Agent makes from ``model``,
                passed to ``OpenAICompatible`` on top of the preset (``{"read_timeout_s":
                600}``). Not together with ``provider=``.
            max_turns: most model calls in one run.
            budget_usd: stop before the next step once this much was spent, by the model and
                by the tools that report a cost (``ToolResult``, ``as_tool``). Each model call
                counts at its worst case (``prices=`` and ``max_output_tokens``) from before
                it is sent until its reply is stored, so a call lost in a crash still counts
                and spend stays within the budget plus one call's worst case. Without a price
                for the model or without ``max_output_tokens``, a call whose reply is lost has
                an unknown cost, and the run then stops with ``error``; a warning says so when
                the Agent is made.
            prices: USD per million tokens, by model name, for providers that report no cost.
            approve: called for tools marked ``requires_approval``, and for each copy after
                the first of a call that one reply asks for more than once (same tool, same
                arguments) to a side-effecting tool that is not idempotent: ten identical
                emails in one reply are more likely a glitch than a plan. Without it the run
                pauses with ``stop_reason="needs_approval"``; continue it with
                ``approvals=``.
            loop_limit: stop when the model asks for the same call (same tool, same
                arguments) once more after this many earlier replies asked for it and the
                last ``loop_limit`` of them got the same result. A repeat whose result
                changed (run the tests after each edit) is progress, not a loop. ``None``
                turns the check off; ``max_turns`` still ends a run that never stops.
            max_context_tokens: the most tokens one request may hold. Before each model call
                the agent works out the most the request can be, and a run whose next one
                could pass this stops with ``context_full`` instead of sending it. The
                estimate starts from the provider's own count of the last request and never
                guesses low (one token per new byte), so a first request of plain English
                counts at about four times its real size: leave room. None sends any size.
            offload_over_chars: a successful tool result longer than this (2,500 or more)
                is kept whole in the log, up to 1,000,000 characters, and the model reads a
                preview: its start, its end and a handle. The built-in tool ``read_result``,
                added to the agent's tools, pages through the rest. A result over the tool's
                own ``max_output_chars`` is kept too, instead of being cut; a tool whose
                ``max_output_chars`` is under 2,500 keeps its short results. None cuts long
                results, as ``max_output_chars`` says.
            max_output_tokens: the most tokens one reply may have.
            temperature: sampling temperature, 0 or more; None leaves the provider's default.
            tool_choice: ``"auto"``, ``"none"``, ``"required"`` (at least one tool call per
                reply), or ``NamedToolChoice(name=...)`` to make the model call that tool.
            reset_tool_choice: a choice that forces a call (``"required"``, a named tool) is
                sent only until a reply has called a tool, then ``"auto"``, so the model can
                answer. False forces a call on every turn: such a run ends only at a limit.
                Recorded when the run starts, and the log's value holds on a resume.
            parallel_tool_calls: False asks for at most one tool call per reply.
            sequential_side_effects: the calls of one reply that change the outside world
                run one at a time, in the order asked, and none starts after one whose
                outcome is unknown. Read-only calls next to each other still run together.
                False runs every call of a reply at the same time.
            output_type: a pydantic model the final answer must match. The reply is asked
                for as JSON of that shape, and ``result.output`` holds the parsed answer; an
                answer that does not match ends the run with ``error`` (``result.answer``
                keeps the text).
            reasoning_effort: how hard a reasoning model thinks, ``"none"`` to ``"max"``. A
                provider that cannot honour a value fails the call instead of guessing.
            metadata: string pairs the provider or a gateway may use to attribute cost.
            journal: where run logs are kept. Default: in memory. The Agent never closes a
                journal, because other agents may share it: close a journal you made when you
                are done with it (``close()``; a ``SqliteJournal`` also has ``await aclose()``
                and ``async with``). A journal without ``lease()`` is guarded by run id
                within this process only (a warning says so once): two processes over one
                store could both drive a run.
            guard: a ``meshloop.guard.TaintGate``: a call to a side effect whose arguments
                carry text copied from outside (a web page, an email, a recalled memory) needs
                a person's decision, as one marked ``requires_approval`` does: ``approve=`` is
                asked, or the run pauses. ``guard.explain(records, call_id)`` says why. Unless
                it has ``mark_untrusted=False``, results from outside also reach the model
                between marks, and the system prompt says what they mean. Its settings are
                part of the fingerprint.
            hooks: ``Hooks`` objects, called in order.
            on_event: called with ``(run_id, record)`` for every event once it is stored,
                after the hooks' ``on_event``. At most once, as ``Hooks.on_event`` says: a
                crash can lose a call, so dedupe on ``(run_id, record.seq)``.
            on_delta: called with ``(run_id, turn, delta)`` for each piece of a reply as it
                streams in (``TextDelta``, ``ReasoningDelta``, ``ToolCallDelta``); needs a
                provider that can stream (``StreamingProvider``). Deltas are only shown,
                never stored. An exception from the callback is logged, and the callback is
                skipped for the rest of that reply: a display bug never throws away a reply
                that was paid for.
        """
        if not _encodable(model):
            raise ConfigError(
                f"model {model!r} holds text that UTF-8 cannot encode (a lone surrogate), so "
                "it could be neither sent nor written to the log"
            )
        if max_turns < 1:
            raise ConfigError("max_turns must be at least 1")
        if budget_usd is not None and not (math.isfinite(budget_usd) and budget_usd > 0):
            raise ConfigError("budget_usd must be a positive number")
        if loop_limit is not None and loop_limit < 1:
            raise ConfigError("loop_limit must be at least 1, or None")
        if max_output_tokens is not None and max_output_tokens < 1:
            raise ConfigError("max_output_tokens must be at least 1, or None")
        if temperature is not None and not (math.isfinite(temperature) and temperature >= 0):
            raise ConfigError("temperature must be a number of 0 or more, or None")
        if provider is not None and (base_url is not None or api_key is not None):
            raise ConfigError(
                "pass either provider= or base_url=/api_key=, not both: a provider already "
                "knows its server and its key"
            )
        if provider is not None and provider_options:
            raise ConfigError(
                "pass either provider= or provider_options=, not both: provider_options= "
                "configure the provider the Agent makes from the model string, so set them "
                "on your own provider instead"
            )
        if parallel_tool_calls is not None and not isinstance(parallel_tool_calls, bool):
            raise ConfigError(
                f"parallel_tool_calls must be True, False or None, not {parallel_tool_calls!r}"
            )
        for name, flag in (
            ("reset_tool_choice", reset_tool_choice),
            ("sequential_side_effects", sequential_side_effects),
        ):
            if not isinstance(flag, bool):
                raise ConfigError(f"{name} must be True or False, not {flag!r}")
        if reasoning_effort is not None and reasoning_effort not in _EFFORTS:
            raise ConfigError(
                f"reasoning_effort must be one of {', '.join(map(repr, _EFFORTS))}, or None; "
                f"got {reasoning_effort!r}"
            )
        if output_type is not None and not (
            isinstance(output_type, type) and issubclass(output_type, BaseModel)
        ):
            raise ConfigError(
                f"output_type must be a pydantic model class (a BaseModel subclass), "
                f"not {output_type!r}"
            )
        if guard is not None and not isinstance(guard, TaintGate):
            raise ConfigError(f"guard must be a TaintGate or None, not {guard!r}")
        try:
            limits = RunLimits(
                max_turns=max_turns,
                budget_usd=budget_usd,
                loop_limit=loop_limit,
                max_context_tokens=_checked_count("max_context_tokens", max_context_tokens, 1),
            )
        except ValidationError as exc:
            raise ConfigError(
                f"max_turns and loop_limit must be whole numbers, budget_usd a number: {exc}"
            ) from None
        self.model = model
        self.system = clean_text(system) if system is not None else None
        self.toolbox = tools if isinstance(tools, Toolbox) else Toolbox(tools)
        self.guard = guard
        if guard is not None:
            guard.check_names(self.toolbox)
            if guard.mark_untrusted:
                self.system = add_note(self.system)
        self.tool_choice = _checked_tool_choice(tool_choice, self.toolbox)
        self.offload_over_chars = _checked_count(
            "offload_over_chars", offload_over_chars, OFFLOAD_LEAST
        )
        if self.offload_over_chars is not None and READ_RESULT in self.toolbox:
            raise ConfigError(
                f"a tool is named {READ_RESULT!r}, the name of the tool the agent adds with "
                "offload_over_chars=: rename yours"
            )
        self._owns_provider = provider is None  # ADR 0007 H: close only what it made
        if provider is None:
            provider, self._wire_model = resolve(
                model, base_url=base_url, api_key=api_key, **dict(provider_options or {})
            )
        else:
            self._wire_model = model
        if on_delta is not None and not isinstance(provider, StreamingProvider):
            raise ConfigError(
                f"on_delta= needs a provider that can stream (a StreamingProvider), and "
                f"{type(provider).__name__} has no stream() method"
            )
        self.provider = provider
        self._fallbacks = _fallbacks_of(provider)  # read once, so a run never meets a bad one
        self.max_turns = max_turns
        self.budget_usd = budget_usd
        self.loop_limit = loop_limit
        self.max_context_tokens = max_context_tokens
        self.limits = limits  # recorded in run_started; a resume can only tighten them
        self.prices: Mapping[str, Price] = MappingProxyType(dict(prices or {}))
        self.approve = approve
        self.max_output_tokens = max_output_tokens
        self.temperature = temperature
        self.reset_tool_choice = reset_tool_choice
        self.parallel_tool_calls = parallel_tool_calls
        self.sequential_side_effects = sequential_side_effects
        self.output_type = output_type
        self.reasoning_effort = reasoning_effort
        self.metadata: Mapping[str, str] = MappingProxyType(_checked_metadata(metadata))
        self.journal: Journal = journal if journal is not None else MemoryJournal()
        if not isinstance(self.journal, LeasingJournal):
            _warn_once(
                ("no lease", type(self.journal).__qualname__),
                "journal %s has no lease(), so a run is kept from being driven twice at once "
                "only within this process (by its run id). Two processes over the same store "
                "could both drive one run: give the journal a lease() (see LeasingJournal).",
                type(self.journal).__qualname__,
            )
        self.hooks = tuple(hooks)
        self.on_event = on_event
        self.on_delta = on_delta
        self._schemas = self.toolbox.schemas()
        if self.offload_over_chars is not None:  # from the first call on: the list never changes
            offered = (*self._schemas, READ_RESULT_SCHEMA)
            self._schemas = tuple(sorted(offered, key=lambda schema: schema.name))
        self._response_format = response_format_for(output_type) if output_type else None
        self.fingerprint = fingerprint(
            model=model,
            system=self.system,
            tools=self._schemas,
            rules=self._rules(),
            policies={} if guard is None else {"guard": guard.fingerprint_payload()},
            request={
                "tool_choice": self.tool_choice,
                "parallel_tool_calls": parallel_tool_calls,
                "response_format": self._response_format,
            },
        )
        self._check_fallbacks()
        self._check_budget()
        self._check_agent_journals()
        self._check_cache_prices()
        self._frozen = True

    def __setattr__(self, name: str, value: object) -> None:
        if getattr(self, "_frozen", False):
            raise AttributeError(
                f"cannot set {name!r}: an Agent's settings are fixed once it is made, because "
                "every run is continued with the settings it started with. Make a new Agent."
            )
        object.__setattr__(self, name, value)

    def _rules(self) -> dict[str, dict[str, bool]]:
        rules: dict[str, dict[str, bool]] = {}
        for schema in self._schemas:
            tool = ReadResult({}) if schema is READ_RESULT_SCHEMA else self.toolbox.get(schema.name)
            assert tool is not None  # every other schema comes from the toolbox
            rules[schema.name] = {
                "requires_approval": tool.requires_approval,
                "side_effect": tool.side_effect,
                "idempotent": tool.idempotent,
            }
        return rules

    def _agent_tools(self) -> list[AgentTool]:
        """The tools that run another agent (``as_tool``)."""
        tools = (self.toolbox.get(schema.name) for schema in self.toolbox.schemas())
        return [tool for tool in tools if isinstance(tool, AgentTool)]

    def _check_agent_journals(self) -> None:
        """An agent run as a tool whose log dies with the process would start its work again
        after a crash, side effects included, while this agent's log lives on."""
        if isinstance(self.journal, MemoryJournal):
            return
        for tool in self._agent_tools():
            if isinstance(tool.agent.journal, MemoryJournal):
                raise ConfigError(
                    f"the agent behind the tool {tool.name!r} keeps its runs in memory, and this "
                    "agent does not: after a crash, a call would start that agent's work again "
                    "from the beginning, its side effects too. Make both with the same journal=."
                )

    def _check_budget(self, *, given: bool = False) -> None:
        """A budget that can never be measured fails here, not after the first paid reply;
        one that cannot bound a lost call gets a warning (ADR 0007 A). ``given``: a run of this
        agent gets a budget from the agent it is a tool of, so the same holds for it."""
        if self.budget_usd is None and not given:
            return
        for tool in self._agent_tools():
            tool.agent._check_budget(given=True)
        price = self._price(self._wire_model)
        reports_cost = getattr(self.provider, "reports_cost", None)
        if price is None and reports_cost is False:
            raise ConfigError(
                f"budget_usd is set, but there is no price for model {self.model!r} and its "
                "provider reports no cost, so no call's cost could ever be known: the run would "
                f"stop with error after its first paid reply. Pass prices={{{self.model!r}: "
                "Price(input=..., output=...)}, in USD per million tokens."
            )
        if price is None:
            _warn_once(
                ("no price", self.model),
                "budget_usd is set, but prices= has no price for model %r. %sA call whose "
                "reply is lost (a crash, a timeout) cannot be bounded either: its cost is "
                "unknown, and the run then stops with error.",
                self.model,
                ""
                if reports_cost is True
                else "Unless its provider reports each reply's cost, a run stops with error "
                "after its first reply. ",
            )
        elif self.max_output_tokens is None:
            _warn_once(
                ("no max_output_tokens", self.model),
                "budget_usd is set for model %r, but max_output_tokens is not, so a model "
                "call's worst case cannot be reserved before it is sent: a call whose reply is "
                "lost (a crash, a timeout) makes the run's cost unknown, and the run then stops "
                "with error. Set max_output_tokens= to bound each call.",
                self.model,
            )
        elif self._serving_prices() is None:
            _warn_once(
                ("no fallback price", self.model),
                "budget_usd is set for model %r, and its provider may run a fallback model "
                "(fallbacks=%r) that prices= has no price for. A reply it serves, or a call "
                "whose reply is lost, then has an unknown cost, and the run stops with error. "
                "Add a price for every model the provider may fall back to.",
                self.model,
                self._fallbacks,
            )

    def _check_fallbacks(self) -> None:
        """Say so when the provider has a ``fallbacks`` the agent cannot read. It is the
        provider's own name for something, or a mistake, and nobody can tell which: the runs
        work as they would without it, and only a reservation could be too small. The value
        is not shown: it may hold a client or a key."""
        if self._fallbacks is not None or not self.prices:  # read only to reserve money
            return
        name = type(self.provider).__qualname__
        _warn_once(
            ("unreadable fallbacks", name),
            "%s.fallbacks is neither None, 'default' nor a list of model names, so the agent "
            "does not use it: each call is reserved at the price of model %r alone. If the "
            "server may run other models in the same call, a lost call can cost more than was "
            "reserved for it: give their names, and a price for each in prices=.",
            name,
            self.model,
        )

    def _check_cache_prices(self) -> None:
        """A cache-write price at the other lifetime's rate miscounts every write: Anthropic
        charges 1.25x input for a 5-minute entry and 2x for a 1-hour one (cost.md G6)."""
        ttl = getattr(self.provider, "cache_ttl", None)
        if not isinstance(ttl, str) or ttl not in _CACHE_WRITE_RATES:
            return
        rate = _CACHE_WRITE_RATES[ttl]
        for name, price in self.prices.items():
            if price.cache_write is None or price.input <= 0:
                continue
            ratio = price.cache_write / price.input
            for other, other_rate in _CACHE_WRITE_RATES.items():
                if other != ttl and math.isclose(ratio, other_rate, rel_tol=0.01):
                    _warn_once(
                        ("cache write price", name, ttl),
                        "the provider keeps cache entries for %s, but prices= gives model %r "
                        "the %s cache-write rate (%gx input), so every cache write is priced "
                        "wrong: a %s write costs %gx input, cache_write=%g.",
                        ttl,
                        name,
                        other,
                        other_rate,
                        ttl,
                        rate,
                        price.input * rate,
                    )

    # ---- public API -------------------------------------------------------------------

    def run(
        self,
        input: RunInput | None = None,
        *,
        run_id: str | None = None,
        approvals: Mapping[str, bool] | None = None,
        outcomes: Mapping[str, str] | None = None,
    ) -> RunResult:
        """Blocking version of ``arun``, for scripts. Inside a running event loop (Jupyter,
        FastAPI, an async test) use ``await agent.arun(...)`` instead.

        Each call runs on a new event loop and closes the provider the Agent made (its
        connections belong to that loop). A provider passed with ``provider=`` is left
        open, as always; to close it too, drive the agent with ``arun`` from your own
        ``asyncio.run`` and close the provider there."""
        _no_running_loop("run")
        return asyncio.run(
            self._run_and_close(input, run_id=run_id, approvals=approvals, outcomes=outcomes)
        )

    async def _run_and_close(
        self,
        input: RunInput | None,
        *,
        run_id: str | None,
        approvals: Mapping[str, bool] | None,
        outcomes: Mapping[str, str] | None,
    ) -> RunResult:
        try:
            return await self.arun(input, run_id=run_id, approvals=approvals, outcomes=outcomes)
        finally:
            await self._close_all()  # an HTTP client belongs to this event loop, which ends here

    async def _close_all(self) -> None:
        """``aclose``, for the agents its tools run as well."""
        for tool in self._agent_tools():
            await tool.agent._close_all()
        await self.aclose()

    async def arun(
        self,
        input: RunInput | None = None,
        *,
        run_id: str | None = None,
        approvals: Mapping[str, bool] | None = None,
        outcomes: Mapping[str, str] | None = None,
        cancel: asyncio.Event | None = None,
        parent: ToolContext | None = None,
    ) -> RunResult:
        """Start a run, or continue one.

        * New ``run_id`` (or none): starts a run on ``input``. Text in it that a stranger wrote
          (an email, a ticket) belongs in a ``guard.Outside``, alone or in a list with your own
          text: the taint gate would otherwise take it for something the user typed.
        * Existing ``run_id``: continues from its log. Finished runs return their result
          without calling the model or any tool.
        * ``approvals={call_id: True/False}`` continues a run paused with
          ``stop_reason="needs_approval"``.
        * ``outcomes={call_id: "what happened"}`` continues a run paused with
          ``stop_reason="outcome_unknown"``: check the outside system, then say what the
          call did. The text is what the model reads as that call's result. Sending the
          same report again is a harmless repeat; a different one raises. A call whose
          thread is still running in this process (a sync tool past its timeout) takes no
          report until it ends, and then its own outcome is recorded instead. The same goes for
          a call to an agent (``as_tool``) whose run is open: go on with that run, or cancel it.
        * ``cancel``: set the event to stop the run cleanly before its next step, or before
          the next call of a reply starts (the first one too, when a ``before_tool`` hook was
          still being asked): a call that is running ends and keeps its result, and those
          that wait their turn never start (``stop_reason="cancelled"``). With
          ``sequential_side_effects=False`` the calls of a reply start together, so few are
          left to stop. A call cut off with an unknown outcome comes first:
          the run writes that a cancel is waiting, pauses for a person, and once every such
          call has a result it ends with ``cancelled`` without being cancelled again.
          Cancelling the task instead (``task.cancel()``) stops at the next await and
          leaves the log open, like a crash: the run can be continued. A journal write in
          flight is let finish first, however slow the disk, so the log and the run agree.
        * ``parent``: the ``ToolContext`` of the tool call that starts this run, when a tool of
          another agent does. ``as_tool`` makes such a tool, and does the rest too. The run's
          log then names that run and call; its budget is the smaller of this agent's own and
          what the other run has left (``ValueError`` when that is nothing); its ``input``
          counts as outside text if the other model had read any; and without a ``run_id`` it
          gets the call's idempotency key, so the call can run again and find it.

        ``stop_reason="provider_unavailable"``: the provider still failed after its own
        retries, in a way that may pass (an outage, a rate limit). The run is not finished
        (``result.finished`` is False): call ``arun(run_id=...)`` again later, with backoff,
        and it calls the model again. After ``MODEL_ATTEMPTS`` requests for one turn without
        a reply, the run ends with ``error``.

        With a ``run_id`` and no ``input``, the log is read before the lease is taken: a run
        that does not exist raises ``ValueError`` and leaves nothing behind (a lease can
        create a lock file), and a finished run is answered from its log without a lease.

        Each event is appended at the next ``seq`` and the run's state moves on only once
        the journal has stored it. After a write fails, this call writes nothing more: the
        journal may or may not hold the record, so only a new ``arun``, which reads the log
        again, carries on. An event that cannot follow the log (a meshloop bug) raises
        ``LogError`` before it is written, so the log can still be read and continued.

        Raises ``RunBusyError`` if another caller is driving this run right now, and
        ``ValueError`` for a ``run_id`` that UTF-8 cannot encode.
        """
        run_id = run_id or (parent.idempotency_key if parent is not None else uuid.uuid4().hex)
        if not _encodable(run_id):
            raise ValueError(
                f"run_id {run_id!r} holds text that UTF-8 cannot encode (a lone surrogate), "
                "so no log could store it"
            )
        if input is None:  # read first: a load creates nothing (JOURNAL-M1)
            records = await self.journal.load(run_id)
            if not records or _fold(records, run_id).finished is not None:
                done = _Run(self, run_id, records)
                await done.check(None, approvals or {}, outcomes or {})  # writes nothing
                return done.result()
        async with self._lease(run_id), contextlib.AsyncExitStack() as on_leaving:
            run = await _Run.open(self, run_id)
            on_leaving.callback(run.name_unstored_costs)
            await run.begin(input, approvals or {}, outcomes or {}, parent)
            while run.state.finished is None:
                await self._store_late_costs(run)  # first: the decision counts them
                before = len(run.state.events)
                cancelled = _is_set(cancel)
                action = self._decide(run.state, cancelled=cancelled)
                match action:
                    case Finish():
                        await run.finish(action)
                    case AskApproval():
                        if not await self._ask_approval(run, action):
                            return run.result()
                    case AwaitOutcome():
                        if await self._await_outcome(run, action):
                            return run.result()
                    case FinishStored():
                        await self._finish_stored(run, action)
                    case RunTools():
                        await self._run_tools(run, action, cancel)
                        # Its agents wait: so does it, once a person was asked about any other
                        # call that was cut off. A cancel that came meanwhile is read first.
                        waits = run.state.child_waits and not self._waiting_on_person(run.state)
                        if waits and not _is_set(cancel):
                            return run.result()
                    case CallModel():
                        await self._call_model(run)
                        if _outage(run.state):  # stays open: a later arun asks again
                            return run.result()
                # Every step must add to the log, except one that a cancel stopped before
                # anything started: that cancel is new, and the next decision reads it.
                if len(run.state.events) == before and (cancelled or not _is_set(cancel)):
                    await run.finish(
                        Finish(
                            StopReason.ERROR,
                            error=f"internal error: {type(action).__name__} recorded nothing. "
                            "This is a meshloop bug; please report it with the run's log.",
                        )
                    )
            return run.result()

    def get(self, run_id: str) -> RunResult | None:
        """Blocking version of ``aget``."""
        _no_running_loop("get")
        return asyncio.run(self.aget(run_id))

    async def aget(self, run_id: str) -> RunResult | None:
        """Read a run without driving it: no lease, no writes, no model or tool calls.

        Safe on a run that another caller is driving right now. None if there is no such run.
        """
        records = await self.journal.load(run_id)
        if not records:
            return None
        return _run_result(self, run_id, _fold(records, run_id))

    async def aclose(self) -> None:
        """Close the provider, if this Agent made it (no ``provider=``). A provider passed
        in may serve other agents, even mid-call, so it is left open: close it yourself."""
        if not self._owns_provider:
            return
        close = getattr(self.provider, "aclose", None)
        if close is not None:
            await close()

    async def __aenter__(self) -> Agent:
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.aclose()

    def as_tool(
        self,
        name: str,
        description: str,
        *,
        requires_approval: bool = False,
        max_output_chars: int = DEFAULT_MAX_OUTPUT_CHARS,
    ) -> Tool:
        """This agent as a tool of another one. The model gives it a task (``input``), and the
        call's result is the answer::

            billing = Agent(model, tools=[pay], journal=journal)
            Agent(model, tools=[billing.as_tool("billing", "Pays bills.")], journal=journal)

        Each call is a run of this agent, with its own log. Its id is the call's idempotency
        key, so a call that runs again, after a crash or a pause, goes on with its run and never
        starts a second one. Give both agents the same durable journal.

        * **Money.** What the run costs counts in the other run's cost and budget, however it
          ends, and its budget is the smaller of this agent's own and what the other run has left
          (an equal share of it, when several agents run side by side).
        * **A run that waits** (for an approval, for a person to say what a cut-off call did,
          or for its provider) pauses the other run with the same ``stop_reason``.
          ``RunResult.waiting_children`` names it: continue it with this agent, then the other
          run.
        * **A run that ends without an answer** (its budget, an error, a refusal) is an error
          result, which says what the run had already done. When that changed the outside world,
          another call of this tool in the same run needs a person's decision, since the model
          may ask for the same work again.
        * **A cancel** (``arun(cancel=)``) reaches this agent's run, and ends both.
        * **An exception from the run** (``RunBusyError`` while somebody else drives it,
          ``StorageError``, ``ReplayError`` after a deploy that changed this agent) is raised
          by the other agent's ``arun``. Both runs stay open, and go on once its cause is gone.
        * **Outside text.** Once the other model has read any, the task it writes counts as
          outside text here, so this agent's ``TaintGate`` still asks.

        The tool is a side effect when a tool of this agent is one. Otherwise its calls can run
        side by side. It has no timeout of its own: this agent's limits bound a run.

        Args:
            name: the tool's name.
            description: what the other model reads to decide when to use it.
            requires_approval: a person decides before each hand-over.
            max_output_chars: a longer answer is cut.
        """
        return AgentTool(
            self,
            name=name,
            description=description,
            requires_approval=requires_approval,
            max_output_chars=max_output_chars,
        )

    def _lease(self, run_id: str) -> AbstractAsyncContextManager[None]:
        if isinstance(self.journal, LeasingJournal):
            return self.journal.lease(run_id)
        return _local_lease(self.journal, run_id)

    # ---- the decision (pure) ----------------------------------------------------------

    def _limits(self, state: RunState) -> RunLimits:
        """The limits the run is driven under: the stricter of those its log recorded when it
        started and this Agent's own (ADR 0007 B). A log written before limits were recorded
        has none, so this Agent's apply."""
        logged = state.started.limits if state.started is not None else RunLimits()
        return logged.stricter(self.limits)

    def _decide(self, state: RunState, *, cancelled: bool) -> Action:
        return self._decide_step(state, cancelled=cancelled)[1]

    def _decide_step(self, state: RunState, *, cancelled: bool) -> tuple[_DecisionStep, Action]:
        """What happens next, and the step of ``_DECISION_ORDER`` that decided it. Pure: it
        reads only the state and the Agent's settings."""
        limits = self._limits(state)
        turn = state.last_turn
        if turn is not None:
            declined = _declined(turn)
            if declined is not None:  # never act on a reply that was declined or filtered
                return "refused", declined
            if not turn.calls:  # a final answer, kept even when its cost is unknown
                return "final", self._final(turn)
        failure = state.model_failure
        if failure is not None and not failure.retryable:
            return "model_failed", Finish(StopReason.ERROR, error=_failure_text(failure))
        stored = state.unfinished_outputs()
        if stored:
            return "finish_stored", FinishStored(stored)
        # A cancel asked for before is in the log (cancel_requested): it holds whoever
        # continues the run, with or without the event.
        stop = self._stop(state, limits, cancelled=cancelled or state.cancel_requested)
        if turn is not None:
            # A call that was cut off comes before every stop: ending the run would bury a
            # side effect nobody has checked. With a stop waiting, a call that could run
            # again does not either: a person says what it did, then the run stops.
            stuck = state.cut_off_calls() if stop is not None else self._waiting_on_person(state)
            if stuck:
                return "cut_off", AwaitOutcome(
                    turn.number,
                    stuck,
                    cancel=cancelled and not state.cancel_requested,
                    stopping=_STOPPING[stop[1].reason] if stop is not None else None,
                )
        if stop is not None:
            return stop
        if turn is not None and turn.pending:
            if limits.loop_limit is not None:
                for call in turn.pending:
                    count = state.repeats(call, limits.loop_limit)
                    if count is not None:
                        return "loop", Finish(
                            StopReason.LOOP_DETECTED,
                            error=f"the model asked for {call.name} with the same arguments "
                            f"{count} times, and its result stopped changing",
                        )
            # A call the log says was sent for approval still needs it, whatever the tool's
            # flag says now; the fingerprint also refuses a resume after the flags changed.
            repeated = self._repeated_side_effects(turn)
            cut = _cut_by_limit(state)  # never runs, so nobody is asked about it
            undecided = tuple(
                c
                for c in turn.pending
                if c.id != cut
                and c.id not in state.decisions
                and (
                    self._needs_approval(c)
                    or c.id in state.requested
                    or c.id in repeated
                    or self._after_half_done(state, c, turn)
                    or self._tainted(state, c)
                )
            )
            if undecided:
                return "approval", AskApproval(turn.number, undecided)
            return "run_tools", RunTools(turn.number, turn.pending)
        if limits.max_turns is not None and len(state.turns) >= limits.max_turns:
            used = f"used all {limits.max_turns} model calls"
            return "max_turns", Finish(StopReason.MAX_TURNS, error=used)
        if state.unanswered_requests >= MODEL_ATTEMPTS:  # the breaker (ADR 0007 A)
            return "breaker", Finish(StopReason.ERROR, error=_breaker_note(state))
        full = self._context_full(state, limits)
        if full is not None:
            return "context_full", full
        return "call_model", CallModel()

    def _stop(
        self, state: RunState, limits: RunLimits, *, cancelled: bool
    ) -> tuple[_DecisionStep, Finish] | None:
        """How the run must end now, before any other step, and the step that says so, or
        None: a budget whose spend can no longer be told, a cancel, a budget spent (ADR 0007
        decision order, 5 to 7).

        ``_decide`` ends the run with it only once no call is cut off: it pauses for those
        first (CORE-5), and the pause names them. So the reason never has a cut-off call to
        mention."""
        if limits.budget_usd is not None and not state.cost_known:
            return "cost_unknown", Finish(StopReason.ERROR, error=self._unknown_cost(state))
        if cancelled:
            return "cancelled", Finish(StopReason.CANCELLED)
        if limits.budget_usd is not None and state.cost_usd >= limits.budget_usd:
            spent = f"spent ${state.cost_usd:.6f} of the ${limits.budget_usd:g} budget"
            return "budget", Finish(StopReason.BUDGET, error=spent)
        return None

    def _context_full(self, state: RunState, limits: RunLimits) -> Finish | None:
        """How a run ends whose next request is, or could be, too long, or None: found here,
        so it is never sent (ADR 0009). A reply that filled the model's own window ends the
        run too: the next request holds all of that reply, and more."""
        if state.last_turn is not None and state.last_turn.response.finish_reason == _WINDOW:
            return Finish(StopReason.CONTEXT_FULL, error=_window_note("the next request"))
        if limits.max_context_tokens is None:
            return None
        most = self._size(state, self._request(state)).most
        if most <= limits.max_context_tokens:
            return None
        return Finish(
            StopReason.CONTEXT_FULL,
            error=f"the next request could hold up to {most:,} tokens, which is over "
            f"max_context_tokens={limits.max_context_tokens:,}, so it was not sent",
        )

    def _unknown_cost(self, state: RunState) -> str:
        if any(t.response.cost_usd is None for t in state.turns):
            why = "the provider reported none for a reply and there is no price for it"
        elif state.tool_cost_unknown:
            return (
                "budget_usd is set, but the run's cost is unknown: a tool reported that it, or a "
                "run it started, spent an amount it does not know"
            )
        else:
            why = (
                "a call got no reply in the log (a crash or a failed call), and its worst "
                "case could not be bounded: there is no price for the model, or no "
                "max_output_tokens"
            )
        return (
            f"budget_usd is set, but the cost of a call to {self.model!r} is unknown: {why}. "
            "Pass prices={...} and max_output_tokens=."
        )

    def _waiting_on_person(self, state: RunState) -> tuple[ToolCall, ...]:
        """Calls that were cut off and may not simply run again: only a person can say what
        they did. An idempotent tool runs again with the same key, a few times at most."""
        return tuple(
            c
            for c in state.cut_off_calls()
            if c.id not in state.child_waits  # its agent's log says what it did
            and (
                c.id in state.outcome_requests
                or not (self._idempotent(c) and state.attempts[c.id] < IDEMPOTENT_ATTEMPTS)
            )
        )

    def _after_half_done(self, state: RunState, call: ToolCall, turn: Turn) -> bool:
        """Whether an earlier turn's call to the same tool failed after it had changed the
        outside world. A model reads an error as "try again", so a person decides."""
        return state.half_done.get(call.name, turn.number) < turn.number

    def _repeated_side_effects(self, turn: Turn) -> set[str]:
        """Ids of the calls that repeat an earlier call of the same reply (same tool, same
        arguments, however they are written: see ``_copies``) to a tool that changes the
        outside world and is not idempotent. Four dice rolled at once simply run; each copy
        after the first of an identical email needs a person's OK, since one reply asking
        twice is more likely a glitch than a plan (CORE-8)."""
        firsts = first_copies(turn.calls, self.toolbox)
        return {
            c.id
            for c in turn.calls
            if c.id in firsts and firsts[c.id] is not c and not self._idempotent(c)
        }

    def _final(self, turn: Turn) -> Finish:
        message, finish_reason = turn.response.message, turn.response.finish_reason
        if finish_reason == "length":
            return Finish(
                StopReason.MAX_TOKENS,
                answer=message.content or None,
                error="the reply was cut off by the output-token limit",
            )
        if finish_reason == _WINDOW:
            return Finish(
                StopReason.CONTEXT_FULL,
                answer=message.content or None,
                error=_window_note("the rest of the reply"),
            )
        content = message.content or ""
        if not content.strip():
            return Finish(StopReason.ERROR, error="the model returned an empty reply")
        if self.output_type is not None:
            try:
                self.output_type.model_validate_json(content)
            except ValidationError as exc:
                return Finish(
                    StopReason.ERROR,
                    answer=content,
                    error=clean_text(
                        f"the answer does not match {self.output_type.__name__}: {exc}"
                    ),
                )
        return Finish(StopReason.ANSWER, answer=content)

    def _output(self, answer: str | None) -> Any:
        """The answer parsed into ``output_type``, again: the log keeps only its text. None
        without an output type, or when this Agent's type does not take the answer (a run
        written by another Agent, read with ``aget``)."""
        if self.output_type is None or answer is None:
            return None
        try:
            return self.output_type.model_validate_json(answer)
        except ValidationError:
            return None

    def _needs_approval(self, call: ToolCall) -> bool:
        tool = self.toolbox.get(call.name)
        return tool is not None and tool.requires_approval

    def _side_effect(self, call: ToolCall) -> bool:
        tool = self.toolbox.get(call.name)
        return tool is not None and tool.side_effect

    def _tainted(self, state: RunState, call: ToolCall) -> bool:
        """Whether the taint gate wants a person for ``call``. It reads only the turns before
        the call's own, so the answer is the same on a resume."""
        if self.guard is None:
            return False
        return bool(self.guard.check(state, call, self.toolbox.get(call.name)))

    def _idempotent(self, call: ToolCall) -> bool:
        tool = self.toolbox.get(call.name)
        return tool is not None and tool.idempotent

    # ---- the steps that touch the outside world ---------------------------------------

    def _request(self, state: RunState, *, last: bool = False) -> ModelRequest:
        """The run's next model call, built from its log; ``last``: the call the last reply
        answered, built again."""
        messages = state.messages_before_last_turn() if last else state.messages()
        replies = state.turns[:-1] if last else state.turns
        if self.guard is not None:  # in the request only: the log keeps each result as it was
            outside = state.started.outside if state.started is not None else ()
            messages = self.guard.mark_messages(messages, outside=outside)
        return build_request(
            model=self._wire_model,
            system=self.system,
            tools=self._schemas,
            messages=messages,
            max_output_tokens=self.max_output_tokens,
            temperature=self.temperature,
            tool_choice=self._tool_choice_after(state, replies),
            parallel_tool_calls=self.parallel_tool_calls,
            response_format=self._response_format,
            reasoning_effort=self.reasoning_effort,
            metadata=self.metadata,
        )

    def _forces_a_call(self) -> bool:
        return self.tool_choice == "required" or isinstance(self.tool_choice, NamedToolChoice)

    def _tool_choice_after(self, state: RunState, replies: Iterable[Turn]) -> ToolChoice | None:
        """The tool choice of the call that follows ``replies``. A forced one has done its
        work once a reply called a tool: sent again, it would keep the model from ever
        answering (HN6). Whether it is let go is the run's own rule, from its log."""
        resets = state.started is not None and state.started.reset_tool_choice
        if resets and self._forces_a_call() and any(turn.calls for turn in replies):
            return "auto"
        return self.tool_choice

    async def _call_model(self, run: _Run) -> None:
        state = run.state
        turn = len(state.turns) + 1
        request = self._request(state)
        rendered = render(request)
        sent_prefix = prefix_hash(request)  # before sending: what was sent, as built
        # Write it down, then act (ADR 0007 A). Once this is stored the call counts as spent,
        # at its worst case, until its reply replaces that. If the write fails, nothing is sent.
        await run.append(
            ModelRequested(
                turn=turn,
                reserved_usd=self._reservation(state, request),
                attempt_id=uuid.uuid4().hex,
            )
        )
        started = time.perf_counter()
        try:
            response = await self._send(run.run_id, turn, request)
        except ProviderError as exc:
            await run.append(_failed(turn, exc))
            return
        last = state.last_turn
        usage = _plausible(response.usage)
        await run.append(
            ModelResponded(
                turn=turn,
                message=_unique_call_ids(_clean_message(response.message), state, turn),
                usage=usage,
                cost_usd=self._cost(response, usage),
                finish_reason=_clean_or_none(response.finish_reason),
                model=_clean_or_none(response.model),
                latency_ms=(time.perf_counter() - started) * 1000,
                prefix_hash=sent_prefix,
                # On resume, previous_render was rebuilt from today's agent, so it cannot see
                # a change in how the system prompt or tools are written (a schema's keys in
                # another order): the logged hash of what the last call really sent can.
                cache_safe=is_cache_safe(run.previous_render, rendered)
                and (last is None or last.response.prefix_hash == sent_prefix),
                lost_attempts=min(response.lost_attempts, _MAX_COUNT),
            )
        )
        run.previous_render = rendered

    async def _send(self, run_id: str, turn: int, request: ModelRequest) -> ModelResponse:
        """The provider's reply: from ``complete``, or with ``on_delta`` from ``stream``,
        each piece handed to the callback as it arrives (ADR 0007 G). Deltas are never
        stored. The stream is closed on every way out, so its connection is released."""
        on_delta = self.on_delta
        if on_delta is None:
            return await self.provider.complete(request)
        provider = self.provider
        assert isinstance(provider, StreamingProvider)  # checked when the Agent was made
        stream = provider.stream(request)
        show = True
        try:
            async for item in stream:
                if isinstance(item, ModelResponse):
                    return item
                if not show:
                    continue
                try:
                    await _maybe_await(on_delta(run_id, turn, item))
                except Exception as exc:
                    show = False  # a display bug must not throw away a reply that was paid for
                    _log_failure(
                        logging.WARNING,
                        "on_delta raised for run %r, turn %d; the rest of this reply is not "
                        "shown, and the reply itself is kept: %s",
                        run_id,
                        turn,
                        exc=exc,
                        log=logger,
                    )
        finally:
            close = getattr(stream, "aclose", None)
            if close is not None:
                await close()
        raise TypeError(
            f"{type(provider).__name__}.stream() ended without a ModelResponse; a stream must "
            "end with the whole reply (see StreamingProvider)"
        )

    def _reservation(self, state: RunState, request: ModelRequest) -> float | None:
        """The most this call can cost (ADR 0007 A, ADR 0009), or None when that cannot be
        bounded: no ``max_output_tokens``, or no price for a model that may serve the call.

        With server-side fallbacks on, one call can bill several models (C-7). A model that
        declines part way through its reply is billed for its prompt and for what it wrote;
        the next one is billed for the prompt, that text and its own reply. So each model's
        worst case counts, one after the other, not only the dearest one's."""
        most_out = request.max_output_tokens
        serving = self._serving_prices()
        if most_out is None or serving is None:
            return None
        tokens_in = self._reserved_input(state, request, may_fall_back=len(serving) > 1)
        reserved = 0.0
        for before, prices in enumerate(serving):
            read = tokens_in + before * most_out
            reserved += max(price.ceiling(read, most_out) for price in prices)
        return reserved if math.isfinite(reserved) else None

    def _reserved_input(
        self, state: RunState, request: ModelRequest, *, may_fall_back: bool
    ) -> int:
        """The most prompt tokens ``request`` can hold (L-C16). When another model may read
        it, the last request's count bounds nothing, since tokenizers differ: every byte of
        the whole request then counts as a token."""
        size = estimate_tokens(request) if may_fall_back else self._size(state, request)
        return size.most

    def _size(self, state: RunState, request: ModelRequest) -> TokenEstimate:
        """How many tokens ``request``, the next call of this run, can hold: what the
        provider counted for the last one, when this one continues it, and what is new. When
        another model answered the last one, or nothing continues, the whole request is
        estimated from its bytes.

        A forced tool choice that has just become "auto" changes the settings, not the
        conversation. The few tokens a server adds for one or the other are within the
        margin, so the request is measured as if the choice had stayed."""
        last = state.last_turn
        counted_by = last.response.model if last is not None else None
        if counted_by is not None and not _same_model(counted_by, self._wire_model):
            return estimate_tokens(request)
        sent = self._tool_choice_after(state, state.turns[:-1])
        request = request.model_copy(update={"tool_choice": sent})
        previous, usage = _last_call(state, request)
        if usage is not None and usage.input_tokens == 0:  # no prompt is empty: not a count
            usage = None
        return estimate_tokens(request, previous=previous, usage=usage)

    def _serving_prices(self) -> list[list[Price]] | None:
        """The prices of the models one call may bill, in the order they would run: the
        model it is sent to, then each server-side fallback the provider turned on
        (``provider.fallbacks``). An entry with several prices is one model, not known
        which: ``"default"`` lets the API pick, so it can be any other model in ``prices=``.
        None when one of them has no price."""
        price = self._price(self._wire_model)
        if price is None:
            return None
        serving = [[price]]
        fallbacks = self._fallbacks
        if fallbacks == "default":
            own = (self.model, self._wire_model)
            others = [other for name, other in self.prices.items() if name not in own]
            if not others:
                return None
            serving.append(others)
            return serving
        for name in fallbacks or ():  # None: not readable, see _check_fallbacks
            fallback = self._price(name)
            if fallback is None:
                return None
            serving.append([fallback])
        return serving

    def _cost(self, response: ModelResponse, usage: Usage | None) -> float | None:
        """The call's cost: what the provider reported, else priced from its tokens. A
        reported cost that is not a finite, non-negative number counts as unknown, and so
        does a reply without usable token counts (``usage`` None): pricing it would make it
        look free. A call that several models served is priced part by part, each at its
        own model's price. A price known to be low for the call gets a warning (L-K2a)."""
        reported = response.cost_usd
        if reported is not None:
            return reported if math.isfinite(reported) and reported >= 0 else None
        if usage is None:
            return None
        parts = self._priced_parts(response, usage)
        if parts is None:
            return None
        total = 0.0
        for model, part_usage, price in parts:
            cost = price.cost(part_usage)
            if cost is None:
                return None
            _check_price_tier(model, part_usage, price)
            total += cost
        return total if math.isfinite(total) else None

    def _priced_parts(
        self, response: ModelResponse, usage: Usage
    ) -> list[tuple[str, Usage, Price]] | None:
        """Each part of a call with the model that served it and the price it is charged
        at, or None when a part has no price. A call that several models served (a
        server-side fallback) has one part per model. Otherwise the whole call is one part,
        priced under the first name prices= knows: the model that answered, the wire model,
        the agent's own model string."""
        if response.usage_by_model:  # the parts add up to usage, so each one is plausible
            parts = []
            for part in response.usage_by_model:
                price = self._price(part.model)
                if price is None:
                    return None
                parts.append((part.model, part.usage, price))
            return parts
        names = (response.model, self._wire_model, self.model)
        name = next((n for n in names if n is not None and n in self.prices), None)
        if name is None:
            return None
        self._check_answering_price(response.model, name)
        return [(response.model or name, usage, self.prices[name])]

    def _check_answering_price(self, answered: str | None, priced_as: str) -> None:
        """Another model answered (a router, a gateway's fallback) and prices= has no price
        for it, so the call is priced at ``priced_as``'s price, which can be far off: Opus
        answering for Haiku is 40 times Haiku's input price (cost.md C-6). The price stays
        the lookup's, since a renamed model must keep working; this says so, once per pair
        of models. A dated name of the model that was sent is the same model."""
        if answered is None or answered == priced_as:
            return
        if any(_same_model(answered, sent) for sent in (self._wire_model, self.model)):
            return
        _warn_once(
            ("unpriced answering model", self._wire_model, answered),
            "model %r answered a call sent to %r, and prices= has no price for it, so the "
            "call is priced at %r's price, which may be far from what it cost. Add a price for "
            "%r, or use a provider that reports each reply's cost.",
            answered,
            self._wire_model,
            priced_as,
            answered,
        )

    def _price(self, model: str) -> Price | None:
        """The price for a model a provider named; the agent's own model may be priced
        under the name the agent was given (``"openai/gpt-5"``) or the one sent."""
        names = (model, self.model) if model == self._wire_model else (model,)
        return next((self.prices[name] for name in names if name in self.prices), None)

    async def _ask_approval(self, run: _Run, action: AskApproval) -> bool:
        """Decide every call in ``action``. False means the run pauses for a person."""
        if self.approve is None:
            for call in action.calls:
                if call.id not in run.state.requested:
                    await run.append(ApprovalRequested(turn=action.turn, call=call))
            return False
        for call in action.calls:
            approved = await _maybe_await(self.approve(call, run.context(call, action.turn)))
            if not isinstance(approved, bool):
                raise TypeError(
                    f"approve() must return True or False, not {approved!r} "
                    f"(for call {call.id!r} to {call.name!r})"
                )
            await run.append(ApprovalDecided(call_id=call.id, approved=approved))
        return True

    async def _await_outcome(self, run: _Run, action: AwaitOutcome) -> bool:
        """Ask a person what each call in ``action`` did, once per call, so that anyone
        reading the log can tell this pause from a call that is still running. True: the
        run pauses.

        A cancel that is waiting is written first (``cancel_requested``), so the run ends
        with ``cancelled`` once these calls have results, whoever continues it. A call left
        running in this process (a sync tool past its timeout) is waited for, up to its
        timeout: if its thread ends, its own outcome becomes its result, and nobody needs
        asking (ADR 0007 I)."""
        if action.cancel and not run.state.cancel_requested:
            await run.append(CancelRequested())
        waiting = False
        for call in action.calls:
            asked = call.id in run.state.outcome_requests
            ctx = run.context(call, action.turn)
            child = self.toolbox.get(call.name)
            if isinstance(child, AgentTool) and run.state.cancel_requested:
                await child.stop(ctx)
            seen = await self._look(call, ctx)
            if seen is not None:
                if seen.waiting is None:  # its agent's run ended: nobody needs asking
                    await self._record(run, call, action.turn, seen, _of_last_start(run, ctx))
                    continue
                await self._write_costs(run, call, action.turn, seen)
            entry, ended = await self._left_running(call, ctx, wait=not asked)
            if entry is not None and ended is not None:
                if not ended.unknown:
                    await self._record(run, call, action.turn, ended, _of_last_start(run, ctx))
                    entry.forget()
                    continue
                entry.forget()  # its thread has ended, and how is still unknown
            waiting = True
            if not asked:
                note = self._why_asking(run.state, call, action, entry, ended)
                if isinstance(child, AgentTool):
                    note = _child_note(ctx, seen, note)
                await run.append(OutcomeRequested(turn=action.turn, call=call, note=note))
        return waiting

    def _why_asking(
        self,
        state: RunState,
        call: ToolCall,
        action: AwaitOutcome,
        entry: InFlight | None,
        ended: ToolOutcome | None,
    ) -> str | None:
        """What the person should know before checking (``outcome_requested.note``)."""
        if entry is not None and ended is None:
            return _STILL_RUNNING
        if ended is not None:  # the thread ended after its deadline, in a way that says nothing
            why = _redact_urls(ended.output)  # the note is stored, as a result would be
            return f"its thread ended after its timeout, still with an unknown outcome: {why}"
        if not self._idempotent(call):
            return None  # the usual case, which the pause itself explains
        starts = state.attempts[call.id]
        if starts >= IDEMPOTENT_ATTEMPTS:
            return f"started {starts} times and cut off each time; another try will not help"
        return action.stopping

    async def _run_tools(self, run: _Run, action: RunTools, cancel: asyncio.Event | None) -> None:
        turn = action.turn
        # 1. Everything that needs no tool comes first: denials, then every hook. No call
        #    is marked as started until all of it has passed, so a hook that raises leaves
        #    no call looking cut off.
        ready: list[ToolCall] = []
        skipped: list[ToolFinished] = []
        held: list[tuple[ToolCall, str]] = []
        cut = _cut_by_limit(run.state)
        for call in action.calls:
            if run.state.decisions.get(call.id) is False:
                skipped.append(_tool_result(turn, call, DENIED, "denied"))
                continue
            if call.id == cut:
                finish_reason = run.state.turns[turn - 1].response.finish_reason
                why = CUT_BY_WINDOW if finish_reason == _WINDOW else CUT_BY_LIMIT
                skipped.append(_tool_result(turn, call, why, "bad_arguments"))
                continue
            reason = await self._blocked(call, run.context(call, turn))
            if reason and call.id in run.state.started_calls:
                held.append((call, reason))
            elif reason:
                skipped.append(_tool_result(turn, call, f"Error (blocked): {reason}", "blocked"))
            else:
                ready.append(call)
        await self._store_late_costs(run)  # what the hooks spent
        if held:
            # A hook blocked a call that started before (CORE-1). Its first attempt may have
            # taken effect, so "blocked" would tell the model it did not: the run pauses for
            # a person instead, and runs nothing of this turn until then.
            for call, reason in held:
                note = (
                    f"a hook blocked running it again ({reason}); an earlier attempt may "
                    "have taken effect"
                )
                if isinstance(self.toolbox.get(call.name), AgentTool):
                    ctx = run.context(call, turn)
                    note = _child_note(ctx, await self._look(call, ctx), note)
                await run.append(OutcomeRequested(turn=turn, call=call, note=note))
            return
        for finished in skipped:
            await run.append(finished)

        # 2. Run the rest, one batch after another: side effects one at a time, read-only
        #    calls next to each other at the same time (HN5). A side effect is announced
        #    (ToolStarted) right before it runs, and each result is stored the moment it is
        #    ready, so a crash loses no finished result. An exception from an observer
        #    (after_tool, on_event) waits until every call has its result: raising it at
        #    once would cut the other calls off mid-flight (CORE-10).
        errors: list[Exception] = []

        waits: dict[str, WaitingChild] = {}  # by call id: agents that are not over
        unstarted: set[str] = set()  # those of them whose run is in no log

        async def run_one(call: ToolCall, side_by_side: int) -> None:
            tool = self.toolbox.get(call.name)
            shares = side_by_side if isinstance(tool, AgentTool) else 1
            ctx = run.context(call, turn, shares=shares, cancel=cancel)
            waited = call.id in run.state.child_waits  # it started, and is only asked again
            if isinstance(tool, AgentTool) and not await self._has_its_log(
                run, call, turn, tool, ctx, errors
            ):
                return
            if call.id in run.state.started_calls and not waited:
                # cut off, and run again: idempotent
                entry, ended = await self._left_running(call, ctx, wait=True)
                if entry is not None and ended is None:  # never two attempts at once
                    await run.append(
                        OutcomeRequested(turn=turn, call=call, note=_STILL_RUNNING),
                        hook_errors=errors,
                    )
                    return
                if entry is not None and ended is not None:
                    if not ended.unknown:  # the attempt left running ended: that is the result
                        await self._record(run, call, turn, ended, _of_last_start(run, ctx), errors)
                        entry.forget()
                        return
                    entry.forget()
                await self._back_off(run, call)
            if tool is not None and tool.side_effect and not waited:
                if _is_set(cancel):  # it came while this call waited to start (a back-off)
                    return
                await run.append(
                    ToolStarted(
                        turn=turn,
                        call_id=call.id,
                        name=call.name,
                        idempotency_key=ctx.idempotency_key,
                        # Random per start: two drivers that reach this call write different
                        # records, so the journal refuses the second before its tool runs.
                        attempt_id=uuid.uuid4().hex,
                    ),
                    hook_errors=errors,
                )
                run.started_here.add(call.id)
            outcome = await self._toolbox_for(call, run.state).run(call, ctx)
            if outcome.unknown:  # no result: the call stays open, and the next step decides
                await self._write_costs(run, call, turn, outcome, errors)
                if outcome.waiting is not None:
                    waits[call.id] = outcome.waiting.child
                    if not outcome.waiting.started:
                        unstarted.add(call.id)
                    if outcome.waiting.raised is not None:
                        errors.append(outcome.waiting.raised)
                return
            await self._record(run, call, turn, outcome, ctx, errors)

        results = run.state.turns[turn - 1].results

        async def run_in_order(group: list[ToolCall], side_by_side: int) -> None:
            for call in group:
                await run_one(call, side_by_side)
                if call.id not in results:
                    return  # cut off: no later copy starts under its key until it has a result

        ran: list[ToolCall] = []
        for batch in self._batches(ready):
            # Asked before the first batch too: the hooks may have taken long to answer.
            if _is_set(cancel):
                break  # these calls stay unstarted, and the next step ends the run
            agents = sum(isinstance(self.toolbox.get(c.name), AgentTool) for c in batch)
            try:
                async with asyncio.TaskGroup() as group:
                    for calls in run.key_groups(turn, batch):
                        group.create_task(run_in_order(calls, agents))
            except BaseExceptionGroup as group_error:
                # A write refused because an earlier one failed only follows that failure.
                failures = [e for e in group_error.exceptions if not isinstance(e, _RunUnusable)]
                failures = failures or list(group_error.exceptions)
                if len(failures) == 1:  # surface a single failure as itself, with its own cause
                    failure = failures[0]
                    raise failure from failure.__cause__
                raise
            ran += batch
            await self._store_late_costs(run, errors)
            if any(call.id not in results and self._side_effect(call) for call in batch):
                break  # nobody knows what it did: no later call of the reply acts on a guess
            if waits:
                break  # an agent is not over: no later call acts without its result
            if self._stop(run.state, self._limits(run.state), cancelled=False) is not None:
                break  # what these calls spent ends the run: the rest never start
        # A wait in the log says that the agent's run was there. If it never got that far, the
        # next arun is to start it, and not to ask a person where its log went (_has_its_log).
        begun = {call_id: child for call_id, child in waits.items() if call_id not in unstarted}
        await self._write_waits(run, turn, begun, errors)
        _raise_first(errors, run.run_id)

        # 3. To TaskGroup, a task that ends by cancelling itself (a tool that re-raises a
        #    CancelledError it caught) is cancelled, not failed, so it can end without a
        #    result. A read-only call would then run again at every step, forever: record
        #    it. A side effect stays open, and the next step treats it as cut off.
        for call in ran:
            if call.id not in results and call.id not in waits and not self._side_effect(call):
                await run.append(_tool_result(turn, call, CANCELLED_INSIDE, "exception"))

    async def _look(self, call: ToolCall, ctx: ToolContext) -> ToolOutcome | None:
        """How the run of another agent that ``call`` started stands (see ``AgentTool.look``).
        None for every other tool, and when there is no such run to read."""
        tool = self.toolbox.get(call.name)
        return await tool.look(ctx) if isinstance(tool, AgentTool) else None

    async def _child_has_ended(self, call: ToolCall, ctx: ToolContext) -> bool:
        """Whether ``call`` runs an agent whose run has ended, so that its log is the call's
        result and no report is needed. False when the call started no run.

        While that run is open nobody can report what the call did: the run may act a moment
        later, since a ``scan`` goes on with it once its parent has a result. So that is a
        ``ValueError``. If its log cannot be read, the error of reading it is raised.

        A tool of your own may have started a run under the call's key as well. What it makes of
        that run only it knows, so the report counts, and a WARNING says what is still open."""
        tool = self.toolbox.get(call.name)
        ours = isinstance(tool, AgentTool)
        child = ctx.idempotency_key
        records = await (tool.agent if isinstance(tool, AgentTool) else self).journal.load(child)
        ended = bool(records) and _fold(records, child).finished is not None
        if not records or ended:
            return ours and ended
        if not ours:
            logger.warning(
                "call %r of run %r has a report, but run %r, which it started, is still open and "
                "may yet act: continue or cancel that run",
                call.id,
                ctx.run_id,
                child,
            )
            return False
        raise ValueError(
            f"call {call.id!r} runs an agent, as run {child!r}, which is still open, so nobody can "
            "say yet what the call did. Go on with that run until it ends, or cancel it "
            "(arun(run_id=..., cancel=...) of its agent). Then continue this one: it reads how "
            "that run ended"
        )

    async def _has_its_log(
        self,
        run: _Run,
        call: ToolCall,
        turn: int,
        tool: AgentTool,
        ctx: ToolContext,
        errors: list[Exception],
    ) -> bool:
        """Whether ``call`` may run its agent. Not when this log says that the call's run was
        there, and the agent's journal no longer has it: started again, it would do all of its
        work twice, so a person is asked. (A call without side effects may simply start again.)"""
        known = ctx.idempotency_key in run.state.child_costs or call.id in run.state.child_waits
        if not known or not tool.side_effect:
            return True
        try:
            if await tool.started(ctx):
                return True
        except Exception as exc:  # its journal cannot be read: nothing runs until it can
            errors.append(exc)
            return False
        note = f"the log of the run it started, {ctx.idempotency_key}, is gone"
        await run.append(OutcomeRequested(turn=turn, call=call, note=note), hook_errors=errors)
        return False

    async def _write_costs(
        self,
        run: _Run,
        call: ToolCall,
        turn: int,
        outcome: ToolOutcome,
        errors: list[Exception] | None = None,
        *,
        all_but_last: bool = False,
    ) -> None:
        """Store what an attempt of ``call`` spent as records of their own: all of it for an
        attempt with no result, or all but the amount its result holds (``all_but_last``)."""
        costs: tuple[ToolCost, ...] = outcome.spent_before
        if not all_but_last and (outcome.cost_usd != 0.0 or outcome.child_run_id is not None):
            costs = (*costs, (outcome.cost_usd, outcome.child_run_id))
        await run.spend(turn, call.id, costs, errors)

    async def _store_late_costs(self, run: _Run, errors: list[Exception] | None = None) -> None:
        """Store what calls have reported beside their results: a thread that went on after its
        call timed out, a hook, a task that a tool left behind, a write that failed in an earlier
        ``arun``. What comes in meanwhile waits for the next step (``RunCosts.take_all``). With
        ``errors``, an exception from an observer is kept there instead of raised."""
        kept = errors if errors is not None else []
        for late in run.costs.take_all():
            await run.spend(late.turn, late.call_id, [(late.usd, late.child_run_id)], kept)
        if errors is None:
            _raise_first(kept, run.run_id)

    async def _write_waits(
        self, run: _Run, turn: int, waits: dict[str, WaitingChild], errors: list[Exception]
    ) -> None:
        """Store that the run waits for its agents, unless the log says exactly that already:
        whoever polls a waiting run must not fill its log."""
        before = run.state.child_waits
        now = {**before, **waits}
        if not waits or (
            now.keys() == before.keys()
            and all(_same_wait(now[call_id], before[call_id]) for call_id in now)
        ):
            return
        calls = run.state.turns[turn - 1].calls
        children = tuple(now[call.id] for call in calls if call.id in now)
        await run.append(ChildrenWaiting(turn=turn, children=children), hook_errors=errors)

    def _batches(self, calls: list[ToolCall]) -> list[list[ToolCall]]:
        """``calls`` as the batches they run in, one after another and in the order asked: a
        side effect alone, read-only calls next to each other together (HN5)."""
        if not self.sequential_side_effects:
            return [calls]
        batches: list[list[ToolCall]] = []
        together = False  # the last batch holds read-only calls, and takes another
        for call in calls:
            if self._side_effect(call):
                batches.append([call])
                together = False
            elif together:
                batches[-1].append(call)
            else:
                batches.append([call])
                together = True
        return batches

    async def _left_running(
        self, call: ToolCall, ctx: ToolContext, *, wait: bool
    ) -> tuple[InFlight | None, ToolOutcome | None]:
        """The attempt of ``call`` that outlived its deadline in this process, if there is
        one, and its outcome: waited for up to the tool's timeout (``wait``), or only looked
        at. The outcome is None while the attempt still runs (ADR 0007 I)."""
        entry = _in_flight_of(call, ctx)
        if entry is None:
            return None, None
        tool = self.toolbox.get(call.name)
        return entry, await entry.wait(tool.timeout_s if wait and tool is not None else 0)

    async def _back_off(self, run: _Run, call: ToolCall) -> None:
        """Wait before starting again a call this drive already started: the receiver may
        still be working on the last attempt, and would answer "key in use" (TOOLS-18)."""
        if call.id not in run.started_here:
            return  # cut off in another process, or before: time has passed since
        delay = min(_RETRY_MAX_S, _RETRY_FIRST_S * 2 ** (run.state.attempts[call.id] - 1))
        await _sleep(delay * (0.5 + random.random() / 2))

    async def _record(
        self,
        run: _Run,
        call: ToolCall,
        turn: int,
        outcome: ToolOutcome,
        ctx: ToolContext,
        errors: list[Exception] | None = None,
    ) -> None:
        """Store the result of a call that ran, then show it to every ``after_tool``. With
        ``errors``, an exception from a hook is kept there instead of raised."""
        kept = errors if errors is not None else []
        try:
            text = await self._shown(call, outcome, ctx)
        except Exception as exc:
            await self._write_costs(run, call, turn, outcome, kept)  # it is spent all the same
            if errors is None:
                raise
            errors.append(exc)  # no result: the call stays open, as after a crash here
            return
        await self._write_costs(run, call, turn, outcome, kept, all_but_last=True)
        over = self._offload_over(call, outcome)
        if over is not None and len(text) > over:
            stored = ToolOutputStored(
                turn=turn,
                call_id=call.id,
                name=call.name,
                handle=handle_for(run.run_id, call.id),
                text=text,
                duration_ms=outcome.duration_ms,
                cost_usd=outcome.cost_usd,
                child_run_id=outcome.child_run_id,
            )
            await run.append(stored, hook_errors=kept)
            finished = _finished_from(stored)
        else:
            finished = ToolFinished(
                turn=turn,
                call_id=call.id,
                name=call.name,
                output=text,
                error=outcome.error,
                duration_ms=outcome.duration_ms,
                cost_usd=outcome.cost_usd,
                child_run_id=outcome.child_run_id,
                partly_done=outcome.partly_done,
            )
        await self._finish_call(run, call, finished, ctx, kept)
        if errors is None:
            _raise_first(kept, run.run_id)

    async def _finish_call(
        self,
        run: _Run,
        call: ToolCall,
        finished: ToolFinished,
        ctx: ToolContext,
        errors: list[Exception],
    ) -> None:
        """Store a call's result and show it to every ``after_tool``; a hook's exception is
        kept in ``errors``."""
        await run.append(finished, hook_errors=errors)
        for hook in self.hooks:
            try:
                await _maybe_await(hook.after_tool(call, finished, ctx))
            except Exception as exc:
                errors.append(exc)

    async def _finish_stored(self, run: _Run, action: FinishStored) -> None:
        """Write the results a crash took between a stored output and its ``tool_finished``,
        from the log: the tool returned, so it never runs again, and the ``on_tool_result``
        hooks have seen the text that is stored."""
        errors: list[Exception] = []
        for stored in action.outputs:
            call = run.state.turns[stored.turn - 1].call(stored.call_id)
            assert call is not None  # the fold refuses an output of a call nobody made
            ctx = _of_last_start(run, run.context(call, stored.turn))
            await self._finish_call(run, call, _finished_from(stored), ctx, errors)
        _raise_first(errors, run.run_id)

    def _toolbox_for(self, call: ToolCall, state: RunState) -> Toolbox:
        """The tools ``call`` runs in: the agent's own, or for ``read_result`` that tool over
        the outputs this run has stored."""
        if self.offload_over_chars is not None and call.name == READ_RESULT:
            return Toolbox(ReadResult(state.stored_outputs))
        return self.toolbox

    def _offload_over(self, call: ToolCall, outcome: ToolOutcome) -> int | None:
        """The length above which this result is stored whole, or None when it never is: an
        error (short already), a page of ``read_result``, and a tool that asks for results
        shorter than a preview."""
        tool = self.toolbox.get(call.name)
        if self.offload_over_chars is None or tool is None or outcome.error is not None:
            return None
        if tool.max_output_chars < OFFLOAD_LEAST:
            return None
        return min(self.offload_over_chars, tool.max_output_chars)

    async def _shown(self, call: ToolCall, outcome: ToolOutcome, ctx: ToolContext) -> str:
        """The text to store for ``outcome``: an error's text with the secrets of the URLs
        in it redacted, then each ``on_tool_result`` hook's version (TOOLS-11). Where a long
        result is offloaded it is the whole text, so a hook that takes secrets out covers
        every page the model may read later."""
        text = _redact_urls(outcome.output) if outcome.error is not None else outcome.output
        tool = self.toolbox.get(call.name)
        limit = tool.max_output_chars if tool is not None else DEFAULT_MAX_OUTPUT_CHARS
        if self._offload_over(call, outcome) is not None:
            text, limit = outcome.full_output or text, OFFLOAD_CEILING
        for hook in self.hooks:
            shown = dataclasses.replace(outcome, output=text, full_output=None)
            replaced = await _maybe_await(hook.on_tool_result(call, shown, ctx))
            if replaced is None:
                continue
            if not isinstance(replaced, str):
                raise TypeError(
                    f"on_tool_result() must return text or None, not {replaced!r} "
                    f"(for call {call.id!r} to {call.name!r})"
                )
            text = cap(clean_text(replaced), limit)
        return clean_text(text)

    async def _blocked(self, call: ToolCall, ctx: ToolContext) -> str | None:
        for hook in self.hooks:
            reason = await _maybe_await(hook.before_tool(call, ctx))
            if reason:
                # The reason is stored and sent back to the model: a lone surrogate in it (a
                # file name from os.listdir) must break neither the log nor the next request.
                return clean_text(str(reason))
        return None

    async def _emit(self, run_id: str, record: Record) -> None:
        """Show a stored record to each hook's ``on_event``, then to ``on_event``. One that
        raises keeps the record from none of the others: the first exception is raised once
        all have seen it, and any later one is logged. A ``BaseException`` stops at once."""
        observers: list[OnEvent] = [hook.on_event for hook in self.hooks]
        if self.on_event is not None:
            observers.append(self.on_event)
        first: Exception | None = None
        for observe in observers:
            try:
                await _maybe_await(observe(run_id, record))
            except Exception as exc:
                if first is None:
                    first = exc
                    continue
                _log_failure(
                    logging.WARNING,
                    "on_event raised for run %r, seq %d, after another observer had raised; "
                    "the first exception is the one raised: %s",
                    run_id,
                    record.seq,
                    exc=exc,
                    log=logger,
                )
        if first is not None:
            raise first


class _RunUnusable(LogError):
    """A write after one that failed: the journal may or may not hold that record, so this
    drive's state may be behind the log. Only a new ``arun``, which reads it back, goes on."""


class _Run:
    """One run's log and state while it is being driven. Lives only inside ``arun``."""

    def __init__(self, agent: Agent, run_id: str, records: list[Record]) -> None:
        self.agent = agent
        self.run_id = run_id
        self.state = _fold(records, run_id)
        self._seq = len(records)
        self._lock = asyncio.Lock()
        self._failed_write: BaseException | None = None
        self.started_here: set[str] = set()  # calls this drive has started (see _back_off)
        self._first_copies: dict[int, dict[str, ToolCall]] = {}  # by turn: see key_of
        self._costs: RunCosts | None = None  # see costs
        self.previous_render: bytes | None = None
        if self.state.turns:  # resuming: rebuild what the last model call was sent
            self.previous_render = render(agent._request(self.state, last=True))
        self._settle_costs(records)

    @classmethod
    async def open(cls, agent: Agent, run_id: str) -> _Run:
        return cls(agent, run_id, await agent.journal.load(run_id))

    async def begin(
        self,
        input: RunInput | None,
        approvals: Mapping[str, bool],
        outcomes: Mapping[str, str],
        parent: ToolContext | None = None,
    ) -> None:
        """Check everything the caller passed, then write it. A mistake writes nothing."""
        decisions, reports = await self.check(input, approvals, outcomes, parent)
        agent = self.agent
        if input is not None and not self.state.events:
            text, outside = _split_input(input, parent)
            left = parent.budget_left_usd if parent is not None else None
            await self.append(
                RunStarted(
                    run_id=self.run_id,
                    input=text,
                    model=agent.model,
                    fingerprint=agent.fingerprint,
                    nonce=uuid.uuid4().hex,
                    system=agent.system,
                    limits=agent.limits.stricter(RunLimits(budget_usd=left)),
                    reset_tool_choice=agent.reset_tool_choice and agent._forces_a_call(),
                    parent_run_id=parent.run_id if parent is not None else None,
                    parent_call_id=parent.call_id if parent is not None else None,
                    outside=outside,
                )
            )
        for call_id, approved in decisions:
            await self.append(ApprovalDecided(call_id=call_id, approved=approved))
        for finished, entry in reports:
            await self.append(finished)
            if entry is not None:
                entry.forget()

    async def check(
        self,
        input: RunInput | None,
        approvals: Mapping[str, bool],
        outcomes: Mapping[str, str],
        parent: ToolContext | None = None,
    ) -> tuple[list[tuple[str, bool]], list[tuple[ToolFinished, InFlight | None]]]:
        """Check everything the caller passed against the log, and raise for a mistake.
        Returns what is new and must be written: decisions, and outcome reports (each with
        the record of a thread left running that it settles, if any)."""
        state, agent = self.state, self.agent
        if not state.events:
            if input is None:
                raise ValueError("input= is required to start a new run")
            if approvals or outcomes:
                named = ", ".join(repr(call_id) for call_id in [*approvals, *outcomes])
                raise ValueError(
                    f"run {self.run_id!r} does not exist yet, so it has no calls to decide "
                    f"(got {named})"
                )
            if parent is not None and parent.budget_left_usd == 0.0:
                raise NoBudgetLeft(
                    f"run {self.run_id!r} was not started: run {parent.run_id!r}, which asked "
                    "for it, has no budget left"
                )
        else:
            started = state.started
            assert started is not None  # the fold refuses a log that starts otherwise
            if started.fingerprint != agent.fingerprint:
                raise ReplayError(
                    f"run {self.run_id!r} was started with a different model, system prompt, "
                    "tool set, tool rules or taint gate, or other request settings (tool_choice, "
                    "parallel_tool_calls, output_type). Continue it with the same agent "
                    "configuration, or start a new run."
                )
            if input is not None:
                text, outside = _split_input(input, parent)
                if text != started.input:
                    raise ReplayError(f"run {self.run_id!r} already exists with a different input")
                if outside != started.outside:
                    raise ReplayError(
                        f"run {self.run_id!r} already exists with other parts of its input marked "
                        "as text from outside"
                    )
            if parent is not None and started.parent_run_id is not None:
                asked = (started.parent_run_id, started.parent_call_id)
                if asked != (parent.run_id, parent.call_id):
                    raise ReplayError(
                        f"run {self.run_id!r} belongs to call {asked[1]!r} of run {asked[0]!r}"
                    )
        # A decision or a report repeated as it was is a harmless retry (a double-submitted
        # form, or a retry after a crash between two reports), even on a finished run; a
        # changed one raises. Only a new one is refused once the run ended.
        decisions = self._check_approvals(approvals)
        reports = await self._check_outcomes(outcomes)
        if (decisions or reports) and state.finished is not None:
            raise ValueError(
                f"run {self.run_id!r} has finished ({state.finished.stop_reason}); "
                "it takes no more decisions"
            )
        return decisions, reports

    def _check_approvals(self, approvals: Mapping[str, bool]) -> list[tuple[str, bool]]:
        new: list[tuple[str, bool]] = []
        for call_id, approved in approvals.items():
            if not isinstance(approved, bool):
                raise TypeError(f"approvals[{call_id!r}] must be True or False, not {approved!r}")
            if call_id not in self.state.requested:
                raise ValueError(
                    f"run {self.run_id!r} has no approval request for call {call_id!r}"
                )
            previous = self.state.decisions.get(call_id)
            if previous is None:
                new.append((call_id, approved))
            elif previous != approved:
                raise ValueError(
                    f"call {call_id!r} was already {'approved' if previous else 'denied'}"
                )
        return new

    async def _check_outcomes(
        self, outcomes: Mapping[str, str]
    ) -> list[tuple[ToolFinished, InFlight | None]]:
        cut_off = {c.id: c for c in self.state.cut_off_calls()}
        turn = self.state.last_turn
        reports: list[tuple[ToolFinished, InFlight | None]] = []
        for call_id, text in outcomes.items():
            if not isinstance(text, str) or not text.strip():
                raise TypeError(
                    f"outcomes[{call_id!r}] must be the text the model will read as the call's "
                    'result, such as "Sent: message id 4711" or "Not sent: the API has no record"'
                )
            known = self._result_of(call_id)
            if known is not None:
                if known.reported and known.output == clean_text(text):
                    continue  # a report the log already holds: a repeat changes nothing
                raise ValueError(
                    f"run {self.run_id!r}: call {call_id!r} already has a result"
                    + (f", reported as {known.output!r}" if known.reported else "")
                    + "; it cannot be reported again"
                )
            call = cut_off.get(call_id)
            if call is None or turn is None:
                raise ValueError(
                    f"run {self.run_id!r} has no cut-off call {call_id!r} whose outcome is unknown"
                )
            # A thread left running here is the only witness of what the call did (ADR 0007
            # I): while it runs no one can know; once it ends, its outcome wins over a report.
            ctx = self.context(call, turn.number)
            if await self.agent._child_has_ended(call, ctx):
                logger.warning(
                    "run %r: the report for call %r is not used: the run it started has ended, "
                    "and how it ended is recorded instead",
                    self.run_id,
                    call_id,
                )
                continue  # the drive reads that run's own end (see _await_outcome)
            entry = _in_flight_of(call, ctx)
            if entry is not None and not entry.done():
                raise ValueError(
                    f"call {call_id!r} is still running in this process: wait for it to "
                    "finish, or restart the process"
                )
            ended = await entry.wait(0) if entry is not None else None
            if ended is not None and not ended.unknown:
                logger.warning(
                    "run %r: the report for call %r is not used: its thread has ended in this "
                    "process, and how it ended is recorded instead",
                    self.run_id,
                    call_id,
                )
                continue  # the drive records the thread's own outcome (see _await_outcome)
            finished = ToolFinished(
                turn=turn.number,
                call_id=call.id,
                name=call.name,
                output=clean_text(text),
                reported=True,
            )
            reports.append((finished, entry))
        return reports

    def _result_of(self, call_id: str) -> ToolFinished | None:
        """The call's result in any turn (call ids are unique in a run), or None."""
        for turn in self.state.turns:
            if call_id in turn.results:
                return turn.results[call_id]
        return None

    async def append(self, event: Event, *, hook_errors: list[Exception] | None = None) -> None:
        """Store ``event`` at the next seq, then move the state on and show it to the
        observers. With ``hook_errors``, an exception from an observer is kept there instead
        of raised. An event the fold refuses raises ``LogError`` before it is written:
        stored, it would leave a log that no ``arun`` or ``aget`` could read again. After a
        write that failed, every later one raises at once: whether the journal holds that
        record is unknown, so only a new ``arun`` goes on (CORE-7)."""
        async with self._lock:  # concurrent tool calls append one at a time, in seq order
            if self._failed_write is not None:
                raise _RunUnusable(
                    f"run {self.run_id!r}: an earlier write to the journal failed, so this "
                    "arun writes nothing more. Call arun again: it reads the log back and "
                    "carries on from what was stored."
                ) from self._failed_write
            try:
                self.state._check(event)  # changes nothing; _commit applies it once stored
            except LogError as refused:
                raise LogError(
                    f"run {self.run_id!r}: {event.type} cannot follow the log ({refused}), so "
                    f"it was not stored at seq {self._seq}. The log is as it was, and can "
                    "still be read and continued. This is a meshloop bug; please report it "
                    "with the run's log."
                ) from refused
            record = Record(seq=self._seq, at=time.time(), event=event)
            if isinstance(event, ToolFinished | ToolOutputStored | ToolSpent):
                self.costs.writing(record, event)
            write = asyncio.ensure_future(self.agent.journal.append(self.run_id, record))
            try:
                await asyncio.shield(write)
            except asyncio.CancelledError as cancelled:
                # The write goes on in its thread and may land. Wait for it, so the state
                # never falls behind the log (the next append would reuse its seq), and a
                # record that landed still reaches the observers; then let the cancellation
                # through (CHAOS-12, SURF-11). Until the write is known to have landed the
                # run counts as failed, so a second cancel that cuts this wait short still
                # leaves no later append to reuse the seq.
                self._failed_write = cancelled
                await asyncio.wait({write})
                failure = None if write.cancelled() else write.exception()
                if failure is not None:
                    self._failed_write = failure
                elif not write.cancelled():
                    self._failed_write = None
                    self._commit(record)
                    await self._show_while_cancelled(record)
                raise
            except BaseException as exc:
                self._failed_write = exc
                raise
            self._commit(record)
            try:
                await self.agent._emit(self.run_id, record)
            except Exception as exc:
                if hook_errors is None:
                    raise
                hook_errors.append(exc)

    async def _show_while_cancelled(self, record: Record) -> None:
        try:
            await self.agent._emit(self.run_id, record)
        except Exception as exc:
            _log_failure(
                logging.WARNING,
                "on_event raised for run %r, seq %d, while the run was being cancelled; the "
                "cancellation goes on: %s",
                self.run_id,
                record.seq,
                exc=exc,
                log=logger,
            )

    def _commit(self, record: Record) -> None:
        self._seq += 1
        self.state.apply(record.event)
        if isinstance(record.event, ToolFinished | ToolOutputStored | ToolSpent):
            self.costs.stored([record])

    async def finish(self, action: Finish) -> None:
        try:
            await self.append(
                RunFinished(stop_reason=action.reason, answer=action.answer, error=action.error)
            )
        finally:
            if self.state.finished is not None:
                self.costs.end()

    @property
    def costs(self) -> RunCosts:
        """What the run's calls have reported and its log does not hold yet."""
        if self._costs is None:
            started = self.state.started
            self._costs = costs_of(self.run_id, started.nonce if started is not None else "")
        return self._costs

    def _settle_costs(self, records: list[Record]) -> None:
        """Compare the log, as just read, with what an earlier ``arun`` here could not be sure to
        have written: a write that failed may have landed. If the run has ended meanwhile
        (another process went on with it), what is left is named in a WARNING."""
        if self.state.started is None:
            return
        self.costs.stored(records)
        for child, total in self.state.child_costs.items():
            self.costs.known(child, total)  # another process may have gone on with that run
        if self.state.finished is not None:
            self.costs.end()

    def name_unstored_costs(self) -> None:
        """Log the amounts that this ``arun`` leaves in memory: a write failed or was cancelled,
        or they came in at the very end. If the process ends now, nothing else names them."""
        if self.state.started is not None:
            for amount in self.costs.take_all():
                log_unstored(amount, self.run_id)

    async def spend(
        self,
        turn: int,
        call_id: str,
        costs: Iterable[ToolCost],
        errors: list[Exception] | None = None,
    ) -> None:
        """Store what a call spent, as records of their own."""
        for usd, child in costs:
            counted = self.state.child_costs
            if child is not None and child in counted and counted[child] == usd:
                self.costs.known(child, usd)
                continue  # the log says so already: a poll that finds nothing new writes nothing
            spent = ToolSpent(turn=turn, call_id=call_id, cost_usd=usd, child_run_id=child)
            await self.append(spent, hook_errors=errors)

    def context(
        self, call: ToolCall, turn: int, *, shares: int = 1, cancel: asyncio.Event | None = None
    ) -> ToolContext:
        """The call's context. ``attempt`` counts the starts the log holds, plus the one
        about to happen: 1 for a call that never started, 2 for its first re-run. ``shares``:
        how many agents run side by side, and share what is left of the budget."""
        left = self.budget_left()
        gate = self.agent.guard or _NO_GATE
        return ToolContext(
            run_id=self.run_id,
            call_id=call.id,
            turn=turn,
            idempotency_key=self.key_of(call, turn),
            attempt=self.state.attempts[call.id] + 1,
            budget_left_usd=left / shares if left is not None else None,
            read_outside=gate.read_outside(self.state, call),
            _costs=self.costs.call(turn, call.id),
            _cancel=cancel,
        )

    def budget_left(self) -> float | None:
        """What is left of the run's budget: None without one, and 0.0 when nobody knows."""
        budget = self.agent._limits(self.state).budget_usd
        if budget is None:
            return None
        return max(0.0, budget - self.state.cost_usd) if self.state.cost_known else 0.0

    def key_of(self, call: ToolCall, turn: int) -> str:
        """The idempotency key ``call`` runs under. A copy of a call to an idempotent side
        effect (same tool, same arguments, same reply) uses the first copy's key, so the
        receiver drops the repeats and the effect happens once (HN1, T-2: the tool said a
        repeat under one key is safe). Every other call has its own.

        A call that started keeps the key its log holds: that is the key its first attempt
        went out under, whatever today's code makes of its arguments."""
        logged = self.state.started_calls.get(call.id)
        if logged is not None:
            return logged.idempotency_key
        owner = call
        if self.agent._idempotent(call) and 0 < turn <= len(self.state.turns):
            if turn not in self._first_copies:  # a reply never changes: work it out once
                calls = self.state.turns[turn - 1].calls
                self._first_copies[turn] = first_copies(calls, self.agent.toolbox)
            owner = self._first_copies[turn].get(call.id, call)
        started = self.state.started
        nonce = started.nonce if started is not None else ""
        return idempotency_key(self.run_id, owner.id, nonce)

    def key_groups(self, turn: int, calls: Iterable[ToolCall]) -> list[list[ToolCall]]:
        """``calls`` grouped by the key they run under, each group in the order asked. A
        group of copies runs one call after another: two attempts under one key at once
        get "key in use" from the receiver, or worse, act twice."""
        groups: dict[str, list[ToolCall]] = {}
        for call in calls:
            groups.setdefault(self.key_of(call, turn), []).append(call)
        return list(groups.values())

    def result(self) -> RunResult:
        return _run_result(self.agent, self.run_id, self.state)


def _fold(records: list[Record], run_id: str) -> RunState:
    """The state of a stored run, after checking that its records belong together. Checked
    here, not only in the JSONL reader, so a log from any journal written by a newer
    meshloop is refused rather than misread as this version's."""
    for index, record in enumerate(records):
        if type(record.v) is not int or record.v != SCHEMA_VERSION:  # True == 1: check the type
            raise LogError(
                f"run {run_id!r}: record {index} has schema version {record.v!r}; this "
                f"meshloop reads version {SCHEMA_VERSION}. A newer meshloop wrote it, or it is "
                "not a meshloop log."
            )
        if record.seq != index:
            raise LogError(f"run {run_id!r}: record {index} has seq {record.seq}")
    state = RunState.from_events([r.event for r in records])
    if state.started is not None and state.started.run_id != run_id:
        raise LogError(f"the log opened for run {run_id!r} belongs to run {state.started.run_id!r}")
    return state


def _run_result(agent: Agent, run_id: str, state: RunState) -> RunResult:
    """What the log says about a run. A pause is reported only once the log records it
    (``approval_requested``, ``outcome_requested``): a call that started and has no result
    may be running right now, so on its own it is no reason to call anyone. A run whose
    last model call failed in a way that may pass is ``provider_unavailable``."""
    finished, started = state.finished, state.started
    waiting = tuple(state.child_waits.values()) if finished is None else ()
    unknown = tuple(c for c in state.cut_off_calls() if c.id not in state.child_waits)
    pending: tuple[ToolCall, ...] = ()
    reason: StopReason | None
    answer: str | None = None
    error: str | None = None
    output: Any = None
    if finished is not None:
        reason, answer, error = finished.stop_reason, finished.answer, finished.error
        if reason is StopReason.ANSWER:
            output = agent._output(answer)
    else:
        pending = tuple(r.call for cid, r in state.requested.items() if cid not in state.decisions)
        asked = tuple(c for c in unknown if c.id in state.outcome_requests)
        failure = state.model_failure
        if asked:
            reason, unknown = StopReason.OUTCOME_UNKNOWN, asked
            error = _waiting_note(state, asked)
        elif pending:
            reason = StopReason.NEEDS_APPROVAL
        elif waiting:
            reason, error = waiting_reason(waiting), _children_note(waiting)
        elif failure is not None and failure.retryable:
            reason, error = StopReason.PROVIDER_UNAVAILABLE, _failure_text(failure)
        else:
            reason = None  # running now, or cut off by a crash: continue it with arun
    system = started.system if started is not None else agent.system
    head = (SystemMessage(content=system),) if system else ()
    return RunResult(
        run_id=run_id,
        stop_reason=reason,
        finished=finished is not None,
        answer=answer,
        output=output,
        error=error,
        turns=len(state.turns),
        usage=state.usage if state.usage_known else None,
        cost_usd=state.cost_usd if state.cost_known else None,
        prefix_breaks=state.prefix_breaks,
        pending_approvals=pending,
        unknown_outcomes=unknown,
        waiting_children=waiting,
        messages=head + tuple(state.messages()),
        events=tuple(state.events),
    )


def _declined(turn: Turn) -> Finish | None:
    """A reply the model declined, or the provider's content filter stopped: the run ends
    with ``refused``, and nothing in the reply is acted on, its tool calls included (ADR
    0007 E). A refusal text counts even when a custom provider did not normalise
    ``finish_reason`` to "refusal"."""
    response = turn.response
    refusal = response.message.refusal
    said = refusal if refusal is not None and refusal.strip() else None
    if response.finish_reason == "content_filter":
        return Finish(
            StopReason.REFUSED, error=said or "the provider's content filter stopped the reply"
        )
    if response.finish_reason == "refusal" or said:
        return Finish(StopReason.REFUSED, error=said or "the model declined to answer")
    return None


def _of_last_start(run: _Run, ctx: ToolContext) -> ToolContext:
    """``ctx`` for the attempt that already started and whose outcome is being recorded (one
    left running in this process): its ``attempt`` is that start's number, as a hook that
    sees an outcome is always shown, not the number the next start would have."""
    return dataclasses.replace(ctx, attempt=max(run.state.attempts[ctx.call_id], 1))


def _in_flight_of(call: ToolCall, ctx: ToolContext) -> InFlight | None:
    """The attempt of ``call`` itself left running in this process, if any. Copies of one
    idempotent call share a key (HN1), so an attempt under the key may be another copy's."""
    entry = in_flight(ctx.idempotency_key)
    return entry if entry is not None and entry.call_id == call.id else None


def _cut_by_limit(state: RunState) -> str | None:
    """The id of the call that the output-token limit, or the model's context window, may
    have cut short in the last reply: its last one, when the reply was cut (V8, CTX-5). Its
    arguments can still read as whole JSON (a call cut before any of its input came reads
    "{}", which a tool whose parameters all have defaults would run with), so it never runs,
    and nobody is asked to approve it. The calls before it were written in full.

    A log written before this rule may have acted on that call already: started it, asked a
    person to approve it, or recorded a decision. Then the log decides, as for any call: a
    call that started is cut off (run again under its key, or a person says what it did),
    and one sent for approval waits for its decision and runs as approved. Passing over an
    old request would leave it pending beside the call's result, and a decision a person
    then gave for it could make the log unreadable."""
    turn = state.last_turn
    if turn is None or not turn.cut_short or not turn.calls:
        return None
    last = turn.calls[-1].id
    if last in state.started_calls or last in state.requested or last in state.decisions:
        return None
    return last


def _outage(state: RunState) -> bool:
    """The last model call failed in a way that may pass, and the breaker allows another
    try: the run stays open, and a later ``arun`` asks the model again (ADR 0007 C)."""
    failure = state.model_failure
    return failure is not None and failure.retryable and state.unanswered_requests < MODEL_ATTEMPTS


def _window_note(lost: str) -> str:
    """Why a run whose model filled its own window ends: not the output-token limit, whose
    remedy (a higher ``max_output_tokens``) would leave even less room (CTX-5)."""
    return (
        f"the conversation filled the model's context window, so there is no room for {lost}. "
        "Raising max_output_tokens will not help; a shorter input or shorter tool results will"
    )


def _failure_text(failure: ModelFailed) -> str:
    return f"model call failed: {failure.error}"


def _breaker_note(state: RunState) -> str:
    """Why the breaker (``MODEL_ATTEMPTS``) ended the run, with the last attempt's fate."""
    turn = len(state.turns) + 1
    note = (
        f"the model call for turn {turn} was sent {state.unanswered_requests} times and no "
        "reply reached the log"
    )
    if state.model_failure is not None:
        return f"{note}; the last attempt failed: {state.model_failure.error}"
    return (
        f"{note}; the last attempt was cut off before its reply was stored (a crash, a "
        "cancel, or a reply the journal could not store)"
    )


def _failed(turn: int, exc: ProviderError) -> ModelFailed:
    """The log's record of a failed model call. Each field is checked here, so an odd
    ``ProviderError`` from a custom provider is still recorded instead of crashing the run,
    and can never make the log unreadable: a status that is not an HTTP status (three
    digits) is recorded as None, since one of over 4,300 digits is a number Python refuses
    to read back from JSON (CHAOS-13)."""
    status = getattr(exc, "status", None)
    lost = getattr(exc, "lost_attempts", 0)
    return ModelFailed(
        turn=turn,
        error=_describe(exc),
        status=status if type(status) is int and 100 <= status <= 999 else None,
        retryable=getattr(exc, "retryable", False) is True,
        lost_attempts=min(max(lost, 0), _MAX_COUNT) if type(lost) is int else 0,
    )


def _describe(exc: BaseException) -> str:
    """An exception's message, made encodable (see ``clean_text``) and without the registered
    secrets it quotes (``meshloop.secrets``): it is stored in the log and shown in
    ``result.error``. Its type's name when the message is empty or broken."""
    try:
        text = str(exc)
    except Exception:  # a __str__ that raises
        text = ""
    return clean_text(mask_known(text.strip()) or type(exc).__name__)


def _plausible(usage: Usage | None) -> Usage | None:
    """``usage``, or None (unknown) when one of its counts is beyond any real call."""
    if usage is None:
        return None
    counts = (
        usage.input_tokens,
        usage.output_tokens,
        usage.cache_read_tokens,
        usage.cache_write_tokens,
    )
    return usage if max(counts) <= _MAX_COUNT else None


def _clean_or_none(text: str | None) -> str | None:
    return clean_text(text) if text is not None else None


def _encodable(text: str) -> bool:
    """False for a string UTF-8 cannot encode (a lone surrogate). A value that is not a
    string is left to the checks that expect one."""
    if not isinstance(text, str):
        return True
    try:
        text.encode("utf-8")
    except UnicodeEncodeError:
        return False
    return True


def _checked_tool_choice(choice: ToolChoice | None, toolbox: Toolbox) -> ToolChoice | None:
    if choice is None:
        return None
    if isinstance(choice, NamedToolChoice):
        if choice.name not in toolbox:
            raise ConfigError(
                f"tool_choice names the tool {choice.name!r}, but the agent has no tool of "
                "that name"
            )
        return choice
    if isinstance(choice, str) and choice in _TOOL_CHOICES:
        if choice == "required" and not len(toolbox):
            raise ConfigError("tool_choice='required' needs at least one tool")
        return choice
    raise ConfigError(
        "tool_choice must be 'auto', 'none', 'required', or NamedToolChoice(name=...) to make "
        f"the model call one tool; got {choice!r}"
    )


def _fallbacks_of(provider: Provider) -> tuple[str, ...] | Literal["default"] | None:
    """The models ``provider`` says its server may run after the one a call names, as names
    (none: an empty tuple), or ``"default"``. None when it has a ``fallbacks`` that says
    neither: the attribute is optional, so a provider may use the name for something else."""
    fallbacks = getattr(provider, "fallbacks", None)
    if fallbacks is None:
        return ()
    if isinstance(fallbacks, str):
        return "default" if fallbacks == "default" else None
    if isinstance(fallbacks, list | tuple) and all(isinstance(f, str) for f in fallbacks):
        return tuple(fallbacks)
    return None


def _checked_count(name: str, value: int | None, least: int) -> int | None:
    """``value`` as a whole number of at least ``least``, or None (the setting is off)."""
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value < least:
        raise ConfigError(f"{name} must be a whole number of at least {least:,}, or None")
    return value


def _checked_metadata(metadata: Mapping[str, str] | None) -> dict[str, str]:
    checked: dict[str, str] = {}
    for key, value in (metadata or {}).items():
        if not isinstance(key, str) or not isinstance(value, str):
            raise ConfigError(f"metadata holds string pairs only; got {key!r}: {value!r}")
        checked[clean_text(key)] = clean_text(value)
    return checked


def _is_set(cancel: asyncio.Event | None) -> bool:
    return cancel is not None and cancel.is_set()


def _raise_first(errors: list[Exception], run_id: str) -> None:
    """Raise the first exception the hooks raised during one step, once each later one is
    logged: the first is the one the caller sees, and no other is lost (CORE-10)."""
    if not errors:
        return
    for later in errors[1:]:
        _log_failure(
            logging.WARNING,
            "a hook raised for run %r after an earlier hook had raised in the same step; the "
            "first exception is the one raised: %s",
            run_id,
            exc=later,
            log=logger,
        )
    raise errors[0]


def _waiting_note(state: RunState, asked: tuple[ToolCall, ...]) -> str | None:
    """What a run paused for outcome reports says beyond the pause itself: a cancel that is
    waiting for them, and each call's note (``outcome_requested.note``)."""
    parts = [
        f"{c.id} ({c.name}): {note}"
        for c in asked
        if (note := state.outcome_requests[c.id].note) is not None
    ]
    if state.cancel_requested:
        parts.insert(
            0, "cancel requested: the run ends with cancelled once these calls have a result"
        )
    return "; ".join(parts) or None


def _split_input(
    input: RunInput, parent: ToolContext | None
) -> tuple[str, tuple[OutsideSpan, ...]]:
    """What ``run_started`` stores of ``input``: its text, and which parts are from outside."""
    return split_outside(input, written_by_parent=parent is not None and parent.read_outside)


def _same_wait(now: WaitingChild, before: WaitingChild) -> bool:
    """Whether a poll found nothing new. Nobody knows why a child with no reason waits, and what
    going on with it raised can differ each time (a lease's age), so its note does not count."""
    if now.stop_reason is None:
        return (now.run_id, None) == (before.run_id, before.stop_reason)
    return now == before


def _children_note(waiting: tuple[WaitingChild, ...]) -> str:
    """What a run that waits for its agents says in ``RunResult.error``."""
    parts = []
    for child in waiting:
        why = child.stop_reason.value if child.stop_reason is not None else "not over"
        parts.append(
            f"call {child.call_id} waits for run {child.run_id} ({why})"
            + (f": {child.note}" if child.note else "")
        )
    return "; ".join(parts)


def _child_note(ctx: ToolContext, seen: ToolOutcome | None, why: str | None) -> str:
    """What a person who is asked about a call that runs an agent should know: which run to
    look at. Its log says what it did, and once it has ended nobody needs to report it."""
    note = f"it runs an agent, as run {ctx.idempotency_key}"
    if seen is None:
        note += ", whose log is not there or cannot be read"
    else:
        note += ": go on with that run, then with this one, which reads how it ended"
    return f"{note}; {why}" if why else note


def _finished_from(stored: ToolOutputStored) -> ToolFinished:
    """The result of a call whose output is stored: the model reads a preview of it."""
    return ToolFinished(
        turn=stored.turn,
        call_id=stored.call_id,
        name=stored.name,
        output=preview(stored.text, stored.handle),
        duration_ms=stored.duration_ms,
        cost_usd=stored.cost_usd,
        child_run_id=stored.child_run_id,
    )


def _tool_result(turn: int, call: ToolCall, output: str, error: ToolErrorKind) -> ToolFinished:
    return ToolFinished(turn=turn, call_id=call.id, name=call.name, output=output, error=error)


def _clean_message(message: AssistantMessage) -> AssistantMessage:
    """The reply with every string made encodable (see ``clean_text``). A broken escape from
    a server must not crash the next request, which repeats this message, or the log."""
    content = clean_text(message.content) if message.content is not None else None
    refusal = clean_text(message.refusal) if message.refusal is not None else None
    calls = tuple(
        ToolCall(id=clean_text(c.id), name=clean_text(c.name), arguments=clean_text(c.arguments))
        for c in message.tool_calls
    )
    state = message.provider_state
    if state is not None and clean_text(state.data) != state.data:
        # JSON text stays valid: a lone surrogate becomes the escape "\udcxx" for it.
        state = state.model_copy(update={"data": clean_text(state.data)})
    cleaned = {"content": content, "refusal": refusal, "tool_calls": calls, "provider_state": state}
    if all(getattr(message, key) == value for key, value in cleaned.items()):
        return message
    return message.model_copy(update=cleaned)


def _unique_call_ids(message: AssistantMessage, state: RunState, turn: int) -> AssistantMessage:
    """Give every call an id that is unique in the run. Some servers send no id, or reuse
    ids such as "call_0" every turn; results and approvals are keyed by id."""
    seen = set(state.call_ids)  # a copy: the fold owns the original
    calls, changed = [], False
    for index, call in enumerate(message.tool_calls):
        if not call.id or call.id in seen:
            new_id = f"call_{turn}_{index}"
            while new_id in seen:
                new_id += "_"
            call, changed = call.model_copy(update={"id": new_id}), True
        seen.add(call.id)
        calls.append(call)
    return message.model_copy(update={"tool_calls": tuple(calls)}) if changed else message


_warned: set[tuple[str, ...]] = set()
_warned_lock = threading.Lock()


# What a provider may add to a model's name without making it another model: a snapshot
# date (``-20261101``, ``-2025-08-07``, Vertex's ``@20261101``), then Bedrock's version
# (``-v1:0``). A version number is not one of them: ``claude-opus-4-5`` is not
# ``claude-opus-4``, and costs a third of it.
_SNAPSHOT_SUFFIX = r"(?:[-@](?:\d{8}|\d{4}-\d{2}-\d{2}))?(?:-v\d+(?::\d+)?)?"

# What a provider may put before a model's name: a router's path (``openai/gpt-5``), then
# Bedrock's ``anthropic.`` after an optional region (``us.anthropic.claude-sonnet-5-...``,
# LiteLLM's ``bedrock/us.anthropic....``, an inference profile's ARN).
_PROVIDER_PREFIX = re.compile(r"^(?:.*/)?(?:(?:[a-z0-9-]+\.)?anthropic\.)?")


def _same_model(answered: str, sent: str) -> bool:
    """Whether a reply's model name is the model that was sent, perhaps under a provider's
    prefix (``openai/gpt-5``, Bedrock's ``us.anthropic.``) or as a dated snapshot
    (``claude-haiku-5-5-20261101``, ``gpt-5-2025-08-07``). ``gpt-5-mini`` and
    ``claude-sonnet-5-5`` are other models than ``gpt-5`` and ``claude-sonnet-5``."""
    names = (_PROVIDER_PREFIX.sub("", answered), _PROVIDER_PREFIX.sub("", sent))
    short, long = sorted(names, key=len)
    return re.fullmatch(re.escape(short) + _SNAPSHOT_SUFFIX, long) is not None


def _check_price_tier(model: str, usage: Usage, price: Price) -> None:
    """Warn, once per model, when a call's prompt passed a known price tier (Claude Haiku
    5.5 above 100K prompt tokens) and the call was priced below the rate above it: the
    cost in the log is low by up to the ratio of the two rates (cost.md C-5)."""
    for name, last_low, above in _PRICE_TIERS:
        if re.search(rf"(?:^|[/.]){re.escape(name)}(?:$|[-@:])", model) is None:
            continue
        if usage.input_tokens <= last_low:
            continue
        if price.input >= above.input and price.output >= above.output:
            continue
        _warn_once(
            ("price tier", model),
            "a reply from model %r had %s prompt tokens, past its price tier at %s: above it "
            "the provider charges $%g input and $%g output per million tokens, but prices= "
            "gives it $%g and $%g, so every call past the tier is priced low. Price it at the "
            "higher rate (which overcounts shorter prompts), or keep prompts at or under %s "
            "tokens.",
            model,
            f"{usage.input_tokens:,}",
            f"{last_low:,}",
            above.input,
            above.output,
            price.input,
            price.output,
            f"{last_low:,}",
        )


def _warn_once(key: tuple[str, ...], message: str, *args: object) -> None:
    """Log ``message`` at WARNING the first time ``key`` comes up in this process: a service
    that builds an Agent per request must not repeat one warning on every request."""
    with _warned_lock:
        if key in _warned:
            return
        _warned.add(key)
    logger.warning(message, *args)


_local_leases: set[str] = set()
_local_leases_lock = threading.Lock()


@contextlib.asynccontextmanager
async def _local_lease(journal: Journal, run_id: str) -> AsyncIterator[None]:
    """For a journal without ``lease``: stops a second driver in this process only. Keyed
    by run id alone, not by journal object: two journal objects over one store (one per
    request, say) are still one run (CORE-2)."""
    with _local_leases_lock:
        if run_id in _local_leases:
            raise RunBusyError(f"run {run_id!r} is already being driven in this process")
        _local_leases.add(run_id)
    try:
        yield
    finally:
        with _local_leases_lock:
            _local_leases.discard(run_id)


def _after_fork_in_child() -> None:
    """A child made by ``os.fork()`` drives none of its parent's runs, and a lock another
    thread held at the fork would never be released in it (CHAOS-8)."""
    global _local_leases_lock, _warned_lock
    _local_leases.clear()
    _local_leases_lock = threading.Lock()
    _warned_lock = threading.Lock()


if hasattr(os, "register_at_fork"):  # not on Windows
    os.register_at_fork(after_in_child=_after_fork_in_child)


def _no_running_loop(method: str) -> None:
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return
    raise RuntimeError(
        f"Agent.{method}() was called inside a running event loop. "
        f"Use `await agent.a{method}(...)` instead."
    )


async def _maybe_await(value: T | Awaitable[T]) -> T:
    if inspect.isawaitable(value):
        return await value
    return value
