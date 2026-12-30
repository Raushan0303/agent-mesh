"""The agent loop.

A run is one question asked over and over: given the log so far, what happens next?

    decide(state) ->  CallModel     ask the model; record its reply
                      RunTools      run the calls the last reply asked for; record each result
                      FinishStored  a crash fell between a long output and its result: write
                                    the result from the log
                      AskApproval   some of those calls need a person's decision first
                      AwaitOutcome  a call that changes the outside world was cut off and
                                    nobody knows whether it took effect: a person must say
                      SendBack      the answer does not match output_type: ask once more
                      Compact       the conversation nears its limit: ask for a summary of the
                                    old turns, and send that from here on (ADR 0011)
                      Finish        record why the run stopped

``decide`` reads the state and the Agent's fixed settings, nothing else, so the same log
always leads to the same next step. (One fact may come from outside: the provider's own count
of a request that the log cannot show to fit.) Only two kinds of step touch the outside world,
the model calls and the tool calls, and each is written down before it acts and recorded after
it: a model call is announced (``model_requested``, with its worst-case cost) before it is sent,
and a side effect (``tool_started``) before it runs. That is why a resumed run continues where a
crashed one stopped, why a call lost in a crash still counts against the budget, and why a
finished run, opened again, returns its result without calling anything.

One caller drives a run at a time: ``arun`` holds the run's lease, and a second caller gets
``RunBusyError`` instead of racing the first. ``aget`` reads a run without driving it.
"""

from __future__ import annotations

import asyncio
import contextlib
import copy
import dataclasses
import functools
import logging
import math
import os
import random
import re
import threading
import time
import uuid
from collections.abc import (
    AsyncIterator,
    Awaitable,
    Callable,
    Coroutine,
    Iterable,
    Mapping,
    Sequence,
)
from contextlib import AbstractAsyncContextManager
from contextvars import ContextVar
from dataclasses import dataclass
from datetime import UTC, datetime
from types import MappingProxyType
from typing import Any, Concatenate, Literal, ParamSpec, TypeVar, get_args

from pydantic import BaseModel, ValidationError

from ._compaction import (
    WORTH,
    Compact,
    actions_done,
    call_hash,
    called_a_tool,
    cut_last_results,
    next_compaction,
    why_unusable,
)
from ._controls import (
    STOP_WITHHELD,
    WITHHELD,
    WITHHELD_ERROR,
    Decision,
    HookTimeout,
    as_decisions,
    decided,
    denied_text,
    explained_by_a_person,
    feedback,
    raised_limits,
    until_set,
    within,
)
from ._copies import first_copies
from ._costs import _STORE_WAIT_S, AtOnce, RunCosts, ToolCost, costs_of, log_unstored
from ._offload import OFFLOAD_LEAST, ReadResult
from ._outside import as_started, gone_quiet, outside_tools
from ._redact import mask_known
from ._repeats import held_back, out_of_view
from ._shares import NOTHING, Share, fits, given_by_parent, left_for_agents, used_up
from ._subagent import NOT_STARTED, AgentTool, NoBudgetLeft
from ._verdicts import (
    Checked,
    after_cut_off,
    after_run,
    could_not_tell,
    disagreement,
    worth_checking,
)
from .context import (
    _MARGIN_TOKENS,
    _SUMMARY_LEAST,
    COMPACTION_ATTEMPTS,
    READ_RESULT,
    READ_RESULT_SCHEMA,
    Compaction,
    TokenEstimate,
    _estimate,
    _last_call,
    _summary_rereads,
    careful_tokens,
    estimate_tokens,
    handle_for,
    preview,
)
from .errors import (
    ConfigError,
    LogError,
    ProviderError,
    ReplayError,
    RunBusyError,
    StorageError,
)
from .events import (
    SCHEMA_VERSION,
    AnswerRejected,
    ApprovalDecided,
    ApprovalRequested,
    CancelRequested,
    ChildrenWaiting,
    CompactionFailed,
    CompactionRequested,
    ContextCompacted,
    Event,
    LimitsRaised,
    ModelFailed,
    ModelRequested,
    ModelResponded,
    OutcomeRequested,
    Record,
    RunFinished,
    RunPaused,
    RunPickedUp,
    RunResumed,
    RunStarted,
    StopRequested,
    ToolErrorKind,
    ToolFinished,
    ToolOutputStored,
    ToolReserved,
    ToolSpent,
    ToolStarted,
    WaitingChild,
)
from .guard import RunInput, TaintGate, add_note, split_outside, warn_about_tools
from .journal import Journal, LeasingJournal, MemoryJournal, same_store
from .prompt import (
    _rewritten_part,
    build_request,
    fingerprint,
    is_cache_safe,
    prefix_break_cause,
    prefix_hash,
    render,
    response_format_for,
)
from .providers import CountingProvider, Provider, StreamingProvider, resolve
from .result import RunResult
from .state import LIMIT_BEHIND, RunState, Turn, waiting_reason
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
    Message,
    ModelCost,
    ModelRequest,
    ModelResponse,
    NamedToolChoice,
    OutsideSpan,
    PrefixPart,
    Price,
    PriceTier,
    ReasoningEffort,
    RunLimits,
    StopReason,
    StopRun,
    StreamDelta,
    SystemMessage,
    ToolCall,
    ToolChoice,
    ToolSchema,
    Usage,
    UserMessage,
    clean_text,
)
from .verify import Verdict, still_unknown

logger = logging.getLogger("meshloop.agent")

T = TypeVar("T")
_P = ParamSpec("_P")
ApproveFn = Callable[[ToolCall, ToolContext], Decision | Awaitable[Decision]]
OnEvent = Callable[[str, Record], Awaitable[None] | None]
# Called with (run_id, turn, delta) for each piece of a reply as it streams in (ADR 0007 G).
OnDelta = Callable[[str, int, StreamDelta], Awaitable[None] | None]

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
# to look at it. Each start is a ToolStarted event, so the count survives crashes. For a call
# that runs an agent only the starts since that agent last got something done count.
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
# What helps a run whose conversation no longer fits the model.
_ROOM_ADVICE = (
    "Set max_context_tokens to the size of the model's window, so a run stops, or compacts "
    "(compaction=), before that; offload_over_chars keeps long tool results out of the prompt. "
    "This run goes on with an agent that has both, called with "
    "raise_limits=RunLimits(max_context_tokens=...)"
)
_NO_GATE = TaintGate()  # what counts as outside text for an agent without a gate
_TOOL_CHOICES = ("auto", "none", "required")
_EFFORTS: tuple[str, ...] = get_args(ReasoningEffort)
# A cache write's price as a multiple of input, by the lifetime a provider's ``cache_ttl``
# names (Anthropic's pricing).
_CACHE_WRITE_RATES = {"5m": 1.25, "1h": 2.0}
# Models whose list price rises once a prompt passes a number of tokens: the model, the
# last prompt size at the lower rate, and the rate above it (the Claude API reference,
# models.md, read 2026-12-27). They are never used as a price: a call is charged what prices=
# says. The agent warns when that has no such step, so the cost it logs would be low (C-5).
_PRICE_TIERS: tuple[tuple[str, PriceTier], ...] = (
    (
        "claude-haiku-5-5",
        PriceTier(  # the cache write is a 5-minute one, the cheapest (prompt-caching.md)
            above_input_tokens=100_000, input=0.50, output=2.50, cache_read=0.05, cache_write=0.625
        ),
    ),
)
# When a call reads nothing from the prompt cache (C-1). A provider that writes the entries
# itself says so (``cache_ttl``): then the next call should read them, and one miss is news. A
# server that caches on its own may miss now and then (another machine answers), so there it
# takes a few misses in a row. The shortest prompt a provider caches, when it does not say
# (``cache_minimum``): 4,096 tokens, the longest of the minimums in providers/anthropic.py.
_CACHE_MISSES_TOLD = 1
_CACHE_MISSES_UNTOLD = 3
_CACHE_MINIMUM_UNTOLD = 4096
# Before an idempotent call that this process already started is started again, the agent
# waits: 0.5 s, then twice as long each time, at most 30 s, with jitter. The receiver may
# still be working on the last attempt and would answer "key in use" (TOOLS-18).
_RETRY_FIRST_S = 0.5
_RETRY_MAX_S = 30.0
_sleep = asyncio.sleep  # how the agent waits between attempts; tests replace it
# How often, at most, a run reads back whether a record landed that its cancel could not wait for.
_READS_BACK = 5
# How often an agent in another event loop looks whether the run that called it wrote its cancel down.
_LOOK_THERE_S = 0.01
# The generous defaults of two limits that used not to exist: long enough for a hook that asks a
# slow service or a person at their desk, and as many calls as most APIs take from one client.
HOOK_TIMEOUT_S = 600.0
# How long the provider may take to count a request (``count_tokens``), or ``hook_timeout_s`` when
# that is shorter. Short, since the careful estimate can always stand in for the count.
COUNT_TIMEOUT_S = 30.0
# Behind a router: how many of the last replies must hold a count, so that two models that take
# turns are both in it, and how much is added for a third (``Agent._counted_by_others``).
_ROUTER_REPLIES = 2
_ROUTER_MARGIN = 1.25
MAX_PARALLEL_TOOLS = 16
_STILL_RUNNING = (
    "still running in this process: it passed its timeout, and Python cannot stop a thread, "
    "so it may still take effect. A report is refused until it ends; the next arun after "
    "that records how it ended"
)
_MAY_NOT_RUN_TWICE = (
    "it waited for an agent that it had asked, and would start again from the top now. Its tool does "
    "not say that it may (acts_last=True, idempotent=True), so what it did before it asked could be "
    "done twice"
)
_CALLED_ANOTHER = (
    "it is not started again, because another tool that it had called did not come to its end, and "
    "does not say that it may run twice"
)
_CHECK_STOPPED = "the run was stopped before the tool's check had answered"
_OLD_COPY = (
    "Error (blocked): this call is a copy of an earlier one of the same reply, which has run. It "
    "was not run as well, because what makes the two one action may be forgotten (their shared "
    "idempotency key, or the run it started), and it could be done twice. Use the result of the "
    "earlier call."
)
_NOT_APPROVED = ToolOutcome(
    output="Error (blocked): this call needs a person's approval, and nobody was asked, because "
    "its arguments were not valid a moment ago. Nothing was done. Make the call again.",
    error="blocked",
    duration_ms=0.0,
)
_NOTE_CHARS = 2_000  # how much of a failed attempt's text a pause's note quotes
# The steps of the decision order (DESIGN.md, "The decision order"), in the order
# ``Agent._decide`` checks them: when two could decide, the earlier one does. The Literal's own
# order is the order. A test reaches every step, and pins the order of the pairs that can hold
# at once, so a step nobody reaches, or two steps swapped, fails CI.
_DecisionStep = Literal[
    "refused",  # 1  the model declined, or the content filter stopped the reply
    "send_back",  # 1b the answer does not match output_type, and may be tried again
    "final",  # 2  a reply with no calls: answer, max_tokens, or error
    "model_failed",  # 3  a model failure that will not pass
    "finish_stored",  # 3b an output is stored, and a crash took the call's result
    "cut_off",  # 4  a cut-off call only a person can settle
    "cost_unknown",  # 5  a budget is set and a cost is unknown
    "cancelled",  # 6  a cancel, asked for now or in the log
    "budget",  # 7  the budget is spent
    "stop_run",  # 7b a hook or a tool stopped the run
    "max_tool_calls",  # 7c the model asked for more tool calls than the run allows
    "loop",  # 8  the same call, with the same result, again
    "approval",  # 9  a call needs a person's decision
    "share",  # 9b agents run side by side, and the next call could pass this one's share
    "run_tools",  # 10 calls wait for their results
    "max_turns",  # 11 max_turns model calls were made
    "breaker",  # 12 MODEL_ATTEMPTS requests of one turn got no reply
    "compact",  # 13 the next request is, or could soon be, too long, and a summary helps
    "context_full",  # 14 the next request could be too long
    "call_model",  # 15 otherwise
]
_DECISION_ORDER: tuple[_DecisionStep, ...] = get_args(_DecisionStep)
# Why a cut-off call that could run again (idempotent) waits for a person instead, by the
# stop the run is waiting to make.
_STOPPING = {  # in the past tense: a raise may have changed it by the time somebody reads it
    StopReason.ERROR: "not run again, because the run was stopping: its budget could no longer "
    "be measured",
    StopReason.CANCELLED: "not run again, because the run was stopping: it was cancelled",
    StopReason.BUDGET: "not run again, because the run was stopping: its budget was spent",
    StopReason.MAX_TOOL_CALLS: "not run again, because the run was stopping: it had asked for "
    "more tool calls than it may",
}


class Hooks:
    """Extension points. Subclass and override what you need; methods may be sync or async.

    An exception in a hook propagates: a bug in a hook is a bug, not a tool failure. One
    from ``after_tool`` or ``on_event`` waits until the turn's other calls have finished
    and their results are stored, so a bug in an observer cuts no side effect off; every
    observer still sees each event, the first exception is raised after them, and each
    later one is logged. A ``BaseException`` (``KeyboardInterrupt``) stops at once.

    An async hook has ``Agent(hook_timeout_s=...)`` seconds to answer; after that it is cut off
    and counts as a hook that raised ``TimeoutError``. A hook that is not async runs on the event
    loop, where nothing can cut it off: write one that may wait as ``async def``."""

    def before_tool(
        self, call: ToolCall, ctx: ToolContext
    ) -> str | StopRun | Awaitable[str | StopRun | None] | None:
        """Return a reason to block the call. The model sees it as ``Error (blocked): ...``.
        Runs for every call of a turn before any of them starts.

        Return ``StopRun(reason)`` to end the run instead: no call of the turn starts, and the
        run ends with the reason. To hold a run for later, raise an exception of your own:
        nothing of the turn has started, and the next ``arun(run_id=...)`` asks the hooks again.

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
        to 1,000,000 characters, since the whole of it is stored.

        When this raises for a side effect that ended, the call still gets its result, with a
        text that says it is done and its output was kept back: a bug here must not make the
        run ask a person about a call that is known to have worked. ``arun`` then raises the
        exception. A read-only call stays open instead, and runs again when the run goes on.
        Either way no other call of the reply starts in this ``arun``: the next one runs them.

        A tool's check (``tool(verify=...)``) can quote the same things. So for such a tool
        this is called a second time, with the check's words as ``outcome.output``, before
        they are stored beside the result or in a question to a person."""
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
    """``count``: the log cannot show that the request fits, so ask the provider for its size
    first and decide again. ``estimate``: nobody could count it, and it is sent on a careful
    estimate of this many tokens."""

    count: bool = False
    estimate: int | None = None


@dataclass(frozen=True, slots=True)
class _Counted:
    """The provider was asked how many tokens the next request holds; None: it did not say."""

    tokens: int | None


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


@dataclass(frozen=True, slots=True)
class SendBack:
    turn: int
    feedback: str


Action = (
    CallModel | RunTools | FinishStored | AskApproval | AwaitOutcome | SendBack | Compact | Finish
)


# What the size of a request is worked out from (``Agent._measured``): the request, the one the
# last counted reply answered, and that reply's counts. The arguments of ``context._estimate``.
_Measured = tuple[ModelRequest, ModelRequest | None, Usage | None]


class _StartedWithOtherTools(ReplayError):
    """The run started with other definitions of this agent's MCP tools. ``agent`` has those."""

    def __init__(self, agent: Agent) -> None:
        super().__init__("the run started with other definitions of the agent's MCP tools")
        self.agent = agent


def _under_the_tools_it_started_with(
    drive: Callable[Concatenate[Agent, _P], Awaitable[T]],
) -> Callable[Concatenate[Agent, _P], Coroutine[Any, Any, T]]:
    """``drive``, begun again with the agent that has the run's own tools when this one has not.
    ``_Run.check`` finds that out before anything is written."""

    @functools.wraps(drive)
    async def driven(self: Agent, /, *args: _P.args, **kwargs: _P.kwargs) -> T:
        try:
            return await drive(self, *args, **kwargs)
        except _StartedWithOtherTools as other:
            return await drive(other.agent, *args, **kwargs)

    return driven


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
    * The limits (``max_turns``, ``budget_usd``, ``loop_limit``, ``max_context_tokens``,
      ``max_tool_calls``) are recorded when the run starts. A resume runs under the stricter of
      those and its own: it can tighten a limit, never loosen one. Only
      ``arun(raise_limits=...)`` raises one, and the log says so.
    * Everything else comes from the Agent that continues the run: ``prices``,
      ``temperature``, ``max_output_tokens``, ``reasoning_effort``, ``metadata``,
      ``approve``, ``compaction``, hooks and callbacks. A summary that the log holds is sent
      by whichever Agent continues the run.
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
        approve: ApproveFn | None = None,
        loop_limit: int | None = 3,
        max_context_tokens: int | None = None,
        max_tool_calls: int | None = None,
        compaction: Compaction | None = None,
        offload_over_chars: int | None = None,
        max_output_tokens: int | None = None,
        temperature: float | None = None,
        tool_choice: ToolChoice | None = None,
        reset_tool_choice: bool = True,
        parallel_tool_calls: bool | None = None,
        sequential_side_effects: bool = True,
        max_parallel_tools: int | None = MAX_PARALLEL_TOOLS,
        output_type: type[BaseModel] | None = None,
        output_retries: int = 0,
        reasoning_effort: ReasoningEffort | None = None,
        metadata: Mapping[str, str] | None = None,
        journal: Journal | None = None,
        guard: TaintGate | None = None,
        hooks: Iterable[Hooks] = (),
        hook_timeout_s: float | None = HOOK_TIMEOUT_S,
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
                A model that charges more for longer prompts needs ``Price(tiers=...)``: then
                its cost and its reservations both use the rate of the prompt's size.
            approve: called for tools marked ``requires_approval``, and for each copy after
                the first of a call that one reply asks for more than once (same tool, same
                arguments) to a side-effecting tool that is not idempotent: ten identical
                emails in one reply are more likely a glitch than a plan. It returns True or
                False, ``Approve(by=...)`` to say who, or ``Deny("the reason")``, which the model
                reads. Without it, or when it does not answer within ``hook_timeout_s``, the run
                pauses with ``stop_reason="needs_approval"``; continue it with ``approvals=``.
            loop_limit: stop when the model asks for the same call (same tool, same
                arguments) once more after this many earlier replies asked for it and the
                last ``loop_limit`` of them got the same result. A repeat whose result
                changed (run the tests after each edit) is progress, not a loop. ``None``
                turns the check off; ``max_turns`` still ends a run that never stops.
            max_context_tokens: the most tokens one model call may hold, its request and the
                room for its reply (``max_output_tokens``) together: the size of the model's
                window, or less. Before each call the agent works out the request's size,
                starting from the provider's own count of the last one, and a run whose next
                request does not fit stops with ``context_full`` instead of sending it. What is
                new counts one token per byte, which is never too low. When only that much is
                over the limit, the provider is asked to count (``count_tokens``: Claude can),
                or else a careful estimate decides, about twice what English really holds, and a
                warning says so. None sends any size.
            compaction: a ``meshloop.context.Compaction``: when the conversation nears
                ``max_context_tokens``, the oldest turns are replaced in the prompt by a summary
                the model writes, and the run goes on. The log keeps every turn. The summary is
                one more model call, which counts for the budget but not for ``max_turns``. None
                (the default) never does: a summary loses detail and costs money, so it is
                yours to turn on. Needs ``max_context_tokens``.
            max_tool_calls: the most tool calls the model may ask for in one run, whatever
                becomes of them. A reply that passes it ends the run with ``max_tool_calls``, and
                none of its calls runs. None sets no limit; ``max_turns`` bounds the replies, not
                how many calls one of them asks for.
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
            max_parallel_tools: how many calls of one reply run at the same time at most; the
                others wait for a free place. None sets no limit.
            output_type: a pydantic model the final answer must match. The reply is asked
                for as JSON of that shape, and ``result.output`` holds the parsed answer; an
                answer that does not match ends the run with ``error`` (``result.answer``
                keeps the text), once ``output_retries`` is used up.
            output_retries: how often in one run an answer that does not match ``output_type``
                goes back to the model with what is wrong with it. Each one is a model call like
                any other: it counts for ``max_turns`` and the budget, and is not made when
                either is used up.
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
                asked, or the run pauses. ``guard.explain(records, call_id, agent.toolbox)`` says
                why. Without one, an agent whose tools show that it reads outside text and acts
                without asking gets one warning. Unless
                it has ``mark_untrusted=False``, results from outside also reach the model
                between marks, and the system prompt says what they mean. Its settings are
                part of the fingerprint.
            hooks: ``Hooks`` objects, called in order.
            hook_timeout_s: how long one async hook, ``approve``, ``on_event`` or ``on_delta``
                may take, so that one that hangs cannot hold the run and its lease for ever.
                A hook that is cut off counts as one that raised; an ``approve`` that is cut off
                pauses the run. None waits for ever.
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
                max_tool_calls=_checked_count("max_tool_calls", max_tool_calls, 1),
            )
        except ValidationError as exc:
            raise ConfigError(
                f"max_turns and loop_limit must be whole numbers, budget_usd a number: {exc}"
            ) from None
        _check_compaction(compaction, limits, max_output_tokens)
        self.model = model
        self.system = clean_text(system) if system is not None else None
        self.toolbox = tools if isinstance(tools, Toolbox) else Toolbox(tools)
        self.guard = guard
        if guard is not None:
            guard.check_names(self.toolbox)
            if guard.mark_untrusted:
                self.system = add_note(self.system)
        warn_about_tools(guard, self.toolbox)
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
        self._attempts = _attempts_of(provider)
        self._cache = _cache_of(provider, self._wire_model)  # the same
        self.max_turns = max_turns
        self.budget_usd = budget_usd
        self.loop_limit = loop_limit
        self.max_context_tokens = max_context_tokens
        self.max_tool_calls = max_tool_calls
        self.compaction = compaction
        self.limits = limits  # recorded in run_started; a resume can only tighten them
        self.prices: Mapping[str, Price] = MappingProxyType(dict(prices or {}))
        self.approve = approve
        self.max_output_tokens = max_output_tokens
        self.temperature = temperature
        self.reset_tool_choice = reset_tool_choice
        self.parallel_tool_calls = parallel_tool_calls
        self.sequential_side_effects = sequential_side_effects
        self.max_parallel_tools = _checked_count("max_parallel_tools", max_parallel_tools, 1)
        self.output_type = output_type
        self.output_retries = _checked_retries(output_retries, output_type)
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
        self.hook_timeout_s = _checked_seconds("hook_timeout_s", hook_timeout_s)
        self.on_event = on_event
        self.on_delta = on_delta
        self._schemas = self._offered()
        self._response_format = response_format_for(output_type) if output_type else None
        self.fingerprint = self._fingerprint()
        self._check_fallbacks()
        self._check_budget()
        self._check_price_tiers()
        self._check_agent_journals()
        self._check_cache_prices()
        weighs_money = compaction is not None and compaction.policy == "rent_or_buy"
        if weighs_money and self._price(self._wire_model) is None:
            raise ConfigError(
                "Compaction(policy='rent_or_buy') weighs money, so it needs a price for "
                f"model {model!r} (prices=)"
            )
        self._frozen = True

    def __setattr__(self, name: str, value: object) -> None:
        if getattr(self, "_frozen", False):
            raise AttributeError(
                f"cannot set {name!r}: an Agent's settings are fixed once it is made, because "
                "every run is continued with the settings it started with. Make a new Agent."
            )
        object.__setattr__(self, name, value)

    def _offered(self) -> tuple[ToolSchema, ...]:
        """The tools the model is told of."""
        schemas = self.toolbox.schemas()
        if self.offload_over_chars is None:
            return schemas
        # From the first call on: the list never changes.
        return tuple(sorted((*schemas, READ_RESULT_SCHEMA), key=lambda schema: schema.name))

    def _fingerprint(self) -> str:
        return fingerprint(
            model=self.model,
            system=self.system,
            tools=self._schemas,
            rules=self._rules(),
            policies={} if self.guard is None else {"guard": self.guard.fingerprint_payload()},
            request={
                "tool_choice": self.tool_choice,
                "parallel_tool_calls": self.parallel_tool_calls,
                "response_format": self._response_format,
            },
        )

    def _as_started(self, started: RunStarted) -> Agent | None:
        """The agent that continues a run that started like this: this one, or a copy of it with
        the MCP tools the run started with (``_outside``); None when it cannot."""
        if self.fingerprint == started.fingerprint:
            return self
        toolbox = as_started(self.toolbox, started.outside_tools)
        if toolbox is None or not started.outside_tools:
            return None
        agent = copy.copy(self)
        set_once = functools.partial(object.__setattr__, agent)  # its settings are fixed too
        set_once("toolbox", toolbox)
        set_once("_schemas", agent._offered())
        set_once("fingerprint", agent._fingerprint())
        return agent if agent.fingerprint == started.fingerprint else None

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
                "unknown, and the run then stops with error." + _EACH_PASSES,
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
                "with error." + _EACH_PASSES + " Set max_output_tokens= to bound each call.",
                self.model,
            )
        elif self._serving_prices() is None:
            _warn_once(
                ("no fallback price", self.model),
                "budget_usd is set for model %r, and its provider may run a fallback model "
                "(fallbacks=%r) that prices= has no price for. A reply it serves, or a call "
                "whose reply is lost, then has an unknown cost, and the run stops with error."
                + _EACH_PASSES
                + " Add a price for every model the provider may fall back to.",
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

    def _check_price_tiers(self) -> None:
        """What a budget must know about longer prompts, said before any money is spent: a
        known step in the model's price that ``prices=`` leaves out, and a tier with no
        cache-write rate under a price that has one. Neither is filled in: a price nobody
        gave stays unknown (C-5; default taken 2026-12-27, owner to confirm)."""
        if self.budget_usd is None:
            return
        longest = self.max_context_tokens or _MAX_COUNT  # no prompt can be longer
        for name, price in self.prices.items():
            if not self._may_serve(name):
                continue  # a price list shared with other agents: no call here is charged at it
            missing = _tier_missing(name, price, longest)
            if missing is not None:
                _warn_once(
                    ("budget without the price tier", name),
                    "budget_usd is set, but once a prompt passes %s tokens, the provider charges "
                    "more for model %r (%s) than prices= gives for it (%s). Such a call would be "
                    "priced low, and the run would stop too late. %s, or set "
                    "max_context_tokens=%d.",
                    f"{missing.above_input_tokens:,}",
                    name,
                    _rates_text(missing),
                    _rates_text(price.rates(longest)),
                    _tier_advice(missing),
                    missing.above_input_tokens,
                )
            for tier in price.tiers or ():
                if price.cache_write is not None and tier.cache_write is None:
                    _warn_once(
                        ("tier without a cache write price", name),
                        "prices= gives model %r a cache_write price, but none for prompts above "
                        "%s tokens, so a call that writes to the cache there has an unknown "
                        "cost, and a run with budget_usd then stops with error. Add "
                        "cache_write= to that PriceTier.",
                        name,
                        f"{tier.above_input_tokens:,}",
                    )

    def _may_serve(self, name: str) -> bool:
        """Whether a call of this agent may be charged at the price ``name`` has in
        ``prices=``, as far as can be told before a reply: it is the agent's own model or one
        of its server-side fallbacks, or the API picks the fallback (``"default"``)."""
        if self._fallbacks == "default":
            return True
        serving = (self._wire_model, self.model, *(self._fallbacks or ()))
        return any(_same_model(name, model) for model in serving)

    def _check_cache_prices(self) -> None:
        """A cache-write price at the other lifetime's rate miscounts every write: Anthropic
        charges 1.25x input for a 5-minute entry and 2x for a 1-hour one (cost.md G6)."""
        ttl = getattr(self.provider, "cache_ttl", None)
        if not isinstance(ttl, str) or ttl not in _CACHE_WRITE_RATES:
            return
        rate = _CACHE_WRITE_RATES[ttl]
        every = [(name, p) for name, price in self.prices.items() for p in _all_rates(price)]
        for name, price in every:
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
        approvals: Mapping[str, Decision] | None = None,
        outcomes: Mapping[str, str] | None = None,
        raise_limits: RunLimits | None = None,
    ) -> RunResult:
        """Blocking version of ``arun``, for scripts. Inside a running event loop (Jupyter,
        FastAPI, an async test) use ``await agent.arun(...)`` instead.

        Each call runs on a new event loop and closes the provider the Agent made (its
        connections belong to that loop). A provider passed with ``provider=`` is left
        open, as always; to close it too, drive the agent with ``arun`` from your own
        ``asyncio.run`` and close the provider there."""
        _no_running_loop("run")
        return asyncio.run(
            self._run_and_close(
                input,
                run_id=run_id,
                approvals=approvals,
                outcomes=outcomes,
                raise_limits=raise_limits,
            )
        )

    async def _run_and_close(
        self,
        input: RunInput | None,
        *,
        run_id: str | None,
        approvals: Mapping[str, Decision] | None,
        outcomes: Mapping[str, str] | None,
        raise_limits: RunLimits | None,
    ) -> RunResult:
        try:
            return await self.arun(
                input,
                run_id=run_id,
                approvals=approvals,
                outcomes=outcomes,
                raise_limits=raise_limits,
            )
        finally:
            await self._close_all()  # an HTTP client belongs to this event loop, which ends here

    async def _close_all(self) -> None:
        """``aclose``, for the agents its tools run as well."""
        for tool in self._agent_tools():
            await tool.agent._close_all()
        await self.aclose()

    @_under_the_tools_it_started_with
    async def arun(
        self,
        input: RunInput | None = None,
        *,
        run_id: str | None = None,
        approvals: Mapping[str, Decision] | None = None,
        outcomes: Mapping[str, str] | None = None,
        cancel: asyncio.Event | None = None,
        raise_limits: RunLimits | None = None,
        parent: ToolContext | None = None,
    ) -> RunResult:
        """Start a run, or continue one.

        * New ``run_id`` (or none): starts a run on ``input``. Text in it that a stranger wrote
          (an email, a ticket) belongs in a ``guard.Outside``, alone or in a list with your own
          text: the taint gate would otherwise take it for something the user typed.
        * Existing ``run_id``: continues from its log. Finished runs return their result
          without calling the model or any tool.
        * ``approvals={call_id: True/False}`` continues a run paused with
          ``stop_reason="needs_approval"``. ``Deny("max is 100", retry=True, by="ana")`` says no
          with a reason, which the model reads; ``Approve(by="ana")`` says who said yes.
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
          that wait their turn never start (``stop_reason="cancelled"``). One whose
          ``tool_started`` is being written just then still runs. With
          ``sequential_side_effects=False`` the calls of a reply start together, so few are
          left to stop. A final reply that is on its way is kept: the run then ends with
          ``answer``. A call cut off with an unknown outcome comes first:
          the run writes that a cancel is waiting, pauses for a person
          (``outcome_unknown``), and once every such
          call has a result it ends with ``cancelled`` without being cancelled again.
          Nobody is asked about the other calls of a reply either (``approve``).
          Any thread may set the event: the run only looks at it, and never waits for it. Leave
          it set until ``arun`` returns. Once a look has seen it set, clearing it changes nothing.
          A cancel counts from the moment the log holds it (``cancel_requested``), whoever goes
          on with the run after a crash. While a step works that is within about 0.05 seconds, and
          longer while another record is being written; a
          WARNING says when the write failed. If the process died before that, nobody knows of
          the cancel, and a recovery scan goes on with the run. So keep the wish in a store of
          your own, and after a restart, before the first scan, call
          ``arun(run_id=..., cancel=event)`` with the event already set.
          Cancelling the task instead (``task.cancel()``) stops at the next await and
          leaves the log open, like a crash: the run can be continued. A journal write in
          flight is let finish first, however slow the disk, so the log and the run agree. A
          second ``task.cancel()`` ends that wait. A program that stops sets the event, waits
          for as long as it can (the step at work may take any time), and then cancels the task:
          a cancel that is not in the log yet is still written, for 5 seconds at most, and a
          WARNING says when it is not.
        * ``raise_limits=RunLimits(budget_usd=2.0)`` raises limits of a run that exists, also of
          one that ended because it reached them (``budget``, ``max_turns``, ``context_full``,
          ``max_tool_calls``): it is open again and goes on from its log, so nothing is done
          twice and each call keeps its idempotency key. The raise is stored
          (``limits_raised``) and holds from then on, also over this Agent's own setting. A
          limit left at None stays as it is; ``loop_limit`` cannot be raised. ``ValueError``,
          and nothing written, when it would lower a limit or the run would stop again at once,
          and for a run of ``as_tool`` that ended: raise the run that called it instead.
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
            ended = bool(records) and _fold(records, run_id).finished is not None
            # A call that runs this agent may give an ended run more of its own budget (begin).
            if not records or (ended and raise_limits is None and parent is None):
                done = _Run(self, run_id, records)
                await done.check(None, approvals or {}, outcomes or {})  # writes nothing
                return done.result()
        return await self._drive(
            run_id,
            input,
            approvals or {},
            outcomes or {},
            cancel,
            raise_limits=raise_limits,
            parent=parent,
        )

    async def _drive(
        self,
        run_id: str,
        input: RunInput | None = None,
        approvals: Mapping[str, Decision] = MappingProxyType({}),
        outcomes: Mapping[str, str] = MappingProxyType({}),
        cancel: asyncio.Event | None = None,
        *,
        raise_limits: RunLimits | None = None,
        parent: ToolContext | None = None,
        opened: Callable[[_Run], Awaitable[None]] | None = None,
    ) -> RunResult:
        """``arun`` once its arguments are checked: drive the run under its lease until it ends
        or pauses. ``opened`` is called with the run before the first step, so a recovery scan
        can count its pickup, or refuse the run, while nobody else can write to it."""
        async with self._lease(run_id), contextlib.AsyncExitStack() as on_leaving:
            run = await _Run.open(self, run_id)
            on_leaving.callback(run.name_unstored_costs)
            run.cancel = cancel = None if cancel is None else _Cancel(cancel)
            run.note_above = parent._note_cancel if parent is not None else None
            on_leaving.push_async_exit(run.note_cancel_when_cut)
            await run.begin(input, approvals, outcomes, raise_limits, parent)
            if opened is not None:
                await opened(run)
            if parent is not None and not parent._costs.is_copy:
                run.stopped = parent._stopped
            elif run.state.started is not None and run.state.started.parent_run_id is not None:
                # Its caller does not drive it now, so only that one's log can say that it stopped.
                run.stopped = functools.partial(self._caller_stopped, run.state)
            while run.state.finished is None:
                await self._store_late_costs(run)  # first: the decision counts them
                before = len(run.state.events)
                cancelled = await run.is_cancelled()
                if run.stopped is not None and not cancelled:
                    cancelled = await run.stopped()
                await self._count_starts(run.state)
                action = self._decide(run.state, cancelled=cancelled, now=time.time())
                if isinstance(action, CallModel) and action.count:
                    async with run.noting_cancel():
                        counted = await self._count(run.state)
                    cancelled = cancelled or await run.is_cancelled()  # it may have come since
                    action = self._decide(
                        run.state, cancelled=cancelled, counted=counted, now=time.time()
                    )
                last = run.state.last_turn
                if isinstance(action, Finish) and last is not None and last.pending:
                    if action.reason is StopReason.CANCELLED:
                        await self._end_agents(run, last.number, last.pending)
                    elif (
                        run.cut_off_turn is not None
                        or not run.ended.isdisjoint(_ids(last.pending))
                        or self._waits_for_others(run.state)
                    ):
                        # What its agents spent before the crash counts, and one of them may hold
                        # money still or have an answer: then this is not the end.
                        errors: list[Exception] = []
                        calls = last.pending
                        await self._note_open_agents(run, last.number, calls, errors, ends=True)
                        _raise_first(errors, run.run_id)
                        action = self._decide(run.state, cancelled=cancelled, now=time.time())
                    if isinstance(action, Finish) and action.reason is StopReason.BUDGET:
                        await self._put_off_again(run, last)
                match action:
                    case Finish():
                        await run.finish(action)
                    # The steps from here on can take long, so a cancel is written down while they
                    # work, as while the provider counts tokens (above). None of them then pauses
                    # the run: the next decision reads the cancel.
                    case AskApproval():
                        async with run.noting_cancel():
                            decided = await self._ask_approval(run, action)
                        if not decided and not _is_set(cancel):
                            await run.pause("approval", action.turn, action.calls)
                            return run.result()
                    case AwaitOutcome():
                        async with run.noting_cancel():
                            waiting = await self._await_outcome(run, action)
                        if waiting and (cancelled or not _is_set(cancel)):
                            # Not for an agent that only ran short: nobody was asked about it.
                            short = run.state.short_children
                            asked = [c for c in action.calls if c.id not in short]
                            await run.pause("outcome", action.turn, asked)
                            return run.result()
                    case SendBack():
                        await run.append(AnswerRejected(turn=action.turn, feedback=action.feedback))
                    case FinishStored():
                        await self._finish_stored(run, action)
                    case RunTools():
                        async with run.noting_cancel(), run.storing_at_once():
                            await self._run_tools(run, action, cancel)
                        # Its agents wait: so does it, once a person was asked about any other
                        # call that was cut off. A cancel or a stop that came meanwhile is read
                        # first.
                        stuck = self._waiting_on_person(run.state, time.time())
                        waits = self._waits_for_others(run.state) and not stuck and not run.unasked
                        halted = _is_set(cancel) or run.state.stop_request is not None
                        if waits and not halted:
                            return run.result()
                    case Compact():
                        run.warn_of(action)
                        async with run.noting_cancel():
                            await self._compact(run, action)
                        if _outage(run.state) and not _is_set(cancel):
                            return run.result()
                    case CallModel():
                        run.warn_of(action)
                        async with run.noting_cancel():
                            await self._call_model(run)
                        if _outage(run.state) and not _is_set(cancel):
                            return run.result()  # stays open: a later arun asks again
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

    async def _caller_stopped(self, state: RunState, *, ended: bool = False) -> bool:
        """Whether the run that called this one, or one above that, was cancelled, by its log. The
        cancel can have died, or found this run busy, before it reached it. Whoever goes on with this
        run by itself, a scan or a person, must not let it spend more then, nor an agent that it runs
        (``_Run.stopped``). ``ended``: also whether the run that called this one is over for another
        reason. A caller with a journal of its own is not seen."""
        started = state.started
        while started is not None and started.parent_run_id is not None:
            events = [r.event for r in await self.journal.load(started.parent_run_id)]
            if not events:
                return False
            if any(isinstance(event, CancelRequested) for event in events):
                return True
            last = events[-1]
            if isinstance(last, RunFinished) and (
                ended or last.stop_reason is StopReason.CANCELLED
            ):
                return True
            first, ended = events[0], False
            started = first if isinstance(first, RunStarted) else None
        return False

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
          (an equal share of it, when several agents run side by side). One that used that up is not
          over: the other run goes on with it when it has more to give, also after a
          ``raise_limits`` of its own. The other limits are each agent's own.
        * **A run that waits** (for an approval, for a person to say what a cut-off call did,
          or for its provider) pauses the other run with the same ``stop_reason``.
          ``RunResult.waiting_children`` names it: continue it with this agent, then the other
          run.
        * **A run that ends without an answer** (a limit of its own, an error, a refusal) is an error
          result, which says what the run had already done. When that changed the outside world,
          another call of this tool in the same run needs a person's decision, since the model
          may ask for the same work again.
        * **A cancel** (``arun(cancel=)``) reaches this agent's run, and ends both. The other
          run's log holds it first.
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

    async def _until_set(self, cancel: asyncio.Event) -> None:
        """``until_set``, as a method: a replay has a cancel of its own."""
        await until_set(cancel)

    def _lease(self, run_id: str) -> AbstractAsyncContextManager[None]:
        if isinstance(self.journal, LeasingJournal):
            return self.journal.lease(run_id)
        return _local_lease(self.journal, run_id)

    # ---- the decision (pure) ----------------------------------------------------------

    def _limits(self, state: RunState) -> RunLimits:
        """The limits the run is driven under: the stricter of those its log recorded when it
        started and this Agent's own (ADR 0007 B), but for a limit the caller raised since. A
        log written before limits were recorded has none, so this Agent's apply."""
        return state.limits_under(self.limits)

    def _decide(
        self,
        state: RunState,
        *,
        cancelled: bool,
        counted: _Counted | None = None,
        now: float | None = None,
    ) -> Action:
        return self._decide_step(state, cancelled=cancelled, counted=counted, now=now)[1]

    def _decide_step(
        self,
        state: RunState,
        *,
        cancelled: bool,
        counted: _Counted | None = None,
        now: float | None = None,
    ) -> tuple[_DecisionStep, Action]:
        """What happens next, and the step of ``_DECISION_ORDER`` that decided it. Pure: it
        reads only the state, the Agent's settings and what it is given. ``counted``: what the
        provider said about the size of the next request, once a first answer
        (``CallModel.count``) asked for it. ``now`` (Unix seconds): whether an idempotency key is
        too old to use again; None: no key is."""
        limits = self._limits(state)
        turn = state.last_turn
        if turn is not None:
            declined = _declined(turn)
            if declined is not None:  # never act on a reply that was declined or filtered
                return "refused", declined
            if not turn.calls and turn.feedback is None:
                again = self._send_back(state, turn, limits, cancelled=cancelled)
                if again is not None:
                    return "send_back", again
                return "final", self._final(turn)  # kept even when its cost is unknown
        failure = state.model_failure
        if failure is not None and not failure.retryable and not failure.too_long:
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
            stuck = (
                state.cut_off_calls() if stop is not None else self._waiting_on_person(state, now)
            )
            if stop is not None and stop[0] == "budget":
                # An agent that used up what it was given goes on once this budget is raised.
                stuck = tuple(c for c in stuck if c.id not in state.short_children)
            if stuck:
                return "cut_off", AwaitOutcome(
                    turn.number,
                    stuck,
                    cancel=cancelled and not state.cancel_requested,
                    stopping=_stopping(*stop) if stop is not None else None,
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
            undecided = tuple(
                c for c in self._undecided(state, turn) if self._never_runs(state, c) is None
            )
            if undecided:
                return "approval", AskApproval(turn.number, undecided)
            passed = self._reply_needs_more(state, turn.pending)
            if passed is not None:
                return "share", passed
            return "run_tools", RunTools(turn.number, turn.pending)
        if state.share_usd is not None:
            following = self._next_call(state, limits, counted)[1]
            passed = self._past_share(state, self._most_of_next(state, following))
            if passed is not None:
                return "share", passed
        if limits.max_turns is not None and len(state.turns) >= limits.max_turns:
            used = f"used all {limits.max_turns} model calls"
            return "max_turns", Finish(StopReason.MAX_TURNS, error=used)
        if state.unanswered_requests >= MODEL_ATTEMPTS:  # the breaker (ADR 0007 A)
            return "breaker", Finish(StopReason.ERROR, error=_breaker_note(state))
        return self._next_call(state, limits, counted)

    def _stop(
        self, state: RunState, limits: RunLimits, *, cancelled: bool
    ) -> tuple[_DecisionStep, Finish] | None:
        """How the run must end now, before any other step, and the step that says so, or
        None: a budget whose spend can no longer be told, a cancel, a budget spent (ADR 0007
        decision order, 5 to 7), a hook or a tool that stopped the run, too many tool calls.

        ``_decide`` ends the run with it only once no call is cut off: it pauses for those
        first (CORE-5), and the pause names them. So the reason never has a cut-off call to
        mention."""
        if limits.budget_usd is not None and not state.cost_known:
            return "cost_unknown", Finish(StopReason.ERROR, error=self._unknown_cost(state))
        if cancelled:
            return "cancelled", Finish(StopReason.CANCELLED)
        if limits.budget_usd is not None and used_up(state.cost_usd, limits.budget_usd):
            spent = f"spent ${state.cost_usd:.6f} of the ${limits.budget_usd:g} budget"
            return "budget", Finish(StopReason.BUDGET, error=spent)
        if state.share_usd == NOTHING:
            return "budget", Finish(StopReason.BUDGET, error=NOT_STARTED)
        asked = state.stop_request
        if asked is not None:
            return "stop_run", Finish(asked.stop_reason, error=asked.reason)
        most = limits.max_tool_calls
        if most is not None and state.tool_calls_asked > most:
            many = f"the model asked for {state.tool_calls_asked:,} tool calls, over the "
            many += f"max_tool_calls={most:,} of a run, so no more of them run"
            return "max_tool_calls", Finish(StopReason.MAX_TOOL_CALLS, error=many)
        return None

    def _past_share(self, state: RunState, most: float | None) -> Finish | None:
        """The end of a run that has a share of its caller's budget (``_shares.py``) and whose next
        call, which can cost ``most``, could take it past that. None: it has none, the call fits,
        or nobody can say what the call can cost."""
        share = state.share_usd
        if share is None or most is None or fits(state.cost_usd + most, share):
            return None
        return Finish(
            StopReason.BUDGET,
            error=f"spent ${state.cost_usd:.6f} of the ${share:g} it has while other agents run "
            f"beside it, and its next call can cost ${most:.6f}",
        )

    def _reply_needs_more(self, state: RunState, pending: tuple[ToolCall, ...]) -> Finish | None:
        """The end of a run that has a share of its caller's budget, when the calls that are left
        of a reply need more than that: only its caller has more, once the others are done. None:
        it has no share, or some of them can still run or be asked how they stand. While an agent
        of its own waits for somebody, the run does too, and keeps what that agent holds."""
        if state.share_usd is None or self._waits_for_others(state):
            return None
        next_up = self._batches(list(pending))[0]  # as in _in_turns: these start before any other
        owner = first_copies(state.turns[-1].calls, self.toolbox)
        others = [
            call
            for call in next_up
            if call.id not in state.short_children
            and owner.get(call.id, call).id not in state.short_children
        ]
        if not others:
            return Finish(
                StopReason.BUDGET,
                error=f"spent ${state.cost_usd:.6f} of the ${state.share_usd:g} it has while other "
                "agents run beside it, and an agent it runs needs more",
            )
        too_dear = [self._past_share(state, self._most_of_tool(state, call)) for call in others]
        return too_dear[0] if all(too_dear) else None

    def _most_of_next(self, state: RunState, following: Action) -> float | None:
        """The most the model call ``following`` can cost, for a run that is about to make it. A
        provider tries again by itself, and each attempt may be billed, so all of them count."""
        most: float | None = None
        if isinstance(following, CallModel):
            most = self._reservation(state, self._request(state))
        elif isinstance(following, Compact) and self.compaction is not None:
            asked = self._summary_request(state, self.compaction, following)
            if asked is None:  # not even a cut one fits: no call is made
                return None
            most = self._reservation(state, asked, following.through + 1)
        return most * self._attempts if most is not None else None

    def _most_of_tool(self, state: RunState, call: ToolCall) -> float | None:
        """The most ``call`` can cost, when its tool says so. None too for a call whose agent
        waits: that is asked how it stands first."""
        tool = self.toolbox.get(call.name)
        return tool.max_cost_usd if tool is not None and call.id not in state.child_waits else None

    def _send_back(
        self, state: RunState, turn: Turn, limits: RunLimits, *, cancelled: bool
    ) -> SendBack | None:
        """Ask again for an answer that does not match ``output_type``, or None: it does match, it
        was cut off or empty, ``output_retries`` is used up, or the run may make no other model
        call. Then the answer ends the run, as it would have without retries."""
        tried = sum(earlier.feedback is not None for earlier in state.turns)
        if self.output_type is None or tried >= self.output_retries:
            return None
        answer = turn.response.message.content or ""
        if self._final(turn).reason is not StopReason.ERROR or not answer.strip():
            return None
        if limits.max_turns is not None and len(state.turns) >= limits.max_turns:
            return None
        if self._stop(state, limits, cancelled=cancelled or state.cancel_requested) is not None:
            return None
        problem = feedback(self.output_type, answer)
        return SendBack(turn.number, problem) if problem is not None else None

    def _next_call(
        self, state: RunState, limits: RunLimits, counted: _Counted | None
    ) -> tuple[_DecisionStep, Action]:
        """The last steps: the next request is sent when it fits, a summary makes room when it
        does not or soon will not, and otherwise the run ends (ADR 0009, ADR 0011).

        A summary that the policy asks for early is chosen from the log alone. One that is
        bought because the request would not fit waits for the provider's count, when it can
        count: a summary costs money and detail, and the count is free. The choice is
        then on record (``compaction_requested``), so a resumed run builds on the same one."""
        refused = _no_room(state)
        step = self._with_room(state, limits, counted, refused)
        if step[0] == "context_full" and refused is not None and _given_more_room(state):
            # The caller says that the window is larger: the server may say so too.
            return self._with_room(state, limits, counted, None)
        return step

    def _with_room(
        self, state: RunState, limits: RunLimits, counted: _Counted | None, refused: str | None
    ) -> tuple[_DecisionStep, Action]:
        """``_next_call``, when the model said that it has no room (``refused``: how) or did
        not."""
        limit = limits.max_context_tokens
        if limit is None:
            if refused is not None:
                return "context_full", Finish(StopReason.CONTEXT_FULL, error=refused)
            return "call_model", CallModel()
        measured = self._measured(state, self._request(state), None)
        fits, tokens = self._fits(state, measured, limit, room=self._reply_room)
        exact = counted.tokens if counted is not None else None
        if exact is not None:
            tokens = exact + self._reply_room
        ask = refused is None and not fits and counted is None and self._can_count
        too_long = refused is not None or (not ask and tokens > limit)
        summary = self._next_compaction(
            state, measured, limit, too_long=too_long, refused=refused is not None
        )
        if isinstance(summary, Compact):
            return "compact", summary
        if ask:
            return "call_model", CallModel(count=True)
        if too_long:
            full = refused or _over_limit(tokens, self._reply_room, limit)
            if summary is not None:
                full = f"{full}; no summary made room: {summary}"
            return "context_full", Finish(StopReason.CONTEXT_FULL, error=full)
        guessed = not fits and exact is None
        return "call_model", CallModel(estimate=tokens if guessed else None)

    @property
    def _reply_room(self) -> int:
        """The part of ``max_context_tokens`` kept for the reply: a server counts it with the
        request (CTX-N2). Nothing without ``max_output_tokens``: how long a reply may be is
        then not known here."""
        return self.max_output_tokens or 0

    def _fits(
        self,
        state: RunState,
        measured: _Measured,
        limit: int,
        *,
        room: int,
        turn: int | None = None,
    ) -> tuple[bool, int]:
        """Whether a request surely fits ``limit`` with ``room`` for its reply, at one token
        per byte that nobody counted yet; and its size with that room, the careful estimate's
        when it does not surely fit. ``turn``: as for ``_measured``."""
        request, previous, usage = measured
        most = estimate_tokens(request, previous=previous, usage=usage).most + room
        if most <= limit:
            return True, most
        careful = careful_tokens(request, previous=previous, usage=usage)
        if previous is None:
            careful = min(careful, self._counted_by_others(state, request, turn) or careful)
        return False, careful + room

    def _counted_by_others(
        self, state: RunState, request: ModelRequest, turn: int | None
    ) -> int | None:
        """The size of ``request`` by the counts of the models behind a router, or None when the
        last two replies hold no such counts. They answer under names of their own, and a count
        by one tokenizer proves nothing for the next. But the two that answered last are the
        best guess of what comes next, so the larger of their counts, a quarter more, and a
        careful size for what is new is an estimate, as good as one from the bytes alone, and
        the agent warns of it the same way (CTX-N7)."""
        turns = state.turns[:turn]
        if len(turns) < _ROUTER_REPLIES:
            return None
        sizes: list[int] = []
        for end in range(len(turns) - _ROUTER_REPLIES + 1, len(turns) + 1):
            asked, previous, usage = self._from_reply(state, request, turns[:end])
            if previous is None or usage is None:
                return None
            sizes.append(careful_tokens(asked, previous=previous, usage=usage))
        return math.ceil(max(sizes) * _ROUTER_MARGIN)

    def _room_for_a_repeat(self, state: RunState) -> int | None:
        """How many tokens an earlier result may take when it stands in for a call that is held
        back: all of a reply's together at most half of the conversation's room. One that filled
        it would be summarized away again before the model could ask once more."""
        limit, turn = self._limits(state).max_context_tokens, state.last_turn
        if limit is None or turn is None:
            return None
        return max(0, limit - self._reply_room) // (2 * max(1, len(turn.calls)))

    def _next_compaction(
        self,
        state: RunState,
        measured: _Measured,
        limit: int,
        *,
        too_long: bool,
        refused: bool,
    ) -> Compact | str | None:
        """The summary to ask for instead of sending the next request (``measured``) now, or
        why there is none to ask for. None for an agent that does not compact."""
        settings = self.compaction
        if settings is None:
            return None
        largest = settings.summary_tokens(limit - self._reply_room)

        def fires() -> bool:
            return settings._fires(
                state,
                _estimate(*measured),
                max_context_tokens=max(1, limit - self._reply_room),
                summary_tokens=largest,
                price=self._price(self._wire_model),
                summary_rereads=_summary_rereads(measured[0]),
            )

        def ask(through: int, cut: bool, most: int) -> Compact | None:
            asked = self._summary_request(state, settings, Compact(through, most, cut=cut))
            if asked is None:
                return None
            size = self._measured(state, asked, through + 1)
            surely, tokens = self._fits(state, size, limit, room=most, turn=through + 1)
            if cut and refused and size[2] is not None:
                # The server has shown where its window ends, and it counted what it puts around
                # a prompt with the last call. With the margin for that once more, not even a
                # request it took would seem to fit.
                tokens -= _MARGIN_TOKENS
            if tokens > limit:
                return None
            return Compact(through, most, estimate=None if surely else tokens, cut=cut)

        return next_compaction(
            settings,
            state,
            summary_tokens=largest,
            fires=fires,
            ask=ask,
            too_long=too_long,
            refused=refused,
        )

    def _unknown_cost(self, state: RunState) -> str:
        replies = [
            event
            for event in state.events
            if isinstance(event, ModelResponded | ContextCompacted)
            or (isinstance(event, CompactionFailed) and event.replied)
        ]
        if any(reply.cost_usd is None for reply in replies):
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

    def _waiting_on_person(self, state: RunState, now: float | None) -> tuple[ToolCall, ...]:
        """Calls that were cut off and may not simply run again: only a person can say what
        they did. An idempotent tool runs again with the same key, a few times at most, and
        only while its receiver still remembers the key."""
        return tuple(
            c
            for c in state.cut_off_calls()
            if c.id not in state.child_waits  # its agent's log says what it did
            and (
                c.id in state.outcome_requests
                or not (self._idempotent(c) and state.starts_in_vain(c.id) < IDEMPOTENT_ATTEMPTS)
                or self._key_too_old(state, c, state.started_calls[c.id].idempotency_key, now)
            )
        )

    async def _count_starts(self, state: RunState) -> None:
        """Before a decision about ``state``: look up how many starts of a call that runs an agent came
        to nothing. The process can end while a healthy agent works, at each deploy, say, and such a
        start is no reason to give up on it."""
        for call in state.cut_off_calls():
            tool = self.toolbox.get(call.name)
            if not isinstance(tool, AgentTool) or state.attempts[call.id] < IDEMPOTENT_ATTEMPTS:
                continue
            if call.id in state.in_vain or call.id in state.outcome_requests:
                continue
            key = state.started_calls[call.id].idempotency_key
            starts = state.start_times.get(call.id, [None] * state.attempts[call.id])
            state.in_vain[call.id] = await tool.in_vain(key, starts)

    def _waits_for_others(self, state: RunState) -> bool:
        """Whether an agent that a call runs waits for somebody: a person, its provider, another
        driver. One that only used up what it was given waits for nobody but this run, which goes
        on with it once every other call of the reply has its result (``_shares.py``)."""
        return not state.child_waits.keys() <= state.short_children

    def _after_half_done(self, state: RunState, call: ToolCall, turn: Turn) -> bool:
        """Whether an earlier turn's call to the same tool failed after it had changed the
        outside world. A model reads an error as "try again", so a person decides."""
        return state.half_done.get(call.name, turn.number) < turn.number

    def _key_too_old(self, state: RunState, call: ToolCall, key: str, now: float | None) -> bool:
        """Whether the receiver may have forgotten ``key`` by the time an attempt that starts
        now reaches it, so that it would act a second time. An attempt can take its whole
        timeout. A first use that the log gives no time for counts as too old."""
        tool = self.toolbox.get(call.name)
        if now is None or tool is None or tool.key_valid_s is None:
            return False
        if key not in state.key_first_used:
            return False  # its first use
        first = state.key_first_used[key]
        if first is None:
            return True
        # abs: a clock that is behind the one that wrote the record is no reason to trust it.
        return not abs(now - first) + tool.timeout_s <= tool.key_valid_s

    def _undecided(self, state: RunState, turn: Turn) -> tuple[ToolCall, ...]:
        """The calls that may not run before a person has decided about them, and nobody has.
        A call the log says was sent for approval still needs it, whatever the tool's flag says
        now; the fingerprint also refuses a resume after the flags changed."""
        repeated = self._repeated_side_effects(turn)
        cut = _cut_by_limit(state)  # never runs, so nobody is asked about it
        return tuple(
            c
            for c in turn.pending
            if c.id != cut
            and c.id not in state.decisions
            and out_of_view(state, c, self.toolbox) is None  # nor does this one
            and (
                self._needs_approval(c)
                or c.id in state.requested
                or c.id in repeated
                or self._after_half_done(state, c, turn)
                or self._tainted(state, c)
            )
        )

    def _never_runs(self, state: RunState, call: ToolCall) -> ToolOutcome | None:
        """The error that ``call`` ends with whatever a person says, because its arguments do
        not fit the tool: nobody is asked about it (T-21). None for any other call. One that
        was asked about, or that started, is judged as it was then."""
        if call.id in state.requested or call.id in state.started_calls:
            return None
        return self.toolbox.refusal(call)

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
        return bool(self.guard.check(state, call, self.toolbox.get(call.name), self.toolbox))

    def _idempotent(self, call: ToolCall) -> bool:
        tool = self.toolbox.get(call.name)
        return tool is not None and tool.idempotent

    # ---- the steps that touch the outside world ---------------------------------------

    def _request(
        self, state: RunState, *, last: bool = False, through: int | None = None
    ) -> ModelRequest:
        """The run's next model call, built from its log; ``last``: the call the last reply
        answered, built again; ``through``: with the turns up to this one only."""
        messages = self._sent_messages(state, len(state.turns) if last else None, through)
        replies = state.turns[:-1] if last else state.turns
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

    def _sent_messages(
        self, state: RunState, turn: int | None = None, through: int | None = None
    ) -> list[Message]:
        """``RunState.request_messages`` as this agent sends them: the taint gate's marks are in
        the request only, and the log keeps each result as it was."""
        messages = state.request_messages(turn, through=through, shown=self._shown_summary(state))
        if self.guard is not None:
            messages = self.guard.mark_messages(
                messages,
                outside=state.started.outside if state.started is not None else (),
                spoken=explained_by_a_person(state),
                stored=state.stored_outputs,
            )
        return messages

    def _shown_summary(self, state: RunState) -> Callable[[str, ContextCompacted], str] | None:
        """How a summary's text goes into the prompt: marked, when the taint gate marks text
        from outside and the summarized turns had read some."""
        guard = self.guard
        if guard is None or not state.compactions:
            return None
        return lambda text, compacted: guard.mark_summary(state, compacted, text)

    def _summary_request(
        self, state: RunState, settings: Compaction, action: Compact
    ) -> ModelRequest | None:
        """The call that asks for a summary of turns 1 to ``action.through``: the request that the
        turn after them answered or will, with the instruction behind it. Same system prompt,
        tools and messages, so it reads the provider's cache; the turns that are kept anyway
        are not sent. It asks for free text: no output schema, and no forced tool call. A server
        that writes the schema into the prompt then reads nothing from its cache (ADR 0011, 7).
        After a reply that called a tool, the next call for this summary allows none.

        ``action.cut``: with the last results cut to their ends; None when that makes no room: they
        are short, or the reply before them filled the window by itself."""
        request = self._request(state, through=action.through)
        messages: Sequence[Message] = request.messages
        if action.cut:
            shorter = cut_last_results(messages)
            filled = state.turns[action.through - 1].response.finish_reason == _WINDOW
            if shorter is None or filled:
                return None
            messages = shorter
        choice = "auto" if self._forces_a_call() else request.tool_choice
        if called_a_tool(state.failed_summaries):
            choice = "none"
        return request.model_copy(
            update={
                "messages": (*messages, UserMessage(content=settings.instruction)),
                "max_output_tokens": action.most,
                "response_format": None,
                "tool_choice": choice,
            }
        )

    async def _count(self, state: RunState) -> _Counted:
        """Ask the provider how many tokens the next request holds. It costs nothing and changes
        nothing, so it is not in the log; a resumed run asks again. No answer is no reason to
        stop: the careful estimate decides then. Nor is one that takes too long: a count that
        hangs would hold the run and its lease (CTX-N8)."""
        provider = self.provider
        assert isinstance(provider, CountingProvider)  # _can_count
        most = min(COUNT_TIMEOUT_S, self.hook_timeout_s or COUNT_TIMEOUT_S)
        try:
            async with asyncio.timeout(most) as clock:
                tokens = await provider.count_tokens(self._request(state))
        except TimeoutError as exc:
            late = f"no answer in {most:g} s" if clock.expired() else _describe(exc)
            logger.warning(
                "the provider could not count the next request, so its size is estimated: %s", late
            )
            return _Counted(None)
        except Exception as exc:
            _log_failure(
                logging.WARNING,
                "the provider could not count the next request, so its size is estimated: %s",
                exc=exc,
                log=logger,
            )
            return _Counted(None)
        usable = type(tokens) is int and 0 < tokens <= _MAX_COUNT
        return _Counted(tokens if usable else None)

    @property
    def _can_count(self) -> bool:
        return isinstance(self.provider, CountingProvider)

    async def _compact(self, run: _Run, action: Compact) -> None:
        """Ask the model for a summary and store it. Written down first, like every model call,
        so a crash can lose the reply but never the fact that one was paid for. The reply is
        only read: a tool call in it never runs."""
        state, settings = run.state, self.compaction
        assert settings is not None  # nothing decides to compact without it
        turn = len(state.turns) + 1
        request = self._summary_request(state, settings, action)
        assert request is not None  # it was decided on
        request_hash = call_hash(request)
        await run.append(
            CompactionRequested(
                turn=turn,
                through_turn=action.through,
                reserved_usd=self._reservation(state, request, action.through + 1),
                attempt_id=uuid.uuid4().hex,
            )
        )
        started = time.perf_counter()
        try:
            response = await self.provider.complete(request)
        except ProviderError as exc:
            failed = _failed(turn, exc)
            await run.append(
                CompactionFailed(
                    turn=turn,
                    error=failed.error,
                    status=failed.status,
                    retryable=failed.retryable,
                    lost_attempts=failed.lost_attempts,
                    replied=False,
                    usage=None,
                    cost_usd=None,
                    model=None,
                    request_hash=request_hash,
                )
            )
            return
        usage = _plausible(response.usage)
        cost = self._cost(response, usage)
        why = why_unusable(response)
        if why is not None:
            await run.append(
                CompactionFailed(
                    turn=turn,
                    error=why,
                    status=None,
                    retryable=False,
                    lost_attempts=min(response.lost_attempts, _MAX_COUNT),
                    replied=True,  # it was paid for, whatever it is worth
                    usage=usage,
                    cost_usd=cost,
                    model=_clean_or_none(response.model),
                    request_hash=request_hash,
                )
            )
            return
        await run.append(
            ContextCompacted(
                turn=turn,
                through_turn=action.through,
                summary=(_clean_message(response.message).content or "").strip(),
                actions=actions_done(
                    state,
                    action.through,
                    self.toolbox,
                    summary_tokens=action.most,
                ),
                usage=usage,
                cost_usd=cost,
                model=_clean_or_none(response.model),
                latency_ms=(time.perf_counter() - started) * 1000,
                lost_attempts=min(response.lost_attempts, _MAX_COUNT),
            )
        )

    def _paid_for_nothing(self, state: RunState, action: Compact) -> bool:
        """Whether the call for this summary is, to the letter, one of those since the last reply or
        summary whose reply was paid for and not usable. One that got no reply is tried again,
        since its server may be put right: if it was sent, it counts at its worst case, so the
        budget bounds such raises."""
        paid: set[str | None] = set()
        for event in reversed(state.events):
            if isinstance(event, ModelResponded | ContextCompacted):
                break
            if isinstance(event, CompactionFailed) and event.replied:
                paid.add(event.request_hash)
        if not paid or self.compaction is None:
            return False
        request = self._summary_request(state, self.compaction, action)
        return request is not None and call_hash(request) in paid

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
        broke = _what_broke(run, request, rendered)  # as well: a provider may edit the request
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
                prefix_break=broke,
                cost_by_model=self._cost_by_model(response, usage),
            )
        )
        _warn_of_break(run, request)
        self._check_cache_read(run)
        run.previous_render = rendered
        run.previous_request = request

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
                    await within(on_delta(run_id, turn, item), self.hook_timeout_s, "on_delta")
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

    def _reservation(
        self, state: RunState, request: ModelRequest, turn: int | None = None
    ) -> float | None:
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
        tokens_in = self._reserved_input(state, request, turn, may_fall_back=len(serving) > 1)
        reserved = 0.0
        for before, prices in enumerate(serving):
            read = tokens_in + before * most_out
            reserved += max(price.ceiling(read, most_out) for price in prices)
        return reserved if math.isfinite(reserved) else None

    def _reserved_input(
        self, state: RunState, request: ModelRequest, turn: int | None, *, may_fall_back: bool
    ) -> int:
        """The most prompt tokens ``request`` can hold (L-C16). When another model may read
        it, the last request's count bounds nothing, since tokenizers differ: every byte of
        the whole request then counts as a token."""
        size = estimate_tokens(request) if may_fall_back else self._size(state, request, turn)
        return size.most

    def _size(
        self, state: RunState, request: ModelRequest, turn: int | None = None
    ) -> TokenEstimate:
        """How many tokens ``request`` can hold (see ``_measured``)."""
        return _estimate(*self._measured(state, request, turn))[0]

    def _measured(self, state: RunState, request: ModelRequest, turn: int | None) -> _Measured:
        """What the size of ``request``, a call of this run, is worked out from: what the
        provider counted for the last reply's call (or, for a summary, the call of ``turn``),
        when this one continues it, and what is new. When another model answered that one, or
        nothing continues, the whole request is estimated from its bytes.

        A forced tool choice that has just become "auto" changes the settings, not the
        conversation. The few tokens a server adds for one or the other are within the
        margin, so the request is measured as if the choice had stayed. So is a summary call,
        and as if it had the output schema it leaves out. The last call is built again as it was
        sent, the taint gate's marks included, or this request would never seem to continue it."""
        turns = state.turns[:turn]
        if not turns:
            return request, None, None
        last = turns[-1]
        counted_by = last.response.model
        if counted_by is not None and not _same_model(counted_by, self._wire_model):
            return request, None, None
        return self._from_reply(state, request, turns)

    def _from_reply(self, state: RunState, request: ModelRequest, turns: list[Turn]) -> _Measured:
        """``request`` measured from what was counted for the last of ``turns``, whoever answered
        it (see ``_measured``)."""
        last = turns[-1]
        sent = self._tool_choice_after(state, turns[:-1])
        request = request.model_copy(
            update={"tool_choice": sent, "response_format": self._response_format}
        )
        previous, usage = _last_call(
            state, request, last.number, sent_for=lambda n: self._sent_messages(state, n)
        )
        return request, previous, usage

    def _serving_prices(self) -> list[list[Price]] | None:
        """The prices of the models one call may bill, in the order they would run: the
        model it is sent to, then each server-side fallback the provider turned on
        (``provider.fallbacks``). An entry with several prices is one model, not known
        which: ``"default"`` lets the API pick, so it can be any other model in ``prices=``.
        The agent's own model under another name (a dated one) is no other model: its price
        says nothing about the fallback's. None when one of them has no price."""
        price = self._price(self._wire_model)
        if price is None:
            return None
        serving = [[price]]
        fallbacks = self._fallbacks
        if fallbacks == "default":
            own = (self.model, self._wire_model)
            others = [
                other
                for name, other in self.prices.items()
                if not any(_same_model(name, model) for model in own)
            ]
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
        the agent's own model string. When prices= does know the model that answered, at
        several prices that differ, the sent model's price is not an answer: it is None."""
        if response.usage_by_model:  # the parts add up to usage, so each one is plausible
            parts = []
            for part in response.usage_by_model:
                price = self._price(part.model)
                if price is None:
                    self._say_unpriced(part.model, "part of a call")
                    return None
                parts.append((part.model, part.usage, price))
            return parts
        answered = response.model
        if (
            answered is not None
            and self._priced_as(answered) is None
            and _names_of(self.prices, answered)
        ):
            self._say_unpriced(answered, "a call")
            return None
        names = (answered, self._wire_model, self.model)
        found = (self._priced_as(n) for n in names if n is not None)
        name = next((n for n in found if n is not None), None)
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
        if answered is None or _same_model(answered, priced_as):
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
        """The price for a model a provider named (see ``_priced_as``)."""
        name = self._priced_as(model)
        return None if name is None else self.prices[name]

    def _priced_as(self, model: str) -> str | None:
        """The name in ``prices=`` that ``model`` is priced under, or None (``_priced_as``)."""
        return _priced_as(self.prices, model, (self._wire_model, self.model))

    def _say_unpriced(self, model: str, served: str) -> None:
        names = _names_of(self.prices, model)
        several = f"several prices for it that differ ({', '.join(map(repr, names))})"
        _warn_once(
            ("unpriced part", model),
            "model %r served %s, and prices= has %s, so what the call cost is unknown. Add a "
            "price for %r.",
            model,
            served,
            several if names else "no price for it",
            model,
        )

    def _cost_by_model(self, response: ModelResponse, usage: Usage | None) -> tuple[ModelCost, ...]:
        """What each model of a call that several served used and cost, for the log (C-11). A
        cost the provider reported is the whole call's, so then nobody knows the parts'."""
        if usage is None:
            return ()
        parts = []
        for part in response.usage_by_model:
            price = self._price(part.model) if response.cost_usd is None else None
            cost = price.cost(part.usage) if price is not None else None
            known = cost if cost is not None and math.isfinite(cost) else None
            parts.append(ModelCost(model=clean_text(part.model), usage=part.usage, cost_usd=known))
        return tuple(parts)

    def _check_cache_read(self, run: _Run) -> None:
        """Warn, once per model, when calls that repeated a prompt long enough to be cached
        read nothing of it back (C-1). Each such prompt was paid for in full again. Counted
        from the log: the provider itself said how long the repeated prompt was, and how much
        of it came from the cache."""
        cache, turns = self._cache, run.state.turns
        if cache is None or not turns:
            return
        misses = 0
        for before, now in zip(reversed(turns[:-1]), reversed(turns), strict=False):
            if not _read_nothing(before.response, now.response, cache.minimum):
                break
            misses += 1
        if misses < cache.misses:
            return
        repeated = _one_prompt(turns[-2].response)
        assert repeated is not None  # _read_nothing saw it
        _warn_once(
            ("cache read nothing", self._wire_model),
            "prompt cache: call %d of run %r sent model %r the whole prompt of the call before "
            "it again, %s tokens, and read nothing from the cache (cache_read_tokens 0), the "
            "%s such call in a row. A prompt of %s tokens or more should be cached, so it was "
            "paid for in full again: the entry expired between the calls, the server does not "
            "cache or does not say what it reads, or something between here and the model "
            "changes the prompt. Shown once per model.",
            len(turns),
            run.run_id,
            self._wire_model,
            f"{repeated:,}",
            _ordinal(misses),
            f"{cache.minimum:,}",
        )

    async def _ask_approval(self, run: _Run, action: AskApproval) -> bool:
        """Decide every call in ``action``. False means the run pauses for a person: nobody was
        given to ask, or ``approve()`` did not answer in time. No answer is not a no, and a pause
        lets go of the lease and keeps the question. Also False: a cancel came, and nobody is asked
        about the other calls."""
        if self.approve is None:
            await self._request_approvals(run, action.turn, action.calls)
            return False
        for index, call in enumerate(action.calls):
            if index and _is_set(run.cancel):
                return False  # no pause either: the next decision reads the cancel
            asked = self.approve(call, run.context(call, action.turn))
            try:
                answer = await within(asked, self.hook_timeout_s, "approve()")
            except HookTimeout as late:
                logger.warning(
                    "run %r pauses for a person, because nobody decided call %r (%s): %s",
                    run.run_id,
                    call.id,
                    call.name,
                    late,
                )
                await self._request_approvals(run, action.turn, action.calls[index:])
                return False
            what = f"what approve() returns for call {call.id!r} to {call.name!r}"
            await run.append(decided(call.id, answer, what))
        return True

    async def _request_approvals(self, run: _Run, turn: int, calls: Iterable[ToolCall]) -> None:
        for call in calls:
            if call.id not in run.state.requested:
                await run.append(ApprovalRequested(turn=turn, call=call))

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
        errors: list[Exception] = []
        agents = sum(isinstance(self.toolbox.get(call.name), AgentTool) for call in action.calls)
        for call in action.calls:
            # An agent that went on since, and waits again, is asked about again: its own log says
            # now what it needs, and the run would otherwise wait without a word (stop_reason None).
            asked = call.id in run.state.outcome_requests and call.id not in run.state.child_waits
            child = self.toolbox.get(call.name)
            shares = agents if isinstance(child, AgentTool) else 1
            ctx = run.context(call, action.turn, shares=shares)
            free: str | None = None
            if isinstance(child, AgentTool):
                if run.state.cancel_requested:
                    await child.stop(ctx)
                try:
                    free = await self._keep_from_acting(run.state, call, child, ctx)
                except Exception as exc:  # nobody needs asking: the next arun tries again
                    errors.append(exc)
                    continue
                if not run.state.cancel_requested and await self._stays_open(
                    run, call, action.turn, child, ctx, errors
                ):
                    continue
            seen = await self._look(call, ctx)
            unstarted = seen is None and await self._never_started(run.state, call, ctx)
            if seen is not None:
                if seen.waiting is None:  # its agent's run ended: nobody needs asking
                    await self._record(run, call, action.turn, seen, _of_last_start(run, ctx))
                    continue
                await self._write_costs(run, call, action.turn, seen)
            left = await self._settle_cut_off(run, call, action.turn, errors, asked=asked)
            if left is None:
                continue
            waiting = True
            if not asked:
                said = await self._last_words(run, call, ctx, errors)
                why = left.attempt or self._why_asking(run.state, call, action, said)
                note = "; ".join(filter(None, (why, left.check))) or None
                if isinstance(child, AgentTool):
                    note = _child_note(ctx, seen, note, unstarted=unstarted, free=free)
                await run.append(OutcomeRequested(turn=action.turn, call=call, note=note))
        _raise_first(errors, run.run_id)
        return waiting

    async def _keep_from_acting(
        self, state: RunState, call: ToolCall, child: AgentTool, ctx: ToolContext
    ) -> str | None:
        """Before this run stops: see to it that the agent ``call`` runs, when it has done nothing
        yet, never does anything, whoever goes on with its run (``AgentTool.never_start``, which says
        what is returned and raised). At a spent budget only one that never began, and only until
        there is more to give: any other has its own part of that budget. One that only ran short is
        ended for good too, or a process that was about to give it more could still go on with it."""
        stop = self._stop(state, self._limits(state), cancelled=state.cancel_requested)
        if stop is None:
            return None
        spent = stop[0] == "budget"
        if (
            await self._never_started(state, call, ctx)
            or await child.idle(ctx, kept=spent)
            or (not spent and await child.short(ctx) is not None)
        ):
            return await child.never_start(call, ctx, for_good=not spent)
        return None

    async def _put_off_again(self, run: _Run, turn: Turn) -> None:
        """Before the run ends at its budget: an earlier process kept some of its agents from acting,
        until there was more to give. One that had more, and was frozen right before it wrote that to
        the agent's log, would let the agent go on after this end. So write to that log first: the
        journal then refuses the late record. When that cannot be done (that process still has the
        lease of the agent's run, say), this raises, and the run stays open for another try. An agent
        that has gone on since is left out: its own log said how it stands (``_note_open_agents``)."""
        over = {run.key_of(call, turn.number) for call in turn.pending if call.id in run.ended}
        for wait in run.state.child_waits.values():
            if wait.note != NOT_STARTED:
                over.add(wait.run_id)
        for call in turn.pending:
            child, ctx = self.toolbox.get(call.name), run.context(call, turn.number)
            if call.id not in run.put_off or ctx.idempotency_key in over:
                continue
            if isinstance(child, AgentTool):
                await child.put_off(call, ctx)

    async def _stays_open(
        self,
        run: _Run,
        call: ToolCall,
        turn: int,
        child: AgentTool,
        ctx: ToolContext,
        errors: list[Exception],
    ) -> bool:
        """For a call that runs an agent, before a person is asked about it. True: that agent has
        used up what it was given, or was given nothing before it began, so nobody needs asking. The
        call stays open, and goes on when there is more to give: now, or after a raise of this run's
        budget, when that is spent."""
        stop = self._stop(run.state, self._limits(run.state), cancelled=False)
        short = await child.short(ctx) if stop is None or stop[0] == "budget" else None
        if short is None:
            return False
        cost, waits = short
        await run.spend(turn, call.id, [(cost, waits.run_id)], errors)
        await self._write_waits(run, turn, {call.id: waits}, errors)
        return True

    async def _settle_cut_off(
        self,
        run: _Run,
        call: ToolCall,
        turn: int,
        errors: list[Exception],
        *,
        asked: bool = False,
    ) -> _Unsettled | None:
        """Find out what a call that was cut off did, without a person. None: it has a result
        now, or a question of its own. Otherwise a person must say, and reads what is known.

        Its own attempt comes first. One left running in this process (a sync tool past its
        timeout) is waited for, up to its timeout, and how it ends is the call's outcome (ADR
        0007 I). Only when none runs here is the tool's check asked (``tool(verify=...)``):
        "no charge yet" would make the model call again beside a thread that is about to
        charge. Once a person was ``asked``, the check is not: they decide. ``errors`` gets
        what a hook raised over the check's words."""
        ctx = _of_last_start(run, run.context(call, turn))
        entry, ended = await self._left_running(call, ctx, wait=not asked)
        attempt: str | None = None
        if entry is not None:
            if ended is None:
                return _Unsettled(attempt=_STILL_RUNNING)
            if not ended.unknown:
                await self._record(run, call, turn, ended, ctx)
                entry.forget()
                return None
            entry.forget()  # its thread has ended, and how is still unknown
            why = _redact_urls(ended.output)  # the note is stored, as a result would be
            attempt = f"its thread ended after its timeout, still with an unknown outcome: {why}"
        verdict = None if asked else await self.toolbox.verify(call, ctx)
        if verdict is None:
            return _Unsettled(attempt)
        checked = after_cut_off(verdict, self._max_chars(call))
        if checked is None:
            unclear = ToolOutcome(output="", error="exception", duration_ms=0.0, unknown=True)
            seen = await self._shown_verdict(call, unclear, verdict, ctx, errors)
            return _Unsettled(attempt, could_not_tell(seen))
        await self._record(run, call, turn, checked.outcome, ctx, checked=checked)
        return None

    async def _shown_verdict(
        self,
        call: ToolCall,
        outcome: ToolOutcome,
        verdict: Verdict,
        ctx: ToolContext,
        errors: list[Exception],
    ) -> str | None:
        """The check's own words as the log may hold them beside ``outcome``: they can quote
        what an ``on_tool_result`` hook takes out of the result, so they go through the same
        hooks. None when it said nothing, or when a hook raised (kept in ``errors``)."""
        if not verdict.text:
            return None
        words = dataclasses.replace(outcome, output=verdict.text, full_output=None)
        try:
            return await self._shown(call, words, ctx)
        except Exception as exc:
            errors.append(exc)
            return None

    async def _last_words(
        self, run: _Run, call: ToolCall, ctx: ToolContext, errors: list[Exception]
    ) -> str | None:
        """How the last attempt of ``call`` failed, as the log may hold it, when this drive made
        that attempt. It goes through the hooks for the reason ``_shown_verdict`` gives."""
        outcome = run.unclear.get(call.id)
        if outcome is None:
            return None
        try:
            return cap(await self._shown(call, outcome, ctx), _NOTE_CHARS)
        except Exception as exc:
            errors.append(exc)
            return None

    async def _ask_who_is_right(
        self,
        run: _Run,
        call: ToolCall,
        outcome: ToolOutcome,
        verdict: Verdict,
        ctx: ToolContext,
        errors: list[Exception],
    ) -> None:
        """The tool says it succeeded and its check says that nothing happened: nobody knows, so
        the call gets no result and a person is asked, with what both of them said."""
        said: str | None = None
        found: str | None = None
        try:
            said = await self._shown(call, outcome, ctx)
        except Exception as exc:
            errors.append(exc)  # without the texts, which the hook may have had to clean
        else:
            found = await self._shown_verdict(call, outcome, verdict, ctx, errors)
        note = disagreement(found, said)
        await run.append(OutcomeRequested(turn=ctx.turn, call=call, note=note), hook_errors=errors)

    def _max_chars(self, call: ToolCall) -> int:
        tool = self.toolbox.get(call.name)
        return tool.max_output_chars if tool is not None else DEFAULT_MAX_OUTPUT_CHARS

    def _why_asking(
        self,
        state: RunState,
        call: ToolCall,
        action: AwaitOutcome,
        said: str | None,
    ) -> str | None:
        """What the person should know before checking (``outcome_requested.note``) about a
        call that no attempt left running in this process says anything about. ``said``: how the
        last attempt failed, when it was made by this drive."""
        if not self._idempotent(call):
            return said  # None is the usual case, which the pause itself explains
        starts, in_vain = state.attempts[call.id], state.starts_in_vain(call.id)
        key = state.started_calls[call.id].idempotency_key
        if in_vain >= IDEMPOTENT_ATTEMPTS:
            waited = len(state.waited_starts.get(call.id, ()))
            how = f"cut off {starts - waited} of them" if waited else "cut off each time"
            why = f"started {starts} times and {how}; another try will not help"
            if isinstance(self.toolbox.get(call.name), AgentTool):
                why = f"started {starts} times and cut off each time"
                why += f", and it got nothing done in the last {in_vain}"
        elif self._key_too_old(state, call, key, time.time()):
            why = self._forgotten_key(state, call, key)
        else:
            return action.stopping
        return f"{why}. The last one said: {said}" if said else why

    def _forgotten_key(self, state: RunState, call: ToolCall, key: str) -> str:
        """Why a cut-off call to an idempotent tool is not simply run again."""
        first, tool = state.key_first_used.get(key), self.toolbox.get(call.name)
        assert tool is not None and tool.key_valid_s is not None  # else the key is not too old
        when = "at an unknown time"
        if first is not None:
            when = datetime.fromtimestamp(first, UTC).strftime("on %Y-%m-%d at %H:%M:%S UTC")
        return (
            f"its idempotency key was first used {when}, and its receiver remembers a key for "
            f"{tool.key_valid_s:g} seconds only (key_valid_s), so running it again could do it "
            "twice"
        )

    async def _run_tools(self, run: _Run, action: RunTools, cancel: asyncio.Event | None) -> None:
        turn = action.turn
        # 1. Everything that needs no tool comes first: denials, repeats, then every hook. No call
        #    is marked as started until all of it has passed, so a hook that raises leaves
        #    no call looking cut off.
        ready: list[ToolCall] = []
        skipped: list[ToolFinished] = []
        held: list[tuple[ToolCall, str]] = []
        cut = _cut_by_limit(run.state)
        for call in action.calls:
            decision = run.state.decided.get(call.id)
            if decision is not None and not decision.approved:
                skipped.append(_tool_result(turn, call, denied_text(decision), "denied"))
                continue
            if call.id == cut:
                finish_reason = run.state.turns[turn - 1].response.finish_reason
                why = CUT_BY_WINDOW if finish_reason == _WINDOW else CUT_BY_LIMIT
                skipped.append(_tool_result(turn, call, why, "bad_arguments"))
                continue
            earlier = out_of_view(run.state, call, self.toolbox)
            if earlier is not None:  # a summary hid that it was done: say so, and do not do it
                share = self._room_for_a_repeat(run.state)
                skipped.append(held_back(turn, call, earlier, room=share))
                continue
            reason = await self._blocked(call, run.context(call, turn))
            if isinstance(reason, StopRun):  # nothing of the turn has started or been written
                why = clean_text(mask_known(reason.reason))
                await run.append(
                    StopRequested(turn=turn, stop_reason=reason.stop_reason, reason=why)
                )
                return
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
            raised: list[Exception] = []
            for call, reason in held:
                left = await self._settle_cut_off(run, call, turn, raised)
                if left is None:
                    continue
                note = (
                    f"a hook blocked running it again ({reason}); an earlier attempt may "
                    "have taken effect"
                )
                note = "; ".join(filter(None, (note, left.attempt, left.check)))
                if isinstance(self.toolbox.get(call.name), AgentTool):
                    ctx = run.context(call, turn)
                    seen = await self._look(call, ctx)
                    never = await self._never_started(run.state, call, ctx)
                    note = _child_note(ctx, seen, note, unstarted=never)
                await run.append(OutcomeRequested(turn=turn, call=call, note=note))
            _raise_first(raised, run.run_id)
            return
        for finished in skipped:
            await self._leave_agent(run, turn, finished.call_id)
            await run.append(finished)

        # 2. Run the rest, one batch after another: side effects one at a time, read-only
        #    calls next to each other at the same time (HN5). A side effect is announced
        #    (ToolStarted) right before it runs, and each result is stored the moment it is
        #    ready, so a crash loses no finished result. An exception from an observer
        #    (after_tool, on_event) waits until every call has its result: raising it at
        #    once would cut the other calls off mid-flight (CORE-10).
        errors: list[Exception] = []
        begun: set[str] = set()
        places = asyncio.Semaphore(self.max_parallel_tools or max(1, len(ready)))
        undecided = {c.id for c in self._undecided(run.state, run.state.turns[turn - 1])}

        def halted() -> bool:  # calls that have not started stay that way
            if _is_set(cancel) or run.result_hook_failed:
                return True
            # A stop of a tool or a hook, and what the calls before this one spent (HL-7).
            return self._stop(run.state, self._limits(run.state), cancelled=False) is not None

        waits: dict[str, WaitingChild] = {}  # by call id: agents that are not over
        unstarted: set[str] = set()  # those of them whose run is in no log

        async def run_one(call: ToolCall, side_by_side: int) -> None:
            tool = self.toolbox.get(call.name)
            shares = side_by_side if isinstance(tool, AgentTool) else 1
            ctx = run.context(call, turn, shares=shares, cancel=cancel)
            if call.id in undecided:
                # Nobody was asked, since its arguments do not fit. It does not run even if
                # they do now (a check may read a clock): that would skip the person.
                refused = self._never_runs(run.state, call) or _NOT_APPROVED
                await self._record(run, call, turn, refused, ctx, errors)
                return
            wait = run.state.child_waits.get(call.id)
            again = wait is not None and self._starts_over(run, call)
            if again and wait is not None and await self._still_waits(wait):
                waits[call.id] = wait
                return
            waited = wait is not None and not again  # it started, and is only asked again
            if isinstance(tool, AgentTool) and not await self._has_its_log(
                run, call, turn, tool, ctx, errors
            ):
                return
            if call.id in run.state.started_calls and wait is None:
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
            acts = tool is not None and tool.side_effect
            if (
                not waited
                and not acts
                and not await self._announce(run, call, turn, halted, errors)
            ):
                begun.discard(call.id)  # it never ran
                return
            if tool is not None and tool.side_effect and not waited:
                if halted():  # it came while this call waited to start (a back-off)
                    return
                if again and not (tool.idempotent or tool.acts_last):
                    # Its wait is from a version that let every tool start again.
                    await self._ask_instead(run, call, turn, _MAY_NOT_RUN_TWICE, errors)
                    return
                if not ctx._nothing_yet and self._key_too_old(
                    run.state, call, ctx.idempotency_key, time.time()
                ):
                    # The hooks or a back-off took long, or this is a copy of a call that ended
                    # before the run was left alone. No person is needed for a copy.
                    if call.id not in run.state.started_calls:
                        copy_held = _tool_result(turn, call, _OLD_COPY, "blocked")
                        await run.append(copy_held, hook_errors=errors)
                        return
                    why = self._forgotten_key(run.state, call, ctx.idempotency_key)
                    await self._ask_instead(run, call, turn, why, errors)
                    return
                started = ToolStarted(
                    turn=turn,
                    call_id=call.id,
                    name=call.name,
                    idempotency_key=ctx.idempotency_key,
                    # Random per start: two drivers that reach this call write different
                    # records, so the journal refuses the second before its tool runs.
                    attempt_id=uuid.uuid4().hex,
                )
                if not await self._announce(run, call, turn, halted, errors, started):
                    begun.discard(call.id)
                    return
                run.started_here.add(call.id)
            ctx._costs.at_once = run.at_once  # what it reports is stored now, not with its result
            try:
                outcome = await self._toolbox_for(call, run.state).run(call, ctx)
            finally:
                ctx._costs.at_once = None
            _warn_of_a_dear_call(run.state, call, outcome)
            _warn_of_a_lost_attempt(run.state, call, outcome)
            if outcome.unknown:  # no result: the call stays open, and the next step decides
                await self._write_costs(run, call, turn, outcome, errors)
                if outcome.waiting is not None:
                    waits[call.id] = outcome.waiting.child
                    if not outcome.waiting.started:
                        unstarted.add(call.id)
                    if outcome.waiting.raised is not None:
                        errors.append(outcome.waiting.raised)
                else:
                    run.unclear[call.id] = outcome
                    if outcome.asks:
                        said = await self._last_words(run, call, ctx, errors)
                        why = (
                            f"{_CALLED_ANOTHER}. The tool said: {said}" if said else _CALLED_ANOTHER
                        )
                        await self._ask_instead(run, call, turn, why, errors)
                return
            await self._record(run, call, turn, outcome, ctx, errors)

        results = run.state.turns[turn - 1].results

        async def run_in_order(group: list[ToolCall], side_by_side: int) -> None:
            for call in group:
                queued = places.locked()
                async with places:
                    if queued and halted():  # it came while this call waited for a free place
                        return
                    begun.add(call.id)
                    await run_one(call, side_by_side)
                if call.id not in results:
                    return  # cut off: no later copy starts under its key until it has a result

        # One call alone gets all that is left, and nothing beside it can be given the same.
        shared = self._limits(run.state).budget_usd is not None and len(ready) > 1
        if run.cut_off_turn == turn and shared:
            await self._note_open_agents(run, turn, ready, errors)
        ran: list[ToolCall] = []
        for batch in self._in_turns(run, turn, ready):
            # Asked before the first batch too: the hooks may have taken long to answer.
            if halted():
                break  # these calls stay unstarted: the next step, or the next arun, sees to them
            left_out = any(c.id not in results and c.id not in begun for c in ran)
            if left_out and self.sequential_side_effects and any(map(self._side_effect, batch)):
                break  # a paid read did not fit beside the others: it comes before this one
            run.cut_off_turn = None
            agents = sum(isinstance(self.toolbox.get(c.name), AgentTool) for c in batch)
            run.unasked = run.unasked and run.state.child_waits.keys().isdisjoint(_ids(batch))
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
            unknown = [c for c in batch if c.id not in results and self._side_effect(c)]
            if unknown and (self.sequential_side_effects or not begun.isdisjoint(_ids(unknown))):
                break  # nobody knows what it did: no later call of the reply acts on a guess
            if waits:
                break  # an agent is not over: no later call acts without its result
            if self._stop(run.state, self._limits(run.state), cancelled=False) is not None:
                break  # what these calls spent ends the run: the rest never start
        # A wait in the log says that the agent's run was there. If it never got that far, the
        # next arun is to start it, and not to ask a person where its log went (_has_its_log).
        there = {call_id: child for call_id, child in waits.items() if call_id not in unstarted}
        await self._write_waits(run, turn, there, errors)
        _raise_first(errors, run.run_id)

        # 3. To TaskGroup, a task that ends by cancelling itself (a tool that re-raises a
        #    CancelledError it caught) is cancelled, not failed, so it can end without a
        #    result. A read-only call would then run again at every step, forever: record
        #    it. A side effect stays open, and the next step treats it as cut off.
        for call in ran:
            if (
                call.id in begun
                and call.id not in results
                and call.id not in waits
                and not self._side_effect(call)
            ):
                await run.append(_tool_result(turn, call, CANCELLED_INSIDE, "exception"))

    def _starts_over(self, run: _Run, call: ToolCall) -> bool:
        """Whether a call whose agent waits goes on by running from the top. One that is an agent
        (``as_tool``) is only asked how it stands. A tool of the application's own that asked an agent
        is started again, with all it does before that, so it is a start like any other: in the log,
        and under the rules for one that is cut off."""
        return not isinstance(self.toolbox.get(call.name), AgentTool)

    async def _still_waits(self, wait: WaitingChild) -> bool:
        """Whether the agent that a tool of the application's own had asked still waits for a person,
        by its log, or each agent that it waits for does. The tool is then not started: it would do
        its first steps once more, each time somebody looks, and come to the same wait. False when it
        can go on, when the log says no such thing, and for an agent with a journal of its own: only
        the tool can ask that one."""
        state = RunState.from_records(await self.journal.load(wait.run_id))
        paused = state.events[-1] if state.events else None
        if isinstance(paused, ChildrenWaiting):
            return all([await self._still_waits(below) for below in paused.children])
        if not isinstance(paused, RunPaused) or state.child_waits:
            return False
        if paused.kind == "approval":
            return wait.stop_reason is StopReason.NEEDS_APPROVAL
        # A call that runs an agent of its own can be settled by that one's log, and needs nobody.
        for call_id in paused.call_ids:
            if await self.journal.load(state.started_calls[call_id].idempotency_key):
                return False
        return wait.stop_reason is StopReason.OUTCOME_UNKNOWN

    async def _ask_instead(
        self, run: _Run, call: ToolCall, turn: int, why: str, errors: list[Exception]
    ) -> None:
        """Ask a person about a call that is not started again, unless its tool's check knows."""
        left = await self._settle_cut_off(run, call, turn, errors)
        if left is not None:
            note = "; ".join(filter(None, (left.attempt, why, left.check)))
            await run.append(OutcomeRequested(turn=turn, call=call, note=note), hook_errors=errors)

    async def _announce(
        self,
        run: _Run,
        call: ToolCall,
        turn: int,
        halted: Callable[[], bool],
        errors: list[Exception],
        started: ToolStarted | None = None,
    ) -> bool:
        """Write down that ``call`` is about to run: ``started`` for a side effect, and the most it
        can cost, when its tool says so. False: it may not run, since what runs beside it can spend
        all that is left. Calls come here one after another, so each one sees what the others
        hold."""
        waited = call.id in run.state.child_waits  # it was let in before
        tool = self.toolbox.get(call.name)
        most = tool.max_cost_usd if tool is not None else None
        if not most:
            if started is not None:
                await run.append(started, hook_errors=errors)
            return True
        async with run.reserving:
            if halted() or (not waited and self._past_share(run.state, most) is not None):
                return False
            holds: Event
            if started is not None:
                holds = started.model_copy(update={"reserved_usd": most})
            else:
                holds = ToolReserved(
                    turn=turn, call_id=call.id, reserved_usd=most, attempt_id=uuid.uuid4().hex
                )
            await run.append(holds, hook_errors=errors)
        return True

    def _more_for(self, state: RunState, parent: ToolContext) -> LimitsRaised | None:
        """What the call ``parent`` has for the run of ``state`` beyond what it was given before,
        or None (``_shares.py``)."""
        left, share = parent.budget_left_usd, parent._share
        return given_by_parent(state, self.limits, self._limits(state), left, share)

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
        work twice, so a person is asked. (A call without side effects may simply start again.)
        A copy of that call, which shares its run and never started, is not run either; what a
        person says about the first call is the answer to both."""
        if not _was_there(run.state, call, ctx) or not tool.side_effect:
            return True
        try:
            if await tool.started(ctx):
                return True
        except Exception as exc:  # its journal cannot be read: nothing runs until it can
            errors.append(exc)
            return False
        if call.id not in run.state.started_calls:
            await run.append(_tool_result(turn, call, _OLD_COPY, "blocked"), hook_errors=errors)
            return False
        note = f"the log of the run it started, {ctx.idempotency_key}, is gone"
        await run.append(OutcomeRequested(turn=turn, call=call, note=note), hook_errors=errors)
        return False

    async def _never_started(self, state: RunState, call: ToolCall, ctx: ToolContext) -> bool:
        """Whether ``call`` runs an agent whose run has not begun: its journal answers that it has no
        such run, and this log does not say that it was there. Only when both agents keep their runs
        in one store. A store of its own may have lost that run's log, while this one was kept."""
        tool = self.toolbox.get(call.name)
        if not isinstance(tool, AgentTool) or _was_there(state, call, ctx):
            return False
        if not same_store(tool.agent.journal, self.journal):
            return False
        return not await tool._may_have_started(ctx)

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

    def _result_waits(self, call: ToolCall) -> bool:
        """Whether something that can take long comes between the end of ``call`` and its result in
        the log: the tool's check, or a hook that reads the result."""
        return self.toolbox.verifier(call.name) is not None or any(map(_reads_results, self.hooks))

    async def _write_own_costs(
        self,
        run: _Run,
        call: ToolCall,
        turn: int,
        outcome: ToolOutcome,
        errors: list[Exception],
    ) -> ToolOutcome:
        """Store what ``call`` spent itself before its result is, and return the outcome without
        it. What a run that it started has cost stays on the result, which names that run; the
        money is in that run's own log."""
        own = [cost for cost in outcome.spent_before if cost[1] is None]
        others = tuple(cost for cost in outcome.spent_before if cost[1] is not None)
        last = outcome.cost_usd
        if outcome.child_run_id is None and last != 0.0:
            own, last = [*own, (last, None)], 0.0
        if not own:
            return outcome
        await run.spend(turn, call.id, own, errors)
        return dataclasses.replace(outcome, cost_usd=last, spent_before=others)

    async def _store_late_costs(self, run: _Run, errors: list[Exception] | None = None) -> None:
        """Store what calls have reported beside their results: a thread that went on after its
        call timed out, a hook, a task that a tool left behind, a write that failed in an earlier
        ``arun``. What comes in meanwhile waits for the next step (``RunCosts.take_all``). With
        ``errors``, an exception from an observer is kept there instead of raised."""
        kept = errors if errors is not None else []
        async with run.storing:  # after what is being stored at once: it would be counted twice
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

    async def _note_open_agents(
        self,
        run: _Run,
        turn: int,
        calls: Iterable[ToolCall],
        errors: list[Exception],
        *,
        ends: bool = False,
    ) -> None:
        """Before the calls of a reply that was cut off go on, or the run ends without them: write
        down what its agents have spent and still hold, by their own logs. The process may have
        died before it could, and a person may have gone on with one since, or raised its budget.
        Shares would then be given out a second time (``_shares.py``). ``run.ended``: the calls
        whose agent is over, and only their result is missing. An agent's log that cannot be read
        is the run's error, as it is when that agent goes on: nothing is given out until it can be.

        An agent's log can be behind those of its own agents, for the same reason. One that goes on
        now reads them itself. With ``ends`` none does, so they are counted here: the run would
        end with a cost that is too low."""
        run.cut_off_turn = None
        waits: dict[str, WaitingChild] = {}
        keys: set[str] = set()  # a copy of a call shares its run, and would count it twice
        for call in calls:
            tool, key = self.toolbox.get(call.name), run.key_of(call, turn)
            if not isinstance(tool, AgentTool) or key in keys:
                continue
            keys.add(key)
            stands = await tool.stands(run.context(call, turn), below=ends)
            if stands is None:
                continue
            cost, wait = stands
            if wait is None:
                run.ended.add(call.id)
                if ends:  # its result will not be stored either
                    await run.spend(turn, call.id, [(cost, key)], errors)
                continue
            await run.spend(turn, call.id, [(cost, key)], errors)
            waits[call.id] = wait
        await self._write_waits(run, turn, waits, errors)
        run.unasked = self._waits_for_others(run.state)

    async def _end_agents(self, run: _Run, turn: int, calls: Iterable[ToolCall]) -> None:
        """Before a cancel ends the run: end its agents that are open, so that nobody goes on with
        them and spends more, and count what each has cost. Those that act are over by now
        (``_await_outcome``): their calls are in the log from the start. A call to one that only
        reads leaves nothing there when the process dies."""
        errors: list[Exception] = []
        for call in calls:
            child, ctx = self.toolbox.get(call.name), run.context(call, turn)
            if not isinstance(child, AgentTool) or child.side_effect:
                continue
            if _is_set(run.cancel) and await child._may_have_started(ctx):
                await run.append(CancelRequested())  # before the agent's own log says it
            await child.stop(ctx)
            seen = await self._look(call, ctx)
            if seen is not None and seen.waiting is None:
                await self._record(run, call, turn, seen, ctx, errors)
            elif seen is not None:  # another caller drives it
                await self._write_costs(run, call, turn, seen, errors)
        _raise_first(errors, run.run_id)

    async def _leave_agent(self, run: _Run, turn: int, call_id: str) -> None:
        """Before a call gets a result without running (a hook blocks it now): an earlier process
        may have begun the run of its agent, and died before this log named it. End that run, so that
        nobody goes on with it and spends more, and count what it has cost. Only for an agent that
        only reads: a call to one that acts is in the log from its start, and a person is asked."""
        call = run.state.turns[turn - 1].call(call_id)
        child = self.toolbox.get(call.name) if call is not None else None
        if call is None or not isinstance(child, AgentTool) or child.side_effect:
            return
        if turn != run.taken_up:
            return
        ctx = run.context(call, turn)
        await child.stop(ctx)
        stands = await child.stands(ctx, below=True)
        if stands is not None:
            await run.spend(turn, call_id, [(stands[0], ctx.idempotency_key)])

    def _in_turns(self, run: _Run, turn: int, ready: list[ToolCall]) -> list[list[ToolCall]]:
        """The batches of ``ready`` for this step, so that a budget is never given out twice
        (``_shares.py``). Agents that wait are asked how they stand first, and nothing else starts
        meanwhile: they hold what is left of their shares.

        Then come the batches, in the order asked. In each one, the calls that say what they can
        cost (``max_cost_usd``) go before the agents, which share what those have left. Agents that
        used up their share go on last, one at a time: each may then spend all that is left. A copy
        of such a call goes right after it, since it shares that agent's run and answer.

        Calls whose agent is over, and whose result a crash kept out of the log (``run.ended``),
        come before everything: until then nobody counts what those agents have spent."""
        state = run.state
        apart = self._batches([call for call in ready if call.id in run.ended])
        ready = [call for call in ready if call.id not in run.ended]
        waiting = [c for c in ready if c.id in state.child_waits.keys() - state.short_children]
        if waiting:
            return [batch for batch in (*apart, waiting) if batch]
        for batch in self._batches(ready):
            keys = {run.key_of(c, turn) for c in batch if c.id in state.short_children}
            short = [c for c in batch if run.key_of(c, turn) in keys]
            others = [call for call in batch if call not in short]
            agents = [c for c in others if isinstance(self.toolbox.get(c.name), AgentTool)]
            paid = [c for c in others if getattr(self.toolbox.get(c.name), "max_cost_usd", None)]
            rest = [c for c in others if c not in paid]
            apart += [paid, rest] if agents and paid else [others]
            apart += [[call] for call in short]
        return [batch for batch in apart if batch]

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
        *,
        checked: Checked | None = None,
    ) -> None:
        """Store the result of a call that ran, then show it to every ``after_tool``. With
        ``errors``, an exception from a hook is kept there instead of raised. The tool's check is
        asked first when it has one (``checked``: it was already), and its verdict is stored
        with the result."""
        kept = errors if errors is not None else []
        if self._result_waits(call):
            outcome = await self._write_own_costs(run, call, turn, outcome, kept)
        if checked is None and worth_checking(outcome):
            try:
                verdict = await self.toolbox.verify(call, ctx)
            except asyncio.CancelledError:
                await self._record_unchecked(run, call, turn, outcome, ctx)
                raise
            if verdict is not None:
                checked = after_run(outcome, verdict, self._max_chars(call))
                if checked is None:
                    await self._write_costs(run, call, turn, outcome, kept)
                    await self._ask_who_is_right(run, call, outcome, verdict, ctx, kept)
                    if errors is None:
                        _raise_first(kept, run.run_id)
                    return
                outcome = checked.outcome
        try:
            text = await self._shown(call, outcome, ctx)
        except Exception as exc:
            run.result_hook_failed = True
            if not self._side_effect(call) and outcome.stop is None:  # running it again is safe
                await self._write_costs(run, call, turn, outcome, kept)  # it is spent all the same
                if errors is None:
                    raise
                errors.append(exc)
                return
            # Its result is known, and only the text is not fit to store (RT-5): left open, the
            # call would look cut off, and a person would be asked what it did.
            kept.append(exc)
            text = WITHHELD
            if outcome.error is not None:
                text = WITHHELD_ERROR.format(kind=outcome.error)
            elif outcome.stop is not None:  # the run's error too, so it is written for a person
                text = STOP_WITHHELD.format(name=call.name)
        said = None  # the check's words, where they are not the result itself
        if checked is not None and not checked.verified:
            said = await self._shown_verdict(call, outcome, checked.verdict, ctx, kept)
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
            if checked is not None:
                stored = checked.stamp(stored, said)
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
                stop=outcome.stop,
                cost_usd=outcome.cost_usd,
                child_run_id=outcome.child_run_id,
                partly_done=outcome.partly_done,
            )
            if checked is not None:
                finished = checked.stamp(finished, said)
        await self._finish_call(run, call, finished, ctx, kept)
        if errors is None:
            _raise_first(kept, run.run_id)

    async def _record_unchecked(
        self, run: _Run, call: ToolCall, turn: int, outcome: ToolOutcome, ctx: ToolContext
    ) -> None:
        """Someone stops the run while the tool's check looks. That the tool returned is known,
        and only here, so it is stored as when the check cannot tell. A failure is not: the call
        stays open, and the check is asked again before a person is. What goes wrong here is
        only logged, since whoever stopped the run waits for the cancellation."""
        if outcome.error is not None:
            return
        checked = Checked(outcome, still_unknown(_CHECK_STOPPED))
        errors: list[Exception] = []
        try:
            await self._record(run, call, turn, outcome, ctx, errors, checked=checked)
        except Exception as exc:
            errors.append(exc)
        for error in errors:
            _log_failure(
                logging.WARNING,
                "run %r was stopped while the check of call %r looked, and storing what the tool "
                "had returned raised: %s",
                run.run_id,
                call.id,
                exc=error,
                log=logger,
            )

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
                await self._answer(hook, "after_tool", hook.after_tool(call, finished, ctx))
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
        error (short already), a page of ``read_result``, a tool that asks for results shorter
        than a preview, and the reason of a tool that stopped the run."""
        tool = self.toolbox.get(call.name)
        if outcome.stop is not None:
            return None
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
            replaced = await self._answer(
                hook, "on_tool_result", hook.on_tool_result(call, shown, ctx)
            )
            if replaced is None:
                continue
            if not isinstance(replaced, str):
                raise TypeError(
                    f"on_tool_result() must return text or None, not {replaced!r} "
                    f"(for call {call.id!r} to {call.name!r})"
                )
            text = cap(clean_text(replaced), limit)
        return clean_text(text)

    async def _answer(self, hook: Hooks, method: str, value: T | Awaitable[T]) -> T:
        """What a hook's method answered, within ``hook_timeout_s``."""
        return await within(value, self.hook_timeout_s, f"{type(hook).__name__}.{method}")

    async def _blocked(self, call: ToolCall, ctx: ToolContext) -> str | StopRun | None:
        for hook in self.hooks:
            reason = await self._answer(hook, "before_tool", hook.before_tool(call, ctx))
            if isinstance(reason, StopRun):
                return reason
            if reason:
                # The reason is stored and sent back to the model: a lone surrogate in it (a
                # file name from os.listdir) must break neither the log nor the next request.
                return clean_text(str(reason))
        return None

    async def _emit(self, run_id: str, record: Record) -> None:
        """``_show_to_each``, with ``showing`` set."""
        token = showing.set(self)
        try:
            await self._show_to_each(run_id, record)
        finally:
            showing.reset(token)

    async def _show_to_each(self, run_id: str, record: Record) -> None:
        """Show a stored record to each hook's ``on_event``, then to ``on_event``. One that
        raises keeps the record from none of the others: the first exception is raised once
        all have seen it, and any later one is logged. A ``BaseException`` stops at once."""
        observers: list[OnEvent] = [hook.on_event for hook in self.hooks]
        if self.on_event is not None:
            observers.append(self.on_event)
        first: Exception | None = None
        for observe in observers:
            try:
                await within(observe(run_id, record), self.hook_timeout_s, "on_event")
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


# The agent whose record the observers are shown. ``on_event`` gets a run id and a record, and a
# tracer that takes a run over must also reach the agents behind its tools (``meshloop.otel``).
showing: ContextVar[Agent | None] = ContextVar("meshloop_showing", default=None)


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
        self._loop = asyncio.get_running_loop()
        self._lock = asyncio.Lock()
        self._failed_write: BaseException | None = None
        self.started_here: set[str] = set()  # calls this drive has started (see _back_off)
        # An on_tool_result hook raised. No other call starts in this drive: its result could not
        # be cleaned either, and the caller should hear of the bug first.
        self.result_hook_failed = False
        self.unclear: dict[str, ToolOutcome] = {}  # how each call with no result failed, by id
        self._first_copies: dict[int, dict[str, ToolCall]] = {}  # by turn: see key_of
        self._warned_of_estimate = False
        self._costs: RunCosts | None = None  # see costs
        self.at_once: AtOnce | None = None  # stores what running calls report (storing_at_once)
        self.storing = asyncio.Lock()  # held while amounts are taken and stored
        self.reserving = asyncio.Lock()  # held while a call sets its most aside (Agent._announce)
        # The turn an earlier drive left with calls that have no result, until their agents' logs
        # are read. taken_up: the same turn, for good.
        # unasked: some of those agents are open, and have not been gone on with yet.
        # ended: the calls of that turn whose agent is over, though the log has no result yet.
        last = self.state.last_turn
        self.cut_off_turn = last.number if last is not None and last.pending else None
        self.taken_up = self.cut_off_turn
        self.unasked = False
        self.ended: set[str] = set()
        # The calls whose agent an earlier drive kept from acting (Agent._put_off_again).
        waits = self.state.child_waits.values()
        self.put_off = {wait.call_id for wait in waits if wait.note == NOT_STARTED}
        # Asks the logs of the runs above whether one was cancelled. None: nobody has to.
        self.stopped: Callable[[], Awaitable[bool]] | None = None
        self.cancel: asyncio.Event | None = None  # ``arun(cancel=)``
        # Writes that cancel to the log of the run that called this one (note_cancel, there).
        self.note_above: Callable[[], Awaitable[object]] | None = None
        self._writing: Record | None = None  # the last record that was handed to the journal
        self._unsure: Record | None = None  # one whose write failed for a cancel: see note_cancel
        self._cancel_failed = False  # and a WARNING said so
        self._cancel_errors: list[Exception] = []  # of the observers that were shown the cancel
        self._only_waits = True  # the task of noting_cancel does: it can be stopped at once
        self._step_is_over = False  # so that task tries no failed write again
        self._leaves_at: float | None = None  # see _time_left
        # Whether the log has to say that another arun went on with that turn (RunResumed). It
        # says so already after a pause.
        paused = bool(records) and isinstance(records[-1].event, RunPaused)
        self._resumes = self.cut_off_turn is not None and self.state.finished is None and not paused
        self.previous_render: bytes | None = None
        self.previous_request: ModelRequest | None = None
        if self.state.turns:  # resuming: rebuild what the last model call was sent
            self.previous_request = agent._request(self.state, last=True)
            self.previous_render = render(self.previous_request)
        self._settle_costs(records)

    def warn_of(self, action: CallModel | Compact) -> None:
        """Say, once per ``arun``, that a request goes out on an estimate that could be low."""
        if action.estimate is None or self._warned_of_estimate:
            return
        self._warned_of_estimate = True
        logger.warning(
            "run %r: %s is sent on an estimate of %s tokens with its reply "
            "(max_context_tokens=%s): its bytes alone do not show that it fits, and the "
            "provider did not count it. Unusual text can hold more",
            self.run_id,
            "the next request" if isinstance(action, CallModel) else "the call for a summary",
            f"{action.estimate:,}",
            f"{self.agent._limits(self.state).max_context_tokens:,}",
        )

    @classmethod
    async def open(cls, agent: Agent, run_id: str) -> _Run:
        """The run as its log is now. The caller holds its lease, so nobody writes meanwhile."""
        run = cls(agent, run_id, await agent.journal.load(run_id))
        if run.state.finished is not None:
            run.costs.end(run._seq, sure=True)
        return run

    async def begin(
        self,
        input: RunInput | None,
        approvals: Mapping[str, Decision],
        outcomes: Mapping[str, str],
        raise_limits: RunLimits | None,
        parent: ToolContext | None = None,
    ) -> None:
        """Check everything the caller passed, then write it. A mistake writes nothing."""
        decisions, reports = await self.check(input, approvals, outcomes, parent)
        raised = self._check_raise(raise_limits, parent) or self.given_by(parent)
        agent = self.agent
        kept = self.state.share_usd == NOTHING  # the caller was about to stop
        lets_go = kept and raised is not None and raised.share_usd != NOTHING
        if lets_go and await agent._caller_stopped(self.state, ended=True):
            raised = None  # it did stop, and the process that calls now was frozen since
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
                    outside_tools=outside_tools(agent.toolbox),
                    share_usd=NOTHING
                    if _may_not_act(parent)
                    else (left if _is_shared(parent) else None),
                )
            )
        if raised is not None:
            await self.append(raised)
        for decision in decisions:
            await self.append(decision)
        for finished, entry in reports:
            await self.append(finished)
            if entry is not None:
                entry.forget()

    async def check(
        self,
        input: RunInput | None,
        approvals: Mapping[str, Decision],
        outcomes: Mapping[str, str],
        parent: ToolContext | None = None,
    ) -> tuple[list[ApprovalDecided], list[tuple[ToolFinished, InFlight | None]]]:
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
            if parent is not None and parent.budget_left_usd == 0.0 and not _may_not_act(parent):
                raise NoBudgetLeft(
                    f"run {self.run_id!r} was not started: run {parent.run_id!r}, which asked "
                    "for it, has no budget left"
                )
        else:
            started = state.started
            assert started is not None  # the fold refuses a log that starts otherwise
            if started.fingerprint != agent.fingerprint:
                fitting = agent._as_started(started)
                if fitting is not None:
                    raise _StartedWithOtherTools(fitting)
                raise ReplayError(
                    f"run {self.run_id!r} was started with a different model, system prompt, "
                    "tool set, tool rules or taint gate, or other request settings (tool_choice, "
                    "parallel_tool_calls, output_type). Continue it with the same agent "
                    "configuration, or start a new run."
                    + gone_quiet(agent.toolbox, started.outside_tools)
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
            if _may_not_act(parent) and state.share_usd != NOTHING:
                assert parent is not None
                if not _is_set(parent._cancel):  # with a cancel it ends, whatever it has done
                    raise RunBusyError(f"run {self.run_id!r} was begun by another process just now")
            if parent is not None and started.parent_run_id is not None:
                asked = (started.parent_run_id, started.parent_call_id)
                # A copy of that call in the same reply has its key, which is the id of this run.
                copy = asked[0] == parent.run_id and self.run_id == parent.idempotency_key
                if asked != (parent.run_id, parent.call_id) and not copy:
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

    def given_by(self, parent: ToolContext | None) -> LimitsRaised | None:
        """What the call that runs this agent gives its run now, beyond what it had, as the event
        to write. None when that is nothing."""
        return None if parent is None else self.agent._more_for(self.state, parent)

    def _check_raise(
        self, asked: RunLimits | None, parent: ToolContext | None = None
    ) -> LimitsRaised | None:
        """The raise to write, or None when ``asked`` changes nothing. A run that ended is opened
        again only if it can then go on: the agent decides once on the log as it would be, so a
        budget raised by too little, a model whose own window is full and a run that a hook
        stopped are refused here, not after another stop in the log."""
        if asked is None:
            return None
        if not isinstance(asked, RunLimits):
            raise TypeError(f"raise_limits must be a RunLimits or None, not {asked!r}")
        state, agent, finished = self.state, self.agent, self.state.finished
        if not state.events:
            raise ValueError("a new run has no limits to raise: set them on the Agent")
        if state.share_usd == NOTHING and finished is None:
            return None  # it may not act, and only its caller can change that: it ends now
        full = finished is not None and finished.stop_reason is StopReason.CONTEXT_FULL
        now, compacts = agent._limits(state), agent.compaction is not None
        new = raised_limits(asked, now, full=full, compacts=compacts)
        if new is None:
            return None
        event = LimitsRaised(limits=new)
        if finished is None:
            return event
        started = state.started
        if parent is None and started is not None and started.parent_run_id is not None:
            raise ValueError(
                f"run {self.run_id!r} was started by call {started.parent_call_id!r} of run "
                f"{started.parent_run_id!r}, which has read how it ended and may have acted on "
                "that, so it cannot go on by itself. When that run stopped at its budget, raise "
                "its limits: what it gives this one is raised with them. Otherwise start a new run"
            )
        limit = LIMIT_BEHIND.get(finished.stop_reason)
        if limit is None:
            raise ValueError(
                f"run {self.run_id!r} ended with {finished.stop_reason}, not at a limit that "
                "raise_limits= can raise, so it cannot go on"
            )
        if getattr(new, limit) is None:
            raise ValueError(
                f"run {self.run_id!r} ended with {finished.stop_reason}: only a higher {limit} "
                "lets it go on"
            )
        opened = RunState.from_events([*state.events, event])
        next_step = agent._decide(opened, cancelled=False)
        if state.raised.replaced_by(new) == state.raised and (
            isinstance(next_step, Finish)
            or (isinstance(next_step, Compact) and agent._paid_for_nothing(state, next_step))
        ):
            return None  # said before, and it changes nothing now either
        if isinstance(next_step, Finish):
            raise ValueError(
                f"run {self.run_id!r} would stop again at once with these limits, so nothing was "
                f"written: {next_step.error or next_step.reason}"
            )
        return event

    def _check_approvals(self, approvals: Mapping[str, Decision]) -> list[ApprovalDecided]:
        new: list[ApprovalDecided] = []
        for decision in as_decisions(approvals):
            call_id = decision.call_id
            if call_id not in self.state.requested:
                raise ValueError(
                    f"run {self.run_id!r} has no approval request for call {call_id!r}"
                )
            previous = self.state.decided.get(call_id)
            if previous is None:
                new.append(decision)
            elif previous != decision:
                was = "approved" if previous.approved else "denied"
                same = previous.approved == decision.approved
                raise ValueError(
                    f"call {call_id!r} was already {was}"
                    + (", with another note, retry or by" if same else "")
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
        record is unknown, so only a new ``arun`` goes on (CORE-7).

        The first event of an ``arun`` that goes on with open calls comes after a
        ``run_resumed``. Not a recovery scan's pickup, which says the same, nor a pause that a
        crash had kept out of the log: that ``arun`` does nothing else. Both are stored before an
        observer's exception is raised: one that fails each time would else let every ``arun``
        store no more than that it went on.

        A ``task.cancel()`` that comes while what a tool did waits for its turn, behind the write of
        a cancel or while that one is read back, must not lose it. So the turn is waited for as well,
        for ``_time_left``, and a write that began as long as any other (``_store``)."""
        result = isinstance(event, ToolFinished | ToolOutputStored)
        if not result or not (self._lock.locked() or self._unsure is not None):
            await self._append_in_turn(event, hook_errors)
            return
        turn = asyncio.create_task(self._append_in_turn(event, hook_errors))
        try:
            await asyncio.shield(turn)
        except asyncio.CancelledError:
            while not turn.done():
                left = self._time_left()
                if not left:
                    turn.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await asyncio.wait({turn}, timeout=left or None)
            _ = turn.cancelled() or turn.exception()  # the cancel is what the caller hears of
            raise

    async def _append_in_turn(self, event: Event, hook_errors: list[Exception] | None) -> None:
        async with self._lock:  # concurrent tool calls append one at a time, in seq order
            await self._append(event, hook_errors)

    async def _append(self, event: Event, hook_errors: list[Exception] | None) -> None:
        """``append``, with the lock held."""
        if self._unsure is not None:
            await self._look_for_the_cancel(
                self._unsure, patient=not isinstance(event, CancelRequested)
            )
        if isinstance(event, CancelRequested) and self.state.cancel_requested:
            return  # whoever was first has written it
        self._refuse_misfit(event)
        resumes, self._resumes = self._resumes, False
        if not resumes or isinstance(event, RunPickedUp | RunPaused):
            await self._store(event, hook_errors)
            return
        kept: list[Exception] = [] if hook_errors is None else hook_errors
        await self._store(RunResumed(attempt_id=uuid.uuid4().hex), kept)
        await self._store(event, kept)
        if hook_errors is None:
            _raise_first(kept, self.run_id)

    # ---- a cancel

    async def is_cancelled(self) -> bool:
        """Whether the caller's cancel came. The run that called this one writes it down first: this
        run may end now, and if the process then died, the caller's log would only say that its agent
        gave no answer. The model reads that as "try again"."""
        if not _is_set(self.cancel):
            return False
        if self.note_above is not None:
            await self.note_above()
        return True

    @contextlib.asynccontextmanager
    async def noting_cancel(self) -> AsyncIterator[None]:
        """While a step works, write a cancel down as soon as it comes. The step ends by itself, which
        can take long, and whoever goes on with the run after a crash has nothing but the log."""
        if self.cancel is None or self.state.cancel_requested:
            yield
            return
        self._only_waits, self._step_is_over = True, False
        watcher = asyncio.create_task(self._note_when_it_comes(self.cancel))
        try:
            yield
        except BaseException as exc:
            failed = await self._stop_noting(watcher, self.cancel, exc)
            if failed is not None and _only_unusable(exc):  # it only follows that failure
                raise failed from failed.__cause__
            raise
        failed = await self._stop_noting(watcher, self.cancel)
        if failed is not None:
            raise failed
        _raise_first(self._cancel_errors, self.run_id)

    async def _stop_noting(
        self,
        watcher: asyncio.Task[None],
        cancel: asyncio.Event,
        raised: BaseException | None = None,
    ) -> BaseException | None:
        """The step is over. What its watcher is writing just now is let finish, and an observer that
        is shown it (``on_event``) too, as with any other record. When the step ``raised``, the run
        decides nothing more, so a cancel that came since the last look is written now.

        Cancelling the task (``task.cancel()``) cuts off an observer, and not the write: it would
        land once the lease is free, in the middle of what the next ``arun`` writes. A second such
        cancel does not end that wait either, as it does for other writes (``_store``), but it takes
        no longer than ``_time_left``. One that waits behind the step's own write is stopped, and
        ``note_cancel_when_cut`` writes it."""
        self._step_is_over = True
        cut = isinstance(raised, asyncio.CancelledError)
        if self._only_waits and raised is not None and _is_set(cancel):
            watcher.cancel()
            watcher = asyncio.create_task(self._note_when_it_comes(cancel))
        elif cut or self._only_waits:
            watcher.cancel()
        cancelled = await self._let_finish(watcher, cut=cut)
        if cancelled is not None:
            raise cancelled
        let_go = not watcher.done() or watcher.cancelled()
        return None if let_go else watcher.exception()

    def _time_left(self) -> float:
        """How long an ``arun`` whose task was cancelled may still wait for its log to hold what must
        be in it: as long as a tool's thread waits for a write, counted from the first time."""
        now = time.monotonic()
        self._leaves_at = self._leaves_at or now + _STORE_WAIT_S
        return max(0.0, self._leaves_at - now)

    async def _let_finish(
        self, noting: asyncio.Task[None], *, cut: bool
    ) -> asyncio.CancelledError | None:
        """Wait for the task that writes the cancel, once the task of this ``arun`` was cancelled
        (``cut``) no longer than ``_time_left``. Returns a ``task.cancel()`` that came meanwhile."""
        cancelled: asyncio.CancelledError | None = None
        while not noting.done():
            left = self._time_left() if cut else None
            if left == 0:
                noting.cancel()  # so it lets go of the write
                break
            try:
                await asyncio.wait({noting}, timeout=left)
            except asyncio.CancelledError as exc:
                if not cut or self.state.cancel_requested:
                    noting.cancel()  # cuts off an observer: _store lets the write finish
                cancelled, cut = exc, True
        return cancelled

    async def note_cancel_when_cut(
        self, kind: object, raised: BaseException | None, traceback: object
    ) -> None:
        """The last thing before the lease is let go. A program that stops sets ``cancel`` and then
        cancels the task, which can come before the log holds the cancel: between two steps, or while
        it waits behind the write of one. Then it is written now, for ``_time_left`` at most."""
        state, cancel = self.state, self.cancel
        if (
            isinstance(raised, asyncio.CancelledError)
            and cancel is not None
            and cancel.is_set()
            and state.started is not None
            and state.finished is None
            and not state.cancel_requested
        ):
            self._step_is_over = False  # so a write that fails is tried again
            await self._let_finish(asyncio.create_task(self._note_when_it_comes(cancel)), cut=True)
            if not state.cancel_requested:
                logger.warning(
                    "run %r was told to stop and its task was cancelled before its log could say so. "
                    "Whoever goes on with it, a recovery scan too, does not know of the cancel: call "
                    "arun(run_id=..., cancel=event) with the event set before the next scan",
                    self.run_id,
                )
        self.cancel = None  # an agent that a tool's thread still drives writes nothing here now

    async def _note_when_it_comes(self, cancel: asyncio.Event) -> None:
        await self.agent._until_set(cancel)
        delay = _RETRY_FIRST_S
        while True:
            self._only_waits = False
            if await self.note_cancel() or self._step_is_over:
                return
            self._only_waits = True
            await asyncio.sleep(delay)
            delay = min(_RETRY_MAX_S, 2 * delay)

    async def note_cancel(self) -> bool:
        """Write down that the caller's cancel came, if the log does not say so yet, and first in the
        log of the run that called this one. False: the write failed, so try again.

        The step that is at work must not lose its result to that. So here a write that failed does
        not end the ``arun``, as any other does (``append``): the next write first reads back whether
        the record landed."""
        if not _is_set(self.cancel):
            return True  # a tool of your own stopped the agent it runs, and not this run
        if asyncio.get_running_loop() is not self._loop:
            return await self._note_cancel_there()
        if self.note_above is not None:
            await self.note_above()
        async with self._lock:
            if self._failed_write is not None or self.state.finished is not None:
                return True  # this arun writes nothing more
            try:
                await self._append(CancelRequested(), self._cancel_errors)
            except (Exception, asyncio.CancelledError) as exc:
                if self._failed_write is not None:
                    self._unsure, self._failed_write = self._writing, None
                if isinstance(exc, asyncio.CancelledError):
                    raise
                if not self._cancel_failed:
                    self._cancel_failed = True
                    _log_failure(
                        logging.WARNING,
                        "the cancel of run %r could not be written to its log. The run stops all the "
                        "same, but if this process dies first, the next one goes on with it. The "
                        "write is tried again: %s",
                        self.run_id,
                        exc=exc,
                        log=logger,
                    )
                return False
        return True

    async def _note_cancel_there(self) -> bool:
        """``note_cancel`` for an agent that a tool drives in an event loop of its own
        (``asyncio.run`` in a sync tool): only this run's loop may take its lock and write to its log.
        That loop may be closed, or busy with a call that blocks it, so the agent waits no longer than
        a tool's thread does for a write. This run writes the cancel down by itself as well."""
        noting = self.note_cancel()
        try:
            there = asyncio.run_coroutine_threadsafe(noting, self._loop)
        except RuntimeError:  # closed: nobody writes to this log any more
            noting.close()
            return True
        until = time.monotonic() + _STORE_WAIT_S
        while not there.done() and time.monotonic() < until:  # noqa: ASYNC110 (as in until_set)
            await asyncio.sleep(_LOOK_THERE_S)
        return there.done() and not there.cancelled() and there.result()

    async def _look_for_the_cancel(self, unsure: Record, *, patient: bool) -> None:
        """Whether a record whose write failed is in the log all the same: then the state moves on,
        and else its place is free. (With another writer's record there, the journal refuses the next
        one.) ``patient``: the next record says what a tool did, say, so a journal that cannot be
        read just now is asked again. Raises what it raised last, and the next write asks again."""
        delay, tries = _RETRY_FIRST_S, _READS_BACK if patient else 1
        while True:
            tries -= 1
            try:
                landed = (await self.agent.journal.load(self.run_id))[self._seq :]
                break
            except StorageError:
                if not tries:
                    raise
            await _sleep(delay)
            delay *= 2
        self._unsure = None
        if [record.event for record in landed] == [unsure.event]:
            self._commit(landed[0])
            await self._show_while_cancelled(landed[0])
        elif not landed and isinstance(unsure.event, RunResumed):
            self._resumes = True

    # ---- writing

    def _refuse_misfit(self, event: Event) -> None:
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

    async def _store(self, event: Event, hook_errors: list[Exception] | None) -> None:
        """``append`` for one event, with the lock held."""
        record = self._writing = Record(seq=self._seq, at=time.time(), event=event)
        if isinstance(event, ToolFinished | ToolOutputStored | ToolSpent):
            self.costs.writing(record, event)
        elif isinstance(event, LimitsRaised):
            # The run may have ended. Should this write fail, it may have landed: what is reported
            # until the next arun knows is kept.
            self.costs.go_on(self._seq + 1)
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
        self.state.apply_record(record)
        if isinstance(record.event, ToolFinished | ToolOutputStored | ToolSpent):
            self.costs.stored([record])

    async def pause(
        self, kind: Literal["approval", "outcome"], turn: int, calls: Iterable[ToolCall]
    ) -> None:
        """Write the pause down, once: not when the log already ends with it, so asking about a
        paused run again adds nothing."""
        if self.state.pause is not None:
            return
        results = self.state.turns[turn - 1].results
        waiting = tuple(
            c.id
            for c in calls
            if c.id not in results and (kind == "outcome" or c.id not in self.state.decisions)
        )
        await self.append(RunPaused(turn=turn, call_ids=waiting, kind=kind))

    async def finish(self, action: Finish) -> None:
        try:
            await self.append(
                RunFinished(stop_reason=action.reason, answer=action.answer, error=action.error)
            )
        finally:
            if self.state.finished is not None:
                self.costs.end(self._seq)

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
        (another process went on with it), what is left is named in a WARNING. If it is open, its
        costs count, whatever this process knew: the raise of a limit may have been written
        elsewhere, or by a write that failed."""
        if self.state.started is None:
            return
        self.costs.stored(records)
        for child, total in self.state.child_costs.items():
            self.costs.known(child, total)  # another process may have gone on with that run
        if self.state.finished is not None:
            self.costs.end(self._seq)
        else:
            self.costs.go_on(self._seq)

    @contextlib.asynccontextmanager
    async def storing_at_once(self) -> AsyncIterator[None]:
        """While this holds, what a running call reports is written to the log at once."""
        errors: list[Exception] = []
        at_once = self.at_once = AtOnce(functools.partial(self._store_reported, errors))
        try:
            yield
        except BaseException as exc:
            # The writes that were refused after that one only follow it.
            if at_once.failed is not None and _only_unusable(exc):
                raise at_once.failed from at_once.failed.__cause__
            raise
        finally:
            self.at_once = None
            await at_once.close()
        if at_once.failed is not None:
            raise at_once.failed
        _raise_first(errors, self.run_id)

    async def _store_reported(self, errors: list[Exception]) -> None:
        async with self.storing:
            for amount in self.costs.take_unread():
                cost = (amount.usd, amount.child_run_id)
                await self.spend(amount.turn, amount.call_id, [cost], errors)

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
        state = self.state
        left = left_for_agents(state, self.agent._limits(state), call.id, shares)
        gate = self.agent.guard or _NO_GATE
        key = self.key_of(call, turn)
        counted = state.child_costs.get(key) or 0.0
        # Who has a share hands on no more than that, also to one agent alone.
        together = shares > 1 or state.share_usd is not None
        others = any(other.id != call.id for other in state.turns[turn - 1].pending)
        known = any(child.run_id == key for child in state.child_waits.values())
        return ToolContext(
            run_id=self.run_id,
            call_id=call.id,
            turn=turn,
            idempotency_key=key,
            attempt=self.state.attempts[call.id] + 1,
            budget_left_usd=left,
            read_outside=gate.read_outside(self.state, call, self.agent.toolbox),
            _costs=self.costs.call(turn, call.id),
            _cancel=cancel,
            _note_cancel=self.note_cancel if cancel is not None else None,
            _share=Share(counted, together, others, state.raised.budget_usd is not None, known),
            _stopped=self.stopped,
            _nothing_yet=self._did_nothing_yet(call),
        )

    def _did_nothing_yet(self, call: ToolCall) -> bool:
        """Whether every start of ``call`` so far ended in a wait for an agent, before the one act of
        its tool, which is its last step."""
        tool, starts = self.agent.toolbox.get(call.name), self.state.attempts[call.id]
        waited = 0 < starts == len(self.state.waited_starts.get(call.id, ()))
        return waited and tool is not None and tool.acts_last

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


def _is_shared(parent: ToolContext | None) -> bool:
    """Whether the call ``parent`` runs its agent beside others, which share a budget."""
    return parent is not None and parent._share is not None and parent._share.together


def _may_not_act(parent: ToolContext | None) -> bool:
    """Whether the call begins the run only so that nobody else can (``AgentTool.never_start``)."""
    return parent is not None and parent._share is not None and parent._share.never


def _only_unusable(exc: BaseException) -> bool:
    """Whether ``exc`` says only that an earlier write had failed."""
    if isinstance(exc, BaseExceptionGroup):
        return all(map(_only_unusable, exc.exceptions))
    return isinstance(exc, _RunUnusable)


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
    state = RunState.from_records(records)
    if state.started is not None and state.started.run_id != run_id:
        raise LogError(f"the log opened for run {run_id!r} belongs to run {state.started.run_id!r}")
    return state


def _run_result(agent: Agent, run_id: str, state: RunState) -> RunResult:
    """What the log says about a run. A pause is reported only once the log records it
    (``approval_requested``, ``outcome_requested``): a call that started and has no result
    may be running right now, so on its own it is no reason to call anyone. A run whose
    last model call failed in a way that may pass is ``provider_unavailable``."""
    finished, started = state.finished, state.started
    # A run that its budget ended names the agents that go on once that is raised (_stays_open).
    open_calls = finished is None or finished.stop_reason is StopReason.BUDGET
    waiting = tuple(state.child_waits.values()) if open_calls else ()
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
        failure = state.compaction_failure or state.model_failure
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


@dataclasses.dataclass(frozen=True, slots=True)
class _Unsettled:
    """What is known about a cut-off call that a person must be asked about: what became of
    its last attempt in this process, and what the tool's check said."""

    attempt: str | None = None
    check: str | None = None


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
    """The last model call, or summary call, failed in a way that may pass, and may be tried
    again: the run stays open, and a later ``arun`` asks the model again (ADR 0007 C)."""
    summary = state.compaction_failure
    if summary is not None:
        return summary.retryable and state.compaction_tries < COMPACTION_ATTEMPTS
    failure = state.model_failure
    return failure is not None and failure.retryable and state.unanswered_requests < MODEL_ATTEMPTS


def _window_note(lost: str) -> str:
    """Why a run whose model filled its own window ends: not the output-token limit, whose
    remedy (a higher ``max_output_tokens``) would leave even less room (CTX-5)."""
    return (
        f"the conversation filled the model's context window, so there is no room for {lost}. "
        "Raising max_output_tokens will not help; a shorter input or shorter tool results will"
    )


def _no_room(state: RunState) -> str | None:
    """Why the model itself has no room for the next request, or None: its server refused that
    request, or the last reply filled the window, and the next request holds all of that reply
    and more. A summary made since then changes both."""
    failure = state.model_failure
    if failure is not None and failure.too_long:
        return f"the provider refused the next request as too long: {failure.error}. {_ROOM_ADVICE}"
    last = state.last_turn
    if last is None or last.response.finish_reason != _WINDOW:
        return None
    if state.compactions and state.compactions[-1].turn > last.number:
        return None
    return _window_note("the next request")


def _given_more_room(state: RunState) -> bool:
    """Whether the caller has set ``max_context_tokens`` since the server refused the request as
    too long: a server can be started again with a larger window. The request is then sent once
    more, which costs nothing if it is refused again. Not so for a reply that filled the window:
    that is the model's own size, and the call would be paid for."""
    if state.model_failure is None:
        return False
    for event in reversed(state.events):
        if event is state.model_failure:
            return False
        if isinstance(event, LimitsRaised) and event.limits.max_context_tokens is not None:
            return True
    return False


def _over_limit(tokens: int, room: int, limit: int) -> str:
    """Why a request that was not sent does not fit."""
    reply = f", {room:,} of them for its reply" if room else ""
    return (
        f"the next request could hold up to {tokens:,} tokens{reply}, which is over "
        f"max_context_tokens={limit:,}, so it was not sent"
    )


def _failure_text(failure: ModelFailed | CompactionFailed) -> str:
    what = "model call" if isinstance(failure, ModelFailed) else "the call for a summary"
    return f"{what} failed: {failure.error}"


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
    too_long = getattr(exc, "too_long", False) is True
    return ModelFailed(
        turn=turn,
        error=_describe(exc),
        status=status if type(status) is int and 100 <= status <= 999 else None,
        # a request that does not fit will not fit later: the run goes on another way now
        retryable=getattr(exc, "retryable", False) is True and not too_long,
        lost_attempts=min(max(lost, 0), _MAX_COUNT) if type(lost) is int else 0,
        too_long=too_long,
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


def _attempts_of(provider: Provider) -> int:
    """How often ``provider`` may send one call, by its optional ``max_retries``. One that does not
    say so counts as one that sends it once (DESIGN.md, "Agents that call agents")."""
    retries = getattr(provider, "max_retries", None)
    return 1 + retries if type(retries) is int and retries > 0 else 1


def _checked_count(name: str, value: int | None, least: int) -> int | None:
    """``value`` as a whole number of at least ``least``, or None (the setting is off)."""
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value < least:
        raise ConfigError(f"{name} must be a whole number of at least {least:,}, or None")
    return value


def _checked_retries(value: int, output_type: type[BaseModel] | None) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ConfigError(f"output_retries must be a whole number of 0 or more, not {value!r}")
    if value and output_type is None:
        raise ConfigError("output_retries needs output_type=: there is no shape to check without")
    return value


def _checked_seconds(name: str, value: float | None) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ConfigError(f"{name} must be a number of seconds above 0, or None, not {value!r}")
    if not (math.isfinite(value) and value > 0):
        raise ConfigError(f"{name} must be a number of seconds above 0, or None, not {value!r}")
    return float(value)


def _stopping(step: _DecisionStep, stop: Finish) -> str:
    """What a person reads about a cut-off call that is not run again, since the run stops."""
    if step == "stop_run":
        return f"not run again, because the run was stopping: {stop.error}"
    return _STOPPING[stop.reason]


def _check_compaction(
    compaction: Compaction | None, limits: RunLimits, max_output_tokens: int | None
) -> None:
    """Refuse settings under which no request, or no summary, could ever be sent."""
    limit = limits.max_context_tokens
    if limit is not None and max_output_tokens is not None and max_output_tokens >= limit:
        raise ConfigError(
            f"max_output_tokens={max_output_tokens:,} leaves no room for a request: it counts "
            f"within max_context_tokens={limit:,}, and must be smaller"
        )
    if compaction is None:
        return
    if not isinstance(compaction, Compaction):
        raise ConfigError(f"compaction must be a Compaction or None, not {compaction!r}")
    if limit is None:
        raise ConfigError(
            "compaction= needs max_context_tokens=: the size it keeps the conversation under"
        )
    # A summary replaces at least WORTH times its size (or it is not asked for). Those turns
    # have to fit twice: with the reply's room in the requests before it, and with the
    # summary's own in the call for it. Settings that never allow that would end every run with
    # context_full and no summary, as if compaction were off.
    reply = max_output_tokens or 0
    summary = compaction.summary_tokens(limit - reply)
    turns = limit - _MARGIN_TOKENS
    most = min((turns - reply) // WORTH, turns // (WORTH + 1))
    if summary > most:
        beside = f" and max_output_tokens={reply:,}" if reply else ""
        raise ConfigError(
            f"no summary of {summary:,} tokens could ever be made with max_context_tokens="
            f"{limit:,}{beside}: there is no room for {WORTH} times as much to summarize. "
            + (
                f"Set Compaction(max_summary_tokens=) to {most:,} or less"
                if most >= _SUMMARY_LEAST
                else "Raise max_context_tokens" + (" or lower max_output_tokens" if reply else "")
            )
        )


def _checked_metadata(metadata: Mapping[str, str] | None) -> dict[str, str]:
    checked: dict[str, str] = {}
    for key, value in (metadata or {}).items():
        if not isinstance(key, str) or not isinstance(value, str):
            raise ConfigError(f"metadata holds string pairs only; got {key!r}: {value!r}")
        checked[clean_text(key)] = clean_text(value)
    return checked


def _warn_of_a_dear_call(state: RunState, call: ToolCall, outcome: ToolOutcome) -> None:
    """Say so when a call cost more than its tool said it can (``max_cost_usd``): what counts
    before the next call starts is then too little."""
    most, spent = state.reported_by(call.id)
    spent += sum(usd for usd in _own_costs(outcome) if usd is not None)
    if most is not None and spent > most * (1 + 1e-9):
        logger.warning(
            "call %r of tool %r spent $%g, and its max_cost_usd is $%g: a budget can be passed by "
            "the difference",
            call.id,
            call.name,
            spent,
            most,
        )


def _warn_of_a_lost_attempt(state: RunState, call: ToolCall, outcome: ToolOutcome) -> None:
    """Say so when a call that was cut off has run again and turns out to be a paid one, whose tool
    does not say what it can cost: the attempt before may have spent what no log has."""
    most, _ = state.reported_by(call.id)
    if state.starts_without_a_wait(call.id) < 2 or most is not None:
        return
    if all(usd == 0.0 for usd in _own_costs(outcome)) and not _reported_since_start(state, call):
        return
    logger.warning(
        "call %r of paid tool %r was cut off and has run again. What the attempt before had spent "
        "and not reported yet is in no log and no budget. Set max_cost_usd on the tool to count it",
        call.id,
        call.name,
    )


def _reported_since_start(state: RunState, call: ToolCall) -> bool:
    """Whether the log holds a cost that the last attempt of ``call`` reported while it ran."""
    for event in reversed(state.events):
        if isinstance(event, ToolStarted) and event.call_id == call.id:
            return False
        if isinstance(event, ToolSpent) and event.call_id == call.id and not event.child_run_id:
            return True
    return False


def _own_costs(outcome: ToolOutcome) -> list[float | None]:
    """What the call itself spent, and not a run it started."""
    costs = [*outcome.spent_before, (outcome.cost_usd, outcome.child_run_id)]
    return [usd for usd, child in costs if child is None]


def _ids(calls: Iterable[ToolCall]) -> set[str]:
    return {call.id for call in calls}


def _reads_results(hook: Hooks) -> bool:
    """Whether ``hook`` has an ``on_tool_result`` of its own."""
    return getattr(hook.on_tool_result, "__func__", None) is not Hooks.on_tool_result


class _Cancel(asyncio.Event):
    """The caller's event as a run sees it, and the agents that run calls. Once one of them saw it set
    it stays set for all: an app that uses one event again may clear it while they still work, and the
    log says by then that the run was told to stop."""

    def __init__(self, event: asyncio.Event) -> None:
        super().__init__()
        self._event = event

    def is_set(self) -> bool:
        if not super().is_set() and self._event.is_set():
            self.set()
        return super().is_set()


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
    going on with it raised can differ each time (a lease's age), so its note does not count. What
    it holds does."""
    if now.stop_reason is None:
        now = now.model_copy(update={"note": before.note})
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


def _was_there(state: RunState, call: ToolCall, ctx: ToolContext) -> bool:
    """Whether the log says that the run of the agent ``call`` runs had begun."""
    wait = state.child_waits.get(call.id)
    return ctx.idempotency_key in state.child_costs or (
        wait is not None and wait.note != NOT_STARTED
    )


def _child_note(
    ctx: ToolContext,
    seen: ToolOutcome | None,
    why: str | None,
    *,
    unstarted: bool,
    free: str | None = None,
) -> str:
    """What a person who is asked about a call that runs an agent should know: which run to
    look at. Its log says what it did, and once it has ended nobody needs to report it.
    ``free``: why a run that had not begun could not be kept from it."""
    note = f"it runs an agent, as run {ctx.idempotency_key}"
    if seen is not None:
        note += ": go on with that run, then with this one, which reads how it ended"
    elif free is not None:
        note += f", which had not begun and may do so now ({free}): go on with this run later"
    elif unstarted:
        note += ", which never began: its journal has no such run"
    else:
        note += ", whose log is gone or cannot be read"
    return f"{note}; {why}" if why else note


def _finished_from(stored: ToolOutputStored) -> ToolFinished:
    """The result of a call whose output is stored: the model reads a preview of it."""
    return ToolFinished(
        turn=stored.turn,
        call_id=stored.call_id,
        name=stored.name,
        output=preview(stored.text, stored.handle),
        duration_ms=stored.duration_ms,
        verdict=stored.verdict,
        verdict_note=stored.verdict_note,
        verified=stored.verified,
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


# What a budget is too when nobody knows a model call's worst case (``Agent._past_share``).
_EACH_PASSES = " And agents that run side by side can each pass the budget by one such call."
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


def _names_of(prices: Mapping[str, Price], model: str) -> list[str]:
    """The names in ``prices`` that are ``model``: its own, prefixed or dated."""
    return [name for name in prices if _same_model(model, name)]


def _priced_as(prices: Mapping[str, Price], model: str, given: tuple[str, ...]) -> str | None:
    """The name in ``prices`` that ``model`` is priced under, or None: its own; for the model
    an agent was made for, however a provider spells it, one of the names it was ``given``
    (the one sent, then the agent's: ``"openai/gpt-5"``); else one that is the same model
    under a prefix or as a dated snapshot (COST-N1). When such names have different prices,
    nobody can say which holds, so the price is unknown. The evals ask here too, so a budget
    of theirs takes the prices an agent takes."""
    if model in prices:
        return model
    if any(_same_model(model, name) for name in given):
        own = next((name for name in given if name in prices), None)
        if own is not None:
            return own
    same = _names_of(prices, model)
    return same[0] if len({prices[name] for name in same}) == 1 else None


@dataclass(frozen=True)
class _Cache:
    """What the agent expects of a provider's prompt cache: the shortest prompt it keeps, in
    tokens, and how many misses in a row are worth a warning."""

    minimum: int
    misses: int


def _cache_of(provider: Provider, model: str) -> _Cache | None:
    """What ``provider`` says about its cache for ``model`` (``cache_ttl``,
    ``cache_minimum``: see ``Provider``), or None when it caches nothing. An attribute of
    another shape is the provider's own name for something else, and is not used."""
    ttl = getattr(provider, "cache_ttl", "")  # "": it does not say
    if ttl is None:
        return None
    told = isinstance(ttl, str) and ttl != ""
    ask = getattr(provider, "cache_minimum", None)
    minimum = ask(model) if callable(ask) else None
    if type(minimum) is not int or minimum < 1:
        minimum = _CACHE_MINIMUM_UNTOLD
    return _Cache(minimum, _CACHE_MISSES_TOLD if told else _CACHE_MISSES_UNTOLD)


def _read_nothing(before: ModelResponded, now: ModelResponded, minimum: int) -> bool:
    """Whether ``now``'s request repeated all of ``before``'s, a prompt long enough to be
    cached, and none of it came from the cache. Each model has a cache of its own, so a reply
    from another model than the one before says nothing, nor does one that several served."""
    if before.usage is None or now.usage is None or not now.cache_safe:
        return False
    prompt = _one_prompt(before)
    if prompt is None or _one_prompt(now) is None:
        return False
    one = before.model is None or now.model is None or _same_model(before.model, now.model)
    return one and prompt >= minimum and now.usage.cache_read_tokens == 0


def _one_prompt(reply: ModelResponded) -> int | None:
    """How long the prompt of ``reply``'s call was, in tokens. ``usage`` is a sum when the call
    ran in parts, and each part read the prompt: then it is the longest part's. None when it is
    not known, or when more than one model read it (a server-side fallback)."""
    if reply.usage is None:
        return None
    parts = reply.cost_by_model
    if any(not _same_model(part.model, parts[0].model) for part in parts):
        return None
    lengths = [part.usage.input_tokens for part in parts if part.usage is not None]
    return max(lengths, default=reply.usage.input_tokens)


def _ordinal(n: int) -> str:
    return {1: "1st", 2: "2nd", 3: "3rd"}.get(n, f"{n}th")


def _what_broke(run: _Run, request: ModelRequest, rendered: bytes) -> PrefixPart | None:
    """The part of ``request`` that no longer repeats the call before it, or None: nothing
    broke, or it cannot be told (C-12). The log's hash of what that call sent comes first: the
    request is held here as it is now, and a provider may have edited it, or another agent
    may have sent it."""
    previous, last = run.previous_request, run.state.last_turn
    if previous is None or last is None:
        return None
    if last.response.prefix_hash != prefix_hash(previous):
        return _rewritten_part(last.response.prefix_hash, previous)
    if is_cache_safe(run.previous_render, rendered):
        return None
    return prefix_break_cause(previous, request)


def _warn_of_break(run: _Run, request: ModelRequest) -> None:
    """Say which call broke the prompt cache, and what changed, when the last reply's call did.
    A forced ``tool_choice`` that lets go is counted, but it is the agent's own doing (ADR
    0009, 5), so it is no news. Nor is the first call after a compaction."""
    last, previous = run.state.turns[-1], run.previous_request
    if last.response.cache_safe:
        return
    planned = run.state.is_planned_break(last.number)
    if planned and last.response.prefix_break in ("history", None):
        return  # the summary took the place of old messages, as it was asked to
    if last.response.prefix_break == "settings" and previous is not None:
        let_go = previous.model_copy(update={"tool_choice": request.tool_choice})
        changed = previous.tool_choice != request.tool_choice
        if changed and prefix_break_cause(let_go, request) is None:
            return
    logger.warning(
        "prompt cache: call %d of run %r does not repeat the call before it: %s. The provider "
        "reads its cache only up to the first change, and what follows is paid for in full.",
        last.number,
        run.run_id,
        _BROKE[last.response.prefix_break],
    )


_BROKE: dict[PrefixPart | None, str] = {
    "system": "the system prompt changed",
    "tools": "the tools changed (a tool, or the order of a schema's keys)",
    "settings": "the settings that shape the reply changed (tool_choice, parallel_tool_calls, "
    "output_type or reasoning_effort)",
    "history": "an earlier message changed",
    None: "its fixed part (the system prompt, the tools, the settings) is written differently",
}


def _all_rates(price: Price) -> tuple[Price | PriceTier, ...]:
    return (price, *(price.tiers or ()))


def _known_tier(model: str) -> PriceTier | None:
    """The step in ``model``'s list price that meshloop knows of (``_PRICE_TIERS``)."""
    for name, tier in _PRICE_TIERS:
        if re.search(rf"(?:^|[/.]){re.escape(name)}(?:$|[-@:])", model) is not None:
            return tier
    return None


def _tier_missing(model: str, price: Price, prompt: int) -> PriceTier | None:
    """The known tier that a prompt of ``prompt`` tokens to ``model`` passes and that
    ``price`` charges less for, or None: its cost is then low by up to the ratio of the two
    rates (C-5)."""
    tier = _known_tier(model)
    if tier is None or prompt <= tier.above_input_tokens:
        return None
    given = price.rates(prompt)
    low = given.input < tier.input or given.output < tier.output
    for rate, known in ((given.cache_read, tier.cache_read), (given.cache_write, tier.cache_write)):
        # A rate left out is never low: a read is then charged as input, a write is unknown.
        low = low or (rate is not None and known is not None and rate < known)
    return tier if low else None


def _tier_advice(tier: PriceTier) -> str:
    return (
        f"Give the Price that step: tiers=(PriceTier(above_input_tokens="
        f"{tier.above_input_tokens}, input={tier.input:g}, output={tier.output:g}, "
        f"cache_read={tier.cache_read:g}, cache_write={tier.cache_write:g}),), where cache_write "
        f"is for 5-minute entries ({2 * tier.input:g} for 1-hour ones)"
    )


def _rates_text(rates: Price | PriceTier) -> str:
    text = f"${rates.input:g} input and ${rates.output:g} output per million tokens"
    for kind, rate in (("read", rates.cache_read), ("write", rates.cache_write)):
        if rate is not None:
            text += f", ${rate:g} for a cache {kind}"
    return text


def _check_price_tier(model: str, usage: Usage, price: Price) -> None:
    """Warn, once per model, when a call's prompt passed a known price tier (Claude Haiku
    5.5 above 100K prompt tokens) and the call was priced below the rate above it (C-5)."""
    tier = _tier_missing(model, price, usage.input_tokens)
    if tier is None:
        return
    given = price.rates(usage.input_tokens)
    _warn_once(
        ("price tier", model),
        "a reply from model %r had %s prompt tokens, past its price tier at %s: above it "
        "the provider charges %s, but prices= gives it %s, so calls past the tier are priced "
        "low. %s, or keep prompts at or under %s tokens.",
        model,
        f"{usage.input_tokens:,}",
        f"{tier.above_input_tokens:,}",
        _rates_text(tier),
        _rates_text(given),
        _tier_advice(tier),
        f"{tier.above_input_tokens:,}",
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
