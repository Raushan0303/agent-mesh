"""The agent loop.

A run is one question asked over and over: given the log so far, what happens next?

    decide(state) ->  CallModel     ask the model; record its reply
                      RunTools      run the calls the last reply asked for; record each result
                      AskApproval   some of those calls need a person's decision first
                      AwaitOutcome  a call that changes the outside world was cut off and
                                    nobody knows whether it took effect: a person must say
                      Finish        record why the run stopped

``decide`` reads the state and nothing else, so the same log always leads to the same next
step. Only two steps touch the outside world, the model call and the tool calls, and each
ends by appending an event. That is why a resumed run continues where a crashed one
stopped, and why a finished run, opened again, returns its result without calling anything.

One caller drives a run at a time: ``arun`` holds the run's lease, and a second caller gets
``RunBusyError`` instead of racing the first. ``aget`` reads a run without driving it.
"""

from __future__ import annotations

import asyncio
import contextlib
import inspect
import math
import threading
import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable, Iterable, Mapping
from contextlib import AbstractAsyncContextManager
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, TypeVar

from .errors import ConfigError, LogError, ProviderError, ReplayError, RunBusyError
from .events import (
    ApprovalDecided,
    ApprovalRequested,
    Event,
    ModelResponded,
    OutcomeRequested,
    Record,
    RunFinished,
    RunStarted,
    ToolErrorKind,
    ToolFinished,
    ToolStarted,
)
from .journal import Journal, LeasingJournal, MemoryJournal
from .prompt import build_request, fingerprint, is_cache_safe, prefix_hash, render
from .providers import Provider, resolve
from .result import RunResult
from .state import RunState, Turn, call_signature
from .tools import Tool, Toolbox, ToolContext, idempotency_key
from .types import (
    AssistantMessage,
    ModelResponse,
    Price,
    StopReason,
    SystemMessage,
    ToolCall,
    clean_text,
)

T = TypeVar("T")
Approve = Callable[[ToolCall, ToolContext], bool | Awaitable[bool]]
OnEvent = Callable[[str, Record], Awaitable[None] | None]

DENIED = (
    "Error (denied): a person declined this call, so it did not run. "
    "Do not try it again; carry on without it or explain what you could not do."
)
CANCELLED_INSIDE = "Error (exception): the tool's task was cancelled before it returned a result."
# How many times an idempotent call that keeps being cut off is started before a person has
# to look at it. Each start is a ToolStarted event, so the count survives crashes.
IDEMPOTENT_ATTEMPTS = 3


class Hooks:
    """Extension points. Subclass and override what you need; methods may be sync or async.
    An exception in a hook propagates: a bug in a hook is a bug, not a tool failure."""

    def before_tool(self, call: ToolCall, ctx: ToolContext) -> str | Awaitable[str | None] | None:
        """Return a reason to block the call. The model sees it as ``Error (blocked): ...``.
        Runs for every call of a turn before any of them starts."""
        return None

    def after_tool(
        self, call: ToolCall, result: ToolFinished, ctx: ToolContext
    ) -> Awaitable[None] | None:
        """Called once a call's result is stored."""
        return None

    def on_event(self, run_id: str, record: Record) -> Awaitable[None] | None:
        """Called for every event, in log order, right after it is stored. Keep it fast."""
        return None


@dataclass(frozen=True, slots=True)
class CallModel:
    pass


@dataclass(frozen=True, slots=True)
class RunTools:
    turn: int
    calls: tuple[ToolCall, ...]


@dataclass(frozen=True, slots=True)
class AskApproval:
    turn: int
    calls: tuple[ToolCall, ...]


@dataclass(frozen=True, slots=True)
class AwaitOutcome:
    turn: int
    calls: tuple[ToolCall, ...]


@dataclass(frozen=True, slots=True)
class Finish:
    reason: StopReason
    answer: str | None = None
    error: str | None = None


Action = CallModel | RunTools | AskApproval | AwaitOutcome | Finish


class Agent:
    """A model, its tools and the rules of the loop. One Agent can serve many runs at once:
    everything about a run lives in that run's log, never on the Agent.

    Settings are fixed once the Agent is made: they are part of every run's fingerprint, and
    a run must be continued with the settings it started with. Make a new Agent instead.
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
        max_turns: int = 10,
        budget_usd: float | None = None,
        prices: Mapping[str, Price] | None = None,
        approve: Approve | None = None,
        loop_limit: int | None = 3,
        max_output_tokens: int | None = None,
        temperature: float | None = None,
        journal: Journal | None = None,
        hooks: Iterable[Hooks] = (),
        on_event: OnEvent | None = None,
    ) -> None:
        """
        Args:
            model: ``"provider/model"`` (``"groq/llama-3.3-70b-versatile"``), or any model
                name together with ``base_url=`` or ``provider=``.
            tools: one tool or function, a list of them, or a ``Toolbox``. A function becomes
                a tool through ``tool()``.
            system: the system prompt. It is sent first and must not change during a run.
            max_turns: most model calls in one run.
            budget_usd: stop before the next step once this much was spent.
            prices: USD per million tokens, by model name, for providers that report no cost.
            approve: called for tools marked ``requires_approval``. Without it the run pauses
                with ``stop_reason="needs_approval"``; continue it with ``approvals=``.
            loop_limit: stop when the model asks for the same call (same tool, same
                arguments) more than this many times. ``None`` turns the check off.
            journal: where run logs are kept. Default: in memory.
            on_event: called with ``(run_id, record)`` for every event once it is stored.
        """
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
        self.model = model
        self.system = clean_text(system) if system is not None else None
        self.toolbox = tools if isinstance(tools, Toolbox) else Toolbox(tools)
        if provider is None:
            provider, self._wire_model = resolve(model, base_url=base_url, api_key=api_key)
        else:
            self._wire_model = model
        self.provider = provider
        self.max_turns = max_turns
        self.budget_usd = budget_usd
        self.prices: Mapping[str, Price] = MappingProxyType(dict(prices or {}))
        self.approve = approve
        self.loop_limit = loop_limit
        self.max_output_tokens = max_output_tokens
        self.temperature = temperature
        self.journal: Journal = journal if journal is not None else MemoryJournal()
        self.hooks = tuple(hooks)
        self.on_event = on_event
        self._schemas = self.toolbox.schemas()
        self.fingerprint = fingerprint(
            model=model, system=self.system, tools=self._schemas, rules=self._rules()
        )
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
            tool = self.toolbox.get(schema.name)
            assert tool is not None  # the schemas come from the toolbox
            rules[schema.name] = {
                "requires_approval": tool.requires_approval,
                "side_effect": tool.side_effect,
                "idempotent": tool.idempotent,
            }
        return rules

    # ---- public API -------------------------------------------------------------------

    def run(
        self,
        input: str | None = None,
        *,
        run_id: str | None = None,
        approvals: Mapping[str, bool] | None = None,
        outcomes: Mapping[str, str] | None = None,
    ) -> RunResult:
        """Blocking version of ``arun``, for scripts. Inside a running event loop (Jupyter,
        FastAPI, an async test) use ``await agent.arun(...)`` instead."""
        _no_running_loop("run")
        return asyncio.run(
            self._run_and_close(input, run_id=run_id, approvals=approvals, outcomes=outcomes)
        )

    async def _run_and_close(
        self,
        input: str | None,
        *,
        run_id: str | None,
        approvals: Mapping[str, bool] | None,
        outcomes: Mapping[str, str] | None,
    ) -> RunResult:
        try:
            return await self.arun(input, run_id=run_id, approvals=approvals, outcomes=outcomes)
        finally:
            await self.aclose()  # the HTTP client belongs to this event loop, which ends here

    async def arun(
        self,
        input: str | None = None,
        *,
        run_id: str | None = None,
        approvals: Mapping[str, bool] | None = None,
        outcomes: Mapping[str, str] | None = None,
        cancel: asyncio.Event | None = None,
    ) -> RunResult:
        """Start a run, or continue one.

        * New ``run_id`` (or none): starts a run on ``input``.
        * Existing ``run_id``: continues from its log. Finished runs return their result
          without calling the model or any tool.
        * ``approvals={call_id: True/False}`` continues a run paused with
          ``stop_reason="needs_approval"``.
        * ``outcomes={call_id: "what happened"}`` continues a run paused with
          ``stop_reason="outcome_unknown"``: check the outside system, then say what the
          call did. The text is what the model reads as that call's result.
        * ``cancel``: set the event to stop the run cleanly before its next step
          (``stop_reason="cancelled"``). Cancelling the task instead (``task.cancel()``)
          stops at once and leaves the log open, like a crash: the run can be continued.

        Raises ``RunBusyError`` if another caller is driving this run right now.
        """
        run_id = run_id or uuid.uuid4().hex
        async with self._lease(run_id):
            run = await _Run.open(self, run_id)
            await run.begin(input, approvals or {}, outcomes or {})
            while run.state.finished is None:
                before = len(run.state.events)
                action = self._decide(run.state, cancelled=cancel is not None and cancel.is_set())
                match action:
                    case Finish():
                        await run.finish(action)
                    case AskApproval():
                        if not await self._ask_approval(run, action):
                            return run.result()
                    case AwaitOutcome():
                        await self._await_outcome(run, action)
                        return run.result()
                    case RunTools():
                        await self._run_tools(run, action)
                    case CallModel():
                        await self._call_model(run)
                if len(run.state.events) == before:  # every step must add to the log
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
        close = getattr(self.provider, "aclose", None)
        if close is not None:
            await close()

    async def __aenter__(self) -> Agent:
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.aclose()

    def _lease(self, run_id: str) -> AbstractAsyncContextManager[None]:
        if isinstance(self.journal, LeasingJournal):
            return self.journal.lease(run_id)
        return _local_lease(self.journal, run_id)

    # ---- the decision (pure) ----------------------------------------------------------

    def _decide(self, state: RunState, *, cancelled: bool) -> Action:
        turn = state.last_turn
        if turn is not None:
            reason = turn.response.finish_reason
            if reason == "content_filter":  # never act on a reply the provider blocked
                return Finish(
                    StopReason.ERROR, error="the provider's content filter blocked the reply"
                )
            if not turn.calls:  # a final answer, kept even when its cost is unknown
                return self._final(turn)
            # A call that was cut off comes before cancel and budget: those would end the
            # run and bury a side effect that nobody has checked.
            stuck = self._waiting_on_person(state)
            if stuck:
                return AwaitOutcome(turn.number, stuck)
        if self.budget_usd is not None and not state.cost_known:
            return Finish(
                StopReason.ERROR,
                error=(
                    f"budget_usd is set, but the cost of a call to {self.model!r} is unknown: "
                    "the provider reported none and there is no price for it. Pass prices={...}."
                ),
            )
        if cancelled:
            return Finish(StopReason.CANCELLED, error=_cut_off_note(state))
        if self.budget_usd is not None and state.cost_usd >= self.budget_usd:
            note = _cut_off_note(state)
            return Finish(
                StopReason.BUDGET,
                error=f"spent ${state.cost_usd:.6f} of the ${self.budget_usd:g} budget"
                + (f"; {note}" if note else ""),
            )
        if turn is not None and turn.pending:
            if self.loop_limit is not None:
                for call in turn.pending:
                    count = state.signatures[call_signature(call)]
                    if count > self.loop_limit:
                        return Finish(
                            StopReason.LOOP_DETECTED,
                            error=f"the model asked for {call.name} with the same arguments {count} times",
                        )
            # A call the log says was sent for approval still needs it, whatever the tool's
            # flag says now; the fingerprint also refuses a resume after the flags changed.
            undecided = tuple(
                c
                for c in turn.pending
                if (self._needs_approval(c) or c.id in state.requested)
                and c.id not in state.decisions
            )
            if undecided:
                return AskApproval(turn.number, undecided)
            return RunTools(turn.number, turn.pending)
        if len(state.turns) >= self.max_turns:
            return Finish(StopReason.MAX_TURNS, error=f"used all {self.max_turns} model calls")
        return CallModel()

    def _waiting_on_person(self, state: RunState) -> tuple[ToolCall, ...]:
        """Calls that were cut off and may not simply run again: only a person can say what
        they did. An idempotent tool runs again with the same key, a few times at most."""
        return tuple(
            c
            for c in state.cut_off_calls()
            if c.id in state.outcome_requests
            or not (self._idempotent(c) and state.attempts[c.id] < IDEMPOTENT_ATTEMPTS)
        )

    def _final(self, turn: Turn) -> Finish:
        message, finish_reason = turn.response.message, turn.response.finish_reason
        if finish_reason == "length":
            return Finish(
                StopReason.MAX_TOKENS,
                answer=message.content or None,
                error="the reply was cut off by the output-token limit",
            )
        if not (message.content or "").strip():
            return Finish(StopReason.ERROR, error="the model returned an empty reply")
        return Finish(StopReason.ANSWER, answer=message.content)

    def _needs_approval(self, call: ToolCall) -> bool:
        tool = self.toolbox.get(call.name)
        return tool is not None and tool.requires_approval

    def _idempotent(self, call: ToolCall) -> bool:
        tool = self.toolbox.get(call.name)
        return tool is not None and tool.idempotent

    # ---- the steps that touch the outside world ---------------------------------------

    async def _call_model(self, run: _Run) -> None:
        state = run.state
        request = build_request(
            model=self._wire_model,
            system=self.system,
            tools=self._schemas,
            messages=state.messages(),
            max_output_tokens=self.max_output_tokens,
            temperature=self.temperature,
        )
        rendered = render(request)
        started = time.perf_counter()
        try:
            response = await self.provider.complete(request)
        except ProviderError as exc:
            await run.finish(Finish(StopReason.ERROR, error=f"model call failed: {exc}"))
            return
        turn = len(state.turns) + 1
        await run.append(
            ModelResponded(
                turn=turn,
                message=_unique_call_ids(_clean_message(response.message), state, turn),
                usage=response.usage,
                cost_usd=self._cost(response),
                finish_reason=response.finish_reason,
                model=response.model,
                latency_ms=(time.perf_counter() - started) * 1000,
                prefix_hash=prefix_hash(request),
                cache_safe=is_cache_safe(run.previous_render, rendered),
            )
        )
        run.previous_render = rendered

    def _cost(self, response: ModelResponse) -> float | None:
        """The call's cost: what the provider reported, else priced from its tokens. A
        reported cost that is not a finite, non-negative number counts as unknown, and so
        does a reply without token counts: pricing it would make it look free. A call that
        several models served is priced part by part, each at its own model's price."""
        reported = response.cost_usd
        if reported is not None:
            return reported if math.isfinite(reported) and reported >= 0 else None
        if response.usage is None:
            return None
        if response.usage_by_model:
            total = 0.0
            for part in response.usage_by_model:
                price = self._price(part.model)
                cost = price.cost(part.usage) if price is not None else None
                if cost is None:
                    return None
                total += cost
            return total
        for name in (response.model, self._wire_model, self.model):
            if name and name in self.prices:
                return self.prices[name].cost(response.usage)
        return None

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

    async def _await_outcome(self, run: _Run, action: AwaitOutcome) -> None:
        """Record that the run waits for a person, once per call, so that anyone reading the
        log can tell this pause from a call that is still running."""
        for call in action.calls:
            if call.id not in run.state.outcome_requests:
                await run.append(OutcomeRequested(turn=action.turn, call=call))

    async def _run_tools(self, run: _Run, action: RunTools) -> None:
        turn = action.turn
        # 1. Everything that needs no tool comes first: denials, then every hook. No call
        #    is marked as started until all of it has passed, so a hook that raises leaves
        #    no call looking cut off.
        ready: list[ToolCall] = []
        skipped: list[ToolFinished] = []
        for call in action.calls:
            if run.state.decisions.get(call.id) is False:
                skipped.append(_tool_result(turn, call, DENIED, "denied"))
                continue
            reason = await self._blocked(call, run.context(call, turn))
            if reason:
                skipped.append(_tool_result(turn, call, f"Error (blocked): {reason}", "blocked"))
                continue
            ready.append(call)
        for finished in skipped:
            await run.append(finished)

        # 2. Run the rest at the same time. A side effect is announced (ToolStarted) right
        #    before it runs, and each result is stored the moment it is ready, so a crash
        #    loses no finished result.
        async def run_one(call: ToolCall) -> None:
            ctx = run.context(call, turn)
            tool = self.toolbox.get(call.name)
            if tool is not None and tool.side_effect:
                await run.append(
                    ToolStarted(
                        turn=turn,
                        call_id=call.id,
                        name=call.name,
                        idempotency_key=ctx.idempotency_key,
                    )
                )
            outcome = await self.toolbox.run(call, ctx)
            if outcome.unknown:
                return  # no result: the call stays open, and the next step pauses or retries
            finished = ToolFinished(
                turn=turn,
                call_id=call.id,
                name=call.name,
                output=clean_text(outcome.output),
                error=outcome.error,
                duration_ms=outcome.duration_ms,
            )
            await run.append(finished)
            for hook in self.hooks:
                await _maybe_await(hook.after_tool(call, finished, ctx))

        try:
            async with asyncio.TaskGroup() as group:
                for call in ready:
                    group.create_task(run_one(call))
        except BaseExceptionGroup as group_error:
            if len(group_error.exceptions) == 1:  # surface a single failure as itself
                raise group_error.exceptions[0] from None
            raise

        # 3. To TaskGroup, a task that ends by cancelling itself (a tool that re-raises a
        #    CancelledError it caught) is cancelled, not failed, so it can end without a
        #    result. A read-only call would then run again at every step, forever: record
        #    it. A side effect stays open, and the next step treats it as cut off.
        results = run.state.turns[-1].results
        for call in ready:
            tool = self.toolbox.get(call.name)
            if call.id not in results and (tool is None or not tool.side_effect):
                await run.append(_tool_result(turn, call, CANCELLED_INSIDE, "exception"))

    async def _blocked(self, call: ToolCall, ctx: ToolContext) -> str | None:
        for hook in self.hooks:
            reason = await _maybe_await(hook.before_tool(call, ctx))
            if reason:
                return str(reason)
        return None

    async def _emit(self, run_id: str, record: Record) -> None:
        for hook in self.hooks:
            await _maybe_await(hook.on_event(run_id, record))
        if self.on_event is not None:
            await _maybe_await(self.on_event(run_id, record))


class _Run:
    """One run's log and state while it is being driven. Lives only inside ``arun``."""

    def __init__(self, agent: Agent, run_id: str, records: list[Record]) -> None:
        self.agent = agent
        self.run_id = run_id
        self.state = _fold(records, run_id)
        self._seq = len(records)
        self._lock = asyncio.Lock()
        self.previous_render: bytes | None = None
        if self.state.turns:  # resuming: rebuild what the last model call was sent
            self.previous_render = render(
                build_request(
                    model=agent._wire_model,
                    system=agent.system,
                    tools=agent._schemas,
                    messages=self.state.messages_before_last_turn(),
                )
            )

    @classmethod
    async def open(cls, agent: Agent, run_id: str) -> _Run:
        return cls(agent, run_id, await agent.journal.load(run_id))

    async def begin(
        self, input: str | None, approvals: Mapping[str, bool], outcomes: Mapping[str, str]
    ) -> None:
        """Check everything the caller passed, then write it. A mistake writes nothing."""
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
        else:
            started = state.started
            assert started is not None  # the fold refuses a log that starts otherwise
            if started.fingerprint != agent.fingerprint:
                raise ReplayError(
                    f"run {self.run_id!r} was started with a different model, system prompt, "
                    "tool set or tool rules. Continue it with the same agent configuration, "
                    "or start a new run."
                )
            if input is not None and clean_text(input) != started.input:
                raise ReplayError(f"run {self.run_id!r} already exists with a different input")
        # A decision repeated as it was is a harmless retry (a double-submitted form), even on
        # a finished run; a changed one raises. Only a new one is refused once the run ended.
        decisions = self._check_approvals(approvals)
        reports = self._check_outcomes(outcomes)
        if (decisions or reports) and state.finished is not None:
            raise ValueError(
                f"run {self.run_id!r} has finished ({state.finished.stop_reason}); "
                "it takes no more decisions"
            )

        if input is not None and not state.events:
            await self.append(
                RunStarted(
                    run_id=self.run_id,
                    input=clean_text(input),
                    model=agent.model,
                    fingerprint=agent.fingerprint,
                    nonce=uuid.uuid4().hex,
                    system=agent.system,
                )
            )
        for call_id, approved in decisions:
            await self.append(ApprovalDecided(call_id=call_id, approved=approved))
        for finished in reports:
            await self.append(finished)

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

    def _check_outcomes(self, outcomes: Mapping[str, str]) -> list[ToolFinished]:
        cut_off = {c.id: c for c in self.state.cut_off_calls()}
        turn = self.state.last_turn
        reports: list[ToolFinished] = []
        for call_id, text in outcomes.items():
            if not isinstance(text, str) or not text.strip():
                raise TypeError(
                    f"outcomes[{call_id!r}] must be the text the model will read as the call's "
                    'result, such as "Sent: message id 4711" or "Not sent: the API has no record"'
                )
            call = cut_off.get(call_id)
            if call is None or turn is None:
                raise ValueError(
                    f"run {self.run_id!r} has no cut-off call {call_id!r} whose outcome is unknown"
                )
            reports.append(
                ToolFinished(
                    turn=turn.number,
                    call_id=call.id,
                    name=call.name,
                    output=clean_text(text),
                    reported=True,
                )
            )
        return reports

    async def append(self, event: Event) -> None:
        async with self._lock:  # concurrent tool calls append one at a time, in seq order
            record = Record(seq=self._seq, at=time.time(), event=event)
            write = asyncio.ensure_future(self.agent.journal.append(self.run_id, record))
            try:
                await asyncio.shield(write)
            except asyncio.CancelledError:
                # The write goes on in its thread and may land. Wait for it, so the state
                # never falls behind the log (the next append would reuse its seq), then let
                # the cancellation through.
                await asyncio.wait({write})
                if not write.cancelled() and write.exception() is None:
                    self._commit(record)
                raise
            self._commit(record)
            await self.agent._emit(self.run_id, record)

    def _commit(self, record: Record) -> None:
        self._seq += 1
        self.state.apply(record.event)

    async def finish(self, action: Finish) -> None:
        await self.append(
            RunFinished(stop_reason=action.reason, answer=action.answer, error=action.error)
        )

    def context(self, call: ToolCall, turn: int) -> ToolContext:
        started = self.state.started
        return ToolContext(
            run_id=self.run_id,
            call_id=call.id,
            turn=turn,
            idempotency_key=idempotency_key(
                self.run_id, call.id, started.nonce if started is not None else ""
            ),
        )

    def result(self) -> RunResult:
        return _run_result(self.agent, self.run_id, self.state)


def _fold(records: list[Record], run_id: str) -> RunState:
    """The state of a stored run, after checking that its records belong together."""
    for index, record in enumerate(records):
        if record.seq != index:
            raise LogError(f"run {run_id!r}: record {index} has seq {record.seq}")
    state = RunState.from_events([r.event for r in records])
    if state.started is not None and state.started.run_id != run_id:
        raise LogError(f"the log opened for run {run_id!r} belongs to run {state.started.run_id!r}")
    return state


def _run_result(agent: Agent, run_id: str, state: RunState) -> RunResult:
    """What the log says about a run. A pause is reported only once the log records it
    (``approval_requested``, ``outcome_requested``): a call that started and has no result
    may be running right now, so on its own it is no reason to call anyone."""
    finished, started = state.finished, state.started
    unknown = state.cut_off_calls()
    pending: tuple[ToolCall, ...] = ()
    reason: StopReason | None
    answer: str | None = None
    error: str | None = None
    if finished is not None:
        reason, answer, error = finished.stop_reason, finished.answer, finished.error
    else:
        pending = tuple(r.call for cid, r in state.requested.items() if cid not in state.decisions)
        asked = tuple(c for c in unknown if c.id in state.outcome_requests)
        if asked:
            reason, unknown = StopReason.OUTCOME_UNKNOWN, asked
        elif pending:
            reason = StopReason.NEEDS_APPROVAL
        else:
            reason = None  # running now, or cut off by a crash: continue it with arun
    system = started.system if started is not None else agent.system
    head = (SystemMessage(content=system),) if system else ()
    return RunResult(
        run_id=run_id,
        stop_reason=reason,
        finished=finished is not None,
        answer=answer,
        error=error,
        turns=len(state.turns),
        usage=state.usage if state.usage_known else None,
        cost_usd=state.cost_usd if state.cost_known else None,
        prefix_breaks=state.prefix_breaks,
        pending_approvals=pending,
        unknown_outcomes=unknown,
        messages=head + tuple(state.messages()),
        events=tuple(state.events),
    )


def _cut_off_note(state: RunState) -> str | None:
    calls = state.cut_off_calls()
    if not calls:
        return None
    names = ", ".join(f"{c.id} ({c.name})" for c in calls)
    return f"cut off before it finished, so its outcome is unknown: {names}"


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
    seen = state.call_ids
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


_local_leases: set[tuple[int, str]] = set()
_local_leases_lock = threading.Lock()


@contextlib.asynccontextmanager
async def _local_lease(journal: Journal, run_id: str) -> AsyncIterator[None]:
    """For a journal without ``lease``: stops a second driver in this process only."""
    key = (id(journal), run_id)
    with _local_leases_lock:
        if key in _local_leases:
            raise RunBusyError(f"run {run_id!r} is already being driven in this process")
        _local_leases.add(key)
    try:
        yield
    finally:
        with _local_leases_lock:
            _local_leases.discard(key)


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
