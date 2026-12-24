"""The agent loop.

A run is one question asked over and over: given the log so far, what happens next?

    decide(state) ->  CallModel     ask the model; record its reply
                      RunTools      run the calls the last reply asked for; record each result
                      AskApproval   some of those calls need a human decision first
                      Finish        record why the run stopped

``decide`` reads the state and nothing else, so the same log always leads to the same next
step. Only two steps touch the outside world, the model call and the tool calls, and each
ends by appending an event. That is why a resumed run continues exactly where a crashed one
stopped, and why a finished run, opened again, returns its result without calling anything.
"""

from __future__ import annotations

import asyncio
import inspect
import time
import uuid
from collections.abc import Awaitable, Callable, Iterable, Mapping
from dataclasses import dataclass
from typing import Any, TypeVar

from .errors import ConfigError, LogError, ProviderError, ReplayError
from .events import (
    ApprovalDecided,
    ApprovalRequested,
    Event,
    ModelResponded,
    Record,
    RunFinished,
    RunStarted,
    ToolFinished,
    ToolStarted,
)
from .journal import Journal, MemoryJournal
from .prompt import build_request, fingerprint, is_cache_safe, prefix_hash, render
from .providers import Provider, resolve
from .result import RunResult
from .state import RunState, Turn, call_signature
from .tools import Tool, Toolbox, ToolContext, idempotency_key
from .types import AssistantMessage, ModelResponse, Price, StopReason, SystemMessage, ToolCall

T = TypeVar("T")
Approve = Callable[[ToolCall, ToolContext], bool | Awaitable[bool]]

DENIED = (
    "Error (denied): a person declined this call, so it did not run. "
    "Do not try it again; carry on without it or explain what you could not do."
)


class Hooks:
    """Extension points. Subclass and override what you need; methods may be sync or async.
    An exception in a hook propagates: a bug in a hook is a bug, not a tool failure."""

    def before_tool(self, call: ToolCall, ctx: ToolContext) -> str | Awaitable[str | None] | None:
        """Return a reason to block the call. The model sees it as ``Error (blocked): ...``."""
        return None

    def after_tool(self, call: ToolCall, result: ToolFinished) -> Awaitable[None] | None:
        return None

    def on_event(self, event: Event) -> Awaitable[None] | None:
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
class Finish:
    reason: StopReason
    answer: str | None = None
    error: str | None = None


Action = CallModel | RunTools | AskApproval | Finish


class Agent:
    """A model, its tools and the rules of the loop. One Agent can serve many runs at once:
    everything about a run lives in that run's log, never on the Agent."""

    def __init__(
        self,
        model: str,
        *,
        tools: Iterable[Tool | Callable[..., Any]] | Toolbox = (),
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
        on_event: Callable[[Event], Awaitable[None] | None] | None = None,
    ) -> None:
        """
        Args:
            model: ``"provider/model"`` (``"groq/llama-3.3-70b-versatile"``), or any model
                name together with ``base_url=`` or ``provider=``.
            system: the system prompt. It is sent first and must not change during a run.
            max_turns: most model calls in one run.
            budget_usd: stop before the next step once this much was spent.
            prices: USD per million tokens, by model name, for providers that report no cost.
            approve: called for tools marked ``requires_approval``. Without it the run pauses
                with ``stop_reason="needs_approval"``; continue it with ``approvals=``.
            loop_limit: stop when the model asks for the same call (same tool, same
                arguments) more than this many times. ``None`` turns the check off.
            journal: where run logs are kept. Default: in memory.
        """
        if max_turns < 1:
            raise ConfigError("max_turns must be at least 1")
        if budget_usd is not None and budget_usd <= 0:
            raise ConfigError("budget_usd must be positive")
        if loop_limit is not None and loop_limit < 1:
            raise ConfigError("loop_limit must be at least 1, or None")
        self.model = model
        self.system = system
        self.toolbox = tools if isinstance(tools, Toolbox) else Toolbox(tools)
        if provider is None:
            provider, self._wire_model = resolve(model, base_url=base_url, api_key=api_key)
        else:
            self._wire_model = model
        self.provider = provider
        self.max_turns = max_turns
        self.budget_usd = budget_usd
        self.prices = dict(prices or {})
        self.approve = approve
        self.loop_limit = loop_limit
        self.max_output_tokens = max_output_tokens
        self.temperature = temperature
        self.journal: Journal = journal if journal is not None else MemoryJournal()
        self.hooks = tuple(hooks)
        self.on_event = on_event
        self._schemas = self.toolbox.schemas()
        self.fingerprint = fingerprint(model=model, system=system, tools=self._schemas)

    # ---- public API -------------------------------------------------------------------

    def run(
        self,
        input: str | None = None,
        *,
        run_id: str | None = None,
        approvals: Mapping[str, bool] | None = None,
    ) -> RunResult:
        """Blocking version of ``arun``, for scripts. Inside a running event loop (Jupyter,
        FastAPI, an async test) use ``await agent.arun(...)`` instead."""
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return asyncio.run(self.arun(input, run_id=run_id, approvals=approvals))
        raise RuntimeError(
            "Agent.run() was called inside a running event loop. Use `await agent.arun(...)`."
        )

    async def arun(
        self,
        input: str | None = None,
        *,
        run_id: str | None = None,
        approvals: Mapping[str, bool] | None = None,
        cancel: asyncio.Event | None = None,
    ) -> RunResult:
        """Start a run, or continue one.

        * New ``run_id`` (or none): starts a run on ``input``.
        * Existing ``run_id``: continues from its log. Finished runs return their result
          without calling the model or any tool. Pass ``approvals={call_id: True/False}`` to
          continue a paused run.
        * ``cancel``: set the event to stop the run cleanly before its next step
          (``stop_reason="cancelled"``). Cancelling the task instead (``task.cancel()``)
          stops at once and leaves the log open, like a crash: the run can be continued.
        """
        run = await _Run.open(self, run_id or uuid.uuid4().hex)
        await run.begin(input, approvals or {})
        while run.state.finished is None:
            action = self._decide(run.state, cancelled=cancel is not None and cancel.is_set())
            match action:
                case Finish():
                    await run.finish(action)
                case AskApproval():
                    if not await self._ask_approval(run, action):
                        return run.result()
                case RunTools():
                    await self._run_tools(run, action)
                case CallModel():
                    await self._call_model(run)
        return run.result()

    async def aclose(self) -> None:
        close = getattr(self.provider, "aclose", None)
        if close is not None:
            await close()

    async def __aenter__(self) -> Agent:
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.aclose()

    # ---- the decision (pure) ----------------------------------------------------------

    def _decide(self, state: RunState, *, cancelled: bool) -> Action:
        if self.budget_usd is not None and not state.cost_known:
            return Finish(
                StopReason.ERROR,
                error=(
                    f"budget_usd is set, but the cost of a call to {self.model!r} is unknown: "
                    "the provider reported none and there is no price for it. Pass prices={...}."
                ),
            )
        turn = state.last_turn
        if turn is not None and not turn.calls:
            return self._final(turn)
        if cancelled:
            return Finish(StopReason.CANCELLED)
        if self.budget_usd is not None and state.cost_usd >= self.budget_usd:
            return Finish(
                StopReason.BUDGET,
                error=f"spent ${state.cost_usd:.6f} of the ${self.budget_usd:g} budget",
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
            undecided = tuple(
                c for c in turn.pending if self._needs_approval(c) and c.id not in state.decisions
            )
            if undecided:
                return AskApproval(turn.number, undecided)
            return RunTools(turn.number, turn.pending)
        if len(state.turns) >= self.max_turns:
            return Finish(StopReason.MAX_TURNS, error=f"used all {self.max_turns} model calls")
        return CallModel()

    def _final(self, turn: Turn) -> Finish:
        message, finish_reason = turn.response.message, turn.response.finish_reason
        if finish_reason == "length":
            return Finish(
                StopReason.MAX_TOKENS,
                answer=message.content or None,
                error="the reply was cut off by the output-token limit",
            )
        if finish_reason == "content_filter":
            return Finish(StopReason.ERROR, error="the provider's content filter blocked the reply")
        if not (message.content or "").strip():
            return Finish(StopReason.ERROR, error="the model returned an empty reply")
        return Finish(StopReason.ANSWER, answer=message.content)

    def _needs_approval(self, call: ToolCall) -> bool:
        tool = self.toolbox.get(call.name)
        return tool is not None and tool.requires_approval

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
        await run.append(
            ModelResponded(
                turn=len(state.turns) + 1,
                message=_unique_call_ids(response.message, state, len(state.turns) + 1),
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
        if response.cost_usd is not None:
            return response.cost_usd
        for name in (response.model, self._wire_model, self.model):
            if name and name in self.prices:
                return self.prices[name].cost(response.usage)
        return None

    async def _ask_approval(self, run: _Run, action: AskApproval) -> bool:
        """Decide every call in ``action``. False means the run pauses for a person."""
        if self.approve is None:
            for call in action.calls:
                if call.id not in run.state.requested:
                    await run.append(ApprovalRequested(turn=action.turn, call=call))
            return False
        for call in action.calls:
            approved = await _maybe_await(self.approve(call, run.context(call, action.turn)))
            await run.append(ApprovalDecided(call_id=call.id, approved=bool(approved)))
        return True

    async def _run_tools(self, run: _Run, action: RunTools) -> None:
        to_run: list[ToolCall] = []
        for call in action.calls:
            ctx = run.context(call, action.turn)
            if run.state.decisions.get(call.id) is False:
                await run.append(_result(action.turn, call, DENIED, "denied"))
                continue
            tool = self.toolbox.get(call.name)
            if call.id in run.state.started_calls and tool is not None and tool.side_effect:
                await run.finish(
                    Finish(
                        StopReason.ERROR,
                        error=(
                            f"call {call.id} ({call.name}) changes the outside world and was "
                            "interrupted before it finished. Its outcome is unknown, so it is "
                            "not run again; check the outside system before doing it by hand."
                        ),
                    )
                )
                return
            reason = None
            for hook in self.hooks:
                reason = await _maybe_await(hook.before_tool(call, ctx))
                if reason:
                    break
            if reason:
                await run.append(
                    _result(action.turn, call, f"Error (blocked): {reason}", "blocked")
                )
                continue
            if tool is not None and tool.side_effect:
                await run.append(
                    ToolStarted(
                        turn=action.turn,
                        call_id=call.id,
                        name=call.name,
                        idempotency_key=ctx.idempotency_key,
                    )
                )
            to_run.append(call)

        async def run_one(call: ToolCall) -> None:
            outcome = await self.toolbox.run(call, run.context(call, action.turn))
            finished = ToolFinished(
                turn=action.turn,
                call_id=call.id,
                name=call.name,
                output=outcome.output,
                error=outcome.error,
                duration_ms=outcome.duration_ms,
            )
            await run.append(finished)  # as each call ends, so a crash loses no finished result
            for hook in self.hooks:
                await _maybe_await(hook.after_tool(call, finished))

        try:
            async with asyncio.TaskGroup() as group:
                for call in to_run:
                    group.create_task(run_one(call))
        except BaseExceptionGroup as group_error:
            if len(group_error.exceptions) == 1:  # surface a single failure as itself
                raise group_error.exceptions[0] from None
            raise

    async def _emit(self, event: Event) -> None:
        for hook in self.hooks:
            await _maybe_await(hook.on_event(event))
        if self.on_event is not None:
            await _maybe_await(self.on_event(event))


class _Run:
    """One run's log and state while it is being driven. Lives only inside ``arun``."""

    def __init__(self, agent: Agent, run_id: str, records: list[Record]) -> None:
        self.agent = agent
        self.run_id = run_id
        self.state = RunState.from_events([r.event for r in records])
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

    async def begin(self, input: str | None, approvals: Mapping[str, bool]) -> None:
        started = self.state.started
        if not self.state.events:
            if input is None:
                raise ValueError("input= is required to start a new run")
            await self.append(
                RunStarted(
                    run_id=self.run_id,
                    input=input,
                    model=self.agent.model,
                    fingerprint=self.agent.fingerprint,
                )
            )
        elif started is None:
            raise LogError(f"run {self.run_id!r}: the log does not start with run_started")
        elif started.fingerprint != self.agent.fingerprint:
            raise ReplayError(
                f"run {self.run_id!r} was started with a different model, system prompt or tool "
                "set. Continue it with the same agent configuration, or start a new run."
            )
        elif input is not None and input != started.input:
            raise ReplayError(f"run {self.run_id!r} already exists with a different input")
        for call_id, approved in approvals.items():
            if call_id not in self.state.requested:
                raise ValueError(
                    f"run {self.run_id!r} has no approval request for call {call_id!r}"
                )
            previous = self.state.decisions.get(call_id)
            if previous is None:
                await self.append(ApprovalDecided(call_id=call_id, approved=bool(approved)))
            elif previous != bool(approved):
                raise ValueError(
                    f"call {call_id!r} was already {'approved' if previous else 'denied'}"
                )

    async def append(self, event: Event) -> None:
        async with self._lock:  # concurrent tool calls append one at a time, in seq order
            record = Record(seq=self._seq, at=time.time(), event=event)
            await self.agent.journal.append(self.run_id, record)
            self._seq += 1
            self.state.apply(event)
            await self.agent._emit(event)

    async def finish(self, action: Finish) -> None:
        await self.append(
            RunFinished(stop_reason=action.reason, answer=action.answer, error=action.error)
        )

    def context(self, call: ToolCall, turn: int) -> ToolContext:
        return ToolContext(
            run_id=self.run_id,
            call_id=call.id,
            turn=turn,
            idempotency_key=idempotency_key(self.run_id, call.id),
        )

    def result(self) -> RunResult:
        state, finished = self.state, self.state.finished
        system = (SystemMessage(content=self.agent.system),) if self.agent.system else ()
        if finished is not None:
            reason, answer, error, pending = (
                finished.stop_reason,
                finished.answer,
                finished.error,
                (),
            )
        else:  # only a paused run returns without a run_finished event
            reason, answer, error = StopReason.NEEDS_APPROVAL, None, None
            pending = tuple(
                r.call for cid, r in state.requested.items() if cid not in state.decisions
            )
        return RunResult(
            run_id=self.run_id,
            stop_reason=reason,
            answer=answer,
            error=error,
            turns=len(state.turns),
            usage=state.usage,
            cost_usd=state.cost_usd if state.cost_known else None,
            prefix_breaks=state.prefix_breaks,
            pending_approvals=pending,
            messages=system + tuple(state.messages()),
            events=tuple(state.events),
        )


def _result(turn: int, call: ToolCall, output: str, error: Any) -> ToolFinished:
    return ToolFinished(turn=turn, call_id=call.id, name=call.name, output=output, error=error)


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


async def _maybe_await(value: T | Awaitable[T]) -> T:
    if inspect.isawaitable(value):
        return await value
    return value
