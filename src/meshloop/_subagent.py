"""An agent as a tool of another agent (``Agent.as_tool``).

The call's run is a run of its own, with a log of its own, and its id is the call's idempotency
key. That key is the same whenever the call runs again (a crash, a pause, a poll), so the call
goes on with the run it started and never starts a second one. What the other agent did is in
that log, so nobody has to guess it.

A call ends in one of four ways:

* the agent answered: the answer is the result;
* it ended without an answer (its budget, an error, a refusal): the result is an error, which
  says why, and what had already been done (``ChildFailed``);
* it is not over (it waits for a person, or for its provider): there is no result, and the run
  that made the call pauses too (``ChildWaits``);
* it used up what the calling run gave it of its budget: that is no result either. It goes on from
  where it stopped as soon as there is more to give (``_shares.py``).

A cancel of the run that made the call reaches the agent's run too, and ends it.

Whichever it is, what the agent has cost so far is reported (``ToolContext.report_cost``).
"""

from __future__ import annotations

import asyncio
import dataclasses
import logging
import math
import time
from collections.abc import Iterator, Sequence
from typing import TYPE_CHECKING, Any

from ._shares import NOTHING, Share, left_to_spend, stopped_by_its_caller
from .errors import StorageError
from .events import ToolFinished, WaitingChild
from .result import RunResult
from .state import RunState, is_progress
from .tools import (
    ChildFailed,
    ChildWaits,
    Tool,
    ToolContext,
    ToolFailure,
    ToolOutcome,
    _exception_text,
    _failed,
    _of_child,
    _outcome,
    _redact_urls,
    _with_costs,
    idempotency_key,
)
from .types import StopReason, ToolCall

if TYPE_CHECKING:
    from .agent import Agent

logger = logging.getLogger("meshloop.agent")

# What the model sees. Part of the fingerprint of every agent that has such a tool, so a change
# here would keep its open runs from going on.
_PARAMETERS: dict[str, Any] = {
    "type": "object",
    "properties": {
        "input": {
            "type": "string",
            "description": "The task, in plain words, with everything needed to do it: the "
            "agent sees nothing else of this conversation.",
        }
    },
    "required": ["input"],
    "additionalProperties": False,
}
# Results that say the tool never ran.
_NOT_RUN = ("unknown_tool", "bad_arguments", "denied", "blocked")
# The note of a wait for a run that stopped without a word: only its process can tell more.
CUT_OFF = "it is running, or cut off"
# The note of a wait for a run that may not act yet: the budget was spent before it began.
NOT_STARTED = "it has not started yet"
_SHOWN_CALLS = 10  # how many finished side effects an error names
_SHOWN_CHARS = 300  # how much of each one's arguments, and of its result


class NoBudgetLeft(ValueError):
    """``arun(parent=...)`` was to start a run, and the parent's budget is spent."""


class AgentTool(Tool):
    """The tool ``Agent.as_tool`` makes. It changes the outside world when a tool of the agent
    does; a repeat of the call is then safe, since the agent's run id is the call's key. It has
    no timeout of its own: the agent's limits and its tools' timeouts bound its run."""

    def __init__(
        self,
        agent: Agent,
        *,
        name: str,
        description: str,
        requires_approval: bool,
        max_output_chars: int,
    ) -> None:
        super().__init__(
            name=name,
            description=description,
            parameters=_PARAMETERS,
            requires_approval=requires_approval,
            idempotent=requires_approval or _acts(agent),
            timeout_s=math.inf,
            key_valid_s=None,  # the key is the id of a run, which its journal never forgets
            max_output_chars=max_output_chars,
        )
        self.agent = agent

    def parse(self, arguments: str) -> dict[str, Any]:
        args = super().parse(arguments)
        extra = ", ".join(sorted(set(args) - {"input"}))
        if extra:
            raise ToolFailure("bad_arguments", f"unknown arguments: {extra}. It takes: input.")
        task = args.get("input")
        if not isinstance(task, str) or not task.strip():
            raise ToolFailure("bad_arguments", "input must be the task, as text that is not empty.")
        return args

    async def invoke(self, args: dict[str, Any], ctx: ToolContext) -> str:
        run_id = ctx.idempotency_key
        try:
            result = await self.agent.arun(
                args["input"], run_id=run_id, parent=ctx, cancel=ctx._cancel
            )
        except NoBudgetLeft:
            raise ToolFailure(
                "exception",
                "the budget is spent, so the agent did not start. It did nothing.",
                final=True,
            ) from None
        except Exception as exc:
            # Another caller drives the run, its log cannot be written, its settings changed:
            # whatever it is, the run is still there, and an error here would make the model ask
            # for the same work again, in a new run.
            stands = await self._report_cost(ctx)
            note = f"going on with it raised {_exception_text(exc)}"
            started = await self._may_have_started(ctx)
            waits = self._waiting(ctx, stands, None, note)
            raise ChildWaits(waits, exc, started=started) from None
        if self._is_short(result) and self._may_get_more(result, ctx):
            ctx.report_cost(result.cost_usd, child_run_id=result.run_id)
            raise ChildWaits(self._waiting(ctx, result, StopReason.BUDGET, result.error))
        return self._answer(result, ctx)

    def _is_short(self, result: RunResult) -> bool:
        """Whether the run ended because it had used up what the calling run gave it."""
        if result.stop_reason is not StopReason.BUDGET:
            return False
        return stopped_by_its_caller(RunState.from_events(list(result.events)), self.agent.limits)

    def _may_get_more(self, result: RunResult, ctx: ToolContext) -> bool:
        """Whether the calling run can go on with a run that used up what it was given. Not when
        that run was alone, had all there is for it, and still did nothing: then it has ended for
        good. One that waited for a person meanwhile ran under what it was given before, so it is
        asked whether what there is now would let it go on. So is every one when this run has no
        budget: only one that was kept from beginning can go on then."""
        share, left = ctx._share, ctx.budget_left_usd
        if share is None:
            return False
        did_something = result.cost_usd is None or result.cost_usd > share.counted_usd
        if left is not None and (share.together or left == 0.0 or did_something):
            return True
        # This log need not say yet that it waits for the run. Once it does, there is more to give.
        told = dataclasses.replace(ctx, _share=dataclasses.replace(share, known=True))
        return self.agent._more_for(RunState.from_events(list(result.events)), told) is not None

    async def short(self, ctx: ToolContext) -> tuple[float | None, WaitingChild] | None:
        """For a call whose run used up what it was given: its cost, and the wait to store. None
        for any other, and when its log cannot be read."""
        try:
            stands = await self.stands(ctx)
        except Exception:
            return None
        if stands is None or stands[1] is None or stands[1].stop_reason is not StopReason.BUDGET:
            return None
        return stands[0], stands[1]

    async def stands(
        self, ctx: ToolContext, *, below: bool = False
    ) -> tuple[float | None, WaitingChild | None] | None:
        """What the call's run has cost by its log, and the wait to store when it is not over (one
        that used up what it was given is not). None: there is no such run. Raises what the
        journal raises. ``below``: by the logs of its own agents too."""
        result = await self.agent.aget(ctx.idempotency_key)
        if result is None:
            return None
        if self._is_short(result):
            return result.cost_usd, self._waiting(ctx, result, StopReason.BUDGET, result.error)
        if result.finished:
            return result.cost_usd, None
        waits = self._waiting(ctx, result, result.stop_reason, _why_open(result))
        if not below:
            return result.cost_usd, waits
        cost = await _cost_with_agents(result, self.agent)
        if waits.holds_usd is not None:  # what its agents have spent, it no longer holds
            more = math.inf if cost is None else cost - (result.cost_usd or 0.0)
            waits = waits.model_copy(update={"holds_usd": max(0.0, waits.holds_usd - more)})
        return cost, waits

    async def look(self, ctx: ToolContext) -> ToolOutcome | None:
        """How the call's run stands, read from its log and without driving it: the outcome the
        call would have now. None: there is no such run, or its log cannot be read."""
        try:
            result = await self.agent.aget(ctx.idempotency_key)
        except Exception:
            return None
        if result is None:
            return None
        start = time.perf_counter()
        try:
            outcome = _outcome(self, self._answer(result, ctx), None, False, start)
        except ToolFailure as exc:
            output, error, unknown = _failed(self.name, self, exc, ctx)
            outcome = _of_child(_outcome(self, output, error, unknown, start), exc)
        return _with_costs(outcome, ctx)

    async def stop(self, ctx: ToolContext) -> None:
        """Pass a cancel on to the call's run, so that it ends and nobody is asked about it. One
        that cannot end now (a side effect of its own nobody has checked, another caller driving
        it) stays open, and ``look`` says so."""
        try:
            if await self.started(ctx):
                await self.agent.arun(run_id=ctx.idempotency_key, cancel=_cancelled())
        except Exception as exc:
            logger.warning(
                "the cancel of run %r did not reach run %r, which it started: %s",
                ctx.run_id,
                ctx.idempotency_key,
                _exception_text(exc),
            )

    async def idle(self, ctx: ToolContext, *, kept: bool) -> bool:
        """Whether the call's run is open and has had no reply yet, so that it did nothing. ``kept``:
        only one that ``never_start`` began. False when its log cannot be read."""
        try:
            result = await self.agent.aget(ctx.idempotency_key)
        except Exception:
            return False
        if result is None or result.finished:
            return False
        state = RunState.from_events(list(result.events))
        return state.share_usd == NOTHING or not (kept or state.turns)

    async def never_start(self, call: ToolCall, ctx: ToolContext, *, for_good: bool) -> str | None:
        """Begin the call's run as one that may not act, and end it. For a calling run that stops
        before this one has done anything. An earlier process may not be dead, only frozen, and about
        to begin it: it then finds a run that is over. The first record alone keeps the run from
        acting (``_shares.NOTHING``), so a crash after it changes nothing. ``for_good``: it ends as
        cancelled. Otherwise it ends at its budget, and goes on once the calling run has more to give.

        Returns why it could not be done, if so (that process has the run's lease by now, say):
        nobody knows then what the call will do. Raises when a later try can tell: a write failed, or
        the run may not act and only its end is missing."""
        try:
            await self._begin_and_end(call, ctx, for_good=for_good)
        except Exception as exc:
            if isinstance(exc, StorageError) or await self.idle(ctx, kept=True):
                raise
            return _redact_urls(_exception_text(exc))  # it is stored, as a result would be
        return None

    async def put_off(self, call: ToolCall, ctx: ToolContext) -> None:
        """``never_start``, until there is more to give, for a run that it had ended before. Raises
        whatever keeps it from that: then the run could still go on."""
        await self._begin_and_end(call, ctx, for_good=False)

    async def _begin_and_end(self, call: ToolCall, ctx: ToolContext, *, for_good: bool) -> None:
        share = ctx._share or Share(0.0, together=False, others=False, raised=False)
        nothing = dataclasses.replace(
            ctx,
            budget_left_usd=None,  # no budget is needed to do nothing
            _cancel=_cancelled() if for_good else None,
            _share=dataclasses.replace(share, never=True),
        )
        task = self.parse(call.arguments)["input"]
        await self.agent.arun(
            task, run_id=ctx.idempotency_key, parent=nothing, cancel=nothing._cancel
        )

    async def in_vain(self, run_id: str, starts: Sequence[float | None]) -> int:
        """How many of a call's ``starts`` (their times), the last ones in a row, came to nothing:
        after them the agent got nothing done, nor did one that it runs, by their logs
        (``is_progress``). All of them when nobody can say: a log cannot be read, or holds a time that
        is still to come."""
        try:
            done = await _last_done(self.agent, run_id)
        except Exception:
            return len(starts)
        if done is None or done > time.time():
            return len(starts)
        count = 0
        for at in reversed(starts):
            if at is not None and at < done:
                break
            count += 1
        return count

    async def started(self, ctx: ToolContext) -> bool:
        """Whether the call's run is in the agent's journal."""
        return bool(await self.agent.journal.load(ctx.idempotency_key))

    async def _may_have_started(self, ctx: ToolContext) -> bool:
        """False only when the agent's journal answers that it has no such run."""
        try:
            return await self.started(ctx)
        except Exception:
            return True

    def _answer(self, result: RunResult, ctx: ToolContext) -> str:
        ctx.report_cost(result.cost_usd, child_run_id=result.run_id)
        if not result.finished:
            raise ChildWaits(self._waiting(ctx, result, result.stop_reason, _why_open(result)))
        if result.stop_reason is StopReason.ANSWER:
            return result.answer or ""
        text, acted = _failure(result, self.agent)
        raise ChildFailed(text, acted=acted)

    def _waiting(
        self,
        ctx: ToolContext,
        result: RunResult | None,
        reason: StopReason | None,
        note: str | None,
    ) -> WaitingChild:
        return WaitingChild(
            call_id=ctx.call_id,
            run_id=ctx.idempotency_key,
            stop_reason=reason,
            note=note,
            holds_usd=self._held(ctx, result),
        )

    def _held(self, ctx: ToolContext, result: RunResult | None) -> float | None:
        """What the run may still spend, whoever goes on with it, so that no other call of the
        reply is given it. None: there is no other, or the run used it up and ended. ``result``:
        how it stands, or None when nobody can say."""
        share = ctx._share
        if share is None or ctx.budget_left_usd is None or not (share.together or share.others):
            return None
        if result is None:
            return ctx.budget_left_usd
        if result.finished:
            return None
        state = RunState.from_events(list(result.events))
        return left_to_spend(state, self.agent._limits(state)) or 0.0

    async def _report_cost(self, ctx: ToolContext) -> RunResult | None:
        """What the run has cost by its log, for a call that got no result out of it. A log that
        cannot be read now is read again when the call goes on."""
        try:
            result = await self.agent.aget(ctx.idempotency_key)
        except Exception:
            return None
        if result is not None:
            ctx.report_cost(result.cost_usd, child_run_id=result.run_id)
        return result


async def _cost_with_agents(result: RunResult, agent: Agent) -> float | None:
    """What a run has cost, with what its agents have spent and its own log does not say yet: a
    process can die between the two writes, and a caller that ends before that run goes on would
    report too little. None: nobody knows."""
    state = RunState.from_events(list(result.events))
    cost = result.cost_usd
    if cost is None:
        return None
    for key, below in _open_agents(state, agent):
        child = await below.aget(key)
        if child is None:
            continue
        spent = await _cost_with_agents(child, below)
        if spent is None:
            return None
        cost += spent - (state.child_costs.get(key) or 0.0)
    return max(0.0, cost)


async def _last_done(agent: Agent, run_id: str) -> float | None:
    """When a run of ``agent``, or a run below it that is not over for it, last got something done.
    None: it has not, or its log gives no time."""
    records = await agent.journal.load(run_id)
    times = [record.at for record in records if is_progress(record.event)]
    for key, below in _open_agents(RunState.from_records(records), agent):
        times.append(await _last_done(below, key))
    return max((at for at in times if at is not None), default=None)


def _open_agents(state: RunState, agent: Agent) -> Iterator[tuple[str, Agent]]:
    """The runs that the calls without a result of an open run of ``agent`` may have started, each
    with its agent."""
    last, started = state.last_turn, state.started
    if state.finished is not None or last is None or started is None:
        return
    keys: set[str] = set()  # a copy of a call can share its run
    for call in last.pending:
        tool, begun = agent.toolbox.get(call.name), state.started_calls.get(call.id)
        own = idempotency_key(started.run_id, call.id, started.nonce)
        key = own if begun is None else begun.idempotency_key
        if isinstance(tool, AgentTool) and key not in keys:
            keys.add(key)
            yield key, tool.agent


def _cancelled() -> asyncio.Event:
    """The ``cancel=`` of an ``arun`` that is to end a run at once."""
    cancel = asyncio.Event()
    cancel.set()
    return cancel


def _why_open(result: RunResult) -> str | None:
    """Why a run that is not over goes no further by itself, for the note of its wait."""
    return result.error if result.stop_reason is not None else CUT_OFF


def _acts(agent: Agent) -> bool:
    """Whether any tool of ``agent`` changes the outside world, those of its own agents too."""
    tools = (agent.toolbox.get(schema.name) for schema in agent.toolbox.schemas())
    return any(tool is not None and tool.side_effect for tool in tools)


def _failure(result: RunResult, agent: Agent) -> tuple[str, bool]:
    """What the model reads of a run of ``agent`` that ended without an answer, and whether that
    run had changed the outside world, or may have."""
    state = RunState.from_events(list(result.events))
    done = _side_effects(state, agent)
    why = f": {result.error}" if result.error else ""
    parts = [f"the agent ended with {result.stop_reason} and no answer{why.rstrip('.')}."]
    if result.answer:
        parts.append(f"What it had written: {result.answer}")
    if not done:
        parts.append("It had changed nothing in the outside world.")
        return " ".join(parts), False
    shown = "; ".join(done[:_SHOWN_CALLS])
    more = f"; and {len(done) - _SHOWN_CALLS} more" if len(done) > _SHOWN_CALLS else ""
    parts.append(
        f"Before that it had already done this: {shown}{more}. Do not ask for any of it again."
    )
    return " ".join(parts), True


def _side_effects(state: RunState, agent: Agent) -> list[str]:
    """The calls of a finished run that changed the outside world, or may have, each with what
    came of it. A ``tool_started`` is written for side effects alone."""
    done: list[str] = []
    for turn in state.turns:
        for call in turn.calls:
            result = turn.results.get(call.id)
            if call.id not in state.started_calls or (result and _did_nothing(result, agent)):
                continue
            came = _cut(result.output) if result else "no result"
            done.append(f"{call.name}({_cut(call.arguments)}) -> {came}")
    return done


def _did_nothing(result: ToolFinished, agent: Agent) -> bool:
    """Whether a call that failed is known to have changed nothing. A tool's own error says no
    such thing, whatever run it reports a cost for. Only an agent run as a tool does: it has
    looked at its own log, and says when it had acted (``partly_done``)."""
    if result.error is None or result.partly_done:
        return False
    return result.error in _NOT_RUN or isinstance(agent.toolbox.get(result.name), AgentTool)


def _cut(text: str) -> str:
    return text if len(text) <= _SHOWN_CHARS else f"{text[:_SHOWN_CHARS]}[...]"
