"""An agent as a tool of another agent (``Agent.as_tool``).

The call's run is a run of its own, with a log of its own, and its id is the call's idempotency
key. That key is the same whenever the call runs again (a crash, a pause, a poll), so the call
goes on with the run it started and never starts a second one. What the other agent did is in
that log, so nobody has to guess it.

A call ends in one of three ways:

* the agent answered: the answer is the result;
* it ended without an answer (its budget, an error, a refusal): the result is an error, which
  says why, and what had already been done (``ChildFailed``);
* it is not over (it waits for a person, or for its provider): there is no result, and the run
  that made the call pauses too (``ChildWaits``).

A cancel of the run that made the call reaches the agent's run too, and ends it.

Whichever it is, what the agent has cost so far is reported (``ToolContext.report_cost``).
"""

from __future__ import annotations

import asyncio
import logging
import math
import time
from typing import TYPE_CHECKING, Any

from .events import ToolFinished, WaitingChild
from .result import RunResult
from .state import RunState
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
    _with_costs,
)
from .types import StopReason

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
            await self._report_cost(ctx)
            note = f"going on with it raised {_exception_text(exc)}"
            started = await self._may_have_started(ctx)
            raise ChildWaits(self._waiting(ctx, None, note), exc, started=started) from None
        return self._answer(result, ctx)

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
        cancel = asyncio.Event()
        cancel.set()
        try:
            if await self.started(ctx):
                await self.agent.arun(run_id=ctx.idempotency_key, cancel=cancel)
        except Exception as exc:
            logger.warning(
                "the cancel of run %r did not reach run %r, which it started: %s",
                ctx.run_id,
                ctx.idempotency_key,
                _exception_text(exc),
            )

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
            note = result.error if result.stop_reason is not None else "it is running, or cut off"
            raise ChildWaits(self._waiting(ctx, result.stop_reason, note))
        if result.stop_reason is StopReason.ANSWER:
            return result.answer or ""
        text, acted = _failure(result, self.agent)
        raise ChildFailed(text, acted=acted)

    def _waiting(
        self, ctx: ToolContext, reason: StopReason | None, note: str | None
    ) -> WaitingChild:
        return WaitingChild(
            call_id=ctx.call_id, run_id=ctx.idempotency_key, stop_reason=reason, note=note
        )

    async def _report_cost(self, ctx: ToolContext) -> None:
        """What the run has cost by its log, for a call that got no result out of it. A log that
        cannot be read now is read again when the call goes on."""
        try:
            result = await self.agent.aget(ctx.idempotency_key)
        except Exception:
            return
        if result is not None:
            ctx.report_cost(result.cost_usd, child_run_id=result.run_id)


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
