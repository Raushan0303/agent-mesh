"""What ``agent.run`` returns."""

from __future__ import annotations

from typing import Any

from .events import (
    CompactionFailed,
    ContextCompacted,
    Event,
    ModelResponded,
    RunStarted,
    ToolFinished,
    WaitingChild,
)
from .types import Frozen, Message, ModelCost, PrefixPart, StopReason, ToolCall, Usage


class RunResult(Frozen):
    """The outcome of a run, plus its whole log.

    ``stop_reason`` is None only in what ``Agent.get`` returns for a run that has neither
    stopped nor paused: it is running right now, or it was cut off by a crash and can be
    continued with ``arun``.
    ``finished`` is True once the log ends the run for good (``run_finished``); a run that
    is not finished can be continued with ``arun(run_id=...)``. Three stop reasons leave it
    open: the two pauses (``paused``), and ``provider_unavailable``, a provider that still
    failed after its own retries in a way that may pass. That one needs no person: call
    ``arun(run_id=...)`` again later, with backoff, and it calls the model again.
    ``stop_reason="refused"``: the model declined, or the provider's content filter stopped
    the reply; ``error`` says why when the provider did.
    ``output``: with ``Agent(output_type=...)``, the answer parsed into that type (None when
    the run did not end with an answer). An answer that does not match the type ends the
    run with ``error``, and ``answer`` keeps its text.
    ``usage`` is None when some model reply came without token counts, and ``cost_usd``
    when some call had no reported cost and no known price. ``cost_usd`` includes the
    reservation of every model call whose reply never reached the log (ADR 0007), and of every
    tool call that was cut off, when its tool says the most it can cost (``tool(max_cost_usd=)``).
    ``prefix_breaks`` counts calls whose request did not start with the previous request
    byte for byte: each one forced the provider to recompute part of the prompt cache. The
    first call after a compaction is not counted: its prompt was shortened on purpose.
    ``messages`` is the whole conversation, also where the prompt held a summary instead
    (``compactions``). ``turns`` does not count the calls that wrote those summaries.
    ``prefix_break_causes`` says which calls, and what changed.
    ``pending_approvals``: the calls a paused run waits for a decision on (``approvals=``).
    ``unknown_outcomes``: calls that change the outside world, started, and have no result.
    With ``stop_reason="outcome_unknown"`` a person must say what each one did
    (``outcomes=``). With ``stop_reason=None`` they are running now, or a crash cut them
    off and the next ``arun`` decides: run an idempotent call again, or pause.
    ``waiting_children``: the runs of other agents (``Agent.as_tool``) that this run waits for.
    ``stop_reason`` is then why they wait, and what they wait for is in their own logs: continue
    each one with its own agent (``child.arun(run_id=...)``), then this run. For
    ``provider_unavailable`` continuing this run is enough, since that continues the child.
    One whose own ``stop_reason`` is ``budget`` used up what this run gave it, and this run has
    none left: raise this run's budget (``raise_limits=``), and it goes on where it stopped.
    """

    run_id: str
    stop_reason: StopReason | None
    finished: bool
    answer: str | None = None
    output: Any = None
    error: str | None = None
    turns: int
    usage: Usage | None
    cost_usd: float | None
    prefix_breaks: int
    pending_approvals: tuple[ToolCall, ...] = ()
    unknown_outcomes: tuple[ToolCall, ...] = ()
    waiting_children: tuple[WaitingChild, ...] = ()
    messages: tuple[Message, ...]
    events: tuple[Event, ...]

    @property
    def ok(self) -> bool:
        return self.stop_reason is StopReason.ANSWER

    @property
    def steps(self) -> tuple[ModelResponded | ToolFinished, ...]:
        """The model replies and tool results, in the order they were recorded."""
        return tuple(e for e in self.events if isinstance(e, ModelResponded | ToolFinished))

    @property
    def cache_hit_rate(self) -> float | None:
        """The share of the run's prompt tokens that the provider read from its cache, 0 to 1.
        None when ``usage`` is unknown or holds no prompt. The first call has nothing to read,
        so a run of one call that shares no prefix with another run is at 0. A server that
        reports no cache counts gives 0 as well."""
        if self.usage is None or self.usage.input_tokens == 0:
            return None
        return self.usage.cache_read_tokens / self.usage.input_tokens

    @property
    def prefix_break_causes(self) -> dict[int, PrefixPart | None]:
        """For each call ``prefix_breaks`` counts, by its number (from 1): the first part of
        its request that changed. None: a log written before the cause was kept, or a cause
        that a resumed run cannot tell. The first call after a compaction is not here, as it is
        not in the count."""
        planned = {compacted.turn for compacted in self.compactions}
        return {
            event.turn: event.prefix_break
            for event in self.events
            if isinstance(event, ModelResponded)
            and not event.cache_safe
            and event.turn not in planned
        }

    @property
    def cost_by_model(self) -> tuple[ModelCost, ...]:
        """What each model used and cost in this run's calls, those that wrote summaries
        (``compactions``) included, in the order they first answered. A model's cost is None when
        one of its calls has no known cost.

        They are the replies' costs. ``cost_usd`` also counts two things that are in no model's
        part: each attempt whose reply was lost, in a call that was answered in the end too, since
        nobody knows which model served it; and what tools spent and may have spent, the agents
        among them included (each has its own run, with its own ``cost_by_model``). Without
        those, the parts add up to it."""
        return _cost_by_model(self.events)

    @property
    def compactions(self) -> tuple[ContextCompacted, ...]:
        """The summaries that replaced turns in the prompt (``Agent(compaction=...)``)."""
        return tuple(e for e in self.events if isinstance(e, ContextCompacted))

    @property
    def paused(self) -> bool:
        """True when the run waits for a person: decisions (``approvals=``) or the outcome of
        a call that was cut off (``outcomes=``), its own or those of a run it started
        (``waiting_children``)."""
        return self.stop_reason in (StopReason.NEEDS_APPROVAL, StopReason.OUTCOME_UNKNOWN)


def _cost_by_model(events: tuple[Event, ...]) -> tuple[ModelCost, ...]:
    asked = next((e.model for e in events if isinstance(e, RunStarted)), "")
    totals: dict[str, ModelCost] = {}
    for event in events:
        for part in _parts(event, asked):
            total = totals.get(part.model)
            totals[part.model] = part if total is None else _add(total, part)
    return tuple(totals.values())


def _parts(event: Event, asked: str) -> tuple[ModelCost, ...]:
    """What each model cost in the call that ``event`` ends: a reply or a summary, also one that
    could not be used. ``asked``: the run's model, for an answer that does not name its own."""
    if not isinstance(event, ModelResponded | ContextCompacted | CompactionFailed):
        return ()
    if isinstance(event, ModelResponded) and event.cost_by_model:
        return event.cost_by_model
    if isinstance(event, CompactionFailed) and not event.replied:
        return ()  # a lost attempt: nobody knows which model served it
    return (ModelCost(model=event.model or asked, usage=event.usage, cost_usd=event.cost_usd),)


def _add(a: ModelCost, b: ModelCost) -> ModelCost:
    """Both parts of one model; what either does not know, the sum does not know."""
    known = a.cost_usd is not None and b.cost_usd is not None
    return ModelCost(
        model=a.model,
        usage=a.usage + b.usage if a.usage is not None and b.usage is not None else None,
        cost_usd=(a.cost_usd or 0.0) + (b.cost_usd or 0.0) if known else None,
    )
