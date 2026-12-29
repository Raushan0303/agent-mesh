"""How agents that a run hands work to (``Agent.as_tool``) divide what is left of its budget.

An agent that runs alone gets all that is left, under the rule every run is under: a call is made
while the spend is under the budget, so the last one may pass it. With several side by side that
rule would let each of them pass it once (COST-N4). So each one gets an equal **share**, and makes
no call that could take it past that. Together they cannot pass what was left. An agent with a
share gives its own agents parts of that share, under the same rule, however few they are.

A share can be too small for a call that would have fitted into what the others did not use. So an
agent that its share, or its caller's budget, has stopped is not told to be over: its run waits
(``WaitingChild`` with the reason ``budget``). The caller goes on with such runs once **every call
that ran beside them has its result**, one at a time, giving each all that is left by then. It goes on
from its log, so nothing is done or paid for twice. When the caller has nothing left either, it ends
at its own budget, and a raise of that reaches the agents in the same way.

One of them may wait for a person meanwhile, and that person may go on with its run at any time.
What is left of its share stays its own (``WaitingChild.holds_usd``), and no other call of the reply
starts or goes on meanwhile, so those that ran short wait for that person too. This holds back more
than it must, on purpose: a run may pass what it was given by its last call only while nobody else
can spend, or each of them would.

A process can die while agents run side by side. Its log then says what none of them has used or
still holds, and sharing out what looks left would hand the same money out twice. So the next one
reads the agents' own logs first, writes down how each stands, and goes on with those that are open
before anything else of the reply starts (``Agent._note_open_agents``).

What an agent was given is in its own log (``run_started``, ``limits_raised``), so the rule holds
whoever goes on with its run. An agent's own ``budget_usd`` stays the most it can ever get.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from .events import LimitsRaised
from .types import RunLimits, StopReason

if TYPE_CHECKING:
    from .state import RunState

# How much of a budget is nothing. Five times $0.01 can add up to less than $0.05, by a rounding
# error: that budget is spent. And a run that is only asked how it stands must not fill its log
# with limits that differ by as little.
_ROUNDING = 1e-9


# The share of a run that may not act: it is begun only so that nobody else can begin it, when its
# caller stops first (``AgentTool.never_start``). Its first record says so, hence whoever goes on with
# the run ends it. No other run has this share: with nothing left to give, none is begun.
NOTHING = 0.0


def used_up(cost: float, budget: float) -> bool:
    """Whether ``cost`` has reached ``budget``, however the sums were rounded."""
    return cost >= budget * (1 - _ROUNDING)


def fits(cost: float, limit: float) -> bool:
    """Whether ``cost`` is not over ``limit``, however the sums were rounded."""
    return cost <= limit * (1 + _ROUNDING)


@dataclass(frozen=True, slots=True)
class Share:
    """What a call that runs an agent may tell it, beside ``ToolContext.budget_left_usd``."""

    counted_usd: float  # what the calling run already counts for the agent's run
    together: bool  # other agents run beside it, or beside the run that calls it
    others: bool  # other agents that this reply asked for are not over
    raised: bool  # the caller's own budget was raised at some time
    known: bool = True  # the caller's log says that it waits for this run
    never: bool = False  # the run may not act (NOTHING)


def given_by_parent(
    state: RunState, own: RunLimits, now: RunLimits, left: float | None, share: Share | None
) -> LimitsRaised | None:
    """What the run of ``state`` gets now that its caller has ``left`` for it, as the event that
    says so, or None when that is nothing new. ``own``: the limits of its agent. ``now``: those the
    run is under.

    A run that is open gets more only once its caller was given more. One that ended goes on only if
    what it had been given is what ended it. Its limit is then what there is for it now, which can be
    less than it had before: other agents may have spent the rest since.

    Only a caller whose log says that it waits for the run may give it more. A process that was
    frozen just before it began the run does not know that another one has stopped the caller since:
    what it has ``left`` is long spent. A caller without a budget (``left`` is None) has nothing to
    give, but a run that may not act yet (``NOTHING``) goes on under it: another process, which had a
    budget, was about to stop the caller, and died before the caller's log said so."""
    if share is not None and share.never and stopped_by_its_caller(state, own):
        return LimitsRaised(
            limits=RunLimits(), by_parent=True, share_usd=NOTHING
        )  # to end for good
    if share is None or not share.known:
        return None
    if left is None and state.share_usd == NOTHING and stopped_by_its_caller(state, own):
        return LimitsRaised(limits=RunLimits(), by_parent=True)
    if not left:
        return None
    if now.budget_usd is None and state.share_usd != NOTHING:
        return None
    if state.started is None or state.started.parent_run_id is None:
        return None
    if not (share.raised if state.finished is None else stopped_by_its_caller(state, own)):
        return None
    total = share.counted_usd + left
    budget = total if own.budget_usd is None else min(total, own.budget_usd)
    other = now.budget_usd is None or not fits(budget, now.budget_usd)
    if state.finished is not None and now.budget_usd is not None:
        other = other or not fits(now.budget_usd, budget)
    before, after = state.share_usd, total if share.together else None
    freer = before is not None and (after is None or not fits(after, before))
    if not other and not freer:
        return None
    return LimitsRaised(
        limits=RunLimits(budget_usd=budget if other else None), by_parent=True, share_usd=after
    )


def stopped_by_its_caller(state: RunState, own: RunLimits) -> bool:
    """Whether the run ended because it had used up what its caller gave it: not its agent's own
    ``budget_usd``, and not a ``StopRun`` of that name."""
    ended, started = state.finished, state.started
    if ended is None or started is None or ended.stop_reason is not StopReason.BUDGET:
        return False
    if started.parent_run_id is None or state.stop_request is not None:
        return False
    return own.budget_usd is None or not used_up(state.cost_usd, own.budget_usd)


def left_to_spend(state: RunState, limits: RunLimits) -> float | None:
    """What a run under ``limits`` may still spend, its agents that are not over included. None: it
    has no budget. 0.0 when nobody knows what it has spent."""
    budget, share = limits.budget_usd, state.share_usd
    if budget is None:
        return None
    budget = budget if share is None else min(budget, share)
    if not state.cost_known or used_up(state.cost_usd, budget):
        return 0.0
    return budget - state.cost_usd


def left_for_agents(state: RunState, limits: RunLimits, call_id: str, shares: int) -> float | None:
    """What an agent that ``call_id`` runs may spend from now on, when ``shares`` of them start
    together: what it still holds itself, and its part of what no other agent holds."""
    left = left_to_spend(state, limits)
    if not left:
        return left
    free = left - sum(state.child_holds.values())
    free = free if free > left * _ROUNDING else 0.0
    return state.child_holds.get(call_id, 0.0) + free / shares
