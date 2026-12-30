"""Running a suite: every trial, at a bounded concurrency, under a budget and a deadline.

A trial is one run of one case. Every run is stored in the eval's store under an id derived
from the suite, the case and the trial number:

    eval/<suite>/<case>/<trial>               the trial's run
    eval/<suite>/<case>/<trial>/restart-<n>   its n-th restart (see below)
    <the trial's run id>/judge/<key>          a judge's verdict on it

An agent that a trial's agent runs as a tool has a run of its own too. Its id is the key of the
call that runs it, so it is found from the caller's log alone (``_family``). A tool may give such a
run another id (``arun(run_id=..., parent=ctx)``): the trial's record then keeps it, from before
that run starts.

Next to the runs, the store keeps one record per trial (``TrialRecord``): what the trial
measures (the case's key and the agent's key), which attempt it is on, and that attempt's
result once it has one. The record is written before the trial's first run, so every run in
the store says what it measured, even one that was cut off.

That is what makes an eval resumable. Run it again on the same store, after a crash, a
cancel or a spent budget, and nothing that was paid for is bought again:

* A finished trial (passed, failed, or timed out) is read back from its record: no model
  call, no grading, and no world is made for it.
* A run that was cut off continues from its log: every reply in the log is read back, and
  only a call that was in flight when the process died is made again (DESIGN.md, "Resume").
* A finished run whose trial has no result (the process died while grading it, or its
  grading was an error) is read back and graded. So is every stored trial whose graders
  changed: they are measured again on the same runs, for free.

A store holds one version of a suite. Before anything runs, every trial is checked against
the store: its case (input and settings) against its record and its run's log, and its
agent against its record and the log. For that check the agent factory is called with
``setup.world`` None. The agent's key (``agent_key``) covers its fingerprint (model, system
prompt, tool schemas and rules, and the request settings the fingerprint covers) and every
other setting that changes what a run does: the turn and output limits, the loop limit, its
own budget, the temperature, the reasoning effort, its prices, whether it has an approve
function, each tool's timeout and output limit, the settings of its provider that change
the request the model is sent (Anthropic's thinking, cache and fallbacks; an OpenAI-compatible
server's extra body fields), and the key of each agent it runs as a tool (``Agent.as_tool``).
``IN_FINGERPRINT``, ``IN_KEY``, ``THROUGH_PROVIDER`` and ``NOT_IN_KEY`` place every parameter of
``Agent``; ``TOOL_IN_FINGERPRINT``, ``TOOL_IN_KEY`` and ``TOOL_NOT_IN_KEY`` every parameter of the
ways ``meshloop.tools`` makes a tool; and
``_util.PROVIDER_IN_KEY`` and ``PROVIDER_NOT_IN_KEY`` every parameter of each provider
meshloop ships. Tests walk the signatures to keep them complete. A difference is a
``ReplayError``, never a mix. Not covered: the code of tools, hooks, graders and the approve
function, how the provider reaches the model (its server, key, timeouts and retries), the
settings of a provider meshloop does not ship, metadata, and what the world factory puts in
a world.

One trial cannot just continue: one whose suite has a world (``Suite(world=...)``) and whose
log shows a call that reached a tool (a ``tool_started`` event, or a tool result other than
a denial, a block, an unknown tool or bad arguments, so a tool not marked as a side effect
counts too), or the log of an agent it ran does. That tool may have changed the world, and the
world lived in the process that ran it. Continuing would run the rest of the trial against a
fresh world that never saw the first part, and grade a state no run produced. So the trial
starts over, with a fresh world, as run ``restart-<n>``. Only that trial pays again, and its
result counts every attempt's cost. One case needs no new run: a finished run whose stored result holds a verdict, given
under the same terms, from every grader that reads the world (``Grader.reads_world``). Those
verdicts are kept, and only the other graders grade the run again: a judge that was down,
or a grader that changed.

A provider that cannot serve a call for now (an outage, a rate limit: the SDK's
``provider_unavailable``) leaves the run open, its log ending with the failed call. That
says nothing about the agent, so the trial is an error, never a failure, and the next
invocation continues the same run: only the failed call is made again, once per
invocation, until the SDK's breaker (``MODEL_ATTEMPTS`` requests for one turn) ends the run
with an error. A run that has acted on its trial's world is the exception, as above: its
world ends with the invocation, so the trial starts over instead, and the attempt counts as
inconclusive. Some other endings say nothing about the agent either: a model call failed
for good (the provider refused it, or the breaker gave up); the run paused because a side
effect was cut off (by the tool's timeout, a crash or a cancel) and nobody knows whether it
took effect; or the trial was an error after its world was lost. Such an attempt is
inconclusive, and the trial starts over as ``restart-<n>``. A paused trial starts over only
when the suite has a world: a fresh world is what makes running the side effect again safe.
Without one, the trial stays an error until a person decides (a new store, or a world). At
most ``RUN_ATTEMPTS`` (3) attempts of one trial may be inconclusive, as counted in its record
and its logs. After that the trial stays an error on that store and is read back for free,
so a provider or a grader that keeps failing on it is not paid forever. An error's note
shows the provider's HTTP status when the log has it. An empty reply, a refusal, and an
answer that does not fit the agent's output type are the model's doing, so those runs are
graded.

An agent with a budget of its own can be stopped by an outage too. Each attempt the provider
lost after sending it may have been billed, so the SDK charges it at its call's reservation
(often several times the real cost), and the resume can then stop at the budget before it
calls the model. A run that stopped at its own budget while its replies alone were under it
was stopped by those lost attempts (or by those of an agent it ran, which its budget pays for),
not by the agent's spending: its trial is an ``outage``
(``Outcome.OUTAGE``), never a failure that would be stored and reused. Like an error it is in
no rate and the trial starts over as ``restart-<n>`` next time, counted as inconclusive; the
report counts outages apart, and the CI gate fails on them as on errors (it measured nothing).

The budget (``budget_usd``) covers everything the suite's runs cost, the judges' and those of the
agents below included, across invocations: what earlier ones spent is read from the store first,
each run's own cost from its own log. The log of a caller is not enough: it learns what an agent
below it cost when that call ends, and a trial can be cut off before. The spend is the
SDK's own count, the ``RunState`` fold of each run's log as it is written: every reply's
cost, the reservation of a call in flight, and each lost attempt at its call's reservation,
so it always equals the runs' own ``cost_usd``. When it is spent, no new trial starts, no
new run starts, no model call is sent, and a run stops right after the reply that spent it,
before the tools that reply asked for. It stops between steps, with its log open, as if the process
had died there, so a later invocation with a larger budget continues it. Calls that are already in
flight finish, and until then their reservations end nothing: those say what a call could cost
at most, often many times what it does. So the suite can overrun its budget by at most one model
call (with the attempts it lost) per trial running at the time. Where agents run side by side
inside one trial, that is one call for each of them: the first that finds the budget spent ends
the others, and a call of theirs that was in flight counts at its reservation. A trial whose suite has a world is the
exception once its run has reached a tool: stopping it would lose its world, and a later
invocation would pay for the whole trial again. So it runs to its end, graders included,
and with a world the overrun is at most the rest of each trial running at the time. With a
budget set, an agent (one below too) or a judge whose calls could never have a known cost (no
price, and a provider that reports none) is a ``ConfigError`` before any model call. So is an agent
below that keeps its runs in another journal, where the eval cannot stop it. A call whose
cost turns out unknown stops the eval with ``ConfigError``: the budget could no longer be
enforced.

``timeout_s`` bounds each run, each grader, and each call of the world and agent factories,
in wall-clock time. A run's time is counted across invocations: one continued from its log
gets only the time its log has not used yet (its model calls, plus the slowest tool call of
each turn; a call that runs an agent took at least the time in that agent's log), and one whose
log has used it all times out without being driven. A run that
passes the limit is cancelled; its trial times out (a failure) and is stored. A later
invocation with a longer ``timeout_s`` continues it. One with the same or a shorter limit
reads the timeout back, even when the graders changed: a timeout has no grades. A finished
run is read back, never timed again. A grader or factory that passes the limit is an error.

An error is kept in the trial's record as a note and never reused as a result: the next
invocation tries the trial again, within the limits above. Two kinds of exception end the
whole eval instead of one trial: a ``MeshloopError`` (misuse, a damaged store, a store that
holds another version of the suite), and anything that is not an ``Exception`` (a crash).
When several trials raise at once, the first crash, else the first ``MeshloopError``, is
raised, with the others in its notes. Any other exception from user code (a factory, a
hook, a grader) is that trial's ``error``.
"""

from __future__ import annotations

import asyncio
import contextlib
import functools
import logging
import math
from collections.abc import AsyncIterator, Awaitable, Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

from ..agent import Agent, _priced_as
from ..context import Compaction
from ..errors import ConfigError, LogError, MeshloopError, ReplayError, RunBusyError
from ..events import (
    ChildrenWaiting,
    CompactionFailed,
    CompactionRequested,
    ContextCompacted,
    Event,
    ModelFailed,
    ModelRequested,
    ModelResponded,
    OutcomeRequested,
    Record,
    RunFinished,
    RunPaused,
    RunStarted,
    StopRequested,
    ToolFinished,
)
from ..journal import Journal, LeasingJournal
from ..result import RunResult
from ..state import RunState, waiting_reason
from ..tools import _log_failure
from ..types import Price, StopReason, Usage, clean_text
from . import _who
from ._family import (
    Member,
    active_ms,
    family,
    is_named,
    lost_below,
    own_cost,
    reported_without_a_name,
)
from ._util import being_cancelled, describe, digest, maybe_await, provider_settings
from ._who import ModelUsed
from .graders import GradeContext, Grader, reached_a_tool
from .judge import Judge
from .report import CaseReport, Grade, Outcome, Report, TrialResult, Unfinished
from .store import TrialRecord, TrialStore

if TYPE_CHECKING:
    from .suite import Case, Suite

logger = logging.getLogger("meshloop.evals")

# How many attempts of one trial may end in a way that says nothing about the agent (a
# failed model call, a budget the provider's lost attempts spent, a pause on a side effect
# whose outcome is unknown, or an error after its world was lost), counted across
# invocations, before the trial is left as an error (or an outage). Each attempt is a run
# of its own, and the count is in the trial's record.
RUN_ATTEMPTS = 3
_ANSWER_CHARS = 1_000
# Outcomes that are notes, never results: the next invocation tries the trial again.
_NOT_JUDGED = frozenset({Outcome.ERROR, Outcome.OUTAGE})
_BUDGET = "budget"
_SHOWN_FAILURES = 5  # other trials' exceptions named in the notes of the one raised
_SHOWN_CHARS = 160  # of each of them


@dataclass(frozen=True, slots=True)
class Settings:
    """How a suite is run. Checked before anything runs: a mistake is a ``ConfigError``."""

    trials: int = 1
    k: int = 1
    concurrency: int = 4
    budget_usd: float | None = None
    timeout_s: float | None = 300.0

    @classmethod
    def check(
        cls,
        *,
        trials: int,
        k: int | None,
        concurrency: int,
        budget_usd: float | None,
        timeout_s: float | None,
    ) -> Settings:
        if not _whole(trials) or trials < 1:
            raise ConfigError(f"trials must be a whole number of 1 or more, not {trials!r}")
        k = trials if k is None else k
        if not _whole(k) or not 1 <= k <= trials:
            raise ConfigError(f"k must be a whole number from 1 to trials ({trials}), not {k!r}")
        if not _whole(concurrency) or concurrency < 1:
            raise ConfigError(
                f"concurrency must be a whole number of 1 or more, not {concurrency!r}"
            )
        if budget_usd is not None and not _positive(budget_usd):
            raise ConfigError("budget_usd must be a positive number of US dollars, or None")
        if timeout_s is not None and not _positive(timeout_s):
            raise ConfigError("timeout_s must be a positive number of seconds, or None")
        return cls(trials, k, concurrency, budget_usd, timeout_s)


@dataclass(frozen=True, slots=True)
class Setup:
    """What the agent factory gets for one trial.

    The factory must pass ``journal`` to the Agent (``Agent(..., journal=setup.journal)``):
    it is how the eval stores the run, enforces the budget, and later reads the run back
    instead of paying for it again. ``world`` is what ``Suite(world=...)`` made for this
    trial: bind the agent's tools to it. It is None without a world, and also when the
    factory is called to check the store before anything runs: that call must make the same
    agent, so build the agent from the case and the trial, without using the world.
    ``run_id`` is the run's id in the store, for logs and debugging.
    """

    case: Case
    trial: int
    run_id: str
    world: Any
    journal: Journal


# Where each parameter of ``Agent.__init__`` stands in an agent's key (ADR 0005, section 1).
# Every parameter is in exactly one of the four lists, and a test walks the signature, so a
# setting added to the Agent is placed here on purpose instead of being missed.
#
# Covered by the SDK's fingerprint, which the key includes. A ``guard`` joins this list
# when the Agent gets one: the fingerprint is to cover it.
IN_FINGERPRINT: tuple[str, ...] = (
    "model",
    "system",
    "tools",  # their schemas and rules; the key adds each tool's settings (TOOL_IN_KEY)
    "tool_choice",
    "parallel_tool_calls",
    "output_type",
    "guard",  # the taint gate's settings
)
# In the key by value, read from the Agent attribute of the same name. A setting at the
# value given here (its default when the key's format was set) is left out of the digest,
# so a setting added later keeps every key made before it, for every agent that leaves it
# alone. Prices are dumped without the fields a price does not set, for the same reason.
# These values are part of the key's format: never change one, even when an Agent default
# moves, or an agent at the old value and one at the new would share a key.
IN_KEY: Mapping[str, object] = MappingProxyType(
    {
        "max_turns": 10,
        "budget_usd": None,
        "loop_limit": 3,
        "max_output_tokens": None,
        "temperature": None,
        "reasoning_effort": None,
        "prices": None,  # none
        "approve": None,  # whether there is an approve function, not its code
        "reset_tool_choice": True,
        "sequential_side_effects": True,
        "max_context_tokens": None,
        "compaction": None,
        "offload_over_chars": None,  # the fingerprint sees only that it is on (read_result)
        "max_tool_calls": None,
        "output_retries": 0,
    }
)
# In the key through the provider the Agent holds, whether it made the provider from the
# model and ``provider_options`` or was given one: the provider's settings that change the
# request the model is sent (Anthropic's thinking, cache and fallbacks, an OpenAI-compatible
# server's extra body fields), by value, for each provider meshloop ships
# (``_util.PROVIDER_IN_KEY``). How a request travels is left out (``PROVIDER_NOT_IN_KEY``).
THROUGH_PROVIDER: tuple[str, ...] = ("provider", "provider_options")
# Not in the key. The server's address and key are how the provider the Agent makes reaches
# the model, whose name is in the fingerprint; the journal is the eval's own; metadata only
# tags requests in the provider's logs; hooks and callbacks are code, which has no identity a
# digest could see (ADR 0005, Limits), nor has how long they may take; and how many read-only
# calls run at the same time changes when a result is there, not what it says.
NOT_IN_KEY: tuple[str, ...] = (
    "base_url",
    "api_key",
    "metadata",
    "journal",
    "hooks",
    "on_event",
    "on_delta",
    "hook_timeout_s",
    "max_parallel_tools",
)
# Where each parameter of the ways ``meshloop.tools`` makes a tool stands in an agent's key:
# ``Tool.__init__``, which every tool goes through, each other Tool class of that module
# (``FunctionTool``) and ``@tool``. Every parameter is in exactly one of the three lists,
# and a test walks the signatures, as for Agent, so a tool setting added later is placed on
# purpose too. In the SDK's fingerprint: the tool's schema and its rules.
TOOL_IN_FINGERPRINT: tuple[str, ...] = (
    "name",
    "description",
    "parameters",
    "requires_approval",
    "side_effect",
    "idempotent",
)
# Each tool's settings in the key by value, read from the tool's attribute of the same name,
# at the value left out (the Tool defaults when the key's format was set). Of ``verify``, which is
# code, the key holds only that the tool has a check, as it does for ``approve``.
TOOL_IN_KEY: Mapping[str, object] = MappingProxyType(
    {
        "timeout_s": 30.0,
        "max_output_chars": 20_000,
        "verify": None,
        "key_valid_s": 86_400.0,
        "max_cost_usd": None,
        "acts_last": False,
    }
)
# Not in the key: a function tool's function is code (ADR 0005, Limits). Its name, docstring
# and signature are what make the tool's schema, which the fingerprint holds.
TOOL_NOT_IN_KEY: tuple[str, ...] = ("fn",)


def agent_key(agent: Agent) -> str:
    """An agent configuration's identity in an eval's store: a digest of the agent's
    fingerprint (model, system prompt, tool schemas and rules, and the request settings it
    covers) and of every other setting that changes what its runs do (``IN_KEY``): the turn
    and output limits, the loop limit, its own budget, when and how it compacts, the
    temperature, the reasoning effort, its prices, whether it has an approve function, each
    tool's timeout, output limit, ``max_cost_usd`` and ``acts_last``, whether it has a check
    (``verify``), its provider's settings that change the request (``THROUGH_PROVIDER``), and the
    key of each agent
    it runs as a tool. Not covered
    (``NOT_IN_KEY``): how its provider reaches the model, its metadata and journal, and the
    code of its tools, hooks and approve function."""
    payload: dict[str, object] = {"fingerprint": agent.fingerprint}
    for name, left_out in IN_KEY.items():
        value = _key_value(agent, name)
        if not _same(value, left_out):
            payload[name] = value
    provider = provider_settings(agent.provider)
    if provider is not None:
        payload["provider"] = provider
    tools: dict[str, object] = {}
    for schema in agent.toolbox.schemas():
        found = agent.toolbox.get(schema.name)
        assert found is not None  # the schemas come from the toolbox
        settings = {}
        for name, left_out in TOOL_IN_KEY.items():
            value = _plain(getattr(found, name))
            if name == "verify":  # asked of the toolbox, which can give a tool its check too
                value = True if agent.toolbox.verifier(schema.name) is not None else None
            if not _same(value, left_out):
                settings[name] = value
        if settings:
            tools[schema.name] = settings
    if tools:
        payload["tools"] = tools
    behind = {tool.name: agent_key(tool.agent) for tool in agent._agent_tools()}
    if behind:
        payload["agents"] = behind
    return digest(payload)


def _agents(agent: Agent, part: str = _who.AGENT) -> Iterator[tuple[str, Agent]]:
    """The agent and every agent below it, each under the name its runs have in a report."""
    yield part, agent
    for tool in agent._agent_tools():
        yield from _agents(tool.agent, f"{part}/{tool.name}")


def _key_value(agent: Agent, name: str) -> object:
    """One setting of ``IN_KEY`` as a JSON value for the digest."""
    value = getattr(agent, name)
    if name == "prices":
        prices = {
            str(model): price.model_dump(mode="json", exclude_none=True)
            if isinstance(price, Price)
            else repr(price)
            for model, price in value.items()
        }
        return prices or None
    if name == "approve":
        return True if value is not None else None
    if isinstance(value, Compaction):
        return value.model_dump(mode="json")
    return _plain(value)


def _same(value: object, left_out: object) -> bool:
    """``value`` is the one a key leaves out. The types must match too: True == 1."""
    return type(value) is type(left_out) and value == left_out


def _unpriced(prices: Mapping[str, Price], names: Sequence[str], provider: object) -> bool:
    """Whether no call to the model could ever have a known cost: no price the agent would find
    for it, and a provider that says it reports none (``reports_cost`` False, ADR 0007).
    ``names``: the one the agent was given, then the one it sends."""
    given = tuple(reversed(names))
    priced = _priced_as(prices, given[0], given) is not None
    return not priced and getattr(provider, "reports_cost", None) is False


class _Halt(BaseException):
    """Raised by a trial's journal right after it stored an event, to stop a run between
    two steps. The log stays open, as after a crash at that point, so a later run of the
    eval continues it. A BaseException, so no handler for ordinary errors mistakes it for
    a failure of the run."""


class _CostUnknown(_Halt):
    """A call's cost is unknown while a budget is set: the budget can no longer be enforced."""

    def __init__(self, run_id: str, model: str | None) -> None:
        super().__init__(run_id)
        self.run_id, self.model = run_id, model


def _check_halt(stop: BaseException) -> None:
    """Return when ``stop`` is the end of the budget, which stops a run between two steps. Agents
    that run side by side can each reach it, and then their halts come as a group. Anything else
    in there is raised without them, and an unknown cost as the ``ConfigError`` it is."""
    halts: BaseException | None = stop
    rest: BaseException | None = None
    if isinstance(stop, BaseExceptionGroup):
        halts, rest = stop.split(_Halt)
    if rest is not None:
        raise rest
    unknown = next((halt for halt in _leaves(halts) if isinstance(halt, _CostUnknown)), None)
    if unknown is None:
        return
    model = f" (model {unknown.model!r})" if unknown.model else ""
    raise ConfigError(
        f"budget_usd is set, but the cost of a call in run {unknown.run_id!r}{model} is "
        "unknown: the provider reported none and there is no price for it, or an "
        "attempt was lost that no price and max_output_tokens bounded. Give the agent "
        "and the judges prices= and max_output_tokens=, or drop budget_usd."
    ) from None


@dataclass(slots=True)
class _Spend:
    """What the suite has spent, each run at its own cost: without the runs it started, which
    count for themselves.

    A call in flight is in it at its reservation, the most it could cost, which is often many
    times what it will. So the budget is not called spent on account of one: that would end the
    agents beside it, and throw away replies that are paid for, with most of the budget left. A
    call that will get no reply any more counts at its reservation for good."""

    limit: float | None
    spent: float = 0.0
    counted: dict[str, float] = field(default_factory=dict)  # how much of it each run is
    logged: set[str] = field(default_factory=set)  # the runs counted from their own log
    in_flight: dict[str, float] = field(default_factory=dict)  # each run's call, if it has one

    @property
    def exhausted(self) -> bool:
        return self.limit is not None and self.spent - sum(self.in_flight.values()) >= self.limit

    def hold(self, run_id: str, cost: float, *, in_flight: float = 0.0) -> None:
        """Count a run at what its own log says it cost by now. ``in_flight``: how much of that is
        the reservation of a call that is being made."""
        self.logged.add(run_id)
        self._set(run_id, cost)
        self.landed(run_id)
        if in_flight:
            self.in_flight[run_id] = in_flight

    def landed(self, run_id: str) -> None:
        """The run has no call in flight now: it got its reply, or nobody waits for one."""
        self.in_flight.pop(run_id, None)

    def heard(self, run_id: str, cost: float) -> None:
        """Count a run at what its caller's log says. Its own log knows more, if it was read: the
        caller hears of a cost when the call ends or waits."""
        if run_id not in self.logged:
            self._set(run_id, cost)

    def _set(self, run_id: str, cost: float) -> None:
        self.spent += cost - self.counted.get(run_id, 0.0)
        self.counted[run_id] = cost


class _TrialJournal:
    """The journal one trial's runs write through, the agent's and its judges'. It stores
    each event in the store's journal first, then applies the suite's budget: a new run does
    not start once the budget is spent, and a run stops after the reply that spent it if
    that reply asks for tools. A reply without tool calls is let through: what is left of
    that run costs nothing. If it does want another call (an answer to correct, or a caller that
    goes on once the agent it ran has ended), that request is not written, so not sent. In a suite
    with a world, a trial whose run has reached a tool is never stopped: it runs to its end,
    graders included (see the module docstring).

    The spend is the SDK's own count (``RunState``, the one money rule): each run's log is
    folded as it is written, so the spend holds every reply's cost, the reservation of a
    call in flight, and each lost attempt at its call's reservation, exactly as the run's
    own ``cost_usd`` does. An agent that the agent runs as a tool costs what its own log
    says when it writes that through this journal too, and what its caller's log says when it
    does not; never both. Reading a run counts nothing: what the store held of the suite's runs
    was counted when the eval read the store, and any other run is counted, whole, as soon as it
    goes on here."""

    def __init__(self, inner: Journal, spend: _Spend, leased: set[str], *, world: bool) -> None:
        self.inner = inner
        self.spend = spend
        self._leased = leased  # runs driven now, shared by the eval's trials
        self._world = world
        self.committed = False  # its world has been acted on: losing it costs the trial
        self._runs: dict[str, RunState] = {}  # the fold of each run read or written here
        # Told of a run before it starts when its id does not follow from its caller's log.
        self.on_named: Callable[[str], Awaitable[None]] | None = None

    async def load(self, run_id: str) -> list[Record]:
        records = await self.inner.load(run_id)
        self._follow(run_id, records)
        return records

    def _follow(self, run_id: str, records: Sequence[Record]) -> RunState:
        state = RunState.from_events([r.event for r in records])
        self._runs[run_id] = state
        return state

    async def append(self, run_id: str, record: Record) -> None:
        state = self._runs.get(run_id)
        if state is None:  # a writer that did not read the run first: fold what it holds
            state = self._follow(run_id, await self.inner.load(run_id))
        event = record.event
        if isinstance(event, ModelRequested | CompactionRequested) and self._stops():
            raise _Halt(_BUDGET)  # nobody was asked anything yet: the next eval asks
        if isinstance(event, RunStarted):
            await self._keep_name(event)  # first: a crash in between leaves an id of no run
        await self.inner.append(run_id, record)  # durable first: a halt never loses an event
        if record.seq == len(state.events):  # an append repeated is stored, and folded, once
            state.apply(event)
        self._charge(run_id, state, event)
        if self._world and reached_a_tool(event):
            self.committed = True
        if isinstance(event, ModelResponded):
            if event.message.tool_calls and self._stops():
                raise _Halt(_BUDGET)
        elif isinstance(event, RunStarted) and self._stops():
            raise _Halt(_BUDGET)

    async def _keep_name(self, started: RunStarted) -> None:
        caller = self._runs.get(started.parent_run_id or "")
        if self.on_named is not None and is_named(started, caller):
            await self.on_named(started.run_id)

    def _charge(self, run_id: str, state: RunState, event: Event) -> None:
        """Bring the spend up to what the run's fold says it cost now. A request may have
        no reservation (no price, or no ``max_output_tokens``): its reply tells the cost. A
        reply or a lost attempt whose cost is unknown stops the eval while a budget is set."""
        call = event if isinstance(event, ModelRequested | CompactionRequested) else None
        unknown = not state.cost_known and call is None
        if unknown and self.spend.limit is not None:
            model = event.model if isinstance(event, ModelResponded) else None
            raise _CostUnknown(run_id, model)
        in_flight = 0.0 if call is None else call.reserved_usd or 0.0
        self.spend.hold(run_id, own_cost(state), in_flight=in_flight)
        for child, cost in state.child_costs.items():
            self.spend.heard(child, cost or 0.0)

    def _stops(self) -> bool:
        return self.spend.exhausted and not self.committed

    @contextlib.asynccontextmanager
    async def lease(self, run_id: str) -> AsyncIterator[None]:
        """The inner journal's lease. When it ends nobody drives the run, so a call of it that was
        cut off (the timeout of the tool that ran it) will never get its reply here."""
        inner = self.inner
        # else: a store whose journal has no lease of its own
        held = inner.lease if isinstance(inner, LeasingJournal) else self._local_lease
        async with held(run_id):
            try:
                yield
            finally:
                self.spend.landed(run_id)

    @contextlib.asynccontextmanager
    async def _local_lease(self, run_id: str) -> AsyncIterator[None]:
        if run_id in self._leased:
            raise RunBusyError(f"run {run_id!r} is already being driven in this eval")
        self._leased.add(run_id)
        try:
            yield
        finally:
            self._leased.discard(run_id)


@dataclass(slots=True)
class _Tally:
    """What a trial's runs cost, read from their logs. A reply without token counts leaves
    its run's tokens partial (``usage_known`` False): they are never read as zero."""

    cost: float | None = 0.0
    usage: Usage = field(default_factory=Usage)
    usage_known: bool = True
    judge_cost: float | None = 0.0
    judge_usage: Usage = field(default_factory=Usage)
    judge_usage_known: bool = True
    models: list[ModelUsed | None] = field(default_factory=list)  # who ran, one for each run
    members: list[Member] = field(default_factory=list)  # every run, each at its own cost
    last: list[Member] = field(default_factory=list)  # the run of the last attempt, and below

    def add(self, member: Member, *, judge: bool) -> None:
        self.members.append(member)
        cost = member.cost_usd
        if judge:
            self.judge_cost = _plus(self.judge_cost, cost)
            self.judge_usage = self.judge_usage + member.usage
            self.judge_usage_known = self.judge_usage_known and member.usage_known
        else:
            self.cost = _plus(self.cost, cost)
            self.usage = self.usage + member.usage
            self.usage_known = self.usage_known and member.usage_known

    @property
    def total(self) -> float | None:
        return _plus(self.cost, self.judge_cost)


@dataclass(slots=True)
class _Plan:
    """What one trial will do, decided before any trial runs."""

    case: Case
    trial: int
    journal: _TrialJournal  # every run of the trial writes through it
    record: TrialRecord | None = None  # what the store holds for the trial
    attempt: int = 0
    inconclusive: set[int] = field(default_factory=set)  # attempts that ended without a result
    agent_key: str = ""
    fingerprint: str = ""
    keys: Mapping[str, str] = field(default_factory=dict)  # agent_key of each agent, by its part
    events: list[Event] = field(default_factory=list)  # the log of the attempt to drive
    settled: bool = False  # the run finished: reading it back and grading it buys nothing
    kept: dict[str, Grade] | None = None  # stored verdicts on a world that is gone
    reuse: TrialResult | None = None  # a result that stands as it is
    error: str | None = None  # the agent factory failed while the store was checked
    checked: Agent | None = None  # the agent made to check the store, until the trial runs
    named: list[str] = field(default_factory=list)  # runs below with an id of their own
    putting: asyncio.Lock = field(default_factory=asyncio.Lock)  # its record is being stored


class Runner:
    """Runs one suite once. Lives only inside ``Suite.arun``."""

    def __init__(self, suite: Suite, settings: Settings, store: TrialStore) -> None:
        self.suite = suite
        self.settings = settings
        self.store = store
        self.spend = _Spend(settings.budget_usd)
        self._leased: set[str] = set()
        self._counted_twice: set[str] = set()  # the parts a warning was logged for
        self._providers: dict[int, Any] = {}  # the agents' providers, to close; not the agents

    def run_id(self, case: Case, trial: int, attempt: int) -> str:
        base = f"eval/{self.suite.name}/{case.id}/{trial}"
        return base if attempt == 0 else f"{base}/restart-{attempt}"

    async def run(self) -> Report:
        self._check_judge_prices()
        plans = [
            await self._plan(case, trial)
            for case in self.suite.cases
            for trial in range(self.settings.trials)
        ]
        outcomes = await self._execute_all(plans)
        return await self._report(outcomes)

    async def aclose(self) -> None:
        """Close the providers of every agent and judge this run used, once each. Their HTTP
        clients belong to the event loop that is about to end."""
        providers = dict(self._providers)
        for case in self.suite.cases:
            for grader in self.suite.graders(case):
                if isinstance(grader, Judge):
                    providers.setdefault(id(grader.provider), grader.provider)
        for provider in providers.values():
            close = getattr(provider, "aclose", None)
            if close is not None:
                await close()

    # ---- planning: read the store, check it holds this suite, count what it cost ----------

    def _check_judge_prices(self) -> None:
        """With a budget, a judge whose verdicts could never have a known cost fails here,
        before any model call, instead of at its first verdict, once the agent's runs were
        paid for."""
        if self.settings.budget_usd is None:
            return
        for case in self.suite.cases:
            for grader in self.suite.graders(case):
                if isinstance(grader, Judge) and _unpriced(
                    grader.prices, grader.model_names, grader.provider
                ):
                    raise ConfigError(
                        f"budget_usd is set, but judge {grader.name!r} of case {case.id!r} has "
                        f"no price for model {grader.model!r} and its provider reports no cost, "
                        "so the cost of its verdicts could never be known: the eval would stop "
                        "at its first verdict. Pass judge(..., prices="
                        f"{{{grader.model!r}: Price(input=..., output=...)}}), in USD per "
                        "million tokens, or drop budget_usd."
                    )

    def _check_agent_prices(self, case: Case, agent: Agent) -> None:
        """The same for the agent, and for each agent it runs: its own model's price, found as
        the agent finds it. A budget also needs every one of them to write to the eval's journal:
        what a run in another one spends is seen only when its call ends."""
        if self.settings.budget_usd is None:
            return
        for part, each in _agents(agent):
            who = "the agent" if each is agent else f"the agent behind the tool {part!r}"
            names = (each.model, getattr(each, "_wire_model", each.model))
            if _unpriced(each.prices, names, each.provider):
                raise ConfigError(
                    f"budget_usd is set, but {who} for case {case.id!r} has no price for model "
                    f"{each.model!r} and its provider reports no cost, so the cost of its runs "
                    "could never be known: the eval would stop at its first reply. Pass "
                    f"Agent(..., prices={{{each.model!r}: Price(input=..., output=...)}}), in USD "
                    "per million tokens, or drop budget_usd."
                )
            if each.journal is not agent.journal:
                raise ConfigError(
                    f"budget_usd is set, but {who} for case {case.id!r} keeps its runs in a "
                    "journal of its own, so the eval could not stop it when the budget is spent. "
                    "Pass journal=setup.journal to every agent, or drop budget_usd."
                )

    async def _plan(self, case: Case, trial: int) -> _Plan:
        world = self.suite.world is not None
        journal = _TrialJournal(self.store.journal, self.spend, self._leased, world=world)
        plan = _Plan(case, trial, journal)
        journal.on_named = functools.partial(self._keep_name, plan)
        record = await self.store.get(self.suite.name, case.id, trial)
        if record is not None:
            if record.case_key != case.key:
                raise ReplayError(
                    f"suite {self.suite.name!r}: the store holds trial {trial} of case "
                    f"{case.id!r} for a different input or settings. A store holds one "
                    "version of a suite: use a new store, or give the changed case a new id."
                )
            plan.record, plan.attempt = record, record.attempt
            plan.inconclusive = set(record.inconclusive)
            plan.named = list(record.named_runs)
        agent = await self._check_build(plan)
        if agent is None:  # the factory failed: the trial is an error, and nothing runs
            self._count_stored(await self._tally(plan))
            return plan
        self._check_agent_prices(case, agent)
        plan.agent_key, plan.fingerprint = agent_key(agent), agent.fingerprint
        plan.keys = {part: agent_key(each) for part, each in _agents(agent)}
        if record is not None and record.agent_key != plan.agent_key:
            raise ReplayError(self._another_agent(plan))
        reused = self._reusable(plan)
        if reused is not None:
            if not reused.models:  # stored before a result said which models ran: its logs do
                models = _who.merged((await self._tally(plan)).models)
                reused = reused.model_copy(update={"models": models})
            plan.reuse = reused
            self.spend.spent += self._known(reused.total_cost_usd)
            return plan
        if await self._find_attempt(plan):
            plan.reuse = await self._left_as_error(plan, agent)
        else:
            plan.checked = agent
        self._count_stored(await self._tally(plan))
        return plan

    async def _check_build(self, plan: _Plan) -> Agent | None:
        """The trial's agent, from the factory with ``setup.world`` None, so that the store
        can be checked against it before anything runs and without making any world. A
        ``MeshloopError`` (a broken contract, an Agent setting it refuses) ends the eval
        here, before any model call. Any other exception makes the trial an error."""
        run_id = self.run_id(plan.case, plan.trial, plan.attempt)
        failure: BaseException
        try:
            _, agent = await self._build(plan, run_id, with_world=False)
        except MeshloopError:
            raise
        except asyncio.CancelledError as exc:
            if being_cancelled():
                raise
            failure = exc  # raised by the factory itself, not a cancel of the eval
        except Exception as exc:
            failure = exc
        else:
            return agent
        checked = ""
        if self.suite.world is not None:
            checked = " (called with setup.world None, to check the store)"
        plan.error = f"the agent factory raised {describe(failure)}{checked}"
        return None

    def _stored(self, plan: _Plan) -> TrialResult | None:
        """The stored result of the attempt the plan is on, if it has one."""
        record = plan.record
        return record.result if record is not None and record.attempt == plan.attempt else None

    def _reusable(self, plan: _Plan) -> TrialResult | None:
        """The stored result, if it stands as it is: one that is not an error, graded by the
        same graders. A timeout stands whatever the graders (it has no grades) while the
        limit is no longer than the one it ran out of."""
        stored, case = self._stored(plan), plan.case
        if stored is None or stored.outcome in _NOT_JUDGED:
            return None  # an error or an outage is a note, never a result
        if stored.outcome is Outcome.TIMEOUT:
            limit, before = self.settings.timeout_s, stored.timeout_s
            if limit is None or before is None or limit > before:
                return None  # a longer limit gives it the time it lacked
            keys = {"grading_key": self.suite.grading_key(case)}
            return stored.model_copy(update={**keys, "grader_keys": self.suite.grader_keys(case)})
        return stored if stored.grading_key == self.suite.grading_key(case) else None

    async def _find_attempt(self, plan: _Plan) -> bool:
        """Move ``plan.attempt`` to the run this invocation drives: from the current attempt
        on, the first one that can be continued, read back or graded, else a new one. Every
        log looked at is checked against the case and the agent. True when the trial is
        left as an error: ``RUN_ATTEMPTS`` of its attempts were inconclusive."""
        world = self.suite.world is not None
        while True:
            run_id = self.run_id(plan.case, plan.trial, plan.attempt)
            events = [r.event for r in await self.store.journal.load(run_id)]
            plan.events = events
            if not events:
                return False  # a new run
            self._check_log(plan, run_id, events)
            stored = self._stored(plan)
            if (
                _call_failed(events)
                or await self._outage_spent_it(plan, run_id, events)
                or (world and _outcome_unknown(events))
            ):
                pass  # inconclusive: it says nothing about the agent
            elif world and await self._reached_a_tool(plan, run_id):  # its world is gone
                plan.kept = self._kept(plan, stored, events)
                if plan.kept is not None:
                    plan.settled = True
                    return False
                if stored is None or stored.outcome is not Outcome.ERROR:
                    plan.attempt += 1  # cut off, or graded under other terms: not counted
                    continue
            else:
                plan.settled = isinstance(events[-1], RunFinished)
                return False
            plan.inconclusive.add(plan.attempt)
            if len(plan.inconclusive) >= RUN_ATTEMPTS:
                return True
            plan.attempt += 1

    async def _runs_of(self, plan: _Plan, run_id: str) -> list[Member]:
        """The run of one of the trial's attempts, and every run below it."""
        return await family(self.store.journal, run_id, _who.AGENT, plan.named)

    async def _reached_a_tool(self, plan: _Plan, run_id: str) -> bool:
        """Whether the run, or one below it, called a tool that may have acted on the world. A run
        that was cut off inside an agent it runs may show nothing of that in its own log."""
        runs = await self._runs_of(plan, run_id)
        return any(reached_a_tool(record.event) for run in runs for record in run.records)

    async def _outage_spent_it(self, plan: _Plan, run_id: str, events: Sequence[Event]) -> bool:
        """``_spent_by_lost_attempts``, with those of the agents that the run ran: their logs say
        how much of what they cost it is reservations."""
        last = events[-1] if events else None
        if not (isinstance(last, RunFinished) and last.stop_reason is StopReason.BUDGET):
            return False
        return _spent_by_lost_attempts(events, lost_below(await self._runs_of(plan, run_id)))

    def _check_log(self, plan: _Plan, run_id: str, events: Sequence[Event]) -> None:
        """Refuse a log that no run of this case and agent could have written."""
        started = events[0]
        if not isinstance(started, RunStarted):
            raise LogError(f"run {run_id!r}: the log starts with {started.type}, not run_started")
        if started.input != clean_text(plan.case.input):
            raise ReplayError(
                f"suite {self.suite.name!r}: run {run_id!r} of case {plan.case.id!r} was "
                "started on a different input or settings. A store holds one version of a "
                "suite: use a new store, or give the changed case a new id."
            )
        if started.fingerprint != plan.fingerprint:
            raise ReplayError(self._another_agent(plan))

    def _another_agent(self, plan: _Plan) -> str:
        return (
            f"suite {self.suite.name!r}: trial {plan.trial} of case {plan.case.id!r} was run "
            "by an agent with a different model, system prompt, tools or settings "
            "(temperature, reasoning effort, limits, budget, approvals, prices, tool "
            "timeouts, or provider settings such as thinking or extra body fields), or with "
            "such a change in an agent it runs as a tool. A store holds the runs of one agent "
            "configuration: use a new store."
        )

    def _kept(
        self, plan: _Plan, stored: TrialResult | None, events: Sequence[Event]
    ) -> dict[str, Grade] | None:
        """The stored verdicts of the graders that read the world, when the run finished and
        each of them was given under the same terms: then the lost world is not needed.
        None when one is missing, undecided, or given by a grader that changed."""
        if stored is None or not isinstance(events[-1], RunFinished):
            return None
        keys = self.suite.grader_keys(plan.case)
        given = {grade.grader: grade for grade in stored.grades}
        kept: dict[str, Grade] = {}
        for grader in self.suite.graders(plan.case):
            if not grader.reads_world:
                continue
            grade = given.get(grader.name)
            if (
                grade is None
                or grade.error is not None
                or stored.grader_keys.get(grader.name) != keys[grader.name]
            ):
                return None
            kept[grader.name] = grade
        return kept

    async def _left_as_error(self, plan: _Plan, agent: Agent) -> TrialResult:
        """The result of a trial whose attempts were inconclusive too often: its last
        attempt's error, read back for free on every later invocation."""
        note = _again(len(plan.inconclusive))
        stored = self._stored(plan)
        if stored is not None and stored.outcome in _NOT_JUDGED:
            if stored.error is not None and note in stored.error:
                return stored
            error = note if stored.error is None else f"{stored.error}; {note}"
            return stored.model_copy(update={"error": error})
        run_id = self.run_id(plan.case, plan.trial, plan.attempt)
        result = await agent.aget(run_id)
        why = f"the run was not graded ({note})"
        return await self._result(plan, run_id, result, Outcome.ERROR, why)

    def _count_stored(self, tally: _Tally) -> None:
        """Count every run that the store holds of a trial, at its own cost, so that one that
        goes on now is counted from there."""
        self._known(tally.total)
        for member in tally.members:
            count = self.spend.hold if member.records else self.spend.heard
            count(member.run_id, member.cost_usd or 0.0)

    def _known(self, cost: float | None) -> float:
        """A cost that the store holds, or a ``ConfigError`` when nobody knows it and a budget
        is to be kept."""
        if cost is None and self.spend.limit is not None:
            raise ConfigError(
                "budget_usd is set, but the store holds runs whose cost is unknown (a "
                "reply with no reported cost and no price, or a call cut off before its "
                "reply that no price and max_output_tokens bounded), so the budget cannot "
                "be enforced. Give the agent and the judges prices= and max_output_tokens=, "
                "and use a new store or drop budget_usd."
            )
        return cost or 0.0

    # ---- running ------------------------------------------------------------------------

    async def _execute_all(self, plans: list[_Plan]) -> list[TrialResult | Unfinished]:
        slots = asyncio.Semaphore(self.settings.concurrency)

        async def one(plan: _Plan) -> TrialResult | Unfinished:
            if plan.reuse is not None:
                return plan.reuse
            async with slots:
                return await self._execute(plan)

        try:
            async with asyncio.TaskGroup() as group:
                tasks = [group.create_task(one(plan)) for plan in plans]
        except BaseExceptionGroup as failure:
            fatal = _first_fatal(failure)
            if fatal is None:
                raise
            raise fatal from None
        return [task.result() for task in tasks]

    async def _execute(self, plan: _Plan) -> TrialResult | Unfinished:
        case, trial = plan.case, plan.trial
        run_id = self.run_id(case, trial, plan.attempt)
        if plan.error is not None:
            return await self._result(plan, run_id, None, Outcome.ERROR, plan.error)
        if self.spend.exhausted and not plan.settled:  # a judge would still halt at its start
            return await self._unfinished(plan)
        try:  # a world only for a run that may act on it, not for kept verdicts
            world, agent = await self._build(plan, run_id, with_world=plan.kept is None)
        except MeshloopError:
            raise
        except asyncio.CancelledError as exc:
            if being_cancelled():
                raise
            return await self._factory_failed(plan, run_id, exc)
        except Exception as exc:
            return await self._factory_failed(plan, run_id, exc)
        checked, plan.checked = plan.checked, None
        if agent is checked and world is not None:
            raise ConfigError(
                f"suite {self.suite.name!r}: the agent factory returned, for trial {trial} of "
                f"case {case.id!r}, the Agent it made when the store was checked (with "
                "setup.world None), so its tools are not bound to the trial's world. Make a "
                "new Agent on every call."
            )
        if agent_key(agent) != plan.agent_key:
            raise ConfigError(
                f"suite {self.suite.name!r}: the agent factory made a different agent for trial "
                f"{trial} of case {case.id!r} right before it ran than when the store was "
                "checked (with setup.world None). Both calls must make the same agent: build "
                "it from the case and the trial, not from the world, a clock or a random "
                "number, and only bind its tools to the world."
            )
        if plan.record is None or plan.record.attempt != plan.attempt:
            await self._put(plan, None)  # what the trial measures, before its first event
        try:
            result, outcome, error = await self._drive(agent, plan, run_id)
            grades: tuple[Grade, ...] = ()
            if outcome is None:
                assert result is not None
                records = tuple(await self.store.journal.load(run_id))
                grades = await self._grade(plan, run_id, result, records, world)
                outcome = _outcome(grades)
        except (_Halt, BaseExceptionGroup) as stop:
            _check_halt(stop)
            return await self._unfinished(plan)
        done = await self._result(plan, run_id, result, outcome, error, grades)
        await self._put(plan, done)  # an error too, as a note: it is never reused
        return done

    async def _factory_failed(
        self, plan: _Plan, run_id: str, failure: BaseException
    ) -> TrialResult:
        failed = f"the world or agent factory raised {describe(failure)}"
        return await self._result(plan, run_id, None, Outcome.ERROR, failed)

    async def _build(self, plan: _Plan, run_id: str, *, with_world: bool) -> tuple[Any, Agent]:
        """The trial's world (when ``with_world`` and the suite has a world factory) and its
        agent, from the suite's factories, within ``timeout_s``."""
        case, trial, journal = plan.case, plan.trial, plan.journal
        limit = self.settings.timeout_s
        try:
            async with asyncio.timeout(limit) as deadline:
                world = None
                if with_world and self.suite.world is not None:
                    world = await maybe_await(self.suite.world(case))
                setup = Setup(case=case, trial=trial, run_id=run_id, world=world, journal=journal)
                agent = await maybe_await(self.suite.agent(setup))
        except TimeoutError:
            if deadline.expired():
                raise TimeoutError(f"it did not finish within {limit:g} seconds") from None
            raise
        if not isinstance(agent, Agent):
            raise ConfigError(
                f"suite {self.suite.name!r}: the agent factory returned "
                f"{type(agent).__name__}, not an Agent"
            )
        if agent.journal is not journal:
            raise ConfigError(
                f"suite {self.suite.name!r}: the agent factory must pass "
                "journal=setup.journal to the Agent. Without it the eval cannot store the "
                "run, enforce the budget, or read the run back on resume instead of paying "
                "for it again."
            )
        for _, each in _agents(agent):
            self._providers.setdefault(id(each.provider), each.provider)
        return world, agent

    async def _drive(
        self, agent: Agent, plan: _Plan, run_id: str
    ) -> tuple[RunResult | None, Outcome | None, str | None]:
        """Run (or continue, or read back) the trial's run, within what is left of its time.
        The outcome is None when the run ended on its own and must be graded, else TIMEOUT
        or ERROR with a reason. A run the provider could not serve for now (an outage, a
        rate limit) stays open: an error this time, continued by the next invocation."""
        limit = self.settings.timeout_s
        reason = "" if limit is None else f"the run did not finish within {limit:g} seconds"
        left = await self._time_left(plan, run_id)
        if left is not None and left <= 0:  # its log has used all of its time already
            return await agent.aget(run_id), Outcome.TIMEOUT, reason
        failure: BaseException
        try:
            async with asyncio.timeout(left) as deadline:
                result = await agent.arun(plan.case.input, run_id=run_id)
        except MeshloopError:
            raise
        except TimeoutError as exc:
            if deadline.expired():
                return await agent.aget(run_id), Outcome.TIMEOUT, reason
            failure = exc
        except asyncio.CancelledError as exc:
            if being_cancelled():
                raise
            failure = exc  # raised inside the run by user code, not a cancel of the eval
        except Exception as exc:
            failure = exc
        else:
            outage = _open_failure(result.events)
            if outage is not None:  # provider_unavailable: says nothing about the agent
                if self.suite.world is not None and await self._reached_a_tool(plan, run_id):
                    # Its world ends with this invocation, so the next one starts it over.
                    again = _again(len(plan.inconclusive) + 1)
                    return result, Outcome.ERROR, _unavailable(outage, again=again)
                return result, Outcome.ERROR, _unavailable(outage)
            # X1: the provider spent its budget, not the agent
            if await self._outage_spent_it(plan, run_id, result.events):
                return result, Outcome.OUTAGE, _lost_budget(result, len(plan.inconclusive) + 1)
            unknown = _outcome_unknown(result.events)
            if not (unknown or _call_failed(result.events)):
                return result, None, None
            return result, Outcome.ERROR, self._not_graded(plan, result, unknown=unknown)
        return await agent.aget(run_id), Outcome.ERROR, f"the run raised {describe(failure)}"

    async def _time_left(self, plan: _Plan, run_id: str) -> float | None:
        """What is left of the run's time limit: the limit, less the time its log has used
        already, and the logs of the agents it ran. A finished run is read back, not timed
        again."""
        limit = self.settings.timeout_s
        if limit is None or plan.settled or not plan.events:
            return limit
        return limit - active_ms(await self._runs_of(plan, run_id)) / 1000

    def _not_graded(self, plan: _Plan, result: RunResult, *, unknown: bool) -> str:
        """Why a run that ended on its own was not graded, and what happens next."""
        if unknown:
            why = "a side effect was cut off, and nobody knows whether it took effect"
            if self.suite.world is None:
                return (
                    f"the run was not graded: {why}. Without a world (Suite(world=...)) the "
                    "trial cannot start over safely: give the suite one, or use a new store"
                )
        else:
            why = (result.error or "a model call failed") + _status(_last_failure(result.events))
        return f"the run was not graded: {why} ({_again(len(plan.inconclusive) + 1)})"

    async def _grade(
        self,
        plan: _Plan,
        run_id: str,
        result: RunResult,
        records: tuple[Record, ...],
        world: Any,
    ) -> tuple[Grade, ...]:
        """Every grader's verdict, in order. A verdict kept from the store stands in for a
        grader that would read a world that is gone."""
        ctx = GradeContext(
            case=plan.case,
            trial=plan.trial,
            run_id=run_id,
            result=result,
            records=records,
            world=world,
            journal=plan.journal,
        )
        kept = plan.kept or {}
        grades: list[Grade] = []
        for grader in self.suite.graders(plan.case):
            grade = kept.get(grader.name) if grader.reads_world else None
            grades.append(grade if grade is not None else await self._grade_one(grader, ctx))
        return tuple(grades)

    async def _grade_one(self, grader: Grader, ctx: GradeContext) -> Grade:
        limit = self.settings.timeout_s
        failure: BaseException
        try:
            async with asyncio.timeout(limit) as deadline:
                grade = await grader.grade(ctx)
        except MeshloopError:
            raise
        except TimeoutError as exc:
            if deadline.expired():
                return grader.undecided(f"grading did not finish within {limit:g} seconds")
            failure = exc
        except asyncio.CancelledError as exc:
            if being_cancelled():
                raise
            failure = exc
        except Exception as exc:
            failure = exc
        else:
            if not isinstance(grade, Grade):
                return grader.undecided(f"grade() returned {type(grade).__name__}, not a Grade")
            if grade.grader != grader.name:  # a report counts passes by the grader's name
                grade = grade.model_copy(update={"grader": grader.name})
            return grade
        # Redacted, and without the traceback: a grader that calls a service raises errors that
        # quote its URL, key and all, and a WARNING reaches stderr by default (N5).
        _log_failure(logging.WARNING, "grader %r raised %s", grader.name, exc=failure, log=logger)
        return grader.undecided(f"the grader raised {describe(failure)}")

    # ---- results -------------------------------------------------------------------------

    async def _tally(self, plan: _Plan) -> _Tally:
        """The cost of every run of the trial, every attempt's and those of the agents they ran,
        read from the logs. Judges that share a key share their runs, which are counted once."""
        tally = _Tally()
        graders = self.suite.graders(plan.case)
        keys = self.suite.grader_keys(plan.case)
        for attempt in range(plan.attempt + 1):
            run_id = self.run_id(plan.case, plan.trial, attempt)
            tally.last = await self._runs_of(plan, run_id)
            for member in tally.last:
                tally.add(member, judge=False)
                key = plan.keys.get(member.part)
                tally.models.append(
                    _who.used(member.records, role="agent", name=member.part, settings=key)
                )
            judged: dict[str, Sequence[Record]] = {}
            for grader in graders:
                for judgment in grader.run_ids(run_id):
                    if judgment not in judged:
                        runs = await family(self.store.journal, judgment, grader.name)
                        judged[judgment] = runs[0].records if runs else ()
                        for member in runs:
                            tally.add(member, judge=True)
                    settings = keys[grader.name]
                    tally.models.append(
                        _who.used(
                            judged[judgment], role="judge", name=grader.name, settings=settings
                        )
                    )
        return tally

    async def _result(
        self,
        plan: _Plan,
        run_id: str,
        result: RunResult | None,
        outcome: Outcome,
        error: str | None,
        grades: tuple[Grade, ...] = (),
    ) -> TrialResult:
        tally = await self._tally(plan)
        self._name_what_counts_twice(tally.last)
        answer = result.answer if result is not None else None
        return TrialResult(
            case=plan.case.id,
            trial=plan.trial,
            attempt=plan.attempt,
            run_id=run_id,
            outcome=outcome,
            stop_reason=result.stop_reason if result is not None else None,
            answer=answer[:_ANSWER_CHARS] if answer is not None else None,
            answer_digest=digest(answer) if answer is not None else None,
            error=error,
            grades=grades,
            cost_usd=tally.cost,
            judge_cost_usd=tally.judge_cost,
            usage=tally.usage,
            judge_usage=tally.judge_usage,
            usage_known=tally.usage_known,
            judge_usage_known=tally.judge_usage_known,
            turns=result.turns if result is not None else 0,
            latency_ms=active_ms(tally.last) if result is not None else 0.0,
            prefix_breaks=result.prefix_breaks if result is not None else 0,
            case_key=plan.case.key,
            grading_key=self.suite.grading_key(plan.case),
            grader_keys=self.suite.grader_keys(plan.case),
            timeout_s=self.settings.timeout_s if outcome is Outcome.TIMEOUT else None,
            models=_who.merged(tally.models),
        )

    async def _put(
        self, plan: _Plan, result: TrialResult | None, *, keep_result: bool = False
    ) -> None:
        """Store the trial's record: what it measures, its attempt, and its result, or with
        ``keep_result`` the one it has. One at a time: agents side by side may each start a run to
        keep the name of (``_keep_name``), and one that nobody waits for even beside the result."""
        async with plan.putting:
            if keep_result:
                result = self._stored(plan)
            record = TrialRecord(
                case=plan.case.id,
                trial=plan.trial,
                case_key=plan.case.key,
                agent_key=plan.agent_key,
                attempt=plan.attempt,
                inconclusive=tuple(sorted(plan.inconclusive)),
                named_runs=tuple(plan.named),
                result=result,
            )
            await self.store.put(self.suite.name, record)
            plan.record = record

    async def _keep_name(self, plan: _Plan, run_id: str) -> None:
        """Keep the id of a run below that no other log holds yet, before that run starts."""
        if run_id not in plan.named:
            plan.named.append(run_id)
        if plan.record is None or run_id not in plan.record.named_runs:  # or that write failed
            await self._put(plan, None, keep_result=True)

    def _name_what_counts_twice(self, runs: Sequence[Member]) -> None:
        """Say once which tool of the user's reports the cost of an agent as a fee of its own."""
        for run in reported_without_a_name(runs):
            if run.part not in self._counted_twice:
                self._counted_twice.add(run.part)
                logger.warning(
                    "eval %r: the tool behind %r ran an agent and reported a cost without "
                    "child_run_id, so the report and the budget count it beside what that run "
                    "cost. If it is the run's cost, name the run: ToolResult(..., "
                    "cost_usd=result.cost_usd, child_run_id=result.run_id)",
                    self.suite.name,
                    run.part,
                )

    async def _unfinished(self, plan: _Plan) -> Unfinished:
        tally = await self._tally(plan)
        return Unfinished(case=plan.case.id, trial=plan.trial, reason=_BUDGET, cost_usd=tally.total)

    async def _report(self, outcomes: list[TrialResult | Unfinished]) -> Report:
        finished: dict[str, list[TrialResult]] = {case.id: [] for case in self.suite.cases}
        unfinished: list[Unfinished] = []
        for outcome in outcomes:
            if isinstance(outcome, Unfinished):
                unfinished.append(outcome)
            else:
                finished[outcome.case].append(outcome)
        cases = [
            CaseReport.build(
                case=case.id,
                case_key=case.key,
                grading_key=self.suite.grading_key(case),
                results=finished[case.id],
                k=self.settings.k,
            )
            for case in self.suite.cases
        ]
        return Report.build(
            suite=self.suite.name,
            trials=self.settings.trials,
            k=self.settings.k,
            cases=cases,
            unfinished=unfinished,
            budget_usd=self.settings.budget_usd,
        )


def _call_failed(events: Sequence[Event]) -> bool:
    """Whether the run ended because a model call failed for good: it finished with an
    error and no reply after its last step (the provider refused the call, or the SDK's
    breaker gave up after ``MODEL_ATTEMPTS`` requests for one turn). A reply that was empty,
    or one that does not fit the output type, is followed by its error and is the model's
    doing, not the provider's: that run is graded, and so is a refusal, and a run that a hook
    or a tool of the agent stopped (``StopRun``)."""
    if len(events) < 2:
        return False
    last, before = events[-1], events[-2]
    return (
        isinstance(last, RunFinished)
        and last.stop_reason is StopReason.ERROR
        and not isinstance(before, ModelResponded | ContextCompacted)
        and not (isinstance(before, CompactionFailed) and before.replied)
        and not any(map(_stopped_the_run, events))
    )


def _stopped_the_run(event: Event) -> bool:
    return isinstance(event, StopRequested) or (
        isinstance(event, ToolFinished) and event.stop is not None
    )


def _open_failure(events: Sequence[Event]) -> ModelFailed | CompactionFailed | None:
    """The failed model call a run's log ends with, open: the provider could not serve it
    for now (``provider_unavailable``), and the next ``arun`` asks again. None otherwise."""
    last = events[-1] if events else None
    if isinstance(last, ChildrenWaiting):  # the failed call is in the log of an agent it runs
        if waiting_reason(last.children) is not StopReason.PROVIDER_UNAVAILABLE:
            return None
        note = next(c.note for c in last.children if c.stop_reason is not None)
        return ModelFailed(turn=last.turn, error=note or "no reason given", retryable=True)
    return last if isinstance(last, ModelFailed | CompactionFailed) else None


def _last_failure(events: Sequence[Event]) -> ModelFailed | None:
    """The failed model call after the run's last reply, if there is one."""
    for event in reversed(events):
        if isinstance(event, ModelFailed):
            return event
        if isinstance(event, ModelResponded):
            return None
    return None


def _status(failure: ModelFailed | CompactionFailed | None) -> str:
    """The provider's HTTP status for a failed call, as the log keeps it, for a note."""
    if failure is None or failure.status is None:
        return ""
    return f" (status {failure.status})"


def _unavailable(failure: ModelFailed | CompactionFailed, *, again: str | None = None) -> str:
    """Why a run the provider could not serve for now was not graded, and what happens: the
    next run of the eval continues it, unless its trial has a world that the run acted on.
    That world ends with this invocation, so the trial starts over instead, and ``again``
    says so (see ``_again``)."""
    why = f"the run was not graded: the provider is unavailable{_status(failure)}: {failure.error}"
    if again is None:
        return f"{why}. The run stays open, and the next run of the eval continues it"
    return f"{why}. The run acted on its world, which ends with this run of the eval ({again})"


def _spent_by_lost_attempts(events: Sequence[Event], below: float = 0.0) -> bool:
    """Whether the run stopped at its own budget only because of attempts that got no reply:
    it finished with ``budget`` while its replies alone cost less than that budget. Each lost
    attempt is charged at its call's reservation, the most the call could cost, so an
    outage can spend a budget sized near the agent's real cost without the agent spending
    it (X1). A reply of unknown cost leaves the run's cost unknown: then this says False and
    the run is graded, as before. The budget in ``run_started`` is the one the run stopped
    at: a resume runs under the stricter of it and its agent's, and the eval resumes a run
    only with an agent of the same configuration (``agent_key`` covers the budget).
    ``below``: what the attempts lost by the agents it ran are charged at, which its own log has
    as a part of what those agents cost."""
    last = events[-1] if events else None
    if not (isinstance(last, RunFinished) and last.stop_reason is StopReason.BUDGET):
        return False
    started = events[0]
    budget = started.limits.budget_usd if isinstance(started, RunStarted) else None
    state = RunState.from_events(list(events))
    if budget is None or not state.cost_known or state.reserved_usd + below <= 0:
        return False
    if state.stop_request is not None:  # a hook or a tool of the agent said "budget"
        return False
    # The replies' own sum, added in log order as the fold adds them: cost_usd less
    # reserved_usd can land an ulp under it, and replies that cost exactly the budget
    # spent it (the agent stops at >=), so they must never read as an outage.
    replies = sum(
        e.cost_usd
        for e in events
        if isinstance(e, ModelResponded | ContextCompacted | CompactionFailed)
        and e.cost_usd is not None
    )
    return replies + state.tool_cost_usd - below < budget


def _lost_budget(result: RunResult, runs: int) -> str:
    """The note of an outage: what spent the budget, and what happens to the trial next."""
    spent = f" ({result.error})" if result.error else ""
    return (
        "the run was not graded: attempts that got no reply (the provider lost them, or a "
        f"crash cut them off) spent the run's budget{spent}; its replies alone were under "
        f"it, so this says nothing about the agent ({_again(runs)})"
    )


def _outcome_unknown(events: Sequence[Event]) -> bool:
    """Whether the run is paused because a side effect was cut off and nobody knows whether
    it took effect: its log ends with that pause, or, written before ``run_paused``, with the
    request for that outcome; or with a wait for an agent it runs, which is paused in that way."""
    last = events[-1] if events else None
    if isinstance(last, RunPaused):
        return last.kind == "outcome"
    if isinstance(last, ChildrenWaiting):
        return waiting_reason(last.children) is StopReason.OUTCOME_UNKNOWN
    return isinstance(last, OutcomeRequested)


def _outcome(grades: tuple[Grade, ...]) -> Outcome:
    if any(g.error is not None for g in grades):
        return Outcome.ERROR  # could not be judged: a note in the record, never reused
    return Outcome.PASSED if all(g.passed for g in grades) else Outcome.FAILED


def _again(runs: int) -> str:
    """What happens to a trial after ``runs`` of its attempts ended without a result."""
    if runs < RUN_ATTEMPTS:
        return "it starts over next time"
    return f"{runs} runs of this trial ended without a result: it is not run again on this store"


def _first_fatal(group: BaseExceptionGroup[BaseException]) -> BaseException | None:
    """The exception that ends the eval when trials raised at once: the first crash (not an
    ``Exception``), else the first ``MeshloopError``, else the only one. The others are named
    in its notes. None when there is no such one: the group is raised as it is."""
    leaves = list(_leaves(group))
    chosen = next((e for e in leaves if not isinstance(e, Exception)), None)
    if chosen is None:
        chosen = next((e for e in leaves if isinstance(e, MeshloopError)), None)
    if chosen is None and len(leaves) == 1:
        chosen = leaves[0]
    if chosen is None:
        return None
    others = [e for e in leaves if e is not chosen]
    if others:
        named = "; ".join(describe(e)[:_SHOWN_CHARS] for e in others[:_SHOWN_FAILURES])
        more = (
            f"; and {len(others) - _SHOWN_FAILURES} more" if len(others) > _SHOWN_FAILURES else ""
        )
        trials = "trial" if len(others) == 1 else "trials"
        chosen.add_note(f"{len(others)} other {trials} raised at the same time: {named}{more}")
    return chosen


def _leaves(raised: BaseException | None) -> Iterator[BaseException]:
    """The exceptions in a group, however deep, or the one that is no group."""
    if isinstance(raised, BaseExceptionGroup):
        for exc in raised.exceptions:
            yield from _leaves(exc)
    elif raised is not None:
        yield raised


def _plain(value: object) -> object:
    """A setting as a JSON value for a digest: a finite number or a string as it is, any
    other value by its repr, so that an odd value still has an identity."""
    if value is None or isinstance(value, bool | int | str):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else repr(value)
    return repr(value)


def _plus(a: float | None, b: float | None) -> float | None:
    return None if a is None or b is None else a + b


def _whole(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _positive(value: object) -> bool:
    return (
        isinstance(value, int | float)
        and not isinstance(value, bool)
        and math.isfinite(value)
        and value > 0
    )
