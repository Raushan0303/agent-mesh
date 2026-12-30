"""Tools: turning Python functions into something a model can call, and calling them safely.

``@tool`` reads a function's type hints and docstring and builds the JSON schema the model
sees. When the model asks for a call, ``Toolbox.run``:

1. finds the tool (an unknown name is an error the model can read, not a crash);
2. checks the arguments against the schema (bad JSON or a wrong type: same);
3. runs it with a timeout (a sync function runs on a thread of the tools' own pool), and
   turns its result into text under the same timeout;
4. caps the text's length.

Every failure becomes a tool result that starts with ``Error (<kind>):``, so the model can
fix its call and try again. Nothing a tool raises can crash the run, not even the
``SystemExit`` of a command-line library. One case must not be retried blindly: a
side-effecting call whose action may have happened even though it did not return. It was
cut off (by its timeout, or by a CancelledError from inside), or it failed in a way that does
not prove that nothing was done (``meshloop._outcomes`` has the list of what does). Its outcome
is marked unknown, and the agent handles it like a crash.
"""

from __future__ import annotations

import asyncio
import atexit
import collections
import contextlib
import contextvars
import dataclasses
import decimal
import functools
import hashlib
import inspect
import itertools
import json
import logging
import math
import numbers
import operator
import os
import re
import sys
import threading
import time
import traceback
import types
import typing
import weakref
from collections.abc import (
    AsyncGenerator,
    Awaitable,
    Callable,
    Collection,
    Generator,
    Iterable,
    Iterator,
    Mapping,
)
from concurrent.futures import Future
from dataclasses import KW_ONLY, InitVar, dataclass, fields, is_dataclass
from typing import Annotated, Any, Generic, NamedTuple, ParamSpec, TypeVar, cast, overload

from pydantic import BaseModel, BeforeValidator, ConfigDict, Field, ValidationError, create_model
from pydantic.errors import PydanticInvalidForJsonSchema, PydanticSchemaGenerationError
from pydantic.fields import FieldInfo
from pydantic_core import PydanticCustomError, to_jsonable_python

from ._costs import CallCosts, Stored, ToolCost, checked_cost, log_uncounted
from ._outcomes import causes_of, did_nothing, file_refused, frames_of, may_have_acted
from ._redact import LONGEST_SECRET, mask_known, redact, redact_start
from ._shares import Share
from .errors import ConfigError
from .events import ToolErrorKind, WaitingChild
from .types import StopReason, StopRun, ToolCall, ToolSchema, clean_text
from .verify import Verdict, Verifier, run_verifier, still_unknown

logger = logging.getLogger("meshloop.tools")

DEFAULT_TIMEOUT_S = 30.0
# How long the receiver of an idempotent tool is trusted to remember a key. The shortest promise
# of the well-known APIs: Stripe may forget a key after 24 hours, and Resend does.
DEFAULT_KEY_VALID_S = 24 * 3600.0
DEFAULT_MAX_OUTPUT_CHARS = 20_000
# The most characters of one result an agent that offloads keeps in the log (ADR 0009).
OFFLOAD_CEILING = 1_000_000
_ERROR_DETAIL_CHARS = 2_000
_REDACTED_CHARS = 64 * 1024  # of an error's text, what is searched for secrets before the cut
_REDACTED_FAILURE_CHARS = 1_000_000  # the same for a ToolFailure, or more if the tool keeps more
_NAME = re.compile(r"[a-zA-Z0-9_-]{1,64}")
# Every error kind the log accepts, mapped to itself, to check the kind of a ToolFailure.
_ERROR_KINDS: dict[str, ToolErrorKind] = {kind: kind for kind in typing.get_args(ToolErrorKind)}
# The end of the message for a side-effecting call that was cut off.
_MAY_HAVE_HAPPENED = (
    "Its action may have happened anyway, or may still happen, so do not repeat it until "
    "someone has checked."
)
# The same when the step that failed did nothing, but one before it may have (T-22).
_AN_EARLIER_STEP = (
    "This step did nothing, but another step of the same call may have happened, so do not repeat "
    "it until someone has checked."
)
# The same for a later attempt of a call, whatever this one says.
_EARLIER_ATTEMPT = (
    "An earlier attempt of this call was cut off, so its action may have happened all the same."
)
# The result's text when even it could not be built (a str subclass that cannot be encoded).
_UNRECORDABLE = "the tool's result could not be recorded"
# The settings that a run relies on: fixed once a tool is made. All but the last are in its
# fingerprint.
_FLAGS = ("requires_approval", "side_effect", "idempotent", "acts_last")
_P = ParamSpec("_P")
_R = TypeVar("_R")


@dataclass(frozen=True, slots=True)
class ToolResult:
    """What a tool may return instead of a plain value, to say what the call cost::

        return ToolResult(page, cost_usd=0.01)

    The model reads ``output``, as it would read a plain return value. ``cost_usd`` counts in
    the run's ``cost_usd`` and its budget; None says that the call spent an amount it does not
    know, which makes the run's cost unknown. With ``child_run_id``, a run the call started,
    ``cost_usd`` is all that run has cost: reported again, it is counted once.

    A tool that can fail, or be cut off by its timeout, after it has spent something should call
    ``ToolContext.report_cost`` as it spends: a return value that never comes reports nothing."""

    output: Any
    _: KW_ONLY
    cost_usd: float | None = 0.0
    child_run_id: str | None = None


class _Tied:
    """What ties a ``ToolContext`` to its run: where its costs go, the run's cancel, what an agent
    that the call runs may spend, and whether a run above it was cancelled. Not fields of it, so
    ``asdict``, ``==``, ``repr`` and a copy see the call's facts alone. They are ``InitVar``s of it,
    which ``dataclasses.replace`` hands on to the context it makes."""

    __slots__ = ("_cancel", "_costs", "_note_cancel", "_nothing_yet", "_share", "_stopped")
    _costs: CallCosts
    _cancel: asyncio.Event | None  # ``arun(cancel=)``: stopping a run stops its agents too
    # Writes to the calling run's log that this cancel came. An agent waits for it before it ends.
    _note_cancel: Callable[[], Awaitable[object]] | None
    _share: Share | None
    # The starts before this one ended before the call had done anything (``acts_last``).
    _nothing_yet: bool
    # Reads whether a run above was cancelled, by its log. None when that one drives this run: its
    # ``_cancel`` says it then.
    _stopped: Callable[[], Awaitable[bool]] | None


@dataclass(frozen=True, slots=True)
class ToolContext(_Tied):
    """Facts about the current call, for a tool that asks for them.

    Declare a parameter annotated ``ToolContext`` and the agent fills it in. It never
    appears in the schema the model sees.

    ``idempotency_key`` stays the same when a crashed run is resumed, because the call is
    read back from the log. Pass it to the outside system (for example as an email API's
    ``Idempotency-Key`` header) so that a retried side effect happens only once. It covers
    re-runs of the same call; a new call the model makes gets a new key, except a copy in the
    same reply of a call to an ``idempotent`` tool: it gets the first copy's key, so the
    outside system acts once, and runs after the first copy ends. A copy is the same tool
    with arguments written the same, or equal once parsed: 10 and 10.0, or a parameter's own
    default spelled out. A field's default spelled out inside a pydantic model makes another
    call, and so does any default of a tool known only by its JSON schema (an MCP tool).

    ``attempt`` is 1 for a call's first start and counts up each time a call that was cut
    off, or that had waited for an agent it asked, is started again (``tool_started`` events in the
    log). A hook can tell a re-run of a call that may already have taken effect from a fresh one.

    ``budget_left_usd`` is what was left of the run's budget when the call started, and None
    without a budget. 0.0 means: start nothing that spends. Agents run as tools
    (``Agent.as_tool``) side by side get an equal share each; other calls that run at the same
    time see the same amount.

    ``read_outside`` is True when the model had read text from outside before it asked for this
    call (a tool's result, an input marked with ``guard.Outside``): any argument may be steered
    by it. ``arun(parent=ctx)`` passes that on to the run it starts.

    ``dataclasses.replace(ctx, budget_left_usd=...)`` is the same call with another fact, for
    example to give a run that ``arun(parent=...)`` starts less than what is left: what it reports
    counts too. A copy (``copy``, ``pickle``, so also what another process gets) holds the same
    facts, but is tied to no run: what it reports is only logged, as a WARNING. A context you make
    yourself, for a test, is tied to no run either.
    """

    run_id: str
    call_id: str
    turn: int
    idempotency_key: str
    attempt: int = 1
    budget_left_usd: float | None = None
    read_outside: bool = False
    _: KW_ONLY
    _costs: InitVar[CallCosts | None] = None
    _cancel: InitVar[asyncio.Event | None] = None
    _note_cancel: InitVar[Callable[[], Awaitable[object]] | None] = None
    _share: InitVar[Share | None] = None
    _stopped: InitVar[Callable[[], Awaitable[bool]] | None] = None
    _nothing_yet: InitVar[bool] = False

    def __post_init__(
        self,
        _costs: CallCosts | None,
        _cancel: asyncio.Event | None,
        _note_cancel: Callable[[], Awaitable[object]] | None,
        _share: Share | None,
        _stopped: Callable[[], Awaitable[bool]] | None,
        _nothing_yet: bool,
    ) -> None:
        object.__setattr__(self, "_costs", CallCosts() if _costs is None else _costs)
        object.__setattr__(self, "_cancel", _cancel)
        object.__setattr__(self, "_note_cancel", _note_cancel)
        object.__setattr__(self, "_share", _share)
        object.__setattr__(self, "_stopped", _stopped)
        object.__setattr__(self, "_nothing_yet", _nothing_yet)

    def __reduce__(self) -> tuple[Any, ...]:
        # A lock and an event cannot be pickled, and in another process they would mean nothing.
        facts = {f.name: getattr(self, f.name) for f in dataclasses.fields(self)}
        return _copied_context, (type(self), facts)

    def report_cost(self, usd: float | None, *, child_run_id: str | None = None) -> Stored:
        """Say that the call has just spent ``usd``, on top of what it reported before. It
        counts in the run's cost and its budget even if the call then fails or times out, or its
        process is killed: in a sync tool, the run's log holds the amount when this returns. In
        async code write ``await ctx.report_cost(...)`` for the same; without the ``await`` it is
        stored a moment later. Each report is one write to the log, so report what a request
        cost, not each token. (A log that takes over 5 seconds to answer does not hold up a tool.)

        What a thread reports after its call timed out counts from the run's next step on, and a
        hook may report as well. Those two are in the log from that step on, not at once. An
        amount that comes after the run has ended is not counted: a WARNING names it. A write to
        the log that fails or is cancelled loses nothing, as long as the process lives.

        ``child_run_id``: a run the call started or continued; ``usd`` is then all that run has
        cost, and replaces an earlier report of it. None as ``usd``: an unknown amount."""
        named = child_run_id if isinstance(child_run_id, str) and child_run_id else None
        cost = checked_cost(usd)
        if not self._costs.add(cost, clean_text(named) if named else None):
            why = "its run has ended, or this is a copy of its context, as in a forked process"
            log_uncounted(cost, self.call_id, why)
            return Stored()
        at_once = self._costs.at_once
        if at_once is None:
            return Stored()
        if _on_an_event_loop():
            at_once.soon()
            return Stored(at_once)
        at_once.wait()
        return Stored()


def _on_an_event_loop() -> bool:
    """Whether this thread runs one, which must not be held up."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return False
    return True


# ``dataclasses.replace`` reads an InitVar that has a default from the instance. The class would
# answer with that default: without it, the instance's own value (a slot of ``_Tied``) does.
for _slot in _Tied.__slots__:
    delattr(ToolContext, _slot)


def _copied_context(cls: type[ToolContext], facts: dict[str, Any]) -> ToolContext:
    return cls(**facts, _costs=CallCosts(copy=True))


def idempotency_key(run_id: str, call_id: str, nonce: str = "") -> str:
    """The key for one call: the same when a crashed run resumes, different in every run.

    ``nonce`` is the run's own random value from its ``run_started`` event, so a run id that
    is reused after its log was deleted still gets new keys. The parts are JSON-encoded, so
    no choice of ids can make two different calls share a key.
    """
    parts = json.dumps(["meshloop/idempotency/v1", run_id, nonce, call_id], separators=(",", ":"))
    return hashlib.sha256(parts.encode()).hexdigest()[:32]


class ToolFailure(Exception):
    """Raised inside the runner; becomes an ``Error (<kind>): ...`` result for the model.

    A tool may raise it too. A kind that is not a ``ToolErrorKind`` is reported as
    ``exception``, because the log stores only those kinds.

    From a tool with a side effect it says that the action was not done, so the model may try
    again. It speaks for the tool that raises it, not for another one that had called that tool:
    that one catches it and raises its own, or it is ``acts_last``. It is not taken at its word when
    something unclear lies behind it (it was raised from, or while handling, a timeout or an HTTP
    504), nor when an earlier attempt of the call was cut off (``ctx.attempt`` > 1): what is known
    then is only how this attempt ended.
    ``final=True`` lifts both: the outcome of the *call* is known, every attempt included, and
    this is it. ``NothingDone`` lifts the first.
    """

    final: bool = False  # for a subclass that does not call this __init__

    def __init__(self, kind: ToolErrorKind, message: str, *, final: bool = False):
        super().__init__(message)
        self.kind: ToolErrorKind = kind
        self.final = final


class NothingDone(ToolFailure):
    """Raise from a side-effecting tool that knows that its action was not done, whatever went
    wrong: the bank answered that the card was declined, a transaction was rolled back, a check
    failed before anything was sent. The model reads ``message`` as an ordinary error.

        try:
            with db.transaction():
                ...
        except db.Error as exc:
            raise NothingDone(f"rolled back: {exc}") from exc

    Make a new one each time: an exception object remembers the tools it came through.

    Without it, an exception that does not prove as much (``meshloop._outcomes``) leaves the
    outcome unknown, because the model would answer an ordinary error by doing the action again.

    On a second attempt of a call (``ctx.attempt`` > 1) it speaks for that attempt only, and the
    outcome stays unknown, unless ``final=True`` says that no attempt did anything.
    """

    def __init__(
        self, message: str, *, kind: ToolErrorKind = "exception", final: bool = False
    ) -> None:
        super().__init__(kind, message, final=final)


class OutcomeUnknown(ToolFailure):
    """Raise from a side-effecting tool when its action may have happened even though the
    tool cannot say so: a request timed out after it was sent, a connection dropped while
    the reply was on its way, a receiver answered "this idempotency key is in use", or a
    later step failed after the first one was done.

    The call then gets no result. The agent handles it as a call that was cut off: an
    idempotent tool runs again under the same idempotency key, any other side effect
    pauses the run with ``stop_reason="outcome_unknown"`` until a person says what
    happened. Raised from a read-only tool, it is an ordinary failure the model reads.
    ``message`` is what the person checking is told.

    The runner raises it too, for a side-effecting call that was cut off, or that raised
    anything that does not prove that nothing was done (ADR 0007, ``meshloop._outcomes``).
    """

    _asks = False  # see ``ToolOutcome.asks``

    def __init__(self, message: str, *, kind: ToolErrorKind = "exception") -> None:
        super().__init__(kind, message)


class ChildFailed(ToolFailure):
    """An agent run as a tool ended without an answer. ``acted``: it had changed the outside
    world by then, or may have (``tool_finished.partly_done``)."""

    def __init__(self, message: str, *, acted: bool) -> None:
        super().__init__("exception", message, final=True)  # its log says so, whatever the attempt
        self.acted = acted


class ChildWaits(ToolFailure):
    """An agent run as a tool is not over, so the call has no result yet: the run that made the
    call pauses. ``raised``: what going on with the child raised, if that is why. ``started``:
    False when the child's journal has no such run, so there is nothing to wait for."""

    def __init__(
        self, child: WaitingChild, raised: Exception | None = None, *, started: bool = True
    ) -> None:
        # final: why there is no result is known, whatever lies behind it and whatever the attempt
        super().__init__("exception", f"the run {child.run_id} it started is not over", final=True)
        self.child = child
        self.raised = raised
        self.started = started


@dataclass(frozen=True, slots=True)
class ToolOutcome:
    """How one call ended: the text the model reads, the error kind (None: it succeeded) and
    the wall time."""

    output: str
    error: ToolErrorKind | None
    duration_ms: float
    # True: nobody knows whether a call that changes the outside world took effect. It was
    # cut off (it ran out of time, or a CancelledError came out of it), or it failed in a
    # way that leaves its outcome open. The agent records no result for it and handles it
    # like a crash.
    unknown: bool = False
    # The whole text (at most ``OFFLOAD_CEILING`` characters) when ``output`` is a result
    # cut at the tool's ``max_output_chars``: an agent that offloads keeps it (ADR 0009).
    full_output: str | None = None
    # The tool returned StopRun: the run ends with this reason once the result is stored, and
    # ``output`` says why.
    stop: StopReason | None = None
    _: KW_ONLY
    # What the call reported (``ToolResult``, ``ToolContext.report_cost``), as ``tool_finished``
    # stores it. ``spent_before``: the other amounts, when it reported more than one.
    cost_usd: float | None = 0.0
    child_run_id: str | None = None
    spent_before: tuple[ToolCost, ...] = ()
    partly_done: bool = False  # see ChildFailed
    waiting: ChildWaits | None = None  # the call has no result: see ChildWaits
    # An unknown outcome of an idempotent tool, out of a tool that it had called and that may not run
    # twice: it is not started again, and a person is asked.
    asks: bool = False


@dataclass(frozen=True, slots=True)
class Outside:
    """Where the definition of a tool comes from when it is not the application's own.

    ``source`` names who defines it (an MCP client's ``name``) and ``version`` the definition it
    has now. ``offered``: the version of every tool the source offered at that time, by the name
    the model would see, so also of the ones the application left out. ``trusted``: the application
    vouches for what the source writes (``MCPClient(trusted=True)``). If not, the taint gate counts
    the tool's description as text from outside.
    """

    source: str
    version: str
    offered: Mapping[str, str]
    trusted: bool = False


class Tool:
    """Something the model can call. ``FunctionTool`` (from ``@tool``) is the usual kind;
    subclass this for tools defined by a schema, such as tools from an MCP server.

    ``requires_approval``, ``side_effect``, ``idempotent``, ``acts_last`` and ``verify`` are fixed
    when the tool is made: pass them to ``__init__``. An agent records the first three in each run's
    fingerprint and acts on them at every step, so a flag that changed later would make it act
    against the record. Assigning one raises ``AttributeError``.

    ``max_cost_usd``: the most one call can cost, for a tool that spends money and says what
    (``ToolContext.report_cost``). The run counts it as spent from before the call starts until the
    call has ended, so a call whose process is killed is in the run's cost, and calls that run at
    the same time cannot pass a budget by more than one of them. None: not known.

    ``key_valid_s``: for an ``idempotent`` tool, how many seconds the receiver remembers a key
    (24 hours unless you say otherwise; None: for ever). It is a fact about the receiver, not a
    rule of the run, so like ``timeout_s`` it is not in the fingerprint.

    ``outside``: for a tool whose definition somebody else can change, such as an MCP server's,
    where it comes from. A run records it, and goes on after a change with the definitions it
    started with (``meshloop._outside``). None: the tool is the application's own.
    """

    outside: Outside | None = None

    def __init__(
        self,
        *,
        name: str,
        description: str,
        parameters: dict[str, Any],
        requires_approval: bool = False,
        side_effect: bool = False,
        idempotent: bool = False,
        acts_last: bool = False,
        key_valid_s: float | None = DEFAULT_KEY_VALID_S,
        timeout_s: float = DEFAULT_TIMEOUT_S,
        max_output_chars: int = DEFAULT_MAX_OUTPUT_CHARS,
        verify: Verifier | None = None,
        max_cost_usd: float | None = None,
    ) -> None:
        if not isinstance(name, str) or not _NAME.fullmatch(name):
            raise ConfigError(f"tool name {name!r} must be 1-64 letters, digits, '_' or '-'")
        if not isinstance(description, str) or not description.strip():
            raise ConfigError(
                f"tool {name!r} has no description. The description is the tool's prompt: "
                "the model picks tools by reading it. Add a docstring or pass description=."
            )
        _check_flags_are_set_here(type(self), name)
        self.name = name
        # Both go to the provider on every request and into the log, which must be able to
        # encode them, so a lone surrogate becomes a visible escape here, once.
        self.description = clean_text(description.strip())
        self.parameters: dict[str, Any] = _strict_json(name, _clean_strings(parameters))
        self._requires_approval = bool(requires_approval)
        self._side_effect = bool(side_effect)
        self._idempotent = bool(idempotent)
        self._acts_last = bool(acts_last)
        self.key_valid_s = (
            None if key_valid_s is None else _positive_seconds(name, key_valid_s, "key_valid_s")
        )
        self.timeout_s = _positive_seconds(name, timeout_s)
        self.max_output_chars = _positive_count(name, max_output_chars)
        self._verify = _checked_verifier(name, verify, self.side_effect)
        self.max_cost_usd = _amount_or_none(name, max_cost_usd)
        _remember(type(self).invoke, None)

    @property
    def requires_approval(self) -> bool:
        """The run asks ``Agent(approve=...)``, or pauses, before each call."""
        return self._requires_approval

    @property
    def side_effect(self) -> bool:
        """The call changes the outside world. Implied by ``requires_approval``, by
        ``idempotent`` and by ``acts_last``."""
        return self._side_effect or self._requires_approval or self._idempotent or self._acts_last

    @property
    def idempotent(self) -> bool:
        """The outside system drops a repeat of the same ``ctx.idempotency_key`` (as Stripe
        and Resend do), so a call that was cut off can safely run again."""
        return self._idempotent

    @property
    def acts_last(self) -> bool:
        """The one thing a call does to the outside world is its last step, and it is tried once.
        So when that step, or a look before it, is refused, the call did nothing, and the model
        reads the refusal as an ordinary error. Only the author can know this. Not part of a run's
        fingerprint: it only says how a failure is read."""
        return self._acts_last

    @property
    def verify(self) -> Verifier | None:
        """The tool's check (``meshloop.verify``): a function that asks the outside system
        whether a call happened. Not part of a run's fingerprint: it only answers a question
        that a person would answer without it."""
        return self._verify

    def __setattr__(self, name: str, value: Any) -> None:
        if name in _FLAGS:
            raise AttributeError(
                f"cannot set {name!r} on tool {getattr(self, 'name', '?')!r}: a tool's flags "
                "are fixed when it is made, because a run relies on them. Pass the flag "
                f"when you make the tool: @tool({name}=...), FunctionTool(fn, {name}=...) "
                f"or Tool.__init__(..., {name}=...)."
            )
        super().__setattr__(name, value)

    @property
    def schema(self) -> ToolSchema:
        return ToolSchema(name=self.name, description=self.description, parameters=self.parameters)

    def parse(self, arguments: str) -> dict[str, Any]:
        """Check the model's argument text. Raise ``ToolFailure("bad_arguments", ...)``. It must
        change nothing: an agent also calls it to see whether a call is worth asking a person
        about."""
        return _json_object(arguments)

    async def invoke(self, args: dict[str, Any], ctx: ToolContext) -> Any:
        raise NotImplementedError

    def __repr__(self) -> str:
        return f"<{type(self).__name__} {self.name}>"


def _checked_verifier(
    name: str, verify: Verifier | None, side_effect: bool | None
) -> Verifier | None:
    if verify is None:
        return None
    if not callable(verify):
        raise ConfigError(f"tool {name!r}: verify must be a function, not {verify!r}")
    if not side_effect:
        raise ConfigError(
            f"tool {name!r} has a check (verify) and no side effect: a call that only reads is "
            "simply made again. Mark the tool side_effect=True, or drop the check."
        )
    return verify


def _check_flags_are_set_here(cls: type[Tool], name: str) -> None:
    """Refuse a subclass that defines a flag itself (``requires_approval = True`` in its
    body, or a property of its own): the agent would read that, not the value
    ``Tool.__init__`` was given, and it could change from one step to the next."""
    for flag in _FLAGS:
        if inspect.getattr_static(cls, flag) is not inspect.getattr_static(Tool, flag):
            raise ConfigError(
                f"tool {name!r}: {cls.__name__} defines {flag!r} itself, but a tool's flags "
                f"are fixed when it is made. Pass the flag to Tool.__init__ instead: "
                f"super().__init__(..., {flag}=True)."
            )


def _positive_seconds(name: str, value: object, setting: str = "timeout_s") -> float:
    """``value`` as a float, or a ConfigError. NaN is refused: asyncio.timeout(nan)
    would never fire."""
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise ConfigError(f"tool {name!r}: {setting} must be a number of seconds, not {value!r}")
    try:
        seconds = float(value)
    except (OverflowError, ValueError):
        seconds = math.nan
    if not seconds > 0:
        raise ConfigError(f"tool {name!r}: {setting} must be positive, not {value!r}")
    return seconds


def _amount_or_none(name: str, value: object) -> float | None:
    """``max_cost_usd`` as an amount of USD, or a ConfigError."""
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise ConfigError(f"tool {name!r}: max_cost_usd must be an amount in USD, not {value!r}")
    try:
        amount = float(value)
    except (OverflowError, ValueError):
        amount = math.nan
    if not (math.isfinite(amount) and amount >= 0):
        raise ConfigError(f"tool {name!r}: max_cost_usd must be 0 or more, not {value!r}")
    return amount


def _positive_count(name: str, max_output_chars: object) -> int:
    """``max_output_chars`` as an int, or a ConfigError: ``cap`` slices text with it."""
    try:
        if isinstance(max_output_chars, bool):
            raise TypeError
        count = operator.index(max_output_chars)  # type: ignore[arg-type]
    except TypeError:
        raise ConfigError(
            f"tool {name!r}: max_output_chars must be a whole number of characters (an int), "
            f"not {max_output_chars!r}"
        ) from None
    if count <= 0:
        raise ConfigError(f"tool {name!r}: max_output_chars must be positive, not {count!r}")
    return count


def _clean_strings(value: Any) -> Any:
    """``value`` with every string in it, keys included, passed through ``clean_text``."""
    if isinstance(value, str):
        return clean_text(value)
    if isinstance(value, dict):
        return {_clean_strings(key): _clean_strings(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_clean_strings(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_clean_strings(item) for item in value)
    return value


def _strict_json(name: str, parameters: dict[str, Any]) -> dict[str, Any]:
    """``parameters``, once it is known to be strict JSON. Every provider sends the schema
    as JSON, which has no NaN or infinity: a ``math.inf`` default would fail every request
    of every run, so it is refused here, where the mistake is made."""
    try:
        json.dumps(parameters, allow_nan=False)
    except (TypeError, ValueError, RecursionError) as exc:
        raise ConfigError(
            f"tool {name!r}: the schema of {_not_json(parameters)} is not strict JSON "
            f"({exc}). A model cannot be sent a default of inf or nan, for example: use a "
            "finite default, or None."
        ) from None
    return parameters


def _not_json(parameters: dict[str, Any]) -> str:
    """Which part of a schema is not strict JSON: a parameter, a model under $defs, or the
    schema as a whole."""
    for key, label in (("properties", "parameter"), ("$defs", "model")):
        children = parameters.get(key) if isinstance(parameters, dict) else None
        for child_name, child in (children if isinstance(children, dict) else {}).items():
            try:
                json.dumps(child, allow_nan=False)
            except (TypeError, ValueError, RecursionError):
                return f"{label} {child_name!r}"
    return "its parameters"


class FunctionTool(Tool, Generic[_P, _R]):
    """A Python function (sync or async) exposed as a tool. Calling it still calls the
    function, with the function's own types, so ``get_price("cable")`` keeps working in
    your own code and tests."""

    fn: Callable[_P, _R]

    def __init__(
        self,
        fn: Callable[_P, _R],
        *,
        name: str | None = None,
        description: str | None = None,
        requires_approval: bool = False,
        side_effect: bool = False,
        idempotent: bool = False,
        acts_last: bool = False,
        key_valid_s: float | None = DEFAULT_KEY_VALID_S,
        timeout_s: float = DEFAULT_TIMEOUT_S,
        max_output_chars: int = DEFAULT_MAX_OUTPUT_CHARS,
        verify: Verifier | None = None,
        max_cost_usd: float | None = None,
    ) -> None:
        target = _function_of(fn)
        # Copy the function's name, docstring and signature (through __wrapped__), never its
        # __dict__: a callable object's own attributes, such as requires_approval=False, must
        # not replace the tool's settings. Done first, so every setting below wins anyway.
        functools.update_wrapper(self, target, updated=())
        tool_name = name if name is not None else _default_name(target)
        if inspect.isasyncgenfunction(target) or inspect.isasyncgenfunction(_hint_source(target)):
            raise ConfigError(
                f"tool {tool_name!r} is an async generator function, but a tool returns one "
                "result: collect the items into a list and return the list."
            )
        doc_description, param_docs = _parse_docstring(_docstring(target))
        self.fn = cast("Callable[_P, _R]", target)
        self._model, parameters, self._ctx_param, self._names = _arguments_model(
            target, tool_name, param_docs
        )
        # A partial of an async function, or an object with an async __call__, counts too.
        self._is_async = inspect.iscoroutinefunction(target) or inspect.iscoroutinefunction(
            _hint_source(target)
        )
        super().__init__(
            name=tool_name,
            description=description if description is not None else doc_description,
            parameters=parameters,
            requires_approval=requires_approval,
            side_effect=side_effect,
            idempotent=idempotent,
            acts_last=acts_last,
            key_valid_s=key_valid_s,
            timeout_s=timeout_s,
            max_output_chars=max_output_chars,
            verify=verify,
            max_cost_usd=max_cost_usd,
        )
        _remember(target, _Promise.of(self))

    def __call__(self, *args: _P.args, **kwargs: _P.kwargs) -> _R:
        return self.fn(*args, **kwargs)

    def parse(self, arguments: str) -> dict[str, Any]:
        validated = self._validated(arguments)
        # Parameter name -> validated value; nested models stay models.
        return {self._names.get(field, field): value for field, value in dict(validated).items()}

    def _validated(self, arguments: str) -> BaseModel:
        """The arguments as a model, which knows which of them were sent. Raises as ``parse``."""
        data = _json_object(arguments)
        try:
            # JSON mode, as the model wrote JSON: a strict model or field accepts an ISO
            # date, an enum value or a list for a tuple there, and refuses them in Python
            # mode. Strings are cleaned first, because JSON mode refuses a lone surrogate.
            text = json.dumps(_clean_strings(data), ensure_ascii=False)
        except RecursionError:
            raise ToolFailure("bad_arguments", _TOO_DEEP) from None
        try:
            return self._model.model_validate_json(text)
        except ValidationError as exc:
            raise ToolFailure("bad_arguments", _explain(exc)) from None

    async def invoke(self, args: dict[str, Any], ctx: ToolContext) -> Any:
        kwargs = dict(args)
        if self._ctx_param is not None:
            kwargs[self._ctx_param] = ctx
        fn: Callable[..., Any] = self.fn
        if self._is_async:
            return await fn(**kwargs)
        # The result becomes text on the thread too, under the deadline: a generator's body
        # runs while it is drained, and a large result is encoded off the event loop.
        return await _in_tool_thread(functools.partial(_sync_result, fn, kwargs, ctx))


class _Promise(NamedTuple):
    """What the author of a tool says of a call that ends with a failure."""

    name: str
    did_nothing: bool  # a refusal at its end says so of the whole call: it acts last, or only reads
    runs_again: bool  # and it may be started again from the top

    @classmethod
    def of(cls, t: Tool) -> _Promise:
        did_nothing = t.acts_last or not t.side_effect
        return cls(t.name, did_nothing, did_nothing or t.idempotent)

    def and_of(self, other: _Promise) -> _Promise:
        """What both say."""
        return _Promise(
            self.name,
            self.did_nothing and other.did_nothing,
            self.runs_again and other.runs_again,
        )


# The functions that are tools, by the id of their code, which is all that a traceback has of them. (Two
# code objects can be equal: after a reload, or when a cell of a notebook runs again.) The promise is
# what all tools made of the code say, also those that are gone: a tool can be made for one call, and be
# gone when its failure is read. None: the function is a Tool's ``invoke``, which has it.
_TOOL_CODE: dict[int, _Promise | None] = {}
# The same for the decorators around those functions. Functions that are no tools can have them too.
_AROUND_TOOLS: dict[int, _Promise | None] = {}
_adding = threading.Lock()


def _remember(fn: Callable[..., Any], promise: _Promise | None) -> None:
    codes = _codes_of(fn)
    if not codes:
        return
    *around, code = codes
    with _adding:
        _add_to(_TOOL_CODE, code, promise)
        for each in around:
            _add_to(_AROUND_TOOLS, each, promise)


def _add_to(known: dict[int, Any], code: types.CodeType, promise: _Promise | None) -> None:
    key = id(code)
    if key not in known:
        weakref.finalize(code, known.pop, key, None).atexit = False
    elif promise is None or (before := known[key]) is None:
        promise = None
    else:
        promise = promise.and_of(before)
    known[key] = promise


def _codes_of(fn: Callable[..., Any]) -> list[types.CodeType]:
    """The code of the function itself, last, and before it that of each decorator around it, inside
    partials and objects. Empty: it has none (it is written in C)."""
    layers: list[Any] = []
    layers.append(inspect.unwrap(_hint_source(fn), stop=layers.append))
    codes = [getattr(layer, "__code__", None) for layer in dict.fromkeys(layers)]
    return [code for code in codes if isinstance(code, types.CodeType)]


def _code_of(fn: Callable[..., Any]) -> types.CodeType | None:
    codes = _codes_of(fn)
    return codes[-1] if codes else None


def _function_of(fn: object) -> Callable[..., Any]:
    """What a FunctionTool wraps: ``fn``, or the function inside a FunctionTool. A Tool
    class, a Tool, or something that cannot be called is a ConfigError."""
    if isinstance(fn, type) and issubclass(fn, Tool):
        raise ConfigError(
            f"{fn.__name__} is a Tool class, not a tool: pass an instance: {fn.__name__}()."
        )
    while isinstance(fn, FunctionTool):
        fn = fn.fn
    if isinstance(fn, Tool):
        raise ConfigError(
            f"{fn!r} is already a tool: pass it to Toolbox or Agent(tools=...) as it is."
        )
    if not callable(fn):
        raise ConfigError(
            f"tool() takes a function or another callable, not a {type(fn).__name__}. "
            "To name a tool, pass the name as a keyword: @tool(name=...)."
        )
    return cast("Callable[..., Any]", fn)


@overload
def tool(fn: Callable[_P, _R], /) -> FunctionTool[_P, _R]: ...


@overload
def tool(
    *,
    name: str | None = None,
    description: str | None = None,
    requires_approval: bool = False,
    side_effect: bool = False,
    idempotent: bool = False,
    acts_last: bool = False,
    key_valid_s: float | None = DEFAULT_KEY_VALID_S,
    timeout_s: float = DEFAULT_TIMEOUT_S,
    max_output_chars: int = DEFAULT_MAX_OUTPUT_CHARS,
    verify: Verifier | None = None,
    max_cost_usd: float | None = None,
) -> Callable[[Callable[_P, _R]], FunctionTool[_P, _R]]: ...


def tool(
    fn: Callable[_P, _R] | None = None,
    /,
    *,
    name: str | None = None,
    description: str | None = None,
    requires_approval: bool = False,
    side_effect: bool = False,
    idempotent: bool = False,
    acts_last: bool = False,
    key_valid_s: float | None = DEFAULT_KEY_VALID_S,
    timeout_s: float = DEFAULT_TIMEOUT_S,
    max_output_chars: int = DEFAULT_MAX_OUTPUT_CHARS,
    verify: Verifier | None = None,
    max_cost_usd: float | None = None,
) -> FunctionTool[_P, _R] | Callable[[Callable[_P, _R]], FunctionTool[_P, _R]]:
    """Turn a function into a tool. Use as ``@tool`` or ``@tool(requires_approval=True)``.

    The schema the model sees has one field per parameter, built from its type hint. The
    docstring's text before its first section is the tool's description, and each entry
    under ``Args:`` describes its parameter. Some parameters are never in the schema:

    * one annotated ``ToolContext`` (or ``ToolContext | None``): the agent fills it in.
    * a keyword bound with ``functools.partial``: the bound value is always used, and the
      model cannot send another one.
    * a name that starts with ``_``: it is private, so the function's default always
      applies. One without a default is a ConfigError, because no call could fill it in.

    Settings:

    * ``name``: what the model calls the tool. ``None`` means the function's ``__name__``.
    * ``requires_approval``: the run asks ``Agent(approve=...)``, or pauses, before each call.
    * ``side_effect``: the call changes the outside world (sends, pays, writes). Implied by
      ``requires_approval``. A side-effecting call cut off by a crash or a timeout is never
      run again blindly: the run pauses with ``stop_reason="outcome_unknown"``. So does
      one that raises, unless it is known that nothing was done: the tool raised
      ``NothingDone``, or it is ``acts_last`` and was refused. So a check in the function raises
      ``NothingDone``, not ``ValueError``. A limit in the signature, such as
      ``Annotated[int, Field(gt=0)]``, is better still: the function is not called at all.
    * ``acts_last``: the one thing the function does to the outside world is its last step, and
      it tries that once. Then a refusal, such as a connection that was refused or an HTTP 4xx
      (``meshloop._outcomes`` has the list), means that the call did nothing, and the model reads it
      as an ordinary error. Without it such a call waits for a person: a tool that charges a
      card and then gets a 404 from the CRM fails with the same error. Implies ``side_effect``. Not
      for a tool that does two things, that asks, saves or cleans up something after its act, or that
      sends again by itself, in a loop or through its client. (The SDKs of OpenAI and Anthropic do,
      unless told not to: ``max_retries=0``.)
    * ``idempotent``: the outside system drops a repeat of ``ctx.idempotency_key``, so a cut
      off call is simply run again with the same key. Implies ``side_effect``.
    * ``key_valid_s``: how long the outside system remembers a key, 24 hours by default (None:
      for ever). A cut-off call whose key was first used longer ago is not run again: it could
      act twice, so the run pauses for a person. Set it lower for a receiver that forgets
      sooner (an SQS FIFO queue forgets after 5 minutes).
    * ``timeout_s``: how long one call may take. A sync function runs on a worker thread,
      and Python cannot stop a thread: a sync tool that times out keeps running until it
      returns, and the process cannot exit before then. Write network calls as async tools,
      so that a timeout can cancel them.
    * ``max_output_chars``: a longer result is cut, with a note that says so.
    * ``verify``: for a side effect, a function ``(arguments, ctx)`` that asks the outside
      system whether the call happened, and returns a verdict of ``meshloop.verify``. It is
      asked after the call, and before a person is asked about one that was cut off.
    * ``max_cost_usd``: the most one call can cost, for a tool that reports what it spends
      (``ToolContext.report_cost`` or ``ToolResult``). It counts as spent from before the call
      starts until its real cost is known, so a crash in the middle of a call loses no money.

    The settings are fixed once the tool is made. Calling the tool still calls the
    function, and type checkers see the function's own signature.
    """

    def wrap(f: Callable[_P, _R]) -> FunctionTool[_P, _R]:
        return FunctionTool(
            f,
            name=name,
            description=description,
            requires_approval=requires_approval,
            side_effect=side_effect,
            idempotent=idempotent,
            acts_last=acts_last,
            key_valid_s=key_valid_s,
            timeout_s=timeout_s,
            max_output_chars=max_output_chars,
            verify=verify,
            max_cost_usd=max_cost_usd,
        )

    return wrap(fn) if fn is not None else wrap


class Toolbox:
    """The tools of one agent, by name. Every call goes through ``run``."""

    def __init__(
        self,
        tools: Tool | Callable[..., Any] | Iterable[Tool | Callable[..., Any]] = (),
        *,
        verifiers: Mapping[str, Verifier] | None = None,
    ) -> None:
        """``tools``: tools and plain functions (each wrapped with ``@tool``), or just one.
        ``verifiers``: checks by tool name, for side effects that other code made and that have
        none of their own, such as an MCP server's tools (see ``tool(verify=...)``)."""
        self._tools: dict[str, Tool] = {}
        for item in _one_or_many(tools):
            t = item if isinstance(item, Tool) else tool(item)
            if t.name in self._tools:
                raise ConfigError(f"two tools are named {t.name!r}")
            self._tools[t.name] = t
        self._verifiers = self._checked_verifiers(verifiers or {})

    def _checked_verifiers(self, given: Mapping[str, Verifier]) -> dict[str, Verifier]:
        """Every tool's check by name: its own, and the ones ``given`` to the toolbox."""
        found = {name: t.verify for name, t in self._tools.items() if t.verify is not None}
        for name, verify in given.items():
            t = self._tools.get(name)
            if t is None:
                raise ConfigError(f"verifiers names {name!r}, but there is no tool of that name")
            if name in found:
                raise ConfigError(f"tool {name!r} has a check of its own (verify) already")
            checked = _checked_verifier(name, verify, t.side_effect)
            if checked is not None:
                found[name] = checked
        return found

    def __contains__(self, name: object) -> bool:
        return name in self._tools

    def __len__(self) -> int:
        return len(self._tools)

    def get(self, name: str) -> Tool | None:
        return self._tools.get(name)

    def tools(self) -> tuple[Tool, ...]:
        """Sorted by name."""
        return tuple(self._tools[n] for n in sorted(self._tools))

    def refusal(self, call: ToolCall) -> ToolOutcome | None:
        """The result of a call that will never run, because there is no such tool or its
        arguments do not fit; None for one that could. An agent asks nobody to approve a call
        with a refusal, and gives the model this result instead of running it."""
        start = time.perf_counter()
        t = self._tools.get(call.name)
        try:
            self._parse(t, call)
        except ToolFailure as exc:
            keep = t.max_output_chars if t is not None else DEFAULT_MAX_OUTPUT_CHARS
            output, kind = _failure_text(call.name, exc, keep)
            return _outcome(t, output, kind, False, start)
        except Exception:  # a bug in a check of the tool's own: ``run`` reports it
            return None
        return None

    def schemas(self) -> tuple[ToolSchema, ...]:
        """Sorted by name, so the tool list is byte-identical on every call (cache-safe)."""
        return tuple(self._tools[n].schema for n in sorted(self._tools))

    def verifier(self, name: str) -> Verifier | None:
        """The check of the tool of that name: its own (``Tool.verify``) or the toolbox's."""
        return self._verifiers.get(name)

    async def verify(self, call: ToolCall, ctx: ToolContext) -> Verdict | None:
        """What the tool's check says of ``call``, under the tool's timeout, or None when it has
        no check. Never raises, except on a cancel (see ``verify.run_verifier``)."""
        t, verifier = self._tools.get(call.name), self.verifier(call.name)
        if t is None or verifier is None:
            return None
        try:
            arguments = t.parse(call.arguments)
        except ToolFailure as exc:  # the call started, so today's code parses it differently
            return still_unknown(f"its arguments cannot be read any more: {exc}")
        return await run_verifier(verifier, arguments, ctx, timeout_s=t.timeout_s)

    async def run(self, call: ToolCall, ctx: ToolContext) -> ToolOutcome:
        """Run one call and report how it ended. Never raises, except when the task running
        it is cancelled: that is someone stopping the run, not a tool failure."""
        start = time.perf_counter()
        t = self._tools.get(call.name)
        error: ToolErrorKind | None = None
        unknown = False
        failure: Exception | None = None
        try:
            try:
                output = await self._call(t, call, ctx)
            except Exception as exc:
                output, error, unknown = _failed(call.name, t, exc, ctx)
                failure = exc
            outcome = _of_child(_outcome(t, output, error, unknown, start), failure)
            if unknown and isinstance(failure, OutcomeUnknown) and failure._asks:
                outcome = dataclasses.replace(outcome, asks=True)
            return _with_costs(outcome, ctx)
        except Exception as exc:  # the result could not even be described: still a result
            _log_failure(
                logging.ERROR, "tool %r: its result could not be recorded: %s", call.name, exc=exc
            )
            outcome = ToolOutcome(
                output=f"Error (exception): {_UNRECORDABLE}: {_exception_text(exc)}",
                error="exception",
                duration_ms=(time.perf_counter() - start) * 1000,
                # A side effect that ran may have taken effect: never tell the model it failed.
                unknown=t is not None and t.side_effect,
            )
            return _with_costs(outcome, ctx)

    async def _call(self, t: Tool | None, call: ToolCall, ctx: ToolContext) -> str:
        """The call's result as text. Raises ToolFailure when the call cannot run or is cut
        off, and whatever the tool itself raised."""
        found, args = self._parse(t, call)
        return await _invoke(found, args, ctx)

    def _parse(self, t: Tool | None, call: ToolCall) -> tuple[Tool, dict[str, Any]]:
        """The tool and its checked arguments, or a ToolFailure: nothing was done yet."""
        if t is None:
            names = ", ".join(sorted(self._tools)) or "none"
            raise ToolFailure(
                "unknown_tool", f"there is no tool named {call.name!r}. Available tools: {names}."
            )
        return t, t.parse(call.arguments)


class _StopText(str):
    """The reason of a ``StopRun`` a tool returned, as the call's text. It takes the way of any
    result, through threads and deadlines, and ``_outcome`` reads the stop off it."""

    stop: StopReason

    @classmethod
    def of(cls, asked: StopRun) -> _StopText:
        text = cls(asked.reason)
        text.stop = asked.stop_reason
        return text


def _one_or_many(
    tools: Tool | Callable[..., Any] | Iterable[Tool | Callable[..., Any]],
) -> Iterable[Tool | Callable[..., Any]]:
    """``tools`` as an iterable. ``Agent(tools=send_email)`` is an easy slip, and iterating
    one tool would fail with a confusing TypeError."""
    if isinstance(tools, Tool) or callable(tools):
        return (tools,)
    return tools


def _outcome(
    t: Tool | None, output: str, error: ToolErrorKind | None, unknown: bool, start: float
) -> ToolOutcome:
    """The outcome the agent stores: the text without its secrets, escaped, then capped (so
    the cap bounds the text the log really stores, and cuts no secret in half), and the wall
    time since ``start``. An error is redacted by shape as well where it is made; a result
    must stay exact, so only the registered values go. ``full_output`` is made from the same
    text: it is what the model reads later, page by page."""
    limit = t.max_output_chars if t is not None else DEFAULT_MAX_OUTPUT_CHARS
    text = clean_text(mask_known(output))
    cut = error is None and len(text) > limit
    return ToolOutcome(
        output=cap(text, limit),
        error=error,
        duration_ms=(time.perf_counter() - start) * 1000,
        unknown=unknown,
        full_output=cap(text, OFFLOAD_CEILING) if cut else None,
        stop=output.stop if isinstance(output, _StopText) else None,
    )


def _with_costs(outcome: ToolOutcome, ctx: ToolContext) -> ToolOutcome:
    """``outcome`` with what the call has reported since this was last asked."""
    costs = ctx._costs.take()
    if not costs:
        return outcome
    cost_usd, child_run_id = costs[-1]
    return dataclasses.replace(
        outcome, cost_usd=cost_usd, child_run_id=child_run_id, spent_before=costs[:-1]
    )


def _of_child(outcome: ToolOutcome, failure: Exception | None) -> ToolOutcome:
    """``outcome`` with what the failure of an agent run as a tool says beyond its text."""
    if isinstance(failure, ChildWaits):  # no result, also when the agent only reads
        return dataclasses.replace(outcome, unknown=True, waiting=failure)
    if isinstance(failure, ChildFailed):
        return dataclasses.replace(outcome, partly_done=failure.acted)
    return outcome


def _failed(
    name: str, t: Tool | None, exc: Exception, ctx: ToolContext
) -> tuple[str, ToolErrorKind, bool]:
    """A failed call as the text and kind of its result, and whether its outcome is unknown.

    Only a side effect can have an unknown outcome: a read-only call that raised OutcomeUnknown
    can simply be made again, so the model reads it as a failure. A later attempt of a side
    effect that fails settles nothing, even when it proves that it did nothing itself: the
    receiver may be down now and have acted on the first attempt before."""
    side_effect = t is not None and t.side_effect
    if isinstance(exc, ToolFailure):
        keep = t.max_output_chars if t is not None else DEFAULT_MAX_OUTPUT_CHARS
        output, kind = _failure_text(name, exc, keep)
        unknown = side_effect and isinstance(exc, OutcomeUnknown)
    else:
        shown = exc.original if isinstance(exc, _Escaped) else exc
        _log_failure(logging.WARNING, "tool %r raised %s", name, exc=shown)
        output, kind = f"Error (exception): {_exception_text(shown)}", "exception"
        unknown = False
    final = isinstance(exc, ToolFailure) and exc.final
    if side_effect and not unknown and ctx.attempt > 1 and not final and not ctx._nothing_yet:
        return f"{_sentence(output)} {_EARLIER_ATTEMPT}", kind, True
    return output, kind, unknown


# ---- One call, under its deadline ---------------------------------------------------------


@dataclass(slots=True)
class _Attempt:
    """One run of a call, as ``_invoke`` and ``_in_tool_thread`` share it through a context
    variable: the job on a tool thread that the call is waiting for, if any."""

    tool: Tool
    ctx: ToolContext
    start: float
    job: _Job | None = None
    # True until the call's first job is submitted, for a call whose own code all runs in
    # that job (see _starts_in_its_job). Only such a job, if it never starts, means that
    # nothing of the call ran.
    unstarted: bool = False
    # The StopRun a generator yielded, from the moment it is read: cleaning up after it can
    # still outlast the deadline, and the stop must not be lost with it.
    stop: _StopText | None = None


_attempt: contextvars.ContextVar[_Attempt | None] = contextvars.ContextVar(
    "meshloop_tool_attempt", default=None
)


async def _invoke(t: Tool, args: dict[str, Any], ctx: ToolContext) -> str:
    """Call the tool and turn its result into text, both under its deadline.

    Raises ToolFailure for a call that was cut off (OutcomeUnknown for a side effect), and
    OutcomeUnknown for a side effect whose failure leaves its outcome open (ADR 0007 J).
    Any other exception the tool raised comes out as it is.
    """
    attempt = _Attempt(t, ctx, time.perf_counter(), unstarted=_starts_in_its_job(t))
    token = _attempt.set(attempt)
    deadline = asyncio.timeout(t.timeout_s)
    try:
        async with deadline:
            try:
                return await _as_text(await t.invoke(args, ctx), ctx)
            except (SystemExit, KeyboardInterrupt) as exc:
                # The tool's own code raised it (sys.exit in a CLI library): left alone, it
                # would stop the event loop, and every resume would run the call again.
                raise _Escaped(exc) from exc
    except asyncio.CancelledError as cancelled:
        _stop_waiting(attempt, "the run was cancelled")
        if _being_cancelled():
            raise  # someone is cancelling the run: not a tool failure
        # The tool awaited something that other code cancelled. Left to propagate, it would
        # end the call with no result, so the agent would run it again and again.
        _log_failure(logging.WARNING, "tool %r raised %s", t.name, exc=cancelled)
        message = (
            "CancelledError: the tool was cancelled from inside. Something it awaited was "
            "cancelled; the run was not."
        )
        raise cut_off(t, "exception", message) from None
    except Exception as exc:
        if deadline.expired():
            return _after_deadline(attempt, exc)
        failure = _on_time(t, exc)
        if failure is exc:
            raise
        raise failure from exc
    finally:
        _attempt.reset(token)


def _value_of(value: Any, ctx: ToolContext) -> Any:
    """What a ``ToolResult`` holds, once its cost is reported; any other value as it is."""
    while isinstance(value, ToolResult):
        if value.cost_usd != 0.0 or value.child_run_id is not None:
            named = value.child_run_id
            # Not ``report_cost``: the call is over, and its result, which holds this, comes next.
            if not ctx._costs.add(
                checked_cost(value.cost_usd), clean_text(named) if named else None
            ):
                log_uncounted(checked_cost(value.cost_usd), ctx.call_id, "its run has ended")
        value = value.output
    return value


async def _as_text(value: Any, ctx: ToolContext) -> str:
    """A tool's return value as text, under the call's deadline: an awaitable is awaited (an
    async tool that forgot an ``await`` still runs it), an async generator is collected,
    and a sync generator is drained on a tool thread, since its body may block."""
    while not isinstance(value, str):
        if isinstance(value, ToolResult):
            value = _value_of(value, ctx)
        elif inspect.isawaitable(value):
            value = await value
        elif inspect.isasyncgen(value):
            value = await _collected(value)
        elif inspect.isgenerator(value):
            return cast(str, await _in_tool_thread(functools.partial(_text, value)))
        else:
            return _text(value)
    return value


def _sync_result(fn: Callable[..., Any], kwargs: dict[str, Any], ctx: ToolContext) -> Any:
    """On a tool thread: call a sync tool, and turn its result into text there. An awaitable
    or an async generator goes back to the event loop, which finishes it."""
    result = _value_of(fn(**kwargs), ctx)
    if inspect.isawaitable(result) or inspect.isasyncgen(result):
        return result
    return _text(result)


def _text(value: Any) -> str:
    """``to_text(value)``, a generator drained first: an exception raised inside it is the
    call's exception, not a repr reported as a success. A ``StopRun`` that ``_stop_in`` finds
    is the stop, not JSON the model reads while the next side effect runs."""
    if inspect.isgenerator(value):
        value = _drained(value)
    asked = _stop_in(value)
    return to_text(value) if asked is None else _StopText.of(asked)


def _drained(items: Generator[Any, Any, Any]) -> Any:
    """What a generator yields, as a list. A ``StopRun`` ends it there, as ``return`` would, and
    stands for the whole result: nothing of a tool runs once it has stopped the run. One that
    it returns counts as well; any other value a generator returns is left out."""
    found: list[Any] = []
    while True:
        try:
            item = next(items)
        except StopIteration as end:
            return found if _stop_in(end.value) is None else end.value
        if _asks_to_stop(item):
            try:
                items.close()
            except BaseException as exc:  # on a tool thread, so it is never someone's cancel
                _log_cleanup(exc)
            return item
        found.append(item)


async def _collected(items: AsyncGenerator[Any, Any]) -> Any:
    """``_drained`` for an async generator, which returns nothing of its own."""
    found: list[Any] = []
    async for item in items:
        if _asks_to_stop(item):
            try:
                await items.aclose()
            except asyncio.CancelledError as exc:
                if _being_cancelled():  # by the caller, or by the call's deadline
                    raise
                _log_cleanup(exc)
            except (Exception, SystemExit, KeyboardInterrupt) as exc:
                _log_cleanup(exc)
            return item
        found.append(item)
    return found


def _asks_to_stop(item: Any) -> bool:
    """Whether what a generator yielded holds a ``StopRun``. The attempt keeps it from here on:
    whatever the generator's cleanup does next, no later call may start."""
    asked = _stop_in(item)
    attempt = _attempt.get()
    if asked is not None and attempt is not None:
        attempt.stop = _StopText.of(asked)
    return asked is not None


def _log_cleanup(exc: BaseException) -> None:
    """A generator yielded ``StopRun``, and closing it raised ``exc``. The stop is the call's
    result all the same, so the log is the only place that says the cleanup failed."""
    attempt = _attempt.get()
    name = attempt.tool.name if attempt is not None else "?"
    message = "tool %r stopped the run, and its cleanup then raised %s"
    _log_failure(logging.WARNING, message, name, exc=exc)


def _stop_in(value: Any) -> StopRun | None:
    """The first ``StopRun`` in what a tool returned: the value itself, or one inside the
    lists, dicts, dataclasses and pydantic models it is made of. An iterator is not looked
    into, since reading it would use it up."""
    queue = collections.deque([value])
    seen: dict[int, Any] = {}  # a list can hold itself; kept here, so that no id is used twice
    while queue:
        item = queue.popleft()
        if isinstance(item, StopRun):
            return item
        if id(item) not in seen:
            seen[id(item)] = item
            queue.extend(part for part in _parts(item) if type(part) not in _NO_PARTS)
    return None


_NO_PARTS = frozenset({str, bytes, int, float, bool, type(None)})  # most items of a long result


def _parts(value: Any) -> Collection[Any]:
    """What ``value`` holds. Nothing when it cannot be read: like ``to_text``, this must not
    turn a call that worked into one that failed."""
    try:
        if isinstance(value, dict):
            return list(value.values())
        if isinstance(value, (list, tuple, set, frozenset, collections.deque)):
            return list(value)
        if isinstance(value, BaseModel):
            extra = getattr(value, "__pydantic_extra__", None) or {}  # with extra="allow"
            return [*vars(value).values(), *extra.values()]
        if is_dataclass(value) and not isinstance(value, type):
            return [getattr(value, field.name, None) for field in fields(value)]
    except Exception:
        return ()
    return ()


def _being_cancelled() -> bool:
    """True when the task running the call is being cancelled (``task.cancel()``), as
    opposed to a CancelledError that came out of the tool on its own."""
    task = asyncio.current_task()
    return task is None or task.cancelling() > 0


def _starts_in_its_job(t: Tool) -> bool:
    """Whether all of a call's own code runs in its first job on a tool thread: true of a
    sync function's tool, whose ``invoke`` hands the call to a thread before anything else.
    An async tool's code runs on the event loop first, and so does a subclass that
    overrides ``invoke``, so a job of theirs that never starts still comes after code of
    the call that may have acted."""
    return isinstance(t, FunctionTool) and not t._is_async and type(t).invoke is FunctionTool.invoke


def _after_deadline(attempt: _Attempt, exc: Exception) -> str:
    """The deadline passed, and ``exc`` came out: the deadline's own TimeoutError, or what
    the tool raised once it was cancelled. Returns the text of a call whose thread finished
    before the deadline could be handled, or the stop of a generator that was still cleaning
    up after it; raises the call's failure otherwise."""
    t, job = attempt.tool, attempt.job
    if job is not None and job.future.cancel():  # it never started, and now never will
        job.pool.discard(job)
        if job.starts_the_call:  # so nothing of the call ran: a timeout the model reads
            threads, late = _all_threads_busy(attempt, job, "could not start")
            raise ToolFailure(
                "timeout",
                f"the tool could not start within {t.timeout_s:g} seconds: all {threads} tool "
                f"threads were busy, {late} of them with calls past their timeout.",
            ) from None
        # The tool's own code ran before this job (it drains the generator an async tool
        # returned), so the call was cut off like any other: a side effect may have happened.
        _all_threads_busy(attempt, job, "ran, but its result could not be collected")
    elif job is not None and job.future.done():
        # The thread finished, but the event loop was busy until after the deadline: the
        # call's own outcome counts, as if it had been on time.
        error = job.future.exception()
        if error is None:
            result = job.future.result()
            if isinstance(result, str):
                return result
        elif isinstance(error, Exception):
            failure = _on_time(t, error)
            raise failure from (error if failure is not error else error.__cause__)
    _stop_waiting(attempt, f"its timeout of {t.timeout_s:g} s passed")
    if not (isinstance(exc, TimeoutError) and isinstance(exc.__cause__, asyncio.CancelledError)):
        _log_failure(logging.WARNING, "tool %r raised %s once its deadline passed", t.name, exc=exc)
    # A side effect whose thread runs on is still put to a person; when the thread ends, the
    # stop is what it is recorded with (_settle_late).
    if attempt.stop is not None and (job is None or not t.side_effect):
        logger.warning(
            "tool %r stopped the run, and its cleanup did not finish within %g s",
            t.name,
            t.timeout_s,
        )
        return attempt.stop
    message = f"the tool did not finish within {t.timeout_s:g} seconds."
    raise cut_off(t, "timeout", message) from None


def _all_threads_busy(attempt: _Attempt, job: _Job, what: str) -> tuple[int, int]:
    """Log at WARNING that a job of the call never started, because every tool thread was
    busy until its deadline, with the counts an operator needs (a count of late threads that
    keeps growing means a hung dependency). Returns the threads alive and the late ones."""
    t, ctx = attempt.tool, attempt.ctx
    threads, late = job.pool.load()
    logger.warning(
        "tool %r (run %s, call %s) %s within %g s: all %d tool threads were busy, %d of them "
        "with calls past their timeout",
        t.name,
        ctx.run_id,
        ctx.call_id,
        what,
        t.timeout_s,
        threads,
        late,
    )
    return threads, late


def _on_time(t: Tool, exc: Exception) -> Exception:
    """How an exception from a call that ended within its deadline is reported: as it is, for
    a read-only tool or a failure that proves that nothing was done. Any other failure of a
    side effect is OutcomeUnknown (ADR 0007 J)."""
    waits = _waits_in(exc)
    if not t.side_effect:
        return waits[0] if waits else exc
    tools, code = _tools_it_came_through(t, exc)
    if waits:
        for each in waits:  # the last one is the agent: it is only asked again
            tools += _tools_it_came_through(t, each)[0][1:-1]
        exc = waits[0]
    if isinstance(exc, OutcomeUnknown):
        exc._asks = _holds_back(t, exc)
        return exc
    refused = _the_step_did_nothing(exc, code)
    why = ""
    if isinstance(exc, ChildWaits):  # no failure, but each of these starts again when it goes on
        held_by = _may_not_start_again(tools if waits else tools[:-1])
        if held_by is None:
            return exc
        why = (
            ": it runs again, from the top, when the agent that it had asked is done, and "
            f"{held_by.name!r} may have acted by then. If it had not, or if that is safe, make "
            f"{held_by.name!r} with acts_last=True when asking is its one act, else with idempotent=True"
        )
    elif refused:
        # What a failure says is about the tool that failed. So a tool that had called that one must
        # have done nothing before, and only its author knows.
        if isinstance(exc, ToolFailure):
            callers = tools[:-1]  # the one that failed says it of itself
        else:  # it may say only what it was raised from
            callers = [each for c in causes_of(exc) for each in _tools_it_came_through(t, c)[0]]
        if all(tool.did_nothing for tool in callers):
            return exc
        why = (
            ": it came out of another tool that this one had called, and says nothing about the rest "
            "of the call. Catch it there, and raise your own"
            if len(tools) > 1
            else ": an earlier step of the same call may have acted. If its one act is its last step, "
            "make it with acts_last=True, and a refusal is an ordinary error"
        )
    _log_failure(
        logging.WARNING,
        "tool %r raised %s, so the outcome of its side effect is unknown" + why + ". A tool that "
        "knows that nothing was done raises meshloop.tools.NothingDone, a limit on an argument can "
        "stand in the signature, and verify= asks the outside system",
        t.name,
        exc=exc,
    )
    if isinstance(exc, ToolFailure):
        unknown = OutcomeUnknown(f"{_sentence(_safe_str(exc))} {_MAY_HAVE_HAPPENED}", kind=exc.kind)
    else:
        said = _AN_EARLIER_STEP if refused else _MAY_HAVE_HAPPENED
        unknown = OutcomeUnknown(f"{_sentence(_exception_text(exc))} {said}")
    unknown._asks = _holds_back(t, exc)
    return unknown


def _waits_in(exc: Exception) -> list[ChildWaits]:
    """The waits that ``exc`` is a group of: the tool had asked its agents in an
    ``asyncio.TaskGroup``. Empty when it is no group, or one that something else is in too."""
    found: list[ChildWaits] = []
    left: list[Exception] = [exc] if isinstance(exc, ExceptionGroup) else []
    while left:
        each = left.pop(0)
        if isinstance(each, ExceptionGroup):
            left[:0] = each.exceptions
        elif isinstance(each, ChildWaits):
            found.append(each)
        else:
            return []
    return found


def _holds_back(t: Tool, exc: Exception) -> bool:
    """Whether ``t`` is idempotent, but ``exc`` came out of a tool that it had called, and that does
    not say that it may run twice: the author of ``t`` may not have thought of that one."""
    return t.idempotent and any(
        not tool.runs_again
        for each in causes_of(exc)
        for tool in _tools_it_came_through(t, each)[0][1:]
    )


def _may_not_start_again(tools: list[_Promise]) -> _Promise | None:
    """The first of ``tools``, each called by the one before it, that keeps a call which waits for an
    agent from starting again. None: it may, as nothing was done, or as each of them may run twice.

    When the first one acts last, none had acted yet: then a refusal after the wait says of the whole
    call that nothing was done (``ToolContext._nothing_yet``)."""
    if tools and tools[0].did_nothing:
        return next((tool for tool in tools if not tool.did_nothing), None)
    return next((tool for tool in tools if not tool.runs_again), None)


def _the_step_did_nothing(exc: Exception, code: types.CodeType | None) -> bool:
    """What a failure says about the step that failed, whatever the call had done before it.
    ``code``: of the function that did that step."""
    if isinstance(exc, ToolFailure):
        return isinstance(exc, NothingDone) or exc.final or not may_have_acted(exc)
    return did_nothing(exc) or file_refused(exc, code)


def _tools_it_came_through(
    t: Tool, exc: BaseException
) -> tuple[list[_Promise], types.CodeType | None]:
    """The tools that ``exc`` came through: ``t`` first, then the one that ``t`` had called, and so
    on, and the code of the last one's function. A tool that called itself is there twice.

    A helper is part of the tool that calls it, and so is a method of another Tool. A decorator is
    part of the tool that it is around. Two tools are missed: one that had returned something which
    failed later (an async generator, a task), and one whose exception was raised again without its
    traceback."""
    promises, last = [_Promise.of(t)], None
    current = _keys_of(t)
    used: set[int] = set()  # the functions of ``current`` that were there already
    frames: set[int] = set()
    for depth, frame in enumerate(frames_of(exc)):
        code = frame.f_code
        if depth and code is _invoke.__code__:
            break  # an exception object that is raised again: from here on, it is an older call
        if id(frame) in frames:
            continue  # it caught the exception and raised it again
        found = _tool_in(frame)
        if found is None:
            continue
        frames.add(id(frame))
        keys, promise = found
        if id(code) in used or current.isdisjoint({*keys, id(code)}):
            promises.append(promise)
            current, used = keys, set()
        used.add(id(code))
        last = code
    return promises, last


def _tool_in(frame: types.FrameType) -> tuple[set[int], _Promise] | None:
    """The tool whose function, or a decorator around it, runs in ``frame``: what tells it from other
    tools (``_keys_of``), and its promise."""
    code = frame.f_code
    if id(code) in _TOOL_CODE:
        promise = _TOOL_CODE[id(code)]
        if promise is not None:
            return {id(code)}, promise
        tool = _first_argument(frame)
        return (_keys_of(tool), _Promise.of(tool)) if isinstance(tool, Tool) else None
    if id(code) not in _AROUND_TOOLS:
        return None
    # Which function it is around, only its own variables say, and those of the functions in them.
    inside = _functions_in([frame.f_locals.get(name) for name in code.co_freevars])
    for of in inside:
        if (promise := _TOOL_CODE.get(id(of))) is not None:
            return {id(of)}, promise
    around = _AROUND_TOOLS[id(code)]  # None: around a Tool's ``invoke``
    return None if inside or around is None else ({id(code)}, around)


def _functions_in(held: list[object]) -> list[types.CodeType]:
    """The code of each function among ``held``, and among what those functions hold themselves."""
    codes: dict[int, types.CodeType] = {}
    while held:
        value = held.pop(0)
        f = value.__func__ if isinstance(value, types.MethodType) else value
        code = _code_of(f) if isinstance(f, types.FunctionType) else None
        if not isinstance(f, types.FunctionType) or code is None or id(code) in codes:
            continue
        codes[id(code)] = code
        for cell in f.__closure__ or ():
            with contextlib.suppress(ValueError):  # nothing is in it yet
                held.append(cell.cell_contents)
    return list(codes.values())


def _keys_of(t: Tool) -> set[int]:
    codes = _codes_of(t.fn) if isinstance(t, FunctionTool) else []
    return {id(t), *map(id, codes)}


def _first_argument(frame: types.FrameType) -> object:
    """``self`` in a method."""
    code = frame.f_code
    return frame.f_locals.get(code.co_varnames[0]) if code.co_argcount else None


def cut_off(t: Tool, kind: ToolErrorKind, message: str) -> ToolFailure:
    """The failure for a call that was stopped before it returned. A read-only call can just
    be made again. A side-effecting one may still take effect (Python cannot stop a thread,
    and a request cannot be unsent), so its outcome is unknown: OutcomeUnknown, with a note
    not to repeat it.

    A Tool subclass that stops a call itself (an MCP client giving up on a server) raises
    this, so that its calls follow the same rule as every other tool's.
    """
    if t.side_effect:
        return OutcomeUnknown(f"{message} {_MAY_HAVE_HAPPENED}", kind=kind)
    return ToolFailure(kind, message)


_cut_off = cut_off  # its earlier, private name


class _Escaped(Exception):
    """A SystemExit, KeyboardInterrupt, GeneratorExit or StopIteration from a tool's own
    code, carried as an ordinary exception. It is reported as the original:
    ``Error (exception): SystemExit: 2``."""

    def __init__(self, original: BaseException) -> None:
        super().__init__(_safe_str(original))
        self.original = original


def _guarded(call: Callable[[], Any]) -> Any:
    """``call()`` on a tool thread. Signals reach only the main thread, so a SystemExit,
    KeyboardInterrupt, GeneratorExit or StopIteration here comes from the tool's own code
    (argparse exits on a bad flag). Each becomes an ordinary exception: on the event loop,
    the first two would stop the loop, and a StopIteration cannot be put in an asyncio
    future at all (the call would hang until its timeout)."""
    try:
        return call()
    except (SystemExit, KeyboardInterrupt, GeneratorExit, StopIteration) as exc:
        raise _Escaped(exc) from exc


def _failure_text(tool_name: str, failure: ToolFailure, keep: int) -> tuple[str, ToolErrorKind]:
    """A ToolFailure as the text and kind of a result, without its secrets. A kind the log does
    not accept is reported as ``exception``, and the text keeps the kind the tool meant.

    ``keep``: the characters its result is cut to later. The secrets go first, since a cut can
    leave the start of one that no rule recognises, so at least that much is searched."""
    searched = max(_REDACTED_FAILURE_CHARS, keep + LONGEST_SECRET)
    message = redact_start(_safe_str(failure), searched)
    kind = _ERROR_KINDS.get(failure.kind) if isinstance(failure.kind, str) else None
    if kind is not None:
        return f"Error ({kind}): {message}", kind
    meant = redact_start(_safe_str(failure.kind), searched)  # any text the tool put there
    logger.warning(
        "tool %r raised ToolFailure with kind %r, so it is reported as 'exception'. "
        "Use one of: %s.",
        tool_name,
        meant,
        ", ".join(_ERROR_KINDS),
    )
    return f"Error (exception): {meant}: {message}", "exception"


def _exception_text(exc: BaseException) -> str:
    """``Type: message`` for the model, the log and a verdict: the message without its secrets
    (``meshloop._redact``), cut to 2,000 characters. The secrets go before the cut, which
    could otherwise leave the start of one that no rule recognises any more."""
    if isinstance(exc, _Escaped):
        exc = exc.original
    detail = clean_text(redact_start(_safe_str(exc), _REDACTED_CHARS))[:_ERROR_DETAIL_CHARS]
    return f"{type(exc).__name__}: {detail}"


def _log_failure(
    level: int,
    message: str,
    *args: object,
    exc: BaseException,
    log: logging.Logger = logger,
) -> None:
    """Log the failure of code meshloop calls (a tool, a verifier) at ``level``: ``message``
    with ``args``, its last ``%s`` filled with the exception as ``Type: text``, redacted, and
    no traceback. An error often quotes a URL with its key (httpx's ``raise_for_status``
    does), and Python prints WARNING to stderr even when nothing set logging up, so the raw
    text or a traceback that quotes it would leak the key (T-3, SEC-2). The traceback, as
    redacted, goes out at DEBUG only, for whoever turns that on (owner decision, default
    taken 2026-12-26)."""
    log.log(level, message, *args, _exception_text(exc))
    if log.isEnabledFor(logging.DEBUG):
        trace = "".join(traceback.format_exception(exc))
        log.debug("the traceback of that failure:\n%s", redact(trace))


# What agent.py calls to redact an error's text before it is stored and sent.
_redact_urls = redact


def _sentence(text: str) -> str:
    """``text`` ending in a full stop, for a message that goes on after it."""
    text = text.rstrip().removesuffix(":").rstrip()
    return text if text.endswith((".", "!", "?")) else f"{text}."


def _safe_str(value: object) -> str:
    """``str(value)``, else ``repr(value)``, else a fixed text: this never raises. Some
    objects' ``__str__`` reads attributes that only some code paths set."""
    renderers: tuple[Callable[[object], str], ...] = (str, repr)
    for render in renderers:
        with contextlib.suppress(Exception):
            return render(value)
    return f"<unprintable {type(value).__name__} object>"


# ---- The tools' threads --------------------------------------------------------------------

_TOOL_THREADS = 64  # threads for calls within their deadline: sync tools mostly wait on I/O
_TOOL_THREADS_LIMIT = 256  # threads in all, counting those that run calls past their deadline
_IDLE_S = 60.0  # a thread with nothing to do for this long ends


class _Job:
    """One call on a tool thread: the function, and the future its caller waits on."""

    __slots__ = ("call", "finished", "future", "late", "pool", "starts_the_call")

    def __init__(self, pool: _ToolThreads, call: Callable[[], Any]) -> None:
        self.pool = pool
        self.call: Callable[[], Any] | None = call
        self.future: Future[Any] = Future()
        self.late = False  # its deadline passed while it ran
        self.finished = False
        # It runs all of the call's own code: if it never starts, nothing of the call ran.
        self.starts_the_call = False

    def run(self) -> None:
        call, self.call = self.call, None
        if call is None or not self.future.set_running_or_notify_cancel():
            return  # cancelled before it started
        try:
            result = call()
        except BaseException as exc:  # the caller gets it, as from any executor
            self.future.set_exception(exc)
        else:
            self.future.set_result(result)


class _ToolThreads:
    """The threads that run sync tools: one pool per process, created on first use.

    It is not asyncio's default pool, for two reasons. ``asyncio.run()`` waits for the
    default pool's threads when it closes the loop (for up to 300 s, and without limit on
    Python 3.11), and the journal's file writes run there too. A sync tool that hangs would
    hold up both.

    Up to ``size`` threads run calls within their deadline. A call that passes its deadline
    keeps its thread (Python cannot stop a thread) but stops counting against ``size``, so
    hung calls cannot take every thread from the calls behind them; ``limit`` bounds the
    threads in all. A thread idle for a minute ends. The threads are daemons: when the
    interpreter exits, it waits for the calls still running (as for the default pool), and
    the calls that never started are dropped.
    """

    def __init__(self, size: int, limit: int) -> None:
        self.size, self.limit = size, limit
        self._lock = threading.Lock()
        self._has_work = threading.Condition(self._lock)
        self._quiet = threading.Condition(self._lock)
        self._queue: collections.deque[_Job] = collections.deque()
        self._threads = 0  # alive
        self._idle = 0  # waiting for a job
        self._busy = 0  # running a job
        self._late = 0  # running a job whose deadline passed
        self._names = itertools.count(1)

    def submit(self, call: Callable[[], Any]) -> _Job:
        job = _Job(self, call)
        with self._lock:
            self._queue.append(job)
            if self._idle >= len(self._queue):
                self._has_work.notify()
            else:
                self._grow()
        return job

    def late(self, job: _Job) -> int:
        """Count a running job as past its deadline, which may free room for a new thread.
        Returns how many running jobs are past their deadline."""
        with self._lock:
            if not (job.late or job.finished):
                job.late = True
                self._late += 1
                if self._idle < len(self._queue):
                    self._grow()
            return self._late

    def discard(self, job: _Job) -> None:
        """Forget a job that was cancelled before it started."""
        with self._lock, contextlib.suppress(ValueError):
            self._queue.remove(job)

    def load(self) -> tuple[int, int]:
        """The threads alive, and how many run jobs past their deadline."""
        with self._lock:
            return self._threads, self._late

    def wait_for_running(self) -> None:
        """At exit: drop the jobs that never started, and wait for the running ones."""
        with self._lock:
            for job in self._queue:
                job.future.cancel()
            self._queue.clear()
            while self._busy:
                self._quiet.wait()

    def _grow(self) -> None:
        """Start a thread, if there is room. Called with the lock held."""
        if self._threads - self._late >= self.size or self._threads >= self.limit:
            return
        thread = threading.Thread(
            target=self._work, name=f"meshloop-tool-{next(self._names)}", daemon=True
        )
        self._threads += 1
        try:
            thread.start()
        except RuntimeError:  # no more threads: a system limit, or the interpreter is exiting
            self._threads -= 1

    def _work(self) -> None:
        while True:
            with self._lock:
                while not self._queue:
                    self._idle += 1
                    woken = self._has_work.wait(_IDLE_S)
                    self._idle -= 1
                    if not woken and not self._queue:
                        self._threads -= 1
                        return
                job = self._queue.popleft()
                self._busy += 1
            job.run()
            with self._lock:
                job.finished = True
                self._busy -= 1
                if job.late:
                    self._late -= 1
                if not self._busy:
                    self._quiet.notify_all()


_tool_pool: _ToolThreads | None = None
_tool_pool_lock = threading.Lock()


def _tool_threads() -> _ToolThreads:
    """The pool that runs sync tools, created on first use."""
    global _tool_pool
    with _tool_pool_lock:
        if _tool_pool is None:
            _tool_pool = _ToolThreads(_TOOL_THREADS, _TOOL_THREADS_LIMIT)
        return _tool_pool


@atexit.register
def _wait_for_tool_threads() -> None:
    """A sync tool that passed its timeout still runs to its end before the process exits,
    as it did on a ThreadPoolExecutor: its side effect is not cut off halfway."""
    pool = _tool_pool
    if pool is not None:
        pool.wait_for_running()


async def _in_tool_thread(call: Callable[[], Any]) -> Any:
    """``call()`` on the tools' pool, with the caller's context variables, as
    ``asyncio.to_thread`` does on the default pool. The current attempt keeps the job while
    the call waits for it, so the deadline can tell whether its thread ever started, has
    finished, or runs on."""
    loop = asyncio.get_running_loop()
    job = _tool_threads().submit(functools.partial(contextvars.copy_context().run, _guarded, call))
    attempt = _attempt.get()
    if attempt is not None:
        # Only the first job of a call can be the whole call; a later one (draining a
        # generator) runs after code of the call already did.
        job.starts_the_call, attempt.unstarted = attempt.unstarted, False
        attempt.job = job
    result = await asyncio.wrap_future(job.future, loop=loop)
    if attempt is not None and attempt.job is job:
        attempt.job = None  # a deadline from here on is not this thread's
    return result


def _stop_waiting(attempt: _Attempt, why: str) -> None:
    """The call stops waiting for its thread. A job that never started never will. One that
    runs on is counted as past its deadline, and a side effect's attempt is recorded in the
    in-flight registry until its thread ends, with the outcome it would have had on time."""
    job = attempt.job
    if job is None:
        return
    if job.future.cancel():
        job.pool.discard(job)
        return
    if job.future.done():
        return
    t, ctx = attempt.tool, attempt.ctx
    late = job.pool.late(job)
    logger.warning(
        "tool %r (run %s, call %s) stopped waiting for its thread (%s), but the thread runs on: "
        "Python cannot stop a thread. Tool threads running calls past their deadline: %d.",
        t.name,
        ctx.run_id,
        ctx.call_id,
        why,
        late,
    )
    if t.side_effect:
        entry = _track(ctx.idempotency_key, ctx.call_id, t.name)
        job.future.add_done_callback(functools.partial(_settle_late, entry, attempt))


def _settle_late(entry: InFlight, attempt: _Attempt, future: Future[Any]) -> None:
    """On the tool thread, when an attempt that was left running ends: settle its record
    with the outcome the call would have had on time."""
    t, ctx = attempt.tool, attempt.ctx
    try:
        outcome = _late_outcome(attempt, future)  # what it cost, the run hears by itself
    except Exception as exc:  # not expected: still settle, or the record would never end
        outcome = ToolOutcome(
            output=f"Error (exception): {_UNRECORDABLE}: {_exception_text(exc)}",
            error="exception",
            duration_ms=(time.perf_counter() - attempt.start) * 1000,
            unknown=True,
        )
    logger.warning(
        "tool %r (run %s, call %s) ended %.3f s after it started, past its deadline: %s",
        t.name,
        ctx.run_id,
        ctx.call_id,
        outcome.duration_ms / 1000,
        "outcome unknown" if outcome.unknown else outcome.error or "it succeeded",
    )
    entry._settle(outcome)


def _late_outcome(attempt: _Attempt, future: Future[Any]) -> ToolOutcome:
    """The outcome of an attempt whose thread ended after its deadline: the same text, cap
    and cleaning as ``Toolbox.run`` gives a call that ends on time."""
    t = attempt.tool
    error = future.exception()
    if error is None:
        result = future.result()
        if isinstance(result, str):
            return _outcome(t, result, None, False, attempt.start)
        if inspect.iscoroutine(result):
            result.close()  # nobody is left to run it
        failure = cut_off(t, "timeout", "the tool returned an awaitable after its deadline.")
        output, kind = _failure_text(t.name, failure, t.max_output_chars)
        return _outcome(t, output, kind, True, attempt.start)
    if not isinstance(error, Exception):  # a BaseException the thread guard lets through
        output = f"Error (exception): {_exception_text(error)}"
        return _outcome(t, output, "exception", True, attempt.start)
    output, kind, unknown = _failed(t.name, t, _on_time(t, error), attempt.ctx)
    return _outcome(t, output, kind, unknown, attempt.start)


# ---- Attempts that outlived their deadline (ADR 0007) -------------------------------------
#
# Python cannot stop a thread, so a side-effecting sync tool that passes its timeout keeps
# running. While it runs, the agent must not start the same call again, nor accept a
# person's report of what it did. The tools record each such attempt here, by the call's
# idempotency key (unique per run and call, but shared by the copies of an idempotent call in
# one reply: the agent checks ``InFlight.call_id``), and the agent asks ``in_flight`` before it
# retries a call that was cut off or accepts an outcome report. The record is per process:
# no other process can see these threads, and none drives the run while this one holds it.


class InFlight:
    """A side-effecting sync call whose deadline passed while its thread kept running."""

    def __init__(self, idempotency_key: str, call_id: str, name: str) -> None:
        self.idempotency_key = idempotency_key
        self.call_id = call_id
        self.name = name
        self._outcome: Future[ToolOutcome] = Future()
        self._outcome.set_running_or_notify_cancel()  # so no waiter can cancel it

    def done(self) -> bool:
        """True once the thread has finished."""
        return self._outcome.done()

    async def wait(self, timeout_s: float) -> ToolOutcome | None:
        """How the call ended, once its thread finishes: the outcome it would have had had
        it been on time. None while it is still running after ``timeout_s`` (0: do not
        wait)."""
        if not self._outcome.done():
            try:
                await asyncio.wait_for(asyncio.wrap_future(self._outcome), timeout_s)
            except TimeoutError:
                return None
        return self._outcome.result()

    def forget(self) -> None:
        """Drop this record once the call's outcome is in the log."""
        with _in_flight_lock:
            if _in_flight.get(self.idempotency_key) is self:
                del _in_flight[self.idempotency_key]

    def _settle(self, outcome: ToolOutcome) -> None:
        """Record how the thread ended. Called once, from any thread."""
        self._outcome.set_result(outcome)


_in_flight: dict[str, InFlight] = {}  # insertion order: oldest first
_in_flight_lock = threading.Lock()
_MAX_SETTLED = 1024  # finished records kept for an agent that has not asked yet


def in_flight(idempotency_key: str) -> InFlight | None:
    """The attempt of the call with this key that passed its deadline in this process and
    has not been forgotten: still running (``done()`` is False), or finished with an
    outcome the log does not have yet. None when there is none."""
    with _in_flight_lock:
        return _in_flight.get(idempotency_key)


def _track(idempotency_key: str, call_id: str, name: str) -> InFlight:
    """Record an attempt whose deadline passed while its thread runs on. The caller settles
    it (``_settle``) when the thread ends. Old finished records are dropped beyond
    ``_MAX_SETTLED``; running ones never are."""
    entry = InFlight(idempotency_key, call_id, name)
    with _in_flight_lock:
        _in_flight[idempotency_key] = entry
        settled = [key for key, other in _in_flight.items() if other.done()]
        for key in settled[: max(0, len(settled) - _MAX_SETTLED)]:
            del _in_flight[key]
    return entry


def _forget_threads_after_fork() -> None:
    """In a child made by ``os.fork()``: the parent's threads did not come along, so the
    child starts with no pool and no in-flight records, under new locks (a lock some
    parent thread held at the fork would stay held forever)."""
    global _tool_pool, _tool_pool_lock, _in_flight, _in_flight_lock
    _tool_pool = None
    _tool_pool_lock = threading.Lock()
    _in_flight = {}
    _in_flight_lock = threading.Lock()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_forget_threads_after_fork)


# ---- Results as text ------------------------------------------------------------------------


def to_text(value: Any) -> str:
    """A tool's return value as the text the model reads. A string passes through unchanged;
    anything else becomes JSON, or ``str(value)`` when it has no JSON form. Never raises."""
    if isinstance(value, str):
        return value
    try:
        return json.dumps(to_jsonable_python(value), ensure_ascii=False)
    except Exception:  # no JSON form, or nested too deeply for one
        return _safe_str(value)


def cap(text: str, limit: int) -> str:
    """Cut text to ``limit`` characters and say so, so the model knows it saw only part."""
    if len(text) <= limit:
        return text
    return text[:limit] + f"\n[truncated: showing {limit} of {len(text)} characters]"


# ---- Reading the arguments ------------------------------------------------------------------

_TOO_DEEP = "the arguments are nested too deeply to read. Send a flatter JSON object."


def _json_object(arguments: str) -> dict[str, Any]:
    text = arguments.strip() or "{}"
    try:
        data = json.loads(
            text,
            object_pairs_hook=_object_once,
            parse_constant=_not_a_number,
            parse_float=_finite_float,
            parse_int=_float_sized_int,
        )
    except json.JSONDecodeError as exc:
        raise ToolFailure(
            "bad_arguments",
            f"the arguments are not valid JSON ({exc.msg} at position {exc.pos}). "
            "Send one JSON object that matches the tool's schema.",
        ) from None
    except ValueError:  # Python refuses to read an integer with too many digits
        raise ToolFailure(
            "bad_arguments",
            f"the arguments hold a number with more than {sys.get_int_max_str_digits()} "
            "digits, which cannot be read. Send a number that long as a string.",
        ) from None
    except RecursionError:
        raise ToolFailure("bad_arguments", _TOO_DEEP) from None
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ToolFailure(
            "bad_arguments", 'the arguments must be a JSON object, like {"name": ...}.'
        )
    return data


def _object_once(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    """One JSON object of the arguments. A key given twice is refused: json.loads would keep
    the last value without a word, though the model may have meant the first."""
    obj: dict[str, Any] = {}
    for key, value in pairs:
        if key in obj:
            raise ToolFailure(
                "bad_arguments",
                f"the arguments give the key {key!r} twice in one object. Send each key once.",
            )
        obj[key] = value
    return obj


def _not_a_number(name: str) -> Any:
    """Python's json reads NaN and Infinity, which JSON does not have: a NaN passes every
    range check a tool makes (``nan > limit`` is False)."""
    raise ToolFailure(
        "bad_arguments", f"the arguments hold {name}, which is not a JSON number. Send a number."
    )


def _finite_float(text: str) -> float:
    """A JSON number as a float, refused when it is too large for one (``1e999`` would be
    read as infinity)."""
    value = float(text)
    if not math.isfinite(value):
        raise _too_large(text)
    return value


def _float_sized_int(text: str) -> int:
    """A JSON integer, refused when no float can hold it: a float field of a nested model
    (whose own config allows infinity, pydantic's default) would read it as infinity, as
    it would ``1e999``. JSON numbers that large do not survive most JSON readers anyway
    (RFC 8259, section 6). One with too many digits for Python is refused by the caller."""
    value = int(text)
    if abs(value) > sys.float_info.max:
        raise _too_large(text)
    return value


def _too_large(text: str) -> ToolFailure:
    shown = text if len(text) <= 40 else f"{text[:37]}... ({len(text)} characters)"
    return ToolFailure(
        "bad_arguments",
        f"the arguments hold the number {shown}, which is too large to read. Send a smaller "
        "number, or send it as a string.",
    )


def _explain(exc: ValidationError) -> str:
    problems = []
    for err in exc.errors()[:5]:
        where = ".".join(str(part) for part in err["loc"]) or "arguments"
        problems.append(f"{where}: {err['msg']}")
    more = f" (and {exc.error_count() - 5} more)" if exc.error_count() > 5 else ""
    return "; ".join(problems) + more + ". Fix the arguments and call the tool again."


# ---- Building the schema ------------------------------------------------------------------


def _default_name(fn: Callable[..., Any]) -> str:
    """The function's ``__name__``. A partial or a callable object has none, so it needs name=."""
    name = getattr(fn, "__name__", None)
    if not isinstance(name, str):
        raise ConfigError(
            f"{type(fn).__name__} objects have no __name__ to name the tool after. Pass name=..."
        )
    return name


def _unwrapped(fn: Callable[..., Any]) -> Callable[..., Any]:
    """``fn`` without its ``functools.partial`` layers, and the function inside a
    FunctionTool."""
    while True:
        if isinstance(fn, functools.partial):
            fn = fn.func
        elif isinstance(fn, FunctionTool):
            fn = fn.fn
        else:
            return fn


def _hint_source(fn: Callable[..., Any]) -> Callable[..., Any]:
    """The function whose annotations describe ``fn``'s parameters."""
    fn = _unwrapped(fn)
    if inspect.isroutine(fn) or inspect.isclass(fn):
        return fn
    return type(fn).__call__  # a callable object: its __call__ carries the hints


def _docstring(fn: Callable[..., Any]) -> str | None:
    """The docstring that describes ``fn``: its own, never one inherited from a builtin. A
    partial uses its function's (``partial``'s own text says how partials work). A callable
    object uses its ``__call__``'s, else its class's, never ``type.__call__``'s "Call self as
    a function."."""
    source = _unwrapped(fn)
    if inspect.isclass(source):
        doc = source.__doc__  # its own: a class without one has None, not its base's text
    elif inspect.isroutine(source):
        return inspect.getdoc(source)
    else:
        call = type(source).__call__  # a builtin's slot wrapper has the "Call self" text
        doc = call.__doc__ if inspect.isfunction(call) else None
        if not isinstance(doc, str) or not doc.strip():
            doc = type(source).__doc__
    return inspect.cleandoc(doc) if isinstance(doc, str) else None


def _arguments_model(
    fn: Callable[..., Any], tool_name: str, param_docs: dict[str, str]
) -> tuple[type[BaseModel], dict[str, Any], str | None, dict[str, str]]:
    """The model that checks the arguments, its JSON schema, the ToolContext parameter, and
    the parameter behind each field whose name differs from it."""
    signature, hints = _signature_and_hints(fn, tool_name)
    pinned = _bound_keywords(fn)
    fields: dict[str, Any] = {}
    written: dict[str, tuple[str, Any]] = {}  # field -> its parameter and hint, as written
    ctx_param: str | None = None
    for pname, param in signature.parameters.items():
        if pname in pinned:
            continue  # fixed by functools.partial: the model can neither see nor override it
        _check_kind(tool_name, pname, param)
        hint = hints.get(pname, inspect.Parameter.empty)
        if _is_context(tool_name, pname, hint):
            if ctx_param is not None:
                raise ConfigError(
                    f"tool {tool_name!r} has two ToolContext parameters, {ctx_param!r} and "
                    f"{pname!r}. Keep one: the agent passes one context per call."
                )
            ctx_param = pname
        elif pname.startswith("_"):
            _check_private(tool_name, pname, param)
        else:
            field = _field_name(pname, signature.parameters)
            fields[field] = _field(
                tool_name, pname, param, hint, param_docs.get(pname), field != pname
            )
            written[field] = (pname, hint)
    model, schema = _build_model(tool_name, fields, written)
    _warn_about_lenient_models(tool_name, written.values())
    names = {field: pname for field, (pname, _) in written.items() if field != pname}
    return model, schema, ctx_param, names


def _field_name(pname: str, taken: typing.Container[str]) -> str:
    """The name of a parameter's field in the arguments model. A name pydantic keeps for
    itself (``model_config``, ``model_dump``, ``json``, ``schema``...) would break the model
    or vanish from the schema, so its field gets another name, with the parameter's own as
    its alias: the model still sees and sends ``pname``."""
    name = pname
    while hasattr(BaseModel, name) or (name != pname and name in taken):
        name += "_"
    return name


def _signature_and_hints(
    fn: Callable[..., Any], tool_name: str
) -> tuple[inspect.Signature, dict[str, Any]]:
    try:
        signature = inspect.signature(fn)  # handles partials and callable objects
        hints = typing.get_type_hints(_hint_source(fn), include_extras=True)
    except Exception as exc:  # an undefined name in a hint, a string hint that is not Python
        raise ConfigError(f"tool {tool_name!r}: cannot read its signature: {exc}") from None
    return signature, hints


def _bound_keywords(fn: Callable[..., Any]) -> set[str]:
    """The keywords ``functools.partial`` fixed, at every level of nesting."""
    names: set[str] = set()
    while isinstance(fn, functools.partial):
        names.update(fn.keywords)
        fn = fn.func
    return names


def _check_kind(tool_name: str, pname: str, param: inspect.Parameter) -> None:
    if param.kind in (param.VAR_POSITIONAL, param.VAR_KEYWORD, param.POSITIONAL_ONLY):
        raise ConfigError(
            f"tool {tool_name!r}: parameter {pname!r} must be an ordinary named parameter "
            "(no *args, **kwargs or positional-only), because the model passes arguments by name"
        )


def _is_context(tool_name: str, pname: str, hint: Any) -> bool:
    """Whether a parameter asks for the ToolContext: ``ToolContext``, ``ToolContext | None``
    or ``Optional[ToolContext]``, also inside ``Annotated``. ToolContext anywhere else in a
    hint is a ConfigError: the agent could not fill it in, and the model must never send one."""
    members = _union_members(_without_annotated(hint))
    if any(m is ToolContext for m in members):
        if all(m is ToolContext or m is type(None) for m in members):
            return True
        raise ConfigError(
            f"tool {tool_name!r}: parameter {pname!r} is {hint!r}. The agent fills in a "
            "ToolContext parameter itself, so annotate it ToolContext or ToolContext | None."
        )
    if _mentions_context(hint):
        raise ConfigError(
            f"tool {tool_name!r}: parameter {pname!r} has ToolContext inside its type "
            f"({hint!r}). The agent fills in only a parameter annotated ToolContext or "
            "ToolContext | None, and the model must never send a context of its own."
        )
    return False


def _without_annotated(hint: Any) -> Any:
    """``Annotated[T, ...]`` as ``T``; any other hint as it is."""
    return typing.get_args(hint)[0] if typing.get_origin(hint) is Annotated else hint


def _union_members(hint: Any) -> tuple[Any, ...]:
    """The members of a union, each without ``Annotated``; any other hint alone."""
    if typing.get_origin(hint) in (typing.Union, types.UnionType):
        return tuple(_without_annotated(m) for m in typing.get_args(hint))
    return (hint,)


def _mentions_context(hint: Any) -> bool:
    """Whether ToolContext appears anywhere inside a hint, as in ``list[ToolContext]``."""
    return hint is ToolContext or any(_mentions_context(arg) for arg in typing.get_args(hint))


def _check_private(tool_name: str, pname: str, param: inspect.Parameter) -> None:
    """A name that starts with '_' is private: it stays out of the schema (pydantic treats
    such names as private too), so only its default can ever fill it in."""
    if param.default is inspect.Parameter.empty:
        raise ConfigError(
            f"tool {tool_name!r}: parameter {pname!r} starts with '_', so it is private: it is "
            "not in the schema and the model cannot send it. It has no default, so no call "
            "could fill it in. Give it a default, or remove the '_' from its name."
        )


def _field(
    tool_name: str,
    pname: str,
    param: inspect.Parameter,
    hint: Any,
    description: str | None,
    aliased: bool,
) -> tuple[Any, Any]:
    """One pydantic field definition: the type, and the default (with a description, and
    the parameter's name as the alias of a field renamed by ``_field_name``).

    A default that is a ``Field()`` of its own keeps its default and constraints: the
    description and alias go in the type, and pydantic merges the two, the parameter's own
    ``Field()`` last. Wrapped in a second ``Field()`` instead, the first would become the
    default value itself, and its constraints would be lost."""
    if hint is inspect.Parameter.empty:
        raise ConfigError(
            f"tool {tool_name!r}: parameter {pname!r} needs a type hint, "
            "so the schema can tell the model what to send"
        )
    default = ... if param.default is inspect.Parameter.empty else param.default
    extras: dict[str, Any] = {}
    if description:
        extras["description"] = description
    if aliased:
        extras["alias"] = pname
    hint = _refuse_bools(hint)
    if not extras:
        return hint, default
    if isinstance(default, FieldInfo):
        return _ANNOTATED[hint, Field(**extras)], default
    return hint, Field(default, **extras)


class _NoBool(BeforeValidator):
    """The validator that refuses a JSON boolean where a number is due. It has a class of
    its own because pydantic 2.7 keeps one validator per class when it merges a parameter's
    ``Field()`` with its description: a plain BeforeValidator here would replace one that
    the tool's author wrote."""


def _no_bool(message: str) -> _NoBool:
    def refuse(value: Any) -> Any:
        if isinstance(value, bool):
            raise PydanticCustomError("bool_is_not_a_number", message)
        return value

    return _NoBool(refuse)


_NO_BOOL_INT = _no_bool("Input should be a valid integer, not true or false")
_NO_BOOL_NUMBER = _no_bool("Input should be a valid number, not true or false")
_NUMBERS = (int, float, decimal.Decimal)
# Subscripted at run time with hints built by code, which static checkers do not follow.
_ANNOTATED: Any = Annotated
_UNION: Any = typing.Union


def _refuse_bools(hint: Any) -> Any:
    """``hint``, refusing true and false wherever it takes a number. pydantic's lax mode
    reads true as 1, but the schema the model was shown says integer or number, and JSON's
    true is neither: a model that mixed up a flag and a count gets an error, not a wrong
    value. Strings such as "3" still become numbers.

    A hint that takes only numbers (an int, float or Decimal, under ``Annotated`` or in a
    union with None) gets the validator last, around the whole hint. pydantic applies
    ``Annotated`` metadata in order, and a constraint placed after a validator
    (``Field(ge=1)``, ``Strict()``) cannot reach the number inside it: it would vanish from
    the schema the model sees, turn into a key that is not JSON Schema, or fail to build. A
    union that takes other things too gets the validator on each member that is a number."""
    kinds = _number_kinds(hint)
    if kinds:  # Annotated[Annotated[T, *metadata], v] is Annotated[T, *metadata, v]
        return _ANNOTATED[hint, _NO_BOOL_INT if kinds == {int} else _NO_BOOL_NUMBER]
    origin = typing.get_origin(hint)
    if origin is Annotated:  # over a union that takes more than numbers
        inner, *metadata = typing.get_args(hint)
        refused = _refuse_bools(inner)
        return hint if refused is inner else _ANNOTATED[(refused, *metadata)]
    if origin in (typing.Union, types.UnionType):
        members = typing.get_args(hint)
        refused_members = tuple(_refuse_bools(member) for member in members)
        return hint if refused_members == members else _UNION[refused_members]
    return hint


def _number_kinds(hint: Any) -> set[Any]:
    """The number types (int, float, Decimal) of a hint that takes nothing but numbers and
    None, under ``Annotated`` and through unions. Empty for any other hint."""
    hint = _without_annotated(hint)
    for kind in _NUMBERS:
        if hint is kind:
            return {kind}
    if typing.get_origin(hint) not in (typing.Union, types.UnionType):
        return set()
    kinds: set[Any] = set()
    for member in typing.get_args(hint):
        if member is type(None):
            continue
        member_kinds = _number_kinds(member)
        if not member_kinds:
            return set()
        kinds |= member_kinds
    return kinds


def _build_model(
    tool_name: str, fields: dict[str, Any], written: dict[str, tuple[str, Any]]
) -> tuple[type[BaseModel], dict[str, Any]]:
    """The arguments model and its JSON schema. A type pydantic cannot describe is a
    ConfigError, so one ``except ConfigError`` catches every set-up mistake."""
    try:
        return _model_and_schema(f"{tool_name}_arguments", fields)
    except Exception as exc:
        raise _schema_error(tool_name, fields, written, exc) from exc


# The arguments model's config. extra="forbid": a misspelt argument is an error, not
# silently dropped. allow_inf_nan=False: a float argument of "nan" or "-inf" is refused.
# protected_namespaces=(): a parameter such as model_name is fine (pydantic's own names are
# renamed by _field_name).
_ARGUMENTS_CONFIG = ConfigDict(extra="forbid", allow_inf_nan=False, protected_namespaces=())


def _model_and_schema(name: str, fields: dict[str, Any]) -> tuple[type[BaseModel], dict[str, Any]]:
    model = create_model(name, __config__=_ARGUMENTS_CONFIG, **fields)
    return model, _clean_schema(model.model_json_schema())


def _schema_error(
    tool_name: str, fields: dict[str, Any], written: dict[str, tuple[str, Any]], exc: Exception
) -> ConfigError:
    """The ConfigError for a schema pydantic could not build. It names the parameter at
    fault, found by building each field alone, and says why: a type the model cannot send
    as JSON, or pydantic's own reason."""
    for field, spec in fields.items():
        try:
            _model_and_schema("probe", {field: spec})
        except Exception as error:
            pname, hint = written[field]
            type_name = hint.__name__ if isinstance(hint, type) else repr(hint)
            if isinstance(error, (PydanticSchemaGenerationError, PydanticInvalidForJsonSchema)):
                return ConfigError(
                    f"tool {tool_name!r}: parameter {pname!r} has type {type_name}, which the "
                    "model cannot send as JSON. Use a JSON type (str, int, float, bool, a list, "
                    "a dict or a pydantic model), or bind the value yourself with "
                    f"functools.partial(fn, {pname}=...): a bound keyword is hidden from the "
                    "model."
                )
            return ConfigError(
                f"tool {tool_name!r}: parameter {pname!r} (type {type_name}) cannot be "
                f"checked: pydantic could not build its schema: {_first_line(error)}"
            )
    return ConfigError(
        f"tool {tool_name!r}: pydantic could not build the schema of its parameters: "
        f"{_first_line(exc)}"
    )


def _first_line(exc: BaseException) -> str:
    return (_safe_str(exc).strip().splitlines() or [type(exc).__name__])[0]


_warned_models: weakref.WeakSet[type[BaseModel]] = weakref.WeakSet()


def _warn_about_lenient_models(tool_name: str, params: Iterable[tuple[str, Any]]) -> None:
    """Warn, once per model, about a nested pydantic model that leaves ``extra`` unset. The
    arguments model refuses an unknown field, but such a nested model drops one without a
    word: a misspelt optional field quietly takes its default."""
    seen: set[type[BaseModel]] = set()
    for pname, hint in params:
        for model in _lenient_models(hint, seen):
            if model in _warned_models:
                continue
            _warned_models.add(model)
            logger.warning(
                "tool %r: parameter %r uses %s, which leaves model_config's extra unset, so "
                "a field the model misspells is dropped without an error. Set "
                "model_config = ConfigDict(extra='forbid') on %s (or extra='ignore', to keep "
                "this and silence the warning).",
                tool_name,
                pname,
                model.__name__,
                model.__name__,
            )


def _lenient_models(hint: Any, seen: set[type[BaseModel]]) -> Iterator[type[BaseModel]]:
    """The pydantic models in a hint, at any depth, that leave ``extra`` at its default."""
    hint = _without_annotated(hint)
    if isinstance(hint, type) and issubclass(hint, BaseModel):
        if hint in seen:
            return
        seen.add(hint)
        if "extra" not in hint.model_config:
            yield hint
        for info in hint.model_fields.values():
            yield from _lenient_models(info.annotation, seen)
        return
    for arg in typing.get_args(hint):
        yield from _lenient_models(arg, seen)


# Google-style section headers, as Sphinx's napoleon extension knows them. Each one ends the
# section before it. Only the parameter sections describe parameters.
_PARAMETER_SECTIONS = frozenset(
    {"Args", "Arguments", "Parameters", "Keyword Args", "Keyword Arguments", "Other Parameters"}
)
_SECTIONS = _PARAMETER_SECTIONS | {
    "Attention",
    "Attributes",
    "Caution",
    "Danger",
    "Error",
    "Example",
    "Examples",
    "Hint",
    "Important",
    "Methods",
    "Note",
    "Notes",
    "Raise",
    "Raises",
    "Receive",
    "Receives",
    "References",
    "Return",
    "Returns",
    "See Also",
    "Tip",
    "Todo",
    "Warn",
    "Warns",
    "Warning",
    "Warnings",
    "Yield",
    "Yields",
}
_PARAM_NAME = re.compile(r"(\w+)\s*")


def _parse_docstring(doc: str | None) -> tuple[str, dict[str, str]]:
    """The description (the text before the first section) and each parameter's text from
    the parameter sections (``Args:`` and the like)."""
    if not doc:
        return "", {}
    description, sections = _split_sections(doc.splitlines())
    params: dict[str, str] = {}
    for header, lines in sections:
        if header in _PARAMETER_SECTIONS:
            params.update(_parameter_entries(lines))
    return "\n".join(description).strip(), params


def _split_sections(lines: list[str]) -> tuple[list[str], list[tuple[str, list[str]]]]:
    """The lines before the first section header, then each section's header and lines. A
    header indented deeper than the section it is in (an ``Example:`` inside a parameter's
    text) is part of that text."""
    description: list[str] = []
    sections: list[tuple[str, list[str]]] = []
    body, header_indent = description, 0
    for line in lines:
        header = _section_header(line.strip())
        if header is not None and (not sections or _indent(line) <= header_indent):
            body, header_indent = [], _indent(line)
            sections.append((header, body))
        else:
            body.append(line)
    return description, sections


def _section_header(text: str) -> str | None:
    """The section a line opens (``"Keyword Args:"`` opens ``"Keyword Args"``), or None."""
    if not text.endswith(":"):
        return None
    name = text[:-1].rstrip()
    return name if name in _SECTIONS else None


def _parameter_entries(lines: list[str]) -> dict[str, str]:
    """The ``name (type): text`` entries of one parameter section. A deeper line continues
    the entry above it. A line indented less than the entries ends the section: it is a
    header this parser does not know, or prose."""
    params: dict[str, str] = {}
    current: str | None = None
    entry_indent: int | None = None
    for line in lines:
        text = line.strip()
        if not text:
            continue
        indent = _indent(line)
        if entry_indent is not None and indent < entry_indent:
            break
        entry = _param_entry(text)
        if entry is not None and (entry_indent is None or indent == entry_indent):
            current, entry_indent = entry[0], indent
            params[current] = entry[1]
        elif current is not None:
            params[current] = f"{params[current]} {text}".strip()
    return params


def _param_entry(text: str) -> tuple[str, str] | None:
    """``name: text`` or ``name (type): text`` as (name, text), or None. The type may hold
    nested parentheses, as in ``weights (dict(str, list(int))): ...``."""
    match = _PARAM_NAME.match(text)
    if match is None:
        return None
    rest = text[match.end() :]
    if rest.startswith("("):
        close = _closing_paren(rest)
        if close is None:
            return None
        rest = rest[close + 1 :].lstrip()
    if not rest.startswith(":"):
        return None
    return match.group(1), rest[1:].strip()


def _closing_paren(text: str) -> int | None:
    """The index of the ``)`` that closes the ``(`` at ``text[0]``, or None if none does."""
    depth = 0
    for index, char in enumerate(text):
        if char == "(":
            depth += 1
        elif char == ")":
            depth -= 1
            if depth == 0:
                return index
    return None


def _indent(line: str) -> int:
    return len(line) - len(line.lstrip())


def _clean_schema(schema: dict[str, Any]) -> dict[str, Any]:
    """Drop pydantic's auto-generated ``title`` keywords (tokens the model does not need),
    and give every array an ``items`` schema (see ``_plain_items``)."""

    def walk(node: Any) -> None:
        if isinstance(node, dict):
            node.pop("title", None)
            for key in ("properties", "$defs", "definitions", "patternProperties"):
                for child in (node.get(key) or {}).values():
                    walk(child)
            for key in ("items", "additionalProperties", "not", "contains"):
                walk(node.get(key))
            for key in ("anyOf", "oneOf", "allOf", "prefixItems"):
                for child in node.get(key) or ():
                    walk(child)
            _plain_items(node)  # after its children, so they are clean to compare
        elif isinstance(node, list):
            for child in node:
                walk(child)

    walk(schema)
    return schema


def _plain_items(node: dict[str, Any]) -> None:
    """Give an array schema an ``items`` schema if it has none. pydantic describes a
    fixed-length tuple with ``prefixItems`` alone, and OpenAI refuses an array without
    ``items`` ("array schema missing items"), so every request that offers the tool would
    fail. The positions' schemas become one ``items`` schema (``anyOf`` when they differ),
    ``minItems`` and ``maxItems`` stay, and pydantic still checks each position."""
    prefix = node.get("prefixItems")
    if isinstance(prefix, list) and "items" not in node:
        del node["prefixItems"]
        distinct: list[Any] = []
        for item in prefix:
            if item not in distinct:
                distinct.append(item)
        if len(distinct) == 1:
            node["items"] = distinct[0]
        else:
            node["items"] = {"anyOf": distinct} if distinct else {}
    kind = node.get("type")
    is_array = kind == "array" or (isinstance(kind, list) and "array" in kind)
    if is_array and "items" not in node and "prefixItems" not in node:
        node["items"] = {}  # tuple[()]: an empty array, whose items can be anything
