"""The caller's controls over a run, as functions the agent calls: what a person decided and what
the model reads of it, the time limit for hooks, which limits a caller may raise, and the message
that sends a wrongly shaped answer back.

Nothing here keeps state: what a run was told is in its log.
"""

from __future__ import annotations

import asyncio
import inspect
from collections.abc import Awaitable, Mapping
from typing import TypeVar

from pydantic import BaseModel, ValidationError
from pydantic_core import ErrorDetails

from .events import ApprovalDecided
from .prompt import property_names
from .state import LIMIT_BEHIND, RunState
from .types import Approve, Deny, RunLimits, StopReason, clean_text

T = TypeVar("T")

# How often a step that is at work looks whether ``cancel`` is set. Nobody waits for that event: a
# thread that set it would then have to wake this event loop, which it may not (asyncio's debug mode
# raises), and the caller could not wait for it in another loop. A look costs a few microseconds.
LOOK_FOR_CANCEL_S = 0.05

# What a person may answer when a call needs approval.
Decision = bool | Approve | Deny

DENIED = (
    "Error (denied): a person declined this call, so it did not run. "
    "Do not try it again; carry on without it or explain what you could not do."
)
DENIED_RETRY = (
    "Error (denied): a person declined this call as it is, so it did not run. "
    "Change it and call again: the changed call is decided on its own."
)
NOTE_JOIN = " The person said: "

# The result of a side effect whose real text a hook's bug kept back. The model must know that
# the call is done, or it would do it again; nothing of the text or of the hook's error is shown.
WITHHELD = (
    "The call finished without an error, so do not make it again. Its result cannot be shown: "
    "the check that every result goes through failed."
)
WITHHELD_ERROR = (
    "Error ({kind}): the call failed. What it said cannot be shown: the check that every result "
    "goes through failed."
)

# The same for a tool that stopped the run. A person reads it too, as ``result.error``.
STOP_WITHHELD = (
    "The tool {name} stopped the run. Its reason cannot be shown: the check that every result "
    "goes through failed."
)

# What is said of a rule whose own message may quote the value.
_OWN_RULE = "The value does not pass this field's own check"
# pydantic's errors whose message quotes the answer, or an exception that may.
_MAY_QUOTE = frozenset(
    {
        "value_error",
        "assertion_error",
        "union_tag_invalid",
        "get_attribute_error",
        "iteration_error",
        "mapping_type",
    }
)
_MAX_FEEDBACK_ERRORS = 10
_MAX_FEEDBACK_CHARS = 2_000


class HookTimeout(TimeoutError):
    """A hook or ``approve()`` that did not answer within ``hook_timeout_s``."""


async def until_set(cancel: asyncio.Event) -> None:
    """Until the caller's ``cancel`` comes, or whoever waits here is stopped."""
    while not cancel.is_set():  # noqa: ASYNC110 (why it only looks: LOOK_FOR_CANCEL_S)
        await asyncio.sleep(LOOK_FOR_CANCEL_S)


async def within(value: T | Awaitable[T], limit_s: float | None, what: str) -> T:
    """What a hook answered: ``value``, awaited for at most ``limit_s`` seconds. A hook that
    hangs would hold the run, and its lease, for ever. Only waiting can be cut: a hook that is
    not async has already run, on the event loop, by the time its value gets here."""
    if not inspect.isawaitable(value):
        return value
    clock = asyncio.timeout(limit_s)
    try:
        async with clock:
            return await value
    except TimeoutError as exc:
        if not clock.expired():
            raise  # the hook's own
        raise HookTimeout(f"{what} did not answer within hook_timeout_s={limit_s:g}") from exc


# ---- decisions ----------------------------------------------------------------------------


def decided(call_id: str, answer: object, asked: str) -> ApprovalDecided:
    """A person's (or a callback's) answer as the event that stores it. ``asked`` names where the
    answer came from. Anything but a real yes or no is refused, never read as one."""
    if isinstance(answer, bool):
        return ApprovalDecided(call_id=call_id, approved=answer)
    if isinstance(answer, Approve):
        return ApprovalDecided(call_id=call_id, approved=True, by=_clean(answer.by))
    if isinstance(answer, Deny):
        return ApprovalDecided(
            call_id=call_id,
            approved=False,
            note=_clean(answer.note),
            retry=answer.retry,
            by=_clean(answer.by),
        )
    raise TypeError(f"{asked} must be True, False, Approve(...) or Deny(...), not {answer!r}")


def _clean(text: str | None) -> str | None:
    return clean_text(text) if text is not None else None


def denied_text(decision: ApprovalDecided) -> str:
    """What the model reads as the result of a call a person declined."""
    text = DENIED_RETRY if decision.retry else DENIED
    return text if decision.note is None else f"{text}{NOTE_JOIN}{decision.note}"


def explained_by_a_person(state: RunState) -> frozenset[str]:
    """The calls whose result holds a person's own words. The taint gate wraps the results of
    tools in marks that tell the model to follow nothing inside them, and these are to be
    followed. Only decisions with a note or a retry: older logs have none, so a run that was
    in flight before they existed is still sent the bytes it was sent."""
    return frozenset(
        call_id for call_id, d in state.decided.items() if d.note is not None or d.retry
    )


# ---- raising a limit ----------------------------------------------------------------------


_WINDOW = LIMIT_BEHIND[StopReason.CONTEXT_FULL]


def raised_limits(
    asked: RunLimits, now: RunLimits, *, full: bool = False, compacts: bool = False
) -> RunLimits | None:
    """Which limits ``asked`` really raises over ``now``, the ones the run is under. None when
    it raises nothing new: the same raise sent twice is a harmless repeat. A limit left at None
    in ``asked`` stays as it is, so a missing number can never take a budget away.

    ``full``: the run ended with ``context_full``. What it lacked is room, which a larger number
    is only one way to make. So it takes a ``max_context_tokens`` when it had none (its server
    refused the request), and the one it has when the agent now ``compacts``."""
    named = {name: value for name, value in asked if value is not None}
    if not named:
        raise ValueError("raise_limits= names no limit: pass RunLimits(budget_usd=2.0), say")
    raises: dict[str, float] = {}
    for name, value in named.items():
        current = getattr(now, name)
        makes_room = full and name == _WINDOW
        if value == current and not (makes_room and compacts):
            continue
        if name not in LIMIT_BEHIND.values():
            raise ValueError(f"raise_limits= cannot change {name}, only {_raisable()}")
        if current is None and not makes_room:
            raise ValueError(f"raise_limits= sets {name}, but the run has no such limit")
        if current is not None and value < current:
            raise ValueError(
                f"raise_limits= sets {name} to {value}, which is under the {current} the run "
                "has: this can only raise a limit"
            )
        raises[name] = value
    return RunLimits.model_validate(raises) if raises else None


def _raisable() -> str:
    return ", ".join(LIMIT_BEHIND.values())


# ---- an answer of the wrong shape -----------------------------------------------------------


def feedback(output_type: type[BaseModel], answer: str) -> str | None:
    """The message that asks the model to fix an answer that does not match ``output_type``, or
    None when it matches. It names each field and the rule it broke, in words of the schema and of
    pydantic only, never the answer's: that may carry text from outside, and a user message is a
    place the model trusts. So the message of a validator of the developer's own, which can quote
    the value, is not sent either."""
    try:
        output_type.model_validate_json(answer)
    except ValidationError as exc:
        found = exc.errors(include_context=False, include_input=False)
    else:
        return None
    names = property_names(output_type.model_json_schema())
    lines = [f"- {_where(error, names)}: {_rule(error)}" for error in found[:_MAX_FEEDBACK_ERRORS]]
    if len(found) > len(lines):
        lines.append(f"- and {len(found) - len(lines)} more")
    problems = "\n".join(lines)
    if len(problems) > _MAX_FEEDBACK_CHARS:
        problems = problems[:_MAX_FEEDBACK_CHARS] + "..."
    return clean_text(
        f"Your answer does not match the required format ({output_type.__name__}):\n{problems}\n"
        "Answer again with the whole corrected JSON and nothing else."
    )


def _where(error: ErrorDetails, names: frozenset[str]) -> str:
    """The path to a wrong field. A name the schema does not declare may be a key of the answer,
    which is text like any other, so it is not repeated."""
    path = [str(p) if isinstance(p, int) or p in names else "*" for p in error["loc"]]
    if error["type"] == "extra_forbidden" and path[-1] == "*":
        path[-1] = "an unknown field"
    return ".".join(path) or "the whole answer"


def _rule(error: ErrorDetails) -> str:
    """The rule that was broken, in pydantic's own words. pydantic gives a ``url`` for its own
    errors and none for a ``PydanticCustomError``, whose message is a developer's."""
    return error["msg"] if "url" in error and error["type"] not in _MAY_QUOTE else _OWN_RULE


def as_decisions(answers: Mapping[str, Decision]) -> list[ApprovalDecided]:
    return [decided(call_id, a, f"approvals[{call_id!r}]") for call_id, a in answers.items()]
