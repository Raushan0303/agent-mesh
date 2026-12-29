"""Whether what failed was all that a tool can have done (T-22).

``_outcomes`` knows the errors that prove that a request did nothing: a 404, a refused connection,
a mail server that says no. The proof is about that one request. A tool that charges a card and
then gets a 404 from the CRM raises the same error, and the card is charged; the model, which reads
"404", charges it again. So such an error is a proof for the whole call only when nothing else in
the call can have acted. This module counts what can have acted (``_call_effects`` says what does):

* in each function of the tool's own that the error came through, everything before the statement
  that failed, that statement, and each ``except`` and ``finally`` around it. A loop counts twice,
  and of an ``if`` the branch that does the most;
* **nothing acted**: a proof. The first lookup of the tool found no customer;
* **one act, and the error is about it**: a proof. It carries a request that acts, such as a POST,
  or the act stands in the very statement that failed. A ``raise PaymentError(...) from exc`` is as
  good as the error behind it;
* **anything else is none**, and a person is asked: a second act, a lookup that failed after an act,
  an error that the tool made up itself after one, code that a library called back or may have
  repeated, and code whose source cannot be read.

A tool with one request keeps its ordinary errors. One that knows better than this raises
``NothingDone``, and ``verify=`` asks the outside system.
"""

from __future__ import annotations

import ast
import dataclasses
import logging
import types
from collections.abc import Iterable

from . import _outcomes
from ._call_effects import (
    CLIENTS,
    LOOKS,
    NOTHING,
    Done,
    Leads,
    Scope,
    either,
    filled,
)
from ._own_code import Definition, bindings, is_own, read_function

logger = logging.getLogger("meshloop.tools")
_DEPTH = 10  # how many errors behind an error are looked at
_TOOLS = "meshloop.tools"
# Libraries that run what they are given, once: a tool's code below theirs is looked at too.
# fmt: off
_RUN_IT = frozenset({
    "anyio", "asyncio", "concurrent", "contextlib", "contextvars", "functools", "opentelemetry",
    "pydantic", "sniffio", "threading",
})
# fmt: on

_REPEATERS = frozenset(
    ["aiohttp_retry", "backoff", "httpx_retries", "retry", "retrying", "stamina", "tenacity"]
)

Point = tuple[int, int]  # a line and a column


@dataclasses.dataclass(frozen=True, slots=True)
class _Place:
    """What a function had done when an error came through it."""

    here: Done = NOTHING  # the statement that failed
    before: Done = NOTHING  # what ran before it, or may have, and what caught the error since
    raises: bool = False  # the statement is a ``raise``

    def after(self, *others: Done) -> _Place:
        return dataclasses.replace(self, before=sum(others, self.before))


def nothing_else_done(error: BaseException, home: str) -> bool:
    """Whether the step whose failure ``error`` proves to have done nothing was the only one that
    can have acted. ``home``: the package of the tool."""
    try:
        return _acts(error, home, 0) is not None
    except Exception:  # an object whose attributes raise, code nested too deep: no proof
        logger.debug("cannot tell what a tool did before it failed", exc_info=True)
        return False


def _acts(error: BaseException, home: str, depth: int) -> int | None:
    """How many acts the tool had tried when ``error`` came, 0 or 1, all without effect. None when
    one may have had an effect."""
    steps = _own_steps(error, home)
    if steps is None:
        return None
    places = _places(steps, error, home)
    if places is None:
        return None
    acts = sum((place.here + place.before for place in places), NOTHING).acts
    if acts > 1:
        return None
    if _outcomes.says_so_itself(error):
        return acts if acts == 0 or _is_about_the_act(error, places[-1]) else None
    behind = error.__cause__ if error.__cause__ is not None else error.__context__
    if behind is None or depth == _DEPTH or not _outcomes.proves_it(behind):
        return None
    tried = _acts(behind, home, depth + 1)
    return tried if tried is not None and acts <= tried else None


def _is_about_the_act(error: BaseException, last: _Place) -> bool:
    """Whether the one act is what ``error`` says was not done."""
    method = _method_of(error)
    if method:
        return method not in LOOKS
    # It does not say. Then the act, and no lookup, must be in the statement that failed.
    return last.here == Done(1) and not last.raises


def _method_of(error: BaseException) -> str:
    """The HTTP method of the request that ``error`` is about, in small letters."""
    for holder in (error, getattr(error, "response", None)):
        for name in ("request", "request_info"):  # request_info: aiohttp's
            method = getattr(getattr(holder, name, None), "method", None)
            if method:
                return str(method).lower()
    return ""


# ---- The functions that an error came through -----------------------------------------------------


def _own_steps(error: BaseException, home: str) -> list[types.TracebackType] | None:
    """Where ``error`` came through the tool's own code, or None when a library was in between
    that may have run that code more than once."""
    steps: list[types.TracebackType] = []
    through_a_library = False
    step = error.__traceback__
    while step is not None:
        package = _package(step)
        if package in _REPEATERS:
            return None
        if package == "socket" and steps:  # what comes below stands in for Python's own sockets
            return steps
        if is_own(step.tb_frame.f_code.co_filename, package, home):
            if through_a_library:
                return None
            steps.append(step)
        elif not (package in _RUN_IT | CLIENTS or _module(step) == _TOOLS):
            through_a_library = bool(steps) or package != "meshloop"  # which runs the tool
        step = step.tb_next
    return steps


def _places(
    steps: list[types.TracebackType], error: BaseException, home: str
) -> list[_Place] | None:
    """What each function had done. A function that the error passed twice, since it caught it and
    raised it again, counts once, as far as it had come at the end."""
    places: list[_Place] = []
    made: set[int] = set()  # the ids of what these functions made, for those that they call
    for index, step in enumerate(steps):
        following = steps[index + 1] if index + 1 < len(steps) else None
        if _is_counted_around(step.tb_frame.f_code, error):
            continue
        place = _place(step, following, home, made)
        if place is None:
            return None
        if index and steps[index - 1].tb_frame is step.tb_frame and places:
            last = places.pop()
            both = either(place.here + place.before, last.here + last.before)
            place = dataclasses.replace(place, before=_less(both, place.here))
        places.append(place)
    return places


def _less(all_of_it: Done, here: Done) -> Done:
    return Done(all_of_it.acts - min(here.acts, all_of_it.acts), all_of_it.looks)


def _is_counted_around(code: types.CodeType, error: BaseException) -> bool:
    """Whether this is a comprehension of a function that ``error`` came through, too: its calls
    are counted there, twice."""
    if not code.co_name.startswith("<") or code.co_name == "<lambda>":
        return False
    step = error.__traceback__
    while step is not None:
        if any(each is code for each in step.tb_frame.f_code.co_consts):
            return True
        step = step.tb_next
    return False


def _place(
    step: types.TracebackType, following: types.TracebackType | None, home: str, made: set[int]
) -> _Place | None:
    """Where in its function ``step`` was. None when its source cannot be read. Adds to ``made``
    what the function made."""
    frame = step.tb_frame
    definition, at = read_function(frame.f_code), _position(step)
    if definition is None or at is None:
        return None
    leads = None
    if following is not None and following.tb_frame is not frame:
        direct = step.tb_next is following
        leads = Leads(following.tb_frame.f_code, at[1] if direct else None)
    scope = Scope(
        own=bindings(definition),
        values=frame.f_locals,
        outside=frame.f_globals,
        home=home,
        filled=filled(definition),
        made=frozenset(made),
        leads=leads,
    )
    made |= scope.made_here()
    scope = dataclasses.replace(scope, made=frozenset(made))
    return _Finder(step, at[0], scope).place(definition.body)


def _position(step: types.TracebackType) -> tuple[Point, Point] | None:
    """Where in its file the instruction begins and ends that ``step`` was at. None without columns
    (``python -X no_debug_ranges``): two statements can share a line."""
    positions = list(step.tb_frame.f_code.co_positions())
    line, last, column, end = positions[step.tb_lasti // 2]
    if line is None or last is None or column is None or end is None:
        return None
    return (line, column), (last, end)


@dataclasses.dataclass(slots=True)
class _Finder:
    """Finds the statement that an error came through, and counts what may have run before it."""

    step: types.TracebackType
    at: Point
    scope: Scope

    def place(self, body: list[ast.stmt]) -> _Place | None:
        for index, statement in enumerate(body):
            if self._covers(statement):
                found = self._inside(statement)
                before = self._before().block(body[:index])
                return found.after(before) if found is not None else None
        return None

    def _before(self) -> Scope:
        """For what ran before: none of its calls is the one that failed."""
        return dataclasses.replace(self.scope, leads=None)

    def _covers(self, *nodes: ast.AST) -> bool:
        return any(_start(node) <= self.at < _end(node) for node in nodes)

    def _inside(self, statement: ast.stmt) -> _Place | None:
        match statement:
            case ast.If():
                return self._in_a_branch([statement.test], [statement.body, statement.orelse])
            case ast.Match():
                guards = [case.guard for case in statement.cases if case.guard is not None]
                bodies = [case.body for case in statement.cases]
                return self._in_a_branch([statement.subject, *guards], bodies)
            case ast.With() | ast.AsyncWith():
                return self._in_a_with(statement)
            case ast.Try() | ast.TryStar():
                return self._in_a_try(statement)
        return _Place(self.scope.done(statement), raises=isinstance(statement, ast.Raise))

    def _in_a_branch(self, tests: list[ast.expr], bodies: list[list[ast.stmt]]) -> _Place | None:
        for body in bodies:
            if self._covers(*body):
                found = self.place(body)
                return found.after(self._all(tests)) if found is not None else None
        return _Place(sum(map(self.scope.done, tests), NOTHING))

    def _all(self, nodes: Iterable[ast.AST]) -> Done:
        return sum(map(self._before().done, nodes), NOTHING)

    def _in_a_with(self, statement: ast.With | ast.AsyncWith) -> _Place | None:
        if self._covers(*statement.body):
            found = self.place(statement.body)
            return found.after(self._all(statement.items)) if found is not None else None
        if self._had_begun(statement.body[0]):  # the block ended, and leaving it failed
            return _Place(before=self._all([statement]).again())
        return _Place(sum(map(self.scope.done, statement.items), NOTHING))

    def _had_begun(self, first: ast.stmt) -> bool:
        """Whether the error came after the block began: entering it and leaving it stand at the
        same place in the source, and in this order in the code."""
        for index, (line, _, column, _) in enumerate(self.step.tb_frame.f_code.co_positions()):
            if line is None or column is None:
                continue
            if _start(first) <= (line, column) < _end(first):
                return self.step.tb_lasti >= index * 2
        return True

    def _in_a_try(self, statement: ast.Try | ast.TryStar) -> _Place | None:
        """An ``except`` around the statement may have caught the error and raised it again."""
        before = self._before()
        handlers = [handler.body for handler in statement.handlers]
        body, final = statement.body, before.block(statement.finalbody, left=True)
        caught = either(*(before.block(each, left=True) for each in handlers))
        if self._covers(*body):
            found = self.place(body)
            return found.after(caught, final) if found is not None else None
        tried = before.block(body, left=True)
        for each in [statement.orelse, *handlers]:
            if self._covers(*each):
                found = self.place(each)
                return found.after(tried, final) if found is not None else None
        found = self.place(statement.finalbody)
        otherwise = either(caught, before.block(statement.orelse, left=True))
        return found.after(tried, otherwise) if found is not None else None


def _module(step: types.TracebackType) -> str:
    return str(step.tb_frame.f_globals.get("__name__", ""))


def _package(step: types.TracebackType) -> str:
    return _module(step).partition(".")[0]


def _start(node: ast.AST) -> Point:
    if isinstance(node, Definition | ast.ClassDef) and node.decorator_list:
        node = node.decorator_list[0]
    return getattr(node, "lineno", 0), getattr(node, "col_offset", 0)


def _end(node: ast.AST) -> Point:
    return getattr(node, "end_lineno", 0), getattr(node, "end_col_offset", 0)
