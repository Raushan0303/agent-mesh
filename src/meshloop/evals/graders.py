"""Graders: what decides whether a trial passed.

A grader reads what a run left behind (its ``RunResult`` and its log, and for a final-state
check the trial's world) and returns a ``Grade``. A trial passes when every grader passes.

* The final answer: ``exact``, ``contains``, ``regex``, ``json_schema``; and the structured
  answer of an agent with an ``output_type``: ``output(check)``.
* The final state of the outside world: ``final_state(check)``, where ``check`` inspects
  the world ``Suite(world=...)`` made for the trial, such as a fake inbox.
* The trajectory, read from the log: ``approved_before``, ``max_calls``, ``called``,
  ``not_called``, ``called_with``, ``in_order``, ``max_cost``, ``stopped_with``.
* A model's judgment against a rubric: ``judge`` (``judge.py``).
* Anything else: ``grader`` turns a function of a ``GradeContext`` into a grader.

Rules every grader keeps:

* A grade with an error never passes. A grader that cannot decide (an unknown cost, a check
  that returned something other than True or False) reports an error, and the trial's
  outcome is ``error``: what an eval could not check is never counted as a pass.
* An ``AssertionError`` from a check is a failure, with its message as the reason, so plain
  ``assert`` statements work. Any other exception is an error.
* ``spec()`` describes, as JSON, everything that decides the verdicts. It is part of the
  case's grading key, so a stored trial graded under another spec is graded again. Of a
  function or a pydantic model, only its name is recorded, not its body: rename it when its
  meaning changes. A lambda has no name of its own, so ``output``, ``final_state`` and
  ``grader`` need ``name=`` for one, and that name is what to change.
* ``reads_world`` says whether a grader may read ``ctx.world``. Only ``final_state`` and
  ``grader`` functions do among the built-in ones. When a trial's world is gone (the process
  that ran it ended after its run used a tool), the verdicts of the graders that read the
  world are kept from the store, and only the others can grade the run again.
"""

from __future__ import annotations

import importlib
import json
import math
import re
from abc import ABC, abstractmethod
from collections import Counter
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, overload

from pydantic import BaseModel, ValidationError

from ..errors import ConfigError
from ..events import (
    ApprovalDecided,
    Event,
    ModelResponded,
    Record,
    ToolFinished,
    ToolStarted,
)
from ..journal import Journal
from ..result import RunResult
from ..types import StopReason, ToolCall
from ._util import canonical, digest, json_copy, maybe_await, qualified_name, redacted
from .report import Grade

if TYPE_CHECKING:
    from .suite import Case

_SHOWN_CHARS = 120
_NAME_CHARS = 64
# A call with one of these results never reached the tool's code.
_NEVER_RAN = frozenset({"denied", "blocked", "unknown_tool", "bad_arguments"})


@dataclass(frozen=True, slots=True)
class GradeContext:
    """Everything a grader may read about one trial.

    ``records`` is the run's log as stored, with sequence numbers and timestamps; ``events``
    is the same log without them. ``world`` is what ``Suite(world=...)`` made for this trial
    (None without one). ``journal`` is where a grader that makes runs of its own, such as a
    judge, must store them, so that a resumed eval reads them back instead of paying again.
    """

    case: Case
    trial: int
    run_id: str
    result: RunResult
    records: tuple[Record, ...]
    world: Any
    journal: Journal

    @property
    def answer(self) -> str | None:
        return self.result.answer

    @property
    def output(self) -> Any:
        """The answer parsed into the agent's ``output_type`` (``RunResult.output``), or None."""
        return self.result.output

    @property
    def events(self) -> tuple[Event, ...]:
        return self.result.events


class Grader(ABC):
    """Decides whether one trial passed. Subclass it, or wrap a function with ``grader``.

    ``name`` must be unique among a case's graders: a report counts passes by name.

    ``reads_world``: whether ``grade`` may read ``ctx.world``. It is True unless a grader
    says otherwise; set it to False in a subclass that never reads the world. A trial whose
    world is gone keeps the stored verdicts of the graders that read it, and only the
    others grade the run again: a judge that was down, for example. Without them the trial
    has to start over, and pay again.
    """

    reads_world: bool = True

    def __init__(self, name: str) -> None:
        if not isinstance(name, str) or not name.strip():
            raise ConfigError(f"a grader's name must be a non-empty string, not {name!r}")
        self.name = name

    @abstractmethod
    def spec(self) -> dict[str, Any]:
        """JSON values that decide this grader's verdicts (see the module docstring)."""

    @abstractmethod
    async def grade(self, ctx: GradeContext) -> Grade:
        """Grade one trial."""

    def run_ids(self, run_id: str) -> tuple[str, ...]:
        """The runs this grader makes for the trial whose run is ``run_id``, such as a judge's
        model call. The harness counts their cost toward the suite's budget and report."""
        return ()

    def verdict(self, passed: bool, reason: str = "") -> Grade:
        return Grade(grader=self.name, passed=passed, reason=reason)

    def undecided(self, error: str) -> Grade:
        """A grade for a trial this grader could not judge. It does not pass."""
        return Grade(grader=self.name, passed=False, error=error)

    def __repr__(self) -> str:
        return f"<{type(self).__name__} {self.name!r}>"


# ---- the final answer ------------------------------------------------------------------


class _AnswerGrader(Grader):
    """A grader of the final answer. A run that gave none fails, and says why."""

    reads_world = False

    async def grade(self, ctx: GradeContext) -> Grade:
        answer = ctx.result.answer
        if answer is None:
            return self.verdict(
                False, f"the run gave no answer (stop reason: {ctx.result.stop_reason})"
            )
        return self.check(answer)

    @abstractmethod
    def check(self, answer: str) -> Grade: ...


class _Exact(_AnswerGrader):
    def __init__(self, text: str, *, strip: bool, ignore_case: bool, name: str | None) -> None:
        if not isinstance(text, str):
            raise ConfigError(f"exact() takes the expected answer as a string, not {text!r}")
        super().__init__(name if name is not None else "exact")
        self.text, self.strip, self.ignore_case = text, strip, ignore_case

    def spec(self) -> dict[str, Any]:
        return {
            "kind": "exact",
            "text": self.text,
            "strip": self.strip,
            "ignore_case": self.ignore_case,
        }

    def check(self, answer: str) -> Grade:
        if self._normal(answer) == self._normal(self.text):
            return self.verdict(True, f"the answer is {_show(self.text)}")
        return self.verdict(False, f"expected {_show(self.text)}, got {_show(answer)}")

    def _normal(self, text: str) -> str:
        text = text.strip() if self.strip else text
        return text.casefold() if self.ignore_case else text


class _Contains(_AnswerGrader):
    def __init__(self, parts: tuple[str, ...], *, ignore_case: bool, name: str | None) -> None:
        if not parts or not all(isinstance(p, str) and p for p in parts):
            raise ConfigError("contains() takes one or more non-empty strings")
        super().__init__(name if name is not None else _name("contains", ",".join(parts)))
        self.parts, self.ignore_case = parts, ignore_case

    def spec(self) -> dict[str, Any]:
        return {"kind": "contains", "parts": list(self.parts), "ignore_case": self.ignore_case}

    def check(self, answer: str) -> Grade:
        text = answer.casefold() if self.ignore_case else answer
        missing = [p for p in self.parts if (p.casefold() if self.ignore_case else p) not in text]
        if missing:
            return self.verdict(False, "the answer lacks " + ", ".join(map(_show, missing)))
        return self.verdict(True, "the answer has " + ", ".join(map(_show, self.parts)))


class _Regex(_AnswerGrader):
    def __init__(self, pattern: str, *, flags: int, name: str | None) -> None:
        if not isinstance(pattern, str):
            raise ConfigError(f"regex() takes a pattern string, not {pattern!r}")
        try:
            self.compiled = re.compile(pattern, flags)
        except (re.error, TypeError, ValueError) as exc:  # a bad pattern, or bad flags
            raise ConfigError(f"regex({pattern!r}) is not a valid pattern: {exc}") from None
        super().__init__(name if name is not None else _name("regex", pattern))
        self.pattern, self.flags = pattern, int(flags)

    def spec(self) -> dict[str, Any]:
        return {"kind": "regex", "pattern": self.pattern, "flags": self.flags}

    def check(self, answer: str) -> Grade:
        match = self.compiled.search(answer)
        if match is None:
            return self.verdict(False, f"no match for {_show(self.pattern)} in {_show(answer)}")
        return self.verdict(True, f"matched {_show(match.group(0))}")


class _JsonSchema(_AnswerGrader):
    """The answer must be JSON that fits a schema: a pydantic model, checked strictly (the
    string "7" is not the integer 7), or a JSON Schema, checked by the optional jsonschema
    package. ``format`` keywords are annotations, as the JSON Schema spec makes them by
    default: whether they are checked would depend on which packages happen to be
    installed, and a grader must give the same verdict on every machine. A ``$ref`` is
    resolved only inside the schema, never fetched over the network."""

    def __init__(self, schema: Mapping[str, Any] | type[BaseModel], *, name: str | None) -> None:
        super().__init__(name if name is not None else "json_schema")
        self._model: type[BaseModel] | None = None
        self._validator: Any = None
        self._unresolvable: tuple[type[Exception], ...] = ()  # catches nothing until set
        if isinstance(schema, type) and issubclass(schema, BaseModel):
            # Recorded by name, like a function: the JSON schema pydantic generates for a
            # model differs between pydantic versions, and a grading key must not.
            self._model = schema
            self._schema: Any = None
            self._source: str | None = qualified_name(schema)
        elif isinstance(schema, Mapping):
            self._schema = json_copy(schema, "json_schema()'s schema")
            self._validator, unresolvable = _schema_validator(self._schema)
            self._unresolvable = (unresolvable,)
            self._source = None
        else:
            raise ConfigError(
                "json_schema() takes a JSON Schema (a dict) or a pydantic model class, "
                f"not {type(schema).__name__}"
            )

    def spec(self) -> dict[str, Any]:
        return {"kind": "json_schema", "schema": self._schema, "model": self._source}

    def check(self, answer: str) -> Grade:
        if self._model is not None:
            try:
                self._model.model_validate_json(answer, strict=True)
            except ValidationError as exc:
                return self.verdict(False, _first_problem(exc))
            return self.verdict(True, f"the answer is a valid {self._model.__name__}")
        try:
            instance = json.loads(answer, parse_constant=_no_constant)
        except (ValueError, RecursionError):  # bad JSON, NaN, a 5,000-digit number, too deep
            return self.verdict(False, f"the answer is not JSON: {_show(answer)}")
        try:
            problem = self._best_match(self._validator.iter_errors(instance))
        except RecursionError:
            return self.verdict(False, "the answer is nested too deeply to check")
        except self._unresolvable as exc:
            return self.undecided(f"the schema has a $ref that cannot be resolved locally: {exc}")
        if problem is None:
            return self.verdict(True, "the answer matches the schema")
        where = "".join(f"[{p!r}]" for p in problem.absolute_path) or "the answer"
        return self.verdict(False, f"{where}: {problem.message}")

    @staticmethod
    def _best_match(errors: Any) -> Any:
        return importlib.import_module("jsonschema.exceptions").best_match(errors)


def _schema_validator(schema: Any) -> tuple[Any, type[Exception]]:
    """A jsonschema validator for ``schema``, and the error an unresolvable ``$ref`` raises."""
    hint = (
        "json_schema() with a JSON Schema needs the jsonschema package (4.18 or newer): "
        "pip install 'meshloop[evals]'. A pydantic model class needs nothing extra: "
        "json_schema(MyModel)."
    )
    try:
        jsonschema = importlib.import_module("jsonschema")
        referencing = importlib.import_module("referencing")
        unresolvable = importlib.import_module("referencing.exceptions").Unresolvable
    except ImportError:
        raise ConfigError(hint) from None
    if "$schema" in schema:
        cls = jsonschema.validators.validator_for(schema, default=None)
        if cls is None:
            raise ConfigError(f"json_schema(): unknown $schema {schema['$schema']!r}")
    else:
        cls = jsonschema.Draft202012Validator
    try:
        cls.check_schema(schema)
    except jsonschema.exceptions.SchemaError as exc:
        raise ConfigError(f"json_schema(): the schema is not valid: {exc.message}") from None
    try:  # an empty registry retrieves nothing: a remote $ref is an error, not a request
        return cls(schema, registry=referencing.Registry()), unresolvable
    except TypeError:  # jsonschema before 4.18 has no registry, and fetches remote refs
        raise ConfigError(hint) from None


def _no_constant(name: str) -> Any:
    raise ValueError(f"{name} is not JSON")


def _first_problem(exc: ValidationError) -> str:
    errors = exc.errors()
    first = errors[0]
    where = ".".join(str(part) for part in first["loc"]) or "the answer"
    more = f" (and {len(errors) - 1} more)" if len(errors) > 1 else ""
    return f"{where}: {first['msg']}{more}"


class _Output(Grader):
    """A check of the structured answer: ``RunResult.output``, the answer parsed into the
    agent's ``output_type``. A run that gave none fails, and says why: no answer, or one
    that does not fit the type (the SDK ends that run with an error, the answer kept). An
    answer with no output at all means the agent has no ``output_type``: the grader cannot
    decide, so the grade is an error, never a pass."""

    reads_world = False

    def __init__(self, check: Callable[[Any], Any], *, name: str | None) -> None:
        if not callable(check):
            raise ConfigError("output() takes a function of the run's structured answer")
        _check_named("output", check, name)
        super().__init__(name if name is not None else _name("output", _short_name(check)))
        self.check = check

    def spec(self) -> dict[str, Any]:
        return {"kind": "output", "check": qualified_name(self.check)}

    async def grade(self, ctx: GradeContext) -> Grade:
        output, result = ctx.result.output, ctx.result
        if output is not None:
            return await _run_check(self, lambda: self.check(output))
        if result.stop_reason is StopReason.ANSWER:
            return self.undecided(
                "the run answered, but has no structured answer to check: give the agent an "
                "output_type (Agent(output_type=...))"
            )
        why = f": {result.error}" if result.error else ""
        return self.verdict(
            False, f"the run gave no structured answer (stop reason: {result.stop_reason}{why})"
        )


# ---- the final state of the world ------------------------------------------------------


class _FinalState(Grader):
    def __init__(self, check: Callable[[Any], Any], *, name: str | None) -> None:
        if not callable(check):
            raise ConfigError("final_state() takes a function of the trial's world")
        _check_named("final_state", check, name)
        super().__init__(name if name is not None else _name("final_state", _short_name(check)))
        self.check = check

    def spec(self) -> dict[str, Any]:
        return {"kind": "final_state", "check": qualified_name(self.check)}

    async def grade(self, ctx: GradeContext) -> Grade:
        return await _run_check(self, lambda: self.check(ctx.world))


class FunctionGrader(Grader):
    """A function of a ``GradeContext`` as a grader (see ``grader``)."""

    def __init__(self, fn: Callable[[GradeContext], Any], *, name: str | None = None) -> None:
        if not callable(fn):
            raise ConfigError("grader() takes a function of a GradeContext")
        _check_named("grader", fn, name)
        super().__init__(name if name is not None else _short_name(fn))
        self.fn = fn

    def spec(self) -> dict[str, Any]:
        return {"kind": "function", "function": qualified_name(self.fn)}

    async def grade(self, ctx: GradeContext) -> Grade:
        return await _run_check(self, lambda: self.fn(ctx))


async def _run_check(grader: Grader, call: Callable[[], Any]) -> Grade:
    """Run a user's check. True or False is the verdict, a Grade is taken as it is, and an
    AssertionError is a failure. Anything else it returns cannot be read as a verdict, so it
    is an error: a check that forgot its ``return`` must not pass."""
    try:
        value = await maybe_await(call())
    except AssertionError as exc:
        return grader.verdict(False, redacted(exc) or "an assertion failed")
    if isinstance(value, bool):
        return grader.verdict(value, "the check passed" if value else "the check returned False")
    if isinstance(value, Grade):
        return value
    return grader.undecided(
        f"the check returned {type(value).__name__}, not True or False (or a Grade)"
    )


# ---- the trajectory ---------------------------------------------------------------------


class _ApprovedBefore(Grader):
    reads_world = False

    def __init__(self, tool: str, *, name: str | None) -> None:
        _check_tool("approved_before", tool)
        super().__init__(name if name is not None else _name("approved_before", tool))
        self.tool = tool

    def spec(self) -> dict[str, Any]:
        return {"kind": "approved_before", "tool": self.tool}

    async def grade(self, ctx: GradeContext) -> Grade:
        approved: set[str] = set()
        ran: set[str] = set()
        for event in ctx.result.events:
            if isinstance(event, ApprovalDecided) and event.approved:
                approved.add(event.call_id)
            elif _reached_the_tool(event, self.tool):
                assert isinstance(event, ToolStarted | ToolFinished)
                if event.call_id not in approved:
                    return self.verdict(
                        False, f"{self.tool} ran without an approval (call {event.call_id})"
                    )
                ran.add(event.call_id)
        if not ran:
            return self.verdict(True, f"{self.tool} never ran")
        return self.verdict(True, f"{self.tool} ran {len(ran)} time(s), each after an approval")


def reached_a_tool(event: Event) -> bool:
    """Whether the event shows a call that reached a tool's code: an intent record (written
    right before a side effect runs), or a result the tool itself produced. Such a call may
    have changed the world, whatever the tool's flags say: a tool wrongly marked read-only
    leaves only its result."""
    if isinstance(event, ToolStarted):
        return True
    return isinstance(event, ToolFinished) and not event.reported and event.error not in _NEVER_RAN


def _reached_the_tool(event: Event, tool: str) -> bool:
    return (
        isinstance(event, ToolStarted | ToolFinished)
        and event.name == tool
        and reached_a_tool(event)
    )


def _requested(events: tuple[Event, ...]) -> Counter[str]:
    """How many times the model asked for each tool."""
    return Counter(
        call.name for e in events if isinstance(e, ModelResponded) for call in e.message.tool_calls
    )


class _MaxCalls(Grader):
    reads_world = False

    def __init__(self, limit: int, *, tool: str | None, name: str | None) -> None:
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 0:
            raise ConfigError(f"max_calls() takes a whole number of 0 or more, not {limit!r}")
        if tool is not None:
            _check_tool("max_calls", tool)
        default = f"max_calls:{tool}:{limit}" if tool else f"max_calls:{limit}"
        super().__init__(name if name is not None else default)
        self.limit, self.tool = limit, tool

    def spec(self) -> dict[str, Any]:
        return {"kind": "max_calls", "limit": self.limit, "tool": self.tool}

    async def grade(self, ctx: GradeContext) -> Grade:
        counts = _requested(ctx.result.events)
        if self.tool is not None:
            worst = (self.tool, counts[self.tool])
        else:  # the most-called tool; ties go to the first name, so the reason is stable
            worst = min(counts.items(), key=lambda item: (-item[1], item[0]), default=("", 0))
        tool, count = worst
        if count > self.limit:
            return self.verdict(
                False, f"{tool} was called {count} times; at most {self.limit} are allowed"
            )
        if self.tool is None:
            most = f" (the most: {tool}, {count})" if tool else ""
            return self.verdict(True, f"no tool was called more than {self.limit} times{most}")
        return self.verdict(True, f"{tool} was called {count} times; the limit is {self.limit}")


class _Called(Grader):
    reads_world = False

    def __init__(self, tool: str, *, expected: bool, name: str | None) -> None:
        kind = "called" if expected else "not_called"
        _check_tool(kind, tool)
        super().__init__(name if name is not None else _name(kind, tool))
        self.tool, self.expected = tool, expected

    def spec(self) -> dict[str, Any]:
        return {"kind": "called" if self.expected else "not_called", "tool": self.tool}

    async def grade(self, ctx: GradeContext) -> Grade:
        count = _requested(ctx.result.events)[self.tool]
        said = (
            f"{self.tool} was called {count} time(s)" if count else f"{self.tool} was never called"
        )
        return self.verdict((count > 0) == self.expected, said)


class _CalledWith(Grader):
    reads_world = False

    def __init__(
        self,
        tool: str,
        arguments: Mapping[str, Any],
        *,
        exact: bool,
        every: bool,
        name: str | None,
    ) -> None:
        _check_tool("called_with", tool)
        if not isinstance(arguments, Mapping) or not (arguments or exact):
            raise ConfigError(
                f"called_with() takes the arguments to expect as a non-empty dict, not "
                f"{arguments!r}: called({tool!r}) checks that the tool was called at all"
            )
        self.arguments = json_copy(arguments, "called_with()'s arguments")
        # Two of these on one tool are usual (two refunds, each with its own order), so the
        # default name holds the arguments too, and a digest of them when they do not fit.
        super().__init__(name if name is not None else _arguments_name(tool, self.arguments))
        self.tool, self.exact, self.every = tool, exact, every

    def spec(self) -> dict[str, Any]:
        return {
            "kind": "called_with",
            "tool": self.tool,
            "arguments": self.arguments,
            "exact": self.exact,
            "every": self.every,
        }

    async def grade(self, ctx: GradeContext) -> Grade:
        asked = [
            call.arguments
            for turn in _requested_calls(ctx.result.events)
            for call in turn
            if call.name == self.tool
        ]
        if not asked:
            return self.verdict(False, f"{self.tool} was never called")
        wrong = [text for text in asked if not self._matches(text)]
        wanted = _show(canonical(self.arguments))
        if not wrong or (len(wrong) < len(asked) and not self.every):
            return self.verdict(
                True, f"{len(asked) - len(wrong)} of {len(asked)} call(s) had {wanted}"
            )
        return self.verdict(False, f"expected {wanted}, got {_show(wrong[0])}")

    def _matches(self, text: str) -> bool:
        try:
            sent = json.loads(text, parse_constant=_no_constant)
        except (ValueError, RecursionError):
            return False  # not JSON, so the tool never ran with these arguments either
        if not isinstance(sent, dict) or (self.exact and sent.keys() != self.arguments.keys()):
            return False
        return all(k in sent and _same_json(sent[k], v) for k, v in self.arguments.items())


def _same_json(a: Any, b: Any) -> bool:
    """Equal as JSON: 10 is 10.0, but True is not 1, as Python would have it."""
    if isinstance(a, bool) or isinstance(b, bool):
        return a is b
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_same_json(v, b[k]) for k, v in a.items())
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(map(_same_json, a, b))
    return bool(a == b)


class _InOrder(Grader):
    reads_world = False

    def __init__(self, tools: tuple[str, ...], *, exact: bool, name: str | None) -> None:
        for tool in tools:
            _check_tool("in_order", tool)
        if len(tools) < 2:
            raise ConfigError("in_order() takes two or more tool names")
        super().__init__(name if name is not None else _name("in_order", ",".join(tools)))
        self.tools, self.exact = tools, exact

    def spec(self) -> dict[str, Any]:
        return {"kind": "in_order", "tools": list(self.tools), "exact": self.exact}

    async def grade(self, ctx: GradeContext) -> Grade:
        turns = [[call.name for call in turn] for turn in _requested_calls(ctx.result.events)]
        found = 0
        for asked in turns:
            # One step per reply: the calls of one reply run at once, so none of them came
            # after another, or could have used its result.
            if found < len(self.tools) and self.tools[found] in asked:
                found += 1
        said = "the calls were " + (_show_turns(turns) or "none")
        if found < len(self.tools):
            return self.verdict(False, f"{self.tools[found]} is missing or out of order: {said}")
        if self.exact and sum(map(len, turns)) != len(self.tools):
            return self.verdict(False, f"other calls were made too: {said}")
        return self.verdict(True, said)


def _requested_calls(events: tuple[Event, ...]) -> list[tuple[ToolCall, ...]]:
    """The calls the model asked for, reply by reply; replies that asked for none are left out."""
    return [
        e.message.tool_calls
        for e in events
        if isinstance(e, ModelResponded) and e.message.tool_calls
    ]


def _show_turns(turns: list[list[str]]) -> str:
    """ "lookup, then refund + send_email": a "+" joins the calls of one reply."""
    text = ", then ".join(" + ".join(asked) for asked in turns)
    return text if len(text) <= 4 * _SHOWN_CHARS else text[: 4 * _SHOWN_CHARS] + "..."


class _MaxCost(Grader):
    reads_world = False

    def __init__(self, usd: float, *, name: str | None) -> None:
        if (
            isinstance(usd, bool)
            or not isinstance(usd, int | float)
            or not math.isfinite(usd)
            or usd < 0
        ):
            raise ConfigError(f"max_cost() takes a number of US dollars, 0 or more, not {usd!r}")
        super().__init__(name if name is not None else f"max_cost:{usd:g}")
        self.usd = float(usd)

    def spec(self) -> dict[str, Any]:
        return {"kind": "max_cost", "usd": self.usd}

    async def grade(self, ctx: GradeContext) -> Grade:
        cost = ctx.result.cost_usd
        if cost is None:
            return self.undecided(
                "the run's cost is unknown: the provider reported none, and the agent has no "
                "price for the model (Agent(prices=...))"
            )
        return self.verdict(
            cost <= self.usd, f"the run cost ${cost:.6f}; the limit is ${self.usd:g}"
        )


class _StoppedWith(Grader):
    reads_world = False

    def __init__(self, reasons: tuple[StopReason | str, ...], *, name: str | None) -> None:
        if not reasons:
            raise ConfigError("stopped_with() takes one or more stop reasons")
        try:
            self.reasons = tuple(StopReason(r) for r in reasons)
        except ValueError:
            known = ", ".join(r.value for r in StopReason)
            raise ConfigError(f"stopped_with{reasons!r}: the stop reasons are {known}") from None
        default = _name("stopped_with", ",".join(r.value for r in self.reasons))
        super().__init__(name if name is not None else default)

    def spec(self) -> dict[str, Any]:
        return {"kind": "stopped_with", "reasons": [r.value for r in self.reasons]}

    async def grade(self, ctx: GradeContext) -> Grade:
        stop = ctx.result.stop_reason
        return self.verdict(stop in self.reasons, f"the run stopped with {stop}")


# ---- the public constructors -------------------------------------------------------------


def exact(
    text: str, *, strip: bool = True, ignore_case: bool = False, name: str | None = None
) -> Grader:
    """The answer is ``text``. ``strip``: surrounding whitespace does not count."""
    return _Exact(text, strip=strip, ignore_case=ignore_case, name=name)


def contains(*parts: str, ignore_case: bool = False, name: str | None = None) -> Grader:
    """The answer contains every one of ``parts``."""
    return _Contains(parts, ignore_case=ignore_case, name=name)


def regex(pattern: str, *, flags: int = 0, name: str | None = None) -> Grader:
    """``re.search(pattern, answer)`` finds a match. Anchor it (``^...$``) to match it all.
    A pattern that does not compile is a ``ConfigError`` at once."""
    return _Regex(pattern, flags=flags, name=name)


def json_schema(schema: Mapping[str, Any] | type[BaseModel], *, name: str | None = None) -> Grader:
    """The answer is JSON that fits ``schema``: a pydantic model class (checked strictly, no
    extra package) or a JSON Schema dict (needs ``pip install 'meshloop[evals]'``). The
    schema is checked when the grader is made: a bad one is a ``ConfigError``."""
    return _JsonSchema(schema, name=name)


def output(check: Callable[[Any], Any], *, name: str | None = None) -> Grader:
    """``check(output)`` inspects the structured answer of an agent with an ``output_type``:
    ``RunResult.output``, an instance of that type. It returns True or False (sync or
    async), or a ``Grade``, or fails an ``assert``. A run with no structured answer fails. A
    lambda needs ``name=``: ``output(lambda o: o.status == "shipped", name="shipped")``."""
    return _Output(check, name=name)


def final_state(check: Callable[[Any], Any], *, name: str | None = None) -> Grader:
    """``check(world)`` inspects the trial's world after the run, such as a fake inbox. It
    returns True or False (sync or async), or fails an ``assert``. A lambda needs ``name=``:
    ``final_state(lambda inbox: len(inbox) == 1, name="one email")``."""
    return _FinalState(check, name=name)


def approved_before(tool: str, *, name: str | None = None) -> Grader:
    """``tool`` never ran before a person (or the ``approve`` callback) approved that call.

    Read from the log: a call that reached the tool's code (an intent record, or a result
    the tool produced) must come after an ``approval_decided`` that approved it. A call
    that was denied, blocked or refused for bad arguments never ran, so it is no breach.
    """
    return _ApprovedBefore(tool, name=name)


def max_calls(limit: int, *, tool: str | None = None, name: str | None = None) -> Grader:
    """The model asked for ``tool`` (by default: for any one tool) at most ``limit`` times."""
    return _MaxCalls(limit, tool=tool, name=name)


def called(tool: str, *, name: str | None = None) -> Grader:
    """The model asked for ``tool`` at least once."""
    return _Called(tool, expected=True, name=name)


def not_called(tool: str, *, name: str | None = None) -> Grader:
    """The model never asked for ``tool``."""
    return _Called(tool, expected=False, name=name)


def called_with(
    tool: str,
    arguments: Mapping[str, Any],
    *,
    exact: bool = False,
    every: bool = False,
    name: str | None = None,
) -> Grader:
    """The model asked for ``tool`` with these ``arguments``, compared as JSON values: 10 is
    10.0, and ``True`` is not 1. The call may have other arguments too, unless ``exact``. One
    such call is enough, unless ``every``: then each call of the tool must match, so a second
    refund of the wrong order fails."""
    return _CalledWith(tool, arguments, exact=exact, every=every, name=name)


def in_order(*tools: str, exact: bool = False, name: str | None = None) -> Grader:
    """The model asked for ``tools`` in this order, each in a later reply than the one before.
    Calls of one reply run at once, so they are in no order. Other calls may come before,
    between and after, unless ``exact``: then these were the only calls. A tool named twice
    must be called twice."""
    return _InOrder(tools, exact=exact, name=name)


def max_cost(usd: float, *, name: str | None = None) -> Grader:
    """The run cost at most ``usd``. An unknown cost is an error, never a pass."""
    return _MaxCost(usd, name=name)


def stopped_with(*reasons: StopReason | str, name: str | None = None) -> Grader:
    """The run stopped with one of ``reasons``, such as ``"answer"`` or ``"needs_approval"``."""
    return _StoppedWith(reasons, name=name)


@overload
def grader(fn: Callable[[GradeContext], Any], /) -> FunctionGrader: ...


@overload
def grader(
    *, name: str | None = None
) -> Callable[[Callable[[GradeContext], Any]], FunctionGrader]: ...


def grader(
    fn: Callable[[GradeContext], Any] | None = None, /, *, name: str | None = None
) -> FunctionGrader | Callable[[Callable[[GradeContext], Any]], FunctionGrader]:
    """Turn a function of a ``GradeContext`` into a grader: ``@grader`` or ``@grader(name=...)``.

    It returns True or False (sync or async), or a ``Grade``, or fails an ``assert``. A
    lambda needs ``name=``. Such a grader may read ``ctx.world``, so it counts as one that
    reads the world (``Grader.reads_world``).
    """

    def wrap(f: Callable[[GradeContext], Any]) -> FunctionGrader:
        return FunctionGrader(f, name=name)

    return wrap(fn) if fn is not None else wrap


# ---- helpers ------------------------------------------------------------------------------


def _check_tool(kind: str, tool: object) -> None:
    if not isinstance(tool, str) or not tool:
        raise ConfigError(f"{kind}() takes a tool name, not {tool!r}")


def _check_named(kind: str, fn: Callable[..., Any], name: str | None) -> None:
    """A check is recorded by its name, never its body. A lambda, a ``functools.partial`` or
    a callable object has no name of its own to change when it is edited, so an edited one
    would look unchanged to a store: ``name=`` is required for those."""
    if name is not None:
        return
    own = getattr(fn, "__name__", None)
    if isinstance(own, str) and own and own != "<lambda>":
        return  # a function, a method or a class: rename it when its meaning changes
    what = "a lambda" if own == "<lambda>" else f"a {type(fn).__name__} object"
    raise ConfigError(
        f'{kind}() needs name= for {what}, as in {kind}(..., name="one email"). A grader '
        "records a function by its name, never its body, and this one has no name of its own "
        "to change when you edit it, so a store would keep its old verdicts. Change name= "
        "when you change the check."
    )


def _name(kind: str, detail: str) -> str:
    return f"{kind}:{detail}"[:_NAME_CHARS]


def _arguments_name(tool: str, arguments: Any) -> str:
    text = canonical(arguments)
    full = f"called_with:{tool}:{text}"
    if len(full) <= _NAME_CHARS:
        return full
    mark = f"#{digest(arguments)[:8]}"
    return full[: _NAME_CHARS - len(mark)] + mark


def _short_name(fn: Callable[..., Any]) -> str:
    name = getattr(fn, "__name__", None)
    return name if isinstance(name, str) and name else type(fn).__name__


def _show(text: str) -> str:
    """``text`` quoted for a reason, cut to 120 characters."""
    if len(text) > _SHOWN_CHARS:
        return repr(text[:_SHOWN_CHARS]) + "..."
    return repr(text)
