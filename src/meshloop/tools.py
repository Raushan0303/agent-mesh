"""Tools: turning Python functions into something a model can call, and calling them safely.

``@tool`` reads a function's type hints and docstring and builds the JSON schema the model
sees. When the model asks for a call, ``Toolbox.run``:

1. finds the tool (an unknown name is an error the model can read, not a crash);
2. checks the arguments against the schema (bad JSON or a wrong type: same);
3. runs it with a timeout (a sync function runs in a worker thread);
4. turns the result into text and caps its length.

Every failure becomes a tool result that starts with ``Error (<kind>):``, so the model can
fix its call and try again. Nothing a tool does can crash the run.
"""

from __future__ import annotations

import asyncio
import functools
import hashlib
import inspect
import json
import logging
import re
import time
import typing
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Any, overload

from pydantic import BaseModel, ConfigDict, Field, ValidationError, create_model
from pydantic_core import to_jsonable_python

from .errors import ConfigError
from .events import ToolErrorKind
from .types import ToolCall, ToolSchema

logger = logging.getLogger("meshloop.tools")

DEFAULT_TIMEOUT_S = 30.0
DEFAULT_MAX_OUTPUT_CHARS = 20_000
_ERROR_DETAIL_CHARS = 2_000
_NAME = re.compile(r"[a-zA-Z0-9_-]{1,64}")


@dataclass(frozen=True, slots=True)
class ToolContext:
    """Facts about the current call, for a tool that asks for them.

    Declare a parameter annotated ``ToolContext`` and the agent fills it in. It never
    appears in the schema the model sees.

    ``idempotency_key`` stays the same when a crashed run is resumed, because the call is
    read back from the log. Pass it to the outside system (for example as an email API's
    ``Idempotency-Key`` header) so that a retried side effect happens only once.
    """

    run_id: str
    call_id: str
    turn: int
    idempotency_key: str


def idempotency_key(run_id: str, call_id: str, nonce: str = "") -> str:
    """The key for one call: the same when a crashed run resumes, different in every run.

    ``nonce`` is the run's own random value from its ``run_started`` event, so a run id that
    is reused after its log was deleted still gets new keys. The parts are JSON-encoded, so
    no choice of ids can make two different calls share a key.
    """
    parts = json.dumps(["meshloop/idempotency/v1", run_id, nonce, call_id], separators=(",", ":"))
    return hashlib.sha256(parts.encode()).hexdigest()[:32]


class ToolFailure(Exception):
    """Raised inside the runner; becomes an ``Error (<kind>): ...`` result for the model."""

    def __init__(self, kind: ToolErrorKind, message: str):
        super().__init__(message)
        self.kind: ToolErrorKind = kind


@dataclass(frozen=True, slots=True)
class ToolOutcome:
    output: str
    error: ToolErrorKind | None
    duration_ms: float
    # True: a call that changes the outside world ran out of time, so nobody knows whether
    # it took effect. The agent records no result for it and handles it like a crash.
    unknown: bool = False


class Tool:
    """Something the model can call. ``FunctionTool`` (from ``@tool``) is the usual kind;
    subclass this for tools defined by a schema, such as tools from an MCP server."""

    def __init__(
        self,
        *,
        name: str,
        description: str,
        parameters: dict[str, Any],
        requires_approval: bool = False,
        side_effect: bool = False,
        idempotent: bool = False,
        timeout_s: float = DEFAULT_TIMEOUT_S,
        max_output_chars: int = DEFAULT_MAX_OUTPUT_CHARS,
    ) -> None:
        if not _NAME.fullmatch(name):
            raise ConfigError(f"tool name {name!r} must be 1-64 letters, digits, '_' or '-'")
        if not description.strip():
            raise ConfigError(
                f"tool {name!r} has no description. The description is the tool's prompt: "
                "the model picks tools by reading it. Add a docstring or pass description=."
            )
        if timeout_s <= 0 or max_output_chars <= 0:
            raise ConfigError(f"tool {name!r}: timeout_s and max_output_chars must be positive")
        self.name = name
        self.description = description.strip()
        self.parameters = parameters
        self.requires_approval = requires_approval
        # idempotent: the outside system drops a repeat of the same ctx.idempotency_key (as
        # Stripe and Resend do), so a call that was cut off can safely run again.
        self.idempotent = idempotent
        self.side_effect = side_effect or requires_approval or idempotent
        self.timeout_s = timeout_s
        self.max_output_chars = max_output_chars

    @property
    def schema(self) -> ToolSchema:
        return ToolSchema(name=self.name, description=self.description, parameters=self.parameters)

    def parse(self, arguments: str) -> dict[str, Any]:
        """Check the model's argument text. Raise ``ToolFailure("bad_arguments", ...)``."""
        return _json_object(arguments)

    async def invoke(self, args: dict[str, Any], ctx: ToolContext) -> Any:
        raise NotImplementedError

    def __repr__(self) -> str:
        return f"<{type(self).__name__} {self.name}>"


class FunctionTool(Tool):
    """A Python function (sync or async) exposed as a tool. Calling it still calls the
    function, so ``get_price("cable")`` keeps working in your own code and tests."""

    def __init__(
        self,
        fn: Callable[..., Any],
        *,
        name: str | None = None,
        description: str | None = None,
        requires_approval: bool = False,
        side_effect: bool = False,
        idempotent: bool = False,
        timeout_s: float = DEFAULT_TIMEOUT_S,
        max_output_chars: int = DEFAULT_MAX_OUTPUT_CHARS,
    ) -> None:
        tool_name = name or getattr(fn, "__name__", "")
        doc_description, param_docs = _parse_docstring(_docstring(fn))
        self.fn = fn
        self._model, self._ctx_param = _arguments_model(fn, tool_name, param_docs)
        # A partial of an async function, or an object with an async __call__, counts too.
        self._is_async = inspect.iscoroutinefunction(fn) or inspect.iscoroutinefunction(
            _hint_source(fn)
        )
        super().__init__(
            name=tool_name,
            description=description if description is not None else doc_description,
            parameters=_clean_schema(self._model.model_json_schema()),
            requires_approval=requires_approval,
            side_effect=side_effect,
            idempotent=idempotent,
            timeout_s=timeout_s,
            max_output_chars=max_output_chars,
        )
        functools.update_wrapper(self, fn)

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return self.fn(*args, **kwargs)

    def parse(self, arguments: str) -> dict[str, Any]:
        data = _json_object(arguments)
        try:
            validated = self._model.model_validate(data)
        except ValidationError as exc:
            raise ToolFailure("bad_arguments", _explain(exc)) from None
        return dict(validated)  # field name -> validated value; nested models stay models

    async def invoke(self, args: dict[str, Any], ctx: ToolContext) -> Any:
        kwargs = dict(args)
        if self._ctx_param is not None:
            kwargs[self._ctx_param] = ctx
        if self._is_async:
            return await self.fn(**kwargs)
        result = await asyncio.to_thread(functools.partial(self.fn, **kwargs))
        if inspect.isawaitable(result):
            result = await result
        return result


@overload
def tool(fn: Callable[..., Any], /) -> FunctionTool: ...


@overload
def tool(
    *,
    name: str | None = None,
    description: str | None = None,
    requires_approval: bool = False,
    side_effect: bool = False,
    idempotent: bool = False,
    timeout_s: float = DEFAULT_TIMEOUT_S,
    max_output_chars: int = DEFAULT_MAX_OUTPUT_CHARS,
) -> Callable[[Callable[..., Any]], FunctionTool]: ...


def tool(
    fn: Callable[..., Any] | None = None,
    /,
    *,
    name: str | None = None,
    description: str | None = None,
    requires_approval: bool = False,
    side_effect: bool = False,
    idempotent: bool = False,
    timeout_s: float = DEFAULT_TIMEOUT_S,
    max_output_chars: int = DEFAULT_MAX_OUTPUT_CHARS,
) -> FunctionTool | Callable[[Callable[..., Any]], FunctionTool]:
    """Turn a function into a tool. Use as ``@tool`` or ``@tool(requires_approval=True)``.

    * ``requires_approval``: the run asks ``Agent(approve=...)``, or pauses, before each call.
    * ``side_effect``: the call changes the outside world (sends, pays, writes). Implied by
      ``requires_approval``. A side-effecting call cut off by a crash or a timeout is never
      run again blindly: the run pauses with ``stop_reason="outcome_unknown"``.
    * ``idempotent``: the outside system drops a repeat of ``ctx.idempotency_key``, so a cut
      off call is simply run again with the same key. Implies ``side_effect``.
    """

    def wrap(f: Callable[..., Any]) -> FunctionTool:
        return FunctionTool(
            f,
            name=name,
            description=description,
            requires_approval=requires_approval,
            side_effect=side_effect,
            idempotent=idempotent,
            timeout_s=timeout_s,
            max_output_chars=max_output_chars,
        )

    return wrap(fn) if fn is not None else wrap


class Toolbox:
    """The tools of one agent, by name. Every call goes through ``run``."""

    def __init__(self, tools: Iterable[Tool | Callable[..., Any]] = ()) -> None:
        self._tools: dict[str, Tool] = {}
        for item in tools:
            t = item if isinstance(item, Tool) else tool(item)
            if t.name in self._tools:
                raise ConfigError(f"two tools are named {t.name!r}")
            self._tools[t.name] = t

    def __contains__(self, name: object) -> bool:
        return name in self._tools

    def __len__(self) -> int:
        return len(self._tools)

    def get(self, name: str) -> Tool | None:
        return self._tools.get(name)

    def schemas(self) -> tuple[ToolSchema, ...]:
        """Sorted by name, so the tool list is byte-identical on every call (cache-safe)."""
        return tuple(self._tools[n].schema for n in sorted(self._tools))

    async def run(self, call: ToolCall, ctx: ToolContext) -> ToolOutcome:
        start = time.perf_counter()
        t = self._tools.get(call.name)
        limit = t.max_output_chars if t is not None else DEFAULT_MAX_OUTPUT_CHARS
        try:
            if t is None:
                names = ", ".join(sorted(self._tools)) or "none"
                raise ToolFailure(
                    "unknown_tool",
                    f"there is no tool named {call.name!r}. Available tools: {names}.",
                )
            args = t.parse(call.arguments)
            try:
                async with asyncio.timeout(t.timeout_s) as scope:
                    value = await t.invoke(args, ctx)
            except TimeoutError:
                if scope.expired():
                    raise ToolFailure(
                        "timeout", f"the tool did not finish within {t.timeout_s:g} seconds."
                    ) from None
                raise  # the tool itself raised TimeoutError: an ordinary exception
            output, error = to_text(value), None
        except ToolFailure as failure:
            output, error = f"Error ({failure.kind}): {failure}", failure.kind
        except Exception as exc:
            logger.warning("tool %r raised %s", call.name, type(exc).__name__, exc_info=True)
            detail = str(exc)[:_ERROR_DETAIL_CHARS]
            output, error = f"Error (exception): {type(exc).__name__}: {detail}", "exception"
        return ToolOutcome(
            output=cap(output, limit),
            error=error,
            duration_ms=(time.perf_counter() - start) * 1000,
        )


def to_text(value: Any) -> str:
    """A tool's return value as the text the model reads. Strings pass through unchanged."""
    if isinstance(value, str):
        return value
    try:
        return json.dumps(to_jsonable_python(value), ensure_ascii=False)
    except (TypeError, ValueError):
        return str(value)


def cap(text: str, limit: int) -> str:
    """Cut text to ``limit`` characters and say so, so the model knows it saw only part."""
    if len(text) <= limit:
        return text
    return text[:limit] + f"\n[truncated: showing {limit} of {len(text)} characters]"


def _json_object(arguments: str) -> dict[str, Any]:
    text = arguments.strip() or "{}"
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ToolFailure(
            "bad_arguments",
            f"the arguments are not valid JSON ({exc.msg} at position {exc.pos}). "
            "Send one JSON object that matches the tool's schema.",
        ) from None
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ToolFailure(
            "bad_arguments", 'the arguments must be a JSON object, like {"name": ...}.'
        )
    return data


def _explain(exc: ValidationError) -> str:
    problems = []
    for err in exc.errors()[:5]:
        where = ".".join(str(part) for part in err["loc"]) or "arguments"
        problems.append(f"{where}: {err['msg']}")
    more = f" (and {exc.error_count() - 5} more)" if exc.error_count() > 5 else ""
    return "; ".join(problems) + more + ". Fix the arguments and call the tool again."


def _hint_source(fn: Callable[..., Any]) -> Callable[..., Any]:
    """The function whose annotations describe ``fn``'s parameters."""
    while isinstance(fn, functools.partial):
        fn = fn.func
    if inspect.isroutine(fn) or inspect.isclass(fn):
        return fn
    return type(fn).__call__  # a callable object: its __call__ carries the hints


def _docstring(fn: Callable[..., Any]) -> str | None:
    source = _hint_source(fn)
    return inspect.getdoc(fn) if inspect.isroutine(fn) else inspect.getdoc(source)


def _arguments_model(
    fn: Callable[..., Any], tool_name: str, param_docs: dict[str, str]
) -> tuple[type[BaseModel], str | None]:
    """A pydantic model with one field per parameter, plus the ToolContext parameter's name."""
    try:
        signature = inspect.signature(fn)  # handles partials and callable objects
        hints = typing.get_type_hints(_hint_source(fn), include_extras=True)
    except (TypeError, ValueError, NameError) as exc:
        raise ConfigError(f"tool {tool_name!r}: cannot read its signature: {exc}") from None
    fields: dict[str, Any] = {}
    ctx_param: str | None = None
    for pname, param in signature.parameters.items():
        if param.kind in (param.VAR_POSITIONAL, param.VAR_KEYWORD, param.POSITIONAL_ONLY):
            raise ConfigError(
                f"tool {tool_name!r}: parameter {pname!r} must be an ordinary named parameter "
                "(no *args, **kwargs or positional-only), because the model passes arguments by name"
            )
        annotation = hints.get(pname, inspect.Parameter.empty)
        if annotation is ToolContext:
            ctx_param = pname
            continue
        if annotation is inspect.Parameter.empty:
            raise ConfigError(
                f"tool {tool_name!r}: parameter {pname!r} needs a type hint, "
                "so the schema can tell the model what to send"
            )
        default = ... if param.default is inspect.Parameter.empty else param.default
        description = param_docs.get(pname)
        fields[pname] = (
            annotation,
            Field(default, description=description) if description else default,
        )
    model = create_model(f"{tool_name}_arguments", __config__=ConfigDict(extra="forbid"), **fields)
    return model, ctx_param


_SECTION = re.compile(
    r"^(Args|Arguments|Parameters|Returns|Return|Raises|Yields|Examples?|Notes?):\s*$"
)
_PARAM_LINE = re.compile(r"^(\w+)\s*(?:\([^)]*\))?\s*:\s*(.*)$")


def _parse_docstring(doc: str | None) -> tuple[str, dict[str, str]]:
    """Description (text before the first section) and per-parameter text from ``Args:``."""
    if not doc:
        return "", {}
    description: list[str] = []
    params: dict[str, str] = {}
    section: str | None = None
    current: str | None = None
    param_indent: int | None = None  # indent of the first "name: text" line in the section
    for line in doc.splitlines():
        stripped = line.strip()
        header = _SECTION.match(stripped)
        if header:
            section, current, param_indent = header.group(1), None, None
            continue
        if section is None:
            description.append(line)
            continue
        if section not in ("Args", "Arguments", "Parameters") or not stripped:
            continue
        indent = len(line) - len(line.lstrip())
        match = _PARAM_LINE.match(stripped)
        if match and (param_indent is None or indent <= param_indent):
            param_indent, current = indent, match.group(1)
            params[current] = match.group(2).strip()
        elif current is not None:  # a deeper-indented line continues the parameter above
            params[current] = f"{params[current]} {stripped}".strip()
    return "\n".join(description).strip(), params


def _clean_schema(schema: dict[str, Any]) -> dict[str, Any]:
    """Drop pydantic's auto-generated ``title`` keywords: tokens the model does not need."""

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
        elif isinstance(node, list):
            for child in node:
                walk(child)

    walk(schema)
    return schema
