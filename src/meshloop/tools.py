"""Tools: turning Python functions into something a model can call, and calling them safely.

``@tool`` reads a function's type hints and docstring and builds the JSON schema the model
sees. When the model asks for a call, ``Toolbox.run``:

1. finds the tool (an unknown name is an error the model can read, not a crash);
2. checks the arguments against the schema (bad JSON or a wrong type: same);
3. runs it with a timeout (a sync function runs on a thread of the tools' own pool);
4. turns the result into text the log can store, and caps its length.

Every failure becomes a tool result that starts with ``Error (<kind>):``, so the model can
fix its call and try again. Nothing a tool does can crash the run. One case must not be
retried blindly: a side-effecting call that was cut off (by its timeout, or by a
CancelledError from inside) may still take effect. Its outcome is marked unknown, and the
agent handles it like a crash.
"""

from __future__ import annotations

import asyncio
import contextlib
import contextvars
import functools
import hashlib
import inspect
import json
import logging
import re
import sys
import threading
import time
import types
import typing
from collections.abc import Callable, Iterable
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from typing import Annotated, Any, overload

from pydantic import BaseModel, ConfigDict, Field, ValidationError, create_model
from pydantic_core import to_jsonable_python

from .errors import ConfigError
from .events import ToolErrorKind
from .types import ToolCall, ToolSchema, clean_text

logger = logging.getLogger("meshloop.tools")

DEFAULT_TIMEOUT_S = 30.0
DEFAULT_MAX_OUTPUT_CHARS = 20_000
_ERROR_DETAIL_CHARS = 2_000
_NAME = re.compile(r"[a-zA-Z0-9_-]{1,64}")
# Every error kind the log accepts, mapped to itself, to check the kind of a ToolFailure.
_ERROR_KINDS: dict[str, ToolErrorKind] = {kind: kind for kind in typing.get_args(ToolErrorKind)}
# The end of the message for a side-effecting call that was cut off.
_MAY_HAVE_HAPPENED = (
    "Its action may have happened anyway, or may still happen, so do not repeat it until "
    "someone has checked."
)


@dataclass(frozen=True, slots=True)
class ToolContext:
    """Facts about the current call, for a tool that asks for them.

    Declare a parameter annotated ``ToolContext`` and the agent fills it in. It never
    appears in the schema the model sees.

    ``idempotency_key`` stays the same when a crashed run is resumed, because the call is
    read back from the log. Pass it to the outside system (for example as an email API's
    ``Idempotency-Key`` header) so that a retried side effect happens only once.

    ``attempt`` is 1 for a call's first start and counts up each time a call that was cut
    off is started again (``tool_started`` events in the log). A hook can tell a re-run of a
    call that may already have taken effect from a fresh one.
    """

    run_id: str
    call_id: str
    turn: int
    idempotency_key: str
    attempt: int = 1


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
    """

    def __init__(self, kind: ToolErrorKind, message: str):
        super().__init__(message)
        self.kind: ToolErrorKind = kind


class OutcomeUnknown(ToolFailure):
    """Raise from a side-effecting tool when its action may have happened even though the
    tool cannot say so: a request timed out after it was sent, a connection dropped while
    the reply was on its way, a receiver answered "this idempotency key is in use".

    The call then gets no result. The agent handles it as a call that was cut off: an
    idempotent tool runs again under the same idempotency key, any other side effect
    pauses the run with ``stop_reason="outcome_unknown"`` until a person says what
    happened. Raised from a read-only tool, it is an ordinary failure the model reads.
    ``message`` is what the person checking is told.
    """

    def __init__(self, message: str, *, kind: ToolErrorKind = "exception") -> None:
        super().__init__(kind, message)


@dataclass(frozen=True, slots=True)
class ToolOutcome:
    """How one call ended: the text the model reads, the error kind (None: it succeeded) and
    the wall time."""

    output: str
    error: ToolErrorKind | None
    duration_ms: float
    # True: a call that changes the outside world was cut off (it ran out of time, or a
    # CancelledError came out of it), so nobody knows whether it took effect. The agent
    # records no result for it and handles it like a crash.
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
        if not callable(fn):
            raise ConfigError(
                f"tool() takes a function or another callable, not a {type(fn).__name__}. "
                "To name a tool, pass the name as a keyword: @tool(name=...)."
            )
        # Copy the function's name, docstring and signature (through __wrapped__), never its
        # __dict__: a callable object's own attributes, such as requires_approval=False, must
        # not replace the tool's settings. Done first, so every setting below wins anyway.
        functools.update_wrapper(self, fn, updated=())
        tool_name = name if name is not None else _default_name(fn)
        doc_description, param_docs = _parse_docstring(_docstring(fn))
        self.fn = fn
        self._model, parameters, self._ctx_param = _arguments_model(fn, tool_name, param_docs)
        # A partial of an async function, or an object with an async __call__, counts too.
        self._is_async = inspect.iscoroutinefunction(fn) or inspect.iscoroutinefunction(
            _hint_source(fn)
        )
        super().__init__(
            name=tool_name,
            description=description if description is not None else doc_description,
            parameters=parameters,
            requires_approval=requires_approval,
            side_effect=side_effect,
            idempotent=idempotent,
            timeout_s=timeout_s,
            max_output_chars=max_output_chars,
        )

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
        result = await _in_tool_thread(functools.partial(self.fn, **kwargs))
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
      run again blindly: the run pauses with ``stop_reason="outcome_unknown"``.
    * ``idempotent``: the outside system drops a repeat of ``ctx.idempotency_key``, so a cut
      off call is simply run again with the same key. Implies ``side_effect``.
    * ``timeout_s``: how long one call may take. A sync function runs on a worker thread,
      and Python cannot stop a thread: a sync tool that times out keeps running until it
      returns, and the process cannot exit before then. Write network calls as async tools,
      so that a timeout can cancel them.
    * ``max_output_chars``: a longer result is cut, with a note that says so.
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

    def __init__(
        self, tools: Tool | Callable[..., Any] | Iterable[Tool | Callable[..., Any]] = ()
    ) -> None:
        """``tools``: tools and plain functions (each wrapped with ``@tool``), or just one."""
        self._tools: dict[str, Tool] = {}
        for item in _one_or_many(tools):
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
        """Run one call and report how it ended. Never raises, except when the task running
        it is cancelled: that is someone stopping the run, not a tool failure."""
        start = time.perf_counter()
        t = self._tools.get(call.name)
        error: ToolErrorKind | None = None
        unknown = False
        try:
            output = await self._call(t, call, ctx)
        except ToolFailure as failure:
            output, error = _failure_text(call.name, failure)
            # Only a side effect can have an unknown outcome: a read-only call that raised
            # OutcomeUnknown can simply be made again, so the model reads it as a failure.
            unknown = isinstance(failure, OutcomeUnknown) and t is not None and t.side_effect
        except Exception as exc:
            logger.warning("tool %r raised %s", call.name, type(exc).__name__, exc_info=True)
            output, error = f"Error (exception): {_exception_text(exc)}", "exception"
        limit = t.max_output_chars if t is not None else DEFAULT_MAX_OUTPUT_CHARS
        return ToolOutcome(
            # Escaped before the cap, so the cap bounds the text the log really stores.
            output=cap(clean_text(output), limit),
            error=error,
            duration_ms=(time.perf_counter() - start) * 1000,
            unknown=unknown,
        )

    async def _call(self, t: Tool | None, call: ToolCall, ctx: ToolContext) -> str:
        """The call's result as text. Raises ToolFailure when the call cannot run or is cut
        off, and whatever the tool itself raised."""
        if t is None:
            names = ", ".join(sorted(self._tools)) or "none"
            raise ToolFailure(
                "unknown_tool", f"there is no tool named {call.name!r}. Available tools: {names}."
            )
        return to_text(await _invoke(t, t.parse(call.arguments), ctx))


def _one_or_many(
    tools: Tool | Callable[..., Any] | Iterable[Tool | Callable[..., Any]],
) -> Iterable[Tool | Callable[..., Any]]:
    """``tools`` as an iterable. ``Agent(tools=send_email)`` is an easy slip, and iterating
    one tool would fail with a confusing TypeError."""
    if isinstance(tools, Tool) or callable(tools):
        return (tools,)
    return tools


async def _invoke(t: Tool, args: dict[str, Any], ctx: ToolContext) -> Any:
    """Call the tool under its deadline. A call that is cut off raises ToolFailure."""
    try:
        async with asyncio.timeout(t.timeout_s) as scope:
            return await t.invoke(args, ctx)
    except TimeoutError:
        if not scope.expired():
            raise  # the tool itself raised TimeoutError: an ordinary exception
        message = f"the tool did not finish within {t.timeout_s:g} seconds."
        raise _cut_off(t, "timeout", message) from None
    except asyncio.CancelledError:
        if _being_cancelled():
            raise  # someone is cancelling the run: not a tool failure
        # The tool awaited something that other code cancelled. Left to propagate, it would
        # end the call with no result, so the agent would run it again and again.
        logger.warning("tool %r raised CancelledError", t.name, exc_info=True)
        message = (
            "CancelledError: the tool was cancelled from inside. Something it awaited was "
            "cancelled; the run was not."
        )
        raise _cut_off(t, "exception", message) from None


def _being_cancelled() -> bool:
    """True when the task running the call is being cancelled (``task.cancel()``), as
    opposed to a CancelledError that came out of the tool on its own."""
    task = asyncio.current_task()
    return task is None or task.cancelling() > 0


def _cut_off(t: Tool, kind: ToolErrorKind, message: str) -> ToolFailure:
    """The failure for a call that was stopped before it returned. A read-only call can just
    be made again. A side-effecting one may still take effect (Python cannot stop a thread,
    and a request cannot be unsent), so its outcome is unknown."""
    if t.side_effect:
        return OutcomeUnknown(f"{message} {_MAY_HAVE_HAPPENED}", kind=kind)
    return ToolFailure(kind, message)


def _failure_text(tool_name: str, failure: ToolFailure) -> tuple[str, ToolErrorKind]:
    """A ToolFailure as the text and kind of a result. A kind the log does not accept is
    reported as ``exception``, and the text keeps the kind the tool meant."""
    message = _safe_str(failure)
    kind = _ERROR_KINDS.get(failure.kind) if isinstance(failure.kind, str) else None
    if kind is not None:
        return f"Error ({kind}): {message}", kind
    logger.warning(
        "tool %r raised ToolFailure with kind %r, so it is reported as 'exception'. "
        "Use one of: %s.",
        tool_name,
        failure.kind,
        ", ".join(_ERROR_KINDS),
    )
    return f"Error (exception): {_safe_str(failure.kind)}: {message}", "exception"


def _exception_text(exc: BaseException) -> str:
    """``Type: message`` for the model, the message cut to 2,000 characters."""
    detail = clean_text(_safe_str(exc))[:_ERROR_DETAIL_CHARS]
    return f"{type(exc).__name__}: {detail}"


def _safe_str(value: object) -> str:
    """``str(value)``, else ``repr(value)``, else a fixed text: this never raises. Some
    objects' ``__str__`` reads attributes that only some code paths set."""
    renderers: tuple[Callable[[object], str], ...] = (str, repr)
    for render in renderers:
        with contextlib.suppress(Exception):
            return render(value)
    return f"<unprintable {type(value).__name__} object>"


_tool_pool: ThreadPoolExecutor | None = None
_tool_pool_lock = threading.Lock()


def _tool_threads() -> ThreadPoolExecutor:
    """The pool that runs sync tools: one per process, created on first use.

    It is not asyncio's default pool, for two reasons. ``asyncio.run()`` waits for the
    default pool's threads when it closes the loop (for up to 300 s, and without limit on
    Python 3.11), and the journal's file writes run there too. A sync tool that hangs would
    hold up both.
    """
    global _tool_pool
    with _tool_pool_lock:
        if _tool_pool is None:
            _tool_pool = ThreadPoolExecutor(thread_name_prefix="meshloop-tool")
        return _tool_pool


async def _in_tool_thread(call: Callable[[], Any]) -> Any:
    """``call()`` on the tools' pool, with the caller's context variables, as
    ``asyncio.to_thread`` does on the default pool."""
    loop = asyncio.get_running_loop()
    in_context = functools.partial(contextvars.copy_context().run, call)
    return await loop.run_in_executor(_tool_threads(), in_context)


# ---- Attempts that outlived their deadline (ADR 0007) -------------------------------------
#
# Python cannot stop a thread, so a side-effecting sync tool that passes its timeout keeps
# running. While it runs, the agent must not start the same call again, nor accept a
# person's report of what it did. The tools record each such attempt here, by the call's
# idempotency key (unique per run and call), and the agent asks ``in_flight`` before it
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
    except ValueError:  # Python refuses to read an integer with too many digits
        raise ToolFailure(
            "bad_arguments",
            f"the arguments hold a number with more than {sys.get_int_max_str_digits()} "
            "digits, which cannot be read. Send a number that long as a string.",
        ) from None
    except RecursionError:
        raise ToolFailure(
            "bad_arguments",
            "the arguments are nested too deeply to read. Send a flatter JSON object.",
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


def _default_name(fn: Callable[..., Any]) -> str:
    """The function's ``__name__``. A partial or a callable object has none, so it needs name=."""
    name = getattr(fn, "__name__", None)
    if not isinstance(name, str):
        raise ConfigError(
            f"{type(fn).__name__} objects have no __name__ to name the tool after. Pass name=..."
        )
    return name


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
) -> tuple[type[BaseModel], dict[str, Any], str | None]:
    """The model that checks the arguments, its JSON schema, and the ToolContext parameter."""
    signature, hints = _signature_and_hints(fn, tool_name)
    pinned = _bound_keywords(fn)
    fields: dict[str, Any] = {}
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
            fields[pname] = _field(tool_name, pname, param, hint, param_docs.get(pname))
    model, schema = _build_model(tool_name, fields)
    return model, schema, ctx_param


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
    tool_name: str, pname: str, param: inspect.Parameter, hint: Any, description: str | None
) -> tuple[Any, Any]:
    """One pydantic field definition: the type, and the default (with a description)."""
    if hint is inspect.Parameter.empty:
        raise ConfigError(
            f"tool {tool_name!r}: parameter {pname!r} needs a type hint, "
            "so the schema can tell the model what to send"
        )
    default = ... if param.default is inspect.Parameter.empty else param.default
    return hint, Field(default, description=description) if description else default


def _build_model(tool_name: str, fields: dict[str, Any]) -> tuple[type[BaseModel], dict[str, Any]]:
    """The arguments model and its JSON schema. A type pydantic cannot describe is a
    ConfigError, so one ``except ConfigError`` catches every set-up mistake."""
    try:
        return _model_and_schema(f"{tool_name}_arguments", fields)
    except Exception as exc:
        raise _schema_error(tool_name, fields) from exc


def _model_and_schema(name: str, fields: dict[str, Any]) -> tuple[type[BaseModel], dict[str, Any]]:
    model = create_model(name, __config__=ConfigDict(extra="forbid"), **fields)
    return model, _clean_schema(model.model_json_schema())


def _schema_error(tool_name: str, fields: dict[str, Any]) -> ConfigError:
    """The ConfigError for a schema pydantic could not build. It names the parameter at
    fault, found by building each field alone."""
    for pname, spec in fields.items():
        try:
            _model_and_schema("probe", {pname: spec})
        except Exception:
            hint = spec[0]
            type_name = hint.__name__ if isinstance(hint, type) else repr(hint)
            return ConfigError(
                f"tool {tool_name!r}: parameter {pname!r} has type {type_name}, which the "
                "model cannot send as JSON. Use a JSON type (str, int, float, bool, a list, a "
                "dict or a pydantic model), or bind the value yourself with "
                f"functools.partial(fn, {pname}=...): a bound keyword is hidden from the model."
            )
    return ConfigError(f"tool {tool_name!r}: cannot build the JSON schema of its parameters")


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
