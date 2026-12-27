"""Whether a tool failed before it did anything: in its first checks, or in its first act.

A ``ValueError`` proves nothing by its type: a tool raises one for a bad amount before it
charges, and ``int()`` raises one for a reply it cannot read, after the charge. Where it was
raised does prove something. A tool that opens with

    if cents <= 0:
        raise ValueError("the amount must be positive")

has done nothing when that line fails, because it has called nothing yet. So when a tool is
made, its source is read once, up to the first statement that could act: one that uses anything
but the tool's own arguments and names, plain data and the few functions below, or that awaits,
imports, opens a ``with`` block or stores into something. An exception from a line before that
statement did nothing.

The first act itself can prove something too. ``open(path, "w")`` that raises
``FileNotFoundError`` was refused by the system and wrote nothing. That holds where the file
operation is the only thing the statement does and nothing before it could act; the same error
from a receipt that is written after a charge says nothing about the charge. Nor does one from
``with session, open(...)``: entering the session may have been the charge.

It keeps to the safe side:

* A method is known by its name only, and names are shared: ``count`` and ``replace`` are
  harmless on a string, ``Path.replace`` moves a file, and ``index`` of a search client writes a
  document. So a method is a check only on what is surely JSON data: an argument annotated as
  such, or something made from those alone. Never on a global, whose value can change.
* Reading can act too: a property, an index or ``str()`` runs code of the object's class. So a
  global, or an attribute of a module, may be used only if it is plain data, a path, or one of the
  functions below.
  An argument may be looked at freely: it is what the model's JSON became.
* A global that is None or empty when the tool is made is a place for something that comes later,
  such as a client, so using it ends the checks.
* A call to a helper of the tool's own ends them, and source that cannot be read (code from
  ``exec``, a function inside a decorator's wrapper) has none.

The exception is then unclear, and the author can say more with ``NothingDone``.
"""

from __future__ import annotations

import ast
import builtins
import datetime
import decimal
import inspect
import json
import math
import os
import pathlib
import re
import textwrap
import types
import typing
import uuid
from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass
from types import CodeType, FrameType
from typing import Any

from pydantic.fields import FieldInfo
from pydantic_core import PydanticUndefined, to_json


@dataclass(frozen=True, slots=True)
class FirstChecks:
    """What was read from a tool's source."""

    code: CodeType
    acts_at: int  # the line of its first statement that could act
    # The lines of that statement when all it does is one file operation; else empty.
    file_operation: range


@dataclass(slots=True)
class _Names:
    """What the names of a tool stand for, up to the statement being read."""

    own: set[str]  # its arguments and variables
    data: set[str]  # those of them that surely hold JSON data
    outside: Mapping[str, Any]  # its globals and the builtins


_FUNCTIONS = frozenset([json.dumps, json.loads]) | frozenset(
    getattr(builtins, name)
    for name in [
        "abs",
        "all",
        "any",
        "bool",
        "bytes",
        "dict",
        "divmod",
        "enumerate",
        "float",
        "frozenset",
        "int",
        "isinstance",
        "issubclass",
        "len",
        "list",
        "max",
        "min",
        "range",
        "repr",
        "reversed",
        "round",
        "set",
        "sorted",
        "str",
        "sum",
        "tuple",
        "type",
        "zip",
    ]
)
# Of these, every function counts: re.fullmatch, math.isnan, date.fromisoformat.
_LIBRARIES = (
    math,
    re,
    datetime.date,
    datetime.datetime,
    datetime.timedelta,
    decimal.Decimal,
    uuid.UUID,
)
# Methods of the values that JSON arguments become.
_METHODS = frozenset(
    [
        "casefold",
        "count",
        "date",
        "encode",
        "endswith",
        "find",
        "get",
        "index",
        "isalnum",
        "isalpha",
        "isdecimal",
        "isdigit",
        "isnumeric",
        "isoformat",
        "items",
        "join",
        "keys",
        "lower",
        "lstrip",
        "partition",
        "removeprefix",
        "removesuffix",
        "replace",
        "rpartition",
        "rstrip",
        "split",
        "splitlines",
        "startswith",
        "strip",
        "upper",
        "values",
        "weekday",
    ]
)
_ACTS = (
    ast.AsyncFor,
    ast.AsyncFunctionDef,
    ast.AsyncWith,
    ast.Await,
    ast.ClassDef,
    ast.Delete,
    ast.FunctionDef,
    ast.Global,
    ast.Import,
    ast.ImportFrom,
    ast.Lambda,
    ast.Match,  # its patterns store names, in ways that are not followed here
    ast.Nonlocal,
    ast.With,
    ast.Yield,
    ast.YieldFrom,
)


# The types whose values, as JSON arguments become them, have only harmless methods.
_DATA = frozenset(
    [
        Any,
        None,
        bool,
        bytes,
        datetime.date,
        datetime.datetime,
        datetime.timedelta,
        decimal.Decimal,
        dict,
        float,
        frozenset,
        int,
        list,
        set,
        str,
        tuple,
        types.NoneType,
        uuid.UUID,
    ]
)
_HOLDS_DATA = frozenset(
    [typing.Union, types.UnionType, list, dict, tuple, set, frozenset]  # when what is in it is
)
# The errors with which the system refuses a file operation, and what may raise them: ``open``,
# and these functions of os, pathlib and subprocess. Each does one thing, unlike shutil's,
# ``os.makedirs`` or ``Path.copy``, which stop in the middle.
_FILE_ERRORS = (
    FileNotFoundError,
    PermissionError,
    FileExistsError,
    NotADirectoryError,
    IsADirectoryError,
)
_FILE_OPERATIONS = frozenset(
    [
        "Popen",
        "check_call",
        "check_output",
        "link",
        "mkdir",
        "open",
        "remove",
        "rename",
        "replace",
        "rmdir",
        "run",
        "symlink",
        "touch",
        "truncate",
        "unlink",
        "write_bytes",
        "write_text",
    ]
)
_MADE_LATER = object()  # stands for a default that a factory makes: not surely data
_REPEATS = (ast.DictComp, ast.GeneratorExp, ast.ListComp, ast.SetComp)


def first_checks(fn: Callable[..., Any]) -> FirstChecks | None:
    """The first checks of ``fn``, or None when its source cannot be read."""
    code = getattr(fn, "__code__", None)
    if not isinstance(code, CodeType):  # a partial, a callable object
        return None
    try:
        source = textwrap.dedent(inspect.getsource(code))
        [function] = ast.parse(source).body
    except (OSError, TypeError, ValueError, SyntaxError):
        return None
    if not isinstance(function, ast.FunctionDef | ast.AsyncFunctionDef):  # a lambda
        return None
    names = _names_at_the_start(fn, code, function)
    before = code.co_firstlineno - 1  # line 1 of the source is this line of its file
    for index, statement in enumerate(function.body):
        names = _after(statement, names)
        if not _only_looks(statement, names):
            following = function.body[index + 1 : index + 2]
            lines = _file_operation(statement, following, names)
            return FirstChecks(
                code,
                before + statement.lineno,
                range(before + lines.start, before + lines.stop),
            )
    return FirstChecks(code, before + len(source.splitlines()) + 1, range(0))


def did_nothing_yet(checks: FirstChecks | None, exc: BaseException) -> bool:
    """Whether ``exc`` came from a line of the tool's first checks, or from the system refusing
    the file operation that is the first thing it does."""
    if checks is None:
        return False
    steps = [(step.tb_frame, step.tb_lineno) for step in _steps(exc)]
    own = [index for index, (frame, _) in enumerate(steps) if frame.f_code is checks.code]
    if not own:
        return False
    line = steps[own[0]][1]
    if line < checks.acts_at:
        return True
    below = [frame for frame, _ in steps[own[0] + 1 :]]
    return line in checks.file_operation and isinstance(exc, _FILE_ERRORS) and _is_one_act(below)


def _steps(exc: BaseException) -> Iterator[types.TracebackType]:
    step = exc.__traceback__
    while step is not None:
        yield step
        step = step.tb_next


def _is_one_act(below: list[FrameType]) -> bool:
    """Whether the error came from the one operation that the tool's line names: straight from
    the system, or through pathlib or subprocess. A function that comes twice is
    ``Path.mkdir(parents=True)``, which had perhaps made some of the parents. (Two functions of
    one name are not: Python 3.13 has a ``write_text`` that calls its base class's.)"""
    functions = [frame.f_code for frame in below]
    modules = {str(frame.f_globals.get("__name__", "")).partition(".")[0] for frame in below}
    return modules <= {"pathlib", "subprocess"} and len(set(functions)) == len(functions)


def _names_at_the_start(
    fn: Callable[..., Any], code: CodeType, function: ast.FunctionDef | ast.AsyncFunctionDef
) -> _Names:
    outside = {**vars(builtins), **getattr(fn, "__globals__", {})}
    for name in code.co_freevars:  # an enclosing function's names: their values can change
        outside.pop(name, None)
    try:
        hints = typing.get_type_hints(fn, include_extras=True)
    except Exception:  # a name that only a type checker can see
        hints = {}
    # A default is passed as it is, whatever the annotation says: a client, a function to call.
    given = {
        name: _default(parameter)
        for name, parameter in inspect.signature(fn, follow_wrapped=False).parameters.items()
    }
    arguments = {node.arg for node in ast.walk(function.args) if isinstance(node, ast.arg)}
    hidden = {n for n, default in given.items() if _hides_an_object(default)}
    for name in hidden:  # not the global of the same name either
        outside.pop(name, None)
    return _Names(
        own=arguments - hidden,
        data={
            name
            for name, default in given.items()
            if name in hints and _holds_data(hints[name]) and _is_scalar_or_none(default)
        },
        outside=outside,
    )


def _hides_an_object(default: object) -> bool:
    """Whether an argument's default is a function, or something that is no JSON, such as a
    client. ``Any`` lets one through."""
    if callable(default):
        return True
    try:
        to_json(default)
    except ValueError:  # PydanticSerializationError
        return default is not _MADE_LATER
    return False


def _default(parameter: inspect.Parameter) -> object:
    """None when there is no default, and ``_MADE_LATER`` when a factory makes it."""
    default = parameter.default
    if isinstance(default, FieldInfo):
        default = _MADE_LATER if default.default_factory is not None else default.default
    return None if default is parameter.empty or default is PydanticUndefined else default


def _holds_data(annotation: Any) -> bool:
    origin = typing.get_origin(annotation)
    if origin is None:
        return annotation is Ellipsis or _is_one_of(annotation, _DATA)
    if origin is typing.Literal:
        return True
    inside = typing.get_args(annotation)
    if origin is typing.Annotated:  # a validator in it can make anything of the value
        return _holds_data(inside[0]) and all(map(_only_describes, inside[1:]))
    return _is_one_of(origin, _HOLDS_DATA) and all(map(_holds_data, inside))


def _only_describes(note: object) -> bool:
    """A text, a ``Field(...)``, or a bound such as ``annotated_types.Gt(0)``."""
    package = type(note).__module__.partition(".")[0]
    return isinstance(note, str | FieldInfo) or package == "annotated_types"


def _is_one_of(value: object, known: Iterable[object]) -> bool:
    return any(value is each for each in known)


def _after(statement: ast.stmt, names: _Names) -> _Names:
    """The names once ``statement`` has stored what it stores: data, where all that it is made of
    is data. A name that held something else stays what it was, since the store may be in a branch
    that is not taken."""
    stored = _stored(statement)
    made_from = list(_made_from(statement))
    was_not_data = names.own - names.data
    known = {name for targets, _ in made_from for name in targets}
    after = _Names(names.own | stored, names.data | (stored & known) - was_not_data, names.outside)
    # One of these may be made of another, in any order (a loop): drop names until none is left
    # that is made of something unknown.
    while unsure := {
        name
        for targets, source in made_from
        if not _is_made_of_data(source, after)
        for name in targets & after.data
    }:
        after.data -= unsure
    after.data -= stored - known
    return after


def _made_from(statement: ast.stmt) -> Iterator[tuple[set[str], ast.AST]]:
    """The names that each part of ``statement`` stores, and what their values are made of."""
    for node in ast.walk(statement):
        if isinstance(node, ast.Assign):
            yield {name for target in node.targets for name in _stored(target)}, node.value
        elif isinstance(node, ast.For | ast.comprehension):
            yield _stored(node.target), node.iter
        elif isinstance(node, ast.AnnAssign | ast.NamedExpr) and node.value is not None:
            yield _stored(node.target), node.value
        elif isinstance(node, ast.AugAssign):
            yield _stored(node.target), node.value  # and of itself: it stays what it was if not


def _is_data(name: str, names: _Names) -> bool:
    if name in names.own:
        return name in names.data
    value = names.outside.get(name)
    return _is_function(value) or _is_library(value) or _is_error(value)


def _stored(part: ast.AST) -> set[str]:
    return {
        node.id
        for node in ast.walk(part)
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store)
    }


def _only_looks(statement: ast.stmt, names: _Names) -> bool:
    """Whether running ``statement`` can change nothing outside the tool."""
    nodes = list(ast.walk(statement))
    for node in nodes:
        if isinstance(node, _ACTS):
            return False
        if isinstance(node, ast.Attribute | ast.Subscript) and not isinstance(node.ctx, ast.Load):
            return False
        if isinstance(node, ast.Call) and not _is_harmless(node.func, names):
            return False
    return _reads_only_known(nodes, names)


def _reads_only_known(nodes: list[ast.AST], names: _Names) -> bool:
    """Whether reading what ``nodes`` name runs no code that is not known here. What they call
    is looked at elsewhere."""
    called = {id(node.func) for node in nodes if isinstance(node, ast.Call)}
    return all(_is_known(node, names) for node in nodes if id(node) not in called)


def _is_known(node: ast.AST, names: _Names) -> bool:
    if isinstance(node, ast.Name):
        return node.id in names.own or _is_plain(names.outside.get(node.id))
    if isinstance(node, ast.Attribute) and isinstance(_means(node.value, names), types.ModuleType):
        return _is_plain(_means(node, names))
    return True


def _file_operation(statement: ast.stmt, following: list[ast.stmt], names: _Names) -> range:
    """The lines of ``statement``, or of the first line of a ``with``, when all it does is one
    file operation. Empty when it may do more, or shares a line with what follows it."""
    does: list[ast.AST]
    if isinstance(statement, ast.With) and len(statement.items) == 1:
        does, following = list(statement.items), statement.body
        last = max(getattr(node, "end_lineno", 0) for item in does for node in ast.walk(item))
    elif isinstance(statement, ast.Expr | ast.Assign | ast.AnnAssign | ast.Return):
        does, last = [statement], statement.end_lineno or statement.lineno
    else:
        return range(0)
    nodes = [node for part in does for node in ast.walk(part)]
    acts = [n for n in nodes if isinstance(n, ast.Call) and not _is_harmless(n.func, names)]
    if len(acts) != 1 or any(isinstance(node, (*_ACTS, *_REPEATS)) for node in nodes):
        return range(0)
    if not _names_a_file_operation(acts[0].func, names) or not _reads_only_known(nodes, names):
        return range(0)
    if following and following[0].lineno <= last:
        return range(0)
    return range(statement.lineno, last + 1)


def _names_a_file_operation(called: ast.expr, names: _Names) -> bool:
    if _means(called, names) is open:
        return True
    return isinstance(called, ast.Attribute) and called.attr in _FILE_OPERATIONS


def _is_plain(value: object) -> bool:
    """Data, a path, or one of the functions, classes and modules that a check may use. Not None
    or an empty collection: something else may take its place, or come into it."""
    if isinstance(value, dict):
        return bool(value) and _all_scalars(value.keys()) and _all_scalars(value.values())
    if isinstance(value, list | tuple | set | frozenset):
        return bool(value) and _all_scalars(value)
    if isinstance(value, types.ModuleType) or value is pathlib.Path or value is os.environ:
        return True  # what is done with it is looked at where it is called or read
    if type(value) is type(pathlib.Path()):  # not a subclass, whose "/" could do anything
        return True
    return _is_scalar(value) or _is_function(value) or _is_library(value) or _is_error(value)


def _all_scalars(values: Iterable[object]) -> bool:
    return all(map(_is_scalar, values))


def _is_scalar(value: object) -> bool:
    return isinstance(value, str | bytes | int | float | decimal.Decimal)


def _is_scalar_or_none(value: object) -> bool:
    return value is None or _is_scalar(value)


def _is_function(value: object) -> bool:
    return _is_one_of(value, _FUNCTIONS)


def _is_library(value: object) -> bool:
    return _is_one_of(value, _LIBRARIES)


def _is_error(value: object) -> bool:
    return isinstance(value, type) and issubclass(value, BaseException)


def _is_harmless(called: ast.expr, names: _Names) -> bool:
    """Whether calling this does nothing but compute."""
    value = _means(called, names)
    # Path(...) only makes a name; what the methods of a path do is another matter.
    if _is_function(value) or _is_library(value) or _is_error(value) or value is pathlib.Path:
        return True
    if not isinstance(called, ast.Attribute):
        return False
    of = called.value
    return _is_library(_means(of, names)) or (
        called.attr in _METHODS and _is_made_of_data(of, names)
    )


def _means(expression: ast.expr, names: _Names) -> object:
    """What a global, or an attribute of a module, is: ``re``, ``json.dumps``. None for
    anything else."""
    if isinstance(expression, ast.Name) and expression.id not in names.own:
        return names.outside.get(expression.id)
    if isinstance(expression, ast.Attribute):
        module = _means(expression.value, names)
        if isinstance(module, types.ModuleType):
            return vars(module).get(expression.attr)  # getattr could import something
    return None


def _is_made_of_data(value: ast.AST, names: _Names) -> bool:
    used = (node.id for node in ast.walk(value) if isinstance(node, ast.Name))
    return all(_is_data(name, names) for name in used)
