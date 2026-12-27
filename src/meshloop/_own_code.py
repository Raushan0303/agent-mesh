"""Reading the source of a tool's own functions, for ``_first_step`` and ``_call_effects``.

What a function does is read from its source, so the source must be the one that runs. A tool's own
is read when the tool is made (``remember``); that of a function it calls is compared with what runs,
since a deploy may have replaced the file in between. Nothing here runs any of the code.
"""

from __future__ import annotations

import ast
import functools
import inspect
import os
import sysconfig
import types
import weakref
from collections.abc import Iterator, Mapping, Sequence
from typing import Any, NamedTuple

Definition = ast.FunctionDef | ast.AsyncFunctionDef
NAMED = (ast.AsyncFunctionDef, ast.ClassDef, ast.FunctionDef)
COMPREHENSIONS = (ast.DictComp, ast.GeneratorExp, ast.ListComp, ast.SetComp)
_LOOPS = (ast.AsyncFor, ast.For, ast.While, *COMPREHENSIONS)


class Given(NamedTuple):
    """One place where a name is given a value."""

    value: ast.expr | None = None  # what it is given, when one expression says so
    part: bool = False  # not that, but something in it: ``for name in value``, ``a, b = value``
    entered: bool = False  # not that, but what entering it gives: ``with value as name``
    argument: ast.arg | None = None  # the caller gives the value
    caught: ast.expr | None = None  # the class of an ``except ... as name``


Bindings = Mapping[str, Sequence[Given]]


def bindings(definition: ast.AST) -> dict[str, list[Given]]:
    """The names that belong to a function, with each value that it gives them: twice for one in a
    loop, whose value at the end is not the one it had before. Not the globals that it changes; an
    outer function's name that is changed here, or one that an inner function changes, has a value
    more, which nobody saw."""
    given: dict[str, list[Given]] = {}
    not_its_own: set[str] = set()
    for node, in_a_loop in _inside(definition):
        times = 2 if in_a_loop or isinstance(node, ast.For | ast.AsyncFor) else 1
        for name, value in _gives(node):
            given.setdefault(name, []).extend([value] * times)
        if isinstance(node, ast.Global):
            not_its_own.update(node.names)
    for node in ast.walk(definition):
        for name in node.names if isinstance(node, ast.Nonlocal) else ():
            given.setdefault(name, []).extend([Given(), Given()])
    return {name: places for name, places in given.items() if name not in not_its_own}


def _gives(node: ast.AST) -> Iterator[tuple[str, Given]]:
    match node:
        case ast.Assign():
            for target in node.targets:
                yield from _gives_to(target, node.value)
        case ast.AnnAssign(value=ast.expr()) | ast.NamedExpr():
            yield from _gives_to(node.target, node.value)
        case ast.AugAssign():
            yield from _gives_to(node.target, node.value)
        case ast.For() | ast.AsyncFor() | ast.comprehension():
            yield from _gives_to(node.target, node.iter, part=True)
        case ast.withitem(optional_vars=ast.Name(id=name)):
            yield name, Given(node.context_expr, entered=True)
        case ast.withitem(optional_vars=ast.expr()):
            yield from _gives_to(node.optional_vars, None)
        case ast.Delete():
            for target in node.targets:
                yield from _gives_to(target, None)
        case ast.arg():
            yield node.arg, Given(argument=node)
        case ast.FunctionDef() | ast.AsyncFunctionDef() | ast.ClassDef():
            yield node.name, Given()
        case ast.alias():
            yield node.asname or node.name.partition(".")[0], Given()
        case ast.ExceptHandler(name=str() as name):
            yield name, Given(caught=node.type)
        case ast.MatchAs(name=str() as name) | ast.MatchStar(name=str() as name):
            yield name, Given()
        case ast.MatchMapping(rest=str() as name):
            yield name, Given()


def _gives_to(
    target: ast.expr | None, value: ast.expr | None, *, part: bool = False
) -> Iterator[tuple[str, Given]]:
    if isinstance(target, ast.Name):
        yield target.id, Given(value, part)
    elif isinstance(target, ast.Tuple | ast.List):
        for each in target.elts:
            yield from _gives_to(each, value, part=True)
    elif isinstance(target, ast.Starred):
        yield from _gives_to(target.value, value, part=True)


def returns(definition: Definition) -> list[ast.expr | None] | None:
    """What a function gives back, or None for a generator. None in the list for a bare
    ``return``."""
    nodes = [node for node, _ in _inside(definition)]
    if any(isinstance(node, ast.Yield | ast.YieldFrom) for node in nodes):
        return None
    return [node.value for node in nodes if isinstance(node, ast.Return)]


def _inside(definition: ast.AST) -> Iterator[tuple[ast.AST, bool]]:
    """The nodes of a function in their order, each with whether it is in a loop. Without those of
    the functions and classes defined in it."""
    todo = [(node, False) for node in reversed(list(ast.iter_child_nodes(definition)))]
    while todo:
        node, in_a_loop = todo.pop()
        yield node, in_a_loop
        if not isinstance(node, (*NAMED, ast.Lambda)):
            again = in_a_loop or isinstance(node, _LOOPS)
            todo += [(each, again) for each in reversed(list(ast.iter_child_nodes(node)))]


# ---- The source of a function -------------------------------------------------------------------


def read_function(code: types.CodeType) -> Definition | None:
    """The source of a running function, with the line numbers of its file. None when it cannot be
    read, or is not what runs: a deploy may have replaced the file since it was loaded."""
    if code not in _definitions:
        try:
            _definitions[code] = _read(code)
        except (OSError, SyntaxError, TypeError, ValueError):
            _definitions[code] = None
    return _definitions[code]


def remember(function: Any) -> None:
    """Read the source of a tool now, while it is surely the one that was loaded."""
    code = getattr(function, "__code__", None)
    if not isinstance(code, types.CodeType):
        return
    try:
        text = inspect.getsource(code)
        indented = text[:1].isspace()  # kept, so that a column is what it is in the file
        found = ast.parse("if 1:\n" + text if indented else text).body[0]
    except (OSError, SyntaxError, TypeError, ValueError):
        return
    definition = found.body[0] if isinstance(found, ast.If) else found
    if isinstance(definition, Definition):
        ast.increment_lineno(definition, code.co_firstlineno - (2 if indented else 1))
        _definitions[code] = definition


_definitions: weakref.WeakKeyDictionary[types.CodeType, Definition | None] = (
    weakref.WeakKeyDictionary()
)


def _read(code: types.CodeType) -> Definition | None:
    text = "".join(inspect.findsource(code)[0])
    if not _holds(compile(text, code.co_filename, "exec", dont_inherit=True), code):
        return None
    tree = ast.parse(text)
    if code.co_name == "<lambda>":
        return _read_lambda(tree, code)
    for node in ast.walk(tree):
        if isinstance(node, Definition) and node.name == code.co_name:
            first = min(each.lineno for each in (node, *node.decorator_list))
            if first == code.co_firstlineno:
                return node
    return None


def _read_lambda(tree: ast.Module, code: types.CodeType) -> Definition | None:
    """A lambda as the function that it is short for. None when its line has another one."""
    lambdas = [node for node in ast.walk(tree) if isinstance(node, ast.Lambda)]
    here = [node for node in lambdas if node.lineno == code.co_firstlineno]
    if len(here) != 1:
        return None
    [found] = here
    result = ast.copy_location(ast.Return(found.body), found.body)
    function = ast.FunctionDef("<lambda>", found.args, [result], [])
    return ast.copy_location(function, found)


def _holds(module: types.CodeType, code: types.CodeType) -> bool:
    inner = (each for each in module.co_consts if isinstance(each, types.CodeType))
    return any(each == code or _holds(each, code) for each in inner)


# ---- Whose code it is ---------------------------------------------------------------------------


def is_own(file: str, package: str, home: str) -> bool:
    """Whether code is the application's own, which may do several things in one function. Of an
    installed package, one call is taken for one step."""
    return package == home or not (_is_installed(file) or package == "meshloop")


def _is_installed(file: str) -> bool:
    parts = file.replace("\\", "/").split("/")
    if file.startswith("<frozen") or "site-packages" in parts or "dist-packages" in parts:
        return True
    return any(os.path.realpath(file).startswith(folder + os.sep) for folder in _standard_library())


@functools.cache
def _standard_library() -> frozenset[str]:
    paths = sysconfig.get_paths()
    return frozenset(os.path.realpath(paths[name]) for name in ("stdlib", "platstdlib"))
