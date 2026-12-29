"""How much a piece of a tool's code can do to the outside world: nothing, one act, or more.

``_first_step`` asks this about what a tool ran before it failed. The answer comes from the source
and from the objects themselves: while an error is judged, the frames it came through still hold the
tool's variables, so ``client.post`` is known to be httpx's, and ``price_of`` the function in your
module, which is read too. The rule is short: **what is not known to be harmless acts**, and what is
not known at all may act more than once. So the lists below are lists of what is harmless:

* functions that compute, format, log, wait or read a clock (``_PURE``, ``_HARMLESS``), and the
  methods of plain data and of answers that have come. ``print``, ``json.dump``, ``csv`` and
  ``redirect_stdout`` are harmless only on the screen or on a file in memory: any other file may
  lead to another program;
* making an object of an installed package's class, such as ``httpx.Client()``, which has sent
  nothing yet, or of a class of your own whose ``__init__`` does nothing that counts;
* looking: GET, HEAD and OPTIONS of a known HTTP client, which by the HTTP standard change nothing
  (RFC 9110, 9.2.1), connecting, signing in to a mail server, and one plain SELECT of ``sqlite3``
  that is written in the call. All else that a tool does with a database acts.

It would rather ask a person than guess:

* a variable that is given a value twice, or in a loop, stands for nothing known: at the end it does
  not hold what it held before. The same goes for a function or an object of your own that another
  object holds (``order.state``), for one in a table, and for an object of your own that a class or
  a module holds (``settings.gateway``). None or a word where an object was used says nothing of
  that object (``self.gateway = None``);
* a function that acts and is *named* without being called, as in ``map(charge, cards)`` or
  ``Thread(target=charge)``, may run many times. Only ``asyncio.to_thread`` runs it once;
* an object of your own whose ``__iter__``, ``__exit__``, ``__await__`` or other special method acts
  counts wherever it is named, since a line that runs one does not say so.

* something added to a list or a deque that was there before the call may be sent by whoever empties
  it. One that the call made itself is its own.

Taken at their word: one call of an installed package is one act; ``raise_for_status()`` and the
methods that only text has (``strip``) are harmless on any object; and what goes into a dictionary, a
set or an attribute is a note or a cache, which nobody sends. Not seen: what an operator or an
attribute does on an object that is not known, what a pydantic validator of your own does, and what
is attached to a client (a hook, a method of your own subclass) or to a connection of ``sqlite3``.
"""

from __future__ import annotations

import ast
import asyncio
import builtins
import collections
import contextlib
import csv
import dataclasses
import datetime
import decimal
import enum
import functools
import inspect
import io
import itertools
import json
import operator
import pathlib
import re
import sys
import types
import uuid
from collections.abc import Callable, Iterable, Iterator, Mapping
from email.generator import BytesGenerator, DecodedGenerator, Generator
from typing import Any

from ._own_code import NAMED, Bindings, Definition, Given, bindings, is_own, read_function, returns

UNKNOWN = object()  # what an expression stands for, or its kind, when that is not known
# Kinds of objects that no single class says.
PLAIN = object()  # plain data, or the answer of a request, and all that is in it
HOLDER = object()  # a list or a table that may hold anything
LIBRARY = object()  # something an installed package gave: each call of it is one act

# fmt: off
CLIENTS = frozenset({
    "aiohttp", "http", "httpcore", "httpcore2", "httpx", "httpx2", "requests", "smtplib", "socket",
    "ssl", "urllib", "urllib3",
})
_HOLD_DATA = frozenset({  # the classes of these packages that only hold data; the others send
    "BaseHTTPResponse", "CaseInsensitiveDict", "ClientResponse", "Cookies", "HTTPHeaderDict",
    "HTTPMessage", "HTTPResponse", "Headers", "PreparedRequest", "QueryParams", "Request",
    "RequestsCookieJar", "Response", "URL", "addbase", "addinfo", "addinfourl",
})
LOOKS = frozenset(["get", "head", "options"])
_SIGNS_IN = frozenset({
    "auth", "connect", "create_connection", "ehlo", "ehlo_or_helo_if_needed", "helo", "login",
    "noop", "starttls",
})
_CONNECT_WHEN_MADE = frozenset(["LMTP", "SMTP", "SMTP_SSL"])
_SETTLES = frozenset({  # what a client does without asking the other side for anything
    "aclose", "aread", "build_request", "close", "getresponse", "json", "mount", "quit",
    "raise_for_status", "read", "set_debuglevel", "settimeout", "text",
})
_SENDS = frozenset(["delete", "patch", "post", "put", "request", "send"])  # one request each
_GIVE_AN_ANSWER = LOOKS | _SENDS | {"build_request", "getresponse", "json", "read", "stream", "urlopen"}

# Modules whose functions, and the methods of whose objects, only compute or say something.
_PURE = frozenset({
    "_collections_abc", "_csv", "_datetime", "_decimal", "_functools", "_hashlib", "_json",
    "_operator", "_random", "_struct", "base64", "binascii", "collections", "contextlib", "copy",
    "csv", "dataclasses",
    "datetime", "decimal", "email", "enum", "fractions", "functools", "hashlib", "hmac", "html",
    "itertools", "json", "logging", "loguru", "math", "mimetypes", "ntpath", "operator",
    "opentelemetry", "posixpath", "prometheus_client", "pydantic", "pydantic_core", "random", "re",
    "secrets", "sentry_sdk", "statistics", "string", "structlog", "struct", "textwrap", "time",
    "typing", "unicodedata", "uuid", "warnings", "zoneinfo",
})
_PURE_MODULES = frozenset(["urllib.parse", "meshloop.guard", "meshloop.net"])
# Of those, the ones that give back what they are given, or something in it.
_PASS_ON = frozenset({
    "_collections_abc", "_functools", "_operator", "_random", "collections", "contextlib", "copy",
    "dataclasses", "functools", "itertools", "operator", "pydantic", "random", "secrets",
    "statistics", "typing",
})
# Of the builtins, those that run what they are given, open something or ask somebody.
_RUNS = frozenset({
    "__import__", "aiter", "anext", "breakpoint", "eval", "exec", "input", "open",
})
_ASYNCIO = frozenset({  # only run, or wait for, the coroutines that the call names
    "acquire", "cancel", "create_task", "current_task", "done", "ensure_future", "exception",
    "gather", "get_event_loop", "get_running_loop", "locked", "release", "result", "run", "shield",
    "sleep", "timeout", "timeout_at", "to_thread", "wait", "wait_for",
})
_LOCKS = frozenset({
    "acquire", "current_thread", "get_ident", "is_set", "locked", "release", "wait", "wait_for",
})
_HARMLESS = {  # of these modules, the functions that change nothing outside this process
    "_asyncio": _ASYNCIO, "asyncio": _ASYNCIO,
    "_io": frozenset(["close", "getvalue", "read", "readline", "readlines", "seek", "tell"]),
    "_thread": _LOCKS, "threading": _LOCKS,
    "os": frozenset(["fspath", "getcwd", "getenv", "getpid", "urandom"]),
    "pathlib": frozenset({
        "absolute", "cwd", "exists", "expanduser", "glob", "is_dir", "is_file", "is_relative_to",
        "iterdir", "joinpath", "read_bytes", "read_text", "relative_to", "resolve", "stat",
        "with_name", "with_suffix",
    }),
}
_OF_TEXT = frozenset({  # only text has a method of this name
    "casefold", "endswith", "isalnum", "isalpha", "isdecimal", "isdigit", "isnumeric",
    "isoformat", "lower", "lstrip", "removeprefix", "removesuffix", "rpartition", "rstrip",
    "splitlines", "startswith", "strip", "upper",
})
_CALLED_BACK = frozenset({  # arguments of these names are functions
    "callback", "default", "default_factory", "key", "object_hook", "target",
})
_PLAIN_ARGUMENTS = frozenset(["Decimal", "bool", "bytes", "date", "datetime", "float", "int", "str"])
# fmt: on
_RUN_THEIR_FIRST = (
    *(map, filter, functools.reduce, itertools.starmap),
    *(itertools.dropwhile, itertools.filterfalse, itertools.takewhile),
)
_SAY_IT = frozenset(["logging", "loguru", "structlog"])  # ask an object for its text only
_NEVER_CALL_IT = (callable, id, isinstance, issubclass, repr, setattr, str, type)
_READING = frozenset(["r", "rb", "rt"])
# Of _PURE and the builtins, those that write to a file they are given, and where that stands: its
# place, if it has one, and its name.
_WRITE_TO: tuple[tuple[Any, int | None, str], ...] = (
    (print, None, "file"),
    (json.dump, 1, "fp"),
    (csv.writer, 0, "csvfile"),
    (csv.DictWriter, 0, "f"),
    (contextlib.redirect_stdout, 0, "new_target"),
    (contextlib.redirect_stderr, 0, "new_target"),
    *((each, 0, "outfp") for each in (Generator, BytesGenerator, DecodedGenerator)),
)
_ROWS = frozenset(["writeheader", "writerow", "writerows"])  # what a writer of csv does with it
_IN_MEMORY = (io.StringIO, io.BytesIO)
_ADDS = frozenset(["append", "appendleft", "extend", "extendleft", "insert"])
_LISTS = (list, collections.deque)
_FROM_IT = frozenset(["get", "pop", "popleft", "setdefault"])  # give what a table or a list holds
_ENTERED = CLIENTS | _PURE | _HARMLESS.keys() | {"builtins"}  # objects of these do nothing by it
# The last two: what pydantic and attrs have for __post_init__.
_MAKE = ("__new__", "__init__", "__post_init__", "model_post_init", "__attrs_post_init__")
_RUN_BY_NAME = frozenset(  # counted where they are called, or about annotations
    [*_MAKE, "__call__", "__init_subclass__", "__annotate__", "__annotate_func__"]
)
# One SELECT and no more. A parenthesis may call a function that the application gave SQLite, and so
# do REGEXP and MATCH.
_ONE_SELECT = re.compile(r"\s*select\b(?:(?!\b(?:into|match|regexp)\b)[^;(])*;?\s*", re.IGNORECASE)
_LOOPS = (ast.DictComp, ast.GeneratorExp, ast.ListComp, ast.SetComp, ast.While)
_SCALARS = (
    *(bool, bytes, float, int, str, types.NoneType, decimal.Decimal, uuid.UUID),
    *(datetime.date, datetime.datetime, datetime.timedelta),
)
_CONTAINERS = (dict, frozenset, list, set, tuple)
_OF_A_CONTAINER = frozenset(
    name for kind in (dict, list, set, collections.deque) for name in dir(kind)
)
_AT_MOST = 100_000  # values in one that are looked at


@dataclasses.dataclass(frozen=True, slots=True)
class Done:
    """What code may have done: ``acts``, 2 for more than one, and whether it asked a server for
    something that changes nothing."""

    acts: int = 0
    looks: bool = False

    def __add__(self, other: Done) -> Done:
        return Done(min(2, self.acts + other.acts), self.looks or other.looks)

    def again(self) -> Done:
        return self + self


NOTHING, A_LOOK, ONE, MANY = Done(), Done(looks=True), Done(1), Done(2)


def either(*ways: Done) -> Done:
    """Of branches, of which one ran."""
    return Done(max((w.acts for w in ways), default=0), any(w.looks for w in ways))


def _sum(each: Iterable[Done]) -> Done:
    return sum(each, NOTHING)


@dataclasses.dataclass(slots=True)
class Leads:
    """The call that an error came through on its way to another function of the tool's own. That
    function is judged by itself, so one call of it is not counted here."""

    to: types.CodeType
    at: tuple[int, int] | None  # where the call ends, when nothing stands between the two
    met: bool = False

    def is_from(self, call: ast.AST, function: Any = None) -> bool:
        here = (getattr(call, "end_lineno", 0), getattr(call, "end_col_offset", 0)) == self.at
        codes = [getattr(inspect.unwrap(each), "__code__", None) for each in _one_of(function)]
        found = not self.met and (here if self.at is not None else any(c is self.to for c in codes))
        self.met = self.met or found
        return found


@dataclasses.dataclass(slots=True)
class Scope:
    """What the names in a function's code stand for, and what its parts can do."""

    own: Bindings  # its arguments and variables, and what each is given
    values: Mapping[str, Any]  # what they hold; of a function that is not running, its arguments
    outside: Mapping[str, Any]  # its globals
    home: str  # the package of the tool: your code, wherever it is installed
    kinds: Mapping[str, Any] = dataclasses.field(default_factory=dict)  # of its arguments
    unsure: frozenset[str] = frozenset()  # names of the functions around it, given two values
    filled: frozenset[str] = frozenset()  # names of tables that it puts something in
    made: frozenset[int] = frozenset()  # the ids of what the functions around it made
    given: Mapping[str, tuple[Scope, ast.expr]] = dataclasses.field(default_factory=dict)
    # ... of a function that is not running: what its arguments are, and where that is written
    leads: Leads | None = None
    known: dict[Any, tuple[Done, Any]] = dataclasses.field(default_factory=dict)
    reading: set[Any] = dataclasses.field(default_factory=set)  # functions that are being read
    found: dict[ast.AST, Any] = dataclasses.field(default_factory=dict)  # kinds found before
    asking: set[Any] = dataclasses.field(default_factory=set)  # names whose kind is being found

    # ---- What an expression stands for. Nothing is run to find out.

    def value(self, node: ast.AST) -> Any:
        """The object, or ``UNKNOWN``."""
        if isinstance(node, ast.Constant):
            return node.value
        if isinstance(node, ast.Name):
            return self._value_of_name(node.id)
        if isinstance(node, ast.Attribute):
            return self._value_of_attribute(node)
        return UNKNOWN

    def _value_of_name(self, name: str) -> Any:
        places = self.own.get(name)
        if places is not None:
            return self.values.get(name, UNKNOWN) if len(places) == 1 else UNKNOWN
        if name in self.unsure:
            return UNKNOWN
        if name in self.values:  # of a function around it
            return self.values[name]
        found = self.outside.get(name, vars(builtins).get(name, UNKNOWN))
        return self._if_it_is_still(found, name)

    def _if_it_is_still(self, found: Any, name: str) -> Any:
        """``found``, but not a function of your own under another name, which may have taken the
        place of one that ran: ``STEP = charge``, and later ``STEP = note``. Nor None, which often
        takes the place of what was used: ``self.gateway = None``."""
        if found is None:
            return UNKNOWN
        function = self._own_function(found)
        return found if function is None or function.__name__ == name else UNKNOWN

    def _value_of_attribute(self, node: ast.Attribute) -> Any:
        owner = self.value(node.value)
        if _is_super(node.value) and "__class__" in self.values:
            made = self.values["__class__"]
            return getattr(super(made, made), node.attr, UNKNOWN)
        if owner is UNKNOWN:
            owner = self.kind(node.value)
            if not isinstance(owner, type):
                return UNKNOWN
        found = inspect.getattr_static(owner, node.attr, UNKNOWN)
        is_object = not isinstance(owner, type | types.ModuleType)
        of_class = inspect.getattr_static(type(owner), node.attr, None) if is_object else found
        if _is_a_method(of_class) and found is of_class:
            return self._if_it_is_still(_bound(found, owner, node.attr), node.attr)
        if isinstance(found, types.MemberDescriptorType) and is_object:  # of a class with __slots__
            found = getattr(owner, node.attr, UNKNOWN)
        if _is_computed(found) or (
            self._is_yours(found) if is_object else self._is_put_there(found)
        ):
            return UNKNOWN
        return self._if_it_is_still(found, node.attr)

    def _is_yours(self, held: Any) -> bool:
        """Whether ``held``, which an object holds, is a function or an object of your own: another
        may have been in its place when the tool used it."""
        is_function = isinstance(held, functools.partial) or inspect.isbuiltin(held)
        if is_function or self._own_function(held) is not None:
            return True
        return not isinstance(held, type) and self.is_own_class(type(held))

    def _is_put_there(self, held: Any) -> bool:
        """The same of ``held`` on a class or a module, whose functions and enum members stay."""
        return self.is_own_class(type(held)) and not isinstance(held, type | enum.Enum)

    def _own_function(self, called: Any) -> Any:
        """The function of your own behind ``called``: a method, one with a cache; or None."""
        if isinstance(called, functools._lru_cache_wrapper):
            called = called.__wrapped__
        if isinstance(called, types.MethodType):
            called = called.__func__
        if not isinstance(called, types.FunctionType):  # nor is it asked for an attribute
            return None
        own = is_own(called.__code__.co_filename, _package(called), self.home)
        return called if own else None

    def is_own_class(self, kind: Any) -> bool:
        if not isinstance(kind, type) or kind.__module__ == "builtins":
            return False
        file = str(getattr(sys.modules.get(kind.__module__), "__file__", None) or "")
        package = kind.__module__.partition(".")[0]
        if (
            not file and package in sys.stdlib_module_names
        ):  # built into Python: an open file, a lock
            return False
        return is_own(file, package, self.home)

    def _is_installed(self, kind: Any) -> bool:
        """Whether this is a class of an installed package, or of Python's library."""
        known = isinstance(kind, type) and kind.__module__ != "builtins"
        return known and not self.is_own_class(kind)

    # ---- The kind of an expression, by where it came from: a class, or one of the four above.

    def kind(self, node: ast.AST) -> Any:
        if node not in self.found:
            kind = self._find_kind(node)
            if self.asking:  # a part of a bigger question, which may have cut this one short
                return kind
            self.found[node] = kind
        return self.found[node]

    def _find_kind(self, node: ast.AST) -> Any:
        value = self.value(node) if not _is_super(node) else UNKNOWN
        if value is not UNKNOWN:
            found = _kind_of(value)
            is_filled = isinstance(node, ast.Name) and node.id in self.filled
            return HOLDER if is_filled and found is PLAIN else found
        match node:
            case ast.Name(id=name):
                return self._once(name, lambda: self._kind_of_name(name))
            case ast.JoinedStr() | ast.Compare():
                return PLAIN
            case ast.Lambda():
                return types.FunctionType  # what it does counts where it is written
            case ast.List() | ast.Set() | ast.Tuple():
                return self._holds(node.elts)
            case ast.Dict():
                return self._holds([*filter(None, node.keys), *node.values])
            case ast.ListComp() | ast.SetComp() | ast.GeneratorExp():
                return self._holds([node.elt])
            case ast.DictComp():
                return self._holds([node.key, node.value])
            case ast.Await() | ast.NamedExpr():
                return self.kind(node.value)
            case ast.IfExp():
                return _common(self.kind(each) for each in (node.body, node.orelse))
            case ast.BoolOp():
                return _common(self.kind(each) for each in node.values)
            case ast.BinOp():
                left = self.kind(node.left)
                return left if left is PLAIN or _module(left) == "pathlib" else UNKNOWN
            case ast.UnaryOp():
                return PLAIN if self.kind(node.operand) is PLAIN else UNKNOWN
            case ast.Attribute() | ast.Subscript():
                return self._kind_of_part(node)
            case ast.Call():
                return self._kind_of_call(node)
        return UNKNOWN

    def _holds(self, parts: Iterable[ast.expr]) -> Any:
        return PLAIN if all(self.kind(each) is PLAIN for each in parts) else HOLDER

    def _kind_of_name(self, name: str) -> Any:
        found = _common(self._kind_given(name, place) for place in self.own.get(name, ()))
        return HOLDER if name in self.filled and found is PLAIN else found

    def _kind_given(self, name: str, given: Given) -> Any:
        if given.value is not None:
            found = self.kind(given.value)
            if given.part:
                return PLAIN if found is PLAIN else self._kind_in(given.value)
            entered = found is PLAIN or _module(found).partition(".")[0] in CLIENTS
            return found if entered or not given.entered else UNKNOWN
        if given.caught is not None:  # an error of a client's, which holds the answer
            caught = given.caught
            classes = caught.elts if isinstance(caught, ast.Tuple) else [caught]
            return (
                PLAIN if all(_is_a_clients_error(self.value(each)) for each in classes) else UNKNOWN
            )
        if given.argument is None:
            return UNKNOWN
        plain = _names_plain_data(given.argument.annotation)
        return self.kinds.get(name, PLAIN if plain else UNKNOWN)

    def _kind_in(self, node: ast.expr) -> Any:
        """The kind of all that a list holds, when the code writes the list out."""
        if isinstance(node, ast.Name) and node.id not in self.filled:
            [place, *others] = self.own.get(node.id) or [Given()]
            listed = place.value
            if listed is not None and not (place.part or place.entered or others):
                return self._once(node.id, lambda: self._kind_in(listed))
        if isinstance(node, ast.List | ast.Set | ast.Tuple):
            return _common(map(self.kind, node.elts))
        return self.kind(node.elt) if isinstance(node, ast.ListComp | ast.SetComp) else UNKNOWN

    def _kind_of_part(self, node: ast.Attribute | ast.Subscript) -> Any:
        owner = self.kind(node.value)
        if owner is PLAIN or owner is LIBRARY:
            return owner
        if isinstance(node, ast.Attribute) and self.is_own_class(owner):
            getter = _getter(owner, node.attr)
            return self._kind_returned(getter, node) if getter is not None else UNKNOWN
        name = node.attr if isinstance(node, ast.Attribute) else ""
        if _module(owner).partition(".")[0] in CLIENTS and name in ("cookies", "headers", "params"):
            return PLAIN
        return LIBRARY if self._is_installed(owner) else UNKNOWN

    def _kind_of_call(self, call: ast.Call) -> Any:
        called = self.value(call.func)
        method = call.func if isinstance(call.func, ast.Attribute) else None
        owner = self.kind(method.value) if method is not None else UNKNOWN
        if owner is PLAIN:
            return PLAIN
        if called is UNKNOWN:
            if method is not None and method.attr in _SENDS | _OF_TEXT:
                return PLAIN
            return LIBRARY if owner is LIBRARY else UNKNOWN
        package = _package(called)
        if call.args and (called is functools.partial or called is functools.cmp_to_key):
            return self.kind(call.args[0])  # the function that it runs
        if call.args and called is operator.methodcaller:
            return types.FunctionType if self.value(call.args[0]) in _OF_TEXT else UNKNOWN
        if called is csv.writer and self._leads_out(called, call):
            return type(csv.writer(io.StringIO()))
        if isinstance(called, type):
            return self._kind_made(called, call)
        if self._own_function(called) is not None:
            return self._kind_returned(called, call)
        if package == "builtins":
            return PLAIN if called in (open, len, repr, format, round, sum) else UNKNOWN
        if package in ("asyncio", "_asyncio"):
            waits = called in (asyncio.wait_for, asyncio.shield) and call.args
            return self.kind(call.args[0]) if waits else UNKNOWN
        name = str(getattr(called, "__name__", ""))
        if name == "execute" and self._reads_a_database(name, call):
            return sys.modules["sqlite3"].Cursor
        hooked = any(each.arg in _CALLED_BACK | {"cls"} for each in call.keywords)
        if name.startswith("model_dump"):
            return PLAIN
        if package in _PASS_ON or hooked or not inspect.isroutine(called):
            return UNKNOWN
        if package == "pathlib":
            return PLAIN if name.startswith(("exists", "is_", "read_", "stat")) else pathlib.Path
        if package in _PURE | _HARMLESS.keys() or _module(called) == "urllib.parse":
            return PLAIN
        return PLAIN if package in CLIENTS and name in _GIVE_AN_ANSWER else LIBRARY

    def _kind_made(self, kind: type, call: ast.Call) -> Any:
        if kind in _SCALARS or _holds_data(kind):
            return PLAIN
        if kind is csv.DictWriter and not self._leads_out(kind, call):
            return PLAIN
        if kind in _CONTAINERS or kind.__module__ in ("builtins", "collections"):
            return self._holds(call.args) if kind in _CONTAINERS else HOLDER
        return UNKNOWN if kind.__module__ == "contextlib" else kind

    def _kind_returned(self, called: Any, node: ast.AST) -> Any:
        function = self._own_function(called)
        definition = read_function(function.__code__) if function is not None else None
        given = returns(definition) if definition is not None else None
        if definition is None or not given:
            return UNKNOWN
        inside = self._inside(function, definition, node, self._owner_of(called))
        # Its names are its own; a function that calls itself is asked once.
        inside.asking.update(each for each in self.asking if not isinstance(each, str))
        parts = [each for each in given if each is not None]
        return inside._once(function, lambda: _common(map(inside.kind, parts)))

    def _once(self, asked: Any, find: Callable[[], Any]) -> Any:
        """What ``find`` says of a name or a function, or ``UNKNOWN`` when that is being asked
        already: ``name = name.strip()``."""
        if asked in self.asking:
            return UNKNOWN
        self.asking.add(asked)
        kind = find()
        self.asking.discard(asked)
        return kind

    # ---- What code can do.

    def block(self, statements: Iterable[ast.stmt], *, left: bool = False) -> Done:
        """What statements may have done. ``left``: they may have been left in the middle; if
        not, what comes after them ran, so no branch that ends in ``return`` did."""
        return _sum(self._statement(each, left) for each in statements)

    def _statement(self, statement: ast.stmt, left: bool) -> Done:
        match statement:
            case ast.If():
                bodies = [statement.body, statement.orelse]
                return self.done(statement.test) + self._branches(bodies, left)
            case ast.Match():
                guards = [case.guard for case in statement.cases if case.guard is not None]
                bodies = [case.body for case in statement.cases]
                before = _sum(map(self.done, [statement.subject, *guards]))
                return before + self._branches(bodies, left)
            case ast.With() | ast.AsyncWith():  # one that swallows an error is left anywhere
                return _sum(map(self.done, statement.items)) + self.block(statement.body, left=True)
            case ast.Try() | ast.TryStar():
                after = [statement.orelse, *(handler.body for handler in statement.handlers)]
                return (
                    self.block(statement.body, left=True)
                    + self._branches(after, True)
                    + self.block(statement.finalbody, left=True)
                )
            case ast.For() | ast.AsyncFor():
                again = self._elsewhere()
                inside = again.block([*statement.body, *statement.orelse], left=True)
                return self.done(statement.iter) + self._going_over(statement) + inside.again()
        return self.done(statement)

    def _branches(self, bodies: Iterable[list[ast.stmt]], left: bool) -> Done:
        ran = (body for body in bodies if left or not body or not _ends(body[-1]))
        return either(*(self.block(body, left=left) for body in ran))

    def done(self, node: ast.AST) -> Done:
        """What ``node`` can do, with all of its parts."""
        match node:
            case ast.If() | ast.Match() | ast.With() | ast.AsyncWith() | ast.Try() | ast.TryStar():
                return self._statement(node, True)
            case ast.For() | ast.AsyncFor():
                return self._statement(node, True)
            case ast.Lambda():
                return self._elsewhere().done(node.body).again()
            case ast.IfExp():
                return self.done(node.test) + either(self.done(node.body), self.done(node.orelse))
            case ast.Call():
                return self._call(node)
            case ast.Name() | ast.Attribute():
                return self.parts(node) + self._named(node)
            case ast.Await() if _is_a_variable(node.value):
                unknown = self.kind(node.value) is UNKNOWN
                return self.parts(node) + (ONE if unknown else NOTHING)
            case ast.withitem():
                return self.parts(node) + self._entering(node.context_expr)
            case ast.comprehension():
                return self.parts(node) + self._going_over(node)
            case ast.Subscript() if not isinstance(node.ctx, ast.Load):
                return self.parts(node) + self._storing(node)
            case ast.AugAssign(op=ast.Add()):
                a_list = type(self._behind(node.target)) in _LISTS
                adds = a_list and not self._is_made(node.target)
                return self.parts(node) + (ONE if adds else NOTHING)
            case ast.Global() | ast.Nonlocal():
                return _sum(self._changing(name) for name in node.names)
        if isinstance(node, _LOOPS):
            return self._elsewhere().parts(node).again()
        return self._defining(node) if isinstance(node, NAMED) else self.parts(node)

    def parts(self, node: ast.AST) -> Done:
        return _sum(self.done(each) for each in ast.iter_child_nodes(node))

    def _elsewhere(self) -> Scope:
        """For code that may run again: each call of the function that failed counts."""
        return dataclasses.replace(self, leads=None)

    def _defining(self, node: ast.AST) -> Done:
        """What runs where a function or a class is defined: its decorators, the defaults of its
        arguments, and all of a class's body."""
        decorators = getattr(node, "decorator_list", [])
        ran = _sum(map(self.done, decorators))
        for each in decorators:
            if not isinstance(each, ast.Call):
                called = self.value(each)
                ran += MANY if called is UNKNOWN else self.calling(called, each)
        if isinstance(node, ast.ClassDef):
            return ran + _sum(map(self.done, [*node.bases, *node.keywords, *node.body]))
        return ran + self.done(node.args) if isinstance(node, Definition) else ran

    def _named(self, node: ast.Name | ast.Attribute) -> Done:
        """Of something that is named and not called: a function may be called by whoever gets it,
        a property runs, and so may a special method of your own object."""
        ran = self._computing(node) if isinstance(node, ast.Attribute) else NOTHING
        if not isinstance(node.ctx, ast.Load):
            return ran
        ran += self._adding(node).again()
        value = self.value(node)
        # A connection to SQLite can be called too: that only prepares a statement.
        if callable(value) and not _is_of_sqlite(type(value)):
            handed = self.calling(value, node)
            ran += handed.again()
        if not (isinstance(node, ast.Name) and node.id in self.own):  # those count where they start
            ran += self._going_on(value)
        return ran + self._special(self._kind_now(node), value)

    def _going_on(self, held: Any) -> Done:
        """Of a generator that began before the call, ``next(PAYMENTS)``: it goes on with its code,
        and how often is not known."""
        if not isinstance(held, types.GeneratorType | types.AsyncGeneratorType):
            return NOTHING
        of = "gi" if isinstance(held, types.GeneratorType) else "ag"
        frame, code = getattr(held, f"{of}_frame"), getattr(held, f"{of}_code")
        definition = read_function(code)
        if frame is None or definition is None or code in self.reading:
            return MANY
        self.reading.add(code)
        inside = Scope(
            own=bindings(definition),
            values=frame.f_locals,
            outside=frame.f_globals,
            home=self.home,
            filled=filled(definition),
            made=self.made,
            known=self.known,
            reading=self.reading,
        )
        ran = inside.block(definition.body, left=True).again()
        self.reading.discard(code)
        return ran

    def _computing(self, node: ast.Attribute) -> Done:
        """Of ``invoice.number``, when that is a property of your own."""
        kind = self._kind_now(node.value)
        kept = inspect.getattr_static(kind, node.attr, None) if isinstance(kind, type) else None
        if isinstance(kept, functools.cached_property):
            return self._of_yours([kept.func], node, self.value(node.value))
        if isinstance(kept, property):
            methods = [kept.fget] if isinstance(node.ctx, ast.Load) else [kept.fset, kept.fdel]
            return self._of_yours(methods, node, self.value(node.value))
        return self._special(type(kept), kept)  # a descriptor of your own

    def _special(self, kind: Any, value: Any = UNKNOWN) -> Done:
        """Of the special methods of your own class: ``x in shop``, ``with shop``, ``f"{shop}"``."""
        if not self.is_own_class(kind) or kind in self.reading:  # it names its ``self``
            return NOTHING
        self.reading.add(kind)
        names = {name for each in kind.__mro__ for name in vars(each) if name.startswith("__")}
        methods = [inspect.getattr_static(kind, n) for n in sorted(names - _RUN_BY_NAME)]
        written = [each for each in methods if not _is_generated(kind, each)]
        ran = self._of_yours(written, None, value)
        self.reading.discard(kind)
        return ran

    def _of_yours(self, methods: Iterable[Any], node: ast.AST | None, owner: Any) -> Done:
        """The most that these do, of those that are your own code."""
        yours = [each for each in methods if self._own_function(each) is not None]
        return either(*(self._function(each, node, owner) for each in yours))

    def _going_over(self, node: ast.For | ast.AsyncFor | ast.comprehension) -> Done:
        unknown = _is_a_variable(node.iter) and self.kind(node.iter) is UNKNOWN
        return ONE if unknown else NOTHING

    def _storing(self, node: ast.Subscript) -> Done:
        """Of ``table["a"] = 1``: a dictionary is in this process, a shelf or a database is not."""
        kind = self.kind(node.value)
        mine = kind in (PLAIN, HOLDER) or self.is_own_class(kind)
        known = isinstance(kind, type) and kind.__module__.partition(".")[0] in _ENTERED | {"os"}
        return NOTHING if mine or known else ONE

    def _adding(self, method: ast.expr) -> Done:
        """Of ``jobs.append``, when that list was there before the call: another thread may send
        what is in it."""
        if not isinstance(method, ast.Attribute) or method.attr not in _ADDS:
            return NOTHING
        a_list = self.kind(method.value) in (PLAIN, HOLDER)
        return ONE if a_list and not self._is_made(method.value) else NOTHING

    def _is_made(self, node: ast.expr, asked: frozenset[Any] = frozenset()) -> bool:
        """Whether the call itself made the list or the object that ``node`` stands for, or the one
        that holds it."""
        match node:
            case ast.Name(id=name):
                value, key = self._value_of_name(name), (id(self), name)
                if key in asked or (value is not UNKNOWN and id(value) in self.made):
                    return True
                places = self.own.get(name, ())
                return bool(places) and all(
                    self._is_given_new(name, place, asked | {key}) for place in places
                )
            case ast.Attribute() | ast.Subscript() | ast.Await() | ast.NamedExpr() | ast.Starred():
                return self._is_made(node.value, asked)
            case ast.IfExp():
                return all(self._is_made(each, asked) for each in (node.body, node.orelse))
            case ast.BoolOp():
                return all(self._is_made(each, asked) for each in node.values)
            case ast.Call():
                return self._makes(node, asked)
        return True  # a list that is written out, a sum, a constant

    def _is_given_new(self, name: str, place: Given, asked: frozenset[Any]) -> bool:
        if place.argument is not None and name in self.given:
            caller, expression = self.given[name]
            return caller._is_made(expression, asked)
        return place.value is not None and self._is_made(place.value, asked)

    def _makes(self, call: ast.Call, asked: frozenset[Any]) -> bool:
        """Whether what a call gives is new, and nothing that was there before."""
        called = self.value(call.func)
        function = self._own_function(called)
        if function is not None:
            definition = read_function(function.__code__)
            given = returns(definition) if definition is not None else None
            if definition is None or not given or function in asked:
                return False
            inside = self._inside(function, definition, call, self._owner_of(called))
            parts = [each for each in given if each is not None]
            return all(inside._is_made(each, asked | {function}) for each in parts)
        if self.is_own_class(called):  # it may keep a list that it is given
            handed = [*call.args, *(each.value for each in call.keywords)]
            lists = [each for each in handed if type(self._behind(each)) in _LISTS]
            return all(self._is_made(each, asked) for each in lists)
        if isinstance(call.func, ast.Attribute) and call.func.attr in _FROM_IT:
            return self._is_made(call.func.value, asked)
        return True

    def made_here(self) -> frozenset[int]:
        """The ids of the lists and objects that a running function has made, for the functions that
        it calls, or that are written in it."""
        found = {name: self.values.get(name, UNKNOWN) for name in self.own}
        kept = {name: value for name, value in found.items() if type(value) not in _SCALARS}
        kept = {name: value for name, value in kept.items() if value is not UNKNOWN}
        return frozenset(id(v) for name, v in kept.items() if self._is_made(ast.Name(name)))

    def _changing(self, name: str) -> Done:
        """Of ``global name``: a client that is made late is one; a step that takes the place of
        another one is not known."""
        value = self.outside.get(name) if name in self.outside else self.values.get(name)
        kind = _kind_of(value)
        known = kind in (PLAIN, HOLDER) or self._is_installed(kind)
        return NOTHING if known else MANY

    def _entering(self, node: ast.expr) -> Done:
        """Of ``with``, apart from what gives the object, which counts by itself."""
        called = self.value(node.func) if isinstance(node, ast.Call) else UNKNOWN
        if _package(called) == "contextlib":  # what @contextmanager made is counted as a call
            return NOTHING
        kind = self.kind(node)
        if kind is PLAIN or self.is_own_class(kind):  # its special methods are counted already
            return NOTHING
        if kind is LIBRARY and isinstance(node, ast.Call):
            return NOTHING
        package = kind.__module__.partition(".")[0] if isinstance(kind, type) else ""
        return NOTHING if package in _ENTERED or _package(called) in _ENTERED else ONE

    # ---- What a call can do.

    def _call(self, call: ast.Call) -> Done:
        function = call.func
        owner = function.value if isinstance(function, ast.Attribute) else function
        ran = NOTHING if isinstance(function, ast.Name) else self.done(owner)
        called = self.value(function)
        given = [*call.args, *(each.value for each in call.keywords)]
        if called is asyncio.to_thread and call.args:
            ran += self._in_a_thread(given.pop(0), call)
        ran += _sum(map(self.done, given)) + self._called_back(called, call)
        ran += _sum(self._handed(each, called) for each in given)
        if called is functools.partial and call.args:  # ``map(partial(print, file=to), lines)``
            later = ast.Call(call.args[0], call.args[1:], call.keywords)
            what = self.value(call.args[0])
            ran += MANY if not _is_csv(what) and self._leads_out(what, later) else NOTHING
        ran += self._adding(function)
        if self.leads is None or not self.leads.is_from(call, called):
            ran += self._unknown(call) if called is UNKNOWN else self.calling(called, call)
        return ran + self._special(self.kind(call))

    def _in_a_thread(self, function: ast.expr, call: ast.Call) -> Done:
        if isinstance(function, ast.Lambda):
            code = self.leads.to if self.leads is not None else None
            here = ("<lambda>", function.lineno)
            if code is not None and (code.co_name, code.co_firstlineno) == here:
                return NOTHING  # it is judged by itself
            return self.done(function.body)
        called = self.value(function)
        if self.leads is not None and self.leads.is_from(call, called):
            return NOTHING
        return MANY if called is UNKNOWN else self.calling(called, call)

    def _handed(self, given: ast.expr, called: Any) -> Done:
        """Of an object of your own that code of others gets, which may call any of its methods:
        ``print(line, file=printer)``. A client's calls count by themselves."""
        if self._own_function(called) is not None or _package(called) in CLIENTS | _SAY_IT:
            return NOTHING
        value = self._behind(given)
        kind = value if isinstance(value, type) else self._kind_now(given)
        if any(called is each for each in _NEVER_CALL_IT) or not self.is_own_class(kind):
            return NOTHING
        names = {name for each in kind.__mro__ for name in vars(each) if name[:2] != "__"}
        methods = [
            _getter(kind, name) or inspect.getattr_static(kind, name) for name in sorted(names)
        ]
        return self._of_yours(methods, None, value).again()

    def _called_back(self, called: Any, call: ast.Call) -> Done:
        """Of a function that is handed on and not known: ``map(step, cards)``, or
        ``map(STEPS.get("charge"), cards)``. One that is known counts where it is named."""
        a_value = {"default"} if called is max or called is min else set()
        names = _CALLED_BACK - a_value
        given = [each.value for each in call.keywords if each.arg in names]
        given += call.args[:1] if any(called is each for each in _RUN_THEIR_FIRST) else []
        return either(*map(self._run_by_others, given))

    def _run_by_others(self, given: ast.expr) -> Done:
        """Of what ``given`` gives, when that is a function that code of others runs."""
        if self.value(given) is not UNKNOWN:
            return NOTHING
        kind = self.kind(given)
        if self.is_own_class(kind):
            method = inspect.getattr_static(kind, "__call__", None)
            return self._of_yours([method], None, UNKNOWN).again()
        return MANY if kind is UNKNOWN else NOTHING

    def _unknown(self, call: ast.Call) -> Done:
        """Of a method that no class is known for."""
        if not isinstance(call.func, ast.Attribute):
            return MANY
        name, owner = call.func.attr, self.kind(call.func.value)
        if name in _OF_TEXT or name == "raise_for_status":
            return NOTHING
        if name in _SENDS:
            return ONE
        if self._took_a_place(call.func):
            return MANY
        if owner is PLAIN or (owner is HOLDER and name in _OF_A_CONTAINER):
            return NOTHING
        return ONE if owner is LIBRARY or self._is_installed(owner) else MANY

    def _took_a_place(self, method: ast.Attribute) -> bool:
        """Whether text, a number or a list stands where an object with this method was:
        ``self.gateway.charge(cents)``, and then ``self.gateway = "closed"``."""
        value = self._behind(method.value)
        is_data = type(value) in (*_SCALARS, *_CONTAINERS)
        return is_data and not hasattr(value, method.attr)

    def _kind_now(self, node: ast.expr) -> Any:
        """Its kind, or the class of what is there now. For what counts as soon as it is named."""
        kind = self.kind(node)
        behind = self._behind(node) if kind is UNKNOWN else UNKNOWN
        return kind if behind is UNKNOWN else type(behind)

    def _behind(self, node: ast.expr) -> Any:
        """The value of ``node``, or of what a variable was given: ``till = self.gateway``. Or what
        an object holds now, though another may have been there."""
        value = self.value(node)
        if value is UNKNOWN and isinstance(node, ast.Attribute):
            owner = self._behind(node.value)
            return value if owner is UNKNOWN else inspect.getattr_static(owner, node.attr, UNKNOWN)
        places = self.own.get(node.id, ()) if isinstance(node, ast.Name) else ()
        if value is not UNKNOWN or len(places) != 1 or places[0].value is None:
            return value
        given = places[0].value
        whole = not (places[0].part or places[0].entered)
        return self._once(places[0], lambda: self._behind(given)) if whole else UNKNOWN

    def calling(self, called: Any, node: ast.AST | None) -> Done:
        """What calling this object can do."""
        if isinstance(called, functools.partial):
            handed = [each for each in (*called.args, *called.keywords.values()) if callable(each)]
            ran = _sum(self.calling(each, node).again() for each in handed)
            ran += ONE if _is_held_open(called) else NOTHING
            return ran + self.calling(called.func, node)
        if isinstance(called, type):
            return self._making(called, node)
        if self._own_function(called) is not None:
            return self._function(called, node, self._owner_of(called))
        if not inspect.isroutine(called):
            method = inspect.getattr_static(type(called), "__call__", None)
            own = self._own_function(method) is not None
            return self._function(method, node, called) if own else ONE
        module, package = _module(called), _package(called)
        name = str(getattr(called, "__name__", ""))
        one_of = _one_of(called)
        if any(each is not called for each in one_of):
            return either(*(self.calling(each, node) for each in one_of))
        behind = getattr(called, "__wrapped__", None)
        if package in _PURE and behind is not None:  # what @contextmanager made of your function
            return self.calling(behind, node)
        if package in ("_csv", "csv") and name in _ROWS:
            return NOTHING if self._is_kept_writer(node) else ONE
        if not _is_csv(called) and self._leads_out(called, node):
            return ONE
        if package in _PURE or module in _PURE_MODULES or _is_of_the_context(called):
            return NOTHING
        if called is open:
            return NOTHING if isinstance(node, ast.Call) and _only_reads(node) else ONE
        if module == "builtins":
            return ONE if name in _RUNS else NOTHING
        if package in _HARMLESS:
            return NOTHING if name in _HARMLESS[package] else ONE
        if self._reads_a_database(name, node):
            return A_LOOK
        return self._of_a_client(called, node) if package in CLIENTS else ONE

    def _leads_out(self, called: Any, node: ast.AST | None) -> bool:
        """Whether this is one of ``_WRITE_TO``, with a file that may lead to another program."""
        place, name = _where_the_file_is(called)
        if not name:
            return False
        if not isinstance(node, ast.Call):  # it is handed on: whoever gets it says where to write
            return called is not print
        first = node.args[: place + 1] if place is not None else []
        given = [each.value for each in node.keywords if each.arg in (name, None)]
        given += [
            each for i, each in enumerate(first) if i == place or isinstance(each, ast.Starred)
        ]
        return not all(map(self._stays_here, given)) if given else called is not print

    def _stays_here(self, file: ast.expr) -> bool:
        """Whether a file is the screen, or in memory. One that the call opened itself, or that is an
        object of your own, counts by itself."""
        kind = self.kind(file)
        if kind is PLAIN or self.is_own_class(kind) or _is_no_other_program(self._behind(file)):
            return True
        return isinstance(kind, type) and issubclass(kind, _IN_MEMORY)

    def _is_kept_writer(self, node: ast.AST | None) -> bool:
        """Whether ``rows.writerow`` writes to a file in memory: ``rows = csv.writer(StringIO())``."""
        method = node.func if isinstance(node, ast.Call) else node
        writer = method.value if isinstance(method, ast.Attribute) else None
        places = self.own.get(writer.id, ()) if isinstance(writer, ast.Name) else ()
        if len(places) == 1 and not (places[0].part or places[0].entered):
            writer = places[0].value
        called = self.value(writer.func) if isinstance(writer, ast.Call) else UNKNOWN
        return _is_csv(called) and not self._leads_out(called, writer)

    def _reads_a_database(self, name: str, node: ast.AST | None) -> bool:
        """Whether a call is plainly a read of SQLite: ``execute`` with a SELECT that is written
        there, or a fetch of what an ``execute`` gave, which counted by itself."""
        if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
            return False
        if not _is_of_sqlite(self.kind(node.func.value)):
            return False
        text = node.args[0] if node.args else None
        if name == "execute" and isinstance(text, ast.Constant):
            return _ONE_SELECT.fullmatch(str(text.value)) is not None
        return name in ("fetchall", "fetchmany", "fetchone")

    def _of_a_client(self, called: Any, node: ast.AST | None) -> Done:
        """Of ``client.post``, ``client.request("GET", url)``, ``urlopen("https://...")``."""
        owner, _, name = called.__qualname__.rpartition(".")
        if owner.rpartition(".")[2] in _HOLD_DATA or name in _SETTLES:
            return NOTHING
        if name in LOOKS or name in _SIGNS_IN:
            return A_LOOK
        given = node.args if isinstance(node, ast.Call) else []
        first = self.value(given[0]) if given else UNKNOWN
        if name == "request" and isinstance(first, str):
            return A_LOOK if first.lower() in LOOKS else ONE
        alone = isinstance(node, ast.Call) and len(given) == 1 and not node.keywords
        text = isinstance(first, str) or (alone and isinstance(given[0], ast.JoinedStr))
        if name == "urlopen" and alone and text:  # no data, so a GET
            return A_LOOK
        return ONE

    def _making(self, kind: type, node: ast.AST | None) -> Done:
        """Of making an object of this class. subprocess.Popen acts; a client's class does not."""
        package = kind.__module__.partition(".")[0]
        if self.is_own_class(kind):
            methods = [getattr(kind, name, None) for name in _MAKE]
            methods.append(inspect.getattr_static(type(kind), "__call__", None))
            written = [each for each in methods if not _is_generated(kind, each)]
            filled_in = _sum(self.calling(each, None) for each in _default_factories(kind))
            return self._of_yours(written, node, UNKNOWN) + filled_in
        if package in CLIENTS and kind.__name__ in _CONNECT_WHEN_MADE:
            return A_LOOK
        if not _is_csv(kind) and self._leads_out(kind, node):
            return ONE
        if issubclass(kind, BaseException) or package in _ENTERED:
            return NOTHING
        return ONE if package in sys.stdlib_module_names else NOTHING

    def _function(self, called: Any, node: ast.AST | None, owner: Any) -> Done:
        """Of a function of your own, by reading it."""
        function = self._own_function(called)
        definition = read_function(function.__code__)
        if definition is None or function in self.reading:  # a recursion
            return MANY
        inside = self._inside(function, definition, node, owner)
        # By the function, not its code: one code can close over another client.
        held = frozenset((name, id(value)) for name, value in inside.values.items())
        made = frozenset(name for name in inside.given if inside._is_made(ast.Name(name)))
        key = (function, held, frozenset((n, id(k)) for n, k in inside.kinds.items()), made)
        if key not in self.known:
            self.reading.add(function)
            # With the values, so that none is thrown away and leaves its id to another one.
            self.known[key] = inside.block(definition.body, left=True), inside
            self.reading.discard(function)
        return self.known[key][0]

    def _owner_of(self, called: Any) -> Any:
        return called.__self__ if inspect.ismethod(called) else UNKNOWN

    def _inside(
        self, function: Any, definition: Definition, node: ast.AST | None, owner: Any
    ) -> Scope:
        """The scope of a function that is not running now, called as ``node`` says."""
        several = {name for name, places in self.own.items() if len(places) > 1}
        values, kinds, given = self._arguments(definition, node, owner)
        cells = zip(function.__code__.co_freevars, function.__closure__ or (), strict=True)
        return Scope(
            own=bindings(definition),
            values={**{name: _content(cell) for name, cell in cells}, **values},
            outside=function.__globals__,
            home=self.home,
            kinds=kinds,
            unsure=frozenset(several | self.unsure),
            filled=filled(definition),
            made=self.made,
            given={name: (self, expression) for name, expression in given.items()},
            known=self.known,
            reading=self.reading,
        )

    def _arguments(
        self, definition: Definition, node: ast.AST | None, owner: Any
    ) -> tuple[dict[str, Any], dict[str, Any], dict[str, ast.expr]]:
        """What its arguments hold, and their kinds, as far as they are known, and how each is
        written in the call."""
        names = [each.arg for each in (*definition.args.posonlyargs, *definition.args.args)]
        values: dict[str, Any] = {}
        kinds: dict[str, Any] = {}
        written: dict[str, ast.expr] = {}
        through = node.func if isinstance(node, ast.Call) else node
        by_class = isinstance(through, ast.Attribute) and isinstance(
            self.value(through.value), type
        )
        is_method = not by_class and (names[:1] in (["self"], ["cls"]) or self._is_method(through))
        if names and (owner is not UNKNOWN or is_method):  # whatever it calls itself
            first = names.pop(0)
            if isinstance(through, ast.Attribute):
                written[first] = through.value
            if owner is not UNKNOWN:
                values[first] = owner
            elif isinstance(through, ast.Attribute):
                kinds[first] = self.kind(through.value)
        if not isinstance(node, ast.Call) or self.value(node.func) is asyncio.to_thread:
            return values, kinds, written
        plain = itertools.takewhile(lambda each: not isinstance(each, ast.Starred), node.args)
        given = [
            *zip(names, plain, strict=False),
            *((each.arg, each.value) for each in node.keywords if each.arg is not None),
        ]
        for name, expression in given:
            value = self.value(expression)
            if value is not UNKNOWN:
                values[name] = value
            kinds[name] = self.kind(expression)
            written[name] = expression
        return values, kinds, written

    def _is_method(self, through: ast.AST | None) -> bool:
        """Whether ``till.pay`` is a method written in the class of ``till``."""
        kind = self.kind(through.value) if isinstance(through, ast.Attribute) else None
        if not isinstance(kind, type) or not isinstance(through, ast.Attribute):
            return False
        return isinstance(inspect.getattr_static(kind, through.attr, None), types.FunctionType)


def filled(definition: ast.AST) -> frozenset[str]:
    """The names of the lists and tables that a function puts something in."""
    owners = [
        node.value
        for node in ast.walk(definition)
        if (isinstance(node, ast.Subscript) and not isinstance(node.ctx, ast.Load))
        or (isinstance(node, ast.Attribute) and node.attr in _OF_A_CONTAINER - _READS)
    ]
    return frozenset(owner.id for owner in owners if isinstance(owner, ast.Name))


_READS = frozenset(["copy", "count", "get", "index", "items", "keys", "values"])


def _ends(statement: ast.stmt) -> bool:
    return isinstance(statement, ast.Return | ast.Raise)


def _is_a_variable(node: ast.AST) -> bool:
    return isinstance(node, ast.Name | ast.Attribute | ast.Subscript)


def _is_super(node: ast.AST) -> bool:
    return (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "super"
        and not node.args
    )


def _only_reads(call: ast.Call) -> bool:
    modes = [*call.args[1:2], *(k.value for k in call.keywords if k.arg == "mode")]
    return all(isinstance(m, ast.Constant) and str(m.value) in _READING for m in modes)


def _where_the_file_is(called: Any) -> tuple[int | None, str]:
    """Where a function of ``_WRITE_TO`` is given its file. No name for any other."""
    return next(((place, name) for each, place, name in _WRITE_TO if called is each), (None, ""))


def _is_csv(called: Any) -> bool:
    """Whether this makes a writer of rows, which has written nothing yet."""
    return called is csv.writer or called is csv.DictWriter


def _is_held_open(called: functools.partial[Any]) -> bool:
    """Whether a ``partial`` holds the file that its function writes to: ``partial(print, file=to)``."""
    place, name = _where_the_file_is(called.func)
    held = [value for key, value in called.keywords.items() if key == name]
    held += called.args[place : place + 1] if place is not None else []
    return not all(map(_is_no_other_program, held))


def _is_no_other_program(file: Any) -> bool:
    """Whether what is written there stays with this process and its screen."""
    screen = (None, sys.stdout, sys.stderr, sys.__stdout__, sys.__stderr__)
    return any(file is each for each in screen) or isinstance(file, _IN_MEMORY)


def _content(cell: types.CellType) -> Any:
    try:
        return cell.cell_contents
    except ValueError:  # a name that has no value yet
        return UNKNOWN


def _names_plain_data(annotation: ast.expr | None) -> bool:
    """Whether an argument is annotated as text, a number or a date, or None."""
    if isinstance(annotation, ast.BinOp):
        return _names_plain_data(annotation.left) and _names_plain_data(annotation.right)
    if isinstance(annotation, ast.Constant):
        return annotation.value is None or annotation.value in _PLAIN_ARGUMENTS
    return isinstance(annotation, ast.Name) and annotation.id in _PLAIN_ARGUMENTS


# ---- Looking at objects ---------------------------------------------------------------------------


def _common(kinds: Iterator[Any]) -> Any:
    """The kind that all of them have."""
    found = list(kinds)
    return found[0] if found and all(each is found[0] for each in found) else UNKNOWN


def _kind_of(value: object) -> Any:
    kind = type(value)
    if kind in _SCALARS or _holds_data(kind) or _is_a_clients_error(kind):
        return PLAIN
    if kind in _CONTAINERS or kind.__module__ == "collections":
        # What an empty one held is not known: ``while self.queue: self.queue.pop().send()``.
        return PLAIN if value and _is_plain(value) else HOLDER
    return kind


def _is_plain(value: object) -> bool:
    """Whether a list or a table, and all that is in it, is plain data."""
    waiting = [value]
    for _ in range(_AT_MOST):
        if not waiting:
            return True
        each = waiting.pop()
        kind = type(each)
        if isinstance(each, dict) and kind is dict:
            waiting += [*each, *each.values()]
        elif isinstance(each, frozenset | list | set | tuple) and kind in _CONTAINERS:
            waiting += [*each]
        elif kind not in _SCALARS and not _holds_data(kind):
            return False
    return False


def _holds_data(kind: type) -> bool:
    """An answer, or a part of a request."""
    return kind.__module__.partition(".")[0] in CLIENTS and kind.__name__ in _HOLD_DATA


def _is_of_sqlite(kind: Any) -> bool:
    """Whether this is the class of a connection or a cursor of ``sqlite3``, and none made of it."""
    known = isinstance(kind, type) and kind.__module__ == "sqlite3"
    return known and kind.__name__ in ("Connection", "Cursor")


def _is_a_clients_error(kind: Any) -> bool:
    """Whether this is the class of an error that a client raises: it holds an answer."""
    is_an_error = isinstance(kind, type) and issubclass(kind, BaseException)
    return is_an_error and kind.__module__.partition(".")[0] in CLIENTS


def _is_generated(kind: type, method: Any) -> bool:
    """Whether a library wrote this ``__init__`` or ``__eq__``: those of a dataclass, attrs or a named
    tuple only store and compare what they are given."""
    written = inspect.unwrap(method) if callable(method) else method  # Python 3.11 wraps __repr__
    file = getattr(getattr(written, "__code__", None), "co_filename", "")
    names = ("__dataclass_fields__", "__attrs_attrs__", "_fields")
    return file.startswith("<") and any(hasattr(kind, name) for name in names)


def _default_factories(kind: type) -> list[Any]:
    """What fills in the fields of a dataclass or a pydantic model that are not given."""
    fields: dict[str, Any] = {}
    for name in ("__dataclass_fields__", "model_fields", "__pydantic_fields__"):
        found = inspect.getattr_static(kind, name, None)
        fields.update(found if isinstance(found, dict) else {})
    factories = (getattr(field, "default_factory", None) for field in fields.values())
    return [each for each in factories if callable(each)]


def _is_a_method(found: Any) -> bool:
    return isinstance(found, classmethod | staticmethod | functools._lru_cache_wrapper) or (
        inspect.isroutine(found)
    )


def _is_computed(found: Any) -> bool:
    """Whether reading the attribute would run code."""
    return isinstance(found, property | functools.cached_property) or (
        not isinstance(found, type) and hasattr(type(found), "__get__")
    )


def _getter(kind: type, name: str) -> Any:
    kept = inspect.getattr_static(kind, name, None)
    if isinstance(kept, functools.cached_property):
        return kept.func
    return kept.fget if isinstance(kept, property) else None


def _bound(found: Any, owner: Any, name: str) -> Any:
    """The method ``owner.name``, without asking an object of your own for it."""
    alone = isinstance(owner, type | types.ModuleType)  # no object to be a method of
    if isinstance(found, staticmethod):
        return found.__func__
    if isinstance(found, classmethod):
        return types.MethodType(found.__func__, owner if isinstance(owner, type) else type(owner))
    if isinstance(found, functools.singledispatchmethod):  # its class differs between Pythons
        found = found.dispatcher
    if isinstance(found, types.FunctionType):
        return found if alone else types.MethodType(found, owner)
    return found if isinstance(found, functools._lru_cache_wrapper) else getattr(owner, name)


def _one_of(called: Any) -> list[Any]:
    """The functions of which calling this runs one: all that ``functools.singledispatch`` was
    given, or this one alone. None of what is no function."""
    if not _is_code(called):
        return []
    registry = getattr(called, "registry", None) if _package(called) == "functools" else None
    if not isinstance(registry, types.MappingProxyType):
        return [called]
    owner, name = getattr(called, "__self__", None), called.__name__
    given = registry.values()
    return [*given] if owner is None else [_bound(each, owner, name) for each in given]


def _is_of_the_context(called: Any) -> bool:
    """Whether this is a method of the ``ToolContext`` that a tool was given."""
    name = str(getattr(called, "__qualname__", ""))
    return _module(called) == "meshloop.tools" and name.startswith("ToolContext.")


def _is_code(called: Any) -> bool:
    """Whether this is a class or a function. No other object is asked for an attribute here: one
    with a ``__getattr__`` of your own would run it."""
    cached = isinstance(called, functools._lru_cache_wrapper)
    return cached or isinstance(called, type) or inspect.isroutine(called)


def _module(called: Any) -> str:
    """The module of a class or a function: the one its code is in, whatever a decorator copied
    onto it."""
    if not _is_code(called):
        return ""
    if isinstance(called, types.FunctionType | types.MethodType):
        return str(getattr(called, "__globals__", {}).get("__name__", ""))
    owner = getattr(called, "__objclass__", None)  # of str.strip, datetime.isoformat
    bound = getattr(called, "__self__", None)  # of "x".strip; a builtin function's is its module
    if owner is None and inspect.isbuiltin(called) and not isinstance(bound, types.ModuleType):
        owner = bound if isinstance(bound, type) else type(bound)
    name = getattr(called if owner is None else owner, "__module__", None)
    return name if isinstance(name, str) else ""


def _package(called: Any) -> str:
    return _module(called).partition(".")[0]
