"""JSON Schema checks for what goes to a tool and what comes back (T-4).

MCP leaves the checks to both sides, and a server may skip its own: ``add("2", "3")`` against
an integer schema came back as ``"23"``. So the client checks a call's arguments before it
leaves, and a structured result before the model reads it.

This is a small checker, not a full JSON Schema library: meshloop's core needs httpx and
pydantic only. Its one rule: **it reports only what is surely wrong.** So a word it does not
check (``format``, ``unevaluatedProperties``, a ``$ref`` to another document, which is never
fetched) makes a part of the schema *unsure*, and an unsure part never fails a value, not even
under ``not`` or ``oneOf``, where a plain "it passed" would.

The words of every draft count, whatever ``$schema`` names: ``dependencies`` under 2020-12, or
``prefixItems`` under draft-07. A strict validator skips a word that its draft does not have. But
servers write schemas by hand and seldom set ``$schema`` to match, so a word that is there is taken
to mean what it says.

The schema comes from a server that may be hostile, and the check runs on the event loop:

* ``pattern`` runs on pydantic's Rust engine, which has no exponential backtracking (Python's
  ``re`` would hang on ``^(a+)+$``). It can still take time that grows with the text times the
  size of the pattern, so both are counted. That count is only as good as the reading of the
  pattern, so a pattern is judged only when ``_pattern_size`` knows every character of it.
* The work of one check is bounded (``_MAX_STEPS``), and each pair of a schema and a value is
  checked once, so nested ``anyOf`` or ``$ref`` cannot multiply it. A step must therefore cost
  about the same whatever the schema holds: a loop over a part of the schema or the value pays
  for its length before it starts, and what one part of the schema, or one value, always gives is
  worked out once (``_differ``, ``_freeze``).
* A value too large to check is ``Unchecked``, never wrong; the callers decide what that means.
"""

from __future__ import annotations

import itertools
import json
import re
from collections.abc import Hashable, Iterator, Mapping
from decimal import Decimal
from typing import Any, NamedTuple
from urllib.parse import unquote

from pydantic_core import SchemaError, SchemaValidator, core_schema

from ..types import clean_text

_MAX_STEPS = 100_000  # of one check: about a second of work with the dearest steps known
_NAMES_PER_STEP = 16  # looking at one name in a list is that much cheaper than a step
_ITEMS_PER_STEP = 4  # and so is putting one item in a set
_MAX_PROBLEMS = 5  # shown to the model at once
_MAX_PATTERN_CHARS = 1_000
# Both in the units of _pattern_size, whose sizes are measured, not derived: compiling takes up to
# some 40 us a unit, and matching up to some 60 ns a unit and character, mostly far less.
_MAX_COMPILED = 10_000  # of all the patterns of a schema
_MAX_MATCHED = 5_000_000  # of one check, each pattern times the length of its text
_READ_CHARS = 40  # of a pattern, for one unit: _pattern_size takes that long to read them
_CLASS_SIZE = 10  # of a class such as \w, which is hundreds of ranges of Unicode
_GROUP_SIZE = 2  # its open and its close
_MAX_GROUPS_DEEP = 5
_MAX_WANTED_CHARS = 500  # of "expected <wanted>": the choices of nested anyOfs add up
_MAX_INDEX_DIGITS = 9  # of a list index in a "$ref"; Python refuses to read 4,300 of them
_LONG_NUMBER_BITS = 256  # past this a number is not written out, nor divided: both are slow
_SHOWN_CHARS = 60  # of a value, in a message
_NAMES_SHOWN = 20  # of a schema's own lists (enum, known properties), in a message

_TYPES = frozenset({"array", "boolean", "integer", "null", "number", "object", "string"})

# Which words hold what. Words that are not here say nothing the checker needs.
_SCHEMA_WORDS = (
    "additionalItems",
    "additionalProperties",
    "contains",
    "else",
    "if",
    "items",  # or a list of schemas, before 2020-12
    "not",
    "propertyNames",
    "then",
    "unevaluatedItems",
    "unevaluatedProperties",
)
_SCHEMA_LIST_WORDS = ("allOf", "anyOf", "oneOf", "prefixItems")
_SCHEMA_MAP_WORDS = (
    "$defs",
    "definitions",
    "dependencies",  # or lists of names, before 2019-09
    "dependentSchemas",
    "patternProperties",
    "properties",
)
_COUNT_WORDS = (
    "maxContains",
    "maxItems",
    "maxLength",
    "maxProperties",
    "minContains",
    "minItems",
    "minLength",
    "minProperties",
)
_NUMBER_WORDS = ("maximum", "minimum", "multipleOf")
_EXCLUSIVE_WORDS = ("exclusiveMaximum", "exclusiveMinimum")  # true or false in draft 4
# Words that may refuse a value and are not checked here, so what they sit on is unsure.
_UNCHECKED_WORDS = (
    "$dynamicRef",
    "$recursiveRef",
    "format",
    "unevaluatedItems",
    "unevaluatedProperties",
)
_IGNORES_REF_SIBLINGS = re.compile(r"/draft-0[3-7]/")  # what a $schema of those drafts holds
# The only patterns that are judged: each character must be read by one of these. It is a short
# grammar, in plain ASCII, that JavaScript, Python and Rust read alike (on texts that are judged:
# see _READ_APART), so what is counted here is what the engine builds. Anything else (a flag, a
# lookahead, ``\p{L}``, a class inside a class, two counts in a row, or ``\B``, which an empty text
# matches only from Python 3.14 on) is not judged. To allow more, add it here, with its cost, and to
# the generator in tests/sdk/test_mcp_schema.py that builds the worst patterns of this grammar.
_ESCAPE = r"\\[tnrfv!-/:;=?@\[-`{-~]"  # no \< and \>, which are the edges of a word in Rust
# In a class, Rust reads "&&", "~~" and "--" as operators, and a "[" as another class. So "&" and
# "~" stand alone, and a "-" that is not a range comes first, last, or right after a range.
_IN_CLASS = rf"(?:[ !-%'-,./0-9:;<=>?@A-Z^_`a-z{{|}}]|&(?!&)|~(?!~)|{_ESCAPE})"
_CLASS = (
    r"\[(?P<negated>\^)?+(?!\])-?+"
    rf"(?:{_IN_CLASS}-{_IN_CLASS}(?:-(?![-\]]))?+|{_IN_CLASS}|\\[dDsSwW])*+-?+\]"
)
_ATOM = rf"[ !\"#%&',/0-9:;<=>@A-Z_`a-z~-]|{_ESCAPE}|\\[dDsSwW]|\.|{_CLASS}"
_COUNT = r"\{(?P<least>[0-9]{1,5})(?:,(?P<most>[0-9]{0,5}))?+\}"
_PATTERN_PART = re.compile(
    rf"(?P<open>\((?:\?:)?+)|(?P<edge>[|^$]|\\b)"
    rf"|(?:(?P<close>\))|(?P<atom>{_ATOM}))(?P<repeat>(?:[*+?]|{_COUNT})\??+)?+"
)
# The texts on which they part, so none of these is judged. Python's "$" also matches before a last
# newline, and its \s takes \x1c to \x1f. JavaScript's "." does not take a "\r", U+2028 or U+2029,
# and without its "u" flag it reads a character past U+FFFF as two.
_READ_APART = re.compile("[\r\x1c-\x1f\u2028\u2029\U00010000-\U0010ffff]|\n\\Z")
_KNOWN_CLASS = re.compile(r"\\(?:[dDsSwW]|(.))")  # \w, and not the "w" of an escaped "\\" and "w"

Path = tuple[str | int, ...]


class InvalidSchema(Exception):
    """The schema itself breaks JSON Schema's rules; the message says where and how."""


class Unchecked(Exception):
    """The check could not be finished within its bounds; the message says why."""


class _Problem(NamedTuple):
    path: Path
    text: str
    # For "expected <wanted>, got <the value>": the first part, so that the choices of an
    # anyOf read as "expected string or null, got 5".
    wanted: str | None = None


class _Found(NamedTuple):
    """What a check of one value against one schema found. ``problems``: what is surely
    wrong. ``sure``: every word that could refuse the value was checked. So a value surely
    fits only when there are no problems and ``sure`` is true."""

    problems: tuple[_Problem, ...] = ()
    sure: bool = True

    @property
    def fits(self) -> bool:
        return not self.problems and self.sure


_FITS = _Found()
_UNSURE = _Found(sure=False)


class _Pattern(NamedTuple):
    size: int
    engine: SchemaValidator


class Schema:
    """A JSON Schema, itself checked when this is made (``InvalidSchema``), ready to check
    values. The schema must be strict JSON of a bounded depth."""

    def __init__(self, schema: Any) -> None:
        self.root = schema
        self.ref_siblings_count = not (
            isinstance(schema, dict)
            and isinstance(schema.get("$schema"), str)
            and _IGNORES_REF_SIBLINGS.search(schema["$schema"])
        )
        self._patterns: dict[str, _Pattern | None] = {}
        self._compiled = 0  # the work of them all, in the units of _MAX_COMPILED
        self._targets: dict[str, Any] = {}  # of each "$ref" followed so far
        self._choices: dict[int, str] = {}  # each "enum" in words, by the id of its list
        # An "$id" below the root changes what the "$ref"s near it point to: none is followed.
        self._rebased = False
        self._check_itself()

    def problems(self, value: Any, whole: str) -> str | None:
        """What is surely wrong with ``value``, as text a model can act on, or None.
        ``whole`` names the value itself ("arguments"). Raises ``Unchecked``."""
        try:
            found = _Check(self).run(self.root, value).problems
        except RecursionError:
            raise Unchecked("it is nested too deeply to check") from None
        if not found:
            return None
        shown = "; ".join(f"{_where(p.path, whole)}: {p.text}" for p in found[:_MAX_PROBLEMS])
        return clean_text(shown + (" (and more)" if len(found) > _MAX_PROBLEMS else ""))

    def target(self, ref: str) -> Any:
        """The schema a ``$ref`` points to. ``LookupError`` when it is not in this document
        or cannot be told: another document is never fetched."""
        if ref not in self._targets:
            self._targets[ref] = self._locate(ref)
        return self._targets[ref]

    def choices(self, allowed: list[Any]) -> str:
        """The values of an ``enum`` of this schema, in words."""
        if id(allowed) not in self._choices:
            self._choices[id(allowed)] = _one_of(allowed)
        return self._choices[id(allowed)]

    def _locate(self, ref: str) -> Any:
        if self._rebased or not (ref == "#" or ref.startswith("#/")):
            raise LookupError(ref)
        node = self.root
        for part in unquote(ref[1:]).split("/")[1:]:
            key = part.replace("~1", "/").replace("~0", "~")
            if isinstance(node, dict):
                node = node[key]
            elif isinstance(node, list) and key.isdecimal() and len(key) <= _MAX_INDEX_DIGITS:
                node = node[int(key)]
            else:
                raise LookupError(ref)
        return node

    def pattern(self, pattern: str) -> _Pattern | None:
        """The compiled pattern, or None when it is not checked: it is not of the grammar above
        (a lookahead, say), the Rust engine does not take it, or it is past the bounds."""
        if pattern not in self._patterns:
            self._patterns[pattern] = self._compile(pattern)
        return self._patterns[pattern]

    def _compile(self, pattern: str) -> _Pattern | None:
        if len(pattern) > _MAX_PATTERN_CHARS or self._compiled >= _MAX_COMPILED:
            return None
        self._compiled += 1 + len(pattern) // _READ_CHARS  # judged or not
        size = _pattern_size(pattern)
        if size is None or self._compiled + size > _MAX_COMPILED:
            return None
        self._compiled += size  # also when it fails below: that takes as long
        rust = core_schema.str_schema(pattern=pattern, regex_engine="rust-regex")
        try:
            return _Pattern(size, SchemaValidator(rust))
        except SchemaError:
            return None

    # ---- the schema's own rules ----------------------------------------------------------

    def _check_itself(self) -> None:
        dangling: list[tuple[Path, str]] = []
        seen: set[int] = set()
        todo: list[tuple[Any, Path]] = [(self.root, ())]
        while todo:
            node, path = todo.pop()
            if isinstance(node, bool) or id(node) in seen:
                continue
            if not isinstance(node, dict):
                raise _invalid(path, f"{_shown(node)} is not a schema")
            seen.add(id(node))
            if path and isinstance(node.get("$id"), str):
                self._rebased = True
            _check_words(node, path)
            todo.extend(_children(node, path))
            ref = node.get("$ref")
            if isinstance(ref, str) and (ref == "#" or ref.startswith("#/")):
                try:
                    # Not target(), which keeps the answer: an "$id" may still turn up.
                    todo.append((self._locate(ref), (*path, "$ref")))
                except LookupError:
                    dangling.append(((*path, "$ref"), ref))
        if dangling and not self._rebased:
            path, ref = dangling[0]
            raise _invalid(path, f"{_shown(ref)} points to nothing in the schema")


def _invalid(path: Path, text: str) -> InvalidSchema:
    return InvalidSchema(clean_text(f"{_where(path, 'the schema')}: {text}"))


def _check_words(node: dict[str, Any], path: Path) -> None:
    """The values of a schema's own words, as JSON Schema's meta-schema asks. Also taken: the
    true and false of draft 4's ``exclusiveMinimum``, which OpenAPI 3.0 converters still write."""

    def need(word: str, ok: bool, expected: str) -> None:
        if not ok:
            raise _invalid((*path, word), f"expected {expected}, got {_shown(node[word])}")

    if "type" in node:
        names = node["type"] if isinstance(node["type"], list) else [node["type"]]
        ok = bool(names) and all(isinstance(n, str) and n in _TYPES for n in names)
        need("type", ok, f"one or more of {', '.join(sorted(_TYPES))}")
    if "enum" in node:
        need("enum", isinstance(node["enum"], list), "a list")
    for word in ("$ref", "pattern"):
        if word in node:
            need(word, isinstance(node[word], str), "a string")
    if "uniqueItems" in node:
        need("uniqueItems", isinstance(node["uniqueItems"], bool), "true or false")
    for word in _NUMBER_WORDS:
        if word in node:
            need(word, _is_number(node[word]), "a number")
    if "multipleOf" in node:
        need("multipleOf", node["multipleOf"] > 0, "a number above 0")
    for word in _EXCLUSIVE_WORDS:
        if word in node:
            need(word, _is_number(node[word]) or isinstance(node[word], bool), "a number")
    for word in _COUNT_WORDS:
        if word in node:
            need(word, _is_integer(node[word]) and node[word] >= 0, "a whole number, 0 or more")
    if "required" in node:
        need("required", _is_names(node["required"]), "a list of property names")
    if "dependentRequired" in node:
        value = node["dependentRequired"]
        ok = isinstance(value, dict) and all(_is_names(names) for names in value.values())
        need("dependentRequired", ok, "an object of lists of property names")
    for word in _SCHEMA_LIST_WORDS:
        if word in node:
            need(word, isinstance(node[word], list), "a list of schemas")
    for word in _SCHEMA_MAP_WORDS:
        if word in node:
            need(word, isinstance(node[word], dict), "an object of schemas")


def _children(node: dict[str, Any], path: Path) -> Iterator[tuple[Any, Path]]:
    """The schemas directly inside a schema whose words were checked, each with its path."""
    for word in _SCHEMA_WORDS:
        if word in node and not (word == "items" and isinstance(node[word], list)):
            yield node[word], (*path, word)
    for word in (*_SCHEMA_LIST_WORDS, "items"):
        children = node.get(word)
        for index, child in enumerate(children if isinstance(children, list) else ()):
            yield child, (*path, word, index)
    for word in _SCHEMA_MAP_WORDS:
        for name, child in node.get(word, {}).items():
            if not (word == "dependencies" and _is_names(child)):
                yield child, (*path, word, name)


class _Check:
    """One check of one value: the work done so far, and what was found on the way."""

    def __init__(self, schema: Schema) -> None:
        self._schema = schema
        self._steps = 0
        self._matched = 0  # the work of the patterns, in the units of _MAX_MATCHED
        # By the ids of a schema and a value. Both stay alive, and unchanged, for the whole
        # check, so an id names one thing. None: being checked now, further up.
        self._found: dict[tuple[int, int], _Found | None] = {}
        self._frozen: dict[int, Hashable] = {}
        self._keys: dict[Hashable, Hashable] = {}  # of the lists and objects, by what they hold
        self._differing: dict[int, bool] = {}

    def _spend(self, steps: int) -> None:
        self._steps += steps
        if self._steps > _MAX_STEPS:
            raise Unchecked("checking it takes too much work")

    def run(self, schema: Any, value: Any) -> _Found:
        self._spend(1)
        if schema is True or schema == {}:
            return _FITS
        if schema is False:
            return _fail("is not allowed here")
        key = (id(schema), id(value))
        if key in self._found:
            # None: a "$ref" that leads back to itself without going into the value. It says
            # nothing, so it refuses nothing.
            return self._found[key] or _UNSURE
        self._found[key] = None
        found = self._found[key] = self._run(schema, value)
        return found

    def _run(self, schema: dict[str, Any], value: Any) -> _Found:
        if value is None and schema.get("nullable") is True:
            return _UNSURE  # OpenAPI's way to allow null; not JSON Schema, and meant all the same
        parts = []
        if "$ref" in schema:
            parts.append(self._ref(schema["$ref"], value))
            if not self._schema.ref_siblings_count:
                return parts[0]
        if "type" in schema:
            self._spend(len(schema["type"]) // _NAMES_PER_STEP)
            wrong_type = _check_type(schema["type"], value)
            if wrong_type.problems:
                return wrong_type  # what the other words say of a value of the wrong type is noise
        if any(word in schema for word in _UNCHECKED_WORDS):
            parts.append(_UNSURE)
        parts.append(self._listed(schema, value))
        if _is_number(value):
            parts.append(_check_number(schema, value))
        elif isinstance(value, str):
            parts.append(self._string(schema, value))
        elif isinstance(value, list):
            parts.append(self._array(schema, value))
        elif isinstance(value, dict):
            parts.append(self._object(schema, value))
        parts.append(self._combined(schema, value))
        return _all(parts)

    def _ref(self, ref: str, value: Any) -> _Found:
        try:
            target = self._schema.target(ref)
        except LookupError:
            return _UNSURE  # another document, or an anchor: not followed
        return self.run(target, value)

    def _listed(self, schema: dict[str, Any], value: Any) -> _Found:
        """``enum`` and ``const``."""
        for word in ("enum", "const"):
            if word not in schema:
                continue
            allowed = schema[word] if word == "enum" else [schema[word]]
            self._spend(len(allowed))
            mine = self._freeze(value)
            if not any(self._freeze(option) == mine for option in allowed):
                words = self._schema.choices(allowed) if word == "enum" else _one_of(allowed)
                return _wanted(words, value)
        return _FITS

    def _string(self, schema: dict[str, Any], value: str) -> _Found:
        parts = [_check_size(schema, "Length", len(value), "characters")]
        if "pattern" in schema:
            matches = self._matches(schema["pattern"], value)
            if matches is None:
                parts.append(_UNSURE)
            elif not matches:
                pattern = schema["pattern"][:_SHOWN_CHARS]
                parts.append(_fail(f"{_shown(value)} does not match the pattern {pattern}"))
        return _all(parts)

    def _matches(self, pattern: str, text: str) -> bool | None:
        """Whether the pattern is found in the text; None when that is not checked."""
        self._spend(1)  # a schema may hold thousands of patterns that are not judged
        # JSON Schema's regular expressions are JavaScript's: there \d and \w are ASCII only,
        # and in Rust they are not. So a pattern with a class is not judged on other text.
        if not text.isascii() and "\\" in pattern:
            return None
        compiled = self._schema.pattern(pattern)
        if compiled is None:
            return None
        work = compiled.size * (len(text) + 1)
        if self._matched + work > _MAX_MATCHED:
            return None  # not _spend: a wide pattern must not make a right value Unchecked
        self._matched += work
        if _READ_APART.search(text):
            return None
        if compiled.engine.isinstance_python(text):  # validate_python would build an error
            return True
        try:
            text.encode()
        except UnicodeEncodeError:
            return None  # a lone surrogate, which Rust refuses: that says nothing of the pattern
        return False

    def _array(self, schema: dict[str, Any], value: list[Any]) -> _Found:
        parts = [_check_size(schema, "Items", len(value), "items")]
        if schema.get("uniqueItems") is True and not self._differ(value):
            parts.append(_fail("the items must all be different"))
        items = schema.get("items", True)
        first = items if isinstance(items, list) else schema.get("prefixItems", [])
        rest = schema.get("additionalItems", True) if isinstance(items, list) else items
        for index, item in enumerate(value):
            each = first[index] if index < len(first) else rest
            parts.append(_inside(index, self.run(each, item)))
        if "contains" in schema:
            parts.append(self._contains(schema, value))
        return _all(parts)

    def _differ(self, items: list[Any]) -> bool:
        """Whether the items are all different: worked out once for a list, since thousands of
        parts of a schema may ask it of the same one."""
        if id(items) not in self._differing:
            self._spend(len(items) // _ITEMS_PER_STEP)
            self._differing[id(items)] = len({self._freeze(item) for item in items}) == len(items)
        return self._differing[id(items)]

    def _contains(self, schema: dict[str, Any], value: list[Any]) -> _Found:
        found = [self.run(schema["contains"], item) for item in value]
        surely = sum(f.fits for f in found)
        perhaps = sum(not f.problems for f in found)
        least, most = schema.get("minContains", 1), schema.get("maxContains")
        if perhaps < least:
            return _fail(f"{perhaps} items match its contains rule, fewer than {_number(least)}")
        if most is not None and surely > most:
            return _fail(f"{surely} items match its contains rule, more than {_number(most)}")
        return _Found(sure=surely == perhaps)

    def _object(self, schema: dict[str, Any], value: dict[str, Any]) -> _Found:
        self._spend(len(value))  # also for names that no schema looks at: an object may be wide
        parts = [_check_size(schema, "Properties", len(value), "properties")]
        needed = dict.fromkeys(self._paid(schema.get("required", [])))
        # These two go by the value's names, not the schema's: a schema may hold thousands of
        # dependencies, and every object in a list would pay for them all.
        for word in ("dependentRequired", "dependencies"):
            for names in _of_present(schema.get(word), value):
                if isinstance(names, list):
                    needed.update(dict.fromkeys(self._paid(names)))
        parts += [_fail(f"{_quoted(n)} is missing") for n in needed if n not in value]
        for word in ("dependentSchemas", "dependencies"):
            for child in _of_present(schema.get(word), value):
                if not isinstance(child, list):
                    parts.append(self.run(child, value))
        if "propertyNames" in schema:
            for name in value:
                parts.append(_inside(name, self.run(schema["propertyNames"], name)))
        parts += [self._property(schema, name, item) for name, item in value.items()]
        return _all(parts)

    def _paid(self, names: list[str]) -> list[str]:
        """These names, once the step that each one costs is paid."""
        self._spend(len(names))
        return names

    def _property(self, schema: dict[str, Any], name: str, item: Any) -> _Found:
        known = schema.get("properties", {})
        parts = [self.run(known[name], item)] if name in known else []
        maybe_named = False
        for pattern, child in schema.get("patternProperties", {}).items():
            matches = self._matches(pattern, name)
            maybe_named = maybe_named or matches is None
            if matches:
                parts.append(self.run(child, item))
        if maybe_named:
            parts.append(_UNSURE)
        elif not parts and "additionalProperties" in schema:
            rest = schema["additionalProperties"]
            if rest is False:
                return _fail(f"{_quoted(name)} is not one of its properties ({_names(known)})")
            parts.append(self.run(rest, item))
        return _inside(name, _all(parts))

    def _combined(self, schema: dict[str, Any], value: Any) -> _Found:
        """``allOf``, ``anyOf``, ``oneOf``, ``not`` and ``if``."""
        parts = [self.run(child, value) for child in schema.get("allOf", ())]
        if "anyOf" in schema:
            found = [self.run(child, value) for child in schema["anyOf"]]
            parts.append(_none_fit(found, value) or _Found(sure=any(f.fits for f in found)))
        if "oneOf" in schema:
            found = [self.run(child, value) for child in schema["oneOf"]]
            parts.append(_none_fit(found, value) or _exactly_one(found))
        if "not" in schema:
            inner = self.run(schema["not"], value)
            if inner.fits:
                parts.append(_fail(f"{_shown(value)} is what its schema rules out (not)"))
            elif not inner.problems:
                parts.append(_UNSURE)
        if "if" in schema:
            condition = self.run(schema["if"], value)
            branch = "then" if condition.fits else "else" if condition.problems else None
            parts.append(self.run(schema.get(branch, True), value) if branch else _UNSURE)
        return _all(parts)

    def _freeze(self, value: Any) -> Hashable:
        """A key that is equal for equal JSON values, for ``enum``, ``const`` and
        ``uniqueItems``. The order of an object's keys does not count.

        A list or an object gets a short key, the same for all that are equal. What it holds would
        do as a key too, but each use of it would read all of it again, to hash or to compare."""
        if not isinstance(value, dict | list):
            return _frozen_scalar(value)
        if id(value) not in self._frozen:
            self._spend(len(value) + 1)
            holds: Hashable = (
                frozenset((k, self._freeze(v)) for k, v in value.items())
                if isinstance(value, dict)
                else tuple(self._freeze(v) for v in value)
            )
            # The number as text, for the reason in _frozen_scalar.
            new = (_kind(value), str(len(self._keys)))
            self._frozen[id(value)] = self._keys.setdefault(holds, new)
        return self._frozen[id(value)]


def _frozen_scalar(value: Any) -> Hashable:
    """1 and 1.0 are one number, and true is not 1.

    A number is kept as text because Python hashes whole numbers the same way in every process:
    a server could send thousands that all collide, and a set of them would take minutes. The
    hash of a text is different in each process."""
    if not _is_number(value):
        return (_kind(value), value)
    if value != value:
        return object()  # a NaN equals nothing, not even itself
    return ("number", hex(int(value)) if _is_integer(value) else repr(value))


def _pattern_size(pattern: str) -> int | None:
    """About how much work a pattern is to the engine, in units of one plain character; None when
    it is not all of the grammar above. Never 0, not even for "": the engine reads the text for any
    pattern, and a match pays the size times the length of the text. A count copies what it repeats,
    and a count around a count multiplies. Groups, repeats and choices are states of the engine as
    well, so each is counted and multiplied like the rest: ``((a)){3}`` has 18."""
    outer: list[int] = []  # the size so far of each group that is still open
    total = at = 0
    while at < len(pattern):
        part = _PATTERN_PART.match(pattern, at)
        if part is None:
            return None
        at = part.end()
        if part["open"]:
            if len(outer) == _MAX_GROUPS_DEEP:
                return None
            outer.append(total)
            total = 0
            continue
        if part["edge"]:
            total += 1
            continue
        if part["close"]:
            if not outer:
                return None
            size, total = total + _GROUP_SIZE, outer.pop()
        else:
            size = _atom_size(part)
        total += _repeated(size, part)
    return None if outer else max(1, total)


def _atom_size(part: re.Match[str]) -> int:
    text = part["atom"]
    known = sum(1 for found in _KNOWN_CLASS.finditer(text) if found[1] is None)
    wide = known + (text == "." or part["negated"] is not None)
    return max(1, wide * _CLASS_SIZE)


def _repeated(size: int, part: re.Match[str]) -> int:
    if not part["repeat"]:
        return size
    copies = max(1, int(part["least"] or 0), int(part["most"] or 0))
    return (size + 1) * copies  # with the choice of each copy: once more, or go on


# ---- Checks that look at the value alone ---------------------------------------------------


def _check_type(wanted: str | list[str], value: Any) -> _Found:
    names = wanted if isinstance(wanted, list) else [wanted]
    kinds = {_kind(value)}
    if _is_integer(value):
        kinds.add("integer")
    if kinds & set(names):
        return _FITS
    return _wanted(" or ".join(dict.fromkeys(names)), value)


def _check_number(schema: dict[str, Any], value: float) -> _Found:
    low, high = schema.get("minimum"), schema.get("maximum")
    above, below = schema.get("exclusiveMinimum"), schema.get("exclusiveMaximum")
    if above is True:  # draft 4: it makes "minimum" exclusive
        low, above = None, low
    if below is True:
        high, below = None, high
    # A NaN (Python servers send it) fits no comparison, so each test asks what is wrong.
    if low is not None and value < low:
        return _wanted(f"{_number(low)} or more", value)
    if high is not None and value > high:
        return _wanted(f"{_number(high)} or less", value)
    if above is not None and above is not False and value <= above:
        return _wanted(f"more than {_number(above)}", value)
    if below is not None and below is not False and value >= below:
        return _wanted(f"less than {_number(below)}", value)
    step = schema.get("multipleOf")
    if step is None or value == 0:
        return _FITS
    if _is_extreme(value) or _is_extreme(step):
        return _UNSURE
    if not _is_multiple(value, step):
        return _wanted(f"a multiple of {_number(step)}", value)
    return _FITS


def _check_size(schema: Mapping[str, Any], word: str, size: int, unit: str) -> _Found:
    least, most = schema.get(f"min{word}"), schema.get(f"max{word}")
    if least is not None and size < least:
        return _fail(f"expected at least {_number(least)} {unit}, got {size}")
    if most is not None and size > most:
        return _fail(f"expected at most {most} {unit}, got {size}")
    return _FITS


def _is_extreme(value: float) -> bool:
    """Whether a number (not 0) is so large, or so near to 0, that exact division is slow. An
    infinity and a NaN are too."""
    return not 2.0**-_LONG_NUMBER_BITS <= abs(value) < 2**_LONG_NUMBER_BITS


def _is_multiple(value: float, step: float) -> bool:
    """In whole numbers: with two Fractions, a check of nothing but this took twice as long."""
    (top, bottom), (step_top, step_bottom) = _exact(value), _exact(step)
    return (top * step_bottom) % (bottom * step_top) == 0


def _exact(value: float) -> tuple[int, int]:
    """A finite number exactly as JSON writes it, as a fraction, so 19.99 is a multiple of 0.01."""
    return (value, 1) if isinstance(value, int) else Decimal(repr(value)).as_integer_ratio()


# ---- Putting findings together -------------------------------------------------------------


def _fail(text: str) -> _Found:
    return _Found((_Problem((), text),))


def _wanted(wanted: str, value: Any) -> _Found:
    if len(wanted) > _MAX_WANTED_CHARS:
        wanted = wanted[:_MAX_WANTED_CHARS] + "..."
    return _Found((_Problem((), f"expected {wanted}, got {_shown(value)}", wanted),))


def _all(parts: list[_Found]) -> _Found:
    """Every part must hold. Only as many problems are kept as a message needs: a schema
    that reaches one part along 2 ** 40 paths must not make that many copies of its problem."""
    problems = (problem for part in parts for problem in part.problems)
    return _Found(
        tuple(itertools.islice(problems, _MAX_PROBLEMS + 1)), all(part.sure for part in parts)
    )


def _inside(key: str | int, found: _Found) -> _Found:
    """What was found in one property or item, seen from the value that holds it."""
    if not found.problems:
        return found
    return found._replace(problems=tuple(p._replace(path=(key, *p.path)) for p in found.problems))


def _none_fit(found: list[_Found], value: Any) -> _Found | None:
    """The problem when a value surely fits none of the schemas of an anyOf or oneOf."""
    if any(not each.problems for each in found):
        return None
    if not found:
        return _FITS  # an empty list of choices is a mistake, not a rule
    problems = [each.problems[0] for each in found]
    choices = [p.wanted for p in problems if p.wanted is not None and not p.path]
    if len(choices) == len(problems):
        return _wanted(" or ".join(dict.fromkeys(choices)), value)
    # The branch that got furthest into the value is most likely the one that was meant.
    closest = max(problems, key=lambda p: len(p.path))
    return _Found((closest._replace(text=f"{closest.text} (the closest of {len(found)} forms)"),))


def _exactly_one(found: list[_Found]) -> _Found:
    surely = sum(each.fits for each in found)
    if surely > 1:
        return _fail(f"it fits {surely} of the forms its schema allows, and must fit exactly one")
    return _Found(sure=surely == 1 and sum(not each.problems for each in found) == 1)


# ---- Words for a message -------------------------------------------------------------------


def _where(path: Path, whole: str) -> str:
    text = "".join(f"[{part}]" if isinstance(part, int) else f".{part}" for part in path)
    return text.removeprefix(".")[:200] or whole


def _shown(value: Any) -> str:
    """A value, short: ``the string "2"``, ``5``, ``an object``."""
    if isinstance(value, dict | list):
        return "an object" if isinstance(value, dict) else "a list"
    if isinstance(value, str):
        cut = value[:_SHOWN_CHARS] + ("..." if len(value) > _SHOWN_CHARS else "")
        return f"the string {json.dumps(cut, ensure_ascii=False)}"
    return _number(value) if _is_number(value) else json.dumps(value)


def _number(value: float) -> str:
    if isinstance(value, int) and value.bit_length() > _LONG_NUMBER_BITS:
        return "a very large number"
    return json.dumps(value)


def _quoted(name: str) -> str:
    return json.dumps(name[:_SHOWN_CHARS], ensure_ascii=False)


def _one_of(allowed: list[Any]) -> str:
    if len(allowed) == 1:
        return _shown(allowed[0])
    shown = [
        json.dumps(option, ensure_ascii=False)[:_SHOWN_CHARS] for option in allowed[:_NAMES_SHOWN]
    ]
    return "one of " + ", ".join(shown) + (", ..." if len(allowed) > _NAMES_SHOWN else "")


def _names(known: Mapping[str, Any]) -> str:
    names = [name[:_SHOWN_CHARS] for name in itertools.islice(known, _NAMES_SHOWN)]
    return (", ".join(names) or "it has none") + (", ..." if len(known) > _NAMES_SHOWN else "")


def _of_present(by_name: Mapping[str, Any] | None, value: Mapping[str, Any]) -> list[Any]:
    """What a map of the schema holds for the names that the value has."""
    return [by_name[name] for name in value if name in by_name] if by_name else []


def _kind(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, int | float):
        return "number"
    if isinstance(value, str):
        return "string"
    return "array" if isinstance(value, list | tuple) else "object"


def _is_number(value: Any) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool)


def _is_integer(value: Any) -> bool:
    """1 and 1.0: JSON has one kind of number."""
    return _is_number(value) and (isinstance(value, int) or value.is_integer())


def _is_names(value: Any) -> bool:
    return isinstance(value, list) and all(isinstance(name, str) for name in value)
