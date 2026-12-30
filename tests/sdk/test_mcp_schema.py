"""Tests for meshloop.mcp._schema: the JSON Schema checker for MCP arguments and results (T-4).

Its one promise is that it reports only what is surely wrong, so the tests come in three parts:
what it refuses and in which words, what it must let through because it does not check it, and
what a hostile schema cannot make it do. The last test compares it with the jsonschema package
on thousands of random schemas, where that package is installed (the evals extra).
"""

from __future__ import annotations

import contextlib
import math
import random
import re
import time
from typing import Any

import pytest

from meshloop.mcp._schema import (
    _MAX_COMPILED,
    _MAX_MATCHED,
    _MAX_STEPS,
    InvalidSchema,
    Schema,
    Unchecked,
    _Check,
    _pattern_size,
)


def problems(schema: Any, value: Any) -> str | None:
    return Schema(schema).problems(value, "arguments")


# ---- What is wrong, in words a model can act on -----------------------------------------------


@pytest.mark.parametrize(
    ("schema", "value", "expected"),
    [
        ({"type": "integer"}, "2", 'arguments: expected integer, got the string "2"'),
        ({"type": "integer"}, True, "arguments: expected integer, got true"),
        ({"type": "integer"}, 2.5, "arguments: expected integer, got 2.5"),
        ({"type": ["string", "null"]}, 5, "arguments: expected string or null, got 5"),
        ({"enum": ["a", 1]}, "b", 'arguments: expected one of "a", 1, got the string "b"'),
        ({"enum": [1]}, True, "arguments: expected 1, got true"),
        ({"const": {"a": 1}}, {"a": 2}, "arguments: expected an object, got an object"),
        ({"minimum": 0}, -1, "arguments: expected 0 or more, got -1"),
        ({"maximum": 0}, 1, "arguments: expected 0 or less, got 1"),
        ({"exclusiveMinimum": 0}, 0, "arguments: expected more than 0, got 0"),
        ({"exclusiveMaximum": 0}, 0, "arguments: expected less than 0, got 0"),
        ({"multipleOf": 0.01}, 0.015, "arguments: expected a multiple of 0.01, got 0.015"),
        ({"minLength": 2}, "a", "arguments: expected at least 2 characters, got 1"),
        ({"maxItems": 1}, [1, 2], "arguments: expected at most 1 items, got 2"),
        ({"uniqueItems": True}, [1, 1.0], "arguments: the items must all be different"),
        (
            {"uniqueItems": True},
            [{"a": [1], "b": {}}, [], {"b": {}, "a": [1.0]}],
            "arguments: the items must all be different",
        ),
        ({"multipleOf": 4}, 10**20 + 1, f"arguments: expected a multiple of 4, got {10**20 + 1}"),
        (
            {"pattern": "^a"},
            "b",
            'arguments: the string "b" does not match the pattern ^a',
        ),
        ({"required": ["to"]}, {}, 'arguments: "to" is missing'),
        ({"dependentRequired": {"a": ["b"]}}, {"a": 1}, 'arguments: "b" is missing'),
        ({"dependencies": {"a": ["b"]}}, {"a": 1}, 'arguments: "b" is missing'),
        (
            {"properties": {"a": {}}, "additionalProperties": False},
            {"b": 1},
            'arguments: "b" is not one of its properties (a)',
        ),
        (
            {"properties": {"rows": {"items": {"properties": {"id": {"type": "integer"}}}}}},
            {"rows": [{"id": 1}, {"id": "x"}]},
            'rows[1].id: expected integer, got the string "x"',
        ),
        (
            {"anyOf": [{"type": "string"}, {"type": "null"}]},
            5,
            "arguments: expected string or null, got 5",
        ),
        (
            {"anyOf": [{"type": "null"}, {"properties": {"k": {"type": "integer"}}}]},
            {"k": "v"},
            'k: expected integer, got the string "v" (the closest of 2 forms)',
        ),
        (
            {"oneOf": [{"type": "integer"}, {"type": "number"}]},
            1,
            "arguments: it fits 2 of the forms its schema allows, and must fit exactly one",
        ),
        (
            {"not": {"type": "null"}},
            None,
            "arguments: null is what its schema rules out (not)",
        ),
        (
            {"if": {"type": "string"}, "then": {"minLength": 1}},
            "",
            "arguments: expected at least 1 characters, got 0",
        ),
        (
            {"prefixItems": [{"type": "integer"}], "items": False},
            [1, 2],
            "[1]: is not allowed here",
        ),
        ({"items": [{"type": "integer"}]}, ["x"], '[0]: expected integer, got the string "x"'),
        (
            {"contains": {"type": "integer"}, "minContains": 2},
            [1, "a"],
            "arguments: 1 items match its contains rule, fewer than 2",
        ),
        (
            {"$ref": "#/$defs/a~1b", "$defs": {"a/b": {"type": "null"}}},
            1,
            "arguments: expected null, got 1",
        ),
        # Draft 4, which OpenAPI 3.0 converters still write.
        ({"minimum": 1, "exclusiveMinimum": True}, 1, "arguments: expected more than 1, got 1"),
    ],
)
def test_a_value_that_breaks_the_schema_is_named_with_what_was_expected(schema, value, expected):
    """Each message says where, what the schema wants and what was sent, so a model can fix its call."""
    assert problems(schema, value) == expected


def test_only_the_first_problems_are_shown():
    """A list of thousands of wrong rows must not fill the model's context."""
    found = problems({"items": {"type": "integer"}}, ["x"] * 1000)
    assert found is not None and found.count("expected integer") == 5
    assert found.endswith(" (and more)")


# ---- What must pass: right values, and everything the checker does not check ------------------


@pytest.mark.parametrize(
    ("schema", "value"),
    [
        ({}, 5),
        ({"type": "integer"}, 2.0),  # JSON has one kind of number
        ({"type": "integer", "minimum": -(10**400)}, 10**500),
        ({"multipleOf": 0.01}, 19.99),  # not one in binary floating point
        ({"type": "number", "maximum": 3, "multipleOf": 2}, math.nan),
        ({"uniqueItems": True}, [1, True, "1", [1], {"a": 1}]),
        ({"uniqueItems": True}, [[], {}, "", [[]], [{}], ["0"], "0", [0], [False]]),
        ({"multipleOf": 1e-7}, 0.0000123),
        ({"multipleOf": 2.5}, 10**20),
        ({"uniqueItems": True}, [math.nan, math.nan]),  # it equals nothing, itself included
        ({"not": {"multipleOf": 7}}, 7 * 10**80),  # too long to divide, so not judged
        ({"minimum": 5}, "words about numbers say nothing about a string"),
        ({"type": "string", "nullable": True}, None),  # OpenAPI's null
        ({"format": "email"}, "not an address"),
        ({"not": {"format": "email"}}, "x"),  # "format passed" would refuse it here
        ({"oneOf": [{"format": "email"}, {"format": "uri"}]}, "x"),
        ({"if": {"format": "email"}, "then": False, "else": False}, "x"),
        ({"contains": {"format": "email"}, "maxContains": 1}, ["x", "y"]),
        ({"unevaluatedProperties": False}, {"a": 1}),
        ({"$ref": "https://example.com/other.json"}, 5),  # another document: never fetched
        ({"not": {"$ref": "https://example.com/other.json"}}, 5),
        ({"$ref": "#anchor"}, 5),
        ({"$dynamicRef": "#node"}, 5),
        ({"$ref": "#"}, 5),  # leads only to itself, and says nothing
        # Below an "$id" a "#/..." points into another document than this one.
        ({"properties": {"a": {"$id": "https://x.test/a", "$ref": "#/$defs/no"}}}, {"a": 1}),
        # Drafts 3 to 7 ignore what stands beside a "$ref".
        (
            {
                "$schema": "http://json-schema.org/draft-07/schema#",
                "$ref": "#/definitions/a",
                "definitions": {"a": {"type": "string"}},
                "maxLength": 1,
            },
            "long",
        ),
        ({"pattern": "^(?=a)b"}, "x"),  # a lookahead: the engine does not take it
        ({"pattern": "^\\d+$"}, "\u0663"),  # \d means other things in other engines
        ({"pattern": "^[a[b]+$"}, "["),  # so does a "[" in a class
        ({"pattern": "^.{1,900}$"}, "b" * 20_000),  # too much to match
        ({"pattern": "^a{ 3 }$"}, "a{ 3 }"),  # text in JavaScript and Python, a count in Rust
        ({"pattern": r"^[\][a]]$"}, "a]"),  # and here after an escaped "]"
        ({"pattern": "^[^]]$"}, "x]"),  # JavaScript's [^] is any character
        ({"pattern": "(?x)^a #"}, "b"),  # a flag that changes how the rest is read
        ({"pattern": "^a"}, "\ud800"),
        ({"patternProperties": {"(?=a)": {}}, "additionalProperties": False}, {"b": 1}),
        ({"x-vendor": {"type": "nonsense"}}, 5),
    ],
)
def test_a_value_that_is_not_surely_wrong_passes(schema, value):
    """A refused call that the server would have taken is worse than one the server refuses itself: what is not checked never fails a value, not even under not, oneOf, if or contains."""
    assert problems(schema, value) is None


@pytest.mark.parametrize(
    "schema",
    [
        {"$schema": "https://json-schema.org/draft/2020-12/schema"},
        {"$schema": "http://json-schema.org/draft-07/schema#"},
        {},
    ],
    ids=["2020-12", "draft-07", "none"],
)
def test_the_words_of_every_draft_count_whatever_the_schema_says_it_is(schema):
    """A choice, not an oversight: a strict validator skips a word that the named draft does not have, but whoever wrote it meant it."""
    assert problems({**schema, "dependencies": {"a": ["b"]}}, {"a": 1}) is not None
    assert problems({**schema, "dependentRequired": {"a": ["b"]}}, {"a": 1}) is not None
    assert problems({**schema, "prefixItems": [{"type": "string"}]}, [1]) is not None
    assert problems({**schema, "items": [{"type": "string"}]}, [1]) is not None


# ---- Schemas that are wrong themselves --------------------------------------------------------


@pytest.mark.parametrize(
    ("schema", "where"),
    [
        ({"type": "int"}, "type"),
        ({"type": []}, "type"),
        ({"properties": []}, "properties"),
        ({"properties": {"a": "string"}}, "properties.a"),
        ({"properties": {"a": {"required": True}}}, "properties.a.required"),
        ({"items": 3}, "items"),
        ({"anyOf": {"type": "string"}}, "anyOf"),
        ({"enum": "a"}, "enum"),
        ({"minimum": "3"}, "minimum"),
        ({"multipleOf": 0}, "multipleOf"),
        ({"maxLength": -1}, "maxLength"),
        ({"pattern": 5}, "pattern"),
        ({"uniqueItems": 1}, "uniqueItems"),
        ({"dependentRequired": {"a": "b"}}, "dependentRequired"),
        ({"$ref": 5}, "$ref"),
        ({"$ref": "#/$defs/Missing"}, "$ref"),
        ({"$defs": {"a": {"allOf": [{"type": "x"}]}}}, "$defs.a.allOf[0].type"),
        ({"$ref": "#/x-shared/a", "x-shared": {"a": {"type": "x"}}}, "$ref.type"),
        ("a string", "the schema"),
    ],
)
def test_a_schema_that_breaks_the_rules_says_where(schema, where):
    """The person who runs the server needs the place, not only that something is wrong."""
    with pytest.raises(InvalidSchema) as caught:
        Schema(schema)
    assert str(caught.value).startswith(f"{where}: ")


# ---- A hostile schema or value ----------------------------------------------------------------


def _doubling(levels: int) -> dict[str, Any]:
    """2 ** levels paths to one leaf."""
    defs: dict[str, Any] = {
        f"d{i}": {"allOf": [{"$ref": f"#/$defs/d{i + 1}"}] * 2} for i in range(levels)
    }
    return {"$defs": {**defs, f"d{levels}": {"type": "string"}}, "$ref": "#/$defs/d0"}


def _cost(schema: dict[str, Any], value: Any) -> float:
    """Processor time of one check, since other work on the machine does not count."""
    ready = Schema(schema)  # a new one each time: a schema keeps what it has worked out
    started = time.process_time()
    with contextlib.suppress(Unchecked):
        ready.problems(value, "result")
    return time.process_time() - started


def _is_dear(schema: dict[str, Any], value: Any) -> bool:
    """Whether a check takes six times as long as a plain one that uses up all its steps; the dearest known takes 2.5 times, and a cost that is not counted 10 times and up. A limit in seconds would measure the machine: one of GitHub's was seven times slower than a laptop. Three tries, since a moment's slowness is no finding and an uncounted cost is there each time."""
    plain = {"items": {"type": "integer"}}, list(range(1000, 201_000))
    for _ in range(3):
        cost = _cost(schema, value)
        if cost < 0.5 or cost < 6 * _cost(*plain):  # seconds: fast enough on any machine
            return False
    return True


def test_the_work_of_a_check_is_bounded():
    """The check runs on the event loop, over a schema and a result that a server chose: no exponential pattern, no doubling of references, no deep or endless value may hold it."""
    started = time.process_time()  # other work on the machine does not count
    assert problems({"pattern": "^(a+)+$"}, "a" * 9_000 + "!") is not None  # re would never end
    assert problems(_doubling(40), 5) is not None  # 2 ** 40 paths, each pair checked once
    deep: list[Any] = []
    for _ in range(5_000):
        deep = [deep]
    with pytest.raises(Unchecked, match="nested too deeply"):
        problems({"items": {"$ref": "#"}}, deep)
    with pytest.raises(Unchecked, match="too much work"):
        problems({"items": {"type": "integer"}}, list(range(1000, 201_000)))
    assert time.process_time() - started < 20  # seconds; it takes well under one


_NAMES = [str(i) for i in range(5_500)]
_OBJECTS: list[Any] = [{} for _ in range(45_000)]
_HUGE = 10**4_200
_TOO_MUCH = "it takes too much work"
_TWINS = "the items must all be different"
_NUMBERS = [i + 0.5 for i in range(44_000)]


def _in_lists(value: Any, levels: int) -> Any:
    for _ in range(levels):
        value = [value]
    return value


def _at_each_level(schema: dict[str, Any], levels: int) -> dict[str, Any]:
    """``schema`` for a list, for the list in it, and so on; written once."""
    nested: dict[str, Any] = {}
    for _ in range(levels):
        nested = {"$ref": "#/$defs/each", "items": nested}
    return {**nested, "$defs": {"each": schema}}


_RANGES = "".join(chr(0x4E00 + 2 * i) for i in range(900))  # no two of them are neighbours


@pytest.mark.parametrize(
    ("schema", "value", "expected"),
    [
        pytest.param(
            {"items": {"type": ["null"] * 7_900 + ["string"]}},
            [str(i) for i in range(45_000)],
            _TOO_MUCH,
            id="type-list",
        ),
        pytest.param(
            {"items": {"required": ["a"] * 12_000}}, _OBJECTS, _TOO_MUCH, id="required-repeated"
        ),
        pytest.param(
            {"items": {"dependentRequired": {"k": ["k"] * 12_000}}},
            [{"k": 1} for _ in range(45_000)],
            _TOO_MUCH,
            id="names-of-one-dependency",
        ),
        pytest.param(
            {"anyOf": [{"title": name} for name in _NAMES]},
            dict.fromkeys((str(i) for i in range(50_000)), 1),
            _TOO_MUCH,
            id="wide-object",
        ),
        pytest.param(
            {"items": {"patternProperties": {f"\\d{name}": True for name in _NAMES}}},
            [{"\u00e9": 1} for _ in range(45_000)],
            _TOO_MUCH,
            id="patterns-not-judged",
        ),
        # The rest is checked, in a time that does not grow with the schema.
        pytest.param(
            {"items": {"dependencies": {name: [] for name in _NAMES}}}, _OBJECTS, None, id="deps"
        ),
        pytest.param(
            {"items": {"dependentRequired": {name: [] for name in _NAMES}}},
            _OBJECTS,
            None,
            id="dependent-required",
        ),
        pytest.param(
            {"items": {"minimum": _HUGE}},
            list(range(1_000, 46_000)),
            "expected a very large number or more, got 1000",
            id="huge-minimum",
        ),
        pytest.param(
            {"items": {"allOf": [{"multipleOf": _HUGE // (10**2_100 + i)} for i in range(14)]}},
            [_HUGE + i for i in range(3_700)],
            None,
            id="division-of-huge-numbers",
        ),
        pytest.param(
            {"uniqueItems": True},
            [i * (2**61 - 1) for i in range(1, 60_000)],  # Python's hash of each is 0
            None,
            id="colliding-numbers",
        ),
        pytest.param(
            {"items": {"contains": {}, "minContains": _HUGE}},
            [[] for _ in range(98_000)],  # one list repeated would be checked once
            "0 items match its contains rule, fewer than a very large number",
            id="a-long-minContains-written-for-each-list",
        ),
        pytest.param({"uniqueItems": True}, [1] * 5_000_000, _TOO_MUCH, id="millions-of-items"),
        pytest.param(
            {"allOf": [{"uniqueItems": True} for _ in range(2_300)]},
            [_NUMBERS, [*_NUMBERS]],
            _TWINS,
            id="equal-lists-compared-again",
        ),
        pytest.param(
            {"allOf": [{"uniqueItems": True} for _ in range(2_900)]},
            ["a" * 40_000_000 for _ in range(2)],
            _TWINS,
            id="equal-texts-compared-again",
        ),
        pytest.param(  # Python before 3.14 hashes a tuple again at each use
            _at_each_level({"allOf": [{"uniqueItems": True} for _ in range(2_300)]}, 10),
            _in_lists(_NUMBERS, 10),
            None,
            id="a-long-list-hashed-again",
        ),
        pytest.param(
            {"allOf": [{"pattern": ""} for _ in range(3_700)]},
            "a" * 1_000_000 + "\ud800",
            None,
            id="empty-patterns",
        ),
        pytest.param(
            {"items": {"pattern": "|".join(f"(a|ab){{0,{i}}}c" for i in range(21, 91))}},
            ["ab" * 4_500 + str(i) for i in range(10)],
            None,
            id="wide-pattern",
        ),
        pytest.param(
            {"allOf": [{"pattern": f"\\p{{L}}{{ 300 }}{i}"} for i in range(1_400)]},
            "x" * 50,
            None,
            id="counts-with-spaces",
        ),
        pytest.param(
            {"allOf": [{"pattern": f"\\pL{{60}}{i}"} for i in range(400)]},
            "x" * 50,
            None,
            id="classes-of-one-letter",
        ),
        pytest.param(
            {"allOf": [{"pattern": rf"[\][\w]{{1}}]{{150}}{i}"} for i in range(60)]},
            "x" * 50,
            None,
            id="a-class-in-a-class",
        ),
        pytest.param(
            {"allOf": [{"pattern": f"[\\\n[\\w]]{{200}}{i}"} for i in range(46)]},
            "x" * 50,
            None,
            id="a-class-in-a-class-behind-a-newline",
        ),
        pytest.param(
            {"items": {"pattern": "(a|b)*a" + "(" * 220 + "[ab]" + ")" * 220 + "{400}c"}},
            ["".join(random.Random(i).choices("ab", k=3_000)) for i in range(5)],
            None,
            id="groups-in-groups",
        ),
        pytest.param(
            {"allOf": [{"pattern": "(a|b)" * 198 + f"{i}{{"} for i in range(8_000)]},
            "x" * 50,
            None,
            id="patterns-wrong-at-the-end",
        ),
        pytest.param(
            {"allOf": [{"pattern": f"[{_RANGES}]{{{i}}}"} for i in range(150, 200)]},
            "x" * 50,
            None,
            id="classes-of-many-ranges",
        ),
    ],
)
def test_no_part_of_a_hostile_schema_is_free(schema, value, expected):
    """A step costs about the same whatever the schema holds. Each of these held the event loop for 2.5 seconds to minutes while its loop, its message or its numbers were not counted, and lease renewal stood still with it."""
    ready = Schema(schema)
    if expected == _TOO_MUCH:
        with pytest.raises(Unchecked, match="too much work"):
            ready.problems(value, "result")
    else:
        found = ready.problems(value, "result")
        assert found is None if expected is None else expected in str(found)
    assert not _is_dear(schema, value)


def test_the_key_of_a_long_list_is_short_and_shared_by_equal_ones():
    """A key is hashed and compared at every use, so what a list holds must not be in it: under 250 levels of lists, or against thousands of an enum's, all of it would be read again each time."""
    check = _Check(Schema({}))
    deep = _in_lists(_NUMBERS, 5)
    assert len(repr(check._freeze(deep))) < 40
    assert check._freeze(deep) == check._freeze(_in_lists([*_NUMBERS], 5))
    assert check._freeze(deep) != check._freeze(_in_lists(_NUMBERS, 4))


def test_the_message_of_nested_choices_does_not_double():
    """Each anyOf names the choices of the anyOfs inside it, so 60 levels of two would make a text of 2 ** 60 parts."""

    def level(i: int) -> dict[str, Any]:
        below = {"$ref": f"#/$defs/{i + 1}"}
        return {"anyOf": [{"anyOf": [below, {"const": f"{side}{i}"}]} for side in "ab"]}

    schema = {"$ref": "#/$defs/0", "$defs": {str(i): level(i) for i in range(60)}}
    schema["$defs"]["60"] = {"const": "z"}
    found = problems(schema, 5)
    assert found is not None and len(found) < 1_000 and found.endswith("..., got 5")


def test_a_pattern_past_the_bounds_is_not_judged_and_refuses_nothing():
    """Compiling a wide pattern takes tens of milliseconds, and a long text makes a match take as long. Past the bounds a pattern says nothing: a right value is neither refused nor left unchecked for the size of a pattern."""
    wide = Schema({"properties": {f"p{i}": {"pattern": f"^.{{{i}}}$"} for i in range(900, 930)}})
    assert wide.problems({"p900": "x"}, "arguments") is not None
    for i in range(901, 929):
        wide.problems({f"p{i}": "x"}, "arguments")
    assert wide.problems({"p929": "x"}, "arguments") is None

    assert problems({"pattern": "^.{950}$"}, "x") is None  # on its own too large

    texts = Schema({"properties": {"a": {"pattern": "^.{1,400}$"}, "b": {"type": "integer"}}})
    assert texts.problems({"a": "x" * 1_000}, "arguments") is not None
    assert texts.problems({"a": "x" * 10_000}, "arguments") is None
    assert "b: expected integer" in str(texts.problems({"a": "x" * 10_000, "b": "x"}, "arguments"))


@pytest.mark.parametrize(
    ("pattern", "size"),
    [
        ("", 1),  # the engine reads the text for it all the same
        ("^a+$", 4),
        (r"\+\\w", 3),
        ("(a{10}b){20}", (11 * 2 - 1 + 2 + 1) * 20),
        ("((a|b){2,3}){4,}c", ((6 * 3) + 3) * 4 + 1),
        (r"\d{4}-\d{2}", 67),
        (r"[^\]]{5}[a-z\w]{2}", 77),
        (r"[\w\D]", 20),
        (r"[^\\d]", 10),
        (".{3}", 33),
        ("(?:a{0}){2}", 10),
        ("((a)){3}", 18),  # a group is work too, and so is each copy of it
        ("(((((a)))))", 11),
        ("(){7}", 21),
        ("a||b", 4),
        ("a{99999}", 199_998),
    ],
)
def test_the_size_of_a_pattern_counts_every_copy(pattern, size):
    """The bounds rest on this number: each part of the grammar costs something, a class such as \\w costs ten, and a count multiplies all that it repeats, groups and choices included."""
    assert _pattern_size(pattern) == size


@pytest.mark.parametrize(
    "pattern",
    [
        # Counts that Rust takes, and JavaScript and Python read as text, or the other way round.
        *("a{ 3 }", "a{3 }", "a{3,\u2003}", "a{,3}", "a{", "a}", "{3}", "a{3"),
        # Two in a row, or on nothing.
        *("a{9}{9}", "a**", "a++", "*a", "^*", "(*a)", "a|+", r"\b{start}"),
        # Classes: one in another, an empty one, the operators of a set, a "-" in a bad place.
        *("[[a]]", "[[:alpha:]]", "[\\\n[\\w]]", r"[\][\w]]", "[]", "[]a]", "[^]", "[^]a]", "[a"),
        *("[a&&b]", "[a--b]", "[--a]", "[0-9--]", "[a~~b]", r"[\w-.]", r"[a-\d]", r"[\b]", "a]"),
        # Escapes that are not the same everywhere, or are whole tables of Unicode.
        *(r"\pL", r"\p{L}", r"\PN", r"\<a", r"\x41", r"\u0041"),
        *(r"\A", r"\B", r"\1", r"\e", "\\", "\\\n"),
        # Flags, lookarounds, named groups, comments.
        *("(?i)a", "(?x) a", "(?-u:a)", "(?=a)", "(?!a)", "(?<=a)", "(?<n>a)", "(?P<n>a)", "(?#a)"),
        # Groups that do not close, close twice, or go too deep.
        *("(a", "a)", "((((((a))))))", "(" * 220 + "[ab]" + ")" * 220),
        # What does not show, or is not ASCII.
        *("a\n", "a\t", "\x00", "\u00e9", "[\u4e00-\u9fff]"),
    ],
)
def test_a_pattern_outside_the_grammar_is_not_judged(pattern):
    """The parser must know every character. A spelling it does not know may be work that it does not count, or mean something else to Rust than to the server, so such a pattern refuses nothing."""
    assert _pattern_size(pattern) is None
    assert problems({"pattern": pattern}, "~") is None
    assert problems({"not": {"pattern": pattern}}, "a") is None


@pytest.mark.parametrize(
    "text",
    ["ab\n", "\n", "ab\r", "a\r\nb", *"\x1c\x1d\x1e\x1f", "\u2028", "a\u2029", "\U0001f600"],
    ids=ascii,
)
def test_a_text_that_engines_read_apart_is_not_judged(text):
    """Python's re takes "ab\\n" for ^[a-z]+$, and Rust and JavaScript do not. The server may use either, so the text is neither refused nor said to match."""
    for pattern in ("^[a-z]+$", "^.$", "^..$", r"^\s$", r"^\S+$"):
        assert problems({"pattern": pattern}, text) is None
        assert problems({"not": {"pattern": pattern}}, text) is None


def test_the_other_control_characters_are_judged():
    """A text of several lines is common. Only its last newline is read in two ways."""
    for text in ("a\nb", "a\tb", "\x0b", "\x0c", "\x00", "a\x7f"):
        assert "does not match" in str(problems({"pattern": "^[a-z]+$"}, text))
        assert problems({"not": {"pattern": r"[^a-z]"}}, text) is not None


@pytest.mark.parametrize(
    ("pattern", "right", "wrong"),
    [
        (r"^\d{4}-\d{2}-\d{2}$", "2026-12-26", "26/12/2026"),
        ("^[0-9]{4}-(0[1-9]|1[0-2])-(0[1-9]|[12][0-9]|3[01])$", "2026-12-26", "2026-13-26"),
        (r"^([01]\d|2[0-3]):[0-5]\d(:[0-5]\d)?$", "23:59", "24:00"),
        (
            r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(\.\d+)?(Z|[+-]\d{2}:\d{2})$",
            "2026-12-26T10:00:00.5+05:30",
            "2026-12-26 10:00",
        ),
        (
            "^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[1-8][0-9a-fA-F]{3}-[89abAB][0-9a-fA-F]{3}"
            "-[0-9a-fA-F]{12}$",
            "9b2e4c1a-1f5d-4b7a-8c3e-0123456789ab",
            "9b2e4c1a",
        ),
        ("^[a-z0-9]+(?:-[a-z0-9]+)*$", "a-page-2", "A page"),
        ("^[a-zA-Z0-9-_]+$", "a-B_9", "a b"),
        ("^[a-zA-Z0-9_-]{1,64}$", "get_page", "get page"),
        (r"^[\w.-]+/[\w.-]+$", "owner/repo.py", "owner"),
        ("^[A-Z][A-Z0-9]+-[0-9]+$", "PROJ-12", "proj-12"),
        (r"^[^\s@]+@[^\s@]+\.[^\s@]+$", "a@b.example", "a.example"),
        (r"^[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}$", "a.b+c@d.example", "a@b"),
        (
            r"^[a-zA-Z0-9.!#$%&'*+/=?^_`{|}~-]+@[a-zA-Z0-9](?:[a-zA-Z0-9-]{0,61}[a-zA-Z0-9])?"
            r"(?:\.[a-zA-Z0-9](?:[a-zA-Z0-9-]{0,61}[a-zA-Z0-9])?)*$",
            "a@b.example",
            "a b@c.example",
        ),
        (r"^https?:\/\/[^\s/$.?#].[^\s]*$", "https://a.example/b", "ftp://a.example"),
        ("^#(?:[0-9a-fA-F]{3}){1,2}$", "#ff8800", "#ff88"),
        (r"^\+[1-9]\d{6,14}$", "+919800000000", "9800000000"),
        ("^[a-f0-9]{40}$", "a1" * 20, "a1"),
        (r"^-?\d+(\.\d{1,2})?$", "-12.50", "12.505"),
        (
            r"^(?:(?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}(?:25[0-5]|2[0-4]\d|1?\d?\d)$",
            "10.0.0.1",
            "10.0.0.256",
        ),
        (
            r"^(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)(?:-((?:0|[1-9]\d*|\d*[a-zA-Z-]"
            r"[0-9a-zA-Z-]*)(?:\.(?:0|[1-9]\d*|\d*[a-zA-Z-][0-9a-zA-Z-]*))*))?"
            r"(?:\+([0-9a-zA-Z-]+(?:\.[0-9a-zA-Z-]+)*))?$",
            "1.2.3-rc.1+build.5",
            "1.2",
        ),
        ("^(asc|desc)$", "asc", "up"),
        ("^[CDG][A-Z0-9]{8,}$", "C012345678", "general"),
        (r"\S", "a", "  "),
    ],
)
def test_the_patterns_that_servers_write_are_judged(pattern, right, wrong):
    """Dates, times, ids, slugs, e-mail and web addresses, versions: a check that did not judge these would be worth little, so the grammar must hold them."""
    assert problems({"pattern": pattern}, right) is None
    assert "does not match the pattern" in str(problems({"pattern": pattern}, wrong))
    # "not" tells a pattern that matched from one that was not judged.
    assert problems({"not": {"pattern": pattern}}, right) is not None


_PIECES = [
    *"ab01 -_^$.|*+?()[]{}\\&~<>/,:=!#x\n\"'@%`;\u00e9",
    *(r"\w", r"\d", r"\W", r"\D", r"\s", r"\S", r"\b", r"\B", r"\-", r"\]", r"\[", r"\\", r"\/"),
    *(r"\<", r"\p", r"\x41", r"\n", r"\t", r"\v", "[a-z]", "[^a]", r"[\w-]", "[-a]", "[^", "[]"),
    *("{2}", "{1,2}", "{0,3}?", "{,2}", "{2,}", "(?:", "(?i)", "(a|b)", "(?:a)+", "0-9-_", "a-"),
    *("&&", "--", "~~", "[[", "]]"),
]


_TEXT_CHARS = "ab01-_ .^$|*+?()[]{}\\&~<>/,:=!#xZ\n\n\r\t\x0b\x0c\x00\x1c\x1f\x7f"


def test_a_pattern_that_is_judged_is_read_as_python_reads_it():
    """The grammar claims that its patterns mean the same to every engine, on every text that is judged. Random strings of the pieces that engines disagree on are tried, on texts with control characters too: whatever is judged, Rust and Python give the same verdict on. A pattern that Rust read in another way could refuse a right value, and could be work that nobody counted."""
    rng = random.Random(20261226)
    judged = 0
    for _ in range(40_000):
        pattern = "".join(rng.choices(_PIECES, k=rng.randint(1, 8)))
        if _pattern_size(pattern) is None:
            continue
        schema = Schema({"pattern": pattern})
        for _ in range(3):
            text = "".join(rng.choices(_TEXT_CHARS, k=rng.randint(0, 5)))
            refused = schema.problems(text, "arguments") is not None
            if schema._patterns[pattern] is None:
                with pytest.raises(re.error):  # a range that goes backwards, say
                    re.compile(pattern)
                break
            if not refused and problems({"not": {"pattern": pattern}}, text) is None:
                continue  # not judged
            assert refused != bool(re.search(pattern, text)), (pattern, text)
            judged += 1
    assert judged > 10_000


# Every part of the grammar, alone and together, and every way to repeat it. Whoever adds to the
# grammar adds it here too.
_WORST_PARTS = [
    *("a", r"\.", "[ab]", "[^c]", ".", r"\w", r"\W", r"\d", r"\D", r"\s", r"\S"),
    *(r"[\w-]", r"[^\w]"),
    *("a?b?", "(a|ab)", "(?:a|b|ab|ba)", "(((a)))", "(?:a*b*)", "(?:(?:a+)+)+", r"(?:\b|a|b)"),
    *("(?:|a|b)", "(?:^|a|b)", r"(?:\w|\W|.)", "[!#%')+/13579;=?ACEGIKMOQSUWYacegikmoqsuwy{}]"),
]
_WORST_SHAPES = {
    "short": "{part}",
    "exact": "(?:a|b)*a(?:{part}){{{n}}}[^ab]",
    "at-most": "a(?:{part}){{0,{n}}}$",
    "at-least": "(?:{part}){{{n},}}[cd]",
    "choices": "(?:{part}){{0,{n}}}c|a(?:{part}){{{n}}}|(?:(?:{part}){{1,9}}a){{9}}$",
    "nested": "(?:a(?:(?:{part}){{1,9}}b){{0,{n}}})*$",
}


def worst_check(part: str, shape: str, n: int) -> tuple[dict[str, Any], dict[str, Any]]:
    """A schema and a value that use up all that one check may cost: patterns to compile up to
    their bound, texts to match up to theirs, and small values with a pattern each for the rest.
    Last, a long text that ends in half a character, which the engine reads to its end each time:
    with the bound used up, only a pattern that costs nothing is still tried on it."""
    pattern = _WORST_SHAPES[shape].format(part=part, n=n)
    size = _pattern_size(pattern)
    assert size is not None, pattern
    length = min(3_000, _MAX_MATCHED // size - 5)
    rng = random.Random(pattern)
    texts = [
        "".join(rng.choices("ab" * 9 + "c .", k=length)) + str(i)
        for i in range(max(1, min(500, _MAX_MATCHED // (size * (length + 5)))))
    ]
    others = [{"pattern": f"{pattern}{i}"} for i in range(_MAX_COMPILED // size + 1)]
    again = [{"pattern": pattern} for _ in range(2_000)]
    small = (_MAX_STEPS - 100) // 2 - len(others) - len(texts) - len(again)
    schema = {
        "properties": {
            "small": {"items": {"pattern": "b$"}},
            "texts": {"items": {"pattern": pattern}},
            "one": {"allOf": others},
            "cut": {"allOf": again},
        }
    }
    small_texts = [str(i) for i in range(small)]
    cut = "a" * 3_000_000 + "\ud800"
    return schema, {"small": small_texts, "texts": texts, "one": "ab", "cut": cut}


@pytest.mark.parametrize(
    ("part", "shape"),
    [
        ("", "short"),
        *((part, [*_WORST_SHAPES][i % len(_WORST_SHAPES)]) for i, part in enumerate(_WORST_PARTS)),
    ],
)
def test_the_most_that_the_grammar_allows_is_bounded_work(part, shape):
    """The bounds must hold for what the parser lets through, and not only for the attacks someone thought of: each part of the grammar, repeated in each way, up to all three bounds at once."""
    schema, value = worst_check(part, shape, 20)
    Schema(schema).problems(value, "result")
    assert not _is_dear(schema, value)


# ---- Against the jsonschema package -----------------------------------------------------------

_SCALARS = [None, True, False, 0, 1, 2, 1.0, 2.5, -3, "", "a", "ab", "b1", "\u00e9", 10**20, 0.3]
_TYPES = ["array", "boolean", "integer", "null", "number", "object", "string"]


def _value(rng: random.Random, depth: int = 0) -> Any:
    pick = rng.random()
    if depth > 2 or pick < 0.55:
        return rng.choice(_SCALARS)
    if pick < 0.78:
        return [_value(rng, depth + 1) for _ in range(rng.randint(0, 3))]
    return {rng.choice("abc"): _value(rng, depth + 1) for _ in range(rng.randint(0, 3))}


def _schema(rng: random.Random, depth: int = 0) -> Any:
    """A random schema of words the checker checks in full."""
    if depth > 3 or rng.random() < 0.05:
        return rng.choice([True, False, {"type": rng.choice(_TYPES)}])

    def child() -> Any:
        return _schema(rng, depth + 1)

    words: dict[str, Any] = {
        "type": lambda: rng.choice([rng.choice(_TYPES), rng.sample(_TYPES, 2)]),
        "enum": lambda: [_value(rng, 1) for _ in range(rng.randint(1, 3))],
        "const": lambda: _value(rng, 1),
        "minimum": lambda: rng.choice([0, 1, 1.5]),
        "maximum": lambda: rng.choice([0, 1, 2.5]),
        "exclusiveMinimum": lambda: rng.choice([0, 1]),
        "exclusiveMaximum": lambda: rng.choice([1, 2]),
        "multipleOf": lambda: rng.choice([1, 2, 0.5]),
        "minLength": lambda: rng.randint(0, 2),
        "maxLength": lambda: rng.randint(0, 2),
        "pattern": lambda: rng.choice(["^a", "b$", "^[a-z]+$", "[0-9]"]),
        "items": child,
        "prefixItems": lambda: [child() for _ in range(rng.randint(1, 2))],
        "minItems": lambda: rng.randint(0, 2),
        "maxItems": lambda: rng.randint(0, 2),
        "uniqueItems": lambda: True,
        "contains": child,
        "minContains": lambda: rng.randint(0, 2),
        "maxContains": lambda: rng.randint(0, 2),
        "properties": lambda: {name: child() for name in rng.sample("abc", 2)},
        "required": lambda: rng.sample("abc", rng.randint(0, 2)),
        "additionalProperties": child,
        "patternProperties": lambda: {rng.choice(["^a", "b"]): child()},
        "propertyNames": child,
        "minProperties": lambda: rng.randint(0, 2),
        "maxProperties": lambda: rng.randint(0, 2),
        "dependentRequired": lambda: {"a": ["b"]},
        "dependentSchemas": lambda: {"a": child()},
        "allOf": lambda: [child() for _ in range(rng.randint(1, 3))],
        "anyOf": lambda: [child() for _ in range(rng.randint(1, 3))],
        "oneOf": lambda: [child() for _ in range(rng.randint(1, 3))],
        "not": child,
        "$ref": lambda: "#/$defs/x",
    }
    schema = {word: words[word]() for word in rng.sample(sorted(words), rng.randint(1, 5))}
    if rng.random() < 0.1:
        schema.update({"if": child(), "then": child(), "else": child()})
    return schema


def test_it_agrees_with_the_jsonschema_package_on_random_schemas():
    """On words both check in full, the two must give the same verdict on every value: a refusal jsonschema does not share would block a call the server takes."""
    jsonschema = pytest.importorskip("jsonschema")
    rng = random.Random(20261226)
    refused = 0
    for _ in range(4_000):
        schema, value = _schema(rng), _value(rng)
        if isinstance(schema, dict):
            loop = {"type": ["string", "array"], "items": {"$ref": "#/$defs/x"}}
            schema = {**schema, "$defs": {"x": loop}}
        fits = jsonschema.Draft202012Validator(schema).is_valid(value)
        found = problems(schema, value)
        assert (found is None) == fits, (schema, value, found)
        refused += not fits
    assert 1_000 < refused < 3_500  # both verdicts are common, so agreeing means something
