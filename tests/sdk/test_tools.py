"""Tests for meshloop.tools: how a Python function becomes a tool, and how one call runs.

Read top to bottom; the sections follow the life of a tool call:

 1. Schema          what the model sees, built from type hints
 2. Docstrings      where the tool and parameter descriptions come from
 3. ToolContext     facts the runner injects and the model never sees
 4. Set-up errors   mistakes caught as ConfigError, before any model call
 5. Toolbox         the agent's tools, by name
 6. parse()         checking the argument text the model wrote
 7. run()           calling the tool: threads, timeouts, failures, caps
 8. to_text, cap    turning a return value into the text the model reads
 9. Guarantees      direct calls, side effects, idempotency keys
10. Known bugs      strict xfails: each states the behaviour we want and fails today

Async tests are marked one by one with @pytest.mark.asyncio. A module-wide pytestmark
would make pytest-asyncio warn about every sync test, and most tests here are sync. Every
await is bounded by asyncio.timeout, so a broken test fails instead of hanging.
"""

import asyncio
import dataclasses
import enum
import functools
import hashlib
import inspect
import json
import logging
import re
import threading
from datetime import datetime
from typing import Annotated, Any, Literal, Optional

import pytest
from pydantic import BaseModel, Field

from meshloop import ConfigError, FunctionTool, Tool, Toolbox, ToolCall, ToolContext, tool
from meshloop.tools import ToolFailure, ToolOutcome, cap, idempotency_key, to_text

# ---------------------------------------------------------------------------------------
# Shared pieces: one call context, one way to run a call, a few small tools
# ---------------------------------------------------------------------------------------

RUN_ID, CALL_ID = "run-1", "call-1"
CTX = ToolContext(
    run_id=RUN_ID, call_id=CALL_ID, turn=1, idempotency_key=idempotency_key(RUN_ID, CALL_ID)
)


async def run_tool(t: Tool, arguments: str = "{}") -> ToolOutcome:
    """Run one call the way the agent does, through a Toolbox, bounded so it cannot hang."""
    call = ToolCall(id=CALL_ID, name=t.name, arguments=arguments)
    async with asyncio.timeout(5):
        return await Toolbox([t]).run(call, CTX)


@tool
def get_price(item: str) -> float:
    """Price of one unit of an item, in USD."""
    return 4.0


@tool
async def get_weather(city: str) -> str:
    """Current weather in a city."""
    return f"sunny in {city}"


class Address(BaseModel):
    """Where to deliver an order."""

    city: str
    pin_code: str | None = None


# FunctionTool(fn, name=..., ...) is exactly what @tool(name=..., ...) builds. The tests use
# it when the function already exists, e.g. FunctionTool(get_price.fn, name="x"): `.fn` is
# the original function inside a tool.


# ---------------------------------------------------------------------------------------
# 1. Schema: what the model sees, built from type hints
# ---------------------------------------------------------------------------------------


@tool
def every_type(
    text: str,
    count: int,
    ratio: float,
    enabled: bool,
    tags: list[str],
    mode: Literal["fast", "slow"],
    # Optional[int] is spelled the old way on purpose; it is the same type as int | None.
    maybe_count: Optional[int],  # noqa: UP045
    address: Address,
    note: Annotated[str, Field(description="A short note for the courier.")],
) -> str:
    """Accept one parameter of every kind of type hint the schema supports."""
    return "ok"


@pytest.mark.parametrize(
    ("param", "expected"),
    [
        pytest.param("text", {"type": "string"}, id="str"),
        pytest.param("count", {"type": "integer"}, id="int"),
        pytest.param("ratio", {"type": "number"}, id="float"),
        pytest.param("enabled", {"type": "boolean"}, id="bool"),
        pytest.param("tags", {"type": "array", "items": {"type": "string"}}, id="list[str]"),
        pytest.param("mode", {"type": "string", "enum": ["fast", "slow"]}, id="Literal"),
        pytest.param(
            "maybe_count", {"anyOf": [{"type": "integer"}, {"type": "null"}]}, id="Optional"
        ),
        pytest.param("address", {"$ref": "#/$defs/Address"}, id="nested pydantic model"),
        pytest.param(
            "note",
            {"type": "string", "description": "A short note for the courier."},
            id="Annotated with Field(description=...)",
        ),
    ],
)
def test_each_type_hint_becomes_its_json_schema(param, expected):
    """The type hint is the contract with the model: each Python type maps to one JSON-schema shape."""
    assert every_type.parameters["properties"][param] == expected


def test_a_nested_model_is_described_once_under_defs():
    """A model parameter is defined once in $defs and referenced, with its docstring as description."""
    assert every_type.parameters["$defs"] == {
        "Address": {
            "type": "object",
            "description": "Where to deliver an order.",
            "properties": {
                "city": {"type": "string"},
                "pin_code": {"anyOf": [{"type": "string"}, {"type": "null"}], "default": None},
            },
            "required": ["city"],
        }
    }


def test_optional_means_nullable_not_omittable():
    """Optional[int] with no default lets the model send null, but it must still send the field."""
    assert "maybe_count" in every_type.parameters["required"]


@tool
def find_items(
    query: str, limit: int = 10, in_stock_only: bool = False, near: str | None = None
) -> list[str]:
    """Find items by keyword."""
    return []


def test_parameters_without_a_default_are_required():
    """'required' lists exactly the parameters with no default, so the model knows what it may skip."""
    assert find_items.parameters["required"] == ["query"]


@pytest.mark.parametrize(
    ("param", "expected"),
    [
        ("limit", {"type": "integer", "default": 10}),
        ("in_stock_only", {"type": "boolean", "default": False}),
        ("near", {"anyOf": [{"type": "string"}, {"type": "null"}], "default": None}),
    ],
)
def test_defaults_are_shown_to_the_model(param, expected):
    """A default is written into the schema, so the model knows what leaving the field out means."""
    assert find_items.parameters["properties"][param] == expected


def test_the_schema_forbids_extra_fields():
    """additionalProperties: false tells the model it may send only the listed fields."""
    assert find_items.parameters["additionalProperties"] is False


def test_a_tool_with_no_parameters_still_has_an_object_schema():
    """Providers expect an object schema even for a tool that takes nothing."""

    @tool
    def ping() -> str:
        """Check that the service is up."""
        return "pong"

    assert ping.parameters == {"type": "object", "properties": {}, "additionalProperties": False}


def test_keyword_only_parameters_are_fine():
    """The model passes arguments by name, so parameters after a bare * work like any other."""

    @tool
    def lookup(*, sku: str) -> str:
        """Look up an item by its stock keeping unit."""
        return sku

    assert lookup.parameters["required"] == ["sku"]


def test_string_annotations_are_resolved():
    """Hints written as strings (what `from __future__ import annotations` makes) still give real types."""

    def ship(address: "Address", qty: "int") -> "str":
        """Ship items to an address."""
        return "shipped"

    assert tool(ship).parameters["properties"] == {
        "address": {"$ref": "#/$defs/Address"},
        "qty": {"type": "integer"},
    }


# --- title keywords: pydantic adds them, the model does not need them ---


class Colour(enum.Enum):
    RED = "red"
    BLUE = "blue"


class LineItem(BaseModel):
    sku: str = Field(title="Stock keeping unit")  # an explicit title is dropped too
    qty: int


class Cat(BaseModel):
    kind: Literal["cat"]
    lives: int


class Dog(BaseModel):
    kind: Literal["dog"]
    good: bool


@tool
def place_order(
    items: list[LineItem],
    by_sku: dict[str, LineItem],
    gift: LineItem | None,
    pair: tuple[int, str],
    colour: Colour,
    pet: Annotated[Cat | Dog, Field(discriminator="kind")],
    labels: set[str],
    batches: dict[str, list[LineItem]],
) -> str:
    """Place an order (its schema reaches every place pydantic puts a title)."""
    return "ok"


def test_pydantic_itself_adds_title_keywords():
    """The raw pydantic schema titles every model and field; that is why the SDK cleans them out."""
    raw = LineItem.model_json_schema()
    assert raw["title"] == "LineItem"
    assert raw["properties"]["qty"]["title"] == "Qty"


def test_no_title_keyword_is_left_anywhere():
    """No title survives at any depth (items, additionalProperties, anyOf, oneOf, prefixItems, $defs)."""
    assert '"title"' not in json.dumps(place_order.parameters)


class Book(BaseModel):
    title: str
    author: str


def test_a_parameter_or_field_really_named_title_survives():
    """Only the title keyword goes: a parameter or nested field really called "title" stays."""

    @tool
    def add_book(title: str, book: Book) -> str:
        """Add a book to the shelf."""
        return title

    schema = add_book.parameters
    assert schema["properties"]["title"] == {"type": "string"}
    assert schema["required"] == ["title", "book"]
    assert schema["$defs"]["Book"]["properties"]["title"] == {"type": "string"}
    assert schema["$defs"]["Book"]["required"] == ["title", "author"]


def test_a_title_inside_a_default_value_is_data_and_survives():
    """The cleaner walks schema keywords only, so a default value holding a "title" key is untouched."""

    @tool
    def start_draft(meta: dict[str, str] = {"title": "Untitled"}) -> str:  # noqa: B006
        """Start a new draft."""
        return "ok"

    assert start_draft.parameters["properties"]["meta"]["default"] == {"title": "Untitled"}


# ---------------------------------------------------------------------------------------
# 2. Docstrings: where the tool and parameter descriptions come from
# ---------------------------------------------------------------------------------------


@tool
def search_items(
    query: str, limit: int = 10, callback_url: str = "", since: str = "", in_stock: bool = False
) -> list[str]:
    """Search the catalogue for items.

    It looks at item names and descriptions.

    Args:
        query (str): Words to look for. Matching ignores case
            and punctuation.
        limit (int, optional): Most results to return.
        callback_url: Where to post the results, for example:
            https://example.com/hook
        since:
            Only items added on or after this date, as YYYY-MM-DD.

    Returns:
        The names of the matching items.

    Raises:
        ValueError: if the query is empty.
    """
    return []


def test_the_description_is_the_text_before_the_first_section():
    """The model reads the summary paragraphs; Args, Returns and Raises are not part of the description."""
    assert search_items.description == (
        "Search the catalogue for items.\n\nIt looks at item names and descriptions."
    )


@pytest.mark.parametrize(
    ("param", "expected"),
    [
        pytest.param(
            "query",
            "Words to look for. Matching ignores case and punctuation.",
            id="(type) dropped, continuation joined",
        ),
        pytest.param("limit", "Most results to return.", id="(type, optional) dropped"),
        pytest.param(
            "callback_url",
            "Where to post the results, for example: https://example.com/hook",
            id="deeper line with a colon still continues",
        ),
        pytest.param(
            "since",
            "Only items added on or after this date, as YYYY-MM-DD.",
            id="text starts on the next line",
        ),
    ],
)
def test_args_entries_become_parameter_descriptions(param, expected):
    """Each Args entry describes its parameter to the model, however the entry is laid out."""
    assert search_items.parameters["properties"][param]["description"] == expected


def test_a_documented_parameter_keeps_its_default():
    """Adding a description must not turn an optional parameter into a required one."""
    assert search_items.parameters["properties"]["limit"]["default"] == 10
    assert search_items.parameters["required"] == ["query"]


def test_an_undocumented_parameter_gets_no_description():
    """No Args entry means no description key: nothing is invented."""
    assert search_items.parameters["properties"]["in_stock"] == {
        "type": "boolean",
        "default": False,
    }


def with_docstring(doc: str) -> FunctionTool:
    """A one-parameter tool with the given docstring, to try one layout at a time."""

    def lookup(sku: str) -> str:
        return sku

    lookup.__doc__ = doc
    return tool(lookup)


@pytest.mark.parametrize("header", ["Args:", "Arguments:", "Parameters:"])
def test_every_spelling_of_the_args_header_works(header):
    """Google style allows Args, Arguments or Parameters as the header of the parameter list."""
    t = with_docstring(f"Look up an item.\n\n{header}\n    sku: The stock keeping unit.\n")
    assert t.parameters["properties"]["sku"]["description"] == "The stock keeping unit."


@pytest.mark.parametrize(
    "header",
    ["Returns:", "Return:", "Raises:", "Yields:", "Examples:", "Example:", "Notes:", "Note:"],
)
def test_any_section_header_ends_the_description(header):
    """Text under a section header is for people reading the code, not part of the tool's prompt."""
    t = with_docstring(
        f"Look up an item.\n\n{header}\n    Something for people reading the code.\n"
    )
    assert t.description == "Look up an item."


def test_the_description_argument_replaces_only_the_summary():
    """description= replaces the summary text; the Args entries still describe the parameters."""
    t = FunctionTool(search_items.fn, name="find", description="Find items by keyword.")
    assert t.description == "Find items by keyword."
    assert t.parameters["properties"]["limit"]["description"] == "Most results to return."


# ---------------------------------------------------------------------------------------
# 3. ToolContext: facts the runner injects and the model never sees
# ---------------------------------------------------------------------------------------


@tool
def whoami(item: str, ctx: ToolContext) -> dict[str, Any]:
    """Report which run and call this is (a tool that asks for its context)."""
    return {
        "item": item,
        "run_id": ctx.run_id,
        "call_id": ctx.call_id,
        "turn": ctx.turn,
        "key": ctx.idempotency_key,
    }


def test_the_context_parameter_is_hidden_from_the_model():
    """The model never sees, so it can never fill in, a parameter annotated ToolContext."""
    assert list(whoami.parameters["properties"]) == ["item"]
    assert whoami.parameters["required"] == ["item"]


@pytest.mark.asyncio
async def test_the_runner_injects_the_context():
    """At call time the real ToolContext is passed in, so a tool can read its idempotency key."""
    outcome = await run_tool(whoami, '{"item": "cable"}')
    assert outcome.error is None
    assert json.loads(outcome.output) == {
        "item": "cable",
        "run_id": "run-1",
        "call_id": "call-1",
        "turn": 1,
        "key": idempotency_key("run-1", "call-1"),
    }


@pytest.mark.asyncio
async def test_the_model_cannot_send_a_context_of_its_own():
    """A forged context in the arguments is just an extra field, so it is refused before the tool runs."""
    forged = {"run_id": "other", "call_id": "x", "turn": 9, "idempotency_key": "fake"}
    outcome = await run_tool(whoami, json.dumps({"item": "cable", "ctx": forged}))
    assert outcome.error == "bad_arguments"
    assert "ctx: Extra inputs are not permitted" in outcome.output


@pytest.mark.asyncio
async def test_the_context_parameter_can_have_any_name_and_position():
    """The ToolContext annotation is what counts, not the name `ctx`; async tools get it too."""

    @tool
    async def label_with_run(context: ToolContext, prefix: str) -> str:
        """Label something with the current run."""
        return f"{prefix}:{context.run_id}"

    assert list(label_with_run.parameters["properties"]) == ["prefix"]
    outcome = await run_tool(label_with_run, '{"prefix": "order"}')
    assert outcome.output == "order:run-1"


def test_the_context_is_read_only():
    """A tool cannot change the facts about its own call: ToolContext is a frozen dataclass."""
    with pytest.raises(dataclasses.FrozenInstanceError):
        CTX.run_id = "another-run"  # type: ignore[misc]


# ---------------------------------------------------------------------------------------
# 4. Set-up errors: mistakes caught as ConfigError, before any model call
# ---------------------------------------------------------------------------------------


def untyped(query):  # type: ignore[no-untyped-def]
    """Search the catalogue."""


def star_args(*queries: str) -> str:
    """Search the catalogue."""
    return ""


def star_kwargs(**filters: str) -> str:
    """Search the catalogue."""
    return ""


def positional_only(query: str, /) -> str:
    """Search the catalogue."""
    return query


def unresolvable_hint(query: "NoSuchType") -> str:  # type: ignore[name-defined]  # noqa: F821
    """Search the catalogue."""
    return ""


@pytest.mark.parametrize(
    ("fn", "message"),
    [
        pytest.param(untyped, "parameter 'query' needs a type hint", id="missing type hint"),
        pytest.param(
            star_args, "parameter 'queries' must be an ordinary named parameter", id="*args"
        ),
        pytest.param(
            star_kwargs, "parameter 'filters' must be an ordinary named parameter", id="**kwargs"
        ),
        pytest.param(
            positional_only,
            "parameter 'query' must be an ordinary named parameter",
            id="positional-only",
        ),
        pytest.param(unresolvable_hint, "cannot read its signature", id="unknown name in a hint"),
    ],
)
def test_signatures_the_model_cannot_call_are_config_errors(fn, message):
    """The model sends one object of named, typed values; anything else fails at decoration, not mid-run."""
    with pytest.raises(ConfigError, match=re.escape(message)):
        tool(fn)


def no_docstring(query: str) -> str:
    return query


def only_an_args_section(query: str) -> str:
    """
    Args:
        query: Words to look for.
    """
    return query


@pytest.mark.parametrize(
    ("fn", "description"),
    [
        pytest.param(no_docstring, None, id="no docstring"),
        pytest.param(only_an_args_section, None, id="docstring with only an Args section"),
        pytest.param(get_price.fn, "", id="description=''"),
        pytest.param(get_price.fn, "   ", id="description of spaces"),
    ],
)
def test_a_tool_without_a_description_is_a_config_error(fn, description):
    """The description is the tool's prompt: the model picks tools by reading it, so it cannot be empty."""
    with pytest.raises(ConfigError, match="has no description"):
        FunctionTool(fn, description=description)


@pytest.mark.parametrize(
    "name",
    [
        pytest.param("get price", id="space"),
        pytest.param("get.price", id="dot"),
        pytest.param("tools/get_price", id="slash"),
        pytest.param("x" * 65, id="65 characters"),
        pytest.param("naïve_search", id="non-ASCII letter"),  # a valid Python name, all the same
    ],
)
def test_invalid_names_are_config_errors(name):
    """Providers accept only 1-64 ASCII letters, digits, '_' and '-' in a tool name."""
    with pytest.raises(ConfigError, match="must be 1-64 letters"):
        FunctionTool(get_price.fn, name=name)


@pytest.mark.parametrize(
    "name",
    [
        pytest.param("a", id="1 character"),
        pytest.param("get_price", id="underscore"),
        pytest.param("get-price", id="hyphen"),
        pytest.param("GetPrice2", id="capitals and digits"),
        pytest.param("x" * 64, id="64 characters"),
    ],
)
def test_valid_names_are_kept_as_given(name):
    """Names at the edges of the rule (1 character, 64 characters, a '-') are accepted unchanged."""
    assert FunctionTool(get_price.fn, name=name).name == name


@pytest.mark.parametrize(
    "settings",
    [
        pytest.param({"timeout_s": 0}, id="timeout_s=0"),
        pytest.param({"timeout_s": -1.0}, id="timeout_s<0"),
        pytest.param({"max_output_chars": 0}, id="max_output_chars=0"),
    ],
)
def test_timeout_and_output_limit_must_be_positive(settings):
    """A zero timeout or output limit would make every call fail, so it is refused at set-up."""
    with pytest.raises(ConfigError, match="must be positive"):
        FunctionTool(get_price.fn, **settings)


# ---------------------------------------------------------------------------------------
# 5. Toolbox: the agent's tools, by name
# ---------------------------------------------------------------------------------------


def named(name: str) -> FunctionTool:
    """get_price under another name: a quick way to make many distinct tools."""
    return FunctionTool(get_price.fn, name=name)


def test_schemas_are_sorted_by_name_whatever_the_insertion_order():
    """The tool list is byte-identical on every call, so the provider's prompt cache keeps working."""
    first = Toolbox([named("zebra"), named("apple"), named("mango")])
    second = Toolbox([named("mango"), named("zebra"), named("apple")])

    def wire(box: Toolbox) -> str:
        return json.dumps([schema.model_dump() for schema in box.schemas()])

    assert [schema.name for schema in first.schemas()] == ["apple", "mango", "zebra"]
    assert wire(first) == wire(second)


@pytest.mark.parametrize(
    "tools",
    [
        pytest.param([get_price, get_price], id="same tool twice"),
        pytest.param(
            [named("lookup"), FunctionTool(find_items.fn, name="lookup")], id="two tools, one name"
        ),
        pytest.param([get_price, get_price.fn], id="a tool and its own plain function"),
    ],
)
def test_two_tools_with_one_name_are_a_config_error(tools):
    """Calls are routed by name, so a name must point at exactly one tool."""
    with pytest.raises(ConfigError, match="two tools are named"):
        Toolbox(tools)


def plain_lookup(sku: str) -> str:
    """Look up an item by its stock keeping unit."""
    return sku


def test_a_toolbox_wraps_plain_functions_and_finds_tools_by_name():
    """Bare functions can be handed in (Agent(tools=[...]) does this); they are wrapped with @tool."""
    box = Toolbox([get_price, plain_lookup])
    assert len(box) == 2
    assert "plain_lookup" in box
    assert isinstance(box.get("plain_lookup"), FunctionTool)
    assert box.get("missing") is None


class Echo(Tool):
    """A tool described by a ready-made JSON schema, as the tools of an MCP server are."""

    def __init__(self) -> None:
        super().__init__(
            name="echo",
            description="Repeat the text back.",
            parameters={
                "type": "object",
                "properties": {"text": {"type": "string"}},
                "required": ["text"],
            },
        )

    async def invoke(self, args: dict[str, Any], ctx: ToolContext) -> Any:
        return args["text"]


@pytest.mark.asyncio
async def test_a_schema_defined_tool_runs_through_the_same_toolbox():
    """Subclassing Tool (the MCP path) gets the same runner: parse, timeout, to_text and cap."""
    outcome = await run_tool(Echo(), '{"text": "hello"}')
    assert (outcome.output, outcome.error) == ("hello", None)


def test_the_base_tool_only_checks_that_arguments_are_an_object():
    """Tool.parse does not validate against the schema; a schema-defined tool (or its server) must."""
    assert Echo().parse('{"text": 5}') == {"text": 5}
    with pytest.raises(ToolFailure, match="must be a JSON object"):
        Echo().parse("[1, 2]")


# ---------------------------------------------------------------------------------------
# 6. parse(): checking the argument text the model wrote
# ---------------------------------------------------------------------------------------


@tool
def buy(item: str, qty: int, address: Address | None = None, tags: tuple[str, ...] = ()) -> str:
    """Buy an item."""
    return f"bought {qty} x {item}"


@tool
def list_tags(limit: int = 5) -> list[str]:
    """List the tags in use."""
    return []


@pytest.mark.parametrize(
    "arguments",
    [
        pytest.param("", id="empty string"),
        pytest.param("   ", id="only spaces"),
        pytest.param("null", id="JSON null"),
    ],
)
def test_empty_or_null_arguments_mean_no_arguments(arguments):
    """Some models send "" or null for a call with nothing to fill in; that means {}, so defaults apply."""
    assert list_tags.parse(arguments) == {"limit": 5}
    assert Echo().parse(arguments) == {}


@pytest.mark.parametrize(
    "arguments",
    [
        pytest.param('{"item": "cable",', id="cut off"),
        pytest.param("{'item': 'cable'}", id="Python-style quotes"),
        pytest.param('{"item": "cable"} {"qty": 1}', id="two objects"),
    ],
)
def test_invalid_json_is_reported_with_where_it_broke(arguments):
    """Broken JSON becomes a bad_arguments failure that says where it broke, so the model can resend."""
    with pytest.raises(ToolFailure) as caught:
        buy.parse(arguments)
    assert caught.value.kind == "bad_arguments"
    assert re.search(r"not valid JSON \(.+ at position \d+\)", str(caught.value))


@pytest.mark.parametrize(
    "arguments",
    [
        pytest.param('["cable", 2]', id="array"),
        pytest.param('"cable"', id="string"),
        pytest.param("2", id="number"),
        pytest.param("true", id="boolean"),
        pytest.param(
            json.dumps(json.dumps({"item": "cable", "qty": 2})), id="object encoded twice"
        ),
    ],
)
def test_arguments_must_be_a_json_object(arguments):
    """Arguments are named, so only an object makes sense, not even a JSON string that holds one."""
    with pytest.raises(ToolFailure, match="must be a JSON object") as caught:
        buy.parse(arguments)
    assert caught.value.kind == "bad_arguments"


@pytest.mark.parametrize(
    ("arguments", "problem"),
    [
        pytest.param({"qty": 2}, "item: Field required", id="missing field"),
        pytest.param(
            {"item": 5, "qty": 2}, "item: Input should be a valid string", id="wrong type"
        ),
        pytest.param(
            {"item": "cable", "qty": 2, "colour": "red"},
            "colour: Extra inputs are not permitted",
            id="extra field",
        ),
        pytest.param(
            {"item": "cable", "qty": 2, "address": {}},
            "address.city: Field required",
            id="field of a nested object",
        ),
        pytest.param(
            {"item": "cable", "qty": 2, "tags": ["usb", 3]},
            "tags.1: Input should be a valid string",
            id="item of a list",
        ),
    ],
)
def test_a_validation_error_names_the_field_and_asks_for_a_retry(arguments, problem):
    """The model reads this message, so it says which field is wrong and that it should call again."""
    with pytest.raises(ToolFailure) as caught:
        buy.parse(json.dumps(arguments))
    message = str(caught.value)
    assert caught.value.kind == "bad_arguments"
    assert problem in message
    assert message.endswith("Fix the arguments and call the tool again.")


def test_up_to_five_problems_are_listed_in_one_message():
    """All problems come at once, so one retry can fix them all; past five, only a count is given."""

    @tool
    def seven(a: int, b: int, c: int, d: int, e: int, f: int, g: int) -> str:
        """Take seven numbers."""
        return ""

    with pytest.raises(ToolFailure) as caught:
        seven.parse("{}")
    assert str(caught.value) == (
        "a: Field required; b: Field required; c: Field required; d: Field required; "
        "e: Field required (and 2 more). Fix the arguments and call the tool again."
    )


@tool
def adjust(qty: int = 1, ratio: float = 1.0, enabled: bool = False) -> str:
    """Adjust one setting."""
    return "ok"


@pytest.mark.parametrize(
    ("arguments", "field", "expected"),
    [
        pytest.param('{"qty": "3"}', "qty", 3, id="'3' -> 3"),
        pytest.param('{"qty": 3.0}', "qty", 3, id="3.0 -> 3"),
        pytest.param('{"ratio": "2.5"}', "ratio", 2.5, id="'2.5' -> 2.5"),
        pytest.param('{"ratio": 2}', "ratio", 2.0, id="2 -> 2.0"),
        pytest.param('{"enabled": "true"}', "enabled", True, id="'true' -> True"),
    ],
)
def test_lax_coercion_accepts_conversions_that_lose_nothing(arguments, field, expected):
    """Models often quote numbers; pydantic's lax mode converts them when no information is lost."""
    value = adjust.parse(arguments)[field]
    assert value == expected
    assert type(value) is type(expected)


@pytest.mark.parametrize(
    "arguments",
    [
        pytest.param('{"qty": "3.5"}', id="'3.5' is not an int"),
        pytest.param('{"qty": 3.5}', id="3.5 would lose the .5"),
        pytest.param('{"enabled": "maybe"}', id="'maybe' is not a bool"),
    ],
)
def test_lax_coercion_refuses_conversions_that_change_the_value(arguments):
    """Coercion stops where the value would change meaning; then the model is asked to fix its call."""
    with pytest.raises(ToolFailure, match="Fix the arguments"):
        adjust.parse(arguments)


def test_a_nested_object_arrives_as_its_model():
    """parse() returns field values, with nested objects already built as their pydantic models."""
    args = buy.parse('{"item": "cable", "qty": 2, "address": {"city": "Pune"}}')
    assert args == {"item": "cable", "qty": 2, "address": Address(city="Pune"), "tags": ()}
    assert isinstance(args["address"], Address)


# ---------------------------------------------------------------------------------------
# 7. run(): calling the tool. Threads, timeouts, failures, caps
# ---------------------------------------------------------------------------------------

# Each of these returns the label it got and the id of the thread that ran it.


def sync_echo(label: str) -> dict[str, Any]:
    """Echo a label and say which thread ran."""
    return {"label": label, "thread": threading.get_ident()}


async def async_echo(label: str) -> dict[str, Any]:
    """Echo a label and say which thread ran."""
    return {"label": label, "thread": threading.get_ident()}


class AsyncEcho:
    async def __call__(self, label: str) -> dict[str, Any]:
        """Echo a label and say which thread ran."""
        return {"label": label, "thread": threading.get_ident()}


class SyncEcho:
    def __call__(self, label: str) -> dict[str, Any]:
        """Echo a label and say which thread ran."""
        return {"label": label, "thread": threading.get_ident()}


def repeat(times: int, label: str) -> dict[str, Any]:
    """Repeat a label and say which thread ran."""
    return {"label": label * times, "thread": threading.get_ident()}


async def async_repeat(times: int, label: str) -> dict[str, Any]:
    """Repeat a label and say which thread ran."""
    return {"label": label * times, "thread": threading.get_ident()}


class Shelf:
    def echo(self, label: str) -> dict[str, Any]:
        """Echo a label and say which thread ran."""
        return {"label": label, "thread": threading.get_ident()}


@pytest.mark.parametrize(
    ("echo_tool", "expected_label", "runs_on_loop_thread"),
    [
        pytest.param(tool(sync_echo), "hi", False, id="sync function"),
        pytest.param(tool(async_echo), "hi", True, id="async function"),
        pytest.param(
            FunctionTool(AsyncEcho(), name="async_echo_object"),
            "hi",
            True,
            id="object with async __call__",
        ),
        pytest.param(
            FunctionTool(SyncEcho(), name="sync_echo_object"),
            "hi",
            False,
            id="object with sync __call__",
        ),
        pytest.param(
            FunctionTool(functools.partial(repeat, 2), name="twice"),
            "hihi",
            False,
            id="functools.partial of a sync function",
        ),
        pytest.param(
            FunctionTool(functools.partial(async_repeat, 2), name="async_twice"),
            "hihi",
            True,
            id="functools.partial of an async function",
        ),
        pytest.param(tool(Shelf().echo), "hi", False, id="bound method"),
    ],
)
@pytest.mark.asyncio
async def test_every_kind_of_callable_runs_and_sync_code_leaves_the_event_loop(
    echo_tool, expected_label, runs_on_loop_thread
):
    """Async tools run on the loop; sync ones in a worker thread, so a blocking tool cannot freeze other runs."""
    assert list(echo_tool.parameters["properties"]) == ["label"]  # no `self`, no bound argument
    outcome = await run_tool(echo_tool, '{"label": "hi"}')
    result = json.loads(outcome.output)
    assert result["label"] == expected_label
    assert (result["thread"] == threading.get_ident()) is runs_on_loop_thread


async def fetch_forecast(city: str) -> str:
    return f"sunny in {city}"


def forecast_via_sync_wrapper(city: str) -> Any:
    """Forecast for a city (a sync function that hands back a coroutine)."""
    return fetch_forecast(city)


@pytest.mark.asyncio
async def test_a_sync_function_that_returns_a_coroutine_is_awaited():
    """Some wrappers look sync but return a coroutine; the runner awaits it instead of printing it."""
    outcome = await run_tool(tool(forecast_via_sync_wrapper), '{"city": "Pune"}')
    assert outcome.output == "sunny in Pune"


async def sleeps_too_long() -> str:
    """Wait far longer than the tool's timeout."""
    await asyncio.sleep(10)
    return "late"


async def raises_timeout_error() -> str:
    """Report that the weather API timed out."""
    raise TimeoutError("the weather API timed out")


async def own_deadline_expires() -> str:
    """Give up on a slow step under a deadline of its own."""
    async with asyncio.timeout(0.01):
        await asyncio.sleep(1)
    return "never"


def sync_raises_timeout_error() -> str:
    """A blocking client whose socket timed out."""
    raise TimeoutError("socket timed out")


@pytest.mark.parametrize(
    ("fn", "timeout_s", "kind", "output"),
    [
        pytest.param(
            sleeps_too_long,
            0.05,
            "timeout",
            "Error (timeout): the tool did not finish within 0.05 seconds.",
            id="runner's deadline passes",
        ),
        pytest.param(
            raises_timeout_error,
            5,
            "exception",
            "Error (exception): TimeoutError: the weather API timed out",
            id="tool raises TimeoutError",
        ),
        pytest.param(
            own_deadline_expires,
            5,
            "exception",
            "Error (exception): TimeoutError: ",
            id="tool's own asyncio.timeout fires",
        ),
        pytest.param(
            sync_raises_timeout_error,
            5,
            "exception",
            "Error (exception): TimeoutError: socket timed out",
            id="sync tool raises TimeoutError",
        ),
    ],
)
@pytest.mark.asyncio
async def test_only_the_runners_own_deadline_counts_as_a_timeout(fn, timeout_s, kind, output):
    """'timeout' means timeout_s ran out; a TimeoutError raised inside the tool is an ordinary exception."""
    outcome = await run_tool(FunctionTool(fn, timeout_s=timeout_s))
    assert (outcome.error, outcome.output) == (kind, output)


@pytest.mark.asyncio
async def test_a_timed_out_sync_tool_keeps_running_in_its_thread():
    """Python cannot kill a thread: the run stops waiting at the timeout, but the function runs on to its end."""
    release, finished = threading.Event(), threading.Event()

    def build_report() -> str:
        """Build a slow report."""
        release.wait(timeout=5)
        finished.set()
        return "report"

    try:
        outcome = await run_tool(FunctionTool(build_report, timeout_s=0.05))
        assert outcome.error == "timeout"
        assert not finished.is_set()  # the run has moved on while the thread is still busy
    finally:
        release.set()
    # The thread now finishes unobserved. A side effect in it would still happen, which is
    # why side-effecting tools get idempotency keys and a ToolStarted event before they run.
    async with asyncio.timeout(5):
        assert await asyncio.to_thread(finished.wait, 5)


@pytest.mark.asyncio
async def test_an_exception_becomes_an_error_result_the_model_can_read():
    """A crash inside a tool never crashes the run: the model reads the exception type and message."""

    def find_sku(sku: str) -> str:
        """Find an item by its stock keeping unit."""
        raise KeyError(sku)

    outcome = await run_tool(tool(find_sku), '{"sku": "sku-404"}')
    assert (outcome.error, outcome.output) == (
        "exception",
        "Error (exception): KeyError: 'sku-404'",
    )


@pytest.mark.asyncio
async def test_exception_text_is_capped_at_2000_characters():
    """A huge exception message (say, a whole HTML error page) is cut to 2,000 characters for the model."""

    def fetch_page() -> str:
        """Fetch a web page."""
        raise ValueError("x" * 5000)

    outcome = await run_tool(tool(fetch_page))
    assert outcome.output == "Error (exception): ValueError: " + "x" * 2000


@pytest.mark.asyncio
async def test_an_exception_is_logged_with_its_traceback(caplog):
    """The model gets one short line; the operator gets a warning with the full traceback in the logs."""

    def fragile() -> str:
        """Fail every time."""
        raise RuntimeError("disk full")

    caplog.set_level(logging.WARNING, logger="meshloop.tools")
    await run_tool(tool(fragile))
    [record] = [r for r in caplog.records if r.name == "meshloop.tools"]
    assert record.levelno == logging.WARNING
    assert record.getMessage() == "tool 'fragile' raised RuntimeError"
    assert record.exc_info is not None and record.exc_info[0] is RuntimeError


@pytest.mark.asyncio
async def test_long_output_is_capped_with_a_notice():
    """max_output_chars bounds what enters the context window; the notice tells the model it saw part."""

    def dump_logs() -> str:
        """Return the service logs."""
        return "a" * 50

    outcome = await run_tool(FunctionTool(dump_logs, max_output_chars=10))
    assert outcome.output == "a" * 10 + "\n[truncated: showing 10 of 50 characters]"
    assert outcome.error is None  # truncation is not a failure


@pytest.mark.asyncio
async def test_error_messages_are_capped_too():
    """The cap applies to every result, so code should read outcome.error, not parse the text."""
    outcome = await run_tool(FunctionTool(get_price.fn, max_output_chars=20), '{"wrong": 1}')
    assert outcome.error == "bad_arguments"
    assert re.fullmatch(
        r"Error \(bad_arguments\n\[truncated: showing 20 of \d+ characters\]", outcome.output
    )


@pytest.mark.asyncio
async def test_an_unknown_tool_is_an_error_that_lists_the_real_ones():
    """A misspelt tool name is answered with the available names, so the model can correct itself."""
    box = Toolbox([get_price, find_items])
    async with asyncio.timeout(5):
        outcome = await box.run(ToolCall(id="c1", name="get_prices", arguments="{}"), CTX)
    assert outcome.error == "unknown_tool"
    assert outcome.output == (
        "Error (unknown_tool): there is no tool named 'get_prices'. "
        "Available tools: find_items, get_price."
    )


@pytest.mark.asyncio
async def test_bad_arguments_never_reach_the_tool():
    """Arguments are checked before the call, so a malformed call has no side effect at all."""
    sent: list[str] = []

    def send_sms(to: str, text: str) -> str:
        """Send a text message."""
        sent.append(to)
        return "sent"

    outcome = await run_tool(tool(send_sms), '{"to": "+910000000000"}')  # `text` is missing
    assert outcome.error == "bad_arguments"
    assert sent == []


@pytest.mark.asyncio
async def test_cancelling_the_task_propagates_instead_of_becoming_a_result():
    """task.cancel() is the caller stopping the run, not a tool failure: CancelledError goes up, untouched."""
    started = asyncio.Event()

    async def wait_for_payment() -> str:
        """Wait for a payment to clear."""
        started.set()
        await asyncio.sleep(60)
        return "cleared"

    box = Toolbox([tool(wait_for_payment)])
    call = ToolCall(id="c1", name="wait_for_payment", arguments="{}")
    async with asyncio.timeout(5):
        task = asyncio.create_task(box.run(call, CTX))
        await started.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task


@pytest.mark.asyncio
async def test_duration_is_measured_in_milliseconds():
    """duration_ms is wall time in milliseconds: a 0.1 s tool reports about 100, not 0.1."""

    async def nap() -> str:
        """Pause briefly."""
        await asyncio.sleep(0.1)
        return "awake"

    outcome = await run_tool(tool(nap))
    assert outcome.duration_ms >= 50


# ---------------------------------------------------------------------------------------
# 8. to_text and cap: turning a return value into the text the model reads
# ---------------------------------------------------------------------------------------


class Opaque:
    """A value pydantic cannot turn into JSON."""

    def __str__(self) -> str:
        return "<opaque value>"


@pytest.mark.parametrize(
    ("value", "text"),
    [
        pytest.param("3 cables cost $12.", "3 cables cost $12.", id="str passes through unquoted"),
        pytest.param({"item": "cable", "price": 4.0}, '{"item": "cable", "price": 4.0}', id="dict"),
        pytest.param(["cable", "plug"], '["cable", "plug"]', id="list"),
        pytest.param(None, "null", id="None"),
        pytest.param(
            Address(city="Pune"), '{"city": "Pune", "pin_code": null}', id="pydantic model"
        ),
        pytest.param(
            datetime(2026, 12, 24, 9, 30), '"2026-12-24T09:30:00"', id="datetime as ISO JSON"
        ),
        pytest.param({"price": "₹40"}, '{"price": "₹40"}', id="non-ASCII kept, not escaped"),
        pytest.param(True, "true", id="bool"),
        pytest.param((1, 2), "[1, 2]", id="tuple as a list"),
        pytest.param(Opaque(), "<opaque value>", id="not JSON-able falls back to str()"),
    ],
)
def test_to_text_turns_any_return_value_into_text(value, text):
    """Strings pass through, the rest becomes JSON (UTF-8 kept: fewer tokens), and str() is the last resort."""
    assert to_text(value) == text


@pytest.mark.parametrize(
    ("text", "limit", "expected"),
    [
        pytest.param("abc", 5, "abc", id="under the limit"),
        pytest.param("abcde", 5, "abcde", id="exactly the limit"),
        pytest.param(
            "abcdef", 5, "abcde\n[truncated: showing 5 of 6 characters]", id="over the limit"
        ),
    ],
)
def test_cap_cuts_only_what_is_over_the_limit_and_says_so(text, limit, expected):
    """cap() keeps the first `limit` characters and appends how much the model did not see."""
    assert cap(text, limit) == expected


# ---------------------------------------------------------------------------------------
# 9. Guarantees: direct calls, side effects, idempotency keys
# ---------------------------------------------------------------------------------------


def test_the_decorated_function_is_still_a_normal_function():
    """@tool keeps the function usable in your own code and tests, with its name, docstring and signature."""
    assert get_price("cable") == 4.0
    assert get_price.__name__ == "get_price"
    assert get_price.__doc__ == "Price of one unit of an item, in USD."
    assert str(inspect.signature(get_price)) == "(item: str) -> float"


@pytest.mark.asyncio
async def test_a_decorated_async_function_can_still_be_awaited():
    """Calling an async tool directly gives back its coroutine, exactly as the plain function would."""
    async with asyncio.timeout(5):
        assert await get_weather("Pune") == "sunny in Pune"


def test_bare_decorator_and_empty_parentheses_build_the_same_kind_of_tool():
    """@tool and @tool() both give a FunctionTool."""

    @tool()
    def ping() -> str:
        """Check that the service is up."""
        return "pong"

    assert isinstance(ping, FunctionTool)
    assert isinstance(get_price, FunctionTool)


@pytest.mark.parametrize(
    ("requires_approval", "side_effect", "expected_side_effect"),
    [
        (False, False, False),
        (False, True, True),
        (True, False, True),
        (True, True, True),
    ],
)
def test_requires_approval_implies_side_effect(
    requires_approval, side_effect, expected_side_effect
):
    """A call worth asking a person about changes the world, so it also gets crash protection."""
    t = FunctionTool(get_price.fn, requires_approval=requires_approval, side_effect=side_effect)
    assert t.requires_approval is requires_approval
    assert t.side_effect is expected_side_effect


def test_the_idempotency_key_is_a_stable_hash_of_run_nonce_and_call():
    """sha256 of the JSON list [tag, run_id, nonce, call_id], 32 hex characters: the same call
    of the same run gets the same key when a crashed run resumes."""
    key = idempotency_key("run-1", "call-1", "n0")
    parts = json.dumps(["meshloop/idempotency/v1", "run-1", "n0", "call-1"], separators=(",", ":"))
    assert key == hashlib.sha256(parts.encode()).hexdigest()[:32]
    assert len(key) == 32
    assert idempotency_key("run-1", "call-1", "n0") == key


def test_a_new_nonce_gives_new_keys_to_a_reused_run_id():
    """A run id used again after its log was deleted gets a new nonce, so the outside system
    does not drop the new run's actions as repeats of the old run's."""
    assert idempotency_key("run-1", "call-1", "n0") != idempotency_key("run-1", "call-1", "n1")


def test_json_encoding_keeps_idempotency_keys_apart():
    """Joined as plain text, ("ab", "c") and ("a", "bc") would both hash the text "abc"."""
    assert idempotency_key("ab", "c") != idempotency_key("a", "bc")


# ---------------------------------------------------------------------------------------
# 10. Known bugs. Each test states the behaviour we want; it fails today, so it is a strict
#     xfail. When a bug is fixed its test starts passing, strict=True turns that into a
#     failure, and the marker must be removed: the fix and its test land together.
# ---------------------------------------------------------------------------------------


class EmailSender:
    """An email client object whose own attributes happen to share names with tool settings."""

    def __init__(self) -> None:
        self.name = "smtp-relay"  # its own label, for its logs
        self.timeout_s = 2.0  # its own HTTP timeout
        self.requires_approval = False  # its own config flag

    async def __call__(self, to: str, body: str) -> str:
        """Send one email."""
        return f"sent to {to}"


@pytest.mark.xfail(
    strict=True,
    reason="BUG: functools.update_wrapper copies a callable object's __dict__ over the tool's own settings",
)
def test_a_callable_objects_attributes_do_not_override_tool_settings():
    """The settings passed in must win; today the object's requires_approval=False removes the approval gate."""
    send_email = FunctionTool(
        EmailSender(), name="send_email", timeout_s=30, requires_approval=True
    )
    assert (send_email.name, send_email.timeout_s, send_email.requires_approval) == (
        "send_email",
        30,
        True,
    )


def list_orders(customer_id: str, status: str) -> str:
    """List one customer's orders that have a given status."""
    return f"orders of {customer_id} with status {status}"


@pytest.mark.xfail(
    strict=True,
    reason="BUG: a keyword bound with functools.partial stays in the schema (value shown as default) and the model can override it",
)
@pytest.mark.asyncio
async def test_a_keyword_bound_with_partial_is_pinned_and_hidden():
    """partial(list_orders, customer_id=...) must pin the customer; today the model sees the id and can swap it."""
    my_orders = FunctionTool(
        functools.partial(list_orders, customer_id="cust-42"), name="my_orders"
    )
    outcome = await run_tool(my_orders, '{"status": "open", "customer_id": "cust-99"}')
    assert outcome.error == "bad_arguments"  # today it runs: "orders of cust-99 with status open"
    assert "customer_id" not in my_orders.parameters["properties"]  # today: "default": "cust-42"
    # Same root cause: binding a dependency, partial(run_sql, db=conn), crashes in pydantic,
    # because the bound `db` is still treated as a parameter the model must fill in.


@pytest.mark.xfail(
    strict=True,
    reason="BUG: only a bare ToolContext hint is injected; ToolContext | None goes into the schema for the model to fill",
)
@pytest.mark.asyncio
async def test_an_optional_tool_context_is_still_injected_and_hidden():
    """`ctx: ToolContext | None = None` keeps a tool callable without one; it must still be injected and hidden."""

    @tool
    def stamp(item: str, ctx: ToolContext | None = None) -> str:
        """Label an item with the run that handled it."""
        return f"{item} handled by {ctx.run_id if ctx else 'nobody'}"

    assert list(stamp.parameters["properties"]) == ["item"]  # today: ctx's fields are in the schema
    outcome = await run_tool(stamp, '{"item": "cable"}')
    assert outcome.output == "cable handled by run-1"  # today: "cable handled by nobody"


class Database:
    """A connection object: the tool needs one, but the model cannot send one."""


@pytest.mark.xfail(
    strict=True,
    reason="BUG: a parameter type pydantic cannot describe raises PydanticSchemaGenerationError, not ConfigError",
)
def test_a_parameter_type_the_model_cannot_send_is_a_config_error():
    """Every tool set-up mistake should be a ConfigError, so one `except ConfigError` catches them all."""

    def run_sql(sql: str, db: Database) -> str:
        """Run one SQL query."""
        return sql

    with pytest.raises(ConfigError):
        tool(run_sql)


@pytest.mark.xfail(
    strict=True,
    reason="BUG: a required parameter whose name starts with '_' is silently dropped from the schema, so every call fails with TypeError",
)
def test_a_required_underscore_parameter_is_refused_at_set_up():
    """The model can never send `_page`, so the tool can never work: say so at decoration, not per call."""

    def search(query: str, _page: int) -> str:
        """Search the catalogue."""
        return query

    with pytest.raises(ConfigError):
        tool(search)


@pytest.mark.xfail(
    strict=True,
    reason="BUG: a two-word section header such as 'Keyword Args:' is glued onto the previous parameter's description",
)
def test_a_keyword_args_header_does_not_leak_into_the_previous_parameter():
    """Google style puts keyword-only parameters under "Keyword Args:"; that header is not part of `query`."""

    @tool
    def search(query: str, *, limit: int = 10) -> list[str]:
        """Search the catalogue.

        Args:
            query: Words to look for.

        Keyword Args:
            limit: Most results to return.
        """
        return []

    assert search.parameters["properties"]["query"]["description"] == "Words to look for."


@pytest.mark.xfail(
    strict=True,
    reason="BUG: name='' silently falls back to the function's name instead of raising ConfigError",
)
def test_an_empty_name_is_a_config_error():
    """name='' is a mistake, like description='' (which does raise); it should not quietly become 'get_price'."""
    with pytest.raises(ConfigError):
        FunctionTool(get_price.fn, name="")
