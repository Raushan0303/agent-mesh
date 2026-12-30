"""The context estimate (meshloop.context, ADR 0009 section 2.11) and when compaction fires.

How to read this file: section 1 pins both estimate formulas to their definitions, byte for
byte. Section 2 checks the bound behind the hard limit on random and hostile text: ``most``
counts one token per byte, so it is never below the byte count of what is new. Section 3
puts ``Compaction.fires`` at its boundary, and one token or one cache read either side of
it, for both policies. Nothing here calls a model: requests are built with the prompt
builder, logs come from FakeLLM runs or are folded from events.
"""

import asyncio
import json
import random

import pytest
from pydantic import BaseModel, Field

import meshloop
from meshloop import (
    Agent,
    ConfigError,
    ModelRequested,
    ModelResponded,
    Price,
    StopReason,
    Usage,
    tool,
)
from meshloop.agent import RESERVATION_SLACK_TOKENS
from meshloop.context import Compaction, TokenEstimate, estimate_tokens
from meshloop.prompt import build_request, prefix_hash, render
from meshloop.state import RunState
from meshloop.testing import FakeLLM, call, calls
from meshloop.types import (
    AssistantMessage,
    ModelResponse,
    ToolCall,
    ToolMessage,
    ToolSchema,
    UserMessage,
)

TIMEOUT_S = 5.0  # each run takes milliseconds; this only turns a hang into a failure
MARGIN = 2048  # the margin ADR 0009 section 2.11 gives, written out on purpose

LOOK = ToolSchema(
    name="look",
    description="Look something up.",
    parameters={"type": "object", "properties": {"q": {"type": "string"}}, "required": ["q"]},
)


def ceil4(count: int) -> int:
    return (count + 3) // 4


def request(*messages, system="You are terse.", tools=(LOOK,), **settings):
    return build_request(
        model="fake", system=system, tools=tools, messages=list(messages), **settings
    )


def tool_round(call_id: str, text: str, arguments: str = '{"q": "a"}'):
    """A reply that calls ``look`` and the result it got."""
    return (
        AssistantMessage(tool_calls=(ToolCall(id=call_id, name="look", arguments=arguments),)),
        ToolMessage(tool_call_id=call_id, content=text),
    )


class Answer(BaseModel):
    """An output type, so the request carries a schema."""

    city: str
    population: int


class Ville(BaseModel):
    """Une grande ville française, décrite hors de l'ASCII."""

    city: str = Field(description="Nom de la ville, p. ex. « Saint-Étienne »")
    population: int = Field(description="Einwohnerzahl — 人口 🙂")


@tool
def look(q: str) -> str:
    """Look something up."""
    return f"result for {q}"


# ---------------------------------------------------------------------------------------------
# 1. The two formulas
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "settings",
    [
        pytest.param({}, id="no settings"),
        pytest.param({"tool_choice": "required", "reasoning_effort": "low"}, id="settings line"),
    ],
)
def test_without_a_previous_request_the_whole_request_is_counted(settings):
    """No reply has counted any of it yet, so every byte counts: one token per byte for
    ``most``, four bytes per token for ``typical``, both plus the margin. The system prompt,
    the tools and the settings are in the rendered bytes, so they are counted too."""
    req = request(UserMessage(content="Where is Lyon?"), *tool_round("c1", "x" * 997), **settings)
    size = len(render(req))
    assert estimate_tokens(req) == TokenEstimate(typical=ceil4(size) + MARGIN, most=size + MARGIN)
    assert isinstance(estimate_tokens(req).most, int)


@pytest.mark.parametrize("output_type", [Answer, Ville], ids=["ascii", "non-ascii"])
def test_an_output_schema_is_counted_once_more_as_the_reservation_does(output_type):
    """A server turns the output schema into prompt text of its own, which the request's
    bytes do not bound. So the whole-request estimate adds the schema's JSON again, in the
    same encoding the agent's reservation uses (default separators, ASCII escapes: a
    character beyond ASCII counts as its ``\\uXXXX`` escape, 6 or 12 bytes)."""
    from meshloop.prompt import response_format_for

    schema = response_format_for(output_type)
    req = request(UserMessage(content="Biggest city?"), response_format=schema)
    extra = len(json.dumps(schema.json_schema).encode())
    unescaped = json.dumps(schema.json_schema, ensure_ascii=False)
    assert unescaped.isascii() is (output_type is Answer)  # Ville's schema is not ASCII
    size = len(render(req)) + extra
    assert extra > 0
    assert estimate_tokens(req) == TokenEstimate(typical=ceil4(size) + MARGIN, most=size + MARGIN)


def test_the_margin_is_the_reservation_slack():
    """The estimate and the reservation add the same allowance for what a server wraps
    around a request. Two constants for one number would drift apart; this keeps them
    equal."""
    req = request(UserMessage(content="hi"))
    assert estimate_tokens(req).most - len(render(req)) == RESERVATION_SLACK_TOKENS == MARGIN


@pytest.mark.parametrize("new_text", ["", "x", "abc", "abcd", "é" * 7, "日本" * 100, "🙂" * 33])
def test_with_the_last_reply_s_usage_only_the_new_bytes_are_estimated(new_text):
    """The provider already counted what the last call sent (``usage.input_tokens``, the
    cached part included). Only what was appended since is estimated, at one byte per token
    for ``most`` and four bytes per token for ``typical``. The schema is not counted again:
    it was in the old part, which the provider counted."""
    from meshloop.prompt import response_format_for

    settings = {"response_format": response_format_for(Answer)}
    previous = request(UserMessage(content="Where is Lyon?"), **settings)
    current = request(
        UserMessage(content="Where is Lyon?"), *tool_round("c1", new_text), **settings
    )
    new = len(render(current)) - len(render(previous))
    usage = Usage(input_tokens=12_345, output_tokens=10)
    assert estimate_tokens(current, previous=previous, usage=usage) == TokenEstimate(
        typical=12_345 + ceil4(new) + MARGIN, most=12_345 + new + MARGIN
    )


def test_the_same_request_again_costs_only_the_margin_beyond_its_count():
    previous = request(UserMessage(content="Where is Lyon?"))
    usage = Usage(input_tokens=300)
    assert estimate_tokens(previous, previous=previous, usage=usage) == TokenEstimate(
        typical=300 + MARGIN, most=300 + MARGIN
    )


BASE = (UserMessage(content="Where is Lyon?"), *tool_round("c1", "In France."))


@pytest.mark.parametrize(
    ("previous", "usage"),
    [
        pytest.param(None, Usage(input_tokens=9_999), id="no previous request"),
        pytest.param(request(*BASE[:1]), None, id="no usage"),
        pytest.param(
            request(*BASE[:1], system="Another prompt."),
            Usage(input_tokens=9_999),
            id="another system prompt",
        ),
        pytest.param(
            request(UserMessage(content="Where is Paris?")),
            Usage(input_tokens=9_999),
            id="an earlier message edited",
        ),
        pytest.param(
            request(*BASE, UserMessage(content="more")),
            Usage(input_tokens=9_999),
            id="previous is longer",
        ),
        pytest.param(request(*BASE[:1], tools=()), Usage(input_tokens=9_999), id="other tools"),
        pytest.param(
            request(*BASE[:1], reasoning_effort="high"),
            Usage(input_tokens=9_999),
            id="other settings",
        ),
    ],
)
def test_the_whole_request_is_counted_when_the_old_count_does_not_cover_its_start(previous, usage):
    """The old count stands for the old bytes only when the request starts with them. When
    the start changed (a cache break), the old count says nothing about the new bytes, so
    the estimate falls back to the whole request."""
    current = request(*BASE)
    assert estimate_tokens(current, previous=previous, usage=usage) == estimate_tokens(current)


def test_a_previous_request_with_no_messages_and_other_settings_is_not_a_start():
    """The one case where the bytes alone would pass: a previous request with no message is
    just its static lines, which a request with an extra settings line still starts with.
    The prefix hash tells them apart, so the schema the old count never saw is counted."""
    from meshloop.prompt import response_format_for

    bare = build_request(model="fake", system="s", tools=[LOOK], messages=[])
    current = build_request(
        model="fake",
        system="s",
        tools=[LOOK],
        messages=[UserMessage(content="hi")],
        response_format=response_format_for(Answer),
    )
    assert render(current).startswith(render(bare))
    assert prefix_hash(current) != prefix_hash(bare)
    usage = Usage(input_tokens=5)
    assert estimate_tokens(current, previous=bare, usage=usage) == estimate_tokens(current)


@pytest.mark.asyncio
@pytest.mark.parametrize("output_type", [Answer, Ville], ids=["ascii", "non-ascii"])
@pytest.mark.proof(
    "without an earlier count to start from, the context estimate counts exactly the input tokens the agent reserves money for"
)
async def test_the_whole_request_estimate_is_the_agents_reservation(output_type):
    """ADR 0009 section 2.10: the estimate computes the same ``tokens_in`` the agent
    reserves for. A price of $1 per input token and nothing for output makes each
    ``reserved_usd`` equal to its ``tokens_in``. The replies report no usage, so every call,
    not only the first, is reserved from its whole size."""
    price = Price(input=1_000_000.0, output=0.0)

    def no_usage(*tool_calls, text=None):
        message = AssistantMessage(content=text, tool_calls=tuple(tool_calls))
        return ModelResponse(message=message, usage=None)

    llm = FakeLLM(
        no_usage(call("look", {"q": "lyon"})),
        no_usage(call("look", {"q": "paris"}), call("look", {"q": "nice"})),
        no_usage(text='{"city": "Paris", "population": 2100000}'),
    )
    agent = Agent(
        "fake",
        provider=llm,
        tools=[look],
        system="You know French cities.",
        prices={"fake": price},
        max_output_tokens=50,
        output_type=output_type,
    )
    async with asyncio.timeout(TIMEOUT_S):
        result = await agent.arun("Biggest French city?")
    assert result.stop_reason is StopReason.ANSWER
    reserved = [e.reserved_usd for e in result.events if isinstance(e, ModelRequested)]
    assert reserved == [float(estimate_tokens(sent).most) for sent in llm.requests]
    assert len(reserved) == 3


# ---------------------------------------------------------------------------------------------
# 2. The bound: ``most`` is never below the bytes of what is new
# ---------------------------------------------------------------------------------------------

# Each alphabet stresses one way bytes, characters and tokens part company.
ALPHABETS = {
    "ascii": [chr(c) for c in range(0x20, 0x7F)],
    "latin": list("àéîõüßçñÅØœĳ"),
    "combining": [chr(c) for c in range(0x300, 0x370)],  # zero-width marks on the letter before
    "cjk": [chr(c) for c in range(0x4E00, 0x4E00 + 400)],  # 3 bytes each
    "emoji": [
        "😀",
        "👍🏽",
        "👨‍👩‍👧‍👦",
        "🏳️‍🌈",
        "🇮🇳",
        "\U0001f9d1\u200d\U0001f4bb",
    ],  # 4-byte runs, ZWJ
    "space": [" ", "\t", "\n", "\r", "\u3000", "\u00a0", "\u2028", "\u2029"],
    "control": [chr(c) for c in range(0x00, 0x20)] + ["\x7f"],  # JSON writes most as \u00XX
    "json": ['"', "\\", "/", "\b", "\f"],
    "surrogate": ["\ud800", "\udbff", "\udc00", "\udfff"],  # lone ones: 3 bytes each
    "special": ["\ufeff", "\u200b", "\u200e", "\u202e", "\uffff", "\U0010ffff"],
}


def random_text(rng: random.Random) -> str:
    kinds = rng.sample(sorted(ALPHABETS), rng.randint(1, 4))
    pieces = []
    for _ in range(rng.randint(0, 40)):
        kind = rng.choice(kinds)
        if kind == "space" and rng.random() < 0.3:
            pieces.append(rng.choice(ALPHABETS["space"]) * rng.randint(100, 5_000))  # long runs
        else:
            pieces.append("".join(rng.choices(ALPHABETS[kind], k=rng.randint(1, 60))))
    return "".join(pieces)


ADVERSARIAL = {
    "empty": "",
    "newlines": "\n" * 20_000,  # each one is 2 bytes as JSON
    "spaces": " " * 50_000,
    "tabs and returns": "\t\r" * 10_000,
    "nul and controls": "".join(chr(c) for c in range(0x20)) * 500,  # 6 bytes each as JSON
    "quotes and backslashes": '"\\' * 10_000,
    "cjk": "".join(ALPHABETS["cjk"]) * 20,
    "emoji families": "👨‍👩‍👧‍👦" * 2_000,
    "stacked combining marks": "e" + "\u0301\u0302\u0303\u0304" * 5_000,
    "lone surrogates": "\ud800\udfff" * 3_000,  # a high and a low that never pair in Python
    "astral": "\U0010ffff\U0001f600" * 4_000,
}


def utf8_bytes(text: str) -> int:
    """The bytes of ``text`` as the log and the request hold it."""
    return len(text.encode("utf-8", "surrogatepass"))


def where_it_goes(rng: random.Random, text: str):
    """The new part of a request, with ``text`` in a tool result, a reply or a user turn."""
    place = rng.choice(["tool", "reply", "user"])
    if place == "tool":
        return tool_round(f"c{rng.randint(1, 10**6)}", text)
    if place == "reply":
        return (AssistantMessage(content=text),)
    return (AssistantMessage(content="ok"), UserMessage(content=text))


CASES = [pytest.param(text, id=name) for name, text in ADVERSARIAL.items()] + [
    pytest.param(seed, id=f"random-{seed}") for seed in range(300)
]


@pytest.mark.parametrize("case", CASES)
@pytest.mark.proof(
    "the context estimate's most is never below the UTF-8 bytes a request adds, plus the 2,048-token margin"
)
def test_most_is_never_below_the_bytes_of_the_new_part(case):
    """The hard limit relies on ``most`` never undercounting: a byte-level tokenizer never
    makes more tokens than bytes, so counting a token per byte is a bound. Rendering only
    adds bytes (JSON escapes, keys, a line per message), so the estimate of the new part is
    at least the new text's own bytes, for text whose characters, bytes and tokens differ
    as much as they can. ``typical`` is never above ``most``."""
    rng = random.Random(case if isinstance(case, int) else 0)
    text = case if isinstance(case, str) else random_text(rng)
    start = (UserMessage(content=random_text(rng) or "go"),)
    previous = request(*start)
    current = request(*start, *where_it_goes(rng, text))
    usage = Usage(input_tokens=rng.randint(0, 200_000))

    after_a_reply = estimate_tokens(current, previous=previous, usage=usage)
    assert after_a_reply.most >= usage.input_tokens + utf8_bytes(text) + MARGIN
    assert after_a_reply.typical <= after_a_reply.most

    whole = estimate_tokens(current)
    every_text = [m.content for m in current.messages if getattr(m, "content", None)]
    assert whole.most >= sum(map(utf8_bytes, every_text)) + MARGIN
    assert whole.typical <= whole.most


# ---------------------------------------------------------------------------------------------
# 3. When compaction fires
# ---------------------------------------------------------------------------------------------

# $4 in, $8 out, $0.50 a cache read, $5 a cache write, per million: binary fractions, so
# the sums below are exact and the boundary is a boundary.
PRICE = Price(input=4.0, output=8.0, cache_read=0.5, cache_write=5.0)


async def run_turns(usages, *, system="You look things up."):
    """A real run of ``len(usages)`` tool turns, stopped by ``max_turns`` before the next
    call. Returns the fold, the request the agent would send next and what it sent last."""
    llm = FakeLLM(*(calls(call("look", {"q": f"q{n}"}), usage=u) for n, u in enumerate(usages)))
    agent = Agent("fake", provider=llm, tools=[look], system=system, max_turns=len(usages))
    async with asyncio.timeout(TIMEOUT_S):
        result = await agent.arun("Look up six things.", run_id="r")
    assert result.stop_reason is StopReason.MAX_TURNS
    state = RunState.from_events(list(result.events))
    last_sent = llm.requests[-1]
    following = last_sent.model_copy(
        update={"messages": last_sent.messages[:1] + tuple(state.messages())}
    )
    assert render(following).startswith(render(last_sent))
    return result.events, state, following, last_sent


@pytest.mark.asyncio
async def test_threshold_fires_at_its_boundary_and_not_one_token_before():
    """``"threshold"``: compact once ``typical >= trigger * max_context_tokens``. The size
    is estimated from the last reply's own count plus the new bytes, the same numbers the
    hard limit uses, so a run compacts before it can reach the limit."""
    _, state, following, last_sent = await run_turns([Usage(input_tokens=40_000)])
    new = len(render(following)) - len(render(last_sent))
    typical = 40_000 + ceil4(new) + MARGIN
    half = Compaction(trigger=0.5)

    def fires(max_context_tokens):
        return half.fires(state, following, max_context_tokens=max_context_tokens, price=None)

    assert fires(2 * typical) is True  # exactly at the trigger
    assert fires(2 * typical + 1) is False  # the trigger half a token above the estimate
    assert fires(2 * typical - 1) is True
    assert (
        Compaction(trigger=1.0).fires(state, following, max_context_tokens=typical, price=None)
        is True
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("trigger", "boundary"),
    [
        pytest.param(0.07, 7_000, id="0.07: a float product a little over the boundary"),
        pytest.param(0.29, 29_000, id="0.29: a float product a little under, never early"),
        pytest.param(0.5, 50_000, id="0.5: exact in floats too"),
    ],
)
async def test_threshold_reads_the_trigger_as_the_decimal_it_was_written_as(trigger, boundary):
    """``0.07 * 100_000`` is 7000.000000000001 in floats, so a float comparison would let
    an estimate of exactly 7,000 pass. A trigger of 0.07 means 7,000 tokens of 100,000:
    compacting fires at exactly that estimate, and not one token below it, whichever way
    a float would round (0.29 rounds the other way)."""
    events, _, following, last_sent = await run_turns([Usage(input_tokens=0)])
    base = ceil4(len(render(following)) - len(render(last_sent))) + MARGIN
    settings = Compaction(trigger=trigger)

    def fires_at(typical):
        usage = Usage(input_tokens=typical - base)
        state = RunState.from_events(with_usage(events, turn=1, usage=usage))
        assert estimate_tokens(following, previous=last_sent, usage=usage).typical == typical
        return settings.fires(state, following, max_context_tokens=100_000, price=None)

    assert fires_at(boundary) is True
    assert fires_at(boundary - 1) is False


@pytest.mark.asyncio
async def test_threshold_counts_the_whole_request_when_the_logged_start_differs():
    """The log keeps the prefix hash of what the last call sent. A request with another
    start (here, another system prompt) is not that call's continuation, so its old count
    does not apply: the whole request is estimated, which is far below 40,000 here."""
    _, state, following, _ = await run_turns([Usage(input_tokens=40_000)])
    system, *rest = following.messages
    other = following.model_copy(
        update={"messages": (system.model_copy(update={"content": "Other."}), *rest)}
    )
    whole = estimate_tokens(other).typical
    assert whole < 10_000
    settings = Compaction(trigger=0.5)
    assert settings.fires(state, other, max_context_tokens=2 * whole, price=None) is True
    assert settings.fires(state, other, max_context_tokens=2 * whole + 2, price=None) is False


def with_usage(events, *, turn, usage):
    """The same log with one reply's token counts changed (the fold does not check them)."""
    return [
        e.model_copy(update={"usage": usage})
        if isinstance(e, ModelResponded) and e.turn == turn
        else e
        for e in events
    ]


def rent_or_buy_numbers(following, last_sent, usages, summary_tokens):
    """The policy's two sums for six turns, by hand, as ``fires``' docstring defines them:
    keep_turns=0, so every turn is old and nothing is kept. What is new since the last
    reply is priced at its most, one token per byte."""
    start = usages[0].input_tokens
    rent = 0.5 * sum(max(0, u.cache_read_tokens - start) for u in usages)
    prompt = usages[-1].input_tokens + len(render(following)) - len(render(last_sent))
    prompt += MARGIN
    cached = usages[-1].input_tokens
    buy = 0.5 * cached + 5.0 * (prompt - cached) + 8.0 * summary_tokens + 5.0 * summary_tokens
    return rent, buy


@pytest.mark.asyncio
async def test_rent_or_buy_fires_once_re_reading_has_cost_as_much_as_compacting():
    """``"rent_or_buy"``: each call re-reads the old turns from the cache; compacting costs
    one summary call and writing the summary into the cache. The policy compacts when what
    the re-reading has cost reaches that price, and not one cache-read token earlier. The
    trigger is set out of reach, so only the rent decides here."""
    usages = [
        Usage(input_tokens=10_000 * k, cache_read_tokens=10_000 * (k - 1)) for k in range(1, 7)
    ]
    events, _, following, last_sent = await run_turns(usages)
    settings = Compaction(policy="rent_or_buy", keep_turns=0, max_summary_tokens=100)
    rent, buy = rent_or_buy_numbers(following, last_sent, usages, 100)
    assert rent > buy  # six turns of re-reading already pay for it

    # Find the last turn's cache read that makes the rent exactly the price.
    earlier = 0.5 * sum(max(0, u.cache_read_tokens - 10_000) for u in usages[:-1])
    boundary = 10_000 + int((buy - earlier) / 0.5)
    assert 0.5 * (boundary - 10_000) + earlier == buy

    def fires_with(last_cache_read):
        last = usages[-1].model_copy(update={"cache_read_tokens": last_cache_read})
        state = RunState.from_events(with_usage(events, turn=6, usage=last))
        return settings.fires(state, following, max_context_tokens=10**9, price=PRICE)

    assert fires_with(boundary) is True  # the rent reaches the price
    assert fires_with(boundary - 1) is False  # half a cent per million short
    assert fires_with(boundary + 1) is True


@pytest.mark.asyncio
async def test_rent_or_buy_still_compacts_at_the_trigger():
    """The trigger is the latest point under ``"rent_or_buy"`` too: a run whose cache
    reads never pay for a summary still compacts before it fills its context, instead of
    stopping with ``context_full`` where ``"threshold"`` would have kept it going."""
    _, state, following, last_sent = await run_turns([Usage(input_tokens=40_000)])
    typical = 40_000 + ceil4(len(render(following)) - len(render(last_sent))) + MARGIN
    settings = Compaction(policy="rent_or_buy", trigger=0.5)
    assert settings.fires(state, following, max_context_tokens=2 * typical, price=PRICE) is True
    assert settings.fires(state, following, max_context_tokens=2 * typical + 1, price=PRICE) is (
        False
    )


@pytest.mark.asyncio
async def test_rent_or_buy_never_fires_on_rent_of_zero():
    """With nothing read from a cache (a provider that reports no cache reads, or free
    prices), compacting saves nothing, so the rent rule never fires; only the trigger can."""
    usages = [Usage(input_tokens=10_000 * k) for k in range(1, 7)]
    _, state, following, _ = await run_turns(usages)
    free = Price(input=0.0, output=0.0)
    for price in (PRICE, free):
        settings = Compaction(policy="rent_or_buy", keep_turns=0)
        assert settings.fires(state, following, max_context_tokens=10**9, price=price) is False


@pytest.mark.asyncio
async def test_rent_or_buy_needs_a_price():
    _, state, following, _ = await run_turns([Usage(input_tokens=10)])
    with pytest.raises(ConfigError, match="price"):
        Compaction(policy="rent_or_buy").fires(state, following, max_context_tokens=100, price=None)
    # the threshold policy weighs no money, so it needs none
    assert Compaction().fires(state, following, max_context_tokens=10**9, price=None) is False


@pytest.mark.asyncio
async def test_a_context_limit_below_one_token_is_refused():
    _, state, following, _ = await run_turns([Usage(input_tokens=10)])
    for bad in (0, -5):
        with pytest.raises(ValueError, match="max_context_tokens"):
            Compaction().fires(state, following, max_context_tokens=bad, price=None)


def test_the_estimate_names_stay_in_their_module():
    """ADR 0009 R-9: feature modules keep their names in their own submodule."""
    from meshloop import context

    assert not {"TokenEstimate", "estimate_tokens", "Compaction"} & set(meshloop.__all__)
    assert {"TokenEstimate", "estimate_tokens", "Compaction"} <= set(context.__all__)
