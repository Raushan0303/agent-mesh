"""Tokens and money, end to end: the usage schema of adr/0001-usage-and-cost.md.

``input_tokens`` counts every prompt token. ``cache_read_tokens`` and ``cache_write_tokens``
say how many of those the provider read from, or wrote to, its prompt cache: they are parts
of the input, never additions to it. Each part has its own price.

The prices here are Claude Opus 5.5's list prices in USD per million tokens: $4 input, $20
output, $0.20 for a cache read and $5 for a 5-minute cache write (1.25x input).
"""

import asyncio
import json
from typing import Any

import httpx
import pytest

from meshloop import Agent, JsonlJournal, OpenAICompatible, Price, StopReason, Usage, tool
from meshloop.providers.openai_compat import parse_response
from meshloop.testing import FakeLLM, reply

TIMEOUT_S = 5.0

OPUS = Price(input=4.0, output=20.0, cache_read=0.20, cache_write=5.0)


def usage(input: int = 0, output: int = 0, *, read: int = 0, write: int = 0) -> Usage:
    return Usage(
        input_tokens=input, output_tokens=output, cache_read_tokens=read, cache_write_tokens=write
    )


# 3,000 prompt tokens: 2,000 read from the cache, 500 written to it, 500 computed fresh. 100 out.
TURN = usage(3000, 100, read=2000, write=500)
TURN_COST = (500 * 4.0 + 2000 * 0.20 + 500 * 5.0 + 100 * 20.0) / 1_000_000  # $0.0069


# ---------------------------------------------------------------------------------------------
# 1. Usage: cache counts are parts of the input
# ---------------------------------------------------------------------------------------------


def test_cache_counts_are_parts_of_the_input_not_additions():
    """Of 3,000 prompt tokens, 2,000 read and 500 written leave 500 that were computed fresh."""
    assert TURN.uncached_input_tokens == 500


def test_cache_counts_larger_than_the_input_are_refused():
    """A provider cannot read 2,000 cached tokens out of a 100-token prompt. Numbers like that mean the counts were read in the wrong dialect, so they are refused instead of billed."""
    with pytest.raises(ValueError, match="cannot exceed input_tokens"):
        usage(100, read=2000)


@pytest.mark.parametrize("field", ["input_tokens", "output_tokens", "cache_read_tokens"])
def test_negative_counts_are_refused(field: str):
    """No call uses a negative number of tokens."""
    with pytest.raises(ValueError):
        Usage(**{field: -1})


def test_usages_add_up_part_by_part():
    """A run's usage is the sum of its calls', each part on its own."""
    assert usage(10, 1, read=4) + usage(20, 2, write=5) == usage(30, 3, read=4, write=5)


# ---------------------------------------------------------------------------------------------
# 2. Price: each part of the prompt has its own price
# ---------------------------------------------------------------------------------------------


def test_each_part_of_the_prompt_has_its_own_price():
    """Fresh input at $4, cache reads at $0.20, cache writes at $5, output at $20: $0.0069 for TURN."""
    assert OPUS.cost(TURN) == pytest.approx(TURN_COST)


def test_a_read_with_no_read_price_costs_as_much_as_input():
    """Without a cache-read price, reads are billed as fresh input. That can only overcount: no provider charges more for a cache read than for computing the token."""
    assert Price(input=4.0, output=20.0).cost(usage(1000, read=1000)) == pytest.approx(0.004)


def test_a_write_with_no_write_price_makes_the_cost_unknown():
    """A cache write can cost more than fresh input (1.25x or 2x on Claude), so there is no default that cannot undercount: the cost is unknown (None), not guessed."""
    assert Price(input=4.0, output=20.0).cost(usage(1000, write=600)) is None


def test_a_call_with_no_writes_needs_no_write_price():
    """A missing write price matters only when something was written."""
    assert Price(input=4.0, output=20.0).cost(usage(1000, 10)) == pytest.approx(0.0042)


@pytest.mark.parametrize(
    "bad", [-1.0, float("nan"), float("inf")], ids=["negative", "NaN", "infinite"]
)
def test_impossible_prices_are_refused(bad: float):
    """A negative, NaN or infinite price would make every cost after it meaningless."""
    with pytest.raises(ValueError):
        Price(input=bad, output=1.0)
    with pytest.raises(ValueError):
        Price(input=1.0, output=1.0, cache_write=bad)


# ---------------------------------------------------------------------------------------------
# 3. Reading the counts from a server (the dialects test_openai_compat.py does not cover)
# ---------------------------------------------------------------------------------------------


def parsed(usage_block: Any) -> Usage:
    body = {
        "choices": [{"message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
        "usage": usage_block,
    }
    return parse_response(httpx.Response(200, json=body)).usage


def test_a_gateway_that_reports_cache_writes():
    """OpenRouter puts cache writes beside the reads, in prompt_tokens_details."""
    block = {
        "prompt_tokens": 194,
        "completion_tokens": 2,
        "prompt_tokens_details": {"cached_tokens": 0, "cache_write_tokens": 100},
    }
    assert parsed(block) == usage(194, 2, write=100)


@pytest.mark.parametrize("details", [{}, None], ids=["empty", "null"])
def test_claude_through_its_openai_compatible_endpoint(details: Any):
    """Anthropic documents prompt_tokens_details there as always empty: that endpoint does no prompt caching, so every prompt token is fresh."""
    block = {"prompt_tokens": 50, "completion_tokens": 7, "prompt_tokens_details": details}
    assert parsed(block) == usage(50, 7)


def test_exclusive_counts_from_a_gateway_are_added_up():
    """Anthropic-style numbers under OpenAI names: the prompt count leaves the cached tokens out. Reading it as the fresh part is the only reading that adds up, so the total becomes 100 + 2,000 + 500."""
    block = {
        "prompt_tokens": 100,
        "completion_tokens": 1,
        "prompt_tokens_details": {"cached_tokens": 2000, "cache_write_tokens": 500},
    }
    assert parsed(block) == usage(2600, 1, read=2000, write=500)


@pytest.mark.parametrize(
    "block",
    [
        {"prompt_tokens": None, "completion_tokens": "many"},
        {"prompt_tokens": -5, "completion_tokens": True},
        {"prompt_tokens": 1.5, "completion_tokens": "1e9"},
        None,
    ],
    ids=["null-and-text", "negative-and-bool", "fraction-and-exponent", "no-usage-block"],
)
def test_missing_or_junk_counts_are_zero(block: Any):
    """A count that is not a plain whole number is read as 0: a broken usage block must not fail a reply that is otherwise fine."""
    assert parsed(block) == usage()


# ---------------------------------------------------------------------------------------------
# 4. End to end: server, log, replay
# ---------------------------------------------------------------------------------------------


@tool
def lookup(query: str) -> str:
    """Look something up.

    Args:
        query: what to look up.
    """
    return "42"


def gateway(requests: list[dict[str, Any]]) -> httpx.MockTransport:
    """A gateway in memory that serves a cached model: one tool call, then the answer, each
    reporting TURN's counts in OpenRouter's form."""
    counts = {
        "prompt_tokens": TURN.input_tokens,
        "completion_tokens": TURN.output_tokens,
        "prompt_tokens_details": {
            "cached_tokens": TURN.cache_read_tokens,
            "cache_write_tokens": TURN.cache_write_tokens,
        },
    }

    def answer(request: httpx.Request) -> httpx.Response:
        requests.append(json.loads(request.content))
        if len(requests) == 1:
            message = {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "c1",
                        "type": "function",
                        "function": {"name": "lookup", "arguments": '{"query": "x"}'},
                    }
                ],
            }
            finish = "tool_calls"
        else:
            message, finish = {"role": "assistant", "content": "42"}, "stop"
        body = {
            "model": "opus",
            "choices": [{"message": message, "finish_reason": finish}],
            "usage": counts,
        }
        return httpx.Response(200, json=body)

    return httpx.MockTransport(answer)


@pytest.mark.asyncio
@pytest.mark.proof("cache read and write tokens survive the server, the log and a replay exactly")
async def test_cache_tokens_survive_the_server_the_log_and_a_replay(tmp_path):
    """Counts from the server reach the log unchanged, and a new process that opens the log gets the same usage and the same cost to the token and the cent, without calling the server."""
    requests: list[dict[str, Any]] = []
    provider = OpenAICompatible(base_url="http://gateway.test/v1", transport=gateway(requests))
    agent = Agent(
        "opus",
        provider=provider,
        tools=[lookup],
        prices={"opus": OPUS},
        journal=JsonlJournal(tmp_path),
    )
    replayer = Agent(
        "opus",
        provider=FakeLLM(),
        tools=[lookup],
        prices={"opus": OPUS},
        journal=JsonlJournal(tmp_path),
    )
    async with asyncio.timeout(TIMEOUT_S):
        first = await agent.arun("what is it?", run_id="r1")
        again = await replayer.arun("what is it?", run_id="r1")
        await agent.aclose()
    assert first.stop_reason is StopReason.ANSWER and len(requests) == 2
    assert first.usage == TURN + TURN
    assert first.cost_usd == pytest.approx(2 * TURN_COST)
    assert (again.usage, again.cost_usd) == (first.usage, first.cost_usd)


@pytest.mark.asyncio
async def test_an_unpriced_cache_write_leaves_the_runs_cost_unknown():
    """One call wrote to the cache and the price has no write rate: the run's cost is unknown (None), never a number that leaves the writes out."""
    agent = Agent(
        "fake",
        provider=FakeLLM(reply("hi", usage=usage(1000, 10, write=600))),
        prices={"fake": Price(input=4.0, output=20.0)},
    )
    async with asyncio.timeout(TIMEOUT_S):
        result = await agent.arun("hello")
    assert result.ok and result.cost_usd is None
