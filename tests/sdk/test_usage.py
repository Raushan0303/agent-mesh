"""Tokens and money, end to end: the usage schema of adr/0001-usage-and-cost.md.

``input_tokens`` counts every prompt token. ``cache_read_tokens`` and ``cache_write_tokens``
say how many of those the provider read from, or wrote to, its prompt cache: they are parts
of the input, never additions to it. Each part has its own price.

The prices here are Claude Opus 5.5's list prices in USD per million tokens: $4 input, $20
output, $0.20 for a cache read and $5 for a 5-minute cache write (1.25x input).
"""

import asyncio
import json
import logging
import re
from typing import Any

import httpx
import pytest
from pydantic import BaseModel

import meshloop.agent
from meshloop import (
    Agent,
    ConfigError,
    JsonlJournal,
    ModelFailed,
    ModelRequested,
    ModelResponded,
    ModelResponse,
    OpenAICompatible,
    Price,
    ProviderError,
    StopReason,
    Usage,
    tool,
)
from meshloop.prompt import render
from meshloop.providers.openai_compat import parse_response
from meshloop.testing import FakeLLM, call, calls, reply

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


def answered(usage_block: Any) -> ModelResponse:
    """A 200 whose reply is "ok", with ``usage_block`` as its usage."""
    body = {
        "choices": [{"message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
        "usage": usage_block,
    }
    return parse_response(httpx.Response(200, json=body))


def parsed(usage_block: Any) -> Usage | None:
    return answered(usage_block).usage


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
def test_missing_or_junk_counts_make_usage_unknown(block: Any):
    """PROV-2, ADR 0007 D: a reply with no usage block, or whose prompt or completion count is not a plain whole number, is still answered, but its usage is unknown (None), never zero, and so is its cost: zeros would make the call look free, and a budget would never trip."""
    response = answered(block)
    assert (response.message.content, response.usage) == ("ok", None)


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
        await provider.aclose()  # the Agent leaves a provider it was given open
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


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("count", "known"), [(10**15, True), (10**15 + 1, False)], ids=["at-the-bound", "past-it"]
)
async def test_a_count_past_any_real_call_makes_the_runs_usage_unknown(count: int, known: bool):
    """CHAOS-5 and CHAOS-13 through OpenAICompatible: a count up to 10**15 is a count; past that bound no real call holds it, so the run's usage and cost are unknown (None), as the Anthropic provider reports such a reply itself. The OpenAI-compatible reader keeps counts of up to 18 digits, and the agent applies the bound at entry."""

    def answer(request: httpx.Request) -> httpx.Response:
        body = {
            "model": "fake",
            "choices": [
                {"message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}
            ],
            "usage": {"prompt_tokens": count, "completion_tokens": 1},
        }
        return httpx.Response(200, json=body)

    provider = OpenAICompatible(
        base_url="http://model.test/v1", transport=httpx.MockTransport(answer)
    )
    agent = Agent("fake", provider=provider, prices={"fake": Price(input=1.0, output=1.0)})
    async with asyncio.timeout(TIMEOUT_S):
        result = await agent.arun("go")
        await provider.aclose()
    assert result.ok
    assert (result.usage is not None, result.cost_usd is not None) == (known, known)


# ---------------------------------------------------------------------------------------------
# 5. Each model call is reserved at its worst case; attempts a provider lost are charged at it
# ---------------------------------------------------------------------------------------------


class Summary(BaseModel):
    """The shape a structured answer must have."""

    title: str
    words: int


@pytest.mark.asyncio
async def test_a_calls_reservation_counts_its_whole_prompt_and_its_output_schema():
    """CORE-3: before a call is sent, its worst case is reserved, input included: the request's size in UTF-8 bytes (a token is at least one byte), its output schema once more (a server turns it into prompt text of its own) and 2,048 tokens of slack for what a server adds, all at the dearer of the input and cache-write prices, plus max_output_tokens at the output price. With a long prompt the input is most of that worst case (here about $0.25 of $0.27): without it, a crash while a 48,000-character document is summarised would be charged as if its prompt were free, and spend could pass the budget by more than one reservation."""
    document = "lorem " * 8000  # 48,000 characters
    llm = FakeLLM(reply('{"title": "Lorem", "words": 8000}'))
    agent = Agent(
        "fake", provider=llm, prices={"fake": OPUS}, max_output_tokens=1000, output_type=Summary
    )
    async with asyncio.timeout(TIMEOUT_S):
        result = await agent.arun(document)
    (requested,) = [e for e in result.events if isinstance(e, ModelRequested)]
    (request,) = llm.requests
    assert result.ok and request.response_format is not None
    schema_bytes = len(json.dumps(request.response_format.json_schema).encode())
    tokens_in = len(render(request)) + schema_bytes + 2048
    assert tokens_in > len(document) + 2048  # every byte of the document is counted
    # Opus writes to its cache at $5, dearer than fresh input at $4: any input token may be one.
    assert requested.reserved_usd == pytest.approx((tokens_in * 5.0 + 1000 * 20.0) / 1_000_000)


# $30 per million output tokens and at most 1,000 of them: each call reserves $0.03.
RESERVING: dict[str, Any] = {
    "prices": {"fake": Price(input=0, output=30.0)},
    "max_output_tokens": 1000,
}


@pytest.mark.asyncio
async def test_attempts_a_provider_lost_before_its_reply_are_charged_at_the_reservation():
    """SURF-M3: a provider that timed out twice before a reply came back may have been billed for both attempts, which no reply accounts for. It reports them (lost_attempts=2), and the run charges each at the call's reservation, on top of the reply's own cost."""
    llm = FakeLLM(reply("done", cost_usd=0.01, lost_attempts=2))
    async with asyncio.timeout(TIMEOUT_S):
        result = await Agent("fake", provider=llm, budget_usd=1.0, **RESERVING).arun("go")
    (responded,) = [e for e in result.events if isinstance(e, ModelResponded)]
    assert result.ok and responded.lost_attempts == 2
    assert result.cost_usd == pytest.approx(0.01 + 2 * 0.03)


@pytest.mark.asyncio
@pytest.mark.proof(
    "spend stays within the budget plus the last call's worst case, crashes included"
)
async def test_attempts_lost_in_a_call_that_failed_count_against_the_budget():
    """SURF-M3: a call that failed after two lost attempts leaves the run open (the provider may come back), but its lost attempts are already spent: with them past the budget, the next arun stops at the budget instead of calling the model again."""
    llm = FakeLLM(ProviderError("read timeout", retryable=True, lost_attempts=2), reply("never"))
    agent = Agent("fake", provider=llm, budget_usd=0.05, **RESERVING)
    async with asyncio.timeout(TIMEOUT_S):
        first = await agent.arun("go", run_id="r")
        later = await agent.arun(run_id="r")
    assert first.stop_reason is StopReason.PROVIDER_UNAVAILABLE
    assert first.cost_usd == pytest.approx(2 * 0.03)
    assert later.stop_reason is StopReason.BUDGET and llm.calls_made == 1


def timing_out(times: int, attempts: list[httpx.Request]) -> httpx.MockTransport:
    """A server whose reply times out ``times`` times (the request reached it, so it may have
    billed each one) before it answers "done", with 100 output tokens."""

    def answer(request: httpx.Request) -> httpx.Response:
        attempts.append(request)
        if len(attempts) <= times:
            raise httpx.ReadTimeout("the reply did not come in time", request=request)
        body = {
            "model": "fake",
            "choices": [
                {"message": {"role": "assistant", "content": "done"}, "finish_reason": "stop"}
            ],
            "usage": {"prompt_tokens": 10, "completion_tokens": 100},
        }
        return httpx.Response(200, json=body)

    return httpx.MockTransport(answer)


async def no_wait(seconds: float) -> None:
    """The provider's back-off between retries, skipped."""


@pytest.mark.asyncio
async def test_timeouts_a_real_provider_retried_are_charged_at_the_reservation():
    """SURF-M3 end to end, through OpenAICompatible: the reply timed out twice before the third attempt answered. The provider counts both attempts as lost (each reached the server), and the run charges each at the call's reservation, on top of the reply's own cost."""
    attempts: list[httpx.Request] = []
    provider = OpenAICompatible(
        base_url="http://model.test/v1", transport=timing_out(2, attempts), sleep=no_wait
    )
    agent = Agent("fake", provider=provider, budget_usd=1.0, **RESERVING)
    async with asyncio.timeout(TIMEOUT_S):
        result = await agent.arun("go")
        await provider.aclose()
    (responded,) = [e for e in result.events if isinstance(e, ModelResponded)]
    assert result.ok and result.answer == "done" and len(attempts) == 3
    assert responded.lost_attempts == 2
    assert result.cost_usd == pytest.approx(100 * 30.0 / 1_000_000 + 2 * 0.03)


@pytest.mark.asyncio
async def test_a_call_that_times_out_on_every_attempt_charges_them_all_and_leaves_the_run_open():
    """SURF-M3 and ADR 0007 C end to end: every attempt of a call timed out (max_retries=2, so three). The run records model_failed with all three lost attempts, each charged at the reservation, and stays open as provider_unavailable: neither paused for a person nor finished, so a later arun calls the model again."""
    attempts: list[httpx.Request] = []
    provider = OpenAICompatible(
        base_url="http://model.test/v1",
        transport=timing_out(3, attempts),
        sleep=no_wait,
        max_retries=2,
    )
    agent = Agent("fake", provider=provider, budget_usd=1.0, **RESERVING)
    async with asyncio.timeout(TIMEOUT_S):
        first = await agent.arun("go", run_id="r")
        later = await agent.arun(run_id="r")
        await provider.aclose()
    (failed,) = [e for e in first.events if isinstance(e, ModelFailed)]
    assert first.stop_reason is StopReason.PROVIDER_UNAVAILABLE
    assert not first.paused and not first.finished
    assert failed.retryable and failed.lost_attempts == provider.max_retries + 1 == 3
    assert first.cost_usd == pytest.approx(3 * 0.03)
    assert later.ok and later.answer == "done" and len(attempts) == 4
    assert later.cost_usd == pytest.approx(3 * 0.03 + 100 * 30.0 / 1_000_000)


# ---------------------------------------------------------------------------------------------
# 6. A budget the agent can never measure fails at once
# ---------------------------------------------------------------------------------------------


class SaysNoCosts(FakeLLM):
    """A provider that says it never reports a reply's cost (OpenAI, a local vLLM)."""

    reports_cost = False


class SaysCosts(FakeLLM):
    """A provider that says it reports every reply's cost (OpenRouter)."""

    reports_cost = True


@pytest.mark.asyncio
async def test_a_budget_no_call_could_ever_be_measured_against_fails_when_the_agent_is_built():
    """LEAD-1(b): with budget_usd set, no price for the model and a provider that reports no costs, no call's cost could ever be known, and the run would stop with error after its first paid reply. That is a ConfigError at construction, naming the model and saying to pass prices=. A price, or a provider that reports costs, makes it fine."""
    with pytest.raises(ConfigError, match=r"model 'fake'.*prices="):
        Agent("fake", provider=SaysNoCosts(), budget_usd=0.05)
    Agent("fake", provider=SaysNoCosts(), budget_usd=0.05, **RESERVING)
    Agent("fake", provider=SaysCosts(), budget_usd=0.05)
    Agent("fake", provider=SaysNoCosts())  # no budget, nothing to measure


@pytest.mark.parametrize(
    "model",
    ["openai/gpt-4o-mini", "groq/llama-3.3-70b-versatile", "vllm/qwen2.5", "ollama/llama3.2"],
    ids=["openai", "groq", "vllm", "ollama"],
)
def test_a_preset_whose_server_reports_no_cost_needs_a_price_for_a_budget(model: str):
    """LEAD-1(b) through resolve(): OpenAI, Groq, a local vLLM and Ollama send no cost with a reply, so their presets say so (reports_cost=False), and a budget without a price for the model is a ConfigError when the Agent is built, naming the model. A price makes it fine, and so does reports_cost=True passed for a server in front of them that adds the costs."""
    with pytest.raises(ConfigError, match=rf"model '{re.escape(model)}'.*prices="):
        Agent(model, api_key="test-key", budget_usd=0.05)
    priced = {model: Price(input=1.0, output=2.0)}
    Agent(model, api_key="test-key", budget_usd=0.05, prices=priced)
    Agent(model, api_key="test-key", budget_usd=0.05, provider_options={"reports_cost": True})


INFERROUTE_CLAIM = (
    "a run through the inferroute preset takes a budget without prices and logs each call's "
    "routed model and reported cost, streamed or not"
)


@pytest.mark.parametrize(
    ("model", "reports_cost", "options"),
    [
        pytest.param("openrouter/anthropic/claude-sonnet-4.5", True, {}, id="openrouter"),
        pytest.param(
            "inferroute/auto",
            True,
            {},
            id="inferroute",
            marks=pytest.mark.proof(INFERROUTE_CLAIM),
        ),
        pytest.param("inferroute/auto", None, {"reports_cost": None}, id="not-known"),
    ],
)
def test_a_preset_whose_server_reports_costs_takes_a_budget_without_a_price(
    model: str, reports_cost: bool | None, options: dict, caplog, monkeypatch
):
    """LEAD-1(b): OpenRouter reports each reply's cost (usage.cost), and InferRoute does too (cost_usd, H4), so their presets say so, and a budget needs no price there; the agent only warns that a lost call cannot be bounded. A server whose reporting is not known (reports_cost=None) gets one more warning: unless it reports costs, the run stops after its first reply."""
    monkeypatch.setattr(meshloop.agent, "_warned", set())
    with caplog.at_level(logging.WARNING, logger="meshloop.agent"):
        agent = Agent(model, api_key="test-key", budget_usd=0.05, provider_options=options)
    assert getattr(agent.provider, "reports_cost", "missing") is reports_cost
    (warning,) = [r.getMessage() for r in caplog.records if r.name == "meshloop.agent"]
    assert f"no price for model {model!r}" in warning
    assert ("Unless its provider reports each reply's cost" in warning) is (reports_cost is None)


@pytest.mark.asyncio
async def test_a_budget_that_cannot_bound_a_lost_call_warns_once_per_model(caplog, monkeypatch):
    """A budget without a price (cost unknown unless the provider reports it) or without max_output_tokens (a lost call cannot be bounded) works until a call goes wrong, then stops with error. The agent says so once per model when it is built, not on every Agent a service builds per request; a budget it can bound is silent."""
    monkeypatch.setattr(meshloop.agent, "_warned", set())
    priced = {"prices": {"fake": Price(input=1.0, output=2.0)}}
    with caplog.at_level(logging.WARNING, logger="meshloop.agent"):
        for _ in range(3):
            Agent("fake", provider=FakeLLM(), budget_usd=0.05)
            Agent("fake", provider=FakeLLM(), budget_usd=0.05, **priced)
            Agent("fake", provider=FakeLLM(), budget_usd=0.05, **RESERVING)
            Agent("fake", provider=FakeLLM())
    warnings = [r.getMessage() for r in caplog.records if r.name == "meshloop.agent"]
    assert len(warnings) == 2, warnings
    assert "no price for model 'fake'" in warnings[0]
    assert "max_output_tokens is not" in warnings[1]


# ---------------------------------------------------------------------------------------------
# Price warnings: a cost meshloop computes from prices= that is known to be low (L-K2a)
# ---------------------------------------------------------------------------------------------

HAIKU = "claude-haiku-5-5"
# Claude Haiku 5.5's list price for a prompt of 100K tokens or fewer (the Claude API
# reference, models.md): $0.10 in and $0.50 out per million tokens. Above 100K the provider
# charges $0.50 and $2.50.
HAIKU_LOW = Price(input=0.10, output=0.50)


def agent_warnings(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [r.getMessage() for r in caplog.records if r.name == "meshloop.agent"]


async def priced_run(model: str, prices: dict[str, Price], *replies: ModelResponse) -> Any:
    agent = Agent(model, provider=FakeLLM(*replies), prices=prices)
    async with asyncio.timeout(TIMEOUT_S):
        return await agent.arun("hi")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("prompt", "price", "warns"),
    [
        pytest.param(150_000, HAIKU_LOW, True, id="150K at the low tier's price: warns"),
        pytest.param(100_000, HAIKU_LOW, False, id="exactly 100K: still the low tier"),
        pytest.param(150_000, Price(input=0.50, output=2.50), False, id="priced at the high tier"),
        pytest.param(150_000, Price(input=0.50, output=0.50), True, id="output at the low rate"),
        pytest.param(150_000, Price(input=0.10, output=2.50), True, id="input at the low rate"),
    ],
)
async def test_a_prompt_past_a_known_price_tier_priced_at_the_low_rate_warns_once(
    prompt, price, warns, caplog, monkeypatch
):
    """C-5: Claude Haiku 5.5 costs five times as much per token once a prompt passes 100K tokens, but a Price is flat. A 150K-token prompt priced at the low rate costs $0.015 in the log against $0.075 on the bill. The cost stays what prices= says (one Price, as ADR 0001 has it); the agent warns once per model, with the rate above the tier, when a reply passes it and its price is below that rate."""
    monkeypatch.setattr(meshloop.agent, "_warned", set())
    big = reply("ok", usage=usage(prompt, 10), model=HAIKU)
    with caplog.at_level(logging.WARNING, logger="meshloop.agent"):
        result = await priced_run(HAIKU, {HAIKU: price}, big, big)
        await priced_run(HAIKU, {HAIKU: price}, big)
    assert result.cost_usd == pytest.approx((prompt * price.input + 10 * price.output) / 1e6)
    warnings = [w for w in agent_warnings(caplog) if "price tier" in w]
    assert len(warnings) == (1 if warns else 0), warnings
    if warns:
        assert f"{prompt:,} prompt tokens" in warnings[0] and "100,000" in warnings[0]
        assert "$0.5 input and $2.5 output per million" in warnings[0]


@pytest.mark.asyncio
async def test_a_reply_from_another_model_with_no_price_warns_once_per_pair(caplog, monkeypatch):
    """C-6: a router answered a call sent to Haiku with Opus, and prices= has only Haiku's price. The call is priced at Haiku's price, 40 times low on input, as the price lookup has always done (test_agent pins it); now the agent says so, once per (sent, answered) pair. A dated name of the model that was sent (claude-haiku-5-5-20261101) is the same model and stays silent, and so does a reply whose model has its own price."""
    monkeypatch.setattr(meshloop.agent, "_warned", set())
    routed = reply("ok", usage=usage(1_000_000), model="claude-opus-5-5")
    dated = reply("ok", usage=usage(1_000_000), model=f"{HAIKU}-20261101")
    with caplog.at_level(logging.WARNING, logger="meshloop.agent"):
        result = await priced_run(HAIKU, {HAIKU: HAIKU_LOW}, routed, routed)
        await priced_run(HAIKU, {HAIKU: HAIKU_LOW}, dated)
        await priced_run(HAIKU, {HAIKU: HAIKU_LOW, "claude-opus-5-5": OPUS}, routed)
    assert result.cost_usd == pytest.approx(0.10)  # Haiku's price, as before: only a warning
    warnings = [w for w in agent_warnings(caplog) if "answered" in w]
    assert len(warnings) == 1, warnings
    assert "'claude-opus-5-5' answered a call sent to 'claude-haiku-5-5'" in warnings[0]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("sent", "answered", "warns"),
    [
        pytest.param("claude-sonnet-5", "claude-sonnet-5-5", True, id="a newer version"),
        pytest.param("claude-opus-4", "claude-opus-4-5", True, id="a third of the price"),
        pytest.param("claude-opus-4-1", "claude-opus-4", True, id="an older version"),
        pytest.param("gpt-5", "gpt-5-mini", True, id="a smaller model"),
        pytest.param("claude-sonnet-5", "claude-sonnet-5-20261101", False, id="a dated snapshot"),
        pytest.param("gpt-5", "gpt-5-2025-08-07", False, id="a date with dashes"),
        pytest.param("claude-sonnet-5", "claude-sonnet-5@20261101", False, id="Vertex's date"),
        pytest.param(
            "claude-sonnet-5", "claude-sonnet-5-20261101-v1:0", False, id="Bedrock's version"
        ),
        pytest.param("gpt-5", "openai/gpt-5", False, id="a provider's prefix"),
        pytest.param(
            "claude-sonnet-5",
            "anthropic.claude-sonnet-5-20261101-v1:0",
            False,
            id="Bedrock's model id",
        ),
        pytest.param(
            "claude-sonnet-5",
            "us.anthropic.claude-sonnet-5-20261101-v1:0",
            False,
            id="Bedrock's regional id",
        ),
        pytest.param(
            "claude-sonnet-5",
            "bedrock/us.anthropic.claude-sonnet-5-20261101-v1:0",
            False,
            id="a router's path before Bedrock's id",
        ),
        pytest.param(
            "claude-sonnet-5", "anthropic.claude-sonnet-5-5-v1:0", True, id="Bedrock's newer model"
        ),
    ],
)
async def test_only_a_snapshot_of_the_sent_model_counts_as_the_same_model(
    sent, answered, warns, caplog, monkeypatch
):
    """C-6, its edge: a provider may name the model that was sent with a snapshot date (or Bedrock's version), and that is the same model at the same price. A version number is not a date: claude-opus-4-5 answering for claude-opus-4 costs a third as much, and claude-sonnet-5-5 is another model than claude-sonnet-5, so a call priced at the sent model's price warns (the follow-up review, S3)."""
    monkeypatch.setattr(meshloop.agent, "_warned", set())
    answer = reply("ok", usage=usage(1_000), model=answered)
    with caplog.at_level(logging.WARNING, logger="meshloop.agent"):
        await priced_run(sent, {sent: HAIKU_LOW}, answer)
    warnings = [w for w in agent_warnings(caplog) if "answered" in w]
    assert len(warnings) == (1 if warns else 0), warnings


@pytest.mark.proof(
    "a run that spends exactly its budget stops at it, before the tools its last reply asked for"
)
@pytest.mark.asyncio
@pytest.mark.parametrize(
    "costs", [pytest.param((0.5,), id="one reply"), pytest.param((0.25, 0.25), id="two replies")]
)
async def test_spending_exactly_the_budget_stops_the_run(costs):
    """C-14: the budget is spent when the spend reaches it, not only when it passes it (the agent compares with >=). A planted > in its place let a run that had spent exactly $0.50 of $0.50 go on to its tools and another paid call; this row catches it."""
    ran: list[str] = []

    @tool
    def lookup(query: str) -> str:
        """Look something up."""
        ran.append(query)
        return "found"

    replies = [calls(call("lookup", {"query": "q"}), cost_usd=cost) for cost in costs]
    llm = FakeLLM(*replies, reply("done", cost_usd=0.0))
    agent = Agent("fake", provider=llm, tools=[lookup], budget_usd=0.5)
    async with asyncio.timeout(TIMEOUT_S):
        result = await agent.arun("hi")
    assert result.stop_reason is StopReason.BUDGET and result.cost_usd == 0.5
    assert len(ran) == len(costs) - 1  # the reply that reached the budget ran no tool
    assert llm.calls_made == len(costs)
