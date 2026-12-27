"""Prices with steps by prompt size (ADR 0001, amended 2026-12-27; C-5).

The model here is Claude Haiku 5.5, whose rates are in the Claude API reference (models.md and
model-migration.md, read 2026-12-27), in USD per million tokens: $0.10 in and $0.50 out for a
prompt of 100,000 tokens or fewer, $0.50 and $2.50 for a longer one, on the whole call. Cache
reads are 0.1x the input rate and 5-minute cache writes 1.25x, on either side of the step.
"""

import asyncio
import itertools
import logging
from typing import Any

import pytest
from pydantic import ValidationError

import meshloop.agent
from meshloop import (
    Agent,
    ModelRequested,
    ModelResponded,
    Price,
    ProviderError,
    StopReason,
    Usage,
    tool,
)
from meshloop.testing import FakeLLM, call, calls, reply
from meshloop.types import ModelUsage, PriceTier

TIMEOUT_S = 5.0
STEP = 100_000
MODEL = "claude-haiku-5-5"
ABOVE = PriceTier(
    above_input_tokens=STEP, input=0.50, output=2.50, cache_read=0.05, cache_write=0.625
)
HAIKU = Price(input=0.10, output=0.50, cache_read=0.01, cache_write=0.125, tiers=(ABOVE,))
FLAT = Price(input=0.10, output=0.50, cache_read=0.01, cache_write=0.125)
TIERED = (
    "a price with steps by prompt size charges and reserves each call at the rate of its own "
    "prompt, so the budget holds past a step"
)


def usage(input: int = 0, output: int = 0, *, read: int = 0, write: int = 0) -> Usage:
    return Usage(
        input_tokens=input, output_tokens=output, cache_read_tokens=read, cache_write_tokens=write
    )


@tool
def lookup(query: str) -> str:
    """Look something up."""
    return "found"


def asks(n: int, spent: Usage) -> Any:
    return calls(call("lookup", {"query": str(n)}), usage=spent, model=MODEL)


@pytest.fixture(autouse=True)
def nothing_warned_yet(monkeypatch):
    monkeypatch.setattr(meshloop.agent, "_warned", set())


def warnings(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [r.getMessage() for r in caplog.records if r.name == "meshloop.agent"]


# ---- the arithmetic ------------------------------------------------------------------------


@pytest.mark.proof(TIERED)
@pytest.mark.parametrize(
    ("spent", "expected"),
    [
        pytest.param(usage(STEP, 1000), 0.0105, id="at the step: the lower rates"),
        pytest.param(usage(STEP + 1, 1000), 0.0525005, id="one token past it: all at the higher"),
        pytest.param(
            usage(150_000, 1000, read=120_000, write=20_000),
            (10_000 * 0.50 + 120_000 * 0.05 + 20_000 * 0.625 + 1000 * 2.50) / 1e6,
            id="cached tokens count for the size, and have the tier's own rates",
        ),
        pytest.param(
            usage(90_000, 1000, read=80_000), 0.0023, id="a short prompt: the tier changes nothing"
        ),
    ],
)
def test_the_size_of_the_whole_prompt_picks_the_rates_of_the_whole_call(spent, expected):
    assert HAIKU.cost(spent) == pytest.approx(expected)


@pytest.mark.proof(TIERED)
@pytest.mark.parametrize(
    "price",
    [
        pytest.param(HAIKU, id="dearer past the step"),
        pytest.param(
            Price(
                input=1.0, output=1.0, tiers=(PriceTier(above_input_tokens=5, input=0.1, output=0),)
            ),
            id="cheaper past the step",
        ),
        pytest.param(
            Price(
                input=1.0,
                output=1.0,
                tiers=(
                    PriceTier(above_input_tokens=5, input=9.0, output=9.0),
                    PriceTier(above_input_tokens=STEP, input=2.0, output=2.0, cache_write=4.0),
                ),
            ),
            id="a dear step in the middle",
        ),
    ],
)
def test_no_call_costs_more_than_the_ceiling_for_its_size(price):
    """The reservation is ``ceiling`` at a bound on the prompt, not at its real size. So it must hold for every shorter prompt too: also when a longer one is on a cheaper tier."""
    sizes = (0, 1, 5, 6, 99_999, STEP, STEP + 1, 250_000)
    for bound, size in itertools.product(sizes, sizes):
        if size > bound:
            continue
        for spent in (
            usage(size, 70),
            usage(size, 70, read=size),
            usage(size, 70, write=size),
        ):
            cost = price.cost(spent)
            assert cost is None or cost <= price.ceiling(bound, 70) + 1e-15, (bound, spent)


def test_a_ceiling_is_no_dearer_than_the_dearest_call_it_covers():
    """A bound that is always true could also be useless: these are met exactly."""
    assert HAIKU.ceiling(STEP, 1000) == HAIKU.cost(usage(STEP, 1000, write=STEP))
    assert HAIKU.ceiling(150_000, 1000) == HAIKU.cost(usage(150_000, 1000, write=150_000))
    cheaper = Price(
        input=1.0, output=0.0, tiers=(PriceTier(above_input_tokens=100, input=0.1, output=0.0),)
    )
    assert cheaper.ceiling(200, 0) == cheaper.cost(usage(100))  # the dearest is the shorter one


def test_a_tier_without_a_cache_write_rate_makes_only_its_own_writes_unknown():
    tier = PriceTier(above_input_tokens=STEP, input=0.50, output=2.50)
    price = FLAT.model_copy(update={"tiers": (tier,)})
    assert price.cost(usage(STEP, write=STEP)) == pytest.approx(0.0125)
    assert price.cost(usage(STEP + 1, write=10)) is None  # never the rate from below the step
    assert price.cost(usage(STEP + 1, read=STEP + 1)) == pytest.approx(0.0500005)  # as input


def test_tiers_out_of_order_or_repeated_are_refused():
    low = PriceTier(above_input_tokens=10, input=1, output=1)
    high = PriceTier(above_input_tokens=20, input=2, output=2)
    Price(input=1, output=1, tiers=(low, high))
    for wrong in ((high, low), (low, low)):
        with pytest.raises(ValidationError, match="rising above_input_tokens"):
            Price(input=1, output=1, tiers=wrong)


def test_a_price_without_tiers_is_what_it_was():
    """Its value too: the evals put an agent's prices in the key that finds a stored trial, so one more key in this dump would make every stored trial and baseline unreadable."""
    price = Price(input=1.0, output=2.0)
    assert price.model_dump(mode="json", exclude_none=True) == {"input": 1.0, "output": 2.0}
    assert price.cost(usage(10**9, 10)) == pytest.approx(1000.00002)


# ---- in a run --------------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.proof(TIERED)
async def test_the_budget_stops_a_run_whose_prompts_are_past_the_step():
    """The scorecard's case (C-5): a flat price logged $0.0602 for a run that cost $0.301, six times its $0.05 budget. Each 150,000-token call here costs $0.075025, so the first one spends the budget."""
    llm = FakeLLM(*[asks(n, usage(150_000, 10)) for n in range(9)])
    agent = Agent(
        MODEL,
        provider=llm,
        tools=[lookup],
        prices={MODEL: HAIKU},
        max_output_tokens=100,
        budget_usd=0.05,
    )
    async with asyncio.timeout(TIMEOUT_S):
        result = await agent.arun("go")
    assert result.stop_reason is StopReason.BUDGET
    assert llm.calls_made == 1
    assert result.cost_usd == pytest.approx(0.075025)


@pytest.mark.asyncio
@pytest.mark.proof(TIERED)
async def test_a_reservation_covers_a_call_that_grows_past_the_step():
    """The first prompt is under the step and the next one passes it: the second reservation starts from the provider's count of the first, and must be at the higher rate. Its reply is as dear as such a call can be: every prompt token written to the cache."""
    grown = STEP + 1500
    llm = FakeLLM(
        asks(1, usage(STEP - 10, 5, write=STEP - 10)),
        reply("done", usage=usage(grown, 100, write=grown), model=MODEL),
    )
    agent = Agent(MODEL, provider=llm, tools=[lookup], prices={MODEL: HAIKU}, max_output_tokens=100)
    async with asyncio.timeout(TIMEOUT_S):
        result = await agent.arun("go")
    asked = [e.reserved_usd for e in result.events if isinstance(e, ModelRequested)]
    cost = [e.cost_usd for e in result.events if isinstance(e, ModelResponded)]
    assert cost[1] == pytest.approx((grown * 0.625 + 100 * 2.50) / 1e6)
    assert asked[1] is not None and asked[1] >= cost[1]


@pytest.mark.asyncio
@pytest.mark.proof(TIERED)
async def test_a_lost_call_past_the_step_is_charged_at_the_higher_rate():
    """Nobody has seen its token count, so what it is charged comes from the reservation alone. Reserved at the lower rate, the run would go on with four fifths of that money missing from its count."""
    lost = ProviderError("read timeout", retryable=True, lost_attempts=1)
    llm = FakeLLM(asks(1, usage(150_000, 10)), lost)
    agent = Agent(MODEL, provider=llm, tools=[lookup], prices={MODEL: HAIKU}, max_output_tokens=100)
    async with asyncio.timeout(TIMEOUT_S):
        result = await agent.arun("go")
    assert result.stop_reason is StopReason.PROVIDER_UNAVAILABLE
    assert result.cost_usd is not None
    assert result.cost_usd - 0.075025 >= (150_000 * 0.625 + 100 * 2.50) / 1e6


@pytest.mark.asyncio
async def test_each_model_of_a_call_is_on_the_tier_of_its_own_prompt():
    """A server-side fallback: two attempts of 60,000 tokens each are two short prompts, not one of 120,000."""
    part = usage(60_000, 10)
    parts = (ModelUsage(model=MODEL, usage=part), ModelUsage(model=MODEL, usage=part))
    response = reply("ok", usage=part + part, model=MODEL)
    response = response.model_copy(update={"usage_by_model": parts})
    agent = Agent(MODEL, provider=FakeLLM(response), prices={MODEL: HAIKU})
    async with asyncio.timeout(TIMEOUT_S):
        result = await agent.arun("go")
    assert result.cost_usd == pytest.approx(2 * (60_000 * 0.10 + 10 * 0.50) / 1e6)


# ---- what is not known is said aloud -----------------------------------------------------------


class FallsBack(FakeLLM):
    """A provider whose server may run these models after the one a call names; none named: any."""

    def __init__(self, *models: str) -> None:
        super().__init__()
        self.fallbacks = models or "default"


@pytest.mark.parametrize(
    ("settings", "says"),
    [
        pytest.param({"prices": {MODEL: FLAT}}, True, id="one price: warns"),
        pytest.param(
            {"prices": {f"us.anthropic.{MODEL}-v1:0": FLAT}}, True, id="under Bedrock's name: warns"
        ),
        pytest.param({"prices": {MODEL: HAIKU}}, False, id="the step is given"),
        pytest.param(
            {"prices": {MODEL: Price(input=0.50, output=2.50)}}, False, id="all at the higher rate"
        ),
        pytest.param(
            {"prices": {MODEL: FLAT}, "max_context_tokens": STEP}, False, id="no prompt can pass"
        ),
        pytest.param({"prices": {MODEL: FLAT}, "budget_usd": None}, False, id="no budget"),
        pytest.param(
            {"prices": {"other": FLAT}}, False, id="a model with no step that meshloop knows of"
        ),
        pytest.param(
            {"prices": {MODEL: Price(input=0.50, output=2.50, cache_read=0.01)}},
            True,
            id="only the cache read is at the lower rate: warns",
        ),
        pytest.param(
            {"prices": {MODEL: Price(input=0.50, output=2.50, cache_write=0.125)}},
            True,
            id="only the cache write is at the lower rate: warns",
        ),
        pytest.param(
            {"prices": {"other": FLAT, MODEL: FLAT}},
            False,
            id="a shared price list: no call of this agent goes to the model with the step",
        ),
        pytest.param(
            {"prices": {"other": FLAT, MODEL: FLAT}, "provider": FallsBack(MODEL)},
            True,
            id="the model with the step is a fallback: warns",
        ),
        pytest.param(
            {"prices": {"other": FLAT, MODEL: FLAT}, "provider": FallsBack("third")},
            False,
            id="another model is the fallback",
        ),
        pytest.param(
            {"prices": {"other": FLAT, MODEL: FLAT}, "provider": FallsBack()},
            True,
            id="the API picks the fallback, so it can be the one with the step: warns",
        ),
    ],
)
def test_a_budget_over_a_known_step_the_price_leaves_out_warns_before_any_call(
    settings, says, caplog
):
    """The other warning comes with the first reply past the step, when the money is spent."""
    fixed = {"budget_usd": 0.05, "max_output_tokens": 100, "provider": FakeLLM()}
    with caplog.at_level(logging.WARNING, logger="meshloop.agent"):
        for _ in range(2):  # once per model, not once per agent
            Agent(next(iter(settings["prices"])), **(fixed | settings))
    found = [w for w in warnings(caplog) if "more for model" in w]
    assert len(found) == (1 if says else 0), found
    if says:
        assert (
            "tiers=(PriceTier(above_input_tokens=100000, input=0.5, output=2.5, cache_read=0.05, "
            "cache_write=0.625),)" in found[0]
        )
        assert "max_context_tokens=100000" in found[0]


def test_a_missing_cache_write_rate_is_no_news_for_a_model_the_agent_does_not_call(caplog):
    tier = PriceTier(above_input_tokens=STEP, input=0.50, output=2.50)
    prices = {"other": FLAT, MODEL: FLAT.model_copy(update={"tiers": (tier,)})}
    with caplog.at_level(logging.WARNING, logger="meshloop.agent"):
        Agent("other", provider=FakeLLM(), prices=prices, budget_usd=1.0, max_output_tokens=100)
    assert warnings(caplog) == []


@pytest.mark.asyncio
async def test_a_reply_past_the_step_warns_when_only_its_cache_reads_are_priced_low(caplog):
    """149,000 of 150,000 tokens came from the cache, which is $0.05 per million there, not the $0.01 of a short prompt: $0.002015 in the log for a call of $0.007975."""
    spent = usage(150_000, 10, read=149_000)
    low = HAIKU.model_copy(update={"tiers": (ABOVE.model_copy(update={"cache_read": 0.01}),)})
    with caplog.at_level(logging.WARNING, logger="meshloop.agent"):
        for price in (HAIKU, low):
            llm = FakeLLM(reply("ok", usage=spent, model=MODEL))
            async with asyncio.timeout(TIMEOUT_S):
                result = await Agent(MODEL, provider=llm, prices={MODEL: price}).arun("go")
            said = warnings(caplog)
            assert len(said) == (1 if price is low else 0), said
    assert result.cost_usd == pytest.approx(0.002015)  # what prices= says: only a warning
    assert HAIKU.cost(spent) == pytest.approx(0.007975)
    assert "$0.05 for a cache read" in said[0] and "$0.01 for a cache read" in said[0]


def test_a_tier_that_cannot_price_a_cache_write_warns_when_there_is_a_budget(caplog):
    tier = PriceTier(above_input_tokens=STEP, input=0.50, output=2.50)
    price = FLAT.model_copy(update={"tiers": (tier,)})
    with caplog.at_level(logging.WARNING, logger="meshloop.agent"):
        Agent(
            MODEL,
            provider=FakeLLM(),
            prices={MODEL: price},
            budget_usd=1.0,
            max_output_tokens=100,
        )
    found = [w for w in warnings(caplog) if "cache_write" in w]
    assert len(found) == 1 and "above 100,000 tokens" in found[0]


def test_a_tiers_cache_write_rate_is_checked_against_the_lifetime_too(caplog):
    """The 1-hour rate (2x input) with a provider that keeps entries for 5 minutes."""
    llm = FakeLLM()
    llm.cache_ttl = "5m"  # type: ignore[attr-defined]
    price = HAIKU.model_copy(update={"tiers": (ABOVE.model_copy(update={"cache_write": 1.0}),)})
    with caplog.at_level(logging.WARNING, logger="meshloop.agent"):
        Agent(MODEL, provider=llm, prices={MODEL: price})
    found = [w for w in warnings(caplog) if "cache-write rate" in w]
    assert len(found) == 1 and "cache_write=0.625" in found[0]
