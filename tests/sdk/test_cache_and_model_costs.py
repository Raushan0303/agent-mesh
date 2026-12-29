"""What a run says about its prompt cache and about each model's cost: ``cache_hit_rate``, the
warning about a cache that reads nothing (C-1), what broke the prefix and in which call (C-12),
the cost per model after a fallback (C-11), and dated model names in ``prices=`` (COST-N1).
"""

import asyncio
import logging
from typing import Any

import pytest

import meshloop.agent
from meshloop import (
    Agent,
    JsonlJournal,
    MemoryJournal,
    ModelRequested,
    ModelResponded,
    ModelResponse,
    Price,
    ProviderError,
    Tool,
    Usage,
    tool,
)
from meshloop.context import Compaction
from meshloop.prompt import build_request, prefix_break_cause
from meshloop.testing import FakeLLM, call, calls, reply
from meshloop.tools import ToolResult
from meshloop.types import AssistantMessage, ModelCost, ModelRequest, ModelUsage, UserMessage

TIMEOUT_S = 5.0
READS_NOTHING = (
    "calls that repeat a prompt long enough to cache and read none of it back log one warning "
    "per model, with any provider, and none when nothing could have been read"
)


def usage(input: int = 0, output: int = 0, *, read: int = 0, write: int = 0) -> Usage:
    return Usage(
        input_tokens=input, output_tokens=output, cache_read_tokens=read, cache_write_tokens=write
    )


@tool
def lookup(query: str) -> str:
    """Look something up."""
    return f"found {query}"


@pytest.fixture(autouse=True)
def nothing_warned_yet(monkeypatch):
    monkeypatch.setattr(meshloop.agent, "_warned", set())


def said(caplog: pytest.LogCaptureFixture, words: str) -> list[str]:
    records = [r.getMessage() for r in caplog.records if r.name == "meshloop.agent"]
    return [message for message in records if words in message]


async def run(llm: FakeLLM, *, model: str = "m", **settings: Any) -> Any:
    agent = Agent(model, provider=llm, **({"tools": [lookup]} | settings))
    async with asyncio.timeout(TIMEOUT_S):
        return await agent.arun("go")


def conversation(*prompts: Usage, models: tuple[str, ...] = ()) -> list[ModelResponse]:
    """One reply per prompt: each asks for the tool once more, and the last one answers."""
    named = models or ("m",) * len(prompts)
    replies = [
        calls(call("lookup", {"query": str(n)}), usage=spent, model=model)
        for n, (spent, model) in enumerate(zip(prompts, named, strict=True))
    ]
    last = reply("done", usage=prompts[-1], model=named[-1])
    return [*replies[:-1], last]


# ---- the hit rate --------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_the_cache_hit_rate_is_the_share_of_the_prompts_read_from_the_cache():
    result = await run(FakeLLM(*conversation(usage(100, 5), usage(200, 5, read=150))))
    assert result.cache_hit_rate == pytest.approx(150 / 300)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "response",
    [
        pytest.param(reply("hi", usage=Usage()), id="no prompt was counted"),
        pytest.param(
            ModelResponse(message=AssistantMessage(content="hi")), id="the usage is unknown"
        ),
    ],
)
async def test_a_hit_rate_nobody_can_know_is_none(response):
    assert (await run(FakeLLM(response))).cache_hit_rate is None


# ---- a cache that reads nothing ------------------------------------------------------------


class Caches(FakeLLM):
    """A provider that writes the cache entries itself, and says so, as AnthropicProvider does."""

    def __init__(self, *script: Any, ttl: Any = "5m", minimum: Any = 512) -> None:
        super().__init__(*script)
        self.cache_ttl = ttl
        self._minimum = minimum

    def cache_minimum(self, model: str) -> Any:
        return self._minimum


LONG = usage(20_000, 5)
HIT = usage(20_000, 5, read=19_000)


@pytest.mark.asyncio
@pytest.mark.proof(READS_NOTHING)
@pytest.mark.parametrize(
    ("llm", "warns"),
    [
        # The scorecard's case (C-1): six calls under a long prompt, 0 tokens read, not a word.
        pytest.param(FakeLLM(*conversation(*[LONG] * 6)), True, id="any server: six calls"),
        pytest.param(FakeLLM(*conversation(*[LONG] * 4)), True, id="any server: the 3rd miss"),
        pytest.param(FakeLLM(*conversation(*[LONG] * 3)), False, id="any server: 2 may be luck"),
        pytest.param(
            FakeLLM(*conversation(LONG, LONG, LONG, HIT, LONG, LONG)),
            False,
            id="any server: a hit in between",
        ),
        pytest.param(
            FakeLLM(*conversation(*[usage(4_000, 5)] * 6)), False, id="any server: short prompts"
        ),
        pytest.param(Caches(*conversation(LONG, LONG)), True, id="its own entries: the 1st miss"),
        pytest.param(Caches(*conversation(LONG, HIT)), False, id="its own entries: read back"),
        pytest.param(Caches(*conversation(LONG)), False, id="one call has nothing to read"),
        pytest.param(
            Caches(*conversation(usage(500, 5), LONG)), False, id="too short when it was written"
        ),
        pytest.param(
            Caches(*conversation(usage(512, 5), usage(700, 5))), True, id="just long enough"
        ),
        pytest.param(
            Caches(*conversation(*[LONG] * 6), ttl=None), False, id="told to cache nothing"
        ),
        pytest.param(
            Caches(*conversation(usage(4_000, 5), LONG), minimum=None),
            False,
            id="a minimum it does not know: 4,096",
        ),
        pytest.param(
            Caches(*conversation(LONG, LONG, models=("m", "other"))),
            False,
            id="another model has another cache",
        ),
        pytest.param(
            Caches(*conversation(LONG, LONG, models=("m", "m-20261101"))),
            True,
            id="a dated name is the same model",
        ),
    ],
)
async def test_a_cache_that_reads_nothing_back_is_said_aloud(llm, warns, caplog):
    count = llm.remaining
    with caplog.at_level(logging.WARNING, logger="meshloop.agent"):
        result = await run(llm)
    assert result.ok and result.turns == count
    found = said(caplog, "read nothing from the cache")
    assert len(found) == (1 if warns else 0), found


def in_parts(response: ModelResponse, *parts: tuple[str, int]) -> ModelResponse:
    """The reply of a call that ran in parts: each part's model, and the prompt it read."""
    used = tuple(ModelUsage(model=model, usage=usage(size, 5)) for model, size in parts)
    total = sum((part.usage for part in used), Usage())
    return response.model_copy(
        update={"usage": total, "usage_by_model": used, "model": parts[-1][0]}
    )


@pytest.mark.asyncio
@pytest.mark.proof(READS_NOTHING)
@pytest.mark.parametrize(
    ("first", "second", "length"),
    [
        pytest.param(
            [("m", 300), ("other", 300)],
            [("m", 320), ("other", 320)],
            None,
            id="another model wrote both replies: 600 tokens are two short prompts",
        ),
        pytest.param(
            [("m", 20_000), ("other", 20_000)],
            [("other", 20_100)],
            None,
            id="another model had a part in the first",
        ),
        pytest.param(
            [("other", 20_000)],
            [("m", 20_100), ("other", 20_100)],
            None,
            id="another model had a part in the second",
        ),
        pytest.param([("m", 300), ("m", 310)], [("m", 320)], None, id="one model, twice: short"),
        pytest.param(
            [("m", 600), ("m", 610)], [("m", 620), ("m", 630)], "610", id="one model, twice: long"
        ),
    ],
)
async def test_the_parts_of_a_call_are_not_added_up_to_one_long_prompt(
    first, second, length, caplog
):
    """Each model has a cache of its own, and each part of a call reads the prompt again, so the sum of the parts is the length of no prompt."""
    llm = Caches(
        in_parts(calls(call("lookup", {"query": "a"})), *first), in_parts(reply("done"), *second)
    )
    with caplog.at_level(logging.WARNING, logger="meshloop.agent"):
        assert (await run(llm)).ok
    found = said(caplog, "read nothing from the cache")
    assert len(found) == (0 if length is None else 1), found
    if length is not None:
        assert f"again, {length} tokens" in found[0]


@pytest.mark.asyncio
@pytest.mark.proof(READS_NOTHING)
async def test_the_cache_warning_comes_once_per_model_and_says_which_call(caplog):
    with caplog.at_level(logging.WARNING, logger="meshloop.agent"):
        for model in ("a", "a", "b"):
            await run(Caches(*conversation(LONG, LONG, LONG, models=(model,) * 3)), model=model)
    found = said(caplog, "read nothing from the cache")
    assert len(found) == 2
    assert "call 2 of run" in found[0] and "model 'a'" in found[0] and "20,000 tokens" in found[0]
    assert "model 'b'" in found[1]


@pytest.mark.asyncio
@pytest.mark.proof(READS_NOTHING)
async def test_a_call_that_could_not_read_because_its_prefix_changed_gets_the_other_warning(
    caplog,
):
    """A forced tool choice that lets go changes the settings, so the server has to start afresh:
    that miss is no news about the cache."""
    with caplog.at_level(logging.WARNING, logger="meshloop.agent"):
        result = await run(Caches(*conversation(LONG, LONG)), tool_choice="required")
    assert result.prefix_breaks == 1
    assert said(caplog, "read nothing from the cache") == []


# ---- what broke the prefix, and where ------------------------------------------------------

PREFIX = "each request starts with the previous one byte for byte, and each break is counted"
BASE: dict[str, Any] = {
    "model": "m",
    "system": "s",
    "tools": (),
    "messages": [UserMessage(content="go")],
}


@pytest.mark.parametrize(
    ("change", "cause"),
    [
        pytest.param({}, None, id="the same"),
        pytest.param(
            {"messages": [UserMessage(content="go"), AssistantMessage(content="hi")]},
            None,
            id="only longer",
        ),
        pytest.param({"system": "t"}, "system", id="system"),
        pytest.param({"tools": [lookup.schema]}, "tools", id="tools"),
        pytest.param({"tool_choice": "auto"}, "settings", id="settings"),
        pytest.param({"messages": [UserMessage(content="stop")]}, "history", id="history"),
        pytest.param({"messages": []}, "history", id="a message gone"),
        pytest.param(
            {"system": "t", "tool_choice": "auto", "messages": []},
            "system",
            id="several: the first one read",
        ),
    ],
)
def test_the_cause_is_the_first_part_that_changed(change, cause):
    assert prefix_break_cause(build_request(**BASE), build_request(**BASE | change)) == cause


def edits(part: str) -> Any:
    """A provider that changes what the next request will hold, as an SDK under it might."""

    def step(request: ModelRequest) -> ModelResponse:
        if part == "tools":
            request.tools[0].parameters.pop("additionalProperties")
        return calls(call("lookup", {"query": "b"}))

    return step


@pytest.mark.asyncio
@pytest.mark.proof(PREFIX)
async def test_a_run_says_what_broke_its_prefix_and_in_which_call(tmp_path, caplog):
    """Call 2 broke because a forced tool choice let go, which the agent does on purpose: it is counted, with its cause, and no warning. Call 4 broke because the provider edited a tool during call 3. The log keeps both, so another process reads the same."""
    llm = FakeLLM(
        calls(call("lookup", {"query": "a"})),
        calls(call("lookup", {"query": "a2"})),
        edits("tools"),
        reply("done"),
    )
    journal = JsonlJournal(tmp_path)
    agent = Agent("m", provider=llm, tools=[lookup], tool_choice="required", journal=journal)
    with caplog.at_level(logging.WARNING, logger="meshloop.agent"):
        async with asyncio.timeout(TIMEOUT_S):
            result = await agent.arun("go", run_id="r")
            read_back = await Agent("m", provider=FakeLLM(), journal=journal).aget("r")
    assert result.prefix_break_causes == {2: "settings", 4: "tools"}
    assert result.prefix_breaks == 2
    assert read_back is not None and read_back.prefix_break_causes == {2: "settings", 4: "tools"}
    (warning,) = said(caplog, "does not repeat the call before it")
    assert "call 4 of run 'r'" in warning and "the tools changed" in warning


class Reordered(Tool):
    """``lookup`` as a restarted server might write it: its schema's keys in another order."""

    def __init__(self) -> None:
        schema = lookup.schema
        parameters = dict(reversed(list(schema.parameters.items())))
        super().__init__(name=schema.name, description=schema.description, parameters=parameters)

    async def invoke(self, args: Any, ctx: Any) -> str:
        return "found"


@pytest.mark.asyncio
@pytest.mark.proof(PREFIX)
@pytest.mark.parametrize(
    ("change", "cause", "words"),
    [
        pytest.param({"reasoning_effort": "high"}, "settings", "reasoning_effort", id="effort"),
        pytest.param(
            {"tools": [Reordered()]},
            "tools",
            "the order of a schema's keys",
            id="a schema's keys in another order",
        ),
        pytest.param(
            {
                "tools": [Reordered()],
                "output_type": ModelCost,
            },
            None,
            "its fixed part",
            id="an output schema too: it could be either, so it says so",
        ),
    ],
)
async def test_a_resume_that_writes_the_prefix_differently_says_what_changed(
    change, cause, words, caplog
):
    """Only the hash of what the last call sent is in the log. What the fingerprint leaves open is little enough to tell from it: the effort, or how a schema is written."""
    journal = MemoryJournal()
    needs = {"output_type": change["output_type"]} if "output_type" in change else {}
    first = Agent(
        "m",
        provider=FakeLLM(calls(call("lookup", {"query": "a"})), ConnectionResetError("killed")),
        tools=[lookup],
        journal=journal,
        **needs,
    )
    answer = '{"model": "m", "usage": null, "cost_usd": null}'
    later = Agent(
        "m", provider=FakeLLM(reply(answer)), journal=journal, **({"tools": [lookup]} | change)
    )
    with caplog.at_level(logging.WARNING, logger="meshloop.agent"):
        async with asyncio.timeout(TIMEOUT_S):
            with pytest.raises(ConnectionResetError):  # the process died in call 2
                await first.arun("go", run_id="r")
            result = await later.arun(run_id="r")
    assert result.ok and result.prefix_break_causes == {2: cause}
    (warning,) = said(caplog, "does not repeat the call before it")
    assert "call 2 of run 'r'" in warning and words in warning


# ---- what each model cost ------------------------------------------------------------------

CHEAP, DEAR = Price(input=1.0, output=5.0), Price(input=10.0, output=50.0)
PART = usage(1_000, 100)


def fell_back(response: ModelResponse, *models: str, **update: Any) -> ModelResponse:
    parts = tuple(ModelUsage(model=model, usage=PART) for model in models)
    total = sum((part.usage for part in parts), Usage())
    changes = {"usage": total, "usage_by_model": parts, "model": models[-1]} | update
    return response.model_copy(update=changes)


@pytest.mark.asyncio
async def test_the_cost_of_each_model_is_kept_after_a_fallback_reply(tmp_path):
    """C-11: only the sum was stored, so a run whose bill came from a dear stand-in could not be told from one that was dear by itself."""
    llm = FakeLLM(
        fell_back(calls(call("lookup", {"query": "a"})), "cheap", "dear"),
        reply("done", usage=PART, model="cheap"),
    )
    journal = JsonlJournal(tmp_path)
    prices = {"cheap": CHEAP, "dear": DEAR}
    result = await run(llm, model="cheap", prices=prices, journal=journal)
    first, second = (e for e in result.events if isinstance(e, ModelResponded))
    assert first.cost_by_model == (
        ModelCost(model="cheap", usage=PART, cost_usd=CHEAP.cost(PART)),
        ModelCost(model="dear", usage=PART, cost_usd=DEAR.cost(PART)),
    )
    assert second.cost_by_model == ()  # one model served it: ``model`` and ``cost_usd`` say so
    read_back = await Agent("cheap", provider=FakeLLM(), journal=journal).aget(result.run_id)
    assert read_back is not None
    assert read_back.cost_by_model == (
        ModelCost(model="cheap", usage=PART + PART, cost_usd=2 * CHEAP.cost(PART)),
        ModelCost(model="dear", usage=PART, cost_usd=DEAR.cost(PART)),
    )
    assert sum(part.cost_usd or 0 for part in read_back.cost_by_model) == pytest.approx(
        result.cost_usd
    )


@pytest.mark.asyncio
async def test_a_model_without_a_price_is_the_only_one_whose_cost_is_unknown(caplog):
    llm = FakeLLM(fell_back(reply("done"), "cheap", "new"))
    with caplog.at_level(logging.WARNING, logger="meshloop.agent"):
        result = await run(llm, model="cheap", prices={"cheap": CHEAP})
    assert result.cost_usd is None  # never the sum of what happens to be known
    assert [(p.model, p.cost_usd) for p in result.cost_by_model] == [
        ("cheap", CHEAP.cost(PART)),
        ("new", None),
    ]
    assert len(said(caplog, "'new' served part of a call")) == 1


@pytest.mark.asyncio
async def test_an_attempt_lost_in_an_answered_call_is_in_the_cost_and_in_no_models_part():
    """What the docstring of ``cost_by_model`` says: the parts are the replies' costs."""
    answered = reply("done", usage=PART, model="m").model_copy(update={"lost_attempts": 1})
    result = await run(FakeLLM(answered), prices={"m": DEAR}, max_output_tokens=100)
    (part,) = result.cost_by_model
    (reserved,) = [e.reserved_usd for e in result.events if isinstance(e, ModelRequested)]
    assert part.cost_usd == DEAR.cost(PART)
    assert result.cost_usd == pytest.approx(part.cost_usd + reserved)


@pytest.mark.asyncio
@pytest.mark.parametrize("usable", [True, False])
async def test_a_summary_is_in_its_models_part_and_a_tool_in_none(usable: bool):
    """Three summaries of $0.0222 were in the run's cost and in no model's part, while the docstring said that the parts add up. A summary call is a model call, also when its reply cannot be used; what a tool spent is no model's (COST-N5)."""

    @tool
    def look() -> ToolResult:
        """Look."""
        return ToolResult("found " * 2_000, cost_usd=0.5)

    summary = reply("They looked." if usable else "", cost_usd=0.02, model="m")
    result = await run(
        FakeLLM(
            calls(call("look"), cost_usd=0.01, model="m"),
            summary,
            reply("done", cost_usd=0.01, model="m"),
        ),
        tools=[look],
        prices={"m": DEAR},
        max_context_tokens=100_000,
        compaction=Compaction(trigger=1e-6, keep_turns=0, max_summary_tokens=100),
    )
    assert result.ok and bool(result.compactions) is usable
    (part,) = result.cost_by_model
    assert part.cost_usd == pytest.approx(0.01 + 0.02 + 0.01)
    assert result.cost_usd == pytest.approx(part.cost_usd + 0.5)


@pytest.mark.asyncio
async def test_a_cost_the_provider_reported_is_not_split_by_guess():
    llm = FakeLLM(fell_back(reply("done"), "cheap", "dear", cost_usd=0.5))
    result = await run(llm, model="cheap", prices={"cheap": CHEAP, "dear": DEAR})
    assert result.cost_usd == 0.5
    assert [(p.model, p.usage, p.cost_usd) for p in result.cost_by_model] == [
        ("cheap", PART, None),
        ("dear", PART, None),
    ]


# ---- a dated name is the same model (COST-N1) ----------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("part", "prices", "expected"),
    [
        pytest.param("claude-haiku-5-5-20261101", {"claude-haiku-5-5": CHEAP}, CHEAP, id="dated"),
        pytest.param(
            "us.anthropic.claude-haiku-5-5-20261101-v1:0",
            {"claude-haiku-5-5": CHEAP},
            CHEAP,
            id="Bedrock's name for it",
        ),
        pytest.param(
            "claude-opus-4-8-20261101",
            {"claude-haiku-5-5": CHEAP, "claude-opus-4-8": DEAR},
            DEAR,
            id="a fallback model, dated",
        ),
        pytest.param(
            "claude-opus-4-8",
            {"claude-opus-4-8-20261101": DEAR},
            DEAR,
            id="the price has the date",
        ),
        pytest.param(
            "claude-haiku-5-5-20261101",
            {"claude-haiku-5-5": CHEAP, "claude-haiku-5-5-20261101": DEAR},
            DEAR,
            id="its own name comes first",
        ),
        pytest.param(
            "claude-opus-4-8",
            {"claude-opus-4-8-20260901": CHEAP, "claude-opus-4-8-20261101": DEAR},
            None,
            id="two prices that fit and differ: unknown",
        ),
        pytest.param(
            "claude-opus-4-8", {"claude-opus-4": DEAR}, None, id="another version: unknown"
        ),
    ],
)
async def test_a_part_under_a_dated_name_is_priced_as_that_model(part, prices, expected):
    llm = FakeLLM(fell_back(reply("ok"), part))
    result = await run(llm, model="claude-haiku-5-5", prices=prices)
    assert result.cost_usd == (None if expected is None else pytest.approx(expected.cost(PART)))


@pytest.mark.asyncio
async def test_a_dated_part_does_not_end_a_run_with_a_budget():
    """The scorecard's case: the cost was unknown, so a run with a budget ended in ``error`` after a reply that was paid for."""
    llm = FakeLLM(
        fell_back(calls(call("lookup", {"query": "a"})), "claude-haiku-5-5-20261101"),
        reply("done", usage=PART),
    )
    result = await run(
        llm,
        model="claude-haiku-5-5",
        prices={"claude-haiku-5-5": CHEAP},
        budget_usd=1.0,
        max_output_tokens=500,
    )
    assert result.ok and result.cost_usd == pytest.approx(2 * CHEAP.cost(PART))


@pytest.mark.asyncio
async def test_a_dated_answer_from_a_router_gets_its_own_models_price(caplog):
    """The same name outside ``usage_by_model``: Opus answered for Haiku under a dated name, and was priced as Haiku although Opus had a price."""
    llm = FakeLLM(reply("ok", usage=PART, model="claude-opus-5-5-20261101"))
    with caplog.at_level(logging.WARNING, logger="meshloop.agent"):
        result = await run(
            llm,
            model="claude-haiku-5-5",
            prices={"claude-haiku-5-5": CHEAP, "claude-opus-5-5": DEAR},
        )
    assert result.cost_usd == pytest.approx(DEAR.cost(PART))
    assert said(caplog, "answered a call sent to") == []


@pytest.mark.asyncio
@pytest.mark.parametrize("in_part", [False, True], ids=["a whole reply", "a part of one"])
async def test_two_prices_for_the_model_that_answered_leave_the_cost_unknown(in_part, caplog):
    """Its own prices differ, so nobody knows which holds. Charging the sent model's price instead logged $0.0105 for a reply that cost $1.05 at the lower of the two."""
    answered = "dear-20261101"
    spent = reply("ok", usage=PART, model=answered)
    llm = FakeLLM(fell_back(spent, answered) if in_part else spent)
    prices = {"cheap": CHEAP, "x/dear": DEAR, "y/dear": Price(input=20.0, output=100.0)}
    with caplog.at_level(logging.WARNING, logger="meshloop.agent"):
        result = await run(llm, model="cheap", prices=prices)
    assert result.ok and result.cost_usd is None
    (warning,) = said(caplog, repr(answered))
    assert "several prices for it that differ ('x/dear', 'y/dear')" in warning


@pytest.mark.asyncio
async def test_two_names_with_one_price_for_the_model_that_answered_are_no_riddle():
    llm = FakeLLM(reply("ok", usage=PART, model="dear-20261101"))
    result = await run(llm, model="cheap", prices={"cheap": CHEAP, "x/dear": DEAR, "y/dear": DEAR})
    assert result.cost_usd == pytest.approx(DEAR.cost(PART))


@pytest.mark.asyncio
@pytest.mark.proof(
    "spend stays within the budget plus the last call's worst case, crashes included"
)
@pytest.mark.parametrize(
    "own",
    [
        ["claude-haiku-5-5"],
        ["claude-haiku-5-5-20261101"],
        ["claude-haiku-5-5", "claude-haiku-5-5-20261101"],
        ["us.anthropic.claude-haiku-5-5-20261101-v1:0"],
    ],
    ids=["its name", "a dated name", "both", "Bedrock's name"],
)
async def test_the_agents_own_price_never_stands_in_for_an_unknown_fallback(own, caplog):
    """With ``fallbacks="default"`` the API picks the model. The agent's own price under a dated name was taken for that model's, so a lost call that may have run on Opus was charged as two calls to Haiku, and nothing was said."""
    llm = FakeLLM(ProviderError("read timeout", retryable=True, lost_attempts=1))
    llm.fallbacks = "default"  # type: ignore[attr-defined]
    with caplog.at_level(logging.WARNING, logger="meshloop.agent"):
        result = await run(
            llm,
            model="claude-haiku-5-5",
            prices=dict.fromkeys(own, CHEAP),
            budget_usd=1.0,
            max_output_tokens=1000,
            max_context_tokens=100_000,
        )
    assert [e.reserved_usd for e in result.events if isinstance(e, ModelRequested)] == [None]
    assert result.cost_usd is None
    assert len(said(caplog, "may run a fallback model")) == 1
