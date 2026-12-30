"""The context limit at its edges: room for the reply, a first request nobody has counted, and a
server that says "too long" (CTX-N2, CTX-12, CTX-N1, CTX-1b).

``test_loop_shapes.py`` has the limit's first tests; ``test_compaction_loop.py`` what a run does
instead of stopping there. The servers are ``MockTransport``: nothing uses a network.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
from collections.abc import Awaitable, Callable
from typing import Any, TypeVar

import httpx
import pytest

from meshloop import (
    Agent,
    ConfigError,
    ModelFailed,
    ModelRequested,
    ProviderError,
    StopReason,
    Usage,
    tool,
)
from meshloop.context import Compaction, careful_tokens, estimate_tokens
from meshloop.events import ContextCompacted
from meshloop.prompt import render
from meshloop.providers import CountingProvider, OpenAICompatible
from meshloop.providers._too_long import says_too_long
from meshloop.testing import FakeLLM, call, calls, reply
from meshloop.types import ModelRequest, UserMessage

pytestmark = pytest.mark.asyncio

T = TypeVar("T")

# The same words as in test_loop_shapes.py: one claim, tested in both.
CONTEXT_LIMIT = (
    "a request is sent only when it and the room for its reply fit max_context_tokens: by one "
    "token per byte, by the provider's count, or by a careful estimate that a warning names"
)
ENGLISH = "The quick brown fox jumps. "


async def bounded(awaitable: Awaitable[T], seconds: float = 10.0) -> T:
    async with asyncio.timeout(seconds):
        return await awaitable


class Counting(FakeLLM):
    """A model whose provider can count: ``count`` is its answer, or what it raises."""

    def __init__(self, *script: Any, count: Any) -> None:
        super().__init__(*script)
        self.count = count
        self.asked: list[ModelRequest] = []

    async def count_tokens(self, request: ModelRequest) -> int | None:
        self.asked.append(request)
        if isinstance(self.count, BaseException):
            raise self.count
        return self.count(request) if callable(self.count) else self.count


# ---- room for the reply (CTX-N2) ----------------------------------------------------------------


@pytest.mark.proof(CONTEXT_LIMIT)
async def test_the_limit_holds_the_request_and_its_reply_together():
    """CTX-N2: a model's window holds the request and the reply. The limit counted the request alone, so one that just fitted was sent with room for 8,000 more tokens, and the server refused both together. Now max_output_tokens comes out of the limit: the last request that fits with its reply is sent, and one token more is not."""
    text = "7" * 5_000

    async def run(limit: int) -> Any:
        llm = FakeLLM(reply("done"))
        agent = Agent("fake", provider=llm, max_context_tokens=limit, max_output_tokens=800)
        return await bounded(agent.arun(text)), llm

    request = ModelRequest(model="fake", messages=(UserMessage(content=text),))
    whole = careful_tokens(request) + 800
    fits, _ = await run(whole)
    assert fits.ok
    full, llm = await run(whole - 1)
    assert full.stop_reason is StopReason.CONTEXT_FULL and llm.requests == []
    assert full.error == (
        f"the next request could hold up to {whole:,} tokens, 800 of them for its reply, which "
        f"is over max_context_tokens={whole - 1:,}, so it was not sent"
    )


async def test_a_reply_as_long_as_the_limit_is_a_mistake_in_the_settings():
    """With no room left for a request, every run would end before its first call."""
    with pytest.raises(ConfigError, match="leaves no room for a request"):
        Agent("fake", provider=FakeLLM(), max_context_tokens=4_000, max_output_tokens=4_000)


# ---- a request that only its bytes put over the limit (CTX-12) ----------------------------------


@pytest.mark.proof(CONTEXT_LIMIT)
async def test_a_first_request_of_plain_english_is_not_refused_at_four_times_its_size(caplog):
    """CTX-12: a first request of 200,000 letters is about 45,000 tokens, and one token per byte called it 200,000, so a limit of 100,000 refused it. It is sent now on a careful estimate, and the log says that it is one, with the number, once."""
    llm = FakeLLM(reply("Foxes."))
    agent = Agent("fake", provider=llm, max_context_tokens=100_000)
    with caplog.at_level(logging.WARNING, logger="meshloop.agent"):
        result = await bounded(agent.arun(ENGLISH * 7_400))
    assert result.ok
    (request,) = llm.requests
    estimate = careful_tokens(request)
    assert estimate <= 100_000 < estimate_tokens(request).most
    (warning,) = [r.getMessage() for r in caplog.records]
    assert f"an estimate of {estimate:,} tokens" in warning
    assert "max_context_tokens=100,000" in warning


async def test_a_request_that_surely_fits_goes_out_without_a_warning(caplog):
    llm = FakeLLM(reply("ok"))
    with caplog.at_level(logging.WARNING, logger="meshloop.agent"):
        assert (await bounded(Agent("f", provider=llm, max_context_tokens=9_000).arun("hi"))).ok
    assert not caplog.records


@pytest.mark.proof(CONTEXT_LIMIT)
@pytest.mark.parametrize(
    ("count", "ends"),
    [
        pytest.param(95_000, StopReason.ANSWER, id="it fits, however long its bytes"),
        pytest.param(95_001, StopReason.CONTEXT_FULL, id="one token over, with its reply"),
    ],
)
async def test_the_provider_s_own_count_decides_when_the_bytes_cannot(count, ends, caplog):
    """CTX-12: Claude counts a request for free, before the model runs. Its number is the one that matters, so it decides in both directions: a request that the estimate would refuse is sent, and one that it would send is not. Nothing is guessed, so nothing is warned of."""
    llm = Counting(reply("done"), count=count)
    agent = Agent("fake", provider=llm, max_context_tokens=100_000, max_output_tokens=5_000)
    text = "9z" * 60_000 if ends is StopReason.ANSWER else ENGLISH * 7_000
    with caplog.at_level(logging.WARNING, logger="meshloop.agent"):
        result = await bounded(agent.arun(text))
    assert result.stop_reason is ends
    assert len(llm.asked) == 1 and len(llm.requests) == (ends is StopReason.ANSWER)
    assert llm.asked[0].messages == (UserMessage(content=text),)
    assert not caplog.records
    if ends is StopReason.CONTEXT_FULL:
        assert "up to 100,001 tokens, 5,000 of them for its reply" in (result.error or "")


@pytest.mark.parametrize(
    "count",
    [
        pytest.param(None, id="it cannot say"),
        pytest.param(ProviderError("HTTP 500"), id="it failed"),
        pytest.param(RuntimeError("a bug in the tokenizer"), id="it broke"),
        pytest.param(0, id="nothing holds no tokens"),
        pytest.param("many", id="no number"),
        pytest.param(True, id="not a count"),
    ],
)
async def test_a_provider_that_cannot_count_leaves_the_careful_estimate(count, caplog):
    """The count is a help, never a reason to stop: without a usable one, the estimate decides and the log says so."""
    llm = Counting(reply("done"), count=count)
    agent = Agent("fake", provider=llm, max_context_tokens=100_000)
    with caplog.at_level(logging.WARNING, logger="meshloop.agent"):
        assert (await bounded(agent.arun(ENGLISH * 7_400))).ok
    assert "sent on an estimate" in caplog.records[-1].getMessage()
    dense = Counting(count=count)  # digits: the estimate says that they do not fit
    agent = Agent("fake", provider=dense, max_context_tokens=100_000)
    result = await bounded(agent.arun("7" * 100_000))
    assert result.stop_reason is StopReason.CONTEXT_FULL


async def test_a_cancel_that_comes_while_the_provider_counts_stops_the_run():
    """Counting can take as long as a slow server does. A cancel in that time was read before the count and not after it, so a model call went out that nobody wanted."""
    cancel = asyncio.Event()

    def count(request: ModelRequest) -> int:
        cancel.set()
        return 10

    llm = Counting(reply("never sent"), count=count)
    agent = Agent("fake", provider=llm, max_context_tokens=5_000)
    result = await bounded(agent.arun(ENGLISH * 400, cancel=cancel))
    assert result.stop_reason is StopReason.CANCELLED
    assert len(llm.asked) == 1 and llm.requests == []


async def test_the_provider_is_asked_only_when_the_bytes_leave_a_doubt():
    """A count is a request to the server, so a run far from its limit makes none."""
    llm = Counting(calls(call("look", {})), reply("done"), count=10)

    @tool
    def look() -> str:
        """Look."""
        return "ok"

    agent = Agent("fake", provider=llm, tools=[look], max_context_tokens=50_000)
    assert (await bounded(agent.arun("hi"))).ok and llm.asked == []


@pytest.mark.proof(CONTEXT_LIMIT)
async def test_the_bytes_vouch_for_a_request_up_to_the_limit_and_not_one_token_over_it():
    """The bound itself, at its edge. A request whose bytes are exactly the limit is sent with no question asked; one token over it, the bytes prove nothing any more, and the provider has to say."""
    request = ModelRequest(model="fake", messages=(UserMessage(content="Hello there"),))
    most = estimate_tokens(request).most
    for limit, asked in ((most, 0), (most - 1, 1)):
        llm = Counting(reply("done"), count=10)
        agent = Agent("fake", provider=llm, max_context_tokens=limit)
        assert (await bounded(agent.arun("Hello there"))).ok
        assert len(llm.asked) == asked, limit


async def test_the_reply_s_own_count_takes_over_from_the_estimate():
    """The estimate is used once: the reply says how many tokens the request really held, and the next request starts from that. Text that holds more tokens than the estimate said stops the run at the next step, so an estimate that was low is not repeated."""

    @tool
    def look() -> str:
        """Look."""
        return "ok"

    llm = FakeLLM(calls(call("look", {}), usage=Usage(input_tokens=99_000)), reply("never sent"))
    agent = Agent("fake", provider=llm, tools=[look], max_context_tokens=100_000)
    result = await bounded(agent.arun(ENGLISH * 7_400))
    assert result.stop_reason is StopReason.CONTEXT_FULL and len(llm.requests) == 1


async def test_the_careful_estimate_is_never_under_the_guess_or_over_the_bound():
    """Words count for less than their bytes and for more than a quarter of them; digits, marks, codes and other scripts count one token per byte, as the bound does."""
    for text in (
        ENGLISH,
        "9f3a77b2e0c1",
        "नमस्ते दुनिया",
        '{"id": 17, "ok": true}',
        "aGVsbG8gd29ybGQ=",
    ):
        request = ModelRequest(model="m", messages=(UserMessage(content=text * 400),))
        estimate = estimate_tokens(request)
        assert estimate.typical < careful_tokens(request) <= estimate.most
    dense = ModelRequest(model="m", messages=(UserMessage(content="4 7 1 9 " * 400),))
    assert careful_tokens(dense) > 0.97 * estimate_tokens(dense).most


# ---- how each provider counts --------------------------------------------------------------------


def claude(answer: Callable[[Any], tuple[int, Any]], key: str = "k" * 20) -> Any:
    """The Claude provider in front of a server that gives ``answer``. It needs the ``anthropic``
    extra, so a test that uses it is skipped without; the claims above are tested either way."""
    pytest.importorskip("anthropic")
    httpx2 = pytest.importorskip("httpx2")
    from meshloop.providers import AnthropicProvider

    def server(request: Any) -> Any:
        status, body = answer(request)
        return httpx2.Response(status, json=body)

    return AnthropicProvider(api_key=key, transport=httpx2.MockTransport(server))


async def test_claude_counts_through_the_token_counting_endpoint():
    """The API counts for free and runs no model. What it is sent is the request itself (system, tools, thinking), without the parts the endpoint does not take (max_tokens, metadata)."""
    seen: list[Any] = []

    def server(request: Any) -> tuple[int, Any]:
        seen.append((request.url.path, json.loads(request.content)))
        return 200, {"input_tokens": 1_234}

    provider = claude(server)
    assert isinstance(provider, CountingProvider)
    request = ModelRequest(
        model="claude-opus-5-5",
        messages=(UserMessage(content="hi"),),
        max_output_tokens=50,
        metadata={"user_id": "u1"},
    )
    assert await bounded(provider.count_tokens(request)) == 1_234
    ((path, body),) = seen
    assert path == "/v1/messages/count_tokens"
    assert body["messages"] == [{"role": "user", "content": "hi"}]
    assert body["thinking"] == {"type": "adaptive"}
    assert "max_tokens" not in body and "metadata" not in body and "stream" not in body
    await provider.aclose()


async def test_a_failed_count_raises_a_provider_error_without_the_key():
    key = "sk-ant-api03-" + "q" * 40

    body = {"type": "error", "error": {"type": "x", "message": f"bad key {key}"}}
    provider = claude(lambda request: (401, body), key)
    request = ModelRequest(model="claude-opus-5-5", messages=(UserMessage(content="hi"),))
    with pytest.raises(ProviderError) as failed:
        await bounded(provider.count_tokens(request))
    assert key not in str(failed.value) and failed.value.__cause__ is None
    assert failed.value.__context__ is None
    await provider.aclose()


async def test_an_openai_compatible_server_counts_with_a_function_of_yours():
    """These servers have no common way to count. A function over the model's tokenizer, or one that asks the server, can; without it the provider says that it cannot."""
    request = ModelRequest(model="m", messages=(UserMessage(content="hi"),))

    async def asks(request: ModelRequest) -> int:
        return 8

    url = "http://localhost:1/v1"
    assert await OpenAICompatible(base_url=url).count_tokens(request) is None
    sync = OpenAICompatible(base_url=url, token_counter=lambda r: len(r.messages) + 6)
    assert await sync.count_tokens(request) == 7
    assert await OpenAICompatible(base_url=url, token_counter=asks).count_tokens(request) == 8
    with pytest.raises(ConfigError, match="token_counter"):
        OpenAICompatible(base_url=url, token_counter=8)  # type: ignore[arg-type]


# ---- a server that says "too long" (CTX-N1, CTX-1b) ----------------------------------------------

SAID: dict[str, tuple[int, str]] = {
    "Anthropic": (400, "prompt is too long: 1234567 tokens > 1000000 maximum"),
    "Anthropic, with the reply": (
        400,
        "input length and `max_tokens` exceed context limit: 188240 + 21333 > 200000, decrease "
        "input length or `max_tokens` and try again",
    ),
    "OpenAI": (
        400,
        "This model's maximum context length is 128000 tokens. However, your messages resulted "
        "in 130000 tokens.",
    ),
    "a code alone": (400, '{"error": {"code": "context_length_exceeded"}}'),
    "vLLM": (
        400,
        "This model's maximum context length is 32768 tokens. However, you requested 40000 "
        "tokens (32000 in the messages, 8000 in the completion).",
    ),
    "vLLM, a long prompt": (
        400,
        "The decoder prompt (length 40000) is longer than the maximum model length of 32768.",
    ),
    "Gemini": (
        400,
        "The input token count (1100000) exceeds the maximum number of tokens allowed (1048576).",
    ),
    "Groq": (400, "Please reduce the length of the messages or completion."),
    "llama.cpp": (400, "the request exceeds the available context size, try increasing it"),
    "Bedrock": (400, "Input is too long for requested model."),
    "xAI": (400, "This model's maximum prompt length is 131072 but the request contains 140000"),
    "a body over the server's limit": (413, "Request Entity Too Large"),
}


def openai_that_says(status: int, text: str) -> OpenAICompatible:
    transport = httpx.MockTransport(
        lambda request: httpx.Response(status, json={"error": {"message": text}})
    )
    return OpenAICompatible(base_url="http://localhost:1/v1", transport=transport)


def anthropic_that_says(status: int, text: str) -> Any:
    body = {"type": "error", "error": {"type": "invalid_request_error", "message": text}}
    return claude(lambda request: (status, body))


@pytest.mark.parametrize("make", [openai_that_says, anthropic_that_says])
@pytest.mark.parametrize("server", SAID)
async def test_a_server_that_says_too_long_ends_the_run_context_full(make, server):
    """CTX-N1: a server's "too long" was one more HTTP 400, and the run ended with error, which reads as a broken setup. It is the context limit, found by the server instead of here: the run ends context_full, says what the server said and what to set, and the log keeps the refusal."""
    status, text = SAID[server]
    provider = make(status, text)
    result = await bounded(Agent("claude-opus-5-5", provider=provider).arun("hi"))
    assert result.stop_reason is StopReason.CONTEXT_FULL and result.finished
    assert text[:40] in (result.error or "") or "code" in server
    for setting in ("max_context_tokens", "compaction=", "offload_over_chars"):
        assert setting in (result.error or "")
    (failed,) = [e for e in result.events if isinstance(e, ModelFailed)]
    assert failed.too_long and not failed.retryable and failed.lost_attempts == 0
    await provider.aclose()


@pytest.mark.parametrize("make", [openai_that_says, anthropic_that_says])
@pytest.mark.parametrize(
    ("status", "text"),
    [
        (400, "messages.3: `tool_use` ids were found without `tool_result` blocks"),
        (400, "max_tokens: 90000 > 64000, which is the maximum allowed for this model"),
        (401, "context_length_exceeded"),  # a bad key, whatever else the text holds
        (404, "model not found"),
    ],
)
async def test_any_other_refusal_is_still_an_error(make, status, text):
    provider = make(status, text)
    result = await bounded(Agent("claude-opus-5-5", provider=provider).arun("hi"))
    assert result.stop_reason is StopReason.ERROR
    await provider.aclose()


async def test_too_long_is_read_from_the_whole_answer_and_never_tried_again():
    """A server may put its reason behind a long preamble, which the error message cuts off, and may answer x-should-retry: the same request is too long the second time as well."""
    assert says_too_long(400, "x" * 5_000 + " context_length_exceeded")
    sent = 0

    def server(request: httpx.Request) -> httpx.Response:
        nonlocal sent
        sent += 1
        return httpx.Response(
            400, text="z" * 2_000 + "context_length_exceeded", headers={"x-should-retry": "true"}
        )

    provider = OpenAICompatible(
        base_url="http://localhost:1/v1", transport=httpx.MockTransport(server)
    )
    result = await bounded(Agent("m", provider=provider).arun("hi"))
    assert result.stop_reason is StopReason.CONTEXT_FULL and sent == 1


@tool
def read(page: int) -> str:
    """Read a page."""
    return f"page {page}: " + "some words of text " * 250


async def test_a_free_count_is_asked_for_before_a_summary_is_bought():
    """Digits count one token per byte in the estimate and about a third of that at the provider. With compaction on, the estimate alone bought a summary, at 63% of the limit, from a provider that would have said for free that the request fits. The count decides now, and a summary is bought when it says that there is no room."""

    @tool
    def table(page: int) -> str:
        """Read a table."""
        return f"page {page}: " + "4821 7730, " * 1_500

    def size(request: ModelRequest) -> int:
        return len(render(request)) // 4

    sizes: list[int] = []

    class Tables(Counting):
        async def complete(self, request: ModelRequest) -> Any:
            usage = Usage(input_tokens=size(request), output_tokens=20)
            if request.messages[-1] == UserMessage(content=Compaction().instruction):
                return reply("The tables hold numbers.", usage=usage)
            sizes.append(size(request))
            if len(sizes) > 12:
                return reply("done", usage=usage)
            return calls(call("table", {"page": len(sizes)}, id=f"t{len(sizes)}"), usage=usage)

    llm = Tables(count=size)
    agent = Agent(
        "fake",
        provider=llm,
        tools=[table],
        max_context_tokens=40_000,
        max_output_tokens=500,
        max_turns=50,
        compaction=Compaction(max_summary_tokens=1_000),
    )
    result = await bounded(agent.arun("Read the tables."))
    assert result.ok and llm.asked
    assert len(result.compactions) == 1  # it was two
    before = sizes[result.compactions[0].turn - 2]
    assert before + 4_000 > 0.8 * 39_500 - 2_048 - 1_000  # as full as the trigger says


@pytest.mark.proof(CONTEXT_LIMIT)
async def test_a_summary_call_sent_on_an_estimate_is_warned_of_too(caplog):
    """The call for a summary is a request like any other. When only the estimate says that it fits, the log says so, with its number, before it is sent."""
    warned: list[str] = []

    def summary(request: ModelRequest) -> Any:
        assert request.messages[-1] == UserMessage(content=settings.instruction)
        assert estimate_tokens(request).most + 500 > 13_000
        warned.extend(caplog.messages)
        return reply("Pages were read.")

    # The server reports no counts, so every size is worked out from bytes. Two pages fit by
    # their bytes, and the third is one too many for that.
    settings = Compaction(max_summary_tokens=500, trigger=0.4, keep_turns=0)
    llm = FakeLLM(
        *(calls(call("read", {"page": n}, id=f"c{n}")) for n in (1, 2, 3)), summary, reply("done")
    )
    agent = Agent(
        "fake", provider=llm, tools=[read], max_context_tokens=13_000, compaction=settings
    )
    with caplog.at_level(logging.WARNING, logger="meshloop.agent"):
        assert (await bounded(agent.arun("Read three pages."))).ok
    (warning,) = warned
    assert "the call for a summary is sent on an estimate of" in warning


async def test_a_run_that_compacts_goes_on_after_the_server_said_too_long():
    """The limit was set over the model's real window, so the first refusal is the server's. The old turns fitted before, so a summary of them can still be asked for, and the run goes on with it. The refused request cost nothing and is not sent again."""
    too_long = ProviderError("prompt is too long", status=400, too_long=True)
    llm = FakeLLM(
        *(calls(call("read", {"page": n}, id=f"c{n}")) for n in (1, 2, 3)),
        too_long,
        reply("Page 1 says little."),
        reply("done"),
    )
    agent = Agent(
        "fake",
        provider=llm,
        tools=[read],
        max_context_tokens=1_000_000,
        compaction=Compaction(max_summary_tokens=100),
    )
    result = await bounded(agent.arun("Read three pages."))
    assert result.ok
    (compacted,) = result.compactions
    assert (compacted.turn, compacted.through_turn) == (4, 1)
    assert len(render(llm.requests[-1])) < len(render(llm.requests[3]))
    asked = [e for e in result.events if isinstance(e, ModelRequested)]
    assert len(asked) == 5


async def test_a_run_that_compacts_goes_on_after_a_reply_filled_the_window():
    """Claude stops with model_context_window_exceeded in the middle of a reply. The turn it was in is kept, with its cut-off call answered, and the turns before it are summarized."""
    llm = FakeLLM(
        *(calls(call("read", {"page": n}, id=f"c{n}")) for n in (1, 2)),
        calls(call("read", {"page": 3}, id="c3"), finish_reason="context_window"),
        reply("Page 1 says little."),
        reply("done"),
    )
    agent = Agent(
        "fake",
        provider=llm,
        tools=[read],
        max_context_tokens=1_000_000,
        compaction=Compaction(max_summary_tokens=100),
    )
    result = await bounded(agent.arun("Read three pages."))
    assert result.ok and [c.through_turn for c in result.compactions] == [1]
    at = next(i for i, e in enumerate(result.events) if isinstance(e, ContextCompacted))
    assert isinstance(result.events[at + 1], ModelRequested)


@pytest.mark.parametrize("long", [True, False], ids=["the last result is long", "it is short"])
async def test_reasoning_that_filled_the_window_leaves_one_summary_to_ask_for(long: bool):
    """With signed reasoning a summary must cover every turn, so the call that asks for it holds the whole conversation, which has just been shown not to fit. What can be left out of that call is the middle of the last results, since nothing signed comes after them. When they are short, the run ends."""
    from meshloop.types import ProviderState

    @tool
    def read(page: int) -> str:
        """Read a page."""
        return f"page {page}: " + "some words of text " * (250 if long or page < 3 else 50)

    state = ProviderState(dialect="anthropic-messages", data="{}")
    llm = FakeLLM(
        *(calls(call("read", {"page": n}, id=f"c{n}"), provider_state=state) for n in (1, 2, 3)),
        ProviderError("prompt is too long", status=400, too_long=True),
        *([reply("Three pages say little."), reply("done")] if long else []),
    )
    agent = Agent(
        "fake",
        provider=llm,
        tools=[read],
        max_context_tokens=1_000_000,
        compaction=Compaction(max_summary_tokens=100),
    )
    result = await bounded(agent.arun("Read."))
    if long:
        assert result.answer == "done" and [c.through_turn for c in result.compactions] == [3]
        refused, asked = llm.requests[3], llm.requests[4]
        assert asked.messages[: len(refused.messages) - 1] == refused.messages[:-1]
        assert len(render(asked)) < len(render(refused))
        return
    assert result.stop_reason is StopReason.CONTEXT_FULL and not result.compactions
    assert re.search("refused the next request as too long", result.error or "")
    assert (result.error or "").endswith("which was just shown not to fit")
