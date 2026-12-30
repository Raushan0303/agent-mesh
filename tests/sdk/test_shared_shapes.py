"""The shapes that several modules share, and what the fold makes of them (ADR 0007).

docs/adr/0007-shared-shapes-for-the-fix-round.md fixes these shapes before the fixes that
use them are written in parallel. These tests pin each one down, so that a fix cannot
quietly change a shape another fix relies on:

* The new events (model_requested, model_failed, cancel_requested) and new fields, exactly
  as they are stored. Logs are read strictly: a value of the wrong JSON type is refused.
* The money rules of the fold: a model call's reservation counts as spent until its reply
  replaces it, a request that never got a reply stays counted, and each attempt a provider
  lost counts at the call's reservation. Unknown stays unknown, never $0.
* A reply without token counts is never priced as free.
* The request settings (OpenAI wire names), which of them are part of the fingerprint, and
  the limits a run keeps in its run_started.
* The streaming protocol, the in-process record of tool calls that outlived their deadline,
  OutcomeUnknown, and what the package exports.

Async tests are marked one by one (pytest-asyncio strict mode): most tests here are sync.
"""

from __future__ import annotations

import asyncio
import json
import threading

import pytest
from pydantic import ValidationError

import meshloop
from meshloop import (
    Agent,
    AssistantMessage,
    CancelRequested,
    LogError,
    ModelFailed,
    ModelRequest,
    ModelRequested,
    ModelResponded,
    ModelResponse,
    ModelUsage,
    NamedToolChoice,
    OutcomeUnknown,
    Price,
    Provider,
    ProviderError,
    ProviderState,
    ReasoningDelta,
    Record,
    ResponseFormat,
    RunFinished,
    RunLimits,
    RunStarted,
    StopReason,
    StorageError,
    StreamingProvider,
    TextDelta,
    ToolCall,
    ToolCallDelta,
    ToolContext,
    ToolFailure,
    ToolFinished,
    ToolStarted,
    Usage,
    tool,
)
from meshloop import tools as tools_module
from meshloop.events import dump_record, load_record
from meshloop.prompt import build_request, fingerprint
from meshloop.providers import OpenAICompatible, resolve
from meshloop.state import RunState
from meshloop.testing import FakeLLM, call, calls, reply
from meshloop.tools import InFlight, Toolbox, ToolOutcome, in_flight

TIMEOUT_S = 5.0
CHECK = ToolCall(id="c1", name="check", arguments="{}")


def started(**fields: object) -> RunStarted:
    return RunStarted(run_id="r", input="go", model="m", fingerprint="f", **fields)


def requested(turn: int = 1, reserved: float | None = 0.01, attempt: str = "a1") -> ModelRequested:
    return ModelRequested(turn=turn, reserved_usd=reserved, attempt_id=attempt)


def responded(
    turn: int = 1,
    *,
    cost: float | None = 0.002,
    usage: Usage | None = None,
    lost: int = 0,
    calls_: tuple[ToolCall, ...] = (),
) -> ModelResponded:
    return ModelResponded(
        turn=turn,
        message=AssistantMessage(content="ok", tool_calls=calls_),
        usage=usage if usage is not None else Usage(input_tokens=10, output_tokens=2),
        cost_usd=cost,
        finish_reason="stop",
        model="m",
        latency_ms=1.0,
        prefix_hash="h",
        cache_safe=True,
        lost_attempts=lost,
    )


def failed(turn: int = 1, *, retryable: bool = True, lost: int = 0) -> ModelFailed:
    return ModelFailed(
        turn=turn, error="HTTP 503: overloaded", status=503, retryable=retryable, lost_attempts=lost
    )


def fold(*events: object) -> RunState:
    return RunState.from_events([started(), *events])  # type: ignore[list-item]


# ---- The new events, as stored ------------------------------------------------------------


def test_the_new_events_are_stored_in_exactly_this_shape():
    """The on-disk form of each new event. Changing one after release needs schema v2."""
    shapes = {
        requested(turn=2, reserved=0.0215, attempt="ab12"): {
            "type": "model_requested",
            "turn": 2,
            "reserved_usd": 0.0215,
            "attempt_id": "ab12",
        },
        failed(turn=2, lost=1): {
            "type": "model_failed",
            "turn": 2,
            "error": "HTTP 503: overloaded",
            "status": 503,
            "retryable": True,
            "lost_attempts": 1,
        },
        CancelRequested(): {"type": "cancel_requested"},
    }
    for event, shape in shapes.items():
        line = dump_record(Record(seq=3, at=None, event=event))  # type: ignore[arg-type]
        assert json.loads(line) == {"v": 1, "seq": 3, "at": None, "event": shape}
        assert load_record(line).event == event


def test_new_fields_on_old_events_have_defaults_so_older_v1_logs_still_load():
    """golden-v1.jsonl has none of these fields; each default keeps the old meaning."""
    run = RunStarted(run_id="r", input="go", model="m", fingerprint="f")
    assert run.limits == RunLimits(max_turns=None, budget_usd=None, loop_limit=None)
    start = ToolStarted(turn=1, call_id="c1", name="send", idempotency_key="k")
    assert start.attempt_id == ""
    assert responded().lost_attempts == 0
    message = AssistantMessage(content="hi")
    assert message.refusal is None and message.provider_state is None
    assert json.loads(message.model_dump_json()) == {
        "role": "assistant",
        "content": "hi",
        "tool_calls": [],
        "refusal": None,
        "provider_state": None,
    }


def test_a_model_request_must_say_its_reservation_and_carry_a_random_attempt_id():
    """No default: the writer must decide the worst case (None is a decision), and an
    empty attempt id would let two drivers write the same record."""
    with pytest.raises(ValidationError):
        ModelRequested(turn=1, attempt_id="a1")  # type: ignore[call-arg]
    with pytest.raises(ValidationError):
        ModelRequested(turn=1, reserved_usd=0.01, attempt_id="")
    with pytest.raises(ValidationError):
        ModelRequested(turn=1, reserved_usd=float("inf"), attempt_id="a1")
    with pytest.raises(ValidationError):
        ModelRequested(turn=1, reserved_usd=-0.01, attempt_id="a1")


@pytest.mark.parametrize(
    ("event", "field", "coerced"),
    [
        (ToolFinished(turn=1, call_id="c1", name="read", output="x"), "reported", "true"),
        (ToolFinished(turn=1, call_id="c1", name="read", output="x"), "turn", "1"),
        (requested(), "turn", "1"),
        (requested(), "reserved_usd", "0.01"),
        (failed(), "retryable", 1),
        (responded(), "cache_safe", "yes"),
        (responded(), "lost_attempts", 1.0),
    ],
)
def test_a_stored_value_of_the_wrong_json_type_is_refused_not_converted(event, field, coerced):
    """'records are read strictly; a reader never guesses'. Before, "approved": "yes" read
    as True, so an edited or foreign log could approve a call."""
    raw = json.loads(dump_record(Record(seq=0, event=event)))
    raw["event"][field] = coerced
    with pytest.raises(LogError, match="does not match schema version 1"):
        load_record(json.dumps(raw))


def test_strict_reading_still_takes_what_json_cannot_say_otherwise():
    """JSON has no tuples and writes 3.0 as 3 in some encoders: arrays read as tuples and
    integers as floats, because neither changes meaning."""
    line = json.dumps(
        {
            "v": 1,
            "seq": 0,
            "at": 1798070400,
            "event": {
                "type": "model_requested",
                "turn": 1,
                "reserved_usd": 0,
                "attempt_id": "a1",
            },
        }
    )
    record = load_record(line)
    assert record.at == 1798070400.0
    assert record.event == requested(reserved=0.0)


def test_a_line_json_cannot_read_is_a_log_error_not_a_raw_value_error():
    """A count of 5,000 digits passes pydantic's writer but not json.loads."""
    line = '{"v": 1, "seq": 0, "event": {"type": "run_finished", "stop_reason": ' + "9" * 5000
    with pytest.raises(LogError, match="not JSON"):
        load_record(line + "}}")


# ---- The fold: money ----------------------------------------------------------------------


def test_a_reply_with_no_request_before_it_is_still_read_as_before():
    """Logs written before model_requested existed have replies only."""
    state = fold(responded(cost=0.002))
    assert state.cost_usd == pytest.approx(0.002) and state.cost_known
    assert state.reserved_usd == 0 and state.pending_request is None


def test_a_request_counts_as_spent_until_its_reply_replaces_it():
    """In flight (or cut off by a crash), the call costs its reservation; the reply's real
    cost then replaces it, never adds to it."""
    state = fold(requested(reserved=0.01))
    assert state.cost_usd == pytest.approx(0.01) and state.cost_known
    assert state.reserved_usd == pytest.approx(0.01)
    assert state.pending_request == requested(reserved=0.01)
    state.apply(responded(cost=0.002))
    assert state.cost_usd == pytest.approx(0.002) and state.reserved_usd == 0
    assert state.pending_request is None and state.unanswered_requests == 0


def test_a_request_that_never_got_a_reply_stays_counted_when_the_call_is_sent_again():
    """A crash between sending and storing the reply: the resumed run sends the call again,
    and the lost call is still counted at its reservation."""
    state = fold(requested(reserved=0.01), requested(reserved=0.01, attempt="a2"))
    assert state.cost_usd == pytest.approx(0.02)
    assert state.unanswered_requests == 2
    state.apply(responded(cost=0.002))
    assert state.cost_usd == pytest.approx(0.012)
    assert state.unanswered_requests == 0


def test_every_attempt_a_provider_lost_counts_at_the_reservation():
    """Two attempts timed out after sending, the third answered: up to three generations
    were billed."""
    state = fold(requested(reserved=0.01), responded(cost=0.002, lost=2))
    assert state.cost_usd == pytest.approx(0.022)
    assert state.reserved_usd == pytest.approx(0.02)


def test_a_failure_closes_its_request_and_charges_only_the_attempts_that_may_have_been_billed():
    """An overloaded server refused the request: nothing was billed. A timeout after
    sending may have been."""
    refused = fold(requested(reserved=0.01), failed(lost=0))
    assert refused.cost_usd == 0 and refused.cost_known
    assert refused.pending_request is None
    assert refused.model_failure == failed(lost=0)
    timed_out = fold(requested(reserved=0.01), failed(lost=3))
    assert timed_out.cost_usd == pytest.approx(0.03)


def test_the_breaker_counts_every_request_for_the_turn_until_a_reply():
    """Failures and crashes alike: each model_requested for the turn adds one."""
    state = fold(requested(), failed(), requested(attempt="a2"))
    assert state.unanswered_requests == 2
    assert state.model_failure is None  # a new request clears the last failure
    state.apply(requested(attempt="a3"))  # the second request was lost to a crash
    assert state.unanswered_requests == 3
    state.apply(responded())
    assert state.unanswered_requests == 0 and state.model_failure is None


def test_a_reservation_that_cannot_be_bounded_makes_the_cost_unknown_only_while_unanswered():
    """No price or no max_output_tokens: the in-flight call's worst case is unknown. Its
    reply makes the cost known again; a lost one keeps it unknown for good."""
    state = fold(requested(reserved=None))
    assert not state.cost_known
    state.apply(responded(cost=0.002))
    assert state.cost_known and state.cost_usd == pytest.approx(0.002)

    lost = fold(requested(reserved=None), requested(reserved=0.01, attempt="a2"))
    assert not lost.cost_known
    lost.apply(responded(cost=0.002))
    assert not lost.cost_known


def test_lost_attempts_without_a_reservation_are_unknown_never_free():
    state = fold(responded(cost=0.002, lost=1))  # a reply with no request before it
    assert not state.cost_known
    unbounded = fold(requested(reserved=None), failed(lost=1))
    assert not unbounded.cost_known


def test_a_reply_without_token_counts_makes_the_usage_unknown():
    state = fold(responded(usage=Usage(input_tokens=10, output_tokens=2)))
    state.apply(
        responded(turn=2).model_copy(update={"usage": None})  # the provider sent no usage
    )
    assert not state.usage_known
    assert state.usage == Usage(input_tokens=10, output_tokens=2)  # the part that is known


def test_a_cancel_request_is_remembered():
    assert fold(CancelRequested()).cancel_requested
    assert not fold().cancel_requested


@pytest.mark.parametrize(
    ("events", "message"),
    [
        ((requested(turn=2),), "model request for turn 2, expected turn 1"),
        ((failed(),), "model_failed for turn 1, which has no model request open"),
        ((requested(), failed(turn=2)), "model_failed for turn 2"),
        ((requested(), failed(), failed()), "model_failed for turn 1"),
        (
            (responded(calls_=(CHECK,)), requested(turn=2)),
            "model request for turn 2 while tool calls of turn 1 have no result",
        ),
    ],
)
def test_the_fold_refuses_model_events_that_cannot_follow_the_log(events, message):
    with pytest.raises(LogError, match=message):
        fold(*events)


def test_a_finished_run_takes_no_model_events():
    with pytest.raises(LogError, match="model_requested after run_finished"):
        fold(responded(), RunFinished(stop_reason=StopReason.ANSWER, answer="ok"), requested(2))


# ---- Limits -------------------------------------------------------------------------------


def test_a_resume_runs_under_the_stricter_of_the_logged_and_the_current_limits():
    logged = RunLimits(max_turns=10, budget_usd=0.05, loop_limit=None)
    current = RunLimits(max_turns=20, budget_usd=None, loop_limit=3)
    assert logged.stricter(current) == RunLimits(max_turns=10, budget_usd=0.05, loop_limit=3)
    assert current.stricter(logged) == logged.stricter(current)
    assert RunLimits().stricter(current) == current  # an old log recorded no limits


@pytest.mark.parametrize(
    "fields",
    [{"max_turns": 0}, {"budget_usd": 0.0}, {"budget_usd": float("nan")}, {"loop_limit": 0}],
)
def test_limits_that_no_agent_accepts_are_refused(fields):
    with pytest.raises(ValidationError):
        RunLimits(**fields)


# ---- Prices, responses and provider errors ------------------------------------------------


def test_the_reservation_prices_every_input_token_at_the_dearer_of_input_and_cache_write():
    """A cache write can cost more than a fresh token (1.25x on Claude), so the ceiling
    assumes the worst for each input token."""
    opus = Price(input=4.0, output=20.0, cache_read=0.20, cache_write=5.0)
    assert opus.ceiling(1_000_000, 0) == pytest.approx(5.0)
    assert opus.ceiling(0, 1_000_000) == pytest.approx(20.0)
    assert Price(input=1.0, output=2.0).ceiling(1000, 500) == pytest.approx(0.002)
    with pytest.raises(ValueError):
        opus.ceiling(-1, 0)


def test_a_response_without_usage_says_so_instead_of_reporting_zeros():
    response = ModelResponse(message=AssistantMessage(content="hi"))
    assert response.usage is None and response.lost_attempts == 0
    assert response.usage_by_model == ()


def test_usage_by_model_must_add_up_to_the_usage():
    part = Usage(input_tokens=100, output_tokens=10)
    parts = (ModelUsage(model="a", usage=part), ModelUsage(model="b", usage=part))
    ModelResponse(message=AssistantMessage(content="hi"), usage=part + part, usage_by_model=parts)
    with pytest.raises(ValidationError, match="sum of usage_by_model"):
        ModelResponse(message=AssistantMessage(content="hi"), usage=part, usage_by_model=parts)


def test_provider_errors_count_lost_attempts():
    assert ProviderError("x").lost_attempts == 0
    assert ProviderError("x", status=504, retryable=True, lost_attempts=2).lost_attempts == 2
    with pytest.raises(ValueError):
        ProviderError("x", lost_attempts=-1)


def test_a_storage_failure_is_a_log_error_a_caller_can_tell_apart():
    assert issubclass(StorageError, LogError)
    assert not issubclass(LogError, StorageError)


# ---- The agent never prices a reply without token counts ----------------------------------

PRICES = {"m": Price(input=1.0, output=2.0), "fallback": Price(input=10.0, output=20.0)}


@pytest.mark.asyncio
async def test_a_reply_without_usage_is_never_priced_as_free():
    """PROV-2: with a budget, an unknown cost stops the run instead of letting it spend."""
    no_usage = ModelResponse(message=AssistantMessage(content="hi"), finish_reason="stop")
    agent = Agent("m", provider=FakeLLM(no_usage), prices=PRICES)
    result = await agent.arun("go")
    assert result.ok and result.usage is None and result.cost_usd is None


@pytest.mark.asyncio
async def test_a_reported_cost_still_counts_when_the_tokens_are_unknown():
    reported = ModelResponse(message=AssistantMessage(content="hi"), cost_usd=0.003)
    result = await Agent("m", provider=FakeLLM(reported), prices=PRICES).arun("go")
    assert result.cost_usd == pytest.approx(0.003) and result.usage is None


@pytest.mark.asyncio
async def test_a_call_served_by_two_models_is_priced_at_each_ones_price():
    """A server-side fallback: the declined attempt and the rescue bill at their own rates."""
    part = Usage(input_tokens=1_000, output_tokens=100)
    served = ModelResponse(
        message=AssistantMessage(content="hi"),
        usage=part + part,
        usage_by_model=(
            ModelUsage(model="m", usage=part),
            ModelUsage(model="fallback", usage=part),
        ),
        model="fallback",
    )
    result = await Agent("m", provider=FakeLLM(served), prices=PRICES).arun("go")
    expected = (1_000 * 1.0 + 100 * 2.0 + 1_000 * 10.0 + 100 * 20.0) / 1_000_000
    assert result.cost_usd == pytest.approx(expected)

    unpriced = served.model_copy(
        update={
            "usage_by_model": (ModelUsage(model="m", usage=part), ModelUsage(model="x", usage=part))
        }
    )
    result = await Agent("m", provider=FakeLLM(unpriced), prices=PRICES).arun("go")
    assert result.cost_usd is None  # one part has no price, so the call's cost is unknown


@pytest.mark.asyncio
async def test_provider_state_and_refusal_reach_the_log_and_the_next_request_unchanged():
    """PROV-21: state a provider needs back is stored with the message, and every later
    request repeats it exactly."""
    state = ProviderState(dialect="openai-chat", data='{"reasoning_content":"I should check."}')
    first = calls(call("check", id="c1")).model_copy(
        update={"message": AssistantMessage(tool_calls=(CHECK,), provider_state=state)}
    )
    llm = FakeLLM(first, reply("done"))

    @tool
    def check() -> str:
        """Check."""
        return "fine"

    result = await Agent("m", provider=llm, tools=[check]).arun("go")
    assert result.ok
    stored = result.steps[0]
    assert isinstance(stored, ModelResponded) and stored.message.provider_state == state
    assert llm.requests[1].messages[1] == AssistantMessage(
        tool_calls=(CHECK,), provider_state=state
    )


# ---- Requests and the fingerprint ---------------------------------------------------------


def test_request_settings_default_to_sending_nothing():
    request = ModelRequest(model="m", messages=())
    assert request.tool_choice is None and request.parallel_tool_calls is None
    assert request.response_format is None and request.reasoning_effort is None
    assert request.metadata == {}


def test_request_settings_take_the_openai_values():
    schema = {"type": "object", "properties": {"x": {"type": "integer"}}, "required": ["x"]}
    request = build_request(
        model="m",
        system="s",
        tools=(),
        messages=(),
        tool_choice={"name": "lookup"},  # type: ignore[arg-type]
        parallel_tool_calls=False,
        response_format=ResponseFormat(name="Point", json_schema=schema),
        reasoning_effort="xhigh",
        metadata={"product": "distribution-os"},
    )
    assert request.tool_choice == NamedToolChoice(name="lookup")
    assert request.response_format is not None and request.response_format.strict
    assert request.reasoning_effort == "xhigh"
    assert request.metadata == {"product": "distribution-os"}
    for choice in ("auto", "none", "required"):
        assert ModelRequest(model="m", messages=(), tool_choice=choice).tool_choice == choice
    with pytest.raises(ValidationError):
        ModelRequest(model="m", messages=(), tool_choice="any")  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        ModelRequest(model="m", messages=(), reasoning_effort="hgih")  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        ResponseFormat(name="has spaces", json_schema=schema)


def test_settings_left_unset_keep_the_fingerprint_as_it_was():
    """Runs started before these settings existed still resume."""
    base = {"model": "m", "system": "s", "tools": ()}
    before = fingerprint(**base)  # type: ignore[arg-type]
    unset = {"tool_choice": None, "parallel_tool_calls": None, "response_format": None}
    assert fingerprint(**base, request=unset) == before  # type: ignore[arg-type]
    forced = fingerprint(**base, request={"tool_choice": "required"})  # type: ignore[arg-type]
    assert forced != before
    schema = ResponseFormat(name="Point", json_schema={"type": "object"})
    as_model = fingerprint(**base, request={"response_format": schema})  # type: ignore[arg-type]
    as_json = {"response_format": schema.model_dump(mode="json")}
    assert as_model == fingerprint(**base, request=as_json) != before  # type: ignore[arg-type]


def test_resolve_passes_provider_options_on():
    """PROV-23: a preset with options, without building the provider by hand."""
    provider, wire = resolve("ollama/llama3", read_timeout_s=600.0, max_retries=4)
    assert isinstance(provider, OpenAICompatible) and wire == "llama3"
    assert provider.max_retries == 4
    local, _ = resolve("gpt-5", base_url="http://localhost:8070/v1", max_retries=0)
    assert isinstance(local, OpenAICompatible) and local.max_retries == 0
    with pytest.raises(TypeError):
        resolve("ollama/llama3", read_timeout=600.0)  # a misspelt option is not dropped


# ---- Streaming ----------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_a_streaming_provider_yields_deltas_then_the_full_response():
    llm = FakeLLM(calls(call("check", {"a": 1}, id="c1"), text="Let me check that."))
    assert isinstance(llm, StreamingProvider) and isinstance(llm, Provider)
    items = [item async for item in llm.stream(ModelRequest(model="m", messages=()))]
    *deltas, last = items
    assert isinstance(last, ModelResponse)
    assert "".join(d.text for d in deltas if isinstance(d, TextDelta)) == "Let me check that."
    assert [d for d in deltas if isinstance(d, ToolCallDelta)] == [
        ToolCallDelta(index=0, id="c1", name="check", arguments='{"a": 1}')
    ]
    assert ReasoningDelta(text="thinking").type == "reasoning"


@pytest.mark.asyncio
async def test_a_stream_that_fails_raises_before_it_yields_anything():
    llm = FakeLLM(ProviderError("HTTP 503", status=503, retryable=True))
    stream = llm.stream(ModelRequest(model="m", messages=()))
    with pytest.raises(ProviderError):
        await anext(stream)


# ---- Tool calls that outlived their deadline ----------------------------------------------


@pytest.fixture
def no_attempts(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(tools_module, "_in_flight", {})


OUTCOME = ToolOutcome(output="Sent: message 4711", error=None, duration_ms=31_000.0)


@pytest.mark.asyncio
@pytest.mark.usefixtures("no_attempts")
async def test_an_attempt_past_its_deadline_is_found_by_its_key_until_forgotten():
    assert in_flight("k1") is None
    entry = tools_module._track("k1", "c1", "send_email")
    assert in_flight("k1") is entry and not entry.done()
    assert await entry.wait(0) is None  # still running: do not retry, do not take a report

    finished = threading.Event()
    threading.Thread(target=lambda: (entry._settle(OUTCOME), finished.set())).start()
    async with asyncio.timeout(TIMEOUT_S):
        assert await entry.wait(TIMEOUT_S) == OUTCOME  # what the late call really did
    assert entry.done() and in_flight("k1") is entry  # kept until the log has it
    entry.forget()
    assert in_flight("k1") is None
    entry.forget()  # forgetting twice is harmless


@pytest.mark.asyncio
@pytest.mark.usefixtures("no_attempts")
async def test_a_wait_that_times_out_leaves_the_attempt_able_to_finish():
    entry = tools_module._track("k1", "c1", "send_email")
    assert await entry.wait(0.01) is None
    entry._settle(OUTCOME)  # would raise if the timed-out wait had cancelled it
    assert await entry.wait(0) == OUTCOME


@pytest.mark.usefixtures("no_attempts")
def test_old_finished_attempts_are_dropped_but_running_ones_never_are(monkeypatch):
    monkeypatch.setattr(tools_module, "_MAX_SETTLED", 2)
    running = tools_module._track("running", "c0", "send")
    for n in range(4):
        tools_module._track(f"done{n}", f"c{n}", "send")._settle(OUTCOME)
    tools_module._track("new", "c9", "send")
    assert in_flight("running") is running
    assert [in_flight(f"done{n}") is not None for n in range(4)] == [False, False, True, True]
    assert isinstance(in_flight("new"), InFlight)


# ---- Tools: OutcomeUnknown and the attempt number -----------------------------------------


@pytest.mark.asyncio
async def test_a_side_effect_that_raises_outcome_unknown_gets_no_result():
    """TOOLS-1: a tool that cannot tell whether its request landed says so, and the agent
    treats the call as cut off instead of letting the model send it again."""

    @tool(side_effect=True)
    def charge() -> str:
        """Charge the card."""
        raise OutcomeUnknown("the payment API timed out after the request was sent")

    @tool
    def lookup() -> str:
        """Read only."""
        raise OutcomeUnknown("no idea")

    box = Toolbox([charge, lookup])
    ctx = ToolContext(run_id="r", call_id="c1", turn=1, idempotency_key="k")
    side_effect = await box.run(call("charge", id="c1"), ctx)
    assert side_effect.unknown and "timed out after the request was sent" in side_effect.output
    read_only = await box.run(call("lookup", id="c2"), ctx)
    assert not read_only.unknown and read_only.error == "exception"
    assert read_only.output == "Error (exception): no idea"
    assert issubclass(OutcomeUnknown, ToolFailure)
    assert OutcomeUnknown("x", kind="timeout").kind == "timeout"


def test_a_tool_context_starts_at_attempt_one():
    assert ToolContext(run_id="r", call_id="c", turn=1, idempotency_key="k").attempt == 1


# ---- What the package exports ---------------------------------------------------------------


def test_the_public_names_are_exactly_these():
    """SURF-18: everything a user needs, ToolFailure included, imports from meshloop. A
    name added or removed here is a change to the public API."""
    assert sorted(meshloop.__all__) == sorted(
        [
            "Agent",
            "ApprovalDecided",
            "ApprovalRequested",
            "AssistantMessage",
            "CancelRequested",
            "ConfigError",
            "Event",
            "FunctionTool",
            "Hooks",
            "Journal",
            "JsonlJournal",
            "LeasingJournal",
            "LogError",
            "MemoryJournal",
            "MeshloopError",
            "Message",
            "ModelFailed",
            "ModelRequest",
            "ModelRequested",
            "ModelResponded",
            "ModelResponse",
            "ModelUsage",
            "NamedToolChoice",
            "OpenAICompatible",
            "OutcomeRequested",
            "OutcomeUnknown",
            "Price",
            "Provider",
            "ProviderError",
            "ProviderState",
            "ReasoningDelta",
            "ReasoningEffort",
            "Record",
            "ReplayError",
            "ResponseFormat",
            "RunBusyError",
            "RunFinished",
            "RunLimits",
            "RunResult",
            "RunStarted",
            "StopReason",
            "StorageError",
            "StreamDelta",
            "StreamingProvider",
            "SystemMessage",
            "TextDelta",
            "Tool",
            "ToolCall",
            "ToolCallDelta",
            "ToolChoice",
            "ToolContext",
            "ToolErrorKind",
            "ToolFailure",
            "ToolFinished",
            "ToolMessage",
            "ToolOutcome",
            "ToolSchema",
            "ToolStarted",
            "Toolbox",
            "Usage",
            "UserMessage",
            "tool",
        ]
    )
    for name in meshloop.__all__:
        assert getattr(meshloop, name) is not None


@pytest.mark.asyncio
async def test_a_result_says_whether_the_run_is_over():
    agent = Agent("m", provider=FakeLLM(reply("done")))
    finished = await agent.arun("go", run_id="r1")
    assert finished.finished and finished.stop_reason is StopReason.ANSWER

    @tool(requires_approval=True)
    def pay() -> str:
        """Pay."""
        return "paid"

    paused = await Agent("m", provider=FakeLLM(calls(call("pay"))), tools=[pay]).arun("go")
    assert paused.paused and not paused.finished
