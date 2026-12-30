"""Behaviour of the agent loop (agent.py), the state fold (state.py) and the prompt builder
(prompt.py): the promises the SDK makes around a run. The per-failure conformance cases
(every stop reason, every tool error kind) are tested separately.

How to read this file: each numbered section is one promise. Every test's docstring says what
it proves and why that matters, and the tables (rows of pytest.param) read top to bottom like
a spec. Nothing here uses a network or an API key: FakeLLM plays the model, each test counts
its own tool calls, and every await sits under asyncio.timeout, so a bug shows up as a
failure, never as a hang.

Every test is async (one `pytestmark` covers the module), including the few that never await:
building an Agent is plain sync code either way.
"""

import asyncio
import itertools
import json
import logging
import time
import uuid
from collections import Counter
from collections.abc import Iterable
from typing import Any

import httpx
import pytest
from pydantic import BaseModel, ConfigDict, Field, SecretStr

from meshloop import (
    Agent,
    ApprovalDecided,
    ApprovalRequested,
    ConfigError,
    Hooks,
    JsonlJournal,
    MemoryJournal,
    ModelFailed,
    ModelResponded,
    NamedToolChoice,
    OpenAICompatible,
    Price,
    ProviderError,
    Record,
    ReplayError,
    RunFinished,
    RunResult,
    RunStarted,
    StopReason,
    StreamingProvider,
    ToolCall,
    ToolContext,
    ToolFailure,
    ToolFinished,
    ToolStarted,
    Usage,
    tool,
)
from meshloop.agent import MODEL_ATTEMPTS
from meshloop.journal_sqlite import SqliteJournal
from meshloop.prompt import build_request, is_cache_safe, prefix_hash, render, response_format_for
from meshloop.state import RunState, call_signature
from meshloop.testing import FakeLLM, call, calls, refusal, reply
from meshloop.tools import Tool, idempotency_key
from meshloop.types import (
    AssistantMessage,
    ModelRequest,
    ModelResponse,
    SystemMessage,
    TextDelta,
    ToolCallDelta,
    ToolMessage,
    ToolSchema,
    UserMessage,
)

pytestmark = pytest.mark.asyncio

TIMEOUT_S = 20.0  # generous: an fsync on a busy CI disk can be slow; it only catches a hang


def user_text(request: ModelRequest) -> str:
    """The run's input as the model received it (a run has exactly one user message)."""
    return next(m.content for m in request.messages if isinstance(m, UserMessage))


def types_of(events) -> list[str]:
    """Event type names in order, e.g. ["run_started", "model_responded", ...]."""
    return [e.type for e in events]


# ---------------------------------------------------------------------------------------------
# 1. Replay never repeats work
# ---------------------------------------------------------------------------------------------


@pytest.fixture(params=["memory", "jsonl", "sqlite"])
def journals(request, tmp_path):
    """(journal the first process writes to, journal a later process reads), same storage.

    In memory that is one object. On disk it is a second journal over the same folder or
    file, which is what a restarted process opens: nothing is cached from the first one."""
    if request.param == "memory":
        journal = MemoryJournal()
        yield journal, journal
    elif request.param == "jsonl":
        yield JsonlJournal(tmp_path), JsonlJournal(tmp_path)
    else:
        first, later = SqliteJournal(tmp_path / "runs.db"), SqliteJournal(tmp_path / "runs.db")
        yield first, later
        first.close()
        later.close()


@pytest.mark.proof("a finished run is answered from its log, with no model or tool call")
async def test_reopening_a_finished_run_returns_the_same_result_and_calls_nothing(journals):
    """A new Agent opening a finished run rebuilds the identical result from the log alone, with zero model and tool calls, so retries and restarts cost nothing."""
    first_journal, later_journal = journals
    price_lookups: list[str] = []

    @tool
    def get_price(item: str) -> float:
        """Price of one unit of an item, in USD."""
        price_lookups.append(item)
        return 4.0

    question = "What do 3 cables cost?"
    script = FakeLLM(calls(call("get_price", {"item": "cable"})), reply("3 cables cost $12."))
    first = Agent(
        "fake", provider=script, system="You run a shop.", tools=[get_price], journal=first_journal
    )
    empty_script = FakeLLM()  # any model call now fails the test with ScriptExhausted
    new_events: list = []
    later = Agent(  # same configuration, new instance: what a restarted process would build
        "fake",
        provider=empty_script,
        system="You run a shop.",
        tools=[get_price],
        journal=later_journal,
        on_event=lambda run_id, record: new_events.append(record),
    )
    async with asyncio.timeout(TIMEOUT_S):
        original = await first.arun(question, run_id="order-1")
        by_id = await later.arun(run_id="order-1")
        by_id_and_same_input = await later.arun(question, run_id="order-1")
        stored = await later_journal.load("order-1")

    assert original.ok and original.answer == "3 cables cost $12."
    assert by_id == original and by_id_and_same_input == original
    assert empty_script.calls_made == 0
    assert price_lookups == ["cable"]  # the tool ran once, in the first run only
    assert new_events == [] and len(stored) == len(original.events)  # replay wrote nothing


# ---------------------------------------------------------------------------------------------
# 2. A crash at any point can be resumed
# ---------------------------------------------------------------------------------------------


class SimulatedCrash(Exception):
    """Stands in for the process dying (kill -9, out of memory, power cut) partway through a run."""


class CrashingJournal:
    """Passes the first `accept` appends through to a real journal, then fails every append.

    A failed append never reaches the inner journal: the event is not stored, exactly as if
    the process had died before the write finished."""

    def __init__(self, inner, accept: int) -> None:
        self.inner = inner
        self.accept = accept
        self.accepted = 0

    async def load(self, run_id):
        return await self.inner.load(run_id)

    async def append(self, run_id, record) -> None:
        if self.accepted >= self.accept:
            raise SimulatedCrash(f"died while writing seq {record.seq} ({record.event.type})")
        self.accepted += 1
        await self.inner.append(run_id, record)


CRASH_RUN_ID = "crash-run"
CRASH_INPUT = "Price a cable and a charger, then email my boss."
EMAIL_CALL_ID = "c3"
FINISH_AFTER_S = {"cable": 0.0, "charger": 0.02}  # a fixed finishing order: cable, then charger


def crash_script() -> list:
    """The model's three replies: two lookups in parallel, then one email, then the answer."""
    return [
        calls(
            call("lookup", {"item": "cable"}, id="c1"),
            call("lookup", {"item": "charger"}, id="c2"),
        ),
        calls(call("send_email", {"to": "boss@example.com"}, id=EMAIL_CALL_ID)),
        reply("A cable and a charger are $4 each; I emailed your boss."),
    ]


def crash_tools(starts: Counter, email_keys: list[str]) -> list:
    """A read-only lookup and a side-effecting email; both count every time they start."""

    @tool
    async def lookup(item: str) -> str:
        """Price of one item. Read-only, so running it again is harmless."""
        starts[f"lookup {item}"] += 1
        await asyncio.sleep(FINISH_AFTER_S[item])
        return f"{item}: $4"

    @tool(side_effect=True)
    def send_email(to: str, ctx: ToolContext) -> str:
        """Send an email. Changes the outside world, so it must never happen twice."""
        starts["send_email"] += 1
        email_keys.append(ctx.idempotency_key)
        return f"sent to {to}"

    return [lookup, send_email]


# The uncrashed run writes 12 events. Row N kills the process while it writes event N, so the
# log keeps events 0..N-1 and event N is lost. Columns: N, the event being written, how many
# times each lookup starts over crash + resume, and how the resumed run ends.
CRASH_POINTS = [
    pytest.param(0, "run_started", 1, 1, StopReason.ANSWER, id="0 run_started"),
    # The request record never landed, so the model was never asked: nothing was spent.
    pytest.param(1, "model_requested", 1, 1, StopReason.ANSWER, id="1 first request"),
    # The model was asked and its reply lost: the log keeps the request, and the resumed run
    # asks again (the log then holds two requests for turn 1).
    pytest.param(2, "model_responded", 1, 1, StopReason.ANSWER, id="2 reply asking for lookups"),
    # The cable result is lost, and the crash also kills the charger lookup mid-flight: both re-run.
    pytest.param(3, "tool_finished", 2, 2, StopReason.ANSWER, id="3 cable result"),
    # The cable result is safe in the log; only the charger result is lost, so only it re-runs.
    pytest.param(4, "tool_finished", 1, 2, StopReason.ANSWER, id="4 charger result"),
    pytest.param(5, "model_requested", 1, 1, StopReason.ANSWER, id="5 second request"),
    pytest.param(6, "model_responded", 1, 1, StopReason.ANSWER, id="6 reply asking for email"),
    # The intent record never landed, so the email cannot have gone out: it is sent on resume.
    pytest.param(7, "tool_started", 1, 1, StopReason.ANSWER, id="7 email intent record"),
    # The email went out but its result was lost. The outcome is unknown, so it is never
    # re-sent: the run pauses until a person says what happened.
    pytest.param(
        8, "tool_finished", 1, 1, StopReason.OUTCOME_UNKNOWN, id="8 email result (documented)"
    ),
    pytest.param(9, "model_requested", 1, 1, StopReason.ANSWER, id="9 third request"),
    pytest.param(10, "model_responded", 1, 1, StopReason.ANSWER, id="10 final reply"),
    pytest.param(11, "run_finished", 1, 1, StopReason.ANSWER, id="11 run_finished"),
]


@pytest.mark.parametrize(
    ("crash_at", "dies_writing", "cable_starts", "charger_starts", "ends_as"), CRASH_POINTS
)
@pytest.mark.proof("a crash at any write resumes without repeating work the log records")
async def test_a_crash_at_any_write_resumes_without_repeating_logged_work(
    journals, crash_at, dies_writing, cable_starts, charger_starts, ends_as
):
    """Kill the run while it writes event N, for every N: a fresh Agent finishes it, never redoes logged work, and sends the email exactly once, pausing for a person when it cannot know."""
    first_journal, later_journal = journals
    async with asyncio.timeout(TIMEOUT_S):
        # The same run with no crash: what every resumed run must match.
        reference = Agent(
            "fake", provider=FakeLLM(*crash_script()), tools=crash_tools(Counter(), [])
        )
        baseline = await reference.arun(CRASH_INPUT, run_id=CRASH_RUN_ID)
        assert baseline.events[crash_at].type == dies_writing  # the table matches reality

        starts: Counter = Counter()
        email_keys: list[str] = []
        doomed_llm = FakeLLM(*crash_script())
        doomed = Agent(
            "fake",
            provider=doomed_llm,
            tools=crash_tools(starts, email_keys),
            journal=CrashingJournal(first_journal, accept=crash_at),
        )
        with pytest.raises(SimulatedCrash):
            await doomed.arun(CRASH_INPUT, run_id=CRASH_RUN_ID)

        # A new process: a new Agent, new tool objects, the storage exactly as the crash left it.
        survived = await later_journal.load(CRASH_RUN_ID)
        assert len(survived) == crash_at
        replies_in_log = sum(isinstance(r.event, ModelResponded) for r in survived)
        # A model call is sent only once its request is stored: a crash while writing the
        # request sent nothing, and only a crash while writing the reply lost a paid one.
        assert doomed_llm.calls_made == replies_in_log + (dies_writing == "model_responded")
        missing_replies = FakeLLM(*crash_script()[replies_in_log:])  # only what the log lacks
        survivor = Agent(
            "fake",
            provider=missing_replies,
            tools=crash_tools(starts, email_keys),
            journal=later_journal,
        )
        resumed = await survivor.arun(CRASH_INPUT, run_id=CRASH_RUN_ID)

    assert resumed.stop_reason is ends_as
    assert starts == Counter(
        {"lookup cable": cable_starts, "lookup charger": charger_starts, "send_email": 1}
    )
    # The email tool saw one idempotency key: the one in its ToolStarted record. It depends
    # only on what the log holds (run id, the run's nonce, call id), so it is the same in
    # every process and an email API can dedupe on it.
    nonce = next(e.nonce for e in resumed.events if isinstance(e, RunStarted))
    key = idempotency_key(CRASH_RUN_ID, EMAIL_CALL_ID, nonce)
    assert email_keys == [key]
    intent_records = [e for e in resumed.events if isinstance(e, ToolStarted)]
    assert [(e.call_id, e.idempotency_key) for e in intent_records] == [(EMAIL_CALL_ID, key)]
    assert resumed.prefix_breaks == 0  # the resumed calls still extend the cached prefix
    if ends_as is StopReason.ANSWER:
        assert missing_replies.remaining == 0  # each missing reply was asked for once, no more
        assert resumed.answer == baseline.answer
        assert resumed.messages == baseline.messages
        expected = types_of(baseline.events)
        if dies_writing == "model_responded":  # the lost reply's request stays in the log
            expected.insert(crash_at, "model_requested")
        if dies_writing in (
            "tool_started",
            "tool_finished",
        ):  # a call was open: the log says who went on
            expected.insert(crash_at, "run_resumed")
        assert types_of(resumed.events) == expected
    else:  # paused: the email may have gone out, and only a person can say
        assert missing_replies.calls_made == 0  # it stopped before asking the model anything
        assert resumed.paused and [c.id for c in resumed.unknown_outcomes] == [EMAIL_CALL_ID]
        # The person looks the key up in the email provider and reports back. The run carries
        # on from there, and the email is still sent exactly once.
        async with asyncio.timeout(TIMEOUT_S):
            done = await survivor.arun(
                run_id=CRASH_RUN_ID, outcomes={EMAIL_CALL_ID: "Sent: the provider has it."}
            )
        assert done.stop_reason is StopReason.ANSWER and done.answer == baseline.answer
        assert starts["send_email"] == 1
        reported = [e for e in done.events if isinstance(e, ToolFinished) and e.reported]
        assert [(e.call_id, e.output) for e in reported] == [
            (EMAIL_CALL_ID, "Sent: the provider has it.")
        ]


# ---------------------------------------------------------------------------------------------
# 3. Cache safety: every request extends the one before it
# ---------------------------------------------------------------------------------------------


@pytest.mark.proof(
    "each request starts with the previous one byte for byte, and each break is counted"
)
async def test_every_request_extends_the_previous_one_byte_for_byte():
    """Over a 4-call run each request starts with every byte of the one before, the system prompt and tools hash the same each time, and tools go out sorted however they were listed, so the provider's prompt cache keeps hitting."""

    @tool
    def zeta(n: int) -> int:
        """Last tool by name."""
        return n

    @tool
    def alpha(n: int) -> int:
        """First tool by name."""
        return n

    @tool
    def mid(n: int) -> int:
        """Middle tool by name."""
        return n

    llm = FakeLLM(
        calls(call("alpha", {"n": 1}, id="c1")),
        calls(call("mid", {"n": 2}, id="c2"), call("zeta", {"n": 3}, id="c3")),
        calls(call("alpha", {"n": 4}, id="c4")),
        reply("Done."),
    )
    agent = Agent("fake", provider=llm, system="You are careful.", tools=[zeta, alpha, mid])
    async with asyncio.timeout(TIMEOUT_S):
        result = await agent.arun("Use every tool.")

    assert result.ok and len(llm.requests) == 4
    for request in llm.requests:
        assert request.messages[0] == SystemMessage(content="You are careful.")
        assert [t.name for t in request.tools] == ["alpha", "mid", "zeta"]
    for previous, current in itertools.pairwise(llm.requests):
        assert render(current).startswith(render(previous))
        assert len(render(current)) > len(render(previous))
    replies = [e for e in result.events if isinstance(e, ModelResponded)]
    assert {e.prefix_hash for e in replies} == {prefix_hash(llm.requests[0])}
    assert all(e.cache_safe for e in replies)
    assert result.prefix_breaks == 0


LOOKUP_SCHEMA = ToolSchema(
    name="lookup",
    description="Price of one item.",
    parameters={"type": "object", "properties": {"item": {"type": "string"}}},
)
EMAIL_SCHEMA = ToolSchema(
    name="send_email",
    description="Send an email.",
    parameters={"type": "object", "properties": {"to": {"type": "string"}}},
)
SHOP_SYSTEM = "You are a shop assistant."
ASKED = ToolCall(id="c1", name="lookup", arguments='{"item": "cable"}')  # as the model wrote it
TURN_1 = (
    UserMessage(content="Price of a cable?"),
    AssistantMessage(tool_calls=(ASKED,)),
    ToolMessage(tool_call_id="c1", content="cable: $4"),
)
FOLLOW_UP = UserMessage(content="And a charger?")


def shop_request(
    *messages, system=SHOP_SYSTEM, tools=(LOOKUP_SCHEMA, EMAIL_SCHEMA)
) -> ModelRequest:
    return build_request(model="m", system=system, tools=tools, messages=messages)


# Call N-1 sent TURN_1. Each row is a different call N. Columns: call N, whether the provider's
# cache still covers call N-1 (cache-safe), and whether prefix_hash (system + tools) is unchanged.
CACHE_CASES = [
    pytest.param(shop_request(*TURN_1, FOLLOW_UP), True, True, id="only appends a message"),
    pytest.param(
        shop_request(*TURN_1, FOLLOW_UP, tools=(EMAIL_SCHEMA, LOOKUP_SCHEMA)),
        True,
        True,
        id="tools listed in another order (re-sorted)",
    ),
    pytest.param(
        shop_request(*TURN_1, FOLLOW_UP, system="Time: 12:00:07\n" + SHOP_SYSTEM),
        False,
        False,
        id="a timestamp at the top of the system prompt",
    ),
    pytest.param(
        shop_request(
            TURN_1[0],
            AssistantMessage(
                tool_calls=(ASKED.model_copy(update={"arguments": '{"item":"cable"}'}),)
            ),
            TURN_1[2],
            FOLLOW_UP,
        ),
        False,
        True,
        id="the model's tool arguments re-encoded",
    ),
    pytest.param(
        shop_request(
            *TURN_1[:2], ToolMessage(tool_call_id="c1", content="cable: $4 (trimmed)"), FOLLOW_UP
        ),
        False,
        True,
        id="an earlier tool result edited",
    ),
]


@pytest.mark.parametrize(("call_n", "cache_safe", "same_prefix_hash"), CACHE_CASES)
@pytest.mark.proof(
    "each request starts with the previous one byte for byte, and each break is counted"
)
async def test_only_appending_keeps_the_prompt_cache(call_n, cache_safe, same_prefix_hash):
    """Appending keeps the cache, but any edit to what was already sent (a timestamp, re-encoded JSON, a trimmed old result) breaks the byte prefix, and prefix_hash alone only notices the system prompt and tools."""
    call_n_minus_1 = shop_request(*TURN_1)
    assert is_cache_safe(render(call_n_minus_1), render(call_n)) is cache_safe
    assert (prefix_hash(call_n_minus_1) == prefix_hash(call_n)) is same_prefix_hash
    assert is_cache_safe(None, render(call_n))  # a run's first call has nothing to break


class Charge(Tool):
    """A tool defined by a JSON schema, as an MCP server sends one: the schema's keys come in
    whatever order the server wrote them."""

    def __init__(self, parameters: dict) -> None:
        super().__init__(
            name="charge",
            description="Charge a card, in cents.",
            parameters=parameters,
            requires_approval=True,
        )

    async def invoke(self, args, ctx):
        return "charged"


CHARGE_SCHEMA = {"type": "object", "properties": {"cents": {"type": "integer"}}}
CHARGE_SCHEMA_REORDERED = {"properties": {"cents": {"type": "integer"}}, "type": "object"}

# Columns: what the agent that resumes a paused run sends differently from the one that
# started it. Neither is a different agent to the fingerprint, so the resume goes ahead.
PREFIX_CHANGES = [
    pytest.param(
        {"tools": [Charge(CHARGE_SCHEMA_REORDERED)]}, id="the tool schema with keys reordered"
    ),
    pytest.param({"reasoning_effort": "high"}, id="another reasoning_effort"),
]


@pytest.mark.proof(
    "each request starts with the previous one byte for byte, and each break is counted"
)
@pytest.mark.parametrize("change", PREFIX_CHANGES)
async def test_a_resume_that_sends_another_prefix_counts_a_cache_break(change):
    """CORE-14, SURF-2: the request a resumed run compares against is rebuilt from today's agent, so it cannot see that the system prompt and tools are now written differently (a restarted MCP server ordering a schema's keys another way). The logged prefix_hash of what was really sent can: the first resumed call is cache_safe=False and prefix_breaks counts it."""
    journal = MemoryJournal()
    first_llm = FakeLLM(calls(call("charge", {"cents": 500}, id="c1")))
    first = Agent("fake", provider=first_llm, tools=[Charge(CHARGE_SCHEMA)], journal=journal)
    later_llm = FakeLLM(reply("Charged $5."))
    later = Agent(
        "fake", provider=later_llm, journal=journal, **{"tools": [Charge(CHARGE_SCHEMA)], **change}
    )
    async with asyncio.timeout(TIMEOUT_S):
        paused = await first.arun("Charge $5", run_id="r")
        done = await later.arun(run_id="r", approvals={"c1": True})
    assert first.fingerprint == later.fingerprint  # the same agent, as far as resuming goes
    assert paused.paused and done.ok
    # The provider's cache really breaks: the second request does not start with the first.
    assert not render(later_llm.requests[0]).startswith(render(first_llm.requests[0]))
    assert [e.cache_safe for e in done.events if isinstance(e, ModelResponded)] == [True, False]
    assert done.prefix_breaks == 1


@pytest.mark.proof(
    "each request starts with the previous one byte for byte, and each break is counted"
)
async def test_a_provider_that_edits_its_request_in_place_counts_a_cache_break():
    """SURF-2: within one process, a request stops extending the one before only when something changes what was already sent. A provider (or the SDK under it) that edits request.tools[0].parameters in place, here dropping a keyword its server does not take, changes that tool for every later request too, so the server's cache breaks on the next call. That call is recorded cache_safe=False and prefix_breaks counts it: the check is not a constant."""
    received: list[bytes] = []

    @tool
    def lookup(item: str) -> str:
        """Price of one item."""
        return "$4"

    def edits_the_schema(request: ModelRequest) -> ModelResponse:
        received.append(render(request))  # what the server got, before the edit
        request.tools[0].parameters.pop("additionalProperties")
        return calls(call("lookup", {"item": "cable"}, id="c1"))

    def answers(request: ModelRequest) -> ModelResponse:
        received.append(render(request))
        return reply("A cable is $4.")

    agent = Agent("fake", provider=FakeLLM(edits_the_schema, answers), tools=[lookup])
    async with asyncio.timeout(TIMEOUT_S):
        result = await agent.arun("Price of a cable?")
    assert result.ok and not received[1].startswith(received[0])  # the cache really breaks
    assert [e.cache_safe for e in result.events if isinstance(e, ModelResponded)] == [True, False]
    assert result.prefix_breaks == 1


# ---------------------------------------------------------------------------------------------
# 4. Approvals live in the run's own log
# ---------------------------------------------------------------------------------------------


@pytest.mark.proof("a decision belongs to one run's log and can be repeated but never changed")
async def test_two_concurrent_paused_runs_never_share_an_approval():
    """Approving run A's call cannot release run B's call, even with the same call id, because a decision is an event in A's own log; the old platform kept approvals in a process-wide set."""
    paid: list[str] = []

    @tool(requires_approval=True)
    def pay(payee: str) -> str:
        """Send $100 to someone. Needs a person's OK."""
        paid.append(payee)
        return f"paid {payee}"

    def ask_to_pay(request: ModelRequest):
        # Both runs get the same call id on purpose: ids only need to be unique within a run.
        return calls(call("pay", {"payee": user_text(request)}, id="call_pay"))

    def confirm(request: ModelRequest):
        return reply(f"Finished for {user_text(request)}.")

    llm = FakeLLM(ask_to_pay, ask_to_pay, confirm, confirm)
    agent = Agent("fake", provider=llm, tools=[pay])  # no approve= callback, so runs pause
    async with asyncio.timeout(TIMEOUT_S):
        run_a, run_b = await asyncio.gather(
            agent.arun("alice", run_id="run-a"), agent.arun("bob", run_id="run-b")
        )
        # Approve A while B is opened at the same moment with no decision of its own.
        a_done, b_still = await asyncio.gather(
            agent.arun(run_id="run-a", approvals={"call_pay": True}),
            agent.arun(run_id="run-b"),
        )
        paid_after_a = list(paid)
        b_log = [r.event for r in await agent.journal.load("run-b")]
        b_done = await agent.arun(run_id="run-b", approvals={"call_pay": False})

    assert run_a.paused and run_b.paused
    assert [c.id for c in run_a.pending_approvals] == ["call_pay"]
    assert [c.id for c in run_b.pending_approvals] == ["call_pay"]
    assert a_done.ok and a_done.answer == "Finished for alice."
    assert b_still.paused and [c.id for c in b_still.pending_approvals] == ["call_pay"]
    assert paid_after_a == ["alice"]
    assert not any(isinstance(e, ApprovalDecided | ToolFinished) for e in b_log)
    assert b_done.ok and paid == ["alice"]  # bob was denied, so pay never ran for him


@pytest.mark.parametrize("style", ["sync", "async"])
async def test_approve_callback_rules_on_every_call_of_a_turn_before_any_of_them_runs(style):
    """With Agent(approve=...), the sync or async callback rules on each approval call of a turn, each ruling is logged as ApprovalDecided, and only then does any call of that turn run, read-only ones included."""
    timeline: list[str] = []
    contexts: list[ToolContext] = []

    @tool(requires_approval=True)
    def pay(payee: str) -> str:
        """Send $100 to someone. Needs a person's OK."""
        timeline.append(f"ran pay {payee}")
        return f"paid {payee}"

    @tool
    def lookup(item: str) -> str:
        """Price of one item."""
        timeline.append(f"ran lookup {item}")
        return f"{item}: $4"

    def decide(tool_call: ToolCall, ctx: ToolContext) -> bool:
        timeline.append(f"decided {tool_call.id}")
        contexts.append(ctx)
        return json.loads(tool_call.arguments)["payee"] == "alice"  # alice yes, bob no

    async def decide_async(tool_call: ToolCall, ctx: ToolContext) -> bool:
        await asyncio.sleep(0)
        return decide(tool_call, ctx)

    llm = FakeLLM(
        calls(
            call("pay", {"payee": "alice"}, id="p1"),
            call("lookup", {"item": "cable"}, id="l1"),
            call("pay", {"payee": "bob"}, id="p2"),
        ),
        reply("Paid alice; bob was declined."),
    )
    approve = decide if style == "sync" else decide_async
    agent = Agent("fake", provider=llm, tools=[pay, lookup], approve=approve)
    async with asyncio.timeout(TIMEOUT_S):
        result = await agent.arun("Pay alice and bob, and price a cable", run_id="r")

    assert result.ok
    assert timeline[:2] == ["decided p1", "decided p2"]
    assert sorted(timeline[2:]) == ["ran lookup cable", "ran pay alice"]  # these ran in parallel
    decisions = [(e.call_id, e.approved) for e in result.events if isinstance(e, ApprovalDecided)]
    assert decisions == [("p1", True), ("p2", False)]
    assert not any(isinstance(e, ApprovalRequested) for e in result.events)  # nobody was asked
    bob = next(e for e in result.events if isinstance(e, ToolFinished) and e.call_id == "p2")
    assert bob.error == "denied" and bob.output.startswith("Error (denied):")
    assert [(c.run_id, c.call_id, c.turn) for c in contexts] == [("r", "p1", 1), ("r", "p2", 1)]


async def test_a_turn_stays_paused_until_every_approval_call_in_it_is_decided():
    """Without a callback the run pauses, and deciding only some of a turn's approval calls keeps it paused: nothing in that turn runs, not even its read-only calls, until every decision is in."""
    ran: list[str] = []

    @tool(requires_approval=True)
    def pay(payee: str) -> str:
        """Send $100 to someone. Needs a person's OK."""
        ran.append(f"pay {payee}")
        return f"paid {payee}"

    @tool
    def lookup(item: str) -> str:
        """Price of one item."""
        ran.append(f"lookup {item}")
        return f"{item}: $4"

    llm = FakeLLM(
        calls(
            call("pay", {"payee": "alice"}, id="p1"),
            call("lookup", {"item": "cable"}, id="l1"),
            call("pay", {"payee": "bob"}, id="p2"),
        ),
        reply("Paid alice; bob was declined."),
    )
    agent = Agent("fake", provider=llm, tools=[pay, lookup])
    async with asyncio.timeout(TIMEOUT_S):
        paused = await agent.arun("Pay alice and bob, and price a cable", run_id="r")
        half_decided = await agent.arun(run_id="r", approvals={"p1": True})
        ran_while_half_decided = list(ran)
        done = await agent.arun(run_id="r", approvals={"p2": False})

    assert paused.paused and [c.id for c in paused.pending_approvals] == ["p1", "p2"]
    assert not any(isinstance(e, RunFinished) for e in paused.events)  # a pause, not a finish
    assert half_decided.paused and [c.id for c in half_decided.pending_approvals] == ["p2"]
    assert ran_while_half_decided == []
    assert done.ok and sorted(ran) == ["lookup cable", "pay alice"]
    # Each call was requested once, although the run was opened three times.
    assert sum(isinstance(e, ApprovalRequested) for e in done.events) == 2
    assert llm.calls_made == 2


# ---------------------------------------------------------------------------------------------
# 5. approvals= is checked against the run's own requests
# ---------------------------------------------------------------------------------------------


def payment_agent(paid: list[str], *later_replies) -> Agent:
    """An agent whose model first asks for pay(alice) as call "call_pay", which needs approval."""

    @tool(requires_approval=True)
    def pay(payee: str) -> str:
        """Send $100 to someone. Needs a person's OK."""
        paid.append(payee)
        return f"paid {payee}"

    llm = FakeLLM(calls(call("pay", {"payee": "alice"}, id="call_pay")), *later_replies)
    return Agent("fake", provider=llm, tools=[pay])


@pytest.mark.parametrize(
    "bad_id", ["call_typo", "call_of_run_b"], ids=["a typo", "a call id from another run"]
)
async def test_approvals_for_a_call_this_run_never_asked_about_is_a_value_error(bad_id):
    """A typo, or another run's call id, fails loudly and logs nothing; ignoring it would leave the payment waiting while the caller believes it was approved."""
    paid: list[str] = []
    agent = payment_agent(paid, calls(call("pay", {"payee": "bob"}, id="call_of_run_b")))
    async with asyncio.timeout(TIMEOUT_S):
        await agent.arun("pay alice", run_id="run-a")
        await agent.arun("pay bob", run_id="run-b")  # paused on its own call, call_of_run_b
        before = await agent.journal.load("run-a")
        with pytest.raises(ValueError, match=bad_id):
            await agent.arun(run_id="run-a", approvals={bad_id: True})
        after = await agent.journal.load("run-a")
    assert after == before and paid == []


# Columns: the first decision, the same call decided again, and the error the second one raises.
DECIDE_TWICE = [
    pytest.param(True, True, None, id="approve then approve: a harmless retry"),
    pytest.param(False, False, None, id="deny then deny: a harmless retry"),
    pytest.param(True, False, "already approved", id="approve then deny: ValueError"),
    pytest.param(False, True, "already denied", id="deny then approve: ValueError"),
]


@pytest.mark.parametrize(("first", "second", "error"), DECIDE_TWICE)
@pytest.mark.proof("a decision belongs to one run's log and can be repeated but never changed")
async def test_a_decision_can_be_repeated_but_never_changed(first, second, error):
    """Sending the same decision again (a retried request) is a no-op, but changing a logged decision raises, because the tool may already have acted on the first one."""
    paid: list[str] = []
    agent = payment_agent(paid, reply("Handled."))
    async with asyncio.timeout(TIMEOUT_S):
        await agent.arun("pay alice", run_id="r")
        decided = await agent.arun(run_id="r", approvals={"call_pay": first})
        log_after_first = await agent.journal.load("r")
        if error is None:
            again = await agent.arun(run_id="r", approvals={"call_pay": second})
            assert again == decided
        else:
            with pytest.raises(ValueError, match=error):
                await agent.arun(run_id="r", approvals={"call_pay": second})
        log_after_second = await agent.journal.load("r")

    assert decided.ok
    assert log_after_second == log_after_first  # neither a retry nor a refused change writes
    assert paid == (["alice"] if first else [])
    assert agent.provider.calls_made == 2  # the request and the answer; nothing after that


async def test_a_rejected_approvals_mapping_approves_nothing():
    """approvals= must be checked as a whole before anything is logged; otherwise a typo raises ValueError after the payment was approved, and the next plain arun(run_id=...) sends it."""
    paid: list[str] = []
    agent = payment_agent(paid, reply("Paid alice."))
    async with asyncio.timeout(TIMEOUT_S):
        await agent.arun("pay alice", run_id="r")
        before = await agent.journal.load("r")
        with pytest.raises(ValueError, match="call_typo"):
            await agent.arun(run_id="r", approvals={"call_pay": True, "call_typo": True})
        after = await agent.journal.load("r")
        reopened = await agent.arun(run_id="r")  # e.g. a status page that only looks at the run
    assert after == before
    assert reopened.paused and paid == []


async def test_approvals_on_a_new_run_fail_before_the_run_is_created():
    """A new run has no approval requests, so approvals= for one must fail before RunStarted is written; otherwise the ValueError leaves a half-created run that blocks reusing the id."""
    agent = Agent("fake", provider=FakeLLM("Hello."))
    async with asyncio.timeout(TIMEOUT_S):
        with pytest.raises(ValueError, match="call_x"):
            await agent.arun("hello", run_id="fresh", approvals={"call_x": True})
        stored = await agent.journal.load("fresh")
    assert stored == []


# ---------------------------------------------------------------------------------------------
# 6. A run resumes only with the configuration and input that started it
# ---------------------------------------------------------------------------------------------


@tool(requires_approval=True)
def refund(order_id: str) -> str:
    """Refund an order. Needs a person's OK."""
    return f"refunded {order_id}"


@tool
def order_status(order_id: str) -> str:
    """Where an order is."""
    return "shipped"


@tool(name="order_status", description="Where an order is right now, with a tracking link.")
def order_status_reworded(order_id: str) -> str:
    return "shipped"


@tool
def cancel_order(order_id: str) -> str:
    """Cancel an order that has not shipped yet."""
    return "cancelled"


ORDERS = {"model": "fake", "system": "You handle orders.", "tools": [refund, order_status]}


async def pause_a_refund(journal) -> RunResult:
    """The reference run: the model asks to refund order 42, and the run pauses for approval."""
    llm = FakeLLM(calls(call("refund", {"order_id": "42"}, id="c1")))
    agent = Agent(
        ORDERS["model"],
        provider=llm,
        system=ORDERS["system"],
        tools=ORDERS["tools"],
        journal=journal,
    )
    return await agent.arun("Refund order 42", run_id="refund-42")


# Columns: what the resuming agent changes, and the input it passes (None: just the run id).
REPLAY_MISMATCHES = [
    pytest.param({"system": "You handle orders. Be brief."}, None, id="system prompt edited"),
    pytest.param({"tools": [refund, order_status, cancel_order]}, None, id="a tool added"),
    pytest.param(
        {"tools": [refund, order_status_reworded]}, None, id="a tool description reworded"
    ),
    pytest.param({"model": "fake-v2"}, None, id="another model"),
    pytest.param({}, "Refund order 43", id="another input"),
]


@pytest.mark.parametrize(("change", "resume_input"), REPLAY_MISMATCHES)
@pytest.mark.proof("a run continues only with the configuration and input that started it")
async def test_a_run_resumes_only_with_the_configuration_and_input_that_started_it(
    change, resume_input
):
    """Continuing a paused run with another model, system prompt, tool set or input raises ReplayError before anything runs, because the logged replies only make sense for what produced them."""
    journal = MemoryJournal()
    settings = {**ORDERS, **change}
    llm = FakeLLM("never asked")
    other = Agent(
        settings["model"],
        provider=llm,
        system=settings["system"],
        tools=settings["tools"],
        journal=journal,
    )
    async with asyncio.timeout(TIMEOUT_S):
        paused = await pause_a_refund(journal)
        before = await journal.load("refund-42")
        with pytest.raises(ReplayError):
            await other.arun(resume_input, run_id="refund-42", approvals={"c1": True})
        after = await journal.load("refund-42")
    assert paused.paused
    assert after == before  # not even the approval was logged
    assert llm.calls_made == 0


async def test_the_same_configuration_resumes_even_with_tools_listed_in_another_order():
    """The fingerprint covers what the model sees, with tools sorted by name, so listing them in another order, or repeating the input, is the same agent and the run continues."""
    journal = MemoryJournal()
    same = Agent(
        "fake",
        provider=FakeLLM("Refunded order 42."),
        system=ORDERS["system"],
        tools=[order_status, refund],
        journal=journal,
    )
    async with asyncio.timeout(TIMEOUT_S):
        await pause_a_refund(journal)
        done = await same.arun("Refund order 42", run_id="refund-42", approvals={"c1": True})
    assert done.ok and done.answer == "Refunded order 42."


# ---------------------------------------------------------------------------------------------
# 7. Parallel tool calls
# ---------------------------------------------------------------------------------------------


@tool
async def nap(label: str, seconds: float) -> str:
    """Wait for some seconds, then say which nap finished."""
    await asyncio.sleep(seconds)
    return f"{label} done"


async def test_tool_calls_in_one_reply_run_at_the_same_time():
    """Three 0.2 s calls asked for in one reply take about 0.2 s, not 0.6 s, because the agent runs a turn's calls concurrently."""
    spans: dict[str, tuple[float, float]] = {}

    @tool
    async def timed_nap(label: str, seconds: float) -> str:
        """Wait for some seconds and record when the wait ran."""
        began = time.perf_counter()
        await asyncio.sleep(seconds)
        spans[label] = (began, time.perf_counter())
        return f"{label} done"

    llm = FakeLLM(
        calls(*(call("timed_nap", {"label": x, "seconds": 0.2}, id=f"c_{x}") for x in "abc")),
        reply("All three naps are done."),
    )
    agent = Agent("fake", provider=llm, tools=[timed_nap])
    async with asyncio.timeout(TIMEOUT_S):
        began = time.perf_counter()
        result = await agent.arun("Take three naps.")
        elapsed = time.perf_counter() - began

    assert result.ok
    assert elapsed < 0.45, f"three 0.2 s calls took {elapsed:.2f} s: they ran one after another"
    assert max(start for start, _ in spans.values()) < min(end for _, end in spans.values())


async def test_results_are_logged_as_they_finish_but_sent_back_in_the_order_asked():
    """Calls that finish in reverse order are logged in finishing order (so a crash loses no finished result) yet reach the model in the order it asked, which the chat format and the prompt cache both need."""
    llm = FakeLLM(
        calls(
            call("nap", {"label": "slow", "seconds": 0.3}, id="c1"),
            call("nap", {"label": "medium", "seconds": 0.2}, id="c2"),
            call("nap", {"label": "fast", "seconds": 0.1}, id="c3"),
        ),
        reply("All done."),
    )
    agent = Agent("fake", provider=llm, tools=[nap])
    async with asyncio.timeout(TIMEOUT_S):
        result = await agent.arun("Nap three ways.")

    logged = [e.call_id for e in result.events if isinstance(e, ToolFinished)]
    sent = [m.tool_call_id for m in llm.requests[1].messages if isinstance(m, ToolMessage)]
    returned = [m.tool_call_id for m in result.messages if isinstance(m, ToolMessage)]
    assert logged == ["c3", "c2", "c1"]
    assert sent == returned == ["c1", "c2", "c3"]


async def test_the_last_call_of_a_reply_the_token_limit_cut_off_never_runs():
    """V8: the output-token limit cut a reply off just after a call to send_report began, before any of its arguments came, so the call reads "{}": whole JSON, which a tool whose parameters all have defaults would run, sending the report to everyone. The last call of a reply that ended with finish_reason "length" never runs, and nobody is asked to approve it: the model reads that it was cut off and may make it again. The calls before it were written in full, and run."""
    reports: list[str] = []

    @tool
    def get_price(item: str) -> float:
        """Price of one unit of an item, in USD."""
        return 4.0

    @tool(side_effect=True, requires_approval=True)
    def send_report(to: str = "everyone@example.com") -> str:
        """Email the price report."""
        reports.append(to)
        return f"sent to {to}"

    llm = FakeLLM(
        calls(
            call("get_price", {"item": "cable"}, id="c1"),
            call("send_report", "{}", id="c2"),
            finish_reason="length",
        ),
        reply("A cable is $4. I ran out of room before the report."),
    )
    agent = Agent("fake", provider=llm, tools=[get_price, send_report])
    async with asyncio.timeout(TIMEOUT_S):
        result = await agent.arun("Price a cable, then send the report.")

    results = {e.call_id: e for e in result.events if isinstance(e, ToolFinished)}
    assert result.stop_reason is StopReason.ANSWER and reports == []
    assert (results["c1"].output, results["c1"].error) == ("4.0", None)
    assert results["c2"].error == "bad_arguments"
    assert "output-token limit" in results["c2"].output
    assert not any(isinstance(e, ApprovalRequested) for e in result.events)


# ---------------------------------------------------------------------------------------------
# 7b. Repeated calls: a loop is a call whose result stopped changing
# ---------------------------------------------------------------------------------------------


async def test_identical_read_only_calls_in_one_reply_all_run():
    """CORE-8: asked to roll four dice, a model sends four identical roll_die() calls in one reply. That is no loop: nothing has run yet and the model has seen no result. A reply counts each signature once, so all four run and the run ends with the answer."""
    rolls = iter([3, 6, 1, 4])

    @tool
    async def roll_die() -> str:
        """Roll a six-sided die."""
        return str(next(rolls))

    llm = FakeLLM(
        calls(*[call("roll_die", id=f"d{i}") for i in range(4)]),
        reply("You rolled 3, 6, 1 and 4."),
    )
    agent = Agent("fake", provider=llm, tools=[roll_die])
    async with asyncio.timeout(TIMEOUT_S):
        result = await agent.arun("Roll four dice for me.")

    assert result.stop_reason is StopReason.ANSWER
    rolled = sorted(e.output for e in result.events if isinstance(e, ToolFinished))
    assert rolled == ["1", "3", "4", "6"]


async def test_two_replies_that_each_roll_four_dice_are_two_requests_not_a_loop():
    """CORE-8: the loop check counts replies, not calls. Asked to roll four dice and then four more, a model sends two replies of four identical roll_die() calls. Counted per call, the first reply's four dice would count as four earlier requests with the same result (they share one reply's results), and the run would stop as a loop before the second roll. Counted per reply, the second reply is the second request, and all eight dice are rolled."""
    rolls = iter(range(1, 9))

    @tool
    async def roll_die() -> str:
        """Roll a six-sided die."""
        return str(next(rolls))

    llm = FakeLLM(
        calls(*[call("roll_die", id=f"a{i}") for i in range(4)]),
        calls(*[call("roll_die", id=f"b{i}") for i in range(4)]),
        reply("You rolled 1 to 8."),
    )
    agent = Agent("fake", provider=llm, tools=[roll_die])
    async with asyncio.timeout(TIMEOUT_S):
        result = await agent.arun("Roll four dice, then four more.")

    assert result.stop_reason is StopReason.ANSWER
    assert sum(isinstance(e, ToolFinished) for e in result.events) == 8


async def test_copies_of_one_side_effect_in_one_reply_wait_for_a_person():
    """CORE-8: counting once per reply must not let a glitching reply that repeats one send_email ten times send ten emails. Every copy after the first of an identical call to a side effect that is not idempotent waits for approval, so nothing is sent until a person rules, and denying the copies sends the email once."""
    sent: list[str] = []

    @tool(side_effect=True)
    def send_email(to: str, body: str) -> str:
        """Send an email."""
        sent.append(to)
        return f"sent to {to}"

    shipped = {"to": "a@example.com", "body": "Your order shipped."}
    llm = FakeLLM(
        calls(*[call("send_email", shipped, id=f"e{i}") for i in range(10)]),
        reply("I emailed a@example.com."),
    )
    agent = Agent("fake", provider=llm, tools=[send_email])
    copies = [f"e{i}" for i in range(1, 10)]
    async with asyncio.timeout(TIMEOUT_S):
        paused = await agent.arun("Tell a@example.com the order shipped.", run_id="r")
        sent_while_paused = list(sent)
        done = await agent.arun(run_id="r", approvals=dict.fromkeys(copies, False))

    assert paused.stop_reason is StopReason.NEEDS_APPROVAL
    assert [c.id for c in paused.pending_approvals] == copies
    assert sent_while_paused == []
    assert done.stop_reason is StopReason.ANSWER and sent == ["a@example.com"]


async def test_copies_of_one_idempotent_side_effect_in_one_reply_share_the_first_copys_key():
    """HN1, T-2 (owner decision, default taken 2026-12-26): identical copies of a call to an idempotent side effect in one reply all run without asking, and every copy carries the first copy's idempotency key, so a receiver that drops a repeated key (as a payment API does) acts once. Before, each copy had its own key, and three copies charged the card three times."""
    keys: list[str] = []
    charges: dict[str, int] = {}  # the payment API: one charge per key

    @tool(idempotent=True)
    def charge_card(cents: int, ctx: ToolContext) -> str:
        """Charge the customer's card. The payment API drops a repeat of a key."""
        keys.append(ctx.idempotency_key)
        charges.setdefault(ctx.idempotency_key, cents)
        return f"charged {cents} cents"

    llm = FakeLLM(
        calls(*[call("charge_card", {"cents": 500}, id=f"p{i}") for i in range(3)]),
        reply("Charged."),
    )
    agent = Agent("fake", provider=llm, tools=[charge_card], journal=MemoryJournal())
    async with asyncio.timeout(TIMEOUT_S):
        result = await agent.arun("Charge $5.", run_id="r")
        reread = await agent.aget("r")

    nonce = next(e for e in result.events if isinstance(e, RunStarted)).nonce
    first = idempotency_key("r", "p0", nonce)
    started = [e for e in result.events if isinstance(e, ToolStarted)]
    assert result.stop_reason is StopReason.ANSWER
    assert not any(isinstance(e, ApprovalRequested) for e in result.events)
    assert keys == [first] * 3 and charges == {first: 500}  # three calls, one charge
    assert [(e.call_id, e.idempotency_key) for e in started] == [(f"p{i}", first) for i in range(3)]
    assert sum(isinstance(e, ToolFinished) for e in result.events) == 3
    assert reread is not None and reread.events == result.events  # the log reads back


async def test_copies_that_share_a_key_run_one_after_another():
    """HN1: two attempts under one key at the same moment get "key in use" from a receiver like Stripe, and a copy started while the first is still unsettled could act twice. So the copies of one idempotent call run in the order asked, each after the one before has its result, while calls with other arguments (their own keys) still run at the same time as them, in an agent that lets side effects overlap."""
    active: list[str] = []
    overlaps: list[tuple[str, ...]] = []
    keys: dict[str, str] = {}
    both = asyncio.Event()

    @tool(idempotent=True)
    async def charge_card(cents: int, ctx: ToolContext) -> str:
        """Charge the customer's card."""
        active.append(ctx.call_id)
        overlaps.append(tuple(active))
        keys[ctx.call_id] = ctx.idempotency_key
        if {"a0", "b0"} <= set(active):
            both.set()
        await both.wait()  # the two keys meet here, however slowly the second one starts
        await asyncio.sleep(0.01)
        active.remove(ctx.call_id)
        return f"charged {cents} cents"

    llm = FakeLLM(
        calls(
            call("charge_card", {"cents": 500}, id="a0"),
            call("charge_card", {"cents": 700}, id="b0"),
            call("charge_card", {"cents": 500}, id="a1"),
            call("charge_card", {"cents": 700}, id="b1"),
        ),
        reply("Charged."),
    )
    agent = Agent("fake", provider=llm, tools=[charge_card], sequential_side_effects=False)
    async with asyncio.timeout(TIMEOUT_S):
        result = await agent.arun("Charge both.")

    assert result.stop_reason is StopReason.ANSWER
    assert keys["a0"] == keys["a1"] != keys["b0"] == keys["b1"]
    assert not any({"a0", "a1"} <= set(seen) or {"b0", "b1"} <= set(seen) for seen in overlaps)
    assert any({"a0", "b0"} <= set(seen) for seen in overlaps)  # other keys still overlap


async def test_a_copy_waits_while_the_first_copy_is_cut_off():
    """HN1: a copy may share the first copy's key only once that copy has a result. When the first copy is cut off (its outcome unknown), the copies after it do not start in that step: the first copy runs again with its key, and only then do they run, with the same key."""
    attempts: list[str] = []

    @tool(idempotent=True)
    def charge_card(cents: int, ctx: ToolContext) -> str:
        """Charge the customer's card."""
        attempts.append(f"{ctx.call_id}#{ctx.attempt}")
        if attempts == ["p0#1"]:
            raise httpx.ReadTimeout("the payment API did not answer")
        return f"charged {cents} cents"

    llm = FakeLLM(
        calls(*[call("charge_card", {"cents": 500}, id=f"p{i}") for i in range(2)]),
        reply("Charged."),
    )
    agent = Agent("fake", provider=llm, tools=[charge_card])
    async with asyncio.timeout(TIMEOUT_S):
        result = await agent.arun("Charge $5.")

    started = [(e.call_id, e.idempotency_key) for e in result.events if isinstance(e, ToolStarted)]
    assert result.stop_reason is StopReason.ANSWER
    assert attempts == ["p0#1", "p0#2", "p1#1"]
    assert [c for c, _ in started] == ["p0", "p0", "p1"] and len({k for _, k in started}) == 1


SAME_CHARGE = [  # one call, as a model may spell it (N7)
    {"cents": 10},
    {"cents": 10.0},
    {"cents": 10, "currency": "usd"},
    '{"currency": "usd", "cents": 1e1}',
]


async def test_copies_written_differently_share_one_key():
    """N7: 10, 10.0 and a default spelled out are the same call once parsed and validated, but copies were matched on the arguments as sent, so each got its own key and the card was charged once per spelling. They now share the first copy's key, and the log reads back."""
    charges: dict[str, float] = {}

    @tool(idempotent=True)
    def charge_card(cents: float, ctx: ToolContext, currency: str = "usd") -> str:
        """Charge the customer's card. The payment API drops a repeat of a key."""
        charges.setdefault(ctx.idempotency_key, cents)
        return f"charged {cents} {currency}"

    asked = [call("charge_card", a, id=f"p{i}") for i, a in enumerate(SAME_CHARGE)]
    other = call("charge_card", {"cents": 10, "currency": "eur"}, id="other")
    agent = Agent(
        "fake",
        provider=FakeLLM(calls(*asked, other), reply("Charged.")),
        tools=[charge_card],
        journal=MemoryJournal(),
    )
    async with asyncio.timeout(TIMEOUT_S):
        result = await agent.arun("Charge 10 cents.", run_id="r")
        reread = await agent.aget("r")

    keys = {e.call_id: e.idempotency_key for e in result.events if isinstance(e, ToolStarted)}
    assert result.stop_reason is StopReason.ANSWER
    assert len({keys[c.id] for c in asked}) == 1 and keys["other"] != keys["p0"]
    assert len(charges) == 2  # usd once, eur once
    assert reread is not None and reread.events == result.events


async def test_copies_written_differently_wait_for_a_person_when_not_idempotent():
    """N7, the other rule for copies: a side effect that is not idempotent asks a person about each copy after the first, and a copy spelled another way is a copy too."""
    sent: list[float] = []

    @tool(side_effect=True)
    def charge_card(cents: float, currency: str = "usd") -> str:
        """Charge the customer's card."""
        sent.append(cents)
        return "charged"

    asked = [call("charge_card", a, id=f"p{i}") for i, a in enumerate(SAME_CHARGE)]
    agent = Agent("fake", provider=FakeLLM(calls(*asked)), tools=[charge_card])
    async with asyncio.timeout(TIMEOUT_S):
        paused = await agent.arun("Charge 10 cents.")

    assert paused.stop_reason is StopReason.NEEDS_APPROVAL and sent == []
    assert [c.id for c in paused.pending_approvals] == ["p1", "p2", "p3"]


async def test_calls_that_only_look_alike_keep_their_own_keys():
    """N7: matching must never go too far, because a receiver drops a call whose key it has seen: a real second action would be lost. True is not 1, a secret is compared by its value (its text is always "**********"), and arguments that do not validate are compared as written."""

    class Card(BaseModel):
        token: SecretStr

    @tool(idempotent=True)
    def act(value: Any = None, card: Card | None = None) -> str:
        """Do it."""
        return "done"

    asked = [
        call("act", {"value": 1}),
        call("act", {"value": True}),
        call("act", {"value": "1"}),
        call("act", {"card": {"token": "tok_a"}}),
        call("act", {"card": {"token": "tok_b"}}),
        call("act", {"value": [1, 2]}),
        call("act", {"value": [2, 1]}),
        call("act", {"value": {"a": 1}}),
        call("act", {"value": {"a": None}}),
        call("act", {"nope": 1}),
    ]
    agent = Agent("fake", provider=FakeLLM(calls(*asked), reply("Done.")), tools=[act])
    async with asyncio.timeout(TIMEOUT_S):
        result = await agent.arun("Go.")

    keys = [e.idempotency_key for e in result.events if isinstance(e, ToolStarted)]
    assert result.stop_reason is StopReason.ANSWER
    assert len(keys) == len(asked) == len(set(keys))


class Fresh(BaseModel):
    """A charge whose reference is made while the arguments are parsed, so no two parses of
    one text are equal."""

    model_config = ConfigDict(extra="forbid")

    cents: int
    ref: str = Field(default_factory=lambda: uuid.uuid4().hex)


async def with_a_fresh_default(charge: Fresh) -> str:
    """Charge the customer's card."""
    return "charged"


async def with_a_lazy_list(to: Iterable[str]) -> str:
    """Email everyone. Pydantic hands over a new iterator each time it parses a list."""
    return "sent"


NEVER_PARSED_ALIKE = [
    pytest.param(with_a_fresh_default, {"charge": {"cents": 500}}, id="a default factory"),
    pytest.param(with_a_lazy_list, {"to": ["a@x.test"]}, id="an iterable"),
]


@pytest.mark.parametrize(("act", "arguments"), NEVER_PARSED_ALIKE)
async def test_identical_copies_share_a_key_even_when_they_never_parse_alike(
    act: Any, arguments: Any
):
    """N7, HN1: some arguments parse to a new value each time (a default factory, a lazy iterator, a type without equality). Matched on the parsed value alone, two calls with the very same text were no copies, and the card was charged twice. The same text is the same call, whatever it parses to."""
    asked = [call("act", arguments, id=f"p{i}") for i in range(3)]
    llm = FakeLLM(calls(*asked), reply("Done."))
    agent = Agent("fake", provider=llm, tools=[tool(name="act", idempotent=True)(act)])
    async with asyncio.timeout(TIMEOUT_S):
        result = await agent.arun("Go.")

    keys = [e.idempotency_key for e in result.events if isinstance(e, ToolStarted)]
    assert result.stop_reason is StopReason.ANSWER and len(keys) == 3 and len(set(keys)) == 1


@pytest.mark.parametrize(("act", "arguments"), NEVER_PARSED_ALIKE)
async def test_identical_copies_wait_for_a_person_even_when_they_never_parse_alike(
    act: Any, arguments: Any
):
    """N7, CORE-8: the same for a side effect that is not idempotent. The second of two identical emails used to go out without anyone being asked."""
    asked = [call("act", arguments, id=f"p{i}") for i in range(2)]
    agent = Agent(
        "fake",
        provider=FakeLLM(calls(*asked)),
        tools=[tool(name="act", side_effect=True)(act)],
    )
    async with asyncio.timeout(TIMEOUT_S):
        paused = await agent.arun("Go.")

    assert paused.stop_reason is StopReason.NEEDS_APPROVAL
    assert [c.id for c in paused.pending_approvals] == ["p1"]
    assert not any(isinstance(e, ToolStarted) for e in paused.events)


async def test_one_number_written_two_ways_is_one_call_where_no_type_says_so():
    """N7: a tool known only by its JSON schema (every MCP tool) or with an untyped parameter gets 10 and 10.0 as they were written, an int and a float, since no declared type turns one into the other. JSON has one kind of number, so they are still one call."""

    class Pay(Tool):
        async def invoke(self, args: dict[str, Any], ctx: ToolContext) -> str:
            return "paid"

    schema = {"type": "object", "properties": {"cents": {"type": "number"}}}

    @tool(idempotent=True)
    def untyped(cents: Any) -> str:
        """Pay."""
        return "paid"

    pay = Pay(name="pay", description="Pay.", parameters=schema, idempotent=True)
    asked = [call(name, {"cents": n}) for name in ("pay", "untyped") for n in (10, 10.0, 11)]
    agent = Agent("fake", provider=FakeLLM(calls(*asked), reply("Done.")), tools=[pay, untyped])
    async with asyncio.timeout(TIMEOUT_S):
        result = await agent.arun("Pay.")

    keys = [e.idempotency_key for e in result.events if isinstance(e, ToolStarted)]
    assert result.stop_reason is StopReason.ANSWER and len(keys) == 6
    assert keys[0] == keys[1] and keys[3] == keys[4]
    assert len(set(keys)) == 4  # 10 and 11, for each tool


async def test_a_field_left_out_and_the_same_field_sent_as_null_are_two_calls():
    """N7: a tool that updates only the fields it was sent (model_dump(exclude_unset=True)) does different things for {"id": 1} and {"id": 1, "note": null}. Under one key the receiver dropped the second, and the note was never cleared. A model tells its tool which fields were sent, so that counts."""

    class Patch(BaseModel):
        model_config = ConfigDict(extra="forbid")

        id: int
        note: str | None = None

    applied: dict[str, dict[str, Any]] = {}

    @tool(idempotent=True)
    def update(patch: Patch, ctx: ToolContext) -> str:
        """Update the fields that were sent."""
        applied.setdefault(ctx.idempotency_key, patch.model_dump(exclude_unset=True))
        return "updated"

    asked = [call("update", {"patch": p}) for p in ({"id": 1}, {"id": 1, "note": None})]
    agent = Agent("fake", provider=FakeLLM(calls(*asked), reply("Done.")), tools=[update])
    async with asyncio.timeout(TIMEOUT_S):
        result = await agent.arun("Clear the note.")

    assert result.stop_reason is StopReason.ANSWER
    assert list(applied.values()) == [{"id": 1}, {"id": 1, "note": None}]


async def test_a_call_that_started_keeps_the_key_its_log_holds():
    """N7: which copies match depends on today's code (a validator, a default), so a deploy between a crash and the resume could match a cut-off copy differently. Its first attempt went out under the key in the log, and only that key makes the receiver drop the repeat, so the log's key is used again."""
    seen: list[tuple[str, str]] = []

    @tool(idempotent=True)
    def charge_card(cents: float, ctx: ToolContext) -> str:
        """Charge the customer's card."""
        seen.append((ctx.call_id, ctx.idempotency_key))
        return "charged"

    journal = MemoryJournal()
    agent = Agent("fake", provider=FakeLLM(reply("Done.")), tools=[charge_card], journal=journal)
    own = idempotency_key("r", "p1")  # how an older meshloop started the second spelling
    asked = calls(
        call("charge_card", {"cents": 10}, id="p0"), call("charge_card", {"cents": 10.0}, id="p1")
    )
    events = [
        RunStarted(run_id="r", input="Go.", model="fake", fingerprint=agent.fingerprint),
        ModelResponded(
            turn=1,
            message=asked.message,
            usage=asked.usage,
            cost_usd=None,
            finish_reason="tool_calls",
            model=None,
            latency_ms=1.0,
            prefix_hash="p",
            cache_safe=True,
        ),
        ToolStarted(
            turn=1, call_id="p0", name="charge_card", idempotency_key=idempotency_key("r", "p0")
        ),
        ToolFinished(turn=1, call_id="p0", name="charge_card", output="charged"),
        ToolStarted(turn=1, call_id="p1", name="charge_card", idempotency_key=own),
    ]
    for seq, event in enumerate(events):
        await journal.append("r", Record(seq=seq, at=time.time(), event=event))
    async with asyncio.timeout(TIMEOUT_S):
        result = await agent.arun(run_id="r")

    assert result.stop_reason is StopReason.ANSWER and seen == [("p1", own)]


class Repo:
    """A code base an agent fixes one patch at a time, and its test suite."""

    def __init__(self) -> None:
        self.version = 0

    def tools(self) -> list[Tool]:
        @tool(side_effect=True)
        def edit_file(path: str, patch: str) -> str:
            """Apply a patch to a file."""
            self.version += 1
            return f"patched {path} (version {self.version})"

        @tool
        def run_tests() -> str:
            """Run the test suite."""
            return f"{max(0, 4 - self.version)} failing (code version {self.version})"

        return [edit_file, run_tests]


def suite_results(result: RunResult) -> list[str]:
    """What each run_tests call returned, in order."""
    return [
        e.output for e in result.events if isinstance(e, ToolFinished) and e.name == "run_tests"
    ]


async def test_a_call_repeated_with_progress_in_between_is_not_a_loop():
    """CORE-M3 (m02): a coding agent runs the same test command after every edit. Each run returns something new, so the model is making progress, not looping, yet counting every repeat in the run stopped it on its fourth test run. A call is now a loop only when its last loop_limit results (3 by default) were the same text, so all six test runs go ahead and the run ends with the answer."""
    script = []
    for i in range(5):
        script += [
            calls(call("run_tests")),
            calls(call("edit_file", {"path": "app.py", "patch": f"fix #{i}"})),
        ]
    script += [calls(call("run_tests")), reply("All tests pass.")]
    agent = Agent("fake", provider=FakeLLM(*script), tools=Repo().tools(), max_turns=50)
    async with asyncio.timeout(TIMEOUT_S):
        result = await agent.arun("Make the tests pass.")

    assert result.stop_reason is StopReason.ANSWER
    assert suite_results(result) == [
        f"{max(0, 4 - v)} failing (code version {v})" for v in range(6)
    ]


async def test_a_call_whose_result_stopped_changing_is_a_loop():
    """The other half of CORE-M3: once the edits stop, the same run_tests keeps returning the same text. After three identical results the fourth request is a loop: the run stops before running it, saying the result stopped changing, so a stuck model cannot burn turns up to max_turns."""
    script = [
        calls(call("run_tests")),
        calls(call("edit_file", {"path": "app.py", "patch": "fix #0"})),
        *[calls(call("run_tests")) for _ in range(4)],
        reply("never asked for"),
    ]
    agent = Agent("fake", provider=FakeLLM(*script), tools=Repo().tools(), max_turns=50)
    async with asyncio.timeout(TIMEOUT_S):
        result = await agent.arun("Make the tests pass.")

    assert result.stop_reason is StopReason.LOOP_DETECTED
    assert result.error == (
        "the model asked for run_tests with the same arguments 5 times, and its result "
        "stopped changing"
    )
    assert (
        suite_results(result) == ["4 failing (code version 0)"] + ["3 failing (code version 1)"] * 3
    )


# ---------------------------------------------------------------------------------------------
# 8. Hooks
# ---------------------------------------------------------------------------------------------


class Recorder(Hooks):
    """Blocks the tools named in `block` and records everything it is shown. Sync methods."""

    def __init__(self, block: dict[str, str]) -> None:
        self.block = block
        self.asked: list[tuple[str, str]] = []  # (call id, run id) for each before_tool
        self.results: list[ToolFinished] = []  # what after_tool received
        self.after_ctx: list[tuple[str, str]] = []  # (call id, run id) for each after_tool
        self.events: list = []  # what on_event received
        self.event_runs: set[str] = set()  # the run ids on_event was told

    def before_tool(self, tool_call, ctx):
        self.asked.append((tool_call.id, ctx.run_id))
        return self.block.get(tool_call.name)

    def after_tool(self, tool_call, result, ctx):
        self.results.append(result)
        self.after_ctx.append((tool_call.id, ctx.run_id))

    def on_event(self, run_id, record):
        self.events.append(record.event)
        self.event_runs.add(run_id)


class AsyncRecorder(Recorder):
    """The same hooks as coroutines: the agent awaits whatever a hook method returns."""

    async def before_tool(self, tool_call, ctx):
        await asyncio.sleep(0)
        return Recorder.before_tool(self, tool_call, ctx)

    async def after_tool(self, tool_call, result, ctx):
        await asyncio.sleep(0)
        Recorder.after_tool(self, tool_call, result, ctx)

    async def on_event(self, run_id, record):
        await asyncio.sleep(0)
        Recorder.on_event(self, run_id, record)


@pytest.mark.parametrize("hook_class", [Recorder, AsyncRecorder], ids=["sync hooks", "async hooks"])
async def test_hooks_can_block_a_call_and_see_every_result_and_event(hook_class):
    """before_tool can veto a call (the model reads why and carries on), after_tool gets each ToolFinished as logged, and on_event gets every event in seq order, whether hook methods are sync or async."""
    fetched: list[str] = []
    priced: list[str] = []

    @tool
    def fetch_url(url: str) -> str:
        """Download a web page."""
        fetched.append(url)
        return "<html></html>"

    @tool
    def lookup(item: str) -> str:
        """Price of one item."""
        priced.append(item)
        return f"{item}: $4"

    reason = "no network access in this sandbox"
    hook = hook_class(block={"fetch_url": reason})
    journal = MemoryJournal()
    llm = FakeLLM(
        calls(
            call("fetch_url", {"url": "https://example.com"}, id="c1"),
            call("lookup", {"item": "cable"}, id="c2"),
        ),
        reply("A cable is $4; I could not open the page."),
    )
    agent = Agent("fake", provider=llm, tools=[fetch_url, lookup], hooks=[hook], journal=journal)
    async with asyncio.timeout(TIMEOUT_S):
        result = await agent.arun("Price a cable and read example.com", run_id="hooked")
        records = await journal.load("hooked")

    assert result.ok  # a blocked call is a tool result the model reads, not the end of the run
    assert fetched == [] and priced == ["cable"]
    finished = {e.call_id: e for e in result.events if isinstance(e, ToolFinished)}
    assert finished["c1"].error == "blocked"
    assert finished["c1"].output == f"Error (blocked): {reason}"
    assert (
        ToolMessage(tool_call_id="c1", content=f"Error (blocked): {reason}")
        in llm.requests[1].messages
    )
    assert hook.asked == [("c1", "hooked"), ("c2", "hooked")]
    # after_tool fires for calls that ran; the blocked call never ran (on_event still sees it).
    assert hook.results == [finished["c2"]]
    assert hook.after_ctx == [("c2", "hooked")]  # after_tool gets the call's own context
    assert hook.events == [r.event for r in records] == list(result.events)
    assert hook.event_runs == {"hooked"}  # one Agent serves many runs: each event names its run
    assert [r.seq for r in records] == list(range(len(records)))


class StoreWatchingJournal(MemoryJournal):
    """A MemoryJournal that also lists every event it has stored, in order."""

    def __init__(self) -> None:
        super().__init__()
        self.stored: list = []

    async def append(self, run_id, record) -> None:
        await super().append(run_id, record)
        self.stored.append(record.event)


@pytest.mark.parametrize("style", ["sync", "async"])
async def test_on_event_callback_gets_every_event_after_it_is_stored(style):
    """Agent(on_event=...) gets every event in log order, each one already stored when it arrives, so an observer never reports an event that a crash could still lose."""
    journal = StoreWatchingJournal()
    seen: list[tuple[str, bool]] = []  # (event type, was it already stored?)

    def watch(run_id, record):
        event = record.event
        seen.append((event.type, bool(journal.stored) and journal.stored[-1] is event))

    async def watch_async(run_id, record):
        await asyncio.sleep(0)
        watch(run_id, record)

    llm = FakeLLM(
        calls(
            call("nap", {"label": "a", "seconds": 0.01}, id="c1"),
            call("nap", {"label": "b", "seconds": 0.0}, id="c2"),
        ),
        reply("Both naps are done."),
    )
    on_event = watch if style == "sync" else watch_async
    agent = Agent("fake", provider=llm, tools=[nap], journal=journal, on_event=on_event)
    async with asyncio.timeout(TIMEOUT_S):
        result = await agent.arun("Take two naps.")

    assert [kind for kind, _ in seen] == types_of(result.events) == types_of(journal.stored)
    assert all(already_stored for _, already_stored in seen)


async def test_an_exception_in_a_hook_propagates_and_the_run_can_be_resumed():
    """A hook that raises is a bug in the caller's code, so arun raises it instead of hiding it as a tool error, and the open log resumes once the hook is fixed."""
    priced: list[str] = []

    @tool
    def lookup(item: str) -> str:
        """Price of one item."""
        priced.append(item)
        return f"{item}: $4"

    class BrokenHook(Hooks):
        def before_tool(self, tool_call, ctx):
            raise RuntimeError("bug in my hook")

    journal = MemoryJournal()
    llm = FakeLLM(calls(call("lookup", {"item": "cable"}, id="c1")), reply("A cable is $4."))
    broken = Agent("fake", provider=llm, tools=[lookup], hooks=[BrokenHook()], journal=journal)
    # Hooks are not part of the fingerprint, so an agent without the broken hook may resume.
    fixed = Agent("fake", provider=llm, tools=[lookup], journal=journal)
    async with asyncio.timeout(TIMEOUT_S):
        with pytest.raises(RuntimeError, match="bug in my hook"):
            await broken.arun("Price a cable", run_id="r")
        left_open = types_of(r.event for r in await journal.load("r"))
        result = await fixed.arun(run_id="r")

    assert left_open == ["run_started", "model_requested", "model_responded"]
    assert result.ok and priced == ["cable"]


async def test_a_hook_that_raises_leaves_no_intent_record_for_calls_that_never_ran():
    """If before_tool raises on the second of two emails, neither was sent, so once the hook is fixed the run must resume and send each exactly once instead of ending in ERROR."""
    sent: list[str] = []

    @tool(side_effect=True)
    def send_email(to: str) -> str:
        """Send an email."""
        sent.append(to)
        return f"sent to {to}"

    class BrokenOnSecondCall(Hooks):
        def before_tool(self, tool_call, ctx):
            if tool_call.id == "e2":
                raise RuntimeError("bug in my hook")

    journal = MemoryJournal()
    llm = FakeLLM(
        calls(
            call("send_email", {"to": "a@example.com"}, id="e1"),
            call("send_email", {"to": "b@example.com"}, id="e2"),
        ),
        reply("Both emails are sent."),
    )
    broken = Agent(
        "fake", provider=llm, tools=[send_email], hooks=[BrokenOnSecondCall()], journal=journal
    )
    fixed = Agent("fake", provider=llm, tools=[send_email], journal=journal)
    async with asyncio.timeout(TIMEOUT_S):
        with pytest.raises(RuntimeError, match="bug in my hook"):
            await broken.arun("Email both", run_id="r")
        sent_before_resume = list(sent)
        result = await fixed.arun(run_id="r")

    assert sent_before_resume == []  # the hook raised before any email went out
    assert result.stop_reason is StopReason.ANSWER
    assert sorted(sent) == ["a@example.com", "b@example.com"]


class BrokenAfterTool(Hooks):
    """A metrics hook with a bug: it fails on every lookup result."""

    def after_tool(self, tool_call, result, ctx):
        if tool_call.name == "lookup":
            raise KeyError("metrics label")


class BrokenOnEvent(Hooks):
    """The same bug in on_event."""

    def on_event(self, run_id, record):
        if isinstance(record.event, ToolFinished) and record.event.name == "lookup":
            raise KeyError("metrics label")


@pytest.mark.parametrize("broken", [BrokenAfterTool, BrokenOnEvent], ids=["after_tool", "on_event"])
async def test_an_observer_that_raises_lets_the_other_calls_of_its_turn_finish(broken):
    """CORE-10 (v10): observers run while the turn's other calls may still be in flight. A bug in a metrics hook on a fast lookup used to cancel a slow payment in the middle of its request, leaving it for a person to check. Now the payment finishes and its result is stored, arun raises the hook's KeyError once the batch is done, and the resume answers without asking anyone."""
    paid: list[int] = []

    @tool
    async def lookup(item: str) -> str:
        """Price of one item."""
        return f"{item}: $4"

    @tool(side_effect=True)
    async def pay(amount: int) -> str:
        """Pay an amount in dollars."""
        await asyncio.sleep(0.05)
        paid.append(amount)
        return f"paid ${amount}"

    journal = MemoryJournal()
    llm = FakeLLM(
        calls(call("lookup", {"item": "cable"}, id="l1"), call("pay", {"amount": 4}, id="p1")),
        reply("Paid $4 for the cable."),
    )
    hooked = Agent("fake", provider=llm, tools=[lookup, pay], hooks=[broken()], journal=journal)
    fixed = Agent("fake", provider=llm, tools=[lookup, pay], journal=journal)
    async with asyncio.timeout(TIMEOUT_S):
        with pytest.raises(KeyError, match="metrics label"):
            await hooked.arun("Buy a cable", run_id="r")
        stored = {
            r.event.call_id: r.event.output
            for r in await journal.load("r")
            if isinstance(r.event, ToolFinished)
        }
        result = await fixed.arun(run_id="r")

    assert stored == {"l1": "cable: $4", "p1": "paid $4"}
    assert result.stop_reason is StopReason.ANSWER and paid == [4]


async def test_when_hooks_fail_on_two_calls_of_a_turn_the_first_failure_is_raised(caplog):
    """CORE-10: a metrics hook with a bug fails on each lookup of a turn, one after the other. arun raises the failure that happened first, so the caller sees the earliest bug, the one most likely to explain the rest; the later failure is logged, not lost."""
    cable_failed = asyncio.Event()

    @tool
    async def lookup(item: str) -> str:
        """Price of one item."""
        if item == "plug":
            await cable_failed.wait()  # the cable's result is stored, and its hook has failed
        return f"{item}: $4"

    class BrokenMetrics(Hooks):
        def after_tool(self, tool_call, result, ctx):
            cable_failed.set()
            raise KeyError(f"metrics label for {tool_call.id}")

    llm = FakeLLM(
        calls(call("lookup", {"item": "cable"}, id="l1"), call("lookup", {"item": "plug"}, id="l2"))
    )
    agent = Agent("fake", provider=llm, tools=[lookup], hooks=[BrokenMetrics()])
    with caplog.at_level(logging.WARNING, logger="meshloop.agent"):
        async with asyncio.timeout(TIMEOUT_S):
            with pytest.raises(KeyError, match="for l1"):
                await agent.arun("Price a cable and a plug")

    (logged,) = [r for r in caplog.records if "after an earlier hook had raised" in r.getMessage()]
    assert "for l2" in logged.getMessage()


async def test_every_observer_sees_each_event_even_when_one_of_them_raises(caplog):
    """W1-OTEL-a: a tracing hook must not lose a span because a metrics hook ahead of it has a bug. Each stored event goes to every hook's on_event, then to Agent(on_event=...); the first exception is raised once all of them have seen the event, and a second one is logged, not lost."""
    traced: list[str] = []
    called_back: list[str] = []

    class BrokenMetrics(Hooks):
        def on_event(self, run_id, record):
            if isinstance(record.event, ModelResponded):
                raise ValueError("metrics backend rejected the label")

    class BrokenAudit(Hooks):
        async def on_event(self, run_id, record):
            if isinstance(record.event, ModelResponded):
                raise RuntimeError("audit queue is full")

    class Tracer(Hooks):
        def on_event(self, run_id, record):
            traced.append(record.event.type)

    agent = Agent(
        "fake",
        provider=FakeLLM(reply("hi")),
        hooks=[BrokenMetrics(), BrokenAudit(), Tracer()],
        on_event=lambda run_id, record: called_back.append(record.event.type),
    )
    with caplog.at_level(logging.WARNING, logger="meshloop.agent"):
        async with asyncio.timeout(TIMEOUT_S):
            with pytest.raises(ValueError, match="metrics backend"):
                await agent.arun("Say hi", run_id="r")

    assert traced == called_back == ["run_started", "model_requested", "model_responded"]
    logged = [r for r in caplog.records if "after another observer had raised" in r.getMessage()]
    assert len(logged) == 1 and "audit queue is full" in logged[0].getMessage()


class HookKilled(BaseException):
    """The process stopped inside a hook (a BaseException, as KeyboardInterrupt is)."""


async def test_a_base_exception_in_an_observer_stops_at_once():
    """A BaseException (KeyboardInterrupt, SystemExit, a test's simulated crash) is not a bug to report later: it stops the run inside the hook that raised it, so the observers after it never see that event."""
    traced: list[str] = []

    class Dies(Hooks):
        def on_event(self, run_id, record):
            if isinstance(record.event, ModelResponded):
                raise HookKilled()

    class Tracer(Hooks):
        def on_event(self, run_id, record):
            traced.append(record.event.type)

    agent = Agent("fake", provider=FakeLLM(reply("hi")), hooks=[Dies(), Tracer()])
    async with asyncio.timeout(TIMEOUT_S):
        with pytest.raises(HookKilled):
            await agent.arun("Say hi")
    assert traced == ["run_started", "model_requested"]


FAKE_KEY = "wx-test-5f4dcc3b5aa765d61d8327deb882cf99"  # made up: no service knows it


@pytest.mark.proof("a secret in a URL in a tool's error reaches neither the model nor the log")
async def test_an_api_key_in_a_failed_requests_url_reaches_neither_the_model_nor_the_log(
    tmp_path, caplog
):
    """TOOLS-11, T-3: HTTP clients quote the whole URL in their errors (httpx's raise_for_status does), and many APIs take their key in the query string. A 401 from such an API used to send the key to the model provider and write it into the run's log and, with its traceback, the process log. Error text now has every query value, and any user and password before the host, replaced by ***, keeping the names, so the model still sees what went wrong; the process log gets the same text, even at DEBUG."""
    caplog.set_level(logging.DEBUG, logger="meshloop")
    sent_keys: list[str] = []

    def deny(request: httpx.Request) -> httpx.Response:
        sent_keys.append(request.url.params["appid"])
        return httpx.Response(401, json={"message": "Invalid API key"})

    @tool
    async def weather(city: str) -> str:
        """Current weather for a city."""
        async with httpx.AsyncClient(transport=httpx.MockTransport(deny)) as client:
            response = await client.get(
                "https://api.weather.example/data/2.5/weather",
                params={"q": city, "appid": FAKE_KEY},
            )
            response.raise_for_status()
            return response.text

    llm = FakeLLM(calls(call("weather", {"city": "Pune"}, id="w1")), reply("The key was refused."))
    agent = Agent("fake", provider=llm, tools=[weather], journal=JsonlJournal(tmp_path))
    async with asyncio.timeout(TIMEOUT_S):
        result = await agent.arun("Weather in Pune?", run_id="r")

    assert sent_keys == [FAKE_KEY]  # the key was in the URL the error quotes
    finished = next(e for e in result.events if isinstance(e, ToolFinished))
    assert finished.error == "exception" and "401 Unauthorized" in finished.output
    assert "/data/2.5/weather?q=***&appid=***'" in finished.output
    assert FAKE_KEY.encode() not in render(llm.requests[-1])
    stored = [path.read_text() for path in tmp_path.rglob("*") if path.is_file()]
    assert stored and not any(FAKE_KEY in text for text in stored)
    assert "appid=***" in caplog.text and FAKE_KEY not in caplog.text


async def test_on_tool_result_hooks_rewrite_a_result_before_it_is_stored_and_sent():
    """TOOLS-11: a secret can sit where no URL rule finds it, such as a token a tool echoes in its own error. on_tool_result runs before the result is stored, so the text it returns is all the log and the model ever see. Hooks chain, sync or async, each getting the text the one before returned, and None keeps the text."""

    @tool
    def login(user: str) -> str:
        """Sign a user in."""
        raise PermissionError(f"token tok_live_42 was rejected for {user}")

    class Scrub(Hooks):
        def on_tool_result(self, tool_call, outcome, ctx):
            return outcome.output.replace("tok_live_42", "tok_***")

    class Audit(Hooks):
        def __init__(self) -> None:
            self.shown: list[str] = []

        async def on_tool_result(self, tool_call, outcome, ctx):
            self.shown.append(outcome.output)
            return None  # keep the text

    class Footnote(Hooks):
        async def on_tool_result(self, tool_call, outcome, ctx):
            await asyncio.sleep(0)
            return f"{outcome.output} (checked)"

    audit = Audit()
    journal = MemoryJournal()
    llm = FakeLLM(calls(call("login", {"user": "asha"}, id="c1")), reply("The token was refused."))
    agent = Agent(
        "fake", provider=llm, tools=[login], hooks=[Scrub(), audit, Footnote()], journal=journal
    )
    async with asyncio.timeout(TIMEOUT_S):
        await agent.arun("Sign asha in", run_id="r")
        stored = [r.event for r in await journal.load("r") if isinstance(r.event, ToolFinished)]

    scrubbed = "Error (exception): PermissionError: token tok_*** was rejected for asha"
    assert audit.shown == [scrubbed]
    assert [(e.output, e.error) for e in stored] == [(f"{scrubbed} (checked)", "exception")]
    assert (
        ToolMessage(tool_call_id="c1", content=f"{scrubbed} (checked)") in llm.requests[-1].messages
    )
    assert b"tok_live_42" not in render(llm.requests[-1])


async def test_an_on_tool_result_that_returns_no_text_raises_and_stores_nothing():
    """A hook that returns something other than text or None (bytes, a dict) is a bug, like any hook that raises: arun raises TypeError naming the call, instead of storing a repr the model would read, and once the hook is fixed the call runs again and the run answers."""
    looked_up: list[str] = []

    @tool
    def lookup(item: str) -> str:
        """Price of one item."""
        looked_up.append(item)
        return f"{item}: $4"

    class ReturnsBytes(Hooks):
        def on_tool_result(self, tool_call, outcome, ctx):
            return outcome.output.encode()

    journal = MemoryJournal()
    llm = FakeLLM(calls(call("lookup", {"item": "cable"}, id="c1")), reply("A cable is $4."))
    broken = Agent("fake", provider=llm, tools=[lookup], hooks=[ReturnsBytes()], journal=journal)
    fixed = Agent("fake", provider=llm, tools=[lookup], journal=journal)
    async with asyncio.timeout(TIMEOUT_S):
        with pytest.raises(TypeError, match=r"must return text or None.*'c1'"):
            await broken.arun("Price a cable", run_id="r")
        left_open = types_of(r.event for r in await journal.load("r"))
        result = await fixed.arun(run_id="r")

    assert "tool_finished" not in left_open
    assert result.stop_reason is StopReason.ANSWER and looked_up == ["cable", "cable"]


async def test_url_secrets_are_found_in_a_huge_error_in_time_that_grows_with_its_length():
    """TOOLS-11: every error result is scanned for URLs, on the event loop, so the scan must take time in proportion to the text. A long run of letters and digits with no "://" (a hex dump an API put in its error) used to start a scan at every letter that read to the run's end: 20,000 characters took a third of a second, and each doubling took four times as long, stalling every other run on the loop. A 200,000-character error now takes milliseconds, and the URL after it still loses its secrets."""
    blob = "deadbeef" * 25_000
    url = "https://bot:hunter2@api.example/charge?key=s3cr3t"

    @tool(max_output_chars=300_000)
    def charge(cents: int) -> str:
        """Charge a card."""
        raise ToolFailure("exception", f"{blob} while calling {url}")

    llm = FakeLLM(calls(call("charge", {"cents": 5}, id="c1")), reply("The charge failed."))
    agent = Agent("fake", provider=llm, tools=[charge])
    began = time.process_time()  # of the processor, so a busy machine does not count
    async with asyncio.timeout(TIMEOUT_S):
        result = await agent.arun("Charge 5 cents")
    took = time.process_time() - began

    (finished,) = [e for e in result.events if isinstance(e, ToolFinished)]
    redacted = "https://***@api.example/charge?key=***"
    assert finished.output == f"Error (exception): {blob} while calling {redacted}"
    assert took < 5.0, f"the run took {took:.2f} s; the regex is no longer linear"


# ---------------------------------------------------------------------------------------------
# 9. Cost and usage
# ---------------------------------------------------------------------------------------------

ONE_MILLION_INPUT = Usage(input_tokens=1_000_000)  # so a call's cost equals the input price


async def test_a_cost_reported_by_the_provider_wins_over_prices():
    """When the provider says what a call cost, that number is used as is; prices= is only the fallback for providers that report nothing."""
    llm = FakeLLM(reply("ok", usage=ONE_MILLION_INPUT, cost_usd=0.5))
    agent = Agent("fake", provider=llm, prices={"fake": Price(input=100.0, output=100.0)})
    async with asyncio.timeout(TIMEOUT_S):
        result = await agent.arun("hi")
    assert result.cost_usd == 0.5


# The agent below is "ollama/llama3.2": its wire model (the name sent to the server) is
# "llama3.2", and the scripted reply says a router answered with "routed-70b". Columns: the
# prices= mapping, and the cost the run reports for one million input tokens.
PRICE_LOOKUP = [
    pytest.param({"routed-70b": Price(input=10, output=0)}, 10.0, id="the model that answered"),
    pytest.param({"llama3.2": Price(input=2, output=0)}, 2.0, id="the wire model"),
    pytest.param({"ollama/llama3.2": Price(input=1, output=0)}, 1.0, id="the agent's model string"),
    pytest.param(
        {
            "routed-70b": Price(input=10, output=0),
            "llama3.2": Price(input=2, output=0),
            "ollama/llama3.2": Price(input=1, output=0),
        },
        10.0,
        id="all three: the model that answered wins",
    ),
    pytest.param(
        {"llama3.2": Price(input=2, output=0), "ollama/llama3.2": Price(input=1, output=0)},
        2.0,
        id="wire and agent: the wire model wins",
    ),
    pytest.param({"some-other-model": Price(input=5, output=0)}, None, id="no match: unknown"),
]


@pytest.mark.parametrize(("prices", "expected"), PRICE_LOOKUP)
async def test_prices_are_found_by_the_answering_model_then_the_wire_model_then_the_agent_model(
    prices, expected, monkeypatch
):
    """With no reported cost, a price is looked up under the model that actually answered, then the name sent to the server, then the agent's own model string; no match means unknown, not zero."""
    llm = FakeLLM(reply("ok", usage=ONE_MILLION_INPUT, model="routed-70b"))
    # "ollama/llama3.2" resolves to the wire model "llama3.2"; answer from the script instead.
    monkeypatch.setattr("meshloop.agent.resolve", lambda model, **_: (llm, "llama3.2"))
    agent = Agent("ollama/llama3.2", prices=prices)
    async with asyncio.timeout(TIMEOUT_S):
        result = await agent.arun("hi")
    assert llm.requests[0].model == "llama3.2"
    if expected is None:
        assert result.cost_usd is None
    else:
        assert result.cost_usd == pytest.approx(expected)


async def test_usage_and_cost_are_summed_over_every_model_call():
    """result.usage and result.cost_usd are totals over all of a run's model calls, cached input tokens included, so one number answers what the run cost."""

    @tool
    def lookup(item: str) -> str:
        """Price of one item."""
        return f"{item}: $4"

    llm = FakeLLM(
        calls(
            call("lookup", {"item": "cable"}),
            usage=Usage(input_tokens=100, output_tokens=10),
            cost_usd=0.001,
        ),
        reply(
            "A cable is $4.",
            usage=Usage(input_tokens=150, output_tokens=20, cache_read_tokens=100),
            cost_usd=0.002,
        ),
    )
    async with asyncio.timeout(TIMEOUT_S):
        result = await Agent("fake", provider=llm, tools=[lookup]).arun("Price a cable")
    assert result.usage == Usage(input_tokens=250, output_tokens=30, cache_read_tokens=100)
    assert result.cost_usd == pytest.approx(0.003)


@tool
def lookup_price(item: str) -> str:
    """Price of one item."""
    return f"{item}: $4"


UNKNOWN_COST_SCRIPTS = [
    pytest.param([reply("ok")], id="the only call has no cost and no price"),
    pytest.param(
        [calls(call("lookup_price", {"item": "cable"}), cost_usd=0.001), reply("ok")],
        id="one unknown call makes the whole total unknown",
    ),
]


@pytest.mark.parametrize("script", UNKNOWN_COST_SCRIPTS)
async def test_cost_is_none_when_any_call_has_an_unknown_cost(script):
    """With no budget set, one call of unknown cost makes result.cost_usd None rather than a silently low total, and the run still answers normally."""
    agent = Agent("fake", provider=FakeLLM(*script), tools=[lookup_price])
    async with asyncio.timeout(TIMEOUT_S):
        result = await agent.arun("Price a cable")
    assert result.ok and result.cost_usd is None


# Columns: a price (USD per million tokens), a call's usage, and what that call costs.
PRICE_COST = [
    pytest.param(
        Price(input=2.0, output=8.0),
        Usage(input_tokens=1000, output_tokens=100),
        (1000 * 2.0 + 100 * 8.0) / 1e6,
        id="no cached tokens",
    ),
    pytest.param(
        Price(input=2.0, output=8.0, cache_read=0.5),
        Usage(input_tokens=1000, output_tokens=100, cache_read_tokens=400),
        (600 * 2.0 + 400 * 0.5 + 100 * 8.0) / 1e6,
        id="400 of 1000 input tokens cached at a lower rate",
    ),
    pytest.param(
        Price(input=2.0, output=8.0),
        Usage(input_tokens=1000, output_tokens=100, cache_read_tokens=400),
        (1000 * 2.0 + 100 * 8.0) / 1e6,
        id="no cached rate: cached tokens cost full price",
    ),
    pytest.param(
        Price(input=2.0, output=8.0, cache_read=0.0),
        Usage(input_tokens=1000, cache_read_tokens=1000),
        0.0,
        id="every input token cached for free",
    ),
]


@pytest.mark.parametrize(("price", "usage", "expected"), PRICE_COST)
async def test_price_cost_bills_cache_read_tokens_at_the_cache_read_rate(price, usage, expected):
    """Price.cost charges fresh input, cached input and output tokens each at their own rate, because cached tokens are most of an agent's input and often far cheaper."""
    assert price.cost(usage) == pytest.approx(expected)


async def test_a_cost_is_fixed_when_the_reply_is_logged():
    """A call's cost is computed once and stored in its ModelResponded event, so reopening the run with different prices= never rewrites what the run cost."""
    journal = MemoryJournal()
    first = Agent(
        "fake",
        provider=FakeLLM(reply("ok", usage=ONE_MILLION_INPUT)),
        prices={"fake": Price(input=1.0, output=0.0)},
        journal=journal,
    )
    later = Agent(
        "fake", provider=FakeLLM(), prices={"fake": Price(input=99.0, output=0.0)}, journal=journal
    )
    async with asyncio.timeout(TIMEOUT_S):
        original = await first.arun("hi", run_id="r")
        reopened = await later.arun(run_id="r")
    assert original.cost_usd == pytest.approx(1.0)
    assert reopened.cost_usd == original.cost_usd


# ---------------------------------------------------------------------------------------------
# 10. The sync entry point, and hard cancellation
# ---------------------------------------------------------------------------------------------


async def test_run_inside_a_running_event_loop_raises_and_points_to_arun():
    """agent.run() would have to start an event loop inside this one, so it refuses at once with a message naming `await agent.arun(...)` instead of failing obscurely."""
    llm = FakeLLM("hi")
    agent = Agent("fake", provider=llm)
    with pytest.raises(RuntimeError, match="arun"):
        agent.run("hello")
    assert llm.calls_made == 0


async def test_run_works_from_plain_sync_code():
    """agent.run() is the entry point for scripts: from code with no event loop (a worker thread here, just like a script) it runs, runs again, and reopens a finished run."""

    def script() -> tuple[RunResult, RunResult, RunResult]:
        agent = Agent("fake", provider=FakeLLM("first answer", "second answer"))
        first = agent.run("one")
        second = agent.run("two")  # each run() gets a fresh event loop
        reopened = agent.run(run_id=first.run_id)  # read from the log: the script is empty now
        return first, second, reopened

    async with asyncio.timeout(TIMEOUT_S):
        first, second, reopened = await asyncio.to_thread(script)
    assert (first.answer, second.answer) == ("first answer", "second answer")
    assert reopened == first


# Columns: whether the slow tool has side effects, the log the cancel leaves, how the resumed
# run ends, and how many times the tool started in total.
CANCEL_CASES = [
    pytest.param(
        False,
        ["run_started", "model_requested", "model_responded"],
        StopReason.ANSWER,
        2,
        id="read-only tool: simply re-run",
    ),
    pytest.param(
        True,
        ["run_started", "model_requested", "model_responded", "tool_started"],
        StopReason.OUTCOME_UNKNOWN,
        1,
        id="side-effecting tool: outcome unknown, never re-run",
    ),
]


@pytest.mark.parametrize(("side_effect", "log_left_open", "ends_as", "starts"), CANCEL_CASES)
async def test_task_cancel_during_a_slow_tool_propagates_and_leaves_the_run_resumable(
    side_effect, log_left_open, ends_as, starts
):
    """task.cancel() is a hard stop: CancelledError reaches the caller and the log stays open as after a crash, so a later arun finishes the run, or pauses rather than repeat a side effect."""
    started = asyncio.Event()
    release = asyncio.Event()  # closed: the tool hangs until the test cancels it
    invocations: list[str] = []

    @tool(side_effect=side_effect)
    async def build_report(topic: str) -> str:
        """Write a long report."""
        invocations.append(topic)
        started.set()
        await release.wait()
        return f"report on {topic}"

    llm = FakeLLM(
        calls(call("build_report", {"topic": "q3"}, id="c1")), reply("Here is the report.")
    )
    agent = Agent("fake", provider=llm, tools=[build_report])
    async with asyncio.timeout(TIMEOUT_S):
        task = asyncio.create_task(agent.arun("Write the Q3 report", run_id="report"))
        await started.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        log_after_cancel = types_of(r.event for r in await agent.journal.load("report"))
        release.set()  # from now on the tool returns at once
        resumed = await agent.arun(run_id="report")

    assert log_after_cancel == log_left_open  # no tool_finished, no run_finished: still open
    assert resumed.stop_reason is ends_as
    assert len(invocations) == starts


# ---------------------------------------------------------------------------------------------
# 11. Configuration errors
# ---------------------------------------------------------------------------------------------

# Columns: the bad setting, and a word the error message must contain.
IMPOSSIBLE_SETTINGS = [
    pytest.param({"max_turns": 0}, "max_turns", id="max_turns=0"),
    pytest.param({"max_turns": -3}, "max_turns", id="max_turns negative"),
    pytest.param({"budget_usd": 0}, "budget_usd", id="budget_usd=0"),
    pytest.param({"budget_usd": -0.5}, "budget_usd", id="budget_usd negative"),
    pytest.param({"loop_limit": 0}, "loop_limit", id="loop_limit=0"),
]


@pytest.mark.parametrize(("settings", "named"), IMPOSSIBLE_SETTINGS)
async def test_impossible_loop_settings_fail_when_the_agent_is_built(settings, named):
    """A setting that could never work is a ConfigError (a ValueError) from the constructor, naming the setting, instead of a confusing stop in the middle of a run."""
    with pytest.raises(ConfigError, match=named):
        Agent("fake", provider=FakeLLM(), **settings)


# Columns: the model string (no provider=, no base_url=), and what the error message says.
UNROUTABLE_MODELS = [
    pytest.param("llama3", "cannot tell which server", id="no provider prefix"),
    pytest.param("acme/llama3", "cannot tell which server", id="an unknown provider prefix"),
    pytest.param("groq/llama-3.3-70b-versatile", "GROQ_API_KEY", id="a known provider, no key"),
]


@pytest.mark.parametrize(("model", "says"), UNROUTABLE_MODELS)
async def test_a_model_the_sdk_cannot_route_fails_when_the_agent_is_built(model, says, monkeypatch):
    """A model string with no provider, no base_url or no API key fails at construction with a message saying what to pass, never at the first model call."""
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    with pytest.raises(ConfigError, match=says):
        Agent(model)


async def test_the_values_just_inside_the_rules_are_accepted():
    """The smallest valid settings construct (one turn, a tiny budget, the loop check off) and a bare model name is routed by base_url, so the rules reject only what cannot work."""
    Agent("fake", provider=FakeLLM(), max_turns=1, budget_usd=0.0001, loop_limit=None)
    routed = Agent("llama3", base_url="http://localhost:9/v1")  # builds; nothing is sent yet
    assert routed.provider.base_url == "http://localhost:9/v1"
    assert issubclass(ConfigError, ValueError)


# ---------------------------------------------------------------------------------------------
# 12. Request settings and structured output
# ---------------------------------------------------------------------------------------------


class Verdict(BaseModel):
    """The shape a structured answer must have."""

    label: str
    score: int


async def test_request_settings_reach_every_model_call():
    """Each request setting the Agent was given is in every request it sends, and output_type goes out as its JSON schema, closed to extra fields, so a provider can hold the model to it."""
    llm = FakeLLM(
        calls(call("order_status", {"order_id": "42"}, id="c1")),
        reply('{"label": "shipped", "score": 3}'),
    )
    agent = Agent(
        "fake",
        provider=llm,
        tools=[order_status],
        tool_choice="auto",
        parallel_tool_calls=False,
        output_type=Verdict,
        reasoning_effort="high",
        metadata={"product": "distribution-os"},
        temperature=0.2,
        max_output_tokens=500,
    )
    async with asyncio.timeout(TIMEOUT_S):
        result = await agent.arun("Where is order 42?")
    assert result.ok and result.output == Verdict(label="shipped", score=3)
    assert llm.calls_made == 2
    for request in llm.requests:
        assert (request.tool_choice, request.parallel_tool_calls) == ("auto", False)
        assert (request.reasoning_effort, request.temperature) == ("high", 0.2)
        assert request.max_output_tokens == 500
        assert request.metadata == {"product": "distribution-os"}
        assert request.response_format == response_format_for(Verdict)
    schema = llm.requests[0].response_format
    assert schema is not None and schema.name == "Verdict" and schema.strict
    assert schema.json_schema["additionalProperties"] is False


async def test_output_type_returns_the_parsed_answer_live_and_from_the_log():
    """result.output is the answer as an instance of output_type, and a result rebuilt from the log (aget) has the same output: the log keeps the text, which is parsed again."""
    agent = Agent(
        "fake", provider=FakeLLM(reply('{"label": "spam", "score": 9}')), output_type=Verdict
    )
    async with asyncio.timeout(TIMEOUT_S):
        result = await agent.arun("Classify this email", run_id="r")
        again = await agent.aget("r")
    assert result.ok and result.output == Verdict(label="spam", score=9)
    assert again == result
    assert result.answer == '{"label": "spam", "score": 9}'


async def test_an_answer_that_does_not_match_output_type_ends_in_error_and_keeps_its_text():
    """A final answer that output_type cannot read is not an answer the caller can use: the run ends with error, saying which field is wrong, and keeps the text in result.answer for a person to look at."""
    agent = Agent("fake", provider=FakeLLM(reply('{"label": "spam"}')), output_type=Verdict)
    async with asyncio.timeout(TIMEOUT_S):
        result = await agent.arun("Classify this email")
    assert result.stop_reason is StopReason.ERROR and result.finished
    assert result.answer == '{"label": "spam"}' and result.output is None
    assert "does not match Verdict" in (result.error or "") and "score" in (result.error or "")


class Address(BaseModel):
    city: str


class Customer(BaseModel):
    name: str
    address: Address


class Draft(BaseModel):
    title: str
    subtitle: str | None = None  # optional: OpenAI's strict mode needs every field required
    tags: dict[str, int] = {}
    layout: dict = {"type": "object", "properties": {}}  # data that looks like a schema


class Opaque:
    """A type pydantic can check but cannot describe in JSON."""


class Holder(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)
    thing: Opaque


async def test_an_output_schema_allows_no_invented_fields_and_is_strict_only_when_it_can_be():
    """response_format_for closes every object a model lists the fields of, nested ones in $defs included, so the model cannot invent fields; a dict field keeps its own rule and a plain dict stays open. strict is set only when every field is required (the only schemas OpenAI's strict mode takes), and data inside the schema (a default) is never rewritten."""
    customer = response_format_for(Customer)
    assert customer.name == "Customer" and customer.strict
    assert customer.json_schema["additionalProperties"] is False
    assert customer.json_schema["$defs"]["Address"]["additionalProperties"] is False
    draft = response_format_for(Draft)
    fields = draft.json_schema["properties"]
    assert not draft.strict and draft.json_schema["additionalProperties"] is False
    assert fields["tags"]["additionalProperties"] == {"type": "integer"}
    assert fields["layout"].get("additionalProperties", True) is True  # any keys allowed
    assert fields["layout"]["default"] == {"type": "object", "properties": {}}


class Note(BaseModel):
    text: str
    source: str | None = None  # may be left out


class SourcedNote(BaseModel):
    text: str
    source: str | None  # must be given, and may be null


async def test_a_single_optional_field_is_enough_to_send_an_output_schema_without_strict():
    """OpenAI's strict mode refuses (HTTP 400) a schema with a property that is not required, so every run with it would end in error. A model whose only such thing is one optional field therefore goes out with strict=False, although all its objects are closed; the same field made required but nullable, the form strict mode asks for instead, keeps strict=True."""
    optional = response_format_for(Note)
    assert optional.json_schema["additionalProperties"] is False and not optional.strict
    assert response_format_for(SourcedNote).strict


async def test_an_output_type_no_provider_could_take_fails_when_the_agent_is_built():
    """A model pydantic cannot write as a JSON schema is a ConfigError when the Agent is built, and a class name the wire format does not allow is made safe instead of refused."""
    with pytest.raises(ConfigError, match="no JSON schema"):
        Agent("fake", provider=FakeLLM(), output_type=Holder)
    weird = type("Weird Name!", (BaseModel,), {"__annotations__": {"x": int}})
    assert response_format_for(weird).name == "Weird_Name_"


# Columns: one setting the resuming agent changes, and whether the paused run may continue.
SETTING_CHANGES = [
    pytest.param({"tool_choice": "required"}, False, id="tool_choice"),
    pytest.param({"parallel_tool_calls": False}, False, id="parallel_tool_calls"),
    pytest.param({"output_type": Verdict}, False, id="output_type"),
    pytest.param({"reasoning_effort": "low"}, True, id="reasoning_effort"),
    pytest.param({"temperature": 0.7}, True, id="temperature"),
    pytest.param({"max_output_tokens": 256}, True, id="max_output_tokens"),
    pytest.param({"metadata": {"team": "growth"}}, True, id="metadata"),
]


@pytest.mark.parametrize(("change", "resumes"), SETTING_CHANGES)
async def test_settings_that_change_what_a_reply_means_must_match_to_resume(change, resumes):
    """tool_choice, parallel_tool_calls and output_type decide what the logged replies mean, so they are part of the fingerprint and a change refuses the resume. How hard and how long the model may think, and the metadata sent along, are not: a deploy may change those for a paused run."""
    journal = MemoryJournal()
    llm = FakeLLM("Refunded order 42.")
    other = Agent(
        ORDERS["model"],
        provider=llm,
        system=ORDERS["system"],
        tools=ORDERS["tools"],
        journal=journal,
        **change,
    )
    async with asyncio.timeout(TIMEOUT_S):
        await pause_a_refund(journal)
        if resumes:
            done = await other.arun(run_id="refund-42", approvals={"c1": True})
        else:
            with pytest.raises(ReplayError, match="request settings"):
                await other.arun(run_id="refund-42", approvals={"c1": True})
    if resumes:
        assert done.ok and llm.calls_made == 1
    else:
        assert llm.calls_made == 0


# Columns: an Agent setting that could never work, and a word the error message must contain.
IMPOSSIBLE_REQUEST_SETTINGS = [
    pytest.param({"tool_choice": "any"}, "tool_choice", id="tool_choice not a known value"),
    pytest.param({"tool_choice": "required"}, "at least one tool", id="required with no tools"),
    pytest.param(
        {"tool_choice": NamedToolChoice(name="refund")}, "no tool of that name", id="named, absent"
    ),
    pytest.param({"parallel_tool_calls": "no"}, "parallel_tool_calls", id="parallel not a bool"),
    pytest.param({"reasoning_effort": "hgih"}, "reasoning_effort", id="effort misspelt"),
    pytest.param({"output_type": dict}, "output_type", id="output_type not a pydantic model"),
    pytest.param({"metadata": {"retries": 3}}, "string pairs", id="metadata not strings"),
    pytest.param(
        {"provider_options": {"max_retries": 4}}, "provider_options", id="options+provider"
    ),
    pytest.param({"temperature": float("nan")}, "temperature", id="temperature nan"),
]


@pytest.mark.parametrize(("settings", "named"), IMPOSSIBLE_REQUEST_SETTINGS)
async def test_impossible_request_settings_fail_when_the_agent_is_built(settings, named):
    """A request setting that could never work is a ConfigError from the constructor, before any run starts, instead of a provider's 400 in the middle of one."""
    with pytest.raises(ConfigError, match=named):
        Agent("fake", provider=FakeLLM(), **settings)


async def test_a_named_tool_choice_and_required_need_the_tool_they_name():
    """The values just inside the rules build: a named tool the agent has, "required" with a tool, and "none"."""
    Agent("fake", provider=FakeLLM(), tools=[refund], tool_choice=NamedToolChoice(name="refund"))
    Agent("fake", provider=FakeLLM(), tools=[refund], tool_choice="required")
    Agent("fake", provider=FakeLLM(), tool_choice="none")


# ---------------------------------------------------------------------------------------------
# 13. A refusal is not an answer
# ---------------------------------------------------------------------------------------------


async def test_a_refusal_ends_the_run_refused_with_the_models_words():
    """A model that declines ends the run with stop_reason="refused", its explanation as the error, never as an answer; without an explanation the error still says it declined."""
    async with asyncio.timeout(TIMEOUT_S):
        said = await Agent("fake", provider=FakeLLM(refusal("I can't help with that."))).arun("x")
        silent = await Agent("fake", provider=FakeLLM(refusal(None))).arun("x")
    assert said.stop_reason is StopReason.REFUSED and said.finished and not said.ok
    assert said.error == "I can't help with that." and said.answer is None
    assert silent.stop_reason is StopReason.REFUSED and "declined" in (silent.error or "")


async def test_a_refusal_counts_even_when_the_provider_calls_it_a_stop():
    """A provider of one's own may pass a refusal on with finish_reason "stop", and with tool calls beside it. The refusal text alone is enough: the run ends refused and nothing in the reply runs or waits for approval."""
    asked = call("refund", {"order_id": "42"}, id="c1")
    declined = ModelResponse(
        message=AssistantMessage(refusal="I can't issue refunds.", tool_calls=(asked,)),
        usage=Usage(),
        finish_reason="stop",
    )
    agent = Agent("fake", provider=FakeLLM(declined), tools=[refund, order_status])
    async with asyncio.timeout(TIMEOUT_S):
        result = await agent.arun("Refund order 42")
    assert result.stop_reason is StopReason.REFUSED and result.error == "I can't issue refunds."
    assert not any(isinstance(e, ApprovalRequested | ToolStarted) for e in result.events)


# ---------------------------------------------------------------------------------------------
# 14. Streaming: on_delta shows a reply as it is written, the log keeps only the reply
# ---------------------------------------------------------------------------------------------


class KeptStreams:
    """A streaming provider that keeps every stream it hands out. Nothing but an explicit
    aclose() can then run a stream's cleanup, so a test sees whether the agent closed it."""

    def __init__(self, *script) -> None:
        self.llm = FakeLLM(*script)
        self.streams: list = []
        self.closed = 0

    async def complete(self, request):
        return await self.llm.complete(request)

    def stream(self, request):
        stream = self._stream(request)
        self.streams.append(stream)
        return stream

    async def _stream(self, request):
        try:
            async for item in self.llm.stream(request):
                yield item
        finally:
            self.closed += 1


def lookup_script() -> list:
    return [
        calls(call("order_status", {"order_id": "42"}, id="c1"), text="Let me check. "),
        reply("Order 42 has shipped."),
    ]


@pytest.mark.parametrize("style", ["sync", "async"])
async def test_on_delta_sees_each_piece_of_each_reply_and_the_log_keeps_only_the_replies(style):
    """on_delta gets (run_id, turn, delta) for every piece as it arrives, text and tool calls, in order. The deltas are only shown: the streamed run's log and messages are the same as a run without streaming."""
    seen: list = []

    def show(run_id, turn, delta):
        seen.append((run_id, turn, delta))

    async def show_async(run_id, turn, delta):
        seen.append((run_id, turn, delta))

    provider = KeptStreams(*lookup_script())
    on_delta = show if style == "sync" else show_async
    agent = Agent("fake", provider=provider, tools=[order_status], on_delta=on_delta)
    plain = Agent("fake", provider=FakeLLM(*lookup_script()), tools=[order_status])
    async with asyncio.timeout(TIMEOUT_S):
        streamed = await agent.arun("Where is order 42?", run_id="r")
        unstreamed = await plain.arun("Where is order 42?", run_id="r")

    def text(turn: int) -> str:
        return "".join(d.text for _, t, d in seen if t == turn and isinstance(d, TextDelta))

    assert streamed.ok and (text(1), text(2)) == ("Let me check. ", "Order 42 has shipped.")
    assert [d for _, _, d in seen if isinstance(d, ToolCallDelta)] == [
        ToolCallDelta(index=0, id="c1", name="order_status", arguments='{"order_id": "42"}')
    ]
    assert {run_id for run_id, _, _ in seen} == {"r"}
    assert types_of(streamed.events) == types_of(unstreamed.events)
    assert streamed.messages == unstreamed.messages
    assert provider.closed == 2  # each reply's stream was closed once it was read


async def test_an_on_delta_that_raises_is_logged_once_and_the_reply_is_kept(caplog):
    """A display bug must not throw away a reply that was paid for: the callback's exception is logged once, with its traceback, the rest of that reply is not shown, and the run ends with the whole reply."""
    shown: list = []

    def broken(run_id, turn, delta):
        shown.append(delta)
        raise RuntimeError("the terminal went away")

    provider = KeptStreams(reply("one two three four"))
    agent = Agent("fake", provider=provider, on_delta=broken)
    with caplog.at_level(logging.WARNING, logger="meshloop.agent"):
        async with asyncio.timeout(TIMEOUT_S):
            result = await agent.arun("count to four")
    warnings = [r for r in caplog.records if r.name == "meshloop.agent" and "on_delta" in r.message]
    assert result.ok and result.answer == "one two three four"
    assert len(shown) == 1 and len(warnings) == 1 and "Error: " in warnings[0].message
    assert provider.closed == 1


async def test_a_stream_is_closed_when_the_provider_fails_in_the_middle():
    """A stream that fails after its first piece is closed like any other, and the failure is recorded as a failed model call, not as a crash."""

    class FailsMidway(KeptStreams):
        async def _stream(self, request):
            try:
                yield TextDelta(text="Order 42 ")
                raise ProviderError("the connection dropped mid-reply", status=400)
            finally:
                self.closed += 1

    provider = FailsMidway()
    agent = Agent("fake", provider=provider, on_delta=lambda run_id, turn, delta: None)
    async with asyncio.timeout(TIMEOUT_S):
        result = await agent.arun("Where is order 42?")
    assert result.stop_reason is StopReason.ERROR
    assert result.error == "model call failed: the connection dropped mid-reply"
    assert types_of(result.events)[-2:] == ["model_failed", "run_finished"]
    assert provider.closed == 1


async def test_a_stream_that_never_delivers_the_reply_is_a_provider_bug():
    """StreamingProvider's contract ends every stream with the whole reply. A stream that stops without one is a bug in the provider, so it raises (like a bug in a hook) and leaves the run open, its request counted, rather than invent an empty reply."""

    class Truncated:
        async def complete(self, request):
            raise AssertionError("this test streams")

        async def stream(self, request):
            yield TextDelta(text="half a reply")

    agent = Agent("fake", provider=Truncated(), on_delta=lambda run_id, turn, delta: None)
    async with asyncio.timeout(TIMEOUT_S):
        with pytest.raises(TypeError, match="without a ModelResponse"):
            await agent.arun("hi", run_id="r")
        left = await agent.aget("r")
    assert left is not None and left.stop_reason is None and not left.finished
    assert types_of(left.events) == ["run_started", "model_requested"]


async def test_on_delta_needs_a_provider_that_can_stream():
    """A provider with only complete() cannot show a reply as it is written, so on_delta= with one is a ConfigError when the Agent is built, not a silent no-op."""

    class CompleteOnly:
        async def complete(self, request):
            return reply("hi")

    with pytest.raises(ConfigError, match="StreamingProvider"):
        Agent("fake", provider=CompleteOnly(), on_delta=lambda run_id, turn, delta: None)
    assert isinstance(FakeLLM(), StreamingProvider)


# ---------------------------------------------------------------------------------------------
# 15. An Agent closes only the provider it made
# ---------------------------------------------------------------------------------------------


class ClosableFake(FakeLLM):
    """A FakeLLM that counts how often it was closed."""

    def __init__(self, *script) -> None:
        super().__init__(*script)
        self.closed = 0

    async def aclose(self) -> None:
        self.closed += 1


def chat_reply(text: str) -> dict:
    """A 200 body from an OpenAI-compatible server."""
    return {
        "choices": [{"message": {"role": "assistant", "content": text}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 5, "completion_tokens": 2},
    }


class SharedPool(httpx.AsyncBaseTransport):
    """A connection pool that every client of one provider shares, like httpx's own: closing
    it breaks the requests in flight on it with ReadError(""), as a closed socket does. It
    counts the requests the server received."""

    def __init__(self) -> None:
        self.requests = 0
        self.in_flight = asyncio.Event()
        self.answer = asyncio.Event()
        self._closed = asyncio.Event()

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        self.requests += 1
        self.in_flight.set()
        closed, answer = self._closed, asyncio.ensure_future(self.answer.wait())
        broken = asyncio.ensure_future(closed.wait())
        await asyncio.wait({answer, broken}, return_when=asyncio.FIRST_COMPLETED)
        answer.cancel()
        broken.cancel()
        if closed.is_set():
            raise httpx.ReadError("")
        return httpx.Response(200, json=chat_reply("Hi from A."))

    async def aclose(self) -> None:
        self._closed.set()
        self._closed = asyncio.Event()  # a new client may use the pool again


async def no_wait(seconds: float) -> None:
    """The provider's backoff, made instant."""


async def test_leaving_async_with_never_breaks_another_agents_call_in_flight():
    """PROV-7: two agents share one provider (a web app). B leaves its `async with` while A waits for its reply. B did not make the provider, so it does not close it: A's request is not cut off and sent again (which a server bills twice), and the server sees one request."""
    pool = SharedPool()
    provider = OpenAICompatible(base_url="http://model.test/v1", transport=pool, sleep=no_wait)
    a = Agent("m", provider=provider)
    b = Agent("m", provider=provider)
    async with asyncio.timeout(TIMEOUT_S):
        task = asyncio.create_task(a.arun("hello"))
        await pool.in_flight.wait()
        async with b:
            pass
        pool.answer.set()
        result = await task
        await provider.aclose()  # the code that made the provider closes it
    assert result.answer == "Hi from A."
    assert pool.requests == 1


async def test_an_agent_never_closes_a_provider_it_was_given():
    """aclose(), `async with` and run() all leave a provider passed with provider= open, because other agents may share it; whoever made it closes it."""
    provider = ClosableFake("one", "two")
    agent = Agent("fake", provider=provider)
    async with asyncio.timeout(TIMEOUT_S):
        async with agent:
            await agent.arun("first")
        await agent.aclose()
        second = await asyncio.to_thread(agent.run, "second")  # run() makes its own loop
    assert second.answer == "two"
    assert provider.closed == 0


async def test_an_agent_closes_the_provider_it_made(monkeypatch):
    """An Agent built from a model string made its provider, so aclose() (and `async with`) closes it: nobody else holds it."""
    agent = Agent(
        "ollama/llama3", provider_options={"transport": httpx.MockTransport(lambda r: None)}
    )
    closed: list[str] = []

    async def record_close() -> None:
        closed.append("closed")

    monkeypatch.setattr(agent.provider, "aclose", record_close)
    async with asyncio.timeout(TIMEOUT_S):
        async with agent:
            pass
    assert closed == ["closed"]


async def test_provider_options_configure_the_provider_the_agent_makes(monkeypatch):
    """PROV-23: provider_options= reach the preset's provider, so a slow reasoning model gets a longer read timeout without building OpenAICompatible by hand, and the preset still applies: its URL, its key variable, its output-token field, and the model name without the prefix."""
    monkeypatch.setenv("OPENAI_API_KEY", "test-key-not-real")
    monkeypatch.delenv("MESHLOOP_OPENAI_BASE_URL", raising=False)
    sent: list[httpx.Request] = []

    def server(request: httpx.Request) -> httpx.Response:
        sent.append(request)
        return httpx.Response(200, json=chat_reply("Hello."))

    agent = Agent(
        "openai/o3",
        max_output_tokens=50,
        provider_options={"read_timeout_s": 600.0, "transport": httpx.MockTransport(server)},
    )
    async with asyncio.timeout(TIMEOUT_S):
        async with agent:
            result = await agent.arun("hi")
    (request,) = sent
    body = json.loads(request.content)
    assert result.ok and result.answer == "Hello."
    assert str(request.url) == "https://api.openai.com/v1/chat/completions"
    assert request.headers["authorization"] == "Bearer test-key-not-real"
    assert body["model"] == "o3" and body["max_completion_tokens"] == 50
    assert "max_tokens" not in body
    assert request.extensions["timeout"]["read"] == 600.0


# ---------------------------------------------------------------------------------------------
# 16. A provider that is down leaves the run open
# ---------------------------------------------------------------------------------------------


@pytest.mark.proof(
    "a provider outage leaves the run open; 5 requests for one turn with no reply end it"
)
async def test_a_failure_that_may_pass_leaves_the_run_open_and_a_later_arun_finishes_it():
    """CORE-M2: an outage that outlasts the provider's own retries (a 503 here) is recorded (model_failed) and the run stays open, as after a crash: arun returns provider_unavailable, aget reads the same without calling anything, and once the provider is back arun(run_id) carries on from the work already logged."""
    llm = FakeLLM(
        calls(call("order_status", {"order_id": "42"}, id="c1")),
        ProviderError("HTTP 503: overloaded", status=503, retryable=True),
        reply("Order 42 has shipped."),
    )
    agent = Agent("fake", provider=llm, tools=[order_status])
    async with asyncio.timeout(TIMEOUT_S):
        first = await agent.arun("Where is order 42?", run_id="r")
        read = await agent.aget("r")
        later = await agent.arun(run_id="r")
    assert first.stop_reason is StopReason.PROVIDER_UNAVAILABLE
    assert not first.finished and not first.paused
    assert first.error == "model call failed: HTTP 503: overloaded"
    assert read == first
    failed = first.events[-1]
    assert isinstance(failed, ModelFailed) and (failed.status, failed.retryable) == (503, True)
    assert later.ok and later.answer == "Order 42 has shipped." and later.turns == 2
    assert llm.calls_made == 3  # the tool call was not asked for again


async def test_a_failure_that_will_not_pass_finishes_the_run_with_error():
    """A failure that trying again cannot fix (a rejected key) is recorded and ends the run for good with error and the provider's reason."""
    llm = FakeLLM(ProviderError("HTTP 401: invalid API key", status=401))
    async with asyncio.timeout(TIMEOUT_S):
        result = await Agent("fake", provider=llm).arun("hi")
    assert result.stop_reason is StopReason.ERROR and result.finished
    assert result.error == "model call failed: HTTP 401: invalid API key"
    assert types_of(result.events) == [
        "run_started",
        "model_requested",
        "model_failed",
        "run_finished",
    ]


@pytest.mark.proof(
    "a provider outage leaves the run open; 5 requests for one turn with no reply end it"
)
async def test_five_requests_for_one_turn_without_a_reply_end_the_run():
    """A provider that never comes back cannot keep a run open forever: each try is a model_requested in the log, and the fifth failed one for the same turn ends the run with error, naming the last failure. A later arun calls nothing."""
    llm = FakeLLM(
        *[ProviderError("HTTP 429: slow down", status=429, retryable=True) for _ in range(9)]
    )
    agent = Agent("fake", provider=llm)
    async with asyncio.timeout(TIMEOUT_S):
        results = [await agent.arun("hi", run_id="r")]
        while not results[-1].finished and len(results) < 9:
            results.append(await agent.arun(run_id="r"))
        reopened = await agent.arun(run_id="r")
    reasons = [r.stop_reason for r in results]
    assert reasons == [StopReason.PROVIDER_UNAVAILABLE] * 4 + [StopReason.ERROR]
    assert llm.calls_made == MODEL_ATTEMPTS == 5
    assert "sent 5 times" in (results[-1].error or "") and "slow down" in (results[-1].error or "")
    assert reopened == results[-1] and llm.calls_made == 5


# ---------------------------------------------------------------------------------------------
# 17. Building blocks: the state fold (state.py)
# ---------------------------------------------------------------------------------------------


def responded(turn, message, *, usage=None, cost_usd=0.0, cache_safe=True) -> ModelResponded:
    """A logged model reply, with neutral values for the fields these tests do not look at."""
    return ModelResponded(
        turn=turn,
        message=message,
        usage=usage or Usage(),
        cost_usd=cost_usd,
        finish_reason=None,
        model=None,
        latency_ms=1.0,
        prefix_hash="h",
        cache_safe=cache_safe,
    )


async def test_run_state_is_rebuilt_from_events_alone():
    """RunState folds the log into the conversation (tool results in the order asked, not finished), the totals, the cache breaks and the calls still pending, which is all a resume needs."""
    cable = ToolCall(id="a", name="lookup", arguments='{"item": "cable"}')
    charger = ToolCall(id="b", name="lookup", arguments='{"item": "charger"}')
    log = [
        RunStarted(run_id="r", input="Price both", model="m", fingerprint="f"),
        responded(
            1,
            AssistantMessage(tool_calls=(cable, charger)),
            usage=Usage(input_tokens=10, output_tokens=2),
            cost_usd=0.01,
        ),
        ToolFinished(turn=1, call_id="b", name="lookup", output="charger: $9"),  # b finished first
        ToolFinished(turn=1, call_id="a", name="lookup", output="cable: $4"),
        responded(
            2,
            AssistantMessage(content="$13 in all."),
            usage=Usage(input_tokens=30, output_tokens=5, cache_read_tokens=10),
            cost_usd=None,
            cache_safe=False,
        ),
    ]

    halfway = RunState.from_events(log[:3])  # what a crash right after the charger result leaves
    assert halfway.last_turn.pending == (cable,)

    state = RunState.from_events(log)
    assert state.messages() == [
        UserMessage(content="Price both"),
        log[1].message,
        ToolMessage(tool_call_id="a", content="cable: $4"),
        ToolMessage(tool_call_id="b", content="charger: $9"),
        log[4].message,
    ]
    assert state.messages_before_last_turn() == state.messages()[:4]  # what call 2 was sent
    assert state.usage == Usage(input_tokens=40, output_tokens=7, cache_read_tokens=10)
    assert state.cost_usd == pytest.approx(0.01)
    assert state.cost_known is False  # call 2 has no cost, so the total is not known
    assert state.prefix_breaks == 1
    assert state.signatures[call_signature(cable)] == 1


# Columns: two tool calls, and whether loop detection counts them as the same call.
SIGNATURE_CASES = [
    pytest.param(
        call("lookup", '{"a": 1, "b": 2}'),
        call("lookup", '{"b":2,"a":1}'),
        True,
        id="key order and spacing",
    ),
    pytest.param(call("lookup", '{"a": 1}'), call("lookup", '{"a": 2}'), False, id="another value"),
    pytest.param(call("lookup", '{"a": 1}'), call("search", '{"a": 1}'), False, id="another tool"),
    pytest.param(
        call("lookup", ""), call("lookup", "{}"), True, id="empty text means no arguments"
    ),
    pytest.param(
        call("lookup", "{oops"), call("lookup", "{oops"), True, id="bad JSON compared as text"
    ),
]


@pytest.mark.parametrize(("first", "second", "same"), SIGNATURE_CASES)
async def test_call_signature_counts_calls_that_mean_the_same_as_one(first, second, same):
    """Loop detection counts repeats by call_signature, so calls that differ only in JSON formatting must match, and calls with a real difference must not."""
    assert (call_signature(first) == call_signature(second)) is same
