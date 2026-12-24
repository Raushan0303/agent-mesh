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
import time
from collections import Counter

import pytest

from meshloop import (
    Agent,
    ApprovalDecided,
    ApprovalRequested,
    ConfigError,
    Hooks,
    JsonlJournal,
    MemoryJournal,
    ModelResponded,
    Price,
    ReplayError,
    RunFinished,
    RunResult,
    RunStarted,
    StopReason,
    ToolCall,
    ToolContext,
    ToolFinished,
    ToolStarted,
    Usage,
    tool,
)
from meshloop.prompt import build_request, is_cache_safe, prefix_hash, render
from meshloop.state import RunState, call_signature
from meshloop.testing import FakeLLM, call, calls, reply
from meshloop.tools import idempotency_key
from meshloop.types import (
    AssistantMessage,
    ModelRequest,
    SystemMessage,
    ToolMessage,
    ToolSchema,
    UserMessage,
)

pytestmark = pytest.mark.asyncio

TIMEOUT_S = 5.0  # every test takes well under a second; this only turns a hang into a failure


def user_text(request: ModelRequest) -> str:
    """The run's input as the model received it (a run has exactly one user message)."""
    return next(m.content for m in request.messages if isinstance(m, UserMessage))


def types_of(events) -> list[str]:
    """Event type names in order, e.g. ["run_started", "model_responded", ...]."""
    return [e.type for e in events]


# ---------------------------------------------------------------------------------------------
# 1. Replay never repeats work
# ---------------------------------------------------------------------------------------------


@pytest.fixture(params=["memory", "jsonl"])
def journals(request, tmp_path):
    """(journal the first process writes to, journal a later process reads), same storage.

    In memory that is one object. On disk it is a second JsonlJournal over the same folder,
    which is what a restarted process opens: nothing is cached from the first one."""
    if request.param == "memory":
        journal = MemoryJournal()
        return journal, journal
    return JsonlJournal(tmp_path), JsonlJournal(tmp_path)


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


# The uncrashed run writes 9 events. Row N kills the process while it writes event N, so the
# log keeps events 0..N-1 and event N is lost. Columns: N, the event being written, how many
# times each lookup starts over crash + resume, and how the resumed run ends.
CRASH_POINTS = [
    pytest.param(0, "run_started", 1, 1, StopReason.ANSWER, id="0 run_started"),
    pytest.param(1, "model_responded", 1, 1, StopReason.ANSWER, id="1 reply asking for lookups"),
    # The cable result is lost, and the crash also kills the charger lookup mid-flight: both re-run.
    pytest.param(2, "tool_finished", 2, 2, StopReason.ANSWER, id="2 cable result"),
    # The cable result is safe in the log; only the charger result is lost, so only it re-runs.
    pytest.param(3, "tool_finished", 1, 2, StopReason.ANSWER, id="3 charger result"),
    pytest.param(4, "model_responded", 1, 1, StopReason.ANSWER, id="4 reply asking for email"),
    # The intent record never landed, so the email cannot have gone out: it is sent on resume.
    pytest.param(5, "tool_started", 1, 1, StopReason.ANSWER, id="5 email intent record"),
    # The email went out but its result was lost. The outcome is unknown, so it is never
    # re-sent: the run pauses until a person says what happened.
    pytest.param(
        6, "tool_finished", 1, 1, StopReason.OUTCOME_UNKNOWN, id="6 email result (documented)"
    ),
    pytest.param(7, "model_responded", 1, 1, StopReason.ANSWER, id="7 final reply"),
    pytest.param(8, "run_finished", 1, 1, StopReason.ANSWER, id="8 run_finished"),
]


@pytest.mark.parametrize(
    ("crash_at", "dies_writing", "cable_starts", "charger_starts", "ends_as"), CRASH_POINTS
)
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
        doomed = Agent(
            "fake",
            provider=FakeLLM(*crash_script()),
            tools=crash_tools(starts, email_keys),
            journal=CrashingJournal(first_journal, accept=crash_at),
        )
        with pytest.raises(SimulatedCrash):
            await doomed.arun(CRASH_INPUT, run_id=CRASH_RUN_ID)

        # A new process: a new Agent, new tool objects, the storage exactly as the crash left it.
        survived = await later_journal.load(CRASH_RUN_ID)
        assert len(survived) == crash_at
        replies_in_log = sum(isinstance(r.event, ModelResponded) for r in survived)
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
        assert types_of(resumed.events) == types_of(baseline.events)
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
async def test_only_appending_keeps_the_prompt_cache(call_n, cache_safe, same_prefix_hash):
    """Appending keeps the cache, but any edit to what was already sent (a timestamp, re-encoded JSON, a trimmed old result) breaks the byte prefix, and prefix_hash alone only notices the system prompt and tools."""
    call_n_minus_1 = shop_request(*TURN_1)
    assert is_cache_safe(render(call_n_minus_1), render(call_n)) is cache_safe
    assert (prefix_hash(call_n_minus_1) == prefix_hash(call_n)) is same_prefix_hash
    assert is_cache_safe(None, render(call_n))  # a run's first call has nothing to break


# ---------------------------------------------------------------------------------------------
# 4. Approvals live in the run's own log
# ---------------------------------------------------------------------------------------------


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

    assert left_open == ["run_started", "model_responded"]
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
        ["run_started", "model_responded"],
        StopReason.ANSWER,
        2,
        id="read-only tool: simply re-run",
    ),
    pytest.param(
        True,
        ["run_started", "model_responded", "tool_started"],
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
# 12. Building blocks: the state fold (state.py)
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
