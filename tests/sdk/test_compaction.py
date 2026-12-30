"""Compaction's settings and its two decisions (meshloop.context, ADR 0009 section 2.13): how
many turns a summary replaces (``through_turn``), and whether the policy says to compact
(``fires``).

How to read this file: section 1 pins the settings, their defaults and their bounds.
Section 2 reads the shape of a compaction from logs made of today's events: keep-tail when
no kept turn carries provider reasoning, simple compaction when one does, and nothing while
a tool round still waits for a result (an approval, or a person after an ``outcome_unknown``
pause). Section 3 runs the money policy on such logs. The summary call itself, its records
and the request view after it are the train's part (T18), tested where they land.
"""

import asyncio
import inspect
import itertools
import typing

import pytest
from pydantic import ValidationError

import meshloop
from meshloop import (
    Agent,
    ApprovalDecided,
    ApprovalRequested,
    Hooks,
    JsonlJournal,
    MemoryJournal,
    ModelRequested,
    ModelResponded,
    OutcomeRequested,
    Price,
    RunStarted,
    StopReason,
    ToolFinished,
    ToolStarted,
    Usage,
    tool,
)
from meshloop.context import DEFAULT_INSTRUCTION, Compaction, estimate_tokens
from meshloop.prompt import build_request, prefix_hash, render
from meshloop.state import RunState
from meshloop.testing import FakeLLM, call, calls, reply
from meshloop.tools import idempotency_key
from meshloop.types import (
    AssistantMessage,
    ModelResponse,
    ProviderState,
    ToolCall,
    ToolSchema,
    UserMessage,
    clean_text,
)

TIMEOUT_S = 5.0  # each run takes milliseconds; this only turns a hang into a failure

# DeepSeek-style reasoning through the OpenAI-compatible provider, and Anthropic's signed
# thinking through the native one: both arrive as provider_state.
REASONING = ProviderState(dialect="openai-chat", data='{"reasoning_content": "thinking"}')
SIGNED = ProviderState(
    dialect="anthropic-messages",
    data='[{"type":"thinking","thinking":"","signature":"EqQBCkYIBxgCKkB"}]',
)

# ---------------------------------------------------------------------------------------------
# 1. The settings
# ---------------------------------------------------------------------------------------------


def test_the_defaults_are_the_adr_s():
    settings = Compaction()
    assert (
        settings.trigger,
        settings.keep_turns,
        settings.policy,
        settings.max_summary_tokens,
        settings.instruction,
    ) == (0.8, 2, "threshold", None, DEFAULT_INSTRUCTION)


def test_a_summary_is_an_eighth_of_the_conversation_s_room_unless_it_is_set():
    """One fixed size was too large to pay for itself in a small window, where a run then never compacted and never said why. A thinking model needs room in a large one, up to a point. The room is the window less the reply's, and the 2,048 tokens every estimate adds come out of it too; under 256 tokens a summary would only be cut off."""
    rooms = (-1, 2_048, 4_096, 6_144, 8_192, 16_384, 34_048, 200_000)
    expected = [256, 256, 256, 512, 768, 1_792, 4_000, 4_000]
    assert [Compaction().summary_tokens(room) for room in rooms] == expected
    assert Compaction(max_summary_tokens=700).summary_tokens(200_000) == 700


@pytest.mark.parametrize(
    "bad",
    [
        # the bounds ADR 0009 gives (Appendix A, M38)
        {"trigger": 0},
        {"trigger": 1.5},
        {"keep_turns": -1},
        {"policy": "sometimes"},
        {"max_summary_tokens": 0},
        # values that are not a share, a count or a text
        {"trigger": -0.1},
        {"trigger": float("nan")},
        {"trigger": float("inf")},
        {"trigger": True},
        {"trigger": "0.5"},
        {"keep_turns": True},
        {"keep_turns": 2.5},
        {"keep_turns": "2"},
        {"max_summary_tokens": 2000.0},
        {"policy": "THRESHOLD"},
        {"instruction": ""},
        {"instruction": "  \n\t"},
        {"instruction": b"Summarize the run."},
        # a setting that does not exist
        {"every_turns": 10},
    ],
    ids=repr,
)
def test_a_setting_that_cannot_work_is_refused(bad):
    """Checked strictly: ``True`` is not a turn count and ``"0.5"`` is not a share, so a
    typo fails when the settings are made instead of compacting at the wrong time."""
    with pytest.raises(ValidationError):
        Compaction(**bad)


@pytest.mark.parametrize(
    "edge",
    [
        {"trigger": 1.0},
        {"trigger": 1},  # an int is a number
        {"trigger": 1e-9},
        {"keep_turns": 0},
        {"keep_turns": 10_000},
        {"max_summary_tokens": 1},
        {"policy": "rent_or_buy"},
        {"instruction": "Summarize."},
    ],
    ids=repr,
)
def test_the_edges_of_each_bound_are_allowed(edge):
    settings = Compaction(**edge)
    for name, value in edge.items():
        assert getattr(settings, name) == value


def test_the_policies_are_exactly_the_adr_s_two():
    """ADR 0009's ``Literal["threshold", "rent_or_buy"]``: no third policy is accepted."""
    assert typing.get_args(Compaction.model_fields["policy"].annotation) == (
        "threshold",
        "rent_or_buy",
    )
    for other in ("never", "always", "rent-or-buy"):
        with pytest.raises(ValidationError):
            Compaction(policy=other)


def test_the_settings_are_a_frozen_value():
    """An Agent's settings are fixed once it is made, so its compaction settings are too.
    Two equal settings are one value (they hash alike)."""
    settings = Compaction(keep_turns=1)
    with pytest.raises(ValidationError):
        settings.keep_turns = 5  # type: ignore[misc]
    assert settings == Compaction(keep_turns=1) and hash(settings) == hash(Compaction(keep_turns=1))
    assert settings != Compaction()


def test_an_instruction_utf8_cannot_encode_is_escaped_where_it_enters():
    """A lone surrogate (from a file name, say) could be neither sent nor logged. As
    everywhere text enters the SDK, it becomes a visible escape."""
    text = "Summarize \udcff the run."
    assert Compaction(instruction=text).instruction == clean_text(text) != text
    assert Compaction(instruction="Résumé, s'il vous plaît.").instruction == (
        "Résumé, s'il vous plaît."
    )


def test_the_methods_take_the_adr_s_parameters():
    assert list(inspect.signature(Compaction.fires).parameters) == [
        "self",
        "state",
        "request",
        "max_context_tokens",
        "price",
    ]
    assert list(inspect.signature(Compaction.through_turn).parameters) == ["self", "state"]
    keyword_only = inspect.Parameter.KEYWORD_ONLY
    parameters = inspect.signature(Compaction.fires).parameters
    assert parameters["max_context_tokens"].kind is parameters["price"].kind is keyword_only


def test_compaction_stays_in_its_module():
    """ADR 0009 R-9: ``Compaction`` stays in meshloop.context with its policy code."""
    assert "Compaction" not in meshloop.__all__ and "DEFAULT_INSTRUCTION" not in meshloop.__all__


def test_the_default_instruction_asks_for_plain_text_and_no_tool_call():
    """The summary call keeps the run's tools (a cache-safe fork), and a model may answer a
    request that has tools with a tool call; its last sentence asks it not to. The summary
    is stored as written, so it asks for no tags around it. It is plain text, not a
    template: nothing is formatted into it."""
    assert DEFAULT_INSTRUCTION.endswith(
        "Do not call any tools while writing this summary; respond with text only."
    )
    assert "plain text" in DEFAULT_INSTRUCTION and "[stored as ...]" in DEFAULT_INSTRUCTION
    assert "{" not in DEFAULT_INSTRUCTION and DEFAULT_INSTRUCTION.isascii()


# ---------------------------------------------------------------------------------------------
# 2. How many turns the summary replaces
# ---------------------------------------------------------------------------------------------

RUN, NONCE = "r", "n0"
SYSTEM = "You look things up."
LOOK = ToolSchema(
    name="look",
    description="Look something up.",
    parameters={"type": "object", "properties": {"q": {"type": "string"}}, "required": ["q"]},
)
PREFIX = prefix_hash(build_request(model="fake", system=SYSTEM, tools=[LOOK], messages=[]))


def next_request(state: RunState):
    """The request the agent would send next for this log (as ``Agent._request`` builds
    it), and the one the last reply answered."""

    def build(messages):
        return build_request(model="fake", system=SYSTEM, tools=[LOOK], messages=messages)

    return build(state.messages()), build(state.messages_before_last_turn())


def asked(turn, *call_ids, state=None, usage=None, text=None, refusal=None):
    """A model call for ``turn`` and its reply, asking for ``call_ids`` (all at once: the
    model may ask for several calls in one reply)."""
    calls_ = tuple(ToolCall(id=c, name="look", arguments=f'{{"q": "{c}"}}') for c in call_ids)
    message = AssistantMessage(
        content=text, tool_calls=calls_, refusal=refusal, provider_state=state
    )
    return [
        ModelRequested(turn=turn, reserved_usd=None, attempt_id=f"a{turn}"),
        ModelResponded(
            turn=turn,
            message=message,
            usage=usage,
            cost_usd=None,
            finish_reason="tool_calls" if call_ids else "stop",
            model=None,
            latency_ms=1.0,
            prefix_hash=PREFIX,
            cache_safe=True,
        ),
    ]


def result(turn, call_id, output=None):
    return ToolFinished(turn=turn, call_id=call_id, name="look", output=output or f"{call_id}: ok")


def tool_turn(turn, *call_ids, state=None, usage=None, output=None):
    """One whole tool round: the reply and a result for each call it asked for. Results are
    stored in the order they finish, which need not be the order asked."""
    ids = call_ids or (f"c{turn}",)
    finished = [result(turn, c, output) for c in reversed(ids)]
    return asked(turn, *ids, state=state, usage=usage) + finished


def fold(*rounds):
    start = RunStarted(run_id=RUN, input="go", model="fake", fingerprint="f", nonce=NONCE)
    return RunState.from_events([start, *itertools.chain.from_iterable(rounds)])


def five_turns(state_on=()):
    return fold(*(tool_turn(n, state=REASONING if n in state_on else None) for n in range(1, 6)))


@pytest.mark.parametrize(
    ("keep_turns", "through"), [(0, 5), (1, 4), (2, 3), (4, 1), (5, 0), (9, 0)]
)
def test_keep_tail_summarizes_all_but_the_last_keep_turns(keep_turns, through):
    """No turn carries provider reasoning, so the last ``keep_turns`` turns are kept word
    for word and the summary replaces the rest. 0 means there is nothing to summarize."""
    assert Compaction(keep_turns=keep_turns).through_turn(five_turns()) == through


@pytest.mark.parametrize("provider_state", [REASONING, SIGNED], ids=["reasoning", "signed"])
@pytest.mark.parametrize(
    ("with_state", "through"),
    [
        pytest.param({5}, 5, id="the last turn"),
        pytest.param({4}, 5, id="the first kept turn"),
        pytest.param({3}, 3, id="a summarized turn only"),
        pytest.param({1, 2}, 3, id="early turns only"),
        pytest.param({1, 4}, 5, id="a summarized and a kept turn"),
    ],
)
@pytest.mark.proof(
    "Compaction.through_turn never keeps a turn that carries provider reasoning after a summary: it then summarizes every turn"
)
def test_a_kept_turn_with_provider_reasoning_means_simple_compaction(
    provider_state, with_state, through
):
    """Reasoning a provider binds to the whole history before it (Anthropic's signed
    thinking) fails its check, or is dropped, when it is sent after a summary. So when a
    turn that keep-tail would keep carries a ``provider_state``, nothing older than the
    summary is sent again: the summary replaces every turn. Reasoning on a turn that the
    summary replaces anyway is never sent again, so keep-tail stays."""
    state = fold(
        *(tool_turn(n, state=provider_state if n in with_state else None) for n in range(1, 6))
    )
    assert Compaction(keep_turns=2).through_turn(state) == through


@pytest.mark.parametrize(
    "reply",
    [
        pytest.param({"text": "Let me look that up first."}, id="text"),
        pytest.param(
            {"text": "<thinking>first a, then b</thinking>"}, id="text that looks like thinking"
        ),
        pytest.param({"text": "日本語で答えます 🙂"}, id="non-ASCII text"),
        pytest.param({"refusal": "I can only look up public pages."}, id="a refusal note"),
    ],
)
def test_text_in_a_kept_turn_is_not_provider_reasoning(reply):
    """Only a ``provider_state`` is reasoning a provider binds to the history. A turn's text
    or refusal note, whatever it says, is sent again as it is, so keep-tail stays: the
    last ``keep_turns`` turns are kept word for word."""
    state = fold(*([*asked(n, f"c{n}", **reply), result(n, f"c{n}")] for n in range(1, 6)))
    for turn in state.turns:
        message = turn.response.message
        assert (message.content or message.refusal) and message.provider_state is None
    assert Compaction(keep_turns=2).through_turn(state) == 3
    assert Compaction(keep_turns=1).through_turn(state) == 4
    assert Compaction(keep_turns=0).through_turn(state) == 5


def test_with_fewer_turns_than_keep_turns():
    """Keep-tail would keep every turn, so there is nothing to summarize, unless a turn
    carries reasoning: then all of them are summarized (ADR 0009 Appendix A, M38: two
    turns, the second with reasoning, give a summary of turns 1-2)."""
    plain = fold(tool_turn(1), tool_turn(2))
    reasoned = fold(tool_turn(1), tool_turn(2, state=REASONING))
    assert Compaction().through_turn(plain) == 0
    assert Compaction().through_turn(reasoned) == 2
    assert Compaction(keep_turns=1).through_turn(reasoned) == 2


def test_a_run_with_no_turn_has_nothing_to_summarize():
    for keep_turns in (0, 2):
        assert Compaction(keep_turns=keep_turns).through_turn(fold()) == 0


def test_parallel_calls_count_as_one_turn_and_stay_together():
    """``keep_turns`` counts model replies, not messages: a reply that asked for three calls
    is one turn, kept or summarized with all three results."""
    state = fold(tool_turn(1), tool_turn(2, "c2a", "c2b", "c2c"), tool_turn(3))
    assert len(state.messages()) == 1 + 2 + 4 + 2
    assert Compaction(keep_turns=1).through_turn(state) == 2
    assert Compaction(keep_turns=2).through_turn(state) == 1
    with_state = fold(tool_turn(1), tool_turn(2, "c2a", "c2b", state=SIGNED), tool_turn(3))
    assert Compaction(keep_turns=2).through_turn(with_state) == 3


def test_a_turn_that_waits_for_an_approval_cannot_be_summarized():
    """Two calls in one reply; one ran, the other waits for a person. The turn is not
    complete, so it can be neither summarized (its last result would follow a summary that
    has no call for it) nor sent: there is nothing to compact until it has every result."""
    waiting = ToolCall(id="c2b", name="look", arguments='{"q": "c2b"}')
    paused = [
        *tool_turn(1),
        *asked(2, "c2a", "c2b"),
        result(2, "c2a"),
        ApprovalRequested(turn=2, call=waiting),
    ]
    for keep_turns in (0, 1, 2):
        assert Compaction(keep_turns=keep_turns).through_turn(fold(paused)) == 0
    reasoned = [*tool_turn(1), *asked(2, "c2a", "c2b", state=SIGNED), result(2, "c2a")]
    assert Compaction(keep_turns=0).through_turn(fold(reasoned)) == 0
    decided = [*paused, ApprovalDecided(call_id="c2b", approved=True), result(2, "c2b")]
    assert Compaction(keep_turns=1).through_turn(fold(decided)) == 1


def test_a_side_effect_whose_outcome_is_unknown_holds_its_turn_open():
    """The same rule for a log folded from events: a side effect started and has no result,
    and a person was asked what it did. Until they answer, nothing is summarized."""
    cut_off = ToolCall(id="c2", name="look", arguments='{"q": "c2"}')
    key = idempotency_key(RUN, "c2", NONCE)
    log = [
        *tool_turn(1),
        *asked(2, "c2"),
        ToolStarted(turn=2, call_id="c2", name="look", idempotency_key=key, attempt_id="t1"),
        OutcomeRequested(turn=2, call=cut_off, note="it passed its timeout"),
    ]
    state = fold(log)
    assert state.cut_off_calls() == (cut_off,)
    assert Compaction(keep_turns=0).through_turn(state) == 0
    answered = [*log, ToolFinished(turn=2, call_id="c2", name="look", output="sent", reported=True)]
    assert Compaction(keep_turns=0).through_turn(fold(answered)) == 2


class Crash(BaseException):
    """The process dying at this exact point (a BaseException, so nothing catches it)."""


class CrashAfterFirstStart(Hooks):
    def __init__(self) -> None:
        self.fired = False

    def on_event(self, run_id, record):
        if isinstance(record.event, ToolStarted) and not self.fired:
            self.fired = True
            raise Crash()


@pytest.mark.asyncio
@pytest.mark.proof(
    "Compaction.through_turn summarizes nothing while a tool round cut off by a crash waits for a person to say what happened"
)
async def test_an_outcome_unknown_pause_from_a_real_crash_cannot_be_summarized():
    """A real run: a lookup, then two emails asked for at once; the process dies right
    after the first email's intent record. The resumed run pauses with ``outcome_unknown``.
    Its last turn waits for a person, so there is nothing to compact; once the person has
    answered and the round is complete, the summary may replace it."""
    sent: list[str] = []

    @tool
    def look(q: str) -> str:
        """Look something up."""
        return f"found {q}"

    @tool(side_effect=True)
    async def send(to: str) -> str:
        """Send an email."""
        sent.append(to)
        return "sent"

    journal = MemoryJournal()
    llm = FakeLLM(
        calls(call("look", {"q": "addresses"}, id="c1")),
        calls(call("send", {"to": "a@example.com"}, id="c2"), call("send", {"to": "b"}, id="c3")),
        reply("Both are out."),
    )
    tools = [look, send]
    crashing = Agent(
        "fake", provider=llm, tools=tools, journal=journal, hooks=[CrashAfterFirstStart()]
    )
    agent = Agent("fake", provider=llm, tools=tools, journal=journal)
    async with asyncio.timeout(TIMEOUT_S):
        with pytest.raises(Crash):
            await crashing.arun("email a and b", run_id="r")
        paused = await agent.arun(run_id="r")
        events = [record.event for record in await journal.load("r")]
    assert paused.stop_reason is StopReason.OUTCOME_UNKNOWN
    state = RunState.from_events(events)
    assert state.last_turn is not None and state.last_turn.pending
    for keep_turns in (0, 1, 2):
        assert Compaction(keep_turns=keep_turns).through_turn(state) == 0

    async with asyncio.timeout(TIMEOUT_S):
        done = await agent.arun(
            run_id="r", outcomes={c.id: "Not sent." for c in paused.unknown_outcomes}
        )
    assert done.stop_reason is StopReason.ANSWER
    # The log just before the third model call: the round of two emails is complete.
    third = next(
        n for n, e in enumerate(done.events) if isinstance(e, ModelRequested) and e.turn == 3
    )
    complete = RunState.from_events(list(done.events[:third]))
    assert not complete.last_turn.pending
    assert Compaction(keep_turns=1).through_turn(complete) == 1
    assert Compaction(keep_turns=0).through_turn(complete) == 2


def reasoning_reply(*tool_calls, text=None):
    message = AssistantMessage(content=text, tool_calls=tuple(tool_calls), provider_state=SIGNED)
    return ModelResponse(message=message, usage=Usage(input_tokens=100, output_tokens=5))


@pytest.mark.asyncio
async def test_the_shape_is_read_from_the_log_alone(tmp_path):
    """A resumed run must choose the same shape as the run that never stopped, whichever
    provider or wrapper serves it. ``through_turn`` reads nothing but the fold, so a log
    written to disk and read back by another journal gives the same answer."""

    @tool
    def look(q: str) -> str:
        """Look something up."""
        return f"found {q}"

    llm = FakeLLM(
        calls(call("look", {"q": "a"})),
        reasoning_reply(call("look", {"q": "b"})),
        calls(call("look", {"q": "c"})),
    )
    journal = JsonlJournal(tmp_path, full_fsync=False)  # the fold is tested here, not the disk
    try:
        agent = Agent("fake", provider=llm, tools=[look], journal=journal, max_turns=3)
        async with asyncio.timeout(TIMEOUT_S):
            run = await agent.arun("go", run_id="disk")
    finally:
        journal.close()
    reread = JsonlJournal(tmp_path, full_fsync=False)
    try:
        async with asyncio.timeout(TIMEOUT_S):
            events = [record.event for record in await reread.load("disk")]
    finally:
        reread.close()
    assert events == list(run.events)
    live, loaded = RunState.from_events(list(run.events)), RunState.from_events(events)
    for keep_turns, through in ((1, 2), (2, 3), (0, 3)):
        settings = Compaction(keep_turns=keep_turns)
        assert settings.through_turn(live) == settings.through_turn(loaded) == through


def test_the_decisions_leave_the_fold_as_it_was():
    state = five_turns(state_on={4})
    before = (list(state.events), len(state.turns), state.messages())
    request, _ = next_request(state)
    settings = Compaction(policy="rent_or_buy", keep_turns=1)
    settings.through_turn(state)
    settings.fires(state, request, max_context_tokens=10**9, price=Price(input=1.0, output=1.0))
    assert (list(state.events), len(state.turns), state.messages()) == before


# ---------------------------------------------------------------------------------------------
# 3. Whether the policy fires, on logs from today's events
# ---------------------------------------------------------------------------------------------

PRICE = Price(input=4.0, output=8.0, cache_read=0.5, cache_write=5.0)  # exact binary sums


def new_bytes(state: RunState) -> int:
    """The bytes the next request adds to the call the last reply answered."""
    following, sent = next_request(state)
    assert render(following).startswith(render(sent))
    return len(render(following)) - len(render(sent))


def new_part(state: RunState) -> int:
    """``typical`` minus the last reply's count: the new bytes at four per token, and the
    margin."""
    return (new_bytes(state) + 3) // 4 + 2048


def new_part_most(state: RunState) -> int:
    """``most`` minus the last reply's count: the new bytes at one per token, and the
    margin. The money rule prices the new part at this."""
    return new_bytes(state) + 2048


def test_threshold_counts_every_result_of_a_parallel_round():
    """Three calls in one reply: all three results are new bytes of the next request, so
    all three count towards the trigger."""
    big = "x" * 4_000
    state = fold(
        tool_turn(1, usage=Usage(input_tokens=1_000)),
        tool_turn(2, "a", "b", "c", usage=Usage(input_tokens=2_000), output=big),
    )
    following, _ = next_request(state)
    typical = 2_000 + new_part(state)
    assert typical > 2_000 + 3 * 4_000 // 4  # the three results are in it
    half = Compaction(trigger=0.5)
    assert half.fires(state, following, max_context_tokens=2 * typical, price=None) is True
    assert half.fires(state, following, max_context_tokens=2 * typical + 1, price=None) is False


def test_the_policy_may_fire_on_a_paused_log_but_nothing_is_summarized():
    """``fires`` answers only the policy's question. On a log that waits for a person the
    policy can say yes, and ``through_turn`` still says there is nothing to summarize: the
    agent compacts only when both agree and the next step is a model call."""
    cut_off = ToolCall(id="c2", name="look", arguments='{"q": "c2"}')
    key = idempotency_key(RUN, "c2", NONCE)
    state = fold(
        tool_turn(1, usage=Usage(input_tokens=5_000)),
        asked(2, "c2", usage=Usage(input_tokens=6_000)),
        [
            ToolStarted(turn=2, call_id="c2", name="look", idempotency_key=key, attempt_id="t"),
            OutcomeRequested(turn=2, call=cut_off),
        ],
    )
    following, _ = next_request(state)
    settings = Compaction(keep_turns=0, trigger=0.5)
    assert settings.fires(state, following, max_context_tokens=100, price=None) is True
    assert settings.through_turn(state) == 0


def logged(*counts, unknown=()):
    """Tool turns, one per logged ``(input_tokens, cache_read_tokens)``; the calls in
    ``unknown`` reported no counts."""
    return fold(
        *(
            tool_turn(n, usage=None if n in unknown else Usage(input_tokens=i, cache_read_tokens=r))
            for n, (i, r) in enumerate(counts, start=1)
        )
    )


# Five calls, each reading the one before's prompt from the cache: the first prompt is 10,000
# tokens, and each of turns 1-4 adds 100,000. Call 6 has a prompt of 430,000 (turn 5 adds
# 20,000) and reads a part of it from the cache.
GROWING = (
    (10_000, 0),
    (110_000, 10_000),
    (210_000, 110_000),
    (310_000, 210_000),
    (410_000, 310_000),
)


def keep_tail_boundary(delta, summary):
    """The least cache read for call 6 at which rent_or_buy with keep_turns=2 fires on
    GROWING: the summary would replace turns 1-4 (400,000 tokens beyond the start), and keep
    turns 5 and 6, which have to be written into the cache again."""
    kept = 430_000 + delta - 410_000
    buy = 0.5 * 430_000 + 5.0 * delta + 8.0 * summary + 5.0 * (summary + kept)
    earlier = 0.5 * (100_000 + 200_000 + 300_000)  # calls 3-5 re-read turns 1, 1-2, 1-3
    return 10_000 + int((buy - earlier) * 2)  # each token re-read costs 0.5; all sums exact


def test_rent_or_buy_fires_at_its_boundary_on_a_keep_tail_log():
    """The cache reads of the turns a summary would replace pay for compacting, the kept
    turns included. One cache-read token less, and it waits."""
    state = logged(*GROWING, (430_000, 0))
    following, _ = next_request(state)
    summary = 1_000
    boundary = keep_tail_boundary(new_part_most(state), summary)
    assert 10_000 < boundary - 10_000 <= 400_000  # a real rent, below the old turns' size

    def fires(cache_read):
        log = logged(*GROWING, (430_000, cache_read))
        settings = Compaction(policy="rent_or_buy", keep_turns=2, max_summary_tokens=summary)
        return settings.fires(log, following, max_context_tokens=10**9, price=PRICE)

    assert fires(boundary) is True
    assert fires(boundary - 1) is False
    assert fires(boundary + 1) is True


def test_rent_or_buy_does_not_count_the_kept_turns_as_rent():
    """Under keep-tail the kept turns are sent again after a compaction, so re-reading them
    is not rent that compacting saves: the rent counts each call's re-reading only up to
    the old turns' size, and the price of compacting includes writing the kept turns into
    the cache again. Here three big turns are followed by three small ones (2,000 tokens
    each). With keep_turns=3 the last call re-read turn 4, which would be kept; counted,
    those 2,000 tokens would make the rent reach the price. With keep_turns=0 nothing is
    kept: compacting is cheaper, and the policy fires."""
    counts = (*GROWING[:4], (312_000, 310_000), (314_000, 312_000))
    state = logged(*counts)
    following, _ = next_request(state)
    delta = new_part_most(state)
    rereads = [max(0, read - 10_000) for _, read in counts]
    old = 310_000 - 10_000  # turns 1-3: call 4's prompt beyond the start
    rent = 0.5 * sum(min(tokens, old) for tokens in rereads)
    uncapped = 0.5 * sum(rereads)
    kept = 314_000 + delta - 310_000
    fixed = 0.5 * 314_000 + 5.0 * delta + 5.0 * kept  # the summary call's input; the kept turns
    summary = int((rent - fixed) // 13) + 1  # 8 per output token, and 5 to write it
    assert rent < fixed + 13 * summary <= uncapped  # only the cap stands between them
    keep_tail = Compaction(policy="rent_or_buy", keep_turns=3, max_summary_tokens=summary)
    assert keep_tail.through_turn(state) == 3
    assert keep_tail.fires(state, following, max_context_tokens=10**9, price=PRICE) is False
    simple = keep_tail.model_copy(update={"keep_turns": 0})
    assert simple.through_turn(state) == 6
    assert simple.fires(state, following, max_context_tokens=10**9, price=PRICE) is True


@pytest.mark.parametrize(
    "unknown",
    [1, 3, 5, 6],
    ids=["the first call", "a middle call", "the call after the old turns", "the last call"],
)
@pytest.mark.proof(
    "rent_or_buy waits where the full log would just compact, if any one reply's token counts are missing"
)
def test_unknown_usage_only_makes_rent_or_buy_fire_later(unknown):
    """A reply without token counts adds no rent, and a missing count prices compacting at
    its worst, so a log with a gap never fires where the full log would not: at the full
    log's own boundary, each gap makes it wait."""
    probe = logged(*GROWING, (430_000, 0))
    following, _ = next_request(probe)
    summary = 1_000
    boundary = keep_tail_boundary(new_part_most(probe), summary)
    settings = Compaction(policy="rent_or_buy", keep_turns=2, max_summary_tokens=summary)
    full = logged(*GROWING, (430_000, boundary))
    with_gap = logged(*GROWING, (430_000, boundary), unknown={unknown})
    assert settings.fires(full, following, max_context_tokens=10**9, price=PRICE) is True
    assert settings.fires(with_gap, following, max_context_tokens=10**9, price=PRICE) is False


def test_without_the_last_count_rent_or_buy_waits_for_the_trigger():
    """Without the last reply's count, the request's size is only estimated from its
    bytes, which can be fewer tokens than the provider will charge for, and compacting
    would look cheaper than it is. So the money rule waits; the trigger still fires, on
    the whole request."""
    full = logged(*GROWING, (430_000, 410_000))
    gap = logged(*GROWING, (430_000, 410_000), unknown={6})
    following, _ = next_request(full)
    settings = Compaction(policy="rent_or_buy", keep_turns=0)
    assert settings.fires(full, following, max_context_tokens=10**9, price=PRICE) is True
    assert settings.fires(gap, following, max_context_tokens=10**9, price=PRICE) is False
    whole = estimate_tokens(following).typical
    assert settings.fires(gap, following, max_context_tokens=whole, price=PRICE) is True


def test_threshold_never_weighs_money_even_when_a_price_is_given():
    """``"threshold"`` compacts at its trigger and only there. On a log where re-reading
    the old turns has already cost more than compacting would (``"rent_or_buy"`` fires),
    it still waits while it is under the trigger, with a price or without one, and fires
    once the request reaches the trigger."""
    state = logged(*GROWING, (430_000, 410_000))
    following, _ = next_request(state)
    money = Compaction(policy="rent_or_buy", keep_turns=0)
    assert money.fires(state, following, max_context_tokens=10**9, price=PRICE) is True
    threshold = money.model_copy(update={"policy": "threshold"})
    for price in (PRICE, Price(input=1.0, output=1.0), None):
        assert threshold.fires(state, following, max_context_tokens=10**9, price=price) is False
    typical = 430_000 + new_part(state)
    at_trigger = typical * 5 // 4  # 0.8 of it is at most the typical size
    reached = threshold.fires(state, following, max_context_tokens=at_trigger, price=PRICE)
    assert reached is True


# One CJK character is 3 bytes in UTF-8, and a tokenizer often makes one token of it (more
# for a rare one). So 60,000 characters are 180,000 bytes and at least 60,000 tokens, while
# the four-bytes-per-token guess says 45,000.
CJK = "".join(chr(0x4E00 + n % 2_000) for n in range(60_000))


def test_rent_or_buy_prices_what_is_new_at_its_most():
    """The money rule prices the new part of the request at one token per byte, not at the
    four-bytes-per-token guess, which text such as CJK or emoji outruns. Here the last
    tool result is 60,000 CJK characters. Priced at the guess, compacting would look
    cheaper than the rent, and the policy would fire; at one token per character, a fair
    count for such text, compacting costs more than the rent saves. So it waits, and the
    trigger still fires."""
    counts = (*GROWING, (430_000, 410_000))
    state = fold(
        *(
            tool_turn(
                n, usage=Usage(input_tokens=i, cache_read_tokens=r), output=CJK if n == 6 else None
            )
            for n, (i, r) in enumerate(counts, start=1)
        )
    )
    following, _ = next_request(state)
    settings = Compaction(policy="rent_or_buy", keep_turns=0, max_summary_tokens=2_000)
    assert settings.through_turn(state) == 6  # every turn is old: no kept turn to price
    rent = 0.5 * sum(max(0, read - 10_000) for _, read in counts)

    def buy(new_tokens):  # the summary call's input, its output, and writing the summary
        return 0.5 * 430_000 + 5.0 * new_tokens + 8.0 * 2_000 + 5.0 * 2_000

    overhead = new_bytes(state) - len(CJK.encode())  # the reply and the message around it
    one_per_character = len(CJK) + overhead + 2048
    assert buy(new_part(state)) < rent < buy(one_per_character) < buy(new_part_most(state))
    assert settings.fires(state, following, max_context_tokens=10**9, price=PRICE) is False
    whole = 430_000 + new_part(state)
    assert settings.fires(state, following, max_context_tokens=whole, price=PRICE) is True


def test_rent_or_buy_weighs_nothing_when_there_is_nothing_to_summarize():
    """Two turns and keep_turns=2: keep-tail would keep both, so nothing can be saved."""
    state = fold(
        tool_turn(1, usage=Usage(input_tokens=10_000)),
        tool_turn(2, usage=Usage(input_tokens=500_000, cache_read_tokens=10_000)),
    )
    following, _ = next_request(state)
    settings = Compaction(policy="rent_or_buy", keep_turns=2)
    assert settings.through_turn(state) == 0
    assert settings.fires(state, following, max_context_tokens=10**9, price=PRICE) is False


def test_rent_or_buy_never_fires_with_nothing_to_summarize_whatever_the_counts():
    """Five turns and keep_turns=5: nothing would be summarized, so nothing can be saved,
    even when the counts are odd. Here a later prompt is smaller than the first (as after
    a provider trims a history, or after a summary), so the first call's prompt is not the
    smallest; read as old turns, it would make a large rent."""
    counts = ((300_000, 0), (10_000, 0), (310_000, 300_000), (320_000, 310_000), (330_000, 320_000))
    state = logged(*counts)
    following, _ = next_request(state)
    settings = Compaction(policy="rent_or_buy", keep_turns=5, max_summary_tokens=1)
    assert settings.through_turn(state) == 0
    assert settings.fires(state, following, max_context_tokens=10**9, price=PRICE) is False
    simple = settings.model_copy(update={"keep_turns": 0})  # the same log does pay for one
    assert simple.fires(state, following, max_context_tokens=10**9, price=PRICE) is True


def other_start(request, **changes):
    """``request`` with its system prompt or its first user message changed."""
    system, first, *rest = request.messages
    if "system" in changes:
        system = system.model_copy(update={"content": changes["system"]})
    if "first" in changes:
        first = UserMessage(content=changes["first"])
    return request.model_copy(update={"messages": (system, first, *rest)})


@pytest.mark.parametrize(
    "changes",
    [{"system": "Other."}, {"first": "went"}],
    ids=["another system prompt", "another first message"],
)
def test_rent_or_buy_waits_when_the_request_does_not_continue_the_counted_call(changes):
    """The last reply's count is for the call it answered. A request that does not start
    with that call's bytes (another system prompt: another prefix hash; or the same prefix
    hash and other messages) is estimated whole, from its bytes, which can be fewer tokens
    than the provider will count: compacting would look cheap. So the money rule waits,
    where the request that does continue the call fires; the trigger still fires."""
    state = logged(*GROWING, (430_000, 410_000))
    following, _ = next_request(state)
    settings = Compaction(policy="rent_or_buy", keep_turns=0)
    assert settings.fires(state, following, max_context_tokens=10**9, price=PRICE) is True
    other = other_start(following, **changes)
    assert not render(other).startswith(render(next_request(state)[1]))
    assert settings.fires(state, other, max_context_tokens=10**9, price=PRICE) is False
    whole = estimate_tokens(other).typical
    assert whole < 430_000  # the bytes alone say far less than the provider counted
    assert settings.fires(state, other, max_context_tokens=whole, price=PRICE) is True


def test_the_first_user_message_is_never_summarized():
    """The summary replaces turns, never the run's input: ``through_turn`` counts model
    replies only, so the first user message stays the start of every request (the second
    cache breakpoint keeps it cached after a compaction)."""
    state = five_turns()
    following, _ = next_request(state)
    assert following.messages[1] == UserMessage(content="go")
    assert Compaction(keep_turns=0).through_turn(state) == len(state.turns) == 5
