"""The decision order: what `Agent._decide` does next when the log says several things at once.

`_decide` is pure: it reads the run's state (the fold of its log) and the Agent's settings. It
checks its steps in one fixed order (DESIGN.md, "The decision order"), and that order is
`meshloop.agent._DECISION_ORDER`. When two steps could decide, the earlier one does, so the
order says which word a run ends with when, say, the user presses Stop just as the budget runs
out.

This file holds that promise in three parts:

1. Every step in the order is reached: a table gives one log per step, and a step with no row,
   or a row that lands on another step, fails. So a step added later cannot go untested.
2. The pairs of steps that matter most, each with a test that says why: a cut-off call before
   every stop, a budget whose cost is unknown before a cancel, a cancel before a spent budget,
   every stop before the calls of the last reply, a loop before an approval, the calls of the
   last reply before max_turns, and max_turns before the breaker.
3. Every pair of steps (171, the last step "call the model" aside) is a row of one table: a log
   where both steps hold, which the earlier one must decide (110 pairs), or the reason the two
   cannot hold at once in a log a run writes (43). A pair left out fails the table test.

Swapping 5 and 6, 6 and 7, or 11 and 12 once passed every test. Later, a loop moved before the
stops, a rejected key moved after them, and the stops moved before a final reply still passed
every test of this claim, because part 2 listed only the pairs someone had thought of; part 3
leaves no pair to think of. Each row also checks that both of its steps hold (`HOLDS`, one
condition per step, written apart from the agent's order), so a row cannot quietly stop testing
its pair.

The logs are written by hand, event by event, and folded by the SDK's own `RunState`, which
refuses a log no run could write. No model and no tool is called.
"""

from collections.abc import Callable
from dataclasses import dataclass, field
from itertools import combinations
from typing import Any, get_args

import pytest
from pydantic import BaseModel

from meshloop import (
    Agent,
    CancelRequested,
    ModelFailed,
    ModelRequested,
    ModelResponded,
    Price,
    RunStarted,
    StopReason,
    ToolCall,
    ToolFinished,
    ToolStarted,
    Usage,
    tool,
)
from meshloop._compaction import Compact
from meshloop.agent import (
    _DECISION_ORDER,
    _STOPPING,
    MODEL_ATTEMPTS,
    AskApproval,
    AwaitOutcome,
    CallModel,
    Finish,
    FinishStored,
    RunTools,
    SendBack,
    _DecisionStep,
    _declined,
)
from meshloop.context import Compaction, handle_for
from meshloop.events import AnswerRejected, Event, StopRequested, ToolOutputStored
from meshloop.state import RunState
from meshloop.testing import FakeLLM
from meshloop.tools import idempotency_key
from meshloop.types import AssistantMessage, RunLimits

ORDER_CLAIM = (
    "the decision order is pinned: every step is reached, and where two steps could both "
    "decide, the earlier one does"
)
MODEL = "fake"
PRICES = {MODEL: Price(input=1.0, output=1.0)}
USAGE = Usage(input_tokens=100, output_tokens=10)
# Asks for a summary as soon as one turn is finished: any request is over the trigger, and any
# turn is worth replacing.
EAGER = Compaction(trigger=1e-6, keep_turns=0, max_summary_tokens=1)
COMPACTS: dict[str, Any] = {"max_context_tokens": 100_000, "compaction": EAGER}


class Refunded(BaseModel):
    order: int


# An agent whose answers must match a shape, and get one more try when they do not.
ONE_RETRY: dict[str, Any] = {"output_type": Refunded, "output_retries": 1}


@tool
def lookup(order: int) -> str:
    """Look up an order."""
    return f"order {order}: arrived broken"


@tool(requires_approval=True)
def refund(order: int) -> str:
    """Refund an order."""
    return f"refunded order {order}"


@tool(side_effect=True)
def send_email(to: str) -> str:
    """Send an email."""
    return f"sent to {to}"


@tool(max_cost_usd=0.5)
def search(query: str) -> str:
    """Search. A paid call, which says what it can cost at most."""
    return f"found {query}"


# ---- logs, written by hand --------------------------------------------------------------------


def lookup_call(turn: int, order: int = 7) -> ToolCall:
    return ToolCall(id=f"c{turn}", name="lookup", arguments=f'{{"order": {order}}}')


@dataclass
class Log:
    """A run's events, built in the order a run writes them."""

    limits: RunLimits = field(default_factory=RunLimits)
    events: list[Event] = field(default_factory=list)
    requests: int = 0

    def __post_init__(self) -> None:
        self.events.append(
            RunStarted(
                run_id="r",
                input="Refund order 7 if it arrived broken.",
                model=MODEL,
                fingerprint="f" * 64,
                nonce="n",
                limits=self.limits,
            )
        )

    def request(self, turn: int) -> "Log":
        self.requests += 1
        self.events.append(
            ModelRequested(turn=turn, reserved_usd=0.0, attempt_id=f"a{self.requests}")
        )
        return self

    def reply(
        self,
        turn: int,
        *calls: ToolCall,
        text: str | None = None,
        refusal: str | None = None,
        cost_usd: float | None = 0.001,
        finish_reason: str | None = None,
    ) -> "Log":
        self.request(turn)
        message = AssistantMessage(content=text, tool_calls=calls, refusal=refusal)
        self.events.append(
            ModelResponded(
                turn=turn,
                message=message,
                usage=USAGE,
                cost_usd=cost_usd,
                finish_reason=finish_reason or ("tool_calls" if calls else "stop"),
                model=MODEL,
                latency_ms=1.0,
                prefix_hash="h",
                cache_safe=True,
            )
        )
        return self

    def result(self, turn: int, call: ToolCall, output: str = "order 7: arrived broken") -> "Log":
        self.events.append(ToolFinished(turn=turn, call_id=call.id, name=call.name, output=output))
        return self

    def store(self, turn: int, call: ToolCall) -> "Log":
        """The call's long output is in the log; a crash took the result that follows it."""
        self.events.append(
            ToolOutputStored(
                turn=turn,
                call_id=call.id,
                name=call.name,
                handle=handle_for("r", call.id),
                text="x" * 3_000,
                duration_ms=1.0,
            )
        )
        return self

    def start(self, turn: int, call: ToolCall) -> "Log":
        self.events.append(
            ToolStarted(
                turn=turn,
                call_id=call.id,
                name=call.name,
                idempotency_key=idempotency_key("r", call.id, "n"),  # the key the run gives it
            )
        )
        return self

    def stop_run(self, turn: int) -> "Log":
        """A hook stopped the run before the calls of ``turn`` started."""
        why = StopRequested(turn=turn, stop_reason=StopReason.CANCELLED, reason="desk closed")
        self.events.append(why)
        return self

    def fail(self, turn: int, *, retryable: bool) -> "Log":
        self.request(turn)
        self.events.append(
            ModelFailed(turn=turn, error="the key was rejected", status=401, retryable=retryable)
        )
        return self

    def too_long(self, turn: int) -> "Log":
        self.request(turn)
        self.events.append(
            ModelFailed(turn=turn, error="too long", status=400, retryable=False, too_long=True)
        )
        return self

    def turn(self, number: int, order: int = 7) -> "Log":
        """A whole tool turn: the model asks for a lookup, and the lookup answers."""
        call = lookup_call(number, order)
        return self.reply(number, call).result(number, call)

    def state(self) -> RunState:
        return RunState.from_events(self.events)


def agent(**settings: Any) -> Agent:
    """An agent with the three kinds of tool, whose model is never called here."""
    options: dict[str, Any] = {"loop_limit": None, "max_turns": 50}
    options.update(settings)
    if options.get("budget_usd") is not None:
        options.setdefault("prices", PRICES)
        options.setdefault("max_output_tokens", 100)
    return Agent(MODEL, provider=FakeLLM(), tools=[lookup, refund, send_email, search], **options)


def decide(state: RunState, *, cancelled: bool = False, **settings: Any) -> tuple[str, Any]:
    return agent(**settings)._decide_step(state, cancelled=cancelled)


# ---- 1. every step is reached ----------------------------------------------------------------


@dataclass(frozen=True)
class Case:
    """A log that reaches one step, the settings it is decided under, and what must come out."""

    log: Callable[[], Log]
    expect: Callable[[Any], bool]
    cancelled: bool = False
    settings: dict[str, Any] = field(default_factory=dict)


def stops(reason: StopReason) -> Callable[[Any], bool]:
    return lambda action: isinstance(action, Finish) and action.reason is reason


EMAIL = ToolCall(id="e1", name="send_email", arguments='{"to": "a@example.com"}')
REFUND = ToolCall(id="f1", name="refund", arguments='{"order": 7}')
SEARCH = ToolCall(id="s1", name="search", arguments='{"query": "order 7"}')
# What the worst case of a model call is told from.
PRICED: dict[str, Any] = {"prices": PRICES, "max_output_tokens": 100}


def shared(log: Log) -> Log:
    """``log`` as that of an agent that runs beside others, with too small a part of its caller's
    budget for one more call of the model, or of ``search``."""
    started = log.events[0]
    assert isinstance(started, RunStarted)
    log.events[0] = started.model_copy(update={"share_usd": 0.0001})
    return log


def breaker_log() -> Log:
    log = Log().turn(1)
    for _ in range(MODEL_ATTEMPTS):  # each request of turn 2 got no reply: a crash each time
        log.request(2)
    return log


def loop_log() -> Log:
    log = Log().turn(1).turn(2)
    return log.reply(3, lookup_call(3))  # the third time, with the same result twice before


# One row per step of the decision order, in that order.
STEPS: dict[str, Case] = {
    "refused": Case(
        lambda: Log().reply(
            1, text=None, refusal="I can't help with that.", finish_reason="refusal"
        ),
        stops(StopReason.REFUSED),
    ),
    "send_back": Case(
        lambda: Log().reply(1, text="Refunded."),
        lambda action: isinstance(action, SendBack) and "Refunded" in action.feedback,
        settings=ONE_RETRY,
    ),
    "final": Case(lambda: Log().reply(1, text="Refunded."), stops(StopReason.ANSWER)),
    "model_failed": Case(lambda: Log().turn(1).fail(2, retryable=False), stops(StopReason.ERROR)),
    "finish_stored": Case(
        lambda: Log().reply(1, lookup_call(1)).store(1, lookup_call(1)),
        lambda action: (
            isinstance(action, FinishStored) and [o.call_id for o in action.outputs] == ["c1"]
        ),
    ),
    "cut_off": Case(
        lambda: Log().reply(1, EMAIL).start(1, EMAIL),
        lambda action: isinstance(action, AwaitOutcome) and action.calls == (EMAIL,),
    ),
    "cost_unknown": Case(
        lambda: Log().reply(1, lookup_call(1), cost_usd=None).result(1, lookup_call(1)),
        stops(StopReason.ERROR),
        settings={"budget_usd": 1.0},
    ),
    "cancelled": Case(lambda: Log().turn(1), stops(StopReason.CANCELLED), cancelled=True),
    "budget": Case(
        lambda: Log().reply(1, lookup_call(1), cost_usd=0.02).result(1, lookup_call(1)),
        stops(StopReason.BUDGET),
        settings={"budget_usd": 0.01},
    ),
    "stop_run": Case(
        lambda: Log().reply(1, lookup_call(1)).stop_run(1),
        lambda action: stops(StopReason.CANCELLED)(action) and action.error == "desk closed",
    ),
    "max_tool_calls": Case(
        lambda: Log().turn(1).reply(2, lookup_call(2)),
        stops(StopReason.MAX_TOOL_CALLS),
        settings={"max_tool_calls": 1},
    ),
    "loop": Case(loop_log, stops(StopReason.LOOP_DETECTED), settings={"loop_limit": 2}),
    "approval": Case(
        lambda: Log().reply(1, REFUND),
        lambda action: isinstance(action, AskApproval) and action.calls == (REFUND,),
    ),
    "share": Case(
        lambda: shared(Log().reply(1, SEARCH)),
        lambda action: stops(StopReason.BUDGET)(action) and "other agents run" in action.error,
    ),
    "run_tools": Case(
        lambda: Log().reply(1, lookup_call(1)),
        lambda action: isinstance(action, RunTools) and action.calls == (lookup_call(1),),
    ),
    "max_turns": Case(
        lambda: Log().turn(1).turn(2), stops(StopReason.MAX_TURNS), settings={"max_turns": 2}
    ),
    "breaker": Case(breaker_log, stops(StopReason.ERROR)),
    "compact": Case(
        lambda: Log().turn(1).turn(2),
        lambda action: action == Compact(through=2, most=action.most),
        settings=COMPACTS,
    ),
    "context_full": Case(
        lambda: Log().turn(1),
        stops(StopReason.CONTEXT_FULL),
        settings={"max_context_tokens": 1},
    ),
    "call_model": Case(lambda: Log().turn(1), lambda action: isinstance(action, CallModel)),
}


def test_the_table_has_one_row_for_each_step_of_the_order_in_order():
    """The decision order is the Literal's own order, and this file's table follows it, one row per step: a step added to the order without a row here fails, and so does a row for a step the order no longer has."""
    assert get_args(_DecisionStep) == _DECISION_ORDER
    assert list(STEPS) == list(_DECISION_ORDER)


@pytest.mark.proof(ORDER_CLAIM)
@pytest.mark.parametrize("step", list(STEPS))
def test_every_decision_step_is_reached(step: str):
    """Each step of the decision order is reached by a log made for it, and it decides what the row expects: the stop reason of a stop, the calls of a pause or a tool round, or a model call."""
    case = STEPS[step]
    reached, action = decide(case.log().state(), cancelled=case.cancelled, **case.settings)
    assert reached == step
    assert case.expect(action), action


# ---- 2. the pairs of steps that can hold at once ------------------------------------------------

# Each stop of steps 5 to 7c, made by a log and the Agent's settings: (the log, cancelled now,
# the settings). ``calls`` are the reply's, so the same stop can meet a later step.
STOPS: dict[StopReason, Callable[..., tuple[Log, bool, dict[str, Any]]]] = {
    StopReason.ERROR: lambda *calls: (
        Log().reply(1, *calls, cost_usd=None),
        False,
        {"budget_usd": 1.0},
    ),
    StopReason.CANCELLED: lambda *calls: (Log().reply(1, *calls), True, {}),
    StopReason.BUDGET: lambda *calls: (
        Log().reply(1, *calls, cost_usd=0.02),
        False,
        {"budget_usd": 0.01},
    ),
    StopReason.MAX_TOOL_CALLS: lambda *calls: (
        Log().reply(1, *calls, lookup_call(9)),
        False,
        {"max_tool_calls": 1},
    ),
}
STOP_STEP = {
    StopReason.ERROR: "cost_unknown",
    StopReason.CANCELLED: "cancelled",
    StopReason.BUDGET: "budget",
    StopReason.MAX_TOOL_CALLS: "max_tool_calls",
}


@pytest.mark.proof(ORDER_CLAIM)
@pytest.mark.parametrize("reason", list(STOPS), ids=lambda r: r.value)
def test_a_call_cut_off_by_a_crash_is_put_to_a_person_before_any_stop(reason: StopReason):
    """Step 4 before steps 5 to 7. A crash cut off a side effect, and the run must also stop (a budget that can no longer be measured, a cancel, a spent budget). The run pauses for a person first, and the pause names the stop that waits: ending the run would bury a side effect nobody has checked."""
    log, cancelled, settings = STOPS[reason](EMAIL)
    log.start(1, EMAIL)
    reached, action = decide(log.state(), cancelled=cancelled, **settings)
    assert reached == "cut_off"
    assert isinstance(action, AwaitOutcome), action
    assert (action.calls, action.stopping) == ((EMAIL,), _STOPPING[reason])


@pytest.mark.proof(ORDER_CLAIM)
def test_a_run_that_a_hook_stopped_still_asks_about_a_cut_off_call_first():
    """Step 4 before step 7b. A crash cut off a side effect, and on the resume a hook stops the run. The person is asked first, and reads why the run is stopping: in the hook's own words, not in those of a cancel."""
    log = Log().reply(1, EMAIL).start(1, EMAIL).stop_run(1)
    reached, action = decide(log.state())
    assert reached == "cut_off" and isinstance(action, AwaitOutcome)
    assert "desk closed" in (action.stopping or "")


@pytest.mark.proof(ORDER_CLAIM)
@pytest.mark.parametrize(
    ("cost", "cancelled", "settings"),
    [
        pytest.param(None, False, {"budget_usd": 1.0}, id="cost_unknown"),
        pytest.param(0.001, True, {}, id="cancelled"),
        pytest.param(0.02, False, {"budget_usd": 0.01}, id="budget"),
        pytest.param(0.001, False, {"max_tool_calls": 1}, id="max_tool_calls"),
        pytest.param(0.001, False, {"max_turns": 2}, id="max_turns"),
        pytest.param(0.001, False, {"output_retries": 0}, id="no retries"),
    ],
)
def test_a_wrong_answer_is_not_sent_back_when_the_run_may_not_ask_again(cost, cancelled, settings):
    """Step 1b holds only for a run that may make another model call. With the budget spent or unmeasurable, a cancel, too many tool calls or no model call left, the malformed answer ends the run at step 2, as it did before retries existed: the caller keeps its text, and nothing more is paid for."""
    calls_two = (lookup_call(1), lookup_call(9))
    log = Log().reply(1, *calls_two)
    for one in calls_two:
        log.result(1, one)
    log.reply(2, text="Refunded.", cost_usd=cost)
    reached, _ = decide(log.state(), **ONE_RETRY)
    assert reached == "send_back"
    reached, action = decide(log.state(), cancelled=cancelled, **{**ONE_RETRY, **settings})
    assert (reached, action.reason) == ("final", StopReason.ERROR)


@pytest.mark.proof(ORDER_CLAIM)
def test_an_answer_that_was_sent_back_no_longer_ends_the_run():
    """Step 2 passes over an answer that answer_rejected follows: the model is asked again, and only as often as output_retries says."""
    log = Log().reply(1, text="Refunded.")
    log.events.append(AnswerRejected(turn=1, feedback="Answer with JSON."))
    assert decide(log.state(), **ONE_RETRY)[0] == "call_model"
    log.reply(2, text="Refunded again.")
    reached, action = decide(log.state(), **ONE_RETRY)
    assert (reached, action.reason) == ("final", StopReason.ERROR)


@pytest.mark.proof(ORDER_CLAIM)
@pytest.mark.parametrize("asked_in", ["event", "log"])
def test_a_budget_whose_cost_is_unknown_ends_in_error_before_a_cancel(asked_in: str):
    """Steps 5 and 6. A budget is set, a reply's cost is unknown, and the user presses Stop (now, or earlier and the log holds cancel_requested). The run ends with error, not cancelled: a budget that can no longer be measured is a fault the caller must see, while a cancel says the run did what it was asked."""
    log = Log().reply(1, lookup_call(1), cost_usd=None).result(1, lookup_call(1))
    if asked_in == "log":
        log.events.append(CancelRequested())
    reached, action = decide(log.state(), cancelled=asked_in == "event", budget_usd=1.0)
    assert (reached, action.reason) == ("cost_unknown", StopReason.ERROR)
    assert "budget_usd is set, but the cost" in (action.error or "")


@pytest.mark.proof(ORDER_CLAIM)
def test_a_cancel_ends_the_run_cancelled_even_when_the_budget_is_spent_too():
    """Steps 6 and 7. The user presses Stop just as a reply spends the whole budget. The run ends cancelled, not budget: the person's word comes first, and nothing more is spent either way."""
    log = Log().reply(1, lookup_call(1), cost_usd=0.02).result(1, lookup_call(1))
    reached, action = decide(log.state(), cancelled=True, budget_usd=0.01)
    assert (reached, action.reason) == ("cancelled", StopReason.CANCELLED)


@pytest.mark.proof(ORDER_CLAIM)
@pytest.mark.parametrize("reason", list(STOPS), ids=lambda r: r.value)
@pytest.mark.parametrize("call", [lookup_call(1), REFUND], ids=["run_tools", "approval"])
def test_a_stop_ends_the_run_before_the_calls_of_the_last_reply_run_or_are_asked_about(
    reason: StopReason, call: ToolCall
):
    """Steps 5 to 7 before steps 8 to 10. The last reply asks for a tool (one that runs at once, or one that needs a person), and the run must also stop. It stops: a cancelled run asks nobody and runs nothing more, and a run whose budget is spent or can no longer be measured spends nothing more."""
    log, cancelled, settings = STOPS[reason](call)
    reached, action = decide(log.state(), cancelled=cancelled, **settings)
    assert reached == STOP_STEP[reason]
    assert isinstance(action, Finish) and action.reason is reason, action


@pytest.mark.proof(ORDER_CLAIM)
def test_a_loop_of_calls_that_need_approval_stops_before_a_person_is_asked_again():
    """Steps 8 and 9. The model asks a third time for the same refund, and the last two got the same result. The run stops with loop_detected before the refund is put to a person again: a loop is the agent's fault, and asking about it would only make a person approve it once more."""
    log = Log()
    for turn in (1, 2):
        call = ToolCall(id=f"f{turn}", name="refund", arguments='{"order": 7}')
        log.reply(turn, call).result(turn, call, output="refunded order 7")
    log.reply(3, ToolCall(id="f3", name="refund", arguments='{"order": 7}'))
    reached, action = decide(log.state(), loop_limit=2)
    assert (reached, action.reason) == ("loop", StopReason.LOOP_DETECTED)


@pytest.mark.proof(ORDER_CLAIM)
@pytest.mark.parametrize(
    ("call", "step"), [(lookup_call(1), "run_tools"), (REFUND, "approval")], ids=["run", "ask"]
)
def test_the_calls_of_the_last_allowed_reply_are_still_answered_before_max_turns(
    call: ToolCall, step: str
):
    """Steps 9 and 10 before step 11. max_turns counts model calls, and the run has made all it may, but the last reply asked for a tool. The tool runs (or is put to a person) first, so the model's last request gets its answer in the log; max_turns ends the run at the next decision, before another model call."""
    log = Log().reply(1, call)
    reached, action = decide(log.state(), max_turns=1)
    assert reached == step
    assert isinstance(action, (RunTools, AskApproval)) and action.calls == (call,), action
    reached, action = decide(log.result(1, call).state(), max_turns=1)
    assert (reached, action.reason) == ("max_turns", StopReason.MAX_TURNS)


@pytest.mark.proof(ORDER_CLAIM)
def test_max_turns_ends_the_run_before_the_breaker_does():
    """Steps 11 and 12. A run used its one allowed model call (a resume under a stricter max_turns), and the next turn's model call was also sent MODEL_ATTEMPTS times with no reply (a crash each time). The run ends with max_turns, the limit the caller set, not with the breaker's error."""
    log = Log(limits=RunLimits(max_turns=10)).turn(1)
    for _ in range(MODEL_ATTEMPTS):
        log.request(2)
    reached, action = decide(log.state(), max_turns=1)
    assert (reached, action.reason) == ("max_turns", StopReason.MAX_TURNS)
    assert action.error == "used all 1 model calls"


# ---- 3. every pair of steps: a log where both hold, or why they cannot -------------------------


@dataclass(frozen=True)
class Meet:
    """A log where two steps of the order both hold, and what it is decided under."""

    log: Callable[[], Log]
    cancelled: bool = False
    settings: dict[str, Any] = field(default_factory=dict)


# What the step that decides must do, so a row cannot pass by naming the right step while it
# does something else.
SHAPE: dict[str, Callable[[Any], bool]] = {
    "refused": stops(StopReason.REFUSED),
    # a reply with no calls: its answer, or why it has none (cut off, empty, malformed)
    "send_back": lambda action: isinstance(action, SendBack),
    "final": lambda action: (
        isinstance(action, Finish)
        and action.reason in (StopReason.ANSWER, StopReason.MAX_TOKENS, StopReason.ERROR)
    ),
    "model_failed": stops(StopReason.ERROR),
    "finish_stored": lambda action: isinstance(action, FinishStored),
    "cut_off": lambda action: isinstance(action, AwaitOutcome),
    "cost_unknown": stops(StopReason.ERROR),
    "cancelled": stops(StopReason.CANCELLED),
    "budget": stops(StopReason.BUDGET),
    "stop_run": stops(StopReason.CANCELLED),
    "max_tool_calls": stops(StopReason.MAX_TOOL_CALLS),
    "loop": stops(StopReason.LOOP_DETECTED),
    "approval": lambda action: isinstance(action, AskApproval),
    "share": stops(StopReason.BUDGET),
    "run_tools": lambda action: isinstance(action, RunTools),
    "max_turns": stops(StopReason.MAX_TURNS),
    "breaker": stops(StopReason.ERROR),
    "compact": lambda action: isinstance(action, Compact),
    "context_full": stops(StopReason.CONTEXT_FULL),
}

# How each stop of steps 5 to 7 is made: the cost of one reply, cancelled now, the settings.
# A builder takes that cost and puts it on the reply the row is about.
STOP_BY_STEP: dict[str, tuple[float | None, bool, dict[str, Any]]] = {
    "cost_unknown": (None, False, {"budget_usd": 1.0}),
    "cancelled": (0.001, True, {}),
    "budget": (0.02, False, {"budget_usd": 0.01}),
}


def with_stop(step: str, build: Callable[[float | None], Log], **settings: Any) -> Meet:
    cost, cancelled, stop_settings = STOP_BY_STEP[step]
    return Meet(lambda: build(cost), cancelled, {**stop_settings, **settings})


def refusal(turn: int, cost: float | None = 0.001) -> Callable[[Log], Log]:
    return lambda log: log.reply(
        turn, refusal="I can't help with that.", finish_reason="refusal", cost_usd=cost
    )


def looping(cost: float | None = 0.001, filtered: bool = False) -> Log:
    """The third identical lookup, after two that got the same result; its reply costs ``cost``
    and, when ``filtered``, was stopped by the content filter."""
    log = Log().turn(1).turn(2)
    finish = "content_filter" if filtered else None
    return log.reply(3, lookup_call(3), cost_usd=cost, finish_reason=finish)


def emails_looping() -> Log:
    """The same email sent twice with the same result; a crash cut off the third."""
    log = Log()
    for turn in (1, 2, 3):
        call = ToolCall(id=f"e{turn}", name="send_email", arguments='{"to": "a@example.com"}')
        log.reply(turn, call).start(turn, call)
        if turn < 3:
            log.result(turn, call, output="sent to a@example.com")
    return log


def refunds_looping() -> Log:
    """The same refund asked for a third time, after two that got the same result."""
    log = Log()
    for turn in (1, 2, 3):
        call = ToolCall(id=f"f{turn}", name="refund", arguments='{"order": 7}')
        log.reply(turn, call)
        if turn < 3:
            log.result(turn, call, output="refunded order 7")
    return log


def rejected_after_crashes() -> Log:
    """Turn 2 was sent MODEL_ATTEMPTS times with no reply, the last time refused for good."""
    log = Log().turn(1)
    for _ in range(MODEL_ATTEMPTS - 1):
        log.request(2)
    return log.fail(2, retryable=False)


def crashes(cost: float | None = 0.001, limits: RunLimits | None = None) -> Log:
    """Turn 2 was sent MODEL_ATTEMPTS times, and a crash took each reply."""
    log = Log(limits=limits or RunLimits())
    log.reply(1, lookup_call(1), cost_usd=cost).result(1, lookup_call(1))
    for _ in range(MODEL_ATTEMPTS):
        log.request(2)
    return log


# Why two steps can never hold at once, in a log the fold accepts and a run writes.
AFTER_THE_END = (
    "a declined or final reply ends the run, so the model is never asked again: no model "
    "failure and no unanswered request can follow one"
)
NOT_STARTED = "the calls of a declined reply are never started (ADR 0007 E), so none is cut off"
NOTHING_STORED = "the calls of a declined reply never run (ADR 0007 E), so no output is stored"
NO_CALLS = "a final reply has no calls: none can be cut off, repeated, put to a person or run"
CALLS_OPEN = (
    "the fold refuses a model request while a call of the last reply has no result, so a model "
    "failure or an unanswered request never meets a call that is pending or cut off"
)
CALLS_KEPT = (
    "a summary replaces finished turns only, and the last reply's calls are not finished: a "
    "request that would hold one is never built"
)

NO_CALL_LEFT = (
    "a wrong answer is sent back only when the run may ask the model again, which a stop or a "
    "used-up max_turns rules out (see the test of step 1b above)"
)
SENT_BACK_ONCE = (
    "the model is asked again only after answer_rejected, and an answer is sent back once: no "
    "model failure and no unanswered request can meet one that still waits for it"
)
STOPPED_FOR_GOOD = (
    "a run that a hook or a tool stopped never asks the model again, also after a raised limit: "
    "no later reply, model failure or unanswered request can meet the stop"
)


def two_lookups(cost: float | None = 0.001, results: int = 2) -> Log:
    """A reply with two calls, one more than ``max_tool_calls=1`` allows, and their results."""
    both = (lookup_call(1), lookup_call(9))
    log = Log(limits=RunLimits(max_tool_calls=10)).reply(1, *both, cost_usd=cost)
    for one in both[:results]:
        log.result(1, one)
    return log


def two_lookups_then_crashes() -> Log:
    log = two_lookups()
    for _ in range(MODEL_ATTEMPTS):
        log.request(2)
    return log


def stopped_by_a_tool() -> Log:
    """A tool stopped the run: its turn is finished, unlike one that a hook stopped."""
    log = Log().reply(1, lookup_call(1))
    log.events.append(
        ToolFinished(
            turn=1,
            call_id=lookup_call(1).id,
            name=lookup_call(1).name,
            output="desk closed",
            stop=StopReason.CANCELLED,
        )
    )
    return log


# The run asks for more calls than a resume allows (a resume may tighten the limit).
ONE_CALL: dict[str, Any] = {"max_tool_calls": 1}
# The pairs of steps 1b, 7b and 7c: what a caller can ask for.
CONTROL_PAIRS: dict[tuple[str, str], Meet | str] = {
    ("refused", "send_back"): Meet(
        lambda: Log().reply(1, text="Refunded.", finish_reason="content_filter"),
        settings=ONE_RETRY,
    ),
    ("send_back", "final"): Meet(STEPS["send_back"].log, settings=ONE_RETRY),
    ("send_back", "model_failed"): SENT_BACK_ONCE,
    ("send_back", "breaker"): SENT_BACK_ONCE,
    **{
        ("send_back", step): NO_CALLS
        for step in ("finish_stored", "cut_off", "loop", "approval", "run_tools")
    },
    **{
        ("send_back", step): NO_CALL_LEFT
        for step in (*STOP_BY_STEP, "stop_run", "max_tool_calls", "max_turns")
    },
    ("refused", "stop_run"): STOPPED_FOR_GOOD,
    ("final", "stop_run"): STOPPED_FOR_GOOD,
    ("model_failed", "stop_run"): STOPPED_FOR_GOOD,
    ("finish_stored", "stop_run"): Meet(
        lambda: Log().reply(1, lookup_call(1), lookup_call(9)).store(1, lookup_call(1)).stop_run(1)
    ),
    ("cut_off", "stop_run"): Meet(lambda: Log().reply(1, EMAIL).start(1, EMAIL).stop_run(1)),
    **{
        (stop, "stop_run"): with_stop(
            stop, lambda cost: Log().reply(1, lookup_call(1), cost_usd=cost).stop_run(1)
        )
        for stop in STOP_BY_STEP
    },
    ("stop_run", "max_tool_calls"): Meet(
        lambda: two_lookups(results=0).stop_run(1), settings=ONE_CALL
    ),
    ("stop_run", "loop"): Meet(lambda: looping().stop_run(3), settings={"loop_limit": 2}),
    ("stop_run", "approval"): Meet(lambda: Log().reply(1, REFUND).stop_run(1)),
    ("stop_run", "run_tools"): Meet(STEPS["stop_run"].log),
    ("stop_run", "max_turns"): Meet(STEPS["stop_run"].log, settings={"max_turns": 1}),
    ("stop_run", "breaker"): STOPPED_FOR_GOOD,
    ("refused", "max_tool_calls"): Meet(lambda: refusal(2)(two_lookups()), settings=ONE_CALL),
    ("final", "max_tool_calls"): Meet(
        lambda: two_lookups().reply(2, text="Done."), settings=ONE_CALL
    ),
    ("model_failed", "max_tool_calls"): Meet(
        lambda: two_lookups().fail(2, retryable=False), settings=ONE_CALL
    ),
    ("finish_stored", "max_tool_calls"): Meet(
        lambda: two_lookups(results=0).store(1, lookup_call(1)), settings=ONE_CALL
    ),
    ("cut_off", "max_tool_calls"): Meet(
        lambda: Log().reply(1, EMAIL, lookup_call(9)).start(1, EMAIL), settings=ONE_CALL
    ),
    **{(stop, "max_tool_calls"): with_stop(stop, two_lookups, **ONE_CALL) for stop in STOP_BY_STEP},
    ("max_tool_calls", "loop"): Meet(looping, settings={"loop_limit": 2, **ONE_CALL}),
    ("max_tool_calls", "approval"): Meet(
        lambda: Log().reply(1, REFUND, lookup_call(9)), settings=ONE_CALL
    ),
    ("max_tool_calls", "run_tools"): Meet(STEPS["max_tool_calls"].log, settings=ONE_CALL),
    ("max_tool_calls", "max_turns"): Meet(two_lookups, settings={"max_turns": 1, **ONE_CALL}),
    ("max_tool_calls", "breaker"): Meet(two_lookups_then_crashes, settings=ONE_CALL),
    ("send_back", "compact"): Meet(
        lambda: Log().turn(1).reply(2, text="Refunded."), settings={**ONE_RETRY, **COMPACTS}
    ),
    ("stop_run", "compact"): Meet(stopped_by_a_tool, settings=COMPACTS),
    ("max_tool_calls", "compact"): Meet(two_lookups, settings={**ONE_CALL, **COMPACTS}),
}

# The pairs of step 9b: an agent that runs beside others, whose next call its share has no room for.
SHARE_PAIRS: dict[tuple[str, str], Meet | str] = {
    ("refused", "share"): Meet(lambda: shared(refusal(2)(Log().turn(1))), settings=PRICED),
    ("send_back", "share"): Meet(
        lambda: shared(STEPS["send_back"].log()), settings={**ONE_RETRY, **PRICED}
    ),
    ("final", "share"): Meet(lambda: shared(STEPS["final"].log()), settings=PRICED),
    ("model_failed", "share"): Meet(lambda: shared(STEPS["model_failed"].log()), settings=PRICED),
    ("finish_stored", "share"): Meet(
        lambda: shared(Log().reply(1, SEARCH, lookup_call(1)).store(1, lookup_call(1)))
    ),
    ("cut_off", "share"): Meet(lambda: shared(Log().reply(1, SEARCH, EMAIL).start(1, EMAIL))),
    **{
        (stop, "share"): with_stop(stop, lambda cost: shared(Log().reply(1, SEARCH, cost_usd=cost)))
        for stop in STOP_BY_STEP
    },
    ("stop_run", "share"): Meet(lambda: shared(Log().reply(1, SEARCH).stop_run(1))),
    ("max_tool_calls", "share"): Meet(
        lambda: shared(Log().reply(1, SEARCH, lookup_call(9))), settings=ONE_CALL
    ),
    ("loop", "share"): Meet(
        lambda: shared(Log().turn(1).turn(2).reply(3, SEARCH, lookup_call(3))),
        settings={"loop_limit": 2},
    ),
    ("approval", "share"): Meet(lambda: shared(Log().reply(1, SEARCH, REFUND))),
    ("share", "run_tools"): Meet(STEPS["share"].log),
    ("share", "max_turns"): Meet(
        lambda: shared(Log().turn(1)), settings={"max_turns": 1, **PRICED}
    ),
    ("share", "breaker"): Meet(lambda: shared(crashes()), settings=PRICED),
    ("share", "compact"): Meet(
        lambda: shared(Log().turn(1).turn(2)), settings={**COMPACTS, **PRICED}
    ),
}

# Every pair of steps of the order, the earlier first: a log where both hold (the earlier one
# must decide), or the reason they cannot meet. "call_model" is left out: it decides only when
# no other step holds, which each row of STEPS shows for its step. A step added to the order
# without its pairs here fails the table test below.
PAIRS: dict[tuple[str, str], Meet | str] = {
    **CONTROL_PAIRS,
    **SHARE_PAIRS,
    ("refused", "final"): Meet(STEPS["refused"].log),
    ("refused", "model_failed"): AFTER_THE_END,
    ("refused", "finish_stored"): NOTHING_STORED,
    ("refused", "cut_off"): NOT_STARTED,
    **{
        ("refused", stop): with_stop(stop, lambda cost: refusal(1, cost)(Log()))
        for stop in STOP_BY_STEP
    },
    ("refused", "loop"): Meet(lambda: looping(filtered=True), settings={"loop_limit": 2}),
    ("refused", "approval"): Meet(lambda: Log().reply(1, REFUND, finish_reason="content_filter")),
    ("refused", "run_tools"): Meet(
        lambda: Log().reply(1, lookup_call(1), finish_reason="content_filter")
    ),
    ("refused", "max_turns"): Meet(lambda: refusal(2)(Log().turn(1)), settings={"max_turns": 2}),
    ("refused", "breaker"): AFTER_THE_END,
    ("final", "model_failed"): AFTER_THE_END,
    ("final", "finish_stored"): NO_CALLS,
    ("final", "cut_off"): NO_CALLS,
    **{
        ("final", stop): with_stop(stop, lambda cost: Log().reply(1, text="Done.", cost_usd=cost))
        for stop in STOP_BY_STEP
    },
    ("final", "loop"): NO_CALLS,
    ("final", "approval"): NO_CALLS,
    ("final", "run_tools"): NO_CALLS,
    ("final", "max_turns"): Meet(
        lambda: Log().turn(1).reply(2, text="Done."), settings={"max_turns": 2}
    ),
    ("final", "breaker"): AFTER_THE_END,
    ("model_failed", "cut_off"): CALLS_OPEN,
    **{
        ("model_failed", stop): with_stop(
            stop,
            lambda cost: (
                Log()
                .reply(1, lookup_call(1), cost_usd=cost)
                .result(1, lookup_call(1))
                .fail(2, retryable=False)
            ),
        )
        for stop in STOP_BY_STEP
    },
    ("model_failed", "loop"): CALLS_OPEN,
    ("model_failed", "approval"): CALLS_OPEN,
    ("model_failed", "run_tools"): CALLS_OPEN,
    ("model_failed", "max_turns"): Meet(
        # a resume under a stricter max_turns than the run started with
        lambda: Log(limits=RunLimits(max_turns=10)).turn(1).fail(2, retryable=False),
        settings={"max_turns": 1},
    ),
    ("model_failed", "breaker"): Meet(rejected_after_crashes),
    ("model_failed", "finish_stored"): CALLS_OPEN,
    ("finish_stored", "cut_off"): Meet(
        lambda: Log().reply(1, EMAIL, lookup_call(1)).start(1, EMAIL).store(1, lookup_call(1))
    ),
    **{
        ("finish_stored", stop): with_stop(
            stop,
            lambda cost: Log().reply(1, lookup_call(1), cost_usd=cost).store(1, lookup_call(1)),
        )
        for stop in STOP_BY_STEP
    },
    ("finish_stored", "loop"): Meet(
        lambda: looping().store(3, lookup_call(3)), settings={"loop_limit": 2}
    ),
    ("finish_stored", "approval"): Meet(
        lambda: Log().reply(1, lookup_call(1), REFUND).store(1, lookup_call(1))
    ),
    ("finish_stored", "run_tools"): Meet(STEPS["finish_stored"].log),
    ("finish_stored", "max_turns"): Meet(STEPS["finish_stored"].log, settings={"max_turns": 1}),
    ("finish_stored", "breaker"): CALLS_OPEN,
    **{
        ("cut_off", stop): with_stop(
            stop, lambda cost: Log().reply(1, EMAIL, cost_usd=cost).start(1, EMAIL)
        )
        for stop in STOP_BY_STEP
    },
    ("cut_off", "loop"): Meet(emails_looping, settings={"loop_limit": 2}),
    ("cut_off", "approval"): Meet(lambda: Log().reply(1, EMAIL, REFUND).start(1, EMAIL)),
    ("cut_off", "run_tools"): Meet(STEPS["cut_off"].log),
    ("cut_off", "max_turns"): Meet(
        lambda: Log().reply(1, EMAIL).start(1, EMAIL), settings={"max_turns": 1}
    ),
    ("cut_off", "breaker"): CALLS_OPEN,
    ("cost_unknown", "cancelled"): Meet(
        lambda: Log().reply(1, lookup_call(1), cost_usd=None).result(1, lookup_call(1)),
        cancelled=True,
        settings={"budget_usd": 1.0},
    ),
    ("cost_unknown", "budget"): Meet(
        lambda: (
            Log()
            .reply(1, lookup_call(1), cost_usd=0.02)
            .result(1, lookup_call(1))
            .reply(2, lookup_call(2), cost_usd=None)
            .result(2, lookup_call(2))
        ),
        settings={"budget_usd": 0.01},
    ),
    ("cancelled", "budget"): Meet(
        lambda: Log().reply(1, lookup_call(1), cost_usd=0.02).result(1, lookup_call(1)),
        cancelled=True,
        settings={"budget_usd": 0.01},
    ),
    **{
        pair: row
        for stop in STOP_BY_STEP
        for pair, row in {
            (stop, "loop"): with_stop(stop, looping, loop_limit=2),
            (stop, "approval"): with_stop(stop, lambda cost: Log().reply(1, REFUND, cost_usd=cost)),
            (stop, "run_tools"): with_stop(
                stop, lambda cost: Log().reply(1, lookup_call(1), cost_usd=cost)
            ),
            (stop, "max_turns"): with_stop(
                stop,
                lambda cost: (
                    Log().reply(1, lookup_call(1), cost_usd=cost).result(1, lookup_call(1))
                ),
                max_turns=1,
            ),
            (stop, "breaker"): with_stop(stop, crashes),
        }.items()
    },
    ("loop", "approval"): Meet(refunds_looping, settings={"loop_limit": 2}),
    ("loop", "run_tools"): Meet(loop_log, settings={"loop_limit": 2}),
    ("loop", "max_turns"): Meet(loop_log, settings={"loop_limit": 2, "max_turns": 3}),
    ("loop", "breaker"): CALLS_OPEN,
    ("approval", "run_tools"): Meet(lambda: Log().reply(1, REFUND)),
    ("approval", "max_turns"): Meet(lambda: Log().reply(1, REFUND), settings={"max_turns": 1}),
    ("approval", "breaker"): CALLS_OPEN,
    ("run_tools", "max_turns"): Meet(
        lambda: Log().reply(1, lookup_call(1)), settings={"max_turns": 1}
    ),
    ("run_tools", "breaker"): CALLS_OPEN,
    ("max_turns", "breaker"): Meet(
        lambda: crashes(limits=RunLimits(max_turns=10)), settings={"max_turns": 1}
    ),
    # A summary is due after any finished turn (EAGER), unless a call of the last reply is open.
    # A first reply that ends the run leaves nothing worth summarizing before it: turn 2 does.
    ("refused", "compact"): Meet(lambda: refusal(2)(Log().turn(1)), settings=COMPACTS),
    ("final", "compact"): Meet(lambda: Log().turn(1).reply(2, text="Done."), settings=COMPACTS),
    **{
        (step, "compact"): Meet(
            STEPS[step].log, STEPS[step].cancelled, {**STEPS[step].settings, **COMPACTS}
        )
        for step in ("model_failed", *STOP_BY_STEP, "max_turns", "breaker")
    },
    **{
        (step, "compact"): CALLS_KEPT
        for step in ("finish_stored", "cut_off", "loop", "approval", "run_tools")
    },
    # A limit of 101 tokens (the budget rows keep 100 of them for the reply) is passed by every
    # request, whatever else the log says.
    **{
        (step, "context_full"): Meet(
            case.log, case.cancelled, {**case.settings, "max_context_tokens": 101}
        )
        for step, case in STEPS.items()
        if step not in ("compact", "context_full", "call_model")
    },
    # The refused request does not fit, and a summary of the first turns makes one that does.
    ("compact", "context_full"): Meet(
        lambda: Log().turn(1).turn(2).too_long(3),
        settings={**COMPACTS, "compaction": Compaction(keep_turns=1, max_summary_tokens=1)},
    ),
}
MEETINGS = [pair for pair, row in PAIRS.items() if isinstance(row, Meet)]


def test_the_pair_table_has_every_pair_of_steps():
    """Every pair of steps of the order (call_model aside) is a row of PAIRS, the earlier step first: either a log where both hold or the reason they cannot. So a step added to the order, or a pair left out, fails here, and the claim's tests cannot again pin only the pairs someone thought of."""
    assert set(PAIRS) == set(combinations(_DECISION_ORDER[:-1], 2))
    assert _DECISION_ORDER[-1] == "call_model"


def _repeats(state: RunState, limits: RunLimits) -> bool:
    turn, limit = state.last_turn, limits.loop_limit
    return (
        turn is not None
        and limit is not None
        and any(state.repeats(call, limit) is not None for call in turn.pending)
    )


def _asks(ag: Agent, state: RunState) -> bool:
    turn = state.last_turn
    return turn is not None and any(
        ag._needs_approval(call) and call.id not in state.decisions for call in turn.pending
    )


def _last_steps(ag: Agent, state: RunState, limits: RunLimits) -> str:
    """What the steps after the breaker decide, asked without the steps before them."""
    step, _ = ag._next_call(state, limits, None)
    return step


def _next_passes_the_share(ag: Agent, state: RunState, limits: RunLimits) -> bool:
    turn = state.last_turn
    if turn is not None and turn.pending:
        if state.share_usd is not None and state.short_children:
            return True  # an agent it runs needs more than it can give
        most = ag._most_of_tool(state, turn.pending[0])
    else:
        most = ag._most_of_next(state, ag._next_call(state, limits, None)[1])
    return ag._past_share(state, most) is not None


def _full_without_a_summary(ag: Agent, state: RunState, limits: RunLimits) -> bool:
    plain = agent(max_context_tokens=limits.max_context_tokens)
    return _last_steps(plain, state, limits) == "context_full"


# When each step of the order wants to decide, whatever the other steps say.
HOLDS: dict[str, Callable[[Agent, RunState, RunLimits, bool], bool]] = {
    "refused": lambda ag, state, limits, cancelled: (
        state.last_turn is not None and _declined(state.last_turn) is not None
    ),
    "send_back": lambda ag, state, limits, cancelled: (
        state.last_turn is not None
        and not state.last_turn.calls
        and ag._send_back(state, state.last_turn, limits, cancelled=cancelled) is not None
    ),
    "final": lambda ag, state, limits, cancelled: (
        state.last_turn is not None
        and not state.last_turn.calls
        and state.last_turn.feedback is None
    ),
    "model_failed": lambda ag, state, limits, cancelled: (
        state.model_failure is not None and not state.model_failure.retryable
    ),
    "finish_stored": lambda ag, state, limits, cancelled: bool(state.unfinished_outputs()),
    "cut_off": lambda ag, state, limits, cancelled: bool(state.cut_off_calls()),
    "cost_unknown": lambda ag, state, limits, cancelled: (
        limits.budget_usd is not None and not state.cost_known
    ),
    "cancelled": lambda ag, state, limits, cancelled: cancelled or state.cancel_requested,
    "budget": lambda ag, state, limits, cancelled: (
        limits.budget_usd is not None and state.cost_usd >= limits.budget_usd
    ),
    "stop_run": lambda ag, state, limits, cancelled: state.stop_request is not None,
    "max_tool_calls": lambda ag, state, limits, cancelled: (
        limits.max_tool_calls is not None
        and sum(len(turn.calls) for turn in state.turns) > limits.max_tool_calls
    ),
    "loop": lambda ag, state, limits, cancelled: _repeats(state, limits),
    "approval": lambda ag, state, limits, cancelled: _asks(ag, state),
    "run_tools": lambda ag, state, limits, cancelled: (
        state.last_turn is not None and bool(state.last_turn.pending)
    ),
    "share": lambda ag, state, limits, cancelled: _next_passes_the_share(ag, state, limits),
    "max_turns": lambda ag, state, limits, cancelled: (
        limits.max_turns is not None and len(state.turns) >= limits.max_turns
    ),
    "breaker": lambda ag, state, limits, cancelled: state.unanswered_requests >= MODEL_ATTEMPTS,
    "compact": lambda ag, state, limits, cancelled: _last_steps(ag, state, limits) == "compact",
    "context_full": lambda ag, state, limits, cancelled: _full_without_a_summary(ag, state, limits),
}


@pytest.mark.proof(ORDER_CLAIM)
@pytest.mark.parametrize("pair", MEETINGS, ids=["-".join(pair) for pair in MEETINGS])
def test_where_two_steps_both_hold_the_earlier_one_decides(pair: tuple[str, str]):
    """For each pair of steps that can hold at once, a log where both do is decided by the earlier step, with the action that step takes: for example a stop before a loop (a spent budget is not reported as loop_detected), a model failure that will not pass before a stop (a rejected key is the error the caller must see, even after a cancel), and a final answer or a refusal before a stop (a reply already paid for is kept)."""
    earlier, _ = pair
    meet = PAIRS[pair]
    assert isinstance(meet, Meet)
    ag, state = agent(**meet.settings), meet.log().state()
    limits = ag._limits(state)
    assert [step for step in pair if not HOLDS[step](ag, state, limits, meet.cancelled)] == []
    reached, action = ag._decide_step(state, cancelled=meet.cancelled)
    assert reached == earlier
    assert SHAPE[earlier](action), action
