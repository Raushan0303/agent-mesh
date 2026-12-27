"""A side effect that a summary took out of the conversation is not done again in ignorance
(CTX-N4, ADR 0011 point 13): the call does not run, and the model reads the earlier result.

``test_compaction_loop.py`` has what a summary call is and when it is asked for. Here one summary
always replaces turns 1 and 2, and the script says what the model asks for after it.
"""

from __future__ import annotations

import asyncio
import time
from collections import Counter
from collections.abc import Awaitable
from typing import Any, TypeVar

import pytest
from pydantic import BaseModel

from meshloop import (
    Agent,
    ApprovalDecided,
    ApprovalRequested,
    MemoryJournal,
    ModelResponded,
    Record,
    RunResult,
    RunStarted,
    StopReason,
    ToolContext,
    ToolFinished,
    ToolStarted,
    tool,
)
from meshloop._repeats import _same_ask, _that_fits, out_of_view
from meshloop.context import DEFAULT_INSTRUCTION, Compaction, handle_for
from meshloop.evals import replay
from meshloop.evals.replay import _Recording
from meshloop.events import dump_record, load_record
from meshloop.guard import MARK_CLOSE, TaintGate
from meshloop.state import RunState
from meshloop.testing import FakeLLM, call, calls, reply
from meshloop.tools import NothingDone, Tool, Toolbox, idempotency_key
from meshloop.types import ModelRequest, ModelResponse, ToolMessage

pytestmark = pytest.mark.asyncio

T = TypeVar("T")

HELD = (
    "a side effect that a summary took out of the conversation is not done again before the model "
    "has read its earlier result, also when the new call leaves out, adds or spells out an "
    "argument, and wherever the run crashed"
)


async def bounded(awaitable: Awaitable[T], seconds: float = 60.0) -> T:
    """Only turns a hang into a failure, on the slowest machine too."""
    async with asyncio.timeout(seconds):
        return await awaitable


class Shop:
    """The outside world: ``paid`` counts what each order was really refunded."""

    def __init__(self, **flags: Any) -> None:
        self.paid: Counter[int] = Counter()

        @tool(**(flags or {"side_effect": True}))
        def refund(order: int, note: str = "") -> str:
            """Refund an order."""
            self.paid[order] += 1
            return f"receipt {sum(self.paid.values())} for order {order}"

        @tool
        def look(page: int) -> str:
            """Look around."""
            return f"page {page}: " + "nothing special here. " * 250

        self.tools: list[Tool] = [refund, look]

    def agent(self, provider: Any, **settings: Any) -> Agent:
        options: dict[str, Any] = {
            "provider": provider,
            "tools": self.tools,
            "max_turns": 50,
            "max_context_tokens": 50_000,
            "compaction": Compaction(trigger=0.09, keep_turns=1, max_summary_tokens=100),
        }
        return Agent("fake", **{**options, **settings})


def refund(order: Any, id: str, **more: Any) -> ModelResponse:
    return calls(call("refund", {"order": order, **more}, id=id))


def looks(*pages: int) -> list[ModelResponse]:
    return [calls(call("look", {"page": page}, id=f"look{page}")) for page in pages]


SUMMARY = reply("I looked at some pages.")  # it says nothing of a refund


def after_a_summary(first: ModelResponse, *then: Any) -> FakeLLM:
    """``first`` is turn 1, and a summary has replaced it by the time of turn 4."""
    return FakeLLM(first, *looks(1, 2), SUMMARY, *then)


def result_of(result: RunResult, call_id: str) -> ToolFinished:
    return next(e for e in result.steps if isinstance(e, ToolFinished) and e.call_id == call_id)


def started(result: RunResult) -> list[str]:
    return [e.call_id for e in result.events if isinstance(e, ToolStarted)]


# ---- it is not done again ----------------------------------------------------------------------


class Forgetful:
    """Refunds orders 1 to ``orders``, one a turn. After the first summary it asks for all of
    them again, since its summaries say nothing about which were done."""

    def __init__(self, orders: int) -> None:
        self.todo = list(range(1, orders + 1))
        self.again = list(self.todo)
        self.summaries = 0
        self.asked = 0

    async def complete(self, request: ModelRequest) -> ModelResponse:
        if getattr(request.messages[-1], "content", "") == DEFAULT_INSTRUCTION:
            self.summaries += 1
            return reply("Refunds are being worked through one by one.")
        self.asked += 1
        todo = self.again if self.summaries else self.todo
        if not todo:
            return reply("All refunded.")
        return refund(todo.pop(0), f"c{self.asked}")


@pytest.mark.proof(HELD)
@pytest.mark.parametrize(
    "flags",
    [{"side_effect": True}, {"idempotent": True}, {"side_effect": True, "requires_approval": True}],
    ids=["a side effect", "an idempotent one", "one that needs approval"],
)
async def test_no_refund_that_a_summary_took_out_of_view_is_made_twice(flags: dict[str, Any]):
    """CTX-N4: after a summary the model asked again for nine refunds that the prompt no longer showed, and all nine were paid twice, with no question and no warning: a new call has a new idempotency key. Now none runs, nobody is asked, and the model reads the receipt it got the first time."""
    shop, model = Shop(**flags), Forgetful(60)
    agent = shop.agent(
        model,
        max_turns=200,
        loop_limit=None,
        approve=lambda c, ctx: True,
        compaction=Compaction(trigger=0.09, keep_turns=0, max_summary_tokens=200),
    )
    result = await bounded(agent.arun("Refund every late order."))
    assert result.ok and result.compactions, result.error
    assert max(shop.paid.values()) == 1
    held = [e for e in result.steps if isinstance(e, ToolFinished) and e.repeats]
    assert len(held) >= 40
    for event in held:
        first = result_of(result, event.repeats or "")
        turn = next(
            e.turn
            for e in result.events
            if isinstance(e, ToolStarted) and e.call_id == first.call_id
        )
        assert f"In turn {turn} of this run, refund({{" in event.output
        assert event.output.endswith("\n\n" + first.output)
        assert event.error == "blocked" and event.call_id not in started(result)
        assert not any(
            isinstance(e, ApprovalRequested) and e.call.id == event.call_id for e in result.events
        )


@pytest.mark.proof(HELD)
@pytest.mark.parametrize(
    ("first", "again"),
    [
        ({"order": 7}, {"order": 7.0}),
        ({"order": 7}, {"order": 7, "note": ""}),
        ({"note": "late", "order": 7}, {"order": 7, "note": "late"}),
    ],
    ids=["a number as 7.0", "a default spelled out", "keys in another order"],
)
async def test_the_same_call_written_another_way_is_held_too(first: Any, again: Any):
    """A model seldom writes a call twice in the same way after a summary."""
    shop = Shop()
    llm = after_a_summary(
        calls(call("refund", first, id="a")), calls(call("refund", again, id="b")), reply("ok")
    )
    result = await bounded(shop.agent(llm).arun("x"))
    assert result.ok and shop.paid == {7: 1}
    assert result_of(result, "b").repeats == "a"


class Pay(BaseModel):
    """The one argument of a tool, as many real tools have it."""

    order: int
    note: str | None = None
    currency: str = "inr"
    tags: list[str] = []


class PayTool(Tool):
    """The same, defined by a JSON schema, as a tool of an MCP server is. Its schema does not say
    what the defaults are: many do not."""

    def __init__(self, paid: Counter[int]) -> None:
        schema = {"type": "object", "properties": {"req": {"type": "object"}}}
        super().__init__(name="pay", description="Pay.", parameters=schema, side_effect=True)
        self.paid = paid

    async def invoke(self, args: dict[str, Any], ctx: ToolContext) -> str:
        self.paid[args["req"]["order"]] += 1
        return "paid"


def pay_tool(kind: str, paid: Counter[int]) -> Tool:
    @tool(side_effect=True)
    def pay(req: Pay, dry: bool = False) -> str:
        """Pay."""
        paid[req.order] += 1
        return "paid"

    return pay if kind == "a pydantic argument" else PayTool(paid)


@pytest.mark.proof(HELD)
@pytest.mark.parametrize("kind", ["a pydantic argument", "a JSON schema"])
@pytest.mark.parametrize(
    "more",
    [
        {"req": {"order": 7, "note": None}},
        {"req": {"order": 7.0, "currency": "inr", "tags": []}, "dry": False},
        {"req": {"order": 7, "note": "late"}},
    ],
    ids=["a null", "defaults", "a note"],
)
async def test_a_call_that_adds_or_leaves_out_an_argument_is_the_same_ask(kind: str, more: Any):
    """CTX-R1: nine refunds were made again because the model wrote ``"note": null`` this time. A copy within one reply is told apart by which fields were sent, since a match there drops an action. Here a match only costs a turn, so what only one of the calls says makes no difference: a schema need not say what the default is."""
    paid: Counter[int] = Counter()
    shop = Shop()
    shop.tools.append(pay_tool(kind, paid))
    for first, again in (({"req": {"order": 7}}, more), (more, {"req": {"order": 7}})):
        paid.clear()
        asks = [calls(call("pay", args, id=i)) for args, i in ((first, "a"), (again, "b"))]
        result = await bounded(shop.agent(after_a_summary(*asks, reply("ok"))).arun("x"))
        assert result.ok and paid == {7: 1}
        assert result_of(result, "b").repeats == "a"
        paid.clear()  # and the next ask runs
        asks.append(calls(call("pay", again, id="c")))
        result = await bounded(shop.agent(after_a_summary(*asks, reply("ok"))).arun("x"))
        assert result.ok and paid == {7: 2}


@pytest.mark.parametrize("kind", ["a pydantic argument", "a JSON schema"])
async def test_a_call_that_gives_an_argument_another_value_is_not_held(kind: str):
    """A difference at any depth is a difference, also in a list and in its length."""
    paid: Counter[int] = Counter()
    shop = Shop()
    shop.tools.append(pay_tool(kind, paid))
    first = {"order": 7, "note": "late", "currency": "inr", "tags": ["x"]}
    others = [{"order": 8}, {"note": "early"}, {"currency": "usd"}, {"tags": ["y"]}, {"tags": []}]
    then = [call("pay", {"req": {**first, **o}}, id=f"b{n}") for n, o in enumerate(others)]
    llm = after_a_summary(
        calls(call("pay", {"req": first}, id="a")),
        calls(*then),
        reply("ok"),
    )
    result = await bounded(shop.agent(llm).arun("x"))
    assert result.ok and paid == {7: 5, 8: 1}


@pytest.mark.parametrize("again", [{"order": "7", "currency": "usd"}, {"order": "7", "note": None}])
async def test_a_call_is_compared_as_the_tool_reads_it_too(again: dict[str, Any]):
    """ "7" is 7 to a tool that takes a number. The default of an argument that one call leaves out is not what that call says, and a null says nothing."""
    paid: Counter[int] = Counter()
    shop = Shop()
    shop.tools.append(pay_tool("a pydantic argument", paid))
    first = {"order": 7} if "currency" in again else {"order": 7, "note": "late"}
    asks = [calls(call("pay", {"req": r}, id=i)) for r, i in ((first, "a"), (again, "b"))]
    result = await bounded(shop.agent(after_a_summary(*asks, reply("ok"))).arun("x"))
    assert result.ok and paid == {7: 1}


async def test_each_hidden_action_is_told_of_once():
    """A refund of the whole order and one of an item of it are both hidden. The ask for the item is told of the item's, and the ask for the whole order that follows is still told of the other. In view is only the very same call: a like one there may be about something else."""
    done: list[Any] = []

    @tool(side_effect=True)
    def give_back(order: int, item: int | None = None) -> str:
        """Refund an order, or an item of it."""
        done.append((order, item))
        return f"given back: {order}, {item}"

    whole, item = {"order": 7}, {"order": 7, "item": 2}
    asks = [whole, item, item, whole, whole]
    asked = [calls(call("give_back", args, id=i)) for i, args in zip("abcde", asks, strict=True)]
    llm = FakeLLM(asked[0], asked[1], *looks(1, 2), SUMMARY, *asked[2:], reply("ok"))
    shop = Shop()
    shop.tools.append(give_back)
    result = await bounded(shop.agent(llm).arun("x"))
    assert result.ok and done == [(7, None), (7, 2), (7, None)]
    assert [result_of(result, i).repeats for i in "cde"] == ["b", "a", None]
    assert (
        'In turn 1 of this run, give_back({"order": 7}) was done.' in result_of(result, "d").output
    )


async def test_values_that_cannot_be_compared_are_the_same_ask():
    """A turn is cheaper than a payment."""

    class Odd(BaseModel):
        to: str

        def __eq__(self, other: object) -> bool:
            raise RuntimeError("no")

    assert _same_ask([{"to": Odd(to="ann")}], [{"to": Odd(to="ann")}])
    assert not _same_ask([], [{"to": "ann"}])  # arguments that cannot be read never ran


async def test_two_copies_in_one_reply_are_both_held():
    """Nobody is asked about the second copy: neither runs."""
    shop = Shop()
    both = calls(call("refund", {"order": 7}, id="b"), call("refund", {"order": 7}, id="c"))
    result = await bounded(shop.agent(after_a_summary(refund(7, "a"), both, reply("ok"))).arun("x"))
    assert result.ok and shop.paid == {7: 1}
    assert [result_of(result, i).repeats for i in "bc"] == ["a", "a"]


@pytest.mark.parametrize("report", ["The bank shows it.", "Not sent: the bank has no record."])
async def test_what_a_person_said_a_cut_off_call_did_is_its_result(report: str):
    """The first call's outcome was unknown, and a person reported it. The model reads those words when it asks again, and is not told that the call ran: the person may have said that it did not (CTX-R5)."""

    @tool(side_effect=True, timeout_s=0.05)
    async def wire(to: str) -> str:
        """Wire money."""
        sent.append(to)
        await asyncio.sleep(3600)
        return "sent"

    sent: list[str] = []
    shop = Shop()
    shop.tools.append(wire)
    wired = [calls(call("wire", {"to": "ann"}, id=i)) for i in "ab"]
    agent = shop.agent(after_a_summary(wired[0], wired[1], reply("ok")), journal=MemoryJournal())
    assert (await bounded(agent.arun("x", run_id="r"))).stop_reason is StopReason.OUTCOME_UNKNOWN
    result = await bounded(agent.arun(run_id="r", outcomes={"a": report}))
    assert result.ok and sent == ["ann"]
    told = result_of(result, "b").output
    assert told.endswith(f"\n\n{report}")
    assert 'wire({"to": "ann"}) was cut off, and a person found out' in told
    assert "was done." not in told and "only if that says that nothing was done" in told


async def test_an_agent_that_was_asked_before_is_not_run_again():
    """An agent as a tool acts through its own run. Asked for the same task again, it would start another run and do it all twice."""
    runs: list[str] = []

    def answer(request: ModelRequest) -> ModelResponse:
        runs.append("run")
        return reply("Ann is paid.")

    child = Agent("fake", provider=FakeLLM(answer, answer), tools=Shop().tools)
    shop = Shop()
    shop.tools.append(child.as_tool(name="clerk", description="Pays people."))
    asked = [calls(call("clerk", {"input": "Pay ann."}, id=i)) for i in "ab"]
    result = await bounded(shop.agent(after_a_summary(*asked, reply("ok"))).arun("x"))
    assert result.ok and runs == ["run"]
    assert "Ann is paid." in result_of(result, "b").output


async def test_an_agent_that_failed_half_way_is_shown_as_it_ended():
    """CTX-R5: the first hand-over went well, and the same one again failed after it had paid. The model read only "all done" when it asked a third time. It reads the failure and what was done by then, and a fourth ask needs a person, as after any half-done call."""
    paid: list[str] = []

    @tool(side_effect=True)
    def pay(to: str) -> str:
        """Pay someone."""
        paid.append(to)
        return "paid"

    bob = [calls(call("pay", {"to": "bob"}, id=f"p{n}")) for n in (1, 2)]
    child = Agent("fake", provider=FakeLLM(reply("All done."), *bob), tools=[pay], max_turns=2)
    shop = Shop()
    shop.tools.append(child.as_tool(name="clerk", description="Pays people."))
    asked = [calls(call("clerk", {"input": "Pay bob."}, id=i)) for i in "abcd"]
    llm = FakeLLM(*asked[:2], *looks(1, 2), SUMMARY, *asked[2:], reply("ok"))
    agent = shop.agent(llm, journal=MemoryJournal())
    result = await bounded(agent.arun("x", run_id="r"))
    assert result_of(result, "a").error is None and result_of(result, "b").partly_done
    held = result_of(result, "c")
    assert held.repeats == "b" and "In turn 2 of this run" in held.output
    assert "failed after it had done a part of its work" in held.output
    assert held.output.endswith(result_of(result, "b").output) and "bob" in held.output
    assert [c.id for c in result.pending_approvals] == ["d"] and paid == ["bob", "bob"]


# ---- honest repeats ----------------------------------------------------------------------------


async def test_a_call_asked_for_again_with_its_result_in_view_runs():
    """Some work is done twice for a reason: a second refund, or the tests after a change. The first ask costs a turn and shows the old result; the next one runs, under a key of its own."""
    shop = Shop()
    llm = after_a_summary(
        refund(7, "a"), refund(7, "b"), refund(7, "c"), refund(7, "d"), reply("ok")
    )
    result = await bounded(shop.agent(llm).arun("x"))
    assert result.ok and shop.paid == {7: 3}
    assert started(result) == ["a", "c", "d"]


async def test_a_person_is_asked_about_the_repeat_a_model_insists_on():
    """A tool that needs approval still does. Only the repeat made in ignorance is not worth a question."""
    shop = Shop(side_effect=True, requires_approval=True)
    llm = after_a_summary(refund(7, "a"), refund(7, "b"), refund(7, "c"), reply("ok"))
    agent = shop.agent(llm, journal=MemoryJournal())
    first = await bounded(agent.arun("x", run_id="r"))
    assert [c.id for c in first.pending_approvals] == ["a"]
    second = await bounded(agent.arun(run_id="r", approvals={"a": True}))
    assert [c.id for c in second.pending_approvals] == ["c"] and shop.paid == {7: 1}


@pytest.mark.proof(HELD)
async def test_the_next_summary_hides_it_again():
    """What the model read about the earlier refund is in a turn like any other. Once a summary replaces that turn too, the model knows nothing again."""
    shop = Shop()
    llm = after_a_summary(
        refund(7, "a"), refund(7, "b"), *looks(3), SUMMARY, refund(7, "c"), reply("ok")
    )
    result = await bounded(shop.agent(llm).arun("x"))
    assert result.ok and len(result.compactions) == 2
    assert shop.paid == {7: 1} and result_of(result, "c").repeats == "a"


async def test_what_did_not_happen_or_is_in_view_is_not_held():
    """Nothing else changes: another order, a call that failed and did nothing, a tool that only reads, a refund the kept turns still show, and any call of a run that never compacted."""
    shop = Shop()
    tries: list[int] = []

    @tool(side_effect=True)
    def fetch(order: int) -> str:
        """Fetch a parcel."""
        tries.append(order)
        if len(tries) == 1:
            raise NothingDone("the van had not left")
        return "fetched"

    @tool
    def status(order: int) -> str:
        """Read an order's status."""
        return "late"

    shop.tools += [fetch, status]
    first = calls(
        call("refund", {"order": 7}, id="a"),
        call("fetch", {"order": 7}, id="b"),
        call("status", {"order": 7}, id="s"),
    )
    kept = calls(call("look", {"page": 2}, id="look2"), call("refund", {"order": 5}, id="k"))
    then = calls(
        call("refund", {"order": 8}, id="c"),
        call("fetch", {"order": 7}, id="d"),
        call("status", {"order": 7}, id="e"),
        call("refund", {"order": 5}, id="f"),
    )
    llm = FakeLLM(first, *looks(1), kept, SUMMARY, then, reply("ok"))
    result = await bounded(shop.agent(llm).arun("x"))
    assert result.ok and [c.through_turn for c in result.compactions] == [2]
    assert shop.paid == {7: 1, 8: 1, 5: 2} and tries == [7, 7]
    assert not any(isinstance(e, ToolFinished) and e.repeats for e in result.events)

    plain = Shop()
    twice = FakeLLM(refund(7, "a"), *looks(1, 2), refund(7, "b"), reply("ok"))
    result = await bounded(plain.agent(twice, compaction=None).arun("x"))
    assert result.ok and plain.paid == {7: 2}


async def before_the_repeat(shop: Shop) -> tuple[MemoryJournal, int, str]:
    """The log of a run up to the refund that is asked for again in turn 4 (``b``), as an older
    meshloop left it: the journal, its next seq, and the run's nonce."""
    journal = MemoryJournal()
    llm = after_a_summary(refund(7, "a"), refund(7, "b"), reply("ok"))
    agent = shop.agent(llm, journal=journal, approve=lambda c, ctx: True)
    result = await bounded(agent.arun("x", run_id="r"))
    at = next(n for n, e in enumerate(result.events) if isinstance(e, ToolFinished) and e.repeats)
    old = MemoryJournal()
    for record in (await journal.load("r"))[:at]:
        await old.append("r", record)
    return old, at, getattr(result.events[0], "nonce", "")


async def test_a_call_that_a_person_was_asked_about_before_this_rule_goes_on_as_asked():
    """A run paused by an older meshloop holds a request for the repeat. The person who answers has seen it, so the answer counts, and until then the run waits for it."""
    shop = Shop(side_effect=True, requires_approval=True)
    old, at, _ = await before_the_repeat(shop)
    ask = ApprovalRequested(turn=4, call=call("refund", {"order": 7}, id="b"))
    await old.append("r", Record(seq=at, event=ask))
    agent = shop.agent(FakeLLM(reply("ok")), journal=old)
    waits = await bounded(agent.arun(run_id="r"))
    assert [c.id for c in waits.pending_approvals] == ["b"]
    done = await bounded(agent.arun(run_id="r", approvals={"b": True}))
    assert done.ok and shop.paid == {7: 2}


async def test_a_call_that_was_decided_or_started_before_this_rule_goes_on():
    """An older meshloop died right after ``approve=`` said yes, or after the call started. The decision counts, and what may have happened already is not called "not run"."""
    shop = Shop(side_effect=True, requires_approval=True)
    old, at, _ = await before_the_repeat(shop)
    await old.append("r", Record(seq=at, event=ApprovalDecided(call_id="b", approved=True)))
    done = await bounded(shop.agent(FakeLLM(reply("ok")), journal=old).arun(run_id="r"))
    assert done.ok and shop.paid == {7: 2}

    shop = Shop(idempotent=True)
    old, at, nonce = await before_the_repeat(shop)
    start = ToolStarted(
        turn=4,
        call_id="b",
        name="refund",
        idempotency_key=idempotency_key("r", "b", nonce),
        attempt_id="x",
    )
    await old.append("r", Record(seq=at, at=time.time(), event=start))
    done = await bounded(shop.agent(FakeLLM(reply("ok")), journal=old).arun(run_id="r"))
    assert done.ok and shop.paid == {7: 2} and result_of(done, "b").repeats is None


async def test_what_an_action_is_depends_on_the_tools_that_read_the_log():
    """The index of a run's actions is kept beside its state. One made with other tools says nothing."""
    shop = Shop()
    old, _, _ = await before_the_repeat(shop)
    state = RunState.from_records(await old.load("r"))
    again = call("refund", {"order": 7}, id="b")

    @tool
    def refund(order: int) -> str:
        """Only looks a refund up."""
        return ""

    assert out_of_view(state, again, Toolbox([refund])) is None
    earlier = out_of_view(state, again, Toolbox(shop.tools))
    assert earlier is not None and (earlier.turn, earlier.result.call_id) == (1, "a")


# ---- it does not go round in a circle ----------------------------------------------------------


@pytest.mark.parametrize("length", [12_000, 30_000])
async def test_an_action_whose_result_is_longer_than_the_window_can_be_repeated(length: int):
    """CTX-R3: the held answer repeated the whole result, so a new summary took it away again before the model could ask once more: 60 turns, 59 paid summaries, and the promise that the next ask runs was never kept. It shows the two ends now. The next ask runs, and a model that never stops is a loop, as it is without compaction."""
    asked = summaries = 0
    made: list[int] = []

    @tool(side_effect=True, max_output_chars=200_000)
    def report(year: int) -> str:
        """Order a report."""
        made.append(year)
        return "It starts here. " + "same report. " * (length // 13) + "It ends here."

    async def model(request: ModelRequest) -> ModelResponse:
        nonlocal asked, summaries
        if getattr(request.messages[-1], "content", "") == DEFAULT_INSTRUCTION:
            summaries += 1
            return reply("A report was asked for.")
        asked += 1
        return calls(call("report", {"year": 2026}, id=f"c{asked}"))

    result = await bounded(
        Shop()
        .agent(
            FakeLLM(*[model] * 200),
            tools=[report],
            max_context_tokens=8_000,
            max_output_tokens=500,
            compaction=Compaction(max_summary_tokens=300),
        )
        .arun("Get the report.")
    )
    assert result.stop_reason is StopReason.LOOP_DETECTED and len(made) == 3  # loop_limit
    assert asked == 6 and summaries == 3
    held = [e for e in result.steps if isinstance(e, ToolFinished) and e.repeats]
    assert [e.repeats for e in held] == ["c1", "c3"]
    for event in held:
        assert len(event.output) < 3_000 and "characters of it are left out here" in event.output
        assert "It starts here." in event.output and event.output.endswith("It ends here.")


async def test_only_an_earlier_result_that_is_too_long_is_cut():
    """What fits is shown whole, since the model cannot get the rest without doing the action again. A text of another script takes more tokens for its length."""
    words = "plain words " * 500
    assert _that_fits(words, None) == words and _that_fits(words, 6_000) == words
    cut = _that_fits(words, 1_000)
    assert len(cut) < 1_100 and "[5,000 characters of it are left out here" in cut
    assert len(_that_fits("\u0915" * 1_500, 2_000)) == 1_500  # it would not be shorter
    assert _that_fits("\u0915" * 6_000, 6_000) != "\u0915" * 6_000
    assert _that_fits("x9" * 90, 0) == "x9" * 90


def held_log(turns: list[dict[str, str | None]]) -> RunState:
    """A run whose turns hold these calls by order: the id of the call each one repeats, or None
    for one that ran. The last turn's calls have no result yet."""
    events: list[Any] = [RunStarted(run_id="r", input="x", model="fake", fingerprint="f")]
    for number, orders in enumerate(turns, start=1):
        asked = [call("refund", {"order": order}, id=f"{number}{order}") for order in orders]
        message = calls(*asked).message
        events.append(
            ModelResponded(
                turn=number,
                message=message,
                usage=None,
                cost_usd=None,
                finish_reason="tool_calls",
                model=None,
                latency_ms=1,
                prefix_hash="p",
                cache_safe=True,
            )
        )
        for one, repeats in zip(asked, orders.values(), strict=True):
            if number < len(turns):
                error: Any = "blocked" if repeats else None
                events.append(
                    ToolFinished(
                        turn=number,
                        call_id=one.id,
                        name="refund",
                        output=f"receipt {number}",
                        error=error,
                        repeats=repeats,
                    )
                )
    return RunState.from_events(events)


async def test_asks_that_are_held_one_after_another_are_a_loop():
    """In a window so small that a summary follows each held answer, the model never sees one, and nothing happens but paid summaries. ``loop_limit`` of them in a row end the run, whatever other held calls stand between. Any call that is made in between, and the count starts again: a run that checks on one old payment in each window works."""
    again = call("refund", {"order": "a"}, id="x")
    held: dict[str, str | None] = {"a": "0"}
    other: dict[str, str | None] = {"b": "0"}
    ran: dict[str, str | None] = {"c": None}
    assert held_log([ran, held, held, held, {"a": None}]).repeats(again, 3) == 4
    assert held_log([ran, held, other, held, other, held, {"a": None}]).repeats(again, 3) == 4
    assert held_log([ran, held, held, {"a": None}]).repeats(again, 3) is None
    assert held_log([held, held, ran, held, {"a": None}]).repeats(again, 3) is None
    assert held_log([held, held, {**held, **ran}, {"a": None}]).repeats(again, 3) is None
    assert held_log([ran, other, other, other, {"a": None}]).repeats(again, 3) is None


async def test_a_call_made_beside_one_that_is_held_back_counts_for_the_loop():
    """The same reply asks for a hidden refund and for a new one. Only the first is held back; the second ran, so the loop check counts it."""
    paid: list[str] = []

    @tool(side_effect=True)
    def pay(to: str) -> str:
        """Pay someone."""
        paid.append(to)
        return "paid"

    shop = Shop()
    shop.tools.append(pay)
    bob = [call("pay", {"to": "bob"}, id=f"p{n}") for n in range(4)]
    beside = calls(call("refund", {"order": 7}, id="b"), bob[0])
    llm = after_a_summary(refund(7, "a"), beside, *(calls(one) for one in bob[1:]))
    result = await bounded(shop.agent(llm).arun("x"))
    assert result.stop_reason is StopReason.LOOP_DETECTED and paid == ["bob"] * 3
    assert result_of(result, "b").repeats == "a" and shop.paid == {7: 1}


# ---- crashes, resumes and replays ---------------------------------------------------------------


@pytest.mark.proof(HELD)
async def test_a_crash_anywhere_holds_back_the_same_calls():
    """The rule reads the log only. A run that died before any record holds the refund back when another process goes on with it, also one whose agent does not compact."""
    script = [refund(7, "a"), *looks(1, 2), SUMMARY, refund(7, "b"), reply("ok")]
    replies = [0, 1, 2, 4, 5]  # the steps that are no summary, by turn
    journal = MemoryJournal()
    whole = await bounded(Shop().agent(FakeLLM(*script), journal=journal).arun("x", run_id="r"))
    records = await journal.load("r")
    assert whole.ok and result_of(whole, "b").repeats == "a"
    summarized = next(n for n, e in enumerate(whole.events) if e.type == "context_compacted")
    for cut in range(1, len(records)):
        left, shop = MemoryJournal(), Shop()
        for record in records[:cut]:
            await left.append("r", record)
        events = [r.event for r in records[:cut]]
        turns = sum(e.type == "model_responded" for e in events)
        again = script[replies[turns] :] if turns < len(replies) else []
        if turns == 3 and cut <= summarized:
            again = script[3:]
        settings: dict[str, Any] = {} if cut <= summarized else {"compaction": None}
        result = await bounded(
            shop.agent(FakeLLM(*again), journal=left, **settings).arun(run_id="r")
        )
        if result.stop_reason is StopReason.OUTCOME_UNKNOWN:  # cut off while it ran
            result = await bounded(
                shop.agent(FakeLLM(*again), journal=left).arun(run_id="r", outcomes={"a": "paid"})
            )
        assert result.ok, (cut, result.error)
        assert result_of(result, "b").repeats == "a" and "b" not in started(result), cut
        assert shop.paid[7] <= 1


async def test_a_replay_holds_back_what_the_run_did():
    """A golden case of such a run replays clean: the loop holds the call back by itself, and no hook is given the credit."""
    journal = MemoryJournal()
    llm = after_a_summary(refund(7, "a"), refund(7, "b"), refund(7, "c"), reply("ok"))
    agent = Shop().agent(llm, journal=journal)
    await bounded(agent.arun("x", run_id="r"))
    records = await journal.load("r")
    played = await asyncio.to_thread(replay, agent, records)
    assert played.ok, played.text()
    recording = _Recording(records)
    held = call("refund", {"order": 7}, id="b")
    assert recording.never_ran(held) and not recording.blocked  # by the loop, not by a hook


async def test_the_log_names_the_call_whose_result_it_repeats():
    """The field is stored only when it says something, so a log without a held call is one that an older meshloop still reads."""
    held = ToolFinished(
        turn=4, call_id="b", name="refund", output="x", error="blocked", repeats="a"
    )
    record = Record(seq=0, event=held)
    assert load_record(dump_record(record)) == record
    plain = Record(seq=0, event=held.model_copy(update={"repeats": None}))
    assert "repeats" in str(dump_record(record)) and "repeats" not in str(dump_record(plain))


# ---- what the model is shown -------------------------------------------------------------------


async def test_the_earlier_result_is_marked_as_the_outside_text_it_is():
    """With a taint gate, what the tool said came from outside the first time, and it still does."""
    shop = Shop()
    llm = after_a_summary(refund(7, "a"), refund(7, "b"), reply("ok"))
    result = await bounded(shop.agent(llm, guard=TaintGate(), approve=lambda c, x: True).arun("x"))
    assert result.ok and shop.paid == {7: 1}
    shown = [m for m in llm.requests[-1].messages if isinstance(m, ToolMessage)][-1]
    assert shown.tool_call_id == "b" and shown.content.endswith(MARK_CLOSE)


async def test_a_long_earlier_result_is_shown_by_its_handle():
    """A result that was stored whole comes back as its preview, and the model can page through it as before."""

    @tool(side_effect=True)
    def order_report(year: int) -> str:
        """Order a report."""
        return f"the report of {year}: " + "a line of it. " * 420

    shop = Shop()
    shop.tools.append(order_report)
    asked = [calls(call("order_report", {"year": 2026}, id=i)) for i in "ab"]
    handle = handle_for("r", "a")
    page = calls(call("read_result", {"handle": handle, "offset": 0, "limit": 30}, id="p"))
    later = Compaction(trigger=0.1, keep_turns=1, max_summary_tokens=100)
    llm = after_a_summary(*asked, page, reply("ok"))
    agent = shop.agent(llm, offload_over_chars=5_600, compaction=later)
    result = await bounded(agent.arun("x", run_id="r"))
    assert result.ok and handle in result_of(result, "b").output
    assert result_of(result, "p").output.startswith("the report of 2026: a line")


async def test_hooks_and_costs_do_not_see_a_call_that_does_not_run():
    """Nothing of it happens, so no hook is asked and nothing is spent."""
    from meshloop import Hooks

    asked: list[str] = []

    class Watch(Hooks):
        def before_tool(self, call: Any, ctx: ToolContext) -> None:
            asked.append(call.id)

    shop = Shop()
    llm = after_a_summary(refund(7, "a"), refund(7, "b"), reply("ok"))
    result = await bounded(shop.agent(llm, hooks=[Watch()]).arun("x"))
    assert result.ok and "b" not in asked and "a" in asked
