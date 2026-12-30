"""Whether a refusal is about the whole call, or about one step of it (T-22, T-26).

A 404 or a refused connection proves that *that request* did nothing. The model reads an ordinary
error as "nothing was done" and calls the tool again, so a tool that charged a card and then got
the 404 from the CRM would charge it twice. The error is the same in both cases, and only the author
knows which it is: ``acts_last=True`` says that the one act is the last step. These tests run tools
against a bank that counts what it was made to do.
"""

from __future__ import annotations

import asyncio
import contextlib
import contextvars
import csv
import functools
import io
import logging
import smtplib
import threading
import warnings
from collections.abc import Callable, Iterator
from typing import Any

import httpx
import pytest

from meshloop import Agent, RunResult, StopReason, Tool, Toolbox, ToolCall, ToolContext, tool
from meshloop.errors import ConfigError
from meshloop.journal import MemoryJournal
from meshloop.testing import FakeLLM, call, calls, reply
from meshloop.tools import FunctionTool, NothingDone, ToolOutcome
from meshloop.verify import Verdict, happened, still_unknown

ONLY_WHEN_SAID = (
    "a refusal or a failed connection is an ordinary error of a side effect only when the tool says "
    "that its one act is its last step (acts_last=True); of any other tool it leaves the outcome "
    "unknown, however the tool is written"
)
TIMEOUT_S = 10


class Bank:
    """Does what is posted to it, except to these paths. GET does nothing."""

    def __init__(self) -> None:
        self.done: list[str] = []

    def answer(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path == "/down":
            raise httpx.ConnectError("refused", request=request)
        if path == "/slow":
            raise httpx.ReadTimeout("no answer", request=request)
        status = {"/crm": 404, "/declined": 402, "/broken": 500, "/moved": 303}.get(path, 200)
        if status < 400 and request.method == "POST":
            self.done.append(path)
        to = {"location": "/crm"} if status == 303 else {}
        return httpx.Response(status, json={"id": "c_1"}, headers=to, request=request)


bank = Bank()
transport = httpx.MockTransport(bank.answer)
shared = httpx.Client(transport=transport, base_url="https://bank.example")
printer = io.StringIO()  # in place of a pipe to another program
books = csv.writer(printer)
JOBS: list[str] = []  # another thread sends what is in it
GATEWAY: contextvars.ContextVar[httpx.Client] = contextvars.ContextVar("gateway")


@pytest.fixture(autouse=True)
def nothing_done_yet() -> None:
    bank.done.clear()
    JOBS.clear()


class PaymentError(Exception):
    pass


async def outcome(made: Tool) -> ToolOutcome:
    given = ToolCall(id="c1", name=made.name, arguments='{"cents": 100}')
    async with asyncio.timeout(TIMEOUT_S):
        return await Toolbox([made]).run(given, ToolContext("run", "c1", 1, "key"))


def refused(path: str = "/crm") -> None:
    shared.post(path).raise_for_status()


# ---- Tools that had acted before the refusal, each in another way --------------------------------


def two_requests(cents: int) -> str:
    refused("/charge")
    refused()
    return "ok"


def then_no_connection(cents: int) -> str:
    refused("/charge")
    refused("/down")
    return "ok"


def then_a_look(cents: int) -> str:
    refused("/charge")
    shared.get("/crm").raise_for_status()
    return "ok"


def then_a_mail(cents: int) -> str:
    refused("/charge")
    with smtplib.SMTP("127.0.0.1", 1) as server:  # nobody listens there
        server.sendmail("a@shop.example", ["b@shop.example"], "receipt")
    return "ok"


def in_a_loop(cents: int) -> str:
    for path in ("/charge", "/declined"):
        refused(path)
    return "ok"


def sent_again(cents: int) -> str:
    """The first try may have charged; the second one cannot connect."""
    for path in ("/slow", "/down"):
        with contextlib.suppress(httpx.ReadTimeout):
            refused(path)
    return "ok"


def in_a_thread(cents: int) -> str:
    charging = threading.Thread(target=refused, args=["/charge"])
    charging.start()
    charging.join()
    refused()
    return "ok"


async def beside_another(cents: int) -> str:
    client = httpx.AsyncClient(transport=transport, base_url="https://bank.example")
    async with client:
        for answer in await asyncio.gather(client.post("/charge"), client.post("/declined")):
            answer.raise_for_status()
    return "ok"


@contextlib.contextmanager
def charged() -> Iterator[None]:
    refused("/charge")
    yield


@charged()
def in_a_decorator(cents: int) -> str:
    refused()
    return "ok"


def through_a_context_variable(cents: int) -> str:
    GATEWAY.set(shared)
    GATEWAY.get().post("/charge")
    refused()
    return "ok"


class Order:
    @functools.cached_property
    def receipt(self) -> str:
        refused("/charge")
        return "c_1"


def in_a_property(cents: int) -> str:
    receipt = Order().receipt
    refused()
    return receipt


def in_the_handler(cents: int) -> str:
    try:
        refused("/declined")
    except httpx.HTTPStatusError as declined:
        refused("/charge")
        raise PaymentError("declined") from declined
    return "ok"


def prints_a_label(cents: int) -> str:
    print("LABEL", cents, file=printer)
    refused()
    return "ok"


def writes_a_row(cents: int) -> str:
    books.writerow(["paid", cents])
    refused()
    return "ok"


def leaves_a_job(cents: int) -> str:
    JOBS.append(f"send {cents}")
    refused()
    return "ok"


ACTED: list[Callable[..., Any]] = [
    two_requests,
    then_no_connection,
    then_a_look,
    then_a_mail,
    in_a_loop,
    sent_again,
    in_a_thread,
    beside_another,
    in_a_decorator,
    through_a_context_variable,
    in_a_property,
    in_the_handler,
    prints_a_label,
    writes_a_row,
    leaves_a_job,
]


@pytest.mark.proof(ONLY_WHEN_SAID)
@pytest.mark.parametrize("function", ACTED)
@pytest.mark.asyncio
async def test_a_refusal_proves_nothing_when_the_tool_does_not_say_that_it_acts_last(
    function: Callable[..., Any],
) -> None:
    result = await outcome(FunctionTool(function, side_effect=True, description="Pay."))
    assert result.error is not None and result.unknown
    assert "do not repeat it until someone has checked" in result.output


# ---- Tools whose one act is their last step -------------------------------------------------------


def one_request(cents: int) -> str:
    refused("/declined")
    return "ok"


def no_connection(cents: int) -> str:
    refused("/down")
    return "ok"


def a_look_finds_nobody(cents: int) -> str:
    shared.get("/crm").raise_for_status()
    refused("/charge")
    return "ok"


def a_look_and_a_refusal(cents: int) -> str:
    shared.get("/customer").raise_for_status()
    refused("/declined")
    return "ok"


def an_error_of_its_own(cents: int) -> str:
    try:
        refused("/declined")
    except httpx.HTTPStatusError as declined:
        raise PaymentError("the card was declined") from declined
    return "ok"


async def one_request_async(cents: int) -> str:
    async with httpx.AsyncClient(transport=transport, base_url="https://bank.example") as client:
        (await client.post("/declined")).raise_for_status()
    return "ok"


LAST: list[Callable[..., Any]] = [
    one_request,
    no_connection,
    a_look_finds_nobody,
    a_look_and_a_refusal,
    an_error_of_its_own,
    one_request_async,
]


@pytest.mark.proof(ONLY_WHEN_SAID)
@pytest.mark.parametrize("function", LAST)
@pytest.mark.asyncio
async def test_a_tool_that_says_it_acts_last_keeps_its_ordinary_errors(
    function: Callable[..., Any],
) -> None:
    result = await outcome(FunctionTool(function, acts_last=True, description="Pay."))
    assert result.error is not None and not result.unknown
    assert bank.done == []


@pytest.mark.proof(ONLY_WHEN_SAID)
@pytest.mark.parametrize("setting", ["side_effect", "requires_approval", "idempotent"])
@pytest.mark.asyncio
async def test_no_other_setting_says_it(setting: str) -> None:
    """An idempotent call is run again under its key instead, and an approved one waits."""
    made = FunctionTool(one_request, description="Pay.", **{setting: True})
    assert made.side_effect and (await outcome(made)).unknown


@pytest.mark.asyncio
async def test_acting_last_makes_no_proof_of_a_404_after_a_redirect() -> None:
    """The charge was made and answered with 303, and the page of the receipt is not there."""

    @tool(acts_last=True)
    def pay(cents: int) -> str:
        """Pay."""
        shared.post("/moved", follow_redirects=True).raise_for_status()
        return "ok"

    assert (await outcome(pay)).unknown and bank.done == ["/moved"]


@pytest.mark.proof(ONLY_WHEN_SAID)
@pytest.mark.parametrize("path", ["/slow", "/broken"])
@pytest.mark.asyncio
async def test_acting_last_makes_no_proof_of_an_error_that_is_none(path: str) -> None:
    """A lost answer or a 500 may have charged the card, whatever the tool says of its steps."""

    @tool(acts_last=True)
    def pay(cents: int) -> str:
        """Pay."""
        refused(path)
        return "ok"

    assert (await outcome(pay)).unknown


@pytest.mark.proof(ONLY_WHEN_SAID)
@pytest.mark.asyncio
async def test_acting_last_makes_no_proof_of_a_bug_after_the_act() -> None:
    """The card is charged, and the tool cannot read the answer."""

    @tool(acts_last=True)
    def pay(cents: int) -> str:
        """Pay."""
        return str(shared.post("/charge").json()["receipt"])  # KeyError: it is called id

    assert (await outcome(pay)).unknown and bank.done == ["/charge"]


@pytest.mark.asyncio
async def test_a_tool_written_as_a_class_says_it_too() -> None:
    class Till(Tool):
        async def invoke(self, args: dict[str, Any], ctx: ToolContext) -> str:
            refused("/declined")
            return "ok"

    def till(**settings: bool) -> Till:
        cents = {"type": "object", "properties": {"cents": {"type": "integer"}}}
        return Till(name="pay", description="Pay.", parameters=cents, **settings)

    assert (await outcome(till(side_effect=True))).unknown
    assert not (await outcome(till(acts_last=True))).unknown


# ---- A tool that calls another tool ---------------------------------------------------------------


def declines() -> None:
    raise NothingDone("the fee was not taken", kind="denied")


@tool(side_effect=True)
def fee(cents: int) -> str:
    """Take a fee."""
    declines()
    return "ok"


@tool(side_effect=True)
async def fee_async(cents: int) -> str:
    """Take a fee."""
    declines()
    return "ok"


@tool(side_effect=True)
def fees(cents: int) -> Iterator[str]:
    """Take fees."""
    yield "the first"
    declines()


class FeeDesk(Tool):
    async def invoke(self, args: dict[str, Any], ctx: ToolContext) -> str:
        declines()
        return "ok"


DESK = FeeDesk(name="desk", description="Take a fee.", parameters={"type": "object"})


def calls_it(cents: int) -> str:
    return fee(cents)


async def awaits_it(cents: int) -> str:
    return await fee_async(cents)


async def awaits_it_in_a_task(cents: int) -> str:
    return await asyncio.create_task(fee_async(cents))


def calls_its_function(cents: int) -> str:
    return fee.fn(cents)


def reads_it(cents: int) -> str:
    return ", ".join(fees(cents))


async def invokes_it(cents: int, ctx: ToolContext) -> str:
    return str(await fee.invoke({"cents": cents}, ctx))


async def invokes_a_class(cents: int, ctx: ToolContext) -> str:
    return str(await DESK.invoke({}, ctx))


@pytest.mark.proof(ONLY_WHEN_SAID)
@pytest.mark.parametrize(
    "takes_the_fee",
    [
        calls_it,
        calls_its_function,
        awaits_it,
        awaits_it_in_a_task,
        reads_it,
        invokes_it,
        invokes_a_class,
    ],
)
@pytest.mark.parametrize("acts_last", [False, True], ids=["does not say", "acts last"])
@pytest.mark.asyncio
async def test_what_another_tool_says_is_about_that_tool(
    takes_the_fee: Callable[..., Any], acts_last: bool
) -> None:
    """The card is charged, and then the tool for the fee says that it did nothing. That is a refusal like a 404: only a tool that acts last did nothing either."""

    async def pay(cents: int, ctx: ToolContext) -> str:
        """Pay, and take a fee."""
        if not acts_last:
            refused("/charge")
        given = [cents, ctx] if takes_the_fee in (invokes_it, invokes_a_class) else [cents]
        done = takes_the_fee(*given)
        return str(await done if asyncio.iscoroutine(done) else done)

    result = await outcome(FunctionTool(pay, side_effect=True, acts_last=acts_last))
    assert "the fee was not taken" in result.output and result.error == "denied"
    assert result.unknown is not acts_last
    assert bank.done == ([] if acts_last else ["/charge"])


@pytest.mark.asyncio
async def test_a_tool_that_answers_for_another_one_is_believed() -> None:
    """It caught the other tool's failure, and says itself that nothing was done."""

    @tool(side_effect=True)
    def pay(cents: int) -> str:
        """Pay."""
        try:
            return fee(cents)
        except NothingDone as no:
            raise NothingDone("no fee, so nothing was charged") from no

    result = await outcome(pay)
    assert result.error is not None and not result.unknown


@tool(side_effect=True)
def in_two_steps(cents: int) -> str:
    """Charge, and tell the CRM."""
    refused("/charge")
    refused()
    return "ok"


@tool(acts_last=True)
def in_one_step(cents: int) -> str:
    """Charge."""
    refused("/declined")
    return "ok"


@tool
def looks(cents: int) -> str:
    """Look."""
    refused()
    return "ok"


@pytest.mark.proof(ONLY_WHEN_SAID)
@pytest.mark.parametrize(
    ("other", "acted"), [(in_two_steps, True), (in_one_step, False), (looks, False)]
)
@pytest.mark.asyncio
async def test_a_refusal_out_of_another_tool_says_what_that_tool_may_say(
    other: Callable[[int], str], acted: bool
) -> None:
    """The one act of ``pay`` is a call of another tool. When that one charges and then gets a 404, the promise of ``pay`` does not make the 404 a proof."""

    @tool(acts_last=True)
    def pay(cents: int) -> str:
        """Pay."""
        return other(cents)

    result = await outcome(pay)
    assert result.error is not None and result.unknown is acted
    assert bank.done == (["/charge"] if acted else [])


@pytest.mark.asyncio
async def test_a_function_that_is_two_tools_has_promised_what_both_say() -> None:
    """A traceback has the function, not the tool that was meant."""

    def charge(cents: int) -> str:
        """Charge."""
        refused("/declined")
        return "ok"

    @tool(acts_last=True)
    def pay(cents: int) -> str:
        """Pay."""
        return charge(cents)

    FunctionTool(charge, acts_last=True)
    assert not (await outcome(pay)).unknown
    FunctionTool(charge, side_effect=True)
    assert (await outcome(pay)).unknown
    FunctionTool(charge, acts_last=True)
    assert (await outcome(pay)).unknown


@pytest.mark.proof(ONLY_WHEN_SAID)
@pytest.mark.asyncio
async def test_a_tool_that_calls_itself_speaks_for_its_last_call_only() -> None:
    def by_halves(cents: int) -> str:
        """Pay 60, and call yourself for the rest."""
        if cents < 60:
            raise NothingDone("too little to pay")
        refused("/charge")
        return halves(cents - 60)

    halves = FunctionTool(by_halves, side_effect=True)
    assert (await outcome(halves)).unknown and bank.done == ["/charge"]
    small = ToolCall(id="c1", name=halves.name, arguments='{"cents": 5}')
    assert not (await Toolbox([halves]).run(small, ToolContext("run", "c1", 1, "key"))).unknown


class Counter(Tool):
    async def invoke(self, args: dict[str, Any], ctx: ToolContext) -> str:
        return self.closed()

    def pay(self, cents: int) -> str:
        """Pay."""
        return self.closed()

    def closed(self) -> str:
        raise NothingDone("the counter is closed")


class Audited(FunctionTool[..., Any]):
    async def invoke(self, args: dict[str, Any], ctx: ToolContext) -> Any:
        return await super().invoke(args, ctx)


def says_no(cents: int) -> str:
    """Pay."""
    raise NothingDone("the shop is closed")


def names_a_tool(cents: int) -> str:
    """Pay."""

    def refuse(which: Tool) -> None:
        raise NothingDone(f"{which.name} is over its limit")

    refuse(fee)
    return "ok"


def logged(function: Callable[..., str]) -> Callable[..., str]:
    @functools.wraps(function)
    def log(cents: int) -> str:
        return function(cents)

    return log


def raises_it_again(cents: int) -> str:
    """Pay."""
    try:
        raise NothingDone("the shop is closed")
    except NothingDone as no:
        raise no  # this puts the function in the traceback a second time


COUNTER = Counter(
    name="counter", description="Pay.", parameters={"type": "object"}, side_effect=True
)
ITS_OWN = {
    "a tool as a class": COUNTER,
    "a method of a tool": FunctionTool(COUNTER.pay, side_effect=True),
    "a class around a function": Audited(says_no, side_effect=True),
    "a tool of a partial of a tool": FunctionTool(
        functools.partial(tool(side_effect=True)(says_no)), name="p", side_effect=True
    ),
    "a decorator": FunctionTool(logged(says_no), side_effect=True),
    "a helper that is given a tool": FunctionTool(names_a_tool, side_effect=True),
    "caught and raised again": FunctionTool(raises_it_again, side_effect=True),
}


@pytest.mark.parametrize("made", ITS_OWN.values(), ids=ITS_OWN.keys())
@pytest.mark.asyncio
async def test_a_tool_is_believed_in_whatever_way_it_was_made(made: Tool) -> None:
    result = await outcome(made)
    assert result.error is not None and not result.unknown


@pytest.mark.asyncio
async def test_an_agent_behind_a_tool_of_your_own_still_waits_for_its_person() -> None:
    """``ChildWaits`` is no failure. Read as one, the run of the caller asked what had happened, and never went on when the person had answered."""
    paid: list[int] = []

    @tool(requires_approval=True)
    def pay(cents: int) -> str:
        """Pay."""
        paid.append(cents)
        return "paid"

    journal = MemoryJournal()
    model = FakeLLM(calls(call("pay", {"cents": 5})), reply("paid it"))
    clerk = Agent("fake", provider=model, tools=[pay], journal=journal)
    asked = clerk.as_tool(name="clerk", description="Pays.")

    @tool(idempotent=True)
    async def desk(task: str, ctx: ToolContext) -> Any:
        """Ask the clerk."""
        return await asked.invoke({"input": task}, ctx)

    model = FakeLLM(calls(call("desk", {"task": "pay 5"})), reply("done"))
    boss = Agent("fake", provider=model, tools=[desk], journal=journal)
    async with asyncio.timeout(TIMEOUT_S):
        paused = await boss.arun("go", run_id="boss")
        assert paused.stop_reason is StopReason.NEEDS_APPROVAL
        (child,) = paused.waiting_children
        waits = await clerk.aget(child.run_id)
        assert waits is not None
        (approval,) = waits.pending_approvals
        await clerk.arun(run_id=child.run_id, approvals={approval.id: True})
        ended = await boss.arun(run_id="boss")
    assert ended.answer == "done" and paid == [5]


@pytest.mark.asyncio
async def test_two_tools_may_raise_one_failure_object() -> None:
    """``raise DECLINED``: Python keeps the way it came through the first tool in it."""
    declined = NothingDone("the card was declined")

    def pay(cents: int) -> str:
        """Pay."""
        raise declined

    for name in ("pay", "pay_again", "pay"):
        result = await outcome(FunctionTool(pay, name=name, side_effect=True))
        assert result.error is not None and not result.unknown


@pytest.mark.asyncio
async def test_a_tool_is_still_a_function_with_its_own_results() -> None:
    """What a call returns is what the function returned: a coroutine, a generator, a value."""

    @tool
    async def look(name: str) -> str:
        """Look."""
        return name

    @tool
    def items(count: int) -> Iterator[int]:
        """List."""
        got = yield 0
        yield got
        return count  # type: ignore[return-value]

    begun = look("a")
    assert begun.cr_code is look.fn.__code__  # type: ignore[attr-defined]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        begun.close()  # with no "was never awaited" about a coroutine that nobody knows
    assert await look("a") == "a"
    listed = items(3)
    assert next(listed) == 0 and listed.send(7) == 7  # type: ignore[attr-defined]
    with pytest.raises(StopIteration) as end:
        next(listed)
    assert end.value.value == 3


# ---- The declaration -----------------------------------------------------------------------------


def test_a_tool_that_acts_last_has_a_side_effect_and_cannot_change_its_mind() -> None:
    made = FunctionTool(one_request, acts_last=True, description="Pay.")
    assert made.side_effect and made.acts_last and not made.idempotent
    assert not FunctionTool(one_request, side_effect=True, description="Pay.").acts_last
    with pytest.raises(AttributeError, match="acts_last"):
        made.acts_last = False  # type: ignore[misc]


def test_a_class_cannot_say_it_in_its_body() -> None:
    class Till(Tool):
        acts_last = True

    with pytest.raises(ConfigError, match="acts_last"):
        Till(name="pay", description="Pay.", parameters={"type": "object"})


@pytest.mark.asyncio
async def test_a_run_goes_on_when_a_deploy_adds_the_declaration() -> None:
    """It says how a failure is read, so it is no part of what a run is recorded with."""
    journal = MemoryJournal()
    told = {"side_effect": True, "description": "Pay."}
    before = FunctionTool(two_requests, name="pay", **told)
    pay = calls(call("pay", {"cents": 100}))
    async with asyncio.timeout(TIMEOUT_S):
        first = await Agent("fake", provider=FakeLLM(pay), tools=[before], journal=journal).arun(
            "Pay 100, once."
        )
        assert first.stop_reason is StopReason.OUTCOME_UNKNOWN
        after = FunctionTool(two_requests, name="pay", acts_last=True, **told)
        [waiting] = first.unknown_outcomes
        second = await Agent(
            "fake", provider=FakeLLM(reply("Paid.")), tools=[after], journal=journal
        ).arun(run_id=first.run_id, outcomes={waiting.id: "charged, receipt c_1"})
    assert second.answer == "Paid." and bank.done == ["/charge"]


# ---- What a run makes of it ---------------------------------------------------------------------


async def pay_twice_if_allowed(made: Tool) -> tuple[RunResult, FakeLLM]:
    """A run whose model asks for the same payment again when it reads an error."""
    pay = calls(call(made.name, {"cents": 100}))
    llm = FakeLLM(pay, pay, reply("done"))
    async with asyncio.timeout(TIMEOUT_S):
        return await Agent("fake", provider=llm, tools=[made]).arun("Pay 100, once."), llm


@pytest.mark.proof(ONLY_WHEN_SAID)
@pytest.mark.parametrize("function", [two_requests, then_a_mail, beside_another, in_a_decorator])
@pytest.mark.asyncio
async def test_a_run_asks_a_person_and_the_card_is_charged_once(
    function: Callable[..., Any],
) -> None:
    result, llm = await pay_twice_if_allowed(
        FunctionTool(function, side_effect=True, description="Pay.")
    )
    assert result.stop_reason is StopReason.OUTCOME_UNKNOWN
    assert bank.done == ["/charge"]
    assert len(llm.requests) == 1  # the model was not asked what to do next


@pytest.mark.asyncio
async def test_a_run_goes_on_after_a_refusal_when_the_tool_acts_last() -> None:
    result, llm = await pay_twice_if_allowed(
        FunctionTool(one_request, acts_last=True, description="Pay.")
    )
    assert result.answer == "done" and bank.done == []
    assert "402" in llm.requests[1].messages[-1].content


@pytest.mark.asyncio
async def test_a_check_settles_a_charge_that_a_later_step_hid() -> None:
    """``verify=`` is a way out without a person: the run goes on by itself, with one charge."""

    def find_charge(arguments: dict[str, Any], ctx: ToolContext) -> Verdict:
        return happened("charged, receipt c_1") if bank.done else still_unknown("no charge yet")

    made = FunctionTool(two_requests, side_effect=True, description="Pay.", verify=find_charge)
    llm = FakeLLM(calls(call(made.name, {"cents": 100})), reply("Paid."))
    async with asyncio.timeout(TIMEOUT_S):
        result = await Agent("fake", provider=llm, tools=[made]).arun("Pay 100, once.")
    assert result.answer == "Paid." and bank.done == ["/charge"]
    assert "charged, receipt c_1" in llm.requests[-1].messages[-1].content


@pytest.mark.asyncio
async def test_a_tool_that_knows_that_nothing_was_done_says_so() -> None:
    @tool(side_effect=True)
    def pay(cents: int) -> str:
        """Pay."""
        for path in ("/declined", "/crm"):  # a second bank, when the first one refuses
            answer = shared.post(path)
        if answer.is_error:
            raise NothingDone("no bank took the card")
        return "ok"

    result = await outcome(pay)
    assert result.error is not None and not result.unknown


@pytest.mark.parametrize("path", ["/crm", "/broken"])
@pytest.mark.asyncio
async def test_the_log_names_the_declaration_when_it_would_have_helped(
    path: str, caplog: pytest.LogCaptureFixture
) -> None:
    @tool(side_effect=True)
    def pay(cents: int) -> str:
        """Pay."""
        refused(path)
        return "ok"

    caplog.set_level(logging.WARNING, "meshloop.tools")
    result = await outcome(pay)
    [record] = [each for each in caplog.records if each.name == "meshloop.tools"]
    said = record.getMessage()
    assert "NothingDone" in said and "verify=" in said
    assert ("acts_last=True" in said) is (path == "/crm")
    another = "another step of the same call may have happened"
    assert (another in result.output) is (path == "/crm")


@pytest.mark.asyncio
async def test_the_log_says_when_it_was_another_tool(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.WARNING, "meshloop.tools")
    assert (await outcome(FunctionTool(calls_it, description="Pay.", side_effect=True))).unknown
    [record] = [each for each in caplog.records if each.name == "meshloop.tools"]
    said = record.getMessage()
    assert "another tool" in said and "Catch it" in said and "acts_last" not in said
