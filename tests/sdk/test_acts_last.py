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
import gc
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
from meshloop.evals.replay import areplay
from meshloop.journal import MemoryJournal
from meshloop.testing import FakeLLM, call, calls, reply
from meshloop.tools import _TOOL_CODE, FunctionTool, NothingDone, OutcomeUnknown, ToolOutcome
from meshloop.verify import Verdict, happened, still_unknown

ONLY_WHEN_SAID = (
    "a refusal or a failed connection is an ordinary error of a side effect only when the tool says "
    "that its one act is its last step (acts_last=True); of any other tool it leaves the outcome "
    "unknown, however the tool is written"
)
NOT_AGAIN = (
    "a tool that had acted before the agent it asked waits for a person is not started again: the run "
    "asks what happened, unless every tool on the way may run twice"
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


def with_a_limit(fn: Callable[..., Any]) -> Callable[..., Any]:
    @functools.wraps(fn)
    async def limited(*args: Any, **kwargs: Any) -> Any:
        if kwargs.get("cents") == 100 or args == (100,):
            raise NothingDone("over the limit")
        return await fn(*args, **kwargs)

    return limited


def closed_today(fn: Callable[..., Any]) -> Callable[..., Any]:
    @functools.wraps(fn)
    async def closed(*args: Any, **kwargs: Any) -> Any:
        raise NothingDone("over the limit")

    return closed


@pytest.mark.proof(ONLY_WHEN_SAID)
@pytest.mark.parametrize("decorator", [with_a_limit, closed_today])
@pytest.mark.parametrize("what", ["the tool", "another tool", "a helper"])
@pytest.mark.asyncio
async def test_a_decorator_speaks_for_the_tool_that_it_is_around(
    decorator: Callable[..., Any], what: str
) -> None:
    """The decorator refuses, so the function inside is not in the traceback."""

    async def fee_of(cents: int) -> str:
        """Take a fee."""
        return "ok"

    async def looked_up(cents: int) -> str:
        return "ok"

    takes = FunctionTool(decorator(fee_of), side_effect=True)
    helper = decorator(looked_up)

    @tool(side_effect=True)
    async def pay(cents: int) -> str:
        """Pay."""
        refused("/charge")
        return str(await takes(cents))

    @tool(side_effect=True)
    async def checks(cents: int) -> str:
        """Check, and pay."""
        return str(await helper(cents))

    made = {"the tool": takes, "another tool": pay, "a helper": checks}[what]
    result = await outcome(made)
    assert "over the limit" in result.output
    if what == "a helper" and decorator is closed_today:
        return  # it does not show which function it is around, and it is around a tool too
    assert result.unknown is (what == "another tool")


def audited(fn: Callable[..., Any]) -> Callable[..., Any]:
    def runs(*args: Any) -> Any:
        done = fn(*args)
        refused()
        return done

    @functools.wraps(fn)
    def audits(*args: Any) -> Any:
        return runs(*args)

    return audits


def tells(whom: Callable[[], None]) -> Callable[..., Any]:
    def around(fn: Callable[..., Any]) -> Callable[..., Any]:
        @functools.wraps(fn)
        def told(*args: Any) -> Any:
            done = fn(*args)
            whom()
            return done

        return told

    return around


@pytest.mark.proof(ONLY_WHEN_SAID)
@pytest.mark.parametrize("decorator", [audited, tells(refused)], ids=["inside", "beside"])
@pytest.mark.parametrize("what", ["function", "method", "helper"])
@pytest.mark.asyncio
async def test_a_decorator_that_does_not_call_the_tool_itself_speaks_for_it_too(
    decorator: Callable[..., Any], what: str
) -> None:
    """It calls it in a function of its own, or has another function beside it. So a tool that acts last, and had called this one, was believed that nothing was done, and the card was charged twice."""

    class Shop:
        def charge(self, cents: int) -> str:
            """Charge."""
            return str(charge(cents))

    def charge(cents: int) -> str:
        """Charge."""
        refused("/charge")
        return "ok"

    def looks(cents: int) -> str:
        return "ok"

    charges = FunctionTool(
        decorator(Shop().charge if what == "method" else charge), name="charges", side_effect=True
    )
    called = decorator(looks) if what == "helper" else charges

    @tool(acts_last=True)
    def pay(cents: int) -> str:
        """Pay."""
        return str(called(cents))

    assert (await outcome(pay)).unknown is (what != "helper")
    assert bank.done == ([] if what == "helper" else ["/charge"])


@pytest.mark.asyncio
async def test_a_tool_made_of_the_invoke_of_another_one_says_nothing_for_that_one() -> None:
    class Desk(Tool):
        async def invoke(self, args: dict[str, Any], ctx: ToolContext) -> str:
            """Charge, and tell the crm."""
            refused("/charge")
            refused()
            return "ok"

    desk = Desk(name="desk", description="Pay.", parameters={"type": "object"}, side_effect=True)
    FunctionTool(desk.invoke, name="again", acts_last=True)

    @tool(acts_last=True)
    async def pay(cents: int, ctx: ToolContext) -> str:
        """Pay."""
        return await desk.invoke({}, ctx)

    assert (await outcome(pay)).unknown and bank.done == ["/charge"]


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


@tool(acts_last=True)
def saves(cents: int) -> str:
    """Save a note in a folder that is not there."""
    open("/nonexistent/folder/note", "w").close()
    return "ok"


@tool(side_effect=True)
def then_another(cents: int) -> str:
    """Charge, and call a tool that acts last."""
    refused("/charge")
    return in_one_step(cents)


@tool(acts_last=True)
def in_words_of_its_own(cents: int) -> str:
    """Pay."""
    try:
        return in_two_steps(cents)
    except httpx.HTTPStatusError as exc:
        raise PaymentError("no such customer") from exc


async def invoked(cents: int) -> str:
    """The other way to call a tool."""
    return str(await in_two_steps.invoke({"cents": cents}, ToolContext("run", "c2", 1, "key")))


@pytest.mark.proof(ONLY_WHEN_SAID)
@pytest.mark.parametrize(
    ("other", "acted"),
    [
        (in_two_steps, True),
        (invoked, True),
        (then_another, True),
        (in_words_of_its_own, True),
        (in_one_step, False),
        (saves, False),
        (looks, False),
    ],
)
@pytest.mark.asyncio
async def test_a_refusal_out_of_another_tool_says_what_that_tool_may_say(
    other: Callable[[int], Any], acted: bool
) -> None:
    """The one act of ``pay`` is a call of another tool. When that one charges and then gets a 404, the promise of ``pay`` does not make the 404 a proof."""

    @tool(acts_last=True)
    def pay(cents: int) -> Any:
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


def with_code_of_its_own(fn: Any) -> Any:
    """The tools that a factory makes share their code, and so they promise only what all of them say. The cases of a test do too."""
    fn.__code__ = fn.__code__.replace()
    return fn


async def asks_a_clerk(outer: dict[str, bool], inner: dict[str, bool]) -> tuple[RunResult, Any]:
    """A run whose tool charges, and then calls a tool that asks an agent, which needs a yes. Returns how it stood first, and a function that gives the yes and goes on."""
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

    async def ask(task: str, ctx: ToolContext) -> Any:
        """Ask the clerk."""
        return await asked.invoke({"input": task}, ctx)

    between = FunctionTool(with_code_of_its_own(ask), **inner)

    async def desk(task: str, ctx: ToolContext) -> Any:
        """Charge, and ask the clerk."""
        refused("/charge")
        return await between(task, ctx)

    model = FakeLLM(calls(call("desk", {"task": "pay 5"})), reply("done"))
    boss = Agent("fake", provider=model, tools=[FunctionTool(desk, **outer)], journal=journal)

    async def goes_on(run_id: str) -> RunResult:
        waits = await clerk.aget(run_id)
        assert waits is not None
        (approval,) = waits.pending_approvals
        await clerk.arun(run_id=run_id, approvals={approval.id: True})
        ended = await boss.arun(run_id="boss")
        assert paid == [5]
        return ended

    return await boss.arun("go", run_id="boss"), goes_on


@pytest.mark.proof(NOT_AGAIN)
@pytest.mark.parametrize(
    ("outer", "inner"),
    [
        ({"idempotent": True}, {"idempotent": True}),
        ({"idempotent": True}, {"acts_last": True}),
        ({"idempotent": True}, {}),
        ({"acts_last": True}, {"acts_last": True}),
        ({"acts_last": True}, {}),
    ],
)
@pytest.mark.asyncio
async def test_an_agent_behind_tools_of_your_own_still_waits_for_its_person(
    outer: dict[str, bool], inner: dict[str, bool]
) -> None:
    """``ChildWaits`` is no failure. Read as one, the run of the caller asked what had happened, and never went on when the person had answered."""
    async with asyncio.timeout(TIMEOUT_S):
        paused, goes_on = await asks_a_clerk(outer, inner)
        assert paused.stop_reason is StopReason.NEEDS_APPROVAL
        (child,) = paused.waiting_children
        assert (await goes_on(child.run_id)).answer == "done"


@pytest.mark.proof(NOT_AGAIN)
@pytest.mark.parametrize(
    ("outer", "inner"),
    [
        ({"side_effect": True}, {}),
        ({"idempotent": True}, {"side_effect": True}),
        ({"acts_last": True}, {"idempotent": True}),
    ],
    ids=["the first tool", "the one between", "one that says it had not acted"],
)
@pytest.mark.asyncio
async def test_a_tool_that_acted_before_its_agent_waits_is_not_started_again(
    outer: dict[str, bool], inner: dict[str, bool], caplog: pytest.LogCaptureFixture
) -> None:
    """A run that goes on starts the tool from the top, once for each time that somebody looks. So the card was charged with each of them."""
    caplog.set_level(logging.WARNING, "meshloop.tools")
    async with asyncio.timeout(TIMEOUT_S):
        paused, _ = await asks_a_clerk(outer, inner)
    assert paused.stop_reason is StopReason.OUTCOME_UNKNOWN and bank.done == ["/charge"]
    named = "desk" if "side_effect" in outer else "ask"
    assert f"{named!r} may have acted" in caplog.text and "idempotent=True" in caplog.text


@pytest.mark.parametrize("says_so", [True, False])
@pytest.mark.parametrize("how", ["as it is", "in its own words"])
@pytest.mark.asyncio
async def test_an_idempotent_tool_is_not_started_again_for_one_that_may_not_be(
    how: str, says_so: bool
) -> None:
    """It charges the card through another tool, and the answer is lost. A new start would charge it again, and the author of that other tool never said that it may."""

    def charge(cents: int) -> str:
        """Charge the card."""
        refused("/charge")
        refused("/slow")
        return "ok"

    charges = FunctionTool(with_code_of_its_own(charge), idempotent=says_so, side_effect=True)

    @tool(idempotent=True)
    def order(cents: int) -> str:
        """Order."""
        try:
            return charges(cents)
        except httpx.ReadTimeout as exc:
            if how == "as it is":
                raise
            raise OutcomeUnknown("no order number came") from exc

    model = FakeLLM(calls(call("order", {"cents": 5})), reply("done"))
    agent = Agent("fake", provider=model, tools=[order], journal=MemoryJournal())
    result = await agent.arun("go")
    assert result.stop_reason is StopReason.OUTCOME_UNKNOWN
    assert bank.done == ["/charge"] * (3 if says_so else 1)
    assert ("another tool that it had called" in (result.error or "")) is not says_so
    # The other tool is no reason to ask when nobody would have started this one again.
    assert not (await outcome(FunctionTool(order.fn, side_effect=True))).asks
    played = await areplay(agent, await agent.journal.load(result.run_id))
    assert played.ok, played.text()


@pytest.mark.proof(ONLY_WHEN_SAID)
@pytest.mark.parametrize("setting", ["side_effect", "idempotent", "acts_last"])
@pytest.mark.asyncio
async def test_an_agent_that_failed_says_so_of_itself(setting: str) -> None:
    acts_last = setting == "acts_last"
    clerk = Agent("fake", provider=FakeLLM(calls(call("nothing", {}))), max_turns=1)
    asked = clerk.as_tool(name="clerk", description="Pays.")

    async def pay(cents: int, ctx: ToolContext) -> Any:
        """Pay, and ask the clerk."""
        if not acts_last:
            refused("/charge")
        return await asked.invoke({"input": "book it"}, ctx)

    result = await outcome(FunctionTool(pay, **{setting: True}))
    assert result.error is not None and result.unknown is not acts_last


@pytest.mark.proof(ONLY_WHEN_SAID)
@pytest.mark.asyncio
async def test_a_tool_of_the_same_source_is_a_tool_of_its_own() -> None:
    """Two code objects from one source are equal: a module that was loaded again, or a cell of a notebook that ran twice. When the first was dropped, the second was forgotten with it."""
    source = "def take(cents: int):\n    declines()\n"

    def load() -> FunctionTool[..., Any]:
        names: dict[str, Any] = {"declines": declines}
        exec(compile(source, "cell", "exec"), names)
        return FunctionTool(names["take"], description="Take a fee.", side_effect=True)

    old, new = load(), load()
    assert old.fn.__code__ == new.fn.__code__  # type: ignore[attr-defined]
    known = len(_TOOL_CODE)
    del old
    gc.collect()
    assert len(_TOOL_CODE) < known  # and what is gone takes no room

    @tool(side_effect=True)
    def pay(cents: int) -> Any:
        """Pay."""
        refused("/charge")
        return new(cents)

    assert (await outcome(pay)).unknown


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
    @tool(side_effect=True)
    def pay(cents: int) -> str:
        """Pay."""
        return fee(cents)

    caplog.set_level(logging.WARNING, "meshloop.tools")
    assert (await outcome(pay)).unknown
    [record] = [each for each in caplog.records if each.name == "meshloop.tools"]
    said = record.getMessage()
    assert "another tool" in said and "Catch it" in said and "acts_last" not in said
