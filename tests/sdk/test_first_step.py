"""Whether a refusal is about the whole call, or about its last step only (T-22).

A 404 or a refused connection proves that *that request* did nothing. The model reads an ordinary
error as "nothing was done" and calls the tool again, so a tool that charged a card and then got
the 404 from the CRM would charge it twice. These tests run tools of many shapes against a bank
that counts what it was made to do. ``COMPOUND`` have acted when they fail, or may have: their
outcome is unknown, and a person is asked. ``ORDINARY`` have not: the model reads the error.
"""

from __future__ import annotations

import asyncio
import collections
import concurrent.futures
import contextlib
import csv
import dataclasses
import enum
import functools
import hashlib
import io
import itertools
import json
import linecache
import logging
import operator
import os
import smtplib
import sqlite3
import subprocess
import sys
import threading
import types
import urllib.request
import uuid
from collections.abc import AsyncGenerator, AsyncIterator, Callable, Generator, Iterator
from email.message import EmailMessage
from pathlib import Path
from typing import Any, NamedTuple

import httpx
import pytest
from pydantic import BaseModel, Field

from meshloop import Agent, RunResult, StopReason, Tool, Toolbox, ToolCall, ToolContext
from meshloop.testing import FakeLLM, call, calls, reply
from meshloop.tools import FunctionTool, NothingDone, ToolOutcome
from meshloop.verify import Verdict, happened, still_unknown

ONLY_STEP = (
    "a refusal or a failed connection counts as proof that nothing was done only when no other "
    "step of the same tool call can have acted, and a tool that makes one request keeps its "
    "ordinary error"
)
WRITES_ACT = (
    "a tool call that wrote to a file, whoever wrote it, or added to a list that it did not make has "
    "acted, so no later error proves that nothing was done; what it writes to the screen, to memory "
    "or to a list of its own does nothing"
)
TIMEOUT_S = 10
SHOP = "https://bank.example"
log = logging.getLogger(__name__)


class Bank:
    """Does what is posted to it, except to these paths. GET does nothing."""

    def __init__(self) -> None:
        self.done: list[str] = []

    def answer(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path == "/down":
            raise httpx.ConnectError("refused", request=request)
        status = {"/crm": 404, "/declined": 402}.get(path, 200)
        if status == 200 and request.method == "POST":
            self.done.append(path)
        return httpx.Response(status, json={"id": "c_1"}, request=request)


bank = Bank()
transport = httpx.MockTransport(bank.answer)
shared = httpx.Client(transport=transport, base_url=SHOP)


def connect() -> httpx.Client:
    return httpx.Client(transport=transport, base_url=SHOP)


def aconnect() -> httpx.AsyncClient:
    return httpx.AsyncClient(transport=transport, base_url=SHOP)


@functools.lru_cache
def cached() -> httpx.Client:
    return connect()


@pytest.fixture(autouse=True)
def nothing_done_yet(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    bank.done.clear()
    monkeypatch.setitem(globals(), "current", pay_in)
    monkeypatch.setitem(globals(), "gateway", pays)
    monkeypatch.setitem(globals(), "late", None)
    monkeypatch.setitem(globals(), "desk", Clerk())
    monkeypatch.setitem(globals(), "teller", Teller())
    monkeypatch.setattr(Counters, "statement", Statement())
    monkeypatch.setattr(settings, "charges", Charges(), raising=False)
    monkeypatch.setattr(settings, "step", pay_and_note, raising=False)
    monkeypatch.setitem(globals(), "going", begun())
    monkeypatch.setitem(globals(), "going_async", payments_async())
    yield
    while RUNNING:
        RUNNING.pop().wait()


class PaymentError(Exception):
    pass


class NotFound(Exception):
    status_code = 404


async def outcome(function: Callable[..., Any] | Tool) -> ToolOutcome:
    made = function
    if not isinstance(made, Tool):
        made = FunctionTool(function, side_effect=True, description="Pay.")
    given = ToolCall(id="c1", name=made.name, arguments='{"cents": 100}')
    async with asyncio.timeout(TIMEOUT_S):
        return await Toolbox([made]).run(given, ToolContext("run", "c1", 1, "key"))


# ---- Tools that had acted, or may have ----------------------------------------------------------


def charge_then_note(cents: int) -> str:
    with connect() as client:
        client.post("/charge").raise_for_status()
        client.post("/crm").raise_for_status()
    return "ok"


def charge_then_no_connection(cents: int) -> str:
    shared.post("/charge")
    shared.post("/down")
    return "ok"


def charge_then_mail(cents: int) -> str:
    shared.post("/charge")
    with smtplib.SMTP("127.0.0.1", 1) as server:  # nobody listens there
        server.sendmail("a@shop.example", ["b@shop.example"], "receipt")
    return "ok"


async def charge_then_note_async(cents: int) -> str:
    async with aconnect() as client:
        (await client.post("/charge")).raise_for_status()
        (await client.post("/crm")).raise_for_status()
    return "ok"


def charge_then_look(cents: int) -> str:
    shared.post("/charge")
    shared.request("GET", "/crm").raise_for_status()
    return "ok"


def in_a_loop(cents: int) -> str:
    for path in ["/charge", "/declined"]:
        shared.post(path).raise_for_status()
    return "ok"


def in_a_comprehension(cents: int) -> str:
    return str([shared.post(path).raise_for_status() for path in ["/charge", "/declined"]])


def in_a_while(cents: int) -> str:
    paths = ["/declined", "/charge"]
    while paths:
        shared.post(paths.pop()).raise_for_status()
    return "ok"


def post(path: str) -> None:
    shared.post(path).raise_for_status()


def through_map(cents: int) -> str:
    return str(list(map(post, ["/charge", "/declined"])))


def through_map_and_a_lambda(cents: int) -> str:
    return str(list(map(lambda path: shared.post(path).raise_for_status(), ["/charge", "/crm"])))


def through_reduce(cents: int) -> str:
    return str(functools.reduce(lambda _, path: post(path), ["/charge", "/crm"], None))


def in_threads(cents: int) -> str:
    with concurrent.futures.ThreadPoolExecutor(1) as pool:
        return str(list(pool.map(post, ["/charge", "/declined"])))


def through_a_helper(cents: int) -> str:
    post("/charge")
    post("/crm")
    return "ok"


def post_both() -> httpx.Response:
    shared.post("/charge")
    return shared.post("/crm")


def the_answer_of_a_helper(cents: int) -> str:
    answer = post_both()
    answer.raise_for_status()
    return "ok"


def a_helper_with_an_early_return(cents: int) -> str:
    charge_unless_free(cents)
    shared.post("/crm").raise_for_status()
    return "ok"


def charge_unless_free(cents: int) -> bool:
    if cents:
        shared.post("/charge")
        return True
    return False


async def at_once(cents: int) -> str:
    async with aconnect() as client:

        async def pay(path: str) -> None:
            (await client.post(path)).raise_for_status()

        await asyncio.gather(pay("/charge"), pay("/declined"))
    return "ok"


async def beside_a_task(cents: int) -> str:
    async with aconnect() as client:
        task = asyncio.create_task(client.post("/charge"))
        await asyncio.sleep(0)
        (await client.post("/declined")).raise_for_status()
        await task
    return "ok"


async def in_a_list_of_tasks(cents: int) -> str:
    async with aconnect() as client:
        tasks = [asyncio.create_task(client.post(path)) for path in ("/charge", "/declined")]
        for answer in await asyncio.gather(*tasks):
            answer.raise_for_status()
    return "ok"


def in_the_handler(cents: int) -> str:
    try:
        shared.post("/declined").raise_for_status()
    except httpx.HTTPStatusError:
        shared.post("/charge")
        raise
    return "ok"


def in_the_finally(cents: int) -> str:
    try:
        shared.post("/declined").raise_for_status()
    finally:
        shared.post("/charge")
    return "ok"


def a_finally_after_a_return(cents: int) -> str:
    try:
        if cents:
            shared.post("/charge")
            return "ok"
    finally:
        shared.post("/crm").raise_for_status()
    return "nothing to pay"


def another_one_in_the_handler(cents: int) -> str:
    try:
        shared.post("/declined").raise_for_status()
    except httpx.HTTPStatusError as declined:
        shared.post("/charge")
        raise PaymentError("declined") from declined
    return "ok"


@contextlib.contextmanager
def charged() -> Iterator[None]:
    shared.post("/charge")
    yield


def on_the_way_in(cents: int) -> str:
    with charged():
        shared.post("/crm").raise_for_status()
    return "ok"


class Closing:
    def __enter__(self) -> Closing:
        return self

    def __exit__(self, *exc: object) -> None:
        shared.post("/crm").raise_for_status()


def on_the_way_out(cents: int) -> str:
    with Closing(): shared.post("/charge")  # fmt: skip  # noqa: E701
    return "ok"


class Account:
    @property
    def balance(self) -> int:
        shared.post("/charge")
        return 1

    def __getitem__(self, name: str) -> int:
        shared.post("/charge")
        return 1


account = Account()


def in_a_property(cents: int) -> str:
    if account.balance:
        shared.post("/crm").raise_for_status()
    return "ok"


def in_an_item(cents: int) -> str:
    if account["balance"]:
        shared.post("/crm").raise_for_status()
    return "ok"


class Charges:
    """Charges in each method that no line of a tool names."""

    def __init__(self) -> None:
        self.left = 1

    def __iter__(self) -> Charges:
        return self

    def __next__(self) -> int:
        if not self.left:
            raise StopIteration
        self.left -= 1
        shared.post("/charge")
        return 1

    def __contains__(self, name: str) -> bool:
        shared.post("/charge")
        return True

    def __len__(self) -> int:
        shared.post("/charge")
        return 1

    def __setitem__(self, name: str, value: int) -> None:
        shared.post("/charge")


class Paid:
    """Charges when it is given a value, and in no other way."""

    @property
    def cents(self) -> int:
        return 0

    @cents.setter
    def cents(self, value: int) -> None:
        shared.post("/charge")


def by_going_over_it(cents: int) -> str:
    charges = Charges()
    for _ in charges:
        log.info("charged")
    shared.post("/crm").raise_for_status()
    return "ok"


def by_asking_what_is_in_it(cents: int) -> str:
    charges = Charges()
    if "card" in charges:
        shared.post("/crm").raise_for_status()
    return "ok"


def by_its_length(cents: int) -> str:
    charges = Charges()
    log.info("%d", len(charges))
    shared.post("/crm").raise_for_status()
    return "ok"


def by_filling_it(cents: int) -> str:
    charges = Charges()
    charges["card"] = cents
    shared.post("/crm").raise_for_status()
    return "ok"


def by_setting_a_property(cents: int) -> str:
    payment = Paid()
    payment.cents = cents
    shared.post("/crm").raise_for_status()
    return "ok"


def writes_a_file_first(cents: int) -> str:
    print("paid", file=open("/dev/null", "w"))  # noqa: SIM115
    shared.post("/crm").raise_for_status()
    return "ok"


def its_own_404_for_a_payment(cents: int) -> str:
    answer = shared.post("/charge").json()
    if "receipt" not in answer:
        raise NotFound("no receipt")
    return "ok"


def checked(answer: httpx.Response) -> str:
    if "receipt" not in answer.json():
        raise NotFound("no receipt")
    return "ok"


def its_own_404_in_a_helper(cents: int) -> str:
    return checked(shared.post("/charge"))


def by_hand(cents: int) -> str:
    try:
        shared.post("/charge").json()["receipt"]
    except KeyError:
        shared.post("/crm").raise_for_status()
    return "ok"


def again(function: Callable[[str], None], *paths: str) -> None:
    for path in paths:
        function(path)


def handed_to_a_loop(cents: int) -> str:
    again(post, "/charge", "/crm")
    return "ok"


class Stubborn(httpx.BaseTransport):
    """Sends again by itself. The error that comes out is that of the last time."""

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        for path in ("/charge", "/down"):
            answer = transport.handle_request(httpx.Request("POST", SHOP + path))
        return answer


def through_a_client_that_sends_again(cents: int) -> str:
    with httpx.Client(transport=Stubborn()) as client:
        client.post(SHOP)
    return "ok"


def around(function: Callable[[], object]) -> Callable[[], object]:
    return lambda: function()


look = around(lambda: shared.get("/customer"))
charge = around(lambda: shared.post("/charge"))


def two_closures_of_one_function(cents: int) -> str:
    look()
    charge()
    shared.post("/crm").raise_for_status()
    return "ok"


# What a tool uses again and again below: one charges, one only writes a line, one gets a 404.


def pay_in(cents: int = 0) -> None:
    shared.post("/charge")


def note(cents: int = 0) -> None:
    log.info("noted")


def tell_crm() -> None:
    shared.post("/crm").raise_for_status()


def look_up(cents: int) -> None:
    shared.get("/crm").raise_for_status()


def steps_in_a_loop(cents: int) -> str:
    for step in (pay_in, note):  # when the 404 comes, ``step`` is the harmless one
        step(cents)
    tell_crm()
    return "ok"


STEPS = [pay_in, look_up]


def steps_of_the_module(cents: int) -> str:
    for step in STEPS:
        step(cents)
    return "ok"


def steps_of_a_table(cents: int) -> str:
    for name, step in {"pay": pay_in, "note": note}.items():
        log.info(name)
        step(cents)
    tell_crm()
    return "ok"


class Pays:
    def handle(self, cents: int) -> None:
        shared.post("/charge")

    def __call__(self, cents: int) -> None:
        shared.post("/charge")


class Notes:
    def handle(self, cents: int) -> None:
        log.info("noted")


pays = Pays()


def handlers_in_a_loop(cents: int) -> str:
    for handler in [Pays(), Notes()]:
        handler.handle(cents)
    tell_crm()
    return "ok"


def entered_in_a_loop(cents: int) -> str:
    for each in (Pays(), Notes()):
        with contextlib.nullcontext(each) as handler:
            handler.handle(cents)
    tell_crm()
    return "ok"


def one_name_for_two_steps(cents: int) -> str:
    step = pay_in
    step()
    step = note
    step()
    tell_crm()
    return "ok"


def a_name_that_an_inner_function_changes(cents: int) -> str:
    step = pay_in

    def next_step() -> None:
        nonlocal step
        step = note

    step()
    next_step()
    tell_crm()
    return "ok"


current = pay_in


def next_of_the_module() -> None:
    global current
    current = note


def a_global_that_a_helper_changes(cents: int) -> str:
    current()
    next_of_the_module()
    tell_crm()
    return "ok"


class Unpaid:
    def next(self, order: Machine) -> None:
        shared.post("/charge")
        order.state = Settled()


class Settled:
    def next(self, order: Machine) -> None: ...


class Machine:
    def __init__(self) -> None:
        self.state: Unpaid | Settled = Unpaid()


def a_state_that_is_replaced(cents: int) -> str:
    order = Machine()
    order.state.next(order)
    tell_crm()
    return "ok"


async def a_callable_object_in_a_thread(cents: int) -> str:
    await asyncio.to_thread(pays, cents)
    tell_crm()
    return "ok"


async def a_partial_in_a_thread(cents: int) -> str:
    job = functools.partial(shared.post, "/charge")
    await asyncio.to_thread(job)
    tell_crm()
    return "ok"


def a_callable_object_in_map(cents: int) -> str:
    list(map(pays, [cents]))
    tell_crm()
    return "ok"


def in_a_thread_of_its_own(cents: int) -> str:
    thread = threading.Thread(target=pays, args=(cents,))
    thread.start()
    thread.join()
    tell_crm()
    return "ok"


class Awaited:
    def __await__(self) -> Generator[Any, None, None]:
        shared.post("/charge")
        yield from asyncio.sleep(0).__await__()


async def an_object_that_is_awaited(cents: int) -> str:
    payment = Awaited()
    await payment
    tell_crm()
    return "ok"


async def an_object_that_is_made_and_awaited(cents: int) -> str:
    await Awaited()
    tell_crm()
    return "ok"


def goes_over_what_it_makes(cents: int) -> str:
    for _ in Charges():
        log.info("charged")
    tell_crm()
    return "ok"


def the_property_of_what_it_makes(cents: int) -> str:
    log.info("%d", Account().balance)
    tell_crm()
    return "ok"


class Texts:
    """An SMS client, whose methods have the names of an answer's."""

    def text(self, to: str, body: str) -> None:
        shared.post("/charge")

    def read(self) -> None:
        shared.post("/charge")

    def title(self) -> None:
        shared.post("/charge")

    def write(self, line: str) -> None:
        shared.post("/charge")


def client_for(shop: str) -> Texts:
    return Texts()


def send_text() -> None:
    sms = client_for("a")
    sms.text("+1", "paid")


def a_method_named_text(cents: int) -> str:
    send_text()
    tell_crm()
    return "ok"


def a_method_named_read(cents: int) -> str:
    client_for("a").read()
    tell_crm()
    return "ok"


def a_method_named_title(cents: int) -> str:
    for each in [client_for("a")]:
        each.title()
    tell_crm()
    return "ok"


def read_from_a_table() -> None:
    table = {}
    table["sms"] = client_for("a")
    table["sms"].read()


def an_object_in_a_table(cents: int) -> str:
    read_from_a_table()
    tell_crm()
    return "ok"


def handed_to_print(cents: int) -> str:
    print("paid", end="", file=client_for("a"))  # type: ignore[call-overload]
    tell_crm()
    return "ok"


class Receipt(BaseModel):
    cents: int = 0

    def submit(self) -> None:
        shared.post("/charge")


def submit_a_receipt() -> None:
    receipt = Receipt.model_validate({"cents": 1})
    receipt.submit()


def a_method_of_a_model(cents: int) -> str:
    submit_a_receipt()
    tell_crm()
    return "ok"


class Settling(BaseModel):
    def model_post_init(self, context: Any) -> None:
        shared.post("/charge")


def in_a_model_that_is_checked(cents: int) -> str:
    Settling.model_validate({})
    tell_crm()
    return "ok"


def settle_a_bill(bill: set[str]) -> str:
    [path] = bill
    shared.post(path).raise_for_status()
    return "paid"


# Made long before, so no line of the tool says that the library calls a function of its own.
encoder = json.JSONEncoder(default=settle_a_bill)


def through_a_library_that_calls_back(cents: int) -> str:
    return encoder.encode([{"/charge"}, {"/declined"}])


def both_steps() -> None:
    shared.post("/charge")
    tell_crm()


def both_behind_its_own_error(cents: int) -> str:
    try:
        both_steps()
    except httpx.HTTPError as error:
        raise PaymentError("no") from error
    return "ok"


def in_the_else_of_a_try(cents: int) -> str:
    try:
        pay_in()
    except ValueError:
        return "no"
    else:
        tell_crm()
    return "ok"


def in_the_finally_after_a_handler(cents: int) -> str:
    try:
        raise ValueError
    except ValueError:
        pay_in()
    finally:
        tell_crm()
    return "ok"


def its_own_404_beside_a_number(cents: int) -> str:
    answer = shared.post("/charge").json()
    amount = 404
    if "receipt" not in answer:
        raise NotFound(f"no receipt for {amount}")
    return "ok"


def a_function_from_a_list(cents: int) -> str:
    steps = [note, pay_in]
    steps.pop()()
    tell_crm()
    return "ok"


def starts_a_program(cents: int) -> str:
    subprocess.Popen([sys.executable, "-c", "pass"]).wait()
    tell_crm()
    return "ok"


def the_error_of_an_earlier_lookup(cents: int) -> str:
    try:
        shared.get("/crm").raise_for_status()
    except httpx.HTTPStatusError as error:
        missing = error
    shared.post("/charge")
    raise PaymentError("no such customer") from missing


def its_own_error_that_charges(cents: int) -> str:
    try:
        tell_crm()
    except httpx.HTTPError as error:
        raise Charging("no") from error
    return "ok"


class Charging(Exception):
    def __init__(self, text: str) -> None:
        super().__init__(text)
        shared.post("/charge")


class Untold:
    """Whose way in no line of a tool names, and which is not known where it is entered."""

    def __enter__(self) -> None:
        shared.post("/charge")

    def __exit__(self, *exc: object) -> None: ...


def enters_what_a_table_holds(cents: int) -> str:
    for each in {"a": Untold()}.values():
        with each:
            log.info("charged")
    tell_crm()
    return "ok"


def a_hook_of_the_client(cents: int) -> str:
    """The charge was answered; what the client then calls gets the 404."""
    hooks = {"response": [lambda answer: look_up(0)]}
    with httpx.Client(transport=transport, base_url=SHOP, event_hooks=hooks) as client:
        client.post("/charge")
    return "ok"


def a_lookup_made_of_the_answer(cents: int) -> str:
    shared.get("/crm", params=shared.post("/charge").json()).raise_for_status()
    return "ok"


# The same charge in every place of a function where code can stand, or be named without a call.


def in_a_branch_that_ran(cents: int) -> str:
    if cents:
        pay_in()
    tell_crm()
    return "ok"


def in_the_test_of_an_if(cents: int) -> str:
    if shared.post("/charge").is_success:
        note()
    tell_crm()
    return "ok"


def in_the_test_of_an_expression(cents: int) -> str:
    log.info("paid" if shared.post("/charge").is_success else "not paid")
    tell_crm()
    return "ok"


def in_a_case(cents: int) -> str:
    match cents:
        case 100:
            pay_in()
        case _:
            note()
    tell_crm()
    return "ok"


def in_the_subject_of_a_match(cents: int) -> str:
    match shared.post("/charge").status_code:
        case 200:
            note()
    tell_crm()
    return "ok"


def in_a_with_that_is_over(cents: int) -> str:
    with charged():
        note()
    tell_crm()
    return "ok"


def in_a_try_that_is_over(cents: int) -> str:
    try:
        pay_in()
    except ValueError:
        note()
    tell_crm()
    return "ok"


def in_a_handler_that_is_over(cents: int) -> str:
    try:
        raise ValueError
    except ValueError:
        pay_in()
    tell_crm()
    return "ok"


def in_a_finally_that_is_over(cents: int) -> str:
    try:
        note()
    finally:
        pay_in()
    tell_crm()
    return "ok"


def in_what_a_loop_goes_over(cents: int) -> str:
    for name in shared.post("/charge").json():
        log.info(name)
    tell_crm()
    return "ok"


def in_a_default(cents: int) -> str:
    def noted(paid: object = shared.post("/charge")) -> None:
        note()

    noted()
    tell_crm()
    return "ok"


def in_the_body_of_a_class(cents: int) -> str:
    class Paid:
        answer = shared.post("/charge")

    log.info("%s", Paid.answer)
    tell_crm()
    return "ok"


def pays_and_keeps(function: Callable[[], None]) -> Callable[[], None]:
    shared.post("/charge")
    return function


DECORATORS = {"pays": pays_and_keeps}


def in_a_decorator(cents: int) -> str:
    @DECORATORS["pays"]
    def noted() -> None:
        note()

    noted()
    tell_crm()
    return "ok"


def in_one_statement_with_the_404(cents: int) -> str:
    return str((pay_in(), tell_crm()))


def in_the_error_itself(cents: int) -> str:
    raise NotFound(shared.post("/charge").text)


def before_an_error_that_is_raised_again(cents: int) -> str:
    try:
        pay_in()
        tell_crm()
    except httpx.HTTPError as error:
        note()
        raise error
    return "ok"


def in_a_lambda_that_ran_twice(cents: int) -> str:
    pay = lambda path: shared.post(path).raise_for_status()  # noqa: E731
    pay("/charge")
    pay("/crm")
    return "ok"


def in_a_function_that_ran_twice(cents: int) -> str:
    step = pay_in

    def next_step() -> None:
        step()

    next_step()
    step = note
    next_step()
    tell_crm()
    return "ok"


PAY = functools.partial(shared.post, "/charge")


def in_a_partial(cents: int) -> str:
    PAY()
    tell_crm()
    return "ok"


def in_a_request_by_its_name(cents: int) -> str:
    shared.request("POST", "/charge")
    tell_crm()
    return "ok"


def in_code_that_is_text(cents: int) -> str:
    exec("pay_in()", globals())
    tell_crm()
    return "ok"


made_of_text: dict[str, Any] = {"pay_in": pay_in}
exec("def unreadable(): pay_in()", made_of_text)
unreadable = made_of_text["unreadable"]


def in_a_function_without_a_source(cents: int) -> str:
    unreadable()
    tell_crm()
    return "ok"


def runs_a_command(cents: int) -> str:
    os.system("true")
    tell_crm()
    return "ok"


RUNNING: list[subprocess.Popen[bytes]] = []


def leaves_a_program_running(cents: int) -> str:
    RUNNING.append(subprocess.Popen([sys.executable, "-c", "pass"]))
    tell_crm()
    return "ok"


def makes_a_folder(cents: int) -> str:
    os.makedirs(os.curdir, exist_ok=True)
    tell_crm()
    return "ok"


def sends_data_with_urllib(cents: int) -> str:
    urllib.request.urlopen("data:,ok", b"paid").close()
    tell_crm()
    return "ok"


@dataclasses.dataclass
class Invoice:
    cents: int

    def __post_init__(self) -> None:
        shared.post("/charge")


def in_an_object_that_is_made(cents: int) -> str:
    log.info("%d", Invoice(cents).cents)
    tell_crm()
    return "ok"


class Wallet:
    @functools.cached_property
    def balance(self) -> int:
        shared.post("/charge")
        return 1


def in_a_cached_property(cents: int) -> str:
    log.info("%d", Wallet().balance)
    tell_crm()
    return "ok"


class Steps:
    """Its step is replaced by a harmless one after it ran."""

    def __init__(self, step: Callable[[], object], then: Callable[[], object]) -> None:
        self.step, self.then = step, then

    def go_on(self) -> None:
        self.step()
        self.step = self.then


def in_a_function_that_is_replaced(cents: int) -> str:
    steps = Steps(pay_in, note)
    steps.go_on()
    tell_crm()
    return "ok"


def in_a_partial_that_is_replaced(cents: int) -> str:
    steps = Steps(PAY, functools.partial(log.info, "noted"))
    steps.step()
    steps.step = steps.then
    tell_crm()
    return "ok"


gateway: Pays | Notes = pays


def next_gateway() -> None:
    global gateway
    gateway = Notes()


def in_an_object_that_is_replaced(cents: int) -> str:
    gateway.handle(cents)
    next_gateway()
    tell_crm()
    return "ok"


# What a table of the module holds, which no line of the tool says.


class Each:
    def __iter__(self) -> Iterator[int]:
        shared.post("/charge")
        return iter([])

    def __setitem__(self, name: str, value: int) -> None:
        shared.post("/charge")


TABLE: dict[str, Any] = {
    "awaited": Awaited(),
    "client": shared,
    "each": Each(),
    "pay": pay_in,
    "sms": Texts(),
    "untold": Untold(),
}
LISTED = [Texts()]


async def awaits_what_the_module_holds(cents: int) -> str:
    await TABLE["awaited"]
    tell_crm()
    return "ok"


def enters_what_the_module_holds(cents: int) -> str:
    with TABLE["untold"]:
        note()
    tell_crm()
    return "ok"


def goes_over_what_the_module_holds(cents: int) -> str:
    for each in TABLE["each"]:
        log.info(each)
    tell_crm()
    return "ok"


def lists_what_the_module_holds(cents: int) -> str:
    log.info("%s", [str(each) for each in TABLE["each"]])
    tell_crm()
    return "ok"


def fills_what_the_module_holds(cents: int) -> str:
    TABLE["each"]["cents"] = cents
    tell_crm()
    return "ok"


def hands_on_what_the_module_holds(cents: int) -> str:
    log.info("%s", list(map(TABLE["pay"], [cents])))
    tell_crm()
    return "ok"


def sorts_by_what_the_module_holds(cents: int) -> str:
    log.info("%s", sorted([cents], key=TABLE["pay"]))
    tell_crm()
    return "ok"


def sends_with_what_the_module_holds(cents: int) -> str:
    TABLE["client"].post("/charge")
    tell_crm()
    return "ok"


def streams_with_what_the_module_holds(cents: int) -> str:
    with TABLE["client"].stream("POST", "/charge"):
        note()
    tell_crm()
    return "ok"


def reads_with_what_the_module_holds(cents: int) -> str:
    TABLE["sms"].read()
    tell_crm()
    return "ok"


def reads_with_what_a_list_holds(cents: int) -> str:
    LISTED[0].title()
    tell_crm()
    return "ok"


def reads_with_what_it_put_in_a_list(cents: int) -> str:
    clients: list[Any] = []
    clients.append(client_for("a"))
    clients[0].title()
    tell_crm()
    return "ok"


def reads_with_what_a_dict_was_made_of(cents: int) -> str:
    dict(sms=client_for("a"))["sms"].title()
    tell_crm()
    return "ok"


def reads_with_one_of_two(cents: int) -> str:
    either = "nobody" if not cents else client_for("a")
    either.title()  # type: ignore[attr-defined]
    tell_crm()
    return "ok"


def reads_with_a_list_of_two_lives(cents: int) -> str:
    each: Any
    names: list[Any] = ["a"]
    for each in names:
        log.info(each.title())
    names = [client_for("a")]
    for each in names:
        each.title()
    tell_crm()
    return "ok"


# What took the place of an object when the tool was done with it says nothing of that object.


class Teller:
    """Lives longer than one call, and lets go of what it used."""

    def __init__(self) -> None:
        self.gateway: Any = Clerk()
        self.waiting: list[Any] = [Clerk()]
        self.step: Any = functools.partial(shared.post, "/charge")
        self.send: Any = shared.post
        self.receipt: Any = Awaited()

    def pay(self, instead: object) -> None:
        self.gateway.charge()
        self.gateway = instead

    def pay_by_name(self, instead: object) -> None:
        gateway = self.gateway
        gateway.charge()
        self.gateway = instead


class Clerk:
    def charge(self) -> None:
        shared.post("/charge")


teller = Teller()


def lets_go_of_what_it_used(cents: int) -> str:
    teller.pay(None)
    tell_crm()
    return "ok"


def puts_a_word_in_its_place(cents: int) -> str:
    teller.pay("closed")
    tell_crm()
    return "ok"


def lets_go_of_what_a_variable_held(cents: int) -> str:
    teller.pay_by_name(None)
    tell_crm()
    return "ok"


async def lets_go_of_what_it_awaited(cents: int) -> str:
    await teller.receipt
    teller.receipt = None
    tell_crm()
    return "ok"


def puts_a_word_where_a_variable_came_from(cents: int) -> str:
    teller.pay_by_name("closed")
    tell_crm()
    return "ok"


def lets_go_of_a_global(cents: int) -> str:
    global desk
    desk.charge()
    desk = None
    tell_crm()
    return "ok"


def empties_a_list(cents: int) -> str:
    teller.waiting.pop().charge()
    tell_crm()
    return "ok"


def puts_a_lookup_in_its_place(cents: int) -> str:
    teller.step()
    teller.step = functools.partial(shared.get, "/")
    tell_crm()
    return "ok"


def puts_a_builtin_in_its_place(cents: int) -> str:
    teller.send("/charge")
    teller.send = len
    tell_crm()
    return "ok"


def an_inner_function_has_run_by_then(cents: int) -> str:
    send = teller.send

    def pay() -> None:
        send("/charge")

    pay()
    send = shared.get
    tell_crm()
    return "ok"


desk: Any = None


# A function that is chosen by the class of its argument.


class Card: ...


class Cash: ...


@functools.singledispatch
def pay_with(method: object) -> None:
    raise NotImplementedError


@pay_with.register
def _(method: Card) -> None:
    shared.post("/charge")


@pay_with.register
def _(method: Cash) -> None:
    shared.post("/declined").raise_for_status()


def by_the_class_of_its_argument(cents: int) -> str:
    pay_with(Card())
    tell_crm()
    return "ok"


class Counter:
    @functools.singledispatchmethod
    def take(self, method: object) -> None:
        raise NotImplementedError

    @take.register
    def _(self, method: Card) -> None:
        shared.post("/charge")

    @take.register
    def _(self, method: Cash) -> None:
        shared.post("/declined").raise_for_status()


counter = Counter()


def a_method_by_the_class_of_its_argument(cents: int) -> str:
    counter.take(Card())
    tell_crm()
    return "ok"


# A function that is looked up, or made, where it is handed on.

BY_NAME: dict[str, Callable[..., None]] = {"pay": pay_in, "note": note}


def step_for(name: str) -> Callable[..., None]:
    return BY_NAME[name]


def map_what_a_table_gives(cents: int) -> str:
    list(map(BY_NAME.get("pay"), [cents]))  # type: ignore[arg-type]
    tell_crm()
    return "ok"


def map_what_a_helper_gives(cents: int) -> str:
    list(map(step_for("pay"), [cents]))
    tell_crm()
    return "ok"


def map_a_method_by_its_name(cents: int) -> str:
    list(map(getattr(shared, "post"), ["/charge"]))  # noqa: B009
    tell_crm()
    return "ok"


def map_a_methodcaller(cents: int) -> str:
    list(map(operator.methodcaller("handle", cents), [Pays()]))
    tell_crm()
    return "ok"


def map_a_partial_of_what_a_table_gives(cents: int) -> str:
    list(map(functools.partial(BY_NAME.get("pay")), [cents]))  # type: ignore[arg-type]
    tell_crm()
    return "ok"


def run_all(cents: int) -> None:
    pay = functools.partial(step_for("pay"))
    list(map(pay, [cents]))


def map_a_partial_in_a_helper(cents: int) -> str:
    run_all(cents)
    tell_crm()
    return "ok"


class Rings:
    def __call__(self, cents: int) -> None:
        shared.post("/charge")


def map_an_object_that_is_made(cents: int) -> str:
    list(map(Rings(), [cents]))
    tell_crm()
    return "ok"


def filter_with_what_a_table_gives(cents: int) -> str:
    list(filter(BY_NAME.get("pay"), [cents]))
    tell_crm()
    return "ok"


def take_while_what_a_table_gives(cents: int) -> str:
    list(itertools.takewhile(BY_NAME.get("pay"), [cents]))  # type: ignore[arg-type]
    tell_crm()
    return "ok"


def sorted_by_what_a_table_gives(cents: int) -> str:
    sorted([cents], key=BY_NAME.get("pay"))  # type: ignore[arg-type,type-var]
    tell_crm()
    return "ok"


# What fills in a field that is not given.


def new_id() -> str:
    return str(shared.post("/charge").json()["id"])


@dataclasses.dataclass
class NumberedOrder:
    number: str = dataclasses.field(default_factory=new_id)


class NumberedBill(BaseModel):
    number: str = Field(default_factory=new_id)


def in_the_default_of_a_dataclass(cents: int) -> str:
    log.info("%s", NumberedOrder().number)
    tell_crm()
    return "ok"


def in_the_default_of_a_model(cents: int) -> str:
    log.info("%s", NumberedBill().number)
    tell_crm()
    return "ok"


# A generator that began before the call.


def payments() -> Generator[None, None, None]:
    while True:
        yield
        shared.post("/charge")


async def payments_async() -> AsyncGenerator[None, None]:
    yield
    post("/charge")
    yield


def begun() -> Generator[None, None, None]:
    going = payments()
    next(going)
    return going


going: Any = None
going_async: Any = None


def the_next_of_a_generator(cents: int) -> str:
    next(going)
    tell_crm()
    return "ok"


def sends_to_a_generator(cents: int) -> str:
    going.send(None)
    tell_crm()
    return "ok"


def goes_on_with_a_generator(cents: int) -> str:
    for _ in itertools.islice(going, 1):
        log.info("charged")
    tell_crm()
    return "ok"


async def goes_on_with_an_async_generator(cents: int) -> str:
    async for _ in going_async:
        log.info("charged")
    tell_crm()
    return "ok"


# An object of your own that a class or a module holds.


class Statement:
    @property
    def total(self) -> int:
        shared.post("/charge")
        return 1


class Counters:
    first: Any = None
    statement: Any = None


settings: Any = types.ModuleType("settings")


class PaysOnce:
    """Puts a harmless one in its place."""

    def __init__(self, holder: Any) -> None:
        self.holder = holder

    def handle(self, cents: int) -> None:
        shared.post("/charge")
        self.holder.first = Notes()


def an_object_that_a_class_holds(cents: int) -> str:
    Counters.first = PaysOnce(Counters)
    Counters.first.handle(cents)
    tell_crm()
    return "ok"


def an_object_that_a_module_holds(cents: int) -> str:
    settings.first = PaysOnce(settings)
    settings.first.handle(cents)
    tell_crm()
    return "ok"


def the_property_of_what_a_class_holds(cents: int) -> str:
    log.info("%d", Counters.statement.total)
    tell_crm()
    return "ok"


def asks_what_is_in_what_a_module_holds(cents: int) -> str:
    log.info("%s", "tea" in settings.charges)
    tell_crm()
    return "ok"


def prints_to_what_a_module_holds(cents: int) -> str:
    settings.first = Texts()
    print("paid", end="", file=settings.first)
    tell_crm()
    return "ok"


def a_step_that_a_module_replaces(cents: int) -> str:
    settings.step(cents)
    tell_crm()
    return "ok"


def pay_and_note(cents: int) -> None:
    shared.post("/charge")
    settings.step = note


# A database: only a plain SELECT that is written in the call is a look.

books = sqlite3.connect(":memory:", check_same_thread=False)
books.execute("CREATE TABLE customer (id INTEGER, name TEXT)")
books.execute("INSERT INTO customer VALUES (1, 'bob')")
books.create_function("pay_in", 0, lambda: str(pay_in()))


def writes_to_a_database(cents: int) -> str:
    books.execute("INSERT INTO customer VALUES (2, 'eve')")
    tell_crm()
    return "ok"


def takes_out_of_a_database(cents: int) -> str:
    books.execute("DELETE FROM customer WHERE id = 7 RETURNING id").fetchall()
    tell_crm()
    return "ok"


def a_select_that_calls_a_function(cents: int) -> str:
    books.execute("SELECT pay_in () FROM customer WHERE id = 1").fetchone()
    tell_crm()
    return "ok"


def a_statement_that_is_no_text_here(cents: int) -> str:
    statement = "INSERT INTO customer VALUES (3, 'joe')"
    books.execute(statement)
    tell_crm()
    return "ok"


# ---- What writes to a file that may lead to another program, or into somebody's list


printer = open(os.devnull, "w")  # noqa: SIM115  # a pipe to another program is one of these too
books_of_rows = csv.writer(printer)
books_of_names = csv.DictWriter(printer, ["cents"])
to_send: list[str] = []
to_send_next: collections.deque[str] = collections.deque()


class Till:
    def __init__(this) -> None:
        this.rows = csv.writer(printer)
        this.waiting = ["the first"]

    def book(this, cents: str) -> None:
        this.rows.writerow([cents])

    def queue(this, cents: str) -> None:
        this.waiting.append(cents)


till = Till()


def prints_a_label(cents: int) -> str:
    print("LABEL", cents, file=printer)
    tell_crm()
    return "ok"


def prints_with_options(cents: int) -> str:
    options: dict[str, Any] = {"file": printer}
    print("LABEL", **options)
    tell_crm()
    return "ok"


def prints_with_a_partial(cents: int) -> str:
    functools.partial(print, file=printer)("LABEL")
    tell_crm()
    return "ok"


def prints_what_goes_elsewhere(cents: int) -> str:
    with contextlib.redirect_stdout(printer):
        print("LABEL")
    tell_crm()
    return "ok"


def dumps_to_a_file(cents: int) -> str:
    json.dump({"pay": cents}, printer)
    tell_crm()
    return "ok"


def dumps_to_a_named_file(cents: int) -> str:
    json.dump({"pay": cents}, fp=printer)
    tell_crm()
    return "ok"


def writes_a_row(cents: int) -> str:
    csv.writer(printer).writerow([cents])
    tell_crm()
    return "ok"


def writes_a_row_later(cents: int) -> str:
    rows = csv.writer(printer)
    rows.writerow([cents])
    tell_crm()
    return "ok"


def writes_a_row_with_names(cents: int) -> str:
    csv.DictWriter(printer, ["cents"]).writerow({"cents": cents})
    tell_crm()
    return "ok"


def writes_to_the_books(cents: int) -> str:
    books_of_rows.writerow([cents])
    tell_crm()
    return "ok"


def writes_names_to_the_books(cents: int) -> str:
    books_of_names.writerows([{"cents": cents}])
    tell_crm()
    return "ok"


def writes_with_an_object(cents: int) -> str:
    till.book(str(cents))
    tell_crm()
    return "ok"


def leaves_a_job(cents: int) -> str:
    to_send.append(str(cents))
    tell_crm()
    return "ok"


def leaves_a_job_under_another_name(cents: int) -> str:
    jobs = to_send
    jobs.extend([str(cents)])
    tell_crm()
    return "ok"


def leaves_a_job_with_a_plus(cents: int) -> str:
    till.waiting += [str(cents)]
    tell_crm()
    return "ok"


def leaves_a_job_next(cents: int) -> str:
    to_send_next.appendleft(str(cents))
    tell_crm()
    return "ok"


def leaves_a_job_for_each(cents: int) -> str:
    list(map(to_send.append, [str(cents)]))
    tell_crm()
    return "ok"


def leaves_a_job_with_an_object(cents: int) -> str:
    till.queue(str(cents))
    tell_crm()
    return "ok"


def the_jobs() -> list[str]:
    return to_send


def leaves_a_job_in_a_list_it_was_given(cents: int) -> str:
    the_jobs().append(str(cents))
    tell_crm()
    return "ok"


COMPOUND = [
    (two_closures_of_one_function, 1),
    (through_a_client_that_sends_again, 1),
    (charge_then_note, 1),
    (charge_then_no_connection, 1),
    (charge_then_mail, 1),
    (charge_then_note_async, 1),
    (charge_then_look, 1),
    (in_a_loop, 1),
    (in_a_comprehension, 1),
    (in_a_while, 1),
    (through_map, 1),
    (through_map_and_a_lambda, 1),
    (through_reduce, 1),
    (in_threads, 1),
    (through_a_helper, 1),
    (the_answer_of_a_helper, 1),
    (a_helper_with_an_early_return, 1),
    (at_once, 1),
    (beside_a_task, 1),
    (in_a_list_of_tasks, 1),
    (in_the_handler, 1),
    (in_the_finally, 1),
    (a_finally_after_a_return, 1),
    (another_one_in_the_handler, 1),
    (on_the_way_in, 1),
    (on_the_way_out, 1),
    (in_a_property, 1),
    (in_an_item, 1),
    (by_going_over_it, 1),
    (by_asking_what_is_in_it, 1),
    (by_its_length, 1),
    (by_filling_it, 1),
    (by_setting_a_property, 1),
    (writes_a_file_first, 0),
    (its_own_404_for_a_payment, 1),
    (its_own_404_in_a_helper, 1),
    (by_hand, 1),
    (handed_to_a_loop, 1),
    (steps_in_a_loop, 1),
    (steps_of_the_module, 1),
    (steps_of_a_table, 1),
    (handlers_in_a_loop, 1),
    (entered_in_a_loop, 1),
    (one_name_for_two_steps, 1),
    (a_name_that_an_inner_function_changes, 1),
    (a_global_that_a_helper_changes, 1),
    (a_state_that_is_replaced, 1),
    (a_callable_object_in_a_thread, 1),
    (a_partial_in_a_thread, 1),
    (a_callable_object_in_map, 1),
    (in_a_thread_of_its_own, 1),
    (an_object_that_is_awaited, 1),
    (an_object_that_is_made_and_awaited, 1),
    (goes_over_what_it_makes, 1),
    (the_property_of_what_it_makes, 1),
    (a_method_named_text, 1),
    (a_method_named_read, 1),
    (a_method_named_title, 1),
    (an_object_in_a_table, 1),
    (handed_to_print, 2),
    (a_method_of_a_model, 1),
    (both_behind_its_own_error, 1),
    (in_the_else_of_a_try, 1),
    (in_the_finally_after_a_handler, 1),
    (its_own_404_beside_a_number, 1),
    (a_function_from_a_list, 1),
    (starts_a_program, 0),
    (the_error_of_an_earlier_lookup, 1),
    (its_own_error_that_charges, 1),
    (enters_what_a_table_holds, 1),
    (a_hook_of_the_client, 1),
    (a_lookup_made_of_the_answer, 1),
    (in_a_branch_that_ran, 1),
    (in_the_test_of_an_if, 1),
    (in_the_test_of_an_expression, 1),
    (in_a_case, 1),
    (in_the_subject_of_a_match, 1),
    (in_a_with_that_is_over, 1),
    (in_a_try_that_is_over, 1),
    (in_a_handler_that_is_over, 1),
    (in_a_finally_that_is_over, 1),
    (in_what_a_loop_goes_over, 1),
    (in_a_default, 1),
    (in_the_body_of_a_class, 1),
    (in_a_decorator, 1),
    (in_one_statement_with_the_404, 1),
    (in_the_error_itself, 1),
    (before_an_error_that_is_raised_again, 1),
    (in_a_lambda_that_ran_twice, 1),
    (in_a_function_that_ran_twice, 1),
    (in_a_partial, 1),
    (in_a_request_by_its_name, 1),
    (in_code_that_is_text, 1),
    (in_a_function_without_a_source, 1),
    (runs_a_command, 0),
    (leaves_a_program_running, 0),
    (makes_a_folder, 0),
    (sends_data_with_urllib, 0),
    (in_an_object_that_is_made, 1),
    (in_a_cached_property, 1),
    (in_a_model_that_is_checked, 1),
    (through_a_library_that_calls_back, 1),
    (in_a_function_that_is_replaced, 1),
    (in_a_partial_that_is_replaced, 1),
    (in_an_object_that_is_replaced, 1),
    (awaits_what_the_module_holds, 1),
    (enters_what_the_module_holds, 1),
    (goes_over_what_the_module_holds, 1),
    (lists_what_the_module_holds, 1),
    (fills_what_the_module_holds, 1),
    (hands_on_what_the_module_holds, 1),
    (sorts_by_what_the_module_holds, 1),
    (sends_with_what_the_module_holds, 1),
    (streams_with_what_the_module_holds, 1),
    (reads_with_what_the_module_holds, 1),
    (reads_with_what_a_list_holds, 1),
    (reads_with_what_it_put_in_a_list, 1),
    (reads_with_what_a_dict_was_made_of, 1),
    (reads_with_one_of_two, 1),
    (reads_with_a_list_of_two_lives, 1),
    (lets_go_of_what_it_used, 1),
    (puts_a_word_in_its_place, 1),
    (lets_go_of_what_a_variable_held, 1),
    (puts_a_word_where_a_variable_came_from, 1),
    (lets_go_of_what_it_awaited, 1),
    (lets_go_of_a_global, 1),
    (empties_a_list, 1),
    (puts_a_lookup_in_its_place, 1),
    (puts_a_builtin_in_its_place, 1),
    (an_inner_function_has_run_by_then, 1),
    (by_the_class_of_its_argument, 1),
    (a_method_by_the_class_of_its_argument, 1),
    (map_what_a_table_gives, 1),
    (map_what_a_helper_gives, 1),
    (map_a_method_by_its_name, 1),
    (map_a_methodcaller, 1),
    (map_a_partial_of_what_a_table_gives, 1),
    (map_a_partial_in_a_helper, 1),
    (map_an_object_that_is_made, 1),
    (filter_with_what_a_table_gives, 1),
    (take_while_what_a_table_gives, 1),
    (sorted_by_what_a_table_gives, 1),
    (in_the_default_of_a_dataclass, 1),
    (in_the_default_of_a_model, 1),
    (the_next_of_a_generator, 1),
    (sends_to_a_generator, 1),
    (goes_on_with_a_generator, 1),
    (goes_on_with_an_async_generator, 1),
    (an_object_that_a_class_holds, 1),
    (an_object_that_a_module_holds, 1),
    (the_property_of_what_a_class_holds, 1),
    (asks_what_is_in_what_a_module_holds, 1),
    (prints_to_what_a_module_holds, 2),
    (a_step_that_a_module_replaces, 1),
    (writes_to_a_database, 0),
    (takes_out_of_a_database, 0),
    (a_select_that_calls_a_function, 1),
    (a_statement_that_is_no_text_here, 0),
]


@pytest.fixture
def no_crash(caplog: pytest.LogCaptureFixture) -> Iterator[None]:
    """An error in the rule itself holds a tool back too, and would hide here."""
    caplog.set_level(logging.DEBUG, "meshloop.tools")
    yield
    assert "cannot tell what a tool did" not in caplog.text


@pytest.mark.proof(ONLY_STEP)
@pytest.mark.usefixtures("no_crash")
@pytest.mark.parametrize(("function", "done"), COMPOUND)
@pytest.mark.asyncio
async def test_a_refusal_after_another_step_of_the_call_is_no_proof(
    function: Callable[..., Any], done: int
) -> None:
    result = await outcome(function)
    assert len(bank.done) == done  # what a repeated call would do again
    assert result.error is not None and result.unknown
    assert "do not repeat it until someone has checked" in result.output


WROTE = [
    prints_a_label,
    prints_with_options,
    prints_with_a_partial,
    prints_what_goes_elsewhere,
    dumps_to_a_file,
    dumps_to_a_named_file,
    writes_a_row,
    writes_a_row_later,
    writes_a_row_with_names,
    writes_to_the_books,
    writes_names_to_the_books,
    writes_with_an_object,
    leaves_a_job,
    leaves_a_job_under_another_name,
    leaves_a_job_with_a_plus,
    leaves_a_job_next,
    leaves_a_job_for_each,
    leaves_a_job_with_an_object,
    leaves_a_job_in_a_list_it_was_given,
]


@pytest.mark.proof(WRITES_ACT)
@pytest.mark.usefixtures("no_crash")
@pytest.mark.parametrize("function", WROTE)
@pytest.mark.asyncio
async def test_a_refusal_after_the_call_wrote_to_a_file_or_a_list_is_no_proof(
    function: Callable[..., Any],
) -> None:
    result = await outcome(function)
    assert result.error is not None and result.unknown
    assert "do not repeat it until someone has checked" in result.output


# ---- Tools of which one step only can have acted ------------------------------------------------


def one_request(cents: int) -> str:
    with httpx.Client(transport=transport) as client:
        answer = client.post(f"{SHOP}/declined", json={"cents": cents})
        answer.raise_for_status()
        return str(answer.json()["id"])


async def one_request_async(cents: int) -> str:
    async with aconnect() as client:
        response = await client.post("/declined", json={"cents": cents})
        response.raise_for_status()
    return "ok"


def on_one_line(cents: int) -> str:
    return str(connect().post("/declined").raise_for_status().json()["id"])


def with_a_cached_client(cents: int) -> str:
    cached().post("/declined").raise_for_status()
    return "ok"


def no_connection(cents: int) -> str:
    log.info("charging %d", cents)
    key = str(cents).strip()
    with connect() as client:
        client.post("/down", headers={"Idempotency-Key": key})
    return "ok"


def with_urllib(cents: int) -> str:
    request = urllib.request.Request("http://127.0.0.1:1/", data=str(cents).encode())
    with urllib.request.urlopen(request, timeout=TIMEOUT_S) as answer:
        return str(answer.read())


def with_smtplib(cents: int) -> str:
    message = EmailMessage()
    message["Subject"] = "Receipt"
    message.set_content(f"You paid {cents}")
    with smtplib.SMTP("127.0.0.1", 1) as server:
        server.starttls()
        server.login("shop", "password")
        server.send_message(message)
    return "ok"


def looks_first(cents: int) -> str:
    customer = shared.get("/customer")
    customer.raise_for_status()
    payload = {"customer": customer.json()["id"]}
    payload.update(cents=str(cents))
    if cents > 50:
        payload["note"] = "large"
    declined = shared.post("/declined", json=payload)
    declined.raise_for_status()
    return "ok"


def a_lookup_that_finds_nothing(cents: int) -> str:
    customer = shared.get("/crm").raise_for_status().json()
    shared.post("/charge", json=customer)
    return "ok"


def the_first_of_two(cents: int) -> str:
    shared.post("/declined").raise_for_status()
    shared.post("/charge").raise_for_status()
    return "ok"


def its_own_error(cents: int) -> str:
    try:
        answer = shared.post("/declined")
        answer.raise_for_status()
    except httpx.HTTPStatusError as declined:
        log.warning("declined")
        raise PaymentError("the card was declined") from declined
    return "ok"


def raised_again(cents: int) -> str:
    try:
        shared.post("/declined").raise_for_status()
    except httpx.HTTPError as error:
        log.exception("declined")
        raise error
    finally:
        log.info("done")
    return "ok"


def reads_the_status(cents: int) -> str:
    answer = shared.post("/declined")
    if answer.status_code >= 400:
        raise httpx.HTTPStatusError("no", request=answer.request, response=answer)
    return "ok"


def in_two_helpers(cents: int) -> str:
    return pay_through(shared, "/declined")


def pay_through(client: httpx.Client, path: str) -> str:
    answer = client.post(path)
    answer.raise_for_status()
    return "ok"


def its_own_check_in_a_helper(cents: int) -> str:
    return charge_a_known_customer(None)


def charge_a_known_customer(customer: str | None) -> str:
    if customer is None:
        raise NotFound("no such customer")
    return shared.post("/charge").text


async def in_a_thread(cents: int) -> str:
    return await asyncio.to_thread(pay_through, shared, "/declined")


async def in_a_thread_with_a_lambda(cents: int) -> str:
    return await asyncio.to_thread(lambda: pay_through(shared, "/declined"))


async def in_time(cents: int) -> str:
    async with aconnect() as client:
        answer = await asyncio.wait_for(client.post("/declined"), TIMEOUT_S)
        answer.raise_for_status()
    return "ok"


@contextlib.asynccontextmanager
async def session() -> AsyncIterator[httpx.AsyncClient]:
    async with aconnect() as client:
        yield client


async def in_its_own_session(cents: int) -> str:
    async with session() as client:
        (await client.post("/declined")).raise_for_status()
    return "ok"


lock = threading.Lock()


def under_a_lock(cents: int) -> str:
    with lock:
        shared.post("/declined").raise_for_status()
    return "ok"


def reads_a_file_first(cents: int) -> str:
    text = Path(__file__).read_text()
    with open(__file__) as file:
        text += file.read()
    lines = [line.strip() for line in text.splitlines()]
    lines.append("end")
    shared.post("/declined", json=lines[:1]).raise_for_status()
    return "ok"


class Shop:
    def __init__(self, client: httpx.Client) -> None:
        self.client = client

    def charge(self, cents: int) -> str:
        answer = self.client.post("/declined", json={"cents": cents})
        return self.read(answer)

    def read(self, answer: httpx.Response) -> str:
        answer.raise_for_status()
        return answer.text


shop = Shop(shared)


def with_a_client_of_its_own(cents: int) -> str:
    return shop.charge(cents)


HOW = {"card": lambda: shared.post("/declined").raise_for_status().text}


def with_a_lambda_from_a_table(cents: int) -> str:
    return HOW["card"]()


@dataclasses.dataclass(frozen=True)
class Payment:
    cents: int


class Payee(NamedTuple):
    name: str


class Order(BaseModel):
    payment: int
    payee: str


def makes_objects_first(cents: int) -> str:
    payment, payee = Payment(cents), Payee("bob")
    order = Order(payment=payment.cents, payee=payee.name)
    shared.post("/declined", json=order.model_dump()).raise_for_status()
    return "ok"


class Basket:
    def __init__(self) -> None:
        self.names = ("tea", "rice")

    def __iter__(self) -> Iterator[str]:
        return iter(self.names)

    def __len__(self) -> int:
        return len(self.names)

    def __contains__(self, name: object) -> bool:
        return name in self.names


def uses_objects_of_its_own(cents: int) -> str:
    basket, payment = Basket(), Payment(cents)
    names = [name for name in basket]
    if payment == Payment(0) or "tea" not in basket or not len(basket):
        return "nothing to pay"
    shared.post("/declined", json=names).raise_for_status()
    return "ok"


def in_one_of_two_branches(cents: int) -> str:
    if cents > 5:
        log.info("by card")
        answer = shared.post("/declined")
    else:
        answer = shared.post("/crm")
    answer.raise_for_status()
    return "ok"


def one_name_for_two_answers(cents: int) -> str:
    answer = shared.get("/customer")
    answer.raise_for_status()
    answer = shared.post("/declined", json=answer.json())
    answer.raise_for_status()
    return "ok"


def sign(body: bytes) -> str:
    return hashlib.sha256(body).hexdigest()


def builds_its_request(cents: int) -> str:
    lines = [Order(payment=1, payee=name) for name in ("bob", "eve")]
    body = json.dumps({"lines": [line.model_dump() for line in lines]}).encode()
    headers = {"Idempotency-Key": str(uuid.uuid4()), "Signature": sign(body)}
    shared.post("/declined", content=body, headers=headers).raise_for_status()
    return "ok"


late: httpx.Client | None = None


def made_late() -> httpx.Client:
    global late
    if late is None:
        late = connect()
    return late


def with_a_client_made_late(cents: int) -> str:
    made_late().post("/declined").raise_for_status()
    return "ok"


def ask(method: str, path: str) -> Any:
    answer = shared.request(method, path)
    answer.raise_for_status()
    return answer.json()


def through_one_function_for_all(cents: int) -> str:
    customer = ask("GET", "/customer")
    log.info("%s", customer["id"])
    return str(ask("POST", "/declined"))


def refused_by_the_class_of_its_argument(cents: int) -> str:
    pay_with(Cash())
    return "ok"


def a_method_refused_by_the_class_of_its_argument(cents: int) -> str:
    counter.take(Cash())
    return "ok"


def by_name(row: dict[str, str]) -> str:
    return row["name"]


def by_field(name: str) -> Callable[[dict[str, str]], str]:
    return lambda row: row[name]


class ByName:
    def __call__(self, row: dict[str, str]) -> str:
        return row["name"]


def rounded(numbers: list[float]) -> list[float]:
    short = functools.partial(round, ndigits=2)
    return list(map(short, numbers))  # type: ignore[arg-type]


def sorts_first(cents: int) -> str:
    rows = [{"name": " eve"}, {"name": "bob "}]
    rows.sort(key=operator.itemgetter("name"))
    in_order = sorted(sorted(rows, key=by_name), key=by_field("name"))
    names = map(operator.methodcaller("strip"), map(ByName(), in_order))
    longest = max(rounded([1.234]), default=min([1.0]))
    shared.post("/declined", json=[*names, longest]).raise_for_status()
    return "ok"


@dataclasses.dataclass
class Draft:
    number: str = dataclasses.field(default_factory=lambda: str(uuid.uuid4()))
    lines: list[str] = dataclasses.field(default_factory=list)


class Letter(BaseModel):
    number: uuid.UUID = Field(default_factory=uuid.uuid4)
    lines: list[str] = Field(default_factory=list)


def fills_in_harmless_defaults(cents: int) -> str:
    draft, letter = Draft(), Letter()
    shared.post("/declined", json=[draft.number, str(letter.number)]).raise_for_status()
    return "ok"


def numbers() -> Generator[int, None, None]:
    number = 0
    while True:
        number += 1
        yield number


numbered = numbers()


class Currency(enum.Enum):
    INR = "inr"

    def code(self) -> str:
        return self.value.upper()


def takes_a_number_and_a_currency(cents: int) -> str:
    body = {"number": next(numbered), "currency": Currency.INR.code()}
    shared.post("/declined", json=body).raise_for_status()
    return "ok"


def name_of(connection: sqlite3.Connection, who: int) -> str:
    row = connection.execute("SELECT name FROM customer WHERE id = ?", (who,)).fetchone()
    return str(row[0])


def reads_a_database_first(cents: int) -> str:
    name = name_of(books, 1)
    ids = [row[0] for row in books.execute("select id\n from customer;")]
    shared.post("/declined", json=[name, *ids]).raise_for_status()
    return "ok"


def says_so_on_the_screen(cents: int) -> str:
    print("paying", cents)
    print("paying", cents, file=sys.stderr, flush=True)
    shared.post("/declined").raise_for_status()
    return "ok"


def writes_a_table_in_memory(cents: int) -> str:
    text = io.StringIO()
    rows = csv.writer(text)
    rows.writerow(["cents", cents])
    names = csv.DictWriter(text, ["cents"])
    names.writeheader()
    json.dump({"cents": cents}, text)
    print("end", file=text)
    with contextlib.redirect_stdout(io.StringIO()) as said:
        print("paying")
    shared.post("/declined", content=text.getvalue() + said.getvalue()).raise_for_status()
    return "ok"


def the_lines(cents: int) -> list[str]:
    lines = ["one cent"]
    for number in range(2):
        lines.append(f"{number} of {cents}")
    return lines


def add_the_total(lines: list[str]) -> None:
    lines.append("total")


@dataclasses.dataclass
class Trolley:
    lines: list[str] = dataclasses.field(default_factory=list)

    def put(self, line: str) -> None:
        self.lines.append(line)


def fills_lists_of_its_own(cents: int) -> str:
    lines = the_lines(cents)
    lines.append("total")
    add_the_total(lines)
    thanks = ["thank you"]
    thanks += ["and good night"]
    trolley = Trolley()
    trolley.put("tea")
    trolley.lines.append("milk")
    waiting = collections.deque(lines)
    waiting.appendleft("first")

    def note(line: str) -> None:
        lines.append(line)

    note("last")
    shared.post("/declined", json=[*waiting, *thanks, *trolley.lines]).raise_for_status()
    return "ok"


def reads_page_after_page(cents: int) -> str:
    found = []
    for page in range(2):
        found += shared.get("/customers", params={"page": page}).json()["id"]
    shared.post("/declined", json=found).raise_for_status()
    return "ok"


prices_seen: dict[str, int] = {}


def keeps_what_it_saw(cents: int) -> str:
    prices_seen["tea"] = cents
    shared.post("/declined").raise_for_status()
    return "ok"


ORDINARY = [
    refused_by_the_class_of_its_argument,
    a_method_refused_by_the_class_of_its_argument,
    sorts_first,
    fills_in_harmless_defaults,
    takes_a_number_and_a_currency,
    reads_a_database_first,
    in_one_of_two_branches,
    one_name_for_two_answers,
    builds_its_request,
    with_a_client_made_late,
    through_one_function_for_all,
    uses_objects_of_its_own,
    makes_objects_first,
    one_request,
    one_request_async,
    on_one_line,
    with_a_cached_client,
    no_connection,
    with_urllib,
    with_smtplib,
    looks_first,
    a_lookup_that_finds_nothing,
    the_first_of_two,
    its_own_error,
    raised_again,
    reads_the_status,
    in_two_helpers,
    its_own_check_in_a_helper,
    in_a_thread,
    in_a_thread_with_a_lambda,
    in_time,
    in_its_own_session,
    under_a_lock,
    reads_a_file_first,
    with_a_client_of_its_own,
    with_a_lambda_from_a_table,
]


@pytest.mark.proof(ONLY_STEP)
@pytest.mark.usefixtures("no_crash")
@pytest.mark.parametrize("function", ORDINARY)
@pytest.mark.asyncio
async def test_a_tool_with_one_step_that_acts_keeps_its_ordinary_error(
    function: Callable[..., Any],
) -> None:
    made = FunctionTool(function, name="pay", side_effect=True, description="Pay.")
    result = await outcome(made)
    assert not bank.done
    assert result.error == "exception" and not result.unknown
    assert "do not repeat" not in result.output


WROTE_TO_NOBODY = [
    says_so_on_the_screen,
    writes_a_table_in_memory,
    fills_lists_of_its_own,
    reads_page_after_page,
    keeps_what_it_saw,
]


@pytest.mark.proof(WRITES_ACT)
@pytest.mark.usefixtures("no_crash")
@pytest.mark.parametrize("function", WROTE_TO_NOBODY)
@pytest.mark.asyncio
async def test_writing_to_the_screen_to_memory_or_to_a_list_of_its_own_is_no_act(
    function: Callable[..., Any],
) -> None:
    result = await outcome(function)
    assert result.error == "exception" and not result.unknown
    assert "do not repeat" not in result.output


# ---- Nothing was done, and a person is asked all the same ------------------------------------------


def its_own_404(cents: int) -> str:
    code = shared.post("/crm").status_code
    if code == 404:
        raise NotFound("no such customer")
    return "ok"


def tries_twice(cents: int) -> str:
    for _ in range(2):
        answer = shared.post("/declined")
        if answer.is_success:
            return "ok"
    answer.raise_for_status()
    return "ok"


def looks_up_with_a_post(cents: int) -> str:
    shared.post("/search")
    bank.done.clear()  # it changed nothing, which no rule of HTTP says
    shared.post("/declined").raise_for_status()
    return "ok"


@pytest.mark.parametrize("function", [its_own_404, tries_twice, looks_up_with_a_post])
@pytest.mark.asyncio
async def test_what_the_rule_cannot_tell_is_held_back(function: Callable[..., Any]) -> None:
    """The price of a short rule. Each of these can say ``NothingDone``, or have a ``verify=``."""
    result = await outcome(function)
    assert not bank.done and result.unknown


# ---- What nobody can look into ------------------------------------------------------------------


def a_module(name: str, source: str) -> dict[str, Any]:
    """Code that belongs to another package, or whose source no file holds."""
    space: dict[str, Any] = {"__name__": name, "shared": shared}
    exec(compile(source, f"/usr/lib/python3/site-packages/{name}.py", "exec"), space)
    return space


CALLS_IT = """
def calls(function):
    return function()

def calls_until_it_gives_up(function):
    for _ in range(3):
        try:
            return function()
        except Exception as exc:
            error = exc
    raise error
"""


@pytest.mark.proof(ONLY_STEP)
@pytest.mark.parametrize("package", ["tenacity", "some_library"])
@pytest.mark.parametrize("name", ["calls", "calls_until_it_gives_up"])
@pytest.mark.asyncio
async def test_a_library_that_runs_a_function_of_the_tool_may_have_run_it_before(
    package: str, name: str
) -> None:
    run = a_module(package, CALLS_IT)[name]

    def pay(cents: int) -> str:
        return str(run(lambda: post("/declined")))

    assert (await outcome(pay)).unknown


@pytest.mark.proof(ONLY_STEP)
@pytest.mark.asyncio
async def test_a_tool_whose_source_cannot_be_read_proves_nothing() -> None:
    space: dict[str, Any] = {"__name__": "generated", "shared": shared}
    source = """
def pay(cents: int) -> str:
    shared.post("/charge")
    shared.post("/crm").raise_for_status()
"""
    exec(compile(source, "<generated>", "exec"), space)
    assert (await outcome(space["pay"])).unknown
    assert bank.done == ["/charge"]


class Till(Tool):
    """A tool written as a class."""

    def __init__(self, *paths: str) -> None:
        super().__init__(
            name="pay",
            description="Pay.",
            parameters={"type": "object", "properties": {"cents": {"type": "integer"}}},
            side_effect=True,
        )
        self._paths = paths

    async def invoke(self, args: dict[str, Any], ctx: ToolContext) -> str:
        first, *others = self._paths
        async with aconnect() as client:
            (await client.post(first)).raise_for_status()
            if others:
                (await client.post(others[0])).raise_for_status()
        return "ok"


@pytest.mark.parametrize(
    ("paths", "unknown"), [(["/declined"], False), (["/charge", "/crm"], True)]
)
@pytest.mark.asyncio
async def test_a_tool_written_as_a_class_is_looked_at_too(paths: list[str], unknown: bool) -> None:
    assert (await outcome(Till(*paths))).unknown is unknown


# ---- What a run makes of it ---------------------------------------------------------------------


async def pay_twice_if_allowed(made: Tool) -> tuple[RunResult, FakeLLM]:
    """A run whose model asks for the same payment again when it reads an error."""
    pay = calls(call(made.name, {"cents": 100}))
    llm = FakeLLM(pay, pay, reply("done"))
    async with asyncio.timeout(TIMEOUT_S):
        return await Agent("fake", provider=llm, tools=[made]).arun("Pay 100, once."), llm


@pytest.mark.proof(ONLY_STEP)
@pytest.mark.parametrize(
    "function", [charge_then_note, charge_then_mail, charge_then_note_async, at_once]
)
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
async def test_a_check_settles_a_charge_that_a_later_step_hid() -> None:
    """``verify=`` is the way out: the run goes on by itself, with one charge."""

    def find_charge(arguments: dict[str, Any], ctx: ToolContext) -> Verdict:
        return happened("charged, receipt c_1") if bank.done else still_unknown("no charge yet")

    made = FunctionTool(charge_then_note, side_effect=True, description="Pay.", verify=find_charge)
    llm = FakeLLM(calls(call(made.name, {"cents": 100})), reply("Paid."))
    async with asyncio.timeout(TIMEOUT_S):
        result = await Agent("fake", provider=llm, tools=[made]).arun("Pay 100, once.")
    assert result.answer == "Paid." and bank.done == ["/charge"]
    assert "charged, receipt c_1" in llm.requests[-1].messages[-1].content


@pytest.mark.asyncio
async def test_a_tool_that_knows_that_nothing_was_done_says_so() -> None:
    def pay(cents: int) -> str:
        for path in ("/declined", "/crm"):  # a second bank, when the first one refuses
            answer = shared.post(path)
        if answer.is_error:
            raise NothingDone("no bank took the card")
        return "ok"

    result = await outcome(pay)
    assert result.error is not None and not result.unknown


@pytest.mark.asyncio
async def test_the_log_and_the_model_read_that_another_step_may_have_acted(
    caplog: pytest.LogCaptureFixture,
) -> None:
    result = await outcome(charge_then_note)
    assert "another step of the same call may have happened" in result.output
    [record] = [each for each in caplog.records if each.name == "meshloop.tools"]
    said = record.getMessage()
    assert "another step of the same call may have acted" in said
    assert "NothingDone" in said and "verify=" in said


def test_a_helper_whose_source_changed_since_it_was_loaded_proves_nothing(tmp_path: Path) -> None:
    """A deploy may write a new file under a process that runs. The tool's own source was read
    when it was made; that of a function it calls is compared with what runs."""
    file = tmp_path / "deployed.py"
    file.write_text(DEPLOYED)
    space: dict[str, Any] = {"__name__": "deployed", "shared": shared}
    exec(compile(DEPLOYED, str(file), "exec"), space)
    made = FunctionTool(space["pay"], side_effect=True)
    file.write_text(DEPLOYED.replace('    shared.post("/charge")\n', "\n"))
    linecache.clearcache()
    assert asyncio.run(outcome(made)).unknown and bank.done == ["/charge"]


def test_the_source_of_a_tool_is_read_before_its_file_is_replaced(tmp_path: Path) -> None:
    """The tool keeps its ordinary error after a deploy: its source was read when it was made."""
    file = tmp_path / "replaced.py"
    source = 'def pay(cents: int) -> str:\n    shared.post("/declined").raise_for_status()\n'
    file.write_text(source)
    space: dict[str, Any] = {"__name__": "replaced", "shared": shared}
    exec(compile(source, str(file), "exec"), space)
    made = FunctionTool(space["pay"], side_effect=True, description="Pay.")
    file.write_text("# nothing is left\n")
    linecache.clearcache()
    result = asyncio.run(outcome(made))
    assert result.error == "exception" and not result.unknown


DEPLOYED = """
def both():
    shared.post("/charge")
    shared.post("/crm").raise_for_status()

def pay(cents: int) -> str:
    \"\"\"Pay.\"\"\"
    both()
    return "ok"
"""
