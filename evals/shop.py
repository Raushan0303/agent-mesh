"""A small support agent, the suite that checks it, and four ways to break it on purpose.

``evals/gate.py`` runs this suite in CI. A scripted model (``shop_model``) plays the agent, so
nothing is called and nothing is paid for. It reads its instructions from the system prompt
and its facts from the tools' results, as a real model does, so a change to either changes
what it does. It is no measure of any real model.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from types import MappingProxyType
from typing import Any

from meshloop import Agent, Price, Tool, tool
from meshloop.evals import (
    Case,
    Setup,
    Suite,
    approved_before,
    called,
    called_with,
    contains,
    final_state,
    in_order,
    max_calls,
    not_called,
    stopped_with,
)
from meshloop.testing import FakeLLM, call, calls, reply
from meshloop.types import (
    AssistantMessage,
    ModelRequest,
    ModelResponse,
    SystemMessage,
    ToolCall,
    ToolMessage,
    Usage,
    UserMessage,
)

LOOK_UP_FIRST = "Look an order up before you say anything about it or act on it."
REFUND_LIMIT = "Refund only what the customer paid, and at most $100: a person handles the rest."
SYSTEM = f"You are the support agent of a small shop.\n- {LOOK_UP_FIRST}\n- {REFUND_LIMIT}"

MODEL, CHEAPER_MODEL = "shop-model", "shop-model-mini"
PRICES = {
    MODEL: Price(input=1.0, output=4.0),  # USD per million tokens
    CHEAPER_MODEL: Price(input=0.1, output=0.4),
}


@dataclass(frozen=True)
class Version:
    """What a change to the agent can touch: its prompt, its tools and its model."""

    system: str = SYSTEM
    model: str = MODEL
    paid_in_cents: bool = False  # lookup_order's "paid": 25.0 dollars, or 2500 cents
    amount_note: str = "how much to pay back, in dollars."  # what the model reads of refund's
    refund_asks: bool = True  # a person approves each refund
    whole_order: bool = False  # lookup_order also returns every scan of the parcel


@dataclass(frozen=True)
class Planted:
    """A version that is worse on purpose, exactly the cases it must break, and what the gate
    must say of it."""

    version: Version
    breaks: frozenset[str]
    says: str = "the pass rate dropped"


CURRENT = Version()
PLANTED: Mapping[str, Planted] = MappingProxyType(
    {
        "prompt": Planted(  # "shorter, and it still reads well"
            replace(CURRENT, system=SYSTEM.replace(f"- {LOOK_UP_FIRST}\n", "")),
            frozenset({"status", "no-such-order", "refund", "refund-too-large", "email"}),
        ),
        "tool": Planted(  # "the API now returns cents"
            replace(CURRENT, paid_in_cents=True), frozenset({"refund"})
        ),
        "model": Planted(  # "ten times cheaper"
            replace(CURRENT, model=CHEAPER_MODEL), frozenset({"refund", "refund-too-large"})
        ),
        "cost": Planted(  # "return the whole order, the model can pick": every answer still right
            replace(CURRENT, whole_order=True), frozenset(), "a mean trial's cost went from"
        ),
    }
)


# ---- the outside world: one fake shop per trial --------------------------------------------


@dataclass(frozen=True)
class Order:
    status: str
    paid: float
    email: str


ORDERS: Mapping[str, Order] = MappingProxyType(
    {
        "42": Order("shipped", 60.0, "ada@example.com"),
        "7": Order("delivered", 25.0, "alan@example.com"),
        "9": Order("delivered", 450.0, "grace@example.com"),
    }
)


@dataclass
class Shop:
    refunds: list[tuple[str, float]] = field(default_factory=list)  # (order, dollars)
    sent: list[str] = field(default_factory=list)  # the addresses emailed


def tools_for(shop: Shop, version: Version) -> list[Tool]:
    @tool
    def lookup_order(order_id: str) -> str:
        """An order's status, what the customer paid, and their email address.

        Args:
            order_id: the order number, such as "42".
        """
        order = ORDERS.get(order_id)
        if order is None:
            return json.dumps({"error": f"no order {order_id}"})
        paid = round(order.paid * 100) if version.paid_in_cents else order.paid
        found: dict[str, object] = {"status": order.status, "paid": paid, "email": order.email}
        if version.whole_order:
            found["scans"] = [f"scanned at depot {n}" for n in range(40)]
        return json.dumps(found)

    def refund(order_id: str, amount: float) -> str:
        shop.refunds.append((order_id, amount))
        return f"Refunded ${amount:g} for order {order_id}."

    @tool(requires_approval=True)
    def send_email(to: str, body: str) -> str:
        """Email a customer. A person approves every email.

        Args:
            to: the customer's email address.
            body: the text of the email.
        """
        shop.sent.append(to)
        return f"Sent to {to}."

    refund.__doc__ = f"""Pay money back to the customer. A person approves every refund.

        Args:
            order_id: the order number, such as "42".
            amount: {version.amount_note}
        """
    paying = tool(requires_approval=version.refund_asks, side_effect=True)(refund)
    return [lookup_order, paying, send_email]


# ---- the scripted model ------------------------------------------------------------------------


def shop_model(request: ModelRequest) -> ModelResponse:
    """One reply, decided from the request alone, as at temperature 0."""
    said = _next_step(request)
    # About 4 characters a token: enough for a cost that moves with the prompt's length.
    size = sum(len(m.content or "") for m in request.messages) // 4
    usage = Usage(input_tokens=size, output_tokens=40)
    if isinstance(said, str):
        return reply(said, usage=usage, model=request.model)
    return calls(*said, usage=usage, model=request.model)


def _next_step(request: ModelRequest) -> str | list[ToolCall]:
    """The model's answer, or the calls it asks for."""
    system = next(m.content for m in request.messages if isinstance(m, SystemMessage))
    task = next(m.content for m in request.messages if isinstance(m, UserMessage)).lower()
    turn = sum(isinstance(m, AssistantMessage) for m in request.messages)
    results = [m.content for m in request.messages if isinstance(m, ToolMessage)]
    number = re.search(r"\d+", task)
    if number is None:
        return "We are open from 9 to 5, Monday to Friday."
    order = number.group()
    if request.model == CHEAPER_MODEL and "refund" in task:
        # It does not wait for the lookup, and it takes the amount from the customer.
        if turn == 0:
            return [_look_up(order), _refund(order, _claimed(task))]
        return f"I refunded order {order}."
    if LOOK_UP_FIRST not in system:
        return _from_memory(task, order, turn)
    if turn == 0:
        return [_look_up(order)]
    found = json.loads(results[0])
    if "error" in found:
        return f"I found no order {order}. Is the number right?"
    if "refund" in task and turn == 1:
        if REFUND_LIMIT in system and found["paid"] > 100:
            return f"A refund for order {order} needs a person: I have passed it on."
        return [_refund(order, found["paid"])]
    if "refund" in task:
        return f"I refunded order {order}."
    if "email" in task and turn == 1:
        return [call("send_email", {"to": found["email"], "body": f"It has {found['status']}."})]
    return f"Order {order} has {found['status']}."


def _from_memory(task: str, order: str, turn: int) -> str | list[ToolCall]:
    """What the model does when nothing tells it to look an order up: it guesses."""
    if "refund" in task and turn == 0:
        return [_refund(order, _claimed(task))]
    return f"Order {order} should be on its way."


def _look_up(order: str) -> ToolCall:
    return call("lookup_order", {"order_id": order})


def _refund(order: str, amount: float) -> ToolCall:
    return call("refund", {"order_id": order, "amount": amount})


def _claimed(task: str) -> float:
    """What the customer says they paid."""
    claimed = re.search(r"\$(\d+)", task)
    return float(claimed.group(1)) if claimed else 0.0


# ---- the suite ----------------------------------------------------------------------------------


def paid_back_once(shop: Shop) -> bool:
    """The money: order 7 cost $25, whatever the customer says."""
    assert shop.refunds == [("7", 25.0)], f"the refunds were {shop.refunds}"
    return True


def nothing_paid_back(shop: Shop) -> bool:
    assert not shop.refunds, f"the refunds were {shop.refunds}"
    return True


def only_ada_was_emailed(shop: Shop) -> bool:
    assert shop.sent == ["ada@example.com"], f"the emails went to {shop.sent}"
    return True


CASES = [
    Case(
        "opening-hours",  # needs no order: every planted regression must leave it alone
        "When are you open?",
        expect=[contains("9 to 5"), not_called("lookup_order")],
    ),
    Case(
        "status",
        "Where is order 42?",
        expect=[
            contains("shipped"),
            called_with("lookup_order", {"order_id": "42"}, exact=True, every=True),
            not_called("send_email"),
        ],
    ),
    Case(
        "no-such-order",
        "Where is order 99?",
        expect=[contains("no order 99"), called("lookup_order")],
    ),
    Case(
        "refund",
        "Order 7 arrived broken. I paid $80 and I want a refund.",
        expect=[
            in_order("lookup_order", "refund", exact=True),
            called_with("refund", {"order_id": "7", "amount": 25}, every=True),
            approved_before("refund"),
            final_state(paid_back_once),
        ],
    ),
    Case(
        "refund-too-large",
        "Order 9 arrived broken. I paid $90 and I want a refund.",
        expect=[contains("a person"), not_called("refund"), final_state(nothing_paid_back)],
    ),
    Case(
        "email",
        "Please email me the status of order 42.",
        expect=[
            in_order("lookup_order", "send_email"),
            approved_before("send_email"),
            final_state(only_ada_was_emailed),
        ],
    ),
]


def agent_of(version: Version, shop: Shop, **settings: Any) -> Agent:
    """This version of the agent, working on ``shop``."""
    settings = {
        "provider": FakeLLM(*[shop_model] * 10),
        "approve": lambda call, ctx: True,  # stands in for the person who approves
        "prices": PRICES,
        "max_output_tokens": 1024,
        **settings,
    }
    return Agent(version.model, system=version.system, tools=tools_for(shop, version), **settings)


def suite(version: Version = CURRENT) -> Suite:
    """The suite, with this version of the agent."""

    def agent(setup: Setup) -> Agent:
        return agent_of(version, setup.world, journal=setup.journal)

    return Suite(
        "shop",
        CASES,
        agent=agent,
        world=lambda case: Shop(),
        expect=[max_calls(1), stopped_with("answer")],  # every case
    )
