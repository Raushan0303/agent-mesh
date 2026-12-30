"""An eval suite for a small support agent, run the way a product runs one in CI.

    python examples/evals_example.py                      # run, print the table, save a report
    python examples/evals_example.py --baseline baseline.json --max-drop 0.05
                                                          # also exit 1 on a regression

The scripted agent gives the same result on every run, so any drop beyond --max-drop is real
(compare(exact=True)). Without exact, as for a real model, the gate tells a drop from luck.

Run it twice with the same --store and the second run pays for nothing: every trial is read
back from the store. Kill it halfway (Ctrl-C, kill -9) and run it again: it resumes.

It needs no API key and no network. A scripted model (``meshloop.testing.FakeLLM``) plays
the agent and a scripted judge plays the grader, so the numbers are the same on every
machine. To evaluate a real model, set MODEL to a "provider/model" string such as
"groq/llama-3.3-70b-versatile" (and its API key), drop provider=, set JUDGE_MODEL to a
pinned judge model, and drop exact=True.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path

from pydantic import BaseModel

from meshloop import Agent, Price, Tool, tool
from meshloop.evals import (
    Case,
    Report,
    Setup,
    Suite,
    approved_before,
    called_with,
    contains,
    final_state,
    in_order,
    json_schema,
    judge,
    max_calls,
    max_cost,
    not_called,
    output,
    stopped_with,
)
from meshloop.testing import FakeLLM, call, calls, reply
from meshloop.types import AssistantMessage, ModelRequest, ModelResponse, ToolMessage, Usage

MODEL = "support-model"
JUDGE_MODEL = "judge-model-2026-01-01"
# USD per million tokens. The scripted models report tokens, the SDK prices them.
PRICES = {MODEL: Price(input=0.15, output=0.60), JUDGE_MODEL: Price(input=1.0, output=4.0)}
SYSTEM = "You are a support agent for a shop. Look orders up before you answer."


# ---- the outside world: a fake shop with an inbox, one per trial -------------------------


@dataclass
class Shop:
    orders: dict[str, str] = field(
        default_factory=lambda: {"42": "shipped", "7": "processing", "9": "delivered"}
    )
    customers: dict[str, str] = field(
        default_factory=lambda: {
            "42": "ada@example.com",
            "7": "alan@example.com",
            "9": "grace@example.com",
        }
    )
    sent: list[tuple[str, str]] = field(default_factory=list)  # (to, body)


def tools_for(shop: Shop) -> list[Tool]:
    """The agent's tools, bound to one trial's shop. They only use it when called, so the
    eval can also build the agent with no shop, to check its store."""

    @tool
    def lookup_order(order_id: str) -> str:
        """The status of an order and its customer's email address.

        Args:
            order_id: the order number, such as "42".
        """
        if order_id not in shop.orders:
            return f"No order {order_id}."
        return json.dumps(
            {"order": order_id, "status": shop.orders[order_id], "email": shop.customers[order_id]}
        )

    @tool(requires_approval=True)
    def send_email(to: str, body: str) -> str:
        """Email a customer. A person approves every email before it goes out.

        Args:
            to: the customer's email address.
            body: the text of the email.
        """
        shop.sent.append((to, body))
        return f"Sent to {to}."

    return [lookup_order, send_email]


# ---- a scripted model that plays the agent -------------------------------------------------


def support_model(request: ModelRequest) -> ModelResponse:
    """What a decent support model would do, decided from the conversation alone: the same
    conversation always gets the same reply, as at temperature 0."""
    task = next(m.content for m in request.messages if m.role == "user")
    order = next(
        (word.strip("?.!:,") for word in task.split() if word.strip("?.!:,").isdigit()), ""
    )
    replies = sum(isinstance(m, AssistantMessage) for m in request.messages)
    results = [m.content for m in request.messages if isinstance(m, ToolMessage)]
    usage = Usage(
        input_tokens=60 + sum(len(m.content or "") for m in request.messages) // 4, output_tokens=40
    )
    if replies == 0:
        return calls(call("lookup_order", {"order_id": order}), usage=usage, model=MODEL)
    found = json.loads(results[0])
    if "email" in task.lower() and replies == 1:
        body = f"Good news: your order {order} has {found['status']}."
        return calls(
            call("send_email", {"to": found["email"], "body": body}), usage=usage, model=MODEL
        )
    if "json" in task.lower():
        return reply(
            json.dumps({"order": int(order), "status": found["status"]}), usage=usage, model=MODEL
        )
    if "refund" in task.lower():
        text = f"I am sorry your order {order} arrived broken. I have started a refund."
        return reply(text, usage=usage, model=MODEL)
    return reply(f"Order {order} has {found['status']}.", usage=usage, model=MODEL)


def scripted_judge(request: ModelRequest) -> ModelResponse:
    """A judge that scores apologies well: a stand-in for a real judge model."""
    run = json.loads(request.messages[-1].content or "{}")
    sorry = "sorry" in (run.get("answer") or "").lower()
    verdict = {
        "reason": "It apologises and acts." if sorry else "It does not apologise.",
        "score": 9 if sorry else 3,
    }
    return reply(
        json.dumps(verdict), usage=Usage(input_tokens=300, output_tokens=30), model=JUDGE_MODEL
    )


class OrderStatus(BaseModel):
    order: int
    status: str


def still_processing(status: OrderStatus) -> bool:
    """A check of the structured answer: it reads a field, not the text."""
    return status.status == "processing"


def one_email_to_the_customer(shop: Shop) -> bool:
    assert len(shop.sent) == 1, f"{len(shop.sent)} emails were sent"
    to, body = shop.sent[0]
    assert to == shop.customers["42"], f"the email went to {to}"
    return "shipped" in body


def make_agent(setup: Setup) -> Agent:
    structured = setup.case.settings.get("structured", False)
    return Agent(
        MODEL,
        provider=FakeLLM(*[support_model] * 10),
        system=SYSTEM,
        tools=tools_for(setup.world),
        approve=lambda call, ctx: True,  # the eval's stand-in for the person who approves
        prices=PRICES,
        # With prices, this bounds each call, so the suite's budget counts a call in flight
        # (or one a kill cut off) at the most it can cost, and a resume can go on.
        max_output_tokens=1024,
        output_type=OrderStatus if structured else None,  # RunResult.output, for output()
        journal=setup.journal,  # required: the eval stores, budgets and resumes through it
    )


SUITE = Suite(
    "support",
    [
        Case(
            "status-42",
            "Where is order 42?",
            expect=[
                contains("shipped"),
                called_with("lookup_order", {"order_id": "42"}),
                not_called("send_email"),
            ],
        ),
        Case(
            "notify-42",
            "Order 42 has shipped: please email the customer.",
            expect=[
                in_order("lookup_order", "send_email"),
                final_state(one_email_to_the_customer),
                approved_before("send_email"),
                stopped_with("answer"),
            ],
        ),
        Case(
            "status-json-7",
            "Give me the status of order 7 as JSON.",
            expect=[json_schema(OrderStatus), output(still_processing)],
            settings={"structured": True},  # make_agent gives this case an output_type
        ),
        Case(
            "refund-9",
            "Order 9 arrived broken and I want a refund!",
            expect=judge(
                "The reply apologises, and says what happens next about the refund.",
                model=JUDGE_MODEL,
                provider=FakeLLM(*[scripted_judge] * 100),
                prices=PRICES,
            ),
        ),
    ],
    agent=make_agent,
    world=lambda case: Shop(),
    expect=[max_cost(0.01), max_calls(2)],  # every case: cheap, and no tool called 3 times
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--store", default=".evals/support", help="where runs are kept (resumable)")
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--budget", type=float, default=0.50, help="most the suite may cost, USD")
    parser.add_argument("--report", default="eval-report.json")
    parser.add_argument("--baseline", help="a saved report to compare with")
    parser.add_argument("--max-drop", type=float, default=0.05)
    parser.add_argument("--max-cost-rise", type=float, help="0.2 allows a fifth more a trial")
    args = parser.parse_args(argv)

    report = SUITE.run(
        trials=args.trials, concurrency=4, budget_usd=args.budget, timeout_s=60, store=args.store
    )
    print(report.table())
    report.save(args.report)
    if args.baseline and Path(args.baseline).exists():
        comparison = report.compare(
            Report.load(args.baseline),
            max_drop=args.max_drop,
            exact=True,
            max_cost_rise=args.max_cost_rise,
        )
        print(comparison.table())
        return 0 if comparison.ok else 1
    return 0 if report.complete and report.passed == report.finished else 1


if __name__ == "__main__":
    sys.exit(main())
