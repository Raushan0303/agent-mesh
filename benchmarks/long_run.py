"""Does a run that is many windows long finish, and does it do each thing once? (CTX-3, ADR 0011)

    python -m pip install -e .
    python benchmarks/long_run.py                       # print the table
    python benchmarks/long_run.py --out result.json     # and write every number

Free, and it needs no network: **the model is a script**. It pays a list of orders: read an order's
papers, pay it, go on to the next. It knows nothing but the request it is sent, so an order that the
prompt does not show as paid is paid again, and one whose papers fell out of the prompt is read again.
The rules for paying are the same call each time: it reads them again after each summary, since a
summary takes them out of the prompt.

So this measures the mechanism: that the requests fit, that the run goes on, that a crash repeats
nothing, and what the summaries cost in tokens. **It says nothing about quality**: this script writes a
summary that holds all it needs but the rules, and a real model may leave out more. Measure that on your own task.

The server is a stand-in that is strict about its window: it counts four bytes to a token, refuses a
request that leaves no room for its reply (as real servers do, with a 400), and reads from its cache
whatever a request repeats of an earlier one.

Four runs of the same job:

* ``no compaction``: where a run ends without it.
* ``compaction``: ``Compaction()`` with its defaults: at 80% of the room for the conversation, a
  summary of about 3,600 tokens at most, and the last two turns kept.
* ``compaction, signed reasoning``: each reply carries reasoning bound to the history before it, so
  every summary stands for the whole conversation. The server refuses signed reasoning whose history
  changed.
* ``compaction, killed``: as the second, with its log on disk. The process dies again and again: at
  every 40th record, right after a summary is asked for, and while one is being written. A new process
  carries on each time.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import platform
import re
import sys
import tempfile
import time
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import meshloop
from meshloop import (
    Agent,
    JsonlJournal,
    MemoryJournal,
    ModelResponded,
    Price,
    ProviderError,
    Record,
    RunResult,
    ToolContext,
    Usage,
    tool,
)
from meshloop.context import DEFAULT_INSTRUCTION, Compaction
from meshloop.events import CompactionRequested, ContextCompacted
from meshloop.prompt import render
from meshloop.testing import call, calls, reply
from meshloop.types import AssistantMessage, ModelRequest, ModelResponse, ProviderState, UserMessage

PLAIN, COMPACTED = "no compaction", "compaction"
SIGNED, KILLED = "compaction, signed reasoning", "compaction, killed"
ARMS = (PLAIN, COMPACTED, SIGNED, KILLED)
REPLY_ROOM = 1_000  # max_output_tokens
KILL_EVERY = 40  # records
PRICE = Price(input=1.0, output=5.0, cache_read=0.1)  # made up; only the ratios matter
TASK = (
    "Pay every order on the list, in order. Read the rules, and an order's papers, before you pay."
)
RULES = "The rules for paying: the papers are signed, the goods came, and the supplier is known. "
PAPERS = "The papers name the supplier, the goods, the day they came and who signed for them. "


class Killed(BaseException):
    """The process dies here."""


@dataclass
class Bank:
    """The outside world: what was really paid, and how often a call came back under its key."""

    paid: dict[str, int] = field(default_factory=dict)  # idempotency key -> order
    repeats: int = 0

    def pay(self, order: int, key: str) -> None:
        self.repeats += key in self.paid
        self.paid[key] = order


@dataclass
class Server:
    """The model and the server in front of it."""

    orders: int
    window: int
    signs: bool = False
    dies_in_summary: Iterator[bool] = field(default_factory=lambda: iter(()))
    requests: list[bytes] = field(default_factory=list)
    refused: int = 0
    summary_tokens: int = 0

    async def complete(self, request: ModelRequest) -> ModelResponse:
        body = render(request)
        tokens = len(body) // 4
        if tokens + (request.max_output_tokens or 0) > self.window:
            self.refused += 1
            raise ProviderError("prompt is too long", status=400, too_long=True)
        self._check_signatures(request)
        cached = max((_shared(old, body) for old in self.requests[-2:]), default=0) // 4
        self.requests.append(body)
        answer = self._answer(request)
        written = 40 + len(answer.message.content or "") // 4
        usage = Usage(input_tokens=tokens, output_tokens=written, cache_read_tokens=cached)
        if request.messages[-1] == UserMessage(content=DEFAULT_INSTRUCTION):
            self.summary_tokens += tokens + written
            if next(self.dies_in_summary, False):
                raise Killed  # it answered, and nobody was left to hear it
        return answer.model_copy(update={"usage": usage})

    def _answer(self, request: ModelRequest) -> ModelResponse:
        """The next step that this request does not show as done."""
        text = "\n".join(str(getattr(m, "content", "") or "") for m in request.messages)
        read = _last(r"papers of order (\d+)", text)
        paid = _last(r"order (\d+) is paid", text)
        state = self._sign(request)
        rules = any(RULES in str(getattr(m, "content", "")) for m in request.messages)
        if request.messages[-1] == UserMessage(content=DEFAULT_INSTRUCTION):
            return reply(f"Orders 1 to {paid}: order {paid} is paid. Read: papers of order {read}.")
        if not rules:
            asked = call("read_rules", {}, id=f"rules-{_digest(request, None)[:12]}")
            return calls(asked, provider_state=state)
        if paid < read:
            return calls(call("pay", {"order": read}, id=f"p{read}"), provider_state=state)
        if read < self.orders:
            ask = call("read_papers", {"order": read + 1}, id=f"r{read + 1}")
            return calls(ask, provider_state=state)
        return reply(f"All {paid} orders are paid.", provider_state=state)

    def _sign(self, request: ModelRequest) -> ProviderState | None:
        if not self.signs:
            return None
        return ProviderState(dialect="anthropic-messages", data=_digest(request, None))

    def _check_signatures(self, request: ModelRequest) -> None:
        """Reasoning is only good behind the history it was written for."""
        for at, message in enumerate(request.messages):
            state = message.provider_state if isinstance(message, AssistantMessage) else None
            if state is not None and state.data != _digest(request, at):
                raise ProviderError("signed reasoning behind another history", status=400)


def _digest(request: ModelRequest, at: int | None) -> str:
    before = request.model_copy(update={"messages": request.messages[:at]})
    return hashlib.sha256(render(before)).hexdigest()


def _shared(old: bytes, new: bytes) -> int:
    """How many bytes ``new`` repeats from the start of ``old``."""
    low, high = 0, min(len(old), len(new))
    while low < high:
        middle = (low + high + 1) // 2
        low, high = (middle, high) if old[:middle] == new[:middle] else (low, middle - 1)
    return low


def _last(pattern: str, text: str) -> int:
    return max((int(n) for n in re.findall(pattern, text)), default=0)


def new_agent(server: Server, bank: Bank, *, compacts: bool, **settings: Any) -> Agent:
    @tool
    def read_rules() -> str:
        """Read the rules for paying."""
        return RULES * 10

    @tool
    def read_papers(order: int) -> str:
        """Read an order's papers."""
        return f"The papers of order {order}. " + PAPERS * 40

    @tool(side_effect=True, idempotent=True)
    def pay(order: int, ctx: ToolContext) -> str:
        """Pay an order."""
        bank.pay(order, ctx.idempotency_key)
        return f"order {order} is paid"

    return Agent(
        "script",
        provider=server,
        tools=[read_rules, read_papers, pay],
        max_turns=10 * server.orders,
        max_output_tokens=REPLY_ROOM,
        max_context_tokens=server.window,
        compaction=Compaction() if compacts else None,
        prices={"script": PRICE},
        **settings,
    )


async def straight(server: Server, bank: Bank, *, compacts: bool) -> tuple[RunResult, int]:
    agent = new_agent(server, bank, compacts=compacts, journal=MemoryJournal())
    return await agent.arun(TASK, run_id="job"), 0


async def with_kills(server: Server, bank: Bank, folder: Path) -> tuple[RunResult, int]:
    """Drive the run to its end through every death. Each process has its own agent and journal."""
    kills, died_at = 0, -1

    def die(run_id: str, record: Record) -> None:
        nonlocal died_at
        asked = isinstance(record.event, CompactionRequested)
        # At most two deaths fall on one summary: after a third the run goes a turn without it,
        # as it should, and its requests are no longer those of the run that was never killed.
        due = record.seq % (3 if asked else KILL_EVERY) == 0
        if due and record.seq > died_at:
            died_at = record.seq
            raise Killed

    while True:
        journal = JsonlJournal(folder, full_fsync=False)
        agent = new_agent(server, bank, compacts=True, journal=journal, on_event=die)
        try:
            return await agent.arun(TASK, run_id="job"), kills
        except Killed:
            kills += 1
        finally:
            journal.close()


async def measure(arm: str, orders: int, window: int) -> tuple[dict[str, Any], list[bytes]]:
    every_other = (n % 2 == 1 for n in range(10**9))
    server = Server(
        orders,
        window,
        signs=arm == SIGNED,
        dies_in_summary=every_other if arm == KILLED else iter(()),
    )
    bank, began = Bank(), time.perf_counter()
    if arm == KILLED:
        with tempfile.TemporaryDirectory() as folder:
            result, kills = await with_kills(server, bank, Path(folder))
    else:
        result, kills = await straight(server, bank, compacts=arm != PLAIN)
    took = time.perf_counter() - began
    whole = len(render(ModelRequest(model="script", messages=result.messages))) // 4
    asked = sum(isinstance(e, CompactionRequested) for e in result.events)
    made = sum(isinstance(e, ContextCompacted) for e in result.events)
    sent = sum(len(body) for body in server.requests) // 4
    payments = list(bank.paid.values())
    return {
        "stop_reason": str(result.stop_reason),
        "answer": result.answer,
        "turns": result.turns,
        "conversation_tokens": whole,
        "windows": round(whole / window, 1),
        "largest_request_tokens": max(len(body) for body in server.requests) // 4,
        "refused_by_the_server": server.refused,
        "summaries": made,
        "summaries_paid": sum(DEFAULT_INSTRUCTION.encode()[:40] in b for b in server.requests),
        "summaries_asked": asked,
        "kills": kills,
        "rules_read": sum(
            asked.name == "read_rules"
            for event in result.events
            if isinstance(event, ModelResponded)
            for asked in event.message.tool_calls
        ),
        "orders_paid": len(set(payments)),
        "orders_paid_twice": len(payments) - len(set(payments)),
        "payments_the_bank_had_seen": bank.repeats,
        "tokens_sent": sent,
        "summary_tokens_share": round(server.summary_tokens / sent, 4),
        "cost_usd": round(result.cost_usd, 4) if result.cost_usd is not None else None,
        "seconds": round(took, 1),
    }, server.requests


async def benchmark(orders: int, window: int) -> dict[str, Any]:
    runs: dict[str, Any] = {}
    sent: dict[str, list[bytes]] = {}
    for arm in ARMS:
        runs[arm], sent[arm] = await measure(arm, orders, window)
    # A call that a kill cut off is sent again, so a request may stand twice in the killed run. None
    # may be new: every one is byte for byte a request of the run that was never killed.
    strangers = len(set(sent[KILLED]) - set(sent[COMPACTED]))
    never_sent = len(set(sent[COMPACTED]) - set(sent[KILLED]))
    return {
        "what": "a scripted job many context windows long: the mechanism, not the quality",
        "command": f"python benchmarks/long_run.py --orders {orders} --window {window}",
        "orders": orders,
        "window_tokens": window,
        "meshloop": meshloop.__version__,
        "python": platform.python_version(),
        "machine": f"{platform.system()} {platform.machine()}",
        "runs": runs,
        "killed_run_requests_the_other_never_sent": strangers,
        "requests_the_killed_run_never_sent": never_sent,
    }


def table(result: dict[str, Any]) -> str:
    lines = [
        "| Run | Ends | Turns | Conversation | Largest request | Refused | Summaries (paid) "
        "| Rules read | Kills | Orders paid (twice) | Tokens on summaries |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for arm in ARMS:
        r = result["runs"][arm]
        lines.append(
            f"| {arm} | {r['stop_reason']} | {r['turns']} | {r['conversation_tokens']:,} tokens "
            f"({r['windows']} windows) | {r['largest_request_tokens']:,} | "
            f"{r['refused_by_the_server']} | {r['summaries']} ({r['summaries_paid']}) | "
            f"{r['rules_read']} | {r['kills']} | {r['orders_paid']} of {result['orders']} ({r['orders_paid_twice']}) | "
            f"{100 * r['summary_tokens_share']:.1f}% |"
        )
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="A scripted run many context windows long.")
    parser.add_argument("--orders", type=int, default=400, help="each is two turns")
    parser.add_argument("--window", type=int, default=32_000, help="the model's window, in tokens")
    parser.add_argument("--out", type=Path, help="write the result here, as JSON")
    args = parser.parse_args(argv)
    if args.orders < 1 or args.window < 8_000:
        parser.error("--orders must be at least 1, and --window at least 8000")
    result = asyncio.run(benchmark(args.orders, args.window))
    print(f"{args.orders} orders, a window of {args.window:,} tokens, a scripted model\n")
    print(table(result))
    print(
        "\nRequests of the killed run that the unkilled one never sent: "
        f"{result['killed_run_requests_the_other_never_sent']}"
    )
    if args.out is not None:
        args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
