"""The agent that the chaos suite kills, and the outside world it changes.

``World`` is a folder of append-only books, one line for each thing that happened: an email that
left, a charge that reached the payment service, a model call. Each line is one ``write`` to a
file opened for appending, so ``SIGKILL`` can never take back, or tear, what a tool did. That
is what makes the check honest: the books say what happened, whatever the run's log says.

The agent's script needs no memory of its own: the model answers from the messages it is sent
alone, as a real one does. Its final answer quotes every tool result it read, so a result that
was lost, doubled or mixed up on the way shows in the answer.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import threading
import time
from collections.abc import Awaitable, Callable
from contextlib import AbstractAsyncContextManager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from meshloop import Agent, ModelRequest, ModelResponse, RunResult, StopReason, ToolCall, tool
from meshloop.errors import FencedError, RunBusyError, StorageError
from meshloop.events import Record
from meshloop.journal import LeasingJournal
from meshloop.testing import call, calls, reply
from meshloop.tools import Tool, ToolContext
from meshloop.verify import Verdict, Verifier, did_not_happen, happened

INPUT = "settle the day's orders"
ORDERS = 3  # one turn each: a lookup, a charge the model asks for twice, and an email
REFUND = ORDERS + 1  # then one turn with a refund, which needs a person's approval
TOOL_S = 0.001  # how long a tool and a model call take, so kills land inside them too

Point = Callable[[], None]  # called at each crash point (see Points)


class World:
    def __init__(self, folder: Path) -> None:
        self.folder = folder

    def note(self, book: str, *entry: Any) -> None:
        """Something happened: one line in ``book``, in one write."""
        fd = os.open(self.folder / book, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
        try:
            os.write(fd, json.dumps(entry).encode() + b"\n")
        finally:
            os.close(fd)

    def read(self, book: str) -> list[list[Any]]:
        path = self.folder / book
        if not path.exists():
            return []
        return [json.loads(line) for line in path.read_text().splitlines()]


@dataclass
class Points:
    """The places where a crash can fall between two steps: before and after each journal write,
    each model call and each tool's effect. The process that is told to stop at point number
    ``stop_at`` writes one byte to ``pipe`` there and then waits to be killed, so a kill can be
    put at every point in turn. Without a number, points do nothing."""

    stop_at: int = 0
    pipe: int = -1
    seen: int = 0
    lock: threading.Lock = field(default_factory=threading.Lock)  # sync tools run on threads

    def __call__(self) -> None:
        with self.lock:
            self.seen += 1
            if self.seen != self.stop_at:
                return
        os.write(self.pipe, b"!")
        while True:
            time.sleep(60)


class PointedJournal:
    """The journal under test, with a crash point on each side of every write."""

    def __init__(self, inner: LeasingJournal, point: Point) -> None:
        self.inner, self.point = inner, point

    def lease(self, run_id: str) -> AbstractAsyncContextManager[None]:
        return self.inner.lease(run_id)

    async def load(self, run_id: str) -> list[Record]:
        return await self.inner.load(run_id)

    async def append(self, run_id: str, record: Record) -> None:
        self.point()
        await self.inner.append(run_id, record)
        self.point()


class Model:
    """A scripted model that keeps nothing: which turn it is follows from the messages."""

    def __init__(self, world: World, point: Point) -> None:
        self.world, self.point = world, point

    async def complete(self, request: ModelRequest) -> ModelResponse:
        turn = 1 + sum(message.role == "assistant" for message in request.messages)
        self.point()
        self.world.note("model", turn)
        await asyncio.sleep(TOOL_S)
        self.point()
        if turn <= REFUND:
            return calls(*asked(turn))
        results = [m for m in request.messages if m.role == "tool"]
        return reply("\n".join(f"{m.tool_call_id}: {m.content}" for m in results))


def asked(turn: int) -> list[ToolCall]:
    """The calls the model asks for in a turn. The two charges are copies of one call."""
    if turn == REFUND:
        return [call("refund", {"order": turn}, id=f"refund-{turn}")]
    return [
        call("lookup", {"order": turn}, id=f"lookup-{turn}"),
        call("charge", {"order": turn}, id=f"charge-{turn}-a"),
        call("charge", {"order": turn}, id=f"charge-{turn}-b"),
        call("email", {"order": turn}, id=f"email-{turn}"),
    ]


def done(name: str, order: int) -> str:
    return f"{name} {order} done"


def not_done(name: str, order: int) -> str:
    return f"{name} {order} did not happen"


def look_in(world: World, name: str, point: Point) -> Verifier:
    """A tool's check: it reads the outside system's books, as a person would. A process that
    was killed sends nothing any more, so here "not in the books" does mean "did not happen"."""

    def check(arguments: dict[str, Any], ctx: ToolContext) -> Verdict:
        point()
        order = arguments["order"]
        found = any(entry[0] == order for entry in world.read(name))
        point()
        return happened(done(name, order)) if found else did_not_happen(not_done(name, order))

    return check


def make_tools(
    world: World, point: Point, *, blind_email: bool = False, checks: bool = False
) -> list[Tool]:
    """``blind_email`` plants the bug the suite exists to catch: an email tool that claims a
    repeat is harmless, so the agent starts it again after a crash, and it is not. ``checks``:
    each side effect has a check, so nobody has to be asked what a cut-off call did."""

    def verify(name: str) -> Verifier | None:
        return look_in(world, name, point) if checks else None

    @tool
    def lookup(order: int) -> str:
        """Read an order."""
        world.note("lookup", order)
        return done("lookup", order)

    @tool(idempotent=True, verify=verify("charge"))
    def charge(order: int, ctx: ToolContext) -> str:
        """Charge an order's card. The payment service drops a repeat of a key it has seen."""
        point()
        world.note("charge", order, ctx.idempotency_key)
        time.sleep(TOOL_S)
        point()
        return done("charge", order)

    @tool(side_effect=True, idempotent=blind_email, verify=verify("email"))
    async def email(order: int) -> str:
        """Send an order's receipt. A repeat sends it twice."""
        point()
        world.note("email", order)
        await asyncio.sleep(TOOL_S)
        point()
        return done("email", order)

    @tool(side_effect=True, requires_approval=True, verify=verify("refund"))
    def refund(order: int) -> str:
        """Give the money back. A repeat pays twice."""
        point()
        world.note("refund", order)
        time.sleep(TOOL_S)
        point()
        return done("refund", order)

    return [lookup, charge, email, refund]


def make_agent(
    world: World,
    journal: LeasingJournal,
    point: Point,
    *,
    blind_email: bool = False,
    checks: bool = False,
) -> Agent:
    def acknowledged(run_id: str, record: Record) -> None:
        """``on_event`` runs once ``append`` has returned: from here on the record must last."""
        world.note("acknowledged", record.seq, digest(record))

    return Agent(
        "chaos",
        provider=Model(world, point),
        tools=make_tools(world, point, blind_email=blind_email, checks=checks),
        journal=PointedJournal(journal, point),
        on_event=acknowledged,
    )


def digest(record: Record) -> str:
    return hashlib.sha256(record.event.model_dump_json().encode()).hexdigest()


def person_reports(world: World, unknown: tuple[ToolCall, ...]) -> dict[str, str]:
    """What a person finds out about each call that was cut off, by looking at the outside
    system: the books, never the log."""
    reports = {}
    for cut in unknown:
        order = json.loads(cut.arguments)["order"]
        happened = any(entry[0] == order for entry in world.read(cut.name))
        reports[cut.id] = (done if happened else not_done)(cut.name, order)
    return reports


async def once_free(
    world: World, step: Callable[[], Awaitable[RunResult]], *, storage_retries: int = 0
) -> RunResult:
    """Take ``step`` as soon as nobody else holds the run: a killed driver's lease can outlive it.
    ``storage_retries``: see ``drive``."""
    while True:
        try:
            return await step()
        except (RunBusyError, FencedError):
            await asyncio.sleep(0.02)
        except StorageError as exc:
            if len(world.read("storage")) >= storage_retries:
                raise
            world.note("storage", str(exc))


async def drive(
    agent: Agent, world: World, run_id: str, *, storage_retries: int = 0, rival: bool = False
) -> RunResult:
    """Start or continue the run until it ends, answering its pauses as a person would. A run
    whose killed driver still holds its lease is tried again until that lease runs out.

    ``storage_retries`` is for a journal behind a network, whose connection can break: the run is
    then open and can be continued, so it is, and the break is noted in the ``storage`` book. The
    checks at the end stay the same.

    ``rival``: another process drives the same run at the same time and answers its pauses too. An
    answer that comes after the rival's is refused when it differs (a person looked later, and
    saw more), so this process reads the run again instead."""

    async def free(step: Callable[[], Awaitable[RunResult]]) -> RunResult:
        return await once_free(world, step, storage_retries=storage_retries)

    async def answer(result: RunResult) -> RunResult:
        if result.stop_reason is StopReason.NEEDS_APPROVAL:
            approvals = {c.id: True for c in result.pending_approvals}
            return await agent.arun(run_id=run_id, approvals=approvals)
        outcomes = person_reports(world, result.unknown_outcomes)
        try:
            answered = await agent.arun(run_id=run_id, outcomes=outcomes)
        except ValueError:
            if not rival:
                raise
            return await agent.arun(run_id=run_id)
        world.note("person", *outcomes)
        return answered

    result = await free(lambda: agent.arun(INPUT, run_id=run_id))
    while result.paused:
        paused = result
        result = await free(lambda paused=paused: answer(paused))  # type: ignore[misc]
    return result
