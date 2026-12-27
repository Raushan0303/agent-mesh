"""Replay: a recorded run, played again for free on the agent of today (E3).

The log answers for the model, the tools and the people, and the loop, the prompt and the tool
schemas are today's. So the first half checks that a run replays as it was recorded, whatever
happened in it (every row of the conformance table, and logs written by older versions), and
that nothing outside is reached. The second half changes one thing at a time and checks that the
replay names it: which part of the request, at which byte, in which calls, or the first step
that the loop now decides differently. Nothing here uses a network or a model.
"""

from __future__ import annotations

import asyncio
import copy
import inspect
import json
import logging
import shutil
import sys
import threading
from collections.abc import Iterator
from pathlib import Path
from types import ModuleType
from typing import Any, get_args

import pytest
from pydantic import BaseModel

import meshloop.agent
import meshloop.secrets
from meshloop import (
    Agent,
    ConfigError,
    Hooks,
    JsonlJournal,
    MemoryJournal,
    OutcomeUnknown,
    Price,
    ProviderError,
    Record,
    ReplayError,
    RunLimits,
    StopReason,
    Tool,
    Usage,
    tool,
)
from meshloop.context import Compaction
from meshloop.evals import Golden, areplay, replay
from meshloop.evals.__main__ import main as cli
from meshloop.evals.golden import _scrubbed
from meshloop.evals.replay import (
    COMPARED,
    KEPT,
    NOT_COMPARED,
    REPLACED,
    TOOL_KEPT,
    TOOL_REPLACED,
    _Player,
    _Recording,
    play,
)
from meshloop.events import Event, RunPaused, RunStarted
from meshloop.guard import Outside as MarkedOutside
from meshloop.guard import TaintGate
from meshloop.journal_sqlite import SqliteJournal
from meshloop.prompt import render
from meshloop.secrets import SecretRegistry
from meshloop.testing import FakeLLM, call, calls, reply
from meshloop.types import Deny
from tests.conformance import test_conformance as conformance
from tests.sdk.data import golden_loop_shapes

DATA = Path(__file__).parent / "data"
SAME = (
    "a recorded run whose side effects took turns, whole or cut off after any record, replays with "
    "no model call and no tool run and comes out as it was recorded, or is refused by name"
)
CHANGED = (
    "a golden case fails when the agent would now send another byte or its loop would decide "
    "differently, and names the part, the byte and the model calls"
)
SETTINGS = (
    "a golden case does not pass in silence when a setting that no log shows changes: side "
    "effects that no longer take turns, a result now cut shorter and a price that would stop "
    "the run each fail it"
)


# ---- the agent these tests change one thing of --------------------------------------------------


def look_up(description: str = "An order's status.", **settings: Any) -> Tool:
    def lookup(order: str) -> str:
        raise AssertionError("a replay ran a tool")

    return tool(description=description, **settings)(lookup)


def pay(**settings: Any) -> Tool:
    def refund(order: str, cents: int) -> str:
        raise AssertionError("a replay ran a tool")

    settings = {"description": "Pay money back.", "requires_approval": True, **settings}
    return tool(**settings)(refund)


class Outside(Hooks):
    """Every way out of an agent, each of which fails the test when a replay takes it."""

    async def complete(self, request: Any) -> Any:
        raise AssertionError("a replay called the model")

    def before_tool(self, call: Any, ctx: Any) -> str | None:
        raise AssertionError("a replay called a hook")

    def after_tool(self, call: Any, outcome: Any, ctx: Any) -> Any:
        raise AssertionError("a replay called a hook")

    def approve(self, call: Any, ctx: Any) -> bool:
        raise AssertionError("a replay asked a person")

    def tell(self, *_: Any) -> None:
        raise AssertionError("a replay reported an event")


BASE: dict[str, Any] = {
    "model": "fake",
    "system": "You help with orders.\nLook an order up first.",
    "prices": {"fake": Price(input=1.0, output=2.0)},
    "max_output_tokens": 500,
    "temperature": 0.2,
}


def today(**changed: Any) -> Agent:
    """The agent as it is now, with one thing changed. Nothing it reaches may be reached."""
    out = Outside()
    settings = {
        **BASE,
        "provider": out,
        "tools": [look_up(), pay()],
        "hooks": [out],
        "approve": out.approve,
        "on_event": out.tell,
        **changed,
    }
    return Agent(settings.pop("model"), **settings)


STORY = (
    calls(call("lookup", {"order": "7"}, id="c1")),
    calls(call("refund", {"order": "7", "cents": 2500}, id="c2")),
    reply("I refunded order 7."),
)


def recorded(*script: Any, answers: dict[str, Any] | None = None, **settings: Any) -> list[Record]:
    """The log of a run that really ran: the tools answer, and a person approves."""
    answers = {"lookup": "delivered, $25", "refund": "refunded", **(answers or {})}
    settings = {"tools": [look_up(), pay()], "approve": lambda call, ctx: True, **settings}
    settings["tools"] = [answering(t, answers.get(t.name, "ok")) for t in settings["tools"]]
    journal = MemoryJournal()
    agent = Agent(
        **{**BASE, "provider": FakeLLM(*(script or STORY)), "journal": journal, **settings}
    )
    agent.run("Refund order 7, it arrived broken.", run_id="r")
    return asyncio.run(journal.load("r"))


def answering(described: Tool, answer: Any) -> Tool:
    """The same tool, whose call gives ``answer``, or raises it."""

    async def invoke(args: dict[str, Any], ctx: Any) -> Any:
        if isinstance(answer, BaseException):
            raise answer
        return answer

    twin = copy.copy(described)
    twin.invoke = invoke  # type: ignore[method-assign]
    return twin


def golden(*script: Any, answers: dict[str, Any] | None = None, **settings: Any) -> Golden:
    log = recorded(*script, answers=answers, **settings)
    return Golden.record(today(**settings), log, name="refund")


def old_log(folder: Path, name: str) -> tuple[str, JsonlJournal]:
    """A committed log, in a journal of its own."""
    journal = JsonlJournal(folder)
    shutil.copyfile(DATA / f"{name}.jsonl", journal.path(name))
    return name, journal


def orders_agent(**settings: Any) -> Agent:
    """The agent of golden_loop_shapes.py, which wrote the logs of ADR 0009."""
    return Agent(
        golden_loop_shapes.MODEL,
        provider=Outside(),
        tools=[golden_loop_shapes.read_orders, golden_loop_shapes.refund],
        system="You help with orders.",
        prices=golden_loop_shapes.PRICES,
        max_output_tokens=500,
        **settings,
    )


# ---- 1. What was recorded comes out again -------------------------------------------------------


@pytest.mark.proof(SAME)
@pytest.mark.asyncio
@pytest.mark.parametrize("case", [conformance.as_param(case) for case in conformance.CASES])
async def test_every_way_a_run_can_go_replays_as_it_was_recorded(case, monkeypatch):
    """Every row of the conformance table: crashes, cancels, pauses and answers to them, outages, timeouts, restarts with the same key, budgets, damaged replies. Each replays from its log alone, and from a golden case that went through a file, with no model call and no tool run, and without the wait before a restart."""
    conformance.PROBE.reset()
    model = conformance.Recorder(case.provider() if case.provider else FakeLLM(*case.script))
    journal = MemoryJournal()

    def agent() -> Agent:
        return Agent(
            "fake",
            provider=model,
            tools=conformance.TOOLS,
            system=conformance.SYSTEM,
            journal=journal,
            **case.agent,
        )

    monkeypatch.setattr(meshloop.agent, "_sleep", conformance.record_sleep)
    try:
        await conformance.drive(case, agent, lambda: journal, "r")
    finally:
        await model.aclose()
    before = (list(conformance.PROBE.ran), len(model.requests), await journal.load("r"))

    async def never(seconds: float) -> None:
        raise AssertionError("a replay waited")

    monkeypatch.setattr(meshloop.agent, "_sleep", never)
    bare = await areplay(agent(), "r")
    kept = await Golden.arecord(agent(), "r", name=case.id)
    from_file = await Golden.from_json(kept.to_json()).areplay(agent())
    for found in (bare, from_file):
        assert found.ok and found.notes == (), found.text()
        assert found.calls == len(model.requests)
    after = (list(conformance.PROBE.ran), len(model.requests), await journal.load("r"))
    assert after == before


@pytest.mark.proof(SAME)
def test_a_replay_reaches_nothing_outside():
    """The provider, the tools, the hooks, the approve function, the event callback and the agent's journal are all replaced: each would fail this test if it were called. The agent itself is not changed, so it can go on to do real work."""
    journal = MemoryJournal()
    agent = today(journal=journal)
    before = dict(vars(agent))
    found = replay(agent, recorded())
    assert found.ok and found.calls == 3, found.text()
    assert vars(agent) == before and asyncio.run(journal.load("r")) == []


@pytest.mark.parametrize("kind", ["jsonl", "sqlite"])
def test_a_run_replays_from_any_journal_by_its_id(kind, tmp_path):
    """The log a product already has is enough: no recording was planned when the run was made."""
    records = recorded()
    journal: Any = JsonlJournal(tmp_path) if kind == "jsonl" else SqliteJournal(tmp_path / "r.db")
    try:

        async def store() -> None:
            for record in records:
                await journal.append("r", record)

        asyncio.run(store())
        found = replay(today(journal=journal), "r")
        assert found.ok and found.name == "r", found.text()
        with pytest.raises(ReplayError, match="has no run 'other'"):
            replay(today(journal=journal), "other")
    finally:
        journal.close()


@pytest.mark.parametrize(
    "name, settings",
    [
        ("tool-choice-reset", {"tool_choice": "required"}),
        ("context-full", {"max_context_tokens": 4_000}),
        ("context-window", {}),
        ("tool-output-stored", {"offload_over_chars": 2_500}),
    ],
)
def test_logs_that_older_versions_wrote_replay_today(name, settings, tmp_path):
    """The logs committed with ADR 0009, whose agents are known. A change of meshloop that would alter what these runs send, or do, fails here."""
    run_id, journal = old_log(tmp_path, f"golden-v1-shapes-{name}")
    found = replay(orders_agent(journal=journal, **settings), run_id)
    assert found.ok, found.text()


def test_calls_that_ran_together_may_have_ended_in_any_order():
    """Two reads at once end as the network pleases. The model reads them in call order, so the order of their ends is no difference."""
    both = calls(call("lookup", {"order": "1"}, id="a"), call("lookup", {"order": "2"}, id="b"))
    records = recorded(both, reply("done"))
    ends = [i for i, r in enumerate(records) if r.event.type == "tool_finished"]
    first, second = (records[i] for i in ends)
    swapped = list(records)
    swapped[ends[0]] = first.model_copy(update={"event": second.event})
    swapped[ends[1]] = second.model_copy(update={"event": first.event})
    assert replay(today(), swapped).ok


async def _record_row(case: Any, journal: MemoryJournal) -> Any:
    """Play a row of the conformance table, and return what makes its agent again, on any
    journal and any model."""
    conformance.PROBE.reset()
    model = case.provider() if case.provider else FakeLLM(*case.script)

    def agent(journal: MemoryJournal, provider: Any = model) -> Agent:
        settings = {"system": conformance.SYSTEM, "tools": conformance.TOOLS, **case.agent}
        return Agent("fake", provider=provider, journal=journal, **settings)

    try:
        await conformance.drive(case, lambda: agent(journal), lambda: journal, "r")
    finally:
        if hasattr(model, "aclose"):
            await model.aclose()
    return agent


async def _continued(make: Any, records: list[Record], *, cancelled: bool) -> tuple[Agent, Any]:
    """The run after a crash that left ``records``: a new process goes on with it, a person
    answers what it asks, and the model has nothing more to do."""
    journal, cancel = MemoryJournal(), asyncio.Event()
    for record in records:
        await journal.append("r", record)
    if cancelled:
        cancel.set()
    agent = make(journal, FakeLLM(*[reply("done")] * 9))
    said: dict[str, Any] = {}
    for _ in range(4):
        result = await agent.arun(run_id="r", cancel=cancel, **said)
        said = {
            "approvals": {call.id: True for call in result.pending_approvals},
            "outcomes": {call.id: "checked: it went through" for call in result.unknown_outcomes},
        }
        if not any(said.values()):
            break
    return agent, await journal.load("r")


@pytest.mark.proof(SAME)
@pytest.mark.asyncio
@pytest.mark.parametrize("case", [conformance.as_param(case) for case in conformance.CASES])
async def test_a_crash_after_any_record_leaves_a_log_that_replays(case, monkeypatch):
    """SK-E2: every beginning of every row's log is what a crash there would have left. Each replays as it is, and again after a new process went on with it, or was told to stop. A log that only its process could explain is refused by name, and none is called changed."""
    monkeypatch.setattr(meshloop.agent, "_sleep", conformance.record_sleep)
    journal = MemoryJournal()
    make = await _record_row(case, journal)
    records = await journal.load("r")
    logs = [(make(journal), records[:end]) for end in range(1, len(records))]
    for _, begun in list(logs):
        for cancelled in (False, True):
            logs.append(await _continued(make, begun, cancelled=cancelled))
    for agent, log in logs:
        try:
            found = await areplay(agent, log)
        except ReplayError as refused:
            assert "cannot be replayed" in str(refused)
            continue
        assert found.ok, f"{[record.event.type for record in log]}\n{found.text()}"


class Wrap(Hooks):
    """A hook that always does the same to a result."""

    def on_tool_result(self, call: Any, outcome: Any, ctx: Any) -> str | None:
        return f"<result>{outcome.output}</result>"


def test_a_hook_that_rewrites_every_result_rewrites_the_loops_own_too():
    """SK-E2: the model named a tool that does not exist, and the hook wrapped the error that the loop wrote for it. The replay runs no hook, so it gives back the text the hook left."""
    script = (
        calls(call("look_up", {"order": "7"}, id="c1")),
        calls(call("lookup", {"order": "7"}, id="c2")),
        reply("done"),
    )
    log = recorded(*script, hooks=[Wrap()])
    assert any("<result>Error (unknown_tool)" in str(record.event) for record in log)
    case = Golden.record(today(hooks=[Wrap()]), log, name="wrapped")
    assert case.replay(today(hooks=[Wrap()])).ok


def _cut_after(log: list[Record], kind: str) -> list[Record]:
    """What a crash right after the first record of this kind leaves."""
    return log[: [record.event.type for record in log].index(kind) + 1]


def test_a_crash_between_a_stored_output_and_its_result_replays():
    """SK-E2: the long result was stored and the process died before it wrote tool_finished. The tool returned, so the replay does not call it cut off. The calls next to it may still have ended after that."""
    settings = {
        "offload_over_chars": 2_500,
        "tools": [look_up(), pay(requires_approval=False, side_effect=True)],
    }
    script = (calls(call("refund", {"order": "7", "cents": 1}, id="c1")), reply("done"))
    log = recorded(*script, answers={"refund": "z" * 3_000}, **settings)
    assert replay(today(**settings), _cut_after(log, "tool_output_stored")).ok

    settings["sequential_side_effects"] = False
    two = calls(
        call("lookup", {"order": "1"}, id="a"), call("refund", {"order": "7", "cents": 1}, id="b")
    )
    log = recorded(two, reply("done"), answers={"lookup": "z" * 3_000}, **settings)
    of = {(r.event.type, getattr(r.event, "call_id", "")): r for r in log}
    left = [("tool_started", "b"), ("tool_output_stored", "a"), ("tool_finished", "b")]
    begun = [*_cut_after(log, "model_responded"), *(of[key] for key in left)]
    begun = [record.model_copy(update={"seq": seq}) for seq, record in enumerate(begun)]
    assert replay(today(**settings), begun).ok


@pytest.mark.parametrize("idempotent", [False, True])
def test_a_call_that_was_cut_off_replays_whatever_its_arguments(idempotent):
    """SK-E2: a side effect with arguments the tool does not take was announced, and the process died. Then a person said what it did, or, for an idempotent one, it was started again, twice, before a person was asked. How often it started is in the log, and not in today's check of the arguments."""
    refund = pay(requires_approval=False, side_effect=True, idempotent=idempotent)
    settings = {"tools": [look_up(), refund]}
    log = recorded(calls(call("refund", {"order": "7"}, id="c1")), reply("done"), **settings)

    def make(journal: MemoryJournal, provider: Any) -> Agent:
        return Agent(**{**BASE, "provider": provider, "journal": journal, **settings})

    begun = _cut_after(log, "tool_started")
    agent, whole = asyncio.run(_continued(make, begun, cancelled=False))
    assert any(getattr(record.event, "reported", False) for record in whole)
    starts = [record.event.type for record in whole].count("tool_started")
    assert starts == (3 if idempotent else 1)
    found = replay(agent, whole)
    assert found.ok, found.text()


def test_a_call_that_was_cut_off_next_to_one_that_ended_replays_whatever_its_arguments():
    """SK-E2: two payments run at once, the first with arguments the tool does not take. The process died after the second had ended and before the first one's refusal was written. The replay may not refuse the first there: what the log holds comes before today's check of the arguments."""
    settings = two_payments(sequential_side_effects=False)
    script = calls(
        call("refund", {"order": "7"}, id="p1"), call("refund", {"order": "8", "cents": 2}, id="p2")
    )
    log = recorded(script, reply("done"), **settings)
    of = {(r.event.type, getattr(r.event, "call_id", "")): r for r in log}
    left = [("tool_started", "p1"), ("tool_started", "p2"), ("tool_finished", "p2")]
    begun = [*_cut_after(log, "model_responded"), *(of[key] for key in left)]
    begun = [record.model_copy(update={"seq": seq}) for seq, record in enumerate(begun)]

    def make(journal: MemoryJournal, provider: Any) -> Agent:
        return Agent(**{**BASE, "provider": provider, "journal": journal, **settings})

    agent, whole = asyncio.run(_continued(make, begun, cancelled=False))
    assert sum(getattr(record.event, "reported", False) for record in whole) == 1
    for log in (begun, whole):
        found = replay(agent, log)
        assert found.ok, found.text()


@pytest.mark.parametrize("cancelled", [False, True])
def test_calls_that_a_crash_cut_off_next_to_a_payment_replay(cancelled):
    """With sequential_side_effects=False two reads and two payments run at once. The process dies with one payment announced; the next one asks a person about it first, or is told to stop, and only then runs the reads again. The replay follows that order, and calls nothing changed."""
    settings = two_payments(sequential_side_effects=False)
    script = calls(
        call("lookup", {"order": "1"}, id="a"),
        call("refund", {"order": "7", "cents": 1}, id="p1"),
        call("lookup", {"order": "2"}, id="b"),
        call("refund", {"order": "8", "cents": 2}, id="p2"),
    )
    log = recorded(script, reply("done"), **settings)

    def make(journal: MemoryJournal, provider: Any) -> Agent:
        tools = [answering(tool, "ok") for tool in settings["tools"]]
        given = {**BASE, **settings, "tools": tools}
        return Agent(**{**given, "provider": provider, "journal": journal})

    begun = [r for r in _cut_after(log, "tool_started") if r.event.type != "tool_finished"]
    begun = [record.model_copy(update={"seq": seq}) for seq, record in enumerate(begun)]
    agent, whole = asyncio.run(_continued(make, begun, cancelled=cancelled))
    kinds = [record.event.type for record in whole]
    assert "outcome_requested" in kinds and kinds[-1] == "run_finished"
    found = replay(agent, whole)
    assert found.ok, found.text()


def idempotent_payments() -> dict[str, Any]:
    """Two kinds of payment that run at once: a refund that may be sent again, a charge that not."""
    once = pay(name="charge", requires_approval=False, side_effect=True)
    again = pay(requires_approval=False, side_effect=True, idempotent=True)
    return {"tools": [look_up(), once, again], "sequential_side_effects": False}


def test_payments_that_a_new_process_started_again_replay():
    """The process died with only the first of two payments announced. The next one starts both, and nobody knows how the second ended. The replay starts them in the same two rounds, not both in the first."""
    settings, paid = idempotent_payments(), {"order": "7", "cents": 1}
    script = calls(call("refund", paid, id="p1"), call("charge", paid, id="p2"))
    log = recorded(script, reply("done"), **settings)

    def make(journal: MemoryJournal, provider: Any) -> Agent:
        look, charge, refund = settings["tools"]
        tools = [look, answering(charge, OutcomeUnknown("no reply")), answering(refund, "ok")]
        given = {**BASE, **settings, "tools": tools}
        return Agent(**{**given, "provider": provider, "journal": journal})

    begun = _cut_after(log, "tool_started")
    agent, whole = asyncio.run(_continued(make, begun, cancelled=False))
    calls_of = [getattr(r.event, "call_id", "") for r in whole if r.event.type == "tool_started"]
    assert calls_of == ["p1", "p1", "p2"]
    found = replay(agent, whole)
    assert found.ok, found.text()


def test_a_crash_while_calls_start_again_replays():
    """Both payments were cut off, and the process died again when only the second had been sent once more. The first would have been next: that is after the log ends, so it is no difference."""
    settings, paid = idempotent_payments(), {"order": "7", "cents": 1}
    script = calls(call("refund", paid, id="p1"), call("refund", {**paid, "cents": 2}, id="p2"))
    log = recorded(script, reply("done"), **settings)
    of = {(r.event.type, getattr(r.event, "call_id", "")): r for r in log}
    first, second = of["tool_started", "p1"], of["tool_started", "p2"]
    begun = [*_cut_after(log, "model_responded"), first, second, second, of["tool_finished", "p2"]]
    begun = [record.model_copy(update={"seq": seq}) for seq, record in enumerate(begun)]
    found = replay(today(**settings), begun)
    assert found.ok, found.text()


# ---- 2. A change to what is sent ----------------------------------------------------------------


def described(text: str) -> dict[str, Any]:
    return {"tools": [look_up(text), pay()]}


SENT = [
    pytest.param(
        {"system": "You help with orders."},
        "the system prompt",
        (1, 2, 3),
        ("content",),
        id="a line lost from the prompt",
    ),
    pytest.param(
        described("An order's state."),
        "the tool 'lookup'",
        (1, 2, 3),
        ("description",),
        id="a tool's description",
    ),
    pytest.param({"temperature": 0.7}, "the call settings", (1, 2, 3), ("call.temperature",)),
    pytest.param(
        {"max_output_tokens": 400}, "the call settings", (1, 2, 3), ("call.max_output_tokens",)
    ),
    pytest.param({"model": "fake-2"}, "the model", (1, 2, 3), (), id="another model"),
]


@pytest.mark.proof(CHANGED)
@pytest.mark.parametrize("changed, part, numbers, fields", SENT)
def test_a_golden_case_names_the_part_of_the_request_that_changed(changed, part, numbers, fields):
    """One thing changed at a time. The replay says which part of the request it is, which model calls carry it and which field differs, and that the loop still does the same with the recorded replies."""
    case = golden()
    now = {**changed}
    if "model" in now:
        now["prices"] = {now["model"]: Price(input=1.0, output=2.0)}
    found = case.replay(today(**now))
    assert not found.ok and found.decision is None
    (only,) = found.requests
    assert (only.part, only.change, only.calls, only.fields) == (part, "changed", numbers, fields)
    assert "the loop still does the same" in found.text()
    assert "cannot show how a real model answers" in found.text()


@pytest.mark.proof(CHANGED)
@pytest.mark.asyncio
async def test_the_byte_named_is_the_first_that_differs_in_what_is_really_sent():
    """The byte counts from the start of the request, as ``prompt.render`` writes it: where a provider's cache stops matching. It is checked against the requests themselves, with a character of more than one byte before it."""

    async def request(text: str) -> bytes:
        llm = FakeLLM(reply("hello"))
        agent = today(provider=llm, hooks=(), on_event=None, system="Zażółć.", **described(text))
        await agent.arun("Hi", run_id="r")
        records.append(await agent.journal.load("r"))
        return render(llm.requests[0])

    records: list[list[Record]] = []
    was, now = await request("An order's status."), await request("An order's state.")
    differs = next(i for i, (a, b) in enumerate(zip(was, now, strict=False)) if a != b)
    case = await Golden.arecord(today(system="Zażółć."), records[0], name="hi")
    found = await case.areplay(today(system="Zażółć.", **described("An order's state.")))
    (only,) = found.requests
    assert only.byte == differs
    assert "status" in only.was and "state." in only.now


def test_a_tool_that_is_new_or_gone_is_named():
    """A tool added or removed is one change, not a change of every tool after it."""
    case = golden(reply("Hello."))
    more = case.replay(today(tools=[look_up(), look_up(name="extra"), pay()]))
    less = case.replay(today(tools=[pay()]))
    assert [(c.part, c.change) for c in more.requests] == [("the tool 'extra'", "added")]
    assert [(c.part, c.change) for c in less.requests] == [("the tool 'lookup'", "removed")]


def test_the_same_schema_with_its_keys_in_another_order_is_a_change():
    """The model reads the same tool, but a provider's cache matches bytes, and misses."""
    schema = {"type": "object", "properties": {"order": {"type": "string"}}, "required": ["order"]}
    first, other = (
        Tool(name="lookup", description="An order's status.", parameters=keys)
        for keys in (schema, dict(reversed(schema.items())))
    )
    case = golden(reply("Hello."), tools=[first])
    (only,) = case.replay(today(tools=[other])).requests
    assert only.part == "the tool 'lookup'"
    assert only.fields == ("the same JSON, its keys in another order",)


def test_a_message_that_changed_is_named_once_in_the_calls_that_carry_it(tmp_path):
    """A long result that is now shown whole changes the request of the next call and of each after it: one change, with its calls. The messages after it follow from it and are not listed, and the step that made it is named too."""
    run_id, journal = old_log(tmp_path, "golden-v1-shapes-tool-output-stored")
    case = Golden.record(orders_agent(journal=journal, offload_over_chars=2_500), run_id, name="x")
    found = case.replay(orders_agent(offload_over_chars=3_000))
    (only,) = found.requests
    assert (only.part, only.calls, only.fields) == ("message 3 (tool)", (2, 3), ("content",))
    assert found.decision is not None and found.decision.after_calls == 1


# ---- 3. What a log without its requests can tell ------------------------------------------------


@pytest.mark.parametrize(
    "changed, part",
    [
        ({"system": "You help with orders."}, "the system prompt"),
        (described("An order's state."), "the tools or the reply settings"),
        ({"parallel_tool_calls": False}, "the tools or the reply settings"),
    ],
)
def test_a_bare_log_tells_a_changed_prompt_from_changed_tools(changed, part):
    """A log holds its system prompt and one hash per call. So a replay names the prompt's byte, says that the tools or settings changed without naming which, and never passes either."""
    found = replay(today(**changed), recorded())
    assert not found.ok
    (only,) = found.requests
    assert only.part.startswith(part) and only.calls == (1, 2, 3)
    assert (only.byte is not None) == (part == "the system prompt")


def test_a_bare_log_says_what_it_cannot_see():
    """The temperature is in no log. The replay passes, and says that it was not checked."""
    found = replay(today(temperature=1.0), recorded())
    assert found.ok
    assert "not checked: temperature, max_output_tokens, prices" in found.text()
    assert "not checked" not in golden().replay(today()).text()


# ---- 4. A change to what the loop does ----------------------------------------------------------


@pytest.mark.proof(CHANGED)
@pytest.mark.parametrize(
    "changed, was, now",
    [
        pytest.param(
            {"tools": [look_up(), pay(requires_approval=False, side_effect=True)]},
            "a person approves c2",
            "starts refund (c2)",
            id="money goes out unasked",
        ),
        pytest.param(
            {"tools": [look_up(requires_approval=True), pay()]},
            "lookup (c1) ends",
            "asks a person about lookup (c1)",
            id="a read now asks",
        ),
        pytest.param(
            {"max_turns": 2},
            "calls the model (turn 3)",
            "the run ends: max_turns",
            id="a lower turn limit",
        ),
        pytest.param(
            {"max_output_tokens": None, "prices": None},
            "worst case=reserved",
            "worst case=unknown",
            id="calls that no budget can count",
        ),
    ],
)
def test_a_golden_case_names_the_first_step_that_differs(changed, was, now):
    """The requests of the model before that step may be the same to the byte: only the loop decides otherwise. No tool runs and nobody is asked, in the new way either."""
    found = golden().replay(today(**changed))
    assert not found.ok and found.decision is not None
    assert was in found.decision.recorded and now in found.decision.now, found.text()
    assert "the loop decides differently" in found.text()


def test_a_tool_that_is_gone_or_stricter_changes_what_the_loop_does():
    """The recorded model asks for a tool that is no longer there, or with arguments it no longer takes. Today's own error is what the run would now read, so the replay shows it and goes on from there; the tool does not run."""

    def refund(order: int, cents: int) -> str:
        raise AssertionError("a replay ran a tool")

    case = golden(
        calls(call("refund", {"order": "seven", "cents": 1}, id="c1")), reply("Refunded.")
    )
    stricter = tool(description="Pay money back.", requires_approval=True)(refund)
    for tools, error in [([look_up()], "unknown_tool"), ([look_up(), stricter], "bad_arguments")]:
        found = case.replay(today(tools=tools))
        assert found.decision is not None and error in found.decision.now, found.text()


@pytest.mark.parametrize("error", ["denied", "blocked"])
def test_a_call_that_did_not_run_then_and_would_now_is_a_difference(error):
    """A person declined it, or a hook blocked it, so the log has no result for running it. The replay says that it would run, and stops there: it never makes a result up."""

    class Block(Hooks):
        def before_tool(self, call: Any, ctx: Any) -> str | None:
            return "not on Sundays" if call.name == "refund" else None

    settings: dict[str, Any] = (
        {"hooks": [Block()]} if error == "blocked" else {"approve": lambda call, ctx: False}
    )
    log = recorded(**settings)
    assert replay(today(), log).ok
    free = today(tools=[look_up(), pay(requires_approval=False, side_effect=True)])
    found = replay(free, log)
    assert found.decision is not None
    assert ("starts refund (c2)" in found.decision.now) == (error == "denied"), found.text()


def test_a_loop_that_goes_on_is_told_apart_from_one_that_stops():
    """The run stopped at its turn limit, and today's agent may take another turn. The log has no reply for it, so the replay names the model call that is new."""
    script = [calls(call("lookup", {"order": str(n)}, id=f"c{n}")) for n in range(2)]
    case = golden(*script, max_turns=2)
    found = case.replay(today(max_turns=5))
    assert found.decision is not None
    assert found.decision.recorded == "the run ends: max_turns"
    assert "calls the model" in found.decision.now
    assert any("max_turns was 2 and is 5" in note for note in found.notes)


def test_a_limit_the_run_never_reached_is_a_note_not_a_failure():
    """Raising max_turns changes nothing in a run of three turns. It passes, and says so."""
    found = golden().replay(today(max_turns=20))
    assert found.ok and found.notes == ("max_turns was 10 and is 20",)


def test_a_flag_the_run_did_not_use_is_a_note():
    """The run never called refund, so its approval did not matter to it. But the agent is not the same one, and its open runs cannot go on with it."""
    case = golden(reply("Hello."))
    found = case.replay(today(tools=[look_up(), pay(requires_approval=False, side_effect=True)]))
    assert found.ok
    (note,) = found.notes
    assert "fingerprint changed" in note


def two_payments(**settings: Any) -> dict[str, Any]:
    return {"tools": [look_up(), pay(requires_approval=False, side_effect=True)], **settings}


TWO_PAYMENTS = (
    calls(
        call("refund", {"order": "7", "cents": 1}, id="p1"),
        call("refund", {"order": "8", "cents": 2}, id="p2"),
    ),
    reply("Both are paid back."),
)


@pytest.mark.proof(SETTINGS)
@pytest.mark.parametrize("before", [True, False])
def test_side_effects_that_no_longer_take_turns_are_a_difference(before):
    """SK-E1: with sequential_side_effects=False the second payment starts before anybody knows how the first one ended. The replies and the requests are the same, so only the setting shows it, which a golden case holds."""
    case = golden(*TWO_PAYMENTS, **two_payments(sequential_side_effects=before))
    assert case.replay(today(**two_payments(sequential_side_effects=before))).ok
    found = case.replay(today(**two_payments(sequential_side_effects=not before)))
    assert not found.ok and found.decision is not None
    apart, at_once = "one after another: refund (p1), refund (p2)", "at the same time"
    was, now = (apart, at_once) if before else (at_once, apart)
    assert was in found.decision.recorded and now in found.decision.now


def test_a_run_without_two_calls_that_take_turns_only_notes_the_setting():
    """One payment has nobody to wait for, and two reads run together either way."""
    reads = calls(call("lookup", {"order": "1"}, id="a"), call("lookup", {"order": "2"}, id="b"))
    for script in (STORY, (reads, reply("done"))):
        found = golden(*script).replay(today(sequential_side_effects=False))
        assert found.ok, found.text()
        assert found.notes == ("sequential_side_effects was True and is False",)


@pytest.mark.proof(SETTINGS)
@pytest.mark.asyncio
async def test_a_long_result_is_cut_where_todays_tool_cuts_it():
    """SK-E1: the log holds 5,000 characters of a result, and today's tool lets 200 through. The replay sends the model what a real run would now send it, byte for byte."""
    long = "w" * 5_000
    script = (calls(call("lookup", {"order": "7"}, id="c1")), reply("done"))
    case = await asyncio.to_thread(golden, *script, answers={"lookup": long})
    now = today(tools=[look_up(max_output_chars=200), pay()])
    found = await case.areplay(now)
    (only,) = found.requests
    assert (only.part, only.calls) == ("message 3 (tool)", (2,))
    assert found.decision is not None and "showing 200 of 5000" in found.decision.now

    @tool(description="An order's status.", max_output_chars=200)
    def lookup(order: str) -> str:
        return long

    llm = FakeLLM(*script)
    real = today(provider=llm, tools=[lookup, pay()], hooks=(), on_event=None)
    await real.arun("Refund order 7, it arrived broken.", run_id="r")
    assert found.calls == llm.calls_made == 2
    rebased = await Golden.arecord(real, await real.journal.load("r"), name="x")
    assert (await rebased.areplay(now)).ok
    replayed = await play(now, case.log, case.settings)
    assert [render(request) for request in replayed.sent] == [render(r) for r in llm.requests]


def test_a_result_that_was_cut_and_may_now_be_longer_is_a_difference():
    """The log holds only the 200 characters of then, so the replay cannot say what the model would now read. It says that, and does not pass."""

    def tools(limit: int) -> dict[str, Any]:
        return {"tools": [look_up(max_output_chars=limit), pay()]}

    script = (calls(call("lookup", {"order": "7"}, id="c1")), reply("done"))
    case = golden(*script, answers={"lookup": "w" * 5_000}, **tools(200))
    assert case.replay(today(**tools(200))).ok
    found = case.replay(today(**tools(300)))
    assert found.decision is not None
    assert "shows the model more of the result of lookup (c1)" in found.decision.now
    tighter = case.replay(today(**tools(100)))
    assert tighter.decision is not None and "showing 100 of 5000" in tighter.decision.now


SPENT = Usage(input_tokens=1_000, output_tokens=10)


@pytest.mark.proof(SETTINGS)
def test_a_budget_stops_the_replay_at_todays_prices():
    """SK-E1: the same tokens at a hundred times the price would stop a real run at its budget. The recorded cost is of the old price, so the replay works it out again."""
    script = (
        calls(call("lookup", {"order": "7"}, id="c1"), usage=SPENT),
        reply("done", usage=SPENT),
    )
    limit = {"budget_usd": 0.05}
    case = golden(*script, **limit)
    assert case.replay(today(**limit)).ok
    dear = {"fake": Price(input=100.0, output=200.0)}
    found = case.replay(today(**limit, prices=dear))
    assert found.decision is not None and found.decision.now == "the run ends: budget"
    assert any(note.startswith("prices['fake'] was (input 1, output 2)") for note in found.notes)
    a_bit = case.replay(today(**limit, prices={"fake": Price(input=1.1, output=2.0)}))
    assert a_bit.ok and a_bit.notes, a_bit.text()


def test_a_cost_the_provider_reported_is_kept_and_the_budget_is_said_to_be_unchecked():
    """A router says itself what a call cost, and no price list gives that number again. The replay counts it as recorded, and says that the budget at today's prices was not checked."""

    class Router(FakeLLM):
        reports_cost = True

    replies = [step.model_copy(update={"cost_usd": 0.01, "usage": SPENT}) for step in STORY]
    limit = {"budget_usd": 1.0}
    log = recorded(**limit, provider=Router(*replies))
    case = Golden.record(today(**limit), log, name="router")
    found = case.replay(today(**limit, prices={"fake": Price(input=2.0, output=2.0)}))
    assert found.ok
    assert "not checked: the budget at today's prices: what model call 1, 2, 3 cost" in found.text()
    assert "not checked" not in case.replay(today(**limit)).text()


class Answer(BaseModel):
    text: str


# Every setting a replay keeps, each with another value than ``today`` has.
ANOTHER: dict[str, dict[str, Any]] = {
    "model": {"model": "fake-2", "prices": {"fake-2": Price(input=1.0, output=2.0)}},
    "tools": {"tools": [look_up(), pay(), look_up(name="extra")]},
    "system": {"system": "You help."},
    "max_turns": {"max_turns": 9},
    "budget_usd": {"budget_usd": 5.0},
    "prices": {"prices": {"fake": Price(input=3.0, output=2.0)}},
    "loop_limit": {"loop_limit": 4},
    "max_context_tokens": {"max_context_tokens": 100_000},
    "max_tool_calls": {"max_tool_calls": 50},
    "compaction": {"compaction": Compaction(), "max_context_tokens": 100_000},
    "offload_over_chars": {"offload_over_chars": 5_000},
    "max_output_tokens": {"max_output_tokens": 400},
    "temperature": {"temperature": 0.7},
    "tool_choice": {"tool_choice": "required"},
    "reset_tool_choice": {"reset_tool_choice": False},
    "parallel_tool_calls": {"parallel_tool_calls": False},
    "sequential_side_effects": {"sequential_side_effects": False},
    "max_parallel_tools": {"max_parallel_tools": 3},
    "output_type": {"output_type": Answer},
    "output_retries": {"output_type": Answer, "output_retries": 2},
    "reasoning_effort": {"reasoning_effort": "low"},
    "metadata": {"metadata": {"team": "b"}},
    "guard": {"guard": TaintGate()},
}
_NEEDED = {"compaction": {"max_context_tokens"}, "output_retries": {"output_type"}}
ANOTHER_TOOL: dict[str, Tool] = {
    "name": look_up(name="find"),
    "description": look_up("Where an order is."),
    "parameters": Tool(
        name="lookup",
        description="An order's status.",
        parameters={"type": "object", "properties": {"id": {"type": "string"}}},
    ),
    "requires_approval": look_up(requires_approval=True),
    "side_effect": look_up(side_effect=True),
    "idempotent": look_up(side_effect=True, idempotent=True),
    "key_valid_s": look_up(side_effect=True, idempotent=True, key_valid_s=60.0),
    "timeout_s": look_up(timeout_s=1.0),
    "max_output_chars": look_up(max_output_chars=300),
}


@pytest.mark.proof(SETTINGS)
@pytest.mark.parametrize(
    "setting, changed",
    [
        *(pytest.param(name, settings, id=name) for name, settings in ANOTHER.items()),
        *(
            pytest.param(name, {"tools": [described, pay()]}, id=f"a tool's {name}")
            for name, described in ANOTHER_TOOL.items()
        ),
    ],
)
def test_no_kept_setting_changes_without_a_word(setting, changed):
    """SK-E1, SK-E7: a replay that prints a bare OK says that nothing which matters is another. So each setting it calls today's shows when it is changed: in a request, in a step, or at the least in a note."""
    assert set(ANOTHER) == set(KEPT) and set(ANOTHER_TOOL) == set(TOOL_KEPT)
    # Each setting is changed on its own, so one that needs another starts out with that one.
    was = {name: value for name, value in changed.items() if name in _NEEDED.get(setting, ())}
    if _only_idempotent(changed):
        was = {"tools": [look_up(side_effect=True, idempotent=setting != "idempotent"), pay()]}
    case = golden(**was)
    assert case.replay(today(**was)).text().endswith("OK (model calls replayed: 3)")
    found = case.replay(today(**changed))
    assert found.requests or found.decision or found.notes, found.text()


def _only_idempotent(changed: dict[str, Any]) -> bool:
    return any(tool.idempotent for tool in changed.get("tools", ()))


def test_metadata_is_kept_as_a_digest_and_a_change_is_a_note():
    """SK-E7: it tags a request and no model reads it, so the case still passes. A value may name a customer, so the file holds only its digest."""
    case = golden(metadata={"team": "blue", "job": "x"})
    found = case.replay(today(metadata={"team": "ada@example.com", "job": "x"}))
    assert found.ok
    assert found.notes == ("metadata['team'] changed (it tags a request, and no model reads it)",)
    assert "blue" not in case.to_json()


def test_a_secret_in_what_changed_is_not_printed(registry):
    """SK-E6: the text goes into a CI log. A registered value, and one that only looks like a secret, is hidden in what the replay prints and in its fields, and the byte is still that of what is sent."""
    value = "correct-horse-battery-staple"
    registry.add("shop", value)
    leaks = f"{BASE['system']} The key is {value}, at https://ada:hunter22@shop.example/x."
    case = golden()
    found = case.replay(today(system=leaks))
    (only,) = found.requests
    assert only.byte == case.lines[0].index('"}') and "***" in only.now
    for text in (found.text(), found.model_dump_json()):
        assert value not in text and "hunter22" not in text
    moved = golden(system=leaks.replace(value, "x")).replay(today(system=leaks))
    assert not moved.ok and value not in moved.text()


# ---- 5. What cannot be replayed -----------------------------------------------------------------


@pytest.mark.proof(SAME)
def test_a_run_whose_end_only_its_process_knew_is_refused():
    """A thread that outlived its timeout may end hours later, and only the process it ran in knows. The replay refuses the run by name, instead of failing it for a reason that is not the agent's."""
    ended = threading.Event()

    @tool(side_effect=True, timeout_s=0.01)
    def charge() -> str:
        """Charge the card."""
        ended.wait(30)
        return "charged"

    journal = MemoryJournal()
    agent = Agent(
        "fake", provider=FakeLLM(calls(call("charge", id="c1"))), tools=[charge], journal=journal
    )
    try:
        assert agent.run("go", run_id="r").stop_reason is StopReason.OUTCOME_UNKNOWN
        with pytest.raises(ReplayError, match=r"cannot be replayed.*'c1'.*outlived its timeout"):
            replay(agent, "r")
    finally:
        ended.set()


@pytest.mark.proof(SAME)
def test_a_run_that_waited_for_other_agents_replays():
    """Two agents side by side wait: one for its provider, then for a person, and one for a person. What they did meanwhile is in their own logs, but all that their caller saw is in its own: why each waits, what it has cost, and how it ended. So the replay needs no other log, and no journal is read. It says which runs hold the rest."""

    @tool(requires_approval=True)
    def pay(n: int) -> str:
        """Pay."""
        return "paid"

    pays = [calls(call("pay", {"n": n}, id=f"p{n}"), cost_usd=0.01) for n in (1, 2)]
    down = ProviderError("down", status=503, retryable=True)
    journal = MemoryJournal()
    first = Agent("fake", provider=FakeLLM(down, pays[0], "paid 1"), tools=[pay], journal=journal)
    second = Agent("fake", provider=FakeLLM(pays[1], "paid 2"), tools=[pay], journal=journal)
    asks = [call("first", {"input": "pay 1"}, id="a"), call("second", {"input": "pay 2"}, id="b")]
    agent = Agent(
        "fake",
        provider=FakeLLM(calls(*asks), "done"),
        tools=[first.as_tool("first", "Pays."), second.as_tool("second", "Pays.")],
        journal=journal,
        sequential_side_effects=False,
    )
    waits = agent.run("go", run_id="r")
    children = dict(zip((first, second), (c.run_id for c in waits.waiting_children), strict=True))
    agent.run(run_id="r")  # the first one's provider is back, and it waits for a person now
    for child, run_id in reversed(children.items()):
        paused = child.get(run_id)
        assert paused is not None
        child.run(run_id=run_id, approvals={c.id: True for c in paused.pending_approvals})
        agent.run(run_id="r")
    log = asyncio.run(journal.load("r"))
    waited = [r.event for r in log if r.event.type == "children_waiting"]
    assert len(waited) == 2 and log[-1].event.type == "run_finished"

    for end in range(2, len(log) + 1):  # whole, and cut off after each record
        found = replay(agent, log[:end])
        assert found.ok, f"after {end}: {found.text()}"
    assert [line.partition(":")[0] for line in found.not_checked[1:]] == [
        "what the agent behind 'first' does today",
        "what the agent behind 'second' does today",
    ]
    assert children[first] in found.text() and children[second] in found.text()

    other = copy.deepcopy(log)
    at = other.index(next(r for r in other if r.event.type == "children_waiting"))
    kids = [c.model_copy(update={"note": "another"}) for c in other[at].event.children]
    asked = other[at].event.model_copy(update={"children": tuple(reversed(kids))})
    other[at] = other[at].model_copy(update={"event": asked})
    assert not replay(agent, other).ok  # the control: what they wait for is compared


def test_what_a_waiting_agent_has_cost_counts_before_the_next_call_starts():
    """One call at a time: the first runs an agent that waits for a person, and the second starts when what that agent has cost is in the log. The replay writes it there too, so that whatever looks at the budget next sees the same money."""

    @tool(requires_approval=True)
    def pay() -> str:
        """Pay."""
        return "paid"

    @tool
    def look() -> str:
        """Look."""
        return "seen"

    journal = MemoryJournal()
    kid = Agent("fake", provider=FakeLLM(calls(call("pay"), cost_usd=0.01)), tools=[pay])
    asks = calls(call("kid", {"input": "pay"}, id="a"), call("look", id="b"))
    agent = Agent(
        "fake",
        provider=FakeLLM(asks),
        tools=[kid.as_tool("kid", "Pays."), look],
        journal=journal,
        sequential_side_effects=False,
        max_parallel_tools=1,
    )
    agent.run("go", run_id="r")
    log = asyncio.run(journal.load("r"))
    kinds = [r.event.type for r in log]
    assert kinds.index("tool_spent") < kinds.index("tool_finished")  # the case this is about

    player = _Player(agent, _Recording(log), None)
    asyncio.run(player.run())
    replayed = [r.event.type for r in asyncio.run(player.tape.load("r"))]
    assert replayed == kinds[: len(replayed)] and "children_waiting" in replayed


@pytest.mark.proof(SAME)
def test_limits_raised_twice_while_an_agent_waits_replay():
    """The budget is raised to $0.01 and then to $0.05 while the agent below waits for a person. Neither ``arun`` found anything new to write about the wait. Then that agent spends $0.02 and waits once more. The replay must not go past the wait at the first raise."""

    @tool(requires_approval=True)
    def pay(n: int) -> str:
        """Pay."""
        return "paid"

    journal = MemoryJournal()
    pays = [
        calls(call("pay", {"n": n}, id=f"p{n}"), cost_usd=c) for n, c in ((1, 0.001), (2, 0.02))
    ]
    helper = Agent("fake", provider=FakeLLM(*pays, "ok"), tools=[pay], journal=journal)
    agent = Agent(
        "fake",
        provider=FakeLLM(calls(call("helper", {"input": "x"}, id="h"), cost_usd=0.001), "done"),
        tools=[helper.as_tool("helper", "Pays.")],
        journal=journal,
        budget_usd=0.005,
    )
    (waits,) = agent.run("go", run_id="r").waiting_children
    for budget in (0.01, 0.05):
        assert agent.run(run_id="r", raise_limits=RunLimits(budget_usd=budget)).waiting_children
    for n in (1, 2):
        raised = {"raise_limits": RunLimits(budget_usd=1.0)} if n == 1 else {}
        helper.run(run_id=waits.run_id, approvals={f"p{n}": True}, **raised)
        agent.run(run_id="r")
    log = asyncio.run(journal.load("r"))
    seen = [r.event.type for r in log if r.event.type in ("limits_raised", "tool_spent")]
    assert seen == ["tool_spent", "limits_raised", "limits_raised", "tool_spent"]
    assert log[-1].event.type == "run_finished"
    for end in range(2, len(log) + 1):
        found = replay(agent, log[:end])
        assert found.ok, f"after {end}: {found.text()}"


@pytest.mark.proof(SAME)
def test_a_cancel_after_a_waiting_agent_has_ended_comes_there_in_the_replay_too():
    """The run waits for an agent, goes on when that one has ended, and is cancelled right then. Given to the run while it still waited, the cancel would be announced first (``cancel_requested``), and the replay would call the same agent a changed one."""
    journal = MemoryJournal()
    down = ProviderError("down", status=503, retryable=True)
    helper = Agent("fake", provider=FakeLLM(down, "helped"), journal=journal)
    cancel = asyncio.Event()

    class CancelsAfterTheCall(Hooks):
        def on_event(self, run_id: str, record: Record) -> None:
            if run_id == "r" and record.event.type == "tool_finished":
                cancel.set()

    agent = Agent(
        "fake",
        provider=FakeLLM(calls(call("helper", {"input": "help"}, id="c1"))),
        tools=[helper.as_tool("helper", "Helps.")],
        journal=journal,
        hooks=[CancelsAfterTheCall()],
    )
    agent.run("go", run_id="r")
    result = asyncio.run(agent.arun(run_id="r", cancel=cancel))
    assert result.stop_reason is StopReason.CANCELLED
    log = asyncio.run(journal.load("r"))
    assert [r.event.type for r in log][-3:] == ["children_waiting", "tool_finished", "run_finished"]
    found = replay(agent, "r")
    assert found.ok, found.text()


def test_a_changed_agent_behind_a_tool_is_named_and_its_run_is_not_checked():
    """The caller sends and does the same whatever the agent behind its tool became, so its golden case holds. It said "OK" and nothing else. Now it says that the other agent changed, and always which run of that one to replay."""
    journal = MemoryJournal()

    def office(**clerk: Any) -> Agent:
        deepest = Agent("fake", provider=FakeLLM("filed"), journal=journal, **clerk)
        tools = [deepest.as_tool("intern", "Files.")]
        middle = Agent("fake", provider=FakeLLM("typed"), tools=tools, journal=journal)
        asks = calls(call("clerk", {"input": "type"}, id="c1"))
        tools = [middle.as_tool("clerk", "Types.")]
        return Agent("fake", provider=FakeLLM(asks, "done"), tools=tools, journal=journal)

    agent = office()
    agent.run("go", run_id="r")
    case = Golden.from_json(Golden.record(agent, "r", name="office").to_json())
    (child,) = {r.event.child_run_id for r in case.log if r.event.type == "tool_finished"}
    same = case.replay(office())
    assert same.ok and not same.notes
    assert same.not_checked == (
        "what the agent behind 'clerk' does today: its answers are the recorded ones. Replay its "
        f"own runs too: {child}",
    )
    changed = case.replay(office(system="Be brief."))
    assert changed.ok and changed.not_checked == same.not_checked
    assert [note.partition(" changed")[0] for note in changed.notes] == ["the agent behind 'clerk'"]

    older = json.loads(case.to_json())
    del older["settings"]["agents"]  # as one was written before the agents were kept
    before = Golden.from_json(json.dumps(older)).replay(office(system="Be brief."))
    assert before.ok and not before.notes and before.not_checked == same.not_checked
    assert "agents" not in json.loads(golden().to_json())["settings"]


def test_an_empty_log_is_refused():
    with pytest.raises(ReplayError, match="the log is empty"):
        replay(today(), [])


@pytest.mark.asyncio
async def test_a_person_who_reported_an_outcome_reports_it_again():
    """The pause, and what the person then said, are in the log. The replay gives it again; the tool is not started a second time."""

    @tool(side_effect=True)
    def charge() -> str:
        """Charge the card."""
        raise OutcomeUnknown("the connection dropped")

    journal = MemoryJournal()
    llm = FakeLLM(calls(call("charge", id="c1")), reply("done"))
    agent = Agent("fake", provider=llm, tools=[charge], journal=journal)
    assert (await agent.arun("go", run_id="r")).stop_reason is StopReason.OUTCOME_UNKNOWN
    paused = await areplay(agent, "r")
    await agent.arun(run_id="r", outcomes={"c1": "Charged: ch_1."})
    done = await areplay(agent, "r")
    assert paused.ok and paused.calls == 1 and done.ok and done.calls == 2


# ---- 6. Every setting and event has a place -----------------------------------------------------


def _parameters(of: Any) -> set[str]:
    return set(inspect.signature(of).parameters) - {"self"}


def test_every_setting_of_the_agent_is_kept_or_replaced_on_purpose():
    """A setting added to Agent must be placed: one that calls out and was missed would act on the real world in a replay. When this fails, read what the setting does, and put it in KEPT or, with its stand-in, in REPLACED."""
    assert set(KEPT) | set(REPLACED) == _parameters(Agent.__init__)
    assert not set(KEPT) & set(REPLACED)


def test_every_setting_of_a_tool_only_describes_it():
    """The same for Tool: a replay keeps today's tools and replaces only their run and their check."""
    assert set(TOOL_KEPT) | set(TOOL_REPLACED) == _parameters(Tool.__init__)
    assert not set(TOOL_KEPT) & set(TOOL_REPLACED)


def test_every_event_of_the_log_is_compared_or_left_out_on_purpose():
    """An event a replay does not know may hold an answer from outside that it must give back."""
    union, *_ = get_args(Event)
    types = {event.model_fields["type"].default for event in get_args(union)}
    assert types == COMPARED | NOT_COMPARED
    assert len(types) == len(COMPARED) + len(NOT_COMPARED)


# ---- 7. The golden file -------------------------------------------------------------------------


def test_a_golden_case_reads_back_as_it_was_written(tmp_path):
    case = golden()
    path = tmp_path / "refund.json"
    case.save(path)
    assert Golden.load(path) == case
    assert case.to_json() == golden_text_is_stable(case)
    assert len(case.lines) < sum(len(numbers) for numbers in case.calls)  # each line once


def golden_text_is_stable(case: Golden) -> str:
    return Golden.from_json(case.to_json()).to_json()


def _broken(case: Golden, **changed: Any) -> str:
    return json.dumps({**json.loads(case.to_json()), **changed})


@pytest.mark.parametrize(
    "text, says",
    [
        (lambda case: "{", "is damaged"),
        (lambda case: "[]", "version None"),
        (lambda case: _broken(case, v=2), "version 2; this meshloop reads version 1"),
        (lambda case: _broken(case, log=[]), "holds no log"),
        (lambda case: _broken(case, calls=[[99]] * 3), "names a line that the case does not hold"),
        (lambda case: _broken(case, calls=[]), "the requests of 0 model calls, and its log has 3"),
        (lambda case: _broken(case, settings=None), "does not match its format"),
        (lambda case: _broken(case, surprise=1), "does not match its format"),
        (lambda case: _broken(case, log=[{"v": 1}]), "is damaged"),
    ],
)
def test_a_file_that_is_no_golden_case_is_refused(text, says, tmp_path):
    """A case that cannot be read must never count as one that passed."""
    path = tmp_path / "case.json"
    path.write_text(text(golden()))
    with pytest.raises(ConfigError, match=says):
        Golden.load(path)
    with pytest.raises(ConfigError, match="there is no golden case"):
        Golden.load(tmp_path / "none.json")


def test_an_agent_that_did_not_make_the_run_cannot_record_it():
    """The requests in a case are worked out from the agent it is given. One that differs from the log would write its own requests down as the recorded ones, and the case would then guard the wrong thing."""
    with pytest.raises(ReplayError, match="record it with the agent that made the run"):
        Golden.record(today(system="Another prompt."), recorded(), name="refund")


def test_personal_data_is_scrubbed_before_the_file_is_made():
    """scrub= sees every text of the log, the arguments of a call and the results included, and not the ids or the system prompt. The requests are then made from the scrubbed log, so nothing is left in them."""
    asks = calls(call("lookup", {"order": "ada@example.com"}, id="c1"))
    log = recorded(asks, reply("Ada, ada@example.com"), answers={"lookup": "ada@example.com"})

    def scrub(text: str) -> str:
        return text.replace("ada@example.com", "someone@example.com")

    kept = Golden.record(today(), log, name="ada", scrub=scrub)
    assert "ada@" in Golden.record(today(), log, name="ada").to_json()
    assert "ada@" not in kept.to_json() and "someone@example.com" in kept.to_json()
    assert kept.replay(today()).ok
    with pytest.raises(ConfigError, match="must return text"):
        Golden.record(today(), log, name="ada", scrub=lambda text: None)  # type: ignore


def test_a_scrub_keeps_the_marks_on_the_parts_from_outside():
    """A scrub makes texts longer and shorter, and the marks on an input are places in it: moved, they would call the user's own words untrusted, and a stranger's trusted. So each part is scrubbed by itself and keeps its mark. The words the log is checked by (why a run stopped, what a check found, which call) stay, whatever the scrub does."""
    mail = "I am ada@example.com, pay me"
    asked = ["For ada@example.com. Read: ", MarkedOutside(mail, "ada@example.com"), " Then stop."]
    journal = MemoryJournal()
    asks = FakeLLM(calls(call("refund", {"order": "7", "cents": 1}, id="c1")), reply("done"))
    tools = [look_up(), answering(pay(), "refunded")]
    agent = Agent(**{**BASE, "provider": asks, "tools": tools, "journal": journal})
    agent.run(asked, run_id="r")
    agent.run(run_id="r", approvals={"c1": Deny("ada@example.com said no", by="bo")})
    log = asyncio.run(journal.load("r"))

    def shorter(text: str) -> str:
        return text.replace("ada@example.com", "A")

    kept = Golden.record(today(), log, name="mail", scrub=shorter)
    started = kept.log[0].event
    assert isinstance(started, RunStarted) and "ada@" not in kept.to_json()
    (span,) = started.outside
    assert started.input == "For A. Read: I am A, pay me Then stop."
    assert started.input[span.start : span.end] == "I am A, pay me" and span.source == "A"

    def shouts(text: str) -> str:
        return text.upper()

    loud = [_scrubbed(record, shouts).event for record in log]
    assert [event.type for event in loud] == [record.event.type for record in log]
    paused = next(event for event in loud if isinstance(event, RunPaused))
    assert paused.kind == "approval" and paused.call_ids == ("c1",)


@pytest.fixture
def registry() -> Iterator[SecretRegistry]:
    """Masks its values in the whole process, so it is emptied for the tests that come after."""
    registry = SecretRegistry()
    yield registry
    registry.clear()
    for name in meshloop.secrets._LOGGERS:
        logging.getLogger(name).removeFilter(meshloop.secrets._own_filter)


def test_a_registered_secret_is_never_written_into_a_case(registry):
    """The registry masks values in new logs. A log written before a value was registered may hold it, and a golden case is about to be committed."""
    value = "correct-horse-battery-staple"
    log = recorded(answers={"lookup": f"the token is {value}"})
    registry.add("shop", value)
    with pytest.raises(ConfigError, match="a registered secret is in record") as raised:
        Golden.record(today(), log, name="refund")
    assert value not in str(raised.value)


def test_places_that_look_like_a_secret_are_named_without_the_secret():
    url = "postgres://app:s3cretpassword@db/shop"
    log = recorded(answers={"lookup": f"see {url}"})
    case = Golden.record(today(), log, name="refund")
    assert case.suspicious() and all("s3cret" not in place for place in case.suspicious())
    assert "tool_finished" in case.suspicious()[0]
    assert golden().suspicious() == ()


def test_a_change_of_wording_that_is_meant_can_be_accepted():
    """rebase writes today's requests down with the old replies. It refuses when the loop now goes another way, or another model answers: those replies are not evidence for that."""
    case = golden()
    reworded = today(system="You help with orders. Be brief.")
    accepted = case.rebase(reworded)
    assert not case.replay(reworded).ok
    assert accepted.replay(reworded).ok and accepted.log == case.log
    assert not accepted.replay(today()).ok
    with pytest.raises(ReplayError, match="only recorded again"):
        case.rebase(today(tools=[look_up(), pay(requires_approval=False, side_effect=True)]))
    with pytest.raises(ReplayError, match="the replies of 'fake', not 'fake-2'"):
        case.rebase(today(model="fake-2", prices={"fake-2": Price(input=1.0, output=2.0)}))


# ---- 8. The commands, and the scripted model from a log -----------------------------------------


@pytest.fixture
def shop(monkeypatch, tmp_path) -> Any:
    """An importable module ``golden_shop`` whose ``make`` returns the agent of today."""
    module = ModuleType("golden_shop")
    module.make = today  # type: ignore[attr-defined]
    module.journal = JsonlJournal(tmp_path / "runs")  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "golden_shop", module)

    records = recorded()

    async def store() -> None:
        for record in records:
            await module.journal.append("r", record)

    asyncio.run(store())
    return module


@pytest.mark.proof(CHANGED)
def test_the_commands_record_a_run_and_fail_when_the_agent_changed(shop, tmp_path, capsys):
    """The way a product uses it: keep a run of its journal once, then replay the folder in CI."""
    runs, folder = str(tmp_path / "runs"), tmp_path / "golden"
    folder.mkdir()
    case = str(folder / "refund.json")
    record = ["golden", case, "--agent", "golden_shop:make", "--journal", runs, "--run", "r"]
    check = ["replay", str(folder), "--agent", "golden_shop:make"]

    assert cli(record) == 0 and "3 model calls" in capsys.readouterr().out
    assert cli(record) == 2 and "exists" in capsys.readouterr().err
    assert cli(check) == 0 and "refund: OK" in capsys.readouterr().out

    shop.make = lambda: today(system="You help with orders.")
    assert cli(check) == 1
    out = capsys.readouterr().out
    assert "model calls 1-3: the system prompt changed at byte" in out
    assert "0 of 1 replayed as recorded" in out

    assert cli([*check, "--update"]) == 0 and "updated" in capsys.readouterr().out
    assert cli(check) == 0
    bare = ["replay", "--agent", "golden_shop:make", "--journal", runs, "--run", "r"]
    assert cli(bare) == 1 and "the system prompt changed" in capsys.readouterr().out


def test_the_command_reads_a_sqlite_file_and_scrubs_what_it_keeps(shop, tmp_path, capsys):
    """The two options a product with real traffic needs. A place that looks like a secret is named, so that a person looks before the file is committed."""
    url = "postgres://app:s3cretpassword@db/shop"
    log = recorded(answers={"lookup": f"see {url} for ada@example.com"})
    journal = SqliteJournal(tmp_path / "runs.db")

    async def store() -> None:
        for record in log:
            await journal.append("r", record)

    asyncio.run(store())
    journal.close()
    shop.scrub = lambda text: text.replace("ada@example.com", "someone")
    case = tmp_path / "new" / "refund.json"
    where = ["--agent", "golden_shop:make", "--journal", str(tmp_path / "runs.db"), "--run", "r"]
    assert cli(["golden", str(case), *where, "--scrub", "golden_shop:scrub"]) == 0
    out = capsys.readouterr().out
    assert "this looks like a secret: record" in out and "s3cret" not in out
    assert "for someone" in case.read_text() and "ada@" not in case.read_text()


@pytest.mark.parametrize(
    "extra, says",
    [
        ([], "nothing to replay"),
        (["EMPTY"], "there is no golden case"),
        (["--run", "r", "--journal", "no-such"], "no such folder or file"),
        (["--run", "x", "--journal", "golden_shop:journal"], "no run 'x'"),
        (["--run", "r", "--update"], "--run names none"),
    ],
)
def test_a_check_of_nothing_is_an_error_and_not_a_pass(extra, says, shop, tmp_path, capsys):
    (tmp_path / "empty").mkdir()
    extra = [str(tmp_path / "empty") if word == "EMPTY" else word for word in extra]
    assert cli(["replay", "--agent", "golden_shop:make", *extra]) == 2
    assert says in capsys.readouterr().err


@pytest.mark.parametrize("spec", ["golden_shop", "golden_shop:none", "golden_shop:journal"])
def test_an_agent_that_cannot_be_found_is_named(spec, shop, capsys):
    assert cli(["replay", "x.json", "--agent", spec]) == 2
    assert spec in capsys.readouterr().err


def _missing_key() -> Agent:
    raise KeyError("SHOP_API_KEY")


def _exits() -> Agent:
    raise SystemExit(1)


@pytest.mark.parametrize(
    "make, says",
    [(_missing_key, "KeyError: 'SHOP_API_KEY'"), (_exits, "SystemExit: 1")],
)
def test_an_agent_function_that_fails_is_not_read_as_a_change(make, says, shop, tmp_path, capsys):
    """SK-E8: Python exits with 1 for an exception, and 1 here means that the agent changed. A variable that is missing in CI is the usual case, so the message says that any value will do."""
    golden().save(tmp_path / "refund.json")
    shop.make = make
    assert cli(["replay", str(tmp_path / "refund.json"), "--agent", "golden_shop:make"]) == 2
    err = capsys.readouterr().err
    assert f"golden_shop:make raised {says}" in err and "any value will do" in err


def test_a_module_that_fails_on_import_is_not_read_as_a_change(tmp_path, monkeypatch, capsys):
    (tmp_path / "shop_that_raises.py").write_text("import os\nos.environ['NOT_SET_ANYWHERE']\n")
    monkeypatch.syspath_prepend(tmp_path)
    assert cli(["replay", "x.json", "--agent", "shop_that_raises:make"]) == 2
    assert "KeyError: 'NOT_SET_ANYWHERE'" in capsys.readouterr().err


def test_a_crash_of_the_command_itself_is_not_read_as_a_change(shop, tmp_path, capsys):
    """Whatever else goes wrong, here a scrub function that raises, comes with its traceback and with 2."""

    def scrub(text: str) -> str:
        raise RuntimeError("no such table")

    shop.scrub = scrub
    record = ["golden", str(tmp_path / "x.json"), "--agent", "golden_shop:make", "--run", "r"]
    where = ["--journal", str(tmp_path / "runs"), "--scrub", "golden_shop:scrub"]
    assert cli([*record, *where]) == 2
    assert "RuntimeError: no such table" in capsys.readouterr().err


def test_a_scripted_model_can_be_made_from_a_log():
    """FakeLLM.from_records gives a test the replies a real model gave: here on a run whose tools are real again."""
    llm = FakeLLM.from_records(recorded())
    agent = today(
        provider=llm,
        hooks=(),
        on_event=None,
        approve=lambda call, ctx: True,
        tools=[answering(look_up(), "lost"), answering(pay(), "refunded")],
    )
    result = agent.run("Refund order 7.", run_id="again")
    assert result.answer == "I refunded order 7." and llm.calls_made == 3
