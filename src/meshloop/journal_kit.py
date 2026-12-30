"""Check a journal of your own against the rules meshloop relies on.

A journal is a small class (``load``, ``append``, and best a ``lease``), and an agent trusts it
with everything: a journal that stores a record twice, loses one, or mixes two runs up makes a
resumed run send an email again. These are the same rules meshloop's own journals keep
(``journal.py``), as checks that need no test framework:

    async def test_my_journal():
        await check_journal(lambda: MyJournal(dsn))

``check_journal`` runs every check and raises ``JournalKitError``, an ``AssertionError``, that
names each rule the journal broke. To see each check as a test of its own, use ``CHECKS``:

    @pytest.mark.parametrize("check", CHECKS, ids=lambda check: check.name)
    async def test_my_journal(check):
        await check.run(lambda: MyJournal(dsn))

``open_journal`` returns a journal on one and the same store each time it is called: a check
that calls it twice has two workers on that store. It may return the same object again, but
then nothing shows that a second worker reads what the first one wrote. Every run id the kit
uses is new, so the store may hold other runs, and what the kit writes stays there: give it a
throwaway one. The kit closes nothing: whoever opens a journal closes it.

What the kit cannot check: that a record survives a crash of the process or a power cut. Kill a
process that uses your journal for that, as meshloop's tests/chaos does.
"""

from __future__ import annotations

import asyncio
import uuid
from collections.abc import Awaitable, Callable
from dataclasses import dataclass

from .agent import Agent
from .errors import LogError, RunBusyError
from .events import (
    AnswerRejected,
    ApprovalDecided,
    ApprovalRequested,
    CancelRequested,
    ChildrenWaiting,
    CompactionFailed,
    CompactionRequested,
    ContextCompacted,
    Event,
    LimitsRaised,
    ModelFailed,
    ModelRequested,
    ModelResponded,
    OutcomeRequested,
    Record,
    RunFinished,
    RunPaused,
    RunPickedUp,
    RunResumed,
    RunStarted,
    StopRequested,
    ToolFinished,
    ToolOutputStored,
    ToolReserved,
    ToolSpent,
    ToolStarted,
    WaitingChild,
)
from .journal import Journal, LeasingJournal, read_after
from .testing import FakeLLM, call, calls, reply
from .tools import tool
from .types import AssistantMessage, RunLimits, StopReason, ToolCall, Usage

__all__ = ["CHECKS", "JournalCheck", "JournalKitError", "check_journal"]

OpenJournal = Callable[[], Journal]

DEADLINE_S = 30.0  # for one check: a journal that hangs fails it
# Text that breaks formats: what a careless encoding, quoting or line splitting would change.
AWKWARD = 'NUL \x00, "quotes", \\, \r\n\u2028, }{"seq": 5, \'; --, é e\u0301, \U0001f642, %s %(x)s'


class JournalKitError(AssertionError):
    """The journal broke one or more of the rules; the message names each one."""


@dataclass(frozen=True, slots=True)
class JournalCheck:
    """One rule. ``run`` raises when a journal breaks it. ``needs`` is the optional method the
    rule is about: ``run`` does nothing for a journal without it."""

    name: str
    rule: str
    needs: str | None
    check: Callable[[OpenJournal, str], Awaitable[None]]

    def offered(self, open_journal: OpenJournal) -> bool:
        return self.needs is None or getattr(open_journal(), self.needs, None) is not None

    async def run(self, open_journal: OpenJournal) -> None:
        if not self.offered(open_journal):
            return
        async with asyncio.timeout(DEADLINE_S):
            await self.check(open_journal, f"kit-{self.name}-{uuid.uuid4().hex}")


async def check_journal(open_journal: OpenJournal) -> dict[str, str]:
    """Run every check. Returns what each one found, by name: ``"kept"``, or ``"not offered"``
    for a rule about an optional method the journal does not have. Raises ``JournalKitError``
    when a rule is broken, after all of them have run."""
    found: dict[str, str] = {}
    broken: list[str] = []
    for check in CHECKS:
        found[check.name] = "kept" if check.offered(open_journal) else "not offered"
        try:
            await check.run(open_journal)
        except Exception as exc:
            said = str(exc) or type(exc).__name__
            broken.append(f"{check.name}: {check.rule} ({type(exc).__name__}: {said})")
    if broken:
        raise JournalKitError(f"{len(broken)} of {len(CHECKS)} rules broken:\n" + "\n".join(broken))
    return found


def _need(condition: bool, otherwise: str) -> None:
    if not condition:
        raise JournalKitError(otherwise)


async def _refused(append: Awaitable[None], what: str) -> None:
    """The write must raise ``LogError``."""
    try:
        await append
    except LogError:
        return
    raise JournalKitError(f"{what} was accepted")


async def _holds(journal: Journal, run_id: str, expected: list[Record], when: str) -> None:
    """The run must hold exactly these records. ``at`` is for people, and not compared."""
    loaded = await journal.load(run_id)
    same = [(r.v, r.seq, r.event) for r in loaded] == [(r.v, r.seq, r.event) for r in expected]
    _need(same, f"{when}, load() returned {len(loaded)} records that are not the {len(expected)}")


def _sample(run_id: str) -> list[Record]:
    """A log with every kind of event in it, near the order a run writes them."""
    send = ToolCall(id="c1", name="send", arguments='{"to": "ada"}')
    look = ToolCall(id="c2", name="look", arguments="{}")
    again = ToolCall(id="c3", name="send", arguments='{"to": "bob"}')
    waiting = WaitingChild(call_id="c1", run_id="child", stop_reason=None, note=AWKWARD)
    events: list[Event] = [
        RunStarted(run_id=run_id, input=AWKWARD, model="m", fingerprint="f", system=AWKWARD),
        ModelRequested(turn=1, reserved_usd=0.1 + 0.2, attempt_id="a1"),  # 0.30000000000000004
        ModelFailed(turn=1, error=AWKWARD, status=503, retryable=True, lost_attempts=1),
        ModelRequested(turn=1, reserved_usd=None, attempt_id="a2"),
        ModelResponded(
            turn=1,
            message=AssistantMessage(content=AWKWARD, tool_calls=(send, look)),
            usage=Usage(input_tokens=10**12, output_tokens=2),
            cost_usd=1e-07,
            finish_reason="tool_calls",
            model=None,
            latency_ms=1.5,
            prefix_hash="p",
            cache_safe=True,
        ),
        ApprovalRequested(turn=1, call=send),
        RunPaused(turn=1, call_ids=("c1",), kind="approval"),
        ApprovalDecided(call_id="c1", approved=True, by=AWKWARD),
        ToolStarted(turn=1, call_id="c1", name="send", idempotency_key="k1", attempt_id="a3"),
        ToolFinished(turn=1, call_id="c2", name="look", output="", error="exception"),
        RunPickedUp(pickups=1, child_records=0, attempt_id="p1"),
        RunResumed(attempt_id="p2"),
        ToolReserved(turn=1, call_id="c1", reserved_usd=0.5, attempt_id="b1"),
        ToolSpent(turn=1, call_id="c1", cost_usd=0.25, child_run_id=None),
        ChildrenWaiting(turn=1, children=(waiting,)),
        ToolOutputStored(
            turn=1, call_id="c1", name="send", handle="h", text=AWKWARD, duration_ms=1.5
        ),
        ToolFinished(turn=1, call_id="c1", name="send", output=AWKWARD),
        CompactionRequested(turn=2, through_turn=1, reserved_usd=None, attempt_id="a4"),
        CompactionFailed(
            turn=2,
            error=AWKWARD,
            status=503,
            retryable=True,
            lost_attempts=1,
            replied=False,
            usage=None,
            cost_usd=None,
            model=None,
        ),
        CompactionRequested(turn=2, through_turn=1, reserved_usd=0.1 + 0.2, attempt_id="a5"),
        ContextCompacted(
            turn=2,
            through_turn=1,
            summary=AWKWARD,
            actions=(AWKWARD,),
            usage=Usage(input_tokens=10**12, output_tokens=2),
            cost_usd=1e-07,
            model=None,
            latency_ms=1.5,
            lost_attempts=0,
        ),
        ModelRequested(turn=2, reserved_usd=0.25, attempt_id="a6"),
        ModelResponded(
            turn=2,
            message=AssistantMessage(content=None, tool_calls=(again,)),
            usage=None,
            cost_usd=None,
            finish_reason=None,
            model=AWKWARD,
            latency_ms=0.0,
            prefix_hash="p",
            cache_safe=False,
        ),
        ToolStarted(turn=2, call_id="c3", name="send", idempotency_key="k2", attempt_id="a7"),
        OutcomeRequested(turn=2, call=again, note=AWKWARD),
        CancelRequested(),
        StopRequested(turn=2, stop_reason=StopReason.BUDGET, reason=AWKWARD),
        RunPaused(turn=2, call_ids=("c3",), kind="outcome"),
        ToolFinished(turn=2, call_id="c3", name="send", output=AWKWARD, reported=True),
        ModelResponded(
            turn=2,
            message=AssistantMessage(content="{}"),
            usage=None,
            cost_usd=None,
            finish_reason="stop",
            model=None,
            latency_ms=1.5,
            prefix_hash="p",
            cache_safe=True,
        ),
        AnswerRejected(turn=2, feedback=AWKWARD),
        RunFinished(stop_reason=StopReason.BUDGET, error=AWKWARD),
        LimitsRaised(limits=RunLimits(budget_usd=0.1 + 0.2)),
        RunFinished(stop_reason=StopReason.CANCELLED),
    ]
    return [Record(seq=seq, at=1700000000.25 + seq, event=e) for seq, e in enumerate(events)]


async def _written(journal: Journal, run_id: str, count: int | None = None) -> list[Record]:
    records = _sample(run_id)[:count]
    for record in records:
        await journal.append(run_id, record)
    return records


# ---- the rules ----------------------------------------------------------------------------------


async def _reads_back(open_journal: OpenJournal, run_id: str) -> None:
    _need(await open_journal().load(run_id) == [], "a run that was never written has records")
    records = await _written(open_journal(), run_id)
    await _holds(open_journal(), run_id, records, "after every record was appended")
    loaded = await open_journal().load(run_id)
    loaded.clear()
    await _holds(open_journal(), run_id, records, "after a caller changed the list it was given")


async def _repeats(open_journal: OpenJournal, run_id: str) -> None:
    records = await _written(open_journal(), run_id)
    for record in (records[0], records[4], records[-1]):
        later = record.model_copy(update={"at": 1800000000.0})
        await open_journal().append(run_id, record)
        await open_journal().append(run_id, later)  # the same event: only ``at`` differs
    await _holds(open_journal(), run_id, records, "after three records were appended again")


async def _conflicts(open_journal: OpenJournal, run_id: str) -> None:
    records = await _written(open_journal(), run_id, 4)
    other = ModelRequested(turn=1, reserved_usd=None, attempt_id="another driver")
    for seq in (1, 3):
        taken = Record(seq=seq, event=other)
        await _refused(
            open_journal().append(run_id, taken), f"another event at the taken seq {seq}"
        )
    await _holds(open_journal(), run_id, records, "after the refused writes")


async def _gaps(open_journal: OpenJournal, run_id: str) -> None:
    sample = _sample(run_id)
    await _refused(open_journal().append(run_id, sample[1]), "a run that starts at seq 1")
    await _holds(open_journal(), run_id, [], "after the refused write")
    records = await _written(open_journal(), run_id, 2)
    await _refused(open_journal().append(run_id, sample[3]), "seq 3 after seq 1")
    negative = Record(seq=-1, event=sample[1].event)
    await _refused(open_journal().append(run_id, negative), "seq -1")
    await _holds(open_journal(), run_id, records, "after the refused writes")


async def _names_its_run(open_journal: OpenJournal, run_id: str) -> None:
    started = _sample(f"{run_id}-another")[0]
    await _refused(open_journal().append(run_id, started), "the run_started of another run")
    await _holds(open_journal(), run_id, [], "after the refused write")


async def _refuses_other_versions(open_journal: OpenJournal, run_id: str) -> None:
    for version in (2, 0):
        record = _sample(run_id)[0].model_copy(update={"v": version})
        await _refused(
            open_journal().append(run_id, record), f"a record of schema version {version}"
        )
    await _holds(open_journal(), run_id, [], "after the refused writes")


async def _exactly_or_not_at_all(open_journal: OpenJournal, run_id: str) -> None:
    """A lone surrogate, which UTF-8 cannot encode: refuse it, or give it back unchanged."""
    records = await _written(open_journal(), run_id, 1)
    odd = Record(seq=1, event=CancelRequested()).model_copy(
        update={"event": ToolFinished(turn=1, call_id="c", name="t", output="half \ud83d")}
    )
    try:
        await open_journal().append(run_id, odd)
    except (LogError, ValueError):  # pydantic's own refusal is a ValueError
        await _holds(open_journal(), run_id, records, "after a refused write")
    else:
        await _holds(open_journal(), run_id, [*records, odd], "after text with a lone surrogate")


async def _runs_apart(open_journal: OpenJournal, run_id: str) -> None:
    """Ids that a file system, a pattern or a case-insensitive comparison would mix up."""
    ids = [
        run_id,
        run_id.upper(),
        f"{run_id}.",
        f"{run_id} ",
        f"{run_id}/x",
        f"{run_id}_",
        f"{run_id}%",
    ]
    ids += [f"{run_id}-\u00e9", f"{run_id}-e\u0301"]
    stored = []
    for name in ids:
        try:
            await _written(open_journal(), name, 1)
        except (LogError, ValueError):
            continue  # an id the store cannot hold may be refused, never folded into another
        stored.append(name)
    _need(run_id in stored, "a run id of plain letters, digits and dashes was refused")
    for name in stored:
        await _holds(open_journal(), name, _sample(name)[:1], f"for {name!r}, beside ids like it")


async def _one_winner(open_journal: OpenJournal, run_id: str) -> None:
    records = await _written(open_journal(), run_id, 1)
    rivals = [
        Record(seq=1, event=ModelRequested(turn=1, reserved_usd=None, attempt_id=f"driver {n}"))
        for n in range(2)
    ]
    journals = [open_journal() for _ in rivals]
    ended = await asyncio.gather(
        *(j.append(run_id, r) for j, r in zip(journals, rivals, strict=True)),
        return_exceptions=True,
    )
    won = [r for r, end in zip(rivals, ended, strict=True) if end is None]
    lost = [end for end in ended if isinstance(end, LogError)]
    _need(
        len(won) == 1 and len(lost) == 1,
        f"two writers of different events at one seq: {len(won)} were told theirs is stored",
    )
    await _holds(open_journal(), run_id, records + won, "after two writers raced for one seq")


async def _cancelled(open_journal: OpenJournal, run_id: str) -> None:
    records = await _written(open_journal(), run_id, 2)
    journal = open_journal()
    write = asyncio.ensure_future(journal.append(run_id, records[1]))
    await asyncio.sleep(0)
    write.cancel()
    await asyncio.gather(write, return_exceptions=True)
    following = _sample(run_id)[2]
    write = asyncio.ensure_future(journal.append(run_id, following))
    await asyncio.sleep(0)
    write.cancel()
    await asyncio.gather(write, return_exceptions=True)
    await journal.append(run_id, following)  # the retry, whether or not the first one landed
    await _holds(open_journal(), run_id, [*records, following], "after a cancelled append")


async def _one_driver(open_journal: OpenJournal, run_id: str) -> None:
    holder, other = open_journal(), open_journal()
    assert isinstance(holder, LeasingJournal) and isinstance(other, LeasingJournal)
    async with holder.lease(run_id):
        for journal in (other, holder):
            try:
                async with journal.lease(run_id):
                    raise JournalKitError("two callers held the lease of one run at once")
            except RunBusyError:
                pass
        async with other.lease(f"{run_id}-another"):
            pass
        records = await _written(holder, run_id, 2)
        await _holds(other, run_id, records, "read by another worker while the run is leased")
    try:
        async with other.lease(run_id):
            raise ZeroDivisionError
    except ZeroDivisionError:
        pass
    async with holder.lease(run_id):  # free again after a block that ended, and one that raised
        pass


async def _reads_after(open_journal: OpenJournal, run_id: str) -> None:
    records = await _written(open_journal(), run_id)
    for seq in (None, -1, 0, 5, records[-1].seq, records[-1].seq + 7, 2**70):
        after = await read_after(open_journal(), run_id, seq)
        expected = [r.event for r in records if seq is None or r.seq > seq]
        _need([r.event for r in after] == expected, f"load_after({seq}) is not what load() holds")
    _need(
        await read_after(open_journal(), f"{run_id}-unknown", 0) == [], "an unknown run has records"
    )


async def _lists_unfinished(open_journal: OpenJournal, run_id: str) -> None:
    # A pause ends with run_paused. A log from before that record ends with its last question.
    events = [record.event for record in _sample(run_id)]
    ends = {type(event): count for count, event in enumerate(events, 1)}  # the last of each
    asked = next(n for n, event in enumerate(events, 1) if isinstance(event, ApprovalRequested))
    whole = {
        "open": asked - 1,
        "paused": asked + 1,
        "waits-for-approval": asked,
        "waits-for-outcome": ends[OutcomeRequested],
        "finished": None,
    }
    for name, count in whole.items():
        await _written(open_journal(), f"{run_id}-{name}", count)
    unfinished = open_journal().unfinished  # type: ignore[attr-defined]  # see JournalCheck.needs

    def mine(ids: list[str]) -> list[str]:
        return [name.removeprefix(f"{run_id}-") for name in ids if name.startswith(run_id)]

    every = await unfinished(paused=True)
    _need(
        mine(await unfinished()) == ["open"], "unfinished() is not the one run left in the middle"
    )
    waiting = ["open", "paused", "waits-for-approval", "waits-for-outcome"]
    _need(mine(every) == waiting, "unfinished(paused=True) is not the four open runs, sorted")
    _need(await unfinished(1, paused=True) == every[:1], "unfinished(1) is not the first of them")


async def _drives_an_agent(open_journal: OpenJournal, run_id: str) -> None:
    sent: list[str] = []

    @tool(requires_approval=True)
    def send(to: str) -> str:
        """Send a message."""
        sent.append(to)
        return f"sent to {to}"

    def agent(*script: object) -> Agent:
        return Agent("kit", provider=FakeLLM(*script), tools=[send], journal=open_journal())  # type: ignore[arg-type]

    paused = await agent(calls(call("send", {"to": "ada"}, id="c1"))).arun("go", run_id=run_id)
    _need(paused.stop_reason is StopReason.NEEDS_APPROVAL, "the run did not pause for approval")
    ended = await agent(reply("done")).arun(run_id=run_id, approvals={"c1": True})
    again = await agent().arun(run_id=run_id)
    _need(ended.answer == "done" and again.answer == "done", "the resumed run did not answer")
    _need(sent == ["ada"], f"the approved call ran {len(sent)} times")


CHECKS: tuple[JournalCheck, ...] = tuple(
    JournalCheck(name, rule, needs, check)
    for name, rule, needs, check in (
        (
            "reads-back",
            "load returns every record as it was appended, in seq order",
            None,
            _reads_back,
        ),
        ("repeat", "appending a stored event again changes nothing", None, _repeats),
        ("conflict", "a different event at a taken seq is a LogError", None, _conflicts),
        ("gap", "a negative seq and one past the end are LogErrors", None, _gaps),
        ("names-its-run", "a run_started must name the run it is written to", None, _names_its_run),
        (
            "version",
            "a record of another schema version is a LogError",
            None,
            _refuses_other_versions,
        ),
        ("exact", "a record is stored exactly, or refused", None, _exactly_or_not_at_all),
        ("runs-apart", "two run ids never share a log", None, _runs_apart),
        ("one-winner", "of two writers at one seq, one wins and one is told so", None, _one_winner),
        ("cancelled", "a cancelled append can be retried", None, _cancelled),
        ("agent", "an agent pauses, resumes and reopens a run from it", None, _drives_an_agent),
        ("lease", "one caller at a time holds a run's lease", "lease", _one_driver),
        ("load-after", "load_after returns the records past a seq", "load_after", _reads_after),
        ("unfinished", "unfinished lists the open runs in order", "unfinished", _lists_unfinished),
    )
)
