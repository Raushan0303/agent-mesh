"""Kill an agent with ``SIGKILL`` again and again, resume it each time, and check the world.

One trial is one run of the agent in ``world.py``. A child process drives it; the harness kills
that process, starts another that continues the run, and in the end reads the run's log and the
outside world's books and lists everything that is wrong:

* a side effect that happened twice, or that no record of the log explains;
* a charge under a key that is not the call's own, or two keys for one charge;
* a record that ``append`` had acknowledged and the log no longer holds;
* a log that does not load, does not fold, or did not end with an answer;
* a final answer that is not what the tool results, checked against the books, add up to;
* a finished run that calls anything when it is opened again.

Kills come in two kinds. ``--runs N`` kills each run 1 to 4 times at random moments, wherever the
process happens to be (in a write, a sync, a tool, the model call). ``--points`` kills one run
at each of the numbered places between two steps in turn (``world.Points``), so every crash
point of the script is tried, once each. At most 4 kills, because the fifth request of one turn
without a reply ends a run by design (``MODEL_ATTEMPTS``).

    python -m tests.chaos.harness --journal jsonl --journal sqlite --runs 1000 --points

prints two lines per journal, the second with the 95% upper bound on the share of runs that go
wrong, and exits 1 when any did. ``--checks`` gives each side effect a check of its own
(``tool(verify=...)``), and ``--rivals`` starts two processes after each kill, which then drive
the run at the same time. ``--family`` kills another agent, one that runs a second agent as a tool,
summarizes its old turns and has its limit raised (``family.py``). ``--scans`` is another kind of trial: open runs, of which one kills
every recovery scan that drives it (``scans.py``). The tests in ``test_kill.py`` run it, and so does CI. The kill moments
come from ``--seed``; where a kill lands still depends on the machine.

It needs ``fork`` (POSIX). The harness has one thread and opens no journal itself, so a fork is
a clean copy, and starting a process costs a millisecond instead of an import of everything.
Every process it kills is its own child, by its process id, before it has waited for it, so
that id cannot have passed to another process.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
import select
import shutil
import signal
import sys
import tempfile
import time
import traceback
from collections import Counter
from collections.abc import Callable, Coroutine
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from meshloop import Agent, ReplayError, StopReason
from meshloop.events import Event, ModelRequested, RunStarted, ToolFinished, ToolStarted
from meshloop.journal import JsonlJournal, LeasingJournal
from meshloop.journal_sqlite import SqliteJournal
from meshloop.state import RunState
from meshloop.tools import idempotency_key
from tests.chaos import family, scans
from tests.chaos.world import (
    ORDERS,
    REFUND,
    Points,
    World,
    asked,
    digest,
    done,
    drive,
    make_agent,
    not_done,
)

MOST_KILLS = 4  # see above: a fifth lost model call of one turn ends the run by design
STORAGE_RETRIES = 3  # broken connections one Postgres run may survive; a file's journal has none
HANG_S = 60.0  # a child still running after this is a hang, which is a failure too
POINTS, RANDOM, SCANS = "points", "random", "scans"  # the kinds of kills
POSTGRES = "MESHLOOP_CHAOS_POSTGRES"  # the application role's connection string
POSTGRES_SCHEMA = "MESHLOOP_CHAOS_SCHEMA"


def open_journal(kind: str, folder: Path) -> LeasingJournal:
    """The journal under test, as a worker process would open it. No full fsync on macOS: it
    guards against a power cut, and SIGKILL never loses what the operating system was given."""
    if kind == "jsonl":
        return JsonlJournal(folder / "runs", full_fsync=False)
    if kind == "sqlite":
        return SqliteJournal(folder / "runs.db", full_fsync=False)
    if kind == "postgres":
        from meshloop.journal_postgres import PostgresJournal

        # A lease outlives its killed holder here, so a short one keeps a trial short.
        return PostgresJournal(
            os.environ[POSTGRES],
            schema=os.environ[POSTGRES_SCHEMA],
            lease_ttl=1.0,
            renew_every=0.25,
            lock_timeout=0.5,
        )
    raise ValueError(f"no journal is called {kind!r}")


# ---- the processes ----------------------------------------------------------------------------


@dataclass
class Child:
    """A process that drives or checks the run. ``pipe`` says when it reaches the crash point
    it was told to stop at (a byte), and when it has ended (end of file)."""

    pid: int
    pipe: int

    def wait(self, seconds: float) -> str:
        """'ended', 'at its point', or 'running' when neither came within ``seconds``."""
        ready, _, _ = select.select([self.pipe], [], [], seconds)
        if not ready:
            return "running"
        return "at its point" if os.read(self.pipe, 1) else "ended"

    def kill(self) -> None:
        os.kill(self.pid, signal.SIGKILL)

    def reap(self) -> int:
        """Wait for the process to be gone, and return its exit status."""
        _, status = os.waitpid(self.pid, 0)
        os.close(self.pipe)
        return os.waitstatus_to_exitcode(status)


def start(work: Callable[[int], None], errors: Path) -> Child:
    """Run ``work(pipe)`` in a new process, which ends with it."""
    ours, theirs = os.pipe()
    pid = os.fork()
    if pid:
        os.close(theirs)
        return Child(pid, ours)
    status = 1
    try:
        os.close(ours)
        # What the agent logs (it warns about a call it starts again) goes to a file, not into
        # the report.
        log = os.open(errors, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
        os.dup2(log, 2)
        work(theirs)
        status = 0
    except BaseException:
        traceback.print_exc()
        sys.stderr.flush()
    finally:
        os._exit(status)  # never back into the harness's own code


@dataclass
class Trial:
    """One run of the agent, in a folder of its own."""

    kind: str
    folder: Path
    run_id: str
    blind_email: bool = False
    checks: bool = False
    rivals: bool = False
    kills: int = 0
    cut_off: int = 0  # starts of a side effect that a kill left without a result
    broken: int = 0  # storage failures the run was continued after
    asked: int = 0  # how often a person had to say what a cut-off call did
    seen: dict[str, int] = field(default_factory=dict)  # what else the run went through

    def _drive(self, stop_at: int) -> Child:
        def work(pipe: int) -> None:
            points = Points(stop_at=stop_at, pipe=pipe)
            asyncio.run(self.play(World(self.folder), points))

        return start(work, self.folder / "stderr")

    async def play(self, world: World, points: Points) -> None:
        """What a process that drives the run does."""
        agent = self.agent(world, open_journal(self.kind, self.folder), points)
        retries = STORAGE_RETRIES if self.kind == "postgres" else 0
        await drive(agent, world, self.run_id, storage_retries=retries, rival=self.rivals)

    async def check(self) -> dict[str, Any]:
        return await check(self)

    def agent(self, world: World, journal: LeasingJournal, points: Points) -> Agent:
        return make_agent(world, journal, points, blind_email=self.blind_email, checks=self.checks)

    def _advance_together(self) -> bool:
        """Two processes drive the run to its end at the same time. False: one of them failed."""
        both = [self._drive(0), self._drive(0)]
        ended = []
        for child in both:
            if child.wait(HANG_S) != "ended":
                child.kill()
            ended.append(child.reap() == 0)
        return all(ended)

    def advance(self, *, kill_after: float = HANG_S, stop_at: int = 0) -> str:
        """Drive the run in a new process and kill it after ``kill_after`` seconds, or as soon
        as it reaches point ``stop_at``: 'killed', 'ended' or 'failed'."""
        child = self._drive(stop_at)
        found = child.wait(kill_after)
        if found == "ended":
            return "ended" if child.reap() == 0 else "failed"
        child.kill()
        child.reap()
        if found == "running" and kill_after >= HANG_S:
            return "failed"
        self.kills += 1
        return "killed"

    def finish(self) -> list[str]:
        """Drive the run to its end without killing it, and return what is wrong with it."""
        wrong: list[str] = []
        if self.rivals and not self._advance_together():
            wrong.append(f"a process stopped with an error: {self._last_words()}")
        if self.advance() != "ended":  # after the rivals too: one of them may have failed
            return [*wrong, f"the run could not be finished: {self._last_words()}"]
        verdict = self.folder / "verdict"

        def work(pipe: int) -> None:
            verdict.write_text(json.dumps(asyncio.run(self.check())))

        if start(work, self.folder / "stderr").reap() != 0:
            return [f"the run could not be checked: {self._last_words()}"]
        found = json.loads(verdict.read_text())
        self.cut_off = found["cut_off"]
        self.seen = found.get("seen", {})
        self.broken = len(World(self.folder).read("storage"))
        self.asked = sum(len(calls) for calls in World(self.folder).read("person"))
        return wrong + list(found["wrong"])

    def _last_words(self) -> str:
        path = self.folder / "stderr"
        lines = path.read_text().splitlines() if path.exists() else []
        return " | ".join(lines[-3:]) or "it hung"


class FamilyTrial(Trial):
    """One run of the agent of ``family.py``, with the runs of the agent it runs as a tool."""

    async def play(self, world: World, points: Points) -> None:
        shop = self.shop(world, open_journal(self.kind, self.folder), points)
        retries = STORAGE_RETRIES if self.kind == "postgres" else 0
        await family.drive(shop, world, self.run_id, storage_retries=retries)

    async def check(self) -> dict[str, Any]:
        world, journal = World(self.folder), open_journal(self.kind, self.folder)
        shop = self.shop(world, journal, Points())
        return await family.check(world, journal, self.run_id, shop)

    def shop(self, world: World, journal: LeasingJournal, points: Points) -> family.Shop:
        return family.open_shop(
            world, journal, points, blind_email=self.blind_email, checks=self.checks
        )


# ---- the check --------------------------------------------------------------------------------


async def check(trial: Trial) -> dict[str, Any]:
    """``wrong``: everything that is wrong with a run that has ended (see the module's list).
    ``cut_off``: how many starts of a side effect its log holds without a result of their own,
    which shows that the kills landed where they matter."""
    world = World(trial.folder)
    records = await open_journal(trial.kind, trial.folder).load(trial.run_id)
    events = [record.event for record in records]
    state = RunState.from_events(events)
    wrong: list[str] = []
    if state.finished is None or state.finished.stop_reason is not StopReason.ANSWER:
        wrong.append(f"the run ended with {state.finished}")
    stored = {record.seq: digest(record) for record in records}
    lost = {seq for seq, seen in world.read("acknowledged") if stored.get(seq) != seen}
    if lost:
        wrong.append(f"acknowledged records lost or changed: {sorted(lost)}")

    # The keys: each charge has one, the first copy's, made from the run's own nonce.
    started = events[0]
    assert isinstance(started, RunStarted)
    for order in range(1, ORDERS + 1):
        key = idempotency_key(trial.run_id, f"charge-{order}-a", started.nonce)
        used = {used for charged, used in world.read("charge") if charged == order}
        if not used <= {key}:
            wrong.append(f"charge {order} went out under {len(used)} keys, or a wrong one")
    # No side effect twice, and none that the log did not announce first.
    announced = Counter(e.name for e in events if isinstance(e, ToolStarted))
    for name in ("email", "refund"):
        for order, times in Counter(entry[0] for entry in world.read(name)).items():
            if times > 1:
                wrong.append(f"{name} {order} happened {times} times")
    for name in ("email", "refund", "charge"):
        if len(world.read(name)) > announced[name]:
            wrong.append(f"{name} happened more often than the log says it started")
    if len(world.read("model")) > sum(isinstance(e, ModelRequested) for e in events):
        wrong.append("the model was called more often than the log says")

    expected = expected_answer(events, world)
    if state.finished is not None and state.finished.answer != "\n".join(expected):
        wrong.append(f"the answer is {state.finished.answer!r}, not {expected!r}")
    if sum(isinstance(e, ToolFinished) for e in events) != len(expected):
        wrong.append("some call has no result, or more than one")

    returned = sum(isinstance(e, ToolFinished) and not (e.reported or e.verified) for e in events)
    lookups = sum(isinstance(e, ToolFinished) and e.name == "lookup" for e in events)
    cut_off = sum(announced.values()) - (returned - lookups)
    return {"wrong": wrong + await _reopen(trial, world), "cut_off": cut_off}


def expected_answer(events: list[Event], world: World) -> list[str]:
    """The lines of the right answer: every call's result, in order, as the books say it went.

    One case needs the log as well. A charge that was cut off three times before it reached the
    payment service waits for a person, who looks and says, rightly, that it did not happen.
    Then its copy runs and the charge does happen, once. That report was true when it was made,
    so it stays the right result of the first copy. The same goes for a tool's check, whose
    "did not happen" the model reads as an error."""
    verified = {e.call_id for e in events if isinstance(e, ToolFinished) and e.verified}
    lines = []
    for asked_call in (c for turn in range(1, REFUND + 1) for c in asked(turn)):
        name, order = asked_call.name, json.loads(asked_call.arguments)["order"]
        happened = any(entry[0] == order for entry in world.read(name))
        if happened and _copy_ran_after_a_report(events, asked_call.id, not_done(name, order)):
            happened = False
        failed = "Error (did_not_happen): " if asked_call.id in verified else ""
        ending = done(name, order) if happened else failed + not_done(name, order)
        lines.append(f"{asked_call.id}: {ending}")
    return lines


def _copy_ran_after_a_report(events: list[Event], call_id: str, said: str) -> bool:
    """Whether a person, or the tool's check, said ``said`` of this charge before its copy, the
    ``-b`` of its ``-a``, was first started."""
    copy = call_id.removesuffix("-a") + "-b"
    for event in events:
        if isinstance(event, ToolStarted) and event.call_id == copy:
            return False
        if not isinstance(event, ToolFinished) or event.call_id != call_id:
            continue
        if event.reported or event.verified:
            started = any(isinstance(e, ToolStarted) and e.call_id == copy for e in events)
            return event.output.endswith(said) and started
    return False


async def _reopen(trial: Trial, world: World) -> list[str]:
    """A finished run is answered from its log: opening it again must change no book."""
    before = {book: world.read(book) for book in ("model", "lookup", "charge", "email", "refund")}
    journal = open_journal(trial.kind, trial.folder)
    agent = trial.agent(world, journal, Points())
    try:
        again = await agent.arun(run_id=trial.run_id)
    except ReplayError as exc:
        return [f"the finished run could not be opened again: {exc}"]
    after = {book: world.read(book) for book in before}
    return [] if again.finished and after == before else ["opening the finished run did work"]


# ---- many trials ------------------------------------------------------------------------------


@dataclass
class Report:
    kind: str
    how: str
    runs: int = 0  # the runs that were killed at least once: only they say anything
    kills: int = 0
    cut_off: int = 0
    broken: int = 0
    asked: int = 0
    seen: dict[str, int] = field(default_factory=dict)
    failures: list[str] = field(default_factory=list)  # one line per run that went wrong
    seconds: float = 0.0

    def add(self, name: str, trial: Trial, wrong: list[str]) -> None:
        if not (trial.kills or wrong):
            return
        self.runs += 1
        self.kills += trial.kills
        self.cut_off += trial.cut_off
        self.broken += trial.broken
        self.asked += trial.asked
        for what, count in trial.seen.items():
            self.seen[what] = self.seen.get(what, 0) + count
        if wrong:
            self.failures.append(f"{self.kind}, {name}: " + "; ".join(wrong))

    def line(self) -> str:
        """The bound is for the random kills alone: it takes independent trials, and the crash
        points are a list that was gone through once."""
        went = f"{len(self.failures)} runs went wrong"
        if self.how == SCANS:
            text = f"{self.runs} open runs, and {self.kills} scans killed by one of them: {went}"
        elif self.how == POINTS:
            text = f"a run killed at each of {self.runs} crash points: {went}"
        else:
            bound = upper_bound(len(self.failures), self.runs)
            text = (
                f"{self.runs} runs killed {self.kills} times at random moments: {went}; 95% "
                f"upper bound on the share that does: {bound:.2%}"
            )
        broken = f"{self.broken} broken connections retried; " if self.broken else ""
        seen = "".join(f"{count} {what}; " for what, count in self.seen.items())
        return (
            f"chaos: {self.kind}: {text} ({seen}the kills cut {self.cut_off} side effects off, and a "
            f"person was asked about {self.asked}; {broken}{self.seconds:.0f} s)"
        )


def upper_bound(failures: int, trials: int, confidence: float = 0.95) -> float:
    """The exact (Clopper-Pearson) one-sided upper bound on a failure rate: the largest rate at
    which ``failures`` or fewer in ``trials`` would still happen 1 time in 20. With no failure
    it is ``1 - 0.05 ** (1 / trials)``: 0.30% after 1,000 trials."""
    if failures >= trials:
        return 1.0

    def at_most(rate: float) -> float:  # P(X <= failures), X binomial, built up term by term
        term = (1 - rate) ** trials
        total = term
        for k in range(failures):
            term *= (trials - k) / (k + 1) * rate / (1 - rate)
            total += term
        return total

    low, high = 0.0, 1.0
    for _ in range(60):
        middle = (low + high) / 2
        low, high = (middle, high) if at_most(middle) > 1 - confidence else (low, middle)
    return high


@dataclass(frozen=True)
class Setup:
    """How every run of a set is made (see the options of ``main``)."""

    blind_email: bool = False
    checks: bool = False
    rivals: bool = False
    family: bool = False


def one_trial(
    report: Report, base: Path, name: str, kills: Callable[[Trial], None], setup: Setup
) -> None:
    folder = Path(tempfile.mkdtemp(prefix=f"{report.kind}-", dir=base))
    trial = (FamilyTrial if setup.family else Trial)(
        report.kind,
        folder,
        f"chaos-{folder.name}",
        blind_email=setup.blind_email,
        checks=setup.checks,
        rivals=setup.rivals,
    )
    kills(trial)
    wrong = trial.finish()
    report.add(name, trial, wrong)
    if not wrong:  # a run that went wrong keeps its log, its books and its stderr
        shutil.rmtree(folder)


def whole_run_s(kind: str, base: Path, setup: Setup) -> float:
    """How long a run takes when nobody kills it, for choosing kill moments inside it. The
    fastest of five: timed once, on a machine that was busy for that second, a run seems so long
    that most kills come after its end and say nothing."""
    report, took = Report(kind, RANDOM), []

    def nobody(trial: Trial) -> None:
        begun = time.monotonic()
        trial.advance()
        took.append(time.monotonic() - begun)

    for _ in range(5):
        one_trial(report, base, "a run nobody kills", nobody, Setup(family=setup.family))
    if report.failures:
        raise SystemExit(f"a run that nobody kills already goes wrong: {report.failures[0]}")
    return min(took)


def random_kills(report: Report, base: Path, runs: int, seed: int, setup: Setup) -> None:
    """``runs`` runs, each killed 1 to 4 times: the first time somewhere in a whole run, then
    somewhere in the first half of one, since what is left to do gets shorter. A run that ended
    before its first kill says nothing, so another takes its place."""
    whole = whole_run_s(report.kind, base, setup)
    number = 0
    while report.runs < runs:
        number += 1
        if number > 10 * runs + 10:
            raise SystemExit(f"{report.kind}: most runs end before they can be killed")
        rng = random.Random(f"{seed}/{report.kind}/{number}")

        def kills(trial: Trial, rng: random.Random = rng) -> None:
            longest = whole
            for _ in range(rng.randint(1, MOST_KILLS)):
                if trial.advance(kill_after=rng.uniform(0, longest)) != "killed":
                    return  # it ended before the kill, or failed: finish() finds out which
                longest = whole / 2

        one_trial(report, base, f"seed {seed}, run {number}", kills, setup)


def every_point(report: Report, base: Path, setup: Setup) -> None:
    """One run for each crash point, killed there, until a run ends before reaching its point."""
    point, reached = 0, True
    while reached:
        point += 1
        found: list[str] = []

        def kills(trial: Trial, point: int = point, found: list[str] = found) -> None:
            found.append(trial.advance(stop_at=point))

        one_trial(report, base, f"point {point}", kills, setup)
        reached = found == ["killed"]


def killed_scans(report: Report, base: Path) -> None:
    """Scan until a scan survives, as a worker that is started again after each death does. The
    healthy runs must be finished by then, and the one that kills must be named, not driven."""
    folder = Path(tempfile.mkdtemp(prefix=f"{report.kind}-scans-", dir=base))

    def journal() -> LeasingJournal:
        return open_journal(report.kind, folder)

    def in_a_process(work: Callable[[], Coroutine[Any, Any, object]]) -> int:
        def run(pipe: int) -> None:
            (folder / "found").write_text(json.dumps(asyncio.run(work())))

        return start(run, folder / "stderr").reap()

    if in_a_process(lambda: scans.leave_open(journal())) != 0:
        raise SystemExit(f"the open runs could not be made: {(folder / 'stderr').read_text()}")
    report.runs = len(scans.RUNS)
    while in_a_process(lambda: scans.scan_once(journal())) != 0:
        report.kills += 1
        if report.kills == scans.MOST_SCANS:
            report.failures.append(f"{report.kind}: every one of {report.kills} scans was killed")
            break
    if in_a_process(lambda: scans.still_open(journal())) != 0:
        raise SystemExit(f"the runs could not be read: {(folder / 'stderr').read_text()}")
    for run_id in json.loads((folder / "found").read_text()):
        if run_id != scans.DEADLY:
            report.failures.append(f"{report.kind}, run {run_id}: a healthy run was never finished")


def main(arguments: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--journal", action="append", choices=["jsonl", "sqlite", "postgres"])
    parser.add_argument("--runs", type=int, default=0, help="runs killed at random moments")
    parser.add_argument("--points", action="store_true", help="one run killed at every point")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--dir", type=Path, help="keep the runs that went wrong in this folder")
    parser.add_argument(
        "--blind-email", action="store_true", help="plant a bug, to see the harness catch it"
    )
    parser.add_argument("--checks", action="store_true", help="each side effect has a check")
    parser.add_argument(
        "--rivals", action="store_true", help="two processes drive each killed run at once"
    )
    parser.add_argument(
        "--scans", action="store_true", help="an open run that kills every scan driving it"
    )
    parser.add_argument(
        "--family", action="store_true", help="an agent that runs another one (family.py)"
    )
    parser.add_argument("--json", type=Path, help="write the reports to this file too")
    options = parser.parse_args(arguments)
    if options.family and options.rivals:
        parser.error("--family has no --rivals: its driver answers alone")
    setup = Setup(options.blind_email, options.checks, options.rivals, options.family)
    reports: list[Report] = []
    base = Path(tempfile.mkdtemp(prefix="meshloop-chaos-", dir=options.dir))
    failed = False
    for kind in options.journal or ["jsonl", "sqlite"]:
        chosen = {POINTS: options.points, RANDOM: options.runs, SCANS: options.scans}
        for how in [how for how, wanted in chosen.items() if wanted]:
            report, begun = Report(kind, how), time.monotonic()
            if how == POINTS:
                every_point(report, base, setup)
            elif how == SCANS:
                killed_scans(report, base)
            else:
                random_kills(report, base, options.runs, options.seed, setup)
            report.seconds = time.monotonic() - begun
            print(report.line(), flush=True)
            for failure in report.failures[:10]:
                print(f"  {failure}", flush=True)
            failed = failed or bool(report.failures)
            reports.append(report)
    if options.json is not None:
        options.json.write_text(json.dumps([asdict(report) for report in reports]))
    if failed:
        print(f"the runs that went wrong are kept in {base}", flush=True)
    else:
        shutil.rmtree(base)
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
