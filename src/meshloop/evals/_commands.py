"""The ``replay``, ``golden``, ``label-sheet`` and ``calibrate`` commands of
``python -m meshloop.evals``.

The first two load your agent by name (``shop.agent:make``: an ``Agent``, or a function that returns
one) and never let it call anything: see ``replay.py``.
The other two are about a judge: see ``calibration.py``.
"""

from __future__ import annotations

import argparse
import asyncio
import importlib
import inspect
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from .._redact import redact
from ..agent import Agent
from ..errors import ConfigError
from ..events import Record
from ..journal import Journal, JsonlJournal
from ..journal_sqlite import SqliteJournal
from .calibration import calibrate, label_sheet, load_labels, save_text
from .golden import Golden
from .replay import Replay, areplay
from .report import Report
from .suite import Case, Suite

_NO_KEY = "A replay sends nothing, so where a provider only wants its API key to be set, any value will do"


def add_commands(commands: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    replaying = commands.add_parser(
        "replay", help="replay golden cases, or runs of a journal, on the agent of today, for free"
    )
    replaying.add_argument("cases", nargs="*", help="golden cases, or folders of them")
    _add_agent(replaying)
    replaying.add_argument("--journal", metavar="WHERE", help=_JOURNAL_HELP)
    replaying.add_argument(
        "--run", action="append", default=[], metavar="ID", help="a run of the journal to replay"
    )
    replaying.add_argument(
        "--update",
        action="store_true",
        help="write the requests of today into each golden case whose recorded replies still fit",
    )
    replaying.set_defaults(command=_replay)

    recording = commands.add_parser(
        "golden", help="make a golden case of a run that a journal holds"
    )
    recording.add_argument("out", help="the file to write, such as tests/golden/refund.json")
    _add_agent(recording)
    recording.add_argument("--journal", metavar="WHERE", help=_JOURNAL_HELP)
    recording.add_argument("--run", required=True, metavar="ID", help="the run to keep")
    recording.add_argument("--note", default="", help="what the case is there for")
    recording.add_argument(
        "--scrub",
        metavar="MODULE:NAME",
        help="a function from text to text that takes personal data out of the log",
    )
    recording.set_defaults(command=_record)

    sheet = commands.add_parser(
        "label-sheet", help="write the trials a judge graded as CSV, for a person to grade"
    )
    sheet.add_argument("report")
    _add_judge(sheet)
    sheet.add_argument("--out", required=True, metavar="FILE", help="the CSV file to write")
    sheet.add_argument(
        "--suite",
        metavar="MODULE:NAME",
        help="the suite, or a function that returns it, to show what the agent was asked",
    )
    sheet.set_defaults(command=_label_sheet)

    against = commands.add_parser(
        "calibrate", help="compare a judge's verdicts with a person's labels"
    )
    against.add_argument("report")
    against.add_argument("labels", help="the filled-in sheet: columns case, trial, key and passed")
    _add_judge(against)
    against.add_argument(
        "--accept-unkeyed",
        action="store_true",
        help="take labels without a key, that is, vouch for it that they are of this report's "
        "answers and not of an earlier run's",
    )
    against.add_argument("--out", metavar="FILE", help="also write the result as JSON")
    against.set_defaults(command=_calibrate)


_JOURNAL_HELP = (
    "a JsonlJournal's folder, a SqliteJournal's file, or MODULE:NAME of a journal or a function "
    "that returns one (default: the agent's own)"
)


def _add_agent(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--agent",
        required=True,
        metavar="MODULE:NAME",
        help="the agent, or a function without arguments that returns it",
    )


def _add_judge(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--judge", metavar="NAME", help="its name (default: the report's only one)")


def _replay(args: argparse.Namespace) -> int:
    paths = list(_files(args.cases))
    if not paths and not args.run:
        raise ConfigError("nothing to replay: name golden cases, or runs of a journal with --run")
    if args.update and args.run:
        raise ConfigError("--update writes golden cases, and --run names none")
    agent = _agent(args.agent)
    found: list[Replay] = []
    for path in paths:
        golden = Golden.load(path)
        found.append(golden.replay(agent))
        print(found[-1].text())
        if args.update and not found[-1].ok:
            golden.rebase(agent).save(path)
            print(f"  updated {path}: review the change, and commit it")
    with _journal(args.journal, agent) as journal:
        for run_id in args.run:
            records = asyncio.run(_load(journal, run_id))
            found.append(asyncio.run(areplay(agent, records)))
            print(found[-1].text())
    changed = sum(not replayed.ok for replayed in found)
    print(f"{len(found) - changed} of {len(found)} replayed as recorded")
    return 1 if changed and not args.update else 0


def _record(args: argparse.Namespace) -> int:
    out = Path(args.out)
    if out.exists():
        raise ConfigError(f"{out} exists: delete it first if this run is to take its place")
    scrub = None if args.scrub is None else _named(args.scrub)
    agent = _agent(args.agent)
    with _journal(args.journal, agent) as journal:
        records = asyncio.run(_load(journal, args.run))
    golden = Golden.record(agent, records, name=out.stem, note=args.note, scrub=scrub)
    out.parent.mkdir(parents=True, exist_ok=True)
    golden.save(out)
    print(f"saved {out}: {len(golden.calls)} model calls. It holds what the run held: read it")
    print("before you commit it.")
    for place in golden.suspicious():
        print(f"  this looks like a secret: {place}")
    return 0


def _label_sheet(args: argparse.Namespace) -> int:
    out = Path(args.out)
    if out.exists():
        raise ConfigError(f"{out} exists: a sheet that somebody filled in is not written over")
    cases: Sequence[Case] = ()
    if args.suite is not None:
        suite = _made(args.suite, Suite)
        if not isinstance(suite, Suite):
            raise ConfigError(f"--suite {args.suite} gives {type(suite).__name__}, not a Suite")
        cases = suite.cases
    save_text(out, label_sheet(Report.load(args.report), judge=args.judge, cases=cases))
    print(f'saved {out}: write yes or no under "passed", without looking at the report')
    return 0


def _calibrate(args: argparse.Namespace) -> int:
    found = calibrate(
        Report.load(args.report),
        load_labels(args.labels),
        judge=args.judge,
        accept_unkeyed=args.accept_unkeyed,
    )
    print(found.text())
    if args.out is not None:
        save_text(args.out, found.model_dump_json(indent=1) + "\n")
    return 0


async def _load(journal: Journal, run_id: str) -> list[Record]:
    records = await journal.load(run_id)
    if not records:
        raise ConfigError(f"the journal has no run {run_id!r}")
    return records


def _files(cases: Sequence[str]) -> Iterator[Path]:
    """The golden cases named. An empty folder is an error: a check of nothing always passes."""
    for name in cases:
        path = Path(name)
        inside = sorted(path.glob("*.json")) if path.is_dir() else [path]
        if not inside:
            raise ConfigError(f"there is no golden case (*.json) in {path}")
        yield from inside


def _agent(spec: str) -> Agent:
    try:
        agent = _made(spec, Agent)
    except ConfigError as exc:
        raise ConfigError(f"--agent {spec}: {exc}. {_NO_KEY}") from exc
    if not isinstance(agent, Agent):
        raise ConfigError(f"--agent {spec} gives {type(agent).__name__}, not an Agent")
    return agent


@contextmanager
def _journal(where: str | None, agent: Agent) -> Iterator[Journal]:
    """The journal to read, closed afterwards when it was opened here."""
    if where is None:
        yield agent.journal
        return
    path = Path(where)
    if path.exists():
        opened = JsonlJournal(path) if path.is_dir() else SqliteJournal(path)
        try:
            yield opened
        finally:
            opened.close()
        return
    if ":" not in where:
        raise ConfigError(f"--journal {where}: there is no such folder or file")
    journal = _made(where, Journal)
    if not isinstance(journal, Journal):
        raise ConfigError(f"--journal {where} gives {type(journal).__name__}, not a journal")
    yield journal


def _made(spec: str, kind: type) -> Any:
    """What ``spec`` names, or what it returns when it is a function that makes one."""
    found = _named(spec)
    if not callable(found) or (isinstance(found, kind) and not inspect.isclass(found)):
        return found
    with _errors_named(spec):
        return found()


def _named(spec: str) -> Any:
    """The object that ``package.module:name`` names."""
    module, _, name = spec.partition(":")
    if not module or not name:
        raise ConfigError(f"{spec!r} is not MODULE:NAME, such as shop.agent:make")
    with _errors_named(spec):
        try:
            found: Any = importlib.import_module(module)
            for part in name.split("."):
                found = getattr(found, part)
        except (ImportError, AttributeError) as exc:
            raise ConfigError(f"cannot find {spec}: {exc}") from None
    return found


@contextmanager
def _errors_named(spec: str) -> Iterator[None]:
    """Whatever the user's code ends with (a missing variable, a ``sys.exit(1)``) as an error of
    the command: Python would exit with 1, and that is this command's "it changed"."""
    try:
        yield
    except ConfigError:
        raise
    except (Exception, SystemExit) as exc:
        raise ConfigError(f"{spec} raised {type(exc).__name__}: {redact(str(exc))}") from exc
