"""What does each protection of the runtime do? Switch it off, and run the chaos suite again.

For each protection below this script copies the package and the chaos suite to a temporary
folder, takes the protection out of the copy, and runs the harness there. The working tree is
never changed. It prints the table of DESIGN.md, "What each protection is for":

    python -m tests.chaos.ablation                      # every row, in about ten minutes
    python -m tests.chaos.ablation --only "the lease"   # the rows whose name contains it

``scripts/mutants.py`` asks another question of similar edits: does some test notice? Here the
question is what the outside world would see: a second email, a card charged under two keys, a run
that nobody can finish. Two layers can guard one thing, so a row that switches one of them off
may show no harm. Then the row that switches off both says what the pair is for.

It exits 1 when the suite goes wrong with everything on, when an edit no longer fits its file, or
when a row that is expected to do harm does none (or the other way round).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
AGENT = "src/meshloop/agent.py"
JOURNAL = "src/meshloop/journal.py"
SQLITE = "src/meshloop/journal_sqlite.py"
RECOVERY = "src/meshloop/recovery.py"
POINTS = ("--points",)
RIVALS = ("--points", "--rivals")
CHECKS = ("--points", "--checks")
SCANS = ("--scans",)
# What went wrong, without the numbers and the names of one run.
KINDS = (
    (r"(email|refund) \d+ happened \d+ times", "a side effect happened twice"),
    (r"charge \d+ went out under", "a charge went out under a wrong key, or two"),
    (r"happened more often than the log says", "a side effect the log does not know about"),
    (r"the model was called more often", "a model call the log does not know about"),
    (r"acknowledged records lost", "an acknowledged record was lost"),
    (r"a process stopped with an error", "a worker stopped with an error"),
    (r"could not be (finished|checked)", "a run could not be finished"),
    (r"the answer is", "a wrong final answer"),
    (r"has no result, or more than one", "a call without exactly one result"),
    (r"healthy run was never finished", "a healthy run was never finished"),
    (r"scans was killed", "every scan was killed"),
    (r"the run ended with", "a run ended without an answer"),
    (r"opening the finished run|opened again", "a finished run did work again"),
)


@dataclass(frozen=True)
class Edit:
    """``old`` becomes ``new`` in ``path``; ``old`` must be there exactly once."""

    path: str
    old: str
    new: str


@dataclass(frozen=True)
class Protection:
    """One row. ``name``: what is switched off. ``how``: the harness's options, chosen so that the
    protection has something to protect against. ``harm``: whether runs go wrong without it."""

    name: str
    how: tuple[str, ...]
    edits: tuple[Edit, ...]
    harm: bool = True


_LEASE = Edit(
    AGENT,
    "        if isinstance(self.journal, LeasingJournal):\n            return self.journal.lease",
    "        if False:\n            return self.journal.lease",
)
_ONE_WRITER = (
    Edit(JOURNAL, "        if existing[record.seq].event != record.event:", "        if False:"),
    Edit(JOURNAL, "    if size != expected:\n", "    if False:\n"),
    Edit(
        SQLITE,
        "            if record.seq < count:\n                self._confirm(conn, run_id, record)\n",
        "            if record.seq < count:\n",
    ),
)
_NO_LIMIT = Edit(
    RECOVERY,
    "            if before >= self.limit:\n",
    "            if False:\n",
)
_IN_ORDER = (
    Edit(
        RECOVERY,
        "one(run_id, firsts[run_id])) for run_id in firsts}\n",
        "one(run_id, firsts[run_id])) for run_id in ()}\n",
    ),
    Edit(RECOVERY, "        for pickup in firsts.values():\n", "        for pickup in ():\n"),
    Edit(
        RECOVERY,
        "        order = [*sorted(suspects, key=lambda r: (suspects[r], r)), *late]\n        if order:\n",
        "        order, suspects = [*firsts, *late], dict.fromkeys(mine, 0)\n        if order:\n",
    ),
)

PROTECTIONS = (
    Protection("nothing", POINTS, (), harm=False),
    Protection("nothing, with two processes on one run", RIVALS, (), harm=False),
    Protection(
        "a side effect's start is logged before it runs (`tool_started`)",
        POINTS,
        (
            Edit(
                AGENT,
                "            if tool is not None and tool.side_effect and not waited:\n",
                "            if False:\n",
            ),
        ),
    ),
    Protection(
        "a cut-off side effect waits for a person",
        POINTS,
        (
            Edit(
                AGENT,
                "or not (self._idempotent(c) and state.starts_in_vain(c.id) < IDEMPOTENT_ATTEMPTS)",
                "or not (state.starts_in_vain(c.id) < IDEMPOTENT_ATTEMPTS)",
            ),
        ),
    ),
    Protection(
        "a call that starts again keeps its idempotency key",
        POINTS,
        (
            Edit(
                AGENT,
                "            return logged.idempotency_key\n",
                '            return f"{logged.idempotency_key}/{self.state.attempts[call.id]}"\n',
            ),
        ),
    ),
    Protection(
        "two copies of one idempotent call share a key",
        POINTS,
        (
            Edit(
                AGENT,
                "            owner = self._first_copies[turn].get(call.id, call)\n",
                "            owner = call\n",
            ),
        ),
    ),
    Protection(
        "a model call is logged before it is sent (`model_requested`)",
        POINTS,
        (
            Edit(
                AGENT,
                "        await run.append(\n            ModelRequested(",
                "        str(\n            ModelRequested(",
            ),
        ),
    ),
    Protection("the lease, with two processes on one run", RIVALS, (_LEASE,)),
    Protection(
        "the journal's rule of one event per place, with two processes on one run",
        RIVALS,
        _ONE_WRITER,
        harm=False,
    ),
    Protection(
        "both: the lease and that rule, with two processes on one run",
        RIVALS,
        (_LEASE, *_ONE_WRITER),
    ),
    Protection(
        "nothing, with a check for each side effect (`verify=`)",
        CHECKS,
        (),
        harm=False,
    ),
    Protection(
        "the check is asked before a person is",
        CHECKS,
        (
            Edit(
                AGENT,
                "        verdict = None if asked else await self.toolbox.verify(call, ctx)\n",
                "        verdict = None\n",
            ),
        ),
        harm=False,
    ),
    Protection("nothing, with a run that kills every scan", SCANS, (), harm=False),
    Protection(
        "a scan sets a run aside after 3 pickups",
        SCANS,
        (_NO_LIMIT,),
    ),
    Protection(
        "a scan drives the runs that may be to blame last",
        SCANS,
        _IN_ORDER,
        harm=False,
    ),
    Protection(
        "both: a scan drives the runs in order and sets none aside",
        SCANS,
        (_NO_LIMIT, *_IN_ORDER),
    ),
    Protection(
        "a record is synced to the disk before it counts (`fsync`)",
        POINTS,
        (
            Edit(JOURNAL, "        os.fsync(fd)\n", "        pass\n"),
            Edit(SQLITE, '"PRAGMA synchronous = FULL"', '"PRAGMA synchronous = OFF"'),
        ),
        harm=False,
    ),
)


@dataclass(frozen=True)
class Row:
    protection: Protection
    runs: int
    wrong: int
    kinds: tuple[tuple[str, int], ...]  # what went wrong, and in how many runs
    asked: int  # how often a person had to say what a cut-off call did
    broken: str = ""  # the harness's own output, when it could not do its work

    @property
    def as_expected(self) -> bool:
        return not self.broken and (self.wrong > 0) == self.protection.harm

    def line(self) -> str:
        what = "; ".join(f"{kind} ({count})" for kind, count in self.kinds) or "nothing"
        cells = (self.protection.name, f"{self.wrong} of {self.runs}", what, str(self.asked))
        return "| " + " | ".join(cells) + " |"


HEADER = (
    "| Switched off | Runs that went wrong | What went wrong (runs) | A person was asked |\n"
    "|---|:-:|---|:-:|"
)


def kinds_of(failure: str) -> set[str]:
    """What went wrong with one run, in the words of ``KINDS``."""
    return {kind for pattern, kind in KINDS if re.search(pattern, failure)} or {failure[:80]}


def switch_off(protection: Protection, tree: Path) -> None:
    """Take the protection out of the copy in ``tree``."""
    for edit in protection.edits:
        path = tree / edit.path
        text = path.read_text(encoding="utf-8")
        if text.count(edit.old) != 1:
            raise SystemExit(f"{protection.name}: its edit no longer fits {edit.path}")
        path.write_text(text.replace(edit.old, edit.new), encoding="utf-8")


def run_without(protection: Protection, journals: tuple[str, ...]) -> Row:
    """The chaos suite in a copy of the tree that lacks the protection."""
    with tempfile.TemporaryDirectory(prefix="meshloop-ablation-") as folder:
        tree = Path(folder)
        ignore = shutil.ignore_patterns("__pycache__")
        shutil.copytree(ROOT / "src", tree / "src", ignore=ignore)
        shutil.copytree(ROOT / "tests" / "chaos", tree / "tests" / "chaos", ignore=ignore)
        (tree / "tests" / "__init__.py").touch()
        switch_off(protection, tree)
        found = tree / "found.json"
        chosen = [word for journal in journals for word in ("--journal", journal)]
        path = os.pathsep.join([str(tree / "src"), str(tree)])
        ran = subprocess.run(
            [
                *(sys.executable, "-m", "tests.chaos.harness", *chosen, *protection.how),
                *("--dir", str(tree), "--json", str(found)),
            ],
            cwd=tree,
            env={**os.environ, "PYTHONPATH": path, "PYTHONDONTWRITEBYTECODE": "1"},
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        if not found.exists():
            return Row(protection, 0, 0, (), 0, broken=ran.stdout)
        reports = json.loads(found.read_text())
    failures = [failure for report in reports for failure in report["failures"]]
    kinds = Counter(kind for failure in failures for kind in kinds_of(failure))
    return Row(
        protection,
        runs=sum(report["runs"] for report in reports),
        wrong=len(failures),
        kinds=tuple(kinds.most_common()),
        asked=sum(report["asked"] for report in reports),
    )


def main(arguments: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--only", default="", help="the rows whose name contains this text")
    parser.add_argument("--journal", action="append", choices=["jsonl", "sqlite"])
    options = parser.parse_args(arguments)
    journals = tuple(options.journal or ("jsonl", "sqlite"))
    surprises = 0
    print(HEADER, flush=True)
    for protection in PROTECTIONS:
        if options.only not in protection.name:
            continue
        row = run_without(protection, journals)
        print(row.line(), flush=True)
        if not row.as_expected:
            surprises += 1
            print(row.broken or f"  not expected: harm={protection.harm}", file=sys.stderr)
    return int(surprises > 0)


if __name__ == "__main__":
    sys.exit(main())
