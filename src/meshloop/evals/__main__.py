"""The eval reports from a shell, for CI.

    python -m meshloop.evals show REPORT
    python -m meshloop.evals compare REPORT BASELINE [--max-drop 0.05] [--accept FILE] [--exact]
                                      [--accept-failing FILE] [--max-cost-rise 0.2]
    python -m meshloop.evals replay --agent MODULE:NAME GOLDEN...
    python -m meshloop.evals replay --agent MODULE:NAME --journal WHERE --run ID
    python -m meshloop.evals golden --agent MODULE:NAME --journal WHERE --run ID FILE
    python -m meshloop.evals label-sheet REPORT --out FILE [--judge NAME] [--suite MODULE:NAME]
    python -m meshloop.evals calibrate REPORT LABELS [--judge NAME] [--out FILE]

``compare`` exits 0 when the pass rate held, 1 when it dropped by more than ``--max-drop``
and by more than luck explains (the mean's or one case's), when a case went from every trial
passing to none, when a case changed or was removed and the accept file does not name it, when a
new or changed case passed no trial and the accept-failing file does not name it (or the report is
incomplete, or nothing could be compared), and 2 when a report or such a file cannot be read. It
prints the smallest drop it could have caught, and what a mean trial costs now and in the baseline;
with ``--max-cost-rise`` a cost that rose by more than that part of it fails too. ``--exact`` is for
an agent on a scripted model, whose results do not vary: any drop beyond ``--max-drop`` fails.
Each of the two files lists one case id per line; blank lines and lines starting with ``#`` are
skipped, so each entry can say why.

``golden`` keeps a run of a journal as a golden case, and ``replay`` plays golden cases, or runs
of a journal, on the agent of today: no model is called and no tool runs. ``replay`` exits 0 when
each one sends and does what was recorded, 1 when one does not, and 2 when one cannot be replayed or
the agent cannot be made. Every command exits 2 when it, or code of yours that it loads, raises.

``label-sheet`` writes the trials a judge graded as CSV for a person to grade, and ``calibrate``
says how the two agree. It exits 2 when there are too few labels to say, or when they are of other
answers than the report's.
"""

from __future__ import annotations

import argparse
import sys
import traceback
from collections.abc import Sequence
from pathlib import Path

from ..errors import ConfigError, LogError, ReplayError
from ._commands import add_commands
from .report import Report


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m meshloop.evals",
        description="Show and compare eval reports, and replay recorded runs.",
    )
    commands = parser.add_subparsers(required=True)
    show = commands.add_parser("show", help="print a report as a table")
    show.add_argument("report")
    show.set_defaults(command=_show)
    compare = commands.add_parser("compare", help="compare a report with a baseline")
    compare.add_argument("report")
    compare.add_argument("baseline")
    compare.add_argument(
        "--max-drop",
        type=float,
        default=0.0,
        help="the largest fall of the pass rate allowed, from 0 to 1 (default 0)",
    )
    compare.add_argument(
        "--accept",
        metavar="FILE",
        help="a file naming the changed or removed cases to accept, one case id per line",
    )
    compare.add_argument(
        "--accept-failing",
        metavar="FILE",
        help="a file naming the new or changed cases that are meant to pass no trial for now, "
        "one case id per line",
    )
    compare.add_argument(
        "--exact",
        action="store_true",
        help="the agent's results do not vary (a scripted model), so every drop is real",
    )
    compare.add_argument(
        "--max-cost-rise",
        type=float,
        metavar="PART",
        help="the largest rise of a mean trial's cost allowed: 0.2 is a fifth more (default: "
        "no limit)",
    )
    compare.set_defaults(command=_compare)
    add_commands(commands)
    args = parser.parse_args(argv)
    try:
        code: int = args.command(args)
    except (ConfigError, ReplayError, LogError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except Exception:  # Python would exit with 1, which says that something changed or dropped
        traceback.print_exc()
        return 2
    return code


def _show(args: argparse.Namespace) -> int:
    print(Report.load(args.report).table())
    return 0


def _compare(args: argparse.Namespace) -> int:
    report = Report.load(args.report)
    comparison = report.compare(
        Report.load(args.baseline),
        max_drop=args.max_drop,
        accept=_accepted(args.accept),
        accept_failing=_accepted(args.accept_failing),
        exact=args.exact,
        max_cost_rise=args.max_cost_rise,
    )
    print(comparison.table())
    return 0 if comparison.ok else 1


def _accepted(path: str | None) -> frozenset[str]:
    """The case ids an accept file names: one per line, without blank lines or comments."""
    if path is None:
        return frozenset()
    try:
        text = Path(path).read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise ConfigError(f"cannot read the accept file {path}: {exc}") from None
    lines = (line.strip() for line in text.splitlines())
    return frozenset(line for line in lines if line and not line.startswith("#"))


if __name__ == "__main__":
    sys.exit(main())
