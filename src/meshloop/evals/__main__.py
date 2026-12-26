"""The eval reports from a shell, for CI.

    python -m meshloop.evals show REPORT
    python -m meshloop.evals compare REPORT BASELINE [--max-drop 0.05] [--accept FILE] [--exact]

``compare`` exits 0 when the pass rate held, 1 when it dropped by more than ``--max-drop``
and by more than luck explains (the mean's or one case's), when a case went from every trial
passing to none, when a case changed or was removed and the accept file does not name it (or
the report is incomplete, or nothing could be compared), and 2 when a report or the accept
file cannot be read. It prints the smallest drop it could have caught. ``--exact`` is for an
agent on a scripted model, whose results do not vary: any drop beyond ``--max-drop`` fails.
The accept file lists one case id per line; blank lines and lines starting with ``#`` are
skipped, so each entry can say why.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from ..errors import ConfigError
from .report import Report


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m meshloop.evals", description="Show eval reports, or compare two."
    )
    commands = parser.add_subparsers(dest="command", required=True)
    show = commands.add_parser("show", help="print a report as a table")
    show.add_argument("report")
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
        "--exact",
        action="store_true",
        help="the agent's results do not vary (a scripted model), so every drop is real",
    )
    args = parser.parse_args(argv)
    try:
        report = Report.load(args.report)
        if args.command == "show":
            print(report.table())
            return 0
        accept = _accepted(args.accept) if args.accept is not None else ()
        comparison = report.compare(
            Report.load(args.baseline), max_drop=args.max_drop, accept=accept, exact=args.exact
        )
    except ConfigError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(comparison.table())
    return 0 if comparison.ok else 1


def _accepted(path: str) -> frozenset[str]:
    """The case ids an accept file names: one per line, without blank lines or comments."""
    try:
        text = Path(path).read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise ConfigError(f"cannot read the accept file {path}: {exc}") from None
    lines = (line.strip() for line in text.splitlines())
    return frozenset(line for line in lines if line and not line.startswith("#"))


if __name__ == "__main__":
    sys.exit(main())
