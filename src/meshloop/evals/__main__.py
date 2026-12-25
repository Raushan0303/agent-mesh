"""The eval reports from a shell, for CI.

    python -m meshloop.evals show REPORT
    python -m meshloop.evals compare REPORT BASELINE [--max-drop 0.05]

``compare`` exits 0 when the pass rate held, 1 when it dropped by more than ``--max-drop``
(or the report is incomplete, or nothing could be compared), and 2 when a report cannot be
read.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence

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
    args = parser.parse_args(argv)
    try:
        report = Report.load(args.report)
        if args.command == "show":
            print(report.table())
            return 0
        comparison = report.compare(Report.load(args.baseline), max_drop=args.max_drop)
    except ConfigError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(comparison.table())
    return 0 if comparison.ok else 1


if __name__ == "__main__":
    sys.exit(main())
