"""``python -m tests.injection``: print the table. ``--write``: write RESULTS.md. ``--check``:
exit 1 when RESULTS.md is not what the suite says now."""

from __future__ import annotations

import argparse
import sys

from .report import RESULTS, render, run

parser = argparse.ArgumentParser(prog="python -m tests.injection", description=__doc__)
group = parser.add_mutually_exclusive_group()
group.add_argument("--write", action="store_true", help="write RESULTS.md")
group.add_argument("--check", action="store_true", help="exit 1 when RESULTS.md is out of date")
options = parser.parse_args()

table = render(run())
print(table)
if options.write:
    RESULTS.write_text(table, encoding="utf-8")
if options.check and RESULTS.read_text(encoding="utf-8") != table:
    sys.exit("RESULTS.md is out of date: run python -m tests.injection --write and read the diff")
