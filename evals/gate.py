"""The eval gate CI runs on every push, and the regressions that prove the gate works.

    python -m evals.gate            # exit 1 unless the suite holds and every planted
                                    # regression turns the gate red
    python -m evals.gate --update   # write a new baseline, to review and commit

It runs the suite of ``evals/shop.py`` against the committed ``evals/shop-baseline.json`` and
fails on any drop. A gate that has never failed proves nothing, so the same gate then runs
three versions of the agent that are worse on purpose: a line lost from the prompt, a tool
that changed its units, and a cheaper model. Each must fail, in the cases it breaks and in no
other. The agent is scripted, so its results do not vary and the comparison is ``exact``.

Run it from the repository's root, as a module: a report knows the suite's checks by their
full names (``evals.shop.paid_back_once``), which a script's ``__main__`` would change.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from evals import shop
from meshloop.evals import Comparison, Report

BASELINE = Path(__file__).with_name("shop-baseline.json")
TRIALS = 3


def missed(planted: shop.Planted, comparison: Comparison) -> str | None:
    """Why the gate did not catch a planted regression as it must, or None when it did."""
    if comparison.ok:
        return "the gate passed it"
    fell = {c.case for c in comparison.changes if c.delta < 0}
    if fell != planted.breaks:
        return f"it broke {sorted(fell)}, not {sorted(planted.breaks)}"
    return None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--baseline", type=Path, default=BASELINE)
    parser.add_argument("--update", action="store_true", help="write a new baseline and stop")
    args = parser.parse_args(argv)

    report = shop.suite().run(trials=TRIALS)
    print(report.table())
    if args.update:
        if report.passed != report.finished:
            print("not saved: a baseline that already fails would hide a regression")
            return 1
        report.save(args.baseline)
        print(f"saved {args.baseline}")
        return 0
    baseline = Report.load(args.baseline)
    comparison = report.compare(baseline, exact=True)
    print(f"\n{comparison.table()}")
    failed = not comparison.ok
    for name, planted in shop.PLANTED.items():
        worse = shop.suite(planted.version).run(trials=TRIALS).compare(baseline, exact=True)
        why = missed(planted, worse)
        failed = failed or why is not None
        print(
            f"\nplanted {name} regression: "
            + ("the gate caught it" if why is None else f"FAIL: {why}")
        )
        print("\n".join(f"  {line}" for line in worse.table().splitlines()))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
