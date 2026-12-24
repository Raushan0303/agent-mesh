"""Run the tests that prove the SDK's public claims, and write PROOFS.md from the results.

A test is evidence for a claim when it carries ``@pytest.mark.proof("<claim>")``. Several
tests, or the cases of one parametrized test, can back the same claim. The claim holds only
when every one of them passed in this run. Nobody edits PROOFS.md by hand:

    python scripts/proofs.py           # run the proof tests, write PROOFS.md
    python scripts/proofs.py --check   # same, and exit 1 unless every claim holds
"""

from __future__ import annotations

import argparse
import platform
import subprocess
import sys
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
SUITES = ["tests/sdk", "tests/conformance"]


class Collector:
    """A pytest plugin that records the claim and the outcome of every proof test."""

    def __init__(self) -> None:
        self.claims: dict[str, str] = {}  # test id -> claim
        self.outcomes: dict[str, str] = {}  # test id -> passed | failed | skipped

    def pytest_collection_modifyitems(self, items: list[pytest.Item]) -> None:
        for item in items:
            marker = item.get_closest_marker("proof")
            if marker is not None and marker.args:
                self.claims[item.nodeid] = str(marker.args[0])

    def pytest_runtest_logreport(self, report: pytest.TestReport) -> None:
        if report.nodeid not in self.claims:
            return
        if report.failed:  # a failure in setup, call or teardown fails the test
            self.outcomes[report.nodeid] = "failed"
        elif report.skipped:  # skipped, or an expected failure: neither proves anything
            self.outcomes.setdefault(report.nodeid, "skipped")
        elif report.when == "call":
            self.outcomes.setdefault(report.nodeid, "passed")


def _commit() -> str:
    def git(*args: str) -> str:
        done = subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True)
        return done.stdout.strip()

    sha = git("rev-parse", "--short", "HEAD") or "unknown"
    return f"{sha} with uncommitted changes" if git("status", "--porcelain") else sha


def render(collector: Collector) -> tuple[str, bool]:
    """PROOFS.md as text, and whether every claim held."""
    tests_by_claim: dict[str, dict[str, list[str]]] = defaultdict(lambda: defaultdict(list))
    for test_id, claim in collector.claims.items():
        function = test_id.split("[", 1)[0]  # group the cases of a parametrized test
        tests_by_claim[claim][function].append(collector.outcomes.get(test_id, "not run"))

    rows, all_hold = [], True
    for claim, functions in tests_by_claim.items():
        outcomes = [outcome for runs in functions.values() for outcome in runs]
        passed = outcomes.count("passed")
        holds = passed == len(outcomes)
        all_hold &= holds
        if holds:
            verdict = "holds"
        elif "failed" in outcomes:
            verdict = "**FAILS**"
        else:  # skipped or not run: no evidence either way
            verdict = "**not proven**"
        evidence = "<br>".join(
            f"`{function}`" + (f" ({len(runs)} cases)" if len(runs) > 1 else "")
            for function, runs in functions.items()
        )
        rows.append(f"| {claim} | {evidence} | {verdict} {passed}/{len(outcomes)} |")

    now = datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC")
    text = "\n".join(
        [
            "# Proofs",
            "",
            "Each claim below is backed by tests that ran, not by a description. This file is",
            "written by `python scripts/proofs.py`; edit the tests, never this file.",
            "",
            f"Run: {now}, commit {_commit()}, Python {platform.python_version()}, "
            f"{platform.system()} {platform.machine()}.",
            "",
            "| Claim | Evidence | Result |",
            "|---|---|---|",
            *rows,
            "",
        ]
    )
    return text, all_hold and bool(rows)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true", help="exit 1 unless every claim holds")
    args = parser.parse_args()

    collector = Collector()
    code = pytest.main(
        [*SUITES, "-q", "-m", "proof", "-p", "no:cacheprovider"], plugins=[collector]
    )
    text, all_hold = render(collector)
    (ROOT / "PROOFS.md").write_text(text, encoding="utf-8")
    print(f"\nwrote PROOFS.md: {len(set(collector.claims.values()))} claims")
    if args.check and (code != 0 or not all_hold):
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
