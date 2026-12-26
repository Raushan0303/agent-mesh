"""Run the tests that prove the SDK's public claims, and write PROOFS.md from the results.

A test is evidence for a claim when it carries ``@pytest.mark.proof("<claim>")``. Several
tests, or the cases of one parametrized test, can back the same claim. A claim holds only
when every one of its tests passed in this run. Nobody edits PROOFS.md by hand:

    python scripts/proofs.py           # run the proof tests, then write PROOFS.md
    python scripts/proofs.py --check   # run them, and exit 1 unless PROOFS.md is current

PROOFS.md is written only when pytest passed and every claim held. ``--check`` never
writes: it exits 1 when a proof test fails, when no test carries a claim, or when PROOFS.md
differs from what this run would write (a test or a claim changed since it was written).
The file holds nothing that depends on the machine or the time, so the same tests give the
same file anywhere, and CI can run ``--check``.

The suites and the pytest settings are found from this file's own place in the repository,
so the script gives the same result from any working directory.

A proof test that only one CI job can run, because only that job has the service it needs, is
in that job's environment: the one its marker names (``@pytest.mark.proof("<claim>",
env="postgres")``), or else the service its ``integration("<service>")`` mark names (a test
of tests/sdk/test_journal_postgres.py, which reuses other files' proof tests on Postgres). A
run proves one environment, ``--env`` (``default`` when not given, the proof environment that
writes PROOFS.md); the proof tests of every other environment are deselected, so they neither
run nor count. A run with another ``--env`` writes nothing: it exits 1 unless every claim of its
environment holds. Until the outcomes of every job are merged into one sheet, PROOFS.md lists
the default environment's claims only.

The sheet also says, for each claim, how many of the mutants ``scripts/mutants.py`` plants under
it were killed, from that script's record (``scripts/mutant-outcomes.json``): small bugs its
proof tests must catch. A claim with a mutant that survived, or was never run (an outcome
recorded before the mutant was edited counts as never run), reads "holds (weak)"; a claim with
no mutant says "-" in that column.
"""

from __future__ import annotations

import argparse
import difflib
import importlib.util
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
SUITES = [ROOT / "tests" / name for name in ("sdk", "conformance", "chaos")]
PROOFS = ROOT / "PROOFS.md"
DEFAULT_ENV = "default"  # the proof environment, whose claims PROOFS.md lists


@dataclass
class Mutants:
    """The mutants planted under one claim, and how many the record says were killed."""

    planted: int = 0
    killed: int = 0

    @property
    def weak(self) -> bool:
        """A mutant survived, or was never run: the claim's tests are not shown to catch it."""
        return self.killed < self.planted

    def cell(self) -> str:
        return f"killed {self.killed}/{self.planted}" if self.planted else "-"


def mutants_by_claim() -> defaultdict[str, Mutants]:
    """For each claim, its mutants in scripts/mutants.py and their recorded outcomes."""
    path = ROOT / "scripts" / "mutants.py"
    spec = importlib.util.spec_from_file_location("meshloop_mutants", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses look their module up while they are made
    spec.loader.exec_module(module)
    outcomes = module.current_outcomes(module.recorded())  # an edited mutant's counts as unrun
    by_claim: defaultdict[str, Mutants] = defaultdict(Mutants)
    for mutant in module.MUTANTS:
        by_claim[mutant.claim].planted += 1
        by_claim[mutant.claim].killed += outcomes.get(mutant.id) == "killed"
    return by_claim


def proof_env(item: pytest.Item, proof: pytest.Mark) -> str:
    """The environment that proves this test's claim: its marker's ``env``, else the service
    its ``integration`` mark names, else the default."""
    if "env" in proof.kwargs:
        return str(proof.kwargs["env"])
    service = item.get_closest_marker("integration")
    if service is not None and service.args:
        return str(service.args[0])
    return DEFAULT_ENV


class Collector:
    """A pytest plugin that records the claim and the outcome of every proof test."""

    def __init__(self, env: str = DEFAULT_ENV) -> None:
        self.env = env  # the environment this run proves
        self.claims: dict[str, str] = {}  # test id -> claim
        self.outcomes: dict[str, str] = {}  # test id -> passed | failed | skipped

    def pytest_collection_modifyitems(
        self, config: pytest.Config, items: list[pytest.Item]
    ) -> None:
        kept: list[pytest.Item] = []
        other_env: list[pytest.Item] = []
        for item in items:
            marker = item.get_closest_marker("proof")
            if marker is not None and marker.args:
                if proof_env(item, marker) != self.env:
                    other_env.append(item)  # another job proves it: not run, not counted
                    continue
                self.claims[item.nodeid] = str(marker.args[0])
            kept.append(item)
        if other_env:
            config.hook.pytest_deselected(items=other_env)
            items[:] = kept

    def pytest_runtest_logreport(self, report: pytest.TestReport) -> None:
        if report.nodeid not in self.claims:
            return
        if report.failed:  # a failure in setup, call or teardown fails the test
            self.outcomes[report.nodeid] = "failed"
        elif report.skipped:  # skipped, or an expected failure: neither proves anything
            self.outcomes.setdefault(report.nodeid, "skipped")
        elif report.when == "call":
            self.outcomes.setdefault(report.nodeid, "passed")


def render(collector: Collector) -> tuple[str, list[str]]:
    """PROOFS.md as text, and the claims that did not hold."""
    tests_by_claim: dict[str, dict[str, list[str]]] = defaultdict(lambda: defaultdict(list))
    for test_id, claim in collector.claims.items():
        function = test_id.split("[", 1)[0]  # the cases of a parametrized test go together
        tests_by_claim[claim][function].append(collector.outcomes.get(test_id, "not run"))

    mutants = mutants_by_claim()
    rows, failing = [], []
    for claim in sorted(tests_by_claim):
        functions = tests_by_claim[claim]
        outcomes = [outcome for function in sorted(functions) for outcome in functions[function]]
        passed = outcomes.count("passed")
        if passed == len(outcomes):
            # Every test passed, but a planted bug they let through says they could pass on
            # broken code too: the claim holds only weakly until a test catches it.
            word = "holds (weak)" if mutants[claim].weak else "holds"
            verdict = f"{word}: {passed} of {passed} passed"
        else:
            failing.append(claim)
            word = "FAILS" if "failed" in outcomes else "not proven"  # skipped or not run
            verdict = f"**{word}**: {passed} of {len(outcomes)} passed"
        evidence = "<br>".join(
            f"`{function}`" + (f" ({len(runs)} cases)" if len(runs) > 1 else "")
            for function, runs in sorted(functions.items())
        )
        rows.append(f"| {claim} | {evidence} | {verdict} | {mutants[claim].cell()} |")

    text = "\n".join(
        [
            "# Proofs",
            "",
            "Each claim below is backed by tests that ran and passed, not by a description.",
            "`python scripts/proofs.py` writes this file from the tests that carry",
            '`@pytest.mark.proof("<claim>")`. Edit the tests, never this file. CI runs',
            "`python scripts/proofs.py --check`, which fails when this file is out of date.",
            "",
            f"{len(rows)} claims, backed by {len(collector.claims)} test cases. A test function",
            "with several cases (a parametrized test, or a test run once per journal) counts",
            "each case.",
            "",
            "Mutants: the small bugs `scripts/mutants.py` plants under a claim, each of which its",
            "tests must catch, and how many of them its last recorded run killed. A claim with a",
            'mutant that survived, or was never run, reads "holds (weak)". The nightly mutants',
            "job plants every one and fails when one survives or the record is out of date.",
            "",
            "| Claim | Evidence | Result | Mutants |",
            "|---|---|---|---|",
            *rows,
            "",
        ]
    )
    return text, failing


def main() -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument(
        "--check",
        action="store_true",
        help="write nothing; exit 1 unless every claim holds and PROOFS.md is current",
    )
    parser.add_argument(
        "--env",
        default=DEFAULT_ENV,
        help=f"the environment to prove (default: {DEFAULT_ENV!r}, the one PROOFS.md lists)",
    )
    args = parser.parse_args()

    collector = Collector(args.env)
    code = pytest.main(
        [
            *(str(suite) for suite in SUITES),
            f"--rootdir={ROOT}",
            "-c",
            str(ROOT / "pyproject.toml"),
            "-q",
            "-m",
            "proof",
            "-p",
            "no:cacheprovider",
        ],
        plugins=[collector],
    )
    if not collector.claims:
        where = "" if args.env == DEFAULT_ENV else f" for env {args.env!r}"
        print(
            f"\nno test carries a proof marker{where}: PROOFS.md was not written", file=sys.stderr
        )
        return 1
    text, failing = render(collector)
    if code != pytest.ExitCode.OK or failing:
        print(f"\npytest exit code {int(code)}; claims that do not hold:", file=sys.stderr)
        for claim in failing:
            print(f"  - {claim}", file=sys.stderr)
        print("PROOFS.md was not written.", file=sys.stderr)
        return 1
    claims = len(set(collector.claims.values()))
    if args.env != DEFAULT_ENV:  # PROOFS.md lists the default environment's claims only
        print(f"\nenv {args.env!r}: {claims} claims hold. PROOFS.md was not written.")
        return 0
    if args.check:
        current = PROOFS.read_text(encoding="utf-8") if PROOFS.exists() else ""
        if current != text:
            diff = difflib.unified_diff(
                current.splitlines(), text.splitlines(), "PROOFS.md", "this run", lineterm=""
            )
            print("\nPROOFS.md is out of date. Run `python scripts/proofs.py` and commit it.")
            print("\n".join(list(diff)[:60]))
            return 1
        print(f"\nPROOFS.md is current: {claims} claims hold.")
        return 0
    PROOFS.write_text(text, encoding="utf-8")
    print(f"\nwrote PROOFS.md: {claims} claims hold.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
