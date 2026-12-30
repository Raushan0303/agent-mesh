"""The planted mutants of scripts/mutants.py stay plantable, recorded and in scope (L-P4).

The mutants job runs nightly, since it runs the proof tests once per mutant. These checks are
fast and run on every push, so a change that moves the code a mutant targets fails here at
once, and the mutant is updated in the same change, rather than the nightly job failing later
for a reason nobody remembers. Running the mutants themselves is the nightly job's work; what
it found is the record (scripts/mutant-outcomes.json) that PROOFS.md's "killed k/n" and
"holds (weak)" are written from.
"""

import dataclasses
import importlib.util
import json
import sys
from collections import Counter
from pathlib import Path
from types import ModuleType

import pytest

ROOT = Path(__file__).resolve().parents[2]


def load_script(name: str) -> ModuleType:
    """scripts/<name>.py as a module (scripts/ is not a package)."""
    spec = importlib.util.spec_from_file_location(
        f"meshloop_{name}", ROOT / "scripts" / f"{name}.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses look their module up while they are made
    spec.loader.exec_module(module)
    return module


mutants = load_script("mutants")
IDS = [m.id for m in mutants.MUTANTS]


@pytest.mark.parametrize("mutant", mutants.MUTANTS, ids=IDS)
def test_every_mutant_can_still_be_planted(mutant):
    """Each mutant's text is in its file exactly once, and planting it changes the file. A mutant whose code moved must move with it: one that can no longer be planted tests nothing."""
    assert mutants.stale(mutant) is None


def test_mutant_ids_are_unique():
    """An id names one mutant, so ``--mutant`` and the nightly report are unambiguous."""
    assert [i for i, n in Counter(IDS).items() if n > 1] == []


def test_each_claim_has_two_to_five_mutants_and_is_a_claim_of_the_proof_sheet():
    """Every claim a mutant names is a row of PROOFS.md (so its proof tests run in the proof environment), and each such headline claim has 2 to 5 mutants: one could miss a weak test, and more than five is a sign the claim is several claims."""
    sheet = (ROOT / "PROOFS.md").read_text(encoding="utf-8")
    counts = Counter(m.claim for m in mutants.MUTANTS)
    assert [c for c in counts if f"| {c} |" not in sheet] == []
    assert {claim: n for claim, n in counts.items() if not 2 <= n <= 5} == {}


def test_every_mutant_has_a_recorded_outcome_and_the_record_no_other():
    """A mutant added without being run has no outcome, and PROOFS.md would read its claim as weak; a mutant removed must leave the record too; a mutant edited since its run (its fingerprint changed) has only the old mutant's outcome, which counts as none. So the record names exactly the mutants there are, each as it is now, killed or survived."""
    record = mutants.recorded()
    current = mutants.current_outcomes(record)
    assert sorted(record) == sorted(IDS)
    assert sorted(current) == sorted(IDS), "edited since their run: " + ", ".join(
        sorted(set(IDS) - set(current))
    )
    assert set(current.values()) <= {"killed", "survived"}


def test_an_outcome_recorded_before_a_mutant_was_edited_no_longer_counts(tmp_path):
    """The record keeps each outcome with the fingerprint of the mutant that was run. Change what a mutant plants (here only a trailing comment, so the edit would survive) or where, and its old "killed" is no longer its outcome: the claim reads as weak, and the next run records it afresh. Its prose (why) is not part of what it plants. An outcome recorded with no fingerprint at all (the record's first form) counts as never run too."""
    mutant = mutants.MUTANTS[0]
    bare = tmp_path / "outcomes.json"
    bare.write_text(json.dumps({mutant.id: "killed"}), encoding="utf-8")
    assert mutants.current_outcomes(mutants.recorded(bare), [mutant]) == {}
    record = {mutant.id: {"result": "killed", "fingerprint": mutant.fingerprint}}
    assert mutants.current_outcomes(record, [mutant]) == {mutant.id: "killed"}
    for edited in (
        dataclasses.replace(mutant, new=mutant.old + "  # x"),
        dataclasses.replace(mutant, path="src/meshloop/tools.py"),
        dataclasses.replace(mutant, old=mutant.old + " "),
        dataclasses.replace(mutant, claim="another claim"),
    ):
        assert mutants.current_outcomes(record, [edited]) == {}
        assert mutants.updated_record([], record, [edited]) == {}
    reworded = dataclasses.replace(mutant, why="said another way")
    assert mutants.current_outcomes(record, [reworded]) == {mutant.id: "killed"}


def test_every_headline_claim_has_its_mutants_or_a_reason():
    """The headline claims are those of DESIGN.md's "Guarantees and their proofs" table. Each has 2 to 5 mutants, or a reason in UNPLANTED why none can tell its tests apart, never both: a guarantee added to the design without either fails here."""
    headline = mutants.headline_claims((ROOT / "DESIGN.md").read_text(encoding="utf-8"))
    counts = Counter(m.claim for m in mutants.MUTANTS)
    assert len(headline) >= 40  # the table was found and read whole
    assert [c for c in headline if c not in counts and c not in mutants.UNPLANTED] == []
    assert [c for c in mutants.UNPLANTED if c in counts or c not in headline] == []


def test_a_run_records_its_outcomes_and_keeps_the_rest():
    """A run of some mutants records those, keeps the others' earlier outcomes, keeps an earlier outcome for a mutant that could not run, and drops ids no mutant has any more."""
    first, second, third = mutants.MUTANTS[:3]

    def entry(mutant, result):
        return {"result": result, "fingerprint": mutant.fingerprint}

    before = {
        first.id: entry(first, "killed"),
        second.id: entry(second, "killed"),
        third.id: entry(third, "survived"),
        "gone": {"result": "killed", "fingerprint": "0" * 16},
    }
    outcomes = [
        mutants.Outcome(first.id, "c", "survived", "", 0.0),
        mutants.Outcome(second.id, "c", "error", "stale", 0.0),
    ]
    after = mutants.updated_record(outcomes, before)
    assert after == {
        first.id: entry(first, "survived"),
        second.id: entry(second, "killed"),
        third.id: entry(third, "survived"),
    }
    assert list(after) == sorted(after)  # written in one order, so a diff shows only changes


def test_a_claim_with_a_surviving_or_unrun_mutant_reads_holds_weak(monkeypatch):
    """PROOFS.md says "killed k/n" for each claim with mutants, and a claim whose tests let one survive, or whose mutant was never run, reads "holds (weak)" even though every test passed; a claim with all its mutants killed reads "holds"."""
    proofs = load_script("proofs")
    collector = proofs.Collector()
    for claim in ("strong", "weak", "unrun", "bare"):
        collector.claims[f"tests/sdk/test_x.py::test_{claim}"] = claim
        collector.outcomes[f"tests/sdk/test_x.py::test_{claim}"] = "passed"
    counts = {
        "strong": proofs.Mutants(planted=2, killed=2),
        "weak": proofs.Mutants(planted=3, killed=2),
        "unrun": proofs.Mutants(planted=2, killed=0),
    }
    monkeypatch.setattr(
        proofs, "mutants_by_claim", lambda: proofs.defaultdict(proofs.Mutants, counts)
    )
    text, failing = proofs.render(collector)
    rows = {line.split(" | ")[0].removeprefix("| "): line for line in text.splitlines()}
    assert failing == []
    assert "| holds: 1 of 1 passed | killed 2/2 |" in rows["strong"]
    assert "| holds (weak): 1 of 1 passed | killed 2/3 |" in rows["weak"]
    assert "| holds (weak): 1 of 1 passed | killed 0/2 |" in rows["unrun"]
    assert "| holds: 1 of 1 passed | - |" in rows["bare"]


def test_the_sheet_reads_the_record():
    """The counts PROOFS.md is written from are the record's: as many killed as the record says for each claim's mutants."""
    proofs = load_script("proofs")
    record = json.loads((ROOT / "scripts" / "mutant-outcomes.json").read_text(encoding="utf-8"))
    by_claim = proofs.mutants_by_claim()
    for claim, n in Counter(m.claim for m in mutants.MUTANTS).items():
        killed = sum(
            record.get(m.id) == {"result": "killed", "fingerprint": m.fingerprint}
            for m in mutants.MUTANTS
            if m.claim == claim
        )
        assert (by_claim[claim].planted, by_claim[claim].killed) == (n, killed)
