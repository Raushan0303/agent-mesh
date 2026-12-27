"""The eval gate CI runs (evals/gate.py), and the proof that it can fail.

A gate that is always green looks the same as a gate that works. So CI also runs four
versions of the agent that are worse on purpose, and these tests check that each one turns
the gate red, that the current one does not, and that the script fails when the gate misses
one. The model is scripted: no network, no key, and the same result on every run.
"""

from pathlib import Path
from types import MappingProxyType

import pytest

from evals import gate, power, shop
from meshloop.evals import Report

REPO = Path(__file__).resolve().parents[2]
CI_GATE = (
    "the eval suite CI gates holds its committed baseline, and a planted prompt, tool, model "
    "or cost regression turns the gate red"
)


@pytest.mark.proof(CI_GATE)
def test_the_gate_as_ci_runs_it_passes_and_catches_every_planted_regression(capsys):
    """The command of the evals-gate job. It exits 0 only when the suite holds and all four regressions were caught."""
    assert gate.main([]) == 0
    out = capsys.readouterr().out
    assert out.count("the gate caught it") == len(shop.PLANTED) == 4
    job = (REPO / ".github" / "workflows" / "ci.yml").read_text().partition("\n  evals-gate:")[2]
    assert "run: python -m evals.gate\n" in job


@pytest.mark.proof(CI_GATE)
@pytest.mark.parametrize("exact", [True, False], ids=["exact", "as for a real model"])
@pytest.mark.parametrize("name", shop.PLANTED)
def test_a_planted_regression_turns_the_gate_red_in_the_cases_it_breaks(name, exact):
    """A line lost from the prompt, a tool that changed its units, a cheaper model, and a tool that makes every answer dearer. Each fails the gate, also when it is compared as a real model's report is (exact=False), and breaks only the cases it should: a gate that is red because the suite itself fell over proves nothing."""
    planted = shop.PLANTED[name]
    report = shop.suite(planted.version).run(trials=gate.TRIALS)
    assert report.errors == report.outages == report.timeouts == 0
    comparison = report.compare(
        Report.load(gate.BASELINE), exact=exact, max_cost_rise=gate.MAX_COST_RISE
    )
    assert not comparison.ok and gate.missed(planted, comparison) is None
    for case in planted.breaks:
        assert f"case {case!r} dropped by 100.0 points" in " ".join(comparison.problems)


@pytest.mark.proof(CI_GATE)
def test_the_script_fails_when_the_agent_got_worse(monkeypatch, capsys):
    """The regression CI is there for: the agent that ships is one of the bad versions."""
    real = shop.suite
    monkeypatch.setattr(shop, "suite", lambda version=shop.PLANTED["tool"].version: real(version))
    assert gate.main([]) == 1
    out = capsys.readouterr().out
    assert "FAIL: case 'refund' dropped by 100.0 points" in out.partition("planted")[0]


@pytest.mark.proof(CI_GATE)
@pytest.mark.parametrize(
    "version, breaks, says",
    [
        pytest.param(shop.CURRENT, {"refund"}, "the gate passed it", id="it is not worse"),
        pytest.param(
            shop.PLANTED["tool"].version, {"email"}, "it broke ['refund']", id="another case broke"
        ),
    ],
)
def test_the_script_fails_when_a_planted_regression_is_not_caught(
    version, breaks, says, monkeypatch, capsys
):
    """If the gate, or the suite, stops noticing a regression, CI says so the same day."""
    planted = shop.Planted(version, frozenset(breaks))
    monkeypatch.setattr(shop, "PLANTED", MappingProxyType({"quiet": planted}))
    assert gate.main([]) == 1
    assert f"planted quiet regression: FAIL: {says}" in capsys.readouterr().out


def test_the_committed_baseline_says_which_model_it_measured_and_when(capsys):
    """A comparison names both sides (E6). The project's own baseline was from before that, so its gate named the agent of today alone."""
    baseline = Report.load(gate.BASELINE)
    (agent,) = baseline.models
    assert (agent.name, agent.model) == ("agent", shop.CURRENT.model) and agent.first_at
    assert gate.main([]) == 0
    assert f"baseline, agent: {shop.CURRENT.model}, settings " in capsys.readouterr().out


def test_a_baseline_is_never_saved_from_an_agent_that_fails(tmp_path, monkeypatch):
    """--update writes what the current agent does; one that fails a case would make that failure the standard."""
    path = tmp_path / "baseline.json"
    assert gate.main(["--update", "--baseline", str(path)]) == 0
    assert Report.load(path).compare(Report.load(gate.BASELINE), exact=True).ok
    path.unlink()
    real = shop.suite
    monkeypatch.setattr(shop, "suite", lambda: real(shop.PLANTED["model"].version))
    assert gate.main(["--update", "--baseline", str(path)]) == 1 and not path.exists()


def test_the_adrs_table_is_what_the_script_measures(capsys):
    """ADR 0005 says how often the gate cries wolf and what it catches, and names the command that measured it. The cheapest row is measured again here, so a rule changed without the table fails."""
    adr = (REPO / "adr" / "0005-evals.md").read_text()
    assert power.main(["4x3"]) == 0
    assert capsys.readouterr().out in adr and "`python -m evals.power`" in adr
    for cases, trials in power.SHAPES:
        assert f"\n| {cases} x {trials} | " in adr
    with pytest.raises(SystemExit):
        power.main(["40"])
