"""The golden cases CI replays (evals/golden.py), and the proof that the check can fail.

The committed files are runs of the shop's agent, with the requests it sent. These tests check
that they replay on the code of today, that four versions of the agent that are different on
purpose are each caught as what they are, and that the script fails when one is not.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from types import MappingProxyType
from typing import Any

import pytest

import meshloop.agent
from evals import golden, shop
from meshloop.errors import ConfigError
from meshloop.evals import Golden
from meshloop.testing import FakeLLM

REPO = Path(__file__).resolve().parents[2]
CHANGED = (
    "a golden case fails when the agent would now send another byte or its loop would decide "
    "differently, and names the part, the byte and the model calls"
)


@pytest.mark.proof(CHANGED)
def test_the_golden_cases_replay_as_ci_runs_them_and_every_planted_change_is_caught(capsys):
    """The command of the evals-gate job, on the committed files. When this fails, a change altered what the agent sends or does: read what it says, and if it is meant, run python -m evals.golden --update and commit the difference."""
    assert golden.main([]) == 0, capsys.readouterr().out
    out = capsys.readouterr().out
    assert out.count("change: caught") == len(golden.PLANTED) == 4
    job = (REPO / ".github" / "workflows" / "ci.yml").read_text().partition("\n  evals-gate:")[2]
    assert "run: python -m evals.golden " in job


@pytest.mark.parametrize(
    "planted, says",
    [
        (golden.Planted(shop.CURRENT, "status", "changed"), "the replay passed it"),
        (replace(golden.PLANTED["loop"], says="the system prompt changed"), "it was not named"),
    ],
    ids=["it is no change", "called something else"],
)
def test_the_script_fails_when_a_planted_change_is_not_caught(planted, says, monkeypatch, capsys):
    """If a replay stops seeing a kind of change, CI says so the same day."""
    monkeypatch.setattr(golden, "PLANTED", MappingProxyType({"quiet": planted}))
    assert golden.main([]) == 1
    assert f"planted quiet change: FAIL: {says}" in capsys.readouterr().out


def test_the_script_fails_without_its_cases_and_records_only_what_changed(
    tmp_path, monkeypatch, capsys
):
    """A folder that lost its files would pass every case it holds. --update writes what is missing or no longer replays, and leaves the others byte for byte, so a review shows only what changed."""
    monkeypatch.setattr(golden, "CASES", tmp_path / "runs")
    monkeypatch.setattr(golden, "PLANTED", MappingProxyType({}))
    assert golden.main([]) == 1 and "no golden case for" in capsys.readouterr().out
    assert golden.main(["--update"]) == 0 and golden.main([]) == 0
    first = {path.name: path.read_bytes() for path in golden.CASES.glob("*.json")}
    assert len(first) == len(shop.CASES) + 1

    (golden.CASES / "email.json").unlink()
    older = replace(shop.CURRENT, amount_note="in dollars.")  # the agent this case was made with
    stale = Golden.load(golden.CASES / "status.json").rebase(shop.agent_of(older, shop.Shop()))
    stale.save(golden.CASES / "status.json")
    refund = golden.CASES / "refund.json"  # of a format from before a setting was kept
    refund.write_text(refund.read_text().replace('"output_retries": 0,', "", 1))
    with pytest.raises(ConfigError, match="output_retries"):
        golden.main([])
    assert golden.main(["--update"]) == 0 and golden.main([]) == 0
    now = {path.name: path.read_bytes() for path in golden.CASES.glob("*.json")}
    assert {name for name in first if now[name] != first[name]} == {
        "email.json",
        "refund.json",
        "status.json",
    }


def test_a_tools_changed_code_is_not_something_a_replay_sees():
    """The limit, written down: the API behind lookup_order now returns cents. Its schema is the same and its body is not run, so the replay passes. The eval gate, which runs the tools, catches it (test_evals_gate.py)."""
    cents = shop.PLANTED["tool"].version
    assert golden.replayed(golden.CASES / "refund.json", cents).ok


def test_the_command_for_a_real_model_records_a_case_that_replays_without_a_key(
    tmp_path, monkeypatch, capsys
):
    """What the owner runs once there is a key: here the provider that the model's name stands for is a scripted one. The case is then replayed with no provider at all."""
    asked: list[str] = []

    def resolve(model: str, **options: Any) -> tuple[Any, str]:
        asked.append(model)
        return FakeLLM(*[shop.shop_model] * 10), model.partition("/")[2]

    monkeypatch.setattr(meshloop.agent, "resolve", resolve)
    monkeypatch.setattr(golden, "CASES", tmp_path)
    prices = ["--input-price", "0.10", "--output-price", "0.50", "--budget-usd", "0.05"]
    command = ["record", "--model", "anthropic/some-model", *prices, "--case", "refund"]
    assert golden.main(command) == 0
    assert asked == ["anthropic/some-model"]
    path = tmp_path / "real-refund.json"
    assert "read it before you commit it" in capsys.readouterr().out
    found = golden.replayed(path)
    assert found.ok and found.calls == 3 and asked == ["anthropic/some-model"], found.text()
    with pytest.raises(SystemExit, match="there is no case 'nothing'"):
        golden.main([*command[:-1], "nothing"])
