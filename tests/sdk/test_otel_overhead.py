"""Tests for benchmarks/otel_overhead.py, the measurement of what tracing costs a run (L-B5).

It runs at a tiny size, so the script and its command cannot rot, and the table in ADR 0004 is
held to the committed result file. No test here asserts a time: a number from a shared machine
would fail at random. The numbers are for reading, with their spread.
"""

import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType

import pytest

pytest.importorskip("opentelemetry.sdk")

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "benchmarks" / "otel_overhead.py"
RESULT = ROOT / "benchmarks" / "results" / "otel-overhead-20turns.json"
ADR = ROOT / "adr" / "0004-opentelemetry.md"


def load() -> ModuleType:
    spec = importlib.util.spec_from_file_location("otel_overhead", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # its dataclasses look their module up by name
    spec.loader.exec_module(module)
    return module


bench = load()


def test_the_overhead_bench_measures_every_arm(tmp_path, capsys):
    """The command, at a tiny size: every arm is played in every round, the traced arms send the run's spans (the run span, a segment, 3 model calls, 2 tool calls), each number has its spread around it, and the table it prints is the one it makes from the file it wrote."""
    out = tmp_path / "result.json"
    assert bench.main(["--turns", "2", "--rounds", "3", "--out", str(out)]) == 0
    result = json.loads(out.read_text())
    assert result["spans_per_run"] == 7 and result["records_per_run"] > 7
    assert result["command"].endswith("--turns 2 --rounds 3")
    assert set(result["run_ms"]) == {"off", *result["added_ms"]} == set(bench.ARMS)
    for arms in (result["run_ms"], result["added_ms"]):
        for clocks in arms.values():
            for spread in clocks.values():
                assert spread["p10"] <= spread["median"] <= spread["p90"]
    assert bench.table(result) in capsys.readouterr().out


def test_the_adr_shows_the_committed_result():
    """ADR 0004's overhead table is the committed result file's, digit for digit, with the command that made it."""
    result = json.loads(RESULT.read_text())
    adr = ADR.read_text()
    assert bench.table(result) in adr
    assert result["command"] in adr
