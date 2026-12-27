"""Tests for benchmarks/long_run.py, the scripted run that is many windows long (CTX-3, ADR 0011).

The small job here takes well under a second. The committed result, of the big one, is in
benchmarks/results/long-run-400orders.json; its counts do not depend on the machine.
"""

from __future__ import annotations

import asyncio
import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "benchmarks" / "long_run.py"
RESULT = ROOT / "benchmarks" / "results" / "long-run-400orders.json"


@pytest.fixture(scope="module")
def bench() -> ModuleType:
    spec = importlib.util.spec_from_file_location("long_run", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["long_run"] = module  # dataclasses look their module up by name
    spec.loader.exec_module(module)
    return module


def check(bench: ModuleType, result: dict[str, Any]) -> None:
    """What the benchmark is for, whatever the size of the job."""
    runs, orders = result["runs"], result["orders"]
    plain = runs[bench.PLAIN]
    assert plain["stop_reason"] == "context_full" and plain["orders_paid"] < orders
    for arm in (bench.COMPACTED, bench.SIGNED, bench.KILLED):
        run = runs[arm]
        assert run["stop_reason"] == "answer" and run["orders_paid"] == orders, arm
        assert run["orders_paid_twice"] == 0 and run["refused_by_the_server"] == 0, arm
        assert run["windows"] > 3 and run["summaries"] >= 3, arm
        assert run["largest_request_tokens"] + bench.REPLY_ROOM <= result["window_tokens"], arm
        assert run["rules_read"] == run["summaries"] + 1 > 3, arm  # the same call each time
    for arm in (bench.COMPACTED, bench.SIGNED):
        assert runs[arm]["summaries_paid"] == runs[arm]["summaries"], arm
    killed = runs[bench.KILLED]
    assert killed["kills"] > 5
    assert killed["summaries"] < killed["summaries_paid"] <= killed["summaries"] + killed["kills"]
    assert result["killed_run_requests_the_other_never_sent"] == 0
    assert result["requests_the_killed_run_never_sent"] == 0


def test_a_small_job_passes_its_window_several_times_and_pays_each_order_once(bench, tmp_path):
    """The script as it is run, on 60 orders: without compaction the run ends context_full; with it, with signed reasoning, and through every kill, each order is paid once and the server refuses nothing."""
    out = tmp_path / "result.json"
    assert bench.main(["--orders", "60", "--window", "16000", "--out", str(out)]) == 0
    check(bench, json.loads(out.read_text(encoding="utf-8")))


def test_the_committed_result_holds_the_same(bench):
    result = json.loads(RESULT.read_text(encoding="utf-8"))
    check(bench, result)
    assert (result["orders"], result["window_tokens"]) == (400, 32_000)
    assert bench.table(result).count("\n") == 1 + len(bench.ARMS)


def test_the_stand_in_server_refuses_what_a_real_one_would(bench):
    """The benchmark would prove nothing against a server that takes everything: this one refuses a request with no room for its reply, and signed reasoning behind another history."""
    from meshloop import ProviderError
    from meshloop.types import ModelRequest

    server = bench.Server(orders=2, window=8_000, signs=True)
    first = ModelRequest(model="m", messages=(bench.UserMessage(content="Pay."),))

    async def run() -> None:
        asked = await server.complete(first)
        moved = (bench.UserMessage(content="Another task."), asked.message)
        with pytest.raises(ProviderError, match="another history"):
            await server.complete(first.model_copy(update={"messages": moved}))
        long = (bench.UserMessage(content="x" * 40_000),)
        with pytest.raises(ProviderError) as refused:
            await server.complete(first.model_copy(update={"messages": long}))
        assert refused.value.too_long and server.refused == 1

    asyncio.run(run())
