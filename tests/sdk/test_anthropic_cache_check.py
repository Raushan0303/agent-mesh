"""Tests for benchmarks/anthropic_cache_check.py, the live check of Anthropic's prompt cache and
of preserved thinking through meshloop (L-P2, BAR-5).

Nothing here reaches Anthropic. The script's own fake Messages API (``FakeAPI``, the one
``--dry-run`` uses) answers behind httpx2.MockTransport, and the network guard of this folder
(tests/nonet.py) blocks anything that would still go out. The live path is tested the same way,
with the fake in place of the network (``main(..., fake=...)``): its refusals, and that the key
it reads from the environment reaches no output.

The script sends through the anthropic SDK, an optional extra: where it is missing, as in the
lowest-dependency CI job, the module is skipped.
"""

from __future__ import annotations

import asyncio
import importlib.util
import json
import logging
import math
import os
import subprocess
import sys
import urllib.parse
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

pytest.importorskip("anthropic")
httpx2 = pytest.importorskip("httpx2")

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "benchmarks" / "anthropic_cache_check.py"
FAKE_KEY = "sk-ant-test-Zx9/Qw+Er7==-not-a-key"  # "/", "+" and "=" change when encoded
# USD per million tokens, from the reference (written out here, not taken from the script).
RATES = {"input": 0.10, "output": 0.50, "read": 0.01, "write_5m": 0.125, "write_1h": 0.20}


def load() -> ModuleType:
    spec = importlib.util.spec_from_file_location("anthropic_cache_check", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # its dataclasses look their module up by name
    spec.loader.exec_module(module)
    return module


check = load()


def forms(secret: str) -> list[str]:
    """The ways a key can show up in text: as is, JSON-escaped and percent-encoded."""
    return [
        secret,
        json.dumps(secret)[1:-1],
        urllib.parse.quote(secret, safe=""),
        urllib.parse.quote_plus(secret),
    ]


@pytest.fixture(autouse=True)
def env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """No credential, budget, address or SDK log setting from the machine running the tests."""
    for name in (
        "ANTHROPIC_API_KEY",
        "ANTHROPIC_AUTH_TOKEN",
        "ANTHROPIC_BASE_URL",
        "ANTHROPIC_CUSTOM_HEADERS",
        "ANTHROPIC_PROFILE",
        "ANTHROPIC_CONFIG_DIR",
        "ANTHROPIC_LOG",
        "PAID_BUDGET_USD",
    ):
        monkeypatch.delenv(name, raising=False)
    for name in ("HOME", "USERPROFILE", "APPDATA"):  # no profile from `ant auth login`
        monkeypatch.setenv(name, str(tmp_path))


def dry_run(tmp_path: Path, *argv: str, fake: Any = None) -> tuple[int, dict[str, Any], Any]:
    fake = fake or check.FakeAPI()
    out = tmp_path / "result.json"
    code = check.main(["--dry-run", "--out", str(out), *argv], fake=fake)
    return code, json.loads(out.read_text(encoding="utf-8")), fake


def priced(usage: dict[str, Any]) -> float:
    """One call's USD from its usage, worked out apart from the script."""
    split = usage.get("cache_creation") or {}
    return (
        usage["input_tokens"] * RATES["input"]
        + usage.get("cache_read_input_tokens", 0) * RATES["read"]
        + split.get("ephemeral_5m_input_tokens", 0) * RATES["write_5m"]
        + split.get("ephemeral_1h_input_tokens", 0) * RATES["write_1h"]
        + usage["output_tokens"] * RATES["output"]
    ) / 1_000_000


# ---------------------------------------------------------------------------------------------
# The dry run: the whole live code path, against the fake
# ---------------------------------------------------------------------------------------------


# The claims the tests below prove; scripts/proofs.py writes them into PROOFS.md.
# env="anthropic": they need the anthropic SDK, so CI's anthropic job proves them.
DRY_RUN_AND_REFUSALS = (
    "the live cache check sends nothing on a dry run, and a live run refuses without the "
    "paid-run wrapper's budget and a key"
)
NO_KEY_IN_OUTPUT = (
    "the live cache check never prints or writes the API key or an auth token, in any encoding"
)
COST_AND_BUDGET = (
    "the live cache check's cost is every exchange priced from its own usage, at its worst "
    "case when the reply is lost; meshloop's budget stops the cache check, and no layout or "
    "probe request that could pass the budget is sent"
)
VERDICT_BARS = (
    "the live cache check's verdicts hold the reference's bars: three calls whose reads "
    "cover the whole static prefix and at least 0.9 of each prompt from call 2, and a "
    "thinking probe that is conclusive only with a signed block, a clean control, the "
    "conversation check's own 400 or listing, and a drop for prefix_binding_mismatch"
)


@pytest.mark.proof(DRY_RUN_AND_REFUSALS, env="anthropic")
def test_the_dry_run_sends_nothing_out_and_writes_what_the_lead_reads(tmp_path, capsys):
    """The JSON holds what the wrapper and the lead read: the model, the date, the prices and
    their source, every call's usage, the read ratio, the probe's results, the verdicts,
    cost_usd and provider_reported_usd: null. Every request went to the fake."""
    code, record, fake = dry_run(tmp_path)

    assert code == 0
    assert record["dry_run"] is True and record["status"] == "done" and record["passed"] is True
    assert record["model"] == "claude-haiku-5-5" and record["date"][:2] == "20"
    assert record["base_url"] == "https://api.anthropic.com"
    prices = record["prices"]
    assert "cached 2026-11-03" in prices["source"] and "prompt-caching.md:144" in prices["source"]
    assert prices["cards"]["up_to_100k"] == {
        "input": 0.10,
        "output": 0.50,
        "cache_read": 0.01,
        "cache_write_5m": 0.125,
        "cache_write_1h": 0.20,
    }
    assert prices["cards"]["over_100k"]["input"] == 0.50
    assert prices["cards"]["over_100k"]["output"] == 2.50
    assert prices["passed_to_meshloop"]["claude-haiku-5-5"] == {
        "input": 0.10,
        "output": 0.50,
        "cache_read": 0.01,
        "cache_write": 0.125,
        "tiers": [
            {
                "above_input_tokens": 100_000,
                "input": 0.50,
                "output": 2.50,
                "cache_read": 0.05,
                "cache_write": 0.625,
            }
        ],
    }
    assert record["provider_reported_usd"] is None
    assert record["cost_usd"] > 0

    cache = record["cache_check"]
    assert cache["passed"] is True and all(cache["verdicts"].values())
    assert [c["call"] for c in cache["calls"]] == [1, 2, 3]
    assert cache["read_ratio"]["lowest_from_call_2"] >= 0.9
    assert all(c["usage"]["output_tokens"] > 0 for c in cache["calls"])

    probe = record["thinking_probe"]
    assert probe["conclusive"] is True and all(probe["verdicts"].values())
    assert probe["arm_a"]["outcome"] == "rejected"
    assert probe["arm_a"]["status"] == 400
    assert probe["arm_a"]["error_type"] == "invalid_request_error"
    assert probe["arm_b"]["dropped_blocks"] == 1
    assert probe["answer"].startswith("(dry run: the fake's answer")
    # The header's name as the reference gives it (preserved-thinking-migration.md, 2.2). Arm B
    # is not streamed, so its header is recorded too: the fake, as the reference warns, leaves
    # it off a streamed 200.
    for arm in ("arm_a", "arm_b"):
        assert probe[arm]["diagnosis_header"]["name"] == "anthropic-thinking-prefix-mismatch"
        assert probe[arm]["diagnosis_header"]["fields"]["pattern"] == "tail_kept"

    assert len(fake.requests) == len(record["exchanges"]) == 14
    out = capsys.readouterr().out
    assert out.splitlines()[0].startswith("anthropic_cache_check: claude-haiku-5-5, dry run")
    assert "result: passed" in out


@pytest.mark.proof(NO_KEY_IN_OUTPUT, env="anthropic")
def test_a_400_keeps_its_status_and_error_type_and_never_its_message(tmp_path):
    """The task's rule for the probe: a 400 is recorded by its status and its error type. Its
    message (which can echo the request) is read once, for whether it names the conversation
    check, and is kept nowhere."""
    _, record, _ = dry_run(tmp_path)

    arm_a = record["thinking_probe"]["arm_a"]
    assert set(arm_a) == {
        "exchanges",
        "status",
        "request_id",
        "outcome",
        "error_type",
        "conversation_check_400",
        "diagnosis_header",
    }
    assert arm_a["conversation_check_400"] is True
    text = json.dumps(record)
    assert "Invalid `signature`" not in text and "different conversation" not in text


@pytest.mark.proof(VERDICT_BARS, env="anthropic")
def test_the_requests_are_the_documented_shapes(tmp_path):
    """What went out: the cache check's breakpoints at one lifetime and its forced tool call;
    the beta header on every probe request; the keep-tail edit with the tool round verbatim;
    block_binding on arm B only, whose body is otherwise arm A's but not streamed (the
    reference's probe keeps stream off; neither field is in the compared prefix)."""
    _, _, fake = dry_run(tmp_path)
    requests = fake.requests
    cache, probe = requests[:3], requests[9:]

    for sent in cache:
        body = sent["body"]
        assert body["model"] == "claude-haiku-5-5" and sent["betas"] == []
        assert body["system"][-1]["cache_control"] == {"type": "ephemeral", "ttl": "5m"}
        assert body["cache_control"] == {"type": "ephemeral", "ttl": "5m"}
        assert body["tool_choice"] == {"type": "any", "disable_parallel_tool_use": True}
        assert body["max_tokens"] == 256 and "temperature" not in body
    systems = {json.dumps(s["body"]["system"]) for s in cache}
    assert len(systems) == 1  # one static system prompt, byte for byte, in all three calls

    assert all(s["betas"] == ["thinking-binding-controls-2026-08-01"] for s in probe)
    first, tool_round, control, arm_a, arm_b = (s["body"] for s in probe)
    assert first["tool_choice"] == {"type": "none"}
    assert tool_round["output_config"] == {"effort": "max"}
    assert arm_a["messages"][0] == {"role": "user", "content": check.PROBE_SUMMARY}
    assert arm_a["messages"][1:] == control["messages"][3:]  # the tool round, verbatim
    thinking = arm_a["messages"][1]["content"][0]
    assert thinking["type"] == "thinking" and thinking["signature"].startswith("dry-run-signature.")
    assert [b["type"] for b in arm_a["messages"][2]["content"]] == ["tool_result"]
    for replay in (control, arm_a, arm_b):
        assert replay["max_tokens"] == 16 and replay["tool_choice"] == {"type": "none"}
    assert arm_a["thinking"] == {"type": "adaptive"}
    assert arm_b["thinking"] == {
        "type": "adaptive",
        "block_binding": {"prefix_mismatch_behavior": "drop_block"},
    }
    assert arm_a["stream"] is True and "stream" not in arm_b
    assert {k: v for k, v in arm_a.items() if k not in ("thinking", "stream")} == {
        k: v for k, v in arm_b.items() if k != "thinking"
    }


@pytest.mark.proof(VERDICT_BARS, env="anthropic")
def test_without_the_field_a_block_that_reached_the_model_is_counted(tmp_path):
    """The other documented outcome of arm A: no 400, and the block that failed the check
    listed as thinking_mismatch_allowed (the beta header lists it)."""
    code, record, _ = dry_run(tmp_path, fake=check.FakeAPI(unset_field="allow"))

    probe = record["thinking_probe"]
    assert code == 0 and probe["conclusive"] is True
    assert probe["arm_a"]["outcome"] == "allowed" and probe["arm_a"]["allowed_blocks"] == 1
    assert "thinking_mismatch_allowed" in probe["answer"]
    assert probe["arm_b"]["outcome"] == "dropped"


@pytest.mark.proof(VERDICT_BARS, env="anthropic")
def test_a_cache_that_reads_nothing_fails_the_check_and_shows_meshloops_warning(tmp_path):
    """The verdicts can fail: with a cache that never holds anything, calls 2 and 3 read
    nothing, and meshloop's "read nothing from the cache" warning lands in the JSON."""
    code, record, _ = dry_run(tmp_path, fake=check.FakeAPI(caching=False))

    cache = record["cache_check"]
    assert code == 1 and record["passed"] is False and cache["passed"] is False
    assert cache["verdicts"]["call_1_wrote_the_prefix"] is False
    assert cache["verdicts"]["later_calls_read_the_static_prefix"] is True  # 0 >= 0
    assert cache["verdicts"]["read_ratio_at_least_0.9"] is False
    assert cache["verdicts"]["no_cache_miss_warning"] is False
    [warning] = cache["cache_miss_warnings"]
    assert "read nothing from the cache" in warning
    assert any("read nothing from the cache" in w["message"] for w in record["warnings"])


def test_a_one_hour_cache_is_sent_and_priced_at_twice_input(tmp_path):
    """--ttl 1h: both breakpoints ask for an hour, meshloop gets the 2x write price (so the
    Agent's TTL check is quiet), and the writes are priced at $0.20."""
    code, record, fake = dry_run(tmp_path, "--ttl", "1h")

    assert code == 0
    assert record["prices"]["passed_to_meshloop"]["claude-haiku-5-5"]["cache_write"] == 0.20
    body = fake.requests[0]["body"]
    assert body["cache_control"] == {"type": "ephemeral", "ttl": "1h"}
    assert body["system"][-1]["cache_control"] == {"type": "ephemeral", "ttl": "1h"}
    first = record["cache_check"]["calls"][0]
    written = first["usage"]["cache_creation_input_tokens"]
    assert first["usage"]["cache_creation"]["ephemeral_1h_input_tokens"] == written > 0
    assert first["cost_usd"] == pytest.approx(priced(first["usage"]))
    assert record["warnings"] == []


# ---------------------------------------------------------------------------------------------
# The cost: the script's own count, from every exchange's usage
# ---------------------------------------------------------------------------------------------


@pytest.mark.proof(COST_AND_BUDGET, env="anthropic")
def test_cost_usd_is_every_exchange_priced_from_its_own_usage(tmp_path):
    """cost_usd (which the wrapper's ledger reads) is the sum over every exchange, each priced
    from the usage the API returned; a 400 ran nothing and costs nothing. For the cache check
    it agrees with what meshloop logged in model_responded."""
    _, record, _ = dry_run(tmp_path)

    total = 0.0
    for exchange in record["exchanges"]:
        if exchange["status"] == 200:
            assert exchange["billed_as"] == "usage"
            assert exchange["cost_usd"] == pytest.approx(priced(exchange["usage"]))
            total += priced(exchange["usage"])
        else:
            assert exchange["billed_as"] == "not_billed" and exchange["cost_usd"] == 0
    assert record["cost_usd"] == pytest.approx(total)
    cache = record["cache_check"]
    calls = sum(priced(c["usage"]) for c in cache["calls"])
    assert record["meshloop_reported_usd"] == pytest.approx(calls)
    assert cache["informational"]["meshloop_cost_agrees"] is True


@pytest.mark.proof(COST_AND_BUDGET, env="anthropic")
def test_usage_cost_splits_the_writes_by_lifetime_and_prices_a_long_prompt_higher():
    usage = {
        "input_tokens": 1000,
        "cache_read_input_tokens": 2000,
        "cache_creation_input_tokens": 300,
        "cache_creation": {"ephemeral_5m_input_tokens": 100, "ephemeral_1h_input_tokens": 200},
        "output_tokens": 50,
    }
    usd, card = check.usage_cost(usage, "5m")
    assert card == "up_to_100k"
    assert usd == pytest.approx(
        (1000 * 0.10 + 2000 * 0.01 + 100 * 0.125 + 200 * 0.20 + 50 * 0.5) / 1e6
    )

    unsplit = {k: v for k, v in usage.items() if k != "cache_creation"}
    assert check.usage_cost(unsplit, "1h")[0] == pytest.approx(
        (1000 * 0.10 + 2000 * 0.01 + 300 * 0.20 + 50 * 0.5) / 1e6
    )
    assert check.usage_cost(unsplit, "5m")[0] == pytest.approx(
        (1000 * 0.10 + 2000 * 0.01 + 300 * 0.125 + 50 * 0.5) / 1e6
    )

    at_the_line = {"input_tokens": 100_000, "output_tokens": 10}
    assert check.usage_cost(at_the_line, None) == (
        pytest.approx((100_000 * 0.10 + 10 * 0.50) / 1e6),
        "up_to_100k",
    )
    long = {
        "input_tokens": 60_000,
        "cache_read_input_tokens": 40_000,
        "cache_creation_input_tokens": 1,
        "output_tokens": 10,
    }
    usd, card = check.usage_cost(long, "5m")
    assert card == "over_100k"
    assert usd == pytest.approx((60_000 * 0.50 + 40_000 * 0.05 + 1 * 0.625 + 10 * 2.50) / 1e6)


def exchange(**fields: Any) -> Any:
    body = json.dumps({"max_tokens": 100, "cache_control": {"type": "ephemeral"}}).encode()
    made = check.Exchange(n=1, step="test", body=body, sent={}, max_tokens=100, ttl="5m")
    for name, value in fields.items():
        setattr(made, name, value)
    return made


@pytest.mark.proof(COST_AND_BUDGET, env="anthropic")
def test_an_exchange_without_a_whole_reply_counts_at_its_worst_case():
    """What the ledger charges when a reply did not end: a reply that broke off after
    message_start pays its prompt as counted and all the output it could have written; one
    with no reply at all pays the worst case of its size; an error or a refused connection
    pays nothing."""
    usage = {"input_tokens": 1000, "output_tokens": 1}
    broke_off = exchange(state="answered", status=200, started=True, usage=usage)
    usd, billed_as, _ = broke_off.cost()
    assert billed_as == "usage_with_worst_output"
    assert usd == pytest.approx((1000 * 0.10 + 100 * 0.50) / 1e6)

    lost = exchange(state="broken")
    usd, billed_as, _ = lost.cost()
    tokens = len(lost.body) + check.SLACK_TOKENS  # a token is at least a byte, plus slack
    assert billed_as == "worst_case"
    assert usd == pytest.approx((tokens * 0.125 + 100 * 0.50) / 1e6)
    assert exchange(state="sending").cost()[1] == "worst_case"

    assert exchange(state="answered", status=400).cost() == (0.0, "not_billed", None)
    assert exchange(state="answered", status=200, started=False).cost()[0] == 0
    assert exchange(state="not_sent").cost() == (0.0, "not_sent", None)


@pytest.mark.proof(COST_AND_BUDGET, env="anthropic")
def test_a_probe_request_that_would_pass_the_budget_is_not_sent(tmp_path, monkeypatch):
    """The probe sends a request only when what was spent plus its worst case fits in
    PAID_BUDGET_USD: here the cache check fits and the probe's first request does not, so it
    stops there, within the budget. (The cache check's Agent is bounded differently: it stops
    once its spend passes the budget, see the next test.)"""
    monkeypatch.setenv("PAID_BUDGET_USD", "0.0025")
    code, record, fake = dry_run(tmp_path)

    probe = record["thinking_probe"]
    assert code == 1 and record["budget_usd"] == 0.0025
    assert record["cache_check"]["passed"] is True
    assert "would pass the budget" in probe["skipped"] and probe["conclusive"] is False
    assert len(fake.requests) == 3 and record["cost_usd"] <= 0.0025
    layouts = record["layout_check"]
    assert "would pass the budget" in layouts["skipped"] and layouts["passed"] is False


@pytest.mark.proof(COST_AND_BUDGET, env="anthropic")
def test_no_run_may_spend_more_than_five_cents(tmp_path, monkeypatch):
    """The wrapper's budget may be meant for a larger run, or be a typing error."""
    monkeypatch.setenv("ANTHROPIC_API_KEY", FAKE_KEY)
    monkeypatch.setenv("PAID_BUDGET_USD", "25")
    out = tmp_path / "result.json"
    fake = check.FakeAPI()
    assert check.main(["--out", str(out)], fake=fake) == 0
    record = json.loads(out.read_text(encoding="utf-8"))
    assert record["dry_run"] is False and record["budget_usd"] == check.MOST_USD == 0.05
    assert record["cost_usd"] < 0.05


# ---------------------------------------------------------------------------------------------
# The layouts: where a line that changes may stand, and what the cache saves
# ---------------------------------------------------------------------------------------------

LAYOUT_SAVINGS = (
    "the live cache check sends one conversation under three layouts, the same but for one "
    "line, and passes only when meshloop's own saves money and is the cheapest"
)
OWN, AT_START, AT_END = (
    "nothing_changes_before_the_end",
    "changes_at_the_start_of_system",
    "changes_at_the_end_of_system",
)


@pytest.mark.proof(LAYOUT_SAVINGS, env="anthropic")
def test_one_run_says_which_layout_is_read_and_what_that_saves(tmp_path, capsys):
    """The saving is against the same tokens at the input price, worked out from the API's own counts, so it needs no paid run without a cache. On the fake, as in the reference, a changed system prompt is never read: each of its calls pays the write rate, a quarter more than no cache at all."""
    code, record, _ = dry_run(tmp_path)
    check_ = record["layout_check"]
    layouts = check_["layouts"]
    assert code == 0 and check_["passed"] is True and all(check_["verdicts"].values())
    assert list(layouts) == [OWN, AT_START, AT_END]
    calls = record["cache_check"]["calls"]
    prompts = sum(priced({**c["usage"], "output_tokens": 0}) for c in calls)
    assert layouts[OWN]["prompt_usd"] == pytest.approx(prompts)
    uncached = sum(c["prompt_tokens"] for c in calls) * RATES["input"] / 1e6
    assert layouts[OWN]["prompt_usd_without_a_cache"] == pytest.approx(uncached)
    assert layouts[OWN]["saving"] == pytest.approx(1 - prompts / uncached)
    assert layouts[OWN]["saving"] > 0.5 and layouts[OWN]["hit_rate"] > 0.6
    for name in (AT_START, AT_END):
        assert layouts[name]["cache_read_tokens"] == 0
        assert layouts[name]["saving"] == pytest.approx(-0.25)
    assert f"{OWN}: 3 prompts" in capsys.readouterr().out


@pytest.mark.proof(LAYOUT_SAVINGS, env="anthropic")
def test_the_layouts_differ_in_one_line_of_the_system_prompt_only(tmp_path):
    _, _, fake = dry_run(tmp_path)
    bodies = [sent["body"] for sent in fake.requests]
    own, at_start, at_end = bodies[:3], bodies[3:6], bodies[6:9]

    def system(body: dict[str, Any]) -> list[str]:
        [block] = body["system"]
        lines = block["text"].split("\n")
        return [line for line in lines if not line.startswith("Price desk handbook, run ")]

    for layout, where in ((at_start, 0), (at_end, -1)):
        changing = [system(body)[where] for body in layout]
        assert changing == [f"This is call {n}." for n in (1, 2, 3)]
        for body, same in zip(layout, own, strict=True):
            rest = [line for line in system(body) if not line.startswith("This is call ") and line]
            assert rest == [line for line in system(same) if line]
            assert {k: v for k, v in body.items() if k != "system"} == {
                k: v for k, v in same.items() if k != "system"
            }
    runs = {
        body["system"][0]["text"].split("Price desk handbook, run ")[1][:60] for body in bodies[:9]
    }
    assert len(runs) == 3  # no layout reads what another one wrote


@pytest.mark.proof(LAYOUT_SAVINGS, env="anthropic")
def test_a_cache_that_is_never_read_fails_the_layouts(tmp_path):
    """Every layout costs the same, so nothing was shown about them."""
    code, record, _ = dry_run(tmp_path, fake=check.FakeAPI(caching=False))
    verdicts = record["layout_check"]["verdicts"]
    assert code == 1 and record["layout_check"]["passed"] is False
    assert verdicts["every_layout_made_three_calls"] is True
    assert verdicts["meshloop_layout_saves_money"] is False
    assert verdicts["meshloop_layout_is_the_cheapest"] is False


# ---------------------------------------------------------------------------------------------
# The live path: refusals, and the key
# ---------------------------------------------------------------------------------------------


@pytest.mark.proof(DRY_RUN_AND_REFUSALS, env="anthropic")
@pytest.mark.parametrize(
    ("budget", "key", "missing"),
    [
        (None, FAKE_KEY, "PAID_BUDGET_USD is not set"),
        ("0.03", None, "ANTHROPIC_API_KEY is not set"),
        (None, None, "PAID_BUDGET_USD is not set"),
        ("abc", FAKE_KEY, "PAID_BUDGET_USD is not a positive number"),
        ("0", FAKE_KEY, "PAID_BUDGET_USD is not a positive number"),
        ("inf", FAKE_KEY, "PAID_BUDGET_USD is not a positive number"),
    ],
    ids=["no-budget", "no-key", "neither", "budget-not-a-number", "budget-zero", "budget-inf"],
)
def test_a_live_run_refuses_without_the_wrappers_budget_and_a_key(
    tmp_path, capsys, monkeypatch, budget, key, missing
):
    """It sends nothing unless both are set. Inside the wrapper (PAID_BUDGET_USD set) it still
    writes a result, at cost 0, so the ledger does not count the whole budget."""
    if budget is not None:
        monkeypatch.setenv("PAID_BUDGET_USD", budget)
    if key is not None:
        monkeypatch.setenv("ANTHROPIC_API_KEY", key)
    fake = check.FakeAPI()
    out = tmp_path / "result.json"

    assert check.main(["--out", str(out)], fake=fake) == 2

    captured = capsys.readouterr()
    assert fake.requests == []
    assert missing in captured.err and "Nothing was sent." in captured.err
    if budget is None:
        assert not out.exists()
    else:
        refusal = json.loads(out.read_text(encoding="utf-8"))
        assert refusal["status"] == "refused" and refusal["cost_usd"] == 0.0
        assert refusal["provider_reported_usd"] is None
    text = captured.out + captured.err + (out.read_text(encoding="utf-8") if out.exists() else "")
    assert not any(form in text for form in forms(FAKE_KEY))


@pytest.mark.proof(NO_KEY_IN_OUTPUT, env="anthropic")
def test_a_key_in_the_environment_never_reaches_any_output(tmp_path, capsys, caplog, monkeypatch):
    """The live path reads ANTHROPIC_API_KEY and sends it. Here the fake echoes the credential
    it got into its error messages, a response header and its replies' text, as a careless
    proxy might: no form of the key reaches stdout, stderr, the JSON or a log record, even
    with every logger at DEBUG (the SDK's own debug log shows each response's headers, so the
    script keeps it at INFO while it runs)."""
    monkeypatch.setenv("ANTHROPIC_API_KEY", FAKE_KEY)
    monkeypatch.setenv("PAID_BUDGET_USD", "0.03")
    caplog.set_level(logging.DEBUG)
    fake = check.FakeAPI(echo_credential=True)
    out = tmp_path / "result.json"

    code = check.main(["--out", str(out)], fake=fake)

    record = json.loads(out.read_text(encoding="utf-8"))
    assert code == 0 and record["dry_run"] is False and record["passed"] is True
    assert all(FAKE_KEY in credential for credential in fake.credentials)  # it was sent
    assert record["thinking_probe"]["arm_a"]["status"] == 400  # and echoed back in the 400
    captured = capsys.readouterr()
    assert any(r.name == "httpx2" for r in caplog.records)  # the logs were captured
    logs = "\n".join(f"{r.name} {r.getMessage()} {r.args!r}" for r in caplog.records)
    text = captured.out + captured.err + out.read_text(encoding="utf-8") + logs
    for form in forms(FAKE_KEY):
        assert form not in text
    assert "sk-ant-" not in text


# tests/nonet.py guards this process only, so the child that runs the script as a program blocks
# its own sockets: a refusal opens none, not even to this machine.
NO_NETWORK = """
import runpy, socket, sys

def refuse(*args, **kwargs):
    raise RuntimeError("the script tried to use the network")

socket.socket.connect = socket.socket.connect_ex = socket.socket.sendto = refuse
socket.getaddrinfo = refuse
sys.argv = sys.argv[1:]
runpy.run_path(sys.argv[0], run_name="__main__")
"""


@pytest.mark.proof(DRY_RUN_AND_REFUSALS, env="anthropic")
def test_the_script_refuses_when_run_as_a_program_without_the_wrapper(tmp_path):
    """The command line the wrapper runs: without PAID_BUDGET_USD it stops before it builds
    anything that could send, here with the child's network blocked."""
    env = {k: v for k, v in os.environ.items() if k not in ("PAID_BUDGET_USD", "ANTHROPIC_API_KEY")}
    env["PYTHONPATH"] = str(ROOT / "src")
    out = tmp_path / "result.json"
    done = subprocess.run(
        [sys.executable, "-c", NO_NETWORK, str(SCRIPT), "--out", str(out)],
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert done.returncode == 2, done.stderr
    assert "refused: PAID_BUDGET_USD is not set" in done.stderr and not out.exists()


@pytest.mark.proof(COST_AND_BUDGET, env="anthropic")
def test_the_cache_checks_agent_stops_once_its_spend_passes_the_budget(tmp_path, monkeypatch):
    """The cache check hands PAID_BUDGET_USD to meshloop as budget_usd, with prices=, so that
    meshloop's own budget can stop it: with a budget below call 1's cost ($0.000340 on the
    fake), the Agent stops after that call with stop_reason budget, and the probe, which
    checks before each request, sends nothing."""
    monkeypatch.setenv("PAID_BUDGET_USD", "0.0003")
    code, record, fake = dry_run(tmp_path)

    agent = record["cache_check"]["agent"]
    assert code == 1 and record["budget_usd"] == 0.0003
    assert agent["stop_reason"] == "budget" and agent["turns"] == 1
    assert agent["cost_usd"] == pytest.approx(priced(record["cache_check"]["calls"][0]["usage"]))
    assert "would pass the budget" in record["thinking_probe"]["skipped"]
    assert len(fake.requests) == 1


@pytest.mark.proof(COST_AND_BUDGET, env="anthropic")
@pytest.mark.parametrize(
    ("times", "sent"),
    [
        pytest.param(0.001, 0, id="far-below-one-attempt"),
        pytest.param(2.0, 0, id="one-attempt-fits-but-not-three"),
        pytest.param(3.5, 1, id="three-attempts-fit"),
    ],
)
def test_arm_b_is_not_sent_when_its_worst_case_would_pass_the_budget(times, sent):
    """Arm B has its own check, before the SDK sends it: arm A's body, at its worst case and
    with every retry (1 + RETRIES attempts, each of which can be billed), must fit in what is
    left of the budget. A budget that holds one attempt but not three is not enough."""
    fake = check.FakeAPI()
    body = json.dumps(
        {"model": check.MODEL, "max_tokens": 16, "messages": [{"role": "user", "content": "Hi"}]}
    ).encode()
    arm_a = check.Exchange(n=1, step="arm A", body=body, sent={}, max_tokens=16, ttl="5m")
    assert check.RETRIES == 2
    ctx = check.Context(
        dry_run=True,
        key=check.DRY_RUN_KEY,
        budget=arm_a.worst_case() * times,
        ttl="5m",
        fake=fake,
        forms=(),
        collector=check.Collector(()),
    )
    import anthropic

    client = anthropic.AsyncAnthropic(
        api_key=ctx.key,
        base_url=check.BASE_URL,
        max_retries=0,
        http_client=anthropic.DefaultAsyncHttpxClient(transport=ctx.transport()),
    )
    prober = check.Prober(ctx, client, None)

    if sent:
        result, exchanges = asyncio.run(prober.drop_block(arm_a))
        assert result["status"] == 200 and len(exchanges) == 1
    else:
        with pytest.raises(check.OverBudget, match="arm B"):
            asyncio.run(prober.drop_block(arm_a))
    assert len(fake.requests) == len(ctx.ledger.exchanges) == sent


class ReadsLess(check.FakeAPI):
    """A cache that reads less than it holds: ``short`` tokens of every read are billed as
    fresh input instead."""

    def __init__(self, short: float) -> None:
        super().__init__()
        self.short = short

    def _usage(self, body: dict[str, Any], dropped: list[tuple[int, int]]) -> dict[str, Any]:
        usage = super()._usage(body, dropped)
        read = usage["cache_read_input_tokens"]
        moved = int(read * self.short) if self.short < 1 else int(min(read, self.short))
        usage["cache_read_input_tokens"] = read - moved
        usage["input_tokens"] += moved
        return usage


@pytest.mark.proof(VERDICT_BARS, env="anthropic")
@pytest.mark.parametrize(
    ("short", "ratio_ok", "prefix_ok"),
    [
        pytest.param(0.3, False, False, id="reads-0.7-of-each-prompt"),
        pytest.param(150, True, False, id="reads-0.93-but-not-the-whole-prefix"),
    ],
)
def test_the_cache_verdicts_hold_the_reference_bars(tmp_path, short, ratio_ok, prefix_ok):
    """The two read verdicts are separate bars: from call 2, reads must be at least 0.9 of
    each prompt (here 0.7 fails it, and a bar of 0.5 would let it pass), and must cover all of
    what call 1 cached (here 150 tokens short, at a ratio of about 0.93, fails that bar alone)."""
    code, record, _ = dry_run(tmp_path, fake=ReadsLess(short))

    cache = record["cache_check"]
    lowest = cache["read_ratio"]["lowest_from_call_2"]
    assert cache["read_ratio"]["bar"] == 0.9
    assert (0.5 < lowest < 0.9) if not ratio_ok else (0.9 <= lowest < 0.95)
    assert cache["verdicts"]["read_ratio_at_least_0.9"] is ratio_ok
    assert cache["verdicts"]["later_calls_read_the_static_prefix"] is prefix_ok
    assert cache["verdicts"]["call_1_wrote_the_prefix"] is True
    assert cache["verdicts"]["no_cache_miss_warning"] is True  # something was read
    assert code == 1 and cache["passed"] is False and record["passed"] is False


class DirtyControl(check.FakeAPI):
    """A check that fails the control replay too, which has no edit: the probe's premise."""

    def _failing(self, body: dict[str, Any]) -> list[tuple[int, int]]:
        failing = super()._failing(body)
        first = body["messages"][0].get("content")
        if body.get("max_tokens") == 16 and first != check.PROBE_SUMMARY:  # the control
            return failing or self._thinking(body)
        return failing


@pytest.mark.proof(VERDICT_BARS, env="anthropic")
def test_a_control_that_fails_the_check_makes_the_probe_inconclusive(tmp_path):
    """The control replays the tool round with no edit, so it must come back clean: when it
    does not, the arms say nothing about the edit, and the probe is not conclusive."""
    code, record, _ = dry_run(tmp_path, fake=DirtyControl())

    probe = record["thinking_probe"]
    assert probe["control"]["outcome"] == "rejected"
    assert probe["verdicts"]["control_clean"] is False
    assert probe["arm_a"]["outcome"] == "rejected" and probe["arm_b"]["outcome"] == "dropped"
    assert probe["conclusive"] is False and code == 1


@pytest.mark.proof(DRY_RUN_AND_REFUSALS, env="anthropic")
def test_a_live_run_writes_its_result_before_it_sends(tmp_path, monkeypatch):
    """Inside the wrapper the result file exists, with status running and no cost, before the
    first request, so a run that dies hard leaves no stale result and no made-up cost: the
    wrapper's ledger then counts the whole budget (paid-run.sh, cost_usd null)."""
    monkeypatch.setenv("ANTHROPIC_API_KEY", FAKE_KEY)
    monkeypatch.setenv("PAID_BUDGET_USD", "0.03")
    out = tmp_path / "result.json"
    out.write_text('{"status": "done", "cost_usd": 0.0, "passed": true}\n')  # a stale one
    seen: list[dict[str, Any]] = []

    async def dies(ctx: Any, record: dict[str, Any], price: Any) -> None:
        seen.append(json.loads(out.read_text(encoding="utf-8")))
        raise RuntimeError("the run died")

    monkeypatch.setattr(check, "run_all", dies)
    fake = check.FakeAPI()

    assert check.main(["--out", str(out)], fake=fake) == 1

    [placeholder] = seen
    assert placeholder["status"] == "running" and placeholder["cost_usd"] is None
    assert placeholder["passed"] is False and placeholder["dry_run"] is False
    assert fake.requests == []
    final = json.loads(out.read_text(encoding="utf-8"))
    assert final["status"] == "error" and final["error"] == "RuntimeError: the run died"


@pytest.mark.proof(NO_KEY_IN_OUTPUT, env="anthropic")
def test_the_sdks_debug_log_setting_is_ignored(tmp_path):
    """ANTHROPIC_LOG=debug makes the SDK, at its first import, send its own and httpx2's log to
    stderr, response headers included. The script drops the setting before that import: run as
    a program (a dry run, network blocked), it prints no SDK log line."""
    env = {k: v for k, v in os.environ.items() if k not in ("PAID_BUDGET_USD", "ANTHROPIC_API_KEY")}
    env |= {"PYTHONPATH": str(ROOT / "src"), "ANTHROPIC_LOG": "debug"}
    out = tmp_path / "result.json"
    done = subprocess.run(
        [sys.executable, "-c", NO_NETWORK, str(SCRIPT), "--dry-run", "--out", str(out)],
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert done.returncode == 0, done.stderr
    assert json.loads(out.read_text(encoding="utf-8"))["passed"] is True
    assert "HTTP Request" not in done.stderr and " - httpx2:" not in done.stderr
    assert done.stderr == ""


@pytest.mark.proof(COST_AND_BUDGET, env="anthropic")
def test_the_prices_follow_the_reference():
    """The rates the script prices with, against the reference's multiples: reads 0.1x input,
    5-minute writes 1.25x, 1-hour writes 2x, on both cards."""
    for card in check.CARDS.values():
        assert math.isclose(card["cache_read"], card["input"] * 0.1)
        assert math.isclose(card["cache_write_5m"], card["input"] * 1.25)
        assert math.isclose(card["cache_write_1h"], card["input"] * 2.0)
    assert check.LONG_PROMPT == 100_000 and check.CACHE_MINIMUM == 512


@pytest.mark.proof(NO_KEY_IN_OUTPUT, env="anthropic")
def test_scrub_removes_every_form_of_the_key_and_anything_shaped_like_one():
    """The last guard on every line and on the JSON: the key as is, JSON-escaped, with its
    slashes escaped, and percent-encoded, plus any other text shaped like an Anthropic key."""
    found = check.secret_forms(FAKE_KEY, None, "")
    text = " | ".join([*forms(FAKE_KEY), FAKE_KEY.replace("/", "\\/"), "sk-ant-api03-another0key"])
    clean = check.scrub(text, found)
    assert clean.count("***") == 6
    assert "Zx9" not in clean and "sk-ant-" not in clean
    assert check.secret_forms("short", None) == ()  # too short to be a key: never matched


# ---------------------------------------------------------------------------------------------
# The gates behind the verdicts and the ledger (round 2)
# ---------------------------------------------------------------------------------------------


class _Breaks(httpx2.AsyncByteStream):
    """A reply body that breaks off after its first bytes."""

    async def __aiter__(self):  # type: ignore[override]
        yield b'{"type": "mess'
        raise httpx2.ReadError("the connection broke off")


def _raises(exc: Exception) -> Any:
    def handler(request: httpx2.Request) -> httpx2.Response:
        raise exc

    return handler


@pytest.mark.proof(COST_AND_BUDGET, env="anthropic")
@pytest.mark.parametrize(
    ("handler", "raised", "state", "billed_as"),
    [
        pytest.param(
            _raises(httpx2.ReadTimeout("timed out")),
            httpx2.ReadTimeout,
            "broken",
            "worst_case",
            id="no-reply-in-time",
        ),
        pytest.param(
            _raises(httpx2.RemoteProtocolError("peer closed")),
            httpx2.RemoteProtocolError,
            "broken",
            "worst_case",
            id="connection-dropped",
        ),
        pytest.param(
            lambda request: httpx2.Response(200, stream=_Breaks()),
            httpx2.ReadError,
            "broken",
            "worst_case",
            id="reply-broke-off-mid-body",
        ),
        pytest.param(
            _raises(httpx2.ConnectError("refused")),
            httpx2.ConnectError,
            "not_sent",
            "not_sent",
            id="no-connection",
        ),
    ],
)
def test_a_reply_lost_after_the_request_went_out_is_billed_at_its_worst_case(
    handler, raised, state, billed_as
):
    """The recording transport's part of the ledger: once the request may have reached the
    API, a lost reply is "broken" and the ledger charges its worst case (the API may have run
    it in full); only a connection that was never made costs nothing."""
    ledger = check.Ledger()
    recorder = check.Recorder(httpx2.MockTransport(handler), ledger)
    body = {
        "model": check.MODEL,
        "max_tokens": 100,
        "messages": [{"role": "user", "content": "Hi"}],
    }
    request = httpx2.Request("POST", f"{check.BASE_URL}/v1/messages", json=body)

    with pytest.raises(raised):
        asyncio.run(recorder.handle_async_request(request))

    [lost] = ledger.exchanges
    usd, how, _ = lost.cost()
    assert (lost.state, how) == (state, billed_as)
    if state == "broken":
        assert usd == pytest.approx(lost.worst_case()) and usd > 0
    else:
        assert usd == 0
    assert ledger.cost() == usd


class OtherRejection(check.FakeAPI):
    """Arm A gets a 400 of the same status and type, for another reason than the check's."""

    def _error(
        self, status: int, kind: str, message: str, credential: str, headers: dict[str, str]
    ) -> httpx2.Response:
        if "different conversation" in message:
            message = "messages.1.content.0: this block is malformed"
        return super()._error(status, kind, message, credential, headers)


@pytest.mark.proof(VERDICT_BARS, env="anthropic")
def test_a_400_for_another_reason_is_not_counted_as_the_checks_answer(tmp_path):
    """Arm A's question is what the conversation check does after the edit. A 400 whose
    message does not name that check answers something else: the probe says so, and is not
    conclusive."""
    code, record, _ = dry_run(tmp_path, fake=OtherRejection())

    probe = record["thinking_probe"]
    arm_a = probe["arm_a"]
    assert (arm_a["outcome"], arm_a["status"]) == ("rejected", 400)
    assert arm_a["error_type"] == "invalid_request_error"
    assert arm_a["conversation_check_400"] is False
    assert probe["verdicts"]["arm_a_answered"] is False
    assert probe["verdicts"]["arm_b_dropped_the_block"] is True  # the rest still holds
    assert "(the conversation check)" not in probe["answer"]
    assert probe["conclusive"] is False and code == 1


@pytest.mark.proof(VERDICT_BARS, env="anthropic")
def test_a_block_dropped_for_another_reason_is_not_the_edits_drop(tmp_path):
    """Arm B must drop the block for the edit, "prefix_binding_mismatch". A drop for another
    documented reason (here "model_binding_mismatch", a model that cannot read the block) is
    recorded by its reason, and leaves the probe inconclusive."""
    fake = check.FakeAPI(drop_reason="model_binding_mismatch")
    code, record, _ = dry_run(tmp_path, fake=fake)

    probe = record["thinking_probe"]
    arm_b = probe["arm_b"]
    assert arm_b["outcome"] == "dropped" and arm_b["dropped_blocks"] == 1
    assert arm_b["dropped_by_reason"] == {"model_binding_mismatch": 1}
    assert probe["verdicts"]["arm_b_dropped_the_block"] is False
    assert probe["verdicts"]["arm_a_answered"] is True
    assert probe["answer"].endswith(
        "with drop_block: dropped by reason {'model_binding_mismatch': 1}, none for "
        "prefix_binding_mismatch (HTTP 200)."
    )
    assert probe["conclusive"] is False and code == 1


class Unsigned(check.FakeAPI):
    """The tool round (the only request at effort "max") brings its tool call without a signed
    thinking block, ``unsigned`` times: with no thinking block at all (an adaptive model may
    not think on a short turn), or with one whose signature is empty."""

    def __init__(self, unsigned: int, how: str) -> None:
        super().__init__()
        self.unsigned, self.how, self.rounds = unsigned, how, 0

    def _reply(
        self, body: dict[str, Any], credential: str, n: int
    ) -> tuple[list[dict[str, Any]], str, int]:
        blocks, stop_reason, output = super()._reply(body, credential, n)
        if (body.get("output_config") or {}).get("effort") == "max":
            self.rounds += 1
            if self.rounds <= self.unsigned:
                if self.how == "no-block":
                    blocks = [b for b in blocks if b["type"] != "thinking"]
                else:
                    blocks = [
                        b | {"signature": ""} if b["type"] == "thinking" else b for b in blocks
                    ]
        return blocks, stop_reason, output


@pytest.mark.proof(VERDICT_BARS, env="anthropic")
@pytest.mark.parametrize("how", ["no-block", "empty-signature"])
def test_a_tool_round_without_a_signed_block_is_sent_once_more(tmp_path, how):
    """The probe needs a signed thinking block to replay: a tool round that brings only its
    tool call is not used, and the round is sent a second time, which here brings one."""
    fake = Unsigned(1, how)
    code, record, _ = dry_run(tmp_path, fake=fake)

    probe = record["thinking_probe"]
    rounds = probe["tool_round"]
    assert check.MINT_ATTEMPTS == 2 and len(rounds) == 2 and fake.rounds == 2
    assert (rounds[0]["signed_thinking_blocks"], rounds[0]["tool_calls"]) == (0, ["get_price"])
    assert (rounds[1]["signed_thinking_blocks"], rounds[1]["tool_calls"]) == (1, ["get_price"])
    assert probe["verdicts"]["minted_a_signed_thinking_block"] is True
    assert probe["control"]["outcome"] == "clean" and probe["arm_a"]["outcome"] == "rejected"
    assert probe["conclusive"] is True and code == 0
    assert len(record["exchanges"]) == 15  # the cache check's 3, the layouts' 6, the probe's 6


@pytest.mark.proof(VERDICT_BARS, env="anthropic")
def test_a_probe_that_never_gets_a_signed_block_stops_after_two_rounds(tmp_path):
    """Two tool rounds without a signed thinking block: the probe stops there and sends no
    replay, since there is nothing to replay."""
    fake = Unsigned(2, "no-block")
    code, record, _ = dry_run(tmp_path, fake=fake)

    probe = record["thinking_probe"]
    assert len(probe["tool_round"]) == 2 and fake.rounds == 2
    assert probe["skipped"] == "no tool round brought a signed thinking block and a tool call"
    assert "control" not in probe and probe["verdicts"]["minted_a_signed_thinking_block"] is False
    assert probe["conclusive"] is False and code == 1
    assert len(fake.requests) == 3 + 6 + 1 + 2


class StopsAfterTwo(check.FakeAPI):
    """The cache check's second reply is a text answer instead of its tool call, so the Agent
    ends after two calls."""

    def _reply(
        self, body: dict[str, Any], credential: str, n: int
    ) -> tuple[list[dict[str, Any]], str, int]:
        tools = [t.get("name") for t in body.get("tools") or []]
        results = [
            b
            for m in body["messages"]
            for b in check._blocks(m.get("content"))
            if b.get("type") == "tool_result"
        ]
        if tools == ["next_step"] and len(results) == 1:
            return [{"type": "text", "text": "Done."}], "end_turn", 4
        return super()._reply(body, credential, n)


@pytest.mark.proof(VERDICT_BARS, env="anthropic")
def test_a_cache_check_of_fewer_than_three_calls_fails(tmp_path):
    """The check is three calls of one conversation: with two, the reads it saw may still be
    right, but the check did not run as designed, and it fails."""
    code, record, _ = dry_run(tmp_path, fake=StopsAfterTwo())

    cache = record["cache_check"]
    assert [c["call"] for c in cache["calls"]] == [1, 2]
    assert cache["agent"]["turns"] == 2
    verdicts = cache["verdicts"]
    assert verdicts["three_calls"] is False
    assert all(v for k, v in verdicts.items() if k != "three_calls")
    assert cache["passed"] is False and record["passed"] is False and code == 1
    assert "did not make three calls" in record["layout_check"]["skipped"]


AUTH_TOKEN = "tok-AUTH-canary/0123+4567=="  # not shaped like an Anthropic key


class EchoesTheToken(check.FakeAPI):
    """A proxy that echoes ANTHROPIC_AUTH_TOKEN wherever the default fake echoes the
    credential it got (error messages, a response header, the reply's text); refuses the
    cache check's first call with a 400 whose message carries it, which the Agent keeps as
    its error; and logs a warning that carries it, which the script keeps in the JSON's
    ``warnings`` and prints."""

    def handler(self, request: httpx2.Request) -> httpx2.Response:
        request.headers["x-api-key"] = AUTH_TOKEN
        if not self.requests:
            logging.getLogger("tests.proxy").warning("refused a credential: %s", AUTH_TOKEN)
        return super().handler(request)

    def _refusal(self, body: dict[str, Any], betas: set[str]) -> str | None:
        if len(self.requests) == 1:
            return "this proxy refuses the first request"
        return super()._refusal(body, betas)


@pytest.mark.proof(NO_KEY_IN_OUTPUT, env="anthropic")
def test_an_auth_token_in_the_environment_is_scrubbed_too(tmp_path, capsys, caplog, monkeypatch):
    """ANTHROPIC_AUTH_TOKEN is a credential too, and need not look like an Anthropic key (so
    the key-shaped pattern does not catch it): when it is set, every output is scrubbed of it,
    in each of its forms, as of the key. The SDK does not send it when a key is given; this
    covers a proxy, or a client, that does. Two layers meet here: meshloop's provider redacts
    its client's credentials from its errors (the Agent's error), and the script scrubs
    whatever else reaches an output, here a warning another library logged during the run."""
    monkeypatch.setenv("ANTHROPIC_API_KEY", FAKE_KEY)
    monkeypatch.setenv("ANTHROPIC_AUTH_TOKEN", AUTH_TOKEN)
    monkeypatch.setenv("PAID_BUDGET_USD", "0.03")
    caplog.set_level(logging.DEBUG)
    fake = EchoesTheToken(echo_credential=True)
    out = tmp_path / "result.json"

    code = check.main(["--out", str(out)], fake=fake)

    assert fake.credentials and set(fake.credentials) == {AUTH_TOKEN}
    record = json.loads(out.read_text(encoding="utf-8"))
    assert code == 1 and record["cache_check"]["agent"]["stop_reason"] == "error"
    assert "***" in record["cache_check"]["agent"]["error"]  # it got there, redacted
    assert {"logger": "tests.proxy", "message": "refused a credential: ***"} in record["warnings"]
    captured = capsys.readouterr()
    assert "warning (tests.proxy): refused a credential: ***" in captured.out
    # The test's own capture holds the fake's raw warning; every other record is the run's.
    logs = "\n".join(
        f"{r.name} {r.getMessage()} {r.args!r}" for r in caplog.records if r.name != "tests.proxy"
    )
    text = captured.out + captured.err + out.read_text(encoding="utf-8") + logs
    for secret in (AUTH_TOKEN, FAKE_KEY):
        for form in forms(secret):
            assert form not in text
