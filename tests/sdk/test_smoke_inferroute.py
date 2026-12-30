"""Tests for scripts/smoke_inferroute.py, the live smoke test through a local InferRoute (L-P3).

Nothing here reaches InferRoute: an httpx.MockTransport answers in its place with InferRoute's
reply shape (app/gateway/openai_format.py), and where a request could go out, the address is a
name the network guard of this folder blocks (tests/nonet.py), so a bypass fails loudly
instead of reaching a gateway that may call a paid model.
"""

from __future__ import annotations

import importlib.util
import json
import urllib.parse
from pathlib import Path
from types import ModuleType
from typing import Any

import httpx
import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "smoke_inferroute.py"
FAKE_KEY = "ir_test-Zx9/Qw+Er7==-not-a-key"  # "/", "+" and "=" change when encoded
OFF_THE_NETWORK = "http://inferroute.test/v1"


def load() -> ModuleType:
    spec = importlib.util.spec_from_file_location("smoke_inferroute", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def forms(secret: str) -> list[str]:
    """The ways a key can show up in text: as is, JSON-escaped and percent-encoded."""
    return [secret, json.dumps(secret)[1:-1], urllib.parse.quote(secret, safe="")]


def inferroute(body: dict[str, Any], model: str, cost: float) -> httpx.Response:
    """A chat.completion reply as InferRoute sends it: the answering model, cost_usd, x_routing."""
    routing = {"provider": "groq", "model": model, "requested_model": "auto"}
    routing |= {"cache_status": "miss", "cost_status": "priced", "dropped_params": []}
    usage = {"prompt_tokens": 120, "completion_tokens": 9, "total_tokens": 129}
    return httpx.Response(
        200,
        json={
            "id": "chatcmpl-1",
            "object": "chat.completion",
            "model": model,
            "choices": [{"index": 0, **body}],
            "usage": usage,
            "cost_usd": cost,
            "x_routing": routing,
        },
    )


CALL = {
    "message": {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {
                "id": "call_1",
                "type": "function",
                "function": {"name": "get_price", "arguments": '{"item": "USB-C cable"}'},
            }
        ],
    },
    "finish_reason": "tool_calls",
}
ANSWER = {"message": {"role": "assistant", "content": "One costs $4."}, "finish_reason": "stop"}


@pytest.fixture
def env(monkeypatch: pytest.MonkeyPatch) -> pytest.MonkeyPatch:
    monkeypatch.delenv("INFERROUTE_SMOKE", raising=False)
    monkeypatch.delenv("MESHLOOP_INFERROUTE_BASE_URL", raising=False)
    monkeypatch.setenv("INFERROUTE_API_KEY", FAKE_KEY)
    return monkeypatch


# The claims the tests below prove; scripts/proofs.py writes them into PROOFS.md.
SMOKE_CLAIM = (
    "the InferRoute smoke script warns first, sends nothing unless INFERROUTE_SMOKE=1, runs "
    "under its budget, and never shows the key"
)


@pytest.mark.proof(SMOKE_CLAIM)
@pytest.mark.parametrize("value", [None, "", "0", "true", "yes", " 1"])
def test_without_inferroute_smoke_it_warns_first_and_sends_nothing(env, capsys, value):
    """The gateway may call a paid upstream, so the script says so on its first line, the file's and the first it prints, names the preset's address and key variable, and refuses to send anything unless INFERROUTE_SMOKE is exactly 1 (not 0, not any other value)."""
    if value is not None:
        env.setenv("INFERROUTE_SMOKE", value)
    sent: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(request)
        return httpx.Response(500)

    code = load().main([], transport=httpx.MockTransport(handler))

    out = capsys.readouterr()
    assert (code, sent) == (2, [])
    first, second = out.out.splitlines()
    assert first.startswith("WARNING: the InferRoute this talks to may call a paid upstream")
    assert second == "InferRoute at http://localhost:8070/v1; key from INFERROUTE_API_KEY: set"
    assert "INFERROUTE_SMOKE=1" in out.err
    assert SCRIPT.read_text().splitlines()[0].startswith('"""' + first.split(";")[0])


@pytest.mark.proof(SMOKE_CLAIM)
def test_the_address_is_shown_without_its_user_password_query_or_fragment(env, capsys):
    """MESHLOOP_INFERROUTE_BASE_URL can carry a credential in its user part, its query or its fragment: the address the script prints keeps only the scheme, the host and the path."""
    env.setenv(
        "MESHLOOP_INFERROUTE_BASE_URL",
        "http://smoke:pw-SECRET-1@localhost:8070/v1?api_key=SECRET-2#SECRET-3",
    )

    code = load().main([], transport=httpx.MockTransport(lambda request: httpx.Response(500)))

    out = capsys.readouterr()
    assert code == 2
    assert out.out.splitlines()[1].startswith("InferRoute at http://localhost:8070/v1; key from")
    assert "SECRET" not in out.out + out.err and "smoke:" not in out.out


@pytest.mark.proof(SMOKE_CLAIM)
def test_a_smoke_run_prints_each_calls_routed_model_and_cost_and_never_the_key(
    env, capsys, tmp_path
):
    """With INFERROUTE_SMOKE=1: one run through the inferroute preset, with a budget and no prices. Each call's routed model and reported cost are printed and written, the key goes to InferRoute only, and it shows in no output."""
    env.setenv("INFERROUTE_SMOKE", "1")
    env.setenv("MESHLOOP_INFERROUTE_BASE_URL", OFF_THE_NETWORK)
    replies = [inferroute(CALL, "llama-3.1-8b-instant", 0.000042)]
    replies.append(inferroute(ANSWER, "llama-3.3-70b-versatile", 0.00021))
    sent: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(request)
        return replies.pop(0)

    out_file = tmp_path / "smoke.json"
    code = load().main(["--out", str(out_file)], transport=httpx.MockTransport(handler))

    out = capsys.readouterr()
    assert code == 0
    lines = out.out.splitlines()
    assert lines[0].startswith("WARNING")
    assert lines[2:] == [
        "call 1: routed to llama-3.1-8b-instant, cost $0.00004200",
        "call 2: routed to llama-3.3-70b-versatile, cost $0.00021000",
        "run: answer, 2 call(s), cost $0.00025200; passed",
    ]
    record = json.loads(out_file.read_text())
    assert [(c["model"], c["cost_usd"]) for c in record["calls"]] == [
        ("llama-3.1-8b-instant", 0.000042),
        ("llama-3.3-70b-versatile", 0.00021),
    ]
    assert (record["passed"], record["inferroute"]) == (True, OFF_THE_NETWORK)
    assert [str(r.url) for r in sent] == [f"{OFF_THE_NETWORK}/chat/completions"] * 2
    assert sent[0].headers["authorization"] == f"Bearer {FAKE_KEY}"
    written = out.out + out.err + out_file.read_text()
    assert not [form for form in forms(FAKE_KEY) if form in written]


@pytest.mark.proof(SMOKE_CLAIM)
def test_a_call_without_a_reported_cost_fails_the_smoke(env, capsys):
    """The smoke proves that InferRoute reports what the run needs: a reply with cost_usd null (InferRoute could not price it) is a failure, exit status 1."""
    env.setenv("INFERROUTE_SMOKE", "1")
    env.setenv("MESHLOOP_INFERROUTE_BASE_URL", OFF_THE_NETWORK)
    unpriced = inferroute(ANSWER, "llama-3.3-70b-versatile", 0.0)
    body = json.loads(unpriced.content) | {"cost_usd": None}
    transport = httpx.MockTransport(lambda request: httpx.Response(200, json=body))

    code = load().main([], transport=transport)

    out = capsys.readouterr().out
    assert code == 1
    assert "call 1: routed to llama-3.3-70b-versatile, cost unknown" in out
    assert "FAILED" in out


@pytest.mark.proof(SMOKE_CLAIM)
def test_the_smoke_runs_under_its_budget(env, capsys, tmp_path):
    """The run gets --budget as budget_usd, and InferRoute's reported cost counts against it: with a budget below the first call's cost, the run stops after that call (stop_reason budget), and the second reply is never asked for."""
    env.setenv("INFERROUTE_SMOKE", "1")
    env.setenv("MESHLOOP_INFERROUTE_BASE_URL", OFF_THE_NETWORK)
    replies = [inferroute(CALL, "llama-3.1-8b-instant", 0.000042)]
    replies.append(inferroute(ANSWER, "llama-3.3-70b-versatile", 0.00021))
    sent: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(request)
        return replies.pop(0)

    out_file = tmp_path / "smoke.json"
    argv = ["--budget", "0.00003", "--out", str(out_file)]
    code = load().main(argv, transport=httpx.MockTransport(handler))

    out = capsys.readouterr().out
    record = json.loads(out_file.read_text())
    assert code == 1 and len(sent) == 1
    assert (record["budget_usd"], record["stop_reason"]) == (0.00003, "budget")
    assert record["cost_usd"] == pytest.approx(0.000042)
    assert "run: budget, 1 call(s), cost $0.00004200; FAILED" in out
