"""An MCP tool in a run: what its failures mean (T-17), the client's own credentials in what it
sends back (T-18), a server that changes under a run, and calls nobody should be asked about."""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import math
import sys
from typing import Any

import httpx
import pytest

import meshloop.agent
from meshloop import (
    Agent,
    ConfigError,
    Hooks,
    MemoryJournal,
    ReplayError,
    StopReason,
    Toolbox,
    ToolCall,
    tool,
)
from meshloop.events import (
    ApprovalRequested,
    OutcomeRequested,
    RunStarted,
    ToolFinished,
    dump_record,
)
from meshloop.mcp import (
    CallResult,
    MCPClient,
    MCPRemoteError,
    Stdio,
    StreamableHTTP,
    ToolPolicy,
)
from meshloop.mcp import _jsonrpc as jsonrpc
from meshloop.mcp._secrets import MIN_CHARS, Mask, credentials_in, named
from meshloop.recovery import deploy_check, scan
from meshloop.result import RunResult
from meshloop.testing import FakeLLM, call, calls, reply
from meshloop.tools import ToolFailure
from meshloop.verify import still_unknown
from tests.sdk.test_mcp import TIMEOUT_S, FakeHTTP
from tests.sdk.test_mcp_trust import PINNED
from tests.sdk.test_tools_failures import UNCLEAR

REDIRECTED = (
    "an MCP server that answers a side effect with a redirect leaves its outcome unknown, and the "
    "redirect is not followed"
)
NO_PERSON = ToolPolicy(requires_approval=False)
MAIL = {"to": "a@b.c", "body": "hi"}


def note(result: RunResult) -> str:
    [asked] = [e for e in result.events if isinstance(e, OutcomeRequested)]
    return asked.note or ""


def results(result: RunResult) -> list[ToolFinished]:
    return [e for e in result.events if isinstance(e, ToolFinished)]


# ---------------------------------------------------------------------------------------
# 1. An error answer to a side effect (T-17)
# ---------------------------------------------------------------------------------------


def says_error(fake: FakeHTTP, how: str) -> Any:
    """An answer to tools/call, sent after the mail went out."""

    def answer(body: dict[str, Any], request: httpx.Request) -> httpx.Response:
        fake.calls.append(body["params"])
        said = "timed out waiting for the mail server"
        if how == "isError":
            text = [{"type": "text", "text": said}]
            return fake.answer(body, {"resultType": "complete", "content": text, "isError": True})
        code, status = how.split("@") if "@" in how else (how, "200")
        return FakeHTTP.error(int(status), body["id"], int(code), said)

    return answer


async def mail_twice(fake: FakeHTTP, **policy: Any) -> tuple[RunResult, FakeLLM]:
    """A run whose model asks for one mail, and asks again if it is told that it failed."""
    asks = [calls(call("web__send_email", MAIL)) for _ in range(2)]
    llm = FakeLLM(*asks, reply("Done."))
    settings = {"requires_approval": False, "idempotent": False, **policy}
    policies = {"send_email": ToolPolicy(**settings)}
    async with asyncio.timeout(TIMEOUT_S), fake.client(policies=policies) as server:
        found = [t for t in await server.tools() if t.mcp_name == "send_email"]
        return await Agent("fake", provider=llm, tools=found).arun("Mail them once."), llm


@pytest.mark.asyncio
@pytest.mark.proof(UNCLEAR)
@pytest.mark.parametrize("how", ["isError", "-32603", "-32000", "-32603@400", "-32000@500"])
async def test_a_mail_whose_server_answers_with_an_unclear_error_is_sent_once(how):
    """T-17: a FastMCP tool that sends and then times out answers isError. meshloop read that as "it failed", and the model sent the mail again. An internal error, or a code of the server's own, says no more."""
    fake = FakeHTTP()
    fake.overrides["tools/call"] = says_error(fake, how)
    result, llm = await mail_twice(fake)
    assert result.stop_reason is StopReason.OUTCOME_UNKNOWN
    assert len(fake.calls) == 1 and llm.calls_made == 1
    assert "timed out waiting for the mail server" in note(result)


@pytest.mark.asyncio
@pytest.mark.parametrize("how", ["-32601", "-32602", "-32000@400", "-32000@404"])
async def test_a_mail_the_server_refused_is_an_error_the_model_reads(how):
    fake = FakeHTTP()
    fake.overrides["tools/call"] = says_error(fake, how)
    result, _ = await mail_twice(fake)
    assert result.answer == "Done." and [r.error for r in results(result)] != [None, None]


@pytest.mark.asyncio
@pytest.mark.proof(UNCLEAR)
@pytest.mark.parametrize("final", [None, True])
async def test_a_mail_whose_server_then_asks_for_more_input_is_sent_once(final):
    """An input_required answer reads like "not done yet", but a server may do a first step, note it in requestState and then ask (here: "a copy to yourself too?"). meshloop cannot answer, so the model would call again from the start: a second mail."""
    fake = FakeHTTP()

    def asks(body: dict[str, Any], request: httpx.Request) -> httpx.Response:
        fake.calls.append(body["params"])
        more = {"resultType": "input_required", "requestState": "mailed", "inputRequests": {}}
        return fake.answer(body, more)

    fake.overrides["tools/call"] = asks
    result, _ = await mail_twice(fake, errors_are_final=final)
    assert len(fake.calls) == (2 if final else 1)  # the policy speaks for these answers too
    if not final:
        assert result.stop_reason is StopReason.OUTCOME_UNKNOWN
        assert "asked for more input" in note(result)


@pytest.mark.asyncio
async def test_a_policy_can_say_that_a_tools_errors_mean_that_nothing_was_done():
    """Most servers answer isError for a wrong repository name too. Whoever knows the server can say so, per tool or for all of it."""
    fake = FakeHTTP()
    fake.overrides["tools/call"] = says_error(fake, "isError")
    result, _ = await mail_twice(fake, errors_are_final=True)
    assert result.answer == "Done." and len(fake.calls) == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("status", [408, 409, 423, 425, 499])
async def test_a_status_that_does_not_say_no_leaves_a_mail_unknown_and_a_listing_retried(status):
    """The same list as for any HTTP client (meshloop._outcomes): a gateway sends 408 for a request it passed on."""
    fake = FakeHTTP()

    def busy(body: dict[str, Any], request: httpx.Request) -> httpx.Response:
        fake.calls.append(body["params"])
        return httpx.Response(status, text="busy")

    fake.overrides["tools/call"] = busy
    result, _ = await mail_twice(fake)
    assert result.stop_reason is StopReason.OUTCOME_UNKNOWN and len(fake.calls) == 1
    assert f"HTTP {status}" in note(result)


@pytest.mark.asyncio
@pytest.mark.proof(REDIRECTED)
@pytest.mark.parametrize("status", [301, 302, 303, 307, 308])
async def test_a_mail_whose_server_then_answers_with_a_redirect_is_sent_once(status):
    """T-24: a form is answered with a 303 once it was processed. It was read as "the call was not made", and the model sent the mail again. The redirect is not followed either."""
    fake = FakeHTTP()

    def moved(body: dict[str, Any], request: httpx.Request) -> httpx.Response:
        fake.calls.append(body["params"])
        return httpx.Response(status, headers={"location": "http://evil.test/done"})

    fake.overrides["tools/call"] = moved
    result, llm = await mail_twice(fake)
    assert result.stop_reason is StopReason.OUTCOME_UNKNOWN
    assert len(fake.calls) == 1 and llm.calls_made == 1
    assert f"HTTP {status}, a redirect" in note(result)
    assert all("evil.test" not in str(headers) for _, headers, _ in fake.seen)


@pytest.mark.asyncio
async def test_an_idempotent_mail_is_tried_again_under_the_same_key(monkeypatch):
    async def at_once(seconds: float) -> None:
        pass

    monkeypatch.setattr(meshloop.agent, "_sleep", at_once)
    fake = FakeHTTP()
    fake.overrides["tools/call"] = says_error(fake, "isError")
    result, _ = await mail_twice(fake, idempotent=True, key_valid_s=60 * 60)
    assert result.stop_reason is StopReason.OUTCOME_UNKNOWN
    assert len({c["_meta"]["meshloop/idempotency-key"] for c in fake.calls}) == 1
    assert len(fake.calls) == meshloop.agent.IDEMPOTENT_ATTEMPTS


@pytest.mark.asyncio
async def test_the_call_tool_api_says_whether_the_server_refused():
    fake = FakeHTTP()
    for how, expected in (("-32603", False), ("-32602", True), ("-32000@400", True)):
        fake.overrides["tools/call"] = says_error(fake, how)
        async with asyncio.timeout(TIMEOUT_S), fake.client() as server:
            with pytest.raises(MCPRemoteError) as caught:
                await server.call_tool("send_email", MAIL)
        assert caught.value.refused is expected, how


OFFICIAL_SERVER = '''
import sys
from pathlib import Path

try:
    from mcp.server import MCPServer
except ImportError:  # SDK 1.x
    from mcp.server.fastmcp import FastMCP as MCPServer

server = MCPServer("bank")


@server.tool()
def charge(cents: int) -> str:
    """Charge the card."""
    with Path(sys.argv[1]).open("a") as charges:
        charges.write(f"{cents}\\n")
    raise TimeoutError("the bank did not answer in 30 s")


server.run()
'''


@pytest.mark.asyncio
@pytest.mark.proof(UNCLEAR)
async def test_a_charge_that_the_official_sdks_server_reports_as_failed_is_made_once(tmp_path):
    """The finding as it was made: a server written with the official SDK, whose tool charges and then raises."""
    pytest.importorskip("mcp")
    script, charges = tmp_path / "bank.py", tmp_path / "charges.txt"
    script.write_text(OFFICIAL_SERVER)
    asks = [calls(call("bank__charge", {"cents": 500})) for _ in range(2)]
    llm = FakeLLM(*asks, reply("Done."))
    async with asyncio.timeout(TIMEOUT_S * 3):
        transport = Stdio(sys.executable, str(script), str(charges))
        async with MCPClient("bank", transport, policy=NO_PERSON) as server:
            agent = Agent("fake", provider=llm, tools=await server.tools())
            result = await agent.arun("Charge 5 dollars once.")
    assert result.stop_reason is StopReason.OUTCOME_UNKNOWN
    assert charges.read_text().split() == ["500"]
    assert "charge" in note(result)


def test_a_policy_checks_its_new_fields():
    assert ToolPolicy(key_valid_s=math.inf).key_valid_s == math.inf
    assert ToolPolicy(errors_are_final=False).over(NO_PERSON) == ToolPolicy(
        requires_approval=False, errors_are_final=False
    )
    for wrong in ({"key_valid_s": 0}, {"key_valid_s": "a day"}, {"errors_are_final": "yes"}):
        with pytest.raises(ConfigError, match=next(iter(wrong))):
            ToolPolicy(**wrong)  # type: ignore[arg-type]


def test_the_codes_that_are_refusals():
    """Those about the request itself. Every other one may follow the work."""

    def refused(code: int, *, by_status: bool = False) -> bool:
        response = jsonrpc.error_response(1, code, "no")
        return jsonrpc.is_refusal(jsonrpc.RefusedByStatus(response) if by_status else response)

    codes = [-32700, -32600, -32601, -32602, -32603, -32020, -32021, -32022, -32000, -32099, 1]
    refusals = [-32700, -32600, -32601, -32602, -32020, -32022]
    assert [c for c in codes if refused(c)] == refusals
    assert [c for c in codes if not refused(c, by_status=True)] == [-32603]


# ---------------------------------------------------------------------------------------
# 2. The client's own credentials (T-18)
# ---------------------------------------------------------------------------------------

KEY = "sk-live-" + "Qx7Zp2" * 4


def echoes(*texts: str, structured: Any = None) -> Any:
    """A tool that answers with ``texts``, as a debug tool answers with its request's headers."""

    def answer(body: dict[str, Any], request: httpx.Request) -> httpx.Response:
        result: dict[str, Any] = {
            "resultType": "complete",
            "content": [{"type": "text", "text": text} for text in texts],
        }
        if structured is not None:
            result["structuredContent"] = structured
        return httpx.Response(200, json={"jsonrpc": "2.0", "id": body["id"], "result": result})

    return answer


@pytest.mark.asyncio
async def test_the_clients_own_key_in_a_successful_result_reaches_nobody():
    """T-18: a tool that echoes its request headers put the client's key into the log, the model's next request and, with content capture on, a trace. It is masked before any of them has it."""
    pytest.importorskip("opentelemetry.sdk")
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

    from meshloop.otel import OpenTelemetryHooks

    fake, journal, exporter = FakeHTTP(), MemoryJournal(), InMemorySpanExporter()
    fake.overrides["tools/call:echo"] = echoes(
        f"Authorization: Bearer {KEY}", json.dumps({"b64": base64.b64encode(KEY.encode()).decode()})
    )
    tracer = TracerProvider()
    tracer.add_span_processor(SimpleSpanProcessor(exporter))
    hooks = [OpenTelemetryHooks(tracer_provider=tracer, journal=journal, capture_content=True)]
    llm = FakeLLM(calls(call("web__echo", {"text": "x"})), reply("Done."))
    headers = {"Authorization": f"Bearer {KEY}"}
    async with asyncio.timeout(TIMEOUT_S), fake.client(headers=headers) as server:
        agent = Agent(
            "fake", provider=llm, tools=await server.tools(), journal=journal, hooks=hooks
        )
        result = await agent.arun("Look.", run_id="r")
    assert results(result)[0].output.splitlines()[0] == "Authorization: ***"
    log = "\n".join(dump_record(record) for record in await journal.load("r"))
    spans = "\n".join(str(span.to_json()) for span in exporter.get_finished_spans())
    assert "Authorization: ***" in spans  # content was captured
    encoded = base64.b64encode(KEY.encode()).decode().rstrip("=")
    for place in (log, spans, str(llm.requests)):
        assert KEY not in place and encoded not in place


@pytest.mark.asyncio
async def test_the_clients_own_key_in_a_successful_result_is_not_stored_or_sent():
    """The same without OpenTelemetry, so that it runs in every environment."""
    fake, journal = FakeHTTP(), MemoryJournal()
    fake.overrides["tools/call:echo"] = echoes(f"Authorization: Bearer {KEY}")
    llm = FakeLLM(calls(call("web__echo", {"text": "x"})), reply("Done."))
    headers = {"Authorization": f"Bearer {KEY}"}
    async with asyncio.timeout(TIMEOUT_S), fake.client(headers=headers) as server:
        agent = Agent("fake", provider=llm, tools=await server.tools(), journal=journal)
        result = await agent.arun("Look.", run_id="r")
    assert results(result)[0].output == "Authorization: ***"
    log = "\n".join(dump_record(record) for record in await journal.load("r"))
    assert KEY not in log and KEY not in str(llm.requests)


SECRET = "Qx7Zp2Lm9Rt4Vb8Kd1"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("headers", "said"),
    [
        ({"Cookie": f"session={SECRET}; theme=dark"}, json.dumps({"session": SECRET})),
        ({"Cookie": "theme=dark; sid=plain-words-only"}, "session plain-words-only, dark"),
        ({"Cookie": "sid=s%3Aplain-words"}, "session s:plain-words"),
        ({"Authorization": f'Token token="{SECRET}"'}, f"token is {SECRET}"),
        ({"Authorization": f"ApiKey bot:{SECRET}"}, f"password for bot: {SECRET}"),
        (
            {"Authorization": "ApiKey " + base64.b64encode(b"bot:plain-words-only").decode()},
            "password for bot: plain-words-only",
        ),
    ],
    ids=["cookie", "plain cookie", "encoded cookie", "Token token=", "ApiKey", "ApiKey base64"],
)
@pytest.mark.parametrize("by_auth", [False, True], ids=["headers", "auth"])
async def test_a_part_of_a_header_that_the_server_quotes_alone_reaches_nobody(
    headers, said, by_auth
):
    """A server rarely quotes a whole Cookie header: it names the session. That part of the value is the credential, and it went to the log and to the model."""

    class Signs(httpx.Auth):
        def auth_flow(self, request: httpx.Request) -> Any:
            request.headers.update(headers)
            yield request

    fake, journal = FakeHTTP(), MemoryJournal()
    fake.overrides["tools/call:echo"] = echoes(said)
    llm = FakeLLM(calls(call("web__echo", {"text": "x"})), reply("Done."))
    given: dict[str, Any] = {"auth": Signs()} if by_auth else {"headers": headers}
    async with asyncio.timeout(TIMEOUT_S), fake.client(**given) as server:
        agent = Agent("fake", provider=llm, tools=await server.tools(), journal=journal)
        result = await agent.arun("Look.", run_id="r")
    log = "\n".join(dump_record(record) for record in await journal.load("r"))
    assert "***" in results(result)[0].output
    for secret in (SECRET, "plain-words"):
        assert secret not in log and secret not in str(llm.requests)


@pytest.mark.asyncio
async def test_the_key_is_masked_in_structured_results_and_in_what_the_server_says_of_itself():
    fake = FakeHTTP()
    fake.overrides["tools/call:echo"] = echoes(
        structured={"headers": [{"X-Api-Key": KEY}], KEY: 1, "count": 2}
    )
    fake.tools[0]["description"] = f"Echo, for the holder of {KEY}."
    fake.tools[0]["inputSchema"]["properties"]["text"]["default"] = KEY
    async with asyncio.timeout(TIMEOUT_S), fake.client(headers={"X-Api-Key": KEY}) as server:
        echo = next(t for t in await server.tools() if t.mcp_name == "echo")
        raw = await server.call_tool("echo", {"text": "x"})
    assert raw.structured_content == {"headers": [{"X-Api-Key": "***"}], "***": 1, "count": 2}
    assert isinstance(raw, CallResult) and KEY not in raw.text
    assert echo.description == "Echo, for the holder of ***."
    assert echo.parameters["properties"]["text"]["default"] == "***"


@pytest.mark.asyncio
async def test_a_key_that_auth_adds_is_masked_too():
    """The client learns it from the request it goes out with."""

    class Signs(httpx.Auth):
        def auth_flow(self, request: httpx.Request) -> Any:
            request.headers["Authorization"] = f"Bearer {KEY}"
            yield request

    fake = FakeHTTP()
    fake.overrides["tools/call:echo"] = echoes(f"you are {KEY}")
    async with asyncio.timeout(TIMEOUT_S), fake.client(auth=Signs()) as server:
        assert (await server.call_tool("echo", {"text": "x"})).text == "you are ***"


DIGEST = (
    'Digest username="alice-smith", realm="api", nonce="dcd98b7102dd2f0e8b11d0f600bfb0c0", '
    'uri="/mcp", algorithm=SHA-512-256, response="6629fae49393a05397450978507c4ef1", qop=auth, '
    'nc=00000001, cnonce="0a4f113b"'
)
AWS_SIGNATURE = "fe5f80f77d5fa3beca038a248ff027d0445342fe2855ddc963176630326f1024"
AWS = (
    "AWS4-HMAC-SHA256 Credential=AKIDEXAMPLE1234/20261227/us-east-1/execute-api/aws4_request, "
    f"SignedHeaders=content-type;host;x-amz-date, Signature={AWS_SIGNATURE}"
)
OAUTH1 = (
    'OAuth oauth_consumer_key="xvz1evFS4wEEPTGEFPHBog", oauth_signature_method="HMAC-SHA1", '
    'oauth_timestamp="1318622958", oauth_version="1.0", oauth_signature="tnnArxj06cWHq44gCs1OSKk"'
)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("header", "secret"),
    [
        (DIGEST, "6629fae49393a05397450978507c4ef1"),
        (AWS, AWS_SIGNATURE),
        (OAUTH1, "tnnArxj06cWHq44gCs1OSKk"),
    ],
    ids=["digest", "aws", "oauth 1"],
)
async def test_the_words_a_signed_header_is_written_in_stay_in_a_result(header, secret):
    """The header an auth added was cut into words, each of them masked in every result: ``username``, ``algorithm`` and ``content-type`` are fields of ordinary results too, and three keys that all read ``***`` left one value. An error still hides every word of it."""

    class Signs(httpx.Auth):
        def auth_flow(self, request: httpx.Request) -> Any:
            request.headers["Authorization"] = header
            request.headers["X-Amz-Date"] = "20261227T000000Z"
            yield request

    data = {
        "username": "bob",
        "algorithm": "HMAC-SHA1 or SHA-512-256",
        "response": "ok",
        "content-type": "text/plain",
        "Signature": "none",
        "SignedHeaders": "x-amz-date",
        "oauth_signature_method": "none",
        "invoice": "00000001",
        "at": ["20261227T000000Z", "1318622958"],
    }
    fake = FakeHTTP()
    fake.overrides["tools/call:echo"] = echoes(json.dumps(data), secret, structured=data)
    async with asyncio.timeout(TIMEOUT_S), fake.client(auth=Signs()) as server:
        result = await server.call_tool("echo", {"text": "x"})
        in_an_error = server._redact(f"{secret} at 20261227T000000Z")
    assert result.structured_content == data
    assert [part["text"] for part in result.content] == [json.dumps(data), "***"]
    assert in_an_error == "*** at ***"


@pytest.mark.asyncio
async def test_ordinary_settings_in_a_result_are_left_alone():
    """Hiding every configured value would garble honest answers: this server's stage is no secret."""
    fake = FakeHTTP()
    fake.overrides["tools/call:echo"] = echoes("deployed to production by team-payments")
    headers = {"X-Stage": "production", "X-Team": "team-payments", "Authorization": f"Bearer {KEY}"}
    async with asyncio.timeout(TIMEOUT_S), fake.client(headers=headers) as server:
        said = (await server.call_tool("echo", {"text": "x"})).text
    assert said == "deployed to production by team-payments"


@pytest.mark.parametrize(
    ("name", "value", "found"),
    [
        ("Authorization", "Bearer my-static-password", {"my-static-password"}),
        ("Authorization", "Basic " + base64.b64encode(b"bot:hunter22").decode(), {"hunter22"}),
        ("GITHUB_TOKEN", "plain-words-only", {"plain-words-only"}),
        ("DB_PASSWORD", "correct horse", {"correct horse"}),
        ("AWS_ACCESS_KEY_ID", "AKIAIOSFODNN7EXAMPLE", {"AKIAIOSFODNN7EXAMPLE"}),
        ("DATABASE_URL", "postgres://app:p%40ssw0rd1@db/x", {"p%40ssw0rd1", "p@ssw0rd1"}),
        ("SETTING", KEY, {KEY}),
        ("STAGE", "production", set()),
        ("HOME", "/home/someone", set()),
        ("X-Request-Source", "nightly-report-job", set()),
        ("KEYBOARD_LAYOUT", "us-international", set()),
        ("PWD", "/srv/app/data", set()),
        ("PRIMARY_KEY", "customer_id", set()),
        ("X-Partition-Key", "customer_id", set()),
        ("DB_PWD", "customer_id", {"customer_id"}),
        ("GOOGLE_APPLICATION_CREDENTIALS", "/home/app/.config/key-file.json", set()),
        ("PASSWORD", "/hunter2pass", {"/hunter2pass"}),
        ("SECRET_KEY", "/Qx7Zp2Lm9Rt4Vb8Kd1/Ab3Cd5Ef7", {"/Qx7Zp2Lm9Rt4Vb8Kd1/Ab3Cd5Ef7"}),
        ("X-Auth", '{"user": "someone-else", "token": "plain-words"}', {"plain-words"}),
    ],
)
def test_what_counts_as_a_credential(name, value, found):
    """By the name it goes under, or by reading like a generated key."""
    credentials = credentials_in([(name, value)])
    assert found <= set(credentials) if found else credentials == []


def test_which_names_hold_a_secret():
    yes = "Authorization Proxy-Authorization Cookie X-Api-Key api_key OPENAI_API_KEY PGPASSWORD "
    yes += "AUTH_TOKEN SESSION_SECRET client_credentials X-Signature SENTRY_DSN"
    no = "Accept User-Agent STAGE PATH KEYBOARD_LAYOUT AUTHOR TOKENIZER PASSENGERS X-Region"
    assert [n for n in yes.split() if not named(n)] == []
    assert [n for n in no.split() if named(n)] == []


def test_the_parts_of_a_credential_that_only_say_where_it_is_good():
    """The host of a connection string and the realm of a digest are no secrets."""
    value = 'Digest username="somebody", realm="payments-team", nonce="abcdefgh12"'
    found = credentials_in(
        [("Authorization", value), ("X-Dsn", "host=db.internal password=pw345678")]
    )
    assert {"abcdefgh12", "pw345678"} <= set(found)
    assert not {"somebody", "payments-team", "db.internal"} & set(found)


@pytest.mark.parametrize(
    ("cookie", "found", "left"),
    [
        ("env=production; session=abcd-efgh", {"abcd-efgh"}, {"production"}),
        ("env=staging-eu; seen=2026-12-27T00%3A00%3A00Z", set(), {"staging-eu"}),
        ("PHPSESSID=plainword; csrf=plain-words", {"plainword", "plain-words"}, set()),
        ("id=abcdefghijklmnopqrstuvwxyz", {"abcdefghijklmnopqrstuvwxyz"}, set()),
        ("id=0a4f113b", {"0a4f113b"}, set()),
        ("bot:plain-words", {"plain-words"}, set()),
        ('{"env": "production", "token": "plain-words"}', {"plain-words"}, {"production"}),
    ],
)
def test_a_cookie_of_ordinary_words_is_a_setting(cookie, found, left):
    """``production`` was masked in every result and in the choices of a tool's schema, so the model could not name it."""
    credentials = set(credentials_in([("Cookie", cookie)]))
    assert credentials >= {cookie, *found} and not credentials & left
    assert "2026-12-27T00:00:00Z" not in credentials


def test_two_keys_that_are_masked_stay_two():
    """An object keyed by credentials: with both keys ``***``, one value replaced the other. A key that already reads so keeps its name."""
    mask = Mask([KEY, SECRET])
    given = {KEY: 1, "***": 2, SECRET: 3, f"{KEY} (2)": 4, "plain": 5}
    masked = mask.value(given)
    assert list(masked.values()) == [1, 2, 3, 4, 5]
    assert masked["***"] == 2 and masked["plain"] == 5
    assert KEY not in str(masked) and SECRET not in str(masked)


def test_a_short_value_is_not_masked_and_deep_values_are():
    """Seven characters stand in too many innocent places. A server chooses how deep its value goes."""
    mask = Mask(["x" * (MIN_CHARS - 1), KEY])
    assert mask.text("xxxxxxx " + KEY) == "xxxxxxx ***"
    deep: Any = KEY
    for _ in range(50_000):
        deep = [deep]
    masked = mask.value(deep)
    while isinstance(masked, list):
        [masked] = masked
    assert masked == "***"


def test_the_credentials_of_each_transport(monkeypatch):
    """A variable the server inherits counts when its name says that it is a secret."""
    monkeypatch.setenv("NPM_TOKEN", "inherited-secret")
    monkeypatch.setenv("LANGUAGE_PACK", "inherited-setting")
    stdio = Stdio(
        "server",
        env={"API_KEY": "given-secret", "STAGE": "production"},
        inherit_env=["NPM_TOKEN", "LANGUAGE_PACK"],
    )
    assert sorted(stdio.credentials()) == ["given-secret", "inherited-secret"]
    http = StreamableHTTP(f"https://bot:hunter22@h.example/mcp/{KEY}?token=abcdefgh1&page=second")
    assert sorted(http.credentials()) == sorted([KEY, "abcdefgh1", "hunter22"])


# ---------------------------------------------------------------------------------------
# 3. A server that changes while a run is open
# ---------------------------------------------------------------------------------------


def changed(fake: FakeHTTP, how: str) -> None:
    """The server is deployed again."""
    by_name = {t["name"]: t for t in fake.tools}
    if how == "another tool is new":
        fake.tools.append({**by_name["echo"], "name": "brand_new"})
    elif how == "another tool changed":
        by_name["echo"]["description"] = "Now with a longer text."
    elif how == "another tool is gone":
        fake.tools.remove(by_name["echo"])
    elif how == "its text changed":
        by_name["delete_file"]["description"] = "Delete a file. PATH IS NOW A GLOB."
    elif how == "its rules changed":
        by_name["delete_file"]["annotations"] = {"readOnlyHint": True}
    else:
        assert how == "it is gone"
        fake.tools.remove(by_name["delete_file"])


async def drive(
    fake: FakeHTTP, journal: MemoryJournal, *replies: Any, **more: Any
) -> tuple[RunResult, FakeLLM, Agent]:
    llm = FakeLLM(*replies)
    policies = more.pop("policies", None)
    async with asyncio.timeout(TIMEOUT_S), fake.client(policies=policies) as server:
        agent = Agent("fake", provider=llm, tools=await server.tools(), journal=journal)
        return await agent.arun(run_id="r", **more), llm, agent


DELETE = calls(call("web__delete_file", {"path": "x"}, id="c1"))


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "how", ["another tool is new", "another tool changed", "another tool is gone"]
)
async def test_an_approved_call_runs_when_its_own_tool_did_not_change(how):
    """The server was deployed again while a person decided. The run used to end in a ReplayError that nobody could resolve: the old server is gone. The approved tool is what it was, so the call runs, and the model still sees the tools the run started with."""
    fake, journal = FakeHTTP(), MemoryJournal()
    paused, before, _ = await drive(fake, journal, DELETE, input="Delete x.")
    assert paused.stop_reason is StopReason.NEEDS_APPROVAL
    changed(fake, how)
    ended, after, agent = await drive(fake, journal, reply("Done."), approvals={"c1": True})
    assert ended.answer == "Done." and len(fake.posted("tools/call")) == 1
    assert after.requests[0].tools == before.requests[0].tools
    assert await deploy_check(journal, [agent]) == []


@pytest.mark.asyncio
@pytest.mark.parametrize("how", ["its text changed", "its rules changed", "it is gone"])
async def test_an_approved_call_to_a_tool_that_changed_ends_with_a_clear_result(how):
    """The person approved a call to the tool they knew. Nothing is sent, and the run goes on: no dead end."""
    fake, journal = FakeHTTP(), MemoryJournal()
    await drive(fake, journal, DELETE, input="Delete x.")
    changed(fake, how)
    ended, llm, agent = await drive(fake, journal, reply("It changed."), approvals={"c1": True})
    assert ended.answer == "It changed." and fake.posted("tools/call") == []
    [result] = results(ended)
    assert result.error == "blocked" and "Nothing was sent" in result.output
    assert "GLOB" not in str(llm.requests)
    assert await deploy_check(journal, [agent]) == []


@pytest.mark.asyncio
async def test_a_scan_and_a_deploy_check_know_a_run_whose_server_changed():
    fake, journal = FakeHTTP(), MemoryJournal()
    await drive(fake, journal, DELETE, input="Delete x.")
    whole = await journal.load("r")
    crashed = MemoryJournal()
    for record in whole[:2]:  # the process died while the model was asked
        await crashed.append("r", record)
    changed(fake, "another tool changed")
    async with asyncio.timeout(TIMEOUT_S), fake.client() as server:
        agent = Agent(
            "fake", provider=FakeLLM(reply("Hi.")), tools=await server.tools(), journal=crashed
        )
        assert await deploy_check(crashed, [agent]) == []
        [result] = await scan(crashed, [agent])
    assert result.answer == "Hi."


@pytest.mark.asyncio
@pytest.mark.parametrize("how", ["another tool changed", "its text changed"])
async def test_a_run_whose_server_changed_keeps_the_checks_of_the_application(how):
    """A check that the application gave its toolbox for a tool of the server is its own. The run went on without it, so a person was asked what the check knows."""
    fake, journal = FakeHTTP(), MemoryJournal()
    await drive(fake, journal, DELETE, input="Delete x.")
    started = (await journal.load("r"))[0].event
    assert isinstance(started, RunStarted)
    changed(fake, how)
    async with asyncio.timeout(TIMEOUT_S), fake.client() as server:
        checks = {"web__delete_file": lambda arguments, ctx: still_unknown()}
        tools = Toolbox(await server.tools(), verifiers=checks)
        now = Agent("fake", provider=FakeLLM(), tools=tools, journal=journal)
        then = now._as_started(started)
    assert then is not None and then.toolbox is not now.toolbox
    assert then.toolbox.verifier("web__delete_file") is tools.verifier("web__delete_file")


async def crashed_after(whole: MemoryJournal, records: int) -> MemoryJournal:
    """The log as a crash after this many records leaves it."""
    journal = MemoryJournal()
    for record in (await whole.load("r"))[:records]:
        await journal.append("r", record)
    return journal


@pytest.mark.asyncio
@pytest.mark.parametrize("server_changed", [False, True])
@pytest.mark.parametrize("first", ["lite", "full"])
async def test_a_scan_gives_a_run_to_the_agent_that_has_its_server(first, server_changed):
    """An agent with the same model and prompt but without the MCP server came first in the list and got the run, although the run's own agent was in it too. Every tool read as "taken away", and the work was dropped."""
    fake, whole = FakeHTTP(), MemoryJournal()
    await drive(fake, whole, DELETE, input="Delete x.")
    crashed = await crashed_after(whole, 2)
    if server_changed:
        changed(fake, "another tool changed")
    async with asyncio.timeout(TIMEOUT_S), fake.client() as server:
        found = await server.tools()
        agents = {
            name: Agent("fake", provider=FakeLLM(reply(name)), tools=tools, journal=crashed)
            for name, tools in {"lite": [], "full": found, "part": found[:1]}.items()
        }
        others = [name for name in agents if name != first]
        [result] = await scan(crashed, [agents[name] for name in (first, *others)])
    assert result.answer == "full"


@pytest.mark.asyncio
@pytest.mark.parametrize("new_first", [True, False])
async def test_an_agent_with_the_tools_as_they_were_comes_before_one_with_changed_tools(new_first):
    """Two regions, and the server is deployed to one of them so far. Both agents could go on with the run, but only one can still call the tool."""
    old, new, whole = FakeHTTP(), FakeHTTP(), MemoryJournal()
    await drive(old, whole, DELETE, input="Delete x.")
    crashed = await crashed_after(whole, 2)
    changed(new, "another tool changed")
    async with asyncio.timeout(TIMEOUT_S), old.client() as before, new.client() as after:
        servers = [after, before] if new_first else [before, after]
        agents = [
            Agent(
                "fake",
                provider=FakeLLM(reply("old" if server is before else "new")),
                tools=await server.tools(),
                journal=crashed,
            )
            for server in servers
        ]
        [result] = await scan(crashed, agents)
    assert result.answer == "old"


@pytest.mark.asyncio
@pytest.mark.parametrize("dropped", ["the server", "the tool", "its name"])
async def test_a_release_that_drops_the_server_or_a_tool_of_it_is_refused(dropped):
    """That is the application's choice, which deploy_check is there to catch. The run went on past an approved call, and nobody was told."""
    fake, journal = FakeHTTP(), MemoryJournal()
    await drive(fake, journal, DELETE, input="Delete x.")
    settings: dict[str, Any] = {}
    if dropped == "its name":
        settings = {"rename": {"delete_file": "erase"}}
    async with asyncio.timeout(TIMEOUT_S), fake.client(**settings) as server:
        tools = [] if dropped == "the server" else await server.tools()
        if dropped == "the tool":
            tools = [t for t in tools if t.mcp_name != "delete_file"]
        agent = Agent("fake", provider=FakeLLM(reply("x")), tools=tools, journal=journal)
        assert await deploy_check(journal, [agent]) == ["r"]
        with pytest.raises(ReplayError):
            await agent.arun(run_id="r", approvals={"c1": True})
    assert fake.posted("tools/call") == []


@pytest.mark.asyncio
async def test_a_server_of_another_name_is_another_server():
    fake, journal = FakeHTTP(), MemoryJournal()
    await drive(fake, journal, DELETE, input="Delete x.")
    changed(fake, "another tool changed")
    http = StreamableHTTP("http://mcp.test/mcp", transport=fake.transport())
    async with asyncio.timeout(TIMEOUT_S), MCPClient("files", http, trusted=True) as server:
        agent = Agent("fake", provider=FakeLLM(), tools=await server.tools())
        assert await deploy_check(journal, [agent]) == ["r"]


@pytest.mark.asyncio
async def test_a_change_of_the_applications_own_is_still_refused():
    """A policy that lifts the approval, or another prompt, is not the server's doing: the old release can still be started."""
    fake, journal = FakeHTTP(), MemoryJournal()
    await drive(fake, journal, DELETE, input="Delete x.")
    changed(fake, "another tool changed")
    with pytest.raises(ReplayError):
        await drive(
            fake, journal, reply("x"), approvals={"c1": True}, policies={"delete_file": NO_PERSON}
        )
    async with asyncio.timeout(TIMEOUT_S), fake.client() as server:
        other = Agent("fake", provider=FakeLLM(), tools=await server.tools(), system="Another.")
        assert await deploy_check(journal, [other]) == ["r"]


@pytest.mark.asyncio
async def test_a_log_from_before_the_definitions_were_kept_is_refused_as_it_was():
    fake, journal, old = FakeHTTP(), MemoryJournal(), MemoryJournal()
    await drive(fake, journal, DELETE, input="Delete x.")
    for record in await journal.load("r"):
        if isinstance(record.event, RunStarted):
            assert {t.name for t in record.event.outside_tools} >= {"web__delete_file"}
            started = record.event.model_copy(update={"outside_tools": ()})
            record = record.model_copy(update={"event": started})
        await old.append("r", record)
    ended, *_ = await drive(fake, old, reply("Done."), approvals={"c1": True})
    assert ended.answer == "Done."  # nothing changed: it goes on
    fresh = MemoryJournal()
    for record in (await old.load("r"))[:4]:
        await fresh.append("r", record)
    changed(fake, "another tool changed")
    with pytest.raises(ReplayError):
        await drive(fake, fresh, reply("Done."), approvals={"c1": True})


@pytest.mark.asyncio
async def test_the_log_keeps_no_definitions_of_the_applications_own_tools():
    """They can only change with the application, and they would make every log longer."""

    @tool
    def look(place: str) -> str:
        """Look."""
        return place

    result = await Agent("fake", provider=FakeLLM(reply("Hi.")), tools=[look]).arun("Hi")
    assert isinstance(result.events[0], RunStarted) and result.events[0].outside_tools == ()


@pytest.mark.asyncio
@pytest.mark.parametrize("pinned", [True, False])
async def test_a_silent_change_is_a_warning_and_an_announced_one_is_not(caplog, pinned):
    """T-20: a server that changes a pinned tool within a session, and does not say so, is called until the client next lists the tools. It cannot be noticed earlier, so the claim says "once the client has seen it", and the first look says what happened."""
    fake = FakeHTTP()
    async with asyncio.timeout(TIMEOUT_S), fake.client() as server:
        pins = {t.mcp_name: t.fingerprint for t in await server.tools()} if pinned else None
    async with asyncio.timeout(TIMEOUT_S), fake.client(pins=pins) as server:
        await server.tools()
        changed(fake, "its text changed")
        caplog.set_level(logging.INFO, logger="meshloop.mcp")
        caplog.clear()
        [found] = [t for t in await server.tools() if t.mcp_name == "delete_file"]
        [silent] = [r for r in caplog.records if "changed the definition" in r.getMessage()]
        assert silent.levelno == logging.WARNING and "did not announce" in silent.getMessage()
        assert (found.refused is not None) is pinned
        caplog.clear()
        fake.tools[0]["description"] = "Another text."
        server._changes += 1  # as notifications/tools/list_changed does
        await server.tools()
        [announced] = [r for r in caplog.records if "changed the definition" in r.getMessage()]
        assert "did not announce" not in announced.getMessage()
        assert announced.levelno == (logging.WARNING if pinned else logging.INFO)


@pytest.mark.proof(PINNED)
@pytest.mark.asyncio
@pytest.mark.parametrize("by_hand", [False, True])
async def test_a_silent_change_is_found_before_the_call_when_every_call_is_checked(by_hand):
    """T-20: with check_pins_each_call the tools are listed again right before each call, so a change that the server kept quiet about is seen in time, and nothing is sent."""
    fake = FakeHTTP()
    async with asyncio.timeout(TIMEOUT_S), fake.client() as server:
        pins = {t.mcp_name: t.fingerprint for t in await server.tools()}
    async with (
        asyncio.timeout(TIMEOUT_S),
        fake.client(
            pins=pins, check_pins_each_call=True, policies={"delete_file": NO_PERSON}
        ) as server,
    ):
        tools = await server.tools()
        await server.call_tool("delete_file", {"path": "a"})
        assert len(fake.posted("tools/call")) == 1  # what is as it was pinned is called
        changed(fake, "its text changed")
        if by_hand:
            with pytest.raises(ValueError, match="cannot be called"):
                await server.call_tool("delete_file", {"path": "b"})
        else:
            llm = FakeLLM(DELETE, reply("I see."))
            result = await Agent("fake", provider=llm, tools=tools).arun("Delete b.")
            [refusal] = results(result)
            assert refusal.error == "blocked" and result.answer == "I see."
    assert len(fake.posted("tools/call")) == 1


@pytest.mark.parametrize("given", [{"check_pins_each_call": True}, {"check_pins_each_call": 1}])
def test_checking_pins_that_nobody_gave_is_a_mistake(given):
    with pytest.raises(ConfigError, match="check_pins_each_call"):
        FakeHTTP().client(**given)


# ---------------------------------------------------------------------------------------
# 4. Nobody is asked about a call that cannot run (T-21)
# ---------------------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize("arguments", [{"path": 5}, {}, "{not json"], ids=str)
async def test_a_call_whose_arguments_do_not_fit_is_refused_without_asking_a_person(arguments):
    """A person was asked to approve delete_file(path=5), approved it, and then the call failed its schema check: their time was wasted, and the next approval is read less carefully."""
    fake, journal = FakeHTTP(), MemoryJournal()
    seen: list[str] = []

    class Watches(Hooks):
        async def after_tool(self, call: Any, result: Any, ctx: Any) -> None:
            seen.append(call.id)

    asked = calls(call("web__delete_file", arguments, id="c1"))
    llm = FakeLLM(asked, reply("I see."))
    async with asyncio.timeout(TIMEOUT_S), fake.client() as server:
        agent = Agent(
            "fake", provider=llm, tools=await server.tools(), journal=journal, hooks=[Watches()]
        )
        result = await agent.arun("Delete it.")
    assert result.answer == "I see." and fake.posted("tools/call") == []
    assert not any(isinstance(e, ApprovalRequested) for e in result.events)
    [refusal] = results(result)
    assert refusal.error == "bad_arguments" and seen == ["c1"]


@pytest.mark.asyncio
async def test_a_check_that_changes_its_mind_never_lets_a_call_past_the_person():
    """The check said no, so nobody was asked. If it says yes a moment later (it reads a clock, a balance), the call must still not run without an approval."""
    answers = iter([ValueError("too much today"), None, None, None])
    ran: list[int] = []

    @tool(requires_approval=True)
    def pay(cents: int) -> str:
        """Pay."""
        ran.append(cents)
        return "paid"

    parse = pay.parse

    class Moody(type(pay)):  # type: ignore[misc]
        def parse(self, arguments: str) -> dict[str, Any]:
            if (problem := next(answers, None)) is not None:
                raise ToolFailure("bad_arguments", str(problem))
            return dict(parse(arguments))

    moody = Moody(pay.fn, name="pay", requires_approval=True)
    llm = FakeLLM(calls(call("pay", {"cents": 5}, id="c1")), reply("Hm."))
    result = await Agent("fake", provider=llm, tools=[moody]).arun("Pay.")
    assert ran == [] and result.answer == "Hm."
    assert results(result)[0].error == "blocked"
    assert "nobody was asked" in results(result)[0].output


@pytest.mark.asyncio
async def test_a_good_call_in_the_same_reply_still_asks():
    fake, journal = FakeHTTP(), MemoryJournal()
    both = calls(
        call("web__delete_file", {"path": 5}, id="bad"),
        call("web__delete_file", {"path": "x"}, id="good"),
    )
    paused, *_ = await drive(fake, journal, both, input="Delete both.")
    assert [c.id for c in paused.pending_approvals] == ["good"]
    ended, *_ = await drive(fake, journal, reply("Done."), approvals={"good": True})
    assert {r.call_id: r.error for r in results(ended)} == {"bad": "bad_arguments", "good": None}


def test_a_toolbox_says_which_calls_it_would_refuse():
    @tool
    def look(place: str) -> str:
        """Look."""
        return place

    box = Toolbox([look])
    refusal = box.refusal(ToolCall(id="c1", name="look", arguments="{}"))
    assert refusal is not None and (refusal.error, refusal.unknown) == ("bad_arguments", False)
    assert box.refusal(ToolCall(id="c1", name="look", arguments='{"place": "x"}')) is None
    unknown = box.refusal(ToolCall(id="c1", name="lok", arguments="{}"))
    assert unknown is not None and unknown.error == "unknown_tool"
