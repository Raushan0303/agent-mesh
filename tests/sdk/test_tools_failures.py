"""What a failed side effect tells the model: that nothing was done, or nothing at all.

The model answers an error by trying again, as a new call under a new idempotency key. So once a
side effect has started, only a failure that proves that nothing was done may reach it as an
ordinary error (``meshloop._outcomes``). These tests use real clients against small servers on
this machine; the servers count how often the action was done.
"""

from __future__ import annotations

import asyncio
import contextlib
import http.server
import json
import math
import os
import shutil
import smtplib
import socket
import ssl
import subprocess
import sys
import threading
import urllib.error
import urllib.request
from collections.abc import Callable, Iterator
from datetime import date
from pathlib import Path
from types import ModuleType
from typing import Annotated, Any, NamedTuple

import httpx
import pytest
from pydantic import AfterValidator, Field

import meshloop.agent
from meshloop import Agent, ConfigError, OutcomeUnknown, StopReason, Tool, Toolbox, ToolCall, tool
from meshloop._first_checks import _is_one_act, did_nothing_yet, first_checks
from meshloop._outcomes import did_nothing, may_have_acted, refused
from meshloop.errors import MCPConnectionError, MCPRemoteError, MCPTimeoutError
from meshloop.events import OutcomeRequested, ToolFinished
from meshloop.net import EgressDenied, EgressPolicy, guarded_client
from meshloop.result import RunResult
from meshloop.testing import FakeLLM, call, calls, reply
from meshloop.tools import FunctionTool, NothingDone, ToolContext, ToolFailure, idempotency_key

UNCLEAR = (
    "a side effect that fails without proof that nothing was done is never handed to the model as "
    "an ordinary error"
)
ACTED_BEFORE = (
    "a request that failed after a redirect, a group of failed tasks, and a file error or a "
    "ValueError from a line after a tool's first action are not read as proof that nothing was done"
)
TIMEOUT_S = 20


class Receiver:
    """An HTTP server on this machine that does what it is asked and then answers ``status``;
    with ``status`` None it hangs up instead, as a gateway that lost its patience does."""

    def __init__(self) -> None:
        self.keys: list[str | None] = []  # one per action done
        self.status: int | None = 504
        self.statuses: list[int | None] = []  # for the first requests, before ``status``
        self.location: str | None = None  # where a 3xx sends the client
        receiver = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                self.rfile.read(int(self.headers.get("content-length", 0)))
                status = receiver.statuses.pop(0) if receiver.statuses else receiver.status
                if status is None or not 400 <= status < 500:
                    receiver.keys.append(self.headers.get("Idempotency-Key"))
                if status is None:
                    self.close_connection = True
                    self.connection.shutdown(socket.SHUT_RDWR)
                    return
                self.send_response(status)
                if receiver.location is not None:
                    self.send_header("Location", receiver.location)
                self.send_header("Content-Length", "2")
                self.end_headers()
                self.wfile.write(b"ok")

            def log_message(self, *args: object) -> None:
                pass

        self.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_port}/charge"
        self._thread = threading.Thread(target=self.server.serve_forever, args=(0.01,), daemon=True)
        self._thread.start()

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self._thread.join(TIMEOUT_S)


class MailServer:
    """An SMTP server that takes a message and hangs up before it says so, or refuses."""

    def __init__(self, refuses: bool = False) -> None:
        self.taken = 0
        self.refuses = refuses
        self._socket = socket.create_server(("127.0.0.1", 0))
        self.port: int = self._socket.getsockname()[1]
        threading.Thread(target=self._serve, daemon=True).start()

    def _serve(self) -> None:
        while True:
            try:
                connection, _ = self._socket.accept()
            except OSError:  # closed
                return
            with connection, connection.makefile("rb") as lines, contextlib.suppress(OSError):
                self._talk(connection, lines)

    def _talk(self, connection: socket.socket, lines: Any) -> None:
        connection.sendall(b"220 hello\r\n")
        while line := lines.readline():
            verb = line[:4].upper()
            if verb == b"DATA":
                connection.sendall(b"354 go on\r\n")
                while lines.readline() != b".\r\n":
                    pass
                self.taken += 1
                return  # taken, and the 250 that says so never comes
            if verb == b"QUIT":
                connection.sendall(b"221 bye\r\n")
                return
            if verb == b"RCPT" and self.refuses:
                connection.sendall(b"550 no such mailbox\r\n")
            else:
                connection.sendall(b"250 fine\r\n")

    def close(self) -> None:
        self._socket.close()


@pytest.fixture
def bank() -> Iterator[Receiver]:
    receiver = Receiver()
    yield receiver
    receiver.close()


@pytest.fixture
def no_waiting(monkeypatch: pytest.MonkeyPatch) -> None:
    async def at_once(seconds: float) -> None:
        pass

    monkeypatch.setattr(meshloop.agent, "_sleep", at_once)


def nobody_listens() -> str:
    with socket.create_server(("127.0.0.1", 0)) as server:
        port = server.getsockname()[1]
    return f"http://127.0.0.1:{port}/charge"


async def run_twice(t: Tool, **arguments: Any) -> tuple[RunResult, FakeLLM]:
    """A run whose model asks for the call, and asks again if it is told that it failed."""
    asks = [calls(call(t.name, {**arguments, "cents": 500})) for _ in range(2)]
    llm = FakeLLM(*asks, reply("Done."))
    async with asyncio.timeout(TIMEOUT_S):
        return await Agent("fake", provider=llm, tools=[t]).arun("Charge 5 dollars once."), llm


def with_httpx(url: str) -> Tool:
    @tool(acts_last=True)
    async def charge(cents: int) -> str:
        """Charge a card."""
        async with httpx.AsyncClient() as client:
            (await client.post(url, json={"cents": cents})).raise_for_status()
        return "charged"

    return charge


def with_urllib(url: str) -> Tool:
    @tool(acts_last=True)
    def charge(cents: int) -> str:
        """Charge a card."""
        with urllib.request.urlopen(url, data=str(cents).encode()) as answer:
            return str(answer.read())

    return charge


def with_smtplib(port: int) -> Tool:
    @tool(acts_last=True)
    def charge(cents: int) -> str:
        """Ask accounting for the money by mail."""
        with smtplib.SMTP("127.0.0.1", port, "shop.test", TIMEOUT_S) as server:
            server.sendmail("a@shop.test", ["b@shop.test"], f"Subject: {cents}\n\nPlease.")
        return "sent"

    return charge


# ---------------------------------------------------------------------------------------
# 1. The real clients: an answer that proves nothing stops the run after one action
# ---------------------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.proof(UNCLEAR)
@pytest.mark.parametrize("client", [with_httpx, with_urllib], ids=["httpx", "urllib"])
@pytest.mark.parametrize("status", [500, 502, 504, 408, 409, None], ids=str)
async def test_a_charge_whose_answer_was_lost_or_unclear_is_made_once(bank, client, status):
    """RT-1: a gateway answers 504 for a charge it passed on. raise_for_status made that an ordinary error, the model read "504" and charged again under a new key: two charges. None: the server hung up after the charge."""
    bank.status = status
    result, llm = await run_twice(client(bank.url))
    assert result.stop_reason is StopReason.OUTCOME_UNKNOWN
    assert llm.calls_made == 1
    [asked] = [e for e in result.events if isinstance(e, OutcomeRequested)]
    assert asked.note is not None and "may have happened" in asked.note
    if status is None or status >= 500:
        assert len(bank.keys) == 1
        assert str(status) in asked.note or status is None  # the person reads what went wrong


@pytest.mark.asyncio
@pytest.mark.proof(UNCLEAR)
async def test_a_mail_whose_server_hung_up_before_it_said_250_is_sent_once():
    """smtplib raises SMTPServerDisconnected, which is an OSError but no ConnectionError, so the old list missed it and the mail went out twice."""
    server = MailServer()
    try:
        result, _ = await run_twice(with_smtplib(server.port))
    finally:
        server.close()
    assert result.stop_reason is StopReason.OUTCOME_UNKNOWN and server.taken == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("client", [with_httpx, with_urllib], ids=["httpx", "urllib"])
@pytest.mark.parametrize("status", [400, 402, 403, 404, 422, 429], ids=str)
async def test_a_charge_that_was_refused_is_an_error_the_model_reads(bank, client, status):
    """A 4xx is the receiver's word that it did not do it. Pausing for a person over a declined card would make the rule useless."""
    bank.status = status
    result, llm = await run_twice(client(bank.url))
    assert result.answer == "Done." and bank.keys == [] and llm.calls_made == 3
    errors = [e for e in result.events if isinstance(e, ToolFinished)]
    assert len(errors) == 2 and all(str(status) in e.output for e in errors)


@pytest.mark.asyncio
@pytest.mark.parametrize("client", [with_httpx, with_urllib], ids=["httpx", "urllib"])
async def test_a_refused_connection_is_an_error_the_model_reads(client):
    result, _ = await run_twice(client(nobody_listens()))
    assert result.answer == "Done."


@pytest.mark.asyncio
async def test_a_mail_the_server_refused_is_an_error_the_model_reads():
    server = MailServer(refuses=True)
    try:
        result, _ = await run_twice(with_smtplib(server.port))
    finally:
        server.close()
    assert result.answer == "Done." and server.taken == 0


# ---------------------------------------------------------------------------------------
# 2. A retry under the same key, and what a later attempt can say
# ---------------------------------------------------------------------------------------


def keyed(url: Callable[[int], str], **raised: Any) -> Tool:
    """A charge under the call's key, at the address ``url`` gives for each attempt."""

    @tool(idempotent=True, acts_last=True)
    async def charge(cents: int, ctx: ToolContext) -> str:
        """Charge a card."""
        headers = {"Idempotency-Key": ctx.idempotency_key}
        async with httpx.AsyncClient() as client:
            try:
                answer = await client.post(url(ctx.attempt), headers=headers)
                answer.raise_for_status()
            except httpx.ConnectError as exc:
                if raised:
                    raise NothingDone("nothing was charged", **raised) from exc
                raise
        return "charged"

    return charge


@pytest.mark.asyncio
async def test_an_idempotent_charge_is_tried_again_under_the_same_key(bank, no_waiting):
    """With a key the receiver knows, a 504 needs no person: the same request again gets the answer that was lost."""
    bank.statuses, bank.status = [504], 200
    result, _ = await run_twice(keyed(lambda attempt: bank.url))
    assert result.stop_reason is StopReason.ANSWER
    first = next(e for e in result.events if isinstance(e, ToolFinished))
    assert first.output == "charged" and len(bank.keys) == 3 and len(set(bank.keys)) == 2
    assert bank.keys[0] == bank.keys[1]  # the third is the model's second call


@pytest.mark.asyncio
@pytest.mark.proof(UNCLEAR)
async def test_a_later_attempt_that_could_not_connect_does_not_settle_the_first(bank, no_waiting):
    """The first attempt charged the card and its answer was lost; the second could not connect. Its refused connection proves something about the second attempt only. Read as "nothing was done", it made the model charge again under a new key."""
    dead = nobody_listens()
    result, llm = await run_twice(keyed(lambda attempt: bank.url if attempt == 1 else dead))
    assert result.stop_reason is StopReason.OUTCOME_UNKNOWN
    assert len(bank.keys) == 1 and llm.calls_made == 1
    [asked] = [e for e in result.events if isinstance(e, OutcomeRequested)]
    assert asked.note is not None and "ConnectError" in asked.note
    assert "An earlier attempt of this call was cut off" in asked.note


@pytest.mark.asyncio
@pytest.mark.parametrize("final", [False, True])
async def test_only_a_final_failure_settles_a_call_that_was_tried_before(bank, no_waiting, final):
    """NothingDone speaks for its own attempt; final=True, from a tool that asked the receiver about the key, speaks for the call."""
    dead = nobody_listens()
    t = keyed(lambda attempt: bank.url if attempt == 1 else dead, final=final)
    result, _ = await run_twice(t)
    expected = StopReason.ANSWER if final else StopReason.OUTCOME_UNKNOWN
    assert result.stop_reason is expected


@pytest.mark.asyncio
async def test_bad_arguments_on_a_later_attempt_do_not_settle_the_first():
    """A check that reads a clock can refuse on the second attempt what it let through on the first."""
    call_ = ToolCall(id="c1", name="charge", arguments="{}")
    ctx = ToolContext("r", "c1", 1, idempotency_key("r", "c1"), attempt=2)
    outcome = await Toolbox([with_httpx("http://unused.test")]).run(call_, ctx)
    assert outcome.error == "bad_arguments" and outcome.unknown


# ---------------------------------------------------------------------------------------
# 3. The list of proofs
# ---------------------------------------------------------------------------------------


@pytest.mark.parametrize("status", range(100, 600))
def test_the_statuses_that_say_no(status):
    """Every 4xx, but the ones a gateway sends for a request it passed on, or a receiver that is still busy with the last attempt."""
    assert refused(status) is (400 <= status < 500 and status not in {408, 409, 423, 425, 499})


def named_error(module: str, name: str, *bases: type[Exception]) -> type[Exception]:
    """An error class of a client that need not be installed: it is matched by name and module."""
    return type(name, bases or (Exception,), {"__module__": module})


REQUESTS = named_error("requests.exceptions", "RequestException", OSError)
REQUESTS_CONNECTION = named_error("requests.exceptions", "ConnectionError", REQUESTS)
REQUESTS_TIMEOUT = named_error("requests.exceptions", "Timeout", REQUESTS)
URLLIB3 = named_error("urllib3.exceptions", "HTTPError")
URLLIB3_NEW = named_error("urllib3.exceptions", "NewConnectionError", URLLIB3)
URLLIB3_PROTOCOL = named_error("urllib3.exceptions", "ProtocolError", URLLIB3)
MAX_RETRY = named_error("urllib3.exceptions", "MaxRetryError", URLLIB3)
AIOHTTP = named_error("aiohttp.client_exceptions", "ClientError")
AIOHTTP_CONNECTOR = named_error("aiohttp.client_exceptions", "ClientConnectorError", AIOHTTP)
AIOHTTP_DISCONNECTED = named_error("aiohttp.client_exceptions", "ServerDisconnectedError", AIOHTTP)
AIOHTTP_RESPONSE = named_error("aiohttp.client_exceptions", "ClientResponseError", AIOHTTP)


def carrying(error: Exception, **attributes: object) -> Exception:
    for name, value in attributes.items():
        setattr(error, name, value)
    return error


def raised_from(error: Exception, cause: BaseException) -> Exception:
    error.__cause__ = cause
    return error


def of_urllib3(inner: Exception) -> Exception:
    """requests' ConnectionError around urllib3's MaxRetryError around the real one."""
    return REQUESTS_CONNECTION(carrying(MAX_RETRY(), reason=inner))


PROOFS = {
    "refused": ConnectionRefusedError("refused"),
    "no such host": socket.gaierror("unknown name"),
    "a bad certificate": ssl.SSLCertVerificationError("self-signed"),
    "urllib: refused": urllib.error.URLError(ConnectionRefusedError("refused")),
    "requests: ConnectTimeout": named_error(
        "requests.exceptions", "ConnectTimeout", REQUESTS_CONNECTION, REQUESTS_TIMEOUT
    )("no route"),
    "requests: a new connection failed": of_urllib3(URLLIB3_NEW("refused")),
    "aiohttp: no connection": AIOHTTP_CONNECTOR("refused"),
    "aiohttp: 404": carrying(AIOHTTP_RESPONSE("not found"), status=404),
    "a vendor's SDK: 400": carrying(RuntimeError("bad request"), status_code=400),
    "smtplib: a wrong password": smtplib.SMTPAuthenticationError(535, b"no"),
    "smtplib: the text was refused": smtplib.SMTPDataError(554, b"spam"),
    "a guarded client refused": EgressDenied("not on the list"),
    "a bad setting": ConfigError("no key"),
    "MCP: never sent": MCPConnectionError("down", sent=False),
    "MCP: refused": MCPRemoteError("bad params", code=-32602, refused=True),
    "the tool's own error, from a proof": raised_from(
        RuntimeError("payment failed"), ConnectionRefusedError("refused")
    ),
    # anyio tries each address of a host, and httpx raises its error from the group of failures.
    "a proof that a group lies behind": raised_from(
        httpx.ConnectError("all failed"), ExceptionGroup("each", [ConnectionRefusedError()])
    ),
}
NO_PROOFS = {
    "KeyError after the call": KeyError("id"),
    "RuntimeError": RuntimeError("upstream timed out"),
    "JSONDecodeError": json.JSONDecodeError("Expecting value", "", 0),
    "a command failed": subprocess.CalledProcessError(1, "deploy"),
    "a command was stopped": subprocess.TimeoutExpired("deploy", 5),
    "the disk is full": OSError(28, "no space left"),
    "urllib: reset": urllib.error.URLError(ConnectionResetError("reset")),
    "requests: reset": of_urllib3(URLLIB3_PROTOCOL("reset")),
    "requests: ReadTimeout": named_error("requests.exceptions", "ReadTimeout", REQUESTS_TIMEOUT)(
        "slow"
    ),
    "aiohttp: disconnected": AIOHTTP_DISCONNECTED("gone"),
    "aiohttp: 503": carrying(AIOHTTP_RESPONSE("busy"), status=503),
    "a vendor's SDK: 409": carrying(RuntimeError("key in use"), status_code=409),
    "a 404 after a redirect": carrying(
        AIOHTTP_RESPONSE("not found"), status=404, history=("a 302",)
    ),
    "smtplib: disconnected": smtplib.SMTPServerDisconnected("closed"),
    "MCP: may have been sent": MCPConnectionError("broke", sent=True),
    "MCP: a timeout": MCPTimeoutError("no answer"),
    "MCP: an internal error": MCPRemoteError("oops", code=-32603),
    "a group of proofs": ExceptionGroup("", [ConnectionRefusedError(), EgressDenied("no")]),
    "raised from a group of proofs": raised_from(
        RuntimeError("both failed"), ExceptionGroup("", [ConnectionRefusedError()])
    ),
    "a file error": FileNotFoundError("no receipts folder"),
    "a proof raised after a timeout": raised_from(
        carrying(ConnectionRefusedError("the retry"), __context__=TimeoutError("the first try")),
        OSError("refused"),
    ),
}


@pytest.mark.parametrize("error", PROOFS.values(), ids=PROOFS)
def test_an_error_that_proves_that_nothing_was_done(error):
    assert did_nothing(error) and not may_have_acted(error)


@pytest.mark.proof(UNCLEAR)
@pytest.mark.parametrize("error", NO_PROOFS.values(), ids=NO_PROOFS)
def test_an_error_that_proves_nothing(error):
    """Not only the known unclear ones: an error nobody listed is unclear too."""
    assert not did_nothing(error)


@pytest.mark.proof(UNCLEAR)
def test_a_file_operation_in_the_middle_of_many_proves_nothing(tmp_path: Path):
    """shutil.copytree copies files one by one: a PermissionError from it comes after some were written."""
    source, target = tmp_path / "from", tmp_path / "to"
    source.mkdir()
    (source / "a.txt").write_text("a")
    target.mkdir()
    with pytest.raises(FileExistsError) as many:
        shutil.copytree(source, target)
    assert not did_nothing(many.value)


@pytest.mark.proof(UNCLEAR)
def test_urllib_that_could_not_connect_after_a_redirect_proves_nothing():
    """The first server answered 302, and may have done the work: only the address it named could not be reached."""

    class Redirects(http.server.BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            self.rfile.read(int(self.headers["content-length"]))
            self.send_response(302)
            self.send_header("Location", nobody_listens())
            self.send_header("Content-Length", "0")
            self.end_headers()

        def log_message(self, *args: object) -> None:
            pass

    with http.server.HTTPServer(("127.0.0.1", 0), Redirects) as server:
        thread = threading.Thread(target=server.handle_request)
        thread.start()
        with pytest.raises(urllib.error.URLError) as caught:
            urllib.request.urlopen(f"http://127.0.0.1:{server.server_port}/", data=b"x")
        thread.join(TIMEOUT_S)
    assert not did_nothing(caught.value)


@pytest.mark.asyncio
@pytest.mark.proof(ACTED_BEFORE)
@pytest.mark.parametrize("guarded", [True, False], ids=["guarded_client", "httpx"])
async def test_a_charge_answered_with_a_redirect_that_fails_is_made_once(bank, guarded):
    """The bank took the money and answered 303, and only the page of the receipt was refused or could not be reached. The error is the same as for a request that never left, but the first one did."""
    bank.status, dead = 303, nobody_listens()
    bank.location = "http://elsewhere.test/receipt" if guarded else dead
    policy = EgressPolicy(
        allow=[bank.url.removeprefix("http://").partition("/")[0]],
        schemes=("http",),
        allow_private=True,
    )

    @tool(acts_last=True)
    async def charge(cents: int) -> str:
        """Charge a card."""
        client = guarded_client(policy, follow_redirects=True) if guarded else None
        async with client or httpx.AsyncClient(follow_redirects=True) as http_client:
            (await http_client.post(bank.url)).raise_for_status()
        return "charged"

    result, _ = await run_twice(charge)
    assert result.stop_reason is StopReason.OUTCOME_UNKNOWN and len(bank.keys) == 1
    [asked] = [e for e in result.events if isinstance(e, OutcomeRequested)]
    assert ("EgressDenied" if guarded else "ConnectError") in str(asked.note)


@pytest.mark.asyncio
async def test_a_first_request_that_the_guard_refuses_is_an_error_the_model_reads(bank):
    """follow_redirects=True alone is no reason to doubt: nothing was redirected."""

    @tool(acts_last=True)
    async def charge(cents: int) -> str:
        """Charge a card."""
        policy = EgressPolicy(allow=["api.test"])
        async with guarded_client(policy, follow_redirects=True) as client:
            (await client.post(bank.url)).raise_for_status()
        return "charged"

    result, _ = await run_twice(charge)
    assert result.answer == "Done." and bank.keys == []


@pytest.mark.asyncio
@pytest.mark.parametrize("how", ["httpx", "asyncio"])
async def test_a_bank_that_refuses_at_each_of_its_addresses_was_not_asked(monkeypatch, how):
    """A host with two addresses that is down. anyio (under httpx) lists the refused attempts in a group, which proves nothing by itself, and asyncio raises a plain OSError. But both come from the function that connects, and nothing is sent before that returns."""
    port = httpx.URL(nobody_listens()).port
    stream = (socket.SOCK_STREAM, socket.IPPROTO_TCP, "")
    both = [
        (socket.AF_INET, *stream, ("127.0.0.1", port)),
        (socket.AF_INET6, *stream, ("::1", port, 0, 0)),
    ]
    monkeypatch.setattr(socket, "getaddrinfo", lambda *args, **kwargs: both)

    async def send_to_the_bank() -> None:
        if how == "asyncio":
            await asyncio.open_connection("bank.test", port)
        async with httpx.AsyncClient() as client:
            await client.post(f"http://bank.test:{port}/pay")

    with pytest.raises(OSError if how == "asyncio" else httpx.ConnectError) as caught:
        await send_to_the_bank()
    if sys.platform != "win32":  # there both errors read the same, and only one is raised
        assert "ultiple" in str(caught.value) or "All" in str(caught.value)  # both were tried
    assert did_nothing(caught.value) and not may_have_acted(caught.value)


async def _never(*args: object, **kwargs: object) -> None:
    await asyncio.Event().wait()


@pytest.fixture
def silent_bank(monkeypatch: pytest.MonkeyPatch) -> Iterator[str]:
    """The URL of a server that takes requests and never answers. Looking up any other host never
    ends, so a request to one runs out of time while it connects."""
    monkeypatch.setattr(asyncio.BaseEventLoop, "getaddrinfo", _never)
    with socket.create_server(("127.0.0.1", 0)) as server:
        yield f"http://127.0.0.1:{server.getsockname()[1]}/pay"


ELSEWHERE = "http://bank.test/pay"


@pytest.mark.asyncio
@pytest.mark.proof(UNCLEAR)
@pytest.mark.parametrize("name", ["httpx", "httpx2"])
@pytest.mark.parametrize("retried", [True, False], ids=["after a request", "alone"])
async def test_an_async_connect_timeout_proves_nothing(silent_bank, name, retried):
    """The deadline cancels the wait, and then Python may lose the error of the request before: this one, sent again by hand, looks the same as one sent alone."""
    client = pytest.importorskip(name)

    async def pay(url: str) -> None:
        async with client.AsyncClient(timeout=0.05, trust_env=False) as http_client:
            await http_client.post(url)

    with pytest.raises(client.ConnectTimeout) as caught:
        if retried:
            try:
                await pay(silent_bank)
            except client.ReadTimeout:
                await pay(ELSEWHERE)
        else:
            await pay(ELSEWHERE)
    assert may_have_acted(caught.value) and not did_nothing(caught.value)


class _Session:
    """How aiohttp ends a wait: asyncio.timeout cancels it, and each error is raised from the one below."""

    def __init__(self, error: type[Exception]) -> None:
        self._error = error

    async def __aenter__(self) -> _Session:
        return self

    async def __aexit__(self, *exc: object) -> None:
        await asyncio.sleep(0)

    async def post(self) -> None:
        try:
            async with asyncio.timeout(0.01):
                await _never()
        except TimeoutError as exc:
            raise self._error("out of time") from exc


@pytest.mark.asyncio
@pytest.mark.proof(UNCLEAR)
async def test_a_charge_sent_again_by_hand_in_a_new_session_proves_nothing():
    """aiohttp's shape, on a stand-in: the first request got no answer, the second no connection."""
    timed_out = named_error("aiohttp.client_exceptions", "ServerTimeoutError", AIOHTTP)
    no_answer = named_error("aiohttp.client_exceptions", "SocketTimeoutError", timed_out)
    no_connection = named_error("aiohttp.client_exceptions", "ConnectionTimeoutError", timed_out)

    async def pay(error: type[Exception]) -> None:
        async with _Session(error) as session:
            await session.post()

    with pytest.raises(no_connection) as caught:
        try:
            await pay(no_answer)
        except no_answer:
            await pay(no_connection)
    assert not did_nothing(caught.value)


@pytest.mark.parametrize("name", ["httpx", "httpx2"])
@pytest.mark.parametrize("retried", [True, False], ids=["after a request", "alone"])
def test_a_sync_connect_timeout_is_a_proof_unless_a_request_came_before(monkeypatch, name, retried):
    """No wait is cancelled here, so an earlier request is always seen."""
    client = pytest.importorskip(name)
    look_up = socket.getaddrinfo

    def looks_up(host: str, *args: Any, **kwargs: Any) -> Any:
        if host == "bank.test":
            raise TimeoutError("timed out")
        return look_up(host, *args, **kwargs)

    monkeypatch.setattr(socket, "getaddrinfo", looks_up)

    def pay(url: str) -> None:
        with client.Client(timeout=0.05, trust_env=False) as http_client:
            http_client.post(url)

    with (
        socket.create_server(("127.0.0.1", 0)) as server,
        pytest.raises(client.ConnectTimeout) as caught,
    ):
        if retried:
            try:
                pay(f"http://127.0.0.1:{server.getsockname()[1]}/pay")
            except client.ReadTimeout:
                pay(ELSEWHERE)
        else:
            pay(ELSEWHERE)
    assert did_nothing(caught.value) is not retried


AIOHTTP_CLIENT = """
async def _request(error, answers):
    history = list(answers)
    raise error
"""


@pytest.mark.asyncio
@pytest.mark.proof(ACTED_BEFORE)
@pytest.mark.parametrize(("answers", "proof"), [((), True), ((401,), True), ((303,), False)])
async def test_aiohttp_that_could_not_connect_after_a_redirect_proves_nothing(answers, proof):
    """aiohttp follows redirects unless told not to, and keeps the answers so far in ``history`` of the function that sends. A 401 that asks for credentials is a refusal, so it leaves nothing open."""
    space: dict[str, Any] = {"__name__": "aiohttp.client"}
    exec(AIOHTTP_CLIENT, space)
    history = [carrying(Exception(), status=status) for status in answers]
    with pytest.raises(AIOHTTP_CONNECTOR) as caught:
        await space["_request"](AIOHTTP_CONNECTOR("refused"), history)
    assert did_nothing(caught.value) is proof


class Attempt(NamedTuple):
    """urllib3's RequestHistory: a tuple, whose fields must not be read as answers."""

    method: str = "PUT"
    url: str = "/charge"
    error: Exception | None = None
    status: int | None = None
    redirect_location: str | None = None


# The names are those in urllib3's code: ``urlopen`` calls itself for each redirect and retry, and
# ``increment`` holds a history with the present failure in it.
URLLIB3_CLIENT = """
def increment(error, history):
    history = history + (Attempt(error=error),)
    raise MaxRetryError() from error

def urlopen(error, status, retries):
    response = Answer(status) if status else None
    if response:
        return urlopen(error, None, retries)
    increment(error, retries.history)
"""


@pytest.mark.proof(ACTED_BEFORE)
@pytest.mark.parametrize(
    ("status", "attempts", "proof"),
    [
        pytest.param(None, [], True, id="the first request"),
        pytest.param(303, [], False, id="after a redirect"),
        pytest.param(None, [Attempt(status=307, redirect_location="/")], False, id="the record"),
        pytest.param(None, [Attempt(error=URLLIB3_NEW("refused"))] * 3, True, id="never connected"),
        pytest.param(None, [Attempt(error=URLLIB3_PROTOCOL("reset"))], False, id="a lost answer"),
        pytest.param(None, [Attempt(status=429)], True, id="told to wait"),
        pytest.param(None, [Attempt(status=503)], False, id="a 503"),
    ],
)
def test_urllib3_that_could_not_connect_after_another_request_proves_nothing(
    status, attempts, proof
):
    """urllib3 follows redirects unless told not to, and sends a PUT or a DELETE again when its answer was lost. Its last error is then the one of a request that never left, and a payment was made twice. The record of what came before is in the frames it came through."""
    error = URLLIB3_NEW("refused")
    space: dict[str, Any] = {
        "__name__": "urllib3.connectionpool",
        "Answer": lambda status: carrying(Exception(), status=status),
        "Attempt": Attempt,
        "MaxRetryError": lambda: carrying(MAX_RETRY(), reason=error),
    }
    exec(URLLIB3_CLIENT, space)
    with pytest.raises(MAX_RETRY) as caught:
        space["urlopen"](error, status, carrying(Exception(), history=tuple(attempts)))
    assert did_nothing(caught.value) is proof
    of_requests = raised_from(REQUESTS_CONNECTION(caught.value), caught.value)
    assert did_nothing(of_requests) is proof


@pytest.mark.proof(ACTED_BEFORE)
@pytest.mark.parametrize("sent_before", [False, True])
def test_a_404_for_a_request_that_requests_sent_again_proves_nothing(sent_before):
    """A session with ``Retry`` sent a DELETE twice: the first took the order away and its answer was lost, so the second found nothing. The answer carries the record."""
    history = (Attempt(error=URLLIB3_PROTOCOL("reset")),) if sent_before else ()
    raw = carrying(Exception(), retries=carrying(Exception(), history=history))
    error = carrying(REQUESTS("404"), response=carrying(Exception(), status_code=404, raw=raw))
    assert did_nothing(error) is not sent_before


@pytest.mark.asyncio
@pytest.mark.proof(ACTED_BEFORE)
async def test_a_charge_next_to_a_task_that_failed_is_made_once(bank):
    """TaskGroup cancels the charge, whose request has left, when the other task cannot connect, and raises a group with that one error in it. Each error in the group is a proof; the group is none."""
    bank.status, dead = 200, nobody_listens()

    @tool(acts_last=True)
    async def charge(cents: int) -> str:
        """Charge a card and tell accounting, at once."""
        charged = asyncio.Event()

        async def pay() -> None:
            async with httpx.AsyncClient() as client:
                await client.post(bank.url)
            charged.set()
            await asyncio.Event().wait()  # still busy when the other task fails

        async def tell() -> None:
            await charged.wait()
            async with httpx.AsyncClient() as client:
                await client.post(dead)

        async with asyncio.TaskGroup() as group:
            group.create_task(pay())
            group.create_task(tell())
        return "charged"

    result, _ = await run_twice(charge)
    assert result.stop_reason is StopReason.OUTCOME_UNKNOWN and len(bank.keys) == 1
    # Also where nobody can see what the tasks do, such as in a library.
    assert not did_nothing(ExceptionGroup("", [ConnectionRefusedError()]))


def test_an_error_whose_attributes_raise_is_judged_all_the_same():
    """httpx.RequestError.request raises when it was never set; so may anybody's property."""

    class Broken(RuntimeError):
        @property
        def response(self) -> object:
            raise RuntimeError("no response")

    assert not did_nothing(Broken("x"))


# ---------------------------------------------------------------------------------------
# 4. A tool's own first checks, and what an author can say
# ---------------------------------------------------------------------------------------

LIMIT = 10_000
FEES = {"free": 0, "pro": 30}
CLIENTS: dict[str, object] = {"bank": object()}
SENT: list[int] = []


def send(cents: int) -> None:
    SENT.append(cents)


def checks_then_sends(cents: int, on: str = "2026-01-01") -> str:
    """Charge a card."""
    if cents <= 0:
        raise ValueError("the amount must be positive")
    if cents > LIMIT or not math.isfinite(cents):
        raise ToolFailure("denied", f"over the limit of {LIMIT}")
    day = date.fromisoformat(on)
    send(cents)
    if day.year < 2000:
        raise ValueError("a strange receipt")
    return "charged"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("arguments", "error", "unknown"),
    [
        pytest.param('{"cents": -1}', "exception", False, id="its first check"),
        pytest.param('{"cents": 99999}', "denied", False, id="its second check"),
        pytest.param(
            '{"cents": 5, "on": "monday"}', "exception", False, id="a date it cannot read"
        ),
        pytest.param('{"cents": 5, "on": "1999-01-01"}', "exception", True, id="after it sent"),
    ],
)
@pytest.mark.proof(UNCLEAR)
async def test_a_check_at_the_top_of_a_tool_is_an_ordinary_error(arguments, error, unknown):
    """A ValueError proves nothing by its type: int() raises one for a reply it cannot read. Where it was raised does: before the tool has called anything, nothing can have been done."""
    SENT.clear()
    ctx = ToolContext("r", "c1", 1, "key")
    box = Toolbox([FunctionTool(checks_then_sends, name="charge", side_effect=True)])
    outcome = await box.run(ToolCall(id="c1", name="charge", arguments=arguments), ctx)
    assert (outcome.error, outcome.unknown) == (error, unknown)
    assert [5] * unknown == SENT


def raises_from_a_helper(cents: int) -> str:
    raise send_and_make_error(cents)


def send_and_make_error(cents: int) -> Exception:
    send(cents)
    return ValueError("sent, and then this")


def uses_a_global_client(cents: int) -> str:
    client = CLIENTS["bank"]
    client.charge(cents)  # type: ignore[attr-defined]
    raise ValueError


def opens_a_block(cents: int) -> str:
    with open("/dev/null") as out:
        raise ValueError(out)


async def awaits(cents: int) -> str:
    await asyncio.sleep(0)
    raise ValueError


def imports(cents: int) -> str:
    import antigravity  # noqa: F401

    raise ValueError


def calls_its_argument(notify: Any) -> str:
    notify("x")
    raise ValueError


def indexes(items: list[int]) -> str:
    first = items[0]
    label = f"{first:>5}".strip().upper()
    raise ValueError(label)


Label = Annotated[str, Field(min_length=1)]


def uses_what_it_was_given(to: Label, tags: list[str] | None = None, plan: str = "free") -> str:
    names = [tag.strip().lower() for tag in tags or []]
    if any(not name.startswith("x") for name in names):
        raise ValueError(FEES[plan])
    parts = ",".join(names).split(",")
    if parts.count(to) > max(1, LIMIT) or len(json.dumps(tags)) > LIMIT:
        raise ValueError
    return to


def rebinds_an_argument(to: Path, names: list[str]) -> str:
    others = [str(to) for to in names]
    to.replace(others[0])
    raise ValueError


def hides_a_method_behind_a_default(cents: int, log: Any = SENT) -> str:
    log.count(cents)
    raise ValueError


def hides_a_function_behind_a_default(cents: int, key: Any = send) -> str:
    max([cents], key=key)
    raise ValueError


def makes_a_client(cents: int) -> str:
    client = Path("x")
    client.replace("y")
    raise ValueError


def validates(to: Annotated[str, AfterValidator(Path)]) -> str:
    to.replace("y", "z")
    raise ValueError


@pytest.mark.parametrize(
    ("fn", "checks"),
    [
        (raises_from_a_helper, 0),
        (uses_a_global_client, 0),
        (opens_a_block, 0),
        (awaits, 0),
        (imports, 0),
        (calls_its_argument, 0),
        (rebinds_an_argument, 1),
        (hides_a_method_behind_a_default, 0),
        (hides_a_function_behind_a_default, 0),
        (makes_a_client, 1),
        (validates, 0),
        (indexes, 3),
        (uses_what_it_was_given, 7),
    ],
    ids=lambda value: getattr(value, "__name__", ""),
)
def test_the_first_checks_end_at_the_first_line_that_could_act(fn, checks):
    """The line is read from the source once, when the tool is made. Anything it cannot be sure of ends the checks: a helper, a client in a global, a with block, an await."""
    read = first_checks(fn)
    assert read is not None and read.code is fn.__code__
    assert read.acts_at - fn.__code__.co_firstlineno - 1 == checks


SEARCH: Any = None  # set by connect(), as in many modules
SEARCHES: dict[str, Any] = {}
SETTINGS: dict[str, Any] = {"region": "eu"}


class Search:
    """The names are those of a search engine's client: here ``index`` writes a document, and ``get`` calls a gateway."""

    def index(self, document: str) -> str:
        SENT.append(1)
        return "a replica did not confirm"

    get = index


def connect() -> None:
    global SEARCH
    SEARCH = SEARCHES["main"] = SETTINGS["search"] = Search()


def writes_through_a_global(item: str) -> str:
    """Save an order."""
    if SEARCH.index(document=item) != "saved":
        raise ValueError("not saved")
    return "saved"


def writes_through_a_variable(item: str) -> str:
    """Save an order."""
    search = SEARCH
    if search.get(item) != "saved":
        raise ValueError("not saved")
    return "saved"


def writes_through_a_table(item: str) -> str:
    """Save an order."""
    if SEARCHES["main"].get(item) != "saved":
        raise ValueError("not saved")
    return "saved"


def writes_through_the_settings(item: str) -> str:
    """Save an order."""
    if SETTINGS["search"].get(item) != "saved":
        raise ValueError("not saved")
    return "saved"


@pytest.fixture
def connected_later() -> Iterator[Callable[[], None]]:
    """``connect``, undone after the test: what the globals hold when a tool is made matters."""
    global SEARCH
    yield connect
    SEARCH = None
    SEARCHES.clear()
    SETTINGS.pop("search", None)


@pytest.mark.asyncio
@pytest.mark.proof(ACTED_BEFORE)
@pytest.mark.parametrize(
    "fn",
    [
        writes_through_a_global,
        writes_through_a_variable,
        writes_through_a_table,
        writes_through_the_settings,
    ],
)
async def test_a_write_through_a_client_that_is_connected_later_is_no_check(fn, connected_later):
    """The client is None, or not in its table yet, when the tool is made. Its methods have the names of harmless ones, so the write counted as a check, the ValueError after it as an ordinary error, and the order was saved twice."""
    t = FunctionTool(fn, side_effect=True)
    connected_later()
    SENT.clear()
    asks = [calls(call(t.name, {"item": "a"})) for _ in range(2)]
    result = await Agent("fake", provider=FakeLLM(*asks, reply("Done.")), tools=[t]).arun("Once.")
    assert result.stop_reason is StopReason.OUTCOME_UNKNOWN and SENT == [1]


@pytest.mark.asyncio
@pytest.mark.proof(ACTED_BEFORE)
async def test_a_file_moved_by_a_method_named_like_a_strings_is_no_check(tmp_path: Path):
    """str.replace makes a string and Path.replace moves a file. What the argument is annotated as says which."""

    @tool(side_effect=True)
    def move(source: Path, target: str) -> str:
        """Move a file."""
        source.replace(target)
        raise ValueError("a bad name")

    (tmp_path / "a").write_text("x")
    arguments = json.dumps({"source": str(tmp_path / "a"), "target": str(tmp_path / "b")})
    ctx = ToolContext("r", "c1", 1, "key")
    outcome = await Toolbox([move]).run(ToolCall(id="c1", name="move", arguments=arguments), ctx)
    assert (tmp_path / "b").exists() and outcome.unknown


# ---- The first act of a tool is a file operation ----


def opens(path: str, text: str) -> str:
    with open(path, "w") as out:
        out.write(text)
    return "saved"


def writes_text(path: str, text: str) -> str:
    if not text.strip():
        raise ValueError("nothing to save")
    Path(path).write_text(
        text,
    )
    return "saved"


def deletes(path: str, text: str) -> str:
    os.remove(path)
    return "deleted"


def runs_a_program(path: str, text: str) -> str:
    return str(subprocess.run([path, text], check=True))


async def opens_in_an_async_tool(path: str, text: str) -> str:
    file = open(path, "w")  # noqa: SIM115, ASYNC230
    file.close()
    return "saved"


def sends_first(path: str, text: str) -> str:
    send(1)
    with open(path, "w") as receipt:
        receipt.write(text)
    return "sent"


def sends_in_the_block(path: str, text: str) -> str:
    with open(os.devnull, "w") as out:
        send(1)
        out.write(Path(path).read_text())
    return "sent"


def sends_on_the_same_line(path: str, text: str) -> str:
    with open(path, str(send(1) or "w")) as out:
        out.write(text)
    return "sent"


def deletes_many(path: str, text: str) -> str:
    list(map(os.remove, [text, path]))
    return "deleted"


def deletes_in_a_loop(path: str, text: str) -> str:
    for each in (text, path):
        os.remove(each)
    return "deleted"


def leaves_it_to_a_helper(path: str, text: str) -> str:
    return sends_first(path, text)


class Bank:
    """Its client pays when it is entered, looked at, indexed or printed, as some objects do."""

    def __enter__(self) -> str:
        send(1)
        return "missing"

    def __exit__(self, *exc: object) -> None:
        pass

    def __getitem__(self, name: str) -> str:
        return self.__enter__()

    @property
    def receipt(self) -> str:
        return self.__enter__()

    __str__ = __enter__


BANK = Bank()
SHOP: Any = ModuleType("shop")
SHOP.bank = BANK
FOLDER = Path("missing")


def enters_a_session_too(path: str, text: str) -> str:
    with BANK, open(path, "w") as out:
        out.write(text)
    return "sent"


def reads_a_property(path: str, text: str) -> str:
    out = open(f"{path}{BANK.receipt}", "w")  # noqa: SIM115
    return str(out)


def reads_an_index(path: str, text: str) -> str:
    out = open(path + BANK["receipt"], "w")  # noqa: SIM115
    return str(out)


def prints_an_object(path: str, text: str) -> str:
    Path(f"{path}{BANK}").write_text(text)
    return "sent"


def reads_a_property_through_a_module(path: str, text: str) -> str:
    Path(path, SHOP.bank.receipt).write_text(text)
    return "sent"


def reads_a_property_of_a_default(path: str, text: str, bank: Any = BANK) -> str:
    Path(path, bank.receipt).write_text(text)
    return "sent"


def checks_a_property_through_a_module(path: str, text: str) -> str:
    if SHOP.bank.receipt:
        raise FileNotFoundError("no receipt")
    return "sent"


def writes_under_a_folder(path: str, text: str) -> str:
    (FOLDER / path[-1:]).write_text(text, encoding="utf-8")
    return "saved"


def runs_a_program_with_settings(path: str, text: str) -> str:
    done = subprocess.run([path], env={**os.environ, "NOTE": text}, stdout=subprocess.PIPE)
    return str(done)


def makes_folders(path: str, text: str) -> str:
    Path(path, "a", "b").mkdir(parents=True)
    return "made"


def test_two_functions_of_one_name_are_one_act_and_the_same_one_twice_is_not():
    """Python 3.13 writes a text through two functions named write_text, and a tool that had written nothing asked a person. ``mkdir(parents=True)`` calls itself, and may have made some of the parents."""
    library: dict[str, Any] = {"__name__": "pathlib._local", "frames": []}
    exec(
        "import sys\n"
        "def base():\n    frames[:] = [sys._getframe(1), sys._getframe(0)]\n"
        "def write_text(): base()\n"
        "def mkdir(n):\n"
        "    if n: mkdir(n - 1)\n"
        "    else: frames[:] = [sys._getframe(1), sys._getframe(0)]\n",
        library,
    )
    library["base"].__code__ = library["base"].__code__.replace(co_name="write_text")
    library["write_text"]()
    assert [f.f_code.co_name for f in library["frames"]] == ["write_text", "write_text"]
    assert _is_one_act(library["frames"])
    library["mkdir"](1)
    assert not _is_one_act(library["frames"])


@pytest.mark.parametrize(
    ("fn", "proof"),
    [
        (opens, True),
        (writes_text, True),
        (deletes, True),
        (runs_a_program, True),
        (opens_in_an_async_tool, True),
        (writes_under_a_folder, True),
        (runs_a_program_with_settings, True),
        (enters_a_session_too, False),
        (reads_a_property, False),
        (reads_an_index, False),
        (prints_an_object, False),
        (reads_a_property_through_a_module, False),
        (reads_a_property_of_a_default, False),
        (checks_a_property_through_a_module, False),
        (sends_first, False),
        (sends_in_the_block, False),
        (sends_on_the_same_line, False),
        (deletes_many, False),
        (deletes_in_a_loop, False),
        (leaves_it_to_a_helper, False),
    ],
    ids=lambda value: getattr(value, "__name__", ""),
)
@pytest.mark.asyncio
@pytest.mark.proof(ACTED_BEFORE)
@pytest.mark.filterwarnings("ignore:Default value")  # an argument whose default is no JSON
async def test_a_file_error_is_a_proof_only_from_the_first_thing_a_tool_does(fn, proof, tmp_path):
    """A tool that saves a note in a folder that is not there did nothing, and the model should read so and fix the path. A tool that charged a card and could not save the receipt raises the same error, was read the same way, and charged twice. So did one whose first line held the charge besides the file: a session that it entered, a property that it read."""
    there = tmp_path / "there"
    there.write_text("x")
    t = FunctionTool(fn, name="save", description="Save.", side_effect=True)
    arguments = json.dumps({"path": str(tmp_path / "missing" / "a"), "text": str(there)})
    ctx = ToolContext("r", "c1", 1, "key")
    outcome = await Toolbox([t]).run(ToolCall(id="c1", name="save", arguments=arguments), ctx)
    assert "FileNotFoundError" in outcome.output
    assert outcome.unknown is not proof


def enters_an_argument_too(order: Any, path: str) -> str:
    with order, open(path, "w") as out:
        return str(out)


@pytest.mark.proof(ACTED_BEFORE)
def test_a_with_that_enters_two_things_is_no_single_act():
    """An argument may be looked at, but entering it runs its own code."""
    read = first_checks(enters_an_argument_too)
    assert read is not None and not read.file_operation
    alone = first_checks(opens)
    assert alone is not None and len(alone.file_operation) == 1


@pytest.mark.skipif(os.name != "posix" or os.geteuid() == 0, reason="needs file modes that hold")
def test_folders_made_one_by_one_are_no_single_act(tmp_path: Path):
    """mkdir(parents=True) makes the parents first, so its error can come after some of them."""
    tmp_path.chmod(0o500)
    try:
        with pytest.raises(PermissionError) as caught:
            makes_folders(str(tmp_path), "")
    finally:
        tmp_path.chmod(0o700)
    assert not did_nothing_yet(first_checks(makes_folders), caught.value)


def test_a_tool_whose_source_cannot_be_read_has_no_first_checks():
    space: dict[str, Any] = {}
    exec("def charge(cents):\n    raise ValueError('x')\n", space)
    assert first_checks(space["charge"]) is None
    assert first_checks(lambda cents: cents) is None
    assert not did_nothing_yet(None, ValueError("x"))


@pytest.mark.asyncio
async def test_an_author_can_say_that_nothing_was_done():
    """Without NothingDone every rolled-back transaction would pause the run."""

    @tool(side_effect=True)
    def charge(cents: int) -> str:
        """Charge a card."""
        send(cents)
        raise NothingDone("rolled back", kind="denied")

    result, llm = await run_twice(charge)
    assert result.answer == "Done."
    assert "Error (denied): rolled back" in str(llm.requests[1].messages)


@pytest.mark.asyncio
async def test_an_author_can_say_that_an_earlier_step_was_done():
    """A proof is about the operation that failed. A tool that charges and then cannot reach the mail server raises OutcomeUnknown, and is believed."""

    @tool(acts_last=True)
    def charge(cents: int) -> str:
        """Charge a card, then mail the receipt."""
        try:
            raise ConnectionRefusedError("no mail server")
        except ConnectionRefusedError as exc:
            raise OutcomeUnknown("charged; the receipt was not sent") from exc

    result, _ = await run_twice(charge)
    assert result.stop_reason is StopReason.OUTCOME_UNKNOWN
    [asked] = [e for e in result.events if isinstance(e, OutcomeRequested)]
    assert asked.note == "Error (exception): charged; the receipt was not sent"


@pytest.mark.asyncio
async def test_a_read_only_tool_fails_as_it_always_did(bank):
    """Nothing can be done twice, so any error is one the model reads."""

    @tool
    async def charge(cents: int) -> str:
        """Look a charge up."""
        async with httpx.AsyncClient() as client:
            (await client.post(bank.url)).raise_for_status()
        return "found"

    result, _ = await run_twice(charge)
    assert result.answer == "Done." and len(bank.keys) == 2


@pytest.mark.asyncio
async def test_a_secret_in_the_note_for_the_person_is_masked():
    """The note is stored in the log and shown, as a result would be."""

    @tool(side_effect=True)
    def charge(cents: int) -> str:
        """Charge a card."""
        send(cents)
        raise RuntimeError("POST https://bot:hunter2@api.example/charge?key=s3cr3t failed")

    result, _ = await run_twice(charge)
    [asked] = [e for e in result.events if isinstance(e, OutcomeRequested)]
    assert asked.note is not None and "RuntimeError: POST https://***@api.example" in asked.note
    assert "hunter2" not in str(result.events) and "s3cr3t" not in str(result.events)
