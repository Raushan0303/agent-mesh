"""meshloop.secrets: values registered once, read by name, and masked in what meshloop writes."""

from __future__ import annotations

import asyncio
import base64
import copy
import html
import io
import json
import logging
import pickle
import re
import urllib.parse
from collections.abc import Iterator
from pathlib import Path

import pytest

from meshloop import (
    Agent,
    ConfigError,
    Hooks,
    JsonlJournal,
    MemoryJournal,
    ToolContext,
    ToolFailure,
    ToolFinished,
    tool,
)
from meshloop import _redact as redact_module
from meshloop import secrets as secrets_module
from meshloop.journal_sqlite import SqliteJournal
from meshloop.prompt import render
from meshloop.secrets import RedactSecrets, Secret, SecretLogFilter, SecretRegistry
from meshloop.testing import FakeLLM, call, calls, reply
from meshloop.tools import ToolOutcome, cap
from meshloop.types import ToolCall
from meshloop.verify import happened, run_verifier

# Made up: no service knows it. It holds what each encoding changes: / + " & and a non-ASCII letter.
CANARY = 'cnry/7Qx+"&é-Zp0vW=9'
ENCODED = {
    "as it is": CANARY,
    "JSON": json.dumps(CANARY),
    "JSON in JSON's own letters": json.dumps(CANARY, ensure_ascii=False),
    "JSON with escaped slashes": json.dumps(CANARY).replace("/", "\\/"),
    "percent-encoded": urllib.parse.quote(CANARY, safe=""),
    "percent-encoded, a path": urllib.parse.quote(CANARY),
    "a form field": urllib.parse.quote_plus(CANARY),
    "HTML": html.escape(CANARY),
    "hexadecimal": CANARY.encode().hex(),
    **{
        f"base64 after {len(user)} characters": base64.b64encode(f"{user}{CANARY}:x".encode()).decode()
        for user in ("", "a", "ab", "abc")
    },
    "URL-safe base64": base64.urlsafe_b64encode(f"é{CANARY}".encode()).decode(),
}  # fmt: skip


@pytest.fixture
def secrets() -> Iterator[SecretRegistry]:
    registry = SecretRegistry()
    yield registry
    registry.clear()
    assert redact_module._known == ()  # no test leaves a value masked for the next one
    for name in secrets_module._LOGGERS:  # nor its log lines, which its own test must see
        logging.getLogger(name).removeFilter(secrets_module._own_filter)


def shows_canary(text: str) -> list[str]:
    """The forms of the canary that ``text`` shows, by name. Each form of the base64 one is
    compared on its middle, which its neighbours do not change."""
    return [
        name
        for name, form in ENCODED.items()
        if (form[4:-8] if "base64" in name else form.strip('"')) in text
    ]


# ---- The registry --------------------------------------------------------------------------


def test_a_secret_is_read_by_name_and_shows_only_when_revealed(secrets):
    """The value leaves a Secret through reveal() alone: an f-string in an error, a repr in a traceback, a pickle or a copy cannot give it away by accident."""
    added = secrets.add("stripe", CANARY)
    secret = secrets.get("stripe")
    assert secret is added and secret.reveal() == CANARY and "stripe" in secrets
    for shown in (str(secret), f"{secret}", repr(secret), f"{secret!r:>30}", repr(secrets)):
        assert CANARY not in shown
    assert repr(secret) == "Secret('stripe', ***)" and repr(secrets) == "SecretRegistry(stripe)"
    for write in (pickle.dumps, copy.copy, copy.deepcopy):
        with pytest.raises(TypeError, match="cannot be pickled or copied"):
            write(secret)


def test_an_unknown_name_says_which_ones_exist(secrets):
    """A misspelt name is a setup mistake: the error lists the names, never a value."""
    with pytest.raises(ConfigError, match=r"no secret is named 'strpe'\. Registered: none\."):
        secrets.get("strpe")
    secrets.add("stripe", CANARY)
    with pytest.raises(ConfigError, match=r"Registered: stripe\.") as raised:
        secrets.get("strpe")
    assert CANARY not in str(raised.value)


@pytest.mark.parametrize("value", ["", "   \n", "hunter2", " hunter2 ", None, b"bytes-value"])
def test_a_value_that_cannot_be_masked_safely_is_refused(secrets, value):
    """An empty variable, or a value so short that masking it would blank out ordinary words, is refused when it is added, and the error does not repeat the value."""
    with pytest.raises(ConfigError, match="secret 'db'") as raised:
        secrets.add("db", value)
    assert "hunter2" not in str(raised.value)
    assert "db" not in secrets and redact_module._known == ()


def test_a_rotated_value_is_replaced_and_the_old_one_stays_masked(secrets):
    """After a rotation the outside system can still quote the old key in an error."""
    secrets.add("api", "old-value-1234")
    secrets.add("api", "new-value-5678\n")  # as read from a file
    assert secrets.get("api").reveal() == "new-value-5678"
    assert redact_module.mask_known("old-value-1234 new-value-5678") == "*** ***"


def test_clearing_one_registry_keeps_what_another_one_masks(secrets):
    """Values are masked for the whole process, so two registries that hold one value must not undo each other."""
    other = SecretRegistry()
    other.add("mine", CANARY)
    secrets.add("yours", CANARY)
    secrets.clear()
    assert redact_module.mask_known(CANARY) == "***"
    other.clear()
    assert redact_module.mask_known(CANARY) == CANARY


# ---- Masking -------------------------------------------------------------------------------


@pytest.mark.parametrize("written", ENCODED.values(), ids=ENCODED)
def test_a_registered_value_is_masked_in_every_form(secrets, written):
    """An API quotes a key as it got it: JSON-escaped, percent-encoded, inside a Basic header. Each form is found, and the words around it stay."""
    assert shows_canary(written) != []  # the check itself sees this form
    secrets.add("api", CANARY)
    masked = redact_module.mask_known(f"got {written} here")
    assert shows_canary(masked) == [] and masked.startswith("got ") and masked.endswith(" here")
    assert "***" in masked


def test_secrets_that_overlap_are_both_masked_whole(secrets):
    """Replaced one after the other, the first would take the start of the second with it, and leave its end in the text."""
    secrets.add("a", "abcdefgh1234")
    secrets.add("b", "1234ijklmnop")
    secrets.add("c", "abcdefgh")
    masked = redact_module.mask_known("x abcdefgh1234ijklmnop y abcdefgh z")
    assert masked == "x *** y *** z"


def test_one_line_of_a_key_file_is_masked(secrets):
    """An error may quote one line of a PEM key; the lines that every PEM file has are left alone."""
    secrets.add("pem", "-----BEGIN KEY-----\nMIIEvQIBADANBgkqhkiG\n-----END KEY-----")
    text = redact_module.mask_known("bad line MIIEvQIBADANBgkqhkiG after -----BEGIN KEY-----")
    assert text == "bad line *** after -----BEGIN KEY-----"


# ---- A whole run ---------------------------------------------------------------------------

READERS = {
    "a result": lambda: f"your key {CANARY} is fine",
    "an error": lambda: (_ for _ in ()).throw(RuntimeError(f"rejected {CANARY}")),
    "a ToolFailure": lambda: (_ for _ in ()).throw(ToolFailure("blocked", f"rejected {CANARY}")),
    "a long result, cut inside the secret": lambda: "x" * 90 + CANARY + "y" * 50,
    "every form": lambda: "\n".join(ENCODED.values()),
}


@pytest.mark.proof(
    "a registered secret that a tool returns or raises never reaches the model, the run's log or "
    "meshloop's own log lines"
)
@pytest.mark.parametrize("make", READERS.values(), ids=READERS)
@pytest.mark.parametrize("store", ["jsonl", "sqlite"])
@pytest.mark.asyncio
async def test_a_registered_secret_never_leaves_through_a_tool(
    secrets, make, store, tmp_path, caplog
):
    """L-S4's canary: a tool uses the key, and the service quotes it back, in a result or in an error, plain or encoded, or cut in the middle by the output cap. No form of it is in the next request, in the journal's files, or in a log line at DEBUG."""
    caplog.set_level(logging.DEBUG, logger="meshloop")
    secrets.add("api", CANARY)

    cut = make is READERS["a long result, cut inside the secret"]

    @tool(max_output_chars=100 if cut else 5_000)
    def whoami() -> str:
        """Which account the key belongs to."""
        assert secrets.get("api").reveal() == CANARY
        return make()

    llm = FakeLLM(calls(call("whoami", id="c1")), reply("Done."))
    journal = JsonlJournal(tmp_path) if store == "jsonl" else SqliteJournal(tmp_path / "runs.db")
    agent = Agent("fake", provider=llm, tools=[whoami], journal=journal)
    async with asyncio.timeout(10):
        result = await agent.arun("Whose key is it?", run_id="r")
    if isinstance(journal, SqliteJournal):
        await journal.aclose()
    [finished] = [e for e in result.events if isinstance(e, ToolFinished)]
    assert "***" in finished.output
    stored = b"".join(p.read_bytes() for p in tmp_path.rglob("*") if p.is_file())
    assert b"***" in stored
    for text in (stored.decode(errors="replace"), render(llm.requests[-1]).decode(), caplog.text):
        assert shows_canary(text) == []
        assert CANARY[:6] not in text  # nor the start of it, where a result was cut


def test_the_hook_masks_what_a_toolbox_of_your_own_returned(secrets):
    """meshloop's runner masks a result before it cuts it. Another toolbox may do neither, or
    cut inside the value: RedactSecrets() hides the value, and the start that a cut left."""
    secrets.add("api", CANARY)
    asked, ctx = ToolCall(id="c", name="t", arguments="{}"), ToolContext("r", "c", 1, "k")
    whole = ToolOutcome(output=f"key {CANARY}.", error=None, duration_ms=1.0)
    cut = ToolOutcome(output=cap("x" * 90 + CANARY + "y" * 50, 100), error=None, duration_ms=1.0)
    assert RedactSecrets().on_tool_result(asked, whole, ctx) == "key ***."
    assert CANARY[:4] not in RedactSecrets().on_tool_result(asked, cut, ctx)


@pytest.mark.asyncio
async def test_other_hooks_after_it_never_read_the_secret(secrets):
    """RedactSecrets() comes first in hooks=, so an audit hook that keeps what it is shown keeps no secret."""
    secrets.add("api", CANARY)
    shown: list[str] = []

    class Audit(Hooks):
        def on_tool_result(self, call, outcome, ctx):
            shown.append(outcome.output)

    agent = Agent(
        "fake",
        provider=FakeLLM(calls(call("echo")), reply("ok")),
        tools=[tool(lambda: CANARY, name="echo", description="Echo.")],
        hooks=[RedactSecrets(), Audit()],
    )
    async with asyncio.timeout(10):
        await agent.arun("Echo")
    assert shown == ["***"]


@pytest.mark.asyncio
async def test_what_you_or_the_model_write_is_not_masked(secrets):
    """The documented limit: the input, the system prompt and a call's arguments are stored and sent as they are, because the log must say exactly what the model was told and asked for."""
    secrets.add("api", CANARY)
    journal = MemoryJournal()
    llm = FakeLLM(calls(call("echo", {"text": CANARY}, id="c1")), reply("ok"))

    @tool
    def echo(text: str) -> str:
        """Echo."""
        return "fine"

    agent = Agent("fake", provider=llm, tools=[echo], system=CANARY, journal=journal)
    async with asyncio.timeout(10):
        result = await agent.arun(CANARY, run_id="r")
    started = result.events[0]
    assert started.input == CANARY and started.system == CANARY
    assert shows_canary(render(llm.requests[-1]).decode()) != []


@pytest.mark.asyncio
async def test_a_result_a_verifier_found_is_masked(secrets):
    """happened()'s text becomes the call's result, so a registered value goes from it too."""
    secrets.add("api", CANARY)
    ctx = ToolContext(run_id="r", call_id="c", turn=1, idempotency_key="k")
    verdict = await run_verifier(lambda a, c: happened(f"by {CANARY}"), {}, ctx, timeout_s=5)
    assert verdict == happened("by ***")


# ---- Log lines -----------------------------------------------------------------------------


def test_every_logger_of_the_package_is_watched():
    """The filter sits on each logger by name, so a new module with a new logger would go unmasked: the list must name every getLogger in src/meshloop."""
    root = Path(secrets_module.__file__).parent
    found = set()
    for path in root.rglob("*.py"):
        module = ".".join(("meshloop", *path.relative_to(root).with_suffix("").parts))
        for argument in re.findall(r"^\w+ = logging\.getLogger\((.+?)\)", path.read_text(), re.M):
            found.add(module if argument == "__name__" else argument.strip("\"'"))
    assert found == set(secrets_module._LOGGERS)


@pytest.mark.parametrize("name", secrets_module._LOGGERS)
def test_meshloops_own_log_lines_are_masked_traceback_included(secrets, name):
    """Some lines carry the traceback of a hook or a callback of yours (exc_info), which can quote the key. Once a secret is registered, no handler gets it from any meshloop logger."""
    secrets.add("api", CANARY)
    out = io.StringIO()
    handler = logging.StreamHandler(out)
    logger = logging.getLogger(name)
    logger.addHandler(handler)
    try:
        try:
            raise RuntimeError(CANARY)
        except RuntimeError:
            logger.error("on_event raised for %s", CANARY, exc_info=True)
    finally:
        logger.removeHandler(handler)
    text = out.getvalue()
    assert "on_event raised for ***" in text and "RuntimeError: ***" in text
    assert shows_canary(text) == []


def record(message: str, *args: object, **fields: object) -> logging.LogRecord:
    made = logging.LogRecord("httpx", logging.INFO, "x.py", 1, message, args, None)
    made.__dict__.update(fields)
    return made


def test_the_filter_masks_what_another_library_logs(secrets):
    """httpx logs every URL at INFO. On a handler, the filter covers each line that handler writes, with secrets known by their shape too."""
    secrets.add("api", CANARY)
    line = record("HTTP Request: %s %s", "GET", "https://x.test/v1?key=abc")
    stack = record("busy", stack_info=f"Stack:\n  f({CANARY!r})")
    cached = record("x", exc_text=f"RuntimeError: {CANARY}")
    for each in (line, stack, cached):
        assert SecretLogFilter().filter(each) is True
    assert line.getMessage() == "HTTP Request: GET https://x.test/v1?key=***"
    assert "***" in stack.stack_info and "***" in cached.exc_text
    assert shows_canary(stack.stack_info + cached.exc_text) == []


def test_a_record_with_nothing_to_hide_is_left_alone():
    """An error reporter reads msg, args and exc_info themselves: a line without a secret keeps them."""
    error = (ValueError, ValueError("no"), None)
    plain = record("%s of %d", "one", 2, exc_info=error)
    SecretLogFilter().filter(plain)
    assert (plain.msg, plain.args, plain.exc_info) == ("%s of %d", ("one", 2), error)


def test_a_broken_log_call_does_not_print_its_arguments(secrets, capsys):
    """logging reports a line it cannot format on stderr, with its arguments: the filter drops those first."""
    secrets.add("api", CANARY)
    handler = logging.StreamHandler(io.StringIO())
    handler.addFilter(SecretLogFilter())
    handler.handle(record("%d items", CANARY))
    assert shows_canary(capsys.readouterr().err) == []


def test_a_secret_needs_no_registry_to_stay_hidden():
    assert str(Secret("x", CANARY)) == "***"
