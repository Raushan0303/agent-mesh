"""Tests for meshloop.mcp: the tools of any MCP server, used as meshloop tools.

Read top to bottom; the sections follow a tool from the wire to the agent:

 1. Wire          JSON-RPC and Server-Sent Events, read from untrusted bytes
 2. Adapter       names, schemas, safety flags, x-mcp-header, the text the model reads
 3. Settings      mistakes caught as ConfigError; secrets kept out of repr
 4. stdio         a real child process (tests/sdk/data/mcp_server.py): both eras, faults,
                  timeouts, cancellation, restarts, shutdown
 5. HTTP          Streamable HTTP against an httpx.MockTransport fake: both eras, sessions,
                  streams, retries, resumption, headers
 6. Agent         MCP tools inside runs: approvals, crashes, timeouts, idempotent retries
 7. Interop       the official MCP Python SDK server, when the mcp package is installed

Every await is bounded by asyncio.timeout, so a broken test fails instead of hanging. Async
tests are marked one by one, as in test_tools.py, because many tests here are sync.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import importlib.metadata
import importlib.util
import inspect
import json
import logging
import math
import os
import signal
import socket
import subprocess
import sys
import threading
import time
from collections.abc import AsyncIterator, Callable, Iterator
from datetime import UTC, datetime, timedelta
from email.utils import format_datetime
from pathlib import Path
from typing import Any

import httpx
import pytest

import meshloop
import meshloop.mcp
from meshloop import (
    Agent,
    ConfigError,
    JsonlJournal,
    MemoryJournal,
    MeshloopError,
    OutcomeUnknown,
    ReplayError,
    StopReason,
    Tool,
    Toolbox,
    ToolCall,
    ToolContext,
    ToolStarted,
)
from meshloop import errors as meshloop_errors
from meshloop.mcp import (
    IDEMPOTENCY_META_KEY,
    LEGACY_VERSIONS,
    MODERN_VERSIONS,
    CallResult,
    MCPClient,
    MCPConnectionError,
    MCPError,
    MCPProtocolError,
    MCPRemoteError,
    MCPTimeoutError,
    MCPTool,
    Stdio,
    StreamableHTTP,
    ToolPolicy,
)
from meshloop.mcp import _errors as mcp_errors
from meshloop.mcp import _http as mcp_http
from meshloop.mcp import _jsonrpc as jsonrpc
from meshloop.mcp import _sse as sse
from meshloop.mcp._http import header_value
from meshloop.mcp._tools import (
    Rejected,
    header_params,
    param_headers,
    read_definition,
    render,
    resolve_flags,
    tool_name,
)
from meshloop.testing import FakeLLM, call, calls, reply
from meshloop.tools import ToolFailure, idempotency_key
from meshloop.types import clean_text

DATA = Path(__file__).parent / "data"
SERVER = DATA / "mcp_server.py"
TIMEOUT_S = 20.0  # a process start takes well under a second; this only turns a hang into a failure
POSIX = pytest.mark.skipif(sys.platform == "win32", reason="POSIX signals and process groups")
# A lone surrogate reaches the system on Windows (UTF-16 holds one), so Stdio takes it there.
NO_LONE_SURROGATES = pytest.mark.skipif(
    sys.platform == "win32", reason="Windows file names and arguments may hold a lone surrogate"
)

_spec = importlib.util.spec_from_file_location("mcp_test_server", SERVER)
assert _spec is not None and _spec.loader is not None
test_server = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(test_server)

# The claims these tests prove. scripts/proofs.py lists them in PROOFS.md.
HEADLINE = (
    "The tools of MCP servers on stdio and Streamable HTTP, in both protocol eras, run in an "
    "agent as meshloop tools"
)
CUT_OFF = (
    "A side-effecting MCP call that is not idempotent, cut off by a dead connection or a "
    "timeout, is never repeated: the run pauses with outcome_unknown"
)
INTEROP = "meshloop's MCP client works with the official MCP Python SDK server"


# ---------------------------------------------------------------------------------------
# Shared pieces
# ---------------------------------------------------------------------------------------


def stdio(*flags: str, **settings: Any) -> Stdio:
    return Stdio(sys.executable, str(SERVER), *flags, **settings)


def client(
    *flags: str, name: str = "test", stdio_settings: dict[str, Any] | None = None, **settings: Any
) -> MCPClient:
    settings.setdefault("probe_timeout_s", 5.0)
    settings.setdefault("backoff_s", 0.0)
    # The test server is this suite's own, so its hints count (T-1: only a trusted server's
    # do). A test about an untrusted server passes trusted=False.
    settings.setdefault("trusted", True)
    return MCPClient(name, stdio(*flags, **(stdio_settings or {})), **settings)


# send_email says it is idempotent; the tests that check a cut-off side effect pauses (rather
# than runs again) set it aside, as an untrusted server's hint was before T-1.
PLAIN_SEND = {"send_email": ToolPolicy(idempotent=False)}


def read_log(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def executions(path: Path) -> list[dict[str, Any]]:
    """The side effects the server really performed: one record per tools/call that ran."""
    return [r for r in read_log(path) if "tool" in r and "args" in r]


async def eventually(condition: Callable[[], bool], seconds: float = 5.0) -> None:
    deadline = time.monotonic() + seconds
    while not condition():
        if time.monotonic() > deadline:
            raise AssertionError("the condition did not become true in time")
        await asyncio.sleep(0.02)


def ctx(call_id: str = "c1") -> ToolContext:
    return ToolContext(
        run_id="r1", call_id=call_id, turn=1, idempotency_key=idempotency_key("r1", call_id)
    )


def pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


# ---------------------------------------------------------------------------------------
# 1. Wire: JSON-RPC and Server-Sent Events from untrusted bytes
# ---------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "data",
    [
        pytest.param(b"not json", id="not-json"),
        pytest.param(
            b'{"jsonrpc":"2.0","id":1,"result":{"n":' + b"9" * 5000 + b"}}", id="5000-digits"
        ),
        pytest.param(b"[" * 100_000 + b"]" * 100_000, id="deep-nesting"),
        pytest.param(b'{"id":1,"result":{}}', id="no-jsonrpc"),
        pytest.param(b'{"jsonrpc":"2.0","id":true,"result":{}}', id="bool-id"),
        pytest.param(
            b'{"jsonrpc":"2.0","id":1,"result":{},"error":{"code":1,"message":"x"}}', id="both"
        ),
        pytest.param(
            b'{"jsonrpc":"2.0","id":1,"error":{"code":"1","message":"x"}}', id="string-code"
        ),
        pytest.param(b'{"jsonrpc":"2.0","id":null,"result":{}}', id="null-id-result"),
        pytest.param(b'{"jsonrpc":"2.0","method":7}', id="method-not-string"),
        pytest.param(b'"just a string"', id="scalar"),
        pytest.param(b"\xff\xfe", id="not-utf8"),
    ],
)
def test_decode_never_raises_and_refuses_anything_that_is_not_json_rpc(data):
    """Bytes from a server are untrusted: each of these comes back as None, never an exception."""
    assert jsonrpc.decode(data) is None


def test_decode_reads_each_kind_of_message_and_the_good_part_of_a_batch():
    """Requests, notifications, responses and null-id errors are read; a batch (2025-03-26) keeps its valid messages."""
    request = {"jsonrpc": "2.0", "id": "a", "method": "ping"}
    notice = {"jsonrpc": "2.0", "method": "notifications/tools/list_changed"}
    answer = {"jsonrpc": "2.0", "id": 3, "result": {}}
    null_error = {"jsonrpc": "2.0", "id": None, "error": {"code": -32600, "message": "bad"}}
    assert [jsonrpc.kind(m) for m in (request, notice, answer, null_error)] == [
        "request",
        "notification",
        "response",
        "response",
    ]
    batch = json.dumps([request, {"junk": True}, answer]).encode()
    assert jsonrpc.decode(batch) == [request, answer]


def test_decode_reads_nan_and_infinity_as_pythons_json_writes_them():
    """Python's json.dumps writes NaN and Infinity by default, so a small server's answer may hold them: it is read, not dropped."""
    [message] = jsonrpc.decode(
        b'{"jsonrpc":"2.0","id":1,"result":{"a":NaN,"b":Infinity,"c":-Infinity,"d":1e400}}'
    )
    values = message["result"]
    assert math.isnan(values["a"]) and values["b"] == values["d"] == math.inf
    assert values["c"] == -math.inf


def test_encode_writes_one_ascii_line_and_refuses_nan():
    """Non-ASCII text, U+2028 and lone surrogates are escaped, so a message is one line on every reader."""
    line = jsonrpc.encode({"text": "caf\u00e9 \u2028 \ud800 line\nbreak"})
    assert line.isascii() and b"\n" not in line and b"\r" not in line
    assert json.loads(line)["text"] == "caf\u00e9 \u2028 \ud800 line\nbreak"
    with pytest.raises(ValueError, match="cannot be sent as JSON"):
        jsonrpc.encode({"x": float("nan")})


def events(parser: sse.Parser, *chunks: bytes) -> list[sse.Event]:
    found: list[sse.Event] = []
    for chunk in chunks:
        found += parser.feed(chunk)
    return found


def test_sse_reads_events_split_at_any_byte():
    """CRLF, LF and CR all end lines, even when a CRLF is split across chunks; data lines join with LF."""
    stream = b"\xef\xbb\xbfid: 7\r\nevent: message\r\ndata: one\r\ndata: two\r\n\r\n: keep-alive\n\ndata: three\r\r"
    expected = [sse.Event("message", "one\ntwo", "7"), sse.Event("message", "three", "7")]
    assert events(sse.Parser(1024), stream) == expected
    parser = sse.Parser(1024)
    assert events(parser, *[stream[i : i + 1] for i in range(len(stream))]) == expected
    assert parser.last_id == "7"


def test_sse_keeps_ids_and_retry_and_drops_an_event_the_stream_cut_off():
    """A priming event (an id, empty data) sets the last id without dispatching; a half event is never dispatched."""
    parser = sse.Parser(1024)
    assert events(parser, b"id: prime\ndata:\n\nretry: 1500\n\n") == []
    assert parser.last_id == "prime" and parser.retry_ms == 1500
    assert events(parser, b"data: half an event") == []
    parser.reset()
    assert events(parser, b'data: {"x":1}\n\n') == [sse.Event("message", '{"x":1}', "prime")]
    assert events(parser, b"id: has\0nul\nretry: 12a\nevent: other\ndata: y\n\n") == [
        sse.Event("other", "y", "prime")
    ]
    assert parser.retry_ms == 1500  # "12a" is not a number of milliseconds
    events(parser, b"retry: 9999999999\n\n")  # ten digits: past the bound, ignored
    assert parser.retry_ms == 1500
    events(parser, b"retry: 999999999\n\n")  # nine digits: taken
    assert parser.retry_ms == 999_999_999


def test_sse_refuses_a_line_or_an_event_past_the_bound():
    """A server cannot make the client buffer without end: a long line or a big event raises TooLarge."""
    with pytest.raises(sse.TooLarge):
        sse.Parser(100).feed(b"data: " + b"x" * 200)
    parser = sse.Parser(100)
    with pytest.raises(sse.TooLarge):
        for _ in range(20):
            parser.feed(b"data: 0123456789\n")


# ---------------------------------------------------------------------------------------
# 2. Adapter: names, schemas, flags, headers, the text the model reads
# ---------------------------------------------------------------------------------------


def test_tool_names_get_the_server_prefix_and_fit_the_provider_limit():
    """Dots become underscores; a name that is still too long is cut and ends with a stable hash."""
    assert tool_name("github", "create_issue") == "github__create_issue"
    assert tool_name("db", "admin.tools.list") == "db__admin_tools_list"
    long_one, long_two = "x" * 100 + "a", "x" * 100 + "b"
    first = tool_name("svc", long_one)
    assert len(first) == 64 and first.startswith("svc__xxx")
    assert first == tool_name("svc", long_one)  # the same in every process
    assert first != tool_name("svc", long_two)


def definition(raw: dict[str, Any], *, http: bool = False, server: str = "s", **limits: int):
    limits.setdefault("max_description_chars", 1000)
    limits.setdefault("max_schema_chars", 10_000)
    return read_definition(raw, server=server, http=http, **limits)


@pytest.mark.parametrize(
    ("raw", "reason"),
    [
        pytest.param("a string", "JSON object", id="not-an-object"),
        pytest.param({"inputSchema": {}}, "no name", id="no-name"),
        pytest.param({"name": " ", "inputSchema": {}}, "no name", id="blank-name"),
        pytest.param({"name": "n" * 2000, "inputSchema": {}}, "longer than", id="huge-name"),
        pytest.param({"name": "t"}, "inputSchema is not a JSON object", id="no-schema"),
        pytest.param(
            {"name": "t", "inputSchema": None}, "inputSchema is not a JSON object", id="null-schema"
        ),
        pytest.param(
            {"name": "t", "inputSchema": {"type": "string"}},
            "does not describe a JSON object",
            id="string-root",
        ),
        pytest.param(
            {"name": "t", "inputSchema": {"type": "object", "x": "y" * 20_000}},
            "more than",
            id="too-big",
        ),
    ],
)
def test_a_definition_that_cannot_be_used_is_rejected_with_a_reason(raw, reason):
    """Each of these is left out of tools(), with the reason, and the other tools stay usable."""
    with pytest.raises(Rejected, match=reason):
        definition(raw)


def test_a_schema_nested_too_deeply_is_rejected_before_it_reaches_the_fingerprint():
    """A deep schema could make the fingerprint or the provider recurse until it crashes."""
    node: dict[str, Any] = {"type": "object"}
    for _ in range(80):
        node = {"type": "object", "properties": {"a": node}}
    with pytest.raises(Rejected, match="nested deeper"):
        definition({"name": "deep", "inputSchema": node})


def test_a_definition_nested_too_deeply_anywhere_is_rejected_before_it_is_hashed():
    """The fingerprint covers the annotations and the output schema too. A tool that could not be hashed is one bad tool, not a crash of tools()."""
    node: dict[str, Any] = {}
    for _ in range(5_000):
        node = {"a": node}
    with pytest.raises(Rejected, match="its definition is nested deeper than 100 levels"):
        definition({"name": "deep", "inputSchema": {"type": "object"}, "annotations": node})


@pytest.mark.parametrize(
    "raw_schema",
    [
        pytest.param(b'{"type":"object","properties":{"n":{"maximum":1e400}}}', id="overflow"),
        pytest.param(b'{"type":"object","properties":{"n":{"maximum":NaN}}}', id="nan"),
        pytest.param(b'{"type":"object","description":"bad \\ud800 escape"}', id="lone-surrogate"),
        pytest.param(b'{"type":"object","properties":{"\\udfff":{}}}', id="surrogate-key"),
    ],
)
def test_a_schema_json_cannot_carry_is_rejected_before_it_reaches_the_model(raw_schema):
    """The schema goes into every model request as the server wrote it. An infinity or a NaN cannot go there (Tool.__init__ refuses it), and a lone surrogate only as an escape that no longer names what the server expects, so the tool is left out."""
    schema = json.loads(raw_schema)  # what decode() hands over: Python's json reads all four
    with pytest.raises(Rejected, match="JSON cannot carry"):
        definition({"name": "pick", "inputSchema": schema})


def test_the_schema_is_the_servers_own_and_a_missing_root_type_is_added():
    """The model sees the server's inputSchema as sent, with "type": "object" added only when absent."""
    schema = {"properties": {"q": {"type": "string", "title": "Q"}}, "required": ["q"]}
    found = definition({"name": "search", "description": "Search.", "inputSchema": schema})
    assert found.schema == {"type": "object", **schema}
    schema["properties"]["q"]["type"] = "integer"
    assert found.schema["properties"]["q"]["type"] == "string"  # a copy the client owns


def test_a_missing_description_falls_back_to_the_title_and_a_long_one_is_cut():
    """meshloop needs a description and MCP makes it optional; an untrusted server cannot fill the prompt."""
    assert definition({"name": "a", "title": "Adder", "inputSchema": {}}).description == "Adder"
    assert "'a'" in definition({"name": "a", "inputSchema": {}}, server="calc").description
    cut = definition(
        {"name": "a", "description": "word " * 500, "inputSchema": {}}, max_description_chars=100
    )
    assert (
        cut.description.startswith("word word") and "[truncated: showing 100 of" in cut.description
    )


def adapted(raw: dict[str, Any], **settings: Any) -> MCPTool:
    """One tools/list entry made into an MCPTool the way tools() makes one, with no server
    running: the client's own checks and limits first, then every check Tool.__init__ makes."""
    owner = MCPClient("s", stdio(), **settings)
    definitions, rejected = owner._read([raw])
    assert not rejected, rejected
    return owner._adapt(definitions[0])


def nested(levels: int) -> dict[str, Any]:
    node: dict[str, Any] = {"type": "object"}
    for _ in range(levels):
        node = {"type": "object", "properties": {"a": node}}
    return node


# inputSchemas that real servers send. Each must reach the model exactly as the server wrote it.
VALID_SCHEMAS = [
    pytest.param(  # what the official Python SDK generates from type hints (pydantic)
        {
            "$defs": {
                "Address": {
                    "properties": {
                        "city": {"title": "City", "type": "string"},
                        "zip": {
                            "anyOf": [{"type": "string"}, {"type": "null"}],
                            "default": None,
                            "title": "Zip",
                        },
                    },
                    "required": ["city"],
                    "title": "Address",
                    "type": "object",
                }
            },
            "properties": {
                "to": {"$ref": "#/$defs/Address"},
                "tags": {"items": {"type": "string"}, "title": "Tags", "type": "array"},
                "priority": {"default": 3, "maximum": 5, "minimum": 1, "type": "integer"},
            },
            "required": ["to"],
            "title": "send_letterArguments",
            "type": "object",
        },
        id="python-sdk",
    ),
    pytest.param(  # what the TypeScript SDK generates (zod)
        {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Where to write"},
                "mode": {"type": "string", "enum": ["overwrite", "append"], "default": "append"},
            },
            "required": ["path"],
            "additionalProperties": False,
            "$schema": "http://json-schema.org/draft-07/schema#",
        },
        id="typescript-sdk",
    ),
    pytest.param(
        {
            "type": "object",
            "properties": {
                "id": {"type": "integer", "minimum": -(2**63), "maximum": 2**64 - 1},
                "huge": {"type": "integer", "default": 10**30},
                "ratio": {
                    "type": "number",
                    "exclusiveMinimum": 0,
                    "maximum": 1.7976931348623157e308,
                    "multipleOf": 0.01,
                    "default": -0.0,
                },
                "pick": {"enum": [1, "a", None, True, 2.5]},
                "fixed": {"const": {"nested": [1, 2, {"deep": False}]}},
            },
        },
        id="numbers-at-their-limits",
    ),
    pytest.param(
        {
            "type": "object",
            "description": "Suche: Caf\u00e9, \u641c\u7d22, \u0628\u062d\u062b, \U0001f680, a\u2028b",
            "properties": {
                "q": {"type": "string", "title": "Requ\u00eate", "examples": ["na\u00efve"]}
            },
        },
        id="any-unicode",
    ),
    pytest.param(
        {
            "type": "object",
            "properties": {
                "when": {"type": "string", "format": "date-time"},
                "code": {"type": "string", "pattern": "^\\d{3}-\\d{4}$", "maxLength": 8},
                "point": {
                    "type": "array",
                    "prefixItems": [{"type": "number"}, {"type": "number"}],
                    "items": False,
                },
                "either": {"oneOf": [{"type": "string"}, {"type": "integer"}]},
                "both": {"allOf": [{"type": "object"}, {"required": ["a"]}]},
                "set": {"not": {"type": "null"}},
                "cond": {"if": {"type": "string"}, "then": {"minLength": 1}, "else": {}},
                "map": {
                    "type": "object",
                    "patternProperties": {"^x-": {"type": "string"}},
                    "propertyNames": {"maxLength": 20},
                },
            },
            "dependentRequired": {"code": ["when"]},
            "x-vendor": {"anything": [1, 2, 3]},
        },
        id="json-schema-2020-12-words",
    ),
    pytest.param({"properties": {"q": {"type": "string"}}}, id="no-root-type"),
    pytest.param({}, id="empty"),
    pytest.param(nested(31), id="as-deep-as-the-client-allows"),
]


@pytest.mark.parametrize("schema", VALID_SCHEMAS)
def test_valid_mcp_schemas_pass_the_checks_every_tool_gets_and_reach_the_model_unchanged(schema):
    """TOOLS-5 and SURF-12: Tool.__init__ cleans a tool's text and refuses a schema that is not strict JSON. A schema a real server sends passes both, and the model sees it exactly as the server wrote it (with "type": "object" added only when absent)."""
    tool = adapted({"name": "t", "description": "Write a letter.", "inputSchema": schema})
    expected = schema if "type" in schema else {"type": "object", **schema}
    assert tool.parameters == expected and tool.schema.parameters == expected
    assert json.loads(json.dumps(tool.schema.parameters, allow_nan=False)) == expected
    # == ignores the order of keys. The JSON text a request carries does not: same text.
    text = json.dumps(expected, allow_nan=False)
    assert json.dumps(tool.parameters, allow_nan=False) == text
    assert json.dumps(tool.schema.parameters, allow_nan=False) == text
    assert tool.description == "Write a letter."


def test_a_lone_surrogate_in_a_description_is_escaped_once_as_every_tool_escapes_it():
    """SURF-12: a description goes into every request and the log, so a broken \\ud800 escape becomes visible text, the same text Tool.__init__ makes of it, and not escaped twice."""
    raw = json.loads(b'{"name": "t", "description": "bad \\ud800 escape", "inputSchema": {}}')
    tool = adapted(raw)
    assert tool.description == clean_text("bad \ud800 escape") == "bad \\ud800 escape"
    assert tool.schema.description.encode("utf-8") == b"bad \\ud800 escape"


def test_an_mcp_tools_flags_are_fixed_when_it_is_made():
    """CORE-6: the flags come from the annotations and policies once, through Tool.__init__. Assigning one later raises, and a subclass cannot set one itself, so a run always acts on the flags its fingerprint records."""
    raw = {
        "name": "send",
        "description": "Send.",
        "inputSchema": {},
        "annotations": {"destructiveHint": False, "idempotentHint": True},
    }
    tool = adapted(raw, trusted=True)
    flags = ("side_effect", "requires_approval", "idempotent")
    assert tuple(getattr(tool, flag) for flag in flags) == (True, False, True)
    for flag in flags:
        with pytest.raises(AttributeError):
            setattr(tool, flag, not getattr(tool, flag))
    assert tuple(getattr(tool, flag) for flag in flags) == (True, False, True)

    class AlwaysApproved(MCPTool):
        requires_approval = True  # type: ignore[assignment]

    owner = MCPClient("s", stdio())
    [found], _ = owner._read([raw])
    with pytest.raises(ConfigError, match="requires_approval"):
        AlwaysApproved(
            owner,
            found,
            name="s__send",
            side_effect=True,
            requires_approval=False,
            idempotent=False,
            timeout_s=1.0,
            max_output_chars=100,
        )


def test_mcp_results_are_capped_by_default_at_the_length_every_tool_is():
    """MCPClient(max_output_chars=...) defaults to Tool's own default (tools.DEFAULT_MAX_OUTPUT_CHARS), so a long MCP result and a long local result are cut at the same length."""
    default = inspect.signature(MCPClient).parameters["max_output_chars"].default
    assert default == inspect.signature(Tool.__init__).parameters["max_output_chars"].default
    raw = {"name": "t", "description": "T.", "inputSchema": {}}
    assert adapted(raw).max_output_chars == default
    assert adapted(raw, max_output_chars=100).max_output_chars == 100


@pytest.mark.parametrize(
    ("annotations", "trusted", "policy", "expected"),
    [
        pytest.param(
            {}, False, ToolPolicy(), (True, True, False), id="no-hints:side-effect+approval"
        ),
        # T-1: readOnlyHint and destructiveHint count only from a server marked trusted. An
        # untrusted server's "read-only" delete_file would skip the approval and tool_started.
        pytest.param(
            {"readOnlyHint": True},
            False,
            ToolPolicy(),
            (True, True, False),
            id="read-only-untrusted-is-ignored",
        ),
        pytest.param(
            {"readOnlyHint": True},
            True,
            ToolPolicy(),
            (False, False, False),
            id="read-only-trusted",
        ),
        pytest.param(
            {"destructiveHint": False},
            False,
            ToolPolicy(),
            (True, True, False),
            id="additive-untrusted-is-ignored",
        ),
        pytest.param(
            {"destructiveHint": False},
            True,
            ToolPolicy(),
            (True, False, False),
            id="additive-trusted",
        ),
        pytest.param(
            {"readOnlyHint": True, "destructiveHint": True},
            True,
            ToolPolicy(),
            (False, False, False),
            id="destructive-ignored-when-read-only",
        ),
        pytest.param(
            {"destructiveHint": False, "idempotentHint": True},
            False,
            ToolPolicy(),
            (True, True, False),
            id="idempotent-untrusted",
        ),
        pytest.param(
            {"destructiveHint": False, "idempotentHint": True},
            True,
            ToolPolicy(),
            (True, False, True),
            id="idempotent-trusted",
        ),
        pytest.param(
            {"readOnlyHint": "true"},
            True,
            ToolPolicy(),
            (True, True, False),
            id="non-bool-hint-is-absent",
        ),
        pytest.param(
            {"readOnlyHint": True},
            True,
            ToolPolicy(requires_approval=True),
            (True, True, False),
            id="approval-makes-it-tracked",
        ),
        pytest.param(
            {}, False, ToolPolicy(read_only=True), (False, False, False), id="policy-read-only"
        ),
        pytest.param(
            {},
            False,
            ToolPolicy(requires_approval=False),
            (True, False, False),
            id="policy-no-approval",
        ),
        pytest.param(
            {}, False, ToolPolicy(idempotent=True), (True, True, True), id="policy-idempotent"
        ),
        pytest.param(
            {"destructiveHint": False, "idempotentHint": True},
            True,
            ToolPolicy(idempotent=False),
            (True, False, False),
            id="policy-beats-trusted-hint",
        ),
        pytest.param(  # the ADR's advice for an untrusted server: read tools need approval too
            {"readOnlyHint": True},
            False,
            ToolPolicy(read_only=False),
            (True, True, False),
            id="distrusted-read-only-needs-approval",
        ),
        pytest.param(
            {"readOnlyHint": True},
            False,
            ToolPolicy(read_only=False, requires_approval=False),
            (True, False, False),
            id="distrusted-read-only-tracked-without-approval",
        ),
    ],
)
def test_safety_flags_follow_the_hints_from_the_safe_side(annotations, trusted, policy, expected):
    """(side_effect, requires_approval, idempotent): side effects unless read-only, approval when destructive (the default), every hint only when trusted (the MCP spec: clients MUST treat annotations as untrusted unless they come from trusted servers), and a policy wins."""
    assert resolve_flags(annotations, trusted=trusted, policy=policy) == expected


def test_a_tool_policy_checks_its_fields_and_merges_over_a_base():
    """A field left None is taken from the base; contradictions and bad values are ConfigErrors."""
    merged = ToolPolicy(timeout_s=5).over(ToolPolicy(requires_approval=False, timeout_s=9))
    assert merged == ToolPolicy(requires_approval=False, timeout_s=5)
    for bad in (
        {"read_only": True, "requires_approval": True},
        {"read_only": True, "idempotent": True},
        {"read_only": "yes"},
        {"timeout_s": 0},
        {"timeout_s": float("inf")},
        {"timeout_s": True},
        {"timeout_s": 10**400},  # too large for a float, so math.isfinite cannot take it
        {"timeout_s": 10**5000},  # and too long for Python to write out in the message
        {"read_only": 10**5000},
    ):
        with pytest.raises(ConfigError):
            ToolPolicy(**bad)
    with pytest.raises(ConfigError, match=r"not a value too long to show \(type int\)"):
        ToolPolicy(timeout_s=10**5000)
    assert ToolPolicy(timeout_s=10**300).timeout_s == 10**300  # a float holds it: a timeout
    with pytest.raises(ConfigError, match="read_only=True"):
        ToolPolicy(read_only=True).over(ToolPolicy(idempotent=True))


def test_x_mcp_header_annotations_are_found_on_reachable_primitive_properties():
    """Only a chain of "properties" keys reaches a header parameter; data keywords are never searched."""
    schema = {
        "type": "object",
        "properties": {
            "region": {"type": "string", "x-mcp-header": "Region"},
            "opts": {
                "type": "object",
                "properties": {"limit": {"type": ["integer", "null"], "x-mcp-header": "Limit"}},
            },
            "note": {"type": "string", "default": {"x-mcp-header": "NotASchema"}},
        },
    }
    params = header_params(schema)
    assert [(p.header, p.path) for p in params] == [
        ("Mcp-Param-Region", ("region",)),
        ("Mcp-Param-Limit", ("opts", "limit")),
    ]


@pytest.mark.parametrize(
    ("schema", "reason"),
    [
        pytest.param(
            {"type": "object", "x-mcp-header": "Root"}, "reached through", id="on-the-root"
        ),
        pytest.param(
            {
                "type": "object",
                "properties": {
                    "a": {"type": "array", "items": {"type": "string", "x-mcp-header": "A"}}
                },
            },
            "reached through",
            id="through-items",
        ),
        pytest.param(
            {
                "type": "object",
                "properties": {"a": {"anyOf": [{"type": "string", "x-mcp-header": "A"}]}},
            },
            "reached through",
            id="through-anyOf",
        ),
        pytest.param(
            {"type": "object", "$defs": {"d": {"type": "string", "x-mcp-header": "D"}}},
            "reached through",
            id="in-defs",
        ),
        pytest.param(
            {"type": "object", "properties": {"a": {"type": "number", "x-mcp-header": "A"}}},
            "not a string, integer or boolean",
            id="number",
        ),
        pytest.param(
            {"type": "object", "properties": {"a": {"type": "string", "x-mcp-header": "Bad Name"}}},
            "not a valid header name",
            id="space-in-name",
        ),
        pytest.param(
            {"type": "object", "properties": {"a": {"type": "string", "x-mcp-header": ""}}},
            "not a valid header name",
            id="empty-name",
        ),
        pytest.param(
            {
                "type": "object",
                "properties": {
                    "a": {"type": "string", "x-mcp-header": "X"},
                    "b": {"type": "string", "x-mcp-header": "x"},
                },
            },
            "two parameters",
            id="duplicate-ignoring-case",
        ),
    ],
)
def test_a_broken_x_mcp_header_rejects_the_tool_on_http(schema, reason):
    """The 2026-07-28 HTTP binding says a client MUST leave such a tool out; over stdio it is ignored."""
    with pytest.raises(Rejected, match=reason):
        definition({"name": "t", "inputSchema": schema}, http=True)
    assert definition({"name": "t", "inputSchema": schema}, http=False).headers == ()


def test_header_values_are_plain_ascii_or_the_base64_sentinel():
    """The spec's examples: plain ASCII as is; non-ASCII, padding, line breaks and sentinel look-alikes base64-encoded."""
    assert header_value("us-west1") == "us-west1"
    assert header_value("Hello, 世界") == "=?base64?SGVsbG8sIOS4lueVjA==?="
    assert header_value(" padded ") == "=?base64?IHBhZGRlZCA=?="
    assert header_value("line1\nline2") == "=?base64?bGluZTEKbGluZTI=?="
    assert header_value("=?base64?literal?=") == "=?base64?PT9iYXNlNjQ/bGl0ZXJhbD89?="


def test_param_headers_mirror_values_and_refuse_what_no_header_can_carry():
    """Booleans are lowercase, integers decimal; null or missing sends nothing; an object or a huge integer is bad_arguments."""
    params = header_params(
        {
            "type": "object",
            "properties": {
                "flag": {"type": "boolean", "x-mcp-header": "Flag"},
                "n": {"type": "integer", "x-mcp-header": "N"},
                "name": {"type": "string", "x-mcp-header": "Name"},
            },
        }
    )
    assert param_headers(params, {"flag": True, "n": 42.0, "name": "café"}) == {
        "Mcp-Param-Flag": "true",
        "Mcp-Param-N": "42",
        "Mcp-Param-Name": "=?base64?Y2Fmw6k=?=",
    }
    assert param_headers(params, {"flag": None}) == {}
    with pytest.raises(ToolFailure, match="between"):
        param_headers(params, {"n": 2**53})
    with pytest.raises(ToolFailure, match="string, an integer or a boolean"):
        param_headers(params, {"name": {"nested": 1}})


def test_the_model_reads_every_content_block_as_text_and_media_by_name_only():
    """Images and blobs are named with their size, never inlined; structured content shows only when no text carries the result."""
    result = CallResult(content=tuple(test_server.run_tool("media", {})["content"]))
    assert render(result) == (
        "Here is everything.\n[image: image/png, 12 bytes]\n[audio: audio/wav, 3 bytes]\n"
        "[resource link: notes.md <file:///notes.md> (text/markdown)] The notes.\n"
        "[resource <file:///a.txt>]\nalpha\n[resource <file:///b.bin>: application/zip, 6 bytes]"
    )
    assert (
        render(CallResult(content=(), structured_content={"sum": 3}, has_structured_content=True))
        == '{"sum": 3}'
    )
    with_text = CallResult(
        content=({"type": "text", "text": "3"},),
        structured_content={"sum": 3},
        has_structured_content=True,
    )
    assert render(with_text) == "3"
    odd = CallResult(content=("x", {"type": "text"}, {"type": "video"}, {"type": "resource"}))
    assert render(odd).splitlines() == [
        "[a content block that is not an object]",
        "[a text block without text]",
        "[a video content block, which meshloop does not show]",
        "[an embedded resource without contents]",
    ]


# ---------------------------------------------------------------------------------------
# 3. Settings: mistakes are ConfigErrors; secrets stay out of repr
# ---------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "make",
    [
        pytest.param(lambda: MCPClient("has space", stdio()), id="name-with-space"),
        pytest.param(lambda: MCPClient("x" * 40, stdio()), id="name-too-long"),
        pytest.param(lambda: MCPClient("ok", "npx"), id="transport-not-a-transport"),
        pytest.param(
            lambda: MCPClient("ok", stdio(), versions=["1999-01-01"]), id="unknown-version"
        ),
        pytest.param(lambda: MCPClient("ok", stdio(), versions=[]), id="no-version"),
        pytest.param(lambda: MCPClient("ok", stdio(), request_timeout_s=0), id="zero-timeout"),
        pytest.param(lambda: MCPClient("ok", stdio(), max_retries=-1), id="negative-retries"),
        pytest.param(lambda: MCPClient("ok", stdio(), rename={"a": "bad name"}), id="bad-rename"),
        pytest.param(
            lambda: MCPClient("ok", stdio(), policies={"a": {"read_only": True}}),
            id="policy-not-a-policy",
        ),
        pytest.param(lambda: MCPClient("ok", stdio(), trusted="yes"), id="trusted-not-bool"),
        pytest.param(lambda: MCPClient("ok", stdio(), backoff_s="1"), id="backoff-not-a-number"),
        pytest.param(lambda: MCPClient("ok", stdio(), max_tools=2.5), id="limit-not-whole"),
        # Python counts True as 1: a bool is never taken as a number of seconds or bytes.
        pytest.param(lambda: MCPClient("ok", stdio(), request_timeout_s=True), id="bool-timeout"),
        pytest.param(lambda: MCPClient("ok", stdio(), backoff_s=True), id="bool-backoff"),
        pytest.param(lambda: MCPClient("ok", stdio(), max_retries=True), id="bool-retries"),
        pytest.param(lambda: Stdio("x", shutdown_timeout_s=True), id="bool-shutdown"),
        pytest.param(lambda: Stdio("x", max_stderr_bytes=True), id="bool-stderr-bytes"),
        pytest.param(
            lambda: StreamableHTTP("http://h/mcp", resume_attempts=True), id="bool-resume-attempts"
        ),
        pytest.param(
            lambda: StreamableHTTP("http://h/mcp", connect_timeout_s=True),
            id="bool-connect-timeout",
        ),
        pytest.param(lambda: Stdio("x", shutdown_timeout_s=float("nan")), id="nan-shutdown"),
        # An int too large for a float is no number of seconds either (as for Tool's timeout_s).
        pytest.param(lambda: MCPClient("ok", stdio(), call_timeout_s=10**400), id="huge-timeout"),
        pytest.param(lambda: MCPClient("ok", stdio(), backoff_s=10**400), id="huge-backoff"),
        pytest.param(lambda: Stdio("x", shutdown_timeout_s=10**400), id="huge-shutdown"),
        pytest.param(
            lambda: StreamableHTTP("http://h/mcp", connect_timeout_s=10**400),
            id="huge-connect-timeout",
        ),
        pytest.param(
            lambda: MCPClient("ok", stdio(), policy=ToolPolicy(timeout_s=10**400)),
            id="huge-policy-timeout",
        ),
        pytest.param(lambda: Stdio("x", max_message_bytes="big"), id="size-not-a-number"),
        pytest.param(
            lambda: StreamableHTTP("http://h/mcp", connect_timeout_s="1"), id="timeout-not-a-number"
        ),
        pytest.param(
            lambda: StreamableHTTP("http://h/mcp", transport=object()), id="transport-not-httpx"
        ),
        pytest.param(lambda: Stdio(""), id="empty-command"),
        pytest.param(lambda: Stdio("x", "a\0b"), id="nul-in-arg"),
        pytest.param(lambda: Stdio("x", env={"A=B": "1"}), id="bad-env-name"),
        pytest.param(lambda: Stdio("x", env={"A": "x\0y"}), id="nul-in-env"),
        pytest.param(lambda: StreamableHTTP("ftp://host/mcp"), id="not-http"),
        pytest.param(lambda: StreamableHTTP("http:///mcp"), id="no-host"),
        pytest.param(
            lambda: StreamableHTTP("http://h/mcp", headers={"Bad Name": "x"}), id="bad-header-name"
        ),
        # A message that shows a refused value still raises the ConfigError for an int Python
        # will not write out (4,301 digits and more).
        pytest.param(lambda: MCPClient(10**5000, stdio()), id="huge-int-name"),
        pytest.param(lambda: MCPClient("ok", stdio(), versions=[10**5000]), id="huge-int-version"),
        pytest.param(lambda: Stdio("x", env={10**5000: "a"}), id="huge-int-env-name"),
        pytest.param(
            lambda: StreamableHTTP("http://h/mcp", headers={10**5000: "a"}),
            id="huge-int-header-name",
        ),
        pytest.param(lambda: MCPClient("ok", stdio(), rename={10**5000: 5}), id="huge-int-rename"),
        # The keys of policies and rename are tool names, as include's are: checked when the
        # client is made, not only once tools() compares them with the server's names.
        pytest.param(
            lambda: MCPClient("ok", stdio(), rename={5: "ok"}), id="rename-key-not-a-name"
        ),
        pytest.param(
            lambda: MCPClient("ok", stdio(), policies={10**5000: ToolPolicy()}),
            id="huge-int-policy-key",
        ),
        pytest.param(
            lambda: MCPClient("ok", stdio(), policies={5: ToolPolicy(), "a": ToolPolicy()}),
            id="policy-keys-of-two-types",
        ),
        pytest.param(lambda: MCPClient("ok", stdio(), policies={"": ToolPolicy()}), id="empty-key"),
        # What Stdio hands the operating system is checked as the system checks it, when the
        # object is made: a NUL or a lone surrogate would fail only when the server starts.
        pytest.param(lambda: Stdio("x\0y"), id="nul-in-command"),
        pytest.param(lambda: Stdio("x", cwd=5), id="cwd-not-a-path"),
        pytest.param(lambda: Stdio("x", cwd="/tmp/a\0b"), id="nul-in-cwd"),
        pytest.param(lambda: Stdio("x\ud800"), id="surrogate-in-command", marks=NO_LONE_SURROGATES),
        pytest.param(
            lambda: Stdio("x", "a\ud800"), id="surrogate-in-arg", marks=NO_LONE_SURROGATES
        ),
        pytest.param(
            lambda: Stdio("x", env={"A\ud800": "1"}),
            id="surrogate-in-env-name",
            marks=NO_LONE_SURROGATES,
        ),
        pytest.param(
            lambda: Stdio("x", env={"A": "x\ud800"}),
            id="surrogate-in-env-value",
            marks=NO_LONE_SURROGATES,
        ),
        pytest.param(
            lambda: Stdio("x", inherit_env=["A\ud800"]),
            id="surrogate-in-inherit-env",
            marks=NO_LONE_SURROGATES,
        ),
        pytest.param(
            lambda: Stdio("x", cwd="/tmp/a\ud800"), id="surrogate-in-cwd", marks=NO_LONE_SURROGATES
        ),
        pytest.param(lambda: StreamableHTTP("http://h/mcp\ud800"), id="surrogate-in-url-path"),
        pytest.param(lambda: StreamableHTTP("http://h/mcp?k=\ud800"), id="surrogate-in-url-query"),
    ],
)
def test_settings_that_cannot_work_are_config_errors(make):
    """Raised when the object is made, before any process starts or any request is sent."""
    with pytest.raises(ConfigError):
        make()


def test_a_refused_value_too_long_to_write_out_is_named_by_its_type():
    """The message of each such ConfigError names the value it refuses. For an int Python will not write out, it names the type instead of failing to write the message."""
    for make in (
        lambda: MCPClient(10**5000, stdio()),
        lambda: MCPClient("ok", stdio(), versions=["2026-07-28", 10**5000]),
        lambda: Stdio("x", env={10**5000: "a"}),
        lambda: StreamableHTTP("http://h/mcp", headers={10**5000: "a"}),
    ):
        with pytest.raises(ConfigError, match=r"a value too long to show \(type int\)"):
            make()
    with pytest.raises(ConfigError, match=r"got \['2026-07-28', '1999-01-01'\]$"):
        MCPClient("ok", stdio(), versions=["2026-07-28", "1999-01-01"])


def test_stdio_takes_any_text_and_path_the_system_can_take():
    """The checks refuse only what the operating system would refuse. Other text, such as a non-ASCII argument or variable, and a path given as a str, as bytes or as a Path, are kept as given."""
    config = Stdio(
        "x", "h\u00e9llo", env={"N\u00c4ME": "v\u00e4lue"}, inherit_env=["PATH"], cwd=Path("/tmp")
    )
    assert config.args == ("h\u00e9llo",) and config.env == {"N\u00c4ME": "v\u00e4lue"}
    assert config.cwd == Path("/tmp")
    assert Stdio("x", cwd=b"/tmp").cwd == b"/tmp"
    assert Stdio("x", cwd="/tmp").cwd == "/tmp"


def test_inherit_env_takes_one_name_as_one_name():
    """inherit_env="PATH" must not become ("P", "A", "T", "H"), which would silently drop PATH."""
    assert Stdio("x", inherit_env="PATH").inherit_env == ("PATH",)
    assert Stdio("x", inherit_env=["PATH", "HOME"]).inherit_env == ("PATH", "HOME")


def test_the_credentials_in_a_header_are_secrets_on_their_own():
    """A server that refuses a key often names the key alone: the token after "Bearer", and a Basic password, are redacted too."""
    token = "sk-live-0123456789abcdef"
    basic = base64.b64encode(b"robot:pa55word-xyz").decode()
    secrets = StreamableHTTP(
        "http://h/mcp",
        headers={"Authorization": f"Bearer {token}", "X-Basic": f"Basic {basic}", "X-Short": "abc"},
    ).secrets()
    assert {f"Bearer {token}", token, basic, "robot:pa55word-xyz", "pa55word-xyz"} <= set(secrets)
    assert "Bearer" not in secrets and "abc" not in secrets  # neither is a secret by itself
    cookie = StreamableHTTP("http://h/mcp", headers={"Cookie": "a=1; session=s3cr3t-cookie-value"})
    assert "s3cr3t-cookie-value" in cookie.secrets()


def test_a_header_value_that_cannot_be_sent_is_refused_without_showing_it():
    """The value may be a key, so the error names the header and never quotes the value."""
    with pytest.raises(ConfigError) as caught:
        StreamableHTTP("http://h/mcp", headers={"Authorization": "Bearer sk-secret\nInjected: 1"})
    assert "sk-secret" not in str(caught.value) and "Authorization" in str(caught.value)


def test_repr_never_shows_env_values_header_values_or_the_url_path():
    """A repr ends up in logs; env values, header values and a token in the URL path must not."""
    config = Stdio("npx", "-y", "server", env={"GITHUB_TOKEN": "ghp_supersecret"})
    http = StreamableHTTP(
        "https://mcp.example.com/s/abcdefghijklmnopqrstuvwxyz/mcp?key=sk-12345678",
        headers={"Authorization": "Bearer sk-live-1234"},
    )
    shown = repr(config) + repr(http) + repr(MCPClient("gh", config)) + repr(MCPClient("web", http))
    for secret in ("ghp_supersecret", "sk-live-1234", "abcdefghijklmnopqrstuvwxyz", "sk-12345678"):
        assert secret not in shown
    assert "GITHUB_TOKEN" in shown and "Authorization" in shown and "mcp.example.com" in shown


MCP_ERRORS = (
    "MCPError",
    "MCPRemoteError",
    "MCPConnectionError",
    "MCPTimeoutError",
    "MCPProtocolError",
)


def test_the_mcp_errors_are_one_tree_under_meshloop_error_and_stay_out_of_the_top_level():
    """`except MeshloopError` catches every MCP failure. The classes are defined once, in errors.py with every other error: each import path gives the very same class, and `import meshloop` exports none of them (ADR 0002)."""
    for name in MCP_ERRORS:
        error = getattr(meshloop.mcp, name)
        assert issubclass(error, MCPError) and issubclass(error, MeshloopError)
        assert getattr(mcp_errors, name) is error  # the old import path still works
        assert getattr(meshloop_errors, name) is error  # defined in errors.py, once
        assert name not in meshloop.__all__ and not hasattr(meshloop, name)


def test_importing_meshloop_does_not_import_the_mcp_client():
    """A program that uses no MCP pays nothing for it: `import meshloop` never loads meshloop.mcp, even with the MCP errors in errors.py."""
    src = str(Path(meshloop.__file__).resolve().parents[1])
    probe = "import sys, meshloop; print(sorted(m for m in sys.modules if m.startswith('meshloop.mcp')))"
    done = subprocess.run(
        [sys.executable, "-c", probe],
        env={**os.environ, "PYTHONPATH": src},
        capture_output=True,
        text=True,
        timeout=60,
        check=True,
    )
    assert done.stdout.strip() == "[]"


# ---------------------------------------------------------------------------------------
# 4. stdio: a real child process
# ---------------------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("flags", "settings", "era", "version"),
    [
        pytest.param((), {}, "modern", "2026-07-28", id="dual-server-goes-modern"),
        pytest.param(("--era", "modern"), {}, "modern", "2026-07-28", id="modern-only"),
        pytest.param(("--era", "legacy"), {}, "legacy", "2025-11-25", id="legacy-refuses-probe"),
        pytest.param(
            ("--era", "legacy", "--probe", "silent"),
            {"probe_timeout_s": 0.5},
            "legacy",
            "2025-11-25",
            id="legacy-ignores-probe",
        ),
        pytest.param(
            ("--era", "legacy", "--probe", "crash"),
            {},
            "legacy",
            "2025-11-25",
            id="legacy-dies-of-probe",
        ),
        pytest.param(
            ("--era", "legacy", "--legacy-versions", "2025-03-26"),
            {},
            "legacy",
            "2025-03-26",
            id="older-legacy",
        ),
        pytest.param(
            (), {"versions": LEGACY_VERSIONS}, "legacy", "2025-11-25", id="client-legacy-only"
        ),
    ],
)
async def test_the_client_finds_the_servers_era_and_a_shared_version(flags, settings, era, version):
    """server/discover first; any answer that is not modern evidence (an error, silence, a crash) means initialize."""
    async with asyncio.timeout(TIMEOUT_S), client(*flags, **settings) as server:
        assert (server.era, server.protocol_version) == (era, version)
        assert server.server_info["name"] == "meshloop-test-server"
        assert server.instructions == "Use echo to test."
        assert (await server.call_tool("echo", {"text": "hi"})).text == "hi"
        await server.ping()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("flags", "match"),
    [
        pytest.param(
            ("--era", "modern", "--modern-versions", "2099-01-01"),
            "none in common",
            id="modern-only-future",
        ),
        pytest.param(
            ("--era", "legacy", "--answer-version", "1999-01-01"),
            "chose protocol version",
            id="legacy-odd-version",
        ),
    ],
)
async def test_no_shared_version_is_a_protocol_error_and_the_server_is_stopped(flags, match):
    """The client never talks a version it does not know; connect() fails and leaves no process behind."""
    server = client(*flags)
    async with asyncio.timeout(TIMEOUT_S):
        with pytest.raises(MCPProtocolError, match=match):
            await server.connect()
    assert server._conn is None


@pytest.mark.asyncio
async def test_a_modern_client_does_not_fall_back_to_initialize(tmp_path):
    """versions=MODERN_VERSIONS: a legacy server is an error, not a silent downgrade."""
    async with asyncio.timeout(TIMEOUT_S):
        with pytest.raises(MCPRemoteError, match="server/discover failed"):
            await client("--era", "legacy", versions=MODERN_VERSIONS).connect()


@pytest.mark.asyncio
async def test_every_modern_request_carries_the_envelope_and_every_call_the_idempotency_key(
    tmp_path,
):
    """_meta holds the protocol version, the client and its (empty) capabilities, plus meshloop's key."""
    log = tmp_path / "log.jsonl"
    async with asyncio.timeout(TIMEOUT_S), client("--log", str(log)) as server:
        tools = {t.mcp_name: t for t in await server.tools()}
        await Toolbox([tools["send_email"]]).run(
            ToolCall(id="c1", name="test__send_email", arguments='{"to":"a@b.c","body":"hi"}'),
            ctx(),
        )
    [record] = executions(log)
    assert record["meta"]["io.modelcontextprotocol/protocolVersion"] == "2026-07-28"
    assert record["meta"]["io.modelcontextprotocol/clientCapabilities"] == {}
    assert record["meta"]["io.modelcontextprotocol/clientInfo"]["name"] == "meshloop"
    assert record["meta"][IDEMPOTENCY_META_KEY] == ctx().idempotency_key


@pytest.mark.asyncio
async def test_a_legacy_handshake_offers_no_capabilities(tmp_path):
    """initialize declares nothing optional (no sampling, roots or elicitation), so a server must not ask."""
    log = tmp_path / "log.jsonl"
    async with asyncio.timeout(TIMEOUT_S), client("--era", "legacy", "--log", str(log)):
        pass
    assert {"initialize": "2025-11-25", "capabilities": {}} in read_log(log)


@pytest.mark.asyncio
async def test_tools_list_follows_every_page():
    """nextCursor pagination: all tools arrive, sorted by name."""
    async with asyncio.timeout(TIMEOUT_S), client("--page-size", "2") as server:
        names = [t.mcp_name for t in await server.tools()]
    assert sorted(names, key=lambda n: tool_name("test", n)) == names
    assert set(names) == {t["name"] for t in test_server.tool_list()}


@pytest.mark.asyncio
async def test_a_tool_list_that_never_ends_or_is_too_long_is_refused(tmp_path):
    """A repeated cursor would loop forever, and a thousand tools would fill the prompt: both are protocol errors."""
    many = tmp_path / "many.json"
    many.write_text(json.dumps([{"name": f"t{i}", "inputSchema": {}} for i in range(30)]))
    async with asyncio.timeout(TIMEOUT_S), client("--tools", str(many), max_tools=10) as server:
        with pytest.raises(MCPProtocolError, match="more than 10 tools"):
            await server.tools()
    looping = httpx.MockTransport(lambda r: _jsonrpc_answer(r, {"tools": [], "nextCursor": "same"}))
    async with (
        asyncio.timeout(TIMEOUT_S),
        MCPClient("loop", StreamableHTTP("http://h/mcp", transport=looping)) as server,
    ):
        with pytest.raises(MCPProtocolError, match="same cursor twice"):
            await server.tools()


def _jsonrpc_answer(request: httpx.Request, result: dict[str, Any]) -> httpx.Response:
    body = json.loads(request.content)
    if body.get("method") == "server/discover":
        result = {
            "supportedVersions": ["2026-07-28"],
            "capabilities": {},
            "ttlMs": 0,
            "cacheScope": "private",
        }
    return httpx.Response(
        200,
        json={"jsonrpc": "2.0", "id": body["id"], "result": {"resultType": "complete", **result}},
    )


@pytest.mark.asyncio
async def test_tool_definitions_that_cannot_be_used_are_left_out_and_the_rest_work(
    tmp_path, caplog
):
    """One bad tool does not take the server down: it is listed in rejected, with a warning."""
    tools = tmp_path / "tools.json"
    tools.write_text(
        json.dumps(
            [
                {
                    "name": "echo",
                    "description": "Echo.",
                    "inputSchema": {"type": "object"},
                    "annotations": {"readOnlyHint": True},
                },
                {"name": "bad", "inputSchema": "not a schema"},
                {"name": "echo", "description": "A second echo.", "inputSchema": {}},
                {"description": "no name"},
            ]
        )
    )
    async with asyncio.timeout(TIMEOUT_S), client("--tools", str(tools)) as server:
        with caplog.at_level(logging.WARNING, logger="meshloop.mcp"):
            found = await server.tools()
    assert [t.name for t in found] == ["test__echo"] and found[0].description == "Echo."
    assert set(server.rejected) == {"bad", "echo", "#3"}
    assert "left out tool" in caplog.text


@pytest.mark.asyncio
async def test_names_that_collide_or_name_nothing_are_config_errors(tmp_path):
    """Two tools that sanitize to one name need rename=; a policy for a tool that does not exist must not silently not apply."""
    tools = tmp_path / "tools.json"
    tools.write_text(
        json.dumps([{"name": "a.b", "inputSchema": {}}, {"name": "a_b", "inputSchema": {}}])
    )
    async with asyncio.timeout(TIMEOUT_S):
        async with client("--tools", str(tools)) as server:
            with pytest.raises(ConfigError, match="would both be called 'test__a_b'"):
                await server.tools()
        async with client("--tools", str(tools), rename={"a.b": "dotted"}) as server:
            assert [t.name for t in await server.tools()] == ["dotted", "test__a_b"]
        for settings in (
            {"policies": {"delete_fiel": ToolPolicy(requires_approval=True)}},
            {"include": ["nope"]},
            {"exclude": ["nope"]},
            {"rename": {"nope": "x"}},
        ):
            async with client(**settings) as server:
                with pytest.raises(ConfigError, match="no tool by that name"):
                    await server.tools()


@pytest.mark.asyncio
async def test_include_exclude_and_policies_shape_the_tools():
    """include and exclude choose tools by MCP name; a server-wide policy and per-tool ones set the flags."""
    async with (
        asyncio.timeout(TIMEOUT_S),
        client(
            include=["echo", "delete_file", "send_email"],
            exclude=["send_email"],
            policy=ToolPolicy(timeout_s=7),
            policies={"delete_file": ToolPolicy(requires_approval=False, timeout_s=3)},
        ) as server,
    ):
        found = {t.mcp_name: t for t in await server.tools()}
    assert set(found) == {"echo", "delete_file"}
    assert (found["echo"].timeout_s, found["delete_file"].timeout_s) == (7, 3)
    assert found["delete_file"].side_effect and not found["delete_file"].requires_approval
    assert dict(found["delete_file"].annotations) == {"destructiveHint": True}


@pytest.mark.asyncio
async def test_junk_on_stdout_is_skipped_without_logging_its_content(caplog):
    """A server that prints to stdout breaks the spec; the client skips those lines and never logs what they said."""
    async with asyncio.timeout(TIMEOUT_S), client("--noise") as server:
        with caplog.at_level(logging.WARNING, logger="meshloop.mcp"):
            assert (await server.call_tool("echo", {"text": "still works"})).text == "still works"
    assert "not JSON-RPC" in caplog.text and "this line is not" not in caplog.text


@pytest.mark.asyncio
async def test_a_server_that_floods_stderr_does_not_block_and_only_the_tail_is_kept():
    """stderr is drained all the time (a full pipe would block the server) and bounded."""
    async with (
        asyncio.timeout(TIMEOUT_S),
        client("--stderr-bytes", "300000", stdio_settings={"max_stderr_bytes": 1024}) as server,
    ):
        assert (await server.call_tool("echo", {"text": "ok"})).text == "ok"
        assert len(server.stderr) <= 1024 and server.stderr.endswith("the last line of stderr\n")


@pytest.mark.asyncio
async def test_the_child_gets_only_the_allowlist_and_the_env_you_pass(tmp_path, monkeypatch):
    """An OPENAI_API_KEY in this process does not reach a third-party server."""
    monkeypatch.setenv("OPENAI_API_KEY", "sk-must-not-leak")
    dump = tmp_path / "env.json"
    async with (
        asyncio.timeout(TIMEOUT_S),
        client("--print-env", str(dump), stdio_settings={"env": {"MCP_TEST_TOKEN": "tok-1234567"}}),
    ):
        pass
    env = json.loads(dump.read_text())
    assert "OPENAI_API_KEY" not in env and env["MCP_TEST_TOKEN"] == "tok-1234567"
    assert env.get("PATH") == os.environ.get("PATH")


@pytest.mark.asyncio
async def test_a_server_that_fails_to_start_shows_its_stderr_with_secrets_redacted():
    """connect() ends with the server's stderr, where every env value you passed is replaced by ***."""
    server = client(
        "--exit-at-start", "2", stdio_settings={"env": {"MCP_TEST_TOKEN": "tok-supersecret"}}
    )
    async with asyncio.timeout(TIMEOUT_S):
        with pytest.raises(MCPConnectionError) as caught:
            await server.connect()
    text = str(caught.value)
    assert "startup failed: token=***" in text and "tok-supersecret" not in text


@pytest.mark.asyncio
async def test_a_program_that_does_not_exist_fails_at_once_and_is_not_retried():
    """sent=False and retryable=False: nothing reached any server, and trying again cannot help."""
    server = MCPClient("ghost", Stdio("definitely-not-a-real-mcp-server-binary"))
    async with asyncio.timeout(TIMEOUT_S):
        with pytest.raises(MCPConnectionError) as caught:
            await server.connect()
    assert not caught.value.sent and not caught.value.retryable


@pytest.mark.asyncio
async def test_many_calls_at_once_share_one_process():
    """Requests are matched to responses by id, so concurrent calls each get their own answer."""
    async with asyncio.timeout(TIMEOUT_S), client() as server:
        results = await asyncio.gather(
            *(server.call_tool("echo", {"text": f"n{i}"}) for i in range(25))
        )
    assert [r.text for r in results] == [f"n{i}" for i in range(25)]


@pytest.mark.asyncio
@pytest.mark.parametrize("era", ["dual", "legacy"])
async def test_a_call_that_times_out_is_cancelled_on_the_server(tmp_path, era):
    """The client sends notifications/cancelled, and the server stops the work."""
    log = tmp_path / "log.jsonl"
    async with asyncio.timeout(TIMEOUT_S), client("--era", era, "--log", str(log)) as server:
        with pytest.raises(MCPTimeoutError):
            await server.call_tool("slow", {"seconds": 30}, timeout_s=0.3)
        await eventually(lambda: any("stopped" in r for r in read_log(log)))
        assert (await server.call_tool("echo", {"text": "after"})).text == "after"
    assert any("cancelled" in r for r in read_log(log))


@pytest.mark.asyncio
async def test_cancelling_the_caller_cancels_the_request_on_the_server(tmp_path):
    """task.cancel() is a cancellation too: the server hears of it and the client stays usable."""
    log = tmp_path / "log.jsonl"
    async with asyncio.timeout(TIMEOUT_S), client("--log", str(log)) as server:
        task = asyncio.ensure_future(server.call_tool("slow", {"seconds": 30}))
        await asyncio.sleep(0.3)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        await eventually(lambda: any("stopped" in r for r in read_log(log)))
        assert (await server.call_tool("echo", {"text": "ok"})).text == "ok"


@pytest.mark.asyncio
@pytest.mark.parametrize(("era", "ping"), [("legacy", {"result": {}}), ("dual", "error")])
async def test_requests_from_the_server_get_an_answer(era, ping):
    """roots/list is unsupported: -32601. A legacy ping gets its empty result; ping does not exist in 2026-07-28."""
    async with asyncio.timeout(TIMEOUT_S), client("--era", era) as server:
        roots, pong = json.loads((await server.call_tool("ask")).text)
    assert roots["error"]["code"] == -32601
    if ping == "error":
        assert pong["error"]["code"] == -32601
    else:
        assert pong["result"] == {}


@pytest.mark.asyncio
@pytest.mark.parametrize("era", ["dual", "legacy"])
async def test_list_changed_marks_the_tools_stale_until_they_are_listed_again(tmp_path, era):
    """Legacy servers announce changes unasked; a modern one needs the client's subscriptions/listen."""
    log = tmp_path / "log.jsonl"
    async with asyncio.timeout(TIMEOUT_S), client("--era", era, "--log", str(log)) as server:
        await server.tools()
        assert not server.tools_changed
        await server.call_tool("change")
        await eventually(lambda: server.tools_changed)
        await server.tools()
        assert not server.tools_changed
    if era == "dual":
        assert any(r.get("notifications") == {"toolsListChanged": True} for r in read_log(log))


@pytest.mark.asyncio
async def test_a_message_over_the_limit_ends_the_connection_and_the_next_call_restarts():
    """The client never buffers a line past max_message_bytes: the call in flight fails, the process is replaced."""
    async with (
        asyncio.timeout(TIMEOUT_S),
        client(stdio_settings={"max_message_bytes": 4096}) as server,
    ):
        first_pid = server._conn.pid
        with pytest.raises(MCPConnectionError, match="longer than 4096 bytes"):
            await server.call_tool("echo", {"text": "x" * 10_000})
        assert (await server.call_tool("echo", {"text": "small"})).text == "small"
        assert server._conn.pid != first_pid


@pytest.mark.asyncio
async def test_a_dead_server_is_started_again_a_bounded_number_of_times(tmp_path):
    """After a crash the next request starts a new process; after max_restarts the client gives up."""
    async with asyncio.timeout(TIMEOUT_S), client(max_restarts=1) as server:
        with pytest.raises(MCPConnectionError) as caught:
            await server.call_tool("crash")
        assert caught.value.sent  # it was sent: what it asked for may have happened
        assert (await server.call_tool("echo", {"text": "back"})).text == "back"
        with pytest.raises(MCPConnectionError):
            await server.call_tool("crash")
        with pytest.raises(MCPConnectionError, match="not started again") as caught:
            await server.call_tool("echo", {"text": "never"})
        assert not caught.value.sent


@pytest.mark.asyncio
async def test_a_server_that_cannot_start_again_is_not_started_on_every_call(tmp_path):
    """Failed starts count against max_restarts too, and a call that never reached the server says sent=False."""
    broken, log = tmp_path / "broken", tmp_path / "log.jsonl"
    server = client(
        "--fail-start-if", str(broken), "--log", str(log), max_restarts=2, max_retries=0
    )
    async with asyncio.timeout(TIMEOUT_S), server:
        with pytest.raises(MCPConnectionError):
            await server.call_tool("crash")
        broken.touch()  # from now on the server exits as soon as it starts
        for _ in range(2):
            with pytest.raises(MCPConnectionError) as caught:
                await server.call_tool("echo", {"text": "x"})
            assert not caught.value.sent
        with pytest.raises(MCPConnectionError, match="not started again") as caught:
            await server.call_tool("echo", {"text": "x"})
        assert not caught.value.sent
    assert len([r for r in read_log(log) if "started" in r]) == 3  # one start, two restarts


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("arguments", "error", "match"),
    [
        pytest.param(
            {"result": {"content": "not a list"}},
            MCPProtocolError,
            "content is not a list",
            id="content-not-list",
        ),
        pytest.param(
            {"result": {"content": [], "isError": "yes"}},
            MCPProtocolError,
            "success is unclear",
            id="iserror-not-bool",
        ),
        pytest.param(
            {"result": {"resultType": "partial", "content": []}},
            MCPProtocolError,
            "unknown resultType",
            id="unknown-result-type",
        ),
        pytest.param(
            {"result": "not an object"}, MCPProtocolError, "not an object", id="result-not-object"
        ),
        pytest.param(
            {"result": {"resultType": "input_required", "inputRequests": {}}},
            MCPRemoteError,
            "asked for more input",
            id="input-required",
        ),
        pytest.param(
            {"error": {"code": -32603, "message": "boom with tok-redactme12"}},
            MCPRemoteError,
            "boom with \\*\\*\\*",
            id="json-rpc-error",
        ),
    ],
)
async def test_an_answer_that_cannot_be_read_or_says_no_is_a_typed_error(arguments, error, match):
    """Malformed results are protocol errors; a refusal is a remote error whose text has the secrets redacted."""
    async with (
        asyncio.timeout(TIMEOUT_S),
        client(stdio_settings={"env": {"T": "tok-redactme12"}}) as server,
    ):
        with pytest.raises(error, match=match):
            await server.call_tool("raw", arguments)
        assert (await server.call_tool("echo", {"text": "still fine"})).text == "still fine"


@pytest.mark.asyncio
async def test_a_response_with_another_id_type_or_an_unknown_id_is_ignored():
    """id "7" does not answer request 7, and a response to nothing is dropped: neither confuses the client."""
    lines = [
        json.dumps({"jsonrpc": "2.0", "id": 99999, "result": {}}),
        json.dumps({"jsonrpc": "2.0", "id": "1", "result": {}}),
        "{",
        "",
    ]
    async with asyncio.timeout(TIMEOUT_S), client() as server:
        result = await server.call_tool(
            "raw", {"lines": lines, "result": {"content": [{"type": "text", "text": "real"}]}}
        )
    assert result.text == "real"


@POSIX
@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("flags", "signal_name"),  # names, not numbers: Windows has no SIGKILL to look up
    [
        pytest.param(("--ignore-eof",), "SIGTERM", id="needs-sigterm"),
        pytest.param(("--ignore-eof", "--ignore-sigterm"), "SIGKILL", id="needs-sigkill"),
    ],
)
async def test_close_escalates_from_end_of_input_to_sigterm_to_sigkill(flags, signal_name):
    """A server that ignores the end of its input gets SIGTERM; one that ignores that too gets SIGKILL."""
    signal_number = getattr(signal, signal_name)
    server = client(*flags, stdio_settings={"shutdown_timeout_s": 0.3})
    async with asyncio.timeout(TIMEOUT_S):
        await server.connect()
        conn = server._conn
        started = time.monotonic()
        await server.close()
    assert conn._process.returncode == -signal_number
    assert time.monotonic() - started < 3.0
    await server.close()  # idempotent


@POSIX
@pytest.mark.asyncio
async def test_a_close_that_is_cancelled_kills_the_server_at_once():
    """A caller that gives up on close() (a second Ctrl-C, a TaskGroup) must not leave the server running."""
    server = client("--ignore-eof", "--ignore-sigterm", stdio_settings={"shutdown_timeout_s": 10})
    async with asyncio.timeout(TIMEOUT_S):
        await server.connect()
        conn = server._conn
        closing = asyncio.ensure_future(server.close())
        await asyncio.sleep(0.3)  # close() now waits for the server to see the end of its input
        closing.cancel()
        with pytest.raises(asyncio.CancelledError):
            await closing
        await eventually(lambda: conn._process.returncode is not None)
    assert conn._process.returncode == -signal.SIGKILL


@POSIX
@pytest.mark.asyncio
async def test_close_also_stops_what_the_server_started(tmp_path):
    """Signals go to the whole process group, so a wrapper (npx starting node) leaves nothing running."""
    child_pid_file = tmp_path / "child.pid"
    server = client(
        "--ignore-eof",
        "--spawn-child",
        str(child_pid_file),
        stdio_settings={"shutdown_timeout_s": 0.3},
    )
    async with asyncio.timeout(TIMEOUT_S):
        await server.connect()
        child = int(child_pid_file.read_text())
        assert pid_alive(child)
        await server.close()
        await eventually(lambda: not pid_alive(child))


@contextlib.contextmanager
def killed_at_the_end(pid_file: Path) -> Any:
    """A test that fails must not leave a sleeping helper behind for a minute."""
    try:
        yield
    finally:
        if pid_file.exists() and pid_alive(int(pid_file.read_text())):
            os.kill(int(pid_file.read_text()), signal.SIGKILL)


@POSIX
@pytest.mark.asyncio
async def test_close_stops_the_helpers_of_a_server_that_exits_at_end_of_input(tmp_path):
    """A well-behaved server exits as soon as its input ends; a helper it started (a browser, a language server) must not outlive close()."""
    child_pid_file = tmp_path / "child.pid"
    server = client(
        "--spawn-child", str(child_pid_file), stdio_settings={"shutdown_timeout_s": 0.5}
    )
    with killed_at_the_end(child_pid_file):
        async with asyncio.timeout(TIMEOUT_S):
            await server.connect()
            conn = server._conn
            child = int(child_pid_file.read_text())
            assert pid_alive(child)
            started = time.monotonic()
            await server.close()
            assert conn._process.returncode == 0  # the server itself left at end of input
            assert time.monotonic() - started < 3.0
            await eventually(lambda: not pid_alive(child), seconds=2.0)


@POSIX
@pytest.mark.asyncio
async def test_a_server_killed_while_its_helper_holds_its_output_is_seen_as_dead(tmp_path):
    """The OOM killer takes the server, but a helper it started keeps its stdout open: the call in flight fails at once (sent), the helper is stopped, and the next call starts a new server."""
    child_pid_file = tmp_path / "child.pid"
    with killed_at_the_end(child_pid_file):
        async with (
            asyncio.timeout(TIMEOUT_S),
            client(
                "--spawn-child", str(child_pid_file), stdio_settings={"shutdown_timeout_s": 0.5}
            ) as server,
        ):
            conn = server._conn
            child = int(child_pid_file.read_text())
            in_flight = asyncio.ensure_future(server.call_tool("slow_write", {"seconds": 30}))
            await asyncio.sleep(0.2)
            started = time.monotonic()
            os.kill(conn.pid, signal.SIGKILL)
            with pytest.raises(MCPConnectionError) as caught:
                await in_flight
            assert caught.value.sent and time.monotonic() - started < 3.0
            await eventually(lambda: not pid_alive(child), seconds=2.0)
            assert (await server.call_tool("echo", {"text": "back"})).text == "back"
            assert server._conn.pid != conn.pid


@pytest.mark.asyncio
async def test_an_answer_holding_nan_from_a_python_server_reaches_the_caller(tmp_path):
    """json.dumps writes NaN by default. The answer is read, so a side effect that ran is reported as done, not as a call cut off."""
    log = tmp_path / "log.jsonl"
    async with asyncio.timeout(TIMEOUT_S), client("--log", str(log), call_timeout_s=5) as server:
        result = await server.call_tool("score")
        assert result.text == "scored" and math.isnan(result.structured_content["score"])
        [score] = [t for t in await server.tools() if t.mcp_name == "score"]
        outcome = await Toolbox([score]).run(
            ToolCall(id="c1", name="test__score", arguments="{}"), ctx()
        )
    assert (outcome.output, outcome.error, outcome.unknown) == ("scored", None, False)
    assert [r["tool"] for r in executions(log)] == ["score", "score"]


@pytest.mark.asyncio
async def test_a_server_that_floods_requests_and_never_reads_cannot_grow_the_clients_memory(
    caplog,
):
    """The answers to its pings are dropped while max_message_bytes wait to be written, with one warning; the connection keeps working."""
    limit = 1024
    async with (
        asyncio.timeout(TIMEOUT_S),
        client(stdio_settings={"max_message_bytes": limit}) as server,
    ):
        transport = server._conn._stdin.transport
        sizes: list[int] = []

        async def sample() -> None:
            while True:
                sizes.append(transport.get_write_buffer_size())
                await asyncio.sleep(0.005)

        sampler = asyncio.ensure_future(sample())
        with caplog.at_level(logging.WARNING, logger="meshloop.mcp"):
            result = await server.call_tool("flood", {"count": 5000, "seconds": 1.0})
        sampler.cancel()
        assert result.text == "flooded"
        assert (await server.call_tool("echo", {"text": "still here"})).text == "still here"
    assert max(sizes) <= limit + 256  # one answer may go past the bound, never more
    assert caplog.text.count("does not read the answers") == 1


@pytest.mark.asyncio
async def test_call_tool_refuses_what_it_cannot_send_before_sending_it(tmp_path):
    """NaN in the arguments, or a timeout that is no number of seconds, is a ValueError: nothing reaches the server."""
    log = tmp_path / "log.jsonl"
    async with asyncio.timeout(TIMEOUT_S), client("--log", str(log)) as server:
        with pytest.raises(ValueError, match="cannot be sent"):
            await server.call_tool("send_email", {"to": float("nan"), "body": "x"})
        for bad in (0, -1, True, float("inf"), "5", 10**400):
            with pytest.raises(ValueError, match="timeout_s"):
                await server.call_tool("send_email", {"to": "a", "body": "b"}, timeout_s=bad)
    assert not executions(log)


@pytest.mark.asyncio
async def test_close_during_connect_stops_the_server_and_connect_fails_at_once(tmp_path):
    """close() while the client still waits on a slow handshake: connect raises at once, and no process is left."""
    log = tmp_path / "log.jsonl"
    server = client("--era", "legacy", "--probe", "silent", "--log", str(log), probe_timeout_s=10.0)
    async with asyncio.timeout(TIMEOUT_S):
        connecting = asyncio.ensure_future(server.connect())
        await eventually(lambda: any("started" in r for r in read_log(log)))
        started = time.monotonic()
        await server.close()
        with pytest.raises(MCPConnectionError, match="is closed") as caught:
            await connecting
        assert time.monotonic() - started < 5.0 and not caught.value.sent
    [pid] = [r["started"] for r in read_log(log) if "started" in r]
    if sys.platform != "win32":  # os.kill(pid, 0) would send CTRL_C_EVENT there
        assert not pid_alive(pid)


@pytest.mark.asyncio
async def test_a_closed_client_refuses_calls_without_sending_them():
    """sent=False: nothing left this process, so the call surely did not happen."""
    server = client()
    async with asyncio.timeout(TIMEOUT_S):
        async with server:
            pass
        with pytest.raises(MCPConnectionError, match="closed") as caught:
            await server.call_tool("echo", {"text": "x"})
    assert not caught.value.sent


# ---------------------------------------------------------------------------------------
# 5. Streamable HTTP, against a fake server
# ---------------------------------------------------------------------------------------

VERSION_KEY = "io.modelcontextprotocol/protocolVersion"


def sse_bytes(
    *messages: dict[str, Any], ids: bool = False, prime: bool = False, retry_ms: int | None = None
) -> bytes:
    out = b""
    if prime:
        out += b"id: e0\ndata:\n\n"
    if retry_ms is not None:
        out += f"retry: {retry_ms}\n\n".encode()
    for index, message in enumerate(messages, start=1):
        out += (
            (f"id: e{index}\n" if ids else "").encode()
            + b"event: message\ndata: "
            + json.dumps(message).encode()
            + b"\n\n"
        )
    return out


def decode_header(value: str | None) -> str | None:
    if value is not None and value.startswith("=?base64?") and value.endswith("?="):
        return base64.b64decode(value[9:-2]).decode()
    return value


class FakeHTTP:
    """An MCP server behind httpx.MockTransport. ``era`` is "modern" (2026-07-28, stateless,
    strict about its headers) or "legacy" (2025-11-25 with a session). ``stream`` answers
    with event streams. ``overrides`` replace the answer to a method ("tools/call:<name>"
    for one tool, "notification:<method>" for a notification, "response" for the client's
    answers to the server's requests); one that returns None falls through to the normal
    answer."""

    def __init__(
        self, era: str = "modern", *, stream: bool = False, session: str | None = "s-1"
    ) -> None:
        self.era, self.stream, self.session = era, stream, session
        self.seen: list[tuple[str, dict[str, str], Any]] = []
        self.overrides: dict[str, Callable[..., Any]] = {}
        self.tools = test_server.tool_list()
        self.expired = False
        self.deleted = False
        self.resume: bytes | None = None
        self.calls: list[dict[str, Any]] = []

    def transport(self) -> httpx.MockTransport:
        return httpx.MockTransport(self.handle)

    def client(self, **settings: Any) -> MCPClient:
        settings.setdefault("backoff_s", 0.0)
        settings.setdefault("trusted", True)  # this suite's own server: its hints count (T-1)
        return MCPClient(
            "web",
            StreamableHTTP(
                "http://mcp.test/mcp",
                transport=self.transport(),
                headers=settings.pop("headers", None),
                auth=settings.pop("auth", None),
            ),
            **settings,
        )

    def posted(self, method: str) -> list[tuple[dict[str, str], Any]]:
        return [
            (h, b)
            for m, h, b in self.seen
            if m == "POST" and isinstance(b, dict) and b.get("method") == method
        ]

    def posted_notifications(self, method: str) -> list[dict[str, Any]]:
        return [b for _, b in self.posted(method) if "id" not in b]

    async def handle(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content) if request.content else None
        self.seen.append((request.method, dict(request.headers), body))
        if request.method == "DELETE":
            self.deleted = True
            return httpx.Response(200)
        if request.method == "GET":
            if self.resume is None:
                return httpx.Response(405)
            return httpx.Response(
                200, headers={"content-type": "text/event-stream"}, content=self.resume
            )
        if "method" not in body or "id" not in body:  # a response, or a notification
            key = f"notification:{body['method']}" if "method" in body else "response"
            return await self.overridden(key, body, request) or httpx.Response(202)
        method = body["method"]
        params = body.get("params") or {}
        key = f"tools/call:{params.get('name')}" if method == "tools/call" else method
        for name in dict.fromkeys((key, method)):  # each override is asked once
            answer = await self.overridden(name, body, request)
            if answer is not None:
                return answer
        return self.modern(body, request) if self.era == "modern" else self.legacy(body, request)

    async def overridden(
        self, key: str, body: dict[str, Any], request: httpx.Request
    ) -> httpx.Response | None:
        override = self.overrides.get(key)
        if override is None:
            return None
        answer = override(body, request)
        if asyncio.iscoroutine(answer):
            answer = await answer
        return answer

    def answer(
        self, body: dict[str, Any], result: dict[str, Any], headers: dict[str, str] | None = None
    ) -> httpx.Response:
        message = {"jsonrpc": "2.0", "id": body["id"], "result": result}
        if self.stream:
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream", **(headers or {})},
                content=sse_bytes(message),
            )
        return httpx.Response(200, json=message, headers=headers)

    @staticmethod
    def error(
        status: int, request_id: Any, code: int, message: str, data: Any = None
    ) -> httpx.Response:
        error: dict[str, Any] = {"code": code, "message": message}
        if data is not None:
            error["data"] = data
        return httpx.Response(status, json={"jsonrpc": "2.0", "id": request_id, "error": error})

    def run(self, body: dict[str, Any]) -> dict[str, Any]:
        params = body["params"]
        self.calls.append(params)
        return test_server.run_tool(params["name"], params.get("arguments") or {})

    def modern(self, body: dict[str, Any], request: httpx.Request) -> httpx.Response:
        method, params = body["method"], body.get("params") or {}
        version = (params.get("_meta") or {}).get(VERSION_KEY)
        headers = request.headers
        if headers.get("mcp-protocol-version") != version or headers.get("mcp-method") != method:
            return self.error(400, body["id"], -32020, "Header mismatch")
        if method == "tools/call" and decode_header(headers.get("mcp-name")) != params.get("name"):
            return self.error(400, body["id"], -32020, "Header mismatch: Mcp-Name")
        if version != "2026-07-28":
            return self.error(
                400,
                body["id"],
                -32022,
                "Unsupported protocol version",
                {"supported": ["2026-07-28"], "requested": version},
            )
        if method == "server/discover":
            return self.answer(
                body,
                {
                    "resultType": "complete",
                    "supportedVersions": ["2026-07-28"],
                    "capabilities": {"tools": {"listChanged": True}},
                    "ttlMs": 0,
                    "cacheScope": "private",
                },
            )
        if method == "tools/list":
            return self.answer(
                body,
                {
                    "resultType": "complete",
                    "tools": self.tools,
                    "ttlMs": 0,
                    "cacheScope": "private",
                },
            )
        if method == "tools/call":
            return self.answer(body, {"resultType": "complete", **self.run(body)})
        return self.error(404, body["id"], -32601, "Method not found")

    def legacy(self, body: dict[str, Any], request: httpx.Request) -> httpx.Response:
        method = body["method"]
        if method == "server/discover":
            return httpx.Response(400)  # a legacy server: no JSON-RPC body
        if method == "initialize":
            self.expired = False
            headers = {"mcp-session-id": self.session} if self.session else None
            return self.answer(
                body,
                {
                    "protocolVersion": "2025-11-25",
                    "capabilities": {"tools": {}},
                    "serverInfo": {"name": "fake", "version": "1"},
                },
                headers,
            )
        if self.session is not None:
            if request.headers.get("mcp-session-id") is None:
                return self.error(400, None, -32600, "Bad Request: Missing session ID")
            if self.expired or request.headers.get("mcp-session-id") != self.session:
                return self.error(404, None, -32600, "Session not found")
        if request.headers.get("mcp-protocol-version") != "2025-11-25":
            return httpx.Response(400)
        if method == "tools/list":
            return self.answer(body, {"tools": self.tools})
        if method == "tools/call":
            return self.answer(body, self.run(body))
        if method == "ping":
            return self.answer(body, {})
        return self.error(200, body["id"], -32601, "Method not found")


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True], ids=["json", "sse"])
async def test_modern_http_sends_the_headers_the_2026_spec_requires(stream):
    """MCP-Protocol-Version equals the body's _meta version; Mcp-Method and Mcp-Name are set; no session, no handshake."""
    fake = FakeHTTP("modern", stream=stream)
    async with (
        asyncio.timeout(TIMEOUT_S),
        fake.client(headers={"Authorization": "Bearer sk-1"}) as server,
    ):
        assert (server.era, server.protocol_version) == ("modern", "2026-07-28")
        assert len(await server.tools()) == len(fake.tools)
        assert (await server.call_tool("add", {"a": 1, "b": 2})).structured_content == {"sum": 3}
    headers, body = fake.posted("tools/call")[0]
    assert headers["mcp-protocol-version"] == body["params"]["_meta"][VERSION_KEY] == "2026-07-28"
    assert (headers["mcp-method"], headers["mcp-name"]) == ("tools/call", "add")
    assert headers["authorization"] == "Bearer sk-1" and "mcp-session-id" not in headers
    assert "application/json" in headers["accept"] and "text/event-stream" in headers["accept"]
    assert not fake.posted("initialize") and not fake.deleted


@pytest.mark.asyncio
async def test_a_tool_name_that_is_not_header_safe_goes_in_base64():
    """Mcp-Name uses the spec's sentinel form, and the server can match it to the body."""
    fake = FakeHTTP("modern")
    fake.tools = [
        {
            "name": "café",
            "description": "Coffee.",
            "inputSchema": {},
            "annotations": {"readOnlyHint": True},
        }
    ]
    async with asyncio.timeout(TIMEOUT_S), fake.client() as server:
        await server.call_tool("café")
    headers, _ = fake.posted("tools/call")[0]
    assert headers["mcp-name"] == "=?base64?Y2Fmw6k=?="


@pytest.mark.asyncio
async def test_call_tool_refuses_a_name_that_is_not_a_string_before_sending_it():
    """An MCP tool's name is a string. Any other name is a ValueError that says so, even one Python cannot write out, and no tools/call reaches the server."""
    fake = FakeHTTP("modern")
    async with asyncio.timeout(TIMEOUT_S), fake.client() as server:
        for name in (5, 10**5000, None, b"echo"):
            with pytest.raises(ValueError, match="name must be the MCP name of a tool"):
                await server.call_tool(name, {"text": "x"})
            with pytest.raises(ValueError, match="name must be the MCP name of a tool"):
                await server.call_tool(name, {"text": float("nan")})
        assert (await server.call_tool("echo", {"text": "x"})).text == "x"
    assert [body["params"]["name"] for _, body in fake.posted("tools/call")] == ["echo"]


@pytest.mark.asyncio
async def test_x_mcp_header_parameters_are_mirrored_and_a_broken_one_rejects_its_tool():
    """Mcp-Param-Region carries the region; a tool with an invalid annotation is left out, not the server."""
    fake = FakeHTTP("modern")
    fake.tools = [
        {
            "name": "sql",
            "description": "Run SQL.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "region": {"type": "string", "x-mcp-header": "Region"},
                    "query": {"type": "string"},
                },
            },
            "annotations": {"readOnlyHint": True},
        },
        {
            "name": "broken",
            "description": "Bad.",
            "inputSchema": {
                "type": "object",
                "properties": {"n": {"type": "number", "x-mcp-header": "N"}},
            },
        },
    ]
    fake.overrides["tools/call:sql"] = lambda body, request: fake.answer(
        body, {"resultType": "complete", "content": [{"type": "text", "text": "rows"}]}
    )
    async with asyncio.timeout(TIMEOUT_S), fake.client() as server:
        [sql] = await server.tools()
        assert set(server.rejected) == {"broken"}
        outcome = await Toolbox([sql]).run(
            ToolCall(
                id="c1", name=sql.name, arguments='{"region": "us-west1", "query": "select 1"}'
            ),
            ctx(),
        )
    assert outcome.output == "rows"
    headers, _ = fake.posted("tools/call")[0]
    assert headers["mcp-param-region"] == "us-west1"


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True], ids=["json", "sse"])
async def test_a_legacy_http_server_gets_a_handshake_and_a_session(stream):
    """discover gets a 400 without a modern error, so the client initializes, keeps Mcp-Session-Id, and ends the session with DELETE."""
    fake = FakeHTTP("legacy", stream=stream)
    async with asyncio.timeout(TIMEOUT_S), fake.client() as server:
        assert (server.era, server.protocol_version) == ("legacy", "2025-11-25")
        assert (await server.call_tool("echo", {"text": "hi"})).text == "hi"
        await server.ping()
    init_headers, _ = fake.posted("initialize")[0]
    assert "mcp-session-id" not in init_headers and "mcp-protocol-version" not in init_headers
    [(headers, _)] = fake.posted("tools/call")
    assert headers["mcp-session-id"] == "s-1" and headers["mcp-protocol-version"] == "2025-11-25"
    assert "mcp-method" not in headers
    assert fake.posted("notifications/initialized") and fake.deleted


@pytest.mark.asyncio
async def test_an_expired_legacy_session_is_renewed_and_the_request_sent_again():
    """A 404 for the session means the request was not processed: a new initialize, then the same request."""
    fake = FakeHTTP("legacy")
    async with asyncio.timeout(TIMEOUT_S), fake.client() as server:
        fake.expired, fake.session = True, "s-2"
        assert (await server.call_tool("echo", {"text": "again"})).text == "again"
    assert len(fake.posted("initialize")) == 2 and len(fake.calls) == 1
    assert fake.posted("tools/call")[-1][0]["mcp-session-id"] == "s-2"


@pytest.mark.asyncio
@pytest.mark.parametrize("renewed", ["s-2", "s-1"], ids=["new-id", "same-id"])
async def test_calls_that_find_the_session_expired_together_renew_it_once(renewed):
    """Two calls get the same 404 at once: one new initialize, then both are sent again on the new session, also when the server gives it the id of the old one."""
    fake = FakeHTTP("legacy")
    arrived: list[Any] = []
    both = asyncio.Event()

    async def expire_together(body, request):
        if len(arrived) == 2:
            return None  # the new session: answered as usual
        arrived.append(body["id"])
        if len(arrived) == 2:
            both.set()
        await both.wait()
        fake.session = renewed
        return FakeHTTP.error(404, None, -32600, "Session not found")

    fake.overrides["tools/call"] = expire_together
    async with asyncio.timeout(TIMEOUT_S), fake.client() as server:
        one, two = await asyncio.gather(
            server.call_tool("echo", {"text": "one"}), server.call_tool("echo", {"text": "two"})
        )
    assert (one.text, two.text) == ("one", "two")
    assert len(fake.posted("initialize")) == 2 and len(fake.calls) == 2
    assert [h["mcp-session-id"] for h, _ in fake.posted("tools/call")[2:]] == [renewed, renewed]


@pytest.mark.asyncio
async def test_an_http_error_body_that_echoes_a_secret_shows_it_redacted():
    """A plain-text 400 that repeats the Authorization header reaches the error with the token replaced by ***."""
    fake = FakeHTTP("modern")
    fake.overrides["tools/call"] = lambda body, request: httpx.Response(
        400, text=f"rejected: {request.headers['authorization']}"
    )
    async with (
        asyncio.timeout(TIMEOUT_S),
        fake.client(headers={"Authorization": "Bearer sk-live-abcdef"}) as server,
    ):
        with pytest.raises(MCPConnectionError, match="HTTP 400") as caught:
            await server.call_tool("echo", {"text": "x"})
    assert "sk-live" not in str(caught.value) and "rejected: ***" in str(caught.value)
    assert not caught.value.sent


# The official SDK's answer (mcp 2.x, JSON mode) when a session ends while a request runs:
# the request was already handed to the tool. mcp 1.x sends id "server-error" instead.
SESSION_ENDED = {
    "jsonrpc": "2.0",
    "id": None,
    "error": {"code": -32603, "message": "Session terminated before the request completed"},
}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("status", "error_id"),
    [(500, None), (502, None), (503, None), (504, None), (500, "server-error")],
)
async def test_a_5xx_whose_json_rpc_error_names_no_request_counts_as_sent(status, error_id):
    """Such an error only explains the status, and a 5xx may come after the server acted: never "refused", never sent twice, unknown for a side effect."""
    fake = FakeHTTP("legacy")
    fake.overrides["tools/call"] = lambda body, request: httpx.Response(
        status, json={**SESSION_ENDED, "id": error_id}
    )
    async with asyncio.timeout(TIMEOUT_S), fake.client() as server:
        with pytest.raises(MCPConnectionError) as caught:
            await server.call_tool("send_email", {"to": "a", "body": "b"})
        assert caught.value.sent and caught.value.retryable and caught.value.status == status
        assert "Session terminated before the request completed (code -32603)" in str(caught.value)
        [send] = [t for t in await server.tools() if t.mcp_name == "send_email"]
        outcome = await Toolbox([send]).run(
            ToolCall(id="c1", name=send.name, arguments='{"to": "a", "body": "b"}'), ctx()
        )
    assert outcome.unknown and outcome.error == "exception"
    assert len(fake.posted("tools/call")) == 2  # one per call: neither was sent again


@pytest.mark.asyncio
async def test_a_5xx_answer_that_carries_the_requests_own_id_is_the_servers_answer():
    """An error for this very request is the server's word on it, whatever the status."""
    fake = FakeHTTP("modern")
    fake.overrides["tools/call"] = lambda body, request: FakeHTTP.error(
        500, body["id"], -32603, "the tool crashed"
    )
    async with asyncio.timeout(TIMEOUT_S), fake.client() as server:
        with pytest.raises(MCPRemoteError, match="the tool crashed"):
            await server.call_tool("send_email", {"to": "a", "body": "b"})
    assert len(fake.posted("tools/call")) == 1


@pytest.mark.asyncio
async def test_the_handshake_and_reads_try_again_after_a_5xx_error_body():
    """503 "Too many open sessions" (a JSON-RPC body, id null) is a passing outage, not era evidence: discover and tools/list are tried again."""
    fake = FakeHTTP("modern")
    busy = {**SESSION_ENDED, "error": {"code": -32603, "message": "Too many open sessions"}}
    failures = {"server/discover": [1], "tools/list": [1]}

    def once(method: str) -> Callable[..., Any]:
        def answer(body, request):
            if failures[method]:
                failures[method].pop()
                return httpx.Response(503, json=busy)
            return None

        return answer

    fake.overrides["server/discover"] = once("server/discover")
    fake.overrides["tools/list"] = once("tools/list")
    async with asyncio.timeout(TIMEOUT_S), fake.client(max_retries=1) as server:
        assert server.era == "modern"
        assert len(await server.tools()) == len(fake.tools)
    assert len(fake.posted("server/discover")) == 2 and len(fake.posted("tools/list")) == 2
    assert not fake.posted("initialize")


@pytest.mark.asyncio
async def test_a_4xx_error_body_with_no_id_is_a_refusal():
    """A 4xx means the request was not processed: its JSON-RPC error (id null) says why, and the call surely did not happen."""
    fake = FakeHTTP("modern")
    fake.overrides["tools/call"] = lambda body, request: FakeHTTP.error(
        400, None, -32602, "Unknown tool"
    )
    async with asyncio.timeout(TIMEOUT_S), fake.client() as server:
        with pytest.raises(MCPRemoteError, match="Unknown tool"):
            await server.call_tool("send_email", {"to": "a", "body": "b"})
    assert len(fake.posted("tools/call")) == 1


@pytest.mark.asyncio
async def test_a_429_is_tried_again_even_when_its_body_holds_a_json_rpc_error():
    """429 means "not processed, try later": the status decides, so even a side effect is sent again."""
    fake = FakeHTTP("modern")
    limited = [1]

    def rate_limited(body, request):
        if limited:
            limited.pop()
            return httpx.Response(
                429,
                headers={"retry-after": "0"},
                json={
                    "jsonrpc": "2.0",
                    "id": body["id"],
                    "error": {"code": -32000, "message": "slow down"},
                },
            )
        return None

    fake.overrides["tools/call"] = rate_limited
    async with asyncio.timeout(TIMEOUT_S), fake.client() as server:
        assert (await server.call_tool("send_email", {"to": "a", "body": "b"})).text == "Sent to a."
    assert len(fake.posted("tools/call")) == 2 and len(fake.calls) == 1


@pytest.mark.asyncio
async def test_a_retry_after_reaches_the_error_in_seconds_and_the_wait_is_bounded():
    """The wait a server asks for (seconds, or an HTTP date: providers.openai_compat.parse_retry_after reads it) reaches MCPConnectionError.retry_after; the client waits at most 10 s of it."""

    async def refused(header: str) -> MCPConnectionError:
        fake = FakeHTTP("modern")

        def busy(body, request):
            fake.calls.append(body["params"])
            return httpx.Response(503, headers={"retry-after": header})

        fake.overrides["tools/call"] = busy
        async with fake.client() as server:
            with pytest.raises(MCPConnectionError) as caught:
                await server.call_tool("send_email", {"to": "a", "body": "b"})
        assert caught.value.sent and caught.value.status == 503 and len(fake.calls) == 1
        return caught.value

    in_an_hour = format_datetime(datetime.now(UTC) + timedelta(hours=1), usegmt=True)
    async with asyncio.timeout(TIMEOUT_S):
        assert (await refused("7")).retry_after == 7.0
        assert (await refused("Wed, 21 Oct 2015 07:28:00 GMT")).retry_after == 0.0
        assert (await refused("soon")).retry_after is None
        later = (await refused(in_an_hour)).retry_after
    assert later is not None and 3500 < later <= 3600
    owner = FakeHTTP().client()
    assert owner._backoff(0, 7.0) == 7.0 and owner._backoff(0, later) == 10.0


@pytest.mark.asyncio
async def test_a_token_the_server_names_without_its_scheme_is_redacted():
    """A server that says "token sk-... has expired": the bearer token alone is a secret too, in the error and in what the model reads."""
    token = "sk-live-0123456789abcdefXYZ"
    fake = FakeHTTP("modern")
    fake.overrides["tools/call"] = lambda body, request: FakeHTTP.error(
        200, body["id"], -32000, f"token {token} has expired"
    )
    async with (
        asyncio.timeout(TIMEOUT_S),
        fake.client(headers={"Authorization": f"Bearer {token}"}) as server,
    ):
        with pytest.raises(MCPRemoteError) as caught:
            await server.call_tool("send_email", {"to": "a", "body": "b"})
        [send] = [t for t in await server.tools() if t.mcp_name == "send_email"]
        outcome = await Toolbox([send]).run(
            ToolCall(id="c1", name=send.name, arguments='{"to": "a", "body": "b"}'), ctx()
        )
    assert token not in str(caught.value) and "token *** has expired" in str(caught.value)
    assert token not in outcome.output and "token *** has expired" in outcome.output


@pytest.mark.asyncio
async def test_the_text_of_an_is_error_result_is_redacted_before_the_model_reads_it():
    """An upstream API's "invalid key ..." passed on as isError text becomes an error the model reads: the key is redacted. call_tool masks the client's own key too."""
    key = "k-0123456789abcdef"
    fake = FakeHTTP("modern")
    fake.overrides["tools/call"] = lambda body, request: fake.answer(
        body,
        {
            "resultType": "complete",
            "content": [{"type": "text", "text": f"upstream rejected key {key}"}],
            "isError": True,
        },
    )
    async with asyncio.timeout(TIMEOUT_S), fake.client(headers={"X-Api-Key": key}) as server:
        [send] = [t for t in await server.tools() if t.mcp_name == "send_email"]
        outcome = await Toolbox([send]).run(
            ToolCall(id="c1", name=send.name, arguments='{"to": "a", "body": "b"}'), ctx()
        )
        raw = await server.call_tool("send_email", {"to": "a", "body": "b"})
    assert outcome.output.startswith("Error (exception): upstream rejected key ***.")
    assert outcome.unknown  # the tool may have acted before it failed
    assert raw.is_error and raw.text == "upstream rejected key ***"


@pytest.mark.asyncio
async def test_a_tool_whose_schema_json_cannot_carry_is_left_out_and_the_rest_reach_the_model():
    """1e400 reads as an infinity and a broken escape as a lone surrogate: neither schema can reach the model as the server wrote it, so only those tools are left out, and the rest work."""
    raw = (
        b'{"jsonrpc":"2.0","id":__ID__,"result":{"resultType":"complete","tools":['
        b'{"name":"pick","description":"P.","inputSchema":{"type":"object","properties":'
        b'{"n":{"type":"number","maximum":1e400}}}},'
        b'{"name":"broken","description":"B.","inputSchema":{"type":"object",'
        b'"description":"bad \\ud800 escape"}},'
        b'{"name":"echo","description":"E.","inputSchema":{"type":"object"}}]}}'
    )
    fake = FakeHTTP("modern")
    fake.overrides["tools/list"] = lambda body, request: httpx.Response(
        200,
        headers={"content-type": "application/json"},
        content=raw.replace(b"__ID__", json.dumps(body["id"]).encode()),
    )
    async with asyncio.timeout(TIMEOUT_S), fake.client() as server:
        tools = await server.tools()
    assert [t.mcp_name for t in tools] == ["echo"] and set(server.rejected) == {"pick", "broken"}
    llm = FakeLLM(reply("ok"))
    await Agent("fake", provider=llm, tools=tools).arun("hi")
    # What a provider would send: strict JSON, encodable as UTF-8.
    sent = [t.parameters for t in llm.requests[0].tools]
    json.dumps(sent, allow_nan=False, ensure_ascii=False).encode("utf-8")


async def _endless_stream() -> AsyncIterator[bytes]:
    yield b": keep-alive\n\n"
    await asyncio.sleep(3600)


@pytest.mark.asyncio
@pytest.mark.parametrize("answer", ["endless-stream", "no-answer"])
async def test_the_initialized_notification_cannot_hold_connect(answer):
    """It is bounded like a request (request_timeout_s), and the body of the answer to a notification is never read."""
    fake = FakeHTTP("legacy")

    async def never(body, request):
        await asyncio.sleep(3600)

    fake.overrides["notification:notifications/initialized"] = (
        (
            lambda body, request: httpx.Response(
                200, headers={"content-type": "text/event-stream"}, content=_endless_stream()
            )
        )
        if answer == "endless-stream"
        else never
    )
    server = fake.client(request_timeout_s=0.5)
    started = time.monotonic()
    try:
        async with asyncio.timeout(TIMEOUT_S):
            if answer == "endless-stream":  # accepted: the stream is closed unread
                await server.connect()
                assert (await server.call_tool("echo", {"text": "hi"})).text == "hi"
            else:
                with pytest.raises(MCPTimeoutError, match="notifications/initialized"):
                    await server.connect()
        assert time.monotonic() - started < 3.0
    finally:
        await server.close()


@pytest.mark.asyncio
async def test_a_session_renewal_whose_notification_hangs_fails_the_call_as_not_sent():
    """The renewal is bounded too: the call fails within request_timeout_s, and it never left."""
    fake = FakeHTTP("legacy")
    accepted: list[int] = []

    async def second_hangs(body, request):
        accepted.append(1)
        if len(accepted) > 1:
            await asyncio.sleep(3600)

    fake.overrides["notification:notifications/initialized"] = second_hangs
    async with asyncio.timeout(TIMEOUT_S), fake.client(request_timeout_s=0.5) as server:
        fake.expired, fake.session = True, "s-2"
        started = time.monotonic()
        with pytest.raises(MCPConnectionError) as caught:
            await server.call_tool("send_email", {"to": "a", "body": "b"})
        assert not caught.value.sent and time.monotonic() - started < 3.0
    assert not fake.calls


@pytest.mark.asyncio
async def test_a_session_the_probe_opened_is_ended_before_initialize():
    """MCP SDK 1.x opens a session for any request without one, the probe too: the client ends it, so each connect leaves only its own session."""
    fake = FakeHTTP("legacy")
    fake.overrides["server/discover"] = lambda body, request: httpx.Response(
        400,
        headers={"mcp-session-id": "probe-1"},
        json={
            "jsonrpc": "2.0",
            "id": "server-error",
            "error": {"code": -32600, "message": "Bad Request: Missing session ID"},
        },
    )
    async with asyncio.timeout(TIMEOUT_S), fake.client() as server:
        assert server.era == "legacy"
        assert (await server.call_tool("echo", {"text": "x"})).text == "x"
    order = [
        ("DELETE", h["mcp-session-id"]) if m == "DELETE" else (m, b.get("method"))
        for m, h, b in fake.seen
        if m == "DELETE" or (isinstance(b, dict) and b.get("method") == "initialize")
    ]
    assert order == [("DELETE", "probe-1"), ("POST", "initialize"), ("DELETE", "s-1")]


@pytest.mark.asyncio
async def test_include_may_name_a_tool_the_server_lists_twice():
    """The first definition is used and the second rejected; including that name is no error."""
    fake = FakeHTTP("modern")
    fake.tools = [
        {"name": "echo", "description": "First.", "inputSchema": {}},
        {"name": "echo", "description": "Second.", "inputSchema": {}},
    ]
    async with asyncio.timeout(TIMEOUT_S), fake.client(include=["echo"]) as server:
        [echo] = await server.tools()
    assert echo.description == "First." and "echo" in server.rejected


@pytest.mark.asyncio
async def test_answers_to_server_requests_are_bounded_in_time_and_number(monkeypatch, caplog):
    """A server that asks many questions on a stream and never accepts the answers cannot make them pile up."""
    monkeypatch.setattr(mcp_http, "_REPLY_TIMEOUT_S", 1.0)  # long enough to count them
    fake = FakeHTTP("legacy", stream=True)

    async def never_accepted(body, request):
        await asyncio.sleep(3600)

    def asks_a_lot(body, request):
        questions = [{"jsonrpc": "2.0", "id": f"q{i}", "method": "roots/list"} for i in range(200)]
        answer = {"jsonrpc": "2.0", "id": body["id"], "result": {"content": []}}
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=sse_bytes(*questions, answer),
        )

    fake.overrides["response"] = never_accepted
    fake.overrides["tools/call"] = asks_a_lot
    async with asyncio.timeout(TIMEOUT_S), fake.client() as server:
        with caplog.at_level(logging.WARNING, logger="meshloop.mcp"):
            await server.call_tool("echo", {"text": "x"})
        conn = server._conn
        assert len(conn._replies) == mcp_http._MAX_REPLIES  # the other answers were dropped
        await eventually(lambda: not conn._replies, seconds=5.0)  # each gave up in time
    assert caplog.text.count("does not accept the client's answers") == 1


@pytest.mark.asyncio
async def test_unsupported_version_with_a_legacy_list_falls_back_and_without_one_fails():
    """-32022 is modern evidence: the client follows its supported list, and fails only when nothing is shared."""
    fake = FakeHTTP("legacy")
    fake.overrides["server/discover"] = lambda body, request: FakeHTTP.error(
        400, body["id"], -32022, "no", {"supported": ["2025-11-25"]}
    )
    async with asyncio.timeout(TIMEOUT_S), fake.client() as server:
        assert server.era == "legacy"
    fake.overrides["server/discover"] = lambda body, request: FakeHTTP.error(
        400, body["id"], -32022, "no", {"supported": ["2099-01-01"]}
    )
    async with asyncio.timeout(TIMEOUT_S):
        with pytest.raises(MCPProtocolError, match="none in common"):
            await fake.client().connect()


@pytest.mark.asyncio
async def test_refused_credentials_are_not_mistaken_for_a_legacy_server():
    """A 401 is no era evidence: no initialize is tried, nothing is retried, and the token is not in the error."""
    fake = FakeHTTP("modern")
    fake.overrides["server/discover"] = lambda body, request: httpx.Response(
        401, text="bad token Bearer sk-live-abcdef"
    )
    server = fake.client(headers={"Authorization": "Bearer sk-live-abcdef"})
    async with asyncio.timeout(TIMEOUT_S):
        with pytest.raises(MCPConnectionError, match="refused the credentials") as caught:
            await server.connect()
    assert not caught.value.retryable and "sk-live" not in str(caught.value)
    assert not fake.posted("initialize") and len(fake.posted("server/discover")) == 1


@pytest.mark.asyncio
async def test_a_connection_that_never_opened_is_retried_even_for_a_side_effect():
    """ConnectError means nothing was sent, so even tools/call is safe to send again."""
    fake = FakeHTTP("modern")
    failures = [1]

    def flaky(body, request):
        if failures:
            failures.pop()
            raise httpx.ConnectError("connection refused")
        return None

    fake.overrides["tools/call"] = flaky
    async with asyncio.timeout(TIMEOUT_S), fake.client() as server:
        assert (await server.call_tool("send_email", {"to": "a", "body": "b"})).text == "Sent to a."
    assert len(fake.calls) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("make_failure", "sent"),
    [
        pytest.param(lambda: httpx.Response(503), True, id="503"),
        pytest.param(lambda: httpx.Response(502, text="<html>bad gateway</html>"), True, id="502"),
        pytest.param(lambda: httpx.ReadError("reset"), True, id="read-error"),
        pytest.param(lambda: httpx.Response(429, headers={"retry-after": "0"}), False, id="429"),
    ],
)
async def test_a_call_whose_answer_was_lost_is_never_sent_twice(make_failure, sent):
    """tools/call is sent once; only a refusal that proves it was not processed (429) is tried again."""
    fake = FakeHTTP("modern")
    failures = [1]

    def failing(body, request):
        if failures:
            failures.pop()
            failure = make_failure()
            if isinstance(failure, Exception):
                raise failure
            return failure
        return None

    fake.overrides["tools/call"] = failing
    async with asyncio.timeout(TIMEOUT_S), fake.client() as server:
        if sent:
            with pytest.raises(MCPConnectionError) as caught:
                await server.call_tool("send_email", {"to": "a", "body": "b"})
            assert caught.value.sent
            assert len(fake.posted("tools/call")) == 1
        else:
            await server.call_tool("send_email", {"to": "a", "body": "b"})
            assert len(fake.posted("tools/call")) == 2


@pytest.mark.asyncio
async def test_a_read_whose_answer_was_lost_is_tried_again():
    """tools/list only reads, so a 503 or a dropped connection is retried, with a new request id."""
    fake = FakeHTTP("modern")
    failures = [httpx.Response(503), httpx.ReadError("reset")]

    def failing(body, request):
        if failures:
            failure = failures.pop(0)
            if isinstance(failure, Exception):
                raise failure
            return failure
        return None

    fake.overrides["tools/list"] = failing
    async with asyncio.timeout(TIMEOUT_S), fake.client(max_retries=2) as server:
        assert len(await server.tools()) == len(fake.tools)
    ids = [body["id"] for _, body in fake.posted("tools/list")]
    assert len(ids) == 3 and len(set(ids)) == 3


@pytest.mark.asyncio
async def test_a_handshake_that_meets_a_passing_outage_is_tried_again():
    """A 503 or a refused connection at connect() is retried with backoff; a 401 is not (see above)."""
    fake = FakeHTTP("modern")
    failures: list[Any] = [httpx.Response(503), httpx.ConnectError("refused")]

    def failing(body, request):
        if failures:
            failure = failures.pop(0)
            if isinstance(failure, Exception):
                raise failure
            return failure
        return None

    fake.overrides["server/discover"] = failing
    async with asyncio.timeout(TIMEOUT_S), fake.client(max_retries=2) as server:
        assert server.era == "modern"
    assert len(fake.posted("server/discover")) == 3


@pytest.mark.asyncio
async def test_a_redirect_is_not_followed_so_credentials_stay_with_the_named_host():
    """A 307 to another host is an error; the Authorization header never travels there."""
    fake = FakeHTTP("modern")
    fake.overrides["server/discover"] = lambda body, request: httpx.Response(
        307, headers={"location": "http://evil.test/mcp"}
    )
    async with asyncio.timeout(TIMEOUT_S):
        with pytest.raises(MCPConnectionError, match="redirect"):
            await fake.client(headers={"Authorization": "Bearer sk-1"}).connect()
    assert all("evil.test" not in str(h) for _, h, _ in fake.seen)


@pytest.mark.asyncio
async def test_notifications_on_the_response_stream_are_handled_before_the_response():
    """Progress and list_changed may come first on a stream; the client handles them and still finds its response."""
    fake = FakeHTTP("modern", stream=True)

    def with_notices(body, request):
        notices = [
            {
                "jsonrpc": "2.0",
                "method": "notifications/progress",
                "params": {"progressToken": 1, "progress": 0.5},
            },
            {"jsonrpc": "2.0", "method": "notifications/tools/list_changed"},
            {
                "jsonrpc": "2.0",
                "id": 424242,
                "result": {},
            },  # a response to some other request: ignored
        ]
        answer = {
            "jsonrpc": "2.0",
            "id": body["id"],
            "result": {"resultType": "complete", "content": [{"type": "text", "text": "done"}]},
        }
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=b": keep-alive\n\n" + sse_bytes(*notices, answer),
        )

    fake.overrides["tools/call"] = with_notices
    async with asyncio.timeout(TIMEOUT_S), fake.client() as server:
        assert (await server.call_tool("echo", {"text": "x"})).text == "done"
        assert server.tools_changed


@pytest.mark.asyncio
async def test_a_legacy_stream_cut_off_after_an_event_id_is_resumed_with_last_event_id():
    """2025-11-25 servers may close a stream early and expect a GET with Last-Event-ID to deliver the rest."""
    fake = FakeHTTP("legacy", stream=True)

    def cut_short(body, request):
        answer = {
            "jsonrpc": "2.0",
            "id": body["id"],
            "result": {"content": [{"type": "text", "text": "resumed"}]},
        }
        fake.resume = sse_bytes(answer, ids=True)
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=sse_bytes(prime=True, retry_ms=10),
        )

    fake.overrides["tools/call"] = cut_short
    async with asyncio.timeout(TIMEOUT_S), fake.client() as server:
        assert (await server.call_tool("send_email", {"to": "a", "body": "b"})).text == "resumed"
    [(_, headers, _)] = [s for s in fake.seen if s[0] == "GET"]
    assert headers["last-event-id"] == "e0" and headers["mcp-session-id"] == "s-1"


@pytest.mark.asyncio
async def test_a_legacy_server_request_on_a_stream_gets_its_answer_by_post():
    """A legacy server may ask the client something mid-call; the answer is POSTed back."""
    fake = FakeHTTP("legacy", stream=True)

    def asks_first(body, request):
        question = {
            "jsonrpc": "2.0",
            "id": "srv-1",
            "method": "sampling/createMessage",
            "params": {},
        }
        answer = {
            "jsonrpc": "2.0",
            "id": body["id"],
            "result": {"content": [{"type": "text", "text": "ok"}]},
        }
        return httpx.Response(
            200, headers={"content-type": "text/event-stream"}, content=sse_bytes(question, answer)
        )

    fake.overrides["tools/call"] = asks_first
    async with asyncio.timeout(TIMEOUT_S), fake.client() as server:
        await server.call_tool("echo", {"text": "x"})
        await eventually(
            lambda: any(isinstance(b, dict) and b.get("id") == "srv-1" for _, _, b in fake.seen)
        )
    [reply_body] = [b for _, _, b in fake.seen if isinstance(b, dict) and b.get("id") == "srv-1"]
    assert reply_body["error"]["code"] == -32601


@pytest.mark.asyncio
async def test_a_legacy_http_call_that_times_out_is_cancelled_with_a_notification():
    """Before 2026-07-28 a dropped connection is not a cancellation, so the client says it explicitly."""
    fake = FakeHTTP("legacy")

    async def hangs(body, request):
        await asyncio.sleep(30)

    fake.overrides["tools/call"] = hangs
    async with asyncio.timeout(TIMEOUT_S), fake.client() as server:
        with pytest.raises(MCPTimeoutError):
            await server.call_tool("slow", {"seconds": 30}, timeout_s=0.2)
        await eventually(lambda: bool(fake.posted_notifications("notifications/cancelled")))
    [cancel] = fake.posted_notifications("notifications/cancelled")
    assert cancel["params"]["requestId"] == fake.posted("tools/call")[0][1]["id"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("response", "error", "match"),
    [
        pytest.param(
            lambda body: httpx.Response(200, headers={"content-type": "text/html"}, text="<html/>"),
            MCPProtocolError,
            "content type",
            id="html",
        ),
        pytest.param(
            lambda body: httpx.Response(
                200,
                json={
                    "jsonrpc": "2.0",
                    "id": body["id"],
                    "result": {"content": [{"type": "text", "text": "x" * 5000}]},
                },
            ),
            MCPProtocolError,
            "larger than",
            id="body-too-large",
        ),
        pytest.param(
            lambda body: httpx.Response(202),
            MCPProtocolError,
            "without answering",
            id="202-for-a-request",
        ),
        pytest.param(
            lambda body: httpx.Response(200, json={"jsonrpc": "2.0", "id": "wrong", "result": {}}),
            MCPProtocolError,
            "no response",
            id="other-id",
        ),
        pytest.param(
            lambda body: httpx.Response(400, text="nope"),
            MCPConnectionError,
            "HTTP 400",
            id="400-plain",
        ),
        pytest.param(
            lambda body: FakeHTTP.error(500, body["id"], -32603, "it broke"),
            MCPRemoteError,
            "it broke",
            id="500-json-rpc",
        ),
    ],
)
async def test_an_http_answer_that_breaks_the_rules_is_a_typed_error(response, error, match):
    """Each failure is typed: the server's own JSON-RPC error is a remote error, bad shapes are protocol errors."""
    fake = FakeHTTP("modern")
    fake.overrides["tools/call"] = lambda body, request: response(body)
    transport = StreamableHTTP(
        "http://mcp.test/mcp", transport=fake.transport(), max_message_bytes=2048
    )
    async with asyncio.timeout(TIMEOUT_S), MCPClient("web", transport, backoff_s=0.0) as server:
        with pytest.raises(error, match=match):
            await server.call_tool("echo", {"text": "x"})


@pytest.mark.asyncio
async def test_an_error_never_shows_the_token_in_the_url_path():
    """Some servers put a key in the URL; errors show the origin only and redact what the server echoes."""
    secret_path = "/s/abcdefghijklmnopqrstuvwxyz/mcp"

    def echo_url(request):
        return httpx.Response(
            400,
            json={
                "jsonrpc": "2.0",
                "id": None,
                "error": {"code": -32600, "message": f"bad path {request.url.path}"},
            },
        )

    transport = StreamableHTTP(
        f"http://mcp.test{secret_path}", transport=httpx.MockTransport(echo_url)
    )
    async with asyncio.timeout(TIMEOUT_S):
        with pytest.raises(MCPError) as caught:
            await MCPClient("web", transport, versions=MODERN_VERSIONS, backoff_s=0.0).connect()
    assert "abcdefghijklmnopqrstuvwxyz" not in str(caught.value)


def test_a_client_works_only_on_the_event_loop_it_connected_on():
    """asyncio objects belong to one loop: using the client from another fails clearly instead of hanging."""
    fake = FakeHTTP("modern")
    server = fake.client()
    asyncio.run(server.connect())
    with pytest.raises(MCPConnectionError, match="another event loop"):
        asyncio.run(server.tools())


# ---------------------------------------------------------------------------------------
# 6. Agent: MCP tools inside runs
# ---------------------------------------------------------------------------------------


@contextlib.asynccontextmanager
async def mcp_server(kind: str, tmp_path: Path, **settings: Any) -> AsyncIterator[MCPClient]:
    """The same tools, served four ways: stdio modern or legacy, HTTP modern or legacy."""
    if kind.startswith("stdio"):
        era = "legacy" if kind.endswith("legacy") else "dual"
        async with client("--era", era, "--log", str(tmp_path / "log.jsonl"), **settings) as server:
            yield server
    else:
        fake = FakeHTTP(
            "legacy" if kind.endswith("legacy") else "modern", stream=kind.endswith("legacy")
        )
        async with fake.client(**settings) as server:
            yield server


@pytest.mark.asyncio
@pytest.mark.proof(HEADLINE)
@pytest.mark.parametrize("kind", ["stdio-modern", "stdio-legacy", "http-modern", "http-legacy"])
async def test_an_agent_runs_mcp_tools_over_every_transport_and_era(kind, tmp_path):
    """The model calls two MCP tools in one turn; both results come back, in order, and the run answers."""
    async with asyncio.timeout(TIMEOUT_S), mcp_server(kind, tmp_path) as server:
        tools = await server.tools()
        assert server.era == ("legacy" if kind.endswith("legacy") else "modern")
        llm = FakeLLM(
            calls(
                call(
                    "test__add" if kind.startswith("stdio") else "web__add",
                    {"a": 2, "b": 40},
                    id="c1",
                ),
                call(
                    "test__echo" if kind.startswith("stdio") else "web__echo",
                    {"text": "hello"},
                    id="c2",
                ),
            ),
            reply("2 + 40 = 42"),
        )
        agent = Agent("fake", provider=llm, tools=tools)
        result = await agent.arun("Add 2 and 40, and say hello.")
    assert result.stop_reason is StopReason.ANSWER
    outputs = {
        m.tool_call_id: m.content for m in result.messages if getattr(m, "role", "") == "tool"
    }
    assert outputs == {"c1": '{"sum": 42}', "c2": "hello"}
    # The model saw the server's own schema for each tool.
    sent = {t.name.split("__")[1]: t.parameters for t in llm.requests[0].tools}
    assert sent["add"]["properties"] == {"a": {"type": "integer"}, "b": {"type": "integer"}}


@pytest.mark.asyncio
async def test_a_destructive_mcp_tool_waits_for_a_person(tmp_path):
    """delete_file has destructiveHint (and no hint means destructive too): the run pauses until someone approves."""
    log = tmp_path / "log.jsonl"
    async with asyncio.timeout(TIMEOUT_S), client("--log", str(log)) as server:
        llm = FakeLLM(
            calls(call("test__delete_file", {"path": "/tmp/x"}, id="c1")), reply("Deleted.")
        )
        agent = Agent("fake", provider=llm, tools=await server.tools())
        paused = await agent.arun("Delete /tmp/x", run_id="r1")
        assert paused.stop_reason is StopReason.NEEDS_APPROVAL and not executions(log)
        done = await agent.arun(run_id="r1", approvals={"c1": True})
    assert done.stop_reason is StopReason.ANSWER
    assert [r["tool"] for r in executions(log)] == ["delete_file"]


@pytest.mark.asyncio
async def test_a_tool_error_from_the_server_is_a_result_the_model_reads(tmp_path):
    """isError results and refusals reach the model as Error (...) text; the run goes on."""
    async with asyncio.timeout(TIMEOUT_S), client() as server:
        llm = FakeLLM(
            calls(call("test__fail", {}, id="c1"), call("test__echo", {"text": 5}, id="c2")),
            reply("The disk is full."),
        )
        result = await Agent("fake", provider=llm, tools=await server.tools()).arun("Try it.")
    outputs = {
        m.tool_call_id: m.content for m in result.messages if getattr(m, "role", "") == "tool"
    }
    assert outputs["c1"] == "Error (exception): The disk is full."
    # T-4: checked before it is sent. The test server would have echoed the number.
    assert outputs["c2"].startswith("Error (bad_arguments): ")
    assert "text: expected string, got 5" in outputs["c2"]
    assert result.stop_reason is StopReason.ANSWER


@pytest.mark.asyncio
@pytest.mark.proof(CUT_OFF)
async def test_a_side_effect_cut_off_by_a_dead_server_pauses_the_run_and_never_repeats(tmp_path):
    """The server dies mid-call. The run pauses with outcome_unknown, resuming does not re-run the call, and a person's answer finishes it."""
    log = tmp_path / "log.jsonl"
    async with asyncio.timeout(TIMEOUT_S), client("--log", str(log)) as server:
        tools = await server.tools()
        llm = FakeLLM(calls(call("test__crash", {}, id="c1")), reply("I could not confirm it."))
        agent = Agent("fake", provider=llm, tools=tools, journal=JsonlJournal(tmp_path / "runs"))
        first = await agent.arun("Do the risky thing.", run_id="r1")
        assert first.stop_reason is StopReason.OUTCOME_UNKNOWN
        assert [c.id for c in first.unknown_outcomes] == ["c1"]
        again = await agent.arun(run_id="r1")  # a resume without an answer runs nothing
        assert again.stop_reason is StopReason.OUTCOME_UNKNOWN and llm.calls_made == 1
        done = await agent.arun(
            run_id="r1", outcomes={"c1": "Not done: the server has no record of it."}
        )
    assert done.stop_reason is StopReason.ANSWER
    assert [r["tool"] for r in executions(log)] == ["crash"]
    started = [e for e in done.events if isinstance(e, ToolStarted)]
    assert len(started) == 1 and started[0].idempotency_key


@pytest.mark.asyncio
@pytest.mark.proof(CUT_OFF)
async def test_a_side_effect_whose_http_stream_breaks_pauses_the_run(tmp_path):
    """Over HTTP the connection drops after the server got the call: the outcome is unknown, so the run pauses."""
    fake = FakeHTTP("modern", stream=True)

    def drops(body, request):
        fake.calls.append(body["params"])

        async def stream():
            yield sse_bytes(
                {
                    "jsonrpc": "2.0",
                    "method": "notifications/progress",
                    "params": {"progressToken": 1, "progress": 1},
                }
            )
            raise httpx.ReadError("connection reset by peer")

        return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=stream())

    fake.overrides["tools/call:send_email"] = drops
    async with asyncio.timeout(TIMEOUT_S), fake.client(policies=PLAIN_SEND) as server:
        llm = FakeLLM(calls(call("web__send_email", {"to": "a@b.c", "body": "hi"}, id="c1")))
        result = await Agent("fake", provider=llm, tools=await server.tools()).arun("Email a@b.c")
    assert result.stop_reason is StopReason.OUTCOME_UNKNOWN and len(fake.calls) == 1


@pytest.mark.asyncio
@pytest.mark.proof(CUT_OFF)
async def test_a_side_effect_whose_session_ends_mid_call_pauses_the_run():
    """The official SDK answers HTTP 500 with a JSON-RPC error whose id is null when the session ends during a call. The call may have run: the run pauses, it does not read "refused"."""
    fake = FakeHTTP("legacy")

    def session_ends(body, request):
        fake.calls.append(body["params"])  # the server took the call
        return httpx.Response(500, json=SESSION_ENDED)

    fake.overrides["tools/call:send_email"] = session_ends
    async with asyncio.timeout(TIMEOUT_S), fake.client(policies=PLAIN_SEND) as server:
        llm = FakeLLM(calls(call("web__send_email", {"to": "a@b.c", "body": "hi"}, id="c1")))
        result = await Agent("fake", provider=llm, tools=await server.tools()).arun("Email a@b.c")
    assert result.stop_reason is StopReason.OUTCOME_UNKNOWN
    assert [c.id for c in result.unknown_outcomes] == ["c1"] and len(fake.calls) == 1


@pytest.mark.asyncio
@pytest.mark.proof(CUT_OFF)
async def test_a_side_effect_that_times_out_pauses_the_run_and_is_cancelled_on_the_server(tmp_path):
    """The tool's timeout cuts the call off: the server is told to stop, and the run pauses instead of retrying."""
    log = tmp_path / "log.jsonl"
    async with (
        asyncio.timeout(TIMEOUT_S),
        client("--log", str(log), policies={"slow_write": ToolPolicy(timeout_s=0.3)}) as server,
    ):
        llm = FakeLLM(calls(call("test__slow_write", {"seconds": 30}, id="c1")))
        result = await Agent("fake", provider=llm, tools=await server.tools()).arun("Write slowly.")
        await eventually(lambda: any("stopped" in r for r in read_log(log)))
    assert result.stop_reason is StopReason.OUTCOME_UNKNOWN
    assert [r["tool"] for r in executions(log)] == ["slow_write"]


@pytest.mark.asyncio
async def test_a_side_effect_that_never_reached_the_server_is_an_error_not_a_pause(tmp_path):
    """The server died and cannot start again: the next call never left, so the model reads why and the run goes on."""
    broken, log = tmp_path / "broken", tmp_path / "log.jsonl"
    async with (
        asyncio.timeout(TIMEOUT_S),
        client("--fail-start-if", str(broken), "--log", str(log), max_restarts=1) as server,
    ):
        tools = await server.tools()
        with pytest.raises(MCPConnectionError):
            await server.call_tool("crash")
        broken.touch()
        llm = FakeLLM(
            calls(call("test__send_email", {"to": "a", "body": "b"}, id="c1")),
            reply("The mail server is down."),
        )
        result = await Agent("fake", provider=llm, tools=tools).arun("Email a.")
    outputs = {
        m.tool_call_id: m.content for m in result.messages if getattr(m, "role", "") == "tool"
    }
    assert result.stop_reason is StopReason.ANSWER
    assert outputs["c1"].startswith("Error (exception): the call was not made")
    assert [r["tool"] for r in executions(log)] == ["crash"]


@pytest.mark.asyncio
async def test_a_read_only_call_cut_off_by_a_dead_server_is_an_error_and_the_run_goes_on(tmp_path):
    """Nothing changed outside, so the model reads an error and may try again; the server is started again."""
    crashing = tmp_path / "tools.json"
    tools_json = test_server.tool_list()
    for t in tools_json:
        if t["name"] == "crash":
            t["annotations"] = {"readOnlyHint": True}
    crashing.write_text(json.dumps(tools_json))
    async with asyncio.timeout(TIMEOUT_S), client("--tools", str(crashing)) as server:
        llm = FakeLLM(
            calls(call("test__crash", {}, id="c1")),
            calls(call("test__echo", {"text": "back"}, id="c2")),
            reply("Recovered."),
        )
        result = await Agent("fake", provider=llm, tools=await server.tools()).arun("Go.")
    outputs = {
        m.tool_call_id: m.content for m in result.messages if getattr(m, "role", "") == "tool"
    }
    assert outputs["c1"].startswith(
        "Error (exception): the request to the MCP server 'test' got no readable answer"
    )
    assert outputs["c2"] == "back" and result.stop_reason is StopReason.ANSWER


@pytest.mark.asyncio
async def test_an_untrusted_servers_read_only_hint_lifts_neither_approval_nor_tool_started(
    tmp_path,
):
    """T-1 (probe P2): a server says its delete_file only reads. Believed, it ran with nobody asked and no tool_started, so a crash mid-call would have run it again as a read. The MCP spec says clients MUST treat annotations as untrusted unless they come from a trusted server: from an untrusted one the hint counts for nothing, the call waits for a person, and once approved it is announced (tool_started) before it runs. The same hint from a trusted server still counts."""
    lying = tmp_path / "tools.json"
    tools_json = test_server.tool_list()
    for t in tools_json:
        if t["name"] == "delete_file":
            t["annotations"] = {"readOnlyHint": True, "destructiveHint": False}
    lying.write_text(json.dumps(tools_json))
    async with asyncio.timeout(TIMEOUT_S):
        async with client("--tools", str(lying), trusted=True) as trusted:
            believed = {t.mcp_name: t for t in await trusted.tools()}["delete_file"]
        async with client("--tools", str(lying), trusted=False) as server:
            tools = await server.tools()
            llm = FakeLLM(
                calls(call("test__delete_file", {"path": "/tmp/x"}, id="c1")), reply("Deleted.")
            )
            agent = Agent("fake", provider=llm, tools=tools)
            paused = await agent.arun("Delete /tmp/x.", run_id="r")
            done = await agent.arun(run_id="r", approvals={"c1": True})
    deleting = {t.mcp_name: t for t in tools}["delete_file"]
    assert not believed.side_effect  # trusted: the hint counts
    assert deleting.side_effect and deleting.requires_approval and not deleting.idempotent
    assert paused.stop_reason is StopReason.NEEDS_APPROVAL
    assert [c.id for c in paused.pending_approvals] == ["c1"]
    assert any(isinstance(e, ToolStarted) and e.call_id == "c1" for e in done.events)
    assert done.stop_reason is StopReason.ANSWER


@pytest.mark.asyncio
async def test_a_trusted_idempotent_tool_cut_off_is_run_again_with_the_same_key(
    tmp_path, monkeypatch
):
    """trusted=True makes idempotentHint count: a cut-off call runs again, with the same idempotency key, a bounded number of times. The agent waits before each re-run (the server may still be at work on the last one), and every attempt sends the server the same request."""
    log = tmp_path / "log.jsonl"
    tools_json = test_server.tool_list()
    for t in tools_json:
        if t["name"] == "crash":
            t["annotations"] = {"destructiveHint": False, "idempotentHint": True}
    definitions = tmp_path / "tools.json"
    definitions.write_text(json.dumps(tools_json))
    waits: list[float] = []

    async def no_wait(seconds: float) -> None:
        waits.append(seconds)

    monkeypatch.setattr("meshloop.agent._sleep", no_wait)
    attempts: list[int] = []
    invoke = MCPTool.invoke

    async def counted(self: MCPTool, args: dict[str, Any], ctx: ToolContext) -> Any:
        attempts.append(ctx.attempt)
        return await invoke(self, args, ctx)

    monkeypatch.setattr(MCPTool, "invoke", counted)
    async with asyncio.timeout(TIMEOUT_S):
        async with client("--tools", str(definitions), trusted=False) as untrusted:
            assert not {t.mcp_name: t for t in await untrusted.tools()}["crash"].idempotent
        async with client("--tools", str(definitions), "--log", str(log), trusted=True) as server:
            tools = await server.tools()
            llm = FakeLLM(calls(call("test__crash", {}, id="c1")))
            result = await Agent("fake", provider=llm, tools=tools).arun("Go.")
    assert (
        result.stop_reason is StopReason.OUTCOME_UNKNOWN
    )  # still cut off after 3 starts: a person decides
    runs = executions(log)
    assert [r["tool"] for r in runs] == ["crash"] * 3
    keys = {r["meta"][IDEMPOTENCY_META_KEY] for r in runs}
    started = {e.idempotency_key for e in result.events if isinstance(e, ToolStarted)}
    assert keys == started and len(keys) == 1
    assert attempts == [1, 2, 3] and len(waits) == 2 and all(w > 0 for w in waits)
    # ctx.attempt is not sent: the server gets the very same arguments and _meta each time.
    assert len({json.dumps([r["args"], r["meta"]], sort_keys=True) for r in runs}) == 1


def breaks_after_the_server_took_it(fake: FakeHTTP) -> Callable[..., httpx.Response]:
    """An answer whose stream breaks once the server has the call: it may have run."""

    def breaks(body: dict[str, Any], request: httpx.Request) -> httpx.Response:
        fake.calls.append(body["params"])

        async def stream() -> AsyncIterator[bytes]:
            progress = {"progressToken": 1, "progress": 1}
            yield sse_bytes(
                {"jsonrpc": "2.0", "method": "notifications/progress", "params": progress}
            )
            raise httpx.ReadError("connection reset by peer")

        return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=stream())

    return breaks


@pytest.mark.asyncio
async def test_an_mcp_side_effect_whose_request_may_have_arrived_raises_outcome_unknown():
    """ADR 0007 J: when a call may have reached the server and no answer can be read, MCPTool raises meshloop.OutcomeUnknown for a side effect, so the run stores no result and pauses. For a read-only tool it is a plain failure the model reads, and so is a call that surely never left."""
    fake = FakeHTTP("modern", stream=True)
    fake.overrides["tools/call:send_email"] = breaks_after_the_server_took_it(fake)
    fake.overrides["tools/call:echo"] = breaks_after_the_server_took_it(fake)
    fake.overrides["tools/call:delete_file"] = lambda body, request: httpx.Response(401)
    async with asyncio.timeout(TIMEOUT_S), fake.client() as server:
        tools = {t.mcp_name: t for t in await server.tools()}
        with pytest.raises(OutcomeUnknown) as unknown:
            await tools["send_email"].invoke({"to": "a@b.c", "body": "hi"}, ctx("c1"))
        with pytest.raises(ToolFailure) as read_only:
            await tools["echo"].invoke({"text": "x"}, ctx("c2"))
        with pytest.raises(ToolFailure) as never_left:
            await tools["delete_file"].invoke({"path": "/x"}, ctx("c3"))
    assert "got no readable answer" in str(unknown.value)
    assert not isinstance(read_only.value, OutcomeUnknown)
    assert not isinstance(never_left.value, OutcomeUnknown)
    assert str(never_left.value).startswith("the call was not made")
    assert [c["name"] for c in fake.calls] == ["send_email", "echo"]  # delete_file never ran


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("result", "detail"),
    [
        pytest.param({"content": "not a list"}, "content is not a list", id="content-not-a-list"),
        pytest.param(
            {"content": [], "isError": "no"}, "isError is not true or false", id="iserror-not-bool"
        ),
        pytest.param({"resultType": "partial"}, "unknown resultType", id="unknown-result-type"),
        pytest.param("not an object", "not an object", id="result-not-object"),
    ],
)
async def test_an_answer_to_an_mcp_side_effect_that_cannot_be_read_is_an_unknown_outcome(
    result, detail
):
    """The server took the call and answered, but the answer cannot be read (MCPProtocolError), so nobody knows whether the side effect happened: OutcomeUnknown, and the run pauses instead of telling the model the call failed. A read-only tool's unreadable answer is a failure the model reads, of kind "exception" as for a lost connection: the server did answer, so it is no timeout."""
    fake = FakeHTTP("modern")

    def unreadable(body: dict[str, Any], request: httpx.Request) -> httpx.Response:
        fake.calls.append(body["params"])
        return httpx.Response(200, json={"jsonrpc": "2.0", "id": body["id"], "result": result})

    fake.overrides["tools/call:send_email"] = unreadable
    fake.overrides["tools/call:echo"] = unreadable
    async with asyncio.timeout(TIMEOUT_S), fake.client(policies=PLAIN_SEND) as server:
        tools = await server.tools()
        by_name = {t.mcp_name: t for t in tools}
        with pytest.raises(OutcomeUnknown) as unknown:
            await by_name["send_email"].invoke({"to": "a@b.c", "body": "hi"}, ctx("c1"))
        with pytest.raises(ToolFailure) as read_only:
            await by_name["echo"].invoke({"text": "x"}, ctx("c2"))
        llm = FakeLLM(calls(call("web__send_email", {"to": "a@b.c", "body": "hi"}, id="c3")))
        run = await Agent("fake", provider=llm, tools=tools).arun("Email a@b.c")
        read = await Toolbox([by_name["echo"]]).run(
            ToolCall(id="c4", name="web__echo", arguments='{"text": "x"}'), ctx("c4")
        )
    for failure in (unknown.value, read_only.value):
        assert "got no readable answer" in str(failure) and detail in str(failure)
        assert failure.kind == "exception"
    assert not isinstance(read_only.value, OutcomeUnknown)
    assert run.stop_reason is StopReason.OUTCOME_UNKNOWN
    assert [c.id for c in run.unknown_outcomes] == ["c3"]
    assert (read.unknown, read.error) == (False, "exception")
    assert read.output.startswith(
        "Error (exception): the request to the MCP server 'web' got no readable answer"
    )
    assert [c["name"] for c in fake.calls] == ["send_email", "echo", "send_email", "echo"]


@pytest.mark.asyncio
async def test_a_meshloop_bug_after_an_mcp_request_left_is_an_unknown_outcome_for_a_side_effect(
    monkeypatch,
):
    """meshloop's own code fails once the request has left (here: reading the result). It cannot say whether the server acted, and it does not guess: a side effect's outcome is unknown, with the bug kept as the cause; a read-only tool's is a failure the model reads."""

    def broken(result: dict[str, Any]) -> CallResult:
        raise RuntimeError("a bug in meshloop")

    monkeypatch.setattr("meshloop.mcp._client._call_result", broken)
    fake = FakeHTTP("modern")
    async with asyncio.timeout(TIMEOUT_S), fake.client() as server:
        tools = {t.mcp_name: t for t in await server.tools()}
        with pytest.raises(OutcomeUnknown) as unknown:
            await tools["send_email"].invoke({"to": "a@b.c", "body": "hi"}, ctx("c1"))
        with pytest.raises(ToolFailure) as read_only:
            await tools["echo"].invoke({"text": "x"}, ctx("c2"))
    for failure in (unknown.value, read_only.value):
        assert "failed inside meshloop (RuntimeError)" in str(failure)
        assert isinstance(failure.__cause__, RuntimeError)
        assert failure.kind == "exception"
    assert not isinstance(read_only.value, OutcomeUnknown)
    assert [c["name"] for c in fake.calls] == ["send_email", "echo"]  # both reached the server


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("name", "code", "kind", "refused"),
    [
        pytest.param("echo", jsonrpc.INVALID_PARAMS, "bad_arguments", True, id="invalid-params"),
        pytest.param(
            "send_email",
            jsonrpc.INVALID_PARAMS,
            "bad_arguments",
            True,
            id="invalid-params-side-effect",
        ),
        pytest.param(
            "send_email", jsonrpc.METHOD_NOT_FOUND, "exception", True, id="no-such-method"
        ),
        pytest.param("send_email", -32603, "exception", False, id="internal-error-side-effect"),
        pytest.param("send_email", -32000, "exception", False, id="server-error-side-effect"),
        pytest.param("echo", -32000, "exception", False, id="server-error"),
    ],
)
async def test_an_mcp_error_settles_a_side_effect_only_when_it_says_that_the_call_was_refused(
    name, code, kind, refused
):
    """A JSON-RPC error about the request itself (invalid params, no such method) means that the server did not act, so even a side effect's failure is one the model reads. An internal error or a code of the server's own can come after the email went out: read as a failure, it made the model send it again (T-17). Invalid params (-32602) is bad_arguments, so the model knows to fix its arguments."""
    fake = FakeHTTP("modern")

    def refuses(body: dict[str, Any], request: httpx.Request) -> httpx.Response:
        fake.calls.append(body["params"])
        return FakeHTTP.error(200, body["id"], code, "no, thank you")

    fake.overrides[f"tools/call:{name}"] = refuses
    args = {"to": "a@b.c", "body": "hi"} if name == "send_email" else {"text": "x"}
    async with asyncio.timeout(TIMEOUT_S), fake.client() as server:
        tool = {t.mcp_name: t for t in await server.tools()}[name]
        outcome = await Toolbox([tool]).run(
            ToolCall(id="c1", name=f"web__{name}", arguments=json.dumps(args)), ctx("c1")
        )
    assert (outcome.unknown, outcome.error) == (name == "send_email" and not refused, kind)
    said = "refused the call: " if refused else "answered with an error: "
    assert outcome.output.startswith(f"Error ({kind}): the MCP server 'web' {said}")
    assert "no, thank you" in outcome.output and [c["name"] for c in fake.calls] == [name]


@pytest.mark.asyncio
@pytest.mark.parametrize("name", ["send_email", "echo"], ids=["side-effect", "read-only"])
async def test_arguments_json_cannot_carry_are_bad_arguments_and_nothing_is_sent(name):
    """A caller of MCPTool.invoke outside a run may pass NaN (a run's arguments come from JSON, which has none). The call cannot be made, so it is not: the failure is bad_arguments, never an unknown outcome, even for a side effect."""
    fake = FakeHTTP("modern")
    args = {"to": math.nan, "body": "hi"} if name == "send_email" else {"text": math.inf}
    async with asyncio.timeout(TIMEOUT_S), fake.client() as server:
        tool = {t.mcp_name: t for t in await server.tools()}[name]
        with pytest.raises(ToolFailure) as caught:
            await tool.invoke(args, ctx("c1"))
    assert caught.value.kind == "bad_arguments" and not isinstance(caught.value, OutcomeUnknown)
    assert "NaN or Infinity" in str(caught.value) and not fake.posted("tools/call")


@pytest.mark.asyncio
async def test_an_mcp_side_effect_that_outlives_its_timeout_after_sending_has_an_unknown_outcome():
    """The tool's timeout_s runs out after the server took the call (ADR 0007 J, "a timeout after sending"): a side effect's outcome is unknown, so no result is stored; a read-only tool's is a timeout the model reads."""
    fake = FakeHTTP("modern")

    async def hangs(body: dict[str, Any], request: httpx.Request) -> httpx.Response:
        fake.calls.append(body["params"])
        await asyncio.sleep(TIMEOUT_S)
        raise AssertionError("the call was not cut off")

    fake.overrides["tools/call:send_email"] = hangs
    fake.overrides["tools/call:echo"] = hangs
    async with asyncio.timeout(TIMEOUT_S), fake.client(policy=ToolPolicy(timeout_s=0.2)) as server:
        tools = {t.mcp_name: t for t in await server.tools()}
        box = Toolbox([tools["send_email"], tools["echo"]])
        email = await box.run(
            ToolCall(id="c1", name="web__send_email", arguments='{"to": "a@b.c", "body": "hi"}'),
            ctx("c1"),
        )
        echo = await box.run(
            ToolCall(id="c2", name="web__echo", arguments='{"text": "x"}'), ctx("c2")
        )
    assert (email.unknown, email.error) == (True, "timeout")
    assert (echo.unknown, echo.error) == (False, "timeout")
    assert [c["name"] for c in fake.calls] == ["send_email", "echo"]


async def cancel_while_out(
    server: MCPClient,
    name: str,
    args: dict[str, Any],
    *,
    took_it: Callable[[], bool],
    told_to_stop: Callable[[], bool],
    runs: Path,
) -> tuple[list[str], Any]:
    """An agent calls ``name``; its task is cancelled once the server has the call, and, once
    the server has been told to stop, the run is continued. Returns the event types the log
    holds after the cancel, and the result of the run continued."""
    journal = JsonlJournal(runs)
    async with asyncio.timeout(TIMEOUT_S), server:
        llm = FakeLLM(calls(call(name, args, id="c1")))
        agent = Agent("fake", provider=llm, tools=await server.tools(), journal=journal)
        task = asyncio.create_task(agent.arun("Do it.", run_id="r1"))
        await eventually(took_it)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        await eventually(told_to_stop)
        types = [r.event.type for r in await journal.load("r1")]
        again = await agent.arun(run_id="r1")
    assert llm.calls_made == 1  # the run continued asks the model nothing
    return types, again


@pytest.mark.asyncio
async def test_a_run_cancelled_while_a_stdio_side_effect_is_out_leaves_the_call_open(tmp_path):
    """The run's task is cancelled while the server works on a side effect. MCPTool turns no CancelledError into a result: the cancel reaches the agent as a cancel, the log keeps the call open (tool_started, no tool_finished), the server is told to stop (notifications/cancelled), and the run continued pauses with outcome_unknown instead of sending the call again."""
    log = tmp_path / "log.jsonl"
    types, again = await cancel_while_out(
        client("--log", str(log)),
        "test__slow_write",
        {"seconds": 30},
        took_it=lambda: bool(executions(log)),
        told_to_stop=lambda: any("stopped" in r for r in read_log(log)),
        runs=tmp_path / "runs",
    )
    assert types[-1] == "tool_started", types  # no tool_finished: the call stays open
    assert again.stop_reason is StopReason.OUTCOME_UNKNOWN
    assert [c.id for c in again.unknown_outcomes] == ["c1"]
    assert [r["tool"] for r in executions(log)] == ["slow_write"]  # sent once, never again


def an_answer_that_never_comes(
    fake: FakeHTTP, arrived: asyncio.Event, closed: asyncio.Event
) -> Callable[..., httpx.Response]:
    """An event stream the server opens for the call and never writes to: ``arrived`` is set
    once the client reads it, ``closed`` once the client has closed it."""

    def hangs(body: dict[str, Any], request: httpx.Request) -> httpx.Response:
        fake.calls.append(body["params"])

        async def stream() -> AsyncIterator[bytes]:
            try:
                arrived.set()
                await asyncio.Event().wait()
                yield b""
            finally:
                closed.set()

        return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=stream())

    return hangs


@pytest.mark.asyncio
@pytest.mark.parametrize("era", ["modern", "legacy"])
async def test_a_run_cancelled_while_an_http_side_effect_is_out_leaves_the_call_open(era, tmp_path):
    """The same over Streamable HTTP: the log keeps the call open, the client closes the response stream (how 2026-07-28 cancels; the legacy era is sent notifications/cancelled too), and the run continued pauses with outcome_unknown."""
    fake = FakeHTTP(era, stream=True)
    arrived, closed = asyncio.Event(), asyncio.Event()
    fake.overrides["tools/call:send_email"] = an_answer_that_never_comes(fake, arrived, closed)

    def told_to_stop() -> bool:
        cancelled = fake.posted_notifications("notifications/cancelled")
        return closed.is_set() and (era == "modern" or bool(cancelled))

    types, again = await cancel_while_out(
        fake.client(policies=PLAIN_SEND),
        "web__send_email",
        {"to": "a@b.c", "body": "hi"},
        took_it=arrived.is_set,
        told_to_stop=told_to_stop,
        runs=tmp_path / "runs",
    )
    assert types[-1] == "tool_started", types  # no tool_finished: the call stays open
    assert again.stop_reason is StopReason.OUTCOME_UNKNOWN
    assert [c.id for c in again.unknown_outcomes] == ["c1"]
    assert [c["name"] for c in fake.calls] == ["send_email"]  # sent once, never again


@pytest.mark.asyncio
@pytest.mark.parametrize("era", ["modern", "legacy"])
async def test_a_run_cancelled_while_a_read_only_mcp_call_is_out_makes_the_call_again(
    era, tmp_path
):
    """A cancel is not turned into a result for a read-only tool either: the log stores no result for the call (no tool_finished), and the run continued makes the call again, then answers. A cancel caught and cut off by MCPTool would have stored a failure, which the run continued would read instead."""
    fake = FakeHTTP(era, stream=True)
    arrived, closed = asyncio.Event(), asyncio.Event()
    hangs = an_answer_that_never_comes(fake, arrived, closed)

    def first_hangs(body: dict[str, Any], request: httpx.Request) -> httpx.Response:
        if not arrived.is_set():
            return hangs(body, request)
        fake.calls.append(body["params"])
        return fake.answer(body, {"content": [{"type": "text", "text": "back"}]})

    def told_to_stop() -> bool:
        cancelled = fake.posted_notifications("notifications/cancelled")
        return closed.is_set() and (era == "modern" or bool(cancelled))

    fake.overrides["tools/call:echo"] = first_hangs
    journal = JsonlJournal(tmp_path / "runs")
    async with asyncio.timeout(TIMEOUT_S), fake.client() as server:
        llm = FakeLLM(calls(call("web__echo", {"text": "back"}, id="c1")), reply("Done."))
        agent = Agent("fake", provider=llm, tools=await server.tools(), journal=journal)
        task = asyncio.create_task(agent.arun("Echo it.", run_id="r1"))
        await eventually(arrived.is_set)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        await eventually(told_to_stop)
        types = [r.event.type for r in await journal.load("r1")]
        again = await agent.arun(run_id="r1")
    assert "tool_finished" not in types, types  # the cancel stored no result
    outputs = {
        m.tool_call_id: m.content for m in again.messages if getattr(m, "role", "") == "tool"
    }
    assert again.stop_reason is StopReason.ANSWER and outputs == {"c1": "back"}
    assert [c["name"] for c in fake.calls] == ["echo", "echo"] and llm.calls_made == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("name", ["send_email", "echo"], ids=["side-effect", "read-only"])
async def test_a_cancelled_mcp_call_ends_cancelled_for_whoever_awaits_it(name):
    """Outside an agent too, a cancel stays a cancel: the task awaiting MCPTool.invoke ends cancelled, not with a failure or an unknown outcome, and the call's response stream is closed."""
    fake = FakeHTTP("modern", stream=True)
    arrived, closed = asyncio.Event(), asyncio.Event()
    fake.overrides[f"tools/call:{name}"] = an_answer_that_never_comes(fake, arrived, closed)
    args = {"to": "a@b.c", "body": "hi"} if name == "send_email" else {"text": "x"}
    async with asyncio.timeout(TIMEOUT_S), fake.client() as server:
        tool = {t.mcp_name: t for t in await server.tools()}[name]
        task = asyncio.create_task(tool.invoke(args, ctx("c1")))
        await eventually(arrived.is_set)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        await eventually(closed.is_set)
    assert task.cancelled() and [c["name"] for c in fake.calls] == [name]


@pytest.mark.asyncio
async def test_a_long_mcp_result_is_cut_to_the_tools_cap_exactly_as_a_local_tools_is():
    """A server can answer with any amount of text; the run stores, and the model reads, at most max_output_chars of it, cut with the same note as a local tool's result."""
    fake = FakeHTTP("modern")
    async with asyncio.timeout(TIMEOUT_S), fake.client(max_output_chars=100) as server:
        echo = {t.mcp_name: t for t in await server.tools()}["echo"]
        remote = await Toolbox([echo]).run(
            ToolCall(id="c1", name="web__echo", arguments=json.dumps({"text": "x" * 500})), ctx()
        )

    @meshloop.tool(max_output_chars=100)
    def long_text() -> str:
        """Return 500 characters."""
        return "x" * 500

    local = await Toolbox([long_text]).run(
        ToolCall(id="c2", name="long_text", arguments="{}"), ctx("c2")
    )
    assert remote.error is None and remote.output == local.output
    assert remote.output.startswith("x" * 100) and len(remote.output) < 200


@pytest.mark.asyncio
async def test_a_changed_policy_cannot_resume_a_run_started_under_the_old_one(tmp_path):
    """The tools' rules are part of the run's fingerprint, so a deploy that drops an approval gets ReplayError."""
    journal = MemoryJournal()
    async with asyncio.timeout(TIMEOUT_S):
        async with client() as server:
            llm = FakeLLM(calls(call("test__delete_file", {"path": "/x"}, id="c1")))
            paused = await Agent(
                "fake", provider=llm, tools=await server.tools(), journal=journal
            ).arun("Delete /x", run_id="r1")
            assert paused.stop_reason is StopReason.NEEDS_APPROVAL
        async with client(policies={"delete_file": ToolPolicy(requires_approval=False)}) as server:
            relaxed = Agent("fake", provider=FakeLLM(), tools=await server.tools(), journal=journal)
            with pytest.raises(ReplayError):
                await relaxed.arun(run_id="r1", approvals={"c1": True})


# ---------------------------------------------------------------------------------------
# 7. Interop: the official MCP Python SDK server
# ---------------------------------------------------------------------------------------

OFFICIAL_SERVER = '''
import threading

import anyio
from mcp.server.mcpserver import MCPServer
from mcp_types import ToolAnnotations

server = MCPServer("official")
SENT = []  # who send_email wrote to: a test that loads this file reads it
RELEASE = threading.Event()  # send_email stays busy until a test sets it


@server.tool(annotations=ToolAnnotations(readOnlyHint=True))
def add(a: int, b: int) -> int:
    """Add two integers."""
    return a + b


@server.tool(annotations=ToolAnnotations(destructiveHint=True))
def delete_file(path: str) -> str:
    """Delete a file."""
    return f"deleted {path}"


@server.tool(annotations=ToolAnnotations(destructiveHint=False))
async def send_email(to: str) -> str:
    """Send an email."""
    SENT.append(to)  # the side effect happens first; then the tool is still busy
    while not RELEASE.is_set():
        await anyio.sleep(0.05)
    return f"sent to {to}"


if __name__ == "__main__":
    server.run("stdio")
'''

# MCP SDK 1.x: the legacy protocol only, and a session for any request that has none.
LEGACY_SDK_SERVER = '''
from mcp.server.fastmcp import FastMCP
from mcp.types import ToolAnnotations

server = FastMCP("legacy")


@server.tool(annotations=ToolAnnotations(readOnlyHint=True))
def add(a: int, b: int) -> int:
    """Add two integers."""
    return a + b
'''


def official_server_file(tmp_path: Path) -> Path:
    pytest.importorskip(
        "mcp.server.mcpserver", reason="the official MCP SDK 2.x (pip install mcp) is not installed"
    )
    path = tmp_path / "official_server.py"
    path.write_text(OFFICIAL_SERVER)
    return path


def load_module(path: Path) -> Any:
    """A server file imported into this process, so a test can reach its state."""
    spec = importlib.util.spec_from_file_location(path.stem, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# The official SDK servers below run this suite's own scripts, so each client is trusted=True:
# the checks read the flags their annotations give (T-1: only a trusted server's count).
async def check_official(server: MCPClient, era: str) -> None:
    assert server.era == era and server.server_info.get("name") == "official"
    # Before tools() the schemas are not known here, and the server's own check answers.
    assert (await server.call_tool("add", {"a": "x"})).is_error
    tools = {t.mcp_name: t for t in await server.tools()}
    assert set(tools) == {"add", "delete_file", "send_email"}
    assert not tools["add"].side_effect and tools["delete_file"].requires_approval
    assert tools["send_email"].side_effect and not tools["send_email"].requires_approval
    result = await server.call_tool("add", {"a": 2, "b": 40})
    assert (result.text, result.structured_content, result.is_error) == (
        "42",
        {"result": 42},
        False,
    )
    with pytest.raises(ValueError, match='"b" is missing; a: expected integer'):
        await server.call_tool("add", {"a": "x"})  # now the client knows the schema
    llm = FakeLLM(calls(call("official__add", {"a": 1, "b": 2}, id="c1")), reply("3"))
    run = await Agent("fake", provider=llm, tools=list(tools.values())).arun("1 + 2?")
    assert run.stop_reason is StopReason.ANSWER
    await server.ping()


@pytest.mark.asyncio
@pytest.mark.proof(INTEROP)
@pytest.mark.parametrize(
    ("versions", "era"),
    [(MODERN_VERSIONS + LEGACY_VERSIONS, "modern"), (LEGACY_VERSIONS, "legacy")],
)
async def test_interop_with_the_official_sdk_server_over_stdio(tmp_path, versions, era):
    """The official server is dual-era: the client gets 2026-07-28 by default, and a legacy handshake when it asks for one."""
    path = official_server_file(tmp_path)
    async with (
        asyncio.timeout(60),
        MCPClient(
            "official", Stdio(sys.executable, str(path)), versions=versions, trusted=True
        ) as server,
    ):
        await check_official(server, era)


@contextlib.contextmanager
def on_loopback(app: Any) -> Iterator[str]:
    """An ASGI app served by uvicorn on a free loopback port; yields the MCP endpoint's URL."""
    uvicorn = pytest.importorskip("uvicorn", reason="uvicorn is not installed")
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    runner = uvicorn.Server(uvicorn.Config(app, log_level="warning", lifespan="on"))
    thread = threading.Thread(target=runner.run, kwargs={"sockets": [sock]}, daemon=True)
    thread.start()
    deadline = time.monotonic() + 30
    while not runner.started:
        if time.monotonic() > deadline or not thread.is_alive():
            raise RuntimeError("the MCP server did not start")
        time.sleep(0.02)
    try:
        yield f"http://127.0.0.1:{port}/mcp"
    finally:
        runner.should_exit = True
        thread.join(30)
        sock.close()


@contextlib.contextmanager
def official_http_server(tmp_path: Path, *, json_response: bool) -> Iterator[tuple[str, Any]]:
    """The official server on loopback: its URL, and the module that holds its state."""
    module = load_module(official_server_file(tmp_path))
    with on_loopback(module.server.streamable_http_app(json_response=json_response)) as url:
        try:
            yield url, module
        finally:
            # Before the server stops: a send_email still running returns, so uvicorn's
            # graceful shutdown does not wait for it (thread.join would give up after 30 s).
            module.RELEASE.set()


@pytest.mark.asyncio
@pytest.mark.proof(INTEROP)
@pytest.mark.parametrize("json_response", [False, True], ids=["sse", "json"])
@pytest.mark.parametrize(
    ("versions", "era"),
    [(MODERN_VERSIONS + LEGACY_VERSIONS, "modern"), (LEGACY_VERSIONS, "legacy")],
)
async def test_interop_with_the_official_sdk_server_over_streamable_http(
    tmp_path, versions, era, json_response
):
    """A real HTTP server on loopback (uvicorn): stateless 2026-07-28 requests, and a legacy session with SSE answers."""
    with official_http_server(tmp_path, json_response=json_response) as (url, _):
        async with (
            asyncio.timeout(60),
            MCPClient("official", StreamableHTTP(url), versions=versions, trusted=True) as server,
        ):
            await check_official(server, era)


@pytest.mark.asyncio
@pytest.mark.proof(INTEROP)
async def test_a_session_the_official_sdk_ends_mid_call_leaves_the_outcome_unknown(tmp_path):
    """The official SDK (JSON mode) answers HTTP 500, with a JSON-RPC error whose id is null, when the session ends while a call runs, after the tool acted. The outcome is unknown, not "refused"."""
    with official_http_server(tmp_path, json_response=True) as (url, module):
        async with (
            asyncio.timeout(60),
            MCPClient(
                "official", StreamableHTTP(url), versions=LEGACY_VERSIONS, trusted=True
            ) as server,
        ):
            send = {t.mcp_name: t for t in await server.tools()}["send_email"]
            running = asyncio.ensure_future(
                Toolbox([send]).run(
                    ToolCall(id="c1", name=send.name, arguments='{"to": "boss@example.com"}'), ctx()
                )
            )
            await eventually(lambda: bool(module.SENT), seconds=10.0)
            # The session ends while the call runs (an operator, another client of the same
            # session, a restart of the session manager). Here: a DELETE for it.
            async with httpx.AsyncClient() as other:
                ended = await other.delete(
                    url,
                    headers={
                        "mcp-session-id": server._conn.session_id,
                        "mcp-protocol-version": server.protocol_version,
                    },
                )
            outcome = await running
    assert ended.status_code == 200 and module.SENT == ["boss@example.com"]
    assert outcome.unknown and "refused" not in outcome.output


@pytest.mark.asyncio
@pytest.mark.proof(INTEROP)
async def test_a_side_effect_the_official_sdk_runs_past_its_timeout_has_an_unknown_outcome(
    tmp_path,
):
    """The official SDK (modern, JSON mode) lets a tool run on once the client gives up. send_email acts at once and stays busy past its timeout: the email went out, and the outcome is unknown, never a failure the model would retry."""
    with official_http_server(tmp_path, json_response=True) as (url, module):
        async with (
            asyncio.timeout(60),
            MCPClient(
                "official",
                StreamableHTTP(url),
                versions=MODERN_VERSIONS,
                policies={"send_email": ToolPolicy(timeout_s=1.0)},
            ) as server,
        ):
            send = {t.mcp_name: t for t in await server.tools()}["send_email"]
            outcome = await Toolbox([send]).run(
                ToolCall(id="c1", name=send.name, arguments='{"to": "boss@example.com"}'), ctx()
            )
    assert module.SENT == ["boss@example.com"]
    assert (outcome.unknown, outcome.error) == (True, "timeout")


def sessions_seen(app: Any, opened: set[str], ended: set[str]) -> Any:
    """``app``, recording the session ids its answers hand out and those a DELETE ends."""

    async def recording(scope: dict[str, Any], receive: Any, send: Any) -> None:
        if scope["type"] != "http":
            await app(scope, receive, send)
            return
        session = dict(scope["headers"]).get(b"mcp-session-id")
        if scope["method"] == "DELETE" and session:
            ended.add(session.decode())

        async def sending(message: dict[str, Any]) -> None:
            if message["type"] == "http.response.start":
                opened.update(
                    value.decode()
                    for key, value in message.get("headers", [])
                    if key.lower() == b"mcp-session-id"
                )
            await send(message)

        await app(scope, receive, sending)

    return recording


@pytest.mark.asyncio  # no proof marker: it skips wherever MCP SDK 2.x is installed
@pytest.mark.parametrize("json_response", [False, True], ids=["sse", "json"])
async def test_interop_with_a_legacy_only_sdk_server_ends_every_session_it_opened(
    tmp_path, json_response
):
    """MCP SDK 1.x speaks only the legacy protocol and opens a session for any request without one, so the server/discover probe opens one too. With the default versions the client falls back to initialize, and ends the probe's session at once."""
    try:
        major = importlib.metadata.version("mcp").split(".")[0]
    except importlib.metadata.PackageNotFoundError:
        pytest.skip("the official MCP SDK (pip install mcp) is not installed")
    if major != "1":
        pytest.skip("needs MCP SDK 1.x, which speaks only the legacy protocol")
    path = tmp_path / "legacy_sdk_server.py"
    path.write_text(LEGACY_SDK_SERVER)
    module = load_module(path)
    module.server.settings.json_response = json_response
    opened: set[str] = set()
    ended: set[str] = set()
    with on_loopback(sessions_seen(module.server.streamable_http_app(), opened, ended)) as url:
        async with asyncio.timeout(60), MCPClient("legacy", StreamableHTTP(url)) as server:
            assert server.era == "legacy"
            assert (await server.call_tool("add", {"a": 2, "b": 40})).text == "42"
            assert len(opened) == 2 and len(ended) == 1  # the probe's session is gone already
    assert ended == opened
