"""OpenTelemetry traces and metrics for meshloop runs (Layer 8, observability).

A run's trace is computed from its log, like everything else in meshloop. One pure fold,
``_Trace``, turns records into spans, and it is used in two ways:

* Live: put ``OpenTelemetryHooks`` in ``Agent(hooks=[...])``. Each record becomes spans the
  moment it is stored.
* After the fact: ``export_run(records)`` turns a stored log into a trace.

Both run the same fold over the same records, so with the same settings they emit the same
spans. A proof test checks this through the OpenTelemetry SDK, across a pause and a resume in a
new process. Every time comes from the log: a record's ``at``, a model request's record, a
reply's ``latency_ms`` and a tool's ``duration_ms``. The clock is never read when spans are
sent, so an export a year later gives the same trace.

The spans follow the OpenTelemetry GenAI semantic conventions, as of semantic conventions
1.41.0 (``SCHEMA_URL``). All the spans of a run are in one trace, and its id is derived from
the run id and the run's nonce (``run_trace_id``)::

    run                     the root: zero-length, at the run's start
      invoke_agent          segment 1: the run, until it pauses, its provider fails, or it ends
        chat <model>            one per model request: answered, failed, or cut off
        execute_tool <tool>     one per tool result, and one per attempt that was cut off
      invoke_agent          segment 2: the run after a person answered
        ...

The run span has the ids of the run's context, which every process derives from the log, so
segments sent by any process, hours later, hang from it. Backends need such a root: Langfuse
builds the trace from it, and LangSmith drops a span whose parent never arrives (it is marked
``langsmith.is_root``). The process that sees the run begin sends it. Only when the log shows
that a process was cut off in the middle of a segment, or stopped at a provider outage, does
the one that goes on with the run send it again, with the same ids, time and attributes: the
first may have died unsent.

A pause (``needs_approval``, ``outcome_unknown``) ends a segment, and the resume starts the
next one in the same trace, however many hours and processes later. So does a model call that
failed in a way that may pass (``provider_unavailable``): the run stays open until a later
``arun`` asks again. Approval and outcome requests, decisions and reports, and cancel requests
are events on the segment spans. Money is read from the SDK's own fold (``RunState``), never
summed here: a segment's ``meshloop.usage.cost_usd`` is what the run spent during it, the
reservations of model calls with no reply included, so a run's segments add up to its
``RunResult.cost_usd``. The keys backends read money from, ``gen_ai.usage.cost`` and
``operation.cost``, are on the ``chat`` spans only, each with what its call cost, reservations
included. So a backend's sum over a trace is the run's cost too, and counts nothing twice.
``adr/0004-opentelemetry.md`` explains why.

Message content is recorded only with ``capture_content=True``: prompts, replies, tool
arguments and results, and error texts. Each content attribute is then cut to
``max_content_chars`` characters. The message attributes stay valid JSON. Tool arguments and
results are plain text, and a cut one ends with a note of its full length.

Sampling: the segments hang from a context that stands for the whole run, marked sampled,
so a ``ParentBased`` sampler keeps every segment whatever its root sampler says; the run span
is a root, so that sampler decides it. To keep a share of runs, give the hook (and
``export_run``) a tracer provider of its own that samples on the trace id,
``TracerProvider(sampler=TraceIdRatioBased(r))``. A run is then kept or dropped whole, run
span included, in every process, since all its spans share one trace id. Setting
``remote_parent_sampled`` on the service's main provider would do the same, but it would also
change the sampling of every other span in the service whose parent came from outside.

``opentelemetry-api`` is an optional dependency (``pip install 'meshloop[otel]'``). This module
imports without it. Making a hook, or exporting, raises ``ConfigError`` when it is missing.
"""

from __future__ import annotations

import contextlib
import hashlib
import inspect
import json
import logging
import math
import threading
from collections import OrderedDict
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal, TypeGuard, assert_never

from .agent import CANCELLED_INSIDE, MODEL_ATTEMPTS, Hooks
from .context import COMPACTION_ATTEMPTS, with_summary
from .errors import ConfigError, LogError
from .events import (
    AnswerRejected,
    ApprovalDecided,
    ApprovalRequested,
    CancelRequested,
    CompactionFailed,
    CompactionRequested,
    ContextCompacted,
    Event,
    LimitsRaised,
    ModelFailed,
    ModelRequested,
    ModelResponded,
    OutcomeRequested,
    Record,
    RunFinished,
    RunPaused,
    RunStarted,
    StopRequested,
    ToolFinished,
    ToolOutputStored,
    ToolStarted,
)
from .journal import Journal
from .providers import PRESETS
from .state import RunState
from .types import (
    AssistantMessage,
    Message,
    StopReason,
    SystemMessage,
    ToolMessage,
    Usage,
    UserMessage,
    clean_text,
)

if TYPE_CHECKING:
    from opentelemetry.metrics import Histogram, MeterProvider
    from opentelemetry.trace import Span, Tracer, TracerProvider

__all__ = [
    "DEFAULT_MAX_CONTENT_CHARS",
    "DEFAULT_MAX_RUNS",
    "SCHEMA_URL",
    "SEMCONV_VERSION",
    "OpenTelemetryHooks",
    "export_run",
    "run_trace_id",
]

SEMCONV_VERSION = "1.41.0"
SCHEMA_URL = f"https://opentelemetry.io/schemas/{SEMCONV_VERSION}"
DEFAULT_MAX_CONTENT_CHARS = 8192
DEFAULT_MAX_RUNS = 1000
# Apart from the notes, which max_runs bounds: a max_runs set too low makes a hook let go of
# runs in flight and pick them up again, and that must not look like a process that was killed.
TRACED_RUNS_REMEMBERED = 10_000  # a trace id each: about a megabyte
MIN_CONTENT_CHARS = 128  # below this a cut text is mostly the note that says it was cut
MIN_API_VERSION = (1, 30)  # the first opentelemetry-api with histogram bucket advice

# The bucket boundaries the GenAI conventions recommend for each histogram.
TOKEN_BUCKETS: tuple[float, ...] = (
    1, 4, 16, 64, 256, 1024, 4096, 16384, 65536, 262144, 1048576, 4194304, 16777216, 67108864
)  # fmt: skip
DURATION_BUCKETS: tuple[float, ...] = (
    0.01, 0.02, 0.04, 0.08, 0.16, 0.32, 0.64, 1.28, 2.56, 5.12, 10.24, 20.48, 40.96, 81.92
)  # fmt: skip

# A run that stops for one of these did not do its job: the segment it ends has status ERROR,
# with the stop reason as error.type. A refusal is one (the run gave no answer; error.type
# tells it from a failure), and so is a provider outage, whose segment ends while the run stays
# open. A pause, a cancel by the caller and an answer are not. A test walks every StopReason,
# so one added later cannot go unclassified (rule R4).
FAILED_STOPS = frozenset(
    {
        StopReason.ERROR,
        StopReason.MAX_TURNS,
        StopReason.MAX_TOKENS,
        StopReason.BUDGET,
        StopReason.LOOP_DETECTED,
        StopReason.REFUSED,
        StopReason.PROVIDER_UNAVAILABLE,
        StopReason.CONTEXT_FULL,
        StopReason.MAX_TOOL_CALLS,
    }
)
# Tool results that did not come from running the tool: they get a span, but no duration.
_NOT_RUN = frozenset({"denied", "blocked"})
# Tool results only a tool the agent has can give, so the name in them is a real tool's: the
# toolbox found it (a result, a timeout, an exception, arguments it refused), or a person
# denied it (only a tool that needs approval is asked about). An unknown tool, and a call a
# before_tool hook blocked (hooks run before the name is looked up), may carry any name. So
# may the agent's own record of a task that ended without a result (CANCELLED_INSIDE), and
# its bad_arguments result for the last call of a reply that was cut off (Turn.cut_short),
# which it never runs (see _Trace._cut_by_limit).
_KNOWN_TOOL: frozenset[str | None] = frozenset(
    {None, "timeout", "exception", "bad_arguments", "denied"}
)
_CUT_OFF = "cut_off"  # error.type of an attempt a crash or a timeout cut off
_PROVIDER_ERROR = "provider_error"  # error.type of a failed model call with no HTTP status
_LABEL_CHARS = 256  # names, ids and finish reasons from a model or a server are cut to this
_MAX_NS = 2**63  # times are nanoseconds in 64 bits: up to the year 2262
_MAX_SECONDS = _MAX_NS / 1e9

# Attribute names. gen_ai.* and error.type are the GenAI conventions; meshloop.* are ours.
_OPERATION = "gen_ai.operation.name"
_PROVIDER = "gen_ai.provider.name"
_REQUEST_MODEL = "gen_ai.request.model"
_RESPONSE_MODEL = "gen_ai.response.model"
_FINISH_REASONS = "gen_ai.response.finish_reasons"
_INPUT_TOKENS = "gen_ai.usage.input_tokens"
_OUTPUT_TOKENS = "gen_ai.usage.output_tokens"
_CACHE_READ_TOKENS = "gen_ai.usage.cache_read.input_tokens"
_CACHE_WRITE_TOKENS = "gen_ai.usage.cache_creation.input_tokens"
_CONVERSATION = "gen_ai.conversation.id"
_AGENT_NAME = "gen_ai.agent.name"
_TOOL_NAME = "gen_ai.tool.name"
_TOOL_CALL_ID = "gen_ai.tool.call.id"
_TOOL_TYPE = "gen_ai.tool.type"
_TOOL_ARGUMENTS = "gen_ai.tool.call.arguments"
_TOOL_RESULT = "gen_ai.tool.call.result"
_INPUT_MESSAGES = "gen_ai.input.messages"
_OUTPUT_MESSAGES = "gen_ai.output.messages"
_SYSTEM = "gen_ai.system_instructions"
_TOKEN_TYPE = "gen_ai.token.type"
_ERROR_TYPE = "error.type"
_RUN_ID = "meshloop.run.id"
_SEGMENT = "meshloop.run.segment"
_CONTINUED = "meshloop.run.continued"
_STOP_REASON = "meshloop.run.stop_reason"
_TURN = "meshloop.turn"
_COST = "meshloop.usage.cost_usd"
# The part of a segment's cost that is reservations: model calls with no reply (ADR 0007 A).
# Named after RunState.reserved_usd, which it is read from, and kept next to cost_usd, of which
# it is a part, so one namespace holds the money.
_RESERVED = "meshloop.usage.reserved_usd"
_LOST = "meshloop.model.lost_attempts"  # model attempts that may be billed and left no reply
_RETRYABLE = "meshloop.model.retryable"  # a failed model call that trying again may fix
_CACHE_SAFE = "meshloop.prompt.cache_safe"
# On the span of a call that asks for a summary (ADR 0011): that it does, and, once there is a
# summary, the last turn it stands for.
_COMPACTION = "meshloop.compaction"
_COMPACTED_THROUGH = "meshloop.compaction.through_turn"
_ATTEMPT = "meshloop.tool.attempt"
_APPROVED = "meshloop.approval.approved"
_TRUNCATED = "meshloop.content.truncated"
# LangSmith keeps a span whose parent never arrives only once some span says it is the root.
_IS_ROOT = "langsmith.is_root"
# What a model call cost, under the names backends read money from: gen_ai.usage.cost
# (Langfuse, which documents a cost on generations only) and operation.cost (Logfire). Neither
# is in the GenAI conventions. Only chat spans carry them, never segments, so a backend that
# sums them over a trace gets RunResult.cost_usd, reservations included, and counts no call
# twice (default taken 2026-12-26, owner to confirm; see ADR 0004).
_BACKEND_COSTS = ("gen_ai.usage.cost", "operation.cost")
_RUN_SPAN = "run"  # the name of the run span, followed by the agent's name when it has one

# Span events on a segment's invoke_agent span.
APPROVAL_REQUESTED = "meshloop.approval.requested"
APPROVAL_DECIDED = "meshloop.approval.decided"
OUTCOME_REQUESTED = "meshloop.outcome.requested"
OUTCOME_REPORTED = "meshloop.outcome.reported"
CANCEL_REQUESTED = "meshloop.cancel.requested"

_log = logging.getLogger("meshloop.otel")

AttributeValue = str | bool | int | float | tuple[str, ...]
Attributes = dict[str, AttributeValue]


def run_trace_id(run_id: str, nonce: str) -> str:
    """The trace id of a run, as 32 lowercase hex digits.

    ``nonce`` is the one in the run's ``run_started`` event (``log[0].event.nonce``). Every run
    the agent starts gets a random nonce, so there is no default: an id made without it
    belongs to no run. The id is the same in every process and every export of the run, and
    the log alone gives it, for example to link a run to its trace. Needs no OpenTelemetry
    package.

    How it is computed, for code in other languages: take the JSON array
    ``["meshloop/otel/trace/v1", run_id, nonce]`` with no spaces, and every character outside
    ASCII written as a ``\\uXXXX`` escape in lowercase hex (a UTF-16 surrogate pair above
    U+FFFF). That is what Python's ``json.dumps(..., separators=(",", ":"))`` writes. Hash its
    bytes with SHA-256 and read the first 16 bytes as a big-endian number. An id of 0 becomes 1.
    """
    trace_id, _ = _run_ids(run_id, nonce)
    return f"{trace_id:032x}"


def _run_ids(run_id: str, nonce: str) -> tuple[int, int]:
    """(trace id, span id) of the run's context: the first 24 bytes of a SHA-256 of the JSON
    array ``["meshloop/otel/trace/v1", run_id, nonce]``. JSON keeps the parts apart, as in
    ``tools.idempotency_key``; zero is not a valid id, so it becomes 1. Changing any of this
    splits every run in progress during a deploy over two traces: a test pins the values."""
    parts = json.dumps(["meshloop/otel/trace/v1", run_id, nonce], separators=(",", ":"))
    digest = hashlib.sha256(parts.encode()).digest()
    return int.from_bytes(digest[:16], "big") or 1, int.from_bytes(digest[16:24], "big") or 1


# ---- settings ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class _Settings:
    capture_content: bool
    max_content_chars: int
    agent_name: str | None
    provider_name: str | None


def _check_settings(
    *,
    capture_content: object,
    max_content_chars: object,
    agent_name: object,
    provider_name: object,
) -> _Settings:
    """The settings, or ``ConfigError`` before anything is traced. Values are never quoted
    back, since a misplaced secret could be one of them."""
    if not isinstance(capture_content, bool):
        raise ConfigError(
            f"capture_content must be True or False, not {type(capture_content).__name__}: "
            "a truthy value must not turn on the recording of prompts and replies"
        )
    if (
        not isinstance(max_content_chars, int)
        or isinstance(max_content_chars, bool)
        or max_content_chars < MIN_CONTENT_CHARS
    ):
        raise ConfigError(
            f"max_content_chars must be a whole number of at least {MIN_CONTENT_CHARS}"
        )
    names: dict[str, str | None] = {}
    for key, value in (("agent_name", agent_name), ("provider_name", provider_name)):
        if value is not None and (not isinstance(value, str) or not value.strip()):
            raise ConfigError(f"{key} must be a non-empty string, or None")
        names[key] = _label(value.strip()) if isinstance(value, str) else None
    return _Settings(
        capture_content, max_content_chars, names["agent_name"], names["provider_name"]
    )


# ---- the optional dependency --------------------------------------------------------------


def _require_otel() -> None:
    """Raise ``ConfigError`` unless a usable ``opentelemetry-api`` is installed."""
    try:
        from opentelemetry.version import __version__
    except ImportError as exc:
        raise ConfigError(
            "meshloop.otel needs the OpenTelemetry API: pip install 'meshloop[otel]'"
        ) from exc
    try:
        found = tuple(int(part) for part in __version__.split(".")[:2])
    except ValueError:
        return  # a version string we cannot read: let the API itself decide
    if found < MIN_API_VERSION:
        wanted = ".".join(map(str, MIN_API_VERSION))
        raise ConfigError(
            f"meshloop.otel needs opentelemetry-api {wanted} or newer, found {__version__}: "
            "pip install 'meshloop[otel]'"
        )


def _tracer(tracer_provider: TracerProvider | None) -> Tracer:
    from opentelemetry import trace

    from . import __version__

    try:
        return trace.get_tracer("meshloop", __version__, tracer_provider, schema_url=SCHEMA_URL)
    except Exception as exc:  # anything without a working get_tracer
        raise ConfigError("tracer_provider must be an OpenTelemetry TracerProvider") from exc


def _histograms(meter_provider: MeterProvider | None) -> tuple[Histogram, Histogram]:
    """The two GenAI client histograms: token usage and operation duration."""
    from opentelemetry import metrics

    from . import __version__

    try:
        meter = metrics.get_meter("meshloop", __version__, meter_provider, schema_url=SCHEMA_URL)
        tokens = meter.create_histogram(
            "gen_ai.client.token.usage",
            unit="{token}",
            description="Number of input and output tokens used.",
            explicit_bucket_boundaries_advisory=TOKEN_BUCKETS,
        )
        duration = meter.create_histogram(
            "gen_ai.client.operation.duration",
            unit="s",
            description="GenAI operation duration.",
            explicit_bucket_boundaries_advisory=DURATION_BUCKETS,
        )
    except Exception as exc:  # anything without a working get_meter
        raise ConfigError("meter_provider must be an OpenTelemetry MeterProvider") from exc
    return tokens, duration


# ---- content: opt-in and bounded --------------------------------------------------------------
#
# Content costs about what fits in max_content_chars, whatever the size of the conversation:
# messages are read newest first and only as far as the limit, a message is measured by the
# length of its texts before it is encoded, and a text is made encodable (clean_text) only
# for the part that is kept.


def _label(text: str) -> str:
    """A name or id for a span name or attribute: encodable, at most ``_LABEL_CHARS`` long.
    A model can invent a tool name of any length; this keeps it from bloating every span."""
    return _cut(text, _LABEL_CHARS)[0]


def _cut(text: str, cap: int) -> tuple[str, bool]:
    """``text``, made encodable (``clean_text``), in at most ``cap`` characters, and whether it
    was cut. A cut text ends with a note of its full length, and is exactly ``cap`` characters
    long, so the result never gets shorter as ``cap`` grows. Only what is kept is cleaned: a
    huge text costs what fits."""
    if len(text) <= cap:
        whole = clean_text(text)
        if len(whole) <= cap:
            return whole, False
    note = f"...[{len(text)} characters, cut]"
    if cap < len(note):
        return clean_text(text[:cap])[:cap], True
    keep = cap - len(note)
    return clean_text(text[:keep])[:keep] + note, True


# Keys whose text came from a model, a tool or a person: cut when a message must shrink.
_TEXT_KEYS = frozenset({"content", "arguments", "response", "name", "id"})


def _cut_texts(item: dict[str, Any], cap: int) -> dict[str, Any]:
    """A copy of a message or part, encodable, with every text in it cut to ``cap``."""
    out: dict[str, Any] = {}
    for key, value in item.items():
        if key == "parts" and isinstance(value, list):
            out[key] = [_cut_texts(part, cap) for part in value]
        elif isinstance(value, str):
            out[key] = _cut(value, cap)[0] if key in _TEXT_KEYS else clean_text(value)
        else:
            out[key] = value
    return out


def _clean(value: Any) -> Any:
    """``value`` with every string in it made encodable."""
    if isinstance(value, str):
        return clean_text(value)
    if isinstance(value, dict):
        return {key: _clean(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_clean(item) for item in value]
    return value


def _text_size(value: object) -> int:
    """How many characters the strings in ``value`` hold. Its JSON is always longer (every
    string gets quotes), so this tells that an item cannot fit without encoding it."""
    if isinstance(value, str):
        return len(value)
    size = 0
    if isinstance(value, dict):
        for key, item in value.items():
            size += len(key) + (len(item) if isinstance(item, str) else _text_size(item))
    elif isinstance(value, list):
        for item in value:
            size += len(item) if isinstance(item, str) else _text_size(item)
    return size


def _dump(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def _encoded(value: Any) -> str:
    """``value`` as compact JSON with every string in it encodable. Most text already is, so
    it is encoded as it is and cleaned only when the result cannot be written as UTF-8."""
    piece = _dump(value)
    if not piece.isascii():
        try:
            piece.encode("utf-8")
        except UnicodeEncodeError:  # a lone surrogate: JSON keeps it as it is
            piece = _dump(_clean(value))
    return piece


def _json_newest(newest_first: Iterable[dict[str, Any]], limit: int) -> tuple[str | None, bool]:
    """A JSON array of at most ``limit`` characters, and whether anything was left out or
    cut. The items come newest first and stay in their own order in the array. The newest
    are kept whole, as many as fit. When not even the newest fits, its texts are cut until it
    does. None when not even its bare shape fits. Items are read only as far as needed, and
    one that is too long by its texts alone is never encoded, so a long conversation, or one
    huge old message, costs what fits in the limit."""
    kept: list[str] = []
    size = 2  # the brackets
    newest: dict[str, Any] | None = None
    for item in newest_first:
        newest = item if newest is None else newest
        comma = 1 if kept else 0
        if size + comma + _text_size(item) >= limit:  # its JSON is longer still
            break
        piece = _encoded(item)
        if size + comma + len(piece) > limit:
            break
        kept.append(piece)
        size += comma + len(piece)
    else:  # everything fits
        return ("[" + ",".join(reversed(kept)) + "]", False) if size <= limit else (None, True)
    if kept or newest is None:
        return "[" + ",".join(reversed(kept)) + "]", True
    best: str | None = None
    low, high = 0, limit
    while low <= high:  # the longest text cap at which the newest item fits
        cap = (low + high) // 2
        text = "[" + _dump(_cut_texts(newest, cap)) + "]"
        if len(text) <= limit:
            best, low = text, cap + 1
        else:
            high = cap - 1
    return best, True


# Messages in the GenAI conventions' JSON shape (role and parts). The texts stay as the log
# holds them; _json_newest cleans what it keeps.


def _text_part(text: str) -> dict[str, Any]:
    return {"type": "text", "content": text}


def _user_message(text: str) -> dict[str, Any]:
    return {"role": "user", "parts": [_text_part(text)]}


def _tool_message(call_id: str, output: str) -> dict[str, Any]:
    part = {"type": "tool_call_response", "id": call_id, "response": output}
    return {"role": "tool", "parts": [part]}


def _message(message: Message) -> dict[str, Any]:
    """One message in the GenAI conventions' JSON shape."""
    match message:
        case SystemMessage() | UserMessage():
            return {"role": message.role, "parts": [_text_part(message.content)]}
        case ToolMessage():
            return _tool_message(message.tool_call_id, message.content)
        case AssistantMessage():
            return {"role": "assistant", "parts": _assistant_parts(message)}


# Reading a log, the call that writes a summary (ADR 0011) is a model call like any other: it is
# asked for, and it ends in a reply or a failure.
_Asked = ModelRequested | CompactionRequested
_Answered = ModelResponded | ContextCompacted
_Failure = ModelFailed | CompactionFailed


def _sent_newest_first(state: RunState) -> Iterator[dict[str, Any]]:
    """What the model call in the air was sent, as ``RunState.request_messages`` gives it (the
    input, the summary a compacted run has, then each reply and its results in the order the
    model asked for them), newest first and in the GenAI shape. Made one message at a time, as
    ``_json_newest`` reads them. A summary call was sent one message more, its instruction,
    which is a setting of the agent and not in the log."""
    asked, compacted = state.pending_compaction, state.compaction_for(len(state.turns) + 1)
    end = asked.through_turn if asked is not None else len(state.turns)
    start = compacted.through_turn if compacted is not None else 0
    for turn in reversed(state.turns[start:end]):
        if turn.feedback is not None:
            yield _user_message(turn.feedback)
        for call in reversed(turn.calls):
            result = turn.results.get(call.id)
            if result is not None:
                yield _tool_message(call.id, result.output)
        yield _message(turn.response.message)
    if state.started is not None:
        task = state.started.input
        yield _user_message(task if compacted is None else with_summary(task, compacted))


def _assistant_parts(message: AssistantMessage) -> list[dict[str, Any]]:
    """A reply's text and tool calls. Arguments stay the exact text the model wrote, which is
    JSON: parsing and re-encoding could change it."""
    parts = [_text_part(message.content)] if message.content else []
    parts += [
        {"type": "tool_call", "id": c.id, "name": c.name, "arguments": c.arguments}
        for c in message.tool_calls
    ]
    return parts


class _Content:
    """Content attributes for one span, each within the limit, and whether any was cut."""

    def __init__(self, limit: int) -> None:
        self.limit = limit
        self.attributes: Attributes = {}

    def text(self, key: str, text: str) -> None:
        self.put(key, *_cut(text, self.limit))

    def items(self, key: str, newest_first: Iterable[dict[str, Any]]) -> None:
        self.put(key, *_json_newest(newest_first, self.limit))

    def put(self, key: str, value: str | None, cut: bool) -> None:
        if value is not None:
            self.attributes[key] = value
        if cut:
            self.attributes[_TRUNCATED] = True


# ---- the fold: records in, span operations out (pure) ---------------------------------------


@dataclass(frozen=True, slots=True)
class _RunSpan:
    """Send the run span: the trace's root, zero-length at the run's start, with the run
    context's own ids, so every segment of the run hangs from it in every process."""

    name: str
    at_ns: int
    attributes: Attributes


@dataclass(frozen=True, slots=True)
class _Open:
    """Start the root span of a segment (``invoke_agent``)."""

    name: str
    start_ns: int
    attributes: Attributes


@dataclass(frozen=True, slots=True)
class _Leaf:
    """A whole child span of the open segment: a model call or a tool call."""

    name: str
    kind: Literal["client", "internal"]
    start_ns: int
    end_ns: int
    attributes: Attributes
    error: str | None = None  # error.type; the span's status is ERROR when it is set
    description: str | None = None  # the status description (content: opt-in)
    measured: bool = False  # recorded in gen_ai.client.operation.duration
    tokens: tuple[int, int] | None = None  # (input, output) for gen_ai.client.token.usage


@dataclass(frozen=True, slots=True)
class _Mark:
    """A span event on the open segment."""

    name: str
    time_ns: int
    attributes: Attributes


@dataclass(frozen=True, slots=True)
class _Close:
    """End the open segment."""

    end_ns: int
    attributes: Attributes
    error: str | None = None
    description: str | None = None


_Op = _RunSpan | _Open | _Leaf | _Mark | _Close


@dataclass(slots=True)
class _Totals:
    """Token counts of the replies under one segment's span. Unknown, and then left out,
    once one of them came without counts (``usage`` None): a sum without it would pass for
    the whole. Money is not summed here: a segment reads it from the fold (``_Money``)."""

    calls: int = 0
    known: bool = True
    input: int = 0
    output: int = 0
    cache_read: int = 0
    cache_write: int = 0

    def add(self, usage: Usage | None) -> None:
        self.calls += 1
        if usage is None:
            self.known = False
            return
        self.input += usage.input_tokens
        self.output += usage.output_tokens
        self.cache_read += usage.cache_read_tokens
        self.cache_write += usage.cache_write_tokens

    def attributes(self) -> Attributes:
        if not self.calls or not self.known:
            return {}
        return {
            _INPUT_TOKENS: self.input,
            _OUTPUT_TOKENS: self.output,
            _CACHE_READ_TOKENS: self.cache_read,
            _CACHE_WRITE_TOKENS: self.cache_write,
        }


@dataclass(frozen=True, slots=True)
class _Money:
    """What the SDK's fold says a run has spent at one point in its log (rule R5: readers
    take money from ``RunState``, never from sums of their own): ``cost_usd``, the part of it
    that is reservations (``reserved_usd``), and whether the cost is known (``cost_known``)."""

    cost: float = 0.0
    reserved: float = 0.0
    known: bool = True

    @classmethod
    def of(cls, state: RunState) -> _Money:
        return cls(state.cost_usd, state.reserved_usd, state.cost_known)


def _cost(event: _Answered | CompactionFailed) -> float | None:
    cost = event.cost_usd
    return cost if cost is not None and math.isfinite(cost) and cost >= 0 else None


def _replied(event: _Failure) -> TypeGuard[CompactionFailed]:
    """Whether a failed call had a reply all the same: one that was no usable summary."""
    return isinstance(event, CompactionFailed) and event.replied


def _reply_attributes(event: _Answered | CompactionFailed) -> dict[str, Any]:
    """What a reply says it used and cost, and which model wrote it."""
    attributes: dict[str, Any] = {}
    usage, cost = event.usage, _cost(event)
    if usage is not None:  # None: the provider reported no counts, which is not zero
        attributes[_INPUT_TOKENS] = usage.input_tokens
        attributes[_OUTPUT_TOKENS] = usage.output_tokens
        attributes[_CACHE_READ_TOKENS] = usage.cache_read_tokens
        attributes[_CACHE_WRITE_TOKENS] = usage.cache_write_tokens
    if event.model:
        attributes[_RESPONSE_MODEL] = _label(event.model)
    if cost is not None:
        attributes[_COST] = cost
    return attributes


def _backend_costs(cost: float | None) -> Attributes:
    """A model call's cost under each key a backend reads. None when the log cannot tell it:
    then no key is sent, since absent means unknown and 0 would mean free."""
    return dict.fromkeys(_BACKEND_COSTS, cost) if cost is not None else {}


def _time_ns(record: Record) -> int | None:
    """When the record was written, in nanoseconds, or None when it says nothing: ``at`` is
    optional in the log (the agent always writes it; a log from before it, or from another
    writer, may not). ``LogError`` for a time no clock gives: no span can be placed there."""
    at = record.at
    if at is None:
        return None
    if not math.isfinite(at) or not 0 <= at < _MAX_SECONDS:
        raise LogError(
            f"record {record.seq} ({record.event.type}) has a timestamp no clock gives "
            f"({at}), so its spans cannot be placed in time"
        )
    return round(at * 1e9)


def _span_ns(milliseconds: float, record: Record, field_name: str) -> int:
    """A recorded duration in nanoseconds. ``LogError`` when it is no duration: negative, not
    a number, or longer than 64-bit nanoseconds can hold."""
    nanoseconds = milliseconds * 1e6
    if not (math.isfinite(nanoseconds) and 0 <= nanoseconds < _MAX_NS):
        raise LogError(f"record {record.seq} ({record.event.type}) has {field_name} {milliseconds}")
    return round(nanoseconds)


# The prefix providers.resolve reads besides its presets: "anthropic/<model>" is Claude
# through Anthropic's own Messages API (providers.AnthropicProvider), not a preset.
_ANTHROPIC = "anthropic"


def _split_model(model: str) -> tuple[str | None, str]:
    """(provider, model as sent) for an agent's model string, as ``providers.resolve`` splits
    it. With a preset or ``anthropic/``, the model is sent without its prefix:
    ``"groq/llama-3.3-70b-versatile"`` goes to Groq as ``"llama-3.3-70b-versatile"``, and
    ``"anthropic/claude-sonnet-5"`` to Anthropic as ``"claude-sonnet-5"``. Any other string is
    sent as written. The log holds only the string, not whether the agent was given
    ``provider=`` or ``base_url=`` (which send it as written): ``provider_name=`` says so."""
    prefix, _, rest = model.partition("/")
    if rest and (prefix in PRESETS or prefix == _ANTHROPIC):
        return prefix, rest
    return None, model


class _Trace:
    """The spans of one run, computed record by record from its log.

    Pure: no OpenTelemetry, no clock, no I/O. ``apply`` folds one record and returns the
    span operations it causes; equal logs give equal operations. With ``emit=False`` it only
    folds, to rebuild the state of a run from records another process already traced.

    A segment starts with the run, or with the first record after a pause, and ends with
    ``run_finished``, with the last approval or outcome request of a pause, or with a model
    failure that leaves the run open (``provider_unavailable``). The last request of a pause
    is known at once when no later call of the turn could still be asked about; otherwise it
    is known at the ``run_paused`` that follows (in an older log, at the next record that is
    not a request, or at ``finish``). A resume that decided only some calls asks nothing new:
    there ``run_paused`` itself is the end.

    ``_record`` has a case for every event type, and mypy checks that none is missing: a
    reader classifies every event (rule R4).
    """

    def __init__(self, run_id: str, settings: _Settings) -> None:
        self.run_id = run_id
        self.run_label = clean_text(run_id)
        self.settings = settings
        self.state = RunState()  # the SDK's own fold: it refuses a log no run could write
        self.trace_id = 0
        self.span_id = 0  # of the run's context, the parent of every segment
        self.run_ns = 0  # when the run began: the time of its run span
        self.run_span_sent = False  # by the process that holds this fold
        self.provider = settings.provider_name or "_OTHER"
        self.model = ""
        self.segment = 0
        self.phase: Literal["none", "open", "pausing"] = "none"
        self.pause: StopReason | None = None  # while pausing: the reason the segment will end
        self.emitting = False  # this object emitted the current segment's _Open
        self.end_ns = 0  # the latest time in the current segment
        self.clock_ns = 0  # the latest time any record gave: where one without a time goes
        self.totals = _Totals()  # tokens of the replies emitted under the current segment
        self.base = _Money()  # what the run had spent when the current segment began
        self.lost = 0  # model attempts lost under the current segment
        self.call_base = 0.0  # what the run had spent before the model call in flight
        self.request_ns = 0  # when the model call in flight was requested
        self.request_timed = False  # that request's record had a time of its own
        self.starts: dict[str, list[int]] = {}  # this turn: call id -> its tool_started times
        self.cut_off: set[tuple[str, int]] = set()  # (call id, attempt) given a cut-off span
        self._system: tuple[str | None, bool] | None = None  # see _system_instructions

    @property
    def finished(self) -> bool:
        return self.state.finished is not None

    def apply(self, record: Record, *, emit: bool) -> list[_Op]:
        """Fold one record. ``LogError`` when it cannot follow the records before it (a gap,
        a time no clock gives, a shape no run could write); the state is then left as it was.

        A record without a time of its own is placed at the latest time the log gave before
        it: records are written in order, so it happened no earlier. It ends no span with a
        duration, since its own end is unknown."""
        expected = len(self.state.events)
        if record.seq != expected:
            raise LogError(f"run {self.run_id!r}: record {expected} has seq {record.seq}")
        own = _time_ns(record)
        timed = own is not None
        at = own if own is not None else self.clock_ns
        event = record.event
        if isinstance(event, RunStarted) and event.run_id != self.run_id:
            raise LogError(f"the log of run {self.run_id!r} starts run {event.run_id!r}")
        # The model call in the air before this record.
        pending = self.state.pending_request or self.state.pending_compaction
        start = self._start_ns(event, at, record, timed=timed, pending=pending)
        sent: tuple[str | None, bool] | None = None  # what a model call was sent, encoded
        model_call = isinstance(event, _Answered | _Failure)
        if emit and self.settings.capture_content and model_call:
            sent = _json_newest(_sent_newest_first(self.state), self.settings.max_content_chars)
        before = _Money.of(self.state)
        cut_off = emit and self._was_cut_off(event)  # another process may have died with it
        self.state.apply(event)
        cost = self._call_cost(event, pending, before)
        if isinstance(event, _Asked):
            self.call_base = before.cost
        self.clock_ns = max(self.clock_ns, at)
        ops: list[_Op] = []
        if isinstance(event, RunPaused) and self.phase != "open":
            # The segment ends, or has ended, at the pause's last request. In another process
            # than the one that wrote the requests it adds no segment: nothing was done in it.
            if self.phase == "pausing":
                ops += self._close(self.pause, money=before)
            if not self.run_span_sent and cut_off:
                ops.append(self._run_span())
            return ops if emit else []
        if self.phase == "pausing" and not self._continues_pause(event):
            ops += self._close(self.pause, money=before)  # it ended at the record before
        if isinstance(event, RunStarted):
            self._begin(event)
            self.run_ns = at
            if emit:  # the process that sees the run begin sends its run span
                ops.append(self._run_span())
        if cut_off and not self.run_span_sent:
            ops.append(self._run_span())
        if self.phase == "none":
            ops += self._open(start, before, emit=emit, continued=False)
        elif emit and not self.emitting:  # a segment this process did not see begin
            ops += self._open(start, before, emit=True, continued=True)
        self.end_ns = max(self.end_ns, at)
        ops += self._record(event, at, start, pending, emit=emit, sent=sent, timed=timed, cost=cost)
        ops += self._maybe_end(event)
        return ops if emit else []

    def finish(self) -> list[_Op]:
        """Close the open segment, as the end of the log (or of this process) leaves it."""
        if self.phase == "none":
            return []
        return self._close(self.pause if self.phase == "pausing" else None)

    def _start_ns(
        self, event: Event, at: int, record: Record, *, timed: bool, pending: _Asked | None
    ) -> int:
        """When the work a record reports began. A model call began at its request, when the
        log holds one with a time. Without one (older logs have no requests, and a request
        may have no time), a reply's call began ``latency_ms`` before the reply, and a
        failure, which has no latency, is an instant at its own record. A tool ran for
        ``duration_ms`` before its result. Every other record is an instant, and so is the
        work a record without a time of its own reports. A duration no clock can hold is
        refused either way."""
        match event:
            case ModelResponded() | ContextCompacted():
                latency = _span_ns(event.latency_ms, record, "latency_ms")
                if pending is not None and self.request_timed:
                    return self.request_ns
                return max(0, at - latency) if timed else at
            case ModelFailed() | CompactionFailed():
                return self.request_ns if pending is not None and self.request_timed else at
            case ToolFinished(reported=False):
                duration = _span_ns(event.duration_ms, record, "duration_ms")
                return max(0, at - duration) if timed else at
        return at

    def _call_cost(self, event: Event, pending: _Asked | None, before: _Money) -> float | None:
        """What the model call that ``event`` ends cost the run: its reply's cost, and the
        reservation of each attempt that got none. It is how far the fold's ``cost_usd`` moved
        over the call, so the calls of a run add up to it, whichever process sent each span.
        Called once the fold holds ``event``; ``before`` is what the run had spent until then.

        None when ``event`` ends no model call, or when the log cannot tell the call's cost: a
        reply with no price, or an attempt lost with no reservation."""
        match event:
            case ModelResponded() | ModelFailed() | ContextCompacted() | CompactionFailed():
                base = self.call_base if pending is not None else before.cost
                spent, lost = self.state.cost_usd - base, event.lost_attempts
                if (isinstance(event, _Answered) or _replied(event)) and _cost(event) is None:
                    return None
            case ModelRequested() | CompactionRequested() | RunFinished() if pending is not None:
                # It was cut off.
                spent, lost = before.cost - self.call_base, 1
            case _:
                return None
        reserved = pending.reserved_usd if pending is not None else None
        return spent if math.isfinite(spent) and not (lost and reserved is None) else None

    # ---- segments -----------------------------------------------------------------------

    def _begin(self, event: RunStarted) -> None:
        self.trace_id, self.span_id = _run_ids(event.run_id, event.nonce)
        preset, model = _split_model(event.model)
        if self.settings.provider_name is not None:  # provider= or base_url=: sent as written
            preset, model = None, event.model
        self.model = _label(model)
        self.provider = self.settings.provider_name or preset or "_OTHER"

    def _system_instructions(self) -> tuple[str | None, bool]:
        """``gen_ai.system_instructions`` and whether it was cut. The system prompt cannot
        change during a run, so it is encoded once, not at every model call."""
        if self._system is None:
            started = self.state.started
            if started is None:
                return None, False
            system = started.system
            limit = self.settings.max_content_chars
            self._system = _json_newest([_text_part(system)], limit) if system else (None, False)
        return self._system

    def _was_cut_off(self, event: Event) -> bool:
        """Whether the log, up to ``event``, shows that a process before this one may have died
        with the run span unsent: it stopped in the middle of work or of writing a pause, or
        its provider was down. What it had not sent yet died with it, so the process that goes
        on with the run sends the run span again: the log gives it the same ids, time and
        attributes. Without it the whole trace has no root, for ever.

        So a backend may get one more equal copy for each process that takes the run over
        after a kill or an outage. An outage may well have been sent whole. But a worker often
        stops after one, outages are rare, and equal copies do less harm than no root. A pause
        is common, so after a whole one the span is not sent again. Nor is it while a run still
        waits for a person in an open segment (a resume that decided only some calls, by a
        meshloop that did not write ``run_paused`` yet)."""
        if self.phase == "none":
            return bool(self.state.events) and isinstance(self.state.events[-1], _Failure)
        if self.phase == "pausing":  # one more request: that process never finished the pause
            return not self.emitting and self._continues_pause(event)
        if self._asks_what_a_pause_left_out(event):
            return True
        return not self.emitting and not self._waits_for_a_person()

    def _asks_what_a_pause_left_out(self, event: Event) -> bool:
        """Whether ``event``, in an open segment, asks a person about a call that an earlier
        pause of the turn should have asked about: the agent writes all the requests of a pause
        in a row, so that pause was cut off, though its first answers came before this showed.
        A call that started after that pause had nothing to be asked about then."""
        if not isinstance(event, ApprovalRequested | OutcomeRequested):
            return False
        for earlier in reversed(self.state.events):
            if isinstance(earlier, type(event)):
                return True
            if isinstance(earlier, ModelResponded):  # the turn began here
                return False
            if isinstance(earlier, ToolStarted) and earlier.call_id == event.call.id:
                return False
        return False

    def _waits_for_a_person(self) -> bool:
        """A call of the current turn was put to a person, who has not answered yet."""
        turn, state = self.state.last_turn, self.state
        return turn is not None and any(
            (c.id in state.requested and c.id not in state.decisions)
            or c.id in state.outcome_requests
            for c in turn.pending
        )

    def _run_span(self) -> _RunSpan:
        """The trace's root, at the run's start. Zero-length, since a run may last for days
        over many processes and a span cannot stay open that long: sent at once, it reaches
        the backend before any segment. It carries what names the run, never content. It is a
        function of the log and the settings, so every copy sent is the same span."""
        self.run_span_sent = True
        attributes = self._common("invoke_agent")
        attributes.update({_REQUEST_MODEL: self.model, _IS_ROOT: True})
        name = _RUN_SPAN
        if self.settings.agent_name is not None:
            attributes[_AGENT_NAME] = self.settings.agent_name
            name = f"{_RUN_SPAN} {self.settings.agent_name}"
        return _RunSpan(name, self.run_ns, attributes)

    def _open(self, start: int, before: _Money, *, emit: bool, continued: bool) -> list[_Op]:
        """Begin a segment at ``start``; ``before`` is what the run had spent until then."""
        if not continued:
            self.segment += 1
            self.end_ns = start
        self.phase, self.pause, self.emitting = "open", None, emit
        self.totals, self.base, self.lost = _Totals(), before, 0
        if not emit:
            return []
        attributes = self._common("invoke_agent")
        attributes.update({_REQUEST_MODEL: self.model, _SEGMENT: self.segment})
        name = "invoke_agent"
        if self.settings.agent_name is not None:
            attributes[_AGENT_NAME] = self.settings.agent_name
            name = f"invoke_agent {self.settings.agent_name}"
        if continued:
            attributes[_CONTINUED] = True
        started = self.state.started
        if self.settings.capture_content and self.segment == 1 and started is not None:
            content = _Content(self.settings.max_content_chars)
            content.put(_SYSTEM, *self._system_instructions())
            content.items(_INPUT_MESSAGES, [_user_message(started.input)])
            attributes.update(content.attributes)
        return [_Open(name, start, attributes)]

    def _close(
        self,
        stop: StopReason | None,
        *,
        finished: RunFinished | None = None,
        failure: _Failure | None = None,
        money: _Money | None = None,
    ) -> list[_Op]:
        """End the open segment. ``stop``: why (None when the log does not say, as at the end
        of a log that stops while the run works). ``money``: what the run had spent at the
        segment's end, when that is not the state after this record.

        The segment's cost is the fold's ``cost_usd`` at its end minus at its start, and its
        reservations the same for ``reserved_usd``: the money of the stretch as the SDK
        counts it, so the segments of a run add up to ``RunResult.cost_usd``. Both are left
        out while the fold cannot tell the cost (``cost_known`` False)."""
        emitting = self.emitting
        self.phase, self.pause, self.emitting = "none", None, False
        if not emitting:  # its span lives in the process that began it
            return []
        attributes = self.totals.attributes()
        spent = money if money is not None else _Money.of(self.state)
        if spent.known:
            cost = spent.cost - self.base.cost
            attributes[_COST] = cost
            attributes[_RESERVED] = spent.reserved - self.base.reserved
        if self.lost:
            attributes[_LOST] = self.lost
        error: str | None = None
        description: str | None = None
        if stop is not None:
            attributes[_STOP_REASON] = stop.value
            if stop in FAILED_STOPS:
                error = attributes[_ERROR_TYPE] = stop.value
        if self.settings.capture_content:
            limit = self.settings.max_content_chars
            if finished is not None and finished.answer is not None:
                content = _Content(limit)
                output = {
                    "role": "assistant",
                    "parts": [_text_part(finished.answer)],
                    "finish_reason": finished.stop_reason.value,
                }
                content.items(_OUTPUT_MESSAGES, [output])
                attributes.update(content.attributes)
            text = finished.error if finished is not None else None
            if failure is not None:
                text = failure.error
            if error is not None and text:
                description = _cut(text, limit)[0]
        return [_Close(self.end_ns, attributes, error, description)]

    def _maybe_end(self, event: Event) -> list[_Op]:
        match event:
            case RunFinished():
                return self._close(event.stop_reason, finished=event)
            case RunPaused():
                approval = event.kind == "approval"
                return self._close(
                    StopReason.NEEDS_APPROVAL if approval else StopReason.OUTCOME_UNKNOWN
                )
            case ModelFailed() | CompactionFailed() if self._outage(event):
                return self._close(StopReason.PROVIDER_UNAVAILABLE, failure=event)
            case ApprovalRequested():
                if self._all_approvals_asked(event.call.id):
                    return self._close(StopReason.NEEDS_APPROVAL)
                self.phase, self.pause = "pausing", StopReason.NEEDS_APPROVAL
            case OutcomeRequested():
                if self._all_outcomes_asked(event.call.id):
                    return self._close(StopReason.OUTCOME_UNKNOWN)
                self.phase, self.pause = "pausing", StopReason.OUTCOME_UNKNOWN
        return []

    def _outage(self, event: _Failure) -> bool:
        """The agent's own rule (``agent._outage``): a failure that may pass, while the
        breaker still allows another request for the turn (fewer than ``MODEL_ATTEMPTS``, or
        ``COMPACTION_ATTEMPTS`` for its summary), leaves the run open. The agent then writes
        nothing more until a later ``arun`` asks the model again, so the segment ends here, as
        at a pause."""
        if isinstance(event, CompactionFailed):
            return event.retryable and self.state.compaction_tries < COMPACTION_ATTEMPTS
        return event.retryable and self.state.unanswered_requests < MODEL_ATTEMPTS

    def _continues_pause(self, event: Event) -> bool:
        """True when ``event`` is one more record of the pause that is being written."""
        if isinstance(event, RunPaused):
            return True
        if self.pause is StopReason.NEEDS_APPROVAL:
            return isinstance(event, ApprovalRequested)
        return isinstance(event, OutcomeRequested)

    def _later_calls(self, call_id: str) -> list[str]:
        """Ids of the current turn's calls after ``call_id``, in the order the model asked."""
        turn = self.state.last_turn
        assert turn is not None  # a request belongs to a turn: the fold checked it
        ids = [c.id for c in turn.calls]
        return ids[ids.index(call_id) + 1 :]

    def _all_approvals_asked(self, call_id: str) -> bool:
        """The agent asks about a turn's calls in order, all at once. Once no later call of the
        turn is without a result, a request and a decision, no request can follow."""
        turn, state = self.state.last_turn, self.state
        assert turn is not None
        return all(
            c in turn.results or c in state.requested or c in state.decisions
            for c in self._later_calls(call_id)
        )

    def _all_outcomes_asked(self, call_id: str) -> bool:
        """As for approvals: only a later call that was cut off could still be asked about.
        (An idempotent one will run again instead, but the log cannot tell.)"""
        turn, state = self.state.last_turn, self.state
        assert turn is not None
        return all(
            c not in self.starts or c in turn.results or c in state.outcome_requests
            for c in self._later_calls(call_id)
        )

    # ---- records --------------------------------------------------------------------------

    def _record(
        self,
        event: Event,
        at: int,
        start: int,
        pending: _Asked | None,
        *,
        emit: bool,
        sent: tuple[str | None, bool] | None,
        timed: bool,
        cost: float | None,
    ) -> list[_Op]:
        """The spans and events one record causes, after updating what later records need.
        ``pending``: the model request that was in the air before this record. ``cost``: what
        the model call this record ends cost (``_call_cost``)."""
        cut: list[str] = []  # calls whose last attempt this record shows was cut off
        lost: _Asked | None = None  # a model request this record shows was cut off
        match event:
            case ModelRequested() | CompactionRequested():
                lost = pending  # asked again: the last request got no reply and no failure
            case ModelResponded():
                self.starts.clear()  # attempts are per turn
                self.cut_off.clear()
            case ToolStarted():
                if event.call_id in self.starts:  # started again: the last attempt was cut off
                    cut.append(event.call_id)
            case ToolFinished(reported=True) | OutcomeRequested():
                cut.append(event.call_id if isinstance(event, ToolFinished) else event.call.id)
            case ToolFinished() if event.error in _NOT_RUN:
                # Not the result of the attempt that started (a hook blocked the retry of a
                # call a crash cut off): that attempt never finished.
                cut.append(event.call_id)
            case RunFinished():
                lost = pending  # the run ended with a model call in the air
                turn = self.state.last_turn
                calls = turn.pending if turn is not None else ()
                cut += [c.id for c in calls if c.id in self.starts]
        ops: list[_Op] = []
        if lost is not None and emit:
            self.lost += 1
            ops.append(self._lost_request(lost, cost))
        for call_id in cut:
            attempt = len(self.starts.get(call_id, ()))
            if attempt and (call_id, attempt) not in self.cut_off:
                self.cut_off.add((call_id, attempt))
                if emit:
                    ops.append(self._cut_off_span(call_id, attempt))
        if isinstance(event, ToolStarted):
            self.starts.setdefault(event.call_id, []).append(at)
        elif isinstance(event, _Asked):
            self.request_ns, self.request_timed = at, timed
        if not emit:
            return ops
        match event:
            case RunStarted() | RunFinished():
                pass  # a segment begins and ends in apply
            case ModelRequested() | CompactionRequested() | ToolStarted():
                pass  # its span waits for the result, a failure, or proof of a cut-off
            case ModelResponded() | ContextCompacted():
                self.totals.add(event.usage)
                self.lost += event.lost_attempts
                ops.append(self._chat(event, start, at, sent, timed=timed, cost=cost))
            case ModelFailed() | CompactionFailed():
                if _replied(event):
                    self.totals.add(event.usage)
                self.lost += event.lost_attempts
                # Its length runs from the request, so without the request's time it is
                # unknown: a span, but no duration point (a 0 s point would be made up).
                measured = timed and self.request_timed
                ops.append(self._failed(event, start, at, sent, timed=measured, cost=cost))
            case ToolFinished(reported=False):
                ops.append(self._tool(event, start, at, timed=timed))
            case ToolFinished():
                ops.append(self._mark(OUTCOME_REPORTED, at, event.call_id, result=event.output))
            case ApprovalRequested():
                ops.append(self._mark(APPROVAL_REQUESTED, at, event.call.id, arguments=True))
            case OutcomeRequested():
                ops.append(self._mark(OUTCOME_REQUESTED, at, event.call.id))
            case ApprovalDecided():
                decided: Attributes = {_APPROVED: event.approved}
                ops.append(self._mark(APPROVAL_DECIDED, at, event.call_id, extra=decided))
            case CancelRequested():
                turn = self.state.last_turn
                where: Attributes = {_TURN: turn.number} if turn is not None else {}
                ops.append(_Mark(CANCEL_REQUESTED, at, where))
            case ToolOutputStored():
                pass  # the call's own tool_finished follows it, and is the tool's span
            case RunPaused():
                pass  # it ends the segment (_maybe_end), whose stop reason says it
            case StopRequested():
                pass  # the run_finished that follows says it, on the segment
            case AnswerRejected() | LimitsRaised():
                pass  # what follows shows it: another model call, or a new segment
            case _:
                assert_never(event)
        return ops

    def _common(self, operation: str) -> Attributes:
        return {
            _OPERATION: operation,
            _PROVIDER: self.provider,
            _CONVERSATION: self.run_label,
            _RUN_ID: self.run_label,
        }

    def _call(self, call_id: str) -> tuple[str, str, int]:
        """(tool name, arguments, turn) of a call of the current turn."""
        turn = self.state.last_turn
        call = turn.call(call_id) if turn is not None else None
        assert turn is not None and call is not None  # the fold checked that it exists
        return call.name, call.arguments, turn.number

    def _chat(
        self,
        event: _Answered,
        start: int,
        at: int,
        sent: tuple[str | None, bool] | None,
        *,
        timed: bool,
        cost: float | None,
    ) -> _Leaf:
        attributes = self._common("chat")
        attributes.update({_REQUEST_MODEL: self.model, _TURN: event.turn})
        finish_reason: str | None
        if isinstance(event, ContextCompacted):  # the call that wrote a summary
            attributes[_COMPACTION] = True
            attributes[_COMPACTED_THROUGH] = event.through_turn
            message, finish_reason = AssistantMessage(content=event.summary), "stop"
        else:
            attributes[_CACHE_SAFE] = event.cache_safe
            message, finish_reason = event.message, event.finish_reason
        usage = event.usage
        tokens = None if usage is None else (usage.input_tokens, usage.output_tokens)
        attributes.update(_reply_attributes(event))
        if finish_reason:
            attributes[_FINISH_REASONS] = (_label(finish_reason),)
        attributes.update(_backend_costs(cost))
        if event.lost_attempts:
            attributes[_LOST] = event.lost_attempts
        if sent is not None:  # content was asked for
            content = _Content(self.settings.max_content_chars)
            content.put(_SYSTEM, *self._system_instructions())
            content.put(_INPUT_MESSAGES, *sent)
            output = {
                "role": "assistant",
                "parts": _assistant_parts(message),
                "finish_reason": _label(finish_reason or "unknown"),
            }
            content.items(_OUTPUT_MESSAGES, [output])
            attributes.update(content.attributes)
        return _Leaf(
            f"chat {self.model}",
            "client",
            start,
            at,
            attributes,
            measured=timed,
            tokens=tokens,
        )

    def _failed(
        self,
        event: _Failure,
        start: int,
        at: int,
        sent: tuple[str | None, bool] | None,
        *,
        timed: bool,
        cost: float | None,
    ) -> _Leaf:
        """A model call that failed after the provider's own retries: status ERROR, the HTTP
        status as error.type (``provider_error`` without one), whether trying again may help,
        and how many attempts may have been billed. The error text is content. A reply that
        was no usable summary fails the call too, and has the tokens and the cost of a reply."""
        status = event.status
        error = str(status) if status is not None and 100 <= status <= 999 else _PROVIDER_ERROR
        attributes = self._common("chat")
        attributes.update(
            {
                _REQUEST_MODEL: self.model,
                _TURN: event.turn,
                _RETRYABLE: event.retryable,
                _LOST: event.lost_attempts,
                _ERROR_TYPE: error,
                **_backend_costs(cost),
            }
        )
        if isinstance(event, CompactionFailed):
            attributes[_COMPACTION] = True
        if _replied(event):
            attributes.update(_reply_attributes(event))
        description = None
        if sent is not None:  # content was asked for
            content = _Content(self.settings.max_content_chars)
            content.put(_SYSTEM, *self._system_instructions())
            content.put(_INPUT_MESSAGES, *sent)
            attributes.update(content.attributes)
            description = _cut(event.error, self.settings.max_content_chars)[0]
        return _Leaf(
            f"chat {self.model}",
            "client",
            start,
            at,
            attributes,
            error=error,
            description=description,
            measured=timed,
        )

    def _lost_request(self, request: _Asked, cost: float | None) -> _Leaf:
        """A zero-length chat span at the time a model request was written, for a request
        that got neither a reply nor a failure: a crash cut it off (the call was asked for
        again), or the run ended while it was in the air. The log says when it was sent, not
        what became of it, so the fold counts its reservation as spent: one lost attempt."""
        attributes = self._common("chat")
        attributes.update(
            {_REQUEST_MODEL: self.model, _TURN: request.turn, _LOST: 1, _ERROR_TYPE: _CUT_OFF}
        )
        if isinstance(request, CompactionRequested):
            attributes[_COMPACTION] = True
        attributes.update(_backend_costs(cost))
        at = self.request_ns
        return _Leaf(f"chat {self.model}", "client", at, at, attributes, error=_CUT_OFF)

    def _tool_attributes(self, call_id: str, name: str, turn: int) -> Attributes:
        attributes = self._common("execute_tool")
        attributes.update(
            {
                _TOOL_NAME: _label(name),
                _TOOL_CALL_ID: _label(call_id),
                _TOOL_TYPE: "function",
                _TURN: turn,
            }
        )
        return attributes

    def _tool_span_name(self, name: str, event: ToolFinished) -> str:
        """``execute_tool <name>`` when the log shows that the agent has the tool: it started
        the call this turn, or the result is one only a real tool can give (``_KNOWN_TOOL``).
        Otherwise just ``execute_tool``: backends index span names, and a name the model made
        up must not create new ones. The name is in ``gen_ai.tool.name`` either way."""
        proven = event.call_id in self.starts or (
            event.error in _KNOWN_TOOL
            and not (event.error == "exception" and event.output == CANCELLED_INSIDE)
            and not (event.error == "bad_arguments" and self._cut_by_limit(event.call_id))
        )
        return f"execute_tool {_label(name)}" if proven else "execute_tool"

    def _cut_by_limit(self, call_id: str) -> bool:
        """The call is the last one of a reply that the output-token limit, or the model's
        context window, cut off (``Turn.cut_short``): its name and arguments may be cut short. The agent does not
        run such a call, and records a bad_arguments result for it whatever its name is, so
        that result proves no tool. This is read from the log, so a log written before the
        agent did so reads the same way: a bad_arguments result for that call came from the
        toolbox then, and its span is named ``execute_tool`` all the same (the tool's name
        stays in ``gen_ai.tool.name``)."""
        turn = self.state.last_turn
        return (
            turn is not None
            and turn.cut_short
            and bool(turn.calls)
            and turn.calls[-1].id == call_id
        )

    def _tool(self, event: ToolFinished, start: int, at: int, *, timed: bool) -> _Leaf:
        name, arguments, turn = self._call(event.call_id)
        attributes = self._tool_attributes(event.call_id, name, turn)
        attempts = len(self.starts.get(event.call_id, ()))
        if attempts and event.error not in _NOT_RUN:  # a call that did not run is no attempt
            attributes[_ATTEMPT] = attempts
        description = None
        if event.error is not None:
            attributes[_ERROR_TYPE] = event.error
        if self.settings.capture_content:
            content = _Content(self.settings.max_content_chars)
            content.text(_TOOL_ARGUMENTS, arguments)
            if event.error is None:
                content.text(_TOOL_RESULT, event.output)
            else:
                description = _cut(event.output, self.settings.max_content_chars)[0]
            attributes.update(content.attributes)
        return _Leaf(
            self._tool_span_name(name, event),
            "internal",
            start,
            at,
            attributes,
            error=event.error,
            description=description,
            measured=timed and event.error not in _NOT_RUN,
        )

    def _cut_off_span(self, call_id: str, attempt: int) -> _Leaf:
        """A zero-length span at the time the attempt started: the log says when it began,
        not when, or whether, it ended. Only a tool the agent has is started, so its name is
        a real tool's."""
        name, arguments, turn = self._call(call_id)
        attributes = self._tool_attributes(call_id, name, turn)
        attributes.update({_ATTEMPT: attempt, _ERROR_TYPE: _CUT_OFF})
        if self.settings.capture_content:
            content = _Content(self.settings.max_content_chars)
            content.text(_TOOL_ARGUMENTS, arguments)
            attributes.update(content.attributes)
        at = self.starts[call_id][attempt - 1]
        return _Leaf(f"execute_tool {_label(name)}", "internal", at, at, attributes, error=_CUT_OFF)

    def _mark(
        self,
        name: str,
        at: int,
        call_id: str,
        *,
        arguments: bool = False,
        result: str = "",
        extra: Attributes | None = None,
    ) -> _Mark:
        tool, call_arguments, turn = self._call(call_id)
        attributes: Attributes = {
            _TOOL_NAME: _label(tool),
            _TOOL_CALL_ID: _label(call_id),
            _TURN: turn,
            **(extra or {}),
        }
        if self.settings.capture_content:
            content = _Content(self.settings.max_content_chars)
            if arguments:
                content.text(_TOOL_ARGUMENTS, call_arguments)
            if result:
                content.text(_TOOL_RESULT, result)
            attributes.update(content.attributes)
        return _Mark(name, at, attributes)


# ---- OpenTelemetry: the only code that calls the API ----------------------------------------


class _PlantedIds:
    """An SDK id generator that gives the thread that planted a (trace id, span id) pair
    exactly that pair, and asks the generator it wraps otherwise.

    The OpenTelemetry API cannot start a span with ids of the caller's choosing, and the run
    span must have the run context's ids: segments sent by other processes, hours later,
    name it as their parent by those ids alone. The SDK's tracer draws a root span's ids from
    its ``id_generator``, so this wrapper is set there, on meshloop's own tracer only. The
    plant is per thread, so a span another thread starts meanwhile keeps random ids."""

    def __init__(self, inner: Any) -> None:
        self.inner = inner
        self._planted = threading.local()

    @contextlib.contextmanager
    def planted(self, trace_id: int, span_id: int) -> Iterator[None]:
        self._planted.ids = (trace_id, span_id)
        try:
            yield
        finally:
            self._planted.ids = None

    def _ids(self) -> tuple[int, int] | None:
        ids: tuple[int, int] | None = getattr(self._planted, "ids", None)
        return ids

    def generate_trace_id(self) -> int:
        ids = self._ids()
        return ids[0] if ids is not None else int(self.inner.generate_trace_id())

    def generate_span_id(self) -> int:
        """The planted span id once (the SDK draws it last, after the trace id), so a span
        that a span processor starts on this thread while the run span starts gets its own."""
        ids = self._ids()
        if ids is None:
            return int(self.inner.generate_span_id())
        self._planted.ids = None
        return ids[1]

    def is_trace_id_random(self) -> bool:
        if self._ids() is not None:
            return False  # a hash of the run, not random bits (ADR 0004, Limits)
        check = getattr(self.inner, "is_trace_id_random", None)
        return bool(check()) if callable(check) else False


_PLANT_LOCK = threading.Lock()  # one wrapper per tracer, however many threads ask at once


def _id_planter(tracer: Tracer) -> _PlantedIds | None:
    """The tracer's ``_PlantedIds``, set up on first use. None for a tracer whose ids cannot
    be chosen: no SDK (the API's no-op tracer) or an SDK that does not draw them from an
    ``id_generator``. A ``ProxyTracer`` (the global provider before one was set) is looked
    through to the tracer it now forwards to."""
    from opentelemetry.trace import ProxyTracer

    real: Any = tracer
    if isinstance(real, ProxyTracer):
        real = getattr(real, "_tracer", None)
    ids = getattr(real, "id_generator", None)
    if ids is None or not callable(getattr(ids, "generate_span_id", None)):
        return None
    with _PLANT_LOCK:
        ids = real.id_generator
        if not isinstance(ids, _PlantedIds):
            ids = real.id_generator = _PlantedIds(ids)
    return ids


def _send_run_span(tracer: Tracer, trace_id: int, span_id: int, op: _RunSpan) -> None:
    """Send the run span with the run context's ids, as a root: its parent is an empty
    context, never the caller's current span. Without a tracer that can take chosen ids,
    no run span is sent (the segments hang from the run context as before), since one with
    other ids would be a second trace."""
    from opentelemetry.context import Context
    from opentelemetry.trace import SpanKind

    planter = _id_planter(tracer)
    if planter is None:
        return
    with planter.planted(trace_id, span_id):
        span = tracer.start_span(
            op.name,
            context=Context(),
            kind=SpanKind.INTERNAL,
            attributes=op.attributes,
            start_time=op.at_ns,
        )
    made = span.get_span_context()
    if made.is_valid and (made.trace_id, made.span_id) != (trace_id, span_id):
        return  # the SDK did not take the ids: an unended span is never exported
    span.end(end_time=op.at_ns)


@dataclass(slots=True)
class _Spans:
    """One run as this process traces it: its fold, and the segment span being recorded."""

    trace: _Trace
    root: Span | None = None
    root_start: int = 0
    root_attributes: Attributes = field(default_factory=dict)


class _Emitter:
    """Carries out span operations through the OpenTelemetry API. Records metrics only when
    given histograms: the live hook does, an export does not."""

    def __init__(
        self, tracer: Tracer, histograms: tuple[Histogram, Histogram] | None = None
    ) -> None:
        self.tracer = tracer
        self.histograms = histograms

    def emit(self, spans: _Spans, ops: Sequence[_Op]) -> None:
        from opentelemetry import trace
        from opentelemetry.trace import SpanKind, Status, StatusCode

        for op in ops:
            match op:
                case _RunSpan():
                    _send_run_span(self.tracer, spans.trace.trace_id, spans.trace.span_id, op)
                case _Open():
                    context = trace.SpanContext(
                        spans.trace.trace_id,
                        spans.trace.span_id,
                        is_remote=True,  # the run lives in its log, outside this process
                        trace_flags=trace.TraceFlags(trace.TraceFlags.SAMPLED),
                    )
                    parent = trace.set_span_in_context(trace.NonRecordingSpan(context))
                    spans.root = self.tracer.start_span(
                        op.name,
                        context=parent,
                        kind=SpanKind.INTERNAL,
                        attributes=op.attributes,
                        start_time=op.start_ns,
                    )
                    spans.root_start, spans.root_attributes = op.start_ns, op.attributes
                case _Leaf():
                    root = spans.root
                    assert root is not None  # the fold opens a segment before its children
                    span = self.tracer.start_span(
                        op.name,
                        context=trace.set_span_in_context(root),
                        kind=SpanKind.CLIENT if op.kind == "client" else SpanKind.INTERNAL,
                        attributes=op.attributes,
                        start_time=op.start_ns,
                    )
                    if op.error is not None:
                        span.set_status(Status(StatusCode.ERROR, op.description))
                    span.end(end_time=max(op.end_ns, op.start_ns))
                    self._measure_leaf(op)
                case _Mark():
                    root = spans.root
                    assert root is not None
                    root.add_event(op.name, op.attributes, timestamp=op.time_ns)
                case _Close():
                    root = spans.root
                    assert root is not None
                    root.set_attributes(op.attributes)
                    if op.error is not None:
                        root.set_status(Status(StatusCode.ERROR, op.description))
                    end = max(op.end_ns, spans.root_start)
                    root.end(end_time=end)
                    spans.root = None
                    self._measure(spans.root_attributes, end - spans.root_start, op.error)

    def _measure_leaf(self, op: _Leaf) -> None:
        if self.histograms is None:
            return
        if op.measured:
            self._measure(op.attributes, max(op.end_ns, op.start_ns) - op.start_ns, op.error)
        if op.tokens is not None and any(op.tokens):  # all zero: the provider reported none
            point = self._metric_attributes(op.attributes)
            for kind, count in zip(("input", "output"), op.tokens, strict=True):
                self.histograms[0].record(count, point | {_TOKEN_TYPE: kind})

    def _measure(self, attributes: Attributes, nanoseconds: int, error: str | None) -> None:
        if self.histograms is None:
            return
        point = self._metric_attributes(attributes)
        if error is not None:
            point[_ERROR_TYPE] = error
        self.histograms[1].record(nanoseconds / 1e9, point)

    @staticmethod
    def _metric_attributes(attributes: Attributes) -> Attributes:
        """The span attributes a metric point keeps: few values each, so series stay few."""
        keys = (_OPERATION, _PROVIDER, _REQUEST_MODEL, _RESPONSE_MODEL)
        return {key: attributes[key] for key in keys if key in attributes}


# ---- the two ways in --------------------------------------------------------------------------


@dataclass(slots=True)
class _Note:
    """What the hook keeps about a run it holds no fold for: the last record it handled."""

    seq: int
    event: Event | None  # None once the run finished: after that, only repeats can come
    nonce: str | None  # the run's, when this hook folded its start: names the run, not the id

    def repeats(self, record: Record) -> bool:
        """True when ``record`` is the one this note is of, or the run's start, delivered
        again."""
        if record.seq == self.seq and (self.event is None or self.event == record.event):
            return True
        event = record.event
        return record.seq == 0 and isinstance(event, RunStarted) and event.nonce == self.nonce

    def is_paused_by(self, record: Record) -> bool:
        """True when ``record`` is the ``run_paused`` that follows the request noted here."""
        asked = isinstance(self.event, ApprovalRequested | OutcomeRequested)
        return asked and record.seq == self.seq + 1 and isinstance(record.event, RunPaused)


def _note_of(seq: int, event: Event, nonce: str | None) -> _Note:
    return _Note(seq, None if isinstance(event, RunFinished) else event, nonce)


def _nonce(spans: _Spans) -> str | None:
    started = spans.trace.state.started
    return started.nonce if started is not None else None


class _Inside(threading.local):
    """Per thread: whether this thread holds the hook's lock or is waiting for it."""

    held = False


class OpenTelemetryHooks(Hooks):
    """Live tracing: put one in ``Agent(hooks=[...])`` and every run becomes a trace.

    Guarantees:

    * Each record becomes spans the moment it is stored. The spans come from the same fold
      as ``export_run``, so an export of the run's log (with the same settings) gives the same
      spans, provided each record reached a hook. What happens when one did not is below.
    * Times come from the log, never from the clock.
    * No span stays open while a run waits for a person or for its provider: a pause ends
      its segment, and so does a model failure that leaves the run open
      (``provider_unavailable``).
    * A run resumed in another process continues the same trace. Pass the agent's journal as
      ``journal=`` so this hook can read the records it did not see. Without one, such a run
      gets no spans here, and a warning says so.
    * A record delivered twice (the hook given twice to one agent) is traced once. When a run
      went on without this hook (another process drove it, or a process stopped between
      storing a record and showing it to the hooks: ``Hooks.on_event`` is at most once), the
      hook ends the segment it had open at the time of the last record it saw, with the
      pause it was in, and reads the rest of the run from ``journal=``. It never sends spans
      for a record that did not reach it, since another process may have sent them: such a
      record has no spans. The run span is the exception: when the log shows that the process
      before was cut off in the middle of a segment, or stopped at a provider outage, this one
      sends it again with the same ids, time, name and attributes (the resource names the
      process that sent it), since a trace without its root may never be shown. (An earlier hook that raises an exception does not keep a record from
      this one, and neither does a cancel while a record is written: the agent shows the
      record to every observer either way.)
    * ``on_event`` never raises for a telemetry failure: it logs it to the ``meshloop.otel``
      logger and the run goes on, because telemetry must not stop the work it watches.
      Cancellation still propagates.
    * Memory: ``max_runs`` is the most runs this hook traces at once, and each holds the run's
      whole ``RunState``. Set it above the number of runs in flight. A finished run is dropped
      at once, and with ``journal=`` so is a run whose pause the log shows complete, or whose
      provider failed; without one, every such run stays. Past ``max_runs``, a run that waits
      (for a person or a provider) is let go first: its segment is already complete in time.
      Letting go of a run in flight ends its segment early, and a warning says so (the 1st,
      2nd, 4th... time, with the count, so a ``max_runs`` set too low cannot flood the log).
      Besides, the hook keeps a note of the last record of up to ``max_runs`` runs it let go,
      and of up to ``max_runs`` it does not trace, to recognise a repeat and to warn once per
      run. A note never pushes out a run.
    * One hook per journal. A hook can serve many agents, runs and threads, but it tells runs
      apart by run id, which is unique only within one journal. When two runs with one id
      reach the hook, it warns and stops tracing that id rather than mix them.
    * Metrics: ``gen_ai.client.token.usage`` (per model call) and
      ``gen_ai.client.operation.duration`` (model calls, tool runs and segments).

    Call ``close()`` when the process stops, from ``atexit`` or once the event loop is done.
    It ends what is still open, at the times the log gives. It may also be called from a
    ``signal.signal`` handler: a signal that lands while this thread is handling a record puts
    the close off until that record is done.
    """

    def __init__(
        self,
        *,
        tracer_provider: TracerProvider | None = None,
        meter_provider: MeterProvider | None = None,
        journal: Journal | None = None,
        capture_content: bool = False,
        max_content_chars: int = DEFAULT_MAX_CONTENT_CHARS,
        agent_name: str | None = None,
        provider_name: str | None = None,
        max_runs: int = DEFAULT_MAX_RUNS,
    ) -> None:
        """
        Args:
            tracer_provider, meter_provider: where spans and metrics go. Default: the global
                providers, which are no-ops until an OpenTelemetry SDK is set up.
            journal: the agent's journal. Read when a run reaches this hook in the middle
                (resumed after a restart or in another process), or went on without it.
            capture_content: record prompts, replies, tool arguments and results, and error
                texts. They may hold personal data. Off by default.
            max_content_chars: the most characters one content attribute holds.
            agent_name: ``gen_ai.agent.name``, also in the segment span's name.
            provider_name: ``gen_ai.provider.name``. Default: the model string's preset
                (``groq``, ``openai``...), else ``_OTHER``. Set it when the agent is given
                ``provider=`` or ``base_url=``: the model is then recorded as written, as
                such an agent sends it (``"openai/gpt-4o"`` to OpenRouter stays whole).
            max_runs: the most runs traced at once. Keep it above the runs in flight.
        """
        self._settings = _check_settings(
            capture_content=capture_content,
            max_content_chars=max_content_chars,
            agent_name=agent_name,
            provider_name=provider_name,
        )
        if journal is not None and not isinstance(journal, Journal):
            raise ConfigError("journal must be a meshloop Journal (with load and append), or None")
        if not isinstance(max_runs, int) or isinstance(max_runs, bool) or max_runs < 1:
            raise ConfigError("max_runs must be a whole number of at least 1")
        _require_otel()
        self._journal = journal
        self._max_runs = max_runs
        self._emitter = _Emitter(_tracer(tracer_provider), _histograms(meter_provider))
        # A run is in at most one of these, each least recently used first.
        self._runs: OrderedDict[str, _Spans] = OrderedDict()  # traced now
        self._done: OrderedDict[str, _Note] = OrderedDict()  # let go: finished, paused...
        self._skipped: OrderedDict[str, _Note] = OrderedDict()  # not traced in this process
        # The trace ids of the runs this hook traced, oldest first. It is alive, so nothing it
        # sent died with a process: it never sends the run span of one of these again.
        self._traced: OrderedDict[int, None] = OrderedDict()
        # One record at a time, across threads: runs may be driven from many threads
        # (agent.run), and making room for one run ends another's spans. Never held across
        # an await, so it cannot block an event loop for longer than sending a few spans.
        self._lock = threading.Lock()
        self._inside = _Inside()
        self._close_pending = False
        self._let_go_in_flight = 0  # runs let go of while they worked: max_runs is too low

    async def on_event(self, run_id: str, record: Record) -> None:
        """Turn one stored record into spans. Never raises for a telemetry failure."""
        if not isinstance(record, Record):
            _log.warning(
                "meshloop.otel: on_event got a %s for run %r, not a Record; it was ignored",
                type(record).__name__,
                run_id,
            )
            return
        try:
            await self._on_event(run_id, record)
        except Exception:
            _log.warning(
                "meshloop.otel: tracing run %r failed at record %d; this process records no "
                "more spans for it",
                run_id,
                record.seq,
                exc_info=True,
            )
            self._give_up(run_id, record)

    def close(self) -> None:
        """End every span that is still open, at the time its log gives, and let go of every
        run. The hook keeps working: a run it sees again is read back from ``journal=``.

        Safe in a ``signal.signal`` handler. If the signal lands while this thread is inside
        the hook, waiting for the lock would wait for itself forever, so the close is done as
        soon as the hook lets go of the record it is handling."""
        if self._inside.held:
            self._close_pending = True
            return
        with self._locked():
            self._close_pending = False
            runs = list(self._runs.items())
            self._runs.clear()
            for run_id, spans in runs:
                self._end(spans)
                self._let_go(run_id, spans)

    # ---- one record --------------------------------------------------------------------------

    @contextlib.contextmanager
    def _locked(self) -> Iterator[None]:
        """Hold the hook's lock, and run a ``close()`` that was put off meanwhile."""
        self._inside.held = True  # set before acquiring: a signal can land between the two
        try:
            with self._lock:
                yield
        finally:
            self._inside.held = False
            if self._close_pending:
                self.close()

    async def _on_event(self, run_id: str, record: Record) -> None:
        with self._locked():
            start, nonce = self._route(run_id, record)
        if not start:
            return
        found = await self._start(run_id, record, nonce)  # may read the journal: no lock held
        with self._locked():
            if run_id in self._runs or run_id in self._done or run_id in self._skipped:
                # _route left nothing for this id, and one run's records come one at a time:
                # another run with this id reached the hook while this one's log was read.
                stale = self._runs.pop(run_id, None)
                if stale is not None:
                    self._end(stale)
                self._conflict(run_id, record)
                return
            if found is None:  # _start said why
                self._note(self._skipped, run_id, record.seq, record.event, None)
                return
            self._keep(run_id, found)  # before any span opens, so a failure can end it
            self._trace(run_id, found, record)
            self._traced[found.trace.trace_id] = None
            if len(self._traced) > TRACED_RUNS_REMEMBERED:
                self._traced.popitem(last=False)

    def _route(self, run_id: str, record: Record) -> tuple[bool, str | None]:
        """Handle ``record`` if that needs no journal read. ``(True, nonce)`` when it needs
        ``_start``: a run this hook has no fold for, beginning here, resumed here, or gone on
        without it; ``nonce`` is the run's when this hook folded its start. Called with the
        lock held."""
        spans = self._runs.get(run_id)
        if spans is not None:
            return self._route_traced(run_id, spans, record)
        seq = record.seq
        note = self._skipped.get(run_id)
        if note is not None:  # a run this process does not trace: quiet, once warned
            if seq == 0 and not note.repeats(record):
                del self._skipped[run_id]  # a new run took the id (its old log was deleted)
                return True, None
            if seq > note.seq:
                self._note(self._skipped, run_id, seq, record.event, note.nonce)
            return False, None
        note = self._done.get(run_id)
        if note is None:
            return True, None
        if note.is_paused_by(record):  # its segment ended at the last request: nothing to read
            self._note(self._done, run_id, seq, record.event, note.nonce)
            return False, None
        if note.repeats(record) or 0 < seq < note.seq:
            return False, None  # delivered again
        del self._done[run_id]
        if seq == 0:
            return True, None  # a new run took the id
        if seq == note.seq:  # a different record where this hook traced one
            self._conflict(run_id, record)
            return False, None
        return True, note.nonce  # the run goes on

    def _route_traced(self, run_id: str, spans: _Spans, record: Record) -> tuple[bool, str | None]:
        events = spans.trace.state.events
        seq = record.seq
        if seq == len(events) or seq < 0:  # the next record (the fold refuses a negative seq)
            self._trace(run_id, spans, record)
            return False, None
        if seq < len(events):
            if events[seq] == record.event:
                return False, None  # delivered again
            del self._runs[run_id]
            self._end(spans)
            self._conflict(run_id, record)
            return False, None
        # The run went on without this hook. What this hook has open ends at the last record
        # it saw; the records it missed may have been traced elsewhere, so they are not its to
        # send. The rest of the run is read back from the journal.
        del self._runs[run_id]
        self._end(spans)
        if self._journal is None:
            _log.warning(
                "meshloop.otel: run %r went on without this hook (record %d came after record "
                "%d), and no journal= was given to read what it missed, so this process "
                "records no more spans for it",
                run_id,
                seq,
                len(events) - 1,
            )
            self._note(self._skipped, run_id, seq, record.event, _nonce(spans))
            return False, None
        _log.info(
            "meshloop.otel: run %r went on without this hook (record %d came after record "
            "%d); its open segment ended there, and the rest is read from the journal",
            run_id,
            seq,
            len(events) - 1,
        )
        return True, _nonce(spans)

    def _conflict(self, run_id: str, record: Record) -> None:
        """Two runs with one id reached this hook (a different record at a position it
        already handled, or both at once): two journals share it, or a log was rewritten.
        Mixing them would put one run's spans in the other's trace."""
        _log.warning(
            "meshloop.otel: two different runs with the id %r reached this hook (seen at "
            "record %d). Two journals share it (give each journal its own hook), or a log was "
            "rewritten. This process records no more spans for that id.",
            run_id,
            record.seq,
        )
        self._note(self._skipped, run_id, record.seq, record.event, None)

    async def _start(self, run_id: str, record: Record, nonce: str | None) -> _Spans | None:
        """A new fold for a run this hook holds none for: from its first record, or rebuilt
        from the journal when the run began elsewhere or went on without this hook. ``nonce``:
        the run's, when this hook traced its start, so the journal must hold that run. None
        when it cannot be traced; a warning says why."""
        spans = _Spans(_Trace(run_id, self._settings))
        if record.seq == 0:
            return spans
        if self._journal is None:
            _log.warning(
                "meshloop.otel: run %r reached this hook in the middle (it was resumed in "
                "this process, or this hook let go of it), and no journal= was given to read "
                "its log, so this process records no spans for it",
                run_id,
            )
            return None
        history = await self._journal.load(run_id)
        first = history[0].event if history else None
        same_run = nonce is None or (isinstance(first, RunStarted) and first.nonce == nonce)
        if len(history) <= record.seq or history[record.seq].event != record.event or not same_run:
            _log.warning(
                "meshloop.otel: the journal given to the hook does not hold record %d of run "
                "%r as it reached the hook; pass the agent's own journal (one hook per "
                "journal). This process records no spans for the run.",
                record.seq,
                run_id,
            )
            return None
        for earlier in history[: record.seq]:
            spans.trace.apply(earlier, emit=False)
        with self._locked():
            spans.trace.run_span_sent = spans.trace.trace_id in self._traced
        return spans

    def _trace(self, run_id: str, spans: _Spans, record: Record) -> None:
        """Fold one record and send the spans it causes. Called with the lock held."""
        ops = spans.trace.apply(record, emit=True)
        self._emitter.emit(spans, ops)
        paused = spans.trace.phase == "none" and self._journal is not None
        if spans.trace.finished or paused:  # nothing is open; a resume reads the journal
            self._runs.pop(run_id, None)
            self._note(self._done, run_id, record.seq, record.event, _nonce(spans))
        else:
            self._keep(run_id, spans)

    # ---- memory ------------------------------------------------------------------------------

    def _keep(self, run_id: str, spans: _Spans) -> None:
        """Keep a run as the most recently used. Past ``max_runs``, let go of the least
        recently used run that waits for a person (one whose pause the log shows complete
        first), else of the least recently used run, and warn (the 1st, 2nd, 4th... time): its
        segment ends early. Called with the lock held."""
        self._runs[run_id] = spans
        self._runs.move_to_end(run_id)
        while len(self._runs) > self._max_runs:
            others = [key for key in self._runs if key != run_id]
            victim = None
            for waiting in ("none", "pausing"):  # a pause the log shows complete goes first
                victim = next((k for k in others if self._runs[k].trace.phase == waiting), None)
                if victim is not None:
                    break
            if victim is None:
                victim = others[0]
                self._let_go_in_flight += 1
                count = self._let_go_in_flight
                if count & (count - 1) == 0:  # the 1st, 2nd, 4th...: a short log, however long
                    _log.warning(
                        "meshloop.otel: more than max_runs=%d runs are in flight in this hook, "
                        "so it lets go of run %r while it works (%d runs so far): its segment "
                        "ends now, at its last record, and the rest of the run gets a new one "
                        "(no spans without journal=). Set max_runs above the number of runs in "
                        "flight.",
                        self._max_runs,
                        victim,
                        count,
                    )
            old = self._runs.pop(victim)
            self._end(old)
            self._let_go(victim, old)

    def _let_go(self, run_id: str, spans: _Spans) -> None:
        """Keep a note of a run whose fold is dropped. Called with the lock held."""
        events = spans.trace.state.events
        if events:
            self._note(self._done, run_id, len(events) - 1, events[-1], _nonce(spans))

    def _note(
        self,
        notes: OrderedDict[str, _Note],
        run_id: str,
        seq: int,
        event: Event,
        nonce: str | None,
    ) -> None:
        """Note the last record handled for a run, in ``_done`` or ``_skipped``. Each keeps at
        most ``max_runs`` notes, the oldest going first. Called with the lock held."""
        for other in (self._done, self._skipped):
            if other is not notes:
                other.pop(run_id, None)
        notes[run_id] = _note_of(seq, event, nonce)
        notes.move_to_end(run_id)
        while len(notes) > self._max_runs:
            notes.popitem(last=False)

    def _end(self, spans: _Spans, *, quiet: bool = False) -> None:
        """End the segment span this process has open for a run as the fold knows it: at the
        time of the last record, with the pause it is in and the usage so far. ``quiet``: a
        failure was already reported, and this may fail the same way."""
        try:
            self._emitter.emit(spans, spans.trace.finish())
        except Exception:
            if not quiet:
                _log.warning("meshloop.otel: could not end a span", exc_info=True)
        root, spans.root = spans.root, None
        if root is not None:  # ending it failed half way: end it as it is
            with contextlib.suppress(Exception):
                root.end(end_time=max(spans.trace.end_ns, spans.root_start))

    def _give_up(self, run_id: str, record: Record) -> None:
        """After a failure: end what is open, as the fold knows it, and stop tracing the run
        in this process."""
        with self._locked():
            spans = self._runs.pop(run_id, None)
            if spans is not None:
                self._end(spans, quiet=True)
            self._note(self._skipped, run_id, record.seq, record.event, None)


def export_run(
    records: Iterable[Record],
    *,
    tracer_provider: TracerProvider | None = None,
    capture_content: bool = False,
    max_content_chars: int = DEFAULT_MAX_CONTENT_CHARS,
    agent_name: str | None = None,
    provider_name: str | None = None,
) -> str:
    """Send a stored run log to OpenTelemetry as a trace, and return the trace id (32 hex).

    ``records`` is the run's log as ``await journal.load(run_id)`` returns it. The spans are
    the ones ``OpenTelemetryHooks`` with the same settings emits for the run, at the times the
    log records. So exporting twice, or a year later, gives the same trace. A log that ends
    while the run is working, paused, or waiting for its provider gives the spans of what it
    holds: its last segment ends at its last record. Every log the agent writes exports, and
    so does one whose records leave out ``at`` (see ``_Trace.apply``).

    The settings mean what they mean for ``OpenTelemetryHooks``. No metrics are recorded: a
    measurement has no time of its own, so an export would count old work as new.

    Raises ``ConfigError`` for bad settings or a missing OpenTelemetry API, ``TypeError`` when
    ``records`` is not a list of ``Record`` (a load that was not awaited, for one), and
    ``LogError`` for a log no run could have written. Each is raised before any span is sent.
    """
    if inspect.isawaitable(records):
        if inspect.iscoroutine(records):
            records.close()  # never awaited, so it would warn when collected
        raise TypeError(
            "export_run takes the records of a stored log, and got something to await: "
            "write export_run(await journal.load(run_id))"
        )
    settings = _check_settings(
        capture_content=capture_content,
        max_content_chars=max_content_chars,
        agent_name=agent_name,
        provider_name=provider_name,
    )
    _require_otel()
    tracer = _tracer(tracer_provider)
    log = list(records)
    for item in log:
        if not isinstance(item, Record):
            raise TypeError(
                f"export_run takes the records of a stored log (journal.load), not "
                f"{type(item).__name__}: only records carry the times spans need"
            )
    if not log:
        raise LogError("the log is empty: there is no run to export")
    first = log[0].event
    if not isinstance(first, RunStarted):
        raise LogError(f"the log starts with {first.type}, not run_started")
    trace = _Trace(first.run_id, settings)
    ops = [op for record in log for op in trace.apply(record, emit=True)]
    ops += trace.finish()  # every check has passed: now send
    _Emitter(tracer).emit(_Spans(trace), ops)
    return f"{trace.trace_id:032x}"
