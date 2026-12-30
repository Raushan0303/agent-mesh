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
        execute_tool <tool>     one per tool result, and one per attempt that was cut off or
                                ended in a wait for an agent that the tool had asked
                                (and one for money that a call reports after its result)
      invoke_agent          segment 2: the run after a person answered
        ...

The run span has the ids of the run's context, which every process derives from the log, so
segments sent by any process, hours later, hang from it. Backends need such a root: Langfuse
builds the trace from it, and LangSmith drops a span whose parent never arrives (it is marked
``langsmith.is_root``).

Every span's id comes from the log, not from chance, so a copy sent by another process or by an
export has the same id. A process that is killed loses the spans its exporter had not sent yet,
and nobody can tell which. So the process that goes on with a run sends the run span and every
earlier segment again, and the lost one is closed. It does not send the model and tool calls
again: they carry the cost, and a backend that keeps both copies would count it twice. An
export of the log sends them all, each under its own id (``export_run``), and so does the
takeover itself with ``resend_calls=True``, for a backend that keeps one span for each id.

A run that another run's tool call started has a trace of its own. Its run span links to the
span of that call, and names the run and the call. When the process that did both is killed, the
one that goes on with the first run also sends the run span and the segments of the runs its log
names (``Agent.as_tool``), by their own agents' hooks. ``export_with_children`` sends a run and
all of those whole.

A pause (``needs_approval``, ``outcome_unknown``) ends a segment, and the resume starts the
next one in the same trace, however many hours and processes later. So does a model call that
failed in a way that may pass (``provider_unavailable``): the run stays open until a later
``arun`` asks again. Approval and outcome requests, decisions and reports, and cancel requests
are events on the segment spans. Money is read from the SDK's own fold (``RunState``), never
summed here: a segment's ``meshloop.usage.cost_usd`` is what the run spent during it, the
reservations of calls whose end nobody saw included, so a run's segments add up to its
``RunResult.cost_usd``. The keys backends read money from, ``gen_ai.usage.cost`` and
``operation.cost``, are on the ``chat`` spans only, each with what its call cost, reservations
included. So a backend's sum over a trace is what the run's model calls cost, and counts nothing
twice. It leaves out what tools report that they spent, and what stays reserved for a paid call
that was cut off: that is on the spans of the tool call, as ``meshloop.usage.cost_usd``. The two
together are the whole cost of a run that has ended. For that, a call that was still open then has a
span, also when no record says that it started, and so has what a call spends after its result (a
thread that works on after its timeout), marked ``meshloop.tool.late_cost``.
``adr/0004-opentelemetry.md`` explains why.

Message content is recorded only with ``capture_content=True``: prompts, replies, tool
arguments and results, error texts, and who decided on a call and what they wrote. Each content
attribute is then cut to ``max_content_chars`` characters. The message attributes stay valid JSON. Tool arguments and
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

import asyncio
import contextlib
import contextvars
import hashlib
import inspect
import json
import logging
import math
import threading
import time
import weakref
from collections import OrderedDict
from collections.abc import Callable, Iterable, Iterator, Sequence
from concurrent.futures import Future
from dataclasses import dataclass, field, replace
from functools import partial
from queue import SimpleQueue
from typing import TYPE_CHECKING, Any, Literal, TypeGuard, TypeVar, assert_never

from ._subagent import AgentTool
from .agent import CANCELLED_INSIDE, MODEL_ATTEMPTS, Agent, Hooks, showing
from .context import COMPACTION_ATTEMPTS, with_summary
from .errors import ConfigError, LogError
from .events import (
    AnswerRejected,
    ApprovalDecided,
    ApprovalRequested,
    CancelRequested,
    ChildrenWaiting,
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
    RunPickedUp,
    RunResumed,
    RunStarted,
    StopRequested,
    ToolFinished,
    ToolOutputStored,
    ToolReserved,
    ToolSpent,
    ToolStarted,
)
from .journal import Journal
from .providers import PRESETS
from .recovery import _agent_for
from .state import LIMIT_BEHIND, RunState, waiting_reason
from .types import (
    AssistantMessage,
    Message,
    ModelCost,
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
    "DEFAULT_TIMEOUT_S",
    "SCHEMA_URL",
    "SEMCONV_VERSION",
    "OpenTelemetryHooks",
    "export_run",
    "export_with_children",
    "run_trace_id",
]

SEMCONV_VERSION = "1.41.0"
SCHEMA_URL = f"https://opentelemetry.io/schemas/{SEMCONV_VERSION}"
DEFAULT_MAX_CONTENT_CHARS = 8192
DEFAULT_MAX_RUNS = 1000
DEFAULT_TIMEOUT_S = 5.0  # the longest one record's tracing may hold its run
# How long an event loop stands still for the hook's thread before it goes on with other work and
# is told later. A record's spans take a tenth of this to make, and being told costs more.
_GLANCE_S = 0.001
# What a record waits, as a share of timeout_s, once its run has waited a whole timeout_s for
# nothing: an exporter that hangs, gives up and hangs again must not cost the run each time.
_WARY_SHARE = 0.01
# Reads of the journal that did not end in time and still go on: with this many, no other is
# started, so a disk that never answers does not collect a thread for every run.
_MAX_LATE_READS = 4
# Apart from the notes, which max_runs bounds: a max_runs set too low makes a hook let go of
# runs in flight and pick them up again, and that must not look like a process that was killed.
TRACED_RUNS_REMEMBERED = 10_000  # a trace id and a position each: about a megabyte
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
    {None, "timeout", "exception", "bad_arguments", "denied", "did_not_happen"}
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
_PARENT_RUN = "meshloop.run.parent_id"  # the run whose tool call started this one
_PARENT_CALL = "meshloop.run.parent_call_id"
_CHILD_RUN = "meshloop.tool.child_run_id"  # the run this tool call started
_SEGMENT = "meshloop.run.segment"
# On a segment sent before it ended (the process stopped tracing the run, or the log goes no
# further): whoever goes on with the run sends the whole segment later, under the same span id.
_IN_PROGRESS = "meshloop.run.in_progress"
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
_CACHE_BREAK = "meshloop.prompt.break"  # the first part of the request that broke the cache
# What each model of a call that more than one served used and cost (a server-side fallback), in
# the order they ran, as a JSON array: a span attribute holds no nested values.
_BY_MODEL = "meshloop.usage.by_model"
_MAX_MODELS = 16  # models in that attribute: no fallback list is near as long
# On the span of a call that asks for a summary (ADR 0011): that it does, and, once there is a
# summary, the last turn it stands for.
_COMPACTION = "meshloop.compaction"
_COMPACTED_THROUGH = "meshloop.compaction.through_turn"
_ATTEMPT = "meshloop.tool.attempt"
_COST_UNKNOWN = "meshloop.tool.cost_unknown"  # it spent money, and could not say how much
# On the span of an attempt that ended because an agent it had asked was not over. The call went
# on with another one.
_WAITED = "meshloop.tool.waited"
# On a span that holds only what a call spent after its own span was sent.
_LATE_COST = "meshloop.tool.late_cost"
_VERDICT = "meshloop.tool.verdict"  # what the tool's own check said of the call
_VERDICT_NOTE = "meshloop.tool.verdict_note"  # with capture_content only
_PARTLY_DONE = "meshloop.tool.partly_done"  # it failed after it had changed the outside world
_REPEATS = "meshloop.tool.repeats"  # it was not run: the id of the earlier call it repeats
_APPROVED = "meshloop.approval.approved"
_RETRY = "meshloop.approval.retry"  # the person said no and asked for a changed call
_DECIDED_BY = "meshloop.approval.by"  # with capture_content only: it may name a person
_DECISION_NOTE = "meshloop.approval.note"  # with capture_content only
_TRUNCATED = "meshloop.content.truncated"
# LangSmith keeps a span whose parent never arrives only once some span says it is the root.
_IS_ROOT = "langsmith.is_root"
# What a model call cost, under the names backends read money from: gen_ai.usage.cost
# (Langfuse, which documents a cost on generations only) and operation.cost (Logfire). Neither
# is in the GenAI conventions. Only chat spans carry them, never segments or tools, so a backend
# that sums them over a trace gets what the run's model calls cost, reservations included, and
# counts no call twice (default taken 2026-12-26, owner to confirm; see ADR 0004).
_BACKEND_COSTS = ("gen_ai.usage.cost", "operation.cost")
_RUN_SPAN = "run"  # the name of the run span, followed by the agent's name when it has one

# Span events on a segment's invoke_agent span.
APPROVAL_REQUESTED = "meshloop.approval.requested"
APPROVAL_DECIDED = "meshloop.approval.decided"
OUTCOME_REQUESTED = "meshloop.outcome.requested"
OUTCOME_REPORTED = "meshloop.outcome.reported"
OUTCOME_VERIFIED = "meshloop.outcome.verified"  # the tool's own check said what a call did
OUTCOME_FOUND = "meshloop.outcome.found"  # a call that was cut off: the log of its run said it
CANCEL_REQUESTED = "meshloop.cancel.requested"

_log = logging.getLogger("meshloop.otel")

_T = TypeVar("_T")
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


def _parent_of(started: Event) -> tuple[str | None, str | None]:
    """(run id, call id) of the tool call that started this run, or (None, None). Read by name:
    a log from before a run named its parent has neither field."""
    run_id = getattr(started, "parent_run_id", None)
    call_id = getattr(started, "parent_call_id", None)
    known = isinstance(run_id, str) and isinstance(call_id, str)
    return (run_id, call_id) if known else (None, None)


def _span_id(run_id: str, nonce: str, kind: str, *key: str | int) -> int:
    """The span id of one part of a run, from the log alone, so every process that sends that
    span, and every export, sends it under one id. The first 8 bytes of a SHA-256 of the JSON
    array ``["meshloop/otel/span/v1", run_id, nonce, kind, *key]``, encoded as in ``_run_ids``.
    The parts: ``segment`` and the ``seq`` of its first record; ``chat`` and the ``seq`` of the
    call's request (of its reply or failure, in a log with no requests); ``tool``, the call id
    and the attempt (1 for a tool whose starts are not logged, or the next number when the run had
    ended before it did; 0 for a call that never ran); ``late_cost`` and the ``seq`` of the record.
    A test pins the values, since a changed recipe would tear a run in progress apart."""
    parts = json.dumps(["meshloop/otel/span/v1", run_id, nonce, kind, *key], separators=(",", ":"))
    return int.from_bytes(hashlib.sha256(parts.encode()).digest()[:8], "big") or 1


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
    # (trace id, span id) of the tool call that started this run, in its parent's trace.
    link: tuple[int, int] | None = None


@dataclass(frozen=True, slots=True)
class _Open:
    """Start the span of a segment (``invoke_agent``)."""

    name: str
    start_ns: int
    attributes: Attributes
    span_id: int


@dataclass(frozen=True, slots=True)
class _Leaf:
    """A whole child span of the open segment: a model call or a tool call."""

    name: str
    kind: Literal["client", "internal"]
    start_ns: int
    end_ns: int
    attributes: Attributes
    span_id: int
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
    # Where this process's part of the segment began: what it adds to the duration metric. None
    # for a segment that other processes did whole.
    live_ns: int | None = None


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
    that is reservations (``reserved_usd``), the part that is tool calls, reservations included,
    and whether the cost is known (``cost_known``)."""

    cost: float = 0.0
    reserved: float = 0.0
    tools: float = 0.0
    known: bool = True

    @classmethod
    def of(cls, state: RunState) -> _Money:
        tools = state.tool_cost_usd + state.tool_reserved_usd
        return cls(state.cost_usd, state.reserved_usd, tools, state.cost_known)


@dataclass(slots=True)
class _CallSpans:
    """One tool call as its spans show it: its attempts, and what its next span has to say."""

    attempt: int = 0  # the last attempt the log tells of: a part of its span's id
    began: int | None = None  # when that one started; None when the log does not say
    shown: bool = False  # that one has its span
    known: bool = False  # a record proves that the agent has the tool
    child: str | None = None  # a run that the call started
    told: int = 0  # when the log last told of its money or its run
    spent: float = 0.0  # what it reported, and no span shows yet
    unpriced: bool = False  # it spent an amount it could not name, and no span says so yet
    held: float = 0.0  # what its attempt may have cost beyond its reports (RunState.reported_by)
    held_shown: float = 0.0  # the part of ``held`` that is on a span
    held_before: float = 0.0  # the same difference, left over from the attempts before

    def begins(self, at: int, held: float) -> None:
        """A record says that an attempt starts. The one before it has its span by now."""
        self.attempt, self.began, self.shown, self.known = self.attempt + 1, at, False, True
        self.held_before += self.held - self.held_shown
        self.held, self.held_shown = held, 0.0

    def takes(self) -> Attributes:
        """The money that no span of the call shows yet, for the one that is made now: nothing
        when there is none. As on a segment, the reservation is a part of the cost, and a later
        span takes back (below zero) what a report took the place of. An amount the call could
        not name is said, since no attribute would look like that."""
        held = self.held_before + self.held - self.held_shown
        cost = self.spent + held
        attributes: Attributes = {}
        if (self.spent or held) and math.isfinite(cost):
            attributes[_COST] = cost
        if held and math.isfinite(held):
            attributes[_RESERVED] = held
        if self.unpriced:
            attributes[_COST_UNKNOWN] = True
        self.spent, self.unpriced = 0.0, False
        self.held_shown, self.held_before = self.held, 0.0
        return attributes

    @property
    def owes(self) -> bool:
        """Whether the call has something that only a span of it can show: money, or being the
        call that its child run's trace links to (the first attempt)."""
        held = self.held_before + self.held - self.held_shown
        return bool(self.spent or held or self.unpriced) or self.unlinked

    @property
    def unlinked(self) -> bool:
        return self.child is not None and self.attempt == 0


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
    if isinstance(event, ModelResponded) and event.cost_by_model:
        attributes[_BY_MODEL] = _by_model(event.cost_by_model)
    return attributes


def _by_model(parts: Sequence[ModelCost]) -> str:
    """Each model's tokens and cost under the names a chat span has for them. What is unknown is
    left out, as it is there."""
    shown: list[dict[str, Any]] = []
    for part in parts[:_MAX_MODELS]:
        item: dict[str, Any] = {_RESPONSE_MODEL: _label(part.model)}
        if part.usage is not None:
            item[_INPUT_TOKENS] = part.usage.input_tokens
            item[_OUTPUT_TOKENS] = part.usage.output_tokens
            item[_CACHE_READ_TOKENS] = part.usage.cache_read_tokens
            item[_CACHE_WRITE_TOKENS] = part.usage.cache_write_tokens
        if part.cost_usd is not None and math.isfinite(part.cost_usd):
            item[_COST] = part.cost_usd
        shown.append(item)
    return _dump(shown)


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
    span operations it causes; equal logs give equal operations. With ``emit=False``, for the
    records another process already traced, it leaves out the model and tool calls, whose spans
    carry money, and returns the rest: the run span and the segments.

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

    def __init__(self, run_id: str, settings: _Settings, parent_nonce: str | None = None) -> None:
        self.run_id = run_id
        self.parent_nonce = parent_nonce  # of the run that started this one, for the link to it
        self.run_label = clean_text(run_id)
        self.settings = settings
        self.state = RunState()  # the SDK's own fold: it refuses a log no run could write
        self.trace_id = 0
        self.span_id = 0  # of the run's context, the parent of every segment
        self.run_ns = 0  # when the run began: the time of its run span
        self.provider = settings.provider_name or "_OTHER"
        self.model = ""
        self.segment = 0
        self.phase: Literal["none", "open", "pausing"] = "none"
        self.pause: StopReason | None = None  # while pausing: the reason the segment will end
        self.live_ns: int | None = None  # where the part of the segment folded with emit began
        self.end_ns = 0  # the latest time in the current segment
        self.clock_ns = 0  # the latest time any record gave: where one without a time goes
        self.totals = _Totals()  # tokens of the replies emitted under the current segment
        self.base = _Money()  # what the run had spent when the current segment began
        self.lost = 0  # model attempts lost under the current segment
        self.call_base = _Money()  # what the run had spent before the model call in flight
        self.request_ns = 0  # when the model call in flight was requested
        self.request_timed = False  # that request's record had a time of its own
        self.request_seq = 0  # that request's place in the log, which names the call's span
        self.request_shown = False  # it has its span: the run ended with it in the air
        self.seq = 0  # the place of the record being folded
        self.calls: dict[str, _CallSpans] = {}  # the tool calls that ran or spent, by call id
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
        before, by_tools = _Money.of(self.state), self.state.tool_cost_usd
        waited = set(self.state.child_waits)
        self.state.apply(event)
        if isinstance(event, ToolFinished | ToolOutputStored | ToolSpent):
            self._note_spent(event, self.state.tool_cost_usd - by_tools, at)
        cost = self._call_cost(event, pending, before)
        if isinstance(event, _Asked):
            self.call_base = before
        self.clock_ns = max(self.clock_ns, at)
        ops: list[_Op] = []
        if isinstance(event, RunPaused) and self.phase != "open":
            # The segment ends, or has ended, at the pause's last request. In another process
            # than the one that wrote the requests it adds no segment: nothing was done in it.
            if self.phase == "pausing":
                ops += self._close(self.pause, money=before)
            return ops
        if self.phase == "pausing" and not self._continues_pause(event):
            ops += self._close(self.pause, money=before)  # it ended at the record before
        if isinstance(event, RunStarted):
            self._begin(event)
            self.run_ns = at
            ops.append(self._run_span())
        if self.phase == "none":
            ops.append(self._open(start, before, record.seq))
        if emit and self.live_ns is None:
            self.live_ns = start
        self.end_ns = max(self.end_ns, at)
        self.seq = record.seq
        if isinstance(event, ToolStarted | ToolReserved) and event.call_id in waited:
            ops += self._waited_span(event.call_id, emit=emit)
        ops += self._record(event, at, start, pending, emit=emit, sent=sent, timed=timed, cost=cost)
        ops += self._maybe_end(event)
        return ops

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
        over the call, less what tools moved it meanwhile (a report that came late), which is on
        spans of theirs. Called once the fold holds ``event``; ``before`` is what the run had spent
        until then.

        None when ``event`` ends no model call, or when the log cannot tell the call's cost: a
        reply with no price, or an attempt lost with no reservation."""
        match event:
            case ModelResponded() | ModelFailed() | ContextCompacted() | CompactionFailed():
                base = self.call_base if pending is not None else before
                now, lost = _Money.of(self.state), event.lost_attempts
                if (isinstance(event, _Answered) or _replied(event)) and _cost(event) is None:
                    return None
            case ModelRequested() | CompactionRequested() | RunFinished() if pending is not None:
                # It was cut off.
                base, now, lost = self.call_base, before, 1
            case _:
                return None
        spent = now.cost - base.cost - (now.tools - base.tools)
        reserved = pending.reserved_usd if pending is not None else None
        return spent if math.isfinite(spent) and not (lost and reserved is None) else None

    def _spans_of(self, call_id: str) -> _CallSpans:
        return self.calls.setdefault(call_id, _CallSpans())

    def _note_spent(
        self, event: ToolFinished | ToolOutputStored | ToolSpent, moved: float, at: int
    ) -> None:
        """Keep what a call spent for its next span. ``moved``: how far the fold's own count of
        the tools' money went with this record. So a run that two records or two copies of a call
        report is on one span, as it is counted once in the run's cost."""
        call = self._spans_of(event.call_id)
        call.told, call.spent = at, call.spent + moved
        call.held = self._held_by(event.call_id)
        if event.cost_usd is None:
            call.unpriced = True
        elif event.child_run_id is not None:  # all that run cost: it replaces what was unknown
            call.unpriced = False
        call.child = event.child_run_id or call.child

    def _held_by(self, call_id: str) -> float:
        """What the fold counts for a call beyond its reports: the rest of its reservation."""
        reserved, reported = self.state.reported_by(call_id)
        return max(0.0, (reserved or 0.0) - reported)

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

    def _run_span(self) -> _RunSpan:
        """The trace's root, at the run's start. Zero-length, since a run may last for days
        over many processes and a span cannot stay open that long: sent at once, it reaches
        the backend before any segment. It carries what names the run, never content. It is a
        function of the log and the settings, so every copy sent is the same span."""
        attributes = self._common("invoke_agent")
        attributes.update({_REQUEST_MODEL: self.model, _IS_ROOT: True})
        name = _RUN_SPAN
        if self.settings.agent_name is not None:
            attributes[_AGENT_NAME] = self.settings.agent_name
            name = f"{_RUN_SPAN} {self.settings.agent_name}"
        parent, call_id = _parent_of(self.state.events[0])
        link: tuple[int, int] | None = None
        if parent is not None and call_id is not None:
            attributes.update({_PARENT_RUN: clean_text(parent), _PARENT_CALL: _label(call_id)})
            if self.parent_nonce is not None:  # the first attempt: the log starts a run once
                trace_id, _ = _run_ids(parent, self.parent_nonce)
                link = (trace_id, _span_id(parent, self.parent_nonce, "tool", call_id, 1))
        return _RunSpan(name, self.run_ns, attributes, link)

    def _open(self, start: int, before: _Money, seq: int) -> _Open:
        """Begin a segment at ``start``, with record ``seq``; ``before`` is what the run had
        spent until then."""
        self.segment += 1
        self.end_ns = start
        self.phase, self.pause, self.live_ns = "open", None, None
        self.totals, self.base, self.lost = _Totals(), before, 0
        attributes = self._common("invoke_agent")
        attributes.update({_REQUEST_MODEL: self.model, _SEGMENT: self.segment})
        name = "invoke_agent"
        if self.settings.agent_name is not None:
            attributes[_AGENT_NAME] = self.settings.agent_name
            name = f"invoke_agent {self.settings.agent_name}"
        started = self.state.started
        if self.settings.capture_content and self.segment == 1 and started is not None:
            content = _Content(self.settings.max_content_chars)
            content.put(_SYSTEM, *self._system_instructions())
            content.items(_INPUT_MESSAGES, [_user_message(started.input)])
            attributes.update(content.attributes)
        return _Open(name, start, attributes, self._id("segment", seq))

    def _close(
        self,
        stop: StopReason | None,
        *,
        finished: RunFinished | None = None,
        failure: _Failure | None = None,
        money: _Money | None = None,
    ) -> list[_Op]:
        """End the open segment. ``stop``: why (None when the log does not say, as at the end
        of a log that stops while the run works: the span then says that it is not whole).
        ``money``: what the run had spent at the segment's end, when that is not the state
        after this record.

        The segment's cost is the fold's ``cost_usd`` at its end minus at its start, and its
        reservations the same for ``reserved_usd``: the money of the stretch as the SDK
        counts it, so the segments of a run add up to ``RunResult.cost_usd``. Both are left
        out while the fold cannot tell the cost (``cost_known`` False)."""
        live_ns = self.live_ns
        self.phase, self.pause, self.live_ns = "none", None, None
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
        else:
            attributes[_IN_PROGRESS] = True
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
        return [_Close(self.end_ns, attributes, error, description, live_ns)]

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
            case ChildrenWaiting():  # one record for the whole pause
                return self._close(waiting_reason(event.children))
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
            c not in state.started_calls or c in turn.results or c in state.outcome_requests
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
        """The spans and events one record causes, after updating what later records need. The
        spans of model and tool calls only with ``emit``: they carry the cost, and the process
        that saw them happen sent them.
        ``pending``: the model request that was in the air before this record. ``cost``: what
        the model call this record ends cost (``_call_cost``)."""
        if pending is None:  # a reply with no request before it (an older log) names its own span
            self.request_seq = self.seq
        cut: list[str] = []  # calls whose last attempt this record shows was cut off
        lost: _Asked | None = None  # a model request this record shows was cut off
        match event:
            case ModelRequested() | CompactionRequested():
                lost = pending  # asked again: the last request got no reply and no failure
            case ToolStarted() | ToolReserved():  # again: the attempt before it was cut off
                cut.append(event.call_id)
            case ToolFinished(reported=True) | ToolFinished(verified=True) | OutcomeRequested():
                cut.append(event.call_id if isinstance(event, ToolFinished) else event.call.id)
            case ToolFinished() if event.error in _NOT_RUN:
                # Not the result of the attempt that started (a hook blocked the retry of a
                # call a crash cut off): that attempt never finished.
                cut.append(event.call_id)
            case RunFinished():
                lost = pending  # the run ended with a model call in the air
                turn = self.state.last_turn
                calls = turn.pending if turn is not None else ()
                cut += [c.id for c in calls]
        ops: list[_Op] = []
        if lost is not None and not self.request_shown:  # else a raise opened the run again
            self.request_shown = True
            self.lost += 1
            if emit:
                ops.append(self._lost_request(lost, cost))
        for call_id in cut:
            if self._was_cut_off(event, self._spans_of(call_id)):
                span = self._cut_off_span(call_id)
                if emit:
                    ops.append(span)
        if isinstance(event, ToolStarted | ToolReserved):
            self._spans_of(event.call_id).begins(at, self._held_by(event.call_id))
        elif isinstance(event, _Asked):
            self.request_ns, self.request_timed, self.request_seq = at, timed, self.seq
            self.request_shown = False
        match event:
            case RunStarted() | RunFinished():
                pass  # a segment begins and ends in apply
            case ModelRequested() | CompactionRequested() | ToolStarted() | ToolReserved():
                pass  # its span waits for the result, a failure, or proof of a cut-off
            case ModelResponded() | ContextCompacted():
                self.totals.add(event.usage)
                self.lost += event.lost_attempts
                if emit:
                    ops.append(self._chat(event, start, at, sent, timed=timed, cost=cost))
            case ModelFailed() | CompactionFailed():
                if _replied(event):
                    self.totals.add(event.usage)
                self.lost += event.lost_attempts
                # Its length runs from the request, so without the request's time it is
                # unknown: a span, but no duration point (a 0 s point would be made up).
                measured = timed and self.request_timed
                if emit:
                    ops.append(self._failed(event, start, at, sent, timed=measured, cost=cost))
            case ToolFinished(verified=True):  # no run of the tool gave this result
                ops += self._outcome(OUTCOME_VERIFIED, event, at, emit=emit)
            case ToolFinished(reported=False) if self._has_its_span(event):
                ops += self._outcome(OUTCOME_FOUND, event, at, emit=emit)
            case ToolFinished(reported=False):
                span = self._tool(event, start, at, timed=timed)
                if emit:
                    ops.append(span)
            case ToolFinished():
                ops += self._outcome(OUTCOME_REPORTED, event, at, emit=emit)
            case ApprovalRequested():
                ops.append(self._mark(APPROVAL_REQUESTED, at, event.call.id, arguments=True))
            case OutcomeRequested():
                ops.append(self._mark(OUTCOME_REQUESTED, at, event.call.id))
            case ApprovalDecided():
                decided = self._decision(event)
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
            case RunPickedUp() | RunResumed():
                pass  # the segment it begins is what a trace shows of it
            case ToolSpent():
                # On the segment, and on the call's next span. A call that has its result gets no
                # other one, so what it spends after it has a span of its own.
                if event.call_id in self.state.turns[event.turn - 1].results:
                    ops += self._late(event.call_id, event.turn, at, emit=emit)
            case ChildrenWaiting():  # the segment ends here, with the reason (see _maybe_end)
                for child in event.children:
                    call = self._spans_of(child.call_id)
                    call.child, call.known, call.told = child.run_id, True, at
            case _:
                assert_never(event)
        return ops

    def _id(self, kind: str, *key: str | int) -> int:
        """The id of one of the run's spans (``_span_id``)."""
        started = self.state.started
        assert started is not None  # a span belongs to a run that began: the fold checked it
        return _span_id(started.run_id, started.nonce, kind, *key)

    def _common(self, operation: str) -> Attributes:
        return {
            _OPERATION: operation,
            _PROVIDER: self.provider,
            _CONVERSATION: self.run_label,
            _RUN_ID: self.run_label,
        }

    def _call(self, call_id: str, number: int = 0) -> tuple[str, str, int]:
        """(tool name, arguments, turn) of a call of turn ``number``, by default the current."""
        turn = self.state.turns[number - 1]
        call = turn.call(call_id)
        assert call is not None  # the fold checked that it exists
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
            if event.prefix_break is not None:
                attributes[_CACHE_BREAK] = event.prefix_break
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
            self._id("chat", self.request_seq),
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
            self._id("chat", self.request_seq),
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
        at, span_id = self.request_ns, self._id("chat", self.request_seq)
        return _Leaf(f"chat {self.model}", "client", at, at, attributes, span_id, error=_CUT_OFF)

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
        proven = self._spans_of(event.call_id).known or (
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
        call = self._spans_of(event.call_id)
        ran = event.error not in _NOT_RUN  # a call that did not run is no attempt
        if ran:
            if not call.attempt or call.shown:  # no record says that this attempt started
                call.attempt, call.began = call.attempt + 1, None
            if call.began is not None or call.attempt > 1:
                attributes[_ATTEMPT] = call.attempt
        call.shown = True
        child = getattr(event, "child_run_id", None)  # not in every log: see _parent_of
        if isinstance(child, str):
            attributes[_CHILD_RUN] = clean_text(child)
        attributes.update(call.takes())
        attributes.update(self._verdict(event))
        if event.partly_done:
            attributes[_PARTLY_DONE] = True
        if event.repeats is not None:
            attributes[_REPEATS] = clean_text(event.repeats)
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
            self._id("tool", event.call_id, call.attempt if ran else 0),
            error=event.error,
            description=description,
            measured=timed and ran,
        )

    def _has_its_span(self, event: ToolFinished) -> bool:
        """Whether the attempt that this result is of was already shown as cut off: a person was
        asked, and then the run it had started ended by itself."""
        asked = event.call_id in self.state.outcome_requests
        return asked and event.error not in _NOT_RUN and self._spans_of(event.call_id).shown

    def _was_cut_off(self, event: Event, call: _CallSpans) -> bool:
        """Whether ``event`` shows that an attempt of ``call`` was cut off which has no span yet.

        No record says that a plain read started. When the run ends without its result, what it
        spent or the run it started tells of it, and that needs a span. So it does each time the
        run ends again, after a raise, when the call has spent more."""
        if call.began is None or call.shown:
            ends = isinstance(event, RunFinished) and call.owes
            blocked = isinstance(event, ToolFinished) and call.unlinked
            if not ends and not blocked:
                return False
            call.attempt, call.began = call.attempt + 1, None
        call.shown = True
        return True

    def _late(self, call_id: str, turn: int, at: int, *, emit: bool) -> list[_Op]:
        """A zero-length span for what a call spent after its last one: a thread went on after its
        timeout, or a person's report ended a call that had been shown as cut off. Nothing when
        that is nothing. Such a span is no attempt, and its id is that of the record, unless the
        call has a run that links to it and no other span."""
        call = self._spans_of(call_id)
        span_id, first, money = self._id("late_cost", self.seq), call.unlinked, call.takes()
        if first:
            call.attempt, span_id = 1, self._id("tool", call_id, 1)
        if not emit or not (money or first):
            return []
        name, _, turn = self._call(call_id, turn)
        attributes = self._tool_attributes(call_id, name, turn) | money | {_LATE_COST: True}
        if call.child is not None:
            attributes[_CHILD_RUN] = clean_text(call.child)
        title = f"execute_tool {_label(name)}" if call.known else "execute_tool"
        return [_Leaf(title, "internal", at, at, attributes, span_id)]

    def _verdict(self, event: ToolFinished) -> Attributes:
        """What the tool's own check said of the call. Its note may quote anything: content."""
        if event.verdict is None:
            return {}
        said: Attributes = {_VERDICT: event.verdict}
        if self.settings.capture_content and event.verdict_note:
            content = _Content(self.settings.max_content_chars)
            content.text(_VERDICT_NOTE, event.verdict_note)
            said.update(content.attributes)
        return said

    def _waited_span(self, call_id: str, *, emit: bool) -> list[_Op]:
        """The span of an attempt that ended in a wait for an agent, now that the call goes on with
        another one: from its start to when the log last told of it. It had told all it spent, so
        nothing stays reserved for it (``RunState._hold``). None when it has one: the run had ended
        in between."""
        call = self._spans_of(call_id)
        call.held = 0.0
        if call.began is None or call.shown:
            return []
        call.shown = True
        span = self._cut_off_span(call_id)
        del span.attributes[_ERROR_TYPE]
        span.attributes[_WAITED] = True
        ended = max(call.began, call.told)
        return [replace(span, end_ns=ended, error=None)] if emit else []

    def _cut_off_span(self, call_id: str) -> _Leaf:
        """A zero-length span at the time the attempt started: the log says when it began,
        not when, or whether, it ended. For a read that no record says started, at the time the
        log last told of it. Only a tool the agent has is started, so its name is a real tool's."""
        call = self._spans_of(call_id)
        name, arguments, turn = self._call(call_id)
        attributes = self._tool_attributes(call_id, name, turn)
        attributes.update({_ATTEMPT: call.attempt, _ERROR_TYPE: _CUT_OFF, **call.takes()})
        if call.child is not None:
            attributes[_CHILD_RUN] = clean_text(call.child)
        if self.settings.capture_content:
            content = _Content(self.settings.max_content_chars)
            content.text(_TOOL_ARGUMENTS, arguments)
            attributes.update(content.attributes)
        at = call.began if call.began is not None else call.told
        span_id = self._id("tool", call_id, call.attempt)
        title = f"execute_tool {_label(name)}" if call.known else "execute_tool"
        return _Leaf(title, "internal", at, at, attributes, span_id, error=_CUT_OFF)

    def _decision(self, event: ApprovalDecided) -> Attributes:
        """What a person decided, and with ``capture_content`` who it was and what they wrote: a
        name is personal data and a note is free text, so neither leaves the log unasked. The
        three later fields are read by name, since a log from before them has none."""
        decided: Attributes = {_APPROVED: event.approved}
        if getattr(event, "retry", False):
            decided[_RETRY] = True
        if self.settings.capture_content:
            content = _Content(self.settings.max_content_chars)
            for key, field_name in ((_DECIDED_BY, "by"), (_DECISION_NOTE, "note")):
                text = getattr(event, field_name, None)
                if text:
                    content.text(key, text)
            decided.update(content.attributes)
        return decided

    def _outcome(self, name: str, event: ToolFinished, at: int, *, emit: bool) -> list[_Op]:
        """A result that no attempt of the call gave while it had a span of its own: a person's
        report, its check's word, or what the log of the run it started says. With it, what the
        call has spent since that span."""
        extra = self._verdict(event)
        if name == OUTCOME_FOUND and event.error is not None:
            extra[_ERROR_TYPE] = event.error
        mark = self._mark(name, at, event.call_id, result=event.output, extra=extra)
        return [mark, *self._late(event.call_id, event.turn, at, emit=emit)]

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

    The OpenTelemetry API cannot start a span with ids of the caller's choosing, and every
    span of a run has ids that its log gives, so a process that goes on with the run, and an
    export, send the same span and not one more. The SDK's tracer draws a span's id (and a
    root's trace id) from its ``id_generator``, so this wrapper is set there, on meshloop's own
    tracer only. The plant is per thread, so a span another thread starts meanwhile keeps
    random ids."""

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
        that a span processor starts on this thread while ours starts gets its own."""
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
    if isinstance(ids, _PlantedIds):
        return ids
    if ids is None or not callable(getattr(ids, "generate_span_id", None)):
        return None
    with _PLANT_LOCK:
        ids = real.id_generator
        if not isinstance(ids, _PlantedIds):
            ids = real.id_generator = _PlantedIds(ids)
    return ids


def _start_span(
    tracer: Tracer, trace_id: int, span_id: int, op: _RunSpan | _Open | _Leaf, **options: Any
) -> Span:
    """Start the span of ``op`` with the ids the log gives it. A tracer whose ids cannot be
    chosen gives it one of its own."""
    planter = _id_planter(tracer)
    plant = planter.planted(trace_id, span_id) if planter else contextlib.nullcontext()
    start = op.at_ns if isinstance(op, _RunSpan) else op.start_ns
    with plant:
        return tracer.start_span(op.name, attributes=op.attributes, start_time=start, **options)


def _send_run_span(tracer: Tracer, trace_id: int, span_id: int, op: _RunSpan) -> None:
    """Send the run span with the run context's ids, as a root: its parent is an empty
    context, never the caller's current span. Without a tracer that can take chosen ids,
    no run span is sent (the segments hang from the run context as before), since one with
    other ids would be a second trace."""
    from opentelemetry.context import Context
    from opentelemetry.trace import Link, SpanContext, SpanKind, TraceFlags

    if _id_planter(tracer) is None:
        return
    links = None
    if op.link is not None:
        called_from = SpanContext(*op.link, is_remote=True, trace_flags=TraceFlags(1))
        links = [Link(called_from)]
    span = _start_span(
        tracer, trace_id, span_id, op, context=Context(), kind=SpanKind.INTERNAL, links=links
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

        trace_id = spans.trace.trace_id
        for op in ops:
            match op:
                case _RunSpan():
                    _send_run_span(self.tracer, trace_id, spans.trace.span_id, op)
                case _Open():
                    context = trace.SpanContext(
                        trace_id,
                        spans.trace.span_id,
                        is_remote=True,  # the run lives in its log, outside this process
                        trace_flags=trace.TraceFlags(trace.TraceFlags.SAMPLED),
                    )
                    parent = trace.set_span_in_context(trace.NonRecordingSpan(context))
                    spans.root = _start_span(
                        self.tracer,
                        trace_id,
                        op.span_id,
                        op,
                        context=parent,
                        kind=SpanKind.INTERNAL,
                    )
                    spans.root_start, spans.root_attributes = op.start_ns, op.attributes
                case _Leaf():
                    root = spans.root
                    assert root is not None  # the fold opens a segment before its children
                    span = _start_span(
                        self.tracer,
                        trace_id,
                        op.span_id,
                        op,
                        context=trace.set_span_in_context(root),
                        kind=SpanKind.CLIENT if op.kind == "client" else SpanKind.INTERNAL,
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
                    self._measure_stretch(spans, op.live_ns, end, op.error)

    def measure_so_far(self, spans: _Spans) -> None:
        """Measure what this hook saw of the open segment, before the rest is folded in from
        the log: another process did that, and measured it."""
        trace = spans.trace
        if spans.root is not None:
            self._measure_stretch(spans, trace.live_ns, trace.end_ns, None)
        trace.live_ns = None

    def _measure_stretch(
        self, spans: _Spans, live_ns: int | None, end: int, error: str | None
    ) -> None:
        if live_ns is not None:  # else other processes did it, and measured it
            since = min(max(live_ns, spans.root_start), end)
            self._measure(spans.root_attributes, end - since, error)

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
    final: bool = False  # it finished, and not at a limit: raising one opens a run again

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
    if not isinstance(event, RunFinished):
        return _Note(seq, event, nonce)
    return _Note(seq, None, nonce, final=event.stop_reason not in LIMIT_BEHIND)


def _nonce(spans: _Spans) -> str | None:
    started = spans.trace.state.started
    return started.nonce if started is not None else None


def _nonce_in(log: Sequence[Record]) -> str | None:
    first = log[0].event if log else None
    return first.nonce if isinstance(first, RunStarted) else None


@dataclass(slots=True)
class _Owed:
    """What a hook that meets a run in the middle sends of its past (``_owed``)."""

    seen: int = -1  # the last record this hook had traced itself; -1: it never met the run
    ended: list[_Op] = field(default_factory=list)  # the run span, and each segment that ended
    through: int = 0  # the last record ``ended`` covers
    open: list[_Op] = field(default_factory=list)  # the segment the log leaves open


def _children_named(events: Iterable[Event], since: int = 0) -> dict[str, str]:
    """The runs that a run's tool calls started, by run id, each with its tool's name: those the
    log names from record ``since`` on. A call cut off before its log named a run is made again,
    and goes on with that run itself."""
    tools: dict[str, str] = {}
    children: dict[str, str] = {}
    for seq, event in enumerate(events):
        if isinstance(event, ModelResponded):
            tools.update((call.id, call.name) for call in event.message.tool_calls)
        if seq < since:
            continue
        if isinstance(event, ToolFinished | ToolOutputStored | ToolSpent) and event.child_run_id:
            children[event.child_run_id] = tools.get(event.call_id, "")
        elif isinstance(event, ChildrenWaiting):
            children.update(
                (child.run_id, tools.get(child.call_id, "")) for child in event.children
            )
    return children


def _agent_behind(agent: Agent, tool_name: str) -> Agent | None:
    """The agent that ``agent`` runs as the tool ``tool_name`` (``Agent.as_tool``)."""
    tool = agent.toolbox.get(tool_name)
    return tool.agent if isinstance(tool, AgentTool) else None


def _is_run_of(agent: Agent, log: Sequence[Record]) -> bool:
    """Whether ``agent``, found behind a tool's name, has the configuration this child run
    started with, as a resume checks it. When not, a warning says so and nobody sends the run.
    The tool may run another agent by now, whose hook records texts that the run's own agent
    kept out, and a log cannot tell that from the same agent with a new prompt."""
    started = log[0].event
    if not isinstance(started, RunStarted) or agent._as_started(started) is not None:
        return True  # a log that starts otherwise is refused where it is folded
    _log.warning(
        "meshloop.otel: the trace of run %r was not sent: the agent behind the tool that started "
        "it has other settings now (model, prompt or tools), so its hook may not speak for that "
        "run. export_run(await journal.load(run_id)) sends it with the settings you give.",
        started.run_id,
    )
    return False


def _tracing_hooks(agent: Agent) -> list[OpenTelemetryHooks]:
    return [hook for hook in agent.hooks if isinstance(hook, OpenTelemetryHooks)]


class _Hangs(Exception):
    """The hook's own thread did not finish a piece of work in the time given."""

    def __init__(self, waited_s: float) -> None:
        super().__init__(waited_s)
        self.waited_s = waited_s


_Job = tuple["Future[Any]", contextvars.Context, Callable[[], Any]]


def _work_through(jobs: SimpleQueue[_Job | None], doing: list[Future[Any] | None]) -> None:
    """What a hook's thread runs: each job in turn, until None. ``doing`` holds the one in hand."""
    while (job := jobs.get()) is not None:
        future, context, work = job
        if future.set_running_or_notify_cancel():
            doing[0] = future
            try:
                future.set_result(context.run(work))
            except BaseException as exc:  # the one who waits for it raises it
                future.set_exception(exc)
            doing[0] = None
        del job, future, context, work  # an idle thread keeps no run and no hook alive


class _Worker:
    """One daemon thread for one hook, started when it is first needed. The spans are made
    there, so a span processor or an exporter that hangs holds this thread and not a run, and
    the process can still exit. It ends when its hook is gone."""

    def __init__(self) -> None:
        self._jobs: SimpleQueue[_Job | None] = SimpleQueue()
        self._doing: list[Future[Any] | None] = [None]
        self._thread: threading.Thread | None = None
        self._starting = threading.RLock()  # a signal handler may call close() in here

    def submit(self, work: Callable[[], _T]) -> Future[_T]:
        future: Future[_T] = Future()
        with self._starting:
            if self._thread is None or not self._thread.is_alive():  # a fork leaves it behind
                self._jobs, self._doing = SimpleQueue(), [None]
                self._thread = threading.Thread(
                    target=_work_through,
                    args=(self._jobs, self._doing),
                    name="meshloop-otel",
                    daemon=True,
                )
                self._thread.start()
                weakref.finalize(self, self._jobs.put, None).atexit = False
            # In the caller's context, as when the caller made the spans itself.
            self._jobs.put((future, contextvars.copy_context(), work))
        return future

    @property
    def doing(self) -> Future[Any] | None:
        """The job in hand right now."""
        return self._doing[0]


_Load = Callable[[str], list[Record]]
# The modules whose journals can be read from any thread, by their ``_load``.
_THREAD_READ = frozenset({f"{__package__}.journal", f"{__package__}.journal_sqlite"})


def _blocking_load(journal: Journal | None) -> _Load | None:
    """What ``journal.load`` does, as a function that blocks, for the journals of this package
    that keep their logs in memory or in files. None for any other: its ``load`` may only work
    on the event loop its connections belong to. So for a subclass with a ``load`` of its own,
    which may do more than read."""
    if getattr(getattr(journal, "load", None), "__module__", None) not in _THREAD_READ:
        return None
    load: _Load | None = getattr(journal, "_load", None)
    return load


class _Reader:
    """Reads logs, each on a daemon thread of its own. The journal's threads would not do: who
    waits for one waits until it ends, cancelled or not, since an append must not be left half
    done, and the interpreter waits for them at exit. A read changes nothing, so one that
    hangs can be left behind."""

    def __init__(self) -> None:
        self._late: list[threading.Thread] = []

    def start(self, load: _Load, run_id: str) -> tuple[Future[list[Record]], threading.Thread]:
        self._late = [thread for thread in self._late if thread.is_alive()]
        if len(self._late) >= _MAX_LATE_READS:
            raise TimeoutError(f"the journal has not answered {len(self._late)} earlier reads")
        future: Future[list[Record]] = Future()
        future.set_running_or_notify_cancel()  # so who gives up on it cannot cancel it

        def read() -> None:
            try:
                log = load(run_id)
            except BaseException as exc:  # the one who waits for it raises it
                future.set_exception(exc)
            else:
                future.set_result(log)

        thread = threading.Thread(target=read, name="meshloop-otel-read", daemon=True)
        thread.start()
        return future, thread

    def left(self, thread: threading.Thread) -> None:
        """Nobody waits for this read any more."""
        self._late.append(thread)

    def read(self, load: _Load, run_id: str, limit: float) -> list[Record]:
        """The log, from a thread that may block: ``TimeoutError`` after ``limit`` seconds."""
        future, thread = self.start(load, run_id)
        try:
            return future.result(limit)
        except TimeoutError:
            self.left(thread)
            raise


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
    * A record delivered twice (the hook given twice to one agent) is traced once.
    * When a run went on without this hook (another process drove it, or a process stopped
      between storing a record and showing it to the hooks: ``Hooks.on_event`` is at most
      once), the hook reads the rest of the run from ``journal=``. It then sends the run span
      and every segment of the past again, each under its own span id, since a process that
      was killed may have died with them unsent. A segment that was open ends where the log
      says it did. It never sends a model or tool call that did not reach it: those carry the
      cost, and the process that made the call may have sent it. ``export_run`` sends them, and
      ``resend_calls=True`` makes the hook do it, for a backend that keeps one span for each id.
    * It does the same for each run that a tool call started (``Agent.as_tool``), when it takes
      the first run over and when that call gets its result: the ``OpenTelemetryHooks`` of that
      agent sends what it had not seen, with its own settings, read from its own ``journal=``.
      The record of the first run that brings this up waits for all of them together at most
      the ``timeout_s`` of the first run's hook. A run whose agent has other settings by now is
      not sent, and a warning says so.
      (An earlier hook that raises an exception does not keep a record from this one, and
      neither does a cancel while a record is written: the agent shows the record to every
      observer either way.)
    * A copy of a span equals the first, except a segment sent while it was still open
      (``meshloop.run.in_progress``): the process that ends it sends the whole one under the same
      id. A hook that lost its run (a lease lost, a task cancelled) reads the log before it lets
      go of the run, and sends a segment that ended meanwhile as it ended. It cannot do that
      without ``journal=``, when the journal does not answer, or in ``close()`` with a journal
      that is read on an event loop (see ``aclose``). Then the short copy may arrive last, and a
      backend that keeps the last one shows it until ``export_run`` sends the whole one again.
    * A tracing failure never stops a run. The work is done on a thread of the hook's own, and
      a record waits for it at most ``timeout_s``. An exporter that hangs costs the run that long
      once, and so does a journal; each later hang costs it a hundredth of that. While the
      thread is held the hook skips records, with a warning, and when it is free again it picks
      the run up from ``journal=``. A journal of your own must let go when its ``load`` is
      cancelled: ``agent.run`` and ``asyncio.run`` wait for one that does not, or that left its
      read on asyncio's threads, after the run has its result.
    * ``on_event`` never raises for a telemetry failure: it logs it to the ``meshloop.otel``
      logger and the run goes on, because telemetry must not stop the work it watches.
      Cancellation still propagates.
    * Memory: ``max_runs`` is the most runs this hook traces at once, and each holds the run's
      whole ``RunState``. Set it above the number of runs in flight. A finished run is dropped
      at once, and with ``journal=`` so is a run whose pause the log shows complete, or whose
      provider failed; without one, every such run stays. Past ``max_runs``, a run that waits
      (for a person or a provider) is let go first: its segment is already complete in time.
      Letting go of a run in flight sends its segment before it ended, and a warning says so
      (the 1st, 2nd, 4th... time, with the count, so a ``max_runs`` set too low cannot flood
      the log).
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
        timeout_s: float = DEFAULT_TIMEOUT_S,
        resend_calls: bool = False,
    ) -> None:
        """
        Args:
            tracer_provider, meter_provider: where spans and metrics go. Default: the global
                providers, which are no-ops until an OpenTelemetry SDK is set up.
            journal: the agent's journal. Read when a run reaches this hook in the middle
                (resumed after a restart or in another process), or went on without it.
            capture_content: record prompts, replies, tool arguments and results, error
                texts, and who decided on a call and what they wrote. They may hold personal
                data. Off by default.
            max_content_chars: the most characters one content attribute holds.
            agent_name: ``gen_ai.agent.name``, also in the segment span's name.
            provider_name: ``gen_ai.provider.name``. Default: the model string's preset
                (``groq``, ``openai``...), else ``_OTHER``. Set it when the agent is given
                ``provider=`` or ``base_url=``: the model is then recorded as written, as
                such an agent sends it (``"openai/gpt-4o"`` to OpenRouter stays whole).
            max_runs: the most runs traced at once. Keep it above the runs in flight.
            timeout_s: the longest one record's tracing may hold its run, in seconds.
            resend_calls: True only for a backend that keeps one span for each span id. When
                this hook takes a run over, it then sends the model and tool calls of the past
                again too, so the trace of a killed process repairs itself. A backend that keeps
                every copy it gets would count the cost of each such call twice.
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
        number = isinstance(timeout_s, int | float) and not isinstance(timeout_s, bool)
        if not number or not (math.isfinite(timeout_s) and timeout_s > 0):
            raise ConfigError("timeout_s must be a finite number of seconds above 0")
        if not isinstance(resend_calls, bool):
            raise ConfigError("resend_calls must be True or False")
        _require_otel()
        self._journal = journal
        self._max_runs = max_runs
        self._resend_calls = resend_calls
        self._emitter = _Emitter(_tracer(tracer_provider), _histograms(meter_provider))
        self._sends_to = (tracer_provider, self._settings)
        # For spans of the past: another process measured them, so they are in no metric here.
        self._again = _Emitter(self._emitter.tracer)
        # A run is in at most one of these, each least recently used first.
        self._runs: OrderedDict[str, _Spans] = OrderedDict()  # traced now
        self._done: OrderedDict[str, _Note] = OrderedDict()  # let go: finished, paused...
        self._skipped: OrderedDict[str, _Note] = OrderedDict()  # not traced in this process
        # The trace id of each run this hook traced, with the last record it handled, oldest
        # first. It is alive, so nothing it sent died with a process: when it goes on with one
        # of these runs, it sends again only the segments that ended after that record.
        self._traced: OrderedDict[int, int] = OrderedDict()
        # The hook's state is only ever touched on its own thread, one record at a time: runs
        # may be driven from many threads (agent.run), and making room for one run ends
        # another's spans. An event loop waits for that thread, at most timeout_s, and never
        # for the lock.
        self._worker = _Worker()
        self._timeout_s = float(timeout_s)
        self._held: Future[Any] | None = None  # work that did not end in time, while it goes on
        self._hangs = 0  # how often that happened
        self._unread = 0  # logs that could not be read when a run was let go of
        # The runs that have waited a whole timeout_s for nothing, for the hook's thread or for
        # the journal: they wait a hundredth of it from then on.
        self._wary: OrderedDict[tuple[str, str], None] = OrderedDict()
        self._reader = _Reader()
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
        if record.seq == 0:  # a new run, whatever an earlier one with this id waited
            for kind in ("spans", "journal"):
                self._wary.pop((kind, run_id), None)
        if self._held is not None:
            if not self._held.done():
                return  # a warning said so; the run's next record after it ends fills the gap
            self._held = None
        try:
            try:
                await self._on_event(run_id, record)
            except _Hangs:
                raise
            except Exception:  # reading the journal failed, or took too long
                self._warn_of_failure(run_id, record)
                await self._do(run_id, partial(self._give_up, run_id, record))
        except _Hangs as hang:
            self._hold()
            self._warn_of_hang(run_id, record, hang.waited_s)

    def _hold(self) -> None:
        """Give the hook no more work until what its thread is doing now has ended."""
        self._held = self._worker.doing

    def _warn_of_hang(self, run_id: str, record: Record, waited_s: float) -> None:
        """The 1st, 2nd, 4th... time: a dead backend may make its exporter hang all day."""
        self._hangs += 1
        if self._hangs & (self._hangs - 1) == 0:
            _log.warning(
                "meshloop.otel: a span processor or an exporter did not answer within %g s at "
                "record %d of run %r (%d times so far). The runs go on, and this hook records "
                "no spans until it answers; export_run of a run's log sends what is missing.",
                waited_s,
                record.seq,
                run_id,
                self._hangs,
            )

    def close(self) -> None:
        """End every span that is still open, at the time its log gives, and let go of every
        run. The hook keeps working: a run it sees again is read back from ``journal=``.

        A run this hook has open may have gone on in another process (this one lost its lease,
        or its task was cancelled). So the log of each is read once more, and a segment that
        ended there is sent as it ended. A journal that is read on an event loop
        (``PostgresJournal``, one of your own) cannot be read from here: use ``aclose()``.

        Safe in a ``signal.signal`` handler. Called from inside the hook (by a span processor),
        it is done as soon as the hook lets go of the record it is handling. It waits at most
        ``timeout_s`` for a journal, a span processor or an exporter that hangs."""
        if self._inside.held:
            self._close_pending = True
            return
        try:
            closed = self._worker.submit(self._close)
        except RuntimeError:  # the interpreter is shutting down: it starts no thread
            self._close({})  # and reads no log here, where a disk that hangs would hold the exit
            return
        try:
            closed.result(self._timeout_s)
        except TimeoutError:
            self._warn_of_open_ends()

    async def aclose(self) -> None:
        """``close()`` from async code, on the event loop the journal is used on. It reads the
        logs through any journal, where ``close()`` can only read those of ``MemoryJournal``,
        ``JsonlJournal`` and ``SqliteJournal``. It waits at most ``timeout_s`` for the journal,
        and as long for a span processor or an exporter."""
        journal, logs = self._journal, None
        try:
            if journal is not None and _blocking_load(journal) is None:
                open_runs = self._worker.submit(lambda: list(self._runs))
                logs = await self._logs_of(
                    journal, await self._wait_for(open_runs, self._timeout_s)
                )
            closed = self._worker.submit(partial(self._close, logs))
            await self._wait_for(closed, self._timeout_s)
        except _Hangs:
            self._warn_of_open_ends()

    def _warn_of_open_ends(self) -> None:
        _log.warning(
            "meshloop.otel: close() gave up after %g s: a span processor or an exporter "
            "does not answer, so the segments still open were not sent",
            self._timeout_s,
        )

    async def _logs_of(self, journal: Journal, run_ids: list[str]) -> dict[str, list[Record]]:
        """The logs of these runs, as many as can be read within ``timeout_s``."""
        logs: dict[str, list[Record]] = {}
        until = time.monotonic() + self._timeout_s
        for run_id in run_ids:
            try:
                logs[run_id] = await self._read(journal, run_id, until - time.monotonic())
            except TimeoutError as exc:
                self._warn_of_unread(run_id, exc)
                break
            except Exception as exc:
                self._warn_of_unread(run_id, exc)
        return logs

    def _close(self, logs: dict[str, list[Record]] | None = None) -> None:
        """``logs``: of the runs that are open, when the caller has read them."""
        # Half of what close() waits for: the other half is for sending the spans.
        until = time.monotonic() + self._timeout_s / 2
        with self._locked():
            self._close_pending = False
            runs = list(self._runs.items())
            self._runs.clear()
            for run_id, spans in runs:
                if logs is None:
                    log = self._log_now(run_id, until - time.monotonic())
                else:
                    log = logs.get(run_id, [])
                self._let_go(run_id, spans, log)

    def _patience(self, kind: str, run_id: str) -> float:
        """How long a record of this run may wait: ``timeout_s``, until it did so for nothing."""
        return self._timeout_s * (_WARY_SHARE if (kind, run_id) in self._wary else 1)

    def _lost_patience(self, kind: str, run_id: str) -> None:
        self._wary[kind, run_id] = None
        if len(self._wary) > TRACED_RUNS_REMEMBERED:
            self._wary.popitem(last=False)

    async def _do(self, run_id: str, work: Callable[[], _T], until: float | None = None) -> _T:
        """Do a piece of the hook's work for a record of ``run_id`` on the hook's own thread,
        and wait for it, as long as the run has patience: then ``_Hangs``. Cancelled meanwhile,
        the work is still done.

        ``until``: when somebody else, who waits for this too, has to go on (``_send_again``).
        That may be long before this hook's own time is up, so it says nothing about the hook:
        ``TimeoutError``, and the hook goes on as before."""
        patience = self._patience("spans", run_id)
        limit = patience if until is None else min(patience, max(until - time.monotonic(), 0))
        try:
            return await self._wait_for(self._worker.submit(work), limit)
        except _Hangs:
            if limit < patience:
                raise TimeoutError(f"the spans were not sent within {limit:g} s") from None
            self._lost_patience("spans", run_id)
            raise

    async def _wait_for(self, work_done: Future[_T], limit: float) -> _T:
        with contextlib.suppress(TimeoutError):  # nearly always: no need to go round the loop
            return work_done.result(min(_GLANCE_S, limit))
        waiting = asyncio.wrap_future(work_done)
        done, _ = await asyncio.wait({waiting}, timeout=limit)
        if not done:
            waiting.cancel()  # not begun yet: it never will be
            raise _Hangs(limit)
        return waiting.result()

    async def _history(self, journal: Journal, run_id: str, reader: str) -> list[Record]:
        """The log of ``run_id``, for a record of run ``reader``, which waits for it."""
        try:
            return await self._read(journal, run_id, self._patience("journal", reader))
        except TimeoutError:
            self._lost_patience("journal", reader)
            raise

    async def _read(self, journal: Journal, run_id: str, limit: float) -> list[Record]:
        """The run's log, or ``TimeoutError`` after ``limit`` seconds.

        A journal of files is read on a thread nobody waits for. Its own ``load`` is not used:
        cancelled, it waits for the disk all the same, and ``asyncio.run`` (so ``agent.run``)
        waits for it, for as long as the disk hangs."""
        load, thread = _blocking_load(journal), None
        reading: asyncio.Future[list[Record]]
        if load is not None:
            future, thread = self._reader.start(load, run_id)
            reading = asyncio.wrap_future(future)
        else:
            reading = asyncio.ensure_future(journal.load(run_id))
        try:
            done, _ = await asyncio.wait({reading}, timeout=limit)
        finally:
            if not reading.done():
                # Not waited for: a read that hangs may take its time to stop as well.
                reading.cancel()
                reading.add_done_callback(lambda task: task.cancelled() or task.exception())
                if thread is not None:
                    self._reader.left(thread)
        if not done:
            raise TimeoutError(f"the journal did not answer within {limit:g} s")
        return reading.result()

    def _log_now(self, run_id: str, limit: float) -> list[Record]:
        """The run's log, read from the hook's own thread. Empty when there is no journal to
        read it from there, or none that answers within ``limit`` seconds."""
        load = _blocking_load(self._journal)
        if load is None:
            return []
        try:
            if limit <= 0:
                raise TimeoutError("the logs read before this one took all the time there was")
            return self._reader.read(load, run_id, limit)
        except Exception as exc:
            self._warn_of_unread(run_id, exc)
            return []

    def _warn_of_unread(self, run_id: str, exc: Exception) -> None:
        """The 1st, 2nd, 4th... time, as in ``_keep``, which may come here for every record."""
        self._unread += 1
        if self._unread & (self._unread - 1) == 0:
            _log.warning(
                "meshloop.otel: the log of run %r could not be read when this hook let go of "
                "the run (%s; %d times so far), so its open segment is sent as far as this hook "
                "saw it. If another process finished it, export_run of the log sends the whole "
                "one again.",
                run_id,
                type(exc).__name__,
                self._unread,
            )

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
                self._close()

    async def _on_event(self, run_id: str, record: Record) -> None:
        nothing: tuple[bool, str | None] = (False, None)
        route = partial(self._route, run_id, record)
        handled = partial(self._handle, run_id, record, route, nothing)
        start, nonce = await self._do(run_id, handled)
        if not start:
            event = record.event
            if isinstance(event, ToolFinished) and event.child_run_id is not None:
                await self._send_children(run_id, {event.child_run_id: event.name})
            return
        history: list[Record] = []
        if record.seq != 0 and self._journal is not None:
            history = await self._history(self._journal, run_id, run_id)
        started = history[0].event if history else record.event
        parent_nonce = await self._parent_nonce(run_id, started)
        begin = partial(self._start, run_id, record, nonce, history, parent_nonce)
        since = await self._do(run_id, partial(self._handle, run_id, record, begin, None))
        if since is not None:
            events = [item.event for item in history[: record.seq + 1]]
            await self._send_children(run_id, _children_named(events, since))

    def _handle(self, run_id: str, record: Record, step: Callable[[], _T], failed: _T) -> _T:
        """Do one step of handling ``record``, with the lock held. ``failed`` when it raised:
        said and settled here, since the run may no longer be waiting for it."""
        try:
            with self._locked():
                return step()
        except Exception:
            self._warn_of_failure(run_id, record)
            self._give_up(run_id, record)
            return failed

    def _warn_of_failure(self, run_id: str, record: Record) -> None:
        """Called while the exception is handled, on its thread: the log shows its traceback."""
        _log.warning(
            "meshloop.otel: tracing run %r failed at record %d; this process records no "
            "more spans for it",
            run_id,
            record.seq,
            exc_info=True,
        )

    async def _parent_nonce(self, run_id: str, started: Event) -> str | None:
        """The nonce of the run whose tool call started this one, which its trace id and span
        ids are made from. This hook knows it when it traces the parent; else ``journal=``
        does. None for a run with no parent, or a parent neither knows: then there is no link."""
        parent, _ = _parent_of(started)
        if parent is None:
            return None
        nonce = await self._do(run_id, partial(self._known_nonce, parent))
        if nonce is not None or self._journal is None:
            return nonce
        try:
            log = await self._history(self._journal, parent, run_id)
        except Exception as exc:
            _log.warning(
                "meshloop.otel: the log of run %r, which started this run, could not be read "
                "(%s), so the trace has no link to it",
                parent,
                type(exc).__name__,
            )
            return None
        return _nonce_in(log)

    def _known_nonce(self, run_id: str) -> str | None:
        with self._locked():
            spans, note = self._runs.get(run_id), self._done.get(run_id)
            return _nonce(spans) if spans is not None else note.nonce if note else None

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
        # The run went on without this hook. What this hook has open is sent as far as it saw,
        # and whole once the log is read back. The calls it missed may have been traced
        # elsewhere, so they are not its to send.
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
            "%d); its log is read from the journal, and its open segment goes on",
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

    def _start(
        self,
        run_id: str,
        record: Record,
        nonce: str | None,
        history: list[Record],
        parent_nonce: str | None,
    ) -> int | None:
        """Begin tracing a run this hook holds no fold for, at ``record``: from its first
        record, or with a fold rebuilt from ``history`` when it began elsewhere or went on
        without this hook. ``nonce``: the run's, when this hook traced its start, so the
        history must be that run's. Returns the first record that this hook had not traced, or
        None when it cannot trace the run. Called with the lock held."""
        if run_id in self._runs or run_id in self._done or run_id in self._skipped:
            # _route left nothing for this id, and one run's records come one at a time:
            # another run with this id reached the hook while this one's log was read.
            stale = self._runs.pop(run_id, None)
            if stale is not None:
                self._end(stale)
            self._conflict(run_id, record)
            return None
        if record.seq != 0 and not self._holds(history, run_id, record, nonce):
            self._note(self._skipped, run_id, record.seq, record.event, None)
            return None
        spans = _Spans(_Trace(run_id, self._settings, parent_nonce))
        owed = self._owed(spans.trace, history[: record.seq])
        self._keep(run_id, spans)  # before any span opens, so a failure can end it
        self._again.emit(spans, owed.ended + owed.open)
        self._trace(run_id, spans, record)
        return owed.seen + 1

    def _holds(self, history: list[Record], run_id: str, record: Record, nonce: str | None) -> bool:
        """Whether ``history`` is the log of the run that ``record`` reached this hook from.
        When it is not, a warning says why the run cannot be traced."""
        if self._journal is None:
            _log.warning(
                "meshloop.otel: run %r reached this hook in the middle (it was resumed in "
                "this process, or this hook let go of it), and no journal= was given to read "
                "its log, so this process records no spans for it",
                run_id,
            )
            return False
        same_run = nonce is None or _nonce_in(history) == nonce
        if len(history) > record.seq and history[record.seq].event == record.event and same_run:
            return True
        _log.warning(
            "meshloop.otel: the journal given to the hook does not hold record %d of run "
            "%r as it reached the hook; pass the agent's own journal (one hook per "
            "journal). This process records no spans for the run.",
            record.seq,
            run_id,
        )
        return False

    async def _send_children(self, run_id: str, children: dict[str, str]) -> None:
        """Send the structure of these runs again, which calls of ``run_id`` started: ``{run id:
        tool name}``. One that ended in a process that was then killed gets no further record,
        so no hook would take it over, and what that process had not sent would stay lost.

        Each is sent by the tracing hooks of its own agent, under their settings (what is
        content, the agent's name), and only what they had not seen of it in this process. A run
        that a tool of your own started has no agent this hook can find: ``export_run`` sends
        it. The one record that waits for this does so for at most ``timeout_s``, however many
        runs there are and whatever ``timeout_s`` their own hooks have."""
        agent = showing.get()
        if agent is None or not children:
            return
        nonce = await self._do(run_id, partial(self._known_nonce, run_id))
        if nonce is None:
            return  # this hook does not trace the run itself
        until = time.monotonic() + self._patience("journal", run_id)
        try:
            await _send_again(children, agent, nonce, until)
        except Exception as exc:
            if isinstance(exc, TimeoutError):
                self._lost_patience("journal", run_id)
            _log.warning(
                "meshloop.otel: the traces of the runs that run %r started could not all be sent "
                "again (%s). A process that was killed may have left them with missing parts: "
                "export_with_children(agent, run_id) sends them.",
                run_id,
                type(exc).__name__,
            )

    async def _send_run_again(
        self, run_id: str, agent: Agent, parent_nonce: str | None, until: float
    ) -> tuple[dict[str, str], str | None]:
        """Send what this hook has not seen of a run of its ``agent``: the run span and the ended
        segments. Returns the runs it started in turn, with its nonce. Nothing for a run whose
        end this hook saw."""
        nothing: tuple[dict[str, str], str | None] = ({}, None)
        held = self._held is not None and not self._held.done()
        if self._journal is None or held:
            return nothing
        try:
            if await self._do(run_id, partial(self._is_done_with, run_id), until):
                return nothing
            log = await self._read(self._journal, run_id, max(until - time.monotonic(), 0))
            if not log or not _is_run_of(agent, log):
                return nothing
            send = partial(self._send_past, run_id, log, parent_nonce)
            return await self._do(run_id, send, until), _nonce_in(log)
        except _Hangs:
            self._hold()
            raise

    def _is_done_with(self, run_id: str) -> bool:
        """Whether nothing of this run can be missing here: this hook saw it end for good, or
        does not trace it. A pause it saw is not enough, nor an end that a raised limit undoes:
        another process may have gone on from there, ended the run and been killed, while this
        one lives."""
        with self._locked():
            return self._saw_end(run_id) or run_id in self._skipped

    def _saw_end(self, run_id: str) -> bool:
        note = self._done.get(run_id)
        return note is not None and note.final

    def _send_past(
        self, run_id: str, log: list[Record], parent_nonce: str | None
    ) -> dict[str, str]:
        """Send what ended of a run, from its log, after what this hook saw of it. A segment
        that is still open is left to the process that goes on with it: it is sent when it
        ends."""
        with self._locked():
            if self._saw_end(run_id) or run_id in self._skipped:
                return {}  # it ended here meanwhile
            here = self._runs.get(run_id)
            if here is not None and len(log) <= len(here.trace.state.events):
                return {}  # it goes on here
            spans = _Spans(_Trace(run_id, self._settings, parent_nonce))
            owed = self._owed(spans.trace, log)
            # What this hook has open stays open, and no note says that the run ended: its last
            # records may be stored and still on their way here. If none comes (a lease lost, a
            # task cancelled), close() ends it as the log says. _traced keeps all this from being
            # sent again the next time.
            self._again.emit(spans, owed.ended)
            self._remember(spans.trace.trace_id, owed.through)
            return _children_named((record.event for record in log), owed.seen + 1)

    def _remember(self, trace_id: int, seq: int) -> None:
        """This hook sent the trace up to record ``seq``."""
        self._traced[trace_id] = seq
        if len(self._traced) > TRACED_RUNS_REMEMBERED:
            self._traced.popitem(last=False)

    def _owed(self, trace: _Trace, history: list[Record]) -> _Owed:
        """Fold the records before the one this hook takes a run over at, and return the spans
        to send again: the run span, each segment that ended, and the one still open, which goes
        on here. A process that was killed may have sent the calls of a segment and not the
        segment, or nothing, and the log cannot say, so without them its spans could hang from
        nothing. They are equal copies of what it sent: same ids, times and attributes. The
        model and tool calls are not sent again, unless ``resend_calls`` says that the backend
        keeps one span for each id: one that keeps every copy it gets would count their cost
        twice. ``export_run`` sends them, when they are missing.

        What this hook sent itself is not owed: it is alive, so that arrives."""
        owed = _Owed()
        for record in history:
            for op in trace.apply(record, emit=self._resend_calls):
                if isinstance(op, _RunSpan):
                    owed.seen = self._traced.get(trace.trace_id, -1)
                    owed.ended += [op] if owed.seen < 0 else []
                    continue
                owed.open.append(op)
                if isinstance(op, _Close):
                    owed.ended += owed.open if record.seq > owed.seen else []
                    owed.open, owed.through = [], record.seq
        trace.live_ns = None  # this process's part of the open segment begins with what comes now
        if history and owed.seen < 0 and not self._resend_calls:
            _log.info(
                "meshloop.otel: run %r was driven by another process up to record %d. Its run "
                "span and segments are sent again, under the same ids. If that process was "
                "killed, model and tool calls it had not sent yet are missing: "
                "export_run(await journal.load(run_id)) sends them.",
                trace.run_id,
                len(history) - 1,
            )
        return owed

    def _trace(self, run_id: str, spans: _Spans, record: Record) -> None:
        """Fold one record and send the spans it causes. Called with the lock held."""
        ops = spans.trace.apply(record, emit=True)
        self._emitter.emit(spans, ops)
        self._remember(spans.trace.trace_id, record.seq)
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
        segment is sent before it ended. Called with the lock held."""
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
                        "is sent as it is now, and whole once it ends (without journal=, the "
                        "rest of the run has no spans). Set max_runs above the number of runs "
                        "in flight.",
                        self._max_runs,
                        victim,
                        count,
                    )
            old = self._runs.pop(victim)
            # A short look: this is done while the record that needs the room waits.
            limit = self._timeout_s * _WARY_SHARE
            self._let_go(victim, old, self._log_now(victim, limit))

    def _let_go(self, run_id: str, spans: _Spans, log: list[Record]) -> None:
        """Drop the fold of a run: note its last record, and end its open segment. ``log`` is
        what the journal holds of the run now, if that is known. Called with the lock held."""
        events = spans.trace.state.events
        if events:  # noted first: what is folded in below never reached this hook
            self._note(self._done, run_id, len(events) - 1, events[-1], _nonce(spans))
        if not self._end_as_logged(spans, log):
            self._end(spans)

    def _end_as_logged(self, spans: _Spans, log: list[Record]) -> bool:
        """End the open segment where ``log`` says it ended, when the run went on without this
        hook. True when that was done.

        Every process sends a segment under one span id, so the last copy may be the one a
        backend keeps. Whoever finished the segment has sent it whole; a copy that stops where
        this hook lost sight of the run must not come after that. As in ``_owed``, the calls
        of the other process are not sent."""
        trace = spans.trace
        seen, nonce = len(trace.state.events), _nonce(spans)
        if trace.phase == "none" or not 0 < seen < len(log):
            return False
        if _nonce_in(log) != nonce or log[seen - 1].event != trace.state.events[-1]:
            return False  # the log of another run with this id
        try:
            self._emitter.measure_so_far(spans)
            for record in log[seen:]:
                for op in trace.apply(record, emit=False):
                    self._emitter.emit(spans, [op])
                    if isinstance(op, _Close):
                        return True
        except Exception:
            _log.warning("meshloop.otel: could not read on in the log of a run", exc_info=True)
        return False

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


async def _send_again(
    children: dict[str, str], agent: Agent, parent_nonce: str | None, until: float
) -> None:
    """``_send_children``, for the runs that ``agent``'s tools started and, in turn, those that
    each of them did. One whose log cannot be read keeps back no other; its error is raised at
    the end. What hangs stops it at once, and so does the time ``until``, before each run."""
    failed: Exception | None = None
    for run_id, tool_name in children.items():
        behind = _agent_behind(agent, tool_name)
        if behind is None:
            continue
        for hook in _tracing_hooks(behind):
            if time.monotonic() >= until:
                raise TimeoutError("the runs sent before this one took all the time there was")
            try:
                started, nonce = await hook._send_run_again(run_id, behind, parent_nonce, until)
                await _send_again(started, behind, nonce, until)
            except (TimeoutError, _Hangs):
                raise
            except Exception as exc:
                failed = exc
    if failed is not None:
        raise failed


async def export_with_children(agents: Agent | Sequence[Agent], run_id: str) -> dict[str, str]:
    """Send the whole trace of a stored run again, and of every run that its tools started
    through ``Agent.as_tool``, at any depth. Returns ``{run id: trace id}``.

    ``agents``: the run's agent, or all the agents you give ``recovery.scan``. As a scan does,
    this takes the one with the configuration that the run's log says it started with.

    It repairs what a killed process left: run it for each run that ``recovery.scan`` returns,
    and for each run you find ended that no process of yours reported. Every span goes out under
    the id it had, so a backend that keeps one span for each id ends with the whole trace. One
    that keeps every copy counts the calls it already had twice.

    Each run is read from its own agent's journal and sent as that agent's ``OpenTelemetryHooks``
    would send it: to their provider, with their settings. An agent without such a hook is not
    traced, so its runs are left out, and so is a run that a tool of your own started
    (``export_run`` takes its log). A child run whose agent has other settings by now is left
    out too, with a warning. No metrics are recorded, as in ``export_run``.

    Raises ``ConfigError`` when no agent here has the run's configuration (it may be another
    agent's run, whose texts that one keeps out), when two have it and trace differently, when none has ``OpenTelemetryHooks``, or when
    they do not share one journal; ``ValueError`` when that journal has no such run; and
    ``LogError`` for a log no run could have written."""
    candidates = [agents] if isinstance(agents, Agent) else list(agents)
    if not any(_tracing_hooks(agent) for agent in candidates):
        raise ConfigError(
            "export_with_children sends a run as its agent's OpenTelemetryHooks would, and no "
            "agent here has one: use export_run(await journal.load(run_id)), or add the hook"
        )
    journal = candidates[0].journal
    if any(agent.journal is not journal for agent in candidates):
        raise ConfigError("the agents given to export_with_children must share one journal")
    log = await journal.load(run_id)
    if not log:
        raise ValueError(f"there is no run {run_id!r} in the journal of the agents")
    log, first = _whole_log(log)
    agent = _agent_for(first, candidates)
    if agent is None:
        raise ConfigError(
            f"no agent given to export_with_children has the configuration that run {run_id!r} "
            "started with (model, prompt, tools), so none may send it under its own settings: "
            "pass the run's own agent, or, when that one has changed since, use "
            "export_run(await journal.load(run_id))"
        )
    targets = [
        [hook._sends_to for hook in _tracing_hooks(each)]
        for each in candidates
        if each.fingerprint == agent.fingerprint
    ]
    if any(target != targets[0] for target in targets):
        raise ConfigError(
            f"two agents given to export_with_children have the configuration of run {run_id!r} "
            "(model, prompt, tools) and trace to different places or with different settings, and "
            "its log does not say which of them it was: pass the run's own agent alone"
        )
    parent, _ = _parent_of(first)
    nonce = _nonce_in(await journal.load(parent)) if parent is not None else None
    sent: dict[str, str] = {}
    await _export_family(agent, log, nonce, sent)
    return sent


async def _export_family(
    agent: Agent, log: list[Record], parent_nonce: str | None, sent: dict[str, str]
) -> None:
    log, first = _whole_log(log)
    for hook in _tracing_hooks(agent):
        # On a thread: an exporter that sends each span at once would hold the event loop.
        sent[first.run_id] = await asyncio.to_thread(
            _export, log, first, hook._emitter.tracer, hook._settings, parent_nonce
        )
    for run_id, tool_name in _children_named(record.event for record in log).items():
        behind = _agent_behind(agent, tool_name)
        child = await behind.journal.load(run_id) if behind is not None else []
        if behind is not None and child and run_id not in sent and _is_run_of(behind, child):
            await _export_family(behind, child, first.nonce, sent)


def export_run(
    records: Iterable[Record],
    *,
    tracer_provider: TracerProvider | None = None,
    capture_content: bool = False,
    max_content_chars: int = DEFAULT_MAX_CONTENT_CHARS,
    agent_name: str | None = None,
    provider_name: str | None = None,
    parent: Iterable[Record] | None = None,
) -> str:
    """Send a stored run log to OpenTelemetry as a trace, and return the trace id (32 hex).

    ``records`` is the run's log as ``await journal.load(run_id)`` returns it. The spans are
    the ones ``OpenTelemetryHooks`` with the same settings emits for the run, at the times the
    log records and under the same ids. So exporting twice, or a year later, gives the same
    trace, and an export after a kill sends the spans the killed process lost, next to equal
    copies of the ones that arrived. A log that ends while the run is working, paused, or
    waiting for its provider gives the spans of what it holds: its last segment ends at its last
    record, marked ``meshloop.run.in_progress`` when the run was working. Every log the agent
    writes exports, and so does one whose records leave out ``at`` (see ``_Trace.apply``).

    ``parent`` is the log of the run whose tool call started this one (an agent used as a
    tool), for the link from this trace to that call. Its run id is ``meshloop.run.parent_id``.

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
    log, first = _whole_log(records)
    parent_nonce = None
    if parent is not None:
        _, caller = _whole_log(parent)
        named, _ = _parent_of(first)
        if caller.run_id != named:
            raise LogError(
                f"parent= is the log of run {caller.run_id!r}, and run {first.run_id!r} was "
                + (f"started by run {named!r}" if named else "started by no other run")
            )
        parent_nonce = caller.nonce
    return _export(log, first, tracer, settings, parent_nonce)


def _export(
    log: list[Record],
    first: RunStarted,
    tracer: Tracer,
    settings: _Settings,
    parent_nonce: str | None,
) -> str:
    """Send every span of a log. Its trace id."""
    trace = _Trace(first.run_id, settings, parent_nonce)
    ops = [op for record in log for op in trace.apply(record, emit=True)]
    ops += trace.finish()  # every check has passed: now send
    _Emitter(tracer).emit(_Spans(trace), ops)
    return f"{trace.trace_id:032x}"


def _whole_log(records: Iterable[Record]) -> tuple[list[Record], RunStarted]:
    """The records of a stored log and the event it starts with. An error when it is no log."""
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
    return log, first
