"""Building each model request so that the provider's prompt cache keeps working.

Agents resend the whole conversation on every call. A provider (vLLM, SGLang, OpenAI,
Anthropic) can skip recomputing the part it has already seen, its KV cache, but only for an
exact prefix: one changed byte early in the prompt and everything after it is recomputed and
re-billed. What the model reads is, in order: the system prompt, the tool definitions, then
the messages. So this module keeps three rules:

1. The system prompt and the tool list come first and never change during a run. Tools are
   sorted by name, so their order cannot drift.
2. Messages are only ever appended. Each request repeats the previous one exactly and adds
   to the end. This holds by construction, because requests are built from an append-only
   log, and it is also checked on every call.
3. Nothing that changes per call (a timestamp, a run id) goes into the prompt.

The check works on a rendering of what is sent: one JSON line per block, in reading order,
with keys in the order they are sent. Call N is cache-safe when its bytes start with all of
call N-1's bytes. Keys are deliberately not sorted here: a tool schema whose key order
changes between calls breaks the provider's cache, and sorting would hide that.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from typing import Any

from pydantic import BaseModel

from .types import (
    Message,
    ModelRequest,
    ReasoningEffort,
    ResponseFormat,
    SystemMessage,
    ToolChoice,
    ToolSchema,
)


def canonical_json(value: Any) -> str:
    """One deterministic encoding: sorted keys, no spaces, UTF-8 kept as is. For comparing
    meaning (the fingerprint, repeated tool calls), never for checking the cache."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _sent_json(value: Any) -> str:
    """Keys in the order they are sent, no spaces, UTF-8 kept as is."""
    return json.dumps(value, separators=(",", ":"), ensure_ascii=False)


def _encode(lines: list[str]) -> bytes:
    # surrogatepass: the check must never crash the run. Text is cleaned where it enters
    # the SDK, so this only matters if something slipped past that.
    return "".join(line + "\n" for line in lines).encode("utf-8", "surrogatepass")


def build_request(
    *,
    model: str,
    system: str | None,
    tools: Sequence[ToolSchema],
    messages: Sequence[Message],
    max_output_tokens: int | None = None,
    temperature: float | None = None,
    tool_choice: ToolChoice | None = None,
    parallel_tool_calls: bool | None = None,
    response_format: ResponseFormat | None = None,
    reasoning_effort: ReasoningEffort | None = None,
    metadata: Mapping[str, str] | None = None,
) -> ModelRequest:
    head: tuple[Message, ...] = (SystemMessage(content=system),) if system else ()
    return ModelRequest(
        model=model,
        messages=head + tuple(messages),
        tools=tuple(sorted(tools, key=lambda t: t.name)),
        max_output_tokens=max_output_tokens,
        temperature=temperature,
        tool_choice=tool_choice,
        parallel_tool_calls=parallel_tool_calls,
        response_format=response_format,
        reasoning_effort=reasoning_effort,
        metadata=dict(metadata or {}),
    )


def _static_lines(request: ModelRequest) -> list[str]:
    lines = [
        _sent_json(m.model_dump(mode="json"))
        for m in request.messages
        if isinstance(m, SystemMessage)
    ]
    lines += [_sent_json(t.model_dump(mode="json")) for t in request.tools]
    return lines


def render(request: ModelRequest) -> bytes:
    """The request in reading order: system prompt, tools, then messages, one line each."""
    lines = _static_lines(request)
    lines += [
        _sent_json(m.model_dump(mode="json"))
        for m in request.messages
        if not isinstance(m, SystemMessage)
    ]
    return _encode(lines)


def prefix_hash(request: ModelRequest) -> str:
    """Hash of the part that must never change during a run: system prompt and tools."""
    return hashlib.sha256(_encode(_static_lines(request))).hexdigest()


def is_cache_safe(previous: bytes | None, current: bytes) -> bool:
    """True when ``current`` repeats ``previous`` exactly and only adds to the end."""
    return previous is None or current.startswith(previous)


def fingerprint(
    *,
    model: str,
    system: str | None,
    tools: Sequence[ToolSchema],
    rules: Mapping[str, Mapping[str, bool]] | None = None,
    request: Mapping[str, Any] | None = None,
) -> str:
    """Identity of an agent's configuration. A run must be resumed by the same configuration.

    ``rules`` are each tool's safety flags (``requires_approval``, ``side_effect``,
    ``idempotent``). They are part of the identity because they decide what a resumed run
    does: whether a pending call still needs a person, and whether a call that was cut off
    may run again. A deploy that changes them must not change runs already in flight.

    ``request`` holds the request settings that decide what a reply means: ``tool_choice``,
    ``parallel_tool_calls`` and ``response_format`` (the output schema), as JSON values or
    pydantic models. Settings that are None are left out, so an agent that sets none of
    them keeps the fingerprint it had before they existed.

    Not identity, so the agent that continues a run supplies them: how hard the model
    thinks and how long it may write (``reasoning_effort``, ``temperature``,
    ``max_output_tokens``), prices, metadata and hooks. Limits are kept in ``run_started``
    instead (ADR 0007).
    """
    payload: dict[str, Any] = {
        "model": model,
        "system": system or "",
        "tools": [t.model_dump(mode="json") for t in sorted(tools, key=lambda t: t.name)],
        "rules": {name: dict(flags) for name, flags in sorted((rules or {}).items())},
    }
    settings = {
        key: value.model_dump(mode="json") if isinstance(value, BaseModel) else value
        for key, value in (request or {}).items()
        if value is not None
    }
    if settings:
        payload["request"] = settings
    return hashlib.sha256(canonical_json(payload).encode("utf-8", "surrogatepass")).hexdigest()
