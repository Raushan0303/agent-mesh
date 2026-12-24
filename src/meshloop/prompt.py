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

from .types import Message, ModelRequest, SystemMessage, ToolSchema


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
) -> ModelRequest:
    head: tuple[Message, ...] = (SystemMessage(content=system),) if system else ()
    return ModelRequest(
        model=model,
        messages=head + tuple(messages),
        tools=tuple(sorted(tools, key=lambda t: t.name)),
        max_output_tokens=max_output_tokens,
        temperature=temperature,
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
) -> str:
    """Identity of an agent's configuration. A run must be resumed by the same configuration.

    ``rules`` are each tool's safety flags (``requires_approval``, ``side_effect``,
    ``idempotent``). They are part of the identity because they decide what a resumed run
    does: whether a pending call still needs a person, and whether a call that was cut off
    may run again. A deploy that changes them must not change runs already in flight.
    """
    payload = {
        "model": model,
        "system": system or "",
        "tools": [t.model_dump(mode="json") for t in sorted(tools, key=lambda t: t.name)],
        "rules": {name: dict(flags) for name, flags in sorted((rules or {}).items())},
    }
    return hashlib.sha256(canonical_json(payload).encode("utf-8", "surrogatepass")).hexdigest()
