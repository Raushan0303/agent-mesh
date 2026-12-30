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
with keys in the order they are sent: the system prompt, the tools, the settings that shape
the reply (when any is set), then the messages. Call N is cache-safe when its bytes start
with all of call N-1's bytes. Keys are deliberately not sorted here: a tool schema whose key
order changes between calls breaks the provider's cache, and sorting would hide that.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Iterable, Iterator, Mapping, Sequence
from typing import Any, get_args

from pydantic import BaseModel, PydanticUserError

from .errors import ConfigError
from .types import (
    Message,
    ModelRequest,
    PrefixPart,
    ReasoningEffort,
    ResponseFormat,
    SystemMessage,
    ToolChoice,
    ToolSchema,
    clean_text,
)

_NOT_IN_NAME = re.compile(r"[^a-zA-Z0-9_-]")
# Where a JSON schema holds other schemas: as a map of them, as a list of them, or as one
# (a list in older drafts' "items"). Anything else is data ("default", "enum", "examples")
# and is never read as a schema, so a default value that looks like one is left alone.
_SCHEMA_MAPS = ("properties", "patternProperties", "$defs", "definitions", "dependentSchemas")
_SCHEMA_PARTS = (
    "items",
    "prefixItems",
    "additionalItems",
    "additionalProperties",
    "unevaluatedItems",
    "unevaluatedProperties",
    "propertyNames",
    "contains",
    "anyOf",
    "allOf",
    "oneOf",
    "not",
    "if",
    "then",
    "else",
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


def _settings(request: ModelRequest) -> dict[str, Any]:
    """The settings that change what the model is asked for, as JSON: the shape of the reply
    (``tool_choice``, ``parallel_tool_calls``, ``response_format``) and how hard it thinks
    (``reasoning_effort``). A provider may drop its cache of the messages when one of them
    changes (Anthropic does), so they belong to the part that must not change. Settings
    left unset are left out, so a request without any renders as it always did."""
    settings = {
        "tool_choice": request.tool_choice,
        "parallel_tool_calls": request.parallel_tool_calls,
        "response_format": request.response_format,
        "reasoning_effort": request.reasoning_effort,
    }
    return {
        key: value.model_dump(mode="json") if isinstance(value, BaseModel) else value
        for key, value in settings.items()
        if value is not None
    }


def _static_parts(request: ModelRequest) -> dict[PrefixPart, list[str]]:
    """The lines of each part that must not change during a run, in reading order."""
    settings = _settings(request)
    return {
        "system": [
            _sent_json(m.model_dump(mode="json"))
            for m in request.messages
            if isinstance(m, SystemMessage)
        ],
        "tools": [_sent_json(t.model_dump(mode="json")) for t in request.tools],
        "settings": [_sent_json({"settings": settings})] if settings else [],
    }


def _static_lines(request: ModelRequest) -> list[str]:
    return [line for lines in _static_parts(request).values() for line in lines]


def render(request: ModelRequest) -> bytes:
    """The request in reading order, one line each: system prompt, tools, the settings that
    shape the reply (when any is set), then the messages."""
    conversation = [m for m in request.messages if not isinstance(m, SystemMessage)]
    return _encode(_static_lines(request)) + render_messages(conversation)


def render_messages(messages: Iterable[Message]) -> bytes:
    """``messages`` as ``render`` writes them, one line each."""
    return _encode([_sent_json(m.model_dump(mode="json")) for m in messages])


def prefix_hash(request: ModelRequest) -> str:
    """Hash of the part that must never change during a run: the system prompt, the tools
    and the settings that shape the reply."""
    return hashlib.sha256(_encode(_static_lines(request))).hexdigest()


def is_cache_safe(previous: bytes | None, current: bytes) -> bool:
    """True when ``current`` repeats ``previous`` exactly and only adds to the end."""
    return previous is None or current.startswith(previous)


def prefix_break_cause(previous: ModelRequest, current: ModelRequest) -> PrefixPart | None:
    """The first part of ``current``, in reading order, that does not repeat ``previous``:
    ``"system"``, ``"tools"``, ``"settings"`` (those that shape the reply) or ``"history"``
    (the messages). None when ``current`` only adds to the end, so nothing broke."""
    if is_cache_safe(render(previous), render(current)):
        return None
    before, now = _static_parts(previous), _static_parts(current)
    return next((part for part in before if before[part] != now[part]), "history")


def _rewritten_part(sent_hash: str, rebuilt: ModelRequest) -> PrefixPart | None:
    """What differs between the fixed part that was sent (all that is left of it is
    ``sent_hash``, its ``prefix_hash``) and ``rebuilt``, the same request built again by the
    agent that goes on with the run. None when that cannot be told.

    Both agents have the same fingerprint, so only two things can: the reasoning effort,
    which is no part of it, and how a schema is written (its keys in another order). Each
    effort is tried, since there are few; no other one matching leaves the schemas. An output
    schema is one of the settings, so with one it cannot be told from the tools."""
    for effort in (None, *get_args(ReasoningEffort)):
        if prefix_hash(rebuilt.model_copy(update={"reasoning_effort": effort})) == sent_hash:
            return "settings"
    return "tools" if rebuilt.response_format is None and rebuilt.tools else None


def fingerprint(
    *,
    model: str,
    system: str | None,
    tools: Sequence[ToolSchema],
    rules: Mapping[str, Mapping[str, bool]] | None = None,
    policies: Mapping[str, Any] | None = None,
    request: Mapping[str, Any] | None = None,
) -> str:
    """Identity of an agent's configuration. A run must be resumed by the same configuration.

    ``rules`` are each tool's safety flags (``requires_approval``, ``side_effect``,
    ``idempotent``). They are part of the identity because they decide what a resumed run
    does: whether a pending call still needs a person, and whether a call that was cut off
    may run again. A deploy that changes them must not change runs already in flight.

    ``policies`` are other settings that decide what may run without a person (the taint
    gate's, as JSON values). Without any, the fingerprint is the one it was before them.

    ``request`` holds the request settings that decide what a reply means: ``tool_choice``,
    ``parallel_tool_calls`` and ``response_format`` (the output schema), as JSON values or
    pydantic models. Settings that are None are left out, so an agent that sets none of
    them keeps the fingerprint it had before they existed.

    Not identity, so the agent that continues a run supplies them: how hard the model
    thinks and how long it may write (``reasoning_effort``, ``temperature``,
    ``max_output_tokens``), prices, metadata and hooks. Limits are kept in ``run_started``
    instead (ADR 0007). A change of ``reasoning_effort`` does show as a prefix break
    (``prefix_hash`` covers it), since a provider may drop its cache for it.
    """
    payload: dict[str, Any] = {
        "model": model,
        "system": system or "",
        "tools": [t.model_dump(mode="json") for t in sorted(tools, key=lambda t: t.name)],
        "rules": {name: dict(flags) for name, flags in sorted((rules or {}).items())},
    }
    if policies:
        payload["policies"] = dict(policies)
    settings = {
        key: value.model_dump(mode="json") if isinstance(value, BaseModel) else value
        for key, value in (request or {}).items()
        if value is not None
    }
    if settings:
        payload["request"] = settings
    return hashlib.sha256(canonical_json(payload).encode("utf-8", "surrogatepass")).hexdigest()


def response_format_for(output_type: type[BaseModel]) -> ResponseFormat:
    """Structured output for ``Agent(output_type=...)``: the reply must be JSON that
    ``output_type`` reads.

    * ``name``: the class name, each character outside ``a-z A-Z 0-9 _ -`` replaced by
      ``_``, cut to 64 characters; ``"output"`` when nothing is left.
    * ``json_schema``: ``output_type.model_json_schema()``, with ``"additionalProperties":
      false`` added to every object schema that lists its properties and does not say
      otherwise (``$defs`` included), so the model cannot invent fields. A free-form object
      (a plain ``dict`` field) stays open. Text that UTF-8 cannot encode is escaped.
    * ``strict``: True only when every object lists all its properties as required and
      allows no others, the only schemas OpenAI's strict mode takes. A model with optional
      fields or a ``dict`` field is sent with ``strict=False``.

    Raises ``ConfigError`` for a model pydantic cannot describe in JSON (a field of a type
    with no JSON schema, an ``inf`` or ``nan`` default).
    """
    name = output_type.__name__
    try:
        schema = _clean_json(_closed(output_type.model_json_schema()))
        json.dumps(schema, allow_nan=False)
    except (PydanticUserError, ValueError, TypeError) as exc:
        raise ConfigError(
            f"output_type {name} has no JSON schema a provider can take: {exc}"
        ) from None
    return ResponseFormat(
        name=_NOT_IN_NAME.sub("_", name)[:64] or "output",
        json_schema=schema,
        strict=_strict(schema),
    )


def _is_object(schema: dict[str, Any]) -> bool:
    kind = schema.get("type")
    return kind == "object" or (isinstance(kind, list) and "object" in kind)


def _subschemas(schema: dict[str, Any]) -> Iterator[Any]:
    """The schemas directly inside ``schema`` (see ``_SCHEMA_MAPS`` and ``_SCHEMA_PARTS``)."""
    for key, value in schema.items():
        if key in _SCHEMA_MAPS and isinstance(value, dict):
            yield from value.values()
        elif key in _SCHEMA_PARTS:
            yield from value if isinstance(value, list) else (value,)


def property_names(schema: Any) -> frozenset[str]:
    """The name of every property that ``schema`` declares, at any depth."""
    if not isinstance(schema, dict):
        return frozenset()
    names = frozenset(schema.get("properties", ()))
    return names.union(*map(property_names, _subschemas(schema)))


def _closed(schema: Any) -> Any:
    """``schema`` with ``"additionalProperties": false`` on every object schema that lists
    its properties and does not set it. One that sets it (a ``dict[str, int]`` field) keeps
    its own, and one with no properties (a plain ``dict``, which older pydantic writes as a
    bare ``{"type": "object"}``) stays open: closing it would allow no key at all."""
    if not isinstance(schema, dict):
        return schema
    closed: dict[str, Any] = {}
    for key, value in schema.items():
        if key in _SCHEMA_MAPS and isinstance(value, dict):
            value = {name: _closed(sub) for name, sub in value.items()}
        elif key in _SCHEMA_PARTS:
            value = [_closed(sub) for sub in value] if isinstance(value, list) else _closed(value)
        closed[key] = value
    if _is_object(closed) and "properties" in closed and "additionalProperties" not in closed:
        closed["additionalProperties"] = False
    return closed


def _strict(schema: Any) -> bool:
    """True when every object schema in ``schema`` requires all of its properties and allows
    no others."""
    if not isinstance(schema, dict):
        return True
    if _is_object(schema):
        if schema.get("additionalProperties") is not False:
            return False
        if not set(schema.get("properties", {})) <= set(schema.get("required", ())):
            return False
    return all(_strict(sub) for sub in _subschemas(schema))


def _clean_json(value: Any) -> Any:
    """``value`` with every string, keys included, made encodable (see ``clean_text``)."""
    if isinstance(value, str):
        return clean_text(value)
    if isinstance(value, dict):
        return {_clean_json(key): _clean_json(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [_clean_json(item) for item in value]
    return value
