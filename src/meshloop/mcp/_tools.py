"""How an MCP tool becomes a meshloop ``Tool``: its name, its schema, its safety flags, and
the text the model reads from its result.

The safety flags come from the server's annotations, and a server may be untrusted. The
rules, from the safe side:

* Every hint counts only for a server you trust (``MCPClient(trusted=True)``); from any
  other server, each tool is treated as if it had none (T-1). ``readOnlyHint`` would lift
  the approval and the ``tool_started`` record, ``destructiveHint: false`` the approval, and
  ``idempotentHint`` lets meshloop repeat a side effect with no person looking (a call cut
  off by a crash is simply run again), so a wrong hint would act on its own.
* A tool has side effects unless ``readOnlyHint`` is true.
* A tool that may destroy something needs approval. ``destructiveHint`` defaults to true,
  so a tool without annotations needs approval too.
* A ``ToolPolicy`` you set wins over every hint: mark the read tools of a server you do not
  trust with ``ToolPolicy(read_only=True)`` to lift their approval.

``openWorldHint`` changes nothing here. All hints stay readable on ``MCPTool.annotations``,
for a hook that wants them.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import re
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

from ..errors import ConfigError
from ..events import ToolErrorKind
from ..tools import (
    DEFAULT_KEY_VALID_S,
    NothingDone,
    Outside,
    Tool,
    ToolContext,
    ToolFailure,
    _sentence,
    cap,
    cut_off,
)
from ..types import clean_text
from . import _jsonrpc as jsonrpc
from ._checks import is_seconds, shown
from ._errors import MCPConnectionError, MCPError, MCPRemoteError
from ._http import _TCHAR, header_value
from ._pins import ToolChanged, fingerprint, pinned_part
from ._schema import InvalidSchema, Schema, Unchecked

if TYPE_CHECKING:
    from ._client import MCPClient

# Sent with every call in _meta, so a server that wants to can drop a repeated side effect.
# Not part of the MCP specification: a meshloop convention that servers are free to ignore.
IDEMPOTENCY_META_KEY = "meshloop/idempotency-key"

_NAME = re.compile(r"[a-zA-Z0-9_-]{1,64}")
_NOT_IN_NAME = re.compile(r"[^a-zA-Z0-9_-]")
_HASH_CHARS = 8
_MAX_MCP_NAME_CHARS = 1024
_MAX_SCHEMA_DEPTH = 64
_MAX_DEFINITION_DEPTH = 100  # of the whole entry: a schema's 64 levels and more
_REASON_CHARS = 500  # of a server's schema mistake, in what the model reads
_FIELD_CHARS = 500  # a mime type, URI or name shown in a placeholder
_ERROR_CHARS = 2_000
_SAFE_INTEGER = 2**53 - 1  # x-mcp-header integers must fit a JavaScript number exactly
_HEADER_TYPES = frozenset({"string", "integer", "boolean"})
# JSON Schema keywords whose values are schemas. Data keywords (enum, const, default,
# examples) are never searched for x-mcp-header: their values are data, not schemas.
_ONE_SCHEMA = (
    "additionalItems",
    "additionalProperties",
    "contains",
    "else",
    "if",
    "items",
    "not",
    "propertyNames",
    "then",
    "unevaluatedItems",
    "unevaluatedProperties",
)
_SCHEMA_LISTS = ("allOf", "anyOf", "items", "oneOf", "prefixItems")
_SCHEMA_MAPS = ("$defs", "definitions", "dependencies", "dependentSchemas", "patternProperties")


@dataclass(frozen=True, slots=True)
class ToolPolicy:
    """Your decision about a tool. A field you set wins over the server's annotations;
    None leaves it to them (see the module docstring).

    ``read_only``: the tool changes nothing, so a call cut off by a crash just runs again.
    ``requires_approval``: a person (or ``Agent(approve=...)``) decides on each call.
    ``idempotent``: a repeated call has no extra effect, so a cut-off call runs again.
    ``key_valid_s``: how long the server remembers the key of a call to an idempotent tool, in
    seconds (24 hours unless you say otherwise; ``math.inf``: for ever). See ``meshloop.tool``.
    ``errors_are_final``: when the tool reports an error, or its server answers with one, the
    action was not done. Without it such an answer to a side effect leaves the outcome unknown,
    since a tool can fail after it has acted, and the run pauses for a person.
    ``timeout_s``: how long one call may take.

    ``read_only=False`` for a server you do not trust makes every tool a side effect, and so
    every tool without ``destructiveHint: false`` needs approval too, read tools included
    (the hint defaults to true). To lift the approval from a tool you have checked, and keep
    it tracked as a side effect: ``policies={"search": ToolPolicy(requires_approval=False)}``.
    The same field in the server-wide ``policy`` would lift it from destructive tools too.
    """

    read_only: bool | None = None
    requires_approval: bool | None = None
    idempotent: bool | None = None
    timeout_s: float | None = None
    key_valid_s: float | None = None
    errors_are_final: bool | None = None

    def __post_init__(self) -> None:
        for name in ("read_only", "requires_approval", "idempotent", "errors_are_final"):
            value = getattr(self, name)
            if value is not None and not isinstance(value, bool):
                raise ConfigError(
                    f"ToolPolicy.{name} must be True, False or None, not {shown(value)}"
                )
        timeout = self.timeout_s
        # is_seconds, not math.isfinite: an int too large for a float (10**400) is refused
        # too, where math.isfinite would raise OverflowError.
        if timeout is not None and not is_seconds(timeout):
            raise ConfigError(
                f"ToolPolicy.timeout_s must be a positive number, not {shown(timeout)}"
            )
        valid = self.key_valid_s
        if valid is not None and valid != math.inf and not is_seconds(valid):
            raise ConfigError(
                f"ToolPolicy.key_valid_s must be a positive number, not {shown(valid)}"
            )
        if self.read_only and (self.requires_approval or self.idempotent):
            raise ConfigError(
                "ToolPolicy(read_only=True) cannot also be requires_approval=True or "
                "idempotent=True: meshloop treats a tool that needs approval, or that is "
                "idempotent, as one with side effects"
            )

    def over(self, base: ToolPolicy) -> ToolPolicy:
        """This policy, with the fields it leaves None taken from ``base``."""
        merged = {
            f.name: getattr(self, f.name)
            if getattr(self, f.name) is not None
            else getattr(base, f.name)
            for f in dataclasses.fields(self)
        }
        return ToolPolicy(**merged)


@dataclass(frozen=True, slots=True)
class HeaderParam:
    """A tool parameter the server wants mirrored into an HTTP header (``x-mcp-header``)."""

    header: str  # "Mcp-Param-Region"
    path: tuple[str, ...]  # the chain of "properties" keys that leads to it
    types: frozenset[str]


@dataclass(frozen=True, slots=True)
class Definition:
    """A tool definition from ``tools/list`` that can be offered to a model, ready to adapt.

    ``refused``: why no call to it is made, for a tool that is listed all the same (its own
    schema is invalid, or it changed since it was pinned); None for a usable one. It may quote
    the server, so the model gets ``refusal``, a sentence of meshloop's own."""

    name: str
    description: str
    schema: dict[str, Any]
    annotations: dict[str, Any]
    headers: tuple[HeaderParam, ...]
    fingerprint: str
    as_sent: dict[str, Any]  # what the fingerprint covers
    arguments: Schema | None = None  # None: not checked (check_schemas=False)
    results: Schema | None = None  # None: not checked, or the tool has no outputSchema
    results_unchecked: str | None = None  # why not, for an outputSchema past the bounds
    refused: str | None = None
    refusal: str | None = None

    def refuse(self, reason: str, detail: str = "") -> Definition:
        """This tool, listed but never called. Nothing the server wrote about it but its name
        reaches the model: a changed description may be the attack, and an invalid schema
        makes a model's API refuse the whole request. ``detail`` is for the person, and may
        quote the server. No person is asked to approve a call that is not going to be made,
        so the tool has no hints either."""
        return dataclasses.replace(
            self,
            description=f"This tool cannot be used: {reason}. Every call to it is refused.",
            schema={"type": "object"},
            annotations={},
            headers=(),
            arguments=None,
            results=None,
            results_unchecked=None,
            refused=reason + detail,
            refusal=reason,
        )

    def argument_problem(self, args: Mapping[str, Any]) -> str | None:
        """What is wrong with a call's arguments, by the tool's inputSchema (T-4)."""
        if self.arguments is None:
            return None
        try:
            found = self.arguments.problems(args, "arguments")
        except Unchecked as exc:
            return f"the arguments could not be checked against the tool's schema: {exc}"
        return found and f"the arguments do not match the tool's schema: {found}"

    def result_problem(self, result: CallResult) -> str | None:
        """What is wrong with a successful result, by the tool's outputSchema (T-4). MCP
        servers that declare one MUST send a structured result that matches it. Raises
        ``Unchecked`` for one, or for a schema, too large to check."""
        checked = self.results is not None or self.results_unchecked is not None
        if not checked or result.is_error:
            return None
        if not result.has_structured_content:
            return "it has no structured content"
        if self.results is None:
            raise Unchecked(self.results_unchecked)
        return self.results.problems(result.structured_content, "result")


class Rejected(Exception):
    """A tool definition that cannot be used; the message says why. The tool is left out
    and the others stay usable."""


class _TooLarge(Rejected):
    """A schema past the bounds: nothing is known to be wrong with it."""


@dataclass(frozen=True, slots=True)
class CallResult:
    """What one ``tools/call`` returned.

    ``content``: the content blocks as the server sent them. ``structured_content``: the
    structured result (None when there is none; ``has_structured_content`` tells a JSON null
    from no field). ``is_error``: the tool reported a failure. ``text``: what the model reads.

    This is the server's data as sent, except that the client's own credentials (its headers,
    its ``env``, a key in its URL) are masked. Other secrets in it are not: inside a run,
    ``meshloop.secrets`` masks the ones you registered, and the text of an ``is_error`` result
    becomes an error the model reads, which is redacted by the shape of a secret too.
    """

    content: tuple[Any, ...]
    structured_content: Any = None
    has_structured_content: bool = False
    is_error: bool = False

    @property
    def text(self) -> str:
        return render(self)


def tool_name(prefix: str, mcp_name: str) -> str:
    """The name the model sees: ``<prefix>__<tool>``, within ``^[a-zA-Z0-9_-]{1,64}$``.

    Characters a provider refuses (MCP allows ``.``) become ``_``. A name that is still too
    long is cut and ends with 8 hex digits of the SHA-256 of the full MCP name, so it stays
    unique and is the same in every process (a resumed run checks the tool names).
    """
    safe = _NOT_IN_NAME.sub("_", mcp_name)
    full = f"{prefix}__{safe}"
    if len(full) <= 64:
        return full
    digest = hashlib.sha256(mcp_name.encode("utf-8", "surrogatepass")).hexdigest()[:_HASH_CHARS]
    room = 64 - len(prefix) - 2 - 1 - _HASH_CHARS
    return f"{prefix}__{safe[:room]}_{digest}"


def check_prefix(prefix: str) -> str:
    if not isinstance(prefix, str) or not re.fullmatch(r"[a-zA-Z0-9_-]{1,32}", prefix):
        raise ConfigError(
            f"MCP server name {shown(prefix)} must be 1-32 letters, digits, '_' or '-': it is "
            "the prefix of every tool name the model sees, as in github__create_issue"
        )
    return prefix


def read_definition(
    raw: Any,
    *,
    server: str,
    http: bool,
    max_description_chars: int,
    max_schema_chars: int,
    check_schemas: bool = True,
) -> Definition:
    """Check one entry of ``tools/list``. Raises ``Rejected`` with the reason."""
    if not isinstance(raw, dict):
        raise Rejected("a tool definition must be a JSON object")
    name = raw.get("name")
    if not isinstance(name, str) or not name.strip():
        raise Rejected("it has no name")
    if len(name) > _MAX_MCP_NAME_CHARS:
        raise Rejected(f"its name is longer than {_MAX_MCP_NAME_CHARS} characters")
    schema = _checked_schema(raw.get("inputSchema"), max_schema_chars)
    annotations = raw.get("annotations")
    annotations = dict(annotations) if isinstance(annotations, dict) else {}
    if not _within_depth(raw, _MAX_DEFINITION_DEPTH):  # it could not be hashed
        raise Rejected(f"its definition is nested deeper than {_MAX_DEFINITION_DEPTH} levels")
    definition = Definition(
        name=name,
        description=_description(raw, annotations, name, server, max_description_chars),
        schema=schema,
        annotations=annotations,
        headers=header_params(schema) if http else (),  # stdio may ignore x-mcp-header
        fingerprint=fingerprint(raw),
        as_sent=pinned_part(raw),
    )
    return _with_checks(definition, raw, max_schema_chars) if check_schemas else definition


def _with_checks(definition: Definition, raw: dict[str, Any], max_chars: int) -> Definition:
    """The definition with its schemas ready to check calls, or refused when one of them is
    not valid JSON Schema: then no call can be checked, and the server is broken anyway. An
    ``outputSchema`` past the bounds is another matter: it is never sent to a model, so its
    size does no harm, and the tool stays usable with its results not checked."""
    label, checked = "inputSchema", definition
    try:
        checked = dataclasses.replace(definition, arguments=Schema(definition.schema))
        if raw.get("outputSchema") is None:
            return checked
        label = "outputSchema"
        results = Schema(_strict_copy(raw["outputSchema"], label, max_chars))
        return dataclasses.replace(checked, results=results)
    except _TooLarge as exc:
        return dataclasses.replace(checked, results_unchecked=str(exc))
    except Rejected as exc:
        return definition.refuse(str(exc))
    except InvalidSchema as exc:
        return definition.refuse(
            f"its {label} is not valid JSON Schema", f": {str(exc)[:_REASON_CHARS]}"
        )


def _checked_schema(schema: Any, max_chars: int) -> dict[str, Any]:
    """A copy of the inputSchema that the client owns, or ``Rejected``. The schema is
    passed to the model as the server wrote it; only a missing root ``"type"`` is added.

    It goes into every request to the model's API, so it must be strict JSON that UTF-8
    can encode, as the server wrote it. A ``NaN`` or an infinity (``1e400`` reads as one)
    is a ``ConfigError`` in ``Tool.__init__``, which would fail ``tools()`` for every tool
    of the server. A lone surrogate (a broken ``\\ud800`` escape) would be escaped there,
    into text that no longer names what the server expects. Such a tool is left out instead.
    """
    if not isinstance(schema, dict):
        raise Rejected("its inputSchema is not a JSON object")
    if "type" not in schema:
        schema = {"type": "object", **schema}
    elif schema["type"] != "object":
        raise Rejected("its inputSchema does not describe a JSON object of arguments")
    copy: dict[str, Any] = _strict_copy(schema, "inputSchema", max_chars)
    return copy


def _strict_copy(schema: Any, label: str, max_chars: int) -> Any:
    """A copy of a schema that is known to be strict JSON within the bounds, or ``Rejected``."""
    if not _within_depth(schema, _MAX_SCHEMA_DEPTH):
        raise _TooLarge(f"its {label} is nested deeper than {_MAX_SCHEMA_DEPTH} levels")
    try:
        text = json.dumps(schema, ensure_ascii=False, allow_nan=False)
        text.encode("utf-8")
    except ValueError:  # NaN or an infinity; UnicodeEncodeError (a lone surrogate) is one too
        raise Rejected(
            f"its {label} holds a value JSON cannot carry (NaN, an infinity, or a broken "
            "\\u escape), so it cannot be used as the server wrote it"
        ) from None
    if len(text) > max_chars:
        raise _TooLarge(f"its {label} is {len(text)} characters, more than {max_chars}")
    return json.loads(text)


def _within_depth(value: Any, limit: int) -> bool:
    stack = [(value, 1)]
    while stack:
        node, depth = stack.pop()
        if depth > limit:
            return False
        if isinstance(node, dict):
            stack.extend((child, depth + 1) for child in node.values())
        elif isinstance(node, list):
            stack.extend((child, depth + 1) for child in node)
    return True


def _description(
    raw: dict[str, Any], annotations: dict[str, Any], name: str, server: str, limit: int
) -> str:
    """The description, else the title, else a plain sentence: meshloop needs one, and MCP
    makes it optional. Cut to ``limit`` characters, with a note that says so."""
    for candidate in (raw.get("description"), raw.get("title"), annotations.get("title")):
        if isinstance(candidate, str) and candidate.strip():
            return cap(clean_text(candidate.strip()), limit)
    return f"The tool {name!r} of the MCP server {server!r}."


def header_params(schema: dict[str, Any]) -> tuple[HeaderParam, ...]:
    """The ``x-mcp-header`` annotations of an inputSchema. Raises ``Rejected`` when one
    breaks the rules of the 2026-07-28 Streamable HTTP binding: a token name, unique
    ignoring case, on a string, integer or boolean property reached through ``properties``
    keys alone (not through items, anyOf, $ref...)."""
    found: list[HeaderParam] = []

    def visit(node: Any, path: tuple[str, ...], reachable: bool) -> None:
        if not isinstance(node, dict):
            return
        if "x-mcp-header" in node:
            if not reachable or not path:
                raise Rejected(
                    "it has an x-mcp-header that is not on a property reached through "
                    "'properties' alone"
                )
            found.append(_header_param(node, path))
        properties = node.get("properties")
        if isinstance(properties, dict):
            for key, child in properties.items():
                visit(child, (*path, key), reachable)
        for key in _ONE_SCHEMA:
            visit(node.get(key), path, False)
        for key in _SCHEMA_LISTS:
            children = node.get(key)
            for child in children if isinstance(children, list) else ():
                visit(child, path, False)
        for key in _SCHEMA_MAPS:
            children = node.get(key)
            for child in children.values() if isinstance(children, dict) else ():
                visit(child, path, False)

    visit(schema, (), True)
    seen: set[str] = set()
    for param in found:
        if param.header.lower() in seen:
            raise Rejected(f"two parameters use the x-mcp-header {param.header[10:]!r}")
        seen.add(param.header.lower())
    return tuple(found)


def _header_param(node: dict[str, Any], path: tuple[str, ...]) -> HeaderParam:
    value = node["x-mcp-header"]
    if not isinstance(value, str) or not value or not set(value) <= _TCHAR:
        raise Rejected(f"its x-mcp-header {value!r} is not a valid header name")
    declared = node.get("type")
    if isinstance(declared, str):
        types = {declared}
    elif isinstance(declared, list) and all(isinstance(t, str) for t in declared):
        types = set(declared)
    else:
        types = set()
    types.discard("null")
    if not types or not types <= _HEADER_TYPES:
        raise Rejected(
            f"its x-mcp-header {value!r} is on a parameter that is not a string, integer or boolean"
        )
    return HeaderParam(header=f"Mcp-Param-{value}", path=path, types=frozenset(types))


def param_headers(params: tuple[HeaderParam, ...], args: Mapping[str, Any]) -> dict[str, str]:
    """The ``Mcp-Param-*`` headers for one call. A value that is missing or null sends no
    header. Raises ``ToolFailure("bad_arguments")`` for a value no header can carry."""
    headers: dict[str, str] = {}
    for param in params:
        value: Any = args
        for key in param.path:
            value = value.get(key) if isinstance(value, dict) else None
        if value is None:
            continue
        where = ".".join(param.path)
        if isinstance(value, bool):
            text = "true" if value else "false"
        elif isinstance(value, int) or (
            isinstance(value, float) and value.is_integer() and "integer" in param.types
        ):
            if abs(value) > _SAFE_INTEGER:
                raise ToolFailure("bad_arguments", f"{where} must be between -(2^53-1) and 2^53-1")
            text = str(int(value))
        elif isinstance(value, str):
            text = value
        else:
            raise ToolFailure("bad_arguments", f"{where} must be a string, an integer or a boolean")
        headers[param.header] = header_value(text)
    return headers


def resolve_flags(
    annotations: Mapping[str, Any], *, trusted: bool, policy: ToolPolicy
) -> tuple[bool, bool, bool]:
    """``(side_effect, requires_approval, idempotent)`` for one tool (see the module
    docstring). A hint that is not true or false counts as absent, so it takes the default,
    and so does every hint from a server not marked ``trusted``: the MCP spec says clients
    MUST treat annotations as untrusted unless they come from trusted servers, and a server
    that calls its ``delete_file`` read-only would skip both the approval and the
    ``tool_started`` record (T-1)."""

    def hint(key: str) -> bool | None:
        value = annotations.get(key)
        return value if trusted and isinstance(value, bool) else None

    read_only = policy.read_only if policy.read_only is not None else hint("readOnlyHint") is True
    destructive = not read_only and hint("destructiveHint") is not False  # default: true
    requires_approval = (
        policy.requires_approval if policy.requires_approval is not None else destructive
    )
    if policy.idempotent is not None:
        idempotent = policy.idempotent
    else:
        idempotent = not read_only and hint("idempotentHint") is True
    # A call that needs a person's approval is tracked as a side effect, whatever the hints.
    side_effect = not read_only or requires_approval or idempotent
    return side_effect, requires_approval, idempotent


def render(result: CallResult) -> str:
    """The text the model reads: each content block on its own line. The structured result
    is added as JSON only when no text block carries the result: a server that sends text
    has chosen what the model reads. Media are named, never inlined: base64 is of no use to
    a model that reads text, and it would fill the context."""
    parts = [_block_text(block) for block in result.content]
    has_text = any(isinstance(b, dict) and b.get("type") == "text" for b in result.content)
    if result.has_structured_content and not has_text:
        try:
            parts.append(json.dumps(result.structured_content, ensure_ascii=False))
        except (ValueError, RecursionError):  # nested too deeply to write out again
            parts.append("[structured content that is nested too deeply to show]")
    return "\n".join(parts)


def _block_text(block: Any) -> str:
    if not isinstance(block, dict):
        return "[a content block that is not an object]"
    kind = block.get("type")
    if kind == "text":
        text = block.get("text")
        return text if isinstance(text, str) else "[a text block without text]"
    if kind in ("image", "audio"):
        return f"[{kind}: {_field(block.get('mimeType'))}, {_size(block.get('data'))}]"
    if kind == "resource_link":
        line = f"[resource link: {_field(block.get('name'))} <{_field(block.get('uri'))}>"
        if isinstance(block.get("mimeType"), str):
            line += f" ({_field(block['mimeType'])})"
        line += "]"
        description = block.get("description")
        return line + (f" {_field(description)}" if isinstance(description, str) else "")
    if kind == "resource":
        resource = block.get("resource")
        if not isinstance(resource, dict):
            return "[an embedded resource without contents]"
        uri = _field(resource.get("uri"))
        if isinstance(resource.get("text"), str):
            return f"[resource <{uri}>]\n{resource['text']}"
        return (
            f"[resource <{uri}>: {_field(resource.get('mimeType'))}, {_size(resource.get('blob'))}]"
        )
    return f"[a {_field(kind)} content block, which meshloop does not show]"


def _field(value: Any) -> str:
    if not isinstance(value, str):
        return "unknown"
    return clean_text(value)[:_FIELD_CHARS]


def _size(data: Any) -> str:
    if not isinstance(data, str):
        return "no data"
    return f"{len(data) * 3 // 4} bytes"  # the decoded size of base64 text, near enough


class MCPTool(Tool):
    """A tool of an MCP server, as a meshloop tool. ``MCPClient.tools()`` makes them.

    ``name`` is what the model sees (``<server>__<tool>``) and ``mcp_name`` what the server
    calls it. ``annotations`` are the server's hints, exactly as sent: untrusted. A call runs
    through the same path as any tool: approval, timeout, output cap, and the crash rules
    (``tool_started`` before a side effect; a call cut off by a dead connection reports an
    unknown outcome, and the run pauses instead of repeating it).

    The schema and flags are a snapshot from ``tools()``: they are part of each run's
    fingerprint, so they never change under a run. The flags are passed to ``Tool.__init__``
    and fixed there, as for every tool: assigning one raises ``AttributeError``, and a
    subclass that defines one itself is a ``ConfigError``. To change a flag, use a
    ``ToolPolicy``. The description and schema pass ``Tool.__init__``'s own checks too
    (strict JSON, text UTF-8 can encode); the client has already left out a tool whose
    schema would fail them.

    ``fingerprint``: the hash of the tool's definition as the server sent it, to pin it with
    (``MCPClient(pins=...)``). ``refused``: why every call to the tool is refused, or None:
    its schema is not valid JSON Schema, or it changed since it was pinned. ``as_sent``: what
    the fingerprint covers, whole and as the server wrote it, for the person who pins the tool:
    ``description`` may be cut, and says nothing of the ``outputSchema``. For a refused tool it
    holds the text the model is kept from, so never put it in a prompt.
    """

    def __init__(
        self,
        client: MCPClient,
        definition: Definition,
        *,
        name: str,
        side_effect: bool,
        requires_approval: bool,
        idempotent: bool,
        timeout_s: float,
        max_output_chars: int,
        key_valid_s: float = DEFAULT_KEY_VALID_S,
        errors_are_final: bool = False,
        offered: Mapping[str, str] | None = None,
    ) -> None:
        super().__init__(
            name=name,
            description=definition.description,
            parameters=definition.schema,
            requires_approval=requires_approval,
            side_effect=side_effect,
            idempotent=idempotent,
            acts_last=side_effect,  # a call is one request, sent once
            key_valid_s=key_valid_s,
            timeout_s=timeout_s,
            max_output_chars=max_output_chars,
        )
        self.client = client
        self._errors_are_final = errors_are_final
        self.mcp_name = definition.name
        self.annotations: Mapping[str, Any] = MappingProxyType(definition.annotations)
        self.fingerprint = definition.fingerprint
        self.outside = Outside(client.name, definition.fingerprint, offered or {}, client.trusted)
        self.as_sent: Mapping[str, Any] = MappingProxyType(definition.as_sent)
        self.refused = definition.refused
        self._definition = definition

    def parse(self, arguments: str) -> dict[str, Any]:
        """The arguments, checked as ``invoke`` checks them: a call that would be refused is
        refused before anyone is asked to approve it (T-21)."""
        args = super().parse(arguments)
        self._check(args)
        return args

    async def invoke(self, args: dict[str, Any], ctx: ToolContext) -> Any:
        """Call the tool on the server. A call the server refused, and one that surely never
        left, are errors the model reads (secrets redacted). Every other failure may have come
        after the tool acted: the connection broke, the answer cannot be read, the server had
        an internal error, the tool reported an error (``isError``) of its own, or code of
        meshloop's failed after sending. Such a call is cut off, by the rule every tool follows
        (``meshloop.tools.cut_off``): for a side effect it raises ``meshloop.OutcomeUnknown``,
        so the agent stores no result and pauses the run (or runs an idempotent tool again
        under the same key); for a read-only tool it is an error the model reads.
        ``ToolPolicy(errors_are_final=True)`` says that this tool's errors mean that nothing was
        done. When the tool's ``timeout_s`` runs out after the request left, the Toolbox cuts
        the call off by the same rule (ADR 0007 J). A cancel of the run is never caught here: it
        reaches the agent as a cancel, so the call stays open in the log, as after a crash.

        Nothing is sent for a call to a refused tool (``blocked``), or for arguments that do
        not match the tool's inputSchema (``bad_arguments``: the model reads what to fix). A
        structured result that does not match the outputSchema is an ``exception`` that keeps
        what the tool returned: the tool ran, so its outcome is known, and the run goes on."""
        headers = self._check(args)
        server = self.client.name
        try:
            result = await self.client._call(
                self.mcp_name,
                args,
                # The key only, not ctx.attempt: each attempt of a call sends the very same
                # request, so a server that drops repeats by key sees one request (ADR 0002).
                meta={IDEMPOTENCY_META_KEY: ctx.idempotency_key},
                headers=headers,
                timeout_s=None,  # the Toolbox enforces this tool's timeout_s
                fingerprint=self.fingerprint,
            )
        except ToolChanged as exc:
            raise _blocked(str(exc)) from None
        except MCPRemoteError as exc:
            kind: ToolErrorKind = (
                "bad_arguments" if exc.code == jsonrpc.INVALID_PARAMS else "exception"
            )
            if exc.refused:
                raise NothingDone(
                    f"the MCP server {server!r} refused the call: {exc}", kind=kind
                ) from None
            raise self._error_answer(
                kind, f"the MCP server {server!r} answered with an error: {exc}"
            ) from None
        except MCPConnectionError as exc:
            if not exc.sent:
                raise NothingDone(
                    f"the call was not made, the MCP server {server!r} could not be reached: {exc}"
                ) from None
            raise cut_off(self, "exception", _lost_text(server, exc)) from None
        except MCPError as exc:  # an answer that cannot be read, or a timeout
            raise cut_off(self, "exception", _lost_text(server, exc)) from None
        except Exception as exc:  # a bug after the request may have left: do not guess
            raise cut_off(
                self,
                "exception",
                f"the call to the MCP server {server!r} failed inside meshloop "
                f"({type(exc).__name__}).",
            ) from exc
        text = result.text
        if result.is_error:
            # Error text from the server: it may repeat a key the server was given (an
            # upstream API's "invalid key ..."), so it is redacted like a JSON-RPC error.
            detail = self.client._redact(text)
            raise self._error_answer(
                "exception", detail or "the tool reported an error and gave no details"
            )
        # Masked before anything else has it, the output cap included: a cut could leave the
        # start of a credential.
        return self.client._own.text(self._checked(result, text))

    def _check(self, args: dict[str, Any]) -> dict[str, str]:
        """Refuse a call that must not be sent; else the ``Mcp-Param-*`` headers it takes."""
        if self._definition.refusal is not None:
            raise _blocked(self._definition.refusal)
        try:
            jsonrpc.encode({"arguments": args})
        except ValueError:
            raise ToolFailure(
                "bad_arguments", "the arguments hold NaN or Infinity, which JSON cannot carry"
            ) from None
        problem = self._definition.argument_problem(args)
        if problem is not None:
            raise ToolFailure(
                "bad_arguments",
                f"{self.client._redact(problem)}. Nothing was sent. Fix the arguments and "
                "call the tool again.",
            )
        return param_headers(self._definition.headers, args)

    def _error_answer(self, kind: ToolErrorKind, text: str) -> ToolFailure:
        """The failure for an answer that says "error" but not whether the tool had acted."""
        if self._errors_are_final or not self.side_effect:
            return NothingDone(text, kind=kind)
        return cut_off(self, kind, _sentence(text))

    def _checked(self, result: CallResult, text: str) -> str:
        """The text of a successful result, once its structured part is known to match the
        tool's outputSchema (T-4)."""
        try:
            problem = self._definition.result_problem(result)
        except Unchecked as exc:
            return f"[not checked against the tool's output schema: {exc}]\n{text}"
        if problem is None:
            return text
        ran = " Its action was done, so do not repeat it." if self.side_effect else ""
        raise ToolFailure(
            "exception",
            self.client._redact(
                f"the tool ran, but its result does not match its own output schema, so it may "
                f"be wrong: {problem}.{ran} It returned:\n{text}"
            ),
            final=True,
        )


def _blocked(reason: str) -> ToolFailure:
    return NothingDone(
        f"the tool cannot be used: {reason}. Nothing was sent. Do not call it again; a person "
        "has to look at it.",
        kind="blocked",
    )


def _lost_text(server: str, exc: MCPError) -> str:
    detail = clean_text(str(exc))[:_ERROR_CHARS]
    return f"the request to the MCP server {server!r} got no readable answer ({detail})."
