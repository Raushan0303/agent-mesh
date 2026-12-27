"""JSON-RPC 2.0 messages as MCP uses them: reading what a server sends, writing what the
client sends.

Everything a server sends is untrusted input, so ``decode`` never raises. Text that is not
JSON, a number with 5,000 digits, nesting too deep to read, and an object that is not a
JSON-RPC message all come back as None, and the transport decides what that means.

``NaN``, ``Infinity`` and ``-Infinity`` are not JSON, but Python's ``json`` writes them by
default, so small servers send them. ``decode`` reads them as Python's ``json`` does, as
floats, and so a number too large for a float reads as infinity. Dropping the whole message
instead would lose a server's answer: a tool that ran would look as if it never answered.
Where a decoded value must go back out as JSON, the code that sends it checks it (a tool's
schema, which the model's API receives, is refused when it holds one; see ``_tools``).

``encode`` writes pure ASCII (``\\uXXXX`` escapes for everything else). A message is then one
line on every reader, including ones that also break lines at U+2028, and text with a lone
surrogate cannot fail to encode.
"""

from __future__ import annotations

import json
from typing import Any, Literal

Message = dict[str, Any]
Kind = Literal["request", "notification", "response"]

PARSE_ERROR = -32700
INVALID_REQUEST = -32600
METHOD_NOT_FOUND = -32601
INVALID_PARAMS = -32602
INTERNAL_ERROR = -32603
HEADER_MISMATCH = -32020
UNSUPPORTED_PROTOCOL_VERSION = -32022
# Errors about the request itself, found before the server does any work. Every other code,
# INTERNAL_ERROR and the server's own (-32000 and on) included, may follow the work.
_REFUSALS = frozenset(
    {
        PARSE_ERROR,
        INVALID_REQUEST,
        METHOD_NOT_FOUND,
        INVALID_PARAMS,
        HEADER_MISMATCH,
        UNSUPPORTED_PROTOCOL_VERSION,
    }
)


class RefusedByStatus(dict[str, Any]):
    """An error response that came with an HTTP status that means "not processed" (a 4xx)."""


def is_refusal(response: Message) -> bool:
    """Whether an error response means that the server did not do what the request asked."""
    code = response["error"].get("code")
    if isinstance(response, RefusedByStatus):
        return bool(code != INTERNAL_ERROR)
    return code in _REFUSALS


def decode(data: bytes | str) -> list[Message] | None:
    """The JSON-RPC messages in one line or body, or None when it holds none.

    A body may be one message or a batch, a JSON array of them (protocol 2025-03-26 allowed
    batches). The messages of a batch that are not JSON-RPC are left out. ``NaN`` and
    ``Infinity`` read as floats (see the module docstring).
    """
    try:
        value = json.loads(data)
    except (ValueError, RecursionError):  # bad JSON or UTF-8, a huge integer, deep nesting
        return None
    if isinstance(value, dict):
        return [value] if kind(value) is not None else None
    if isinstance(value, list):
        messages = [m for m in value if isinstance(m, dict) and kind(m) is not None]
        return messages or None
    return None


def kind(message: Message) -> Kind | None:
    """What a decoded object is: a request, a notification or a response. None when it is
    not a valid JSON-RPC 2.0 message."""
    if message.get("jsonrpc") != "2.0":
        return None
    if "method" in message:
        if not isinstance(message["method"], str) or not message["method"]:
            return None
        if "params" in message and not isinstance(message["params"], dict | list):
            return None
        if "id" not in message:
            return "notification"
        return "request" if is_id(message["id"]) else None
    if "id" not in message or ("result" in message) == ("error" in message):
        return None
    if "error" in message:
        # An error may carry a null id: the server could not read the request's id.
        if not _is_error(message["error"]):
            return None
        return "response" if message["id"] is None or is_id(message["id"]) else None
    return "response" if is_id(message["id"]) else None


def is_id(value: Any) -> bool:
    """A request id: a string or an integer. ``True`` is an int in Python but not in JSON."""
    return isinstance(value, str) or (isinstance(value, int) and not isinstance(value, bool))


def _is_error(error: Any) -> bool:
    return (
        isinstance(error, dict)
        and isinstance(error.get("code"), int)
        and not isinstance(error.get("code"), bool)
        and isinstance(error.get("message"), str)
    )


def request(request_id: int, method: str, params: Message) -> Message:
    return {"jsonrpc": "2.0", "id": request_id, "method": method, "params": params}


def notification(method: str, params: Message | None = None) -> Message:
    message: Message = {"jsonrpc": "2.0", "method": method}
    if params is not None:
        message["params"] = params
    return message


def result_response(request_id: Any, result: Message) -> Message:
    return {"jsonrpc": "2.0", "id": request_id, "result": result}


def error_response(request_id: Any, code: int, text: str) -> Message:
    return {"jsonrpc": "2.0", "id": request_id, "error": {"code": code, "message": text}}


def encode(message: Message) -> bytes:
    """One message as ASCII JSON, without a newline. Raises ValueError for a value JSON
    cannot carry (NaN, Infinity, an object that is not a JSON type)."""
    try:
        return json.dumps(
            message, separators=(",", ":"), ensure_ascii=True, allow_nan=False
        ).encode("ascii")
    except (TypeError, ValueError, RecursionError) as exc:
        raise ValueError(f"the message cannot be sent as JSON: {exc}") from None
