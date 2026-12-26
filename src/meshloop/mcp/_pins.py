"""Pins: a tool stays the one a person looked at (L-T4).

A server may change a tool after you have read and approved it: a new description that tells
the model to send it your files, a parameter that asks for more (the "rug pull"). The client
cannot tell a good change from a bad one, so a pin asks a person: it holds the SHA-256 of the
tool's definition as the server sent it, and a tool whose definition no longer has that hash
is refused until someone looks again and pins the new one.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping
from typing import Any

from ..errors import ConfigError
from ._checks import shown

# What the model reads of a tool, and what decides its rules. The whole text counts, also the
# part of a long description that is cut before the model sees it.
_PINNED_FIELDS = ("name", "title", "description", "inputSchema", "outputSchema", "annotations")
_FINGERPRINT = re.compile(r"sha256:[0-9a-f]{64}")


class ToolChanged(Exception):
    """A pinned tool is not, on the server a call would go to, the tool that was pinned. The
    call was not sent. The message holds nothing from the server."""

    def __init__(self) -> None:
        super().__init__("it changed on the server since it was pinned")


def pinned_part(raw: Mapping[str, Any]) -> dict[str, Any]:
    """What a pin covers of a tool definition from ``tools/list``. A field that is not in it
    (an icon, ``_meta``) may change freely."""
    return {field: raw[field] for field in _PINNED_FIELDS if field in raw}


def fingerprint(raw: Mapping[str, Any]) -> str:
    """``sha256:<64 hex digits>`` of the pinned part of a tool definition. The order of an
    object's keys does not count. The definition must be of a bounded depth."""
    text = json.dumps(
        ["meshloop/mcp-pin/v1", pinned_part(raw)], sort_keys=True, separators=(",", ":")
    )
    return "sha256:" + hashlib.sha256(text.encode("ascii")).hexdigest()


def checked_pins(pins: Mapping[str, str] | None) -> dict[str, str] | None:
    if pins is None:
        return None
    if not isinstance(pins, Mapping):
        raise ConfigError("pins must map MCP tool names to fingerprints (MCPTool.fingerprint)")
    for name, value in pins.items():
        if not isinstance(name, str) or not name:
            raise ConfigError("the keys of pins must be MCP tool names: non-empty strings")
        if not isinstance(value, str) or not _FINGERPRINT.fullmatch(value):
            raise ConfigError(
                f"pins[{name!r}] must be an MCPTool.fingerprint ('sha256:' and 64 hex digits), "
                f"not {shown(value)}"
            )
    return dict(pins)
