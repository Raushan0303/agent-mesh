"""What changed between the request a model was sent then and the one it would be sent now.

A request is compared as lines: the ones ``prompt.render`` writes (the system prompt, each
tool, the settings that shape the reply, then each message, one JSON object a line, keys in
the order they are sent), and one more for the settings that ``render`` leaves out because no
cache depends on them (``max_output_tokens``, ``temperature``). A line that differs in one byte
is a change, and is named: which part, in which model calls, at which byte, and which field.

These are meshloop's own bytes. How a provider translates them into its server's JSON is that
provider's code, which a replay does not run.
"""

from __future__ import annotations

import json
from collections.abc import Iterator, Sequence
from itertools import zip_longest
from typing import Any, Literal

from .._redact import redact
from ..prompt import render
from ..types import Frozen, ModelRequest

# Left out of the line of settings: what ``render`` writes already, the model (a replay
# compares the agent's own name for it), and metadata, which only tags a request (a golden case
# keeps a digest of it, see ``_settings.py``).
_ELSEWHERE = frozenset(
    {
        "model",
        "messages",
        "tools",
        "tool_choice",
        "parallel_tool_calls",
        "response_format",
        "reasoning_effort",
        "metadata",
    }
)
_CALL = "call"  # the key of the line of settings
_BEFORE, _AFTER = 40, 80  # characters shown on each side of the first byte that changed
_SHOWN_FIELDS = 3
CALL_SETTINGS = "the call settings"


class RequestChange(Frozen):
    """One part of the request that is not what was sent when the run was recorded.

    ``calls`` are the model calls it is in, from 1. ``byte`` is where the part first differs,
    counted from the start of the recorded request (for a part that is new, of the new one);
    None when the recording cannot say, or for a setting that is not part of the prompt.
    ``fields`` are the JSON fields that differ (``parameters.properties.amount.type``). ``was``
    and ``now`` show the text around the first difference.
    """

    calls: tuple[int, ...]
    part: str
    change: Literal["changed", "added", "removed"]
    byte: int | None = None
    fields: tuple[str, ...] = ()
    was: str = ""
    now: str = ""

    def text(self) -> str:
        where = "" if self.byte is None else f" at byte {self.byte:,}"
        fields = f" ({', '.join(self.fields)})" if self.fields else ""
        lines = [f"{_calls(self.calls)}: {self.part} {self.change}{where}{fields}"]
        lines += [f"  was: {self.was}"] if self.was else []
        lines += [f"  now: {self.now}"] if self.now else []
        return "\n".join(lines)


def lines_of(request: ModelRequest) -> tuple[str, ...]:
    """The request as the lines a golden case keeps: ``render``'s, byte for byte, then the
    settings of the call, when any is set."""
    rendered = render(request).decode("utf-8", "surrogatepass").split("\n")[:-1]
    settings = request.model_dump(mode="json", exclude=set(_ELSEWHERE), exclude_none=True)
    return (*rendered, json.dumps({_CALL: settings})) if settings else tuple(rendered)


def changes(
    recorded: Sequence[Sequence[str]], now: Sequence[Sequence[str]]
) -> tuple[RequestChange, ...]:
    """Every part that differs, over the model calls both have. A part that every call sends
    again (the system prompt, a tool) is one change that names its calls."""
    found: dict[tuple[str, str | None, str | None], tuple[list[int], int | None]] = {}
    for number, (old, new) in enumerate(zip(recorded, now, strict=False), start=1):
        for part, was, is_now, byte in _differences(old, new):
            calls, _ = found.setdefault((part, was, is_now), ([], byte))
            calls.append(number)
    return tuple(
        change(part, was, is_now, calls=tuple(calls), start=start)
        for (part, was, is_now), (calls, start) in found.items()
    )


def change(
    part: str, was: str | None, now: str | None, *, calls: tuple[int, ...], start: int | None
) -> RequestChange:
    """One line that differs, or that only one of the two requests has. ``start`` is the byte
    of the request at which the line begins."""
    if was is None or now is None:
        line = was if now is None else now
        text = _excerpt(hidden(line or ""), 0)
        return RequestChange(
            calls=calls,
            part=part,
            change="removed" if now is None else "added",
            byte=start,
            was=text if now is None else "",
            now=text if was is None else "",
        )
    at = first_difference(was, now)
    before = len(was[:at].encode("utf-8", "surrogatepass"))
    shown_was, shown_now = shown(was, now)
    return RequestChange(
        calls=calls,
        part=part,
        change="changed",
        byte=None if start is None else start + before,
        fields=tuple(map(hidden, _fields(was, now))),
        was=shown_was,
        now=shown_now,
    )


def hidden(text: str) -> str:
    """``text`` as a person may read it: without the registered secrets and without anything
    shaped like one. What a replay prints goes into a CI log. A text is hidden before it is
    cut: the start of a secret, where a cut left it, looks like nothing."""
    return redact(text)


def shown(was: str, now: str) -> tuple[str, str]:
    """Two texts that differ, without their secrets, each cut to what is around the first
    difference."""
    was, now = hidden(was), hidden(now)
    if was == now:
        return "a text with a secret in it", "the same text, but for what is hidden"
    at = first_difference(was, now)
    return _excerpt(was, at), _excerpt(now, at)


def first_difference(was: str, now: str) -> int:
    """The index of the first character that is not the same in both."""
    same = (i for i, (a, b) in enumerate(zip(was, now, strict=False)) if a != b)
    return next(same, min(len(was), len(now)))


def _differences(
    old: Sequence[str], new: Sequence[str]
) -> Iterator[tuple[str, str | None, str | None, int | None]]:
    """The parts of one call that differ, in reading order: (part, was, now, where its line
    starts). Of the messages only the first that differs: what follows it follows from it."""
    was, now = _parts(old), _parts(new)
    in_messages = False
    for part in [*was, *(part for part in now if part not in was)]:
        old_line, start = was.get(part, (None, None))
        new_line, new_start = now.get(part, (None, None))
        message = part.startswith("message ")
        if old_line == new_line or (message and in_messages):
            continue
        in_messages = in_messages or message
        yield part, old_line, new_line, start if old_line is not None else new_start


def _parts(lines: Sequence[str]) -> dict[str, tuple[str, int | None]]:
    """The lines of one request by the part they are, each with the byte it starts at."""
    parts: dict[str, tuple[str, int | None]] = {}
    at = messages = 0
    for line in lines:
        value = json.loads(line)
        if _CALL in value:
            parts[CALL_SETTINGS] = (line, None)
            continue
        if value.get("role") == "system":
            name = "the system prompt"
        elif "role" in value:
            messages += 1
            name = f"message {messages} ({value['role']})"
        elif "settings" in value:
            name = "the reply settings"
        else:
            name = f"the tool {value['name']!r}"
        parts[name] = (line, at)
        at += len(line.encode("utf-8", "surrogatepass")) + 1
    return parts


def _fields(was: str, now: str) -> tuple[str, ...]:
    """The JSON fields of a line that differ, as dotted paths, the first few of them."""
    found = list(_paths(json.loads(was), json.loads(now), ""))
    if not found:  # the bytes differ and the values do not: a cache still misses
        return ("the same JSON, its keys in another order",)
    more = [f"and {len(found) - _SHOWN_FIELDS} more"] if len(found) > _SHOWN_FIELDS else []
    return (*found[:_SHOWN_FIELDS], *more)


def _paths(was: Any, now: Any, path: str) -> Iterator[str]:
    if isinstance(was, dict) and isinstance(now, dict):
        for key in dict.fromkeys([*was, *now]):
            here = f"{path}.{key}" if path else str(key)
            if key in was and key in now:
                yield from _paths(was[key], now[key], here)
            else:
                yield here
    elif isinstance(was, list) and isinstance(now, list):
        missing = object()
        for index, (a, b) in enumerate(zip_longest(was, now, fillvalue=missing)):
            yield from _paths(a, b, f"{path}[{index}]")
    elif type(was) is not type(now) or was != now:
        yield path


def _excerpt(line: str, at: int) -> str:
    start, end = max(0, at - _BEFORE), at + _AFTER
    return ("..." if start else "") + line[start:end] + ("..." if end < len(line) else "")


def _calls(calls: tuple[int, ...]) -> str:
    """Model calls by number: "model call 2", "model calls 1-3", "model calls 1, 3"."""
    if len(calls) == 1:
        return f"model call {calls[0]}"
    if calls == tuple(range(calls[0], calls[-1] + 1)):
        return f"model calls {calls[0]}-{calls[-1]}"
    return "model calls " + ", ".join(map(str, calls))
