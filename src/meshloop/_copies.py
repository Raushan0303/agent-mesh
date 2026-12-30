"""Which calls of one reply are copies of each other: the same tool, asked to do the same.

A model can write one call in many ways: ``10`` or ``10.0``, a default spelled out or left
out, keys in another order. So two calls are copies when either holds (N7):

* they are written the same, key order and spacing aside. The same text asks for the same
  thing even when it never parses to equal values: a default factory makes a new id each
  time, and an ``Iterable`` parses to a new iterator;
* their arguments mean the same once the tool has parsed and validated them.

It matters for tools that change the outside world: a copy of an idempotent call runs under
the first copy's key, and a copy of any other waits for a person.

Matching two calls that are written differently must not go too far: a receiver drops a call
whose key it has seen, so a real second action would be lost. So only values known to be
equal match. A pydantic model tells its tool which fields were sent (``model_fields_set``),
so inside one a field left out and the same field sent with its default are two calls: to a
tool that updates only what it was sent, a missing note and a null one are different orders.
"""

from __future__ import annotations

import dataclasses
from collections import Counter
from collections.abc import Hashable, Iterable

from pydantic import BaseModel

from .state import call_signature
from .tools import Tool, Toolbox
from .types import ToolCall


def first_copies(calls: Iterable[ToolCall], toolbox: Toolbox) -> dict[str, ToolCall]:
    """For each call of one reply to a tool that changes the outside world, by call id: the
    first call of the reply that asks for the same thing (itself, when it is the first)."""
    calls = tuple(calls)
    asked = Counter(call.name for call in calls)
    seen: dict[Hashable, ToolCall] = {}
    firsts: dict[str, ToolCall] = {}
    for call in calls:
        tool = toolbox.get(call.name)
        if tool is None or not tool.side_effect:
            continue
        # A tool asked for once has no copies, so its arguments need no parsing here.
        looks = _looks(tool, call) if asked[call.name] > 1 else ()
        first = next((seen[look] for look in looks if look in seen), call)
        firsts[call.id] = first
        for look in looks:
            seen.setdefault(look, first)
    return firsts


def _looks(tool: Tool, call: ToolCall) -> tuple[Hashable, ...]:
    """What a copy of ``call`` can be known by: the call as it is written, and what its
    arguments mean once parsed. A copy shares at least one of them."""
    written = ("as written", call_signature(call))
    try:
        meaning = ("validated", call.name, _comparable(tool.parse(call.arguments)))
        hash(meaning)
    except Exception:
        # Arguments the tool refuses, a value that cannot be hashed, a validator with a bug:
        # running the call will say what is wrong. Copies are still copies as written.
        return (written,)
    return (written, meaning)


def _comparable(value: object) -> Hashable:
    """``value`` as something hashable that keeps every difference that counts. Python's own
    equality is too loose for JSON (``True == 1``) and a dump of the value too lossy (every
    ``SecretStr`` dumps as ``"**********"``), so containers are walked and types compared."""
    if type(value) in (int, float):  # one JSON number, however it is written: 10, 10.0, 1e1
        return ("number", value)
    if isinstance(value, BaseModel):
        # Iterating a model gives its fields and its extra ones, defaults included; which of
        # them were sent is known only to model_fields_set.
        sent = frozenset(value.model_fields_set)
        private = value.__pydantic_private__
        return (type(value), sent, _comparable(dict(value)), _comparable(private))
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        fields = {f.name: getattr(value, f.name) for f in dataclasses.fields(value)}
        return (type(value), _comparable(fields))
    if isinstance(value, dict):
        return ("dict", frozenset((_comparable(k), _comparable(v)) for k, v in value.items()))
    if isinstance(value, list | tuple):
        return (type(value), tuple(_comparable(item) for item in value))
    if isinstance(value, set | frozenset):
        return ("set", frozenset(_comparable(item) for item in value))
    return (type(value), value)
