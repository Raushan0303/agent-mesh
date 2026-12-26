"""Server-Sent Events, read from bytes as they arrive, with a size bound.

The parsing rules are the HTML standard's "event stream interpretation": a line ends in CRLF,
LF or CR; a line that starts with ``:`` is a comment (a keep-alive); ``data`` lines are joined
with LF; ``id`` sets the last event id, unless it holds a NUL; ``retry`` sets the reconnection
time in milliseconds; a blank line dispatches the event. An event cut off by the end of the
stream is never dispatched.

Two rules differ, on purpose. An event whose data is empty is not passed on (a browser would
pass on ``data:`` alone): no JSON-RPC message is empty, and servers send such an event only
to set an id before a stream may break. Its id still counts. And no line and no event may
grow past ``max_bytes``, so a server cannot make the client buffer without end. Going past
it raises ``TooLarge``.
"""

from __future__ import annotations

from dataclasses import dataclass

_BOM = b"\xef\xbb\xbf"
_MAX_RETRY_DIGITS = 9


class TooLarge(Exception):
    """A line or an event is larger than the parser's ``max_bytes``."""


@dataclass(frozen=True, slots=True)
class Event:
    type: str  # "message" unless the server named another type
    data: str
    id: str | None  # the stream's last event id once this event arrived


class Parser:
    """Turns chunks of an event stream into events. One parser reads one stream; ``reset``
    starts the next connection of the same stream (a resume keeps the last event id)."""

    def __init__(self, max_bytes: int) -> None:
        self._max = max_bytes
        self.last_id: str | None = None
        self.retry_ms: int | None = None
        self.reset()

    def reset(self) -> None:
        """Forget a half-read event; keep the last event id and the retry time."""
        self._buffer = bytearray()
        self._start = True
        self._skip_lf = False  # the last chunk ended in CR: an LF that starts the next is its pair
        self._data: list[str] = []
        self._size = 0
        self._type = ""
        self._id = self.last_id

    def feed(self, chunk: bytes) -> list[Event]:
        """The events completed by ``chunk``, in order."""
        buffer = self._buffer
        buffer += chunk
        if self._skip_lf and buffer:
            if buffer[0] == 0x0A:
                del buffer[0]
            self._skip_lf = False
        if self._start:
            if len(buffer) < len(_BOM) and _BOM.startswith(bytes(buffer)):
                return []  # maybe the start of a byte order mark: wait for more
            if buffer.startswith(_BOM):
                del buffer[: len(_BOM)]
            self._start = False
        events: list[Event] = []
        start = 0
        while True:
            cr, lf = buffer.find(b"\r", start), buffer.find(b"\n", start)
            if cr == -1 and lf == -1:
                break
            if cr != -1 and (lf == -1 or cr < lf):
                end = cr
                if cr + 1 < len(buffer):
                    start_next = cr + 2 if buffer[cr + 1] == 0x0A else cr + 1
                else:  # a CR at the very end: its LF, if any, comes with the next chunk
                    start_next, self._skip_lf = cr + 1, True
            else:
                end, start_next = lf, lf + 1
            self._line(bytes(buffer[start:end]), events)
            start = start_next
        del buffer[:start]
        if len(buffer) > self._max:
            raise TooLarge(f"an event stream line is longer than {self._max} bytes")
        return events

    def _line(self, raw: bytes, events: list[Event]) -> None:
        if not raw:
            self._dispatch(events)
            return
        line = raw.decode("utf-8", "replace")
        if line.startswith(":"):
            return
        field, colon, value = line.partition(":")
        if colon and value.startswith(" "):
            value = value[1:]
        if field == "data":
            self._size += len(raw) + 1
            if self._size > self._max:
                raise TooLarge(f"an event is larger than {self._max} bytes")
            self._data.append(value)
        elif field == "event":
            self._type = value
        elif field == "id":
            if "\0" not in value:
                self._id = value
        elif (
            field == "retry"
            and value.isascii()
            and value.isdigit()
            and len(value) <= _MAX_RETRY_DIGITS
        ):
            self.retry_ms = int(value)

    def _dispatch(self, events: list[Event]) -> None:
        self.last_id = self._id
        data = "\n".join(self._data)  # empty: a priming event, which only sets the id
        if data:
            events.append(Event(type=self._type or "message", data=data, id=self._id))
        self._data, self._size, self._type = [], 0, ""
