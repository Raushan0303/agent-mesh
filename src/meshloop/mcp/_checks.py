"""Checks for the number settings of every MCP class.

Python counts ``True`` as the integer 1, so a plain ``isinstance(value, int | float)`` takes
``request_timeout_s=True`` as one second. These checks refuse booleans, so a slip like that is
a ``ConfigError`` when the object is made, not a surprise later. So is an int too large for a
float (``10**400``), on which ``math.isfinite`` would raise ``OverflowError`` instead.
"""

from __future__ import annotations

import math
from typing import Any


def is_seconds(value: Any, *, zero_ok: bool = False) -> bool:
    """A finite number of seconds: positive, or 0 and more with ``zero_ok``. An int too large
    for a float is none, as for ``Tool.__init__``'s ``timeout_s``."""
    if isinstance(value, bool) or not isinstance(value, int | float):
        return False
    try:
        seconds = float(value)
    except OverflowError:  # 10**400: no float, and so no wait, is that long
        return False
    if not math.isfinite(seconds):
        return False
    return seconds >= 0 if zero_ok else seconds > 0


def is_whole(value: Any, minimum: int) -> bool:
    """An integer (not a bool) of at least ``minimum``."""
    return isinstance(value, int) and not isinstance(value, bool) and value >= minimum


def shown(value: Any) -> str:
    """``repr(value)``, for the message of a ``ConfigError``. Python refuses to write out an
    int of more than 4,300 digits (``ValueError``), and the check must still raise its
    ``ConfigError``."""
    try:
        return repr(value)
    except ValueError:
        return f"a value too long to show (type {type(value).__name__})"
