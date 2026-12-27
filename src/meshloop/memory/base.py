"""What memory is: the ``Memory`` protocol, the values it passes, and the checks every backend
shares.

A backend stores **episodes** (a piece of text that happened at a time, from a source) in
**groups** (one per user, tenant or project), and recalls **facts** (short statements with the
times they were true). A backend may turn one episode into many facts, as Graphiti does, or
recall each episode whole, as the in-memory reference does.

Every backend keeps these promises, and ``tests/sdk/test_memory.py`` checks them:

* A recall returns facts of the group it names and of no other group.
* ``remember`` with a ``key`` stores at most one episode per group and key. A repeat with the
  same text changes nothing and returns ``created=False``; a repeat with different text raises
  ``ValueError``. ``idempotent`` is True only for a backend that keeps this promise.
* Bad arguments raise ``TypeError`` or ``ValueError`` before anything is stored or searched.
* A failure of the store itself raises ``MemoryBackendError``, whose message names the
  operation and the error's type and never its text.

The agent integrations do not rely on the last promise: whatever a backend raises, they tell
the model and the logs only the operation and the error's type (``backend_failure``), so a
backend that lets its driver's errors through cannot leak a connection string either.
"""

from __future__ import annotations

import inspect
import math
import re
from collections.abc import Iterable, Sequence
from datetime import UTC, datetime
from typing import Protocol, runtime_checkable

from pydantic import Field, ValidationInfo, field_validator

from ..errors import ConfigError
from ..errors import MemoryBackendError as MemoryBackendError  # re-exported: it lives there
from ..types import Frozen

# The rule Graphiti enforces for group ids, so a group that works on the reference backend
# also works on Graphiti (where FalkorDB even turns it into a graph name).
_GROUP = re.compile(r"[A-Za-z0-9_-]+")
RUN_SOURCE_PREFIX = "meshloop:run/"
# One fact, as the model reads it: what memory_add accepts, and what a reader shows of a fact
# before it cuts it (" [cut]"). One number, so nothing a tool accepts comes back cut.
MAX_FACT_CHARS = 1_000
# The longest query memory is searched with. An embedding model has an input limit, and a
# question that long is a document, not a query.
MAX_QUERY_CHARS = 1_000


class Fact(Frozen):
    """One thing memory knows, as ``recall`` returns it.

    ``group`` is the group the fact belongs to; the agent integrations drop any fact whose
    group is not the one they asked for, so a backend bug cannot leak one tenant's facts into
    another tenant's prompt. ``valid_at`` and ``invalid_at`` are when the fact became true and
    stopped being true, as far as memory knows (None: unknown, or still true); a time must be
    timezone-aware and is kept in UTC. ``episode_ids`` name the episodes the fact came from.
    ``score`` is the backend's relevance score: it orders the facts of one recall and means
    nothing across recalls or backends. A backend escapes text that UTF-8 cannot encode before
    it makes a fact, as both built-in backends do: validation refuses a lone surrogate in
    ``text``.
    """

    id: str = Field(min_length=1)
    group: str
    text: str = Field(min_length=1)
    valid_at: datetime | None = None
    invalid_at: datetime | None = None
    episode_ids: tuple[str, ...] = ()
    score: float | None = Field(default=None, allow_inf_nan=False)

    @field_validator("valid_at", "invalid_at")
    @classmethod
    def _in_utc(cls, value: datetime | None, info: ValidationInfo) -> datetime | None:
        return None if value is None else check_at(value, info.field_name or "time")


class Episode(Frozen):
    """An episode that ``remember`` stored, or found already stored under the same key.

    ``created`` is False when an earlier call with the same key had already remembered this
    episode, so this call changed nothing. ``at`` must be timezone-aware and is kept in UTC.

    ``cost_usd`` is what storing it cost in calls to models, for a backend that makes any: the
    ``memory_add`` tool counts it in the run's cost and budget. None: it made calls and cannot
    say what they cost, so a run with a budget cannot go on. A backend must tell each amount to one
    caller only, so a repeat of a key that made no calls says 0.
    """

    id: str = Field(min_length=1)
    group: str
    source: str
    at: datetime
    created: bool
    cost_usd: float | None = Field(default=0.0, ge=0, allow_inf_nan=False)

    @field_validator("at")
    @classmethod
    def _in_utc(cls, value: datetime) -> datetime:
        return check_at(value, "at")


@runtime_checkable
class Memory(Protocol):
    """Long-term memory, split into groups. See the module docstring for the promises."""

    @property
    def idempotent(self) -> bool:
        """True when ``remember`` drops a repeat of the same key in the same group."""
        ...

    async def remember(
        self, episode: str, *, group: str, at: datetime, source: str, key: str | None = None
    ) -> Episode:
        """Store ``episode``, which happened at ``at`` (timezone-aware), in ``group``.

        ``source`` says where it came from (for meshloop runs, ``run_source(run_id)``).
        ``key``: an earlier episode stored under the same key in the same group makes this
        call a no-op that returns that episode with ``created=False``.
        """
        ...

    async def recall(self, query: str, *, group: str, limit: int = 5) -> Sequence[Fact]:
        """At most ``limit`` facts of ``group`` that match ``query``: those still true first,
        then those that ended (``current_first``), each part most relevant first."""
        ...


def current_first(facts: Iterable[Fact], now: datetime) -> list[Fact]:
    """The facts still true at ``now``, then those whose ``invalid_at`` has passed, each part in
    the order given. A search ranks by the words, and a fact that was corrected has nearly the
    same words as the one that replaced it, so without this an old address can take the slot of
    the current one (CTX-6). The old ones are kept, dated, for questions about the past."""
    return sorted(facts, key=lambda fact: has_ended(fact, now))  # a stable sort


def has_ended(fact: Fact, now: datetime) -> bool:
    """Whether memory knows that the fact stopped being true before ``now``."""
    return fact.invalid_at is not None and fact.invalid_at <= now


def run_source(run_id: str) -> str:
    """The ``source`` of an episode a meshloop run wrote: ``"meshloop:run/<run_id>"``."""
    return RUN_SOURCE_PREFIX + run_id


def check_memory(memory: object) -> Memory:
    """``memory`` if it implements ``Memory``: an ``idempotent`` flag and async ``remember``
    and ``recall`` methods. Otherwise a ConfigError now, rather than a failure at every call.

    A method counts as async when it is a coroutine function, or wraps one through
    ``functools.wraps`` (as a tracing decorator does), or is an object whose ``__call__`` is.
    """
    if not isinstance(memory, Memory):
        raise ConfigError(
            f"memory must implement the Memory protocol (remember, recall, idempotent); "
            f"got {type(memory).__name__}"
        )
    for name in ("remember", "recall"):
        if not _is_async(getattr(memory, name, None)):
            raise ConfigError(
                f"memory.{name} must be an async method (async def), so that it can be awaited "
                f"and cut off by a deadline; {type(memory).__name__}.{name} is not"
            )
    return memory


def _is_async(method: object) -> bool:
    if not callable(method):
        return False
    try:
        inner = inspect.unwrap(method)
    except ValueError:  # a __wrapped__ chain that loops back on itself
        inner = method
    # A callable object counts by its __call__, which callable() has just shown it has.
    return any(
        inspect.iscoroutinefunction(candidate)
        for candidate in (method, inner, type(method).__call__)
    )


def backend_failure(operation: str, error: BaseException) -> str:
    """What the model and the logs may read about a backend's failure: a MemoryBackendError's
    own message, which is written to name the step and the error's type only, or else the
    operation and the error's type. Never the error's text, which can quote a connection
    string or a key."""
    if isinstance(error, MemoryBackendError):
        try:
            return str(error)
        except Exception:  # a subclass whose __str__ fails says as much as its type
            pass
    return f"The memory backend could not {operation} ({type(error).__name__})"


def check_seconds(name: str, value: object) -> float:
    """``value`` as a number of seconds that a deadline can use: finite and positive."""
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ConfigError(f"{name} must be a number of seconds, got {value!r}")
    if not (math.isfinite(value) and value > 0):
        raise ConfigError(f"{name} must be a positive, finite number of seconds")
    return float(value)


def check_group(group: object) -> str:
    """``group`` if it is a valid group id: ASCII letters, digits, ``-`` and ``_`` only."""
    if not isinstance(group, str):
        raise TypeError(f"group must be a string, not {type(group).__name__}")
    if not _GROUP.fullmatch(group):
        raise ValueError(
            f"group {group!r} is not a valid group id: use ASCII letters, digits, '-' and '_' "
            "only (the rule Graphiti enforces, so every backend accepts the same ids)"
        )
    return group


def check_text(value: object, name: str) -> str:
    """``value`` if it is a string with something other than whitespace in it."""
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a string, not {type(value).__name__}")
    if not value.strip():
        raise ValueError(f"{name} must not be empty")
    return value


def check_query(query: object) -> str:
    """``query`` if it is a string. A blank query is allowed: it finds nothing."""
    if not isinstance(query, str):
        raise TypeError(f"query must be a string, not {type(query).__name__}")
    return query


def check_key(key: object) -> str | None:
    """``key`` if it is None or a non-empty string."""
    return None if key is None else check_text(key, "key")


def check_at(at: object, name: str = "at") -> datetime:
    """``at`` as the same instant in UTC. A naive datetime is refused: it could mean any
    timezone, and memory compares times across processes and machines."""
    if not isinstance(at, datetime):
        raise TypeError(f"{name} must be a datetime, not {type(at).__name__}")
    if at.utcoffset() is None:
        raise ValueError(
            f"{name} must be timezone-aware, got {at!r}. Use datetime.now(UTC) or attach a tzinfo."
        )
    try:
        return at.astimezone(UTC)
    except OverflowError:
        raise ValueError(f"{name} is outside the range of dates UTC can hold: {at!r}") from None


def check_limit(limit: object) -> int:
    """``limit`` if it is a whole number of at least 1. ``True`` is not a number here."""
    if type(limit) is not int:
        raise TypeError(f"limit must be an int, not {type(limit).__name__}")
    if limit < 1:
        raise ValueError(f"limit must be at least 1, got {limit}")
    return limit


def finite_or_none(value: object) -> float | None:
    """A score from outside as a finite float, or None. Booleans and NaN are not scores."""
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    try:
        number = float(value)
    except OverflowError:  # an int too large for a float
        return None
    return number if math.isfinite(number) else None
