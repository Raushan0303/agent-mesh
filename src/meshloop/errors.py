"""Exceptions.

The rule: a failure the run can handle becomes a stop reason or a tool error message the
model can read, never an exception. Exceptions are for mistakes in how the SDK is used
(bad configuration, resuming a run with different settings) and for bugs.
"""

from __future__ import annotations


class MeshloopError(Exception):
    """Base class for every error raised by meshloop."""


class ConfigError(MeshloopError, ValueError):
    """The agent, a tool or a provider was set up wrongly. Raised before any model call."""


class ProviderError(MeshloopError):
    """A model call failed. ``retryable`` says whether trying again could help.

    ``lost_attempts`` counts the attempts of this call that sent the request and got no
    usable reply, so may have been billed (a timeout after sending, a dropped connection, a
    5xx from a gateway), the last attempt included. The agent charges each one at the
    call's reservation (ADR 0007). ``status`` is the HTTP status of the failed attempt,
    when it had one; the agent records None in the log for any value that is not a
    three-digit status.
    """

    def __init__(
        self,
        message: str,
        *,
        status: int | None = None,
        retryable: bool = False,
        lost_attempts: int = 0,
    ):
        super().__init__(message)
        if lost_attempts < 0:
            raise ValueError("lost_attempts cannot be negative")
        self.status = status
        self.retryable = retryable
        self.lost_attempts = lost_attempts


class LogError(MeshloopError):
    """The event log cannot be used as it is: a write conflict, a gap, an unknown version,
    a log no run could have written, or a file another writer changed. When the storage
    itself fails, the subclass ``StorageError`` is raised instead; retrying the same append
    is safe then."""


class StorageError(LogError):
    """The journal could not read or write its storage (a full disk, a permission, a lost
    network mount). The ``OSError`` (or ``sqlite3.Error``) is its ``__cause__``. The log
    itself may be fine: trying again once the storage works is safe. Every other
    ``LogError`` means the log cannot be used as it is."""


class RunBusyError(MeshloopError):
    """Another caller is driving this run right now, in this process or in another one that
    holds the run's lock or lease. Wait for it to finish, or read the run with
    ``Agent.get``."""


class FencedError(LogError):
    """The journal refused a write because the caller does not hold the run's lease.

    Either this caller's lease ran out and another caller took the run (with the next
    epoch), or another caller holds the run's lease and this caller has none. Nothing was
    written, and retrying fails the same way: stop driving the run. It goes on under its
    current holder, and ``load`` still reads it.
    """


class ReplayError(MeshloopError):
    """A run was resumed with an agent or input that does not match its log."""
