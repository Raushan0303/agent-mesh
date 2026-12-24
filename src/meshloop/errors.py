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
    """A model call failed. ``retryable`` says whether trying again could help."""

    def __init__(self, message: str, *, status: int | None = None, retryable: bool = False):
        super().__init__(message)
        self.status = status
        self.retryable = retryable


class LogError(MeshloopError):
    """The event log cannot be used as it is: a write conflict, a gap, an unknown version,
    a log no run could have written, or a file another writer changed. Also raised when a
    write fails; the ``OSError`` is its ``__cause__``, and retrying the same append is safe."""


class RunBusyError(MeshloopError):
    """Another caller is driving this run right now, in this process or in another one that
    holds the run's lock. Wait for it to finish, or read the run with ``Agent.get``."""


class ReplayError(MeshloopError):
    """A run was resumed with an agent or input that does not match its log."""
