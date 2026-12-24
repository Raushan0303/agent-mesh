"""The one interface every model provider implements."""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from ..types import ModelRequest, ModelResponse


@runtime_checkable
class Provider(Protocol):
    """Sends one request to a model and returns its reply.

    Contract:
    * Raise ``ProviderError`` for every failure the caller can do something about. Set
      ``retryable=True`` only if trying the same request again could succeed. The agent
      turns a ``ProviderError`` into ``stop_reason="error"``; anything else is a bug and
      propagates.
    * Keep the API key out of every error message. A server or an HTTP library may quote
      the key, and the agent writes the message to ``result.error`` and to the run's log.
    * Never mutate the request. Requests are rebuilt from the log and compared byte for byte
      to check the cache prefix.
    """

    async def complete(self, request: ModelRequest) -> ModelResponse: ...
