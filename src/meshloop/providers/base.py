"""The interface every model provider implements, and the optional streaming one."""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Protocol, runtime_checkable

from ..types import ModelRequest, ModelResponse, StreamDelta


@runtime_checkable
class Provider(Protocol):
    """Sends one request to a model and returns its reply.

    Contract:
    * Raise ``ProviderError`` for every failure the caller can do something about. Set
      ``retryable=True`` only if trying the same request again could succeed, and
      ``lost_attempts`` to the attempts that sent the request and got no usable reply
      (they may have been billed). The agent records a retryable failure as
      ``model_failed`` and leaves the run open (``stop_reason="provider_unavailable"``: no
      person is asked, and a later ``arun`` calls the model again); any other one ends the
      run with ``stop_reason="error"``. Anything that is not a ``ProviderError`` is a bug
      and propagates.
    * Keep the API key out of every error message. A server or an HTTP library may quote
      the key, and the agent writes the message to ``result.error`` and to the run's log.
    * Never mutate the request. Requests are rebuilt from the log and compared byte for byte
      to check the cache prefix.
    * Report what the server reported, and nothing it did not: ``usage=None`` when the reply
      has no token counts (never zeros), ``model`` as the model that actually answered,
      ``lost_attempts`` as above. Normalise ``finish_reason`` to "stop", "tool_calls",
      "length", "content_filter" or "refusal" where the server has an equivalent; a
      declined reply also sets ``message.refusal``.
    * Send back each assistant message's ``provider_state`` exactly as stored when its
      ``dialect`` is one this provider writes, and ignore it otherwise. The agent may have
      renamed tool call ids (some servers reuse them) and cleaned text that UTF-8 cannot
      encode: the message's own fields win where they differ from the state.
    """

    async def complete(self, request: ModelRequest) -> ModelResponse: ...


@runtime_checkable
class StreamingProvider(Provider, Protocol):
    """A provider that can also show a reply while it is being written.

    ``stream`` yields zero or more ``StreamDelta`` pieces, then exactly one
    ``ModelResponse``, the same one ``complete`` would return, as its last item. Deltas are
    for display only: the agent passes them to ``Agent(on_delta=...)`` and never stores
    them; the log keeps only the final response.

    Failures follow ``complete``'s contract. Retry only before the first delta is yielded:
    after that, a retry would show the reader the start of the reply twice, so the failure
    is raised (as ``ProviderError``). The agent closes the iterator (``aclose``) when it
    stops early, so an implementation must release its connection on ``GeneratorExit``.
    """

    def stream(self, request: ModelRequest) -> AsyncIterator[StreamDelta | ModelResponse]: ...
