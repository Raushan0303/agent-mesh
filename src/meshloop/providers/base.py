"""The interface every model provider implements, and the optional ones: a stream, a count."""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Protocol, runtime_checkable

from ..types import ModelRequest, ModelResponse, StreamDelta


@runtime_checkable
class Provider(Protocol):
    """Sends one request to a model and returns its reply.

    Contract:
    * Raise ``ProviderError`` for every failure the caller can do something about. Set
      ``retryable=True`` only if trying the same request again could succeed (also when the
      provider itself must not try again, because the call may already be paid for), and
      ``lost_attempts`` to the attempts that sent the request and got no usable reply
      (they may have been billed). Set ``too_long=True`` when the server says the request does
      not fit the model's window: the agent then compacts, or stops with ``context_full``. The agent records a retryable failure as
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
      "length", "context_window", "content_filter" or "refusal" where the server has an
      equivalent; a declined reply also sets ``message.refusal``.
    * Send back each assistant message's ``provider_state`` exactly as stored when its
      ``dialect`` is one this provider writes, and ignore it otherwise. The agent may have
      renamed tool call ids (some servers reuse them) and cleaned text that UTF-8 cannot
      encode: the message's own fields win where they differ from the state.

    Optional attributes the agent reads when a provider has them:
    * ``reports_cost``: True or False when it is known whether each reply comes with a cost.
    * ``fallbacks``: the models the server may run after the one a call names, inside the
      same call (a list or tuple of names, or ``"default"`` when the server picks). The agent
      reserves money for each of them, so a provider that turns fallbacks on must say so. It
      is read once, when the Agent is made; a value of any other shape is not used, and an
      Agent with ``prices=`` warns about it.
    * ``max_retries``: how often it may send one call again by itself, after the first time. Each
      attempt may be billed, so an agent that shares a budget with others sets that many aside
      before each call. Without it, a call counts as one attempt there. It is read once, too.
    * ``cache_ttl``: how long the cache entries it writes live (``"5m"``, ``"1h"``), or None
      when it is told to cache nothing. A provider with one is expected to read back what it
      wrote, so the agent warns at the first call that reads nothing; without the attribute,
      only after a few in a row.
    * ``cache_minimum(model)``: the shortest prompt that model caches, in tokens, or None when
      it is not known. Asked once, when the Agent is made.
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


@runtime_checkable
class CountingProvider(Provider, Protocol):
    """A provider that can say how many tokens a request holds without running the model.

    The agent asks only when ``max_context_tokens`` is set and the bytes of the next request do
    not show that it fits. ``None``, or an exception, means "cannot say": the agent then goes by
    a careful estimate. The call must be free, and must not start the model."""

    async def count_tokens(self, request: ModelRequest) -> int | None: ...
