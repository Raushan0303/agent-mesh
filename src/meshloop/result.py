"""What ``agent.run`` returns."""

from __future__ import annotations

from .events import Event, ModelResponded, ToolFinished
from .types import Frozen, Message, StopReason, ToolCall, Usage


class RunResult(Frozen):
    """The outcome of a run, plus its whole log.

    ``cost_usd`` is None when some model call had no reported cost and no known price.
    ``prefix_breaks`` counts calls whose request did not start with the previous request
    byte for byte: each one forced the provider to recompute part of the prompt cache.
    """

    run_id: str
    stop_reason: StopReason
    answer: str | None = None
    error: str | None = None
    turns: int
    usage: Usage
    cost_usd: float | None
    prefix_breaks: int
    pending_approvals: tuple[ToolCall, ...] = ()
    messages: tuple[Message, ...]
    events: tuple[Event, ...]

    @property
    def ok(self) -> bool:
        return self.stop_reason is StopReason.ANSWER

    @property
    def steps(self) -> tuple[ModelResponded | ToolFinished, ...]:
        """The model replies and tool results, in the order they were recorded."""
        return tuple(e for e in self.events if isinstance(e, ModelResponded | ToolFinished))

    @property
    def paused(self) -> bool:
        """True when the run waits for approvals and can be continued with ``approvals=``."""
        return self.stop_reason is StopReason.NEEDS_APPROVAL
