"""What ``agent.run`` returns."""

from __future__ import annotations

from typing import Any

from .events import ContextCompacted, Event, ModelResponded, ToolFinished
from .types import Frozen, Message, StopReason, ToolCall, Usage


class RunResult(Frozen):
    """The outcome of a run, plus its whole log.

    ``stop_reason`` is None only in what ``Agent.get`` returns for a run that has neither
    stopped nor paused: it is running right now, or it was cut off by a crash and can be
    continued with ``arun``.
    ``finished`` is True once the log ends the run for good (``run_finished``); a run that
    is not finished can be continued with ``arun(run_id=...)``. Three stop reasons leave it
    open: the two pauses (``paused``), and ``provider_unavailable``, a provider that still
    failed after its own retries in a way that may pass. That one needs no person: call
    ``arun(run_id=...)`` again later, with backoff, and it calls the model again.
    ``stop_reason="refused"``: the model declined, or the provider's content filter stopped
    the reply; ``error`` says why when the provider did.
    ``output``: with ``Agent(output_type=...)``, the answer parsed into that type (None when
    the run did not end with an answer). An answer that does not match the type ends the
    run with ``error``, and ``answer`` keeps its text.
    ``usage`` is None when some model reply came without token counts, and ``cost_usd``
    when some call had no reported cost and no known price. ``cost_usd`` includes the
    reservation of every model call whose reply never reached the log (ADR 0007).
    ``prefix_breaks`` counts calls whose request did not start with the previous request
    byte for byte: each one forced the provider to recompute part of the prompt cache. The
    first call after a compaction is not counted: its prompt was shortened on purpose.
    ``messages`` is the whole conversation, also where the prompt held a summary instead
    (``compactions``). ``turns`` does not count the calls that wrote those summaries.
    ``pending_approvals``: the calls a paused run waits for a decision on (``approvals=``).
    ``unknown_outcomes``: calls that change the outside world, started, and have no result.
    With ``stop_reason="outcome_unknown"`` a person must say what each one did
    (``outcomes=``). With ``stop_reason=None`` they are running now, or a crash cut them
    off and the next ``arun`` decides: run an idempotent call again, or pause.
    """

    run_id: str
    stop_reason: StopReason | None
    finished: bool
    answer: str | None = None
    output: Any = None
    error: str | None = None
    turns: int
    usage: Usage | None
    cost_usd: float | None
    prefix_breaks: int
    pending_approvals: tuple[ToolCall, ...] = ()
    unknown_outcomes: tuple[ToolCall, ...] = ()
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
    def compactions(self) -> tuple[ContextCompacted, ...]:
        """The summaries that replaced turns in the prompt (``Agent(compaction=...)``)."""
        return tuple(e for e in self.events if isinstance(e, ContextCompacted))

    @property
    def paused(self) -> bool:
        """True when the run waits for a person: decisions (``approvals=``) or the outcome of
        a call that was cut off (``outcomes=``)."""
        return self.stop_reason in (StopReason.NEEDS_APPROVAL, StopReason.OUTCOME_UNKNOWN)
