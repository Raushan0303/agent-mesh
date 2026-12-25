"""Writing what a run learned back to memory, after it finished.

    result = await context.arun(agent, question, group="acme", run_id="r-1")
    await remember_run(memory, agent, "r-1", group="acme")

``remember_run`` reads the run's log and stores one episode:

    user: <the question, without the memory block the run started with>
    assistant: <the final answer>

A question longer than ``QUESTION_CHARS`` is cut to its start and marked ``[cut]``: a pasted
document is not what the run learned, it would make every extraction of the episode costly,
and the answer must start within what a reader shows of one fact (``MAX_FACT_CHARS``).

Guarantees:

* **Provenance.** The episode's source is ``run_source(run_id)`` (``"meshloop:run/<id>"``),
  and its time is when the run finished, as the log recorded it.
* **Idempotent.** The key is the run id plus the run's own random nonce, so ingesting a run
  twice (a retry, or a backfill over old logs) stores it once on an idempotent backend, and a
  new run that reuses an old run id is still a new episode.
* **Read-only on the run.** It loads the log without the run's lease and writes nothing to
  it, so it is safe while other callers read or drive other runs.
* **Only answers.** A run that paused, failed or is still going has no outcome to learn
  from, and nothing is stored.
* **No feedback loop.** The memory block a run started with is left out, so facts that were
  recalled are not stored again as if the run had learned them.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime

from ..agent import Agent
from ..errors import LogError
from ..state import RunState
from ..types import StopReason
from .base import Episode, Memory, check_group, check_memory, run_source
from .context import split_input

# The start of the question that an episode keeps. With "user: ", " [cut]" and
# "\nassistant: " around it, it leaves about half of MAX_FACT_CHARS for the answer.
QUESTION_CHARS = 500


async def remember_run(memory: Memory, agent: Agent, run_id: str, *, group: str) -> Episode | None:
    """Store the outcome of a finished run as one episode of ``group``.

    Returns the episode, or None when the run does not exist or did not end with an answer.
    Raises ``ConfigError`` for a ``memory`` that is not a Memory, ``LogError`` for a log that
    no run could have written, and whatever ``remember`` raises (``MemoryBackendError`` when
    the store fails).
    """
    check_memory(memory)
    group = check_group(group)
    records = await agent.journal.load(run_id)
    if not records:
        return None
    for index, record in enumerate(records):
        if record.seq != index:
            raise LogError(f"run {run_id!r}: record {index} has seq {record.seq}")
    state = RunState.from_events([record.event for record in records])
    started, finished = state.started, state.finished
    if started is None or finished is None:
        return None
    if started.run_id != run_id:
        raise LogError(f"the log opened for run {run_id!r} belongs to run {started.run_id!r}")
    if finished.stop_reason is not StopReason.ANSWER or not finished.answer:
        return None
    question = split_input(started.input)[1]
    if len(question) > QUESTION_CHARS:
        question = question[:QUESTION_CHARS].rstrip() + " [cut]"
    key = json.dumps(["meshloop/run-outcome/v1", run_id, started.nonce], separators=(",", ":"))
    return await memory.remember(
        f"user: {question}\nassistant: {finished.answer}",
        group=group,
        at=_finished_at(records[-1].at),
        source=run_source(run_id),
        key=key,
    )


def _finished_at(stamp: float | None) -> datetime:
    """When the run finished, from its last record's Unix time. That time is only a note for
    people reading the log, so a missing or impossible one falls back to now."""
    if stamp is not None:
        try:
            return datetime.fromtimestamp(stamp, UTC)
        except (OverflowError, OSError, ValueError):  # NaN, infinity, or out of range
            pass
    return datetime.now(UTC)
