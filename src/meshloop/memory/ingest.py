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
* **Read-only on the run.** It reads the run with ``Agent.aget``: no lease, and nothing is
  written to the log, so it is safe while other callers read or drive the run.
* **The agent's own reading.** ``Agent.aget`` decides what the log says, so a log the agent
  refuses (another schema version, records out of order, the log of another run, open or
  finished) is refused here too, with the same ``LogError``, from any journal. A check the
  agent makes later applies here with no change to this module: nothing is copied.
* **Only answers.** A run that did not end with ``answer`` has no outcome to learn from, and
  nothing is stored: one that paused, failed, was refused, was cut off by the token limit, or
  is still going (an outage leaves a run open: ``provider_unavailable`` is not final).
* **No feedback loop.** The memory block a run started with is left out, so facts that were
  recalled are not stored again as if the run had learned them.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime

from ..agent import Agent
from ..events import RunStarted
from ..types import StopReason
from .base import Episode, Memory, check_group, check_memory, run_source
from .context import split_input

# The start of the question that an episode keeps. With "user: ", " [cut]" and
# "\nassistant: " around it, it leaves about half of MAX_FACT_CHARS for the answer.
QUESTION_CHARS = 500


async def remember_run(memory: Memory, agent: Agent, run_id: str, *, group: str) -> Episode | None:
    """Store the outcome of a finished run as one episode of ``group``.

    Returns the episode, or None when the run does not exist or did not end with an answer.
    Raises ``ConfigError`` for a ``memory`` that is not a Memory, ``LogError`` for a log the
    agent refuses (``Agent.aget`` raises it), whatever the journal raises on either of its two
    reads of the log (``StorageError`` when its storage fails; nothing is stored then), and
    whatever ``remember`` raises (``MemoryBackendError`` when the store fails).
    """
    check_memory(memory)
    group = check_group(group)
    # Every check of the log is the agent's, made before anything here looks at the run: a
    # copy of them would miss the next one the agent adds, and an open log of another run
    # must be refused, not skipped as "not finished".
    result = await agent.aget(run_id)
    if result is None or not result.finished:
        return None
    if result.stop_reason is not StopReason.ANSWER or not result.answer:
        return None
    started = result.events[0]
    assert isinstance(started, RunStarted)  # the fold refuses a log that starts otherwise
    question = split_input(started.input)[1]
    if len(question) > QUESTION_CHARS:
        question = question[:QUESTION_CHARS].rstrip() + " [cut]"
    key = json.dumps(["meshloop/run-outcome/v1", run_id, started.nonce], separators=(",", ":"))
    # Only the records carry times, so the log is read once more. A finished log never grows,
    # so this is the log aget read; if a journal hands back another one after all (even an
    # empty one: the lengths are compared first), its time is not this run's and is not used.
    # A read that fails raises before anything is stored: a time made up now would stay, as a
    # repeat of the key changes nothing.
    records = await agent.journal.load(run_id)
    same = len(records) == len(result.events) and records[-1].event == result.events[-1]
    return await memory.remember(
        f"user: {question}\nassistant: {result.answer}",
        group=group,
        at=_finished_at(records[-1].at if same else None),
        source=run_source(run_id),
        key=key,
    )


def _finished_at(stamp: float | None) -> datetime:
    """When the run finished, from its last record's Unix time. That time is only a note for
    people reading the log, so a missing or impossible one (or None: the second read was not
    the same log) falls back to now."""
    if stamp is not None:
        try:
            return datetime.fromtimestamp(stamp, UTC)
        except (OverflowError, OSError, ValueError):  # NaN, infinity, or out of range
            pass
    return datetime.now(UTC)
