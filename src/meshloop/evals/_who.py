"""Which model ran, on which settings, and when: for the agent and for each judge (E6).

A pass rate means little without them. "92% in March" and "88% in June" are two measurements of
two things when the model's name moved to a new snapshot in between, or the judge's did. So a
report records, for the agent and for each judge, the model that was asked for, every model that
answered (as the provider names itself), a digest of the settings, and the time of the first and
the last reply. They are read from the runs' logs, so a trial that was read back from a store
says when it really ran, not when the report was made.

``Report.compare`` shows both sides, and says when a judge is not the one that graded the
baseline any more. That is a warning and not a failure: a provider moves a name without asking.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from datetime import UTC, datetime
from typing import Annotated, Literal

from pydantic import AfterValidator

from ..agent import _same_model
from ..events import ModelResponded, Record, RunStarted
from ..types import Frozen, clean_text

Text = Annotated[str, AfterValidator(clean_text)]
AGENT = "agent"
_SHOWN = 3  # models or settings named in one line


class ModelUsed(Frozen):
    """One part's model over some runs. ``name`` is "agent", or the judge's name, or
    "agent/helper" for the agent behind the agent's tool ``helper``."""

    role: Literal["agent", "judge"]
    name: Text
    model: Text  # as it was asked for: the agent's own name for it
    settings: str  # a digest: runner.agent_key, or the judge's key among the suite's graders
    answered_by: tuple[Text, ...] = ()  # every name the replies came under, sorted
    first_at: float | None = None  # the first reply, in seconds since 1970; None: not recorded
    last_at: float | None = None

    def text(self) -> str:
        """ "judge tone: m, answered by m-2026-01-01, settings 0f3c..., on 2026-12-27"."""
        part = f"judge {self.name}" if self.role == "judge" and self.name != "judge" else self.name
        others = [name for name in self.answered_by if name != self.model]
        answered = f", answered by {_some(others)}" if others else ""
        return f"{part}: {self.model}{answered}, settings {self.settings}{_days(self)}"


def used(
    records: Sequence[Record], *, role: Literal["agent", "judge"], name: str, settings: str | None
) -> ModelUsed | None:
    """What one run's log says. None for a run that never started. ``settings``: None for an
    agent that nobody has the settings of, since a tool made it. Its fingerprint stands in."""
    started = records[0].event if records else None
    if not isinstance(started, RunStarted):
        return None
    replies = [record for record in records if isinstance(record.event, ModelResponded)]
    names = {r.event.model for r in replies if isinstance(r.event, ModelResponded)}
    times = [record.at for record in replies if record.at is not None]
    return ModelUsed(
        role=role,
        name=name,
        model=started.model,
        settings=started.fingerprint if settings is None else settings,
        answered_by=tuple(sorted(name for name in names if name)),
        first_at=min(times, default=None),
        last_at=max(times, default=None),
    )


def merged(models: Iterable[ModelUsed | None]) -> tuple[ModelUsed, ...]:
    """The same part on the same model and settings, over all its runs, as one: the agent first."""
    found: dict[tuple[str, str, str, str], ModelUsed] = {}
    for new in models:
        if new is None:
            continue
        key = (new.role, new.name, new.model, new.settings)
        old = found.get(key)
        if old is None:
            found[key] = new
            continue
        first = [at for at in (old.first_at, new.first_at) if at is not None]
        last = [at for at in (old.last_at, new.last_at) if at is not None]
        found[key] = new.model_copy(
            update={
                "answered_by": tuple(sorted({*old.answered_by, *new.answered_by})),
                "first_at": min(first, default=None),
                "last_at": max(last, default=None),
            }
        )
    return tuple(found[key] for key in sorted(found))


def lines(models: Sequence[ModelUsed]) -> list[str]:
    """One line for each part and model. Settings that differ by case are counted, not listed."""
    by_model: dict[tuple[str, str, str], list[ModelUsed]] = {}
    for each in models:
        by_model.setdefault((each.role, each.name, each.model), []).append(each)
    shown = []
    for same in by_model.values():
        whole = merged(each.model_copy(update={"settings": ""}) for each in same)[0]
        settings = _some([each.settings for each in same])
        shown.append(whole.model_copy(update={"settings": settings}).text())
    return shown


def warnings(now: Sequence[ModelUsed], baseline: Sequence[ModelUsed] | None = None) -> list[str]:
    """What makes a judge's verdicts hard to compare, or to trust."""
    found = [
        f"judge {judge.name!r} runs on the model it judges ({judge.model}): a model tends to like its own "
        "answers, so measure it against people (python -m meshloop.evals calibrate), or use "
        "another"
        for judge in _judges(now)
        if any(_alike(judge, agent) for agent in now if agent.role == "agent")
    ]
    before = {judge.name: judge for judge in _judges(baseline or ())}
    for judge in _judges(now):
        old = before.get(judge.name)
        if old is None or not (old.answered_by and judge.answered_by):
            continue
        if old.answered_by != judge.answered_by:
            found.append(
                f"judge {judge.name!r} was answered by {_some(old.answered_by)} in the baseline and is "
                f"answered by {_some(judge.answered_by)} now: a pass rate can move with the judge, so "
                "run the baseline again with this one before you trust a change"
            )
    return list(dict.fromkeys(found))


def _judges(models: Sequence[ModelUsed]) -> list[ModelUsed]:
    """Each judge once, over all its settings and models."""
    alone = (m.model_copy(update={"settings": ""}) for m in models if m.role == "judge")
    return list(merged(alone))


def _alike(judge: ModelUsed, agent: ModelUsed) -> bool:
    names = [(a, b) for a in _names(judge) for b in _names(agent)]
    return any(_same_model(a, b) for a, b in names)


def _names(used: ModelUsed) -> tuple[str, ...]:
    """The models that answered, or the one that was asked for when no reply named itself."""
    return used.answered_by or (used.model,)


def _some(names: Sequence[str]) -> str:
    more = f" and {len(names) - _SHOWN} more" if len(names) > _SHOWN else ""
    return ", ".join(names[:_SHOWN]) + more


def _days(used: ModelUsed) -> str:
    if used.first_at is None or used.last_at is None:
        return ""
    first, last = (day(at) for at in (used.first_at, used.last_at))
    return f", on {first}" if first == last else f", from {first} to {last}"


def day(at: float) -> str:
    """A time as its UTC day."""
    return datetime.fromtimestamp(at, UTC).date().isoformat()
