"""Golden cases: a recorded run kept in the repository, and replayed on every change.

A golden case is one JSON file: the run's log, the exact request of each model call (the lines
``prompt.render`` wrote, plus the call's settings), and the agent's settings that show in neither
(its prices, its tools' limits). ``replay`` needs all three: the log answers for the outside
world, and today's requests and settings are compared with the others, byte for byte.

    golden = Golden.record(agent, "run-42", name="refund", note="asks before it refunds")
    golden.save("tests/golden/refund.json")          # once, with the agent that made the run

    replayed = Golden.load("tests/golden/refund.json").replay(agent)     # on every change
    assert replayed.ok, replayed.text()

Recording replays the log first, on the agent it is given, and refuses one that sends or does
anything else than the log says. So a golden case always starts out green, and never holds the
requests of an agent that did not make the run. A change that is meant is accepted by recording
a new run. ``rebase`` keeps the old replies for a change of wording or of the loop: the new case
then says what the agent sends now, with replies the model gave to the old prompt.

**A golden case holds what the run held**: what the user wrote, what the tools returned. Before
one from real traffic goes into a repository, pass ``scrub=``, a function from text to text; it is
applied to every text of the log but the system prompt, the ids and the names. A value registered
with ``meshloop.secrets`` is refused, and ``suspicious`` names the places that look like a secret.
Read the file before you commit it: neither can know what a name or an address is.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterable, Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import ValidationError, model_validator

from .._redact import mask_known, redact
from ..agent import Agent
from ..errors import ConfigError, LogError, ReplayError
from ..events import Record, RunStarted, ToolFinished, dump_record, load_record
from ..testing import recorded_steps
from ..types import Frozen
from ._settings import Settings
from ._util import read_file, write_atomically
from .replay import Played, Replay, blocking, play, records_of

GOLDEN_VERSION = 1
Scrub = Callable[[str], str]

# The texts of a log that ``scrub`` leaves alone: ids, names, keys and words from a fixed list,
# which the log's own checks depend on, and the system prompt and the tools from outside, which are
# the agent's and not the user's. Every other text is scrubbed, one that a later version adds
# included.
_NOT_SCRUBBED = frozenset(
    {
        "type",
        "role",
        "id",
        "call_id",
        "run_id",
        "name",
        "model",
        "system",
        "fingerprint",
        "nonce",
        "attempt_id",
        "idempotency_key",
        "prefix_hash",
        "handle",
        "dialect",
        "finish_reason",
        "stop_reason",
        "call_ids",
        "child_run_id",
        "parent_run_id",
        "parent_call_id",
        "kind",
        "stop",
        "verdict",
        "prefix_break",
        "outside_tools",
    }
)


class Golden(Frozen):
    """A recorded run and the requests it sent. Make one with ``record``, read one with
    ``load``. ``lines`` holds each line of the requests once, and ``calls`` says which of them
    each model call was made of, since a call repeats the ones before it."""

    v: int = GOLDEN_VERSION
    name: str
    note: str = ""  # what the case is there for
    meshloop: str  # the version that recorded it
    recorded: str  # the day of the run, in UTC
    fingerprint: str  # of the agent whose requests these are
    settings: Settings  # of that agent: those that neither the log nor the requests show
    lines: tuple[str, ...]
    calls: tuple[tuple[int, ...], ...]
    log: tuple[Record, ...]

    @model_validator(mode="after")
    def _calls_name_lines(self) -> Golden:
        if any(not 0 <= line < len(self.lines) for call in self.calls for line in call):
            raise ValueError("a call names a line that the case does not hold")
        # Only requests that both sides have are compared, so a missing one would pass anything.
        made = len(recorded_steps(record.event for record in self.log))
        if len(self.calls) != made:
            raise ValueError(
                f"it holds the requests of {len(self.calls)} model calls, and its log has {made}"
            )
        return self

    # ---- recording

    @classmethod
    def record(
        cls,
        agent: Agent,
        log: str | Iterable[Record],
        *,
        name: str,
        note: str = "",
        scrub: Scrub | None = None,
    ) -> Golden:
        """Blocking version of ``arecord``."""
        return blocking(
            lambda: cls.arecord(agent, log, name=name, note=note, scrub=scrub), "record"
        )

    @classmethod
    async def arecord(
        cls,
        agent: Agent,
        log: str | Iterable[Record],
        *,
        name: str,
        note: str = "",
        scrub: Scrub | None = None,
    ) -> Golden:
        """A golden case of a run that ``agent`` made: a run id in its journal, or the run's
        records from any journal. Nothing is called and nothing is paid.

        Raises ``ReplayError`` when the agent does not do and send what the log says (it is not
        the one that made the run, or ``scrub`` changed a text the run depended on), and
        ``ConfigError`` when the log holds a registered secret."""
        records = await records_of(agent, log)
        if scrub is not None:
            records = [_scrubbed(record, scrub) for record in records]
        _refuse_secrets(name, _all_texts(records))
        played = await play(agent, records)
        found = played.result(name)
        if not found.ok:
            hint = " The scrub may have changed a text the run depended on." if scrub else ""
            raise ReplayError(
                f"golden case {name!r} was not recorded: record it with the agent that made the "
                f"run.{hint}\n{found.text()}"
            )
        return cls._of(played, records, name=name, note=note)

    @classmethod
    def _of(cls, played: Played, records: Iterable[Record], *, name: str, note: str) -> Golden:
        from .. import __version__

        log = tuple(records)
        table: dict[str, int] = {}
        calls = tuple(
            tuple(table.setdefault(line, len(table)) for line in request)
            for request in played.lines
        )
        _refuse_secrets(name, (("its requests", line) for line in table))
        return cls(
            name=name,
            note=note,
            meshloop=__version__,
            recorded=_day(log[0]),
            fingerprint=played.agent.fingerprint,
            settings=Settings.of(played.agent),
            lines=tuple(table),
            calls=calls,
            log=log,
        )

    # ---- replaying

    def replay(self, agent: Agent) -> Replay:
        """Blocking version of ``areplay``, for a test."""
        return blocking(lambda: self.areplay(agent), "replay")

    async def areplay(self, agent: Agent) -> Replay:
        """Replay the case on ``agent`` (see ``meshloop.evals.replay``): not ok when it would
        now send another byte, or decide anything differently."""
        played = await play(agent, self.log, self.settings)
        requests = [[self.lines[line] for line in call] for call in self.calls]
        return played.result(self.name, calls=requests, fingerprint=self.fingerprint)

    def rebase(self, agent: Agent) -> Golden:
        """Blocking version of ``arebase``."""
        return blocking(lambda: self.arebase(agent), "rebase")

    async def arebase(self, agent: Agent) -> Golden:
        """The same recorded replies, with the requests ``agent`` sends today: for a change that
        is meant and that the model would not notice. The loop must still do the same; a run
        that now goes another way, or another model, has no replies here, and must be recorded
        again."""
        played = await play(agent, self.log, self.settings)
        found = played.result(self.name)
        why = None if found.decision is None else found.decision.text()
        if played.recorded.started.model != agent.model:
            why = f"they are the replies of {played.recorded.started.model!r}, not {agent.model!r}"
        if why is not None:
            raise ReplayError(
                f"golden case {self.name!r} cannot be rebased, only recorded again: its replies "
                f"do not fit the agent of now.\n{why}"
            )
        return self._of(played, self.log, name=self.name, note=self.note)

    # ---- the file

    def suspicious(self) -> tuple[str, ...]:
        """The places of the log whose text looks like it holds a secret (a password in a URL, a
        vendor's key), to look at before the file is shared. The secrets are not in it."""
        return tuple(where for where, text in _all_texts(self.log) if redact(text) != text)

    def to_json(self) -> str:
        # Without agents below, the file is the one that a meshloop from before them reads.
        unset = {"settings": {"agents"}} if self.settings.agents is None else {}
        fields = self.model_dump(mode="json", exclude={"log": True, **unset})
        log = [json.loads(dump_record(record)) for record in self.log]
        return json.dumps({**fields, "log": log}, indent=1, ensure_ascii=False) + "\n"

    def save(self, path: str | Path) -> None:
        """Write the case as JSON, whole or not at all."""
        write_atomically(Path(path), self.to_json().encode(), mode=0o666)

    @classmethod
    def from_json(cls, text: str | bytes) -> Golden:
        """Read a case. One that is not a golden case of this version raises ``ConfigError``;
        its log is read as strictly as any log."""
        try:
            raw = json.loads(text)
            version = raw.get("v") if isinstance(raw, dict) else None
            if type(version) is not int or version != GOLDEN_VERSION:
                raise ConfigError(
                    f"the golden case has version {version!r}; this meshloop reads version "
                    f"{GOLDEN_VERSION}"
                )
            log = [load_record(json.dumps(record)) for record in raw.get("log") or ()]
            if not log:
                raise ConfigError("the golden case holds no log")
            return cls.model_validate({**raw, "log": log})
        except (ValueError, TypeError, RecursionError, LogError) as exc:
            if isinstance(exc, ConfigError):
                raise
            what = "does not match its format" if isinstance(exc, ValidationError) else "is damaged"
            raise ConfigError(f"the golden case {what}: {exc}") from None

    @classmethod
    def load(cls, path: str | Path) -> Golden:
        try:
            data = read_file(Path(path), follow_symlinks=True)
        except OSError as exc:
            raise ConfigError(f"cannot read the golden case {path}: {exc}") from None
        if data is None:
            raise ConfigError(f"there is no golden case at {path}")
        try:
            return cls.from_json(data)
        except ConfigError as exc:
            raise ConfigError(f"{path}: {exc}") from None


def _day(first: Record) -> str:
    """The UTC day the run started; "unknown" in a log without times."""
    if first.at is None:
        return "unknown"
    return datetime.fromtimestamp(first.at, UTC).date().isoformat()


def _scrubbed(record: Record, scrub: Scrub) -> Record:
    """``record`` with ``scrub`` applied to every text that is not an id or a name. The reasoning
    a provider wants back (``provider_state``) is text too, and may repeat what the user said."""

    kept = _NOT_SCRUBBED
    if isinstance(record.event, ToolFinished):
        kept |= {"error"}  # a kind here, and a text everywhere else

    def walk(value: Any, key: str) -> Any:
        if key in kept:
            return value
        if isinstance(value, dict):
            return {name: walk(item, name) for name, item in value.items()}
        if isinstance(value, list):
            return [walk(item, key) for item in value]
        return scrub(value) if isinstance(value, str) else value

    try:
        raw = walk(json.loads(dump_record(record)), "")
        if isinstance(record.event, RunStarted) and record.event.outside:
            raw["event"].update(_input_in_parts(record.event, scrub))
        return load_record(json.dumps(raw))
    except (LogError, TypeError) as exc:
        raise ConfigError(
            f"scrub= made something of record {record.seq} that is not a record; it must return "
            f"text: {exc}"
        ) from None


def _input_in_parts(started: RunStarted, scrub: Scrub) -> dict[str, Any]:
    """The input scrubbed one part at a time, the marked ones and the text between them, so each
    mark still holds the part it held: a scrub that makes a text longer or shorter moves them. A
    part with nothing left in it has no mark."""
    text, done, spans = "", 0, []
    for span in started.outside:
        text += scrub(started.input[done : span.start])
        part = scrub(started.input[span.start : span.end])
        if part:
            source = scrub(span.source)
            spans.append({"start": len(text), "end": len(text) + len(part), "source": source})
        text, done = text + part, span.end
    return {"input": text + scrub(started.input[done:]), "outside": spans}


def _refuse_secrets(name: str, texts: Iterable[tuple[str, str]]) -> None:
    for where, text in texts:
        if mask_known(text) != text:
            raise ConfigError(
                f"golden case {name!r} was not recorded: a registered secret is in {where}. Take "
                "it out with scrub=, and change the secret if the log has been shared"
            )


def _all_texts(records: Iterable[Record]) -> Iterator[tuple[str, str]]:
    """Every text of a log, with where it is."""
    for record in records:
        for path, text in _texts(record.event.model_dump(mode="json"), ""):
            yield f"record {record.seq} ({record.event.type}), {path}", text


def _texts(value: Any, path: str) -> Iterator[tuple[str, str]]:
    """Every text in a JSON value, with where it is."""
    if isinstance(value, str):
        yield path, value
    elif isinstance(value, dict):
        for name, item in value.items():
            yield from _texts(item, f"{path}.{name}" if path else name)
    elif isinstance(value, list):
        for index, item in enumerate(value):
            yield from _texts(item, f"{path}[{index}]")


__all__ = ["GOLDEN_VERSION", "Golden", "Scrub"]
