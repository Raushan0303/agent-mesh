"""Graphiti as the memory backend: a temporal knowledge graph (getzep/graphiti, graphiti-core 1.x).

    pip install "meshloop[graphiti]"          # add graphiti-core[relate] for the embedded graph

    memory = GraphitiMemory(Graphiti(driver, llm_runtime=..., embedder=..., cross_encoder=...))

Graphiti turns each episode into entities and facts with several model calls, dates each fact
(``valid_at``, ``invalid_at``), and marks a fact invalid when a newer episode contradicts it.
Recall is Graphiti's hybrid search over facts: BM25 and embeddings, fused by reciprocal rank,
so each recall embeds its query (one call to the embedding model, and no other model call).

You build the ``Graphiti`` object, so you choose its graph database and its model clients
(``examples/memory_graphiti.py`` builds one on the embedded Relate graph, with every model call
going through an OpenAI-compatible gateway such as InferRoute). This adapter calls only
``add_episode``, ``search``, ``retrieve_episodes`` and ``nodes.episode``, and it imports
graphiti-core only when a ``GraphitiMemory`` is made: meshloop itself never needs it.

Guarantees, on top of the ``Memory`` ones:

* **One episode per key.** A keyed episode gets a uuid derived from its group and key, and is
  written in three steps: save the episode marked ``pending`` (with a digest of its text),
  let Graphiti extract its facts (``add_episode`` on that uuid), mark it ``done``. A repeat
  finds the episode by its uuid and compares digests, so it holds even when Graphiti keeps no
  raw text (``store_raw_episode_content=False``). A ``done`` episode is returned with
  ``created=False``; a ``pending`` one (a crash cut the first try off) is extracted again, so
  it is finished at least once and never stored twice. Graphiti merges facts it extracted
  before, so a second extraction costs model calls but adds no duplicate facts in the common
  case.
* **A keyed write is finished once started.** It runs in a task of its own, so a caller that
  stops waiting (its deadline passed, or it was cancelled) does not stop it: the caller gets
  its ``CancelledError``, the write goes on, and a repeat of the key while it runs waits for
  it (``created=False``) instead of extracting the episode again.
* **One write per group at a time.** Graphiti asks that the episodes of a group be added
  one after another, and meshloop runs the tool calls of a turn at the same time, so writes
  to one group wait for each other. The locks belong to the ``Graphiti`` object, so every
  ``GraphitiMemory`` over it in this process shares them; across processes, see ADR 0006.
  Writes to different groups, and every recall, run in parallel.
* **No write holds its group for ever.** Once a write has its group's lock, it has
  ``write_timeout_s`` (10 minutes by default) to finish; a stuck database or model call is
  then stopped, so the writes queued behind it can go ahead. Its episode stays ``pending``,
  and a repeat of its key extracts it again.
* **Tenants stay apart.** Every call names exactly one group, and a recalled fact whose group
  is not that group is dropped, whatever the graph returned.
* **Bad data is skipped, not fatal.** A fact with no text or no id is left out, a naive date is
  read as UTC, a date that is not a date becomes unknown, and a score that is not a finite
  number becomes None.
* **What a write spent on models is told once.** With ``price=``, each episode carries what its
  extraction cost (``Episode.cost_usd``), from the tokens Graphiti's own ``token_tracker``
  counted, and ``memory_add`` puts it in the run's budget. Graphiti counts the tokens of a
  ``Graphiti`` object, not of a write: when writes to several groups overlap, each token is
  counted once, but it may be on the other write. Embeddings and rerankers are in no count of
  Graphiti's, so they are not in it. Without ``price``, or with a client that counts no
  tokens, the cost is unknown (None), and a run with a budget ends after its first save.
* **No secrets in errors.** A Graphiti, database or model failure becomes
  ``MemoryBackendError`` naming the step and the error's type only.
"""

from __future__ import annotations

import asyncio
import contextlib
import functools
import hashlib
import hmac
import importlib
import json
import logging
import threading
import uuid
import weakref
from collections.abc import Awaitable, Callable, Iterator
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, TypeVar

from ..errors import ConfigError
from ..types import Price, clean_text
from .base import (
    Episode,
    Fact,
    MemoryBackendError,
    check_at,
    check_group,
    check_key,
    check_limit,
    check_query,
    check_seconds,
    check_text,
    current_first,
    finite_or_none,
)

logger = logging.getLogger("meshloop.memory")
T = TypeVar("T")

REQUIREMENT = "graphiti-core>=1.0.1,<2"  # what the "graphiti" extra installs
SOURCE_TYPES = ("text", "message", "json")
STATE = "meshloop_state"  # the episode_metadata key that records how far a write got
DIGEST = "meshloop_digest"  # the episode_metadata key that identifies the episode's text
PENDING, DONE = "pending", "done"
WRITE_TIMEOUT_S = 600.0  # several model calls take tens of seconds; a stuck one, for ever
POOL = 4  # facts searched for each one returned: old versions of a fact match as well as it does
MARK_ATTEMPTS = 2  # marking an episode done is idempotent: a database blip gets one more try
# Fixed forever: a new namespace would give every keyed episode a new uuid, so a retry after
# an upgrade would store it a second time.
_NAMESPACE = uuid.UUID("3f0d6f4e-8f1b-5c2a-9d47-6c1e2b7a9f30")


def episode_uuid(group: str, key: str) -> str:
    """The uuid of the episode stored under ``key`` in ``group``: the same in every process.
    The parts are JSON-encoded, so no two (group, key) pairs share a uuid by accident."""
    name = json.dumps(["meshloop/episode/v1", group, key], separators=(",", ":"))
    return str(uuid.uuid5(_NAMESPACE, name))


def text_digest(key: str, text: str) -> str:
    """What identifies the text stored under ``key``: HMAC-SHA256 of the text, keyed by the
    write's key. A repeat compares it instead of the stored text, which Graphiti blanks when
    it keeps no raw episodes, and the graph alone (without the key, which lives in the run's
    log) cannot confirm a guess of the text."""
    secret = json.dumps(["meshloop/episode-text/v1", key], separators=(",", ":")).encode()
    return hmac.new(secret, text.encode(), hashlib.sha256).hexdigest()


@dataclass(frozen=True, slots=True)
class _Graphiti:
    """The three graphiti-core names the adapter needs, imported when one is made."""

    episode_type: Any
    episodic_node: Any
    node_not_found: type[BaseException]


def _import_graphiti() -> _Graphiti:
    try:
        nodes = importlib.import_module("graphiti_core.nodes")
        errors = importlib.import_module("graphiti_core.errors")
        return _Graphiti(nodes.EpisodeType, nodes.EpisodicNode, errors.NodeNotFoundError)
    except ImportError:
        raise ConfigError(
            "GraphitiMemory needs graphiti-core 1.x, which is not installed. Install it with: "
            f'pip install "meshloop[graphiti]" (or pip install "{REQUIREMENT}")'
        ) from None
    except AttributeError:
        raise ConfigError(
            "the installed graphiti-core has no EpisodeType, EpisodicNode or NodeNotFoundError; "
            "GraphitiMemory needs graphiti-core 1.x"
        ) from None
    except Exception as exc:  # installed but broken, such as built against another pydantic
        raise ConfigError(
            f"graphiti-core is installed but cannot be imported ({type(exc).__name__})"
        ) from None


@dataclass(slots=True)
class _Keyed:
    """A keyed write in flight: the digest of its text, the task that writes it, and whether a
    caller was told what it cost."""

    digest: str
    task: asyncio.Task[Episode]
    told: bool = False

    async def wait(self) -> Episode:
        """The write's episode or its error, with its cost for the first caller that gets it. A
        caller that stops waiting leaves the write going, and its cost to the next one."""
        try:
            episode = await asyncio.shield(self.task)
        except MemoryBackendError as exc:
            if self.told:
                raise MemoryBackendError(str(exc)) from None
            self.told = True
            raise
        told, self.told = self.told, True
        return episode.model_copy(update={"cost_usd": 0.0}) if told else episode


@dataclass(slots=True)
class _Bill:
    """What one write has spent on models so far."""

    usd: float | None = 0.0


class _Tokens:
    """The tokens one Graphiti object has used, handed out once: to the write that asks first."""

    __slots__ = ("_running", "_told")

    def __init__(self) -> None:
        self._running = 0  # writes that extract now
        self._told = (0, 0)

    def begin(self, now: tuple[int, int]) -> None:
        if not self._running:  # what the application used meanwhile is no write's
            self._told = now
        self._running += 1

    def end(self, now: tuple[int, int]) -> tuple[int, int]:
        self._running -= 1
        before, self._told = self._told, now
        used = (now[0] - before[0], now[1] - before[1])
        return used if min(used) >= 0 else now  # the application reset Graphiti's counter


class _Writes:
    """The writes on one Graphiti object in this process: a lock per group being written (a
    lock nobody holds or waits for is dropped), the keyed writes in flight, and the tokens."""

    __slots__ = ("keyed", "locks", "tokens")

    def __init__(self) -> None:
        self.locks: weakref.WeakValueDictionary[str, asyncio.Lock] = weakref.WeakValueDictionary()
        self.keyed: dict[tuple[str, str], _Keyed] = {}
        self.tokens = _Tokens()

    def lock(self, group: str) -> asyncio.Lock:
        lock = self.locks.get(group)
        if lock is None:
            lock = self.locks[group] = asyncio.Lock()
        return lock

    def running(self, slot: tuple[str, str]) -> _Keyed | None:
        """The write in flight for ``slot`` on this event loop, if there is one."""
        keyed = self.keyed.get(slot)
        if keyed is None or keyed.task.done():
            return None
        if keyed.task.get_loop() is not asyncio.get_running_loop():
            return None  # left behind by a loop that is gone; a new write replaces it
        return keyed

    def finished(self, slot: tuple[str, str], task: asyncio.Task[Episode]) -> None:
        keyed = self.keyed.get(slot)
        if keyed is not None and keyed.task is task:
            del self.keyed[slot]
        if not task.cancelled():
            task.exception()  # seen, so a failure nobody waited for is not reported as lost


# Every adapter over one Graphiti object shares that object's write state, so two adapters
# (one per request, or one for the tools and one for remember_run) still write a group one
# episode at a time. Keyed weakly: the state goes when the Graphiti object does.
_SHARED: weakref.WeakKeyDictionary[Any, _Writes] = weakref.WeakKeyDictionary()
_SHARED_LOCK = threading.Lock()


def _writes_of(graphiti: Any) -> _Writes:
    with _SHARED_LOCK:
        try:
            writes = _SHARED.get(graphiti)
            if writes is None:
                writes = _SHARED[graphiti] = _Writes()
            return writes
        except TypeError:  # not hashable, or no weak references: this adapter's own state
            return _Writes()


class GraphitiMemory:
    """Long-term memory in a Graphiti knowledge graph. The ``Graphiti`` object stays yours:
    close it with ``await memory.graphiti.close()`` when you are done. Use it from one event
    loop at a time, as its graph driver requires; its per-group write locks are asyncio locks,
    shared by every ``GraphitiMemory`` over the same ``Graphiti`` object."""

    idempotent = True

    def __init__(
        self,
        graphiti: Any,
        *,
        source_type: str = "text",
        context_episodes: int = 10,
        write_timeout_s: float | None = WRITE_TIMEOUT_S,
        price: Price | None = None,
    ) -> None:
        """
        Args:
            graphiti: a ``graphiti_core.Graphiti`` (1.x), built with its driver and clients.
            source_type: how Graphiti reads episodes: ``"text"``, ``"message"`` (lines of
                ``speaker: words``, as ``remember_run`` writes) or ``"json"``.
            context_episodes: how many earlier episodes of the group Graphiti reads with each
                new one, to resolve references such as "she" (Graphiti's default is 10).
            write_timeout_s: how long one write may hold its group once its turn has come
                (look-up, save, extraction, done mark). A write that takes longer is stopped
                and raises ``MemoryBackendError``; its episode stays ``pending``. None: no
                limit, so a stuck call blocks the group's later writes until it returns.
            price: what the model that Graphiti extracts with costs. When Graphiti uses two
                (its ``small_model``), give the dearer one: the cost is then never too low.
        """
        api = _import_graphiti()
        missing = [
            name
            for name in ("add_episode", "search", "retrieve_episodes")
            if not callable(getattr(graphiti, name, None))
        ]
        episodes = getattr(getattr(graphiti, "nodes", None), "episode", None)
        missing += [
            f"nodes.episode.{name}"
            for name in ("get_by_uuid", "save", "update")
            if not callable(getattr(episodes, name, None))
        ]
        if missing:
            raise ConfigError(
                f"graphiti must be a graphiti_core.Graphiti (1.x); this {type(graphiti).__name__} "
                f"has no {', '.join(missing)}"
            )
        if source_type not in SOURCE_TYPES:
            raise ConfigError(
                f"source_type must be one of {', '.join(SOURCE_TYPES)}, got {source_type!r}"
            )
        if type(context_episodes) is not int or context_episodes < 0:
            raise ConfigError(
                f"context_episodes must be an int of 0 or more, got {context_episodes!r}"
            )
        if price is not None and not isinstance(price, Price):
            raise ConfigError(f"price must be a Price, got {type(price).__name__}")
        self.graphiti = graphiti
        self._api = api
        self._price = price
        self._source_type = api.episode_type(source_type)
        self._context_episodes = context_episodes
        self._write_timeout_s = (
            None if write_timeout_s is None else check_seconds("write_timeout_s", write_timeout_s)
        )
        self._writes = _writes_of(graphiti)

    async def remember(
        self, episode: str, *, group: str, at: datetime, source: str, key: str | None = None
    ) -> Episode:
        """Store ``episode`` and let Graphiti extract its facts (see the module docstring for
        the three steps). ``source`` becomes Graphiti's ``source_description``. This waits for
        the extraction, which takes several model calls."""
        text = clean_text(check_text(episode, "episode"))
        group, at = check_group(group), check_at(at)
        source, key = clean_text(check_text(source, "source")), check_key(key)
        if key is None:  # nothing could join it, so it is the caller's to stop
            return await self._write(text, group, at, source, None, None)
        digest = text_digest(key, text)
        slot = (group, key)
        running = self._writes.running(slot)
        if running is not None:
            if not hmac.compare_digest(running.digest, digest):
                raise ValueError(
                    f"key {key!r} already holds a different episode in group {group!r}"
                )
            first = await running.wait()
            return first.model_copy(update={"created": False})
        task = asyncio.get_running_loop().create_task(
            self._write(text, group, at, source, key, digest)
        )
        keyed = self._writes.keyed[slot] = _Keyed(digest, task)
        task.add_done_callback(functools.partial(self._writes.finished, slot))
        return await keyed.wait()

    async def _write(
        self,
        text: str,
        group: str,
        at: datetime,
        source: str,
        key: str | None,
        digest: str | None,
    ) -> Episode:
        """One write, in its group's turn, with what it spent, whether it stored anything or not."""
        bill = _Bill()
        try:
            episode = await self._in_turn(text, group, at, source, key, digest, bill)
        except MemoryBackendError as exc:
            exc.cost_usd = bill.usd
            raise
        return episode.model_copy(update={"cost_usd": bill.usd})

    async def _in_turn(
        self,
        text: str,
        group: str,
        at: datetime,
        source: str,
        key: str | None,
        digest: str | None,
        bill: _Bill,
    ) -> Episode:
        """The write, stopped once it has held its group too long."""
        async with self._writes.lock(group):
            if self._write_timeout_s is None:
                return await self._remember(text, group, at, source, key, digest, bill)
            try:
                async with asyncio.timeout(self._write_timeout_s) as deadline:
                    return await self._remember(text, group, at, source, key, digest, bill)
            except TimeoutError:
                if not deadline.expired():
                    raise
                raise MemoryBackendError(
                    f"Graphiti did not finish a write within {self._write_timeout_s:g} seconds"
                ) from None

    async def _remember(
        self,
        text: str,
        group: str,
        at: datetime,
        source: str,
        key: str | None,
        digest: str | None,
        bill: _Bill,
    ) -> Episode:
        episode_id = episode_uuid(group, key) if key is not None else str(uuid.uuid4())
        stored = await self._find(episode_id, group) if key is not None else None
        if stored is not None:
            if not _holds(stored, text, digest):
                raise ValueError(
                    f"key {key!r} already holds a different episode in group {group!r}"
                )
            first_source = getattr(stored, "source_description", None)
            at = _aware(getattr(stored, "valid_at", None)) or at
            source = first_source if isinstance(first_source, str) and first_source else source
            if _state(stored) == DONE:
                return Episode(id=episode_id, group=group, source=source, at=at, created=False)
        marks: dict[str, Any] = (
            {STATE: PENDING} if digest is None else {STATE: PENDING, DIGEST: digest}
        )
        previous = await self._previous(at, group, exclude=episode_id)
        if stored is None:
            node = self._api.episodic_node(
                uuid=episode_id,
                name=source,
                group_id=group,
                labels=[],
                source=self._source_type,
                content=text,
                source_description=source,
                created_at=datetime.now(UTC),
                valid_at=at,
                episode_metadata=marks,
            )
            await self._call("save an episode", lambda: self.graphiti.nodes.episode.save(node))
        with self._billed(bill):
            await self._call(
                "extract the facts of an episode",
                lambda: self.graphiti.add_episode(
                    name=source,
                    episode_body=text,
                    source_description=source,
                    reference_time=at,
                    source=self._source_type,
                    uuid=episode_id,  # extract the episode saved above; create no second one
                    previous_episode_uuids=previous,
                    group_id=group,
                ),
            )
        await self._mark_done(episode_id, group, {**marks, STATE: DONE})
        return Episode(id=episode_id, group=group, source=source, at=at, created=True)

    @contextlib.contextmanager
    def _billed(self, bill: _Bill) -> Iterator[None]:
        """Puts on ``bill`` what the models used while this holds, however it ends."""
        price, before = self._price, _tokens_of(self.graphiti)
        if price is None or before is None:
            bill.usd = None
            yield
            return
        self._writes.tokens.begin(before)
        stored = False
        try:
            yield
            stored = True
        finally:
            now = _tokens_of(self.graphiti) or before
            used = self._writes.tokens.end(now)
            # No episode is extracted without a model, so this client counts no tokens.
            uncounted = stored and now == (0, 0)
            # Many calls as one: with price tiers this can only be too high.
            bill.usd = None if uncounted else price.ceiling(*used)

    async def _mark_done(self, episode_id: str, group: str, marks: dict[str, Any]) -> None:
        """Record that the episode's facts are extracted, trying twice (the update is
        idempotent). The write has happened by now (its facts are in the graph), so a mark
        that still fails is logged and not raised: the episode stays ``pending``, and a repeat
        of its key extracts it again. The digest is written again, because Graphiti's update
        replaces the whole metadata."""
        error = ""
        for _ in range(MARK_ATTEMPTS):
            try:
                await self.graphiti.nodes.episode.update(episode_id, group_id=group, metadata=marks)
                return
            except Exception as exc:  # a cancel is not an Exception: it passes through
                error = type(exc).__name__
        logger.warning(
            "Graphiti could not mark episode %s of group %r done (%s, %d tries); its facts "
            "are saved, and a repeat of its key will extract it again",
            episode_id,
            group,
            error,
            MARK_ATTEMPTS,
        )

    async def recall(self, query: str, *, group: str, limit: int = 5) -> tuple[Fact, ...]:
        """Graphiti's hybrid search over the facts of ``group``: those still true, best first,
        then those that a newer episode contradicted, with the date they stopped being true.

        It asks Graphiti for ``POOL`` times ``limit``, so a current fact that its own old
        versions outrank is still found. That costs a longer database query and no model call.
        One that more old versions than that outrank is not."""
        query, group, limit = check_query(query), check_group(group), check_limit(limit)
        if not query.strip():
            return ()
        results = await self._call(
            "search",
            lambda: self.graphiti.search(clean_text(query), group_ids=[group], limit=limit * POOL),
        )
        edges = _items(getattr(results, "edges", None))
        scores = _items(getattr(results, "edge_reranker_scores", None))
        facts: list[Fact] = []
        foreign = 0
        for index, edge in enumerate(edges):
            if getattr(edge, "group_id", None) != group:
                foreign += 1
                continue
            fact = _fact(edge, group, scores[index] if index < len(scores) else None)
            if fact is not None:
                facts.append(fact)
        if foreign:
            logger.warning(
                "Graphiti search for group %r returned %d fact(s) of other groups; dropped",
                group,
                foreign,
            )
        return tuple(current_first(facts, datetime.now(UTC))[:limit])

    async def _find(self, episode_id: str, group: str) -> Any:
        """The stored episode with this uuid in this group, or None."""
        try:
            return await self.graphiti.nodes.episode.get_by_uuid(episode_id, group)
        except self._api.node_not_found:
            return None
        except Exception as exc:
            raise MemoryBackendError(
                f"Graphiti could not look up an episode ({type(exc).__name__})"
            ) from None

    async def _previous(self, at: datetime, group: str, *, exclude: str) -> list[str]:
        """The uuids of the episodes Graphiti reads with this one, as its own add_episode
        would pick them, minus this episode itself (a pending one is already stored)."""
        if not self._context_episodes:
            return []
        found = await self._call(
            "read recent episodes",
            lambda: self.graphiti.retrieve_episodes(
                at,
                last_n=self._context_episodes + 1,
                group_ids=[group],
                source=self._source_type,
            ),
        )
        ids = [getattr(node, "uuid", None) for node in _items(found)]
        return [i for i in ids if isinstance(i, str) and i and i != exclude][
            : self._context_episodes
        ]

    async def _call(self, what: str, call: Callable[[], Awaitable[T]]) -> T:
        """``await call()``, with every failure but cancellation as ``MemoryBackendError``."""
        try:
            return await call()
        except Exception as exc:
            raise MemoryBackendError(f"Graphiti could not {what} ({type(exc).__name__})") from None


def _tokens_of(graphiti: Any) -> tuple[int, int] | None:
    """The input and output tokens Graphiti has counted since it was made, or None."""
    try:
        total = graphiti.token_tracker.get_total_usage()
        counted = (total.input_tokens, total.output_tokens)
    except Exception:  # a stand-in, or a client of the application's that has no tracker
        return None
    return counted if all(type(n) is int and n >= 0 for n in counted) else None


def _holds(stored: Any, text: str, digest: str | None) -> bool:
    """Whether a stored episode holds ``text``: by the digest written with it, which survives
    Graphiti blanking the raw text, else (an episode written without one) by its content."""
    metadata = getattr(stored, "episode_metadata", None)
    recorded = metadata.get(DIGEST) if isinstance(metadata, dict) else None
    if digest is not None and isinstance(recorded, str) and recorded:
        return hmac.compare_digest(recorded, digest)
    return bool(getattr(stored, "content", None) == text)


def _fact(edge: Any, group: str, score: object) -> Fact | None:
    """One Graphiti ``EntityEdge`` as a Fact, or None when it has no usable text or id."""
    text, fact_id = getattr(edge, "fact", None), getattr(edge, "uuid", None)
    if not isinstance(text, str) or not text.strip() or not isinstance(fact_id, str) or not fact_id:
        return None
    episodes = tuple(e for e in _items(getattr(edge, "episodes", None)) if isinstance(e, str) and e)
    return Fact(
        id=fact_id,
        group=group,
        text=clean_text(text),
        valid_at=_aware(getattr(edge, "valid_at", None)),
        invalid_at=_aware(getattr(edge, "invalid_at", None)),
        episode_ids=episodes,
        score=finite_or_none(score),
    )


def _aware(value: object) -> datetime | None:
    """A date from the graph in UTC. Naive is read as UTC, as Graphiti itself does; a value
    with ``to_native`` (a Neo4j DateTime) is converted; anything else is unknown."""
    to_native = getattr(value, "to_native", None)
    if not isinstance(value, datetime) and callable(to_native):
        try:
            value = to_native()
        except Exception:
            return None
    if not isinstance(value, datetime):
        return None
    if value.utcoffset() is None:
        return value.replace(tzinfo=UTC)
    try:
        return value.astimezone(UTC)
    except OverflowError:  # a date at the very edge of the calendar, in another timezone
        return None


def _items(value: object) -> list[Any]:
    return list(value) if isinstance(value, list | tuple) else []


def _state(node: Any) -> object:
    metadata = getattr(node, "episode_metadata", None)
    return metadata.get(STATE) if isinstance(metadata, dict) else None
