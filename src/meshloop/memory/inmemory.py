"""The reference backend: episodes in a dict, each one recalled whole as one fact.

It extracts nothing and never invalidates a fact: an episode becomes one fact, valid from the
episode's time on. It ranks by words, not meaning (BM25 over word tokens, with common English
words ignored), so "ship" does not find "shipping". It is the reference for the ``Memory``
promises and the backend for tests; Graphiti is the backend for meaning and for time.

Recall is deterministic: the same episodes and the same query give the same facts in the same
order, ties broken by the newer episode first and then the later one stored. Everything is
lost when the process exits.
"""

from __future__ import annotations

import math
import re
import threading
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime

from ..types import clean_text
from .base import (
    Episode,
    Fact,
    check_at,
    check_group,
    check_key,
    check_limit,
    check_query,
    check_text,
)

_WORD = re.compile(r"\w+")
# Words that appear in almost every sentence, so matching them says nothing about relevance.
# One string reads better than 49 quoted words.
_STOP_WORDS = frozenset(
    "a an and are as at be but by can do does for from has have how i if in is it its me my "  # noqa: SIM905
    "of on or our so that the their them they this to was we were what when where which who "
    "will with you your".split()
)
_K1, _B = 1.2, 0.75  # the usual BM25 constants


def terms(text: str) -> list[str]:
    """The words of ``text`` that count for matching: case-folded, stop words left out."""
    return [word for word in _WORD.findall(text.casefold()) if word not in _STOP_WORDS]


@dataclass(frozen=True, slots=True)
class _Entry:
    episode: Episode
    text: str
    counts: Counter[str]
    length: int
    order: int


class InMemoryMemory:
    """Episodes kept in a dict, by group. Safe to share between threads and event loops."""

    idempotent = True

    def __init__(self) -> None:
        self._groups: dict[str, list[_Entry]] = {}
        self._keys: dict[tuple[str, str], _Entry] = {}
        self._lock = threading.Lock()
        self._stored = 0

    async def remember(
        self, episode: str, *, group: str, at: datetime, source: str, key: str | None = None
    ) -> Episode:
        """Store ``episode`` as one fact of ``group``, valid from ``at``. See ``Memory``."""
        text = clean_text(check_text(episode, "episode"))
        group, at = check_group(group), check_at(at)
        source, key = clean_text(check_text(source, "source")), check_key(key)
        with self._lock:
            if key is not None:
                earlier = self._keys.get((group, key))
                if earlier is not None:
                    if earlier.text != text:
                        raise ValueError(
                            f"key {key!r} already holds a different episode in group {group!r}"
                        )
                    return earlier.episode.model_copy(update={"created": False})
            self._stored += 1
            stored = Episode(
                id=f"episode-{self._stored}", group=group, source=source, at=at, created=True
            )
            words = terms(text)
            entry = _Entry(stored, text, Counter(words), len(words), self._stored)
            self._groups.setdefault(group, []).append(entry)
            if key is not None:
                self._keys[(group, key)] = entry
        return stored

    async def recall(self, query: str, *, group: str, limit: int = 5) -> tuple[Fact, ...]:
        """The episodes of ``group`` that share a word with ``query``, best match first. A
        query with no words to match (blank, or only stop words) finds nothing."""
        query, group, limit = check_query(query), check_group(group), check_limit(limit)
        wanted = sorted(set(terms(query)))
        with self._lock:
            entries = list(self._groups.get(group, ()))
        ranked = sorted(
            ((score, entry) for entry, score in _bm25(wanted, entries) if score > 0),
            key=lambda pair: (-pair[0], -pair[1].episode.at.timestamp(), -pair[1].order),
        )
        return tuple(
            Fact(
                id=entry.episode.id,
                group=group,
                text=entry.text,
                valid_at=entry.episode.at,
                episode_ids=(entry.episode.id,),
                score=score,
            )
            for score, entry in ranked[:limit]
        )

    def episodes(self, group: str) -> tuple[tuple[Episode, str], ...]:
        """Every episode of ``group`` with its text, in the order they were stored."""
        group = check_group(group)
        with self._lock:
            return tuple((e.episode, e.text) for e in self._groups.get(group, ()))


def _bm25(wanted: list[str], entries: list[_Entry]) -> Iterable[tuple[_Entry, float]]:
    """Each entry with its BM25 score for the query terms ``wanted`` (sorted, distinct)."""
    if not wanted or not entries:
        return ()
    total = len(entries)
    average = max(sum(e.length for e in entries) / total, 1.0)
    weights = {}
    for term in wanted:
        holders = sum(1 for e in entries if term in e.counts)
        weights[term] = math.log(1 + (total - holders + 0.5) / (holders + 0.5))
    scored = []
    for entry in entries:
        score = 0.0
        norm = _K1 * (1 - _B + _B * entry.length / average)
        for term in wanted:  # a fixed order, so the float sum is the same every time
            count = entry.counts.get(term, 0)
            if count:
                score += weights[term] * count * (_K1 + 1) / (count + norm)
        scored.append((entry, score))
    return scored
