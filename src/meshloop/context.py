"""Layer 4: how big a request is, how a long tool result is kept, and when a run compacts.

Each part is computed from what the log and the request already hold, so a resumed run gets
the same answers as a run that never stopped (ADR 0009, sections 2.11 to 2.13):

* **The context limit.** ``estimate_tokens`` says how many tokens a request can hold before
  it is sent: exact for the part the last reply's token counts cover, bounded for what is
  new. ``most`` counts one token per byte, a bound no byte-level tokenizer can pass, so a
  run can stop before the provider refuses the request. ``typical`` counts four bytes per
  token, a fair guess, for deciding when to compact.
* **Offload.** A very long tool result is kept whole in the log. The model reads
  ``preview``: the start, the end and a handle (``handle_for``). The built-in tool
  ``read_result`` (``READ_RESULT_SCHEMA``) reads more of it, one ``page`` at a time.
* **Compaction.** ``Compaction`` holds the settings: when to summarize (``fires``) and how
  much (``through_turn``). The shape comes from the log, not from a flag on the provider: a
  turn that carries provider reasoning (``provider_state``: Anthropic's signed thinking,
  DeepSeek's reasoning, Gemini's thought signatures) was produced for the whole history
  before it, so it is never sent again after a summary replaces part of that history.

Nothing here is a top-level name: import it from ``meshloop.context``. The agent uses the
first two (``Agent(max_context_tokens=..., offload_over_chars=...)``, and the estimate for
its budget reservations too). It does not compact yet: the summary call is L-C12.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from fractions import Fraction
from typing import TYPE_CHECKING, Literal

from pydantic import Field, field_validator

from .errors import ConfigError
from .prompt import prefix_hash, render, render_messages
from .types import (
    Frozen,
    Message,
    ModelRequest,
    Price,
    SystemMessage,
    ToolSchema,
    Usage,
    clean_text,
)

if TYPE_CHECKING:  # state.py may import this module (handle_for), so only for the types
    from .state import RunState

# Added to every estimate for the tokens a server puts around what it was sent (a chat
# template, a tool-use system prompt). The agent's reservations add the same
# (``RESERVATION_SLACK_TOKENS`` in agent.py, ADR 0007 A).
_MARGIN_TOKENS = 2048
# A fair guess for text, used only for when to compact. A limit never relies on it.
_TYPICAL_BYTES_PER_TOKEN = 4

# ---- the context limit (ADR 0009 section 2.11) ----------------------------------------


@dataclass(frozen=True)
class TokenEstimate:
    """How many tokens one request holds, from ``estimate_tokens``.

    ``typical``: new bytes at four per token, for the compaction trigger. ``most``: new
    bytes at one per token, for the hard limit: a byte-level tokenizer never makes more
    tokens than bytes. Both include the 2,048-token margin for what the server adds.
    """

    typical: int
    most: int


def estimate_tokens(
    request: ModelRequest, *, previous: ModelRequest | None = None, usage: Usage | None = None
) -> TokenEstimate:
    """The size of ``request`` in tokens, before it is sent.

    ``previous`` is the request the last reply answered and ``usage`` that reply's token
    counts. When both are given and ``request`` repeats ``previous`` and only adds messages
    (the same system prompt, tools and reply settings, the same prefix hash), the provider
    has already counted the old part, so only the new bytes are estimated::

        most    = usage.input_tokens + new_bytes + 2048
        typical = usage.input_tokens + ceil(new_bytes / 4) + 2048

    Otherwise the whole request is, with ``size = len(render(request))`` plus the output
    schema's JSON once more (a server turns a schema into prompt text of its own, which the
    request's bytes do not bound; the reservation counts it the same way)::

        most    = size + 2048
        typical = ceil(size / 4) + 2048

    These are the agent's reservation numbers too (ADR 0009 section 2.10): ``most`` is the
    ``tokens_in`` it reserves for.

    The request's text is expected to be clean already (``clean_text``: a lone surrogate
    becomes a visible ``\\udcxx`` escape), as the agent makes every text it puts in a
    request. The bytes counted are those ``render`` gives, so in a request built by hand
    from text that was never cleaned, a lone surrogate counts as its 3 raw bytes, not as the
    6 of its escape.
    """
    return _estimate(request, previous, usage)[0]


def _estimate(
    request: ModelRequest, previous: ModelRequest | None, usage: Usage | None
) -> tuple[TokenEstimate, Usage | None]:
    """``estimate_tokens``, and the count it started from: ``usage`` when the request
    continues ``previous``, else ``None`` (the whole request was estimated from its bytes)."""
    if previous is not None and usage is not None:
        new_bytes = _added_bytes(request, previous)
        if new_bytes is not None:
            counted = usage.input_tokens + _MARGIN_TOKENS
            estimate = TokenEstimate(
                typical=counted + _ceil_div(new_bytes, _TYPICAL_BYTES_PER_TOKEN),
                most=counted + new_bytes,
            )
            return estimate, usage
    size = len(render(request)) + _schema_extra(request)
    estimate = TokenEstimate(
        typical=_ceil_div(size, _TYPICAL_BYTES_PER_TOKEN) + _MARGIN_TOKENS,
        most=size + _MARGIN_TOKENS,
    )
    return estimate, None


def _added_bytes(request: ModelRequest, previous: ModelRequest) -> int | None:
    """How many bytes ``request`` adds to the end of ``previous``, or None when it does not
    continue it. Only the added messages are rendered, never the conversation before them:
    this runs on the event loop before every call of a run, however long the run has become."""
    if prefix_hash(request) != prefix_hash(previous):
        return None
    before, now = _conversation(previous), _conversation(request)
    if now[: len(before)] != before:
        return None
    return len(render_messages(now[len(before) :]))


def _conversation(request: ModelRequest) -> list[Message]:
    return [m for m in request.messages if not isinstance(m, SystemMessage)]


def _ceil_div(count: int, by: int) -> int:
    return -(-count // by)  # integers only: a float would round a huge count


def _schema_extra(request: ModelRequest) -> int:
    """The output schema counted once more: its JSON with the default separators, in bytes.
    A server turns it into prompt text of its own, which the request's bytes do not bound."""
    schema = request.response_format
    return len(json.dumps(schema.json_schema).encode()) if schema is not None else 0


def _last_call(state: RunState, request: ModelRequest) -> tuple[ModelRequest | None, Usage | None]:
    """What the last model call was sent, rebuilt from the log, and the token counts of its
    reply; ``(None, None)`` when the log cannot vouch for them.

    The log keeps the last reply's usage and the prefix hash of the request it answered.
    That request was ``request``'s system prompt, tools and settings with the messages
    before the last reply (``RunState.messages_before_last_turn``). When the hash differs (a
    resume by an agent that renders its tools or settings differently), the old usage
    counted other bytes, so the whole request is estimated instead.
    """
    last = state.last_turn
    if last is None or last.response.usage is None:
        return None, None
    if last.response.prefix_hash != prefix_hash(request):
        return None, None
    head = tuple(m for m in request.messages if isinstance(m, SystemMessage))
    sent = request.model_copy(update={"messages": head + tuple(state.messages_before_last_turn())})
    return sent, last.response.usage


# ---- offload (ADR 0009 section 2.12) ---------------------------------------------------

READ_RESULT = "read_result"
# Frozen (ADR 0009 R-7): the model reads this in every request of a run that offloads, so a
# change here would change the bytes of runs already in flight. A change needs a new constant.
READ_RESULT_SCHEMA = ToolSchema(
    name="read_result",
    description=(
        "Read more of a long tool result that was stored instead of shown in full. "
        "Give the handle from its [stored as ...] line, and the offset to start at."
    ),
    parameters={
        "type": "object",
        "properties": {
            "handle": {"type": "string"},
            "offset": {"type": "integer", "minimum": 0},
            "limit": {"type": "integer", "minimum": 1, "maximum": 8000},
        },
        "required": ["handle"],
        "additionalProperties": False,
    },
)

_PREVIEW_HEAD = 1500  # characters shown from the start of a stored result
_PREVIEW_TAIL = 500  # and from its end
_PAGE_CHARS = 8000  # one read_result page, at most


def handle_for(run_id: str, call_id: str) -> str:
    """The handle of a call's stored output: ``"r-"`` and the first 12 hex digits of the
    SHA-256 of ``run_id``, a NUL and ``call_id``.

    It comes from ids the log already holds, never from chance, so a resumed run finds the
    same handle. Call ids are unique within a run, so two outputs of one run never share a
    handle, short of a 48-bit hash collision. A handle is only looked up in its own run's
    log, so it need not be unique across runs.
    """
    key = f"{run_id}\0{call_id}".encode("utf-8", "surrogatepass")  # never crash on bad text
    return "r-" + hashlib.sha256(key).hexdigest()[:12]


def preview(text: str, handle: str) -> str:
    """What the model reads of a stored tool result: its first 1,500 and last 500
    characters, then one line that names the handle::

        <first 1,500>
        [...]
        <last 500>
        [stored as r-3f2a9c1d2e4b: 48,213 characters. Read more: read_result("r-3f2a9c1d2e4b", offset=1500)]

    This is ADR 0009's formula byte for byte, for every length. A text of fewer than 2,000
    characters (a tool with a small ``max_output_chars`` can store one) is shown as the
    formula says too: its first 1,500 and last 500 characters overlap, so some characters
    appear twice, and below 1,500 the line's ``offset=1500`` is past the end, where
    ``read_result`` gives an empty page. A shorter form for such texts would need an
    amendment of ADR 0009 first (it is an open question there).
    """
    line = (
        f"[stored as {handle}: {len(text):,} characters. "
        f'Read more: {READ_RESULT}("{handle}", offset={_PREVIEW_HEAD})]'
    )
    return text[:_PREVIEW_HEAD] + "\n[...]\n" + text[-_PREVIEW_TAIL:] + "\n" + line


def page(text: str, offset: int = 0, limit: int = _PAGE_CHARS) -> str:
    """Exactly ``text[offset:offset + limit]``: the characters a ``read_result`` call asked
    for. An offset at or past the end gives ``""``, so the pages from 0 in steps of
    ``limit`` join to the whole text.

    Raises ``ValueError`` for a negative offset or a limit below 1: Python would read a
    negative offset from the end and hand the model the wrong part. Raises ``TypeError``
    for an offset or limit that is not an int (``True`` is not an offset).
    """
    for name, value in (("offset", offset), ("limit", limit)):
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError(f"{name} must be an int, not {value!r}")
    if offset < 0:
        raise ValueError(f"offset must be 0 or more, not {offset!r}")
    if limit < 1:
        raise ValueError(f"limit must be 1 or more, not {limit!r}")
    return text[offset : offset + limit]


# ---- compaction (ADR 0009 section 2.13) ------------------------------------------------

# What the summary call asks for: one user message after the run's own messages. It is not a
# template (ADR 0009 R-7): the summary call is never sent again, only its reply is kept. The
# last sentence matters, because the summary call keeps the run's tools (a cache-safe fork).
DEFAULT_INSTRUCTION = (
    "Write a summary of this run so far. The task will continue from your summary alone, so "
    "include everything needed to carry on without redoing work or asking for the same "
    "context again. Keep: (1) what was asked for, decided, agreed, ruled out or set as a "
    "constraint, stated exactly; (2) what has been done so far and what it found, including "
    "the results of tool calls that later steps rely on; (3) problems that came up and how "
    "they were handled; (4) approaches that were tried or set aside, and why; (5) what is "
    "still open or expected next; (6) details that would be hard to find again, kept exactly: "
    "names, numbers, dates, ids, exact wording, links, and the handles of stored results "
    "(the [stored as ...] lines). Keep what the user said close to their own words; shorten "
    "your own reasoning to what it concluded. Keep everything else brief, so that the summary "
    "fits easily in one reply. Write plain text only. Do not call any tools while writing "
    "this summary; respond with text only."
)


class Compaction(Frozen):
    """When a run replaces its old turns with a summary, and how many it keeps.

    Settings (each checked strictly: ``True`` is not a count, ``"0.5"`` not a share):

    * ``trigger``: compact once the request's typical size reaches this share of
      ``max_context_tokens``. Under ``"rent_or_buy"`` it is the latest point.
    * ``keep_turns``: the last turns kept word for word after the summary, when none of
      them carries provider reasoning (see ``through_turn``).
    * ``policy``: ``"threshold"`` compacts at ``trigger``; ``"rent_or_buy"`` also compacts
      earlier, once re-reading the old turns has cost as much as compacting would
      (see ``fires``). It needs a price for the model.
    * ``max_summary_tokens``: the summary call's ``max_output_tokens``.
    * ``instruction``: the message that asks for the summary (``DEFAULT_INSTRUCTION``).
    """

    trigger: float = Field(default=0.8, gt=0, le=1, strict=True)
    keep_turns: int = Field(default=2, ge=0, strict=True)
    policy: Literal["threshold", "rent_or_buy"] = "threshold"
    max_summary_tokens: int = Field(default=2000, ge=1, strict=True)
    instruction: str = Field(default=DEFAULT_INSTRUCTION, strict=True)

    @field_validator("instruction")
    @classmethod
    def _asks_for_something(cls, value: str) -> str:
        if not value.strip():
            # A blank user message is a request some providers refuse (Anthropic does).
            raise ValueError("instruction must hold some text: it asks the model for the summary")
        return clean_text(value)

    def fires(
        self,
        state: RunState,
        request: ModelRequest,
        *,
        max_context_tokens: int,
        price: Price | None,
    ) -> bool:
        """Whether the policy says to compact before ``request`` is sent. It answers only
        the policy's question: the agent also needs something new to summarize
        (``through_turn``) and a model call as the next step.

        ``request`` is the call the agent would send now. Its size is
        ``estimate_tokens(request, previous=..., usage=...)``, with the request the last
        reply answered and that reply's usage, both from the log.

        * ``"threshold"``: ``typical >= trigger * max_context_tokens``, compared exactly,
          with ``trigger`` read as the decimal it was written as.
        * ``"rent_or_buy"``: the same, or, earlier, once the money spent re-reading the old
          turns from the cache since the last compaction reaches the one-time price of
          compacting (a ski-rental rule, after arXiv 2612.28038). Today's log holds no
          compaction yet, so that is since the run started; the agent's compaction
          records restart the sum when they land. Both are priced with ``price`` (USD per
          million tokens) from the logged ``Usage``:

          - ``start``: the first call's prompt (the system prompt, the tools and the first
            message, which every request repeats and a summary keeps), the smallest
            logged ``input_tokens``;
          - the old turns: those a compaction now would summarize (``through_turn``); their
            size is the prompt of the call after the last of them, minus ``start``;
          - rent: for every logged reply, its ``cache_read_tokens`` beyond ``start``, at
            most the old turns' size, at the cache-read price;
          - the price of compacting: the summary call (the last prompt read from the cache,
            the rest of this request written, ``max_summary_tokens`` of output) plus
            writing the summary and the kept turns into the cache on the next call. What is
            new since the last reply is priced at ``most``, one token per byte: never fewer
            tokens than the provider will count, so compacting never looks cheaper than it
            is.

          Rent of 0 never fires: with nothing re-read from a cache, nothing is saved.
          Unknown usage only makes it fire later: rent counts the logged replies only, a
          missing count prices the compacting side at its worst, and without a last
          reply's count that this request continues (its size is then only estimated from
          its bytes) it waits for the trigger.

        Raises ``ConfigError`` under ``"rent_or_buy"`` without a price, and ``ValueError``
        for a ``max_context_tokens`` below 1.
        """
        if max_context_tokens < 1:
            raise ValueError(f"max_context_tokens must be 1 or more, not {max_context_tokens!r}")
        if self.policy == "rent_or_buy" and price is None:
            raise ConfigError(
                "Compaction(policy='rent_or_buy') weighs money, so it needs a price for the "
                "model (prices=)"
            )
        previous, usage = _last_call(state, request)
        estimate, counted = _estimate(request, previous, usage)
        # Exact, with the share read as the decimal it was written as: in floats,
        # 0.07 * 100_000 is a little over 7,000, and an estimate of 7,000 would not fire.
        if estimate.typical >= Fraction(repr(self.trigger)) * max_context_tokens:
            return True
        if self.policy == "threshold" or price is None:
            return False
        # The money rule prices the new part at its most (one token per byte), not at the
        # four-bytes-per-token guess: text such as CJK or emoji makes more tokens than the
        # guess, which would make compacting look cheaper than it is and fire too early.
        rent, buy = self._rent_and_buy(state, estimate.most, counted, price)
        return rent > 0 and rent >= buy

    def _rent_and_buy(
        self, state: RunState, prompt: int, last: Usage | None, price: Price
    ) -> tuple[float, float]:
        """``fires``'s two sums for ``"rent_or_buy"``, in USD per million: what re-reading
        the old turns has cost, and what compacting now would cost. ``prompt`` is this
        request's size in tokens at its most (``TokenEstimate.most``), counted from
        ``last``: the last reply's count, when the log vouches that this request continues
        the call it answered (``_last_call``) and ``prompt`` was counted from it."""
        read = price.input if price.cache_read is None else price.cache_read
        write = max(price.input, price.cache_write or 0.0)  # the dearer, as Price.ceiling
        turns = state.turns
        through = self.through_turn(state)
        if last is None or through < 1:
            # Nothing to summarize saves nothing. And without a count the log vouches for
            # (none was reported, or this request does not continue the call it counted),
            # this request's size is only estimated from its bytes, which can be fewer
            # tokens than the provider will count: compacting would look cheap. Wait for
            # the trigger instead.
            return 0.0, 0.0
        logged = [turn.response.usage for turn in turns if turn.response.usage is not None]
        start = min(usage.input_tokens for usage in logged)
        reread = [max(0, usage.cache_read_tokens - start) for usage in logged]
        if through >= len(turns):  # every turn is old: rent is all the history re-read
            old: int | None = None
            kept = 0
        else:
            after = turns[through].response.usage  # its prompt holds turns 1..through
            if after is not None:
                old = max(0, after.input_tokens - start)
                kept = max(0, prompt - after.input_tokens)
            else:  # a lower bound for the old turns, the most for the kept ones
                old = max(
                    (
                        max(0, turn.response.usage.cache_read_tokens - start)
                        for turn in turns[: through + 1]
                        if turn.response.usage is not None
                    ),
                    default=0,
                )
                kept = max(0, prompt - start)
        rent = read * sum(reread if old is None else (min(tokens, old) for tokens in reread))
        cached = last.input_tokens  # prompt counts from it, so it is never above prompt
        summary = self.max_summary_tokens
        buy = (
            read * cached
            + write * (prompt - cached)
            + price.output * summary
            + write * (summary + kept)
        )
        return rent, buy

    def through_turn(self, state: RunState) -> int:
        """The last turn a compaction now would summarize; the summary replaces turns 1 to
        this one. 0 means there is nothing to summarize.

        * Keep-tail, ``len(turns) - keep_turns``, when none of the turns it would keep
          carries a ``provider_state``: those turns are sent again word for word.
        * Otherwise simple compaction, ``len(turns)``: reasoning a provider binds to the
          whole history before it (Anthropic's signed thinking) would fail its check, or be
          dropped, if it were sent after a summary, so nothing older than the summary is
          sent again. Nothing is ever stripped from a turn.
        * 0 while the last turn still waits for a tool result (a pause for an approval or
          for a person to say what a call did): the turn cannot be summarized before its
          results are in, and it is not sent until then.

        The choice reads only the log, so a resumed run makes the same one, through any
        provider or wrapper.
        """
        turns = state.turns
        if turns and turns[-1].pending:
            return 0
        keep_from = max(0, len(turns) - self.keep_turns)
        if any(turn.response.message.provider_state is not None for turn in turns[keep_from:]):
            return len(turns)
        return keep_from


__all__ = [
    "DEFAULT_INSTRUCTION",
    "READ_RESULT",
    "READ_RESULT_SCHEMA",
    "Compaction",
    "TokenEstimate",
    "estimate_tokens",
    "handle_for",
    "page",
    "preview",
]
