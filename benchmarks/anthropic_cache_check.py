"""The live check of Anthropic's prompt cache and of preserved thinking, through meshloop
(L-P2, BAR-5): one cheap run on Claude Haiku 5.5, about a cent, and never past five
(``MOST_USD``).

It answers three questions with real calls, and writes the answers, every call's token counts
and what the run cost to one JSON file.

1. Is the prompt cache read when meshloop's ``AnthropicProvider`` sends the calls? An Agent on
   ``claude-haiku-5-5`` makes exactly three calls (each must call a tool) under a static
   system prompt of about three thousand tokens, far above the model's minimum of 512. The
   first call writes the cache. The second and third must read all of what the first wrote
   (the tools, the system prompt and the first user message, which every later call repeats
   byte for byte), and cache reads must be at least 0.9 of each of their prompts. A run id at
   the start of the system prompt keeps an earlier run's entry from serving the first call.
2. Which layout of the prompt keeps the cache, and what does that save? The conversation of
   question 1 is sent again, call by call, with one line in the system prompt that changes on
   every call, as a date or a user's name would: once at its start, once at its end. The JSON has
   what each layout's three prompts cost, next to what the same tokens cost with no cache (worked
   out from the counts, not paid for). meshloop's own layout, where nothing before the end ever
   changes, must save money, and must be the cheapest.
3. What does the preserved-thinking check do after a keep-tail edit? A short conversation of
   the model's own: a first turn, then a tool round at effort "max", whose reply carries a
   signed thinking block. A control replays the tool round with no edit. Then the request
   after a keep-tail edit (the turns before the tool round summarized in one user message,
   the tool round kept verbatim) is sent twice:

   * arm A, through meshloop's provider, with ``thinking`` as meshloop sends it (no
     ``block_binding``). On Claude Haiku 5.5 such a request "might or might not" get a 400;
   * arm B, with ``"block_binding": {"prefix_mismatch_behavior": "drop_block"}`` inside
     ``thinking``, sent with the ``anthropic`` SDK directly (``client.beta.messages.create``),
     because meshloop's provider has no way to send that field. Its body is arm A's, but for
     ``thinking`` and ``stream``: it is not streamed, as the reference's own probe sends it
     ("stream (off unless asked)"), since the diagnosis header "can be missed on streamed
     responses". Neither field is part of the prefix the check compares. The reference
     expects the block dropped, and listed.

   Every probe request carries the beta header ``thinking-binding-controls-2026-08-01``. Alone
   it "does not turn enforcement on or change what the model receives"; it makes each response
   list what the check did (``input_transformations``), so arm A tells a 400 from a block that
   reached the model. For each request the JSON keeps the HTTP status and, for an error, its
   type only (never its message), or the blocks the response lists as dropped, and the
   diagnosis header ``anthropic-thinking-prefix-mismatch`` when one came (Anthropic has not
   published it: a hint, never relied on).

Every API fact here comes from the Claude API reference that the claude-api skill carries
(shared/prompt-caching.md, shared/preserved-thinking-migration.md and its drop_block_probe.py,
shared/model-migration.md), read on 2026-12-25.

Running it:

    # no key and no network: the same code path, against a fake Messages API
    python benchmarks/anthropic_cache_check.py --dry-run --out /tmp/anthropic_cache_check.json

    # live: only through the paid-run wrapper, which sets PAID_BUDGET_USD and the key
    paid-run.sh ... -- python benchmarks/anthropic_cache_check.py --out <the result path>

A live run refuses unless both ``PAID_BUDGET_USD`` (the wrapper sets it, nothing else should)
and ``ANTHROPIC_API_KEY`` are set. The key is never printed, logged or written: every line and
the JSON are scrubbed of it and of its encoded forms. Spend is bounded by ``PAID_BUDGET_USD``:
the cache check's Agent gets it as ``budget_usd`` and stops once its spend passes it (at
most three calls of at most 256 output tokens each, so the overshoot is small), and each
request of the layouts and of the probe is sent only when what was spent so far plus that
request's worst case fits. A larger ``PAID_BUDGET_USD`` than ``MOST_USD`` counts as
``MOST_USD``. The requests go to ``https://api.anthropic.com``
through a recording transport, so a proxy from the environment is not used.

``cost_usd`` in the JSON is this script's own count, over every HTTP exchange: priced from the
usage the API returned (5-minute and 1-hour cache writes apart, and the higher rate card for a
prompt over 100K tokens), an exchange that broke off at its worst case, and an error that ran
nothing at 0. ``provider_reported_usd`` is null: Anthropic's API reports tokens, never a cost.

Exit status: 0 when the cache check and the layouts passed and the probe got its answers, 1 when not, 2 when
it refused to run.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import itertools
import json
import logging
import math
import os
import platform
import re
import sys
import traceback
import urllib.parse
import uuid
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx2  # the anthropic SDK's HTTP library: pip install 'meshloop[anthropic]'

import meshloop
from meshloop import Agent, ModelResponded, tool
from meshloop.errors import ProviderError
from meshloop.prompt import render
from meshloop.providers import AnthropicProvider
from meshloop.types import (
    AssistantMessage,
    Message,
    ModelRequest,
    ModelResponse,
    Price,
    PriceTier,
    SystemMessage,
    ToolMessage,
    ToolSchema,
    UserMessage,
)

MODEL = "claude-haiku-5-5"
BASE_URL = "https://api.anthropic.com"
BINDING_BETA = "thinking-binding-controls-2026-08-01"
PREFIX_HEADER = "anthropic-thinking-prefix-mismatch"  # unpublished: read when present
CACHE_MINIMUM = 512  # Claude Haiku 5.5's minimum cacheable prompt, in tokens
READ_RATIO_BAR = 0.9
LONG_PROMPT = 100_000  # tokens: a longer prompt is priced on the higher rate card
SLACK_TOKENS = 2048  # as the Agent reserves: a request's bytes bound its tokens, plus this
RETRIES = 2  # the provider's (and arm B's) retries of a failure that can be retried
MINT_ATTEMPTS = 2  # a tool round at effort "max" that brings no thinking is sent once more
RESULT = Path(__file__).resolve().parent / "results" / "anthropic_cache_check.json"
DRY_RUN_KEY = "dry-run-placeholder-key"  # the dry run sends nothing, so no real key is read
DRY_RUN_BUDGET = 0.03
MOST_USD = 0.05  # no run may spend more, whatever PAID_BUDGET_USD says

# USD per million tokens. Claude Haiku 5.5 has two rate cards, chosen by the prompt's length:
# up to 100K tokens, and longer. Cache reads are 0.1x the card's input rate, 5-minute writes
# 1.25x and 1-hour writes 2x; the longer card's cache rates are those multiples of its $0.50.
CARDS: dict[str, dict[str, float]] = {
    "up_to_100k": {
        "input": 0.10,
        "output": 0.50,
        "cache_read": 0.01,
        "cache_write_5m": 0.125,
        "cache_write_1h": 0.20,
    },
    "over_100k": {
        "input": 0.50,
        "output": 2.50,
        "cache_read": 0.05,
        "cache_write_5m": 0.625,
        "cache_write_1h": 1.00,
    },
}
PRICE_SOURCE = (
    "The Claude API reference in the claude-api skill: its Current Models table (cached "
    "2026-11-03) gives Claude Haiku 5.5 $0.10 input and $0.50 output per million tokens for "
    "prompts up to 100K tokens, $0.50 and $2.50 beyond; shared/model-migration.md (Migrating to "
    "Claude Haiku 5.5): two rate cards chosen by prompt length, cache reads 0.1x the input "
    "rate, 5-minute cache writes 1.25x, 1-hour cache writes 2x; shared/prompt-caching.md:144: "
    "the same cache multiples. The over-100K cache rates are derived from those multiples. "
    "To be checked again on the day of the run."
)

# ---- the cache check's conversation ---------------------------------------------------------

_PRODUCTS = (
    ("USB-C cable", 4.00, "cables"),
    ("HDMI cable", 6.00, "cables"),
    ("USB hub", 19.00, "cables"),
    ("laptop stand", 29.00, "desk"),
    ("monitor arm", 49.00, "desk"),
    ("desk lamp", 18.50, "lighting"),
    ("wireless mouse", 15.00, "input"),
    ("keyboard", 35.00, "input"),
    ("webcam", 39.00, "video"),
    ("headset", 45.00, "audio"),
    ("notebook", 3.50, "paper"),
    ("whiteboard marker", 1.20, "paper"),
    ("sticky notes", 2.40, "paper"),
    ("stapler", 7.80, "paper"),
    ("printer paper, 500 sheets", 5.60, "paper"),
    ("toner cartridge", 64.00, "printing"),
    ("power strip", 12.00, "power"),
    ("phone charger", 11.00, "power"),
    ("ergonomic chair", 189.00, "furniture"),
    ("filing cabinet", 120.00, "furniture"),
)
_VARIANTS = (("standard", 1.0), ("large", 1.25), ("compact", 0.9), ("premium", 1.6))
_RULES = (
    "Quote every price in US dollars with two decimals, and say whether it is per unit or per pack.",
    "Look a price up before you quote it; the catalog above is the only price list.",
    "A pack of five costs four and a half times the unit price; never offer another pack size.",
    "Orders above $500 ship free; below that, shipping is $7.50 per order, whatever its size.",
    "Never promise a delivery date: give the number of days the catalog lists for each item.",
    "When two items match a request, name both with their SKUs and let the customer choose.",
    "Refuse to discount; point to the pack price when someone asks for a better deal.",
    "If an item is not in the catalog, say so plainly and suggest the closest one that is.",
    "Keep answers to three sentences unless the customer asks for a list.",
    "Totals are the unit price times the quantity, plus shipping; show the arithmetic once.",
    "Taxes are added at checkout, so never include them in a quote.",
    "Every quote is valid until the end of the day; say so when a customer asks how long.",
    "Returns are free within thirty days for unopened items; opened items cannot be returned.",
    "Business customers may ask for an invoice; tell them it comes by email after checkout.",
    "When asked to run the opening checklist, call next_step once per reply, with the step "
    "numbers in order, and say nothing else.",
)
CHECKLIST = (
    "Run the opening checklist: call next_step with step 1. After each result, call next_step "
    "with the next step number. One call per reply."
)


def static_system(run_id: str) -> str:
    """The cache check's system prompt: the same in every call of one run, and new in each
    run (``run_id`` opens it), so the run's first call finds no entry an earlier run wrote."""
    lines = [
        f"Price desk handbook, run {run_id}.",
        "",
        "You staff the price desk of an office-supply shop. Customers ask what things cost; "
        "you answer from the catalog below and follow the rules after it.",
        "",
        "Catalog (unit prices in US dollars):",
    ]
    variants = itertools.product(_PRODUCTS, _VARIANTS)
    for n, ((name, price, category), (variant, factor)) in enumerate(variants):
        unit = round(price * factor, 2)
        lines.append(
            f"- SKU {1000 + n}: {name}, {variant}: ${unit:.2f} each; a pack of five "
            f"${unit * 4.5:.2f}; ships in {n % 3 + 1} day(s); category {category}."
        )
    lines += ["", "Rules:"]
    lines += [f"{n}. {rule}" for n, rule in enumerate(_RULES, 1)]
    return "\n".join(lines)


@tool
def next_step(step: int) -> str:
    """Record that one step of the opening checklist is done."""
    return f"step {step} recorded"


# ---- the probe's conversation -----------------------------------------------------------

PROBE_SYSTEM = (
    "You are the price desk of a small office-supply shop. Look prices up with get_price; "
    "never guess one. Keep answers short."
)
PROBE_FIRST = "Hi! I'm ordering for our office: USB-C cables, a laptop stand and a desk lamp."
PROBE_ASK = (
    "Start with the cables: what would five USB-C cables cost? Look up the unit price with "
    "get_price, then work out the total."
)
PROBE_SUMMARY = (
    "Summary of the conversation so far: the customer is ordering office supplies (USB-C "
    "cables, a laptop stand and a desk lamp) and asked what five USB-C cables cost; the "
    "assistant is looking up the unit price with get_price."
)
PROBE_RESULT = "4.00"
PRICE_TOOL = ToolSchema(
    name="get_price",
    description="The unit price of an item, in US dollars.",
    parameters={
        "type": "object",
        "properties": {"item": {"type": "string", "description": "the item's name"}},
        "required": ["item"],
    },
)
_CONVERSATION_400 = re.compile(r"bound to a different conversation|cannot be modified")

# ---- never a key in what leaves --------------------------------------------------------------

_TOKEN_SHAPE = re.compile(r"sk-ant-[A-Za-z0-9_\-+/=%\\]{8,}")


def secret_forms(*secrets: str | None) -> tuple[str, ...]:
    """Every way a credential can show up in text: as is, JSON-escaped and percent-encoded.
    Longest first, so a shorter form never splits a longer one."""
    forms: set[str] = set()
    for secret in secrets:
        value = (secret or "").strip()
        if len(value) >= 8:
            forms |= {
                value,
                json.dumps(value)[1:-1],
                value.replace("/", "\\/"),
                urllib.parse.quote(value, safe=""),
                urllib.parse.quote_plus(value),
            }
    return tuple(sorted(forms, key=len, reverse=True))


def scrub(text: str, forms: Sequence[str]) -> str:
    """``text`` without any form of a credential, nor anything shaped like an Anthropic key."""
    for form in forms:
        text = text.replace(form, "***")
    return _TOKEN_SHAPE.sub("***", text)


# ---- prices ---------------------------------------------------------------------------------


def card_for(prompt_tokens: int) -> str:
    """The rate card a call is priced on: by the length of its whole prompt."""
    return "over_100k" if prompt_tokens > LONG_PROMPT else "up_to_100k"


def _count(value: Any) -> int:
    return value if type(value) is int and value >= 0 else 0


def usage_cost(
    usage: dict[str, Any], ttl: str | None, *, output_tokens: int | None = None
) -> tuple[float, str]:
    """USD for one call from the usage the API returned, and the rate card it was priced on.

    The prompt is ``input_tokens`` + ``cache_read_input_tokens`` +
    ``cache_creation_input_tokens``. Writes are priced by ``usage.cache_creation``'s split
    into 5-minute and 1-hour entries; without the split, all at the request's ``ttl``.
    ``output_tokens`` replaces the reported count (a reply that broke off: its worst case)."""
    fresh = _count(usage.get("input_tokens"))
    read = _count(usage.get("cache_read_input_tokens"))
    write = _count(usage.get("cache_creation_input_tokens"))
    output = _count(usage.get("output_tokens")) if output_tokens is None else output_tokens
    split = usage.get("cache_creation")
    five = hour = -1
    if isinstance(split, dict):
        five = _count(split.get("ephemeral_5m_input_tokens"))
        hour = _count(split.get("ephemeral_1h_input_tokens"))
    if five + hour != write:
        five, hour = (0, write) if ttl == "1h" else (write, 0)
    card = card_for(fresh + read + write)
    rates = CARDS[card]
    usd = (
        fresh * rates["input"]
        + read * rates["cache_read"]
        + five * rates["cache_write_5m"]
        + hour * rates["cache_write_1h"]
        + output * rates["output"]
    ) / 1_000_000
    return usd, card


def worst_case(prompt_tokens: int, max_tokens: int, ttl: str | None) -> float:
    """The most a call can cost: every prompt token at the dearer of input and a cache write
    at ``ttl``, and every output token it may write."""
    rates = CARDS[card_for(prompt_tokens)]
    rate_in = rates["input"]
    if ttl is not None:
        rate_in = max(rate_in, rates["cache_write_1h" if ttl == "1h" else "cache_write_5m"])
    return (prompt_tokens * rate_in + max_tokens * rates["output"]) / 1_000_000


def meshloop_price(ttl: str) -> Price:
    """The ``Price`` the Agent gets: both rate cards, with the write rate for ``ttl``."""

    def rates(card: str) -> dict[str, float]:
        kinds = ("input", "output", "cache_read")
        return {kind: CARDS[card][kind] for kind in kinds} | {
            "cache_write": CARDS[card][f"cache_write_{ttl}"]
        }

    longer = PriceTier(above_input_tokens=LONG_PROMPT, **rates("over_100k"))
    return Price(**rates("up_to_100k"), tiers=(longer,))


# ---- what was sent, and what came back -------------------------------------------------------


def _ttl_of(body: dict[str, Any]) -> str | None:
    """The cache lifetime a request asked for, or None when it caches nothing."""
    marks = [body.get("cache_control")]
    system = body.get("system")
    if isinstance(system, list) and system and isinstance(system[-1], dict):
        marks.append(system[-1].get("cache_control"))
    for mark in marks:
        if isinstance(mark, dict) and mark.get("type") == "ephemeral":
            return "1h" if mark.get("ttl") == "1h" else "5m"
    return None


def _block_types(content: Any) -> str:
    if isinstance(content, str):
        return "text"
    if isinstance(content, list):
        return ",".join(str(b.get("type")) if isinstance(b, dict) else "?" for b in content)
    return "?"


def sent_summary(body: dict[str, Any], beta: str | None, path: str, size: int) -> dict[str, Any]:
    """What a request asked for, without its text: the settings, and each message's role and
    block types. Signatures, prompts and tool results stay out of the JSON."""
    system = body.get("system")
    blocks = system if isinstance(system, list) else []
    last = blocks[-1] if blocks and isinstance(blocks[-1], dict) else {}
    tools = body.get("tools") if isinstance(body.get("tools"), list) else []
    messages = body.get("messages") if isinstance(body.get("messages"), list) else []
    output_config = body.get("output_config")
    return {
        "path": path,
        "anthropic_beta": beta,
        "model": body.get("model"),
        "max_tokens": body.get("max_tokens"),
        "stream": body.get("stream"),
        "thinking": body.get("thinking"),
        "effort": output_config.get("effort") if isinstance(output_config, dict) else None,
        "tool_choice": body.get("tool_choice"),
        "cache_control": body.get("cache_control"),
        "system_cache_control": last.get("cache_control"),
        "system_chars": sum(len(str(b.get("text", ""))) for b in blocks if isinstance(b, dict)),
        "tools": [t.get("name") for t in tools if isinstance(t, dict)],
        "messages": [
            f"{m.get('role')}:{_block_types(m.get('content'))}"
            for m in messages
            if isinstance(m, dict)
        ],
        "body_bytes": size,
    }


@dataclass
class Exchange:
    """One HTTP request and its reply, as the recording transport saw them.

    ``body`` and ``error_message`` stay in memory (the probe needs them) and are never
    written: the JSON gets ``sent`` (a summary) and the error's type only."""

    n: int
    step: str
    body: bytes
    sent: dict[str, Any]
    max_tokens: int
    ttl: str | None
    state: str = "sending"  # sending, answered, broken (no whole reply), not_sent
    status: int | None = None
    request_id: str | None = None
    diagnosis: str | None = None
    started: bool = False  # message_start arrived: the API took the request
    complete: bool = False  # message_stop arrived
    usage: dict[str, Any] = field(default_factory=dict)
    transformations: list[Any] | None = None  # None: the response had no such key
    stop_reason: str | None = None
    blocks: list[str] = field(default_factory=list)
    error_type: str | None = None
    error_message: str | None = None

    def finish(self, status: int, headers: httpx2.Headers, raw: bytes) -> None:
        self.state, self.status = "answered", status
        self.request_id = headers.get("request-id")
        self.diagnosis = headers.get(PREFIX_HEADER)
        text = raw.decode("utf-8", errors="replace")
        if "text/event-stream" in headers.get("content-type", ""):
            for line in text.splitlines():
                if line.startswith("data:"):
                    try:
                        event = json.loads(line[5:].strip())
                    except ValueError:
                        continue
                    if isinstance(event, dict):
                        self._event(event)
            return
        try:
            body = json.loads(text)
        except ValueError:
            return
        if not isinstance(body, dict):
            return
        error = body.get("error")
        if isinstance(error, dict):
            self._error(error)
        elif body.get("type") == "message":  # a reply that was not streamed
            self.started = self.complete = True
            if isinstance(body.get("usage"), dict):
                self.usage = dict(body["usage"])
            if "input_transformations" in body:
                self.transformations = list(body.get("input_transformations") or [])
            self.stop_reason = body.get("stop_reason")
            content = body.get("content")
            if isinstance(content, list):
                self.blocks = [str(b.get("type")) for b in content if isinstance(b, dict)]

    def _event(self, event: dict[str, Any]) -> None:
        kind = event.get("type")
        if kind == "message_start":
            message = event.get("message")
            message = message if isinstance(message, dict) else {}
            self.started = True
            if isinstance(message.get("usage"), dict):
                self.usage = dict(message["usage"])
            if "input_transformations" in message:
                self.transformations = list(message.get("input_transformations") or [])
        elif kind == "content_block_start":
            block = event.get("content_block")
            self.blocks.append(str(block.get("type")) if isinstance(block, dict) else "?")
        elif kind == "message_delta":
            usage = event.get("usage")
            if isinstance(usage, dict):  # cumulative counts: each replaces the last
                self.usage.update({k: v for k, v in usage.items() if v is not None})
            delta = event.get("delta")
            if isinstance(delta, dict) and isinstance(delta.get("stop_reason"), str):
                self.stop_reason = delta["stop_reason"]
            if "input_transformations" in event:  # sent again after a mid-stream fallback
                self.transformations = list(event.get("input_transformations") or [])
        elif kind == "message_stop":
            self.complete = True
        elif kind == "error":
            error = event.get("error")
            self._error(error if isinstance(error, dict) else {})

    def _error(self, error: dict[str, Any]) -> None:
        kind, message = error.get("type"), error.get("message")
        self.error_type = kind if isinstance(kind, str) else None
        self.error_message = message if isinstance(message, str) else None

    @property
    def prompt_tokens(self) -> int | None:
        if not self.started or "input_tokens" not in self.usage:
            return None
        return sum(
            _count(self.usage.get(k))
            for k in ("input_tokens", "cache_read_input_tokens", "cache_creation_input_tokens")
        )

    def worst_case(self) -> float:
        return worst_case(len(self.body) + SLACK_TOKENS, self.max_tokens, self.ttl)

    def cost(self) -> tuple[float, str, str | None]:
        """USD for this exchange, how it was counted, and the rate card."""
        if self.state == "not_sent":
            return 0.0, "not_sent", None
        if self.state != "answered":  # no whole reply: it may have run in full
            return self.worst_case(), "worst_case", None
        if self.status != 200 or not self.started:
            return 0.0, "not_billed", None  # an error before the API took the request
        if self.complete and "input_tokens" in self.usage and "output_tokens" in self.usage:
            usd, card = usage_cost(self.usage, self.ttl)
            return usd, "usage", card
        if "input_tokens" in self.usage:  # it broke off: the prompt as counted, all output
            usd, card = usage_cost(self.usage, self.ttl, output_tokens=self.max_tokens)
            return usd, "usage_with_worst_output", card
        return self.worst_case(), "worst_case", None

    def to_json(self) -> dict[str, Any]:
        usd, billed_as, card = self.cost()
        return {
            "n": self.n,
            "step": self.step,
            "sent": self.sent,
            "state": self.state,
            "status": self.status,
            "request_id": self.request_id,
            "complete": self.complete,
            "stop_reason": self.stop_reason,
            "blocks": self.blocks,
            "usage": self.usage or None,
            "prompt_tokens": self.prompt_tokens,
            "input_transformations": self.transformations,
            "diagnosis_header": self.diagnosis,
            "error_type": self.error_type,
            "billed_as": billed_as,
            "rate_card": card,
            "cost_usd": usd,
        }


class Ledger:
    """Every exchange of the run, in order. ``step`` names the part of the run that sends the
    next one."""

    def __init__(self) -> None:
        self.exchanges: list[Exchange] = []
        self.step = "start"

    def open(self, request: httpx2.Request, body: bytes) -> Exchange:
        try:
            payload = json.loads(body) if body else {}
        except ValueError:
            payload = {}
        payload = payload if isinstance(payload, dict) else {}
        path = request.url.raw_path.decode("ascii", errors="replace")
        beta = request.headers.get("anthropic-beta")
        max_tokens = payload.get("max_tokens")
        exchange = Exchange(
            n=len(self.exchanges) + 1,
            step=self.step,
            body=body,
            sent=sent_summary(payload, beta, path, len(body)),
            max_tokens=max_tokens if type(max_tokens) is int and max_tokens > 0 else 128_000,
            ttl=_ttl_of(payload),
        )
        self.exchanges.append(exchange)
        return exchange

    def cost(self) -> float:
        return sum(e.cost()[0] for e in self.exchanges)

    def since(self, start: int) -> list[Exchange]:
        return self.exchanges[start:]


_REWRAPPED = (b"content-encoding", b"content-length", b"transfer-encoding")


class Recorder(httpx2.AsyncBaseTransport):
    """An ``httpx2`` transport that hands each request to ``inner`` and records it, and its
    whole reply, in the ledger. The reply is read in full before the SDK sees it (the replies
    here are short), then handed on decoded, so the SDK reads exactly the recorded bytes."""

    def __init__(self, inner: httpx2.AsyncBaseTransport, ledger: Ledger) -> None:
        self.inner, self.ledger = inner, ledger

    async def handle_async_request(self, request: httpx2.Request) -> httpx2.Response:
        body = await request.aread()
        exchange = self.ledger.open(request, body)
        try:
            response = await self.inner.handle_async_request(request)
        except (httpx2.ConnectError, httpx2.ConnectTimeout):
            exchange.state = "not_sent"  # no connection: nothing reached the API
            raise
        except BaseException:
            exchange.state = "broken"
            raise
        try:
            raw = await response.aread()
        except BaseException:
            exchange.state = "broken"
            raise
        finally:
            await response.aclose()
        exchange.finish(response.status_code, response.headers, raw)
        headers = [(k, v) for k, v in response.headers.raw if k.lower() not in _REWRAPPED]
        return httpx2.Response(response.status_code, headers=headers, content=raw, request=request)

    async def aclose(self) -> None:
        await self.inner.aclose()


class Collector(logging.Handler):
    """Keeps every warning logged during the run, scrubbed, for the JSON and the summary."""

    def __init__(self, forms: Sequence[str]) -> None:
        super().__init__(level=logging.WARNING)
        self.forms = forms
        self.records: list[dict[str, str]] = []

    def emit(self, record: logging.LogRecord) -> None:
        try:
            message = record.getMessage()
        except Exception:  # a record whose arguments do not fit its format
            message = str(record.msg)
        self.records.append({"logger": record.name, "message": scrub(message, self.forms)})


class OverBudget(Exception):
    """The next request's worst case does not fit in what is left of the budget."""


@dataclass
class Context:
    dry_run: bool
    key: str
    budget: float
    ttl: str
    fake: FakeAPI | None
    forms: tuple[str, ...]
    collector: Collector
    run_id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    ledger: Ledger = field(default_factory=Ledger)
    conversation: tuple[Message, ...] = ()  # what the cache check's calls said, for the layouts

    def transport(self) -> Recorder:
        """A new recording transport, over the network or over the fake."""
        if self.fake is not None:
            inner: httpx2.AsyncBaseTransport = httpx2.MockTransport(self.fake.handler)
        else:
            inner = httpx2.AsyncHTTPTransport()
        return Recorder(inner, self.ledger)

    def describe(self, exc: BaseException | None) -> str | None:
        if exc is None:
            return None
        return scrub(f"{type(exc).__name__}: {exc}", self.forms)[:600]

    def check_fits(self, worst: float, what: str) -> None:
        spent = self.ledger.cost()
        if spent + worst > self.budget:
            raise OverBudget(
                f"{what}: ${spent:.6f} spent and a worst case of ${worst:.6f} would pass the "
                f"budget of ${self.budget:.6f}, so it was not sent"
            )


# ---- 1. the cache check ----------------------------------------------------------------------


async def cache_check(ctx: Context, price: Price) -> dict[str, Any]:
    ctx.ledger.step = "cache"
    system = static_system(ctx.run_id)
    provider = AnthropicProvider(
        api_key=ctx.key,
        base_url=BASE_URL,
        cache=ctx.ttl,
        transport=ctx.transport(),
        timeout_s=120,
        max_retries=RETRIES,
    )
    agent = Agent(
        MODEL,
        provider=provider,
        system=system,
        tools=[next_step],
        tool_choice="required",  # a forced call skips thinking on Haiku 5.5: short replies
        reset_tool_choice=False,  # forced on every call: the check compares like with like
        parallel_tool_calls=False,
        max_turns=3,
        max_output_tokens=256,
        reasoning_effort="low",
        budget_usd=ctx.budget,
        prices={MODEL: price},
    )
    try:
        result = await agent.arun(CHECKLIST)
    finally:
        await provider.aclose()  # the Agent leaves a provider it did not make open
    ctx.conversation = result.messages
    events = [e for e in result.events if isinstance(e, ModelResponded)]
    calls = [e for e in ctx.ledger.exchanges if e.step == "cache" and e.complete]
    rows = []
    for k, exchange in enumerate(calls, 1):
        prompt = exchange.prompt_tokens or 0
        read = _count(exchange.usage.get("cache_read_input_tokens"))
        row: dict[str, Any] = {
            "call": k,
            "exchange": exchange.n,
            "usage": exchange.usage,
            "prompt_tokens": prompt,
            "read_ratio": read / prompt if prompt else 0.0,
            "cost_usd": exchange.cost()[0],
        }
        if k <= len(events):
            event = events[k - 1]
            row["meshloop"] = {
                "usage": event.usage.model_dump() if event.usage is not None else None,
                "cost_usd": event.cost_usd,
                "cache_safe": event.cache_safe,
                "finish_reason": event.finish_reason,
            }
        rows.append(row)
    first = calls[0].usage if calls else {}
    static_prefix = _count(first.get("cache_read_input_tokens")) + _count(
        first.get("cache_creation_input_tokens")
    )
    later = rows[1:]
    lowest = min((r["read_ratio"] for r in later), default=0.0)
    warned = [
        r["message"]
        for r in ctx.collector.records
        if r["logger"].startswith("meshloop") and r["message"].startswith("prompt cache:")
    ]
    verdicts = {
        "three_calls": len(calls) == 3 and len(events) == 3,
        "call_1_wrote_the_prefix": _count(first.get("cache_creation_input_tokens"))
        >= CACHE_MINIMUM,
        "later_calls_read_the_static_prefix": bool(later)
        and all(_count(r["usage"].get("cache_read_input_tokens")) >= static_prefix for r in later),
        "read_ratio_at_least_0.9": bool(later) and lowest >= READ_RATIO_BAR,
        "no_cache_miss_warning": not warned,
    }
    meshloop_usd = sum(e.cost_usd for e in events if e.cost_usd is not None)
    script_usd = sum(r["cost_usd"] for r in rows)
    return {
        "how": (
            "An Agent on claude-haiku-5-5 through meshloop's AnthropicProvider (cache="
            f"{ctx.ttl!r}): a static system prompt and one tool, every reply a forced tool "
            "call, max_turns 3, so exactly three calls of one conversation. The static prefix "
            "is what call 1 cached (tools, system prompt, first user message); calls 2 and 3 "
            "must read at least that much, and reads must be at least 0.9 of their prompts."
        ),
        "run_id": ctx.run_id,
        "system_prompt_chars": len(system),
        "first_message": CHECKLIST,
        "settings": {
            "tools": ["next_step"],
            "tool_choice": "required",
            "parallel_tool_calls": False,
            "max_turns": 3,
            "max_output_tokens": 256,
            "reasoning_effort": "low",
            "cache": ctx.ttl,
        },
        "agent": {
            "stop_reason": str(result.stop_reason),
            "turns": result.turns,
            "error": scrub(result.error, ctx.forms) if result.error else None,
            "cost_usd": result.cost_usd,
        },
        "calls": rows,
        "static_prefix_tokens": static_prefix,
        "read_ratio": {
            **{f"call_{r['call']}": r["read_ratio"] for r in later},
            "lowest_from_call_2": lowest,
            "bar": READ_RATIO_BAR,
        },
        "verdicts": verdicts,
        "cache_miss_warnings": warned,
        "informational": {
            "call_1_was_cold": bool(calls) and _count(first.get("cache_read_input_tokens")) == 0,
            "later_calls_cache_safe": [r.get("meshloop", {}).get("cache_safe") for r in later],
            "meshloop_cost_usd": meshloop_usd,
            "script_cost_usd": script_usd,
            "meshloop_cost_agrees": math.isclose(
                meshloop_usd, script_usd, rel_tol=1e-9, abs_tol=1e-12
            ),
        },
        "passed": all(verdicts.values()),
    }


# ---- 2. the layouts -------------------------------------------------------------------------

# Where a line that changes on every call goes, in the system prompt of call ``n``.
LAYOUTS: dict[str, Callable[[str, int], str]] = {
    "changes_at_the_start_of_system": lambda system, n: f"This is call {n}.\n\n{system}",
    "changes_at_the_end_of_system": lambda system, n: f"{system}\n\nThis is call {n}.",
}
MESHLOOP_LAYOUT = "nothing_changes_before_the_end"  # what an Agent sends: the cache check's calls


def prompts_of(conversation: Sequence[Message]) -> list[list[Message]]:
    """What came after the system prompt in each call of ``conversation``: all before a reply.
    Replies go without their ``provider_state``: a layout has another system prompt, and
    reasoning is bound to the one it was written under. (Forced tool calls carry none.)"""
    said: list[Message] = []
    prompts = []
    for message in conversation:
        if isinstance(message, AssistantMessage):
            prompts.append(list(said))
            message = message.model_copy(update={"provider_state": None})
        if not isinstance(message, SystemMessage):
            said.append(message)
    return prompts


def layout_result(usages: Sequence[dict[str, Any]], ttl: str) -> dict[str, Any]:
    """What a layout's prompts cost, and what the same tokens cost with no cache. Output tokens
    are left out: a reply's length has nothing to do with the layout."""
    paid = uncached = read = prompt = 0.0
    for usage in usages:
        usd, card = usage_cost(usage, ttl, output_tokens=0)
        cached = _count(usage.get("cache_read_input_tokens"))
        written = _count(usage.get("cache_creation_input_tokens"))
        tokens = _count(usage.get("input_tokens")) + cached + written
        paid += usd
        uncached += tokens * CARDS[card]["input"] / 1_000_000
        read += cached
        prompt += tokens
    return {
        "calls": len(usages),
        "prompt_tokens": int(prompt),
        "cache_read_tokens": int(read),
        "hit_rate": read / prompt if prompt else 0.0,
        "prompt_usd": paid,
        "prompt_usd_without_a_cache": uncached,
        "saving": 1 - paid / uncached if uncached else 0.0,  # below 0: the cache cost extra
    }


async def layout_check(ctx: Context) -> dict[str, Any]:
    """Send the cache check's conversation again under each of ``LAYOUTS``."""
    ctx.ledger.step = "layouts"
    record: dict[str, Any] = {
        "how": (
            "The cache check's three calls, sent again with one line of the system prompt that "
            "is different in each call, at its start or at its end; the same tools, settings and "
            "messages. Each layout has a run id of its own, so its first call is cold. "
            f"{MESHLOOP_LAYOUT} is the cache check itself. saving: the part of the prompts' "
            "uncached price that the cache saved."
        ),
        "layouts": {},
    }
    prompts = prompts_of(ctx.conversation)
    own = [e.usage for e in ctx.ledger.exchanges if e.step == "cache" and e.complete]
    record["layouts"][MESHLOOP_LAYOUT] = layout_result(own, ctx.ttl)
    if len(prompts) != 3 or len(own) != 3:
        record["skipped"] = "the cache check did not make three calls, so there is none to repeat"
    else:
        provider = AnthropicProvider(
            api_key=ctx.key,
            base_url=BASE_URL,
            cache=ctx.ttl,
            transport=ctx.transport(),
            timeout_s=120,
            max_retries=RETRIES,
        )
        try:
            for name, place in LAYOUTS.items():
                usages = await _send_layout(ctx, provider, name, place, prompts)
                record["layouts"][name] = layout_result(usages, ctx.ttl)
        except (OverBudget, ProviderError) as exc:
            record["skipped"] = ctx.describe(exc)
        finally:
            await provider.aclose()
    record["verdicts"] = layout_verdicts(record["layouts"])
    record["passed"] = all(record["verdicts"].values())
    return record


async def _send_layout(
    ctx: Context,
    provider: AnthropicProvider,
    name: str,
    place: Callable[[str, int], str],
    prompts: Sequence[Sequence[Message]],
) -> list[dict[str, Any]]:
    system = static_system(f"{ctx.run_id}-{name}")
    start = len(ctx.ledger.exchanges)
    for n, messages in enumerate(prompts, 1):
        request = ModelRequest(
            model=MODEL,
            messages=(SystemMessage(content=place(system, n)), *messages),
            tools=(next_step.schema,),
            max_output_tokens=256,
            reasoning_effort="low",
            tool_choice="required",
            parallel_tool_calls=False,
        )
        once = worst_case(len(render(request)) + SLACK_TOKENS, 256, ctx.ttl)
        ctx.check_fits(once * (1 + RETRIES), f"layout {name}, call {n}")
        await provider.complete(request)
    return [e.usage for e in ctx.ledger.since(start) if e.complete]


def layout_verdicts(layouts: dict[str, dict[str, Any]]) -> dict[str, bool]:
    own = layouts[MESHLOOP_LAYOUT]
    others = [layouts[name] for name in LAYOUTS if name in layouts]
    return {
        "every_layout_made_three_calls": len(others) == len(LAYOUTS)
        and all(layout["calls"] == 3 for layout in (own, *others)),
        "meshloop_layout_saves_money": own["saving"] > 0,
        "meshloop_layout_is_the_cheapest": bool(others)
        and all(own["saving"] > layout["saving"] for layout in others),
    }


# ---- 3. the preserved-thinking probe ----------------------------------------------------------


def signed_thinking(message: AssistantMessage) -> int:
    """How many thinking blocks with a signature a reply carries, as meshloop stored them."""
    state = message.provider_state
    if state is None:
        return 0
    try:
        blocks = json.loads(state.data)
    except ValueError:
        return 0
    return sum(
        1
        for b in blocks
        if isinstance(b, dict) and b.get("type") == "thinking" and b.get("signature")
    )


def parse_header(value: str) -> dict[str, str]:
    """``key=value; key=value``, the diagnosis header's form."""
    fields = {}
    for part in value.split(";"):
        if "=" in part:
            name, _, text = part.partition("=")
            fields[name.strip()] = text.strip()
    return fields


def outcome(exchanges: list[Exchange], error: BaseException | None, ctx: Context) -> dict[str, Any]:
    """What one probe request got: a 400 (its status and error type), or what the check did
    to its thinking blocks, as the response lists it."""
    if not exchanges:
        return {"outcome": "not_sent", "error": ctx.describe(error)}
    last = exchanges[-1]
    result: dict[str, Any] = {
        "exchanges": [e.n for e in exchanges],
        "status": last.status,
        "request_id": last.request_id,
    }
    if last.state != "answered":
        result.update(outcome="no_reply", error=ctx.describe(error))
    elif last.status != 200:
        result.update(
            outcome="rejected",
            error_type=last.error_type,
            # From the message, which is not kept: does it name the conversation check?
            conversation_check_400=bool(
                last.status == 400
                and last.error_message
                and _CONVERSATION_400.search(last.error_message)
            ),
        )
    else:
        entries = last.transformations
        listed = [t for t in entries or [] if isinstance(t, dict)]
        dropped = [t for t in listed if t.get("type") == "thinking_dropped"]
        allowed = [t for t in listed if t.get("type") == "thinking_mismatch_allowed"]
        if entries is None:
            kind = "no_input_transformations"  # the beta header did not reach the check
        else:
            kind = "dropped" if dropped else "allowed" if allowed else "clean"
        result.update(
            outcome=kind,
            input_transformations=entries,
            dropped_blocks=len(dropped),
            dropped_by_reason=dict(Counter(str(t.get("reason")) for t in dropped)),
            allowed_blocks=len(allowed),
            stop_reason=last.stop_reason,
            blocks=last.blocks,
            usage=last.usage,
        )
    if last.diagnosis is not None:
        result["diagnosis_header"] = {
            "name": PREFIX_HEADER,
            "value": last.diagnosis,
            "fields": parse_header(last.diagnosis),
        }
    return result


class Prober:
    """Sends the probe's requests: through meshloop's provider, and arm B with the SDK."""

    def __init__(self, ctx: Context, client: Any, provider: AnthropicProvider) -> None:
        self.ctx, self.client, self.provider = ctx, client, provider

    async def ask(
        self,
        step: str,
        messages: Sequence[Message],
        *,
        max_output_tokens: int,
        effort: str,
        tool_choice: str | None = None,
        parallel_tool_calls: bool | None = None,
    ) -> tuple[ModelResponse | None, dict[str, Any], list[Exchange]]:
        request = ModelRequest(
            model=MODEL,
            messages=tuple(messages),
            tools=(PRICE_TOOL,),
            max_output_tokens=max_output_tokens,
            reasoning_effort=effort,
            tool_choice=tool_choice,
            parallel_tool_calls=parallel_tool_calls,
        )
        # As the Agent reserves a call: the request's bytes bound its tokens, plus slack; and
        # each attempt the provider may make can be billed.
        once = worst_case(len(render(request)) + SLACK_TOKENS, max_output_tokens, self.ctx.ttl)
        self.ctx.check_fits(once * (1 + RETRIES), step)
        self.ctx.ledger.step = step
        start = len(self.ctx.ledger.exchanges)
        response: ModelResponse | None = None
        error: BaseException | None = None
        try:
            response = await self.provider.complete(request)
        except ProviderError as exc:
            error = exc
        exchanges = self.ctx.ledger.since(start)
        return response, outcome(exchanges, error, self.ctx), exchanges

    async def drop_block(self, arm_a: Exchange) -> tuple[dict[str, Any], list[Exchange]]:
        """Arm B: arm A's body as it was sent, with ``block_binding`` inside ``thinking``, by
        ``client.beta.messages.create`` and its ``betas=`` (meshloop's provider cannot send
        the field). It is not streamed: the reference's probe sends with ``stream`` off unless
        asked, and says the diagnosis header can be missed on a streamed response."""
        import anthropic

        step = "probe: arm B, drop_block (the anthropic SDK)"
        self.ctx.check_fits(arm_a.worst_case() * (1 + RETRIES), step)
        params = json.loads(arm_a.body)
        params.pop("stream", None)
        thinking = dict(params.get("thinking") or {"type": "adaptive"})
        thinking["block_binding"] = {"prefix_mismatch_behavior": "drop_block"}
        params["thinking"] = thinking
        self.ctx.ledger.step = step
        start = len(self.ctx.ledger.exchanges)
        error: BaseException | None = None
        try:
            await self.client.with_options(max_retries=RETRIES).beta.messages.create(
                **params, betas=[BINDING_BETA]
            )
        except anthropic.APIError as exc:  # the transport recorded what came back
            error = exc
        exchanges = self.ctx.ledger.since(start)
        return outcome(exchanges, error, self.ctx), exchanges


def _compared(body: bytes) -> Any:
    """A request body without ``thinking`` and ``stream``, the two fields arm B changes, both
    outside the prefix the conversation check compares."""
    payload = json.loads(body)
    if isinstance(payload, dict):
        payload.pop("thinking", None)
        payload.pop("stream", None)
    return payload


async def thinking_probe(ctx: Context) -> dict[str, Any]:
    import anthropic

    ctx.ledger.step = "probe"
    client = anthropic.AsyncAnthropic(
        api_key=ctx.key,
        base_url=BASE_URL,
        max_retries=0,
        timeout=120.0,
        default_headers={"anthropic-beta": BINDING_BETA},
        http_client=anthropic.DefaultAsyncHttpxClient(transport=ctx.transport()),
    )
    provider = AnthropicProvider(client=client, cache=ctx.ttl, max_retries=RETRIES)
    record: dict[str, Any] = {
        "how": (
            "A conversation of the model's own: a first turn (effort low), then a tool round "
            "(effort max, get_price) whose reply must carry a signed thinking block. Replays "
            "are capped at max_tokens 16 with tool_choice none: the check decides before any "
            "output. control: the tool round replayed with no edit. arm A: the request after a "
            "keep-tail edit, thinking as meshloop sends it. arm B: arm A's body with "
            "block_binding drop_block, not streamed. Every request carries the beta header."
        ),
        "edit": (
            "keep-tail: messages[0:3] (the first user message, the first reply and the user "
            "message that asked for the tool round) replaced by one summary user message; the "
            "tool round (the reply with its signed thinking block and tool call, and the tool "
            "result) kept verbatim"
        ),
        "beta_header": BINDING_BETA,
        "sent_through": {
            "first_turn, tool_round, control, arm_a": (
                "meshloop's AnthropicProvider, client= an anthropic.AsyncAnthropic whose "
                "default_headers carry the beta header (the provider has no setting for it)"
            ),
            "arm_b": (
                "the anthropic SDK directly, client.beta.messages.create(..., thinking=..., "
                "betas=[...]), not streamed (the reference's probe keeps stream off, and the "
                "diagnosis header can be missed on a streamed response), because meshloop's "
                "AnthropicProvider cannot send thinking.block_binding"
            ),
        },
        "tool_round": [],
    }
    prober = Prober(ctx, client, provider)
    try:
        await _probe(prober, record)
    except OverBudget as exc:
        record["skipped"] = str(exc)
    finally:
        await client.close()
    return record


async def _probe(prober: Prober, record: dict[str, Any]) -> None:
    system = SystemMessage(content=PROBE_SYSTEM)
    first, ask = UserMessage(content=PROBE_FIRST), UserMessage(content=PROBE_ASK)
    # No tool call here: one would need its result before the next user message. tool_choice
    # is outside what the check compares, so the turns may differ in it.
    reply, record["first_turn"], _ = await prober.ask(
        "probe: first turn",
        [system, first],
        max_output_tokens=1024,
        effort="low",
        tool_choice="none",
    )
    if reply is None:
        record["skipped"] = "the first turn got no reply"
        return
    opening = reply.message
    tool_round: AssistantMessage | None = None
    for attempt in range(1, MINT_ATTEMPTS + 1):
        answer, result, _ = await prober.ask(
            f"probe: tool round {attempt}",
            [system, first, opening, ask],
            max_output_tokens=4096,
            effort="max",  # the reference mints at "max": a short turn may carry no thinking
            parallel_tool_calls=False,
        )
        signed = signed_thinking(answer.message) if answer is not None else 0
        calls = [c.name for c in answer.message.tool_calls] if answer is not None else []
        record["tool_round"].append(
            {"attempt": attempt, "signed_thinking_blocks": signed, "tool_calls": calls, **result}
        )
        if answer is not None and signed and calls:
            tool_round = answer.message
            break
    if tool_round is None:
        record["skipped"] = "no tool round brought a signed thinking block and a tool call"
        return
    results = [ToolMessage(tool_call_id=c.id, content=PROBE_RESULT) for c in tool_round.tool_calls]
    replay = {"max_output_tokens": 16, "effort": "low", "tool_choice": "none"}
    _, record["control"], _ = await prober.ask(
        "probe: control, no edit", [system, first, opening, ask, tool_round, *results], **replay
    )
    summary = UserMessage(content=PROBE_SUMMARY)
    _, record["arm_a"], arm_a = await prober.ask(
        "probe: arm A, no block_binding", [system, summary, tool_round, *results], **replay
    )
    sent = [e for e in arm_a if e.status is not None]
    if not sent:
        record["skipped"] = "arm A got no reply, so arm B has no body to send"
        return
    record["arm_b"], arm_b = await prober.drop_block(sent[-1])
    if arm_b:
        record["arms_differ_only_in_thinking"] = _compared(sent[-1].body) == _compared(
            arm_b[-1].body
        )


def probe_verdicts(record: dict[str, Any]) -> dict[str, Any]:
    """The probe's answers: did it mint a block, was the control clean, and what did each
    arm get."""
    control = record.get("control") or {}
    arm_a = record.get("arm_a") or {}
    arm_b = record.get("arm_b") or {}
    minted = any(
        r.get("signed_thinking_blocks") and r.get("tool_calls")
        for r in record.get("tool_round", [])
    )
    arm_a_answered = arm_a.get("outcome") in ("allowed", "dropped") or (
        arm_a.get("outcome") == "rejected" and arm_a.get("conversation_check_400") is True
    )
    arm_b_dropped = (
        arm_b.get("outcome") == "dropped"
        and arm_b.get("dropped_by_reason", {}).get("prefix_binding_mismatch", 0) > 0
    )
    verdicts = {
        "minted_a_signed_thinking_block": minted,
        "control_clean": control.get("outcome") == "clean",
        "arm_a_answered": arm_a_answered,
        "arm_b_dropped_the_block": arm_b_dropped,
        "arms_differ_only_in_thinking": record.get("arms_differ_only_in_thinking") is True,
    }
    if arm_a.get("outcome") == "rejected":
        what = f"HTTP {arm_a.get('status')} {arm_a.get('error_type')}"
        a = f"without block_binding: {what}" + (
            " (the conversation check)" if arm_a.get("conversation_check_400") else ""
        )
    elif arm_a.get("outcome") == "allowed":
        a = (
            f"without block_binding: HTTP 200, {arm_a.get('allowed_blocks')} thinking block(s) "
            "failed the check and reached the model (thinking_mismatch_allowed)"
        )
    else:
        a = f"without block_binding: {arm_a.get('outcome', 'not sent')}"
    if arm_b_dropped:
        b = f"with drop_block: HTTP 200, {arm_b.get('dropped_blocks')} block(s) dropped"
    else:
        b = f"with drop_block: {arm_b.get('outcome', 'not sent')}"
        if arm_b.get("dropped_by_reason"):  # dropped, but none for the edit
            b += f" by reason {arm_b['dropped_by_reason']}, none for prefix_binding_mismatch"
        if arm_b.get("status") is not None:
            b += f" (HTTP {arm_b.get('status')} {arm_b.get('error_type') or ''}".rstrip() + ")"
    return {
        "verdicts": verdicts,
        "conclusive": all(verdicts.values()),
        "answer": f"Claude Haiku 5.5 after a keep-tail edit, {a}; {b}.",
    }


# ---- the fake Messages API, for --dry-run and the tests --------------------------------------


def _digest(value: Any) -> str:
    text = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(text.encode()).hexdigest()[:32]


def _blocks(content: Any) -> list[dict[str, Any]]:
    if isinstance(content, str):
        return [{"type": "text", "text": content}]
    return [b for b in content if isinstance(b, dict)] if isinstance(content, list) else []


def _plain(block: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in block.items() if k != "cache_control"}


class FakeAPI:
    """The Messages API as ``--dry-run`` and the tests meet it, behind ``httpx2.MockTransport``.

    It answers in the documented shapes: the streamed events, the usage fields with their
    5-minute and 1-hour split, ``input_transformations`` on ``message_start`` when the beta
    header came, the error body, the ``request-id`` header. It acts out what the reference
    says: a prompt cache keyed by the exact prefix, written at each breakpoint when the prefix
    is at least 512 tokens and read at the longest cached prefix; a forced tool call that
    skips thinking; a thinking block bound to everything before it, so that an edit before
    it fails the check, with a 400 or, with ``drop_block``, the block and every thinking block
    after it dropped and not billed; ``block_binding`` without the beta header refused.
    Its token counts are a quarter of the characters; its diagnosis header is made up in the
    documented ``key=value`` form, and it leaves the header off a streamed reply that it
    answers with 200, the case the reference warns of ("can be missed on streamed
    responses"). A request without ``"stream": true`` gets one JSON message.

    ``caching=False`` never caches. ``unset_field`` is what a failing request without
    ``block_binding`` gets: ``"error"`` (a 400) or ``"allow"`` (the block reaches the model,
    listed as ``thinking_mismatch_allowed``). ``drop_reason`` is the ``reason`` a
    ``thinking_dropped`` entry gives: ``"prefix_binding_mismatch"`` (the history changed), or
    another documented one, such as ``"model_binding_mismatch"``, which the probe must not count
    as the edit's drop (an allowed entry's reason is always the first; preserved-thinking-
    migration.md, 2.2). ``echo_credential`` puts the credential it received into its error
    messages, a response header and its text, as a careless proxy might, so a test can show
    that none of it reaches the output.
    """

    THINKING_TOKENS = 320

    def __init__(
        self,
        *,
        caching: bool = True,
        unset_field: str = "error",
        drop_reason: str = "prefix_binding_mismatch",
        echo_credential: bool = False,
    ) -> None:
        self.caching, self.unset_field, self.echo_credential = caching, unset_field, echo_credential
        self.drop_reason = drop_reason
        self.entries: dict[str, int] = {}  # cached prefix digest -> its tokens
        self.requests: list[dict[str, Any]] = []
        self.credentials: list[str] = []

    def handler(self, request: httpx2.Request) -> httpx2.Response:
        body = json.loads(request.content)
        credential = request.headers.get("x-api-key") or request.headers.get("authorization") or ""
        self.credentials.append(credential)
        betas = {b.strip() for b in request.headers.get("anthropic-beta", "").split(",")} - {""}
        path = request.url.raw_path.decode()
        self.requests.append({"path": path, "betas": sorted(betas), "body": body})
        n = len(self.requests)
        headers = {"request-id": f"req_dry_run_{n:02d}"}
        if self.echo_credential:
            headers["x-echo-credential"] = credential
        problem = self._refusal(body, betas)
        if problem is not None:
            return self._error(400, "invalid_request_error", problem, credential, headers)
        failing = self._failing(body)
        thinking = body.get("thinking") if isinstance(body.get("thinking"), dict) else {}
        binding = thinking.get("block_binding") if isinstance(thinking, dict) else None
        behavior = binding.get("prefix_mismatch_behavior") if isinstance(binding, dict) else None
        dropped: list[tuple[int, int]] = []
        allowed: list[tuple[int, int]] = []
        if failing:
            headers[PREFIX_HEADER] = (
                "kind=blocks_removed; pattern=tail_kept; changed_validated=messages.0"
            )
            if behavior == "drop_block":
                dropped = [p for p in self._thinking(body) if p >= failing[0]]
            elif behavior == "error" or self.unset_field == "error":
                i, j = failing[0]
                message = (
                    f"messages.{i}.content.{j}: Invalid `signature` in `thinking` block. The "
                    "block is bound to a different conversation. Remove the block, or set "
                    '`thinking.block_binding.prefix_mismatch_behavior` to "drop_block".'
                )
                return self._error(400, "invalid_request_error", message, credential, headers)
            else:
                allowed = failing
        transformations = None
        if BINDING_BETA in betas:
            transformations = [
                {"type": kind, "path": f"messages.{i}.content.{j}", "reason": reason}
                for kind, reason, places in (
                    ("thinking_dropped", self.drop_reason, dropped),
                    ("thinking_mismatch_allowed", "prefix_binding_mismatch", allowed),
                )
                for i, j in places
            ]
        usage = self._usage(body, dropped)
        blocks, stop_reason, output = self._reply(body, credential, n)
        message: dict[str, Any] = {
            "id": f"msg_dry_run_{n:02d}",
            "type": "message",
            "role": "assistant",
            "model": MODEL,
            "content": blocks,
            "stop_reason": stop_reason,
            "stop_sequence": None,
            "usage": usage | {"output_tokens": output},
        }
        if transformations is not None:
            message["input_transformations"] = transformations
        if body.get("stream") is not True:
            return httpx2.Response(200, headers=headers, json=message)
        headers.pop(PREFIX_HEADER, None)
        return self._stream(n, usage, transformations, blocks, stop_reason, output, headers)

    def _refusal(self, body: dict[str, Any], betas: set[str]) -> str | None:
        """A documented 400 the request earns, or None."""
        if body.get("model") != MODEL:
            return f"model: this fake serves {MODEL} only"
        for name in ("temperature", "top_p", "top_k"):
            if name in body:
                return f"{name}: Claude Haiku 5.5 takes no {name}"
        thinking = body.get("thinking")
        if thinking is not None:
            if not isinstance(thinking, dict) or thinking.get("type") != "adaptive":
                return "thinking.type: Claude Haiku 5.5 takes adaptive thinking"
            if "block_binding" in thinking:
                if BINDING_BETA not in betas:
                    return "thinking.block_binding: Extra inputs are not permitted"
                binding = thinking["block_binding"]
                if (
                    not isinstance(binding, dict)
                    or set(binding) - {"prefix_mismatch_behavior"}
                    or binding.get("prefix_mismatch_behavior") not in ("error", "drop_block")
                ):
                    return "thinking.block_binding: Extra inputs are not permitted"
        messages = body.get("messages")
        if not isinstance(messages, list) or not messages or messages[-1].get("role") != "user":
            return "messages: the last message must be a user message (no prefill)"
        return None

    def _bound(self, body: dict[str, Any], earlier: list[Any]) -> str:
        """What a thinking block is bound to: the system prompt, the tools (as a set by name)
        and every message before its own, without cache_control and thinking blocks."""
        system = body.get("system")
        texts = [str(b.get("text", "")).strip() for b in _blocks(system)]
        tools = sorted(
            (_plain(t) for t in body.get("tools") or [] if isinstance(t, dict)),
            key=lambda t: str(t.get("name")),
        )
        messages = [
            {
                "role": m.get("role"),
                "content": [
                    _plain(b)
                    for b in _blocks(m.get("content"))
                    if b.get("type") not in ("thinking", "redacted_thinking")
                ],
            }
            for m in earlier
            if isinstance(m, dict)
        ]
        return _digest([texts, tools, messages])

    def _thinking(self, body: dict[str, Any]) -> list[tuple[int, int]]:
        return [
            (i, j)
            for i, m in enumerate(body["messages"])
            if m.get("role") == "assistant"
            for j, b in enumerate(_blocks(m.get("content")))
            if b.get("type") == "thinking"
        ]

    def _failing(self, body: dict[str, Any]) -> list[tuple[int, int]]:
        messages = body["messages"]
        failing = []
        for i, j in self._thinking(body):
            signature = str(_blocks(messages[i].get("content"))[j].get("signature", ""))
            parts = signature.split(".")
            if len(parts) != 3 or parts[1] != self._bound(body, messages[:i]):
                failing.append((i, j))
        return failing

    def _usage(self, body: dict[str, Any], dropped: list[tuple[int, int]]) -> dict[str, Any]:
        """The prompt's tokens, and what the cache read and wrote for it."""
        pieces: list[tuple[str, int]] = []
        tools = [_plain(t) for t in body.get("tools") or [] if isinstance(t, dict)]
        if tools:
            text = json.dumps(tools, sort_keys=True)
            pieces.append((text, max(1, len(text) // 4)))
        breakpoints = []
        system = _blocks(body.get("system"))
        for block in system:
            text = str(block.get("text", ""))
            pieces.append((text, max(1, len(text) // 4)))
        if system and isinstance(system[-1].get("cache_control"), dict):
            breakpoints.append(len(pieces) - 1)
        for i, message in enumerate(body["messages"]):
            for j, block in enumerate(_blocks(message.get("content"))):
                if (i, j) in dropped:
                    continue  # dropped before the prompt is priced
                text = json.dumps(_plain(block), sort_keys=True)
                tokens = max(1, len(text) // 4)
                if block.get("type") == "thinking":  # the thinking it carries, not the signature
                    parts = str(block.get("signature", "")).split(".")
                    tokens = int(parts[2]) if len(parts) == 3 and parts[2].isdigit() else tokens
                pieces.append((f"{message.get('role')}:{text}", tokens))
        if isinstance(body.get("cache_control"), dict) and pieces:
            breakpoints.append(len(pieces) - 1)  # the automatic breakpoint: the last block
        digests, upto = [], []
        running, total = hashlib.sha256(), 0
        for text, tokens in pieces:
            running.update(text.encode() + b"\x00")
            total += tokens
            digests.append(running.hexdigest())
            upto.append(total)
        read = write = 0
        if self.caching and breakpoints:
            last = max(breakpoints)
            read = next((upto[k] for k in range(last, -1, -1) if digests[k] in self.entries), 0)
            for point in breakpoints:
                if upto[point] >= CACHE_MINIMUM:
                    self.entries[digests[point]] = upto[point]
            if upto[last] >= CACHE_MINIMUM:
                write = max(0, upto[last] - read)
        ttl = _ttl_of(body)
        return {
            "input_tokens": total - read - write,
            "cache_creation_input_tokens": write,
            "cache_read_input_tokens": read,
            "cache_creation": {
                "ephemeral_5m_input_tokens": 0 if ttl == "1h" else write,
                "ephemeral_1h_input_tokens": write if ttl == "1h" else 0,
            },
            "output_tokens": 1,
        }

    def _reply(
        self, body: dict[str, Any], credential: str, n: int
    ) -> tuple[list[dict[str, Any]], str, int]:
        """The reply's blocks, its stop reason and its output tokens."""
        choice = body.get("tool_choice") if isinstance(body.get("tool_choice"), dict) else {}
        kind = choice.get("type", "auto")
        output_config = body.get("output_config")
        effort = output_config.get("effort") if isinstance(output_config, dict) else "medium"
        tools = [t.get("name") for t in body.get("tools") or [] if isinstance(t, dict)]
        forced = kind in ("any", "tool")
        thinks = not forced and effort in ("high", "xhigh", "max")
        if tools and kind != "none" and (forced or thinks):
            blocks: list[dict[str, Any]] = []
            output = 24
            if thinks:  # display "omitted": an empty thinking field and a signature
                bound = self._bound(body, body["messages"])
                signature = f"dry-run-signature.{bound}.{self.THINKING_TOKENS}"
                blocks.append({"type": "thinking", "thinking": "", "signature": signature})
                output += self.THINKING_TOKENS
            name = choice.get("name") if kind == "tool" else tools[0]
            done = sum(
                1
                for m in body["messages"]
                for b in _blocks(m.get("content"))
                if b.get("type") == "tool_result"
            )
            arguments = {"step": done + 1} if name == "next_step" else {"item": "USB-C cable"}
            blocks.append(
                {"type": "tool_use", "id": f"toolu_dry_{n:02d}", "name": name, "input": arguments}
            )
            return blocks, "tool_use", output
        text = "Five USB-C cables cost $20.00: $4.00 each, times five."
        if self.echo_credential:
            text += f" You sent {credential}."
        limit = body.get("max_tokens") if type(body.get("max_tokens")) is int else 1024
        if limit < 40:
            return [{"type": "text", "text": text[: limit * 4]}], "max_tokens", limit
        return [{"type": "text", "text": text}], "end_turn", 40

    def _stream(
        self,
        n: int,
        usage: dict[str, Any],
        transformations: list[dict[str, Any]] | None,
        blocks: list[dict[str, Any]],
        stop_reason: str,
        output: int,
        headers: dict[str, str],
    ) -> httpx2.Response:
        message: dict[str, Any] = {
            "id": f"msg_dry_run_{n:02d}",
            "type": "message",
            "role": "assistant",
            "model": MODEL,
            "content": [],
            "stop_reason": None,
            "stop_sequence": None,
            "usage": usage,
        }
        if transformations is not None:
            message["input_transformations"] = transformations
        events: list[dict[str, Any]] = [{"type": "message_start", "message": message}]
        for index, block in enumerate(blocks):
            kind = block["type"]
            if kind == "thinking":
                start = {"type": "thinking", "thinking": "", "signature": ""}
                pieces = [{"type": "signature_delta", "signature": block["signature"]}]
            elif kind == "tool_use":
                start = {"type": "tool_use", "id": block["id"], "name": block["name"], "input": {}}
                pieces = [{"type": "input_json_delta", "partial_json": json.dumps(block["input"])}]
            else:
                start = {"type": "text", "text": ""}
                pieces = [{"type": "text_delta", "text": block["text"]}]
            events.append({"type": "content_block_start", "index": index, "content_block": start})
            events += [{"type": "content_block_delta", "index": index, "delta": p} for p in pieces]
            events.append({"type": "content_block_stop", "index": index})
        final = {k: v for k, v in usage.items() if k != "cache_creation"} | {
            "output_tokens": output
        }
        events += [
            {
                "type": "message_delta",
                "delta": {"stop_reason": stop_reason, "stop_sequence": None},
                "usage": final,
            },
            {"type": "message_stop"},
        ]
        content = "".join(f"event: {e['type']}\ndata: {json.dumps(e)}\n\n" for e in events)
        return httpx2.Response(
            200, headers={"content-type": "text/event-stream", **headers}, content=content.encode()
        )

    def _error(
        self, status: int, kind: str, message: str, credential: str, headers: dict[str, str]
    ) -> httpx2.Response:
        if self.echo_credential:
            message += f" (credential received: {credential})"
        body = {"type": "error", "error": {"type": kind, "message": message}}
        return httpx2.Response(status, headers=headers, json=body)


# ---- the run ----------------------------------------------------------------------------------


def _budget(text: str | None) -> float | None:
    try:
        value = float((text or "").strip())
    except ValueError:
        return None
    return value if math.isfinite(value) and value > 0 else None


def base_record(ctx: Context, price: Price) -> dict[str, Any]:
    import anthropic

    return {
        "benchmark": "anthropic_cache_check",
        "package": "L-P2 (BAR-5)",
        "status": "running",
        "dry_run": ctx.dry_run,
        "note": (
            "--dry-run: every response came from this script's fake Messages API in the "
            "documented shapes; no request left the machine, and the token counts and costs "
            "are the fake's"
            if ctx.dry_run
            else None
        ),
        "model": MODEL,
        "date": datetime.now(UTC).isoformat(timespec="seconds"),
        "base_url": BASE_URL,
        "versions": {
            "meshloop": meshloop.__version__,
            "anthropic": anthropic.__version__,
            "httpx2": httpx2.__version__,
            "python": platform.python_version(),
        },
        "budget_usd": ctx.budget,
        "cache_ttl": ctx.ttl,
        "prices": {
            "unit": "USD per million tokens",
            "source": PRICE_SOURCE,
            "cards": CARDS,
            "long_prompt_tokens": LONG_PROMPT,
            "passed_to_meshloop": {
                MODEL: price.model_dump(),
                "why": f"both cards, with the cache-write rates for cache={ctx.ttl!r}",
            },
        },
        "cache_check": None,
        "layout_check": None,
        "thinking_probe": None,
        "exchanges": [],
        "cost_usd": None,
        "cost_source": (
            "this script's own usage records: every HTTP exchange the recording transport saw, "
            "priced by the cards above (see the docstring for an exchange without a whole reply)"
        ),
        "meshloop_reported_usd": None,
        "provider_reported_usd": None,
        "warnings": [],
        "passed": False,
        "error": None,
    }


async def run_all(ctx: Context, record: dict[str, Any], price: Price) -> None:
    try:
        record["cache_check"] = await cache_check(ctx, price)
    except Exception as exc:  # recorded; the probe runs all the same
        record["cache_check"] = {"error": ctx.describe(exc), "passed": False}
    try:
        record["layout_check"] = await layout_check(ctx)
    except Exception as exc:
        record["layout_check"] = {"error": ctx.describe(exc), "passed": False}
    try:
        probe = await thinking_probe(ctx)
        probe.update(probe_verdicts(probe))
        if ctx.dry_run:
            probe["answer"] = f"(dry run: the fake's answer, not the API's) {probe['answer']}"
    except Exception as exc:
        probe = {"error": ctx.describe(exc), "conclusive": False}
    record["thinking_probe"] = probe


def finish_record(record: dict[str, Any], ctx: Context, status: str) -> None:
    record["status"] = status
    record["exchanges"] = [e.to_json() for e in ctx.ledger.exchanges]
    record["cost_usd"] = ctx.ledger.cost()
    cache = record.get("cache_check") or {}
    record["meshloop_reported_usd"] = (cache.get("informational") or {}).get("meshloop_cost_usd")
    record["provider_reported_usd"] = None
    record["warnings"] = ctx.collector.records
    probe = record.get("thinking_probe") or {}
    layouts = record.get("layout_check") or {}
    record["passed"] = all((cache.get("passed"), layouts.get("passed"), probe.get("conclusive")))


def write_json(path: Path, record: dict[str, Any], forms: Sequence[str]) -> None:
    text = scrub(json.dumps(record, indent=2, ensure_ascii=False, default=str), forms)
    if any(form in text for form in forms):  # scrub() removed them all; never write one
        raise RuntimeError("a credential was about to be written; nothing was written")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text + "\n", encoding="utf-8")


def _usd(value: Any) -> str:
    return f"${value:.6f}" if isinstance(value, int | float) else "unknown"


def _layout_lines(check: dict[str, Any]) -> list[str]:
    if check.get("error"):
        return [f"layouts: failed to run: {check['error']}"]
    lines = [
        f"  {name}: {layout['calls']} prompts, {_usd(layout['prompt_usd'])} against "
        f"{_usd(layout['prompt_usd_without_a_cache'])} without a cache: saving "
        f"{layout['saving']:.1%}, hit rate {layout['hit_rate']:.3f}"
        for name, layout in check.get("layouts", {}).items()
    ]
    if check.get("skipped"):
        lines.append(f"layouts: stopped early: {check['skipped']}")
    if "verdicts" in check:
        verdicts = ", ".join(f"{k} {'yes' if v else 'NO'}" for k, v in check["verdicts"].items())
        lines.append(f"layouts: {'passed' if check['passed'] else 'FAILED'} ({verdicts})")
    return lines


def summary_lines(record: dict[str, Any]) -> list[str]:
    mode = "dry run (no request left the machine)" if record["dry_run"] else "live"
    lines = [
        f"anthropic_cache_check: {record['model']}, {mode}, cache {record['cache_ttl']}, "
        f"budget {_usd(record['budget_usd'])}"
    ]
    cache = record.get("cache_check") or {}
    if cache.get("error"):
        lines.append(f"cache check: failed to run: {cache['error']}")
    for row in cache.get("calls", []):
        usage = row["usage"]
        lines.append(
            f"  call {row['call']}: prompt {row['prompt_tokens']} tokens, read "
            f"{_count(usage.get('cache_read_input_tokens'))}, written "
            f"{_count(usage.get('cache_creation_input_tokens'))}, fresh "
            f"{_count(usage.get('input_tokens'))}; output {_count(usage.get('output_tokens'))}; "
            f"read ratio {row['read_ratio']:.3f}; {_usd(row['cost_usd'])}"
        )
    if "verdicts" in cache:
        verdicts = ", ".join(f"{k} {'yes' if v else 'NO'}" for k, v in cache["verdicts"].items())
        lines.append(f"cache check: {'passed' if cache['passed'] else 'FAILED'} ({verdicts})")
    lines += _layout_lines(record.get("layout_check") or {})
    probe = record.get("thinking_probe") or {}
    if probe.get("error"):
        lines.append(f"thinking probe: failed to run: {probe['error']}")
    for name in ("control", "arm_a", "arm_b"):
        step = probe.get(name)
        if isinstance(step, dict):
            got = f"HTTP {step.get('status')}, {step.get('outcome')}"
            if step.get("error_type"):
                got += f" ({step['error_type']})"
            if step.get("dropped_blocks"):
                got += f", {step['dropped_blocks']} block(s) dropped"
            if step.get("allowed_blocks"):
                got += f", {step['allowed_blocks']} block(s) allowed"
            if "diagnosis_header" in step:
                got += f"; {PREFIX_HEADER}: {step['diagnosis_header']['value']}"
            lines.append(f"  {name}: {got}")
    if probe.get("skipped"):
        lines.append(f"thinking probe: stopped early: {probe['skipped']}")
    if "answer" in probe:
        state = "conclusive" if probe.get("conclusive") else "INCONCLUSIVE"
        lines.append(f"thinking probe: {state}: {probe['answer']}")
    for warning in record.get("warnings", []):
        lines.append(f"warning ({warning['logger']}): {warning['message']}")
    if record.get("error"):
        lines.append(f"error: {record['error']}")
    lines.append(
        f"cost: {_usd(record['cost_usd'])} by this script's usage records "
        f"({len(record['exchanges'])} exchanges); meshloop reported "
        f"{_usd(record['meshloop_reported_usd'])} for the cache check"
    )
    lines.append(f"result: {'passed' if record['passed'] else 'FAILED'}")
    return lines


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Check Anthropic's prompt cache and preserved thinking through meshloop."
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="run against a fake Messages API: no key, no network, nothing billed",
    )
    parser.add_argument(
        "--out",
        type=Path,
        help=f"where to write the JSON (live default: {RESULT}; the dry run writes only with it)",
    )
    parser.add_argument(
        "--ttl",
        choices=("5m", "1h"),
        default="5m",
        help="the cache entries' lifetime (default 5m, meshloop's default)",
    )
    return parser


def main(argv: Sequence[str] | None = None, *, fake: FakeAPI | None = None) -> int:
    """Run the check. ``fake`` (for tests) answers in place of the network, also on the
    live path, so that path's refusals and its handling of the key can be tested offline."""
    os.environ.pop("ANTHROPIC_LOG", None)  # the SDK's debug log, read at its first import
    args = _parser().parse_args(argv)
    out: Path | None = args.out
    if args.dry_run:
        fake = fake or FakeAPI()
        key = DRY_RUN_KEY
        budget = _budget(os.environ.get("PAID_BUDGET_USD")) or DRY_RUN_BUDGET
    else:
        budget_text = os.environ.get("PAID_BUDGET_USD", "").strip()
        key = os.environ.get("ANTHROPIC_API_KEY", "").strip()
        problems = []
        if not budget_text:
            problems.append("PAID_BUDGET_USD is not set (the paid-run wrapper sets it)")
        elif _budget(budget_text) is None:
            problems.append("PAID_BUDGET_USD is not a positive number")
        if not key:
            problems.append("ANTHROPIC_API_KEY is not set")
        if problems:
            print(f"refused: {'; '.join(problems)}. Nothing was sent.", file=sys.stderr)
            if budget_text:  # inside the wrapper, whose ledger reads cost_usd from the file
                refusal = {
                    "benchmark": "anthropic_cache_check",
                    "status": "refused",
                    "reason": "; ".join(problems),
                    "model": MODEL,
                    "date": datetime.now(UTC).isoformat(timespec="seconds"),
                    "cost_usd": 0.0,
                    "provider_reported_usd": None,
                    "passed": False,
                }
                write_json(out or RESULT, refusal, secret_forms(key))
            return 2
        budget = _budget(budget_text) or 0.0
        out = out or RESULT
    budget = min(budget, MOST_USD)
    forms = secret_forms(key, os.environ.get("ANTHROPIC_AUTH_TOKEN"))
    collector = Collector(forms)
    ctx = Context(
        dry_run=args.dry_run,
        key=key,
        budget=budget,
        ttl=args.ttl,
        fake=fake,
        forms=forms,
        collector=collector,
    )
    price = meshloop_price(args.ttl)
    record = base_record(ctx, price)
    if out is not None and not args.dry_run:
        write_json(out, record, forms)  # no stale result stands in for this run's, if it dies
    root = logging.getLogger()
    root.addHandler(collector)
    # The SDK's debug log shows every response's headers, and a proxy could echo a key into
    # one: whatever the logging setup, the SDK logs nothing below INFO during the run.
    sdk_log = logging.getLogger("anthropic")
    sdk_level = sdk_log.level
    if sdk_log.getEffectiveLevel() < logging.INFO:
        sdk_log.setLevel(logging.INFO)
    status = "error"
    try:
        asyncio.run(run_all(ctx, record, price))
        status = "done"
    except KeyboardInterrupt:
        status = "interrupted"
        raise
    except Exception as exc:
        record["error"] = ctx.describe(exc)
        text = "".join(traceback.format_exception(exc))
        print(scrub(text, forms), file=sys.stderr)
    finally:
        root.removeHandler(collector)
        sdk_log.setLevel(sdk_level)
        finish_record(record, ctx, status)
        if out is not None:
            write_json(out, record, forms)
        for line in summary_lines(record):
            print(scrub(line, forms))
        if out is not None:
            print(f"wrote {out}")
    return 0 if record["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
