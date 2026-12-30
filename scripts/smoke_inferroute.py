"""WARNING: the InferRoute this talks to may call a paid upstream model for each call.

A live smoke test of meshloop through a local InferRoute gateway (L-P3, harness.md WP-H4).

One short run through the ``inferroute`` preset, ``Agent("inferroute/auto")``, with a budget
and no prices: InferRoute reports each call's cost (``cost_usd``) and the model it routed the
call to (``x_routing.model``), and both land in each ``model_responded`` event. The script
prints them call by call, and with ``--out`` writes them as JSON.

It sends nothing unless ``INFERROUTE_SMOKE=1`` is set, and the first line it prints is the
warning above: whether to run it is the lead's decision.

The address and the key's variable come from the preset (``PRESETS["inferroute"]``):
``http://localhost:8070/v1``, which ``MESHLOOP_INFERROUTE_BASE_URL`` can move, as for every
preset, and ``INFERROUTE_API_KEY``, which InferRoute needs only off loopback. The key goes to
InferRoute only: it is never printed, and never written to the ``--out`` file.

    INFERROUTE_SMOKE=1 python scripts/smoke_inferroute.py --out smoke.json

Exit status: 0 when the run answered and every call logged a model and a cost; 1 when not;
2 when it refused to run.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.parse
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from meshloop import Agent, ModelResponded, tool
from meshloop.providers import PRESETS

WARNING = (
    "WARNING: the InferRoute this talks to may call a paid upstream model for each call; "
    "whether to run it is the lead's decision."
)
PROMPT = "What does one USB-C cable cost? Look it up with get_price, then answer in one sentence."


@tool
def get_price(item: str) -> float:
    """Price of one unit of an item, in USD."""
    return 4.0


def shown(url: str) -> str:
    """``url`` without a user name, a password, a query or a fragment: any can hold a key."""
    parts = urllib.parse.urlsplit(url)
    host = parts.netloc.rpartition("@")[2]
    return urllib.parse.urlunsplit((parts.scheme, host, parts.path, "", ""))


def usd(cost: float | None) -> str:
    return "unknown" if cost is None else f"${cost:.8f}"


def main(argv: Sequence[str] | None = None, *, transport: Any = None) -> int:
    """Run the smoke test. ``transport`` (an ``httpx`` transport) is for tests only."""
    parser = argparse.ArgumentParser(description=" ".join((__doc__ or "").split("\n\n")[:2]))
    parser.add_argument("--model", default="auto", help="the model asked for (default: auto)")
    parser.add_argument(
        "--budget", type=float, default=0.05, help="budget_usd for the run (default: 0.05)"
    )
    parser.add_argument("--max-turns", type=int, default=4, help="most model calls (default: 4)")
    parser.add_argument("--out", type=Path, help="write the result here as JSON (no key in it)")
    args = parser.parse_args(argv)

    print(WARNING, flush=True)
    preset = PRESETS["inferroute"]
    url = os.environ.get("MESHLOOP_INFERROUTE_BASE_URL") or preset.base_url
    key_env = preset.key_env or "(none)"
    has_key = bool(preset.key_env and os.environ.get(preset.key_env, "").strip())
    print(
        f"InferRoute at {shown(url)}; key from {key_env}: "
        + ("set" if has_key else "not set (InferRoute needs none on loopback)"),
        flush=True,  # before a refusal on stderr, also when both go to one file
    )
    if os.environ.get("INFERROUTE_SMOKE") != "1":
        print("refused: set INFERROUTE_SMOKE=1 to run it. Nothing was sent.", file=sys.stderr)
        return 2

    agent = Agent(
        f"inferroute/{args.model}",
        tools=[get_price],
        budget_usd=args.budget,
        max_turns=args.max_turns,
        provider_options={} if transport is None else {"transport": transport},
    )
    result = agent.run(PROMPT)
    calls = [
        {
            "turn": event.turn,
            "model": event.model,
            "cost_usd": event.cost_usd,
            "usage": event.usage.model_dump() if event.usage is not None else None,
            "finish_reason": event.finish_reason,
        }
        for event in result.events
        if isinstance(event, ModelResponded)
    ]
    for call in calls:
        model = call["model"] or "(no model named)"
        print(f"call {call['turn']}: routed to {model}, cost {usd(call['cost_usd'])}")
    passed = bool(
        result.ok and calls and all(c["model"] and c["cost_usd"] is not None for c in calls)
    )
    print(
        f"run: {result.stop_reason}, {len(calls)} call(s), cost {usd(result.cost_usd)}; "
        + ("passed" if passed else "FAILED: a call without a model or a cost, or no answer")
    )
    if args.out is not None:
        record = {
            "date": datetime.now(UTC).isoformat(timespec="seconds"),
            "inferroute": shown(url),
            "requested_model": args.model,
            "budget_usd": args.budget,
            "calls": calls,
            "stop_reason": str(result.stop_reason),
            "answer": result.answer,
            "error": result.error,
            "cost_usd": result.cost_usd,
            "passed": passed,
        }
        args.out.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
