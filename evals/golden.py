"""The golden cases CI replays on every push, and the changes that prove a replay sees them.

    python -m evals.golden              # exit 1 unless every case replays as it was recorded
                                        # and every planted change is caught
    python -m evals.golden --update     # record again the cases that no longer replay, to
                                        # review and commit

Each case in ``evals/golden_runs/`` is one run of the shop's agent (``evals/shop.py``) with its
requests, made with the scripted model. Replaying them calls nothing: they say, to the byte, what
this agent sends and what its loop does, so a change of meshloop or of the agent that alters
either fails here, with its name. A check that has never failed proves nothing, so four versions
that are different on purpose are replayed too, and each must be caught as what it is.

**What it cannot show** is how a model reacts to the change, nor what a tool's code now does:
``python -m evals.gate`` runs the agent for that, and there a scripted model stands in too.

To keep runs of a real model as well (it needs the provider's key, and it is paid for):

    python -m evals.golden record --model anthropic/claude-haiku-5-5 \\
        --input-price 0.10 --output-price 0.50 --budget-usd 0.05

The prices are in USD per million tokens, and the budget is for each run; look the prices up
first. It writes ``evals/golden_runs/real-*.json``, which are then replayed like the others.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from types import MappingProxyType
from typing import Any

from evals import shop
from meshloop import ConfigError, MemoryJournal, Price, RunResult, StopReason
from meshloop.evals import Golden, Replay
from meshloop.events import RunStarted
from meshloop.testing import FakeLLM

CASES = Path(__file__).with_name("golden_runs")
PAUSED = "refund-paused"  # nobody is there to approve: the run waits, and a person says yes later
REAL = "real-"


@dataclass(frozen=True)
class Planted:
    """A change to the agent, the case that shows it, and what the replay must call it."""

    version: shop.Version
    case: str
    says: str


PLANTED: Mapping[str, Planted] = MappingProxyType(
    {
        "prompt": Planted(  # a line lost
            shop.PLANTED["prompt"].version, "status", "model calls 1-2: the system prompt changed"
        ),
        "tool schema": Planted(  # one word of one description
            replace(shop.CURRENT, amount_note="how much to pay back, in cents."),
            "status",
            "the tool 'refund' changed at byte",
        ),
        "loop": Planted(  # money that goes out without a person; the model sees no difference
            replace(shop.CURRENT, refund_asks=False), "refund", "now: starts refund"
        ),
        "model": Planted(shop.PLANTED["model"].version, "status", "the model changed"),
    }
)


def caught(planted: Planted, replayed: Replay) -> str | None:
    """Why the replay did not catch a planted change as what it is, or None when it did."""
    if replayed.ok:
        return "the replay passed it"
    return None if planted.says in replayed.text() else f"it was not named: {replayed.text()}"


def replayed(path: Path, version: shop.Version = shop.CURRENT) -> Replay:
    """One case on this version of the agent. A case of a real model is replayed as an agent on
    that model, with a stand-in for its provider: a replay needs no key."""
    golden = Golden.load(path)
    settings: dict[str, Any] = {}
    if golden.name.startswith(REAL):
        started = golden.log[0].event
        assert isinstance(started, RunStarted)  # the first record of every log
        model = started.model
        version = replace(version, model=model)
        settings = {"provider": FakeLLM(), "prices": golden.settings.prices}
    if golden.name == PAUSED:
        settings["approve"] = None
    return golden.replay(shop.agent_of(version, shop.Shop(), **settings))


def scripted(name: str) -> Golden:
    """The case ``name``, recorded from a run with the scripted model."""
    if name != PAUSED:
        return recorded(name, name, "made with the scripted model of evals/shop.py")
    return recorded(name, "refund", "the run pauses for a person, who approves later", approve=None)


def recorded(name: str, asks: str, note: str, **settings: Any) -> Golden:
    """Run the shop's case ``asks``, and keep it as the golden case ``name``."""
    model = settings.pop("model", shop.MODEL)
    version = replace(shop.CURRENT, model=model)
    agent = shop.agent_of(version, shop.Shop(), journal=MemoryJournal(), **settings)
    task = next(case.input for case in shop.CASES if case.id == asks)
    result: RunResult = agent.run(task, run_id=name)
    if result.stop_reason is StopReason.NEEDS_APPROVAL:
        yes = {call.id: True for call in result.pending_approvals}
        result = agent.run(run_id=name, approvals=yes)
    if not result.ok:
        raise SystemExit(f"{name} ended {result.stop_reason}, and was not kept: {result.error}")
    return Golden.record(agent, name, name=name, note=note)


def check() -> int:
    """Every committed case, then every planted change."""
    results = [replayed(path) for path in sorted(CASES.glob("*.json"))]
    for result in results:
        print(result.text())
    missing = {case.id for case in shop.CASES} | {PAUSED}
    missing -= {result.name for result in results}
    if missing:
        print(f"FAIL: no golden case for {sorted(missing)}: python -m evals.golden --update")
    failed = bool(missing) or not all(result.ok for result in results)
    for name, planted in PLANTED.items():
        result = replayed(CASES / f"{planted.case}.json", planted.version)
        why = caught(planted, result)
        failed = failed or why is not None
        print(f"\nplanted {name} change: " + ("caught" if why is None else f"FAIL: {why}"))
        print("\n".join(f"  {line}" for line in result.text().splitlines()))
    return 1 if failed else 0


def still_replays(path: Path) -> bool:
    """False as well for a case that cannot be read: one of an older format is recorded again."""
    try:
        return replayed(path).ok
    except ConfigError:
        return False


def update() -> int:
    """Record again what no longer replays, and only that, so a review shows what changed."""
    CASES.mkdir(exist_ok=True)
    for name in [*(case.id for case in shop.CASES), PAUSED]:
        path = CASES / f"{name}.json"
        if not still_replays(path):
            scripted(name).save(path)
            print(f"recorded {path}")
    return 0


def record_real(args: argparse.Namespace) -> int:
    """Run the shop's cases on a real model, and keep them. This calls it, and is paid for."""
    price = Price(input=args.input_price, output=args.output_price)
    known = [case.id for case in shop.CASES]
    CASES.mkdir(exist_ok=True)
    for asks in args.case or known:
        if asks not in known:
            raise SystemExit(f"there is no case {asks!r}; the cases are {', '.join(known)}")
        golden = recorded(
            REAL + asks,
            asks,
            f"made with {args.model}",
            model=args.model,
            provider=None,  # the one the model's name says, with the key from the environment
            prices={args.model: price},
            budget_usd=args.budget_usd,
        )
        path = CASES / f"{golden.name}.json"
        golden.save(path)
        print(f"recorded {path}: read it before you commit it")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    parser.add_argument("--update", action="store_true", help="record again what changed, and stop")
    commands = parser.add_subparsers(dest="command")
    real = commands.add_parser("record", help="record the cases with a real model (paid)")
    real.add_argument("--model", required=True, help='such as "anthropic/claude-haiku-5-5"')
    real.add_argument("--input-price", type=float, required=True, help="USD per million tokens")
    real.add_argument("--output-price", type=float, required=True, help="USD per million tokens")
    real.add_argument("--budget-usd", type=float, required=True, help="the most one run may cost")
    real.add_argument("--case", action="append", help="only this case; may be given again")
    args = parser.parse_args(argv)
    if args.command == "record":
        return record_real(args)
    return update() if args.update else check()


if __name__ == "__main__":
    sys.exit(main())
