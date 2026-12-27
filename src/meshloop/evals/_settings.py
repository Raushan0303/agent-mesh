"""The settings of an agent that change what a run does, and that nothing in the run shows.

A log holds the model, the system prompt and the limits of its run, and a request holds what the
model is sent. That leaves the settings here: whether side effects take turns, how much of a
long result is kept, what a token costs. A golden case keeps them next to the log, so that a
replay can act on a changed one, or at least name it. Each setting in ``replay.KEPT`` and
``replay.TOOL_KEPT`` shows in one of the three places, and a test changes them one by one.
"""

from __future__ import annotations

import re
from collections.abc import Iterator, Mapping
from typing import Any

from ..agent import Agent
from ..tools import cap
from ..types import Frozen, Price
from ._util import digest


class ToolLimits(Frozen):
    timeout_s: float
    max_output_chars: int


class Settings(Frozen):
    """What a golden case keeps of the agent that made its run."""

    sequential_side_effects: bool
    offload_over_chars: int | None
    reset_tool_choice: bool
    prices: dict[str, Price]
    # A digest of each value: a value may name a customer, and the file goes into a repository.
    metadata: dict[str, str]
    tools: dict[str, ToolLimits]

    @classmethod
    def of(cls, agent: Agent) -> Settings:
        return cls(
            sequential_side_effects=agent.sequential_side_effects,
            offload_over_chars=agent.offload_over_chars,
            reset_tool_choice=agent.reset_tool_choice,
            prices=dict(sorted(agent.prices.items())),
            metadata={name: digest(value) for name, value in sorted(agent.metadata.items())},
            tools={
                schema.name: ToolLimits(
                    timeout_s=tool.timeout_s, max_output_chars=tool.max_output_chars
                )
                for schema in agent.toolbox.schemas()
                if (tool := agent.toolbox.get(schema.name)) is not None
            },
        )

    def max_output_chars(self, tool: str) -> int | None:
        limits = self.tools.get(tool)
        return None if limits is None else limits.max_output_chars

    def changes(self, now: Settings) -> Iterator[str]:
        """Each setting that is not what it was, in words. A tool that is new or gone is a
        change of the requests, which say so."""
        for name in ("sequential_side_effects", "offload_over_chars", "reset_tool_choice"):
            yield from _changed(name, getattr(self, name), getattr(now, name))
        for model in _either(self.prices, now.prices):
            was, is_now = _price(self.prices.get(model)), _price(now.prices.get(model))
            yield from _changed(f"prices[{model!r}]", was, is_now)
        for key in _either(self.metadata, now.metadata):
            if self.metadata.get(key) != now.metadata.get(key):
                yield f"metadata[{key!r}] changed (it tags a request, and no model reads it)"
        for tool, limits in self.tools.items():
            if tool in now.tools:
                for name in ToolLimits.model_fields:
                    was, is_now = getattr(limits, name), getattr(now.tools[tool], name)
                    yield from _changed(f"tools[{tool!r}].{name}", was, is_now)


def _either(was: Mapping[str, Any], now: Mapping[str, Any]) -> list[str]:
    return list(dict.fromkeys([*was, *now]))


def _changed(name: str, was: object, now: object) -> Iterator[str]:
    if was != now:
        yield f"{name} was {was} and is {now}"


def _price(price: Price | None) -> str:
    if price is None:
        return "not set"
    fields = price.model_dump(exclude_none=True).items()
    return "(" + ", ".join(f"{name} {value:g}" for name, value in fields) + ")"


# ---- a tool's result under another max_output_chars --------------------------------------------

_CUT = re.compile(r"\n\[truncated: showing (\d{1,12}) of (\d{1,12}) characters\]\Z")  # by ``cap``


def cut_as_today(text: str, was: int | None, now: int) -> str | None:
    """A logged result as ``max_output_chars=now`` would have left it, or None when today's
    agent would show more of it than the log holds. ``was``: the limit it was logged under;
    None when a bare log does not say. The text is then only cut where it is longer than any
    that an agent with today's limit writes."""
    if was == now:
        return text
    cut = _CUT.search(text)
    # The limit it was cut at. A tool may cut its own text in the same words, at another place.
    if cut is not None and int(cut[1]) == (cut.start() if was is None else was):
        kept = int(cut[1])
        if kept > now:
            return f"{text[:now]}\n[truncated: showing {now} of {cut[2]} characters]"
        return text if was is None or kept == now else None
    return cap(text, now)


__all__ = ["Settings", "ToolLimits", "cut_as_today"]
