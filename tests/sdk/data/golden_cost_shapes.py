"""Write the golden logs of the two fields that ADR 0001's amendment of 2026-12-27 added to
model_responded in schema version 1, one run each:

* golden-v1-shapes-cost-by-model.jsonl: cost_by_model holds what each model of a call cost, one
  of them unknown; prefix_break is "settings" (a forced tool choice that let go), "tools" (a
  provider edited a schema in place) and null.
* golden-v1-shapes-defaults-cost-by-model.jsonl: the same, with every token count that has a
  default left out of the parts. No real run leaves them out, so they are deleted here, and each
  line gets its checksum again.

This script is how the logs were made; it never runs in the tests. A golden log is never
edited or remade on purpose, so it refuses to write over one:

    PYTHONPATH=src python tests/sdk/data/golden_cost_shapes.py tests/sdk/data
"""

from __future__ import annotations

import asyncio
import json
import sys
import tempfile
import zlib
from pathlib import Path

from meshloop import Agent, JsonlJournal, ModelRequest, ModelResponse, Price, tool
from meshloop.testing import FakeLLM, call, calls, reply
from meshloop.types import ModelUsage, Usage

MODEL = "fake"
PRICES = {MODEL: Price(input=1.0, output=2.0), "stand-in": Price(input=3.0, output=6.0)}
USAGE = Usage(input_tokens=100, output_tokens=10)


@tool
def read_orders(page: int) -> str:
    """Read one page of the orders.

    Args:
        page: the page number.
    """
    return f"orders of page {page}: all paid"


def served_by(response: ModelResponse, *models: str) -> ModelResponse:
    """``response``, as a server-side fallback gives it: each of ``models`` ran in turn."""
    parts = tuple(ModelUsage(model=model, usage=USAGE) for model in models)
    total = sum((part.usage for part in parts), Usage())
    return response.model_copy(
        update={"usage": total, "usage_by_model": parts, "model": models[-1]}
    )


def edits_a_schema(request: ModelRequest) -> ModelResponse:
    request.tools[0].parameters.pop("additionalProperties")
    return calls(call("read_orders", {"page": 2}, id="c2"), usage=USAGE, model=MODEL)


def without_token_counts(line: bytes) -> bytes:
    """``line`` with the parts' token counts left out, and the checksum of what is left."""
    raw = json.loads(line)
    del raw["crc"]
    for part in raw["event"].get("cost_by_model", ()):
        part["usage"] = {}
    head = json.dumps(raw, ensure_ascii=False, separators=(",", ":")).encode()[:-1]
    return head + b',"crc":"' + f"{zlib.crc32(head):08x}".encode() + b'"}'


async def write(folder: Path, name: str, *, leave_out: bool = False) -> None:
    run_id = f"golden-v1-shapes-{name}"
    target = folder / f"{run_id}.jsonl"
    if target.exists():
        raise SystemExit(f"{target} exists: a golden log is never written again")
    llm = FakeLLM(
        served_by(calls(call("read_orders", {"page": 1}, id="c1")), MODEL, "stand-in"),
        edits_a_schema,
        served_by(reply("None: all are paid."), MODEL, "unpriced"),
    )
    with tempfile.TemporaryDirectory() as scratch:
        journal = JsonlJournal(scratch)
        agent = Agent(
            MODEL,
            provider=llm,
            tools=[read_orders],
            system="You help with orders.",
            journal=journal,
            prices=PRICES,
            max_output_tokens=500,
            tool_choice="required",
        )
        result = await agent.arun("Which orders are unpaid?", run_id=run_id)
        assert result.ok and result.prefix_break_causes == {2: "settings", 3: "tools"}, result
        lines = journal.path(run_id).read_bytes().splitlines()
    if leave_out:
        lines = [without_token_counts(line) for line in lines]
    target.write_bytes(b"".join(line + b"\n" for line in lines))


async def main(folder: Path) -> None:
    await write(folder, "cost-by-model")
    await write(folder, "defaults-cost-by-model", leave_out=True)


if __name__ == "__main__":
    asyncio.run(main(Path(sys.argv[1])))
