"""The built-in ``read_result`` tool: it pages back a tool result that was kept whole in the
log while the model was shown only a preview of it (``Agent(offload_over_chars=...)``, ADR
0009). The preview, the handle and the pages are in ``context.py``; the stored text comes
from the run's own log (``RunState.stored_outputs``), so a page is the same on every resume.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from .context import _PAGE_CHARS, READ_RESULT, READ_RESULT_SCHEMA, page
from .events import ToolOutputStored
from .tools import Tool, ToolContext, ToolFailure, _explain

# The shortest limit offloading takes. A preview is about 2,100 characters, so a stored text
# is always longer than what the model is shown instead of it.
OFFLOAD_LEAST = 2_500


class _Arguments(BaseModel):
    """What ``READ_RESULT_SCHEMA`` allows."""

    model_config = ConfigDict(extra="forbid")

    handle: str
    offset: int = Field(default=0, ge=0)
    limit: int = Field(default=_PAGE_CHARS, ge=1, le=_PAGE_CHARS)


class ReadResult(Tool):
    """``read_result`` over the outputs one run has stored. Read-only: it reads the log's fold
    and nothing else."""

    def __init__(self, stored: Mapping[str, ToolOutputStored]) -> None:
        schema = READ_RESULT_SCHEMA
        super().__init__(
            name=schema.name, description=schema.description, parameters=schema.parameters
        )
        self._stored = stored

    def parse(self, arguments: str) -> dict[str, Any]:
        raw = super().parse(arguments)
        try:
            return _Arguments.model_validate(raw).model_dump()
        except ValidationError as exc:
            raise ToolFailure("bad_arguments", _explain(exc)) from None

    async def invoke(self, args: dict[str, Any], ctx: ToolContext) -> str:
        handle, offset = args["handle"], args["offset"]
        stored = self._stored.get(handle)
        if stored is None:
            known = ", ".join(self._stored) or "none"
            raise ToolFailure(
                "bad_arguments",
                f"no stored result has the handle {handle!r}. Handles of this run: {known}.",
            )
        text = stored.text
        if offset >= len(text):
            return f"[nothing at offset {offset}: this result has {len(text):,} characters]"
        shown = page(text, offset, args["limit"])
        end = offset + len(shown)
        if end >= len(text):
            return shown
        return f'{shown}\n[next: {READ_RESULT}("{handle}", offset={end})]'
