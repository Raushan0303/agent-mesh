"""Tools whose definitions somebody else can change: the tools of an MCP server.

A run keeps the tools it started with (the agent's fingerprint covers them), so a run that waits
for an approval while its server is deployed again could not go on: the agent made after the
deploy has other tools. When it was the application that changed a tool, that is right, because
the old release can still be started and the change was the application's own choice
(``recovery.deploy_check``). Nobody can start an old release of somebody else's server.

So ``run_started`` keeps the definition of every such tool, and an agent that is still connected
to the same servers, and whose other settings are the run's, goes on with it under the tools it
started with:

* a tool that is still what it was is called as before;
* a tool that changed, or is gone, keeps its place in the list the model sees, and every call to
  it ends with a result that says so. Nothing is sent, also when a person had approved the call:
  they approved a call to the tool they knew. Its new text never enters the run. The model still
  reads the old text, so for the taint gate that is as much a stranger's as it was (SEC-23);
* a tool that the server added since is not offered to this run.

A change of the application's own is still refused with ``ReplayError``: a ``ToolPolicy`` that lifts
an approval, an agent without the server, or one that leaves out or renames a tool that the server
still offers. An agent knows a server only by its tools, so one that has none of a server's tools
is refused also when it was the server that took them all away. Such a run goes on once the server
offers a tool again, and the error says so.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

from .errors import ConfigError
from .events import OutsideTool
from .tools import NothingDone, Outside, Tool, Toolbox, ToolContext


class ChangedTool(Tool):
    """The place of a tool that is no longer what it was when the run started. ``now``: a tool
    that the same source offers today; without one, nobody vouches for what the source wrote."""

    def __init__(self, was: OutsideTool, now: Outside | None = None) -> None:
        super().__init__(
            name=was.name,
            description=was.description,
            parameters=was.parameters,
            requires_approval=was.requires_approval,
            side_effect=was.side_effect,
            idempotent=was.idempotent,
        )
        self.outside = (
            Outside(was.source, was.version, {})
            if now is None
            else Outside(was.source, was.version, now.offered, now.trusted)
        )

    def parse(self, arguments: str) -> dict[str, Any]:
        raise self._refusal()

    async def invoke(self, args: dict[str, Any], ctx: ToolContext) -> Any:
        raise self._refusal()

    def _refusal(self) -> NothingDone:
        return NothingDone(
            "the server that offers this tool changed it, or took it away, after this run "
            "started, so it is not called any more. Nothing was sent. Go on without it; a new "
            "run gets the tool as it is now.",
            kind="blocked",
        )


def outside_tools(toolbox: Toolbox) -> tuple[OutsideTool, ...]:
    """The definitions that ``run_started`` keeps, by name."""
    return tuple(
        OutsideTool(
            source=tool.outside.source,
            name=tool.name,
            description=tool.description,
            parameters=tool.parameters,
            requires_approval=tool.requires_approval,
            side_effect=tool.side_effect,
            idempotent=tool.idempotent,
            version=tool.outside.version,
        )
        for tool in toolbox.tools()
        if tool.outside is not None
    )


def as_described(toolbox: Toolbox | None, recorded: Iterable[OutsideTool]) -> list[Tool]:
    """The tools of ``toolbox``, with the ones that somebody else defines as the model of a run that
    recorded these reads them, whatever their server says of them today. For a person who asks
    why a call waits."""
    tools = toolbox.tools() if toolbox is not None else []
    sources = _sources(tools)
    was = [ChangedTool(each, sources.get(each.source)) for each in recorded]
    known = {tool.name for tool in was}
    return [*was, *(tool for tool in tools if tool.name not in known)]


def _sources(tools: Iterable[Tool]) -> dict[str, Outside]:
    """What is known of each source today, by its name. Two clients can have one name: then the
    name is trusted when both are, and it offers what either does."""
    found: dict[str, Outside] = {}
    for now in (tool.outside for tool in tools):
        if now is not None:
            was = found.get(now.source, now)
            trusted = was.trusted and now.trusted
            offered = {**was.offered, **now.offered}
            found[now.source] = Outside(now.source, now.version, offered, trusted)
    return found


def gone_quiet(toolbox: Toolbox, recorded: Iterable[OutsideTool]) -> str:
    """For the error of a run that cannot go on: the servers of which the agent has no tool
    today. Or "" when there is none."""
    missing = sorted({was.source for was in recorded} - _sources(toolbox.tools()).keys())
    if not missing:
        return ""
    return (
        f" The agent has no tool of the MCP server(s) {', '.join(missing)}, which the run started "
        "with. If a server offers none today, the run goes on once it offers a tool again."
    )


def as_started(toolbox: Toolbox, recorded: Iterable[OutsideTool]) -> Toolbox | None:
    """``toolbox`` with the outside tools of a run that recorded these, or None when it is not the
    servers alone that changed, or the tools cannot be put together (one has the name of a tool of
    the application's own)."""
    sources = _sources(toolbox.tools())
    tools = [tool for tool in toolbox.tools() if tool.outside is None]
    for was in recorded:
        source = sources.get(was.source)
        if source is None:  # the application dropped the server, or never had it
            return None
        now = toolbox.get(was.name)
        if now is None and _still_offered(was, source.offered):
            return None
        same = now is not None and now.outside is not None and now.outside.version == was.version
        try:
            tools.append(now if now is not None and same else ChangedTool(was, source))
        except ConfigError:  # a definition no tool can have: the log was edited
            return None
    given = {  # the checks the application gave the toolbox for tools that have none of their own
        t.name: check
        for t in tools
        if t.verify is None and t.side_effect and (check := toolbox.verifier(t.name)) is not None
    }
    try:
        return Toolbox(tools, verifiers=given)
    except ConfigError:
        return None


def _still_offered(was: OutsideTool, offered: Mapping[str, str]) -> bool:
    """Whether the server still has this tool, perhaps changed, or under a name that the
    application gave it since."""
    return was.name in offered or was.version in offered.values()
