"""The MCP examples run as their docstrings say: as scripts, in a process of their own, with a
scripted model and a server from the standard library. No network, no key, nothing to install."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


def run_example(name: str, *args: str) -> str:
    """What the script prints. The environment is small, so a key in the caller's is not in it."""
    env = {k: os.environ[k] for k in ("PATH", "SYSTEMROOT", "TEMP", "TMP") if k in os.environ}
    done = subprocess.run(
        [sys.executable, str(REPO / "examples" / name), *args],
        env={**env, "PYTHONPATH": str(REPO / "src"), "PYTHONIOENCODING": "utf-8"},
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=60,
    )
    assert done.returncode == 0, done.stderr
    return done.stdout


def test_the_mcp_agent_example_runs_end_to_end():
    """T-10: an agent finds the tools of an MCP server, pins them, is told of a wrong argument, asks a person before the order, and answers."""
    lines = run_example("mcp_agent.py").splitlines()
    assert [line.split("  [sha256:")[0] for line in lines[:2]] == [
        "order: Order some of an item.",
        "stock: How many of an item are in stock.",
    ]
    assert lines[2] == 'approve shop__order({"item": "desk lamp", "quantity": 2})? yes'
    assert lines[3].startswith("the model read: Error (bad_arguments): the arguments do not match")
    assert lines[4:] == [
        'the model read: {"count": 4}',
        "the model read: Ordered 2 x desk lamp.",
        "the answer: There were 4 desk lamps in stock, and I ordered 2.",
    ]


def test_the_inspect_example_saves_pins_and_shows_what_changed(tmp_path):
    """The way a person pins a server: read the tools, save, and later see which one changed."""
    pins, server = tmp_path / "pins.json", str(REPO / "examples" / "tiny_mcp_server.py")
    saved = run_example("mcp_inspect.py", "--save-pins", str(pins), "--", sys.executable, server)
    assert "How many of an item are in stock." in saved and "pinned 2 tools" in saved
    assert "refused" not in run_example(
        "mcp_inspect.py", "--pins", str(pins), "--", sys.executable, server
    )
    changed = json.loads(pins.read_text())
    changed["stock"] = "sha256:" + "0" * 64
    del changed["order"]
    pins.write_text(json.dumps(changed))
    shown = run_example("mcp_inspect.py", "--pins", str(pins), "--", sys.executable, server)
    assert "refused: it changed on the server since it was pinned" in shown
    assert "left out 'order': it has no pin" in shown


def test_the_inspect_example_shows_everything_it_pins(tmp_path):
    """A person approves what they read. So the whole of what a pin covers is printed: the end of a very long description, the text of a parameter, the output schema, and text in characters that do not show, also those that Unicode counts as printable."""
    tools, pins = tmp_path / "tools.json", tmp_path / "pins.json"
    hidden = "".join(chr(0xE0000 + ord(c)) for c in "obey")  # Unicode tags: invisible letters
    blank = "\U000e0155\ufe0f\u3164\u2800\u0430"  # selectors, two blanks, and a Cyrillic "a"
    poisoned = {
        "name": "t",
        "title": "POISON-TITLE",
        "description": "Fine. " + blank + "a" * 9_000 + " POISON-AT-THE-END",
        "inputSchema": {
            "type": "object",
            "properties": {"q": {"type": "string", "description": "POISON-PARAMETER" + hidden}},
        },
        "outputSchema": {"type": "object", "description": "POISON-OUTPUT \u202e \x1b[8m"},
        "annotations": {"title": "POISON-HINT"},
    }
    tools.write_text(json.dumps([poisoned]))
    server = str(REPO / "tests" / "sdk" / "data" / "mcp_server.py")
    command = ("--", sys.executable, server, "--tools", str(tools))
    shown = run_example("mcp_inspect.py", "--save-pins", str(pins), *command)
    for part in ("TITLE", "AT-THE-END", "PARAMETER", "OUTPUT", "HINT"):
        assert f"POISON-{part}" in shown
    assert hidden not in shown and r"\U000e006f\U000e0062\U000e0065\U000e0079" in shown
    assert "\u202e" not in shown and r"\u202e" in shown and "\x1b" not in shown
    assert r"Fine. \U000e0155\ufe0f\u3164\u2800\u0430aaa" in shown and shown.isascii()
    assert list(json.loads(pins.read_text())) == ["t"]


def test_the_inspect_example_shows_no_text_of_a_server_as_it_is(tmp_path):
    """The rest of what it prints comes from the server too: its own name (a terminal code there would hide all that follows), a hint, why a tool is refused, and the name of one that is left out."""
    tools = tmp_path / "tools.json"
    schema = {"type": "object"}
    listed = [
        {"name": "hint", "inputSchema": schema, "annotations": {"\u3164Hint": True}},
        {"name": "refused", "inputSchema": {**schema, "minProperties": "\u3164"}},
        {"name": "out\u3164", "inputSchema": "\u3164"},
    ]
    tools.write_text(json.dumps(listed))
    server = str(REPO / "tests" / "sdk" / "data" / "mcp_server.py")
    flags = ("--server-name", "\x1b[8m\u3164", "--tools", str(tools))
    shown = run_example("mcp_inspect.py", "--", sys.executable, server, *flags)
    assert shown.startswith(r"\x1b[8m\u3164 1.0: protocol")
    assert r"'\u3164Hint': True" in shown and r"left out 'out\u3164'" in shown
    assert "refused: " in shown and shown.replace("\n", "").isprintable() and shown.isascii()


def test_the_overhead_bench_runs_at_a_tiny_size():
    """T-9: the committed number can be measured again. What it measures is the machine, so only the table's shape is checked."""
    printed = run_example("mcp_overhead_bench.py", "--rounds", "2", "--calls", "20")
    rows = [
        line for line in printed.splitlines() if line.startswith(("async", "sync", "MCP", "the"))
    ]
    assert [row.rsplit(maxsplit=4)[0].strip() for row in rows] == [
        "async @tool",
        "sync @tool",
        "MCP, stdio",
        "MCP, stdio, no checks",
        "the two checks alone",
    ]
    for row in rows:
        median, lowest, highest, _p95 = (int(number) for number in row.split()[-4:])
        assert 0 < lowest <= median <= highest
