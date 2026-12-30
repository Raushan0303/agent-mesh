"""A tool keeps its function's types under ``mypy --strict``.

The package ships py.typed, a promise that its types are checked; for a tool that means a
call to it is checked like a call to the function it wraps. This test runs mypy itself on a
small program, so it proves what a user's type checker reports.
"""

import re
import textwrap
from pathlib import Path

import pytest

import meshloop

mypy_api = pytest.importorskip("mypy.api")

# Packages mypy need not read to check a call to a tool. Skipping them keeps the check well
# under a second.
SKIPPED = (
    "annotated_types",
    "anthropic",
    "anyio",
    "certifi",
    "h11",
    "httpcore",
    "httpx",
    "httpx2",
    "idna",
    "pydantic",
    "pydantic_core",
    "sniffio",
    "typing_inspection",
)

PROGRAM = '''\
from meshloop.tools import tool


@tool
def get_price(sku: str, quantity: int = 1) -> float:
    """Look up the price of an item."""
    return 9.99 * quantity


@tool(side_effect=True, timeout_s=5)
async def send_email(to: str) -> bool:
    """Send an email."""
    return True


reveal_type(get_price("usb-c", 2))
reveal_type(send_email)
get_price(123, "extra", nonsense=True)
'''


def line_of(text: str) -> int:
    [number] = [n for n, line in enumerate(PROGRAM.splitlines(), 1) if line.startswith(text)]
    return number


def test_a_tool_keeps_its_functions_types_under_mypy(tmp_path: Path) -> None:
    """@tool returned a FunctionTool whose __call__ took (*args: Any, **kwargs: Any) and returned Any: under mypy --strict, a call to a tool returned Any and a call with the wrong arguments type-checked. The tool now carries its function's parameters and return type, in both forms of the decorator."""
    program = tmp_path / "program.py"
    program.write_text(PROGRAM)
    config = tmp_path / "mypy.ini"
    config.write_text(
        textwrap.dedent(f"""\
            [mypy]
            strict = True
            mypy_path = {Path(meshloop.__file__).resolve().parent.parent}
            cache_dir = {tmp_path / "cache"}

            [mypy-meshloop.*]
            follow_imports = silent

            [{",".join(f"{name}.*" for name in SKIPPED)}]
            follow_imports = skip
            """)
    )
    report, errors, _ = mypy_api.run(["--config-file", str(config), str(program)])
    assert errors == ""
    found = {
        (int(m["line"]), m["kind"], m["text"])
        for m in re.finditer(
            r"^.*?program\.py:(?P<line>\d+): (?P<kind>\w+): (?P<text>.*)$", report, re.M
        )
    }
    revealed = {line: text for line, kind, text in found if text.startswith("Revealed type")}
    assert re.fullmatch(
        r'Revealed type is "(builtins\.)?float"', revealed[line_of("reveal_type(get_price")]
    )
    assert re.fullmatch(
        r'Revealed type is "meshloop\.tools\.FunctionTool\[\[to: (builtins\.)?str\], '
        r'typing\.Coroutine\[Any, Any, (builtins\.)?bool\]\]"',
        revealed[line_of("reveal_type(send_email")],
    )
    wrong_call = line_of("get_price(123")
    assert {line for line, kind, _ in found if kind == "error"} == {wrong_call}  # nothing else
    assert {
        re.search(r"\[([a-z-]+)\]$", text)[1] for line, kind, text in found if kind == "error"
    } == {
        "call-arg",  # nonsense=True
        "arg-type",  # 123 for sku, "extra" for quantity
    }
