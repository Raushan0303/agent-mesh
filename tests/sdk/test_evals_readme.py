"""The Evals section of README-meshloop.md, followed as a new user would follow it (E7).

The test saves the section's file, then runs each line of its shell blocks, in order, in one
folder: real processes, with the exit codes the text promises and the output it shows. So a line
that no longer works, or a flag that was renamed, fails here and not on somebody's first day.
"""

from __future__ import annotations

import os
import re
import shlex
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
_BLOCK = re.compile(r"^```(\w+)\n(.*?)^```", re.DOTALL | re.MULTILINE)


def section() -> list[tuple[str, str]]:
    """The Evals section's blocks, as (language, text), with lines that go on joined."""
    text = (ROOT / "README-meshloop.md").read_text(encoding="utf-8")
    body = text.partition("\n## Evals\n")[2].partition("\n## ")[0]
    return [(match[1], match[2].replace("\\\n", " ")) for match in _BLOCK.finditer(body)]


def run(line: str, folder: Path) -> subprocess.CompletedProcess[str]:
    """One line of a shell block, with this Python and this meshloop."""
    command = shlex.split(line, comments=True)
    if command[0] == "python":
        command[0] = sys.executable
    path = os.pathsep.join([str(ROOT / "src"), os.environ.get("PYTHONPATH", "")])
    # The keys a developer's shell may hold are left out: the section promises to need none.
    kept = {name: value for name, value in os.environ.items() if not name.endswith("_API_KEY")}
    return subprocess.run(
        command,
        cwd=folder,
        env={**kept, "PYTHONPATH": path},
        capture_output=True,
        text=True,
        check=False,
    )


def test_a_user_can_follow_the_evals_section_line_by_line(tmp_path):
    """Save the file, run the suite, compare with a baseline, record a run and replay it; then make the change the text suggests, and see what the text shows."""
    blocks = section()
    (code,) = (text for language, text in blocks if language == "python")
    (shown,) = (text for language, text in blocks if language == "text")
    lines = [line for language, text in blocks if language == "bash" for line in text.splitlines()]
    assert {language for language, _ in blocks} == {"python", "bash", "text"} and len(lines) == 5
    file = tmp_path / "support_evals.py"
    file.write_text(code)

    printed = []
    for line in lines:
        done = run(line, tmp_path)
        assert done.returncode == 0, (line, done.stdout, done.stderr)
        printed.append(done.stdout)
    suite, _, compared, _, replayed = printed
    assert "6/6" in suite and "budget $0.0007 of $0.5000" in suite
    assert "\nOK\n" in compared and "a mean trial, against the baseline's: cost $" in compared
    assert "where-is-42: OK (model calls replayed: 2)" in replayed

    file.write_text(code.replace(" Look orders up first.", ""))
    changed = run(lines[-1], tmp_path)
    assert changed.returncode == 1 and changed.stdout == shown
    accepted = run(lines[-1] + " --update", tmp_path)
    assert accepted.returncode == 0, accepted.stderr
    assert run(lines[-1], tmp_path).returncode == 0
