"""Run logs and pinned test data keep the exact bytes they were written with.

Each JSONL line carries a checksum over its exact bytes, and the golden logs are pinned by
SHA-256. A checkout that rewrites "\\n" as "\\r\\n" (git's core.autocrlf, the default on Windows)
breaks both, so .gitattributes marks these files -text. These tests fail, naming the file, if a
checkout or an editor converts one again. A carriage return inside a JSON string is always
escaped, so no correct line holds a raw CR byte.
"""

from __future__ import annotations

from pathlib import Path

import pytest

DATA = Path(__file__).parent / "data"
PINNED = sorted([*DATA.glob("*.jsonl"), *DATA.glob("*.json")])


def test_the_pinned_data_is_found() -> None:
    assert DATA / "golden-v1.jsonl" in PINNED
    assert DATA / "record-schema-v1.json" in PINNED


@pytest.mark.parametrize("path", PINNED, ids=lambda p: p.name)
def test_pinned_data_keeps_unix_line_endings(path: Path) -> None:
    assert b"\r" not in path.read_bytes(), (
        f"{path.name} holds CR bytes: its line endings were converted on checkout. "
        "It must stay -text in .gitattributes."
    )
