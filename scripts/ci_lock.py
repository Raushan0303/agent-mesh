"""Print a lock file for CI: every package the newest allowed versions resolve to today, each
pinned to its version and to the SHA-256 of the file pip would download.

    python scripts/ci_lock.py > .github/ci-lock.txt

Run it where CI runs (Linux, Python 3.14): a hash names one file, and packages with compiled code
have another file for each platform. The security workflow's audit job prints a new one on every
run, so the way to update the lock is to copy it from that job's log, and to read the diff.

pip refuses a file whose hash is not in the lock, so a release that is replaced after it was
locked, or a mirror that serves something else, stops the install:

    python -m pip install --require-hashes --only-binary :all: -r .github/ci-lock.txt
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
# What the lint, test and proof jobs install between them. Not the graphiti extra: only one job
# uses it, and it brings dozens of packages.
WANTED = (".[anthropic,evals,otel,postgres]", "--group", "dev", "--group", "interop", "--group", "otel-test")  # fmt: skip


def resolve() -> dict[str, Any]:
    """What pip would install, as its installation report. Nothing is installed."""
    command = [sys.executable, "-m", "pip", "install", "--quiet", "--dry-run", "--ignore-installed"]
    done = subprocess.run(
        [*command, "--only-binary", ":all:", "--report", "-", *WANTED],
        cwd=ROOT,
        check=True,
        stdout=subprocess.PIPE,
        text=True,
    )
    report: dict[str, Any] = json.loads(done.stdout)
    return report


def lock(report: dict[str, Any]) -> str:
    """The report as a requirements file with hashes. This project, a folder with no hash, is
    left out; any other package without one is an error, since pip could not check it."""
    lines = []
    for package in report["install"]:
        name, version = package["metadata"]["name"], package["metadata"]["version"]
        source = package["download_info"]
        if "dir_info" in source:
            continue
        digest = source.get("archive_info", {}).get("hashes", {}).get("sha256")
        if not digest:
            raise SystemExit(f"{name} {version} has no SHA-256 in pip's report")
        written = re.sub(r"[-_.]+", "-", name).lower()  # as pip compares names
        lines.append(f"{written}=={version} --hash=sha256:{digest}")
    made_with = f"# Made by scripts/ci_lock.py on {sys.platform}, Python {sys.version.split()[0]}."
    return "\n".join([made_with, *sorted(lines)]) + "\n"


if __name__ == "__main__":
    sys.stdout.write(lock(resolve()))
