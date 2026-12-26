"""The CI workflows run exactly the code they were reviewed with (SEC-9, SEC-11).

A tag such as ``actions/checkout@v7`` can be moved to another commit by whoever controls the
action's repository, and the next CI run would execute it with this repository's token. So
every action is pinned to a full 40-character commit SHA, with its version in a comment for
the reader and for Dependabot, which proposes each update as a pull request. These tests read
the files as text, so they need no YAML library and run offline.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
WORKFLOWS = sorted((ROOT / ".github" / "workflows").glob("*.y*ml"))
USES = re.compile(r"^\s*(?:-\s*)?uses:\s*(\S+)(.*)$")
PINNED = re.compile(r"^[\w.-]+/[\w./-]+@[0-9a-f]{40}$")


def test_the_workflows_are_found() -> None:
    assert ROOT / ".github" / "workflows" / "ci.yml" in WORKFLOWS


@pytest.mark.parametrize("path", WORKFLOWS, ids=lambda p: p.name)
def test_every_action_is_pinned_to_a_commit_sha_with_its_version_noted(path: Path) -> None:
    """SEC-9: an action named by a tag or a branch runs whatever that name points at on the day."""
    uses = [m.groups() for line in path.read_text().splitlines() if (m := USES.match(line))]
    assert uses, f"{path.name} uses no action: the pattern no longer reads it"
    for action, rest in uses:
        if action.startswith("./"):
            continue  # an action from this repository is pinned by the commit itself
        assert PINNED.match(action), f"{path.name}: {action} is not pinned to a full commit SHA"
        assert re.match(r"\s+#\s*v\d", rest), f"{path.name}: {action} has no '# vX' comment"


def test_dependabot_updates_the_pinned_actions() -> None:
    """SEC-9: pins that nobody updates go stale; Dependabot proposes each new release."""
    config = (ROOT / ".github" / "dependabot.yml").read_text()
    assert re.search(r"package-ecosystem:\s*github-actions", config)
    assert re.search(r"package-ecosystem:\s*pip", config)


def test_there_is_a_private_way_to_report_a_vulnerability() -> None:
    """SEC-11: a finder needs a way to report that is not a public issue."""
    policy = (ROOT / "SECURITY.md").read_text()
    assert "private vulnerability reporting" in policy
    assert "THREAT_MODEL.md" in policy
