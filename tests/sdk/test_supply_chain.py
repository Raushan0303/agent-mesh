"""The CI workflows run exactly the code they were reviewed with (SEC-9, SEC-11).

A tag such as ``actions/checkout@v7`` can be moved to another commit by whoever controls the
action's repository, and the next CI run would execute it with this repository's token. So
every action is pinned to a full 40-character commit SHA, with its version in a comment for
the reader and for Dependabot, which proposes each update as a pull request. These tests read
the files as text, so they need no YAML library and run offline.
"""

from __future__ import annotations

import importlib.util
import re
from pathlib import Path
from types import ModuleType
from typing import Any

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


def _ci_lock() -> ModuleType:
    spec = importlib.util.spec_from_file_location("ci_lock", ROOT / "scripts" / "ci_lock.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _package(name: str, source: dict[str, Any]) -> dict[str, Any]:
    return {"metadata": {"name": name, "version": "1.2"}, "download_info": source}


def test_the_lock_pins_every_package_to_the_hash_of_its_file() -> None:
    """SEC-9: made from pip's own report. This project has no hash, and any other package without one would be an install nobody can check."""
    lock = _ci_lock().lock
    wheel = {"archive_info": {"hashes": {"sha256": "ab" * 32}}}
    ours = _package("meshloop", {"dir_info": {}})
    first, *lines = lock(
        {"install": [ours, _package("Typing_Extensions", wheel), _package("anyio", wheel)]}
    ).splitlines()
    assert first.startswith("#")
    assert lines == [
        f"anyio==1.2 --hash=sha256:{'ab' * 32}",
        f"typing-extensions==1.2 --hash=sha256:{'ab' * 32}",
    ]
    with pytest.raises(SystemExit, match=r"anyio 1\.2 has no SHA-256"):
        lock({"install": [_package("anyio", {"archive_info": {}})]})


def test_a_committed_lock_has_a_hash_on_every_line() -> None:
    """A line without a hash would switch pip's check off for that package, or stop the install."""
    path = ROOT / ".github" / "ci-lock.txt"
    if not path.exists():
        pytest.skip("no lock yet: the security workflow's audit job prints one")
    lines = [line for line in path.read_text().splitlines() if not line.startswith("#")]
    assert all(re.fullmatch(r"[a-z0-9-]+==\S+ --hash=sha256:[0-9a-f]{64}", line) for line in lines)
    assert {"httpx", "pydantic", "pytest"} <= {line.partition("==")[0] for line in lines}


def test_ci_audits_the_dependencies_and_runs_the_sandbox_in_docker() -> None:
    """SEC-5, SEC-9: both need what a test here cannot have, so this only holds that the jobs are there and that the sandbox's cannot pass by skipping."""
    workflow = (ROOT / ".github" / "workflows" / "security.yml").read_text()
    assert "python -m pip_audit" in workflow and "schedule:" in workflow
    assert 'MESHLOOP_DOCKER_TESTS: "1"' in workflow
    assert "python scripts/proofs.py --check --env docker" in workflow


def test_a_missing_lock_cannot_read_as_a_check_that_passed() -> None:
    """SEC-9: without the lock the job checked nothing and was green for ever. The weekly run now fails, so somebody looks."""
    workflow = (ROOT / ".github" / "workflows" / "security.yml").read_text()
    missing = workflow.partition("hashFiles('.github/ci-lock.txt') == ''")[2]
    step = missing.partition("- if:")[0]
    assert "GITHUB_STEP_SUMMARY" in step
    assert re.search(r"schedule \| workflow_dispatch\) exit 1", step)


def test_there_is_a_private_way_to_report_a_vulnerability() -> None:
    """SEC-11: a finder needs a way to report that is not a public issue."""
    policy = (ROOT / "SECURITY.md").read_text()
    assert "private vulnerability reporting" in policy
    assert "THREAT_MODEL.md" in policy
