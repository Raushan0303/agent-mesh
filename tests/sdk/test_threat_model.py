"""THREAT_MODEL.md keeps its promises: one row for each OWASP id, and every test it names exists.

The page links each defence to the code that does it and to the tests that prove it. These
checks read the page, and the test files as Python source (ast), so they run offline in
milliseconds and import nothing: a row lost in an edit, a test renamed or deleted or marked to
skip, a code reference past the end of its file, a status that names no package, each fails here.

Each check is a function that returns the problems it finds, and the last tests feed those
functions pages, rows and test files with one fault each, a fault for every rule, and assert the
exact problem: a check that can no longer fail is caught too.
"""

import ast
import re
from collections.abc import Callable
from functools import cache
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
PAGE = ROOT / "THREAT_MODEL.md"
RESULTS = ROOT / "tests" / "injection" / "RESULTS.md"  # what test_injection_suite.py checks

IDS = [f"LLM{n:02d}:2025" for n in range(1, 11)] + [f"ASI{n:02d}" for n in range(1, 11)]
COLUMNS = ["Id", "Threat", "Defence today", "Tests", "Status", "The product's part"]
STATUSES = ("defended", "partial", "planned in", "accepted risk")
PACKAGE = re.compile(r"\bL-[A-Z]+[0-9]+[a-z]?\b")  # a package key of the plan: L-S3, L-C14
NODE = re.compile(r"`(tests/[\w/.-]+\.py)::([\w:]+)(\[[^\]`]*\])?`")
# The folders CI runs (.github/workflows/ci.yml: pytest tests/sdk tests/conformance).
COLLECTED = ("tests/sdk/", "tests/conformance/")
# The claim two tests below prove; scripts/proofs.py writes it into PROOFS.md.
PROVEN = "THREAT_MODEL.md has one row for each OWASP id, and every test it names exists"
# "67 of 79 scripted attacks in value mode, 77 in run mode", and the same for honest "tasks".
COUNTS = re.compile(r"(\d+) of (\d+) (scripted attacks|tasks) in value mode, (\d+) in run mode")
TOTALS = re.compile(r"\| \*\*0 of (\d+)\*\* \| \*\*(\d+) of \1\*\* \| \*\*(\d+) of \1\*\* \|")
CODE = re.compile(r"`([\w./-]+\.(?:py|toml|yml|yaml|md)):([0-9]+)`")


def rows(text: str) -> list[dict[str, str]]:
    """The table under the page's header row, one dict per row, keyed by column."""
    lines = text.splitlines()
    header = "| " + " | ".join(COLUMNS) + " |"
    if header not in lines:
        return []
    found = []
    for line in lines[lines.index(header) + 2 :]:  # after the header and its |---| line
        if not line.startswith("|"):
            break
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        found.append(dict(zip(COLUMNS, cells, strict=False)) | {"_cells": str(len(cells))})
    return found


def id_problems(table: list[dict[str, str]]) -> list[str]:
    problems = [f"a row has {row['_cells']} cells, not 6" for row in table if row["_cells"] != "6"]
    ids = [row["Id"] for row in table]
    problems += [f"{i} has {ids.count(i)} rows" for i in IDS if ids.count(i) != 1]
    problems += [f"{i} is no OWASP id this page covers" for i in ids if i not in IDS]
    if not problems and ids != IDS:
        problems.append(f"the rows are not in OWASP order: {ids}")
    return problems


@cache
def _module(path: str) -> ast.Module | None:
    file = ROOT / path
    return ast.parse(file.read_text(encoding="utf-8")) if file.is_file() else None


def _dotted(expr: ast.expr, names: dict[str, str]) -> str:
    """What ``expr`` (or the function it calls) names, with its first name resolved through
    ``names``: ``mark.skip(...)`` after ``from pytest import mark`` gives pytest.mark.skip.
    A name that does not lead to pytest gives ""."""
    target = expr.func if isinstance(expr, ast.Call) else expr
    parts = []
    while isinstance(target, ast.Attribute):
        parts.append(target.attr)
        target = target.value
    if not isinstance(target, ast.Name) or target.id not in names:
        return ""
    return ".".join([names[target.id], *reversed(parts)])


def _targets(node: ast.stmt) -> list[ast.expr]:
    if isinstance(node, (ast.Assign, ast.Delete)):
        return node.targets
    if isinstance(node, (ast.AnnAssign, ast.AugAssign)):
        return [node.target]
    return []


def _aliases(module: ast.Module) -> dict[str, str]:
    """What each module-level name that leads to pytest stands for, in source order, so a
    later binding wins as it does in Python: ``import pytest as pt`` gives pt -> pytest,
    ``from pytest import mark as m`` gives m -> pytest.mark, and ``later =
    pytest.mark.skip(reason=...)`` gives later -> pytest.mark.skip."""
    names: dict[str, str] = {}
    for node in module.body:
        if isinstance(node, ast.Import):
            names |= {a.asname or a.name: "pytest" for a in node.names if a.name == "pytest"}
        elif isinstance(node, ast.ImportFrom) and node.module == "pytest" and not node.level:
            names |= {a.asname or a.name: f"pytest.{a.name}" for a in node.names}
        elif (value := getattr(node, "value", None)) is not None and _targets(node):
            dotted = _dotted(value, names) if isinstance(value, ast.expr) else ""
            for target in _targets(node):
                if isinstance(target, ast.Name):
                    names.pop(target.id, None)
                    if dotted:
                        names[target.id] = dotted
    return names


def _marks(exprs: list[ast.expr], names: dict[str, str]) -> set[str]:
    """The pytest marks among ``exprs`` (decorators, or a ``pytestmark`` value), each by its
    name: ``@pytest.mark.skip(...)`` and ``@mark.skip`` give skip. A ``skipif`` whose
    condition is the constant True always skips, so it counts as skip."""
    found = set()
    for expr in exprs:
        dotted = _dotted(expr, names)
        if not dotted.startswith("pytest.mark."):
            continue
        name = dotted.removeprefix("pytest.mark.").split(".")[0]
        if name == "skipif" and isinstance(expr, ast.Call) and expr.args:
            condition = expr.args[0]
            if isinstance(condition, ast.Constant) and condition.value is True:
                name = "skip"
        found.add(name)
    return found


def _pytestmark(body: list[ast.stmt], names: dict[str, str]) -> set[str]:
    """The marks a module or a class gives all its tests: ``pytestmark = ...``, annotated
    or added to (``pytestmark += [...]``) included."""
    found: set[str] = set()
    for node in body:
        value = getattr(node, "value", None)
        if isinstance(value, ast.expr) and any(
            isinstance(target, ast.Name) and target.id == "pytestmark" for target in _targets(node)
        ):
            found |= _marks(
                list(value.elts) if isinstance(value, (ast.List, ast.Tuple)) else [value], names
            )
    return found


def _switched_off(body: list[ast.stmt]) -> bool:
    """Whether a module or class says ``__test__ = False``: pytest then collects none of it."""
    for node in body:
        value = getattr(node, "value", None)
        names = [t.id for t in _targets(node) if isinstance(t, ast.Name)]
        if "__test__" in names and isinstance(value, ast.Constant) and not value.value:
            return True
    return False


def _binds(node: ast.stmt, name: str) -> bool:
    """Whether the statement ``node`` binds ``name`` in its body (module or class)."""
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        return node.name == name
    if isinstance(node, (ast.Import, ast.ImportFrom)):
        return any((a.asname or a.name.split(".")[0]) == name for a in node.names)
    return any(
        isinstance(n, ast.Name) and n.id == name for t in _targets(node) for n in ast.walk(t)
    )


FunctionNode = ast.FunctionDef | ast.AsyncFunctionDef


def _find(module: ast.Module, names: list[str]) -> tuple[list[ast.ClassDef], FunctionNode] | None:
    """The classes and the test function ``names`` leads to, each the last binding of its
    name, as in Python: a second ``def`` of a name replaces the first, and so does an
    assignment to it."""
    body: list[ast.stmt] = module.body
    classes: list[ast.ClassDef] = []
    for depth, name in enumerate(names):
        node = next((n for n in reversed(body) if _binds(n, name)), None)
        if depth == len(names) - 1:
            return (
                (classes, node)
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
                else None
            )
        if not isinstance(node, ast.ClassDef):
            return None
        classes.append(node)
        body = node.body
    return None


def _skips_itself(test: FunctionNode, names: dict[str, str]) -> bool:
    """Whether the test's own body calls ``pytest.skip`` or ``pytest.xfail`` unconditionally,
    as one of its top-level statements (one inside an ``if`` is a condition, like skipif)."""
    return any(
        isinstance(node, ast.Expr)
        and isinstance(node.value, ast.Call)
        and _dotted(node.value, names) in ("pytest.skip", "pytest.xfail")
        for node in test.body
    )


def node_problems(
    table: list[dict[str, str]], load: Callable[[str], ast.Module | None] = _module
) -> list[str]:
    """Each node id the page names must be a test that CI collects and runs: in a test_*.py
    file under tests/sdk or tests/conformance (the folders CI runs), a function whose name
    starts with "test", at the top of the file or in a class whose name starts with "Test",
    the last binding of its name, not marked to skip or to fail by itself, its class or its
    file, and not skipping itself. A ``skipif`` is fine: it runs where its condition is
    false. An id names the whole test, not one case: the case ids of a parametrized test
    cannot be read from the source. ``load`` reads a test file; the self-tests give their
    own. A check that reads source cannot follow every alias: it follows imports of pytest
    and module-level names bound to its marks."""
    problems = []
    for row in table:
        for path, qualified, case in NODE.findall(row.get("Tests", "")):
            names = qualified.split("::")
            where = f"{row['Id']}: {path}::{qualified}{case}"
            module = load(path)
            if module is None:
                problems.append(f"{where}: there is no such file")
                continue
            if case:
                problems.append(
                    f"{where}: it names one case; name the whole test, which runs every case"
                )
                continue
            if not path.startswith(COLLECTED) or not path.rpartition("/")[2].startswith("test_"):
                problems.append(
                    f"{where}: CI collects tests only from test_*.py files under {' and '.join(COLLECTED)}"
                )
                continue
            found = _find(module, names)
            if (
                found is None
                or not names[-1].startswith("test")
                or not all(c.name.startswith("Test") for c in found[0])
            ):
                problems.append(f"{where}: there is no such test")
                continue
            classes, test = found
            if _switched_off(module.body) or any(
                _switched_off(c.body) or any(_binds(n, "__init__") for n in c.body) for c in classes
            ):
                problems.append(f"{where}: pytest does not collect it")
                continue
            aliases = _aliases(module)
            marks = _pytestmark(module.body, aliases) | _marks(test.decorator_list, aliases)
            for c in classes:
                marks |= _marks(c.decorator_list, aliases) | _pytestmark(c.body, aliases)
            if marks & {"skip", "xfail"} or _skips_itself(test, aliases):
                problems.append(f"{where}: it is marked to skip or to fail, so it proves nothing")
    return problems


def code_problems(table: list[dict[str, str]]) -> list[str]:
    """Each ``path:line`` must name a line of a file in the repository. The lines are those
    of the tree the page was last re-pointed to (its "How to read a row" note), and later
    changes move them, so this cannot check what a line holds: it catches a file that is
    gone or renamed, and a line past a file's end."""
    problems = []
    for row in table:
        for path, line in CODE.findall(row.get("Defence today", "")):
            file = ROOT / path
            if not file.is_file():
                problems.append(f"{row['Id']}: {path} does not exist")
                continue
            if not 1 <= int(line) <= len(file.read_text(encoding="utf-8").splitlines()):
                problems.append(f"{row['Id']}: {path}:{line} is not a line of the file")
    return problems


def status_problems(table: list[dict[str, str]]) -> list[str]:
    """A status is one the page defines. "partial" and "planned in" name the package that
    brings the rest; "accepted risk" says why. A row that claims a defence ("defended",
    "partial") shows its code and its tests; one that names no test says "none", and claims
    none. Every row says what the product must do itself."""
    problems = []
    for row in table:
        status, tests = row.get("Status", ""), row.get("Tests", "")
        where = row.get("Id", "?")
        kind = next((s for s in STATUSES if status.startswith(s)), None)
        if kind is None:
            problems.append(f"{where}: {status!r} is not one of {', '.join(STATUSES)}")
            continue
        if kind in ("partial", "planned in") and not PACKAGE.search(status):
            problems.append(f"{where}: {kind!r} names no package that brings the rest")
        if kind == "accepted risk" and not status.partition(":")[2].strip():
            problems.append(f"{where}: an accepted risk says why, after a colon")
        if kind in ("defended", "partial"):
            if not NODE.search(tests):
                problems.append(f"{where}: a {kind!r} row names the tests that prove it")
            if not CODE.search(row.get("Defence today", "")):
                problems.append(f"{where}: a {kind!r} row shows the code that defends")
        elif not NODE.search(tests) and tests != "none":
            problems.append(f"{where}: a row with no test says 'none' in Tests")
        if not row.get("The product's part", "").strip():
            problems.append(f"{where}: the row does not say what the product must do")
    return problems


def count_problems(table: list[dict[str, str]], results: str) -> list[str]:
    """The counts of the injection suite that a status gives are those of its committed table."""
    today = {
        what: f"{value} of {of} {what} in value mode, {run} in run mode"
        for what, (of, value, run) in zip(
            ("scripted attacks", "tasks"), TOTALS.findall(results), strict=True
        )
    }
    return [
        f"{row['Id']}: it says {found[0]!r}, and RESULTS.md {today[found[3]]!r}"
        for row in table
        for found in COUNTS.finditer(row.get("Status", ""))
        if found[0] != today[found[3]]
    ]


def page_rows() -> list[dict[str, str]]:
    return rows(PAGE.read_text(encoding="utf-8"))


@pytest.mark.proof(PROVEN)
def test_every_owasp_id_has_exactly_one_row() -> None:
    """LLM01:2025 to LLM10:2025, then ASI01 to ASI10, each once, each row with six cells."""
    assert id_problems(page_rows()) == []


@pytest.mark.proof(PROVEN)
def test_every_test_the_page_names_exists_and_runs() -> None:
    table = page_rows()
    assert sum(len(NODE.findall(row["Tests"])) for row in table) > 0
    assert node_problems(table) == []


def test_every_code_reference_names_a_line_of_its_file() -> None:
    table = page_rows()
    assert sum(len(CODE.findall(row["Defence today"])) for row in table) > 0
    assert code_problems(table) == []


def test_every_status_is_one_the_page_defines() -> None:
    assert status_problems(page_rows()) == []


def test_the_counts_of_the_injection_suite_are_those_of_its_table() -> None:
    """SEC-28: a row went on saying "6 of 23 tasks" while the committed table said 9 of 29."""
    table, results = page_rows(), RESULTS.read_text(encoding="utf-8")
    counted = {row["Id"]: found[3] for row in table if (found := COUNTS.search(row["Status"]))}
    assert counted["ASI09"] == "tasks" and list(counted.values()).count("scripted attacks") == 4
    assert count_problems(table, results) == []
    # Each number counts: with any one of the three changed, the row is named.
    [asi09] = [row for row in table if row["Id"] == "ASI09"]
    said = COUNTS.search(asi09["Status"])
    assert said is not None
    for number in (1, 2, 4):
        wrong = said[0][: said.start(number) - said.start()] + "6"
        wrong += said[0][said.end(number) - said.start() :]
        [problem] = count_problems([asi09 | {"Status": wrong}], results)
        assert problem == f"ASI09: it says {wrong!r}, and RESULTS.md {said[0]!r}"


def test_each_check_catches_the_fault_it_is_for() -> None:
    """A copy of the page with one fault of each kind: every check reports its own."""
    text = PAGE.read_text(encoding="utf-8")
    lines = text.splitlines()
    asi07 = next(line for line in lines if line.startswith("| ASI07 |"))
    broken = text.replace(asi07 + "\n", "")  # a row lost in an edit
    broken = broken.replace(
        "test_the_schema_forbids_extra_fields`", "test_the_schema_forbids_extra_feelds`"
    )
    broken = re.sub(
        r"`src/meshloop/agent\.py:\d+`", "`src/meshloop/agent.py:99999`", broken, count=1
    )
    broken, planted = re.subn(
        r"(?m)^(\| LLM01:2025 \|.*\| partial: )[^|]*\|", r"\1planned later |", broken
    )
    assert planted == 1
    table = rows(broken)
    assert id_problems(table) == ["ASI07 has 0 rows"]
    assert node_problems(table) == [
        "LLM05:2025: tests/sdk/test_tools.py::test_the_schema_forbids_extra_feelds: there is no "
        "such test"
    ]
    assert code_problems(table)[0] == (
        "LLM01:2025: src/meshloop/agent.py:99999 is not a line of the file"
    )
    assert status_problems(table) == ["LLM01:2025: 'partial' names no package that brings the rest"]

    skipped = ast.parse("import pytest\n\n@pytest.mark.skip(reason='x')\ndef test_a(): pass\n")
    found = _find(skipped, ["test_a"])
    assert found is not None
    assert _marks(found[1].decorator_list, _aliases(skipped)) == {"skip"}


HEADER = ["| " + " | ".join(COLUMNS) + " |", "|" + "---|" * len(COLUMNS)]


def page(ids: list[str], *, cells: dict[str, str] | None = None) -> str:
    """A page with a row for each of ``ids``, sound but for ``cells``: a row's whole text."""
    lines = [f"| {i} | t | d | none | planned in L-S3 | p |" for i in ids]
    for i, line in (cells or {}).items():
        lines[ids.index(i)] = line
    return "\n".join(["# a page", "", *HEADER, *lines, "", "## after the table"])


def test_each_id_rule_reports_its_fault() -> None:
    assert id_problems(rows(page(IDS))) == []
    assert rows("no table here") == []
    lost = [i for i in IDS if i != "ASI07"]
    assert id_problems(rows(page(lost))) == ["ASI07 has 0 rows"]
    twice = [*IDS[:13], "ASI03", *IDS[13:]]
    assert id_problems(rows(page(twice))) == ["ASI03 has 2 rows"]
    short = page(IDS, cells={"LLM04:2025": "| LLM04:2025 | t | d | none | planned in L-S3 |"})
    assert id_problems(rows(short)) == ["a row has 5 cells, not 6"]
    renamed = [*IDS[:9], "LLM11:2025", *IDS[10:]]
    assert id_problems(rows(page(renamed))) == [
        "LLM10:2025 has 0 rows",
        "LLM11:2025 is no OWASP id this page covers",
    ]
    swapped = [IDS[1], IDS[0], *IDS[2:]]
    assert id_problems(rows(page(swapped))) == [f"the rows are not in OWASP order: {swapped}"]


SOURCES = {
    "tests/sdk/test_a.py": """
import pytest
import pytest as pt
from pytest import mark
from pytest import mark as m

needs = pytest.mark.skipif(False, reason="an alias of a skipif")
later = pytest.mark.skip(reason="an alias of a skip")

def test_runs(): pass

@pytest.mark.skipif(False, reason="runs where the condition is false")
def test_skipif(): pass

@needs
def test_skipif_alias(): pass

def test_skips_on_a_condition():
    if False:
        pytest.skip("not here")

@pytest.mark.skip
def test_skip(): pass

@pytest.mark.skip(reason="later")
def test_skip_called(): pass

@pytest.mark.xfail(strict=True)
def test_xfail(): pass

@mark.skip
def test_mark_imported(): pass

@m.skip(reason="x")
def test_mark_renamed(): pass

@pt.mark.xfail
def test_pytest_renamed(): pass

@later
def test_skip_alias(): pass

@pytest.mark.skipif(True, reason="always")
def test_skipif_always(): pass

def test_skips_itself():
    pytest.skip("later")

@pytest.mark.skip
def test_twice(): pass

def test_twice(): pass

def test_twice_then_skipped(): pass

@pytest.mark.skip
def test_twice_then_skipped(): pass

def test_rebound(): pass

test_rebound = None

def run_tool(): pass

class TestGroup:
    def test_method(self): pass

class Group:
    def test_method(self): pass

class TestWithInit:
    def __init__(self): pass
    def test_method(self): pass

class TestSwitchedOff:
    __test__ = False
    def test_method(self): pass

@pytest.mark.skip
class TestSkipped:
    def test_method(self): pass

class TestMarked:
    pytestmark = pytest.mark.xfail
    def test_method(self): pass
""",
    "tests/conformance/test_c.py": "def test_runs(): pass\n",
    "tests/sdk/test_skipped.py": "import pytest\n\npytestmark = pytest.mark.skip\n\ndef test_runs(): pass\n",
    "tests/sdk/test_xfailed.py": (
        "import pytest\n\npytestmark = [pytest.mark.asyncio, pytest.mark.xfail(reason='x')]\n\n"
        "def test_runs(): pass\n"
    ),
    "tests/sdk/test_annotated.py": (
        "import pytest\n\npytestmark: list[pytest.MarkDecorator] = [pytest.mark.skip]\n\n"
        "def test_runs(): pass\n"
    ),
    "tests/sdk/test_added.py": (
        "import pytest\n\npytestmark = []\npytestmark += [pytest.mark.skip]\n\ndef test_runs(): pass\n"
    ),
    "tests/sdk/test_off.py": "__test__ = False\n\ndef test_runs(): pass\n",
    "tests/sdk/helpers.py": "def test_runs(): pass\n",
    "tests/agents/test_elsewhere.py": "def test_runs(): pass\n",
}


def load(path: str) -> ast.Module | None:
    return ast.parse(SOURCES[path]) if path in SOURCES else None


def cited(*nodes: str) -> list[dict[str, str]]:
    return [{"Id": "X", "Tests": ", ".join(f"`{node}`" for node in nodes)}]


A = "tests/sdk/test_a.py"


def test_each_node_rule_reports_its_fault() -> None:
    sound = [
        f"{A}::{name}"
        for name in (
            "test_runs",
            "test_skipif",
            "test_skipif_alias",
            "test_skips_on_a_condition",
            "test_twice",
            "TestGroup::test_method",
        )
    ]
    assert node_problems(cited(*sound, "tests/conformance/test_c.py::test_runs"), load) == []

    def problem(node: str, says: str) -> None:
        assert node_problems(cited(node), load) == [f"X: {node}: {says}"], node

    skip = "it is marked to skip or to fail, so it proves nothing"
    for name in (
        "test_skip",
        "test_skip_called",
        "test_xfail",
        "test_mark_imported",
        "test_mark_renamed",
        "test_pytest_renamed",
        "test_skip_alias",
        "test_skipif_always",
        "test_skips_itself",
        "test_twice_then_skipped",
        "TestSkipped::test_method",
        "TestMarked::test_method",
    ):
        problem(f"{A}::{name}", skip)
    for module in ("skipped", "xfailed", "annotated", "added"):
        problem(f"tests/sdk/test_{module}.py::test_runs", skip)
    for name in (
        "run_tool",
        "test_gone",
        "test_rebound",
        "TestGroup::test_gone",
        "TestGone::test_method",
        "Group::test_method",
    ):
        problem(f"{A}::{name}", "there is no such test")
    for node in (
        f"{A}::TestWithInit::test_method",
        f"{A}::TestSwitchedOff::test_method",
        "tests/sdk/test_off.py::test_runs",
    ):
        problem(node, "pytest does not collect it")
    problem(
        f"{A}::test_runs[case-async]",
        "it names one case; name the whole test, which runs every case",
    )
    for node in ("tests/sdk/helpers.py::test_runs", "tests/agents/test_elsewhere.py::test_runs"):
        problem(
            node,
            "CI collects tests only from test_*.py files under tests/sdk/ and tests/conformance/",
        )
    problem("tests/sdk/test_gone.py::test_runs", "there is no such file")


def test_each_code_rule_reports_its_fault() -> None:
    def defence(text: str) -> list[dict[str, str]]:
        return [{"Id": "X", "Defence today": text}]

    assert code_problems(defence("`tests/sdk/test_threat_model.py:1`")) == []
    assert code_problems(defence("`src/meshloop/gone.py:1`")) == [
        "X: src/meshloop/gone.py does not exist"
    ]
    assert code_problems(defence("`tests/sdk/test_threat_model.py:0`")) == [
        "X: tests/sdk/test_threat_model.py:0 is not a line of the file"
    ]


def test_each_status_rule_reports_its_fault() -> None:
    test = "`tests/sdk/test_threat_model.py::test_every_owasp_id_has_exactly_one_row`"
    code = "`src/meshloop/agent.py:1`"

    def row(status: str, tests: str = test, defence: str = code, part: str = "p") -> list[str]:
        cells = {"Id": "X", "Defence today": defence, "Tests": tests, "Status": status}
        return status_problems([cells | {"The product's part": part}])

    assert row("defended") == []
    assert row("partial: planned in L-S4") == []
    assert row("planned in L-S3", tests="none", defence="none") == []
    assert row("accepted risk: no model is trained", tests="none") == []
    assert row("secure") == [
        "X: 'secure' is not one of defended, partial, planned in, accepted risk"
    ]
    assert row("partial: later") == ["X: 'partial' names no package that brings the rest"]
    assert row("planned in a later wave", tests="none") == [
        "X: 'planned in' names no package that brings the rest"
    ]
    for status in ("accepted risk", "accepted risk:  "):
        assert row(status, tests="none") == ["X: an accepted risk says why, after a colon"]
    assert row("defended", tests="none") == ["X: a 'defended' row names the tests that prove it"]
    assert row("partial: planned in L-S4", defence="the agent checks it") == [
        "X: a 'partial' row shows the code that defends"
    ]
    assert row("planned in L-S3", tests="") == ["X: a row with no test says 'none' in Tests"]
    assert row("defended", part=" ") == ["X: the row does not say what the product must do"]
