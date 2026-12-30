"""The examples in meshloop's documents run as written (SURF-5).

Each example is read from its document at collection time, so an example that breaks fails
here:
* the example in the module docstring of meshloop (`src/meshloop/__init__.py`);
* every python block of `README-meshloop.md`, and every python block of `README.md` that
  imports meshloop.

A model string such as "groq/llama-3.3-70b-versatile" makes a real provider. Here that
provider talks to `GroqServer` through `httpx.MockTransport`: a server in memory that
answers as Groq's OpenAI-compatible API does. Nothing leaves the machine and nothing is
paid for. The API keys are fake, and each example runs in its own empty working directory.

An example that leaves a `result` must end with an answer, and one that passes `prices=`
must know its cost. An example that cannot run offline goes in `NOT_RUN`, with a one-line
reason; it is never skipped in silence, and each entry must match exactly one example.
"""

from __future__ import annotations

import ast
import builtins
import json
import logging
import re
import sys
import textwrap
from pathlib import Path
from typing import Any

import httpx
import pytest

import meshloop.agent
import meshloop.providers
import meshloop.secrets as secrets_module
from meshloop import RunResult
from meshloop.secrets import SecretRegistry

ROOT = Path(__file__).resolve().parents[2]
PACKAGE = ROOT / "src" / "meshloop" / "__init__.py"
READMES = [ROOT / "README-meshloop.md", ROOT / "README.md"]
KEYS = ["GROQ_API_KEY", "OPENAI_API_KEY", "OPENROUTER_API_KEY"]

# A unique piece of an example's text -> why it does not run here.
_NEEDS_A_COLLECTOR = "needs an OTLP exporter and a collector: test_otel_otlp.py runs it with both"
NOT_RUN: dict[str, str] = {
    "OpenTelemetryHooks(tracer_provider=provider": _NEEDS_A_COLLECTOR,
    "export_run(log, tracer_provider=provider": _NEEDS_A_COLLECTOR,
}

if sys.platform == "win32":
    NOT_RUN["add_signal_handler(signal.SIGTERM"] = "asyncio has no signal handlers there"

_FENCE = re.compile(r"^```python\n(.*?)^```", re.DOTALL | re.MULTILINE)
_IMPORTS_MESHLOOP = re.compile(r"^\s*(from|import) meshloop\b", re.MULTILINE)


def docstring_example() -> str:
    """The indented block after the "::" line of meshloop's module docstring."""
    docstring = ast.get_docstring(ast.parse(PACKAGE.read_text(encoding="utf-8")), clean=False)
    assert docstring is not None, "meshloop has no module docstring"
    _, marker, rest = docstring.partition("::\n")
    assert marker, 'the module docstring has no example (an indented block after "::")'
    lines = []
    for line in rest.splitlines():
        if line.strip() and not line.startswith("    "):
            break
        lines.append(line)
    return textwrap.dedent("\n".join(lines)).strip() + "\n"


def readme_examples() -> list[tuple[str, str]]:
    """(where, code) for each python block of the READMEs that uses meshloop."""
    found = []
    for path in READMES:
        text = path.read_text(encoding="utf-8")
        for match in _FENCE.finditer(text):
            code = match.group(1)
            if path.name == "README.md" and not _IMPORTS_MESHLOOP.search(code):
                continue  # the platform's own examples, not meshloop's
            line = text.count("\n", 0, match.start()) + 2  # the block's first line of code
            found.append((f"{path.name}:{line}", code))
    return found


EXAMPLES = [("src/meshloop/__init__.py:docstring", docstring_example()), *readme_examples()]


def sample(schema: dict[str, Any]) -> Any:
    """A value of the JSON schema's shape, as a model would fill it in."""
    if "anyOf" in schema:
        return sample(next(s for s in schema["anyOf"] if s.get("type") != "null"))
    kind = schema.get("type")
    if kind == "object":
        return {name: sample(field) for name, field in schema.get("properties", {}).items()}
    return {"string": "USB-C cable", "integer": 3, "number": 4.0, "boolean": True}.get(kind, [])


class GroqServer:
    """Answers chat completions as Groq's OpenAI-compatible API does.

    The first reply calls the first tool the request offers, with arguments of its schema.
    Once a tool result is in the conversation, or when the request offers no tool, the reply
    is the answer: JSON of the requested shape when the request asks for one, else text. A
    request with "stream": true gets server-sent events, with the usage in a chunk of its own
    at the end, as `stream_options.include_usage` asks."""

    def __init__(self) -> None:
        self.requests: list[dict[str, Any]] = []
        self.transport = httpx.MockTransport(self.handle)

    def handle(self, request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/openai/v1/chat/completions", request.url
        body = json.loads(request.content)
        self.requests.append(body)
        message, finish = self.reply(body)
        usage = {
            "queue_time": 0.01,
            "prompt_tokens": len(request.content) // 4,
            "prompt_time": 0.01,
            "completion_tokens": 20,
            "completion_time": 0.02,
            "total_tokens": len(request.content) // 4 + 20,
            "total_time": 0.03,
        }
        head = {
            "id": f"chatcmpl-{len(self.requests)}",
            "created": 1766620800,
            "model": body["model"],
            "system_fingerprint": "fp_test",
        }
        if body.get("stream"):
            events = stream_events(head, message, finish, usage)
            text = "".join(f"data: {json.dumps(event)}\n\n" for event in events)
            return httpx.Response(
                200, headers={"content-type": "text/event-stream"}, text=text + "data: [DONE]\n\n"
            )
        choice = {"index": 0, "message": message, "logprobs": None, "finish_reason": finish}
        reply = {
            **head,
            "object": "chat.completion",
            "choices": [choice],
            "usage": usage,
            "x_groq": {"id": "req_test"},
        }
        return httpx.Response(200, json=reply)

    def reply(self, body: dict[str, Any]) -> tuple[dict[str, Any], str]:
        answered = any(message["role"] == "tool" for message in body["messages"])
        if body.get("tools") and not answered:
            function = body["tools"][0]["function"]
            call = {
                "id": f"call_{len(self.requests)}",
                "type": "function",
                "function": {
                    "name": function["name"],
                    "arguments": json.dumps(sample(function["parameters"])),
                },
            }
            return {"role": "assistant", "content": None, "tool_calls": [call]}, "tool_calls"
        wanted = body.get("response_format") or {}
        if wanted.get("type") == "json_schema":
            content = json.dumps(sample(wanted["json_schema"]["schema"]))
        else:
            content = "3 USB-C cables cost 12.0 USD."
        return {"role": "assistant", "content": content}, "stop"


def stream_events(
    head: dict[str, Any], message: dict[str, Any], finish: str, usage: dict[str, Any]
) -> list[dict[str, Any]]:
    """A reply as Groq streams it: the role, the pieces, the finish, then the usage."""

    def chunk(delta: dict[str, Any], finish_reason: str | None = None, **extra: Any) -> dict:
        choice = {"index": 0, "delta": delta, "logprobs": None, "finish_reason": finish_reason}
        return {**head, "object": "chat.completion.chunk", "choices": [choice], **extra}

    events = [chunk({"role": "assistant", "content": ""}, x_groq={"id": "req_test"})]
    for index, call in enumerate(message.get("tool_calls") or []):
        events.append(chunk({"tool_calls": [{"index": index, **call}]}))
    for piece in re.findall(r"\S+\s*", message.get("content") or ""):
        events.append(chunk({"content": piece}))
    events.append(chunk({}, finish, x_groq={"id": "req_test", "usage": usage}))
    events.append({**head, "object": "chat.completion.chunk", "choices": [], "usage": usage})
    return events


@pytest.fixture
def groq(monkeypatch, tmp_path) -> GroqServer:
    """Every provider an Agent makes from a model string talks to a GroqServer, with fake
    keys, from an empty working directory."""
    server = GroqServer()
    real_resolve = meshloop.agent.resolve

    def resolve(model: str, **options: Any):
        options.setdefault("transport", server.transport)
        return real_resolve(model, **options)

    monkeypatch.setattr(meshloop.agent, "resolve", resolve)
    for key in KEYS:
        monkeypatch.setenv(key, "test-key-not-real")
    for preset in meshloop.providers.PRESETS:
        monkeypatch.delenv(f"MESHLOOP_{preset.upper()}_BASE_URL", raising=False)
    monkeypatch.chdir(tmp_path)
    return server


def forget_secrets(namespace: dict[str, Any]) -> None:
    """Undo what an example's ``SecretRegistry`` did: it masks its values, and filters meshloop's
    log lines, for the whole process, so also for every test that runs after this one."""
    for registry in [v for v in namespace.values() if isinstance(v, SecretRegistry)]:
        registry.clear()
        for name in secrets_module._LOGGERS:
            logging.getLogger(name).removeFilter(secrets_module._own_filter)


@pytest.mark.proof("the examples in the documents run as written")
@pytest.mark.parametrize(
    "code",
    [
        pytest.param(code, id=where)
        for where, code in EXAMPLES
        if not any(piece in code for piece in NOT_RUN)
    ],
)
def test_each_example_runs_as_written(code: str, groq: GroqServer):
    """The example runs offline as it is written, and the run it makes ends with an answer.
    An example that sets prices knows what its run cost."""
    namespace: dict[str, Any] = {"__name__": "__docs_example__"}
    try:
        exec(compile(code, "<example>", "exec"), namespace)
    finally:
        forget_secrets(namespace)
    result = namespace.get("result")
    if result is not None:
        assert isinstance(result, RunResult)
        assert result.ok, (result.stop_reason, result.error)
        if "prices=" in code:
            assert result.cost_usd is not None


def test_the_package_example_sets_a_budget_it_can_measure(groq: GroqServer):
    """SURF-5 and DOCS-0: the package's own example sets budget_usd with a price and
    max_output_tokens, as a Groq model needs (its server reports no cost). It runs: it calls
    the tool, answers, and its cost is known and within its budget."""
    namespace: dict[str, Any] = {"__name__": "__docs_example__"}
    exec(compile(docstring_example(), "<docstring>", "exec"), namespace)
    result = namespace["result"]
    assert result.ok and result.cost_usd is not None
    assert 0 < result.cost_usd <= 0.05
    assert [r["messages"][-1]["role"] for r in groq.requests] == ["user", "tool"]


def test_every_class_that_the_readme_names_exists():
    """It named an OpenAICompatProvider, which is no class of meshloop."""
    text = re.sub(r"^```.*?^```", "", READMES[0].read_text("utf-8"), flags=re.DOTALL | re.MULTILINE)
    spans = " ".join(re.findall(r"`([^`\n]+)`", text))
    named = set(re.findall(r"(?<![\w./-])[A-Z][a-z]+[A-Z]\w*", spans))
    sources = (ROOT / "src" / "meshloop").rglob("*.py")
    ours = set(re.findall(r"^class (\w+)", "\n".join(p.read_text("utf-8") for p in sources), re.M))
    assert len(named & ours) > 10
    assert named - ours - set(dir(builtins)) <= {"HttpUrl"}  # pydantic's


def test_every_example_that_is_not_run_says_why():
    """Each NOT_RUN entry names exactly one example, so none goes stale, and the READMEs
    still hold examples to run."""
    for piece in NOT_RUN:
        matches = [where for where, code in EXAMPLES if piece in code]
        assert len(matches) == 1, (piece, matches)
    assert sum(where.startswith("README-meshloop.md") for where, _ in EXAMPLES) >= 8
