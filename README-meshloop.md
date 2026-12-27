# meshloop

meshloop is a Python SDK for agents. An agent sends a task to a model, runs the tools the
model asks for, and repeats until the model gives an answer.

meshloop writes each step of a run to a log. A model call, and a tool call that changes the
outside world, are written down before they act, and each result is written when it comes.
The log is append-only: steps are added, never changed. The messages, the cost and the
result are all computed from the log. So a run that stops in the middle (a crash, or a
pause for a person) can go on later from its log, and work the log records is never done
twice.

Status: pre-alpha (version 0.1.0.dev0). The API may still change.

## Install

meshloop needs Python 3.11 or later. It depends on httpx and pydantic (plus anyio and
httpcore, httpx's own dependencies, which meshloop.net imports directly). Install it from a
checkout of this repository:

```bash
pip install .
pip install ".[anthropic]"   # also installs the official anthropic SDK, for AnthropicProvider
pip install ".[evals]"       # jsonschema 4.18 or newer, for json_schema() with a JSON Schema
pip install ".[graphiti]"    # graphiti-core 1.x, for meshloop.memory.GraphitiMemory
pip install ".[otel]"        # the OpenTelemetry API, for meshloop.otel
pip install ".[postgres]"    # psycopg 3.3 or newer, for meshloop.journal_postgres
```

## Quick start

This agent uses a model on Groq. It reads the API key from `GROQ_API_KEY`.

```python
from meshloop import Agent, Price, tool


@tool
def get_price(item: str) -> float:
    """Price of one unit of an item, in USD."""
    return 4.0


agent = Agent(
    "groq/llama-3.3-70b-versatile",
    tools=[get_price],
    budget_usd=0.05,
    max_output_tokens=1024,
    # Groq reports no cost, so a budget needs a price, in USD per million tokens.
    # These are examples: check Groq's price list.
    prices={"groq/llama-3.3-70b-versatile": Price(input=0.59, output=0.79)},
)
result = agent.run("What do 3 USB-C cables cost?")
print(result.answer, result.cost_usd, result.prefix_breaks)
```

`run()` returns a `RunResult`:

- `result.answer` is the model's final text.
- `result.cost_usd` is what the run spent, in USD, or None when that cannot be known.
- `result.prefix_breaks` counts the model calls whose request did not start with the
  previous request, byte for byte. At each one, the provider could not reuse its prompt
  cache past the first byte that changed.

A budget needs a price for the model, because Groq does not report what a reply costs. The
agent then prices each reply from its token counts. `max_output_tokens` lets the agent work
out the most a call can cost before the call is sent.

## Try it without a key

`FakeLLM` plays a model from a script. It needs no key and no network, so tests can use it.

```python
from meshloop import Agent, tool
from meshloop.testing import FakeLLM, call, calls, reply


@tool
def get_price(item: str) -> float:
    """Price of one unit of an item, in USD."""
    return 4.0


model = FakeLLM(
    calls(call("get_price", {"item": "USB-C cable"})),  # first reply: call the tool
    reply("3 USB-C cables cost 12.0 USD."),  # second reply: the answer
)
agent = Agent("fake", provider=model, tools=[get_price])
result = agent.run("What do 3 USB-C cables cost?")
print(result.stop_reason, result.answer)
```

## Runs that survive a crash

By default the logs are kept in memory. `JsonlJournal` keeps one file per run in a folder,
and syncs each new line to the disk before it goes on.

```python
from meshloop import Agent, JsonlJournal

journal = JsonlJournal("runs")  # the folder for the log files
agent = Agent("groq/llama-3.3-70b-versatile", journal=journal)
result = agent.run("Write one sentence about logs.", run_id="sentence-1")

# Later, in this process or in another one, the same run id reads the same log.
# A finished run is answered from its log, without calling the model again.
again = agent.run(run_id="sentence-1")
print(again.answer == result.answer)
journal.close()  # an agent never closes a journal: whoever made it closes it
```

A run that a crash cut off goes on in the same way: call `run(run_id=...)` again. Steps
in the log are read back, never done again. A model call that was in flight is sent again.
A tool call that changes the outside world is never run again blindly (see Side effects).

After a crash, `scan` finds the runs that were left in the middle and continues each one once.
Call it when a worker starts, and then every minute, say. Two workers may scan at the same moment:
each run is driven under a lease. When a tool of one agent runs another agent, give the child
`run_id=ctx.idempotency_key`: `scan` then leaves it to that tool, a plain `@tool` too, which takes
its answer, and continues the parent only once no lease of a dead worker is left on the child. With
another id, do not pass the child's agent to `scan`, or the parent may end with a wrong answer.

A run that an outage left open (`provider_unavailable`) ends with `error` after 5 requests for one
turn without a reply. So `scan` spreads them out: it leaves such a run alone for a minute after its
first failure, then for 6, 36 and 216 minutes. `scan(..., outage_wait=0)` asks again at once, for
when you know that the provider is back.

```python
import asyncio

from meshloop import Agent, JsonlJournal
from meshloop.recovery import scan

journal = JsonlJournal("runs")
agent = Agent("groq/llama-3.3-70b-versatile", journal=journal)
for result in asyncio.run(scan(journal, [agent])):
    print(result.run_id, result.stop_reason)
```

A run goes on only with the settings it started with, so before a release that changes a prompt
or a tool, `await meshloop.recovery.deploy_check(journal, new_agents)` lists the open runs that it
would strand; give it every agent, the ones that a tool runs included.
[examples/recovery.py](examples/recovery.py) kills a worker and shows both.

`SqliteJournal` (one file for all the runs of a machine) and `PostgresJournal` (many machines) do
the same. To keep the logs in a store of your own, write a class with `load` and `append`, and run
`meshloop.journal_kit.check_journal` on it: it checks every rule meshloop relies on.

meshloop has no queue, no timer and no UI, and none is planned: how a task reaches a worker, when
to scan, and what a person sees are up to your application.

## Ask a person first

A tool marked `requires_approval=True` runs only after a decision. Without an `approve`
callback, the run pauses, and a person decides later.

```python
from meshloop import Agent, JsonlJournal, StopReason, tool


@tool(requires_approval=True)
def refund(order_id: str, amount_usd: float) -> str:
    """Give money back to a customer.

    Args:
        order_id: the order to refund.
        amount_usd: how much to give back, in USD.
    """
    return f"Refunded {amount_usd} USD on order {order_id}."


journal = JsonlJournal("runs")
agent = Agent("groq/llama-3.3-70b-versatile", tools=[refund], journal=journal)
result = agent.run("Refund 20 USD on order 1042.", run_id="refund-1042")
if result.stop_reason is StopReason.NEEDS_APPROVAL:
    for waiting in result.pending_approvals:
        print("Approve?", waiting.name, waiting.arguments)
    # A person says yes. This can happen hours later, in another process.
    decisions = {waiting.id: True for waiting in result.pending_approvals}
    result = agent.run(run_id="refund-1042", approvals=decisions)
print(result.answer)
journal.close()
```

The decision is stored in that run's log. So it can never approve a call of another run.
With `Agent(approve=callback)`, the callback decides, and the run does not pause.

## Side effects

Mark a tool that changes the outside world (it sends, pays or writes) with
`side_effect=True`. Before such a call runs, the agent writes `tool_started` to the log,
with an idempotency key: an id that is the same each time this call runs, and different for
every other call.

If a crash cuts the call off, nobody knows whether it took effect. So the run pauses with
`stop_reason="outcome_unknown"`. A person checks the outside system and goes on with
`run(run_id=..., outcomes={call_id: "what happened"})`.

A tool marked `idempotent=True` says that the outside system drops a repeat of the same
key, and it is a side effect too. Such a call is started again with the same key instead,
up to 3 starts in all. After that, the run pauses for a person too.

```python
from meshloop import ToolContext, tool


@tool(idempotent=True)
async def send_email(to: str, subject: str, ctx: ToolContext) -> str:
    """Send an email.

    Args:
        to: the address to send to.
        subject: the subject line.
    """
    # Pass ctx.idempotency_key to the email service (often an Idempotency-Key header),
    # so that a call run again after a crash sends the email once.
    return f"queued for {to} under key {ctx.idempotency_key}"
```

The agent fills in `ctx`; the model never sees it.

## Tools from an MCP server

`meshloop.mcp.MCPClient` gives an agent the tools of any MCP server, over stdio or Streamable
HTTP. This example runs an agent on a small server of its own, with a scripted model, so it needs
no key and no network:

```bash
python examples/mcp_agent.py
```

meshloop does not take the server's word for what it can check itself:

- A call whose arguments do not match the tool's schema is not sent. The model reads what is
  wrong and can fix it. A structured result that does not match reaches the model as an error.
- A tool asks a person before each call, unless you say that it only reads
  (`policies={"search": ToolPolicy(read_only=True)}`) or that you trust the server's own hints
  (`trusted=True`).
- `pins=` holds the fingerprint of each tool a person has read. A tool that changes later is
  refused until someone reads it again. Pins are off until you pass them.
  `python examples/mcp_inspect.py --save-pins pins.json -- <the server's command>` shows all
  that a pin covers and writes the file.

A token that expires goes in as `StreamableHTTP(url, auth=...)`, an `httpx.Auth`. An OAuth client
and a search over many tools are not part of meshloop:
[ADR 0002](adr/0002-mcp-client.md#non-goals) says why, and what to do instead.

## Budgets

With `budget_usd=`, the run stops with `stop_reason="budget"` once its spend reaches the
budget. Before each model call, the agent writes down the most the call can cost (its
"reservation"). It counts the reservation as spent until the reply comes, so a call whose
reply is lost in a crash still counts. To work out a reservation, the agent needs a price
for the model and `max_output_tokens`. Without them, it warns when it is made. With no
price and a provider that reports no cost, it raises `ConfigError` instead.

A new call is made only while the spend is under the budget. So a run goes over its budget
by its last call at most: one reservation for each attempt the provider made for that call.
[DESIGN.md](DESIGN.md) gives the exact rules and their limits.

## Streaming

`on_delta` shows each reply while the model writes it. The pieces are only shown, never
stored: the log keeps whole replies.

```python
from meshloop import Agent, TextDelta


def show(run_id: str, turn: int, delta) -> None:
    if isinstance(delta, TextDelta):
        print(delta.text, end="", flush=True)


agent = Agent("groq/llama-3.3-70b-versatile", on_delta=show)
result = agent.run("Explain an append-only log in two sentences.")
print()
```

## Structured answers

With `output_type`, the model is asked for JSON of that shape, and `result.output` holds
the parsed answer.

```python
from pydantic import BaseModel

from meshloop import Agent


class Quote(BaseModel):
    item: str
    quantity: int
    total_usd: float


agent = Agent("groq/llama-3.3-70b-versatile", output_type=Quote)
result = agent.run("Quote 3 USB-C cables at 4 USD each.")
quote = result.output  # a Quote; an answer of another shape ends the run with "error"
```

## Evals

An eval runs your agent on cases you wrote, checks what it did, and tells CI when it got worse.
This one needs no key: a scripted model stands in. Save it as `support_evals.py`:

```python
from meshloop import Agent, Price, Usage, tool
from meshloop.evals import Case, Setup, Suite, called, contains, max_cost, not_called
from meshloop.testing import FakeLLM, call, calls, reply

MODEL = "support-model"  # a real one: "groq/llama-3.3-70b-versatile"
TOKENS = Usage(input_tokens=120, output_tokens=15)  # what the stand-in says a call takes


@tool
def lookup_order(order_id: str) -> str:
    """The status of an order."""
    return "it has shipped"


def scripted(request):
    """Stands in for the model: it looks the order up, then answers from what it read."""
    asked, last = request.messages[1].content, request.messages[-1]
    if "order" not in asked:
        return reply("We are open from 9 to 5.", usage=TOKENS)
    if last.role == "user":
        return calls(call("lookup_order", {"order_id": "42"}), usage=TOKENS)
    return reply(f"Order 42: {last.content}.", usage=TOKENS)


def agent(setup: Setup | None = None) -> Agent:
    return Agent(
        MODEL,
        provider=FakeLLM(*[scripted] * 5),  # for a real model, drop this line
        system="You answer the customers of a shop. Look orders up first.",
        tools=[lookup_order],
        prices={MODEL: Price(input=0.59, output=0.79)},
        max_output_tokens=1024,
        journal=setup.journal if setup else None,  # an eval stores its runs, and can resume
    )


suite = Suite(
    "support",
    [
        Case(
            "where-is-42",
            "Where is order 42?",
            expect=[contains("shipped"), called("lookup_order"), max_cost(0.01)],
        ),
        Case("hours", "When are you open?", expect=[contains("9 to 5"), not_called("lookup_order")]),
    ],
    agent=agent,
)

if __name__ == "__main__":
    report = suite.run(trials=3, budget_usd=0.50, store=".evals/support")
    report.save("report.json")
    print(report.table())
```

Run it, keep the first report as the baseline, and compare every later one with it:

```bash
python support_evals.py
cp report.json baseline.json    # once; commit it
python -m meshloop.evals compare report.json baseline.json --max-drop 0.05 --max-cost-rise 0.2
```

`compare` exits with 1 when the pass rate fell by more than 5 points and by more than luck
explains, when a trial costs over a fifth more, when a case changed or was removed (`--accept FILE`
names the ones you meant), or when a new or changed case passes no trial (`--accept-failing FILE`).
It prints the cost, the tokens and the time next to the pass rates. An agent whose replies never
vary, like this one, can add `--exact`.

That costs money with a real model. What is free, on every change, is to **replay** a run that was
recorded once: the model's replies come from its log, and the prompt, the tools' schemas and the
loop are those of today.

```bash
python -m meshloop.evals golden golden/where-is-42.json --agent support_evals:agent \
    --journal .evals/support/runs --run eval/support/where-is-42/0
python -m meshloop.evals replay golden --agent support_evals:agent
```

The second line prints `where-is-42: OK (model calls replayed: 2)`. Now drop "Look orders up
first." from the prompt, as a tidy-up might, and run it again. It exits with 1:

```text
where-is-42: CHANGED (model calls replayed: 2)
  model calls 1-2: the system prompt changed at byte 63 (content)
    was: ...nt":"You answer the customers of a shop. Look orders up first."}
    now: ...nt":"You answer the customers of a shop."}
  with the recorded replies, the loop still does the same
  a replay cannot show how a real model answers a changed request: run the suite with the real model for that
0 of 1 replayed as recorded
```

A replay shows what your agent now sends and does, and never how a real model reacts to it. It
runs none of your tools, hooks or approvals either: their answers are in the log. If the change is
meant, add `--update` and commit the new file. Any run of any journal can be replayed or kept this
way. A golden case holds what the run held, so read it before you commit it (`--scrub` takes a
function that removes personal data).

- A store holds one version of the agent. After a change, use a new `store=` (CI starts empty).
- `judge("Polite, and says what happens next.", model=...)` in `expect=` asks a model to grade.
  Before you trust one, `python -m meshloop.evals label-sheet` writes its trials as a sheet for a
  person to grade, and `calibrate` says how often the two disagree. Labels are of one run's answers:
  after another run they are refused, so keep the report that a sheet was made from.
- [examples/evals_example.py](examples/evals_example.py) has tools with a world to check, a
  judge and approvals. [DESIGN.md](DESIGN.md#evals) says what each number is worth.

## Providers

A model string `"provider/model"` picks the server, the variable that holds the key, and
the settings that server needs:

```python
from meshloop import Agent

Agent("openai/gpt-5-mini")  # reads OPENAI_API_KEY
Agent("openrouter/openai/gpt-5-mini")  # reads OPENROUTER_API_KEY
Agent("ollama/llama3.2")  # a local Ollama server; no key
Agent("my-model", base_url="http://localhost:8000/v1")  # any OpenAI-compatible server
Agent("vllm/qwen2.5", provider_options={"read_timeout_s": 900})  # options for the provider
```

The presets are `openai`, `groq`, `openrouter`, `inferroute`, `vllm` and `ollama`.
`MESHLOOP_<PROVIDER>_BASE_URL` (for example `MESHLOOP_VLLM_BASE_URL`) moves a preset to
another address. `"anthropic/<model>"` makes an `AnthropicProvider`, which speaks
Anthropic's Messages API through the official SDK. It needs the `anthropic` extra, and reads
its key from `ANTHROPIC_API_KEY` (or the SDK's other sign-in methods). To use any other
server, pass your own provider with `provider=`.

## How a run ends

Every run ends with one stop reason, never with an exception. There is one known limit, for
tools: see [Tools in DESIGN.md](DESIGN.md#tools). The stop reasons are:

| Stop reason | Meaning |
|---|---|
| `answer` | the model gave its final answer |
| `max_tokens` | the final answer was cut off by the output-token limit |
| `max_turns` | the run made `max_turns` model calls |
| `context_full` | the conversation no longer fits: the next request could pass `max_context_tokens`, or the model's context window filled up |
| `budget` | the spend reached `budget_usd` |
| `loop_detected` | the model kept asking for a call whose result had stopped changing |
| `cancelled` | the run was cancelled |
| `refused` | the model declined, or the provider's content filter stopped the reply |
| `error` | the run cannot go on (for example, the provider refused the key) |
| `needs_approval` | paused: a call waits for a person's decision |
| `outcome_unknown` | paused: a person must say what a cut-off call did |
| `provider_unavailable` | the provider is down for now, or its reply was lost after it may have been billed: call `run(run_id=...)` again when you want another try |

The last three leave the run open: `result.finished` is false, and the same run id goes on
from where it stopped.

Apart from that limit, exceptions are only for misuse, bugs and storage that fails.
Examples are `ConfigError` for settings that cannot work, `ReplayError` for a run continued
with a different setup, and `StorageError` for a full disk. [DESIGN.md](DESIGN.md) lists them all.

## More

- [DESIGN.md](DESIGN.md): how meshloop works, and why.
- [PROOFS.md](PROOFS.md): each claim, and the tests that prove it.
- [adr/](adr/README.md): the decisions behind the design.

## Working on meshloop

```bash
python -m pip install --upgrade pip           # --group needs pip 25.1 or later
python -m pip install -e ".[anthropic,otel]" --group dev --group interop --group otel-test
python -m pytest -q tests/sdk tests/conformance tests/chaos
ruff check src tests/sdk tests/conformance tests/chaos tests/nonet.py examples scripts/proofs.py
ruff format --check src tests/sdk tests/conformance tests/chaos tests/nonet.py examples scripts/proofs.py
mypy
python scripts/proofs.py --check              # fails when PROOFS.md is out of date
```

mypy checks `AnthropicProvider` against the anthropic SDK's types, so it needs the
`anthropic` extra (the CI lint job installs it). Without the extra, mypy reports 2
import-not-found errors, from the `TYPE_CHECKING` imports in `anthropic.py`. An
`ignore_missing_imports` setting is not the answer: it would turn the SDK's types into
`Any`.

The `interop` group installs the official MCP SDK, for the tests that run `meshloop.mcp`
against its server, and the `otel-test` group the OpenTelemetry SDK, for the tests of
`meshloop.otel`. Without them those tests skip, and `python scripts/proofs.py --check` fails,
because the MCP interop and OpenTelemetry claims then have no passing test.

`tests/chaos` kills a real process with `SIGKILL` at random moments and resumes its run, in
about a minute. `MESHLOOP_CHAOS_RUNS=1000 python -m pytest tests/chaos -q` kills more often;
DESIGN.md has the numbers.

The tests in `tests/sdk`, `tests/conformance` and `tests/chaos` never use the network: `tests/nonet.py`
fails a test at once when it tries to reach another machine through Python's sockets. A test
that needs a model uses `FakeLLM` or an `httpx.MockTransport`.
