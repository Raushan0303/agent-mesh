# 0007: Shared shapes for the fix round

- Status: proposed
- Date: 2026-12-25

## Context

A review of meshloop found 112 problems. Several fixers will now work at the same time,
each on its own files. Many fixes need the same new pieces: a new event, a new field, a new
error type. If each fixer invented its own, the pieces would not fit together. So the shared
pieces are decided once, here, and built first (the "base"). The fixers build on them.

The same round adds four features that also need shared shapes: request settings
(structured output, effort, tool choice), a native Anthropic provider, provider state that
must be sent back, and streaming. The products behind them are distribution-os (Claude Opus
5.5 with effort, structured JSON and streamed replies of 16-32K tokens) and Video Studio,
both reached through InferRoute or the Anthropic provider.

Two rules shape every choice:

- **The log decides.** A run is an append-only event log, and a resumed run does what its
  log says. Anything that changes what a resumed run must do belongs in the log.
- **Schema policy.** Log schema v1 is not released yet, so new events and fields join v1 in
  place. `tests/sdk/data/golden-v1.jsonl` is never edited and must keep loading, so every
  new field has a default that old lines satisfy.

Records 0002-0006 (the MCP client, the SQLite journal, OpenTelemetry, evals and Graphiti
memory) arrive with their modules, at milestones M1 to M5. Each gets its row in the index
(`adr/README.md`) when its file is in the tree.

Each decision below gives the problem, the choice, the other options, why, and the cost.
The finding ids (CORE-3, PROV-21, ...) point at the review.

## A. Money the log never sees

**Problem.** A run's cost is the sum of the costs in its `model_responded` events. Three
kinds of spending leave no such event: a crash after a request was sent and before its
reply was stored (CORE-3, SURF-8); the provider's own retries, where an attempt that timed
out may still have run and been billed (PROV-6, SURF-M3); and a step that crashes the
process every time, so each resume pays for one more call (CHAOS-7). The budget missed all
three.

**Choice.**
- Before it sends a request, the agent appends `model_requested {turn, reserved_usd,
  attempt_id}` and waits until it is stored. If that write fails, nothing is sent.
- `reserved_usd` is the most the call can cost: `Price.ceiling(input, max_output_tokens)`.
  `input` is the request's size in UTF-8 bytes plus 2,048 tokens of slack. A token is at
  least one byte, so bytes never undercount; the slack covers what a server adds (chat
  templates, a tool-use system prompt). With no price for the model, or no
  `max_output_tokens`, the reservation is None: the call cannot be bounded.
- The fold counts a reservation as spent until the reply is stored. The reply's real cost
  then replaces it, so nothing is counted twice. A request that never gets a reply stays
  counted at its reservation.
- Providers report `lost_attempts` on `ModelResponse` and `ProviderError`: attempts that
  were sent and got no usable reply. Each one is charged one reservation. Lost: a timeout
  or a dropped connection after sending, HTTP 500, 502, 504 and 520-524. Not lost: a
  connection that never opened, any 4xx, 503 and 529 (the server refused before doing
  work).
- A breaker: at most 5 `model_requested` events for one turn (`MODEL_ATTEMPTS`). The run
  then ends with `error`. This bounds a crash loop and a long outage the same way.

The budget's promise becomes: spent <= budget + one reservation.

**Other options.**
- Move every retry into the agent, so each attempt gets its own record. Exact, but both
  providers' retry code would move, and the official Anthropic SDK retries on its own.
- Refuse to send a call whose reservation would cross the budget. The reservation is a
  worst case (often 4 times the real cost), so runs would stop early.
- Keep the gap and document it. A budget that ignores crashes is not a budget.

**Why.** "Write it down, then act" already protects tool calls. This applies the same rule
to model calls. It costs one more record per call, and it overcounts only when something
went wrong.

**Cost.**
- A lost call is counted at its worst case.
- A budgeted run with no reservation (no price, or no `max_output_tokens`) gets an unknown
  cost as soon as a call is lost, and then ends with `error` (ADR 0001's rule). The agent
  logs a warning when it is built that way.
- A call the server re-runs on a fallback model can cost more than one reservation if its
  reply is lost.
- One more write, and one more fsync, per model call.

## B. Limits on resume

**Problem.** `budget_usd`, `max_turns` and `loop_limit` came from whichever Agent resumed
the run. A resume by an agent without a budget silently dropped the budget (CORE-9,
CHAOS-6, SURF-6).

**Choice.** `run_started` records the limits (`RunLimits`). Every decision uses the stricter
of the recorded limits and the current agent's: the smaller number wins, and "no limit"
loses to any limit. A resume can tighten a limit but never loosen it. A log written before
this has no limits, so the agent's own apply.

**Other options.**
- Put the limits in the fingerprint, so any change raises `ReplayError`. A deploy that only
  tightened a limit would then strand every paused run.
- Keep the resuming agent's limits. That is the bug.
- An explicit way to loosen a run's limits (a `limits_changed` event). Deferred; the shape
  leaves room for it.

**Why.** A run's limits are part of what it was promised, so the log keeps them.

**Cost.** Nobody can raise the budget of a run already started. To give a task more room,
start a new run.

## C. A failure that outlives the provider's retries

**Problem.** A retryable failure (an outage, a rate limit) finished the run with `error`,
while a crash at the same moment left it resumable. A 30-second outage could end a
two-hour run (CORE-M2, PROV-5).

**Choice.** The agent appends `model_failed {turn, error, status, retryable,
lost_attempts}` for every `ProviderError`.
- Retryable: the run stays open. `arun` returns `stop_reason="provider_unavailable"` with
  `finished=False`, and a later `arun(run_id=...)` calls the model again. The breaker (A)
  caps this at 5 requests for the turn.
- Not retryable (a bad key, a request the server refuses): the run finishes with `error`.
- `RunResult.finished` says whether a run is over for good. `paused` keeps its meaning,
  "waits for a person", so it is False here.

**Other options.**
- Keep `error`. Simple, and wrong for long runs.
- Retry inside the agent for minutes. It blocks the caller, and the provider already
  retried with backoff.
- Write nothing and leave the log open (the review's fix). Then lost attempts are never
  charged, the breaker cannot count failures across processes, and nobody reading the log
  can see the outage.

**Why.** The log, not timing luck, decides whether a run can continue.

**Cost.** A new stop reason that is not final: callers must check `finished`, and retry
`provider_unavailable` with backoff. The conformance suite needs a passing case for every
stop reason, so `StopReason.PROVIDER_UNAVAILABLE` (and `REFUSED`, see E) is added together
with its behaviour, in the agent's change, not in the base.

## D. A reply with no token counts

**Problem.** A reply without a usage block was stored as zero tokens and priced at $0, so
the budget never tripped (PROV-2).

**Choice.** `usage: Usage | None` on `ModelResponse`, `model_responded` and `RunResult`.
None means "the provider reported no counts". The agent never prices None: such a call's
cost is unknown unless the provider reported one, and with a budget an unknown cost ends
the run with `error` (ADR 0001). `RunResult.usage` is None once any reply had no counts.

**Other options.**
- Zeros. A missing count looks free.
- Estimate from the text. It needs a tokenizer per model and is still a guess.
- A flag next to a zero `Usage` (the review's `usage_reported`). Two fields that must
  agree, and every reader must remember to check the flag. With None, the type checker
  reminds them.

**Why.** "Unknown" and "zero" are different facts. The log must not turn one into the
other.

**Cost.** Every reader of `usage` must handle None: the OpenTelemetry module being built in
parallel, evals, dashboards. `FakeLLM` still reports zeros by default, so tests need no
change.

## E. Data a provider needs back, and refusals

**Problem.** Some providers send data with a reply that they need back, unchanged, on later
turns: DeepSeek's `reasoning_content`, Gemini's thought signatures, Anthropic's signed
thinking blocks. meshloop dropped it, so DeepSeek refused the next request with HTTP 400
and the others lost their reasoning (PROV-21).

**Choice.** `AssistantMessage.provider_state: ProviderState(dialect, data) | None`.
- `data` is JSON text kept exactly as the provider wrote it, like `ToolCall.arguments`.
- `dialect` names the wire format that wrote it: `"openai-chat"` or
  `"anthropic-messages"`. A provider sends `data` back only for its own dialect and
  ignores any other.
- The agent stores it with the message and never reads it.

**Other options.**
- A typed field per provider quirk (`reasoning_content`, `thought_signature`, ...). The
  shared type would grow with every provider.
- Store the provider's raw message. The log would keep wire formats forever, which ADR 0001
  rejected for usage.
- An `extra` mapping on the message and on each tool call (the review's fix). Close, but
  with no dialect, a run that moves to another provider would send one server's fields to
  another.
- Keep it in memory. It would be lost in a crash, and the resumed request would differ
  from the first one, which breaks the prompt cache.

**Why.** One opaque field works for every provider, survives a crash, and keeps the request
byte for byte the same, so the prompt cache still works after a resume.

**Cost.** The log grows by the provider's reasoning text, which can be large, and that text
is stored with the rest of the run. The agent may rename a tool call id that a server
reused, so a provider must let the message's own fields win where they differ from the
state.

**Refusals.** `AssistantMessage.refusal` holds the reason when the model declined, and
providers normalise `finish_reason` to `"refusal"`. The agent's change adds
`StopReason.REFUSED`, a final reason, for both `refusal` and `content_filter`, so a caller
can tell "the model declined" from "something broke". The `content_filter` case changes
from `error` to `refused`.

## F. Request settings and structured output

**Problem.** The products need tool choice, structured JSON, reasoning effort, the
parallel-calls switch and cost-attribution metadata. meshloop sent none of them.

**Choice.** Five fields on `ModelRequest`, under OpenAI's names: `tool_choice` (`"auto"`,
`"none"`, `"required"`, or `NamedToolChoice(name)`), `parallel_tool_calls`,
`response_format` (`ResponseFormat(name, json_schema, strict)`), `reasoning_effort`
(`"none"` ... `"max"`) and `metadata` (string pairs). None means "send nothing". The Agent
takes the same names, plus `output_type`: a pydantic model the answer must match.
`RunResult.output` holds the parsed answer.

The fingerprint covers `tool_choice`, `parallel_tool_calls` and `response_format`: they
decide what a reply means, so a resume with other values raises `ReplayError`. It does not
cover `reasoning_effort`, `temperature`, `max_output_tokens`, prices, metadata or hooks:
those change how well or how long the model works, not what the log means. Settings left
unset are left out of the fingerprint, so agents that set none keep their fingerprints.

**Other options.**
- Anthropic's names. Most servers meshloop talks to (OpenAI, Groq, OpenRouter, vLLM,
  InferRoute) speak OpenAI's.
- A free-form `extra_body`. Untyped, unchecked, and not portable between providers.
- Every setting in the fingerprint. A deploy that changed effort would strand paused runs.

**Why.** One typed vocabulary. Each provider maps it to its wire format, and refuses what it
cannot honour (a `ProviderError` that is not retryable) instead of guessing.

**Cost.** Some values have no Anthropic equivalent. Opus 5.5 answers a forced tool choice
(`"required"` or a named tool) with HTTP 400, Anthropic has no effort `"none"` or
`"minimal"`, and its metadata keeps only `user_id`.

## G. Streaming

**Problem.** distribution-os writes replies of 16-32K tokens and must show them as they
are written. Also, the Anthropic SDK refuses long requests that do not stream.

**Choice.** An optional protocol: `StreamingProvider.stream(request)` yields `TextDelta`,
`ReasoningDelta` and `ToolCallDelta` pieces, then exactly one `ModelResponse`, the same one
`complete` would return. `Agent(on_delta=callback)` turns streaming on, and is a
`ConfigError` with a provider that cannot stream. The callback gets `(run_id, turn,
delta)`. Deltas are never stored: the log keeps only the final reply. A provider may retry
only before its first delta. An exception from the callback is logged, and the callback
is skipped for the rest of that reply, so a display bug never throws away a paid reply.

**Other options.**
- Store deltas in the log. Thousands of records per reply, and a half-written reply would
  need its own resume rules.
- A `Hooks` method. A hook that raises stops the run (CORE-10); a display callback should
  not.
- An iterator API (`async for event in agent.stream(...)`). A bigger API; it can be built
  on `on_delta` later.

**Why.** The log stays one record per reply, so durability, caching and replay do not
change at all.

**Cost.** A reply cut off mid-stream is asked for again from the start, and charged as a
lost attempt. The reader sees its beginning twice.

## H. Who closes the provider

**Choice.** An Agent closes only a provider it created (no `provider=` given). `aclose()`,
`async with` and `run()` leave a passed provider open (PROV-7).

**Other options.** Always close it, the old behaviour: one agent leaving `async with` broke
another agent's call in flight. Reference counting: complex for little gain.

**Cost.** A caller who passes `provider=` closes it.

## I. A sync tool that outlives its timeout

**Problem.** Python cannot stop a thread. A side-effecting sync tool that passes its timeout
keeps running, yet the agent retried it at once (TOOLS-18, CORE-4) or asked a person what
happened while it was still happening (CHAOS-15, TOOLS-4).

**Choice.** A per-process record in `tools.py`, keyed by the call's idempotency key (which
is unique per run and call):

```python
def in_flight(idempotency_key: str) -> InFlight | None: ...

class InFlight:
    idempotency_key: str
    call_id: str
    name: str
    def done(self) -> bool: ...
    async def wait(self, timeout_s: float) -> ToolOutcome | None: ...  # None: still running
    def forget(self) -> None: ...
```

The tool runner adds each side-effecting sync call whose deadline passed, and when its
thread ends, stores the outcome the call would have had. Before the agent re-runs a cut-off
call or asks a person, it waits up to the tool's `timeout_s` again. The one exception is a
`before_tool` hook that blocks the re-run: then the person is asked at once. If the thread
finished with a known outcome, that outcome becomes the call's `tool_finished`. If it is
still running, the run pauses with `outcome_requested` and a note that the call is still
running. A person's report for a call still running in this process is refused.

Three details of the record:
- A record is also made when the run is cancelled while a side-effecting sync call runs,
  not only when its deadline passes.
- The outcome stored when such a thread ends can itself be unknown (`unknown=True`). Then
  the call is handled like any other cut-off call.
- An outcome taken from the record is stored under the number of the start it came from
  (that start's `attempt`), not the number the next start would have.

**Other options.**
- Pause on every timeout (the review's smallest fix). Safe, but most automatic retries
  would become work for a person.
- Retry at once, the old behaviour. The action can happen twice.
- Key it by journal, run id and call id. The idempotency key already contains the run id,
  the call id and the run's random nonce.

**Why.** Only the process that owns the thread can know it is still running, so it should
use what it knows.

**Cost.** It works per process only: a report sent to another worker can still race. A
thread that never ends blocks reports in its process until a restart. Finished records are
kept (up to 1,024) until the agent asks for them.

## J. A side effect whose outcome is unknown

> **Changed on 2026-12-27** (default taken, owner to confirm; RT-1, T-17). The list below named the
> failures that are unknown and called "anything else" known. An HTTP 502, a connection dropped in
> urllib or smtplib and an MCP `isError` were all in "anything else", and each led to a second
> charge. The rule is now the other way round: a side effect's failure is known only when it is on a
> list of proofs that nothing was done, and anything else is unknown. The list is in
> `meshloop/_outcomes.py`, and DESIGN.md has the table ("Side effects and crashes"). The objection
> under "Other options", that a `ValueError` raised before any request would call a person, is met by
> reading where it was raised: the checks at the top of a tool are a proof. `NothingDone` was added
> for a tool that knows, next to `OutcomeUnknown`. A plain `ToolFailure` is still taken at its word,
> unless something unclear lies behind it, and a later attempt settles nothing about the first
> unless its failure says `final=True`.

> **Changed on 2026-12-30** (default taken, owner to confirm; T-22, T-26). A proof is about one request, and the
> same call may have done something before it: charge, then a 404 from the CRM.
>
> - *First answer: read the tool's source* and count what can have acted. It was built, reviewed and
>   repaired three times. The last version was 3,000 lines. An independent check then ran 355 tools: 70 of
>   the 182 that had acted were still read as refused, and 67 of the 173 harmless ones were held up. It could
>   also run the user's code while it judged (a `cached_property` sent a request). Each repair closed the
>   shapes that were found, and none could close the rest: what a line of Python does depends on
>   objects that the line does not show.
> - *Other answer: watch the call* with audit hooks. They show a connection being opened, not what is sent
>   on one that is open already, and nothing of a list that another thread empties.
> - *Choice: the author says it*, with `acts_last=True`, as with `idempotent=True`. Silence means unknown, so a
>   forgotten flag costs a pause and never a second charge. A wrong one can: the README says for which tools
>   it is wrong.
> - *The checks at the top of a tool are no longer a proof either.* They were found by reading the source too
>   (549 lines), and leaked in the same ways: a property, an index, `max(x, key=self.fee)` or a validator can
>   act before the `raise`. A check raises `NothingDone`, or stands in the signature. So no source is
>   read at all.
> - *What another tool says is about that tool.* `NothingDone` out of a tool that this one had called was taken
>   for the word of this one, which may have charged before. Now it counts as a refusal does. Which tools a
>   failure came through is read from its traceback, by the code of their functions. A first version put
>   a mark around every coroutine that a tool returned: a coroutine that was never awaited then went by
>   another name, a call that was cancelled early gave a warning, and `other.fn(...)` was missed.
> - *Cost.* A tool with one request pauses at a 404 until its author has added the flag, and a tool that raises
>   `ValueError` for a bad argument pauses until it raises `NothingDone`. The log line of the pause says so.

**Problem.** A tool called a payment API and got a read timeout. Its `TimeoutError` was
stored as an ordinary failure, the model tried again under a new call id and a new
idempotency key, and the customer paid twice (TOOLS-1).

**Choice.** `OutcomeUnknown(ToolFailure)` is public. A side-effecting tool raises it when
its action may have happened. The tool runner also decides on its own, for side-effecting
tools only:
- any exception raised after the deadline passed: unknown. Two refinements:
  - A sync tool's call whose thread never started (it was queued on a full pool) is a
    known `timeout`. If any of the call's code ran first (an async tool, or a sync tool,
    before what it returned was drained), the call was cut off.
  - A call whose thread finished before the deadline was handled keeps its real outcome.
- an exception that is, or was caused by (through `__cause__` and `__context__`, 10 levels
  deep), a timeout or a dropped connection after sending: unknown. That is `TimeoutError`,
  `ConnectionError` except `ConnectionRefusedError`, httpx's (and httpx2's)
  `TimeoutException` except `ConnectTimeout` and `PoolTimeout`, `NetworkError` except
  `ConnectError`, and `RemoteProtocolError`. Behind a not-sent error (`ConnectTimeout`,
  `PoolTimeout`, `ConnectError`, `ConnectionRefusedError`), its own causes, an exception
  group's members included, are the same failure and are not judged; an exception it was
  raised while handling still is;
- anything else: a known failure the model reads.

Unknown means no result is stored. An idempotent tool is retried under the same key; any
other side effect pauses for a person. Raised from a read-only tool, `OutcomeUnknown` is an
ordinary failure, because a read can simply be made again.

**Other options.**
- Every exception from a side-effecting tool is unknown. Safe, but a `ValueError` raised
  before any request was sent would call a person.
- Only the runner's own timeout, the old behaviour. It misses the tool's own HTTP
  timeouts, which are the common case.

**Why.** "Did it happen?" has three answers: yes, no, and maybe. Only the tool, or the
kind of exception, can tell "no" from "maybe".

**Cost.** Some failures that did not happen now pause or retry, such as a read timeout on a
request the server never processed. A tool that knows better catches the exception and
raises `ToolFailure`.

## K. Smaller shared shapes

- `StorageError(LogError)`: the storage failed (a full disk, a permission). The `OSError`
  is its `__cause__`, and trying again is safe. Every other `LogError` means the log itself
  cannot be used (CHAOS-14, JOURNAL-12).
- Strict reading: a stored value of the wrong JSON type is refused, never converted, so
  `"approved": "yes"` no longer approves a call. Integers still read as floats, and arrays
  as tuples. A line `json.loads` cannot read (a 5,000-digit number, deep nesting) is a
  `LogError` (CORE-13, SURF-10).
- `tool_started.attempt_id`: random for each start. Two drivers that reach the same call
  write different records, so the second write conflicts before its tool runs (CHAOS-1).
- `cancel_requested`: written when a cancel meets a call whose outcome is unknown. The run
  finishes with `cancelled` once every such call has a result (CORE-5, CORE-M1). Since 2026-12-30
  also when a cancel comes while a step is at work, so a crash does not lose it (HL-13; DESIGN.md,
  "A cancel"). The event itself did not change.
- `outcome_requested.note`: what the person should know before checking.
- `ToolContext.attempt`: 1 for a call's first start, counting up on each re-run, so a hook
  can tell a re-run from a first run (CORE-1).
- `ModelResponse.usage_by_model`: a call that several models served (Anthropic's
  server-side fallback) is priced part by part, at each model's own price. `usage` must be
  their sum.
- `RunResult.finished` and `RunResult.output`.
- Exports: `ToolFailure`, `ToolOutcome`, `ToolErrorKind`, `OutcomeUnknown`, every new
  event and every new value type are exported from `meshloop`, and a test pins
  `meshloop.__all__` (SURF-18). The in-flight registry stays in `meshloop.tools`.
- Checksums stay inside the JSONL file format, not on `Record`: other journals have their
  own integrity checks, and golden-v1 has no checksums and must load (JOURNAL-6).
- No upper bound on `Usage` counts: a run's total is a `Usage` too, and a bound could make
  the sum itself fail. Absurd counts are stopped where they enter (the agent) and where they
  are written (the journal) (CHAOS-13).

## The decision order after this round

The agent's `_decide` reads only the log. CORE implements this order:

1. a refusal or a content filter: `refused`
2. a final answer: `answer`, or `error` when it does not match `output_type`
3. a model failure that is not retryable: `error`
4. calls cut off with an unknown outcome: pause for a person (writing `cancel_requested`
   first when a cancel is waiting)
5. a budget, and a cost that is unknown: `error`
6. cancel: `cancelled`
7. budget spent: `budget`
8. a loop: `loop`
9. calls that need approval
10. tool calls
11. `max_turns` reached: `max_turns`
12. 5 requests for this turn without a reply: `error`
13. otherwise, call the model

## Decision (owner)

> A:
> B:
> C:
> D:
> E:
> F:
> G:
> H:
> I:
> J:
> K:

## Consequences

- The base adds the shapes above, with tests (`tests/sdk/test_shared_shapes.py`), and
  changes no behaviour of the agent, the tools, the journal or the provider beyond what the
  shapes need: a reply with no usage is no longer priced, a reply served by several models
  is priced per model, and `provider_state` and `refusal` survive the agent's text
  cleaning.
- New events: `model_requested`, `model_failed`, `cancel_requested`. New fields:
  `run_started.limits`, `model_responded.lost_attempts`, `tool_started.attempt_id`,
  `outcome_requested.note`; `model_responded.usage` may be null. All join v1 in place, and
  golden-v1 still loads.
- Readers of the log built elsewhere (OpenTelemetry, a SQLite journal, evals) must accept
  the new events, a null `usage`, and strict reading.
- After the first release, each of these would need schema v2.
