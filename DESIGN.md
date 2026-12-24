# meshloop design

One idea carries the whole SDK:

> **A run is an append-only log of events. Everything else is computed from the log.**

The messages sent to the model, the cost, the stop reason, and where to resume after a crash are all
functions of that list. Every design decision below follows from it.

## The log

Eight event types (`src/meshloop/events.py`), stored as numbered records `{"v": 1, "seq": n, "event": {...}}`:

| Event | Written when | Why it exists |
|---|---|---|
| `run_started` | first, once | the input, the model, the system prompt, a fingerprint of the configuration, and a random nonce |
| `model_responded` | after each model call | the reply, tokens, cost, latency, prefix hash, cache safety |
| `tool_started` | right before a side-effecting tool runs, once per attempt | an intent record: a crash after this leaves a trace |
| `tool_finished` | after each tool call, or when a person reports what a cut-off call did | exactly the text the model will read, or an error kind |
| `approval_requested` | a call needs a person's decision | the run pauses here |
| `approval_decided` | a person (or the `approve` callback) decided | lives in this run's log only |
| `outcome_requested` | a cut-off side effect needs a person to say what it did | the run pauses here |
| `run_finished` | last, once | the stop reason; a finished run is never continued |

`seq` numbers a run's events from 0 with no gaps. Writing the event already stored at a `seq` again is a
no-op, so a retried write is safe. A different event at a taken `seq` means two writers raced, and the
journal raises `LogError`. `v` is the schema version: a log from a newer version is refused, never misread.

The fold (`RunState.apply`) also refuses a log that no run could have written, with `LogError`: one
that does not start with `run_started`, or has a second one; anything after `run_finished`; a reply
for the wrong turn, or one while tool calls still wait for results; a result, approval or outcome
request for a call the current turn did not ask for; a second result or decision for one call; and a
call started again after a person was asked about it. Such a log was edited or written by something
else, and continuing it could repeat or skip work. Data from the model never makes the fold raise:
arguments that do not parse (bad JSON, a 5,000-digit number, nesting too deep to recurse) are still a
tool call, and the tool reports the problem to the model.

## The loop

The loop asks one question again and again: *given the log, what happens next?*

```
decide(state) -> CallModel | RunTools | AskApproval | AwaitOutcome | Finish
```

`decide` is pure: it reads the state and nothing else (`agent.py`, `Agent._decide`). Only two steps
touch the outside world, the model call and the tool calls, and each one ends by appending an event.
`RunState.apply` (`state.py`) is the only code that turns events into state, and it runs both when a log
is loaded and after every new event. So a resumed run and a run that never stopped are in the same
state by construction: there is no separate replay mode.

`decide` checks, in this order:

1. The provider's content filter blocked the reply: stop with `error`. Its tool calls never run.
2. The reply is a final answer: stop with `answer` (or `max_tokens` when it was cut off). It is kept
   even when its cost is unknown, because it is already paid for.
3. A side effect was cut off and only a person can say what it did: pause with `outcome_unknown`.
   This comes before cancel and budget, which would end the run and bury a call nobody has checked.
4. A budget is set but a call's cost is unknown: stop with `error`.
5. The cancel event is set: stop with `cancelled`.
6. The budget is spent: stop with `budget`.
7. The model asked for the same call (same tool, same arguments) more than `loop_limit` times: stop
   with `loop_detected`.
8. A call needs approval: ask the `approve` callback, or pause with `needs_approval`.
9. Calls wait for results: run them.
10. `max_turns` model calls were made: stop with `max_turns`. Otherwise, call the model.

Two words are easy to mix up, so here they are exactly:

- **Replay** rebuilds the state from the log and calls nothing. Opening a finished run is a pure
  replay: its result comes back with zero model or tool calls (a test checks this).
- **Resume** is a replay followed by continuing an unfinished run. Anything in the log is read back,
  never repeated. Work that was in flight when the process died left no record, so it happens again:
  - a model call is sent again. It costs tokens again and can return a different reply. That is
    safe, because nothing acted on the reply that was lost.
  - a read-only tool runs again.
  - a side-effecting tool with `tool_started` but no `tool_finished` is never run again blindly
    (see [Side effects and crashes](#side-effects-and-crashes)).

One cost follows from this. A model call lost in a crash was paid for but never recorded, so a
budget can be overrun by at most one call per crash. Layer 3 closes that gap by recording a
reservation before each call. A test (`test_the_budget_counts_model_calls_lost_in_crashes`) is a
strict expected failure until then.

## One driver per run

Two callers driving one run at once could both send the same email: a double-clicked Approve sends
two `arun` calls with the same approval at the same moment. So `arun` holds the run's **lease** for
as long as it drives the run, and a second caller gets `RunBusyError` at once, without waiting. A
journal provides the lease (`LeasingJournal.lease`). For a journal without one, the agent still
stops a second driver in the same process; across processes that journal is on its own.

`aget(run_id)` reads a run without the lease: no writes, no model or tool calls. It is safe in a
status page, even while another caller drives the run. A pause is reported only once the log records
it. A side effect that started and has no result may be running right now, or a crash may have cut
it off: the log cannot tell those apart, so `aget` reports `stop_reason=None` ("not finished") and
lists the call in `unknown_outcomes`. The next `arun` decides, and when only a person can answer it
writes `outcome_requested`; from then on every reader sees `outcome_unknown`.

## Stop reasons

Every run ends in exactly one `StopReason`, never in an exception:
`answer`, `max_turns`, `max_tokens`, `budget`, `loop_detected`, `cancelled`, `error`, or one of the
two pauses, `needs_approval` and `outcome_unknown` (`result.paused` is true for both). Failures the
run can handle become a stop reason or a tool error the model can read. Exceptions are only for
misuse and for bugs: `ConfigError` (settings that cannot work), `ReplayError` (continuing a run with a
different configuration or input), `RunBusyError` (another caller drives the run), `LogError` (a
broken log), and `TypeError` or `ValueError` for bad `approvals=` or `outcomes=`. Each is raised
before anything is written.

An `Agent`'s settings are fixed once it is made (assigning one raises `AttributeError`): they are part
of every run's fingerprint, and a run is continued with the settings it started with.

Tool failures never stop a run. An unknown tool, bad JSON, wrong types, a timeout or an exception
each become a tool result starting with `Error (<kind>):`, and the model gets to fix its call.

## Cache safety

Agents resend the whole conversation every turn. The provider can reuse its KV cache only for an
**exact prefix**: one changed byte early in the prompt and everything after it is recomputed and paid
for again. The model reads, in order: system prompt, tool definitions, messages. So (`prompt.py`):

1. The system prompt and tools come first and never change during a run. Tools are sorted by name.
2. Messages are only appended. This holds by construction, because requests are built from an
   append-only log.
3. It is also checked: each request is rendered as JSON lines in reading order. Call N is
   *cache-safe* when its bytes start with all of call N-1's bytes. `result.prefix_breaks` counts the
   calls that were not.

The check renders keys in the order they are sent, not sorted. The provider receives keys in
insertion order, so a sorted rendering would check a different byte string from the one that
decides the cache: it could hide a real reorder, or flag a harmless one. Sorted ("canonical") JSON
is used only where meaning matters and bytes do not: the configuration fingerprint and loop
detection, where `{"a": 1, "b": 2}` and `{"b": 2, "a": 1}` are the same call.

Tool-call arguments are stored as the exact text the model wrote, never parsed and re-encoded,
because re-encoding can change bytes. Text that cannot be encoded (a lone surrogate from a file
name, a broken escape from a server) is escaped once, at the boundary, so it can break neither the
log nor the next request.

## Tools

`@tool` turns a function into a tool. The schema the model sees comes from the type hints, and the
descriptions from the docstring (`Args:`). A parameter annotated `ToolContext` is filled in by the
agent (run id, call id, turn, idempotency key) and never shown to the model; so is a keyword bound
with `functools.partial`. `Toolbox.run` never raises for a tool's failure: an unknown name,
arguments that do not parse or fit the schema, a timeout, or an exception (even one whose `str()`
raises) each become a result the model can read, `Error (<kind>): ...`, and the model can fix its
call. Results are capped at `max_output_chars`, and text that cannot be encoded is escaped.

Sync tools run on the tools' own thread pool (`meshloop-tool`), with the caller's context variables,
never on asyncio's default executor. Python cannot stop a thread, so a sync tool that passes its
timeout keeps running until it returns, and the process cannot exit before then. Network calls
are better written as async tools, which a timeout really cancels. A side-effecting call cut off by
its timeout (or by a `CancelledError` from inside it) reports its outcome as unknown, because the
request may have left: see [Side effects and crashes](#side-effects-and-crashes).

## Approvals

A tool marked `requires_approval` runs only after a decision. With `Agent(approve=callback)` the
callback decides. Without one, the run pauses with `needs_approval`, and you continue it with
`arun(run_id=..., approvals={call_id: True})`. All approvals of a turn are settled before any call of
that turn runs. A decision must be `True` or `False` (a truthy string must not approve a payment).
Repeating a decision as it was is a harmless retry, even on a finished run; changing one raises.

A decision is an event in **that run's** log, so one run's approval can never be used by another run.
The old platform kept approvals in a process-wide set keyed by tool name, where it could. Here that
class of bug cannot exist, because there is no shared approval state.

## Side effects and crashes

A side-effecting tool gets a `tool_started` record, with an idempotency key, right before it runs.
The key is the first 32 hex digits of the SHA-256 of the JSON array
`["meshloop/idempotency/v1", run_id, nonce, call_id]`. JSON encoding keeps the parts apart, so no two
different `(run_id, call_id)` pairs share a key. The `nonce` is drawn at random when the run starts and
stored in `run_started`, so the key stays the same on resume, while a new run that reuses an old
run id (after its log was deleted) gets new keys. Pass the key to the outside system (an email API's
`Idempotency-Key` header, for example) and a retried send happens once.

A side-effecting call with `tool_started` but no `tool_finished` was **cut off**: a crash, a hard
cancel, or a timeout stopped it, and nobody knows whether it took effect. A timeout counts, because a
thread cannot be stopped and a request cannot be unsent. Such a call is never run again blindly:

- A tool marked `idempotent=True` says the outside system drops a repeat of the same key. A cut-off
  call is simply run again, with the same key, up to `IDEMPOTENT_ATTEMPTS` (3) starts. Each start is
  a `tool_started` event, so the count survives the crashes it counts. After that, something is wrong
  that a retry will not fix, and the run pauses.
- Any other side effect pauses the run at once. The run writes `outcome_requested` and stops with
  `outcome_unknown`. A person checks the outside system and continues with
  `arun(run_id=..., outcomes={call_id: "Sent: message id 4711"})`. That text becomes the call's
  result (a `tool_finished` marked `reported=True`), and it is what the model reads.

Read-only calls are simply run again. The rules are part of the fingerprint (`requires_approval`,
`side_effect`, `idempotent` for every tool), so a deploy that changes them cannot continue a run
that started under the old ones: it gets `ReplayError` instead of, say, re-running a cut-off call
that a new flag calls read-only.

The receiving system is the last line of defence. When it honours the idempotency key, even a
retried send is delivered once.

## Usage and cost

ADR 0001 (`adr/0001-usage-and-cost.md`) fixes what the numbers mean. `input_tokens` counts every
prompt token, as the OpenTelemetry GenAI conventions define it. `cache_read_tokens` and
`cache_write_tokens` are the parts of it the provider read from, or wrote to, its prompt cache, so
`read + write <= input` always holds. Each provider's dialect is converted once, when the response is
parsed. A count that is not a plain whole number is read as 0, and counts that add up only when read
the other way (a gateway forwarding Anthropic's exclusive numbers under OpenAI's names) are added up.

A call's cost is what the provider reported, or else priced from its tokens with `Price(input, output,
cache_read=None, cache_write=None)`, in USD per million tokens. A read with no read price is billed as
fresh input, which can only overcount. A write with no write price makes the cost unknown (`None`),
because a write can cost more than fresh input and any default could undercount. A reported cost that
is negative, infinite or NaN is unknown too. A run's cost is unknown as soon as one call's is, and
with `budget_usd` set an unknown cost stops the run with `error`, except that a final answer is kept.

## Journals

`MemoryJournal` keeps logs in a dict. `JsonlJournal` keeps one JSON-lines file per run,
`<prefix>-<hash>.jsonl`. The hash is the first 16 hex digits of the SHA-256 of the exact run id, so
two ids never share a file: not on disks that ignore case (macOS, Windows), and not when one id spells
another id's file name. The prefix only helps a person find a run.

Every append is `fsync`-ed before it returns. A new file also gets its directory `fsync`-ed, because
without that the file can vanish in a power cut even though its data was synced. (`full_fsync=True`
also makes a Mac's drive flush its own cache, the trade-off SQLite makes with `PRAGMA fullfsync`.)

`load` only reads. A crash in the middle of an append can leave the last line cut off: no newline
yet, or zeros where the data never reached the disk. That write was never acknowledged, so nothing
acted on it, and `load` leaves it out. The next writer copies the cut-off bytes to `<file>.torn` as
evidence and cuts them from the log, so the next line starts clean. A bad line anywhere else is real
corruption and raises `LogError`.

The writer remembers the file's exact size and checks it before each append, so a second writer
cannot slip a line in unnoticed. A failed write or `fsync` is taken back and raises `LogError`, so
retrying the same append is safe. A failed `fsync` is never retried, because after one the cached
pages cannot be trusted (PostgreSQL's "fsyncgate", 2018). File work runs on the journal's own threads
(`meshloop-journal`), never on asyncio's default executor, where hung sync tools could hold up an
`fsync`.

The lease is a lock on `<file>.lock` (`flock` on POSIX, `msvcrt.locking` on Windows), so it also
stops other processes and other journal objects on the same folder. The operating system drops it
when the process ends, even after `kill -9`, so a crash never leaves a run locked. A local lock never
expires: a process that is paused (a long GC pause, `SIGSTOP`) keeps its runs, and nothing races.
A journal shared over a network needs leases that expire, and then a lock alone is not enough: a
worker that wakes up after its lease expired could still write. Layer 3 adds an epoch number to each
lease, and the journal refuses appends from an older epoch. The epoch is a fencing token, as described
in Martin Kleppmann's "How to do distributed locking" (2016).

### Schema policy

Records are read strictly: a field this version does not know, or any `v` other than the current
one, raises `LogError`. A reader never guesses. So any change to what is stored bumps `v`, even one
new optional field, and a newer meshloop keeps reading every older version by converting it as it
reads. `tests/sdk/data/golden-v1.jsonl` is a version 1 log that is never edited: a change that stops
it loading is a breaking change of the log format. Version 1 has not been released, so `nonce`,
`system`, `reported` and `outcome_requested` were added to it in place; after the first release,
the same change needs version 2.

## Providers

`OpenAICompatible` speaks the Chat Completions API over `httpx`. One shape covers OpenAI, Groq,
OpenRouter, vLLM, Ollama and InferRoute. It keeps one pooled client per event loop (keep-alive instead
of a TCP and TLS handshake per turn; a client works only on the loop it was made on) and uses
separate connect and read timeouts. It retries only what can succeed on a retry (timeouts, dropped
connections, 408, 409, 429, 5xx), with exponential backoff and full jitter, and a `Retry-After`
header overrides the computed wait. Retrying a model call is safe: it has no side effects, it only
costs tokens.

Every failed call is a `ProviderError`, including a reply that cannot be read (not JSON, no
choices, a message that is not an object, a body that fails to decompress), so the run ends with
`error` instead of a crash. No error message contains the API key: messages quote server replies
and `httpx` errors, either of which can echo it, so each one is redacted on its way out. A setting
that can never work (a key with a space or a line break inside it, a timeout of zero) is a
`ConfigError` when the provider is made; whitespace around a key, as when it is read from a file,
is dropped.

A model string such as `"groq/llama-3.3-70b-versatile"` picks a preset: the server's URL, the
variable the key is read from, and the field for the output-token limit (OpenAI's reasoning models
refuse `max_tokens`, so the `openai` preset sends `max_completion_tokens`). With `base_url=`, no
preset applies and the model string is sent exactly as written.

## Where each layer plugs in

| Layer | Extension point |
|---|---|
| 2 Tools + MCP | `Tool` subclass for schema-defined tools; `Toolbox` |
| 3 Durability | the `Journal` and `LeasingJournal` protocols (SQLite, Temporal); budget reservations; verifying a cut-off call against the outside system |
| 4 Context | building the request from the log (`prompt.build_request`), offloading through `ToolFinished.output` |
| 5 Evals | final state checked outside the agent; `FakeLLM` for deterministic runs |
| 6 Security | `Hooks.before_tool`; the log knows which text came from tool outputs |
| 7 Cost + caching | `Price`, provider-reported cost, `Usage.cache_read_tokens` and `cache_write_tokens`, `prefix_breaks` |
| 8 Observability | `Hooks.on_event` / `on_event`: every event, in order; the JSONL journal is the run log |

## Prior art

None of these ideas is new. What meshloop adds is one small runtime where each guarantee has a
test (see `PROOFS.md`).

- **A run as a replayed log** is durable execution, as in Temporal, DBOS and Restate.
- **Step records for agents**: Pydantic AI Harness 1.0 (December 2026) stores each step in SQLite,
  marks a step cut off by a crash as `unknown_after_crash`, and warns on cache busts
  (`WarnOnCacheBusts`). The `tool_started` intent record here answers the same question.
- **Cache-stable prompts** (static content first, append-only history, a fixed tool list) were
  measured on hosted APIs in arXiv 2601.06007 ("Don't Break the Cache"), on vLLM harnesses in
  arXiv 2612.11419, and for compaction in arXiv 2612.28038.
- **Crash-testing agent frameworks** with real `SIGKILL`s: arXiv 2608.03836.
- **Fencing tokens** for leases: Martin Kleppmann, "How to do distributed locking" (2016).
