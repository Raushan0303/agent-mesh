# meshloop design

One idea carries the whole SDK:

> **A run is an append-only log of events. Everything else is computed from the log.**

The messages sent to the model, the cost, the stop reason, and where to resume after a crash are all
functions of that list. Every design decision below follows from it.

## The log

Seven event types (`src/meshloop/events.py`), stored as numbered records `{"v": 1, "seq": n, "event": {...}}`:

| Event | Written when | Why it exists |
|---|---|---|
| `run_started` | first, once | the input, the model, and a fingerprint of the configuration |
| `model_responded` | after each model call | the reply, tokens, cost, latency, prefix hash, cache safety |
| `tool_started` | before a side-effecting tool runs | an intent record: a crash after this leaves a trace |
| `tool_finished` | after each tool call | exactly the text the model will read, or an error kind |
| `approval_requested` | a call needs a human | the run pauses here |
| `approval_decided` | a human (or callback) decided | lives in this run's log only |
| `run_finished` | last, once | the stop reason; a finished run is never continued |

`seq` numbers a run's events from 0 with no gaps. Writing the event already stored at a `seq` again is a
no-op, so a retried write is safe. A different event at a taken `seq` means two writers raced, and the
journal raises `LogError`. `v` is the schema version: a log from a newer version is refused, never misread.

## The loop

The loop asks one question again and again: *given the log, what happens next?*

```
decide(state) -> CallModel | RunTools | AskApproval | Finish
```

`decide` is pure: it reads the state and nothing else (`agent.py`, `Agent._decide`). Only two steps
touch the outside world, the model call and the tool calls, and each one ends by appending an event.
`RunState.apply` (`state.py`) is the only code that turns events into state, and it runs both when a log
is loaded and after every new event. So:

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
reservation before each call.

## Stop reasons

Every run ends in exactly one `StopReason`, never in an exception:
`answer`, `max_turns`, `max_tokens`, `budget`, `needs_approval` (a pause), `loop_detected`, `cancelled`,
`error`. Failures the run can handle become a stop reason or a tool error the model can read. Exceptions
are only for misuse (bad configuration, resuming with a different agent) and for bugs.

Tool failures never stop a run. An unknown tool, bad JSON, wrong types, a timeout or an exception
each become a tool result starting with `Error (<kind>):`, and the model gets to fix its call.

## Cache safety

Agents resend the whole conversation every turn. The provider can reuse its KV cache only for an
**exact prefix**: one changed byte early in the prompt and everything after it is recomputed and paid
for again. The model reads, in order: system prompt, tool definitions, messages. So (`prompt.py`):

1. The system prompt and tools come first and never change during a run. Tools are sorted by name.
2. Messages are only appended. This holds by construction, because requests are built from an
   append-only log.
3. It is also checked: each request is rendered as canonical JSON lines in reading order. Call N is
   *cache-safe* when its bytes start with all of call N-1's bytes. `result.prefix_breaks` counts the
   calls that were not.

Tool-call arguments are stored as the exact text the model wrote, never parsed and re-encoded,
because re-encoding can change bytes.

## Approvals

A tool marked `requires_approval` runs only after a decision. With `Agent(approve=callback)` the
callback decides. Without one, the run pauses with `needs_approval`, and you continue it with
`arun(run_id=..., approvals={call_id: True})`. All approvals of a turn are settled before any call of
that turn runs.

A decision is an event in **that run's** log, so one run's approval can never be used by another run.
The old platform kept approvals in a process-wide set keyed by tool name, where it could. Here that
class of bug cannot exist, because there is no shared approval state.

## Side effects and crashes

A side-effecting tool gets a `tool_started` record, with an idempotency key, before it runs. The key
is `sha256(run_id, call_id)`. It stays the same on resume because the call is read back from the log,
so you pass it to the outside system (for example an email API's `Idempotency-Key`) and a retried send
happens once.

If a run is resumed and finds a side-effecting call with `tool_started` but no `tool_finished`, the
call's outcome is **unknown**. It is never re-run blindly; today the run stops with `error`. Layer 3
adds verification callbacks that check the outside system first. Read-only calls are simply re-run.

The receiving system is the last line of defence. When it honours the idempotency key (Resend's
`Idempotency-Key` header, for example), even a retried send is delivered once.

## Journals

`MemoryJournal` keeps logs in a dict. `JsonlJournal` writes one file per run and calls `fsync` after
every append. A new file also gets its directory `fsync`-ed, because without that the file can vanish
in a power cut even though its data was synced. A crash mid-write can leave half a line at the end of
the file. That event was never acknowledged, so `load` drops it and truncates the file back to the
last complete line. A bad line anywhere else is real corruption and raises `LogError`.

One writer per run is assumed. For many workers, Layer 3 adds leases with an epoch number. A worker
holds a run under an epoch, and the journal refuses appends from an older one, so a worker that was
paused (a long GC, `SIGSTOP`) and wakes up after another took over cannot write. The epoch is a
fencing token, as described in Martin Kleppmann's "How to do distributed locking" (2016).

## Providers

`OpenAICompatible` speaks the Chat Completions API over `httpx`. One shape covers OpenAI, Groq,
OpenRouter, vLLM, Ollama and InferRoute. It keeps one pooled client per event loop (keep-alive instead
of a TCP and TLS handshake per turn) and uses separate connect and read timeouts. It retries only what
can succeed on a retry (timeouts, dropped connections, 408, 409, 429, 5xx), with exponential backoff
and full jitter, and a `Retry-After` header overrides the computed wait. Retrying a model call is safe:
it has no side effects, it only costs tokens.

## Where each layer plugs in

| Layer | Extension point |
|---|---|
| 2 Tools + MCP | `Tool` subclass for schema-defined tools; `Toolbox` |
| 3 Durability | the `Journal` protocol (SQLite, Temporal); verification of `tool_started` without `tool_finished` |
| 4 Context | building the request from the log (`prompt.build_request`), offloading through `ToolFinished.output` |
| 5 Evals | final state checked outside the agent; `FakeLLM` for deterministic runs |
| 6 Security | `Hooks.before_tool`; the log knows which text came from tool outputs |
| 7 Cost + caching | `Price`, provider-reported cost, `Usage.cached_input_tokens`, `prefix_breaks` |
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
