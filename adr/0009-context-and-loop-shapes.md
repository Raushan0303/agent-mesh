# 0009: Context and loop shapes

- Status: proposed; defaults taken 2026-12-26, owner to confirm
- Date: 2026-12-26

## Context

A run could not say how long a request may get, lost whatever a tool returned past its cap, let the
side effects of one reply overlap, and with a forced `tool_choice` could never answer. This record
holds the shapes that fix those four, and why each is as it is. Compaction is ADR 0011's; hooks that stop or
hold a run are a later record's work.

Every stored change is additive: a new event, a new stop reason, two fields with defaults. A log
written before today loads and folds as it did, and the default always means what the older run did.

## Decisions

**1. The context limit is one of the run's limits.** `Agent(max_context_tokens=None)` is recorded as
`run_started.limits.max_context_tokens`, because `RunLimits.stricter` already gives the rule wanted:
a resume tightens a limit and never loosens it. A run whose next request could pass it finishes with
`StopReason.CONTEXT_FULL`, the last step before "call the model", so nothing is sent or recorded as
sent.

The size is an upper bound, not a guess: what the provider counted for the last request, plus one
token for each new byte and 2,048 for what a server adds. When nothing was counted, or another model
did the counting, every byte of the request counts. It is the same number a budget reservation
starts from. The cost is a limit that can stop a run early when much of the request is new; a guess
would let the provider refuse it instead. (ADR 0011 keeps this bound for money, and for the limit
adds the reply's room, the provider's own count and a careful estimate: the bound alone refused a
first request at four times its size.)

**2. A full window is not an output limit.** A reply that ended because the model's own window filled
up has the finish_reason `context_window` and ends the run `context_full`. A caller who reads
`max_tokens` raises `max_output_tokens`, which leaves less room.

**3. A long result lives in the log.** `Agent(offload_over_chars=None)` writes

    tool_output_stored: turn, call_id, name, handle, text, duration_ms

and then the call's `tool_finished`, whose output is a preview. In the log and not in a store beside
it, because the log is already durable, ordered and fenced. The handle is a hash of the run id and
the call id, so a resume finds the same one. The event comes first: once it is there the tool has
returned, so a crash between the two is finished from the log (the step `finish_stored`, before a
cut-off call is asked about) and the tool never runs twice.

`read_result(handle, offset, limit)` joins the tool list when the agent is made, not when a result is
first stored: a tool list that changed in the middle of a run would break the prompt cache. It reads
the fold and nothing else.

A result is stored when it is longer than `offload_over_chars` or than its tool's `max_output_chars`,
up to 1,000,000 characters. Errors are not, nor are the results of a tool that allows fewer than 2,500
characters, since a preview would be longer than what the tool allows. The loop check compares the
stored texts, because every preview names a handle of its own.

**4. One side effect at a time.** `Agent(sequential_side_effects=True)`: the calls of a reply that
change the outside world run alone, in the order asked, and none starts after one whose outcome is
unknown. Idempotency keys stop a repeat, not a wrong order. Read-only calls next to each other still
run together. A cancel is looked at before each of these calls, the first one too (a `before_tool` hook
may have waited for a person), since a reply with several slow side effects would otherwise go on
acting for minutes after someone pressed stop. Not recorded: it only
affects calls that have not started.

**5. A forced tool choice lets go.** `Agent(reset_tool_choice=True)`: `"required"` or a named tool is
sent until a reply has called a tool, then `"auto"` (not `"none"`: the model may need another tool).
`run_started.reset_tool_choice` records the rule, so whoever resumes the run sends the same requests,
and an older log, which has no such field, keeps forcing. It is not in the fingerprint, which would
have refused the resume of every forced run in flight. It costs one prefix-cache break.

**6. A reservation covers every model that may bill.** With server-side fallbacks on, a model that
declines part way is billed as well as the one that takes over, so the worst cases are added up, each
at its own price. The dearest one alone is not a bound (C-7). The names come from the provider's
optional `fallbacks` attribute. A value the agent cannot read is left out with a warning, not
refused: a provider of someone's own may have used that name for something else all along.

## Consequences

- New stored shapes: `tool_output_stored`, `context_full`, `limits.max_context_tokens`,
  `reset_tool_choice`. Each has a golden log. Every run started from now on records the two fields,
  so an older meshloop refuses its log: do not roll back over open runs.
- Every reader that switches on event types or stop reasons needs a case for the two new values.
- Defaults that change what a run does: side effects of one reply no longer overlap (a reply with
  several slow ones takes longer), and a forced tool choice becomes `"auto"`. The context limit and
  offloading are off until asked for.
- `ToolOutputStored` is importable from `meshloop.events`; adding it to `meshloop.__all__` waits for
  the owner.
- `tool_output_stored` will gain what `tool_finished` gains: when tools can report a cost, that cost
  belongs on both records.
