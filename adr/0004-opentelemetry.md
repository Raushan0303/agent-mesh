# 0004: How a run becomes an OpenTelemetry trace

- Status: proposed
- Date: 2026-12-24, revised 2026-12-25 after review, and again on 2026-12-25 for the logs
  the fix round writes (model requests and failures, outages, refusals, cancels, money);
  on 2026-12-26 the run context is sent as the run span, and the cost goes out under the
  names backends read (see "The run span and the backend cost keys")

## Context

Layer 8 promises that every run can be read in any OpenTelemetry backend (Jaeger, Tempo,
Honeycomb, Datadog, and so on), named the way the GenAI semantic conventions name things.
The conventions give the span names (`invoke_agent`, `chat <model>`, `execute_tool <tool>`),
the `gen_ai.*` attributes, and two metrics (`gen_ai.client.token.usage` and
`gen_ai.client.operation.duration`).

Three facts about meshloop make this harder than wrapping a function in a span:

1. **A run can stop for hours.** It pauses for an approval (`needs_approval`) or for a
   person to say what a cut-off side effect did (`outcome_unknown`), or it waits for its
   provider to come back (`provider_unavailable`). Another process can resume it, after a
   restart or on another machine.
2. **A run is a log.** Its records are the truth, and they carry the times: `at` on each
   record, `latency_ms` on each reply, `duration_ms` on each tool result. The agent writes
   `model_requested` before it sends each model call, so the log also says when a call
   began, and that it began even when no reply ever came.
3. **There are two ways in.** A hook traces a run while it happens. `export_run` traces a
   stored log after the fact, for a run that was never traced or for a backend added later.
   Both must give the same spans. Otherwise the export cannot be trusted as a replacement.

The OpenTelemetry API sets limits on what we can do:

- A span lives in the memory of the process that started it. It cannot be ended by
  another process, and an exporter sends it only when it ends.
- The API cannot choose span ids. The SDK's id generator does. A trace id can only be
  chosen by giving the first span a parent context that has that id.
- Start and end times can be given explicitly, in nanoseconds. Metric points cannot: they
  take the time at which they are recorded.

Two questions follow. How do the spans of one run stay together when the run pauses and
resumes in another process? And what shape do the spans have across a pause?

## Options: keeping a run together

**A. One trace, with an id derived from the run.** The trace id comes from the JSON array
`["meshloop/otel/trace/v1", run_id, nonce]`. The `nonce` comes from the run's `run_started`
record. The array is written with no spaces, and every character outside ASCII becomes a
`\uXXXX` escape in lowercase hex, with a UTF-16 surrogate pair for a character above U+FFFF.
That is what Python's `json.dumps(parts, separators=(",", ":"))` writes, and code in another
language must write the same bytes. The SHA-256 of those bytes gives the ids. Bytes 0 to 15,
read big-endian, are the trace id. Bytes 16 to 23 are the span id of a "run context". An id
of 0 becomes 1. The run context is the remote, sampled parent of every top-level span of
the run, and since 2026-12-26 it is also sent once, as the run span (see "The run span and
the backend cost keys"). Every process and every export computes the same ids from the
log alone. A test pins three ids, one of them for a run id with an accent and an emoji. A
changed recipe would split every run in progress during a deploy over two traces.

**B. A new trace for each process, joined by span links.** Each stretch of work gets a fresh
random trace. The resumed stretch links to the one before it. This needs the earlier span's
ids, which live only in the memory of the process that paused. So they would have to be
written to the log: a new event type, a change to the durable format. An export of an older
log could still not rebuild them, and random ids can never match between live and export.

**C. A random trace id written into the log at the start.** The id is random, so it follows
the W3C rules to the letter. But it changes `run_started`, the first record of every log,
and the v1 golden log is frozen. Old logs have no id. And because the API can only take a
trace id from a parent, C still needs the same never-sent parent context as A.

## Options: the shape across a pause

**i. One `invoke_agent` span for the whole run, held open across the pause.** It cannot
cross processes. A span held open for hours sits in memory and is lost in a crash, with
nothing sent. Its children are sent hours before it, so a tail-sampling collector, which
waits a fixed time for the spans of a trace, decides about them without it.

**ii. Segments.** One `invoke_agent` span for each stretch of work, from the start or a
resume until a pause, a provider outage, or the finish. The `chat` and `execute_tool` spans
of that stretch hang under it. The pause and the resume are span events on the segment spans:
`meshloop.approval.requested`, `meshloop.approval.decided`, `meshloop.outcome.requested` and
`meshloop.outcome.reported`, and so is a cancel that must wait, `meshloop.cancel.requested`.
All segments share the run's trace, through A.

**iii. Flat.** Only `chat` and `execute_tool` spans, straight under the run context. This
loses the agent span, the usage totals per stretch, and the stop reason.

## Recommendation: A with segments (ii)

- **A trace is a run.** Open the trace id and you see the whole run, however many processes
  it took. `run_trace_id(run_id, nonce)` gives the id from the log, so a UI can link a run to
  its trace without asking the backend.
- **Live and export agree by construction.** One pure fold, `_Trace`, turns records into
  span operations, and only `_Emitter` calls the OpenTelemetry API. The live hook applies
  the fold to each record as it is stored. `export_run` applies it to the stored log. A
  process that resumes a run first folds the earlier records in silence, reading them from
  `journal=`, and then emits only what is new. The headline proof runs this through the
  real OpenTelemetry SDK: a run pauses in one process, a second process with new objects
  resumes it, and its spans equal the export's, field for field. This holds whenever every
  record reached a hook. The section on missed records says what happens when one did not.
- **Times come from the log.** A `chat` span starts at its `model_requested` record and
  ends at the reply's or the failure's. A log written before requests existed has none, and
  a request may have no time: the span then ends at the reply and lasts `latency_ms`, or,
  for a failure, which has no latency, is an instant at the failure, with no duration point.
  An `execute_tool` span ends at its record and lasts `duration_ms`. A segment runs from its
  first record to the latest time it holds. `at` is optional in a record: one without it is
  placed at the latest time before it (0 when there is none), even when the clock stepped
  back in between, and what it ends is not measured. The clock is never read, so an export
  a year later gives the same trace. A proof
  test moves the clock by a year, for Python and for the SDK (which keeps its own reference
  to `time_ns`), to check this.
- **No span is open while a run waits for a person or for its provider.** A pause ends its
  segment, and so does a model call that failed in a way that may pass, so nothing sits in
  memory for hours, and a crash during the wait loses nothing. One case waits for the next
  record; see the next section.
- **B was rejected** because it splits a run over many traces, needs a log format change,
  and cannot match between live and export. **C was rejected** because it changes the frozen
  log format and still needs the never-sent parent.

### When does a pause end?

The agent asks about all of a turn's calls at once, in the order the model asked for them.
The fold sees one request at a time. When no later call of the turn could still be asked
about, the request is the last one and the segment ends at once. For an approval, a later
call can no longer be asked about once it has a result, a request or a decision. For an
outcome, only a later call that was started and has no result could still be asked about.
That includes an idempotent call that the agent will simply run again, since the log cannot
tell it from one that waits for a person. Otherwise the segment ends at the run's next
record that is not one more request, or at `finish()` or `close()`. It always ends at the
time of the last request. So its content and times are the same either way. Only the moment
the span is sent differs. Tests run both orders, for approvals and for outcomes.

### Cut-off calls

A `tool_started` record with no `tool_finished` is an attempt that was cut off, by a crash
or by the timeout of a side effect. The log says when it began, not when it ended or
whether it ended. So it becomes a zero-length `execute_tool` span at the time it started,
with `error.type = "cut_off"` and `meshloop.tool.attempt`. The span is emitted when the log
proves the cut. That is a second `tool_started` for the call, an `outcome_requested`, a
reported outcome, a `run_finished` while the call is still open, or a result for a call
that never ran (`denied` or `blocked`), such as the blocked retry of a call a crash cut off.
A result that never ran claims no attempt number.

### Model calls: requests, failures, outages

Each model call is one `chat` span, whatever became of it:

- **Answered.** From its `model_requested` record to its `model_responded` record. A reply
  without token counts (`usage` None: the provider reported none, which is not zero) has no
  token attributes and records no token point, and its segment leaves its token totals out
  rather than show a sum that passes for the whole. A reply the model declined (`refused`)
  is a call that worked: its span is UNSET, with the finish reason `refusal`.
- **Failed.** `model_failed` ends the span in ERROR. `error.type` is the HTTP status
  (`"429"`), or `provider_error` when there is none. `meshloop.model.retryable` says whether
  trying again may help, and `meshloop.model.lost_attempts` counts the attempts that may have
  been billed, the last one included; a failed call always carries it, 0 included, while a
  reply and a segment carry it only when attempts were lost. The error text is content: in
  the status description only with `capture_content=True`.
- **Cut off.** A request with neither a reply nor a failure: a crash cut it off and the agent
  asked again, or the run ended while it was in the air. The log says when it was sent, not
  what became of it, so it is a zero-length span at that time, with `error.type = "cut_off"`
  and one lost attempt (the fold charges its reservation). A request still in the air at the
  end of a log has no span yet, like a running tool.

A failure that may pass (`retryable`, while the breaker allows another try: fewer than
`MODEL_ATTEMPTS` requests for the turn without a reply) leaves the run waiting for its
provider, `provider_unavailable`. The agent writes nothing more until a later `arun`, maybe
hours later and in another process. So the segment ends at the failure, in ERROR with
`error.type = "provider_unavailable"`, and the next request opens the next segment of the
same trace. The failure that trips the breaker is no outage: the agent ends the run in error,
and that segment goes on to `run_finished`, as the agent does. The rule is the agent's own
(`agent._outage`), and a test runs the OpenAI-compatible provider's retry table through it:
a 429 that outlasts the retries is retryable with no lost attempt.

A cancel that cannot stop at once (a side effect was cut off, so its outcome is unknown)
leaves a `cancel_requested` record. It is the event `meshloop.cancel.requested` on the
segment, at its time.

### Money: read from the fold

The module adds up no money of its own (rule R5). The SDK's fold, `RunState`, already counts
what a run spent: `cost_usd` is the replies' costs plus `reserved_usd`, the reservations it
charged (each lost attempt at its call's reservation, and a request still in the air).
`cost_known` says whether it can tell at all. A segment carries the fold's count at its end
minus at its start:

- `meshloop.usage.cost_usd`: what the run spent during the segment, reservations included.
- `meshloop.usage.reserved_usd`: the part of that which is reservations.
- `meshloop.model.lost_attempts`: the model attempts of the segment that may have been
  billed with no reply (left out when there were none).

Both money attributes are left out while the fold cannot tell the cost: absent means
unknown, never zero. So the segments of an exported run add up to `RunResult.cost_usd`, up
to float rounding. Tests check this over every golden log, against what `Agent.aget`
reports for it, and over a live run whose model call a crash cut off. A `chat` span carries
its reply's own cost as the log records it and its lost attempts, but no share of the
reservations: that would be a sum of the module's own.

The reservation is named `meshloop.usage.reserved_usd`, not `meshloop.cost.reserved_usd`. It
is a part of `meshloop.usage.cost_usd`, which the module already sends, so the two belong in
one namespace; it mirrors `RunState.reserved_usd`, which it is read from; and a
`meshloop.cost.*` name would start a second namespace for money, or mean renaming the cost
attribute that is already sent.

### When records do not reach the hook, or reach it twice

The hook compares each record's position with the records it holds for the run:

- **The next one** is traced.
- **One it already holds, with the same event**, is a repeat, and it is ignored. This
  happens when one hook is given twice to an agent (`hooks=[h]` and `on_event=h.on_event`),
  or when a caller replays records. For a run it let go of, the hook keeps a note of the last
  record and of the run's nonce, so a late repeat is ignored too.
- **One it already holds, with another event**, means two runs with one id, or a rewritten
  log. The hook warns and traces that id no further in this process.
- **A later one** means the run went on without this hook. Another process drove it, or a
  process stopped between storing a record and showing it to the hooks: `Hooks.on_event` is
  at most once. The hook ends the segment it holds at the time of the last record it saw,
  with the pause it was in and its usage so far. Then it reads the rest of the run from
  `journal=` in silence and goes on. Without a journal it warns and stops tracing the run.

The agent shows every record to every hook: when one hook raises an exception, the agent
still calls the others, then raises it; and a record that lands while the task is cancelled
is shown before the cancellation goes on. So a record reaches this hook unless the process
stops between storing it and showing it, or an earlier hook raises a `BaseException` (a
crash, `KeyboardInterrupt`), which stops the agent at once.

The hook never sends spans for a record that did not reach it, since another process may
have sent them, and a duplicate span is worse than a missing one. So when every record
reached some hook, live and export agree exactly. A test drives one run from process A,
then B, then A again, with a pause A could not see complete. When a record reached no hook,
only that record's spans are missing, and its segment has two roots, the second marked
`meshloop.run.continued`. Tests cover a record stored and shown to no hook (with a journal
and without one), an earlier hook that raises, a write that lands during a cancel, and a
record delivered twice.

**One hook per journal.** The hook knows a run by its id, and an id is unique only within
one journal. Two agents with journals of their own may both run "order-7". The hook sees
this when it can: a different record at a position it handled, a start with another nonce
than the one it traced, a journal whose log of the run is another run's, or a run that
appears under the id while the hook reads the journal for another. Then it warns and stops
tracing that id. Give each journal its own hook.

### A crash in the middle of a segment

The open segment span dies with the process, like any telemetry that was not yet sent. The
process that resumes the run folds the history and opens a segment span marked
`meshloop.run.continued = true` for the rest of that segment. An export of the log gives one
span for the whole segment instead. The child spans are the same, which a test checks.

### What a span says

| Span | Kind | Attributes |
|---|---|---|
| `run` or `run <agent_name>` (the trace's root, zero-length, sent once) | INTERNAL | `gen_ai.operation.name`, `gen_ai.provider.name`, `gen_ai.request.model`, `gen_ai.agent.name`, `gen_ai.conversation.id` (the run id), `meshloop.run.id`, `langsmith.is_root` |
| `invoke_agent` or `invoke_agent <agent_name>` | INTERNAL | `gen_ai.operation.name`, `gen_ai.provider.name`, `gen_ai.request.model`, `gen_ai.agent.name`, `gen_ai.conversation.id` (the run id), usage totals (when every reply of the segment has counts), `meshloop.run.id`, `meshloop.run.segment`, `meshloop.run.stop_reason`, `meshloop.usage.cost_usd`, `gen_ai.usage.cost`, `operation.cost` and `meshloop.usage.reserved_usd` (when the fold can tell them), `meshloop.model.lost_attempts` (when attempts were lost), `error.type` for a failed run, a refusal or a provider outage |
| `chat <model>` | CLIENT | `gen_ai.usage.input_tokens` (counted as in ADR 0001: cached tokens are included), `gen_ai.usage.output_tokens`, `gen_ai.usage.cache_read.input_tokens`, `gen_ai.usage.cache_creation.input_tokens` (only when the provider reported counts), `gen_ai.response.model`, `gen_ai.response.finish_reasons`, `meshloop.turn`, `meshloop.usage.cost_usd`, `meshloop.prompt.cache_safe`, `meshloop.model.lost_attempts` (when attempts were lost); for a call that failed, `error.type` (the HTTP status or `provider_error`), `meshloop.model.retryable` and `meshloop.model.lost_attempts` (always, 0 included: the failure's own count of attempts that may be billed); for a request cut off, `error.type = cut_off` and `meshloop.model.lost_attempts = 1` |
| `execute_tool <tool>` or `execute_tool` | INTERNAL | `gen_ai.tool.name`, `gen_ai.tool.call.id`, `gen_ai.tool.type`, `meshloop.tool.attempt`, `error.type` (`timeout`, `exception`, `denied`, `blocked`, `cut_off`...) |

A run that stops without doing its job (`error`, `max_turns`, `max_tokens`, `budget`,
`loop_detected`, `refused`) has status ERROR on its last segment, with the stop reason as
`error.type`, so a refusal is told from a failure; so does a segment that ends because the
provider is unavailable (`provider_unavailable`). A pause, an answer and a cancel by the
caller do not. A test walks every `StopReason` and every event type (rule R4), so one added
later fails until this module places it, and mypy fails the fold until it has a case for a
new event.

A tool's name enters a span name only when the log shows that the agent has the tool. Only
a tool the agent has is started, returns a result, times out, raises, refuses its
arguments, or is denied by a person (only a tool that needs approval is asked about). Four
cases are named just `execute_tool`: an unknown tool, a call a `before_tool` hook blocked,
the agent's own record of a task that ended without a result, and the last call of a reply
that the output-token limit cut off (`finish_reason` "length"), whose name may be cut short
too: the agent never runs it, and its `bad_arguments` result proves no tool. Hooks run
before the toolbox looks the name up, so an allow-list hook sees every name a model invents.
Backends index span names, and model output must not decide how many there are. The name
always stays in `gen_ai.tool.name`, cut to 256 characters.

### Content

Prompts, replies, tool arguments and results, and error texts are recorded only with
`capture_content=True`, because they may hold personal data. Error texts count as content,
since they can quote an input. Messages go into `gen_ai.system_instructions`,
`gen_ai.input.messages` and `gen_ai.output.messages`, as JSON in the GenAI message shapes.
Tool calls go into `gen_ai.tool.call.arguments` and `gen_ai.tool.call.result`, as the exact
text the model wrote or the tool returned. Each attribute holds at most `max_content_chars`
characters (default 8192, at least 128).

The message attributes stay valid JSON. A long conversation keeps its newest messages whole
and drops the oldest, because the newest are what the call added and the older ones are in
earlier spans. A tool's arguments or result that are too long keep their start and end with
a note of their full length, so a cut one is no longer JSON even when the text was. A span
that lost content says so with `meshloop.content.truncated = true`.

Content costs about what fits in the limit, whatever the length of the conversation or the
size of one message. Messages are read newest first and only as far as the limit. A message
whose texts alone are longer than the room left is skipped without being encoded. Only the
kept part of a text is made encodable. The system prompt is encoded once per run.

The official OpenTelemetry instrumentations turn content on with an environment variable
(`OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT`). This module does not read it. A
variable set for one service would start recording every prompt of every agent, and no
code would show it.

### Metrics

`gen_ai.client.token.usage` records each model call's input and output tokens.
`gen_ai.client.operation.duration` records each model call, tool run and segment, with
`error.type` on failures (a failed model call's is its HTTP status). A point carries the
operation, the provider, the models and `error.type`, never a run or call id, so the number
of series stays small. Both use the bucket boundaries the conventions advise, which needs
`opentelemetry-api` 1.30 or newer. Only the live hook records metrics. A metric point takes
the time at which it is recorded, so an export would count old work as new. A call a person
denied, or a hook blocked, never ran, and a cut-off request, a record without a time, or a
failure whose request has none was not timed: each gets a span but no duration. A reply
without token counts records no token point.

### The run span and the backend cost keys

Until 2026-12-26 the run context was never sent, so no span of a trace had no parent. A probe
over the 14 frozen golden logs found 68 spans, 0 roots, and 23 spans whose parent never
arrives. Backends lose such traces quietly: Langfuse "requires that a root span is sent" and
takes the trace's name and fields from it, and LangSmith keeps a child whose parent never
arrives only until it expires, then drops it with no error.

So the process that sees a run begin sends a **run span**: the trace's one root, with the
run context's own ids, so every segment, sent by any process at any time, hangs from it.

- It is **zero-length**, at the run's first record. A run may wait for days across many
  processes, and a span cannot stay open that long, nor be ended by another process. Sent at
  once, it reaches the backend before any segment does.
- It is **named for the run**: `run`, or `run <agent_name>`, low in cardinality as the
  conventions ask of span names. The run id is in its attributes (`meshloop.run.id`,
  `gen_ai.conversation.id`), with `gen_ai.operation.name`, the provider and model, and
  `langsmith.is_root = true`, the attribute LangSmith names for a root. It carries no
  content.
- **Only the first process sends it.** A process that resumes a run folds its history in
  silence, so it sends no second root. An export of a whole log sends exactly one.
- **How it gets the run context's ids.** The OpenTelemetry API cannot start a span with ids
  of the caller's choosing. The SDK's tracer draws a root span's ids from its
  `id_generator`, so meshloop wraps the generator of its own tracer (scope `meshloop`) once,
  in `_PlantedIds`: the thread that sends a run span plants the run's two ids for that one
  call, and every other call, on any thread, gets the generator's own ids. The span starts
  under an empty context, never under the caller's current span. A tracer that is not the
  SDK's has no generator to wrap, and one that ignores its generator gives other ids: then
  no run span is sent, rather than a root in a trace of its own, and the segments hang from
  the run context as before.

The cost goes out again under the names backends read money from: `gen_ai.usage.cost`
(Langfuse) and `operation.cost` (Logfire), next to `meshloop.usage.cost_usd`, on the
**segments only**. A `chat` span keeps its reply's cost under `meshloop.usage.cost_usd` alone.
A backend sums such keys over a trace, and the segments already add up to
`RunResult.cost_usd`, reservations included, so either key summed over a trace is the run's
cost, and no reply is counted twice. Both are left out, like the cost itself, while the fold
cannot tell it. A test checks both points over every golden log.

Defaults taken 2026-12-26, owner to confirm: the run span is zero-length and named for the
run (`run`, or `run <agent_name>`); the cost keys are `gen_ai.usage.cost` and
`operation.cost`, always sent, on segments only.

## Decision (owner)

> _Open. To be written by the project owner._

## Consequences

- `OpenTelemetryHooks(tracer_provider=, meter_provider=, journal=, capture_content=,
  max_content_chars=, agent_name=, provider_name=, max_runs=)` and
  `export_run(records, ...)` live in `meshloop.otel`, which imports without OpenTelemetry.
  Making either one without `opentelemetry-api` raises `ConfigError` naming
  `pip install 'meshloop[otel]'`. `run_trace_id(run_id, nonce)` needs no package.
- `run_trace_id` has no default nonce. Every run the agent starts has a random one, so an
  id made without it belongs to no run.
- Bad settings raise `ConfigError` when the hook is made, without quoting the value back.
  `export_run` checks every record before it sends anything: `TypeError` for an item that
  is not a `Record`, `LogError` for a log no run could have written. A load that was not
  awaited gets a `TypeError` that says to write `export_run(await journal.load(run_id))`.
- `on_event` never raises for a telemetry failure. It logs one warning to the
  `meshloop.otel` logger. It ends the open segment as the fold knows it (with its pause and
  usage, not a bare end), and stops tracing that run in this process, because telemetry
  must not stop the work it watches. Cancellation still goes through. Something that is
  not a `Record` is ignored with a warning.
- Memory: `max_runs` (default 1000) is the most runs one hook traces at once, and each one
  holds the run's whole `RunState`. Set it above the number of runs in flight. A finished
  run is dropped at once. With `journal=`, so is a paused run whose pause the log shows
  complete, and a run that waits for its provider: its next record finds no fold, and the
  hook rebuilds it with one read of the journal. Without one, every such run stays until
  `max_runs` is reached (a test checks a run that waits for its provider both ways). Past
  `max_runs`, the hook first lets go of a run whose segment is complete (a complete pause,
  or an outage), then of one that waits for a person, and only then of a run in flight.
  That ends its segment early, so it warns, at the 1st, 2nd, 4th... time with a count, so
  a low setting cannot flood the log. The hook also keeps a short note (a position and an
  event) of up to `max_runs` runs it let go of, and of up to `max_runs` runs it does not
  trace. A note recognises repeats and makes the hook warn once per run, and it never
  pushes out a traced run.
- One hook can serve many agents and threads, as long as they share one journal (see "One
  hook per journal"). A lock makes it handle one record at a time, and the lock is never
  held across an `await`. A test drives 8 threads through a hook with `max_runs=2` and a
  span processor that gives up the GIL inside every span: no record fails, and every run's
  model and tool spans equal its export's.
- Call `close()` when the process stops: from `atexit`, after the event loop ends, or from a
  `signal.signal` handler. A signal can land while the same thread is handling a record. A
  close that waited for the lock would then wait for itself, so it is done as soon as that
  record is.
- Sampling: the run context is marked sampled, so a `ParentBased` sampler keeps every run,
  whatever its root sampler says. This includes the sampler that
  `OTEL_TRACES_SAMPLER=parentbased_traceidratio` builds. To keep a share of runs, give the
  hook and `export_run` a tracer provider of their own,
  `TracerProvider(sampler=TraceIdRatioBased(r))`, with the service's exporters. Since a
  run's spans share one trace id, the run is then kept or dropped whole, in every process.
  Setting `remote_parent_sampled=TraceIdRatioBased(r)` on the service's main provider does
  the same for runs, but it also changes the sampling of every other span in the service
  whose parent came from another service. A test checks this: 60 runs, each with its run span
  and all its segments, or nothing. The run span is a root, so the root sampler decides it:
  with a plain `ParentBased(TraceIdRatioBased(r))` every segment is kept but about a share
  `1 - r` of runs lose their run span. The same test pins this.

## Limits

- **A run span needs the SDK's tracer.** Without a tracer whose ids can be chosen (see "The
  run span and the backend cost keys") no run span is sent, and the trace has no root, as
  before 2026-12-26. A run whose first records reached no hook (a hook added mid-run, or a
  crash before the first record was shown) has no run span live; its export has one.
- **The trace ids are not random.** They are hashes, spread evenly, so ratio sampling works.
  But they do not carry the W3C "random" flag. They also do not suit backends that need
  time-based ids, such as AWS X-Ray's own format. Anyone who has the log can compute a
  run's trace id. That is the point, and trace ids are not secrets.
- **Some pause ends are sent late.** The hook cannot tell at the request that a pause is
  complete when a later call of the turn could still be asked about. That happens when the
  model asks for a call that needs no approval after one that does, or for an idempotent
  call that is cut off after a side effect that needs a person. The segment is then sent at
  the resume, or at `close()`. A process that exits without calling `close()` never sends
  that segment. Its times are right whenever it is sent.
- **A resume that decides only some calls pauses again without a record.** The agent
  writes nothing when it pauses a second time, so the log cannot show that pause. That
  resume's segment stays open until the next resume and covers the wait. In one process,
  live and export still agree, and a test pins this. Across processes they do not: the
  process that paused again ends the segment at `close()`, at its last record, and the
  process that resumes next continues it in a new root. The fix belongs in the agent: write
  a record when a resume pauses again (the plan's `run_paused`).
- **A record stored but shown to no hook has no spans.** `Hooks.on_event` is at most once: a
  process that stops between storing a record and showing it to the hooks loses that
  delivery. A resume in the same process notices at the next record and goes on (see above),
  but it does not send the missed record's spans, and the money of that record is on no
  live segment. An export of the log has both. (An earlier hook that raises, or a cancel
  while a record is written, no longer keeps a record from the hooks: the agent was fixed.)
- **A crash loses the open segment span.** The resumed process opens a continued one.
- **A continued segment counts money from its first record.** When a call was in the air at
  that point, the fold had already counted its reservation, in the segment the crash lost. So
  a continued segment can show less than its calls cost, even a negative amount, and the
  live segments of such a run do not add up to `RunResult.cost_usd`. The export's segments
  do.
- **Letting go of a run in the middle of writing a pause splits that pause.** If every other
  run is in flight, the hook may let go of a run between two requests of one pause. Its
  pause is then two segments: one ends at the first request, and a continued one holds the
  rest. The hook lets go of complete pauses first, so this needs `max_runs` to be too low.
- **Tail sampling sees segments apart.** A tail-sampling collector decides about the spans
  that arrive within its wait. The segments of a run that paused for an hour arrive an hour
  apart, so they are decided apart. Head sampling on the trace id, as above, keeps or drops
  a run whole.
- **A call or a model request still in the air at the end of a log has no span.** The log
  does not say how it ends. A later record will.
- **A record without a time is placed, not timed.** `at` is optional in the log format, and
  the golden logs hold records without it. Such a record is placed at the latest time before
  it, and what it ends has no length and no duration point. One with no time before it (in
  a log with no time at all, say) is placed at 0, in 1970. A request without a time gives
  its call no start: the reply's span lasts `latency_ms`, and a failure's is an instant with
  no duration point. The agent always writes `at`.
- **The provider is guessed from the model string.** The log records only the string the
  agent was given. With a preset (`groq/...`) or `anthropic/...` (Claude through Anthropic's
  Messages API), the provider is the prefix and the model is the rest, as
  `providers.resolve` sends it; a test checks every prefix `resolve` knows. An agent given
  `provider=` or `base_url=` sends the string whole, and the log cannot show that. Set
  `provider_name=` for such agents: the model is then recorded as written. The example does.
- **A call that two models served shows their sum.** With Anthropic's server-side fallback,
  the provider reports each model's tokens, and the agent prices each part at its own
  model's price. The log keeps only the sum and the cost, so the `chat` span shows those and
  the model that answered. Showing each model's tokens needs them in the log: a change of the
  log's shape, with new golden logs (rule R3), which is not this module's to make.
- **The lock is held while span processors run.** A slow synchronous exporter (a
  `SimpleSpanProcessor` that sends over the network) makes threads take turns. Use a
  `BatchSpanProcessor`.
- **The conventions keep moving.** The names are those of semantic conventions 1.41.0,
  stated as the instrumentation scope's `schema_url`. The GenAI conventions are still in
  development and have moved to their own repository. Its first release, v0.1.0, renames
  some of these names (for example, `cache_creation` becomes `cache_write`) and reworks the
  client metrics. Following it means a new `SEMCONV_VERSION` and a mapping of the names.
- **No context from the caller.** The segments hang from the run context, never from a span
  that is current where `arun` is called. A run that should show up inside a web request's
  trace needs a span link, which is not built.

## Measurements

Python 3.14, macOS, the OpenTelemetry SDK 1.44 with an in-memory exporter
(`SimpleSpanProcessor`), and hand-made logs of model calls that each ask for one tool:

| What | Result |
|---|---|
| Export of the golden log (10 records, 7 spans) | about 0.16 ms |
| Export without content, per record | about 16 to 17 µs, the same at 200 and at 2,000 records |
| Export with content, per record | about 93 to 99 µs, the same at 200 and at 2,000 records |
| Live hook, each record given to `on_event`, metrics on | about 28 µs per record without content, 103 µs with content |
| A 1,000-turn run, exported with content | 0.20 s |
| A 100-turn run whose first tool returned 2,000,000 characters, exported with content | 0.018 s |

Content costs what fits in `max_content_chars`, not the length of the conversation or the
size of its largest message. An earlier version encoded the whole conversation at each
model call and took 3.8 s to export a 1,000-turn run with content on. The version first
reviewed still encoded the huge message at every later model call, to learn that it did not
fit: 0.115 s for the last row.

The changes for the fix round's logs (the fold's money, requests, failures) were measured
on 2026-12-25 with the same script against the version before them, side by side on one
machine (Python 3.14.6, SDK 1.46.2) that other test runs were loading. Both were slower
than in the table, by the same amount: without content 20.0 against 18.6 µs per record,
with content 95.5 against 95.8 µs, the live hook 42.3 against 40.3 µs without content, the
1,000-turn export 0.216 against 0.212 s, and the 2,000,000-character row 0.020 against
0.019 s. So the changes cost at most about 8% per record, within the noise of a loaded
machine. The table keeps the first, quieter measurement.
