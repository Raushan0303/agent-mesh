# 0004: How a run becomes an OpenTelemetry trace

- Status: proposed
- Date: 2026-12-24, revised 2026-12-25 after review

## Context

Layer 8 promises that every run can be read in any OpenTelemetry backend (Jaeger, Tempo,
Honeycomb, Datadog, and so on), named the way the GenAI semantic conventions name things.
The conventions give the span names (`invoke_agent`, `chat <model>`, `execute_tool <tool>`),
the `gen_ai.*` attributes, and two metrics (`gen_ai.client.token.usage` and
`gen_ai.client.operation.duration`).

Three facts about meshloop make this harder than wrapping a function in a span:

1. **A run can stop for hours.** It pauses for an approval (`needs_approval`) or for a
   person to say what a cut-off side effect did (`outcome_unknown`). Another process can
   resume it, after a restart or on another machine.
2. **A run is a log.** Its records are the truth, and they carry the times: `at` on each
   record, `latency_ms` on each reply, `duration_ms` on each tool result.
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
of 0 becomes 1. The run context is never sent: it is the remote, sampled parent of every
top-level span of the run. Every process and every export computes the same ids from the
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
resume until a pause or the finish. The `chat` and `execute_tool` spans of that stretch hang
under it. The pause and the resume are span events on the segment spans:
`meshloop.approval.requested`, `meshloop.approval.decided`, `meshloop.outcome.requested` and
`meshloop.outcome.reported`. All segments share the run's trace, through A.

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
- **Times come from the log.** A `chat` span ends at its record's `at` and lasts
  `latency_ms`. An `execute_tool` span ends at its record and lasts `duration_ms`. A segment
  runs from its first record to the latest time it holds. The clock is never read, so an
  export a year later gives the same trace. A proof test moves the clock by a year, for
  Python and for the SDK (which keeps its own reference to `time_ns`), to check this.
- **No span is open while a run waits for a person.** A pause ends its segment, so nothing
  sits in memory for hours, and a crash during the wait loses nothing. One case waits for
  the next record; see the next section.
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

### When records do not reach the hook, or reach it twice

The hook compares each record's position with the records it holds for the run:

- **The next one** is traced.
- **One it already holds, with the same event**, is a repeat, and it is ignored. This
  happens when one hook is given twice to an agent (`hooks=[h]` and `on_event=h.on_event`),
  or when a caller replays records. For a run it let go of, the hook keeps a note of the last
  record and of the run's nonce, so a late repeat is ignored too.
- **One it already holds, with another event**, means two runs with one id, or a rewritten
  log. The hook warns and traces that id no further in this process.
- **A later one** means the run went on without this hook. Another process drove it, an
  earlier hook raised (the agent then calls no later hook for that record), or the task was
  cancelled while a record was written (the agent keeps the record, but tells no hook). The
  hook ends the segment it holds at the time of the last record it saw, with the pause it
  was in and its usage so far. Then it reads the rest of the run from `journal=` in silence
  and goes on. Without a journal it warns and stops tracing the run.

The hook never sends spans for a record that did not reach it, since another process may
have sent them, and a duplicate span is worse than a missing one. So when every record
reached some hook, live and export agree exactly. A test drives one run from process A,
then B, then A again, with a pause A could not see complete. When a record reached no hook,
only that record's spans are missing, and its segment has two roots, the second marked
`meshloop.run.continued`. Tests cover an earlier hook that raises (with a journal and
without one), a cancelled write that landed, and a record delivered twice.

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
| `invoke_agent` or `invoke_agent <agent_name>` | INTERNAL | `gen_ai.operation.name`, `gen_ai.provider.name`, `gen_ai.request.model`, `gen_ai.agent.name`, `gen_ai.conversation.id` (the run id), usage totals, `meshloop.run.id`, `meshloop.run.segment`, `meshloop.run.stop_reason`, `meshloop.usage.cost_usd`, `error.type` for a failed run |
| `chat <model>` | CLIENT | `gen_ai.usage.input_tokens` (counted as in ADR 0001: cached tokens are included), `gen_ai.usage.output_tokens`, `gen_ai.usage.cache_read.input_tokens`, `gen_ai.usage.cache_creation.input_tokens`, `gen_ai.response.model`, `gen_ai.response.finish_reasons`, `meshloop.turn`, `meshloop.usage.cost_usd`, `meshloop.prompt.cache_safe` |
| `execute_tool <tool>` or `execute_tool` | INTERNAL | `gen_ai.tool.name`, `gen_ai.tool.call.id`, `gen_ai.tool.type`, `meshloop.tool.attempt`, `error.type` (`timeout`, `exception`, `denied`, `blocked`, `cut_off`...) |

A run that stops without doing its job (`error`, `max_turns`, `max_tokens`, `budget`,
`loop_detected`) has status ERROR on its last segment. A pause, an answer and a cancel by
the caller do not.

A tool's name enters a span name only when the log shows that the agent has the tool. Only
a tool the agent has is started, returns a result, times out, raises, refuses its
arguments, or is denied by a person (only a tool that needs approval is asked about). Three
cases are named just `execute_tool`: an unknown tool, a call a `before_tool` hook blocked,
and the agent's own record of a task that ended without a result. Hooks run before the
toolbox looks the name up, so an allow-list hook sees every name a model invents. Backends
index span names, and model output must not decide how many there are. The name always
stays in `gen_ai.tool.name`, cut to 256 characters.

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
`error.type` on failures. A point carries the operation, the provider, the models and
`error.type`, never a run or call id, so the number of series stays small. Both use the
bucket boundaries the conventions advise, which needs `opentelemetry-api` 1.30 or newer.
Only the live hook records metrics. A metric point takes the time at which it is recorded,
so an export would count old work as new. A call a person denied, or a hook blocked, never
ran: it gets a span but no duration.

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
  complete. Without one, every paused run stays until `max_runs` is reached. Past
  `max_runs`, the hook first lets go of a run whose pause is complete, then of one that
  waits for a person, and only then of a run in flight. That ends its segment early, so it
  warns, at the 1st, 2nd, 4th... time with a count, so a low setting cannot flood the log.
  The hook also keeps a short note (a position and an event) of up to `max_runs` runs it
  let go of, and of up to `max_runs` runs it does not trace. A note recognises repeats and
  makes the hook warn once per run, and it never pushes out a traced run.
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
  whose parent came from another service. A test checks this: 60 runs, each with all its
  segments or none.

## Limits

- **The run context is never sent.** Backends show the trace with its root span missing,
  and some print a warning about an unknown parent. This is the cost of one trace per run.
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
  a record when a resume pauses again.
- **A record that reached no hook has no spans.** An earlier hook that raises, or a cancel
  while a record is written, keeps a record from the hooks. This hook notices at the next
  record and goes on (see above), but it does not send the missed record's spans. The fix
  belongs in the agent: call the later hooks when one raises, then raise, and tell the hooks
  about a record that landed after a cancel.
- **A crash loses the open segment span.** The resumed process opens a continued one.
- **Letting go of a run in the middle of writing a pause splits that pause.** If every other
  run is in flight, the hook may let go of a run between two requests of one pause. Its
  pause is then two segments: one ends at the first request, and a continued one holds the
  rest. The hook lets go of complete pauses first, so this needs `max_runs` to be too low.
- **Tail sampling sees segments apart.** A tail-sampling collector decides about the spans
  that arrive within its wait. The segments of a run that paused for an hour arrive an hour
  apart, so they are decided apart. Head sampling on the trace id, as above, keeps or drops
  a run whole.
- **A model call that fails has no `chat` span.** Nothing was recorded for it. The segment
  ends in ERROR, and its description gives the error text when content is on.
- **A call still running at the end of a log has no span.** The log does not say how it
  ends. A later record will.
- **The provider is guessed from the model string.** The log records only the string the
  agent was given. With a preset (`groq/...`), the provider is the prefix and the model is
  the rest, as `providers.resolve` sends it. An agent given `provider=` or `base_url=` sends
  the string whole, and the log cannot show that. Set `provider_name=` for such agents: the
  model is then recorded as written. The example does.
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
