# 0004: How a run becomes an OpenTelemetry trace

- Status: proposed
- Date: 2026-12-24, revised 2026-12-25 after review, and again on 2026-12-25 for the logs
  the fix round writes (model requests and failures, outages, refusals, cancels, money);
  on 2026-12-26 the run context is sent as the run span, and the cost goes out under the
  names backends read (see "The run span and the backend cost keys"); later that day the run
  span is sent again after a kill, the backends' cost keys moved from the segments to the
  model calls, and the names got a version policy and tracing a measured cost; on 2026-12-27
  every span got an id from the log, so a takeover sends the structure again and an export
  repairs a trace, a child run links to its parent, and a hang in tracing no longer holds a run;
  later that day a takeover sends the structure of the child runs too, `export_with_children` and
  `resend_calls=True` repair a trace whole, and a tool's own cost is on its span; on 2026-12-29
  the spans of a run that has ended account for its whole cost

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
- The API cannot choose span ids. The SDK's id generator does, and it can be wrapped. Without
  the SDK, a trace id can only be chosen by giving the first span a parent context that has it.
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
the run, and since 2026-12-26 it is also sent, as the run span (see "The run span and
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
(Added 2026-12-27: `meshloop.outcome.verified`, when the tool's own check, not a person, said
what a cut-off call did. Added 2026-12-28: `meshloop.outcome.found`, when a person had been asked and
then the run that the call had started ended by itself: the call has its span already, as cut off.)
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
  resumes it, and its spans equal the export's, field for field and id for id. This holds
  whenever every record reached a hook. The section on missed records says what happens when one
  did not.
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
tell it from one that waits for a person. Otherwise the `run_paused` that the agent writes
last ends the segment, a moment later. Either way it ends at the time of the last request, so
its content and times are the same. Tests run both orders, for approvals and for outcomes.
A log from before `run_paused` has no such record: there the segment ends at the run's next
record that is not one more request, or at `finish()` or `close()`.

A resume that decides only some of the calls asks nothing new, so there `run_paused` itself is
the end of the segment, and the wait for the next answer is in no segment.

### Cut-off calls

A `tool_started` record with no `tool_finished` is an attempt that was cut off, by a crash
or by the timeout of a side effect. The log says when it began, not when it ended or
whether it ended. So it becomes a zero-length `execute_tool` span at the time it started,
with `error.type = "cut_off"` and `meshloop.tool.attempt`. The span is emitted when the log
proves the cut. That is a second `tool_started` for the call, an `outcome_requested`, a
reported outcome, a `run_finished` while the call is still open, or a result for a call
that never ran (`denied` or `blocked`), such as the blocked retry of a call a crash cut off.
A result that never ran claims no attempt number.

(Added 2026-12-30, owner to confirm.) A second `tool_started` is no such proof when the call waited for an
agent that the tool had asked. That attempt ended by itself: it gets a span from its start to the wait,
with `meshloop.tool.waited` and no error, and nothing stays reserved for it.

Read-only calls have no `tool_started`. (Added 2026-12-29, owner to confirm.) A paid one
(`max_cost_usd=`) has a `tool_reserved` for each attempt, which counts here in the same way. For any
other, the log can still say that it ran: money it reported, or the run it started. When the run
ends while such a call is open, most often because the budget is spent while an agent waits for
more, the call has a span like the ones above, at the time the log last told of it. When a raise
opens the run again, what the call does next is its next attempt, with a span and an id of its own:
one when it ends, or one at the next end of the run if it has spent more by then. A read that a
crash cut off before the log told anything of it has no span: nobody can tell it from one that never
began.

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

A cancel that cannot stop at once (a step is at work, or a side effect was cut off, so its outcome
is unknown) leaves a `cancel_requested` record. It is the event `meshloop.cancel.requested` on the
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
reports for it, and over a live run whose model call a crash cut off.

A `chat` span carries its reply's own cost as the log records it (`meshloop.usage.cost_usd`)
and its lost attempts. What the whole call cost the run, reservations included, goes out under
the backends' cost keys (see "The run span and the backend cost keys"). That is not a sum of
the module's own either: it is how far the fold's `cost_usd` moved over the call.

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
  at most once. The hook sends the segment it holds as far as it saw it. Then it reads the rest
  of the run from `journal=` and goes on, as a process that takes a run over does (next section).
  Without a journal it warns and stops tracing the run.

The agent shows every record to every hook: when one hook raises an exception, the agent
still calls the others, then raises it; and a record that lands while the task is cancelled
is shown before the cancellation goes on. So a record reaches this hook unless the process
stops between storing it and showing it, or an earlier hook raises a `BaseException` (a
crash, `KeyboardInterrupt`), which stops the agent at once.

The hook never sends a model or tool call for a record that did not reach it: another process
may have sent it, and a call carries its cost. So when a record reached no hook, only that call's
span is missing. Its segment is there and whole, since segments are sent again. Tests cover a
record stored and shown to no hook (with a journal and without one), an earlier hook that raises,
a write that lands during a cancel, a record delivered twice, and a run driven by process A, then
B, then A again.

**One hook per journal.** The hook knows a run by its id, and an id is unique only within
one journal. Two agents with journals of their own may both run "order-7". The hook sees
this when it can: a different record at a position it handled, a start with another nonce
than the one it traced, a journal whose log of the run is another run's, or a run that
appears under the id while the hook reads the journal for another. Then it warns and stops
tracing that id. Give each journal its own hook.

### A killed process, and a process that takes over

An exporter sends spans in batches, by default every 5 seconds. A process that is killed takes
with it the span it had open and every span still in the queue. The log shows neither. It does not
even show that the process was killed: one that paused cleanly and was killed a second later left
the same log as one that lived on. Before 2026-12-27 a kill could leave spans whose parent never
came, or no root, and an export could repair neither: its spans had other ids, so they came on top.
A probe that killed a process at every record of a run but its last, with three choices of what had been sent,
found orphans in 41 of 90 cases, no root in 1, and a doubled cost after an export in 87. Now it
finds none of the three.

Those 90 are kills at every record but the last. After `run_finished` nobody goes on with the run,
so nothing sends its structure again. Killed right there, with 14 choices of what had been sent, 7
traces had orphans and 1 had no span at all. An export of the log repaired all 14, and a test checks
that it does. So export the log of a run whose process was killed, also when the run had ended.

**Every span id comes from the log.** It is the first 8 bytes of the SHA-256 of the JSON array
`["meshloop/otel/span/v1", run_id, nonce, kind, ...key]`, written as the trace id's array is:

| Span | Kind | Key |
|---|---|---|
| a segment | `segment` | the `seq` of its first record |
| a model call | `chat` | the `seq` of its request (of its reply or failure, in a log with no requests) |
| a tool call | `tool` | the call id and the attempt: 1 for a tool whose starts are not logged, 0 for a call that never ran |

So a span sent by two processes, or by a process and an export, is one span with one id. A test
pins the recipe, and another checks that no two spans of any golden log share an id.

**The process that goes on with a run sends its structure again**: the run span and every segment
so far, with the ids, times and attributes the lost ones had. The segment that was cut off goes on
under its own id, and is sent when it ends, whole. Nothing is left without its parent, whatever was
lost. It sends *every* earlier segment, not only the last: two processes in a row may have been
killed, and nothing in the log says what either had sent.

**It does not send model and tool calls again.** They carry the cost. A backend that keeps one span
for each id would be fine, but one that keeps every copy would count money twice, and we cannot see
which kind it is. So a call that a kill lost is missing until someone exports the log. An export
sends every span, each under its own id. The hook logs this, with the line to run, when it takes a
run over.

**Unless you say that your backend keeps one span for each id**: `OpenTelemetryHooks(...,
resend_calls=True)`. Then a takeover sends the calls of the past as well, and the trace of a killed
run repairs itself as soon as the run goes on, with no export. A test kills a process of five runs at
every third record, with nothing sent, and the live trace then equals the export's, span for span.
The metrics count only the calls each process made. It is off by default, since we have seen no
backend do it (default taken 2026-12-27, owner to confirm).

**The runs its tools started are sent again too.** An agent used as a tool has a run of its own. When
it ended in the killed process, no record of it ever comes again, so no process takes it over, and
its trace kept its loose spans although the first run went on: in 150 runs with a child agent, random
kills and random losses, 71 had orphans in the child's trace. So the process that takes the first run
over also sends the run span and the ended segments of every run its log names, and of those that
these name in turn. The same probe now finds 8 runs with orphans, all of them killed after the first
run itself had ended. The rules:

- Each run is sent by the `OpenTelemetryHooks` of **its own agent**, with that hook's name for the
  agent, its journal and its choice about content. The hook of the first run never sends another
  agent's run under its own settings: that could record prompts that agent keeps out. An agent
  without such a hook, or whose hook has no `journal=`, stays untraced.
- **An agent that has changed since does not send its old runs.** The hook finds the agent through the
  tool's name, and checks that it has the configuration the child run started with, as a resume does.
  A tool may run another agent after a deploy, and a log cannot tell that from the same agent with a
  new prompt. So such a run is left out, with a warning that names `export_run`: its trace may keep
  loose spans until you send it (default taken 2026-12-27, owner to confirm).
- A hook sends only what it did not see in this process. A run that it saw end for good is not read
  again. One that it saw pause, lost in the middle, or saw end at a limit is read: another worker may
  have taken the answer or raised the limit, ended the run and been killed, while this process lived.
- The record of the first run that brings this up waits for all of it together at most the
  `timeout_s` of the first run's hook, whatever the other hooks have. What fails or takes too long
  costs a warning that names `export_with_children`, and later ones cost a hundredth of that.
- A run that a tool of your own started (`arun(parent=ctx)` without `Agent.as_tool`) has no agent the
  hook can find. Export its log.

**When to export.** Two moments, both already in a worker's code (`examples/worker.py`): for each run
that `recovery.scan` returns, since a scan goes on with what a dead process left, and for each run a
worker finds ended that nobody had reported, since its process died right after the end:

```python
for result in await scan(journal, agents):
    await export_with_children(agents, result.run_id)
```

`export_with_children(agents, run_id)` reads the logs, and sends the run and every run its agents
started, whole, each through its own agent's hook. Of `agents` (or the one agent you give it) it takes
the one with the configuration that the run's log names, as the scan did. With none it raises
`ConfigError` and sends nothing: a run of an agent that keeps its texts out must not go out through
one that records them. Two agents with the same model, prompt and tools cannot be told apart, here or
in a scan: give them the same tracing settings. When they trace differently, the export refuses. With `resend_calls=True` only the second moment
is left. For a backend that keeps every copy and a cost that must be right, do it the other way
round: give the agents no hook, and export each run once, when it has ended.

**An open segment that must be sent early says so.** When a hook closes in the middle of a segment
(`close()`, a run let go of, a record it missed), it sends the segment as it is, marked
`meshloop.run.in_progress = true`, with no stop reason. The whole one follows under the same id. An
export of a log that stops in the middle of a segment marks its last segment in the same way. This
is the one case where two copies of a span differ. A backend that keeps the first of them shows the
short one.

**The short copy should not come last.** A process can lose a run and live on: its lease ran out, or
its task was cancelled. Another one finishes the run and sends the whole segment, and the first still
holds the segment as it last saw it. If it sent that when its service stops, a backend that keeps the
last copy would show a finished run as unfinished. So before a hook lets go of a run (`close()`, or
past `max_runs`) it reads the run's log again. A segment that ended there is sent as it ended, equal
to the other process's copy, without that process's calls. The read gets half of `timeout_s` in
`close()`, and a hundredth of it when a run makes room for another. A test plays this for each way of
letting go.

Some cases are left, and `export_run` repairs each, because it sends the whole segment once more:

- `close()` cannot read a journal that works on an event loop (`PostgresJournal`, one of your own).
  `await hook.aclose()` can. Letting go past `max_runs` never reads such a journal.
- The journal does not answer in time (a warning says so), or the hook has no `journal=`.
- The other process finishes the run between that read and the moment the short copy arrives. With a
  `BatchSpanProcessor` that can take its whole delay, 5 seconds by default.

`meshloop.run.continued`, which marked the second half of a split segment, is gone: a
segment is never split now.

**A hook that is alive sends nothing twice.** It remembers up to 10,000 traces it has sent, and up
to which record. When it goes on with one of them, it sends only the segments that ended after that.

Copies cost little: a run span and a few segments for each process that takes a run over. A run
that paused 10 times, each time resumed by a new process, sends its first segment 10 times.

What backends do with two copies of one span is **not tested**: no live backend was contacted.
OTLP exporters retry, so any backend must expect a span to arrive twice.

Defaults taken 2026-12-27, owner to confirm: a takeover sends the run span and all earlier
segments, never the calls; a segment sent early is marked and sent again whole; a hook reads the log
before it lets go of a run; a run that waited once for tracing that hangs waits a hundredth as long
from then on.

### A run started by another run's tool call

Such a run has a trace of its own: it may outlive its parent, pause by itself and be resumed
elsewhere. Its run span has a **span link** to the span of the tool call that started it, and names
the run and the call (`meshloop.run.parent_id`, `meshloop.run.parent_call_id`). The other way
round, the call's span names the run it started (`meshloop.tool.child_run_id`), when the log
says which, and what that run has cost (`meshloop.usage.cost_usd`).

The link needs the parent's trace id, which needs the nonce in the parent's log. The hook knows it
when it traces the parent too, else it reads it from `journal=`. An export takes the parent's log:
`export_run(log, parent=parent_log)`. With neither there is no link, and the names stay. The link
goes to the call's first attempt, which is the one that starts the child. Once the parent has ended,
that attempt has a span whenever the parent's log names the child. `Agent.as_tool` sees to that; a
tool of your own that starts a run with `parent=ctx` does it with
`ctx.report_cost(cost, child_run_id=...)`.

Default taken 2026-12-27, owner to confirm: two traces and a link, not one shared trace.

### When a journal or an exporter hangs

`on_event` is called while the run waits. A journal read that never came back, or a synchronous
exporter whose server took the connection and never answered, used to stop the run for ever. Now
the hook does its work on a thread of its own, and a record waits for it at most `timeout_s`
(5 seconds by default). Then:

- When a **journal read** hangs, the hook warns and stops tracing that run. The journals of this
  package that keep logs in files or in memory are read on a daemon thread of the hook's own, which
  is left behind. Their `load` would not do: cancelled, it waits for its thread all the same (an
  append must not be left half done), and `asyncio.run`, so `agent.run` too, waits for every task
  that is left. A disk that hung for 9 seconds held `agent.run` for 9 seconds, whatever `timeout_s`
  said. With 4 such reads still stuck the hook starts no other, so a dead disk collects no threads.
- When a **span processor or exporter** hangs, the hook warns and skips every record, at once, until
  its thread is free again. The next record of each run finds the gap, and the hook goes on from
  `journal=`.
- An exporter behind a dead backend **gives up and hangs again**, on one span after another. A run
  waits `timeout_s` for the first hang, and a hundredth of it for each later one. (A run of 8 tool
  calls whose exporter took 0.4 s for each span, with `timeout_s=0.3`, waited 9 timeouts before, and
  1.1 now.) The next run has its own patience, since the backend may be back. The warnings come at
  the 1st, 2nd, 4th... time.
- `close()` waits as long, and warns. The thread is a daemon, so it does not keep a process alive.
  `provider.shutdown()` is the SDK's, with its own time limits.

Work in one thread takes one record at a time, as the lock did before. The event loop first waits
for it for up to 1 ms without going round, because being woken up later costs more than most
records do.

### What a span says

| Span | Kind | Attributes |
|---|---|---|
| `run` or `run <agent_name>` (the trace's root, zero-length) | INTERNAL | `gen_ai.operation.name`, `gen_ai.provider.name`, `gen_ai.request.model`, `gen_ai.agent.name`, `gen_ai.conversation.id` (the run id), `meshloop.run.id`, `langsmith.is_root`; for a run that another run's call started, `meshloop.run.parent_id` and `meshloop.run.parent_call_id` |
| `invoke_agent` or `invoke_agent <agent_name>` | INTERNAL | `gen_ai.operation.name`, `gen_ai.provider.name`, `gen_ai.request.model`, `gen_ai.agent.name`, `gen_ai.conversation.id` (the run id), usage totals (when every reply of the segment has counts), `meshloop.run.id`, `meshloop.run.segment`, `meshloop.run.stop_reason` (or `meshloop.run.in_progress`, when it was sent before it ended), `meshloop.usage.cost_usd` and `meshloop.usage.reserved_usd` (when the fold can tell them), `meshloop.model.lost_attempts` (when attempts were lost), `error.type` for a failed run, a refusal or a provider outage |
| `chat <model>` | CLIENT | `gen_ai.usage.input_tokens` (counted as in ADR 0001: cached tokens are included), `gen_ai.usage.output_tokens`, `gen_ai.usage.cache_read.input_tokens`, `gen_ai.usage.cache_creation.input_tokens` (only when the provider reported counts), `gen_ai.response.model`, `gen_ai.response.finish_reasons`, `meshloop.turn`, `meshloop.usage.cost_usd` (the reply's own cost), `gen_ai.usage.cost` and `operation.cost` (what the call cost the run, its reservations included, on every kind of `chat` span whose cost the log can tell), `meshloop.prompt.cache_safe` and `meshloop.prompt.break` (the first part of the request that changed: `system`, `tools`, `settings` or `history`), `meshloop.usage.by_model` (when more than one model served the call), `meshloop.model.lost_attempts` (when attempts were lost); for a call that failed, `error.type` (the HTTP status or `provider_error`), `meshloop.model.retryable` and `meshloop.model.lost_attempts` (always, 0 included: the failure's own count of attempts that may be billed); for a request cut off, `error.type = cut_off` and `meshloop.model.lost_attempts = 1` |
| `execute_tool <tool>` or `execute_tool` | INTERNAL | `gen_ai.tool.name`, `gen_ai.tool.call.id`, `gen_ai.tool.type`, `meshloop.tool.attempt`, `meshloop.tool.child_run_id` (when the call started a run), `meshloop.usage.cost_usd` (what the call spent, its reservation included), `meshloop.usage.reserved_usd` (the part of that which is reserved), `meshloop.tool.cost_unknown` (it spent an amount it could not name), `meshloop.tool.late_cost` (the span holds only what the call spent after its last one), `meshloop.tool.waited` (the attempt ended because an agent it had asked was not over; the call went on with another attempt), `meshloop.tool.verdict` (what the tool's check said) and, with content, `meshloop.tool.verdict_note`, `meshloop.tool.partly_done` (it failed after it had changed something), `meshloop.tool.repeats` (it was not run: the id of the earlier call it repeats), `error.type` (`timeout`, `exception`, `denied`, `blocked`, `cut_off`...) |

The event `meshloop.approval.decided` carries `meshloop.approval.approved`, and, when the log has
them, `meshloop.approval.retry` (the person said no and asked for a changed call),
`meshloop.approval.by` and `meshloop.approval.note`. The last two only with `capture_content=True`:
a name is personal data, and a note is free text (default taken 2026-12-27, owner to confirm).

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

Prompts, replies, tool arguments and results, error texts, and who decided on a call and what they
wrote are recorded only with `capture_content=True`, because they may hold personal data. Error
texts count as content, since they can quote an input. Messages go into
`gen_ai.system_instructions`, `gen_ai.input.messages` and `gen_ai.output.messages`, as JSON in the
GenAI message shapes. Tool calls go into `gen_ai.tool.call.arguments` and `gen_ai.tool.call.result`,
as the exact text the model wrote or the tool returned. Each attribute holds at most
`max_content_chars` characters (default 8192, at least 128).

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
- **The process that sees the run begin sends it, and so does each process that takes the run
  over** (see "A killed process, and a process that takes over"). An export of a log sends exactly
  one. All the copies are one span: the same trace id, span id, time, name and attributes, since all
  of them come from the log (and from the settings, so give every process the same ones).
  Until 2026-12-27 a resume after a clean pause did not send it, to spare most runs a copy. A
  process killed in the first seconds after such a pause then left a trace with no root.
- **How it gets the run context's ids.** The OpenTelemetry API cannot start a span with ids
  of the caller's choosing. The SDK's tracer draws a root span's ids from its
  `id_generator`, so meshloop wraps the generator of its own tracer (scope `meshloop`) once,
  in `_PlantedIds`: the thread that starts a span plants its ids for that one call, and every
  other call, on any thread, gets the generator's own ids. The run span starts under an empty
  context, never under the caller's current span. A tracer that is not the SDK's has no
  generator to wrap, and one that ignores its generator gives other ids: then no run span is
  sent, rather than a root in a trace of its own, the segments hang from the run context as
  before, and the other spans have ids of chance, so an export cannot repair them.

The cost goes out again under the names backends read money from: `gen_ai.usage.cost`
(Langfuse) and `operation.cost` (Logfire), on the **`chat` spans only**. They were on the
segments only until later on 2026-12-26. Langfuse documents a cost on generations (its name for
model calls) only, and works out a generation's cost from its tokens when none is sent, so it
would probably have shown an estimate of its own. The conventions have no name for money: a test
checks that neither key is in OpenTelemetry's semantic-conventions package.

- Each `chat` span carries **what its call cost the run**: its reply's cost, plus the
  reservation of each attempt that got no reply. So a failed call and a cut-off request have a
  cost too: 0 for a failure that surely was not billed, else their reservations. The sum over
  the generations is therefore all that the run's model calls cost, not just the replies' part of it.
- The **segments carry neither key**. A backend that sums a key over all the spans of a trace,
  whatever their kind, gets the same amount, and counts no call twice. What a segment
  cost stays under `meshloop.usage.cost_usd`, which no backend adds up by itself.
- What **tools** report that they spent (added 2026-12-27, owner to confirm) is on the span of the
  tool call as `meshloop.usage.cost_usd`, in the segment's, and in `RunResult.cost_usd`, and on no
  span under the backends' keys. **So for such a run a backend shows what its model calls cost, not
  the run's cost**: a tool that spent $2.00 in a run of $2.204 leaves the keys at $0.204. Once a run
  has ended, the keys and the tool spans' own amounts together are its cost, in an export of its log
  (corrected 2026-12-29: a call that was open at the end, a reservation and a late report were
  missing). An agent run as a tool has a trace of its own, whose keys hold its calls: on the parent's
  tool span they would count twice.
- Each tool span holds what its call spent since the call's last span, as the fold counts it: an
  attempt that was cut off has its own part, and a run that two copies of a call share is on one of
  them. What a call spends after that has a zero-length span at the time of the record, marked
  `meshloop.tool.late_cost`: a thread that goes on after its timeout, or a call that was asked about
  as cut off. It is no attempt of the call.
- What stays reserved for a paid call whose end nobody saw (`max_cost_usd=`) is in
  `meshloop.usage.cost_usd` of its span, and `meshloop.usage.reserved_usd` says how much of it that
  is, as on a segment. When a report comes in later, it takes the place of that much of the
  reservation, so the late span has the same amount below zero as reserved, and only what the report
  adds to the cost as cost.
- A tool that could not say how much it spent has `meshloop.tool.cost_unknown = true`; one that
  reported nothing, and holds nothing, has none of the three.
- A call whose cost the log cannot tell (a reply with no price, or a lost attempt with no
  reservation) has neither key: absent means unknown, and 0 would mean free. A backend may then
  show its own estimate for that call.
- While a run is open, a request in the air and a tool call without a result have no span yet, so an
  export of such a log sums to less than `RunResult.cost_usd`. After a kill, the live
  spans the process had not sent are missing, with their cost; an export has them all.

Tests check the sum over every golden log, over logs of random records and runs of agents whose
processes die at random, at each end of each run (`tests/sdk/test_otel_costs.py`), and over every conformance run whose cost is known,
live and exported. The conformance check gives a price to every case that does not set a budget
itself, so that is every case but the one whose story is a cost nobody knows; there, the calls
whose cost the log cannot tell must carry no key. Its totals line says how many runs were summed
and how many of those cost more than 0. No live backend was contacted: which keys Langfuse,
Logfire and LangSmith read is what their documentation says, not what was seen in them.

Defaults taken 2026-12-26, owner to confirm: the run span is zero-length and named for the run
(`run`, or `run <agent_name>`); the cost keys are `gen_ai.usage.cost` and `operation.cost`, always
sent, on `chat` spans only.

### Is a trace complete?

`tests/conformance/test_trace_completeness.py` plays every case of the conformance suite, on
every journal, with the live hook watching. From the log's records alone it lists each model
call, each tool call and cut-off attempt, each question to a person, and each pause and stop.
Each must be in the live trace and in the export exactly once, at its record's time, under one
root, with nothing else beside it. Each model call must also carry the cost the log gives it, or
none when the log cannot tell. The run prints the totals, and PROOFS.md says how many
conformance runs passed.

### The names and their versions

The names are an interface: dashboards, alerts and saved queries use them. The policy (default
taken 2026-12-26, owner to confirm):

- **One version of the conventions at a time.** `gen_ai.*` and `error.type` are the names of
  semantic conventions 1.41.0 (`SEMCONV_VERSION`). Every span says so: the instrumentation
  scope's `schema_url` is `SCHEMA_URL`. No setting and no environment variable changes it, so two
  processes of one meshloop version never name one run's spans differently.
- **Moving to another version is a release of its own.** It changes `SEMCONV_VERSION`, comes in
  a minor release (0.x to 0.x+1), never in a patch, and its CHANGELOG entry lists every old
  name with its new one. A run in progress during that deploy has spans of both versions, each
  saying which. We follow the conventions only when they mark the GenAI names stable, or when a
  backend we support stops reading the ones we send, not at each of their releases.
- **`meshloop.*` names are ours.** Adding one is an ordinary change. Renaming or dropping one
  takes two minor releases: the first sends the old and the new name together and says so in the
  CHANGELOG, the second drops the old one. A name never changes its meaning or its unit: a new
  meaning gets a new name.
- **The backends' keys** (`gen_ai.usage.cost`, `operation.cost`, `langsmith.is_root`) are in no
  standard. They follow what each backend documents, and a change to one is a CHANGELOG entry.
  If the conventions get a name for cost, it is added next to them.
- **The id recipes never change** within their version strings (`meshloop/otel/trace/v1` and
  `meshloop/otel/span/v1`).

Before the first release (0.1.0) nothing is promised yet, so names may still change with a
CHANGELOG entry alone, as the cost keys did, and as `meshloop.run.continued` was dropped on
2026-12-27. Tests hold the list: a name added, renamed or
dropped anywhere in the module's source, or another `SCHEMA_URL`, fails until it is placed; the
spans of every golden log carry only listed names; and every `gen_ai.*` name but the
cost key must be in OpenTelemetry's own package.

## Decision (owner)

> _Open. To be written by the project owner._

## Consequences

- `OpenTelemetryHooks(tracer_provider=, meter_provider=, journal=, capture_content=,
  max_content_chars=, agent_name=, provider_name=, max_runs=, timeout_s=, resend_calls=)`,
  `export_run(records, parent=, ...)` and `await export_with_children(agents, run_id)` live in
  `meshloop.otel`, which imports without OpenTelemetry.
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
  That sends its segment before it ended, so it warns, at the 1st, 2nd, 4th... time with a
  count, so a low setting cannot flood the log. The hook also keeps a short note (a position and an
  event) of up to `max_runs` runs it let go of, and of up to `max_runs` runs it does not
  trace. A note recognises repeats and makes the hook warn once per run, and it never
  pushes out a traced run.
- One hook can serve many agents and threads, as long as they share one journal (see "One
  hook per journal"). It handles one record at a time, on its own thread. A test drives 8 threads
  through a hook with `max_runs=2` and a span processor that gives up the GIL inside every span:
  no record fails, and every run's model and tool spans equal its export's.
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

- **A run span and fixed ids need the SDK's tracer.** Without a tracer whose ids can be chosen (see
  "The run span and the backend cost keys") no run span is sent, and the trace has no root, as
  before 2026-12-26. A run that began without a hook and paused before one was added gets its run
  span from the first hook that sees it.
- **A kill loses model and tool calls until the log is exported**, or until the run goes on under
  `resend_calls=True`. Until then the live trace has its whole structure and less than the run's cost
  in its calls. Nothing exports it by itself: see "When to export". A backend that keeps every copy
  of a span will then count the calls it already had twice.
- **A run that nobody goes on with stays as the kill left it**, until its log is exported: one whose
  process died right after its end, and an agent's run whose first run nobody goes on with.
- **A child run in another journal than its parent's** is linked by an export or a takeover, and live
  only when one hook traces both: its own hook cannot read the parent's log.
- **The trace ids are not random.** They are hashes, spread evenly, so ratio sampling works.
  But they do not carry the W3C "random" flag. They also do not suit backends that need
  time-based ids, such as AWS X-Ray's own format. Anyone who has the log can compute a
  run's trace id. That is the point, and trace ids are not secrets.
- **Older logs show some pauses badly.** This is about logs from before `run_paused`. When a
  later call of the turn could still be asked about, the segment is only known to have ended at
  the resume, so it is sent then, or at `close()`, with the right times. And a resume that decided
  only some calls left no record that it paused again: its segment covers the wait too. The span is
  the same live and exported, whichever processes drove the run, and tests pin this. The agent now
  ends every pause with `run_paused`, so logs written from now on have neither (O-5).
- **A model or tool call whose record was stored but shown to no hook has no live span.**
  `Hooks.on_event` is at most once: a process that stops between storing a record and showing it
  to the hooks loses that delivery. An export of the log has the span.
- **Metrics are not repaired.** A duration or token point that a killed process had not sent is lost.
  Each process records the duration of the part of a segment that it did itself, so a segment that
  two processes shared is two points.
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
- **A backend sees the sum of a call that two models served.** With Anthropic's server-side
  fallback, the `chat` span has the summed tokens, the cost and the model that answered, which is what
  backends read. What each model used and cost is on it as JSON, `meshloop.usage.by_model`, for a
  person to read (since 2026-12-27; a log from before has only the sum).
- **One thread sends for all runs of a hook.** A slow synchronous exporter (a `SimpleSpanProcessor`
  that sends over the network) makes runs take turns, and past `timeout_s` the hook skips records.
  Use a `BatchSpanProcessor`.
- **The conventions keep moving.** The names are those of semantic conventions 1.41.0,
  stated as the instrumentation scope's `schema_url`. The GenAI conventions are still in
  development and have moved to their own repository. Its first release, v0.1.0, renames
  some of these names (for example, `cache_creation` becomes `cache_write`) and reworks the
  client metrics. "The names and their versions" says when meshloop follows.
- **No context from the caller.** The segments hang from the run context, never from a span
  that is current where `arun` is called. A run that should show up inside a web request's
  trace needs a span link, which is not built, and a `traceparent` the caller sends is not read.
  The other way round needs nothing from meshloop: put the run's trace id on the request's own span
  (see "Not recorded, on purpose").

- **A journal of your own can still hold `agent.run`.** The hook can only cancel its `load`. One that
  goes on when cancelled, or that reads with `asyncio.to_thread`, whose threads `asyncio.run` waits
  for, keeps `agent.run` and `asyncio.run` from returning until it is done, though the run has its
  result (`arun` returned) after one timeout. One that blocks the event loop holds the run itself.

## Not recorded, on purpose

Declared 2026-12-27 (default taken, owner to confirm). A trace holds what the log holds, or live and
export would differ. These are not in the log:

- **The time to the first token.** A reply is one record, written when it is whole. `on_delta` sees
  the first piece, so an application that streams can measure it there.
- **The provider's id for a reply** (`gen_ai.response.id`). It helps when a provider's support asks
  which call failed. It needs a new optional field in `ModelResponse`, every provider and
  `model_responded`; the trace would then carry it. Nobody has asked for it yet.
- **The caller's trace** (`traceparent`), as said above. To find a run from the request that started
  it, write its ids on the request's span, where a click or a search finds the run's trace:

  ```python
  started = result.events[0]
  span = opentelemetry.trace.get_current_span()
  span.set_attribute("meshloop.run.id", result.run_id)
  span.set_attribute("meshloop.trace_id", run_trace_id(started.run_id, started.nonce))
  ```

- Fields of the log that say nothing to someone who reads a trace (random ids, hashes, settings, the
  stored text of a long result). `UNTRACED` in `tests/sdk/test_otel.py` lists each with its reason,
  and a field somebody adds to an event fails a test until it is on that list or on the one next to
  it, `TRACED`. The lists go by event and field: the same name in another event does not hide it.

## Check it once in a real backend

No trace of meshloop has been seen in a real backend. What is tested: three kinds of run (normal,
paused, killed) send real OTLP requests, protobuf over HTTP, to a receiver on the same machine, which
decodes them with OpenTelemetry's own classes and checks the ids, the tree, the times, the statuses,
the link and the cost (`tests/sdk/test_otel_otlp.py`). What that cannot show is what a product does
with two copies of one span, and how it draws a link. To look, once for each backend you support:

1. Start one that takes OTLP over HTTP. A local one: `docker run --rm -p 16686:16686 -p 4318:4318
   jaegertracing/jaeger:latest`, whose page is `http://localhost:16686`.
2. In a checkout, with an empty folder for the runs:
   `pip install -e ".[otel]" --group otel-test`, then
   `export OTEL_EXPORTER_OTLP_ENDPOINT=http://localhost:4318`. A hosted backend also needs
   `OTEL_EXPORTER_OTLP_HEADERS` with its key, set in your shell and never in a file of the repo.
3. `python examples/otel_backend_check.py runs`. It needs no model key. It plays a normal run, a run
   that pauses and goes on in another process, and a run whose process is killed with SIGKILL and
   goes on in another. It prints each trace id, how many spans the trace should have, how many are
   sent twice, and what the run cost.
4. Open each trace by its id. Expect one root named `run check`, no span marked as having a missing
   parent, and the number of spans printed. More spans than that means the backend keeps copies.
   In the killed run some calls are missing: the script says how many.
5. `python examples/otel_backend_check.py runs --export` sends the stored logs. Open the three traces
   again. Expect the full number of spans, and in a backend that shows cost, the cost printed.
   A backend that shows more than that keeps copies: write it here, by name and version.

## Measurements

### What tracing costs a run

`python benchmarks/otel_overhead.py --turns 20 --rounds 300` plays the same scripted run
with and without the live hook, 300 times each, in alternation. One run is 20 model calls
that each ask for a tool, and an answer: 64 records, 43 spans. The
model answers at once and the log is in memory, so what is left is meshloop's own work. The
hook sends to a `BatchSpanProcessor` whose exporter drops the spans; encoding and sending them
is the exporter's cost, and not in the numbers. Each cell is a median, with the 10th to the 90th
percentile in brackets, and "added" compares runs of the same round.

| Arm | Run, wall ms | Added, wall ms | Added, CPU ms | Added per record, wall µs |
|---|---|---|---|---|
| off | 9.403 (8.908 to 10.419) | - | - | - |
| off again | 9.415 (8.877 to 10.617) | -0.006 (-0.754 to 0.871) | 0.007 (-0.641 to 0.731) | -0.1 |
| live | 13.566 (12.778 to 15.244) | 4.133 (3.200 to 5.367) | 4.201 (3.512 to 5.316) | 64.6 |
| live, content | 15.197 (14.395 to 17.335) | 5.740 (4.972 to 7.403) | 5.907 (5.165 to 7.409) | 89.7 |

"off again" is a second arm with no hook: its spread is the noise of the machine, so a
difference that small means nothing. The machine: Darwin arm64, 12 CPUs, Python 3.14.6, the
OpenTelemetry SDK 1.46.2, shared with other work (load averages 4.7, 9.7, 17.3). Every number
is in `benchmarks/results/otel-overhead-20turns.json`, and a test holds this table to it. So
the hook adds a few milliseconds to a run of 21 model calls. A real model call takes far
longer than that. The version before 2026-12-27, which made its spans on the event loop's own thread,
added 2.8 ms and not 4.1, measured with the same script on the same machine a minute later (150
rounds). The rest is the price of the hand-over to the hook's thread, and of an id for each span.

### The fold and the export

Python 3.14, macOS, the OpenTelemetry SDK 1.44 with an in-memory exporter
(`SimpleSpanProcessor`), and hand-made logs of model calls that each ask for one tool. These
come from a script that was not kept in the repository, so read them as orders of magnitude:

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
