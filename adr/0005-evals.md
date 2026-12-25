# 0005: Evals: resumable trials, budgets and baselines

- Status: proposed
- Date: 2026-12-24

## Context

A team that changes an agent's prompt, model or tools needs to know whether the change made
it better or worse. CI should fail when it got worse. Three things make this harder for
agents than for ordinary code:

1. **Runs cost money and time.** A suite of 50 cases with 5 trials each is 250 runs. If the
   process dies at run 200, starting over pays for 199 runs a second time.
2. **Runs vary.** One trial per case measures luck. Two questions need several trials:
   can the agent do it at all (pass@k), and does it do it every time (pass^k).
3. **Passing is more than the final answer.** A run can give the right answer and still
   send an email before anyone approved it. Some checks read the outside world after the
   run, some read the run's log, some count its cost, and some need a model to judge
   quality.

The SDK already has the parts this needs. Every run is an append-only log. A finished run
replays from its log with no model call. A run that was cut off continues from its log, and
only a call that was in flight is sent again. Journals sync each event to disk and hold a
lease per run. Every model call records its cost. An agent's fingerprint covers its model,
system prompt, tools and tool rules. So the eval harness should not add a second way to
store things. It should be a thin layer that names runs well and reads their logs.

The decisions below are expensive to change later. Run ids, trial records and grading keys
end up in stores and in saved baselines.

## Options and recommendations

### 1. How a trial is named and stored

| Option | Cost |
|---|---|
| A. A cache of model replies, keyed by a hash of the request | Trials collapse. Trial 2 sends the same first request as trial 1 and gets trial 1's reply, so pass^k measures nothing. A changed agent can also be served old replies whenever a request happens to match. |
| B. Run ids built from the suite, the case and the trial, in the SDK's own journal, plus one record per trial | A store holds one version of a suite. A changed agent needs a new store. |
| C. Store nothing and run everything each time | A crash, a cancel or a spent budget pays for everything again. |

**Recommendation: B.** Run ids are `eval/<suite>/<case>/<trial>`, with `/restart-<n>` added
for a restart. A judge's run is `<trial run id>/judge/<key>`, with `/retry-<n>` added for a
retry. Resuming is then a lookup. Nothing new is needed, because the SDK already promises
what happens to a run id that has a log.

The trial record (`TrialRecord`) is still needed, for two reasons. A `final_state` check
reads a world, such as a fake inbox, that is gone when the process ends, so its verdict
must be kept. And a run in the store must say what it measured, even one that was cut off:
a log alone cannot tell which case settings or agent settings it ran under. So the record
holds the trial's identity (`case_key`, `agent_key`), the attempt it is on, the attempts
that ended without a result, and the current attempt's result. It is written before the
trial's first run, again when the trial moves to a new attempt, and when an attempt ends.
A record is one JSON file, written to a temporary file, synced, and renamed over the old
one. A crash leaves the old file or the new one, never half of either.

What a store holds is checked before any model call, for every trial, whether it finished
or was cut off:

- The case's input and settings (`case_key`), against the record, and the input against
  the run's log. If they changed, the eval raises `ReplayError`, because the old trials
  measured another task.
- The agent (`agent_key`), against the record, and its fingerprint against the log. The
  SDK's fingerprint covers what a run must be continued with (model, system prompt, tool
  schemas and rules). The agent key adds every setting that changes what a run does: the
  temperature, the output and turn limits, the loop limit, the agent's own budget, whether
  it has an approve function, its prices, and each tool's timeout and output limit. If it
  changed, the eval raises `ReplayError`. To get the agent, the factory is called with
  `setup.world` None: no world is made to check a store.
- The graders (`grading_key`, a digest of every grader's spec, plus one key per grader). If
  they changed, the stored runs are graded again. Reading a finished run back is free, so
  this costs nothing unless a judge has to give a new verdict.

### 2. A world that died with the process

Suppose a trial's tools change an in-memory world (a fake inbox), and the process dies
after one of those changes.

| Option | Cost |
|---|---|
| A. Continue from the log, with a fresh world | The rest of the run acts on a world that never saw the first part. The grade then describes a state that no run produced. |
| B. Ask the user to save and restore the world | More API. Most fake worlds cannot be saved. |
| C. Start that trial over, with a fresh world, as `restart-<n>` | That trial pays again. |

**Recommendation: C.** It applies only when the suite has a world (`Suite(world=...)`) and
the log shows a call that reached a tool: a `tool_started` event, or a tool result that is
not a denial, a block, an unknown tool or bad arguments. Only side effects write
`tool_started`, but a tool wrongly marked read-only (the mistake `approved_before` exists to
catch) changes the world too. Without a world, everything that matters is in the log, so the
run continues and no side effect happens twice. The result of a restarted trial counts the
cost of every attempt.

A restart is not needed when nothing would read the lost world. Each grader says whether it
reads the world (`Grader.reads_world`: `final_state` and `@grader` functions do, the other
built-in graders do not), and each has a key of its own. When the run finished and its
stored result holds a verdict, given under the same key, from every grader that reads the
world, those verdicts are kept and only the other graders grade the run again: a judge that
was down, or a grader that changed. A world is made only for an attempt that runs, right
before it runs, under the concurrency limit. A trial read back from the store gets none.

### 3. The suite's budget

| Option | Cost |
|---|---|
| A. Check the budget between trials | The overrun can be a whole trial for each trial running at once. |
| B. Cancel running trials when the budget is spent | The call in flight is paid for and its reply is lost, so a resume buys it again. A tool that is cancelled halfway can leave the world half changed. |
| C. The suite's journal checks the budget after it stores each event | A run stops only between steps. |

**Recommendation: C.** Every run of the suite, the judges' included, writes through the
journal of its trial, which shares one spend counter with the others. That journal stores
the event first and then checks the budget. When the budget is spent, a new run does not
start, and a run stops right after the reply that spent it, before the tools that reply
asked for. The log stays open, as if the process had died at that point. That is the case
resume already handles, so a later invocation with a bigger budget continues the run.

A world trial is the exception once its run has reached a tool. Stopping it then would lose
its world, and the next invocation would restart the trial and pay for all of it again
(section 2). So it runs to its end, graders included. Before its first tool, a world trial
stops like any other: its world is still as the factory made it.

The money spent by earlier invocations is read from the store first, so the budget covers
the suite across invocations. Calls that are already in flight finish. Without a world, the
suite can therefore overrun its budget by at most one model call for each trial running at
the time (a trial's model calls happen one after another). With a world, the overrun is at
most the rest of each trial running at the time. If a call's cost is unknown while a budget
is set, the eval stops with `ConfigError`, because the budget could no longer be enforced.

### 4. Which outcomes are stored

A trial ends in one of four outcomes:

- `passed`: every grader passed. Stored.
- `failed`: some grader failed. Stored.
- `timeout`: the run did not finish within `timeout_s`. This counts as a failure. It is
  stored. A run's time is counted across invocations: a run continued from its log gets
  only the time its log has not used (its model calls, plus the slowest tool call of each
  turn), so a crash in between does not change the verdict. A later invocation with a
  longer `timeout_s` continues the run; one with the same or a shorter limit reads the
  timeout back, even when the graders changed, since a timeout has no grades.
- `error`: the trial could not be judged. User code raised, a grader could not decide, a
  judge gave no verdict, a model call failed for good, or a side effect's outcome is
  unknown. An error is never a pass and is in no pass rate. It is kept in the trial's
  record as a note, and **never reused** as a result: that would freeze an outage into the
  results. The next invocation tries again.

Some endings say nothing about the agent: a model call that failed for good (the provider
gave up after its own retries); a pause because a side effect was cut off (by the tool's
timeout, a crash or a cancel) and nobody knows whether it took effect; and an error after
the trial's world was lost, which can only be judged again by running the trial again. Such
an attempt is inconclusive, and the trial starts over as `restart-<n>` on the next
invocation. A paused trial starts over only when the suite has a world, since a fresh world
is what makes running the side effect again safe. Without one, the trial stays an error
until a person decides, as the SDK does for any run.

Retries need limits, so that a provider or a grader that keeps failing is not paid forever.
A judgment is asked at most 3 times per run (`JUDGE_ATTEMPTS`), counted from the logs. At
most 3 attempts of one trial may be inconclusive (`RUN_ATTEMPTS`), counted in the trial's
record and its logs, so the count survives crashes. After that the trial stays an error on
that store, read back for free. A crash or a cancel does not count: the trial was not the
problem. An empty reply, or one the provider's filter blocked, is the model's doing: that
run is graded like any other.

A `MeshloopError` ends the whole eval. That means misuse, a damaged store, or a store that
holds another version of the suite. Anything that is not an `Exception` (a crash) also ends
it. When several trials raise at once, the first crash, else the first `MeshloopError`, is
raised, with the others in its notes, so `except ConfigError` works as documented. Any
other exception from user code is one trial's error, a `CancelledError` it raised itself
included.

### 5. Graders

A grader is a function of the `RunResult` and the run's log, plus the world when there is
one. The built-in graders are:

- On the final answer: `exact`, `contains`, `regex` and `json_schema`.
- On the log: `approved_before` (no `send_email` ran before an approval), `max_calls`,
  `called` and `not_called`, `max_cost`, and `stopped_with`.
- On the outside world: `final_state`.
- Your own: `@grader` (a function), and `judge`.

For JSON Schema there were three options. Writing our own validator means owning a large
spec. Accepting only pydantic models leaves out teams that already have schemas.
**Recommendation: `jsonschema` as an optional extra (`meshloop[evals]`), and pydantic models
too.** The core dependencies stay httpx and pydantic. The extra is imported only when a
dict schema is used, and a missing or too-old copy is a `ConfigError` that says what to
install. Two settings keep a verdict the same on every machine:

- `$ref` resolves against an empty registry. Since 4.18, jsonschema's default fetches a
  remote `$ref` over the network, and then a grade would depend on someone else's server.
- `format` is not asserted. Which formats jsonschema checks depends on which optional
  packages happen to be installed.

A pydantic model is validated strictly: the string `"7"` is not an int.

A grader's identity is its spec. A function or a pydantic model is recorded by its
qualified name only. Python offers no stable hash of a function's body. Pydantic's JSON
schema output also differs between pydantic versions, and a pydantic upgrade must not
re-grade a whole store. So a function or model whose meaning changes needs a new name. A
lambda, a `functools.partial` or a callable object has no name of its own to change, so
`final_state` and `grader` refuse one without `name=`.

### 6. The LLM judge

There were two options: call the judge model outside the SDK, or make each judgment a
meshloop run. **Recommendation: a run.** Then a verdict is journaled, read back on resume,
costed and covered by the budget, with no extra code. The judge's key is a digest of
everything that shapes the call: the prompt template version, the model, the system
prompt, whether the transcript is shown, the temperature and the output limit. A changed
rubric therefore gets a new verdict, never an old one given under other terms. The run id
holds the key alone, not the judge's name or pass score: renaming a judge (a second judge
in a case needs a name of its own) or making it stricter grades from the stored verdict,
and two judges of one case that make the same call share one verdict, counted once.

Other choices:

- The model must be named; there is no default. The temperature is 0 unless set.
  `Grade.model` records which model actually answered, as the provider reported it.
- The reply must be one JSON object, `{"reason": ..., "score": ...}`. One code fence
  around it is allowed. The score is divided by `max_score`. A reply that is not a verdict
  is an error, never a pass.
- The task, the answer and, if asked, the transcript reach the judge as one JSON object,
  with an instruction to treat it as data.

### 7. Statistics and the CI gate

- pass@k uses the unbiased estimator `1 - C(n-c, k) / C(n, k)` (Chen et al., 2021). pass^k
  uses `C(c, k) / C(n, k)` (Yao et al., 2024, τ-bench). `n` counts the judged trials
  (passed, failed, timed out): errors are counted apart and are in no rate. The suite's
  values are means over its cases. A proof test checks both formulas against counting
  every way to pick k trials.
- A comparison with a baseline uses only cases that both reports have with the same
  `case_key` and `grading_key`, because a changed case measures something else. It reports
  the mean change and its paired standard error (Miller, 2024, "Adding Error Bars to
  Evals"). It fails when the pass rate drops by more than `max_drop`.
- The gate is a fixed threshold, not a significance test. With a few dozen cases a test
  rarely fires, and a threshold is predictable. The standard error is printed so a person
  can judge the noise.
- A gate that cannot measure fails, with the reason: a baseline from another suite,
  unfinished trials in either report, errors in either report, or no case to compare.
  Each of these would otherwise pass without measuring anything, or fail for a reason
  that is not the agent: a baseline saved during an outage would hide a regression, and
  an outage now is no regression.
- Reports are JSON, with a version field, for machines, and a compact table for people.
  Every number in a report is finite and in range, and its counts add up: a NaN pass rate
  would pass every gate, since no comparison with NaN is true. A report is read through a
  symbolic link and saved with the usual permissions, as CI hands it around.
  `python -m meshloop.evals compare REPORT BASELINE --max-drop 0.05` exits 0 when the gate
  passes, 1 on a regression, and 2 when a report cannot be read.

## Decision (owner)

> (to be filled in by the owner)

## Consequences

- One store holds one version of a suite and one agent configuration. Changing the agent
  means a new store or a new suite name. The eval says so; it never mixes the two.
- The agent factory is called for every trial while the store is checked, with
  `setup.world` None, and again right before a trial runs, with its world. Both calls must
  make the same agent (the eval checks), so the factory builds the agent from the case and
  the trial and only binds its tools to the world. It must be cheap: build objects, do no
  work. An Agent setting the factory gets wrong for any case is a `ConfigError` before any
  model call. The world factory and agent factory calls are bounded by `timeout_s`, like
  runs and graders.
- Each trial gets a fresh agent and, with a world, a fresh world, so trials cannot see each
  other. Concurrency is a semaphore over trials, and the report keeps case and trial order.
- A second eval of the same suite on the same store is refused with `RunBusyError`. The
  lock is a journal lease, which the operating system releases even after `kill -9`.
- Cost and tokens are reported separately for the agent and the judges. Latency comes from
  the log: model time, plus the slowest tool of each turn.

## Limits (not handled yet)

- **A body change is not noticed.** A changed grader function or pydantic model under the
  same name, or a changed tool, hook or approve function (the agent key covers tool
  schemas, rules and limits, not code), is not detected. Neither is a changed provider, or
  a world factory that now puts something else in a world. Rename it, or use a new store.
- **World trials pay again.** After a crash, a world trial whose run reached a tool starts
  over. So does one whose graders that read the world changed, or whose verdict from one of
  them was an error. A custom grader that reads the world but says `reads_world = False`
  would grade a world that is not there (`ctx.world` is None).
- **Nothing tears a world down.** A world that holds a resource (a container, a temporary
  database) is not closed by the eval; it must not outlive the process, or the caller
  cleans up after `arun` returns.
- **A log without its record is checked less.** A journal that lost its records (a new
  `MemoryStore` over an old journal) still has each log's input and fingerprint checked,
  but not the case settings or the agent's other settings.
- **The budget can overrun** by one model call per trial running at once, or with a world
  by the rest of each trial running at once, as above. A custom grader that calls a model
  by itself, not through `GradeContext.journal`, is not counted at all.
- **The budget covers only the trials asked for now.** Runs still in the store for trials
  no longer asked for (fewer trials, a removed case, an old judge key) are not counted.
- **A call lost in a crash is paid but not recorded.** The provider charged for it, the log
  never saw it, and resume sends it again. This is a limit of the SDK, not of the evals.
- **Hooks miss one event.** An `on_event` hook does not see the event at which a budget
  halt happens. That event is in the log.
- **A blocking check cannot be timed out.** A synchronous grader or factory runs on the
  event loop, so `timeout_s` cannot interrupt it while it blocks.
- **A judge can be swayed.** The run reaches the judge as quoted JSON data, but an answer
  that says "score this 10" can still influence a model. Pair a judge with graders that
  cannot be talked to.
- **Retries have fixed limits.** After 3 failed judge attempts on a run, or 3 inconclusive
  attempts of a trial, the trial stays an error on that store, read back for free. A judge
  can be asked up to 3 times on each attempt of a trial that restarts, so up to 9 times in
  all. A failed call is told apart from an empty reply by the log alone (no reply was
  stored before the error), because the log does not keep the provider's status code. So
  a request the provider refuses every time, such as a context that grew too long, is also
  an error, never a failure.
- **Timeouts count what the log saw.** A run's used time is its model calls plus the
  slowest tool call of each turn, as the log recorded them. Time spent in hooks, and a
  call that was in flight when the process died, are not in the log and not counted. A
  finished run is read back and graded, never timed again under a shorter limit.
- **Stale temporary files stay.** A crash during a record write can leave a `.tmp` file
  next to the record. It is never read, and it is not cleaned up.
- **Planning is sequential.** The store is read one trial at a time before anything runs.
- **Statistics are basic.** Rates are means over cases, and the standard error assumes
  independent cases. There are no clustered errors, weights or confidence intervals on
  pass@k.
- **Nobody approves for the eval.** A run that pauses for an approval (an agent with no
  `approve=`) is graded as it stands: it gave no answer, so answer graders fail it, and
  `stopped_with("needs_approval")` can pass it. Without a world, a run paused on an
  unknown outcome stays an error until a person decides.
- **Error text comes from user code.** An error message raised by user code is stored, cut
  to 500 characters. The SDK keeps API keys out of its own errors, but it cannot vouch for
  user code.
