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
- The agent (`agent_key`), against the record, and its fingerprint against the log. If it
  changed, the eval raises `ReplayError`. To get the agent, the factory is called with
  `setup.world` None: no world is made to check a store. Every `Agent` setting is in one of
  four lists, and a test walks `Agent.__init__`'s signature, so a setting added later fails
  that test until it is placed on purpose:
  - in the SDK's fingerprint, which the key includes (`IN_FINGERPRINT`): the model, the
    system prompt, the tools' schemas and rules, `tool_choice`, `parallel_tool_calls` and
    `output_type`. The taint gate's `guard`, when the Agent gets one, goes here: the SDK's
    fingerprint is to cover it;
  - in the key by value (`IN_KEY`): the turn and output limits, the loop limit, the agent's
    own budget, the temperature, the reasoning effort, its prices, whether it has an
    approve function, and each tool's timeout, output limit, `key_valid_s` and `max_cost_usd`, and
    whether it has a check (`TOOL_IN_KEY`; the last two were added on 2026-12-27, and left out, they
    change no key). Each tool
    setting is placed too, in one of three lists, and a second test walks the signatures
    of the ways `meshloop.tools` makes a tool (`Tool.__init__`, which every tool goes
    through, `FunctionTool.__init__` and `@tool`): in the fingerprint
    (`TOOL_IN_FINGERPRINT`: the name, description and parameters, which are the schema,
    and the three flags, which are the rules), in the key (`TOOL_IN_KEY`), or left out
    (`TOOL_NOT_IN_KEY`: a function tool's function, which is code; its name, docstring
    and signature make the schema). The test also fails when `Toolbox` gets a setting of
    its own;
  - in the key through the provider the Agent holds (`THROUGH_PROVIDER`: `provider` and
    `provider_options`), whether the Agent made it or was given it. For each provider
    meshloop ships, every setting that changes the request the model is sent is in the key
    by value (`PROVIDER_IN_KEY`): Anthropic's `thinking`, `thinking_display`, `cache`,
    `fallbacks`, `eager_input_streaming` and `default_max_tokens`, and an OpenAI-compatible
    server's `extra_body` and `max_tokens_param`. How the request travels is left out
    (`PROVIDER_NOT_IN_KEY`): the address, the credentials and headers, the timeouts,
    retries and backoff, the cap on a reply's size, `reports_cost`, and stand-ins for
    tests. One of those changes which calls fail, never what the model is asked, and a
    failed call is never graded as the agent's. A third test walks each shipped
    provider's signature, so a provider setting added later is placed on purpose too;
  - in the key by its own key: each agent that it runs as a tool (EV-X2);
  - left out (`NOT_IN_KEY`): the server's address and key (how the provider the Agent makes
    reaches the model, whose name is in the fingerprint), the metadata (it only tags
    requests), the journal (the eval's own), and the hooks and callbacks (code, see
    Limits).

  A setting at its default when the key's format was set is left out of the digest, a
  provider's settings included, and prices are hashed without the fields a price leaves
  unset. So a setting or a price field added later keeps every key made before it, for
  every agent that leaves it alone. The key format freezes before the first paid suite. A
  test pins it now (the digest, the values each key leaves out, each key's layout, and the
  literal keys of a case and of a default and a configured judge), so a change to it can
  only be made on purpose. A test also fails when a provider default moves, since agents at
  the new default get new keys.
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

The spend is the SDK's own count, the one money rule: each run's log is folded with
`RunState` as it is written, so the spend holds every reply's cost, the reservation of a
call in flight (`model_requested.reserved_usd`, with prices and `max_output_tokens`), and
each attempt a reply says was lost at its call's reservation, exactly as the run's own
`cost_usd` does. The money spent by earlier invocations is read from the store first, the
same way, so the budget covers the suite across invocations. Calls that are already in
flight finish. Without a world, the suite can therefore overrun its budget by at most one
model call for each agent running at the time (a trial has one, unless its agent runs others side
by side, EV-X1): its cost, plus its lost attempts at its reservation. With a world, the overrun is
at most the rest of each trial running at the time.

If a call's cost is unknown while a budget is set, the eval stops with `ConfigError`,
because the budget could no longer be enforced. When that is certain from the start (no
price for the agent's or a judge's model, and a provider that reports no cost,
`reports_cost` False, as Anthropic's), the `ConfigError` comes before any model call and
names the price to pass. A store whose runs hold a cost that is unknown (a call cut off
before its reply, with no reservation) is refused the same way while a budget is set.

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
  judge gave no verdict, the provider could not serve a model call, or a side effect's
  outcome is unknown. An error is never a pass and is in no pass rate. It is kept in the
  trial's record as a note, and **never reused** as a result: that would freeze an outage
  into the results. The next invocation tries again.

An eval never counts a provider outage as an agent failure. When the provider still failed
after its own retries, in a way that may pass (a 503, a rate limit), the SDK leaves the run
open (`provider_unavailable`, not final). The trial is an error, its note shows the status
the log keeps (`model_failed.status`), and the next invocation continues the same run: what
its log holds is not bought again, and only the failed call is sent again. Each invocation
asks once more, until the SDK's breaker ends the run with `error` after `MODEL_ATTEMPTS`
requests for one turn. A world trial whose run has reached a tool is the exception: its
world ended with the invocation, so the next one starts the trial over (section 2), the
attempt counts as inconclusive (below), and the note says so.

Some endings say nothing about the agent: a run the breaker ended, or one whose call the
provider refused for good (a 400); a pause because a side effect was cut off (by the tool's
timeout, a crash or a cancel) and nobody knows whether it took effect; and an error after
the trial's world was lost, which can only be judged again by running the trial again. Such
an attempt is inconclusive, and the trial starts over as `restart-<n>` on the next
invocation. A paused trial starts over only when the suite has a world, since a fresh world
is what makes running the side effect again safe. Without one, the trial stays an error
until a person decides, as the SDK does for any run.

Retries need limits, so that a provider or a grader that keeps failing is not paid forever.
A judgment is asked at most 3 times per run (`JUDGE_ATTEMPTS`), counted from the logs: a
judge's call the provider could not serve is one failed attempt, and the next invocation
asks in a new run (`/retry-<n>`). At most 3 attempts of one trial may be inconclusive
(`RUN_ATTEMPTS`), counted in the trial's record and its logs, so the count survives
crashes. After that the trial stays an error on that store, read back for free. So a trial
whose provider stays down costs at most `RUN_ATTEMPTS` x `MODEL_ATTEMPTS` failed calls
(15), one per invocation. A crash or a cancel does not count: the trial was not the
problem. A refusal (`refused`), an empty reply, one the provider's filter blocked, and an
answer that does not fit the agent's `output_type` are the model's doing: such a run is
graded like any other, so it fails its answer graders, and `stopped_with("refused")` can
expect a refusal.

A `MeshloopError` ends the whole eval. That means misuse, a damaged store, or a store that
holds another version of the suite. Anything that is not an `Exception` (a crash) also ends
it. When several trials raise at once, the first crash, else the first `MeshloopError`, is
raised, with the others in its notes, so `except ConfigError` works as documented. Any
other exception from user code is one trial's error, a `CancelledError` it raised itself
included.

### 5. Graders

A grader is a function of the `RunResult` and the run's log, plus the world when there is
one. The built-in graders are:

- On the final answer: `exact`, `contains`, `regex` and `json_schema`; and `output` on the
  structured answer (`RunResult.output`, the answer parsed into the agent's `output_type`).
- On the log: `approved_before` (no `send_email` ran before an approval), `max_calls`,
  `called` and `not_called`, `called_with` (the arguments the model sent, compared as JSON
  values), `in_order` (each tool in a later reply than the one before it: the calls of one
  reply run at once, so they are in no order), `max_cost`, and `stopped_with`.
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
`final_state`, `output` and `grader` refuse one without `name=`.

### 6. The LLM judge

There were two options: call the judge model outside the SDK, or make each judgment a
meshloop run. **Recommendation: a run.** Then a verdict is journaled, read back on resume,
costed and covered by the budget, with no extra code. The judge's key is a digest of
everything that shapes the call: the prompt template version, the model, the system
prompt, whether the transcript is shown, the output limit, the temperature and the
reasoning effort when they are set (unset, they leave the key as it was), and, as for an
agent, the settings of its provider that change the request (none at the provider's
defaults; they are in the judge's spec too). A changed rubric or provider setting
therefore gets a new verdict, never an old one given under other terms. The run id
holds the key alone, not the judge's name or pass score: renaming a judge (a second judge
in a case needs a name of its own) or making it stricter grades from the stored verdict,
and two judges of one case that make the same call share one verdict, counted once.

Other choices:

- The model must be named; there is no default. No temperature is sent unless one is
  set, since some providers refuse any (Anthropic's newer models), and a judge must work on
  each. `effort=` sets the reasoning effort. `Grade.model` records which model actually
  answered, as the provider reported it.
- The reply must be one JSON object, `{"reason": ..., "score": ...}`. One code fence
  around it is allowed. The score is divided by `max_score`. A reply that is not a verdict
  is an error, never a pass. So is a refusal: it is the judge model's own answer, so it is
  read back from its run, never asked again under the same key.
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
  Evals"). It fails when the pass rate drops by more than `max_drop` and by more than luck
  explains, for the mean or for one case (amendment N1), and on a changed or removed case
  nobody accepted (amendment E5).
- The gate was first a fixed threshold, not a significance test: a threshold is predictable.
  That was wrong for an agent whose results vary, and amendment N1 replaced it.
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

## Amendments

### E5 (2026-12-26): the CI gate fails on a per-case drop and on an unaccepted change

Section 7 compared only the mean pass rate of the cases both reports have in the same version.
Three regressions passed it at `max_drop=0` (the evals layer file, probe 4.2): one case falling
from 100% to 0% while another rose from 0% to 100% (the mean did not move); a case that fell while
its graders were edited in the same change (listed as "changed", not compared); and a deleted
failing case (listed as "removed"). A regression gate must not let a weakened grader or a deleted
case through silently. Braintrust's CI action fails on any reported regression, and promptfoo on
any failing test. So `Report.compare` keeps the mean rule and adds three:

The two rules for a drop of one case are superseded by amendment N1; the two on changed and removed
cases stand.

- **A per-case drop beyond its noise band fails.** A case's band is the larger of `max_drop` and
  `CASE_DROP_Z` (1.645) pooled standard errors of the difference of its two pass rates, from its
  own judged trials: a one-sided two-proportion test at 95%, since only a fall can fail. Pooled,
  so a case that passed every trial before still has a band. A fall of one trial in three (100%
  to 67%) is noise; a fall from all to none in three trials is not. A plain per-case
  `max_drop` was the other option: at the example's size (4 cases, 3 trials) it would fail about
  two runs in five on noise alone (probe 4.3).
- **A case too thin for a noise band is held to `max_drop` alone.** With one trial per report
  (`Suite.arun`'s default) the band of a fall from 1 of 1 to 0 of 1 is 116 points, wider than
  any fall a pass rate can show, so the band alone let probe 4.2's masked drop pass at
  `max_drop=0` (the follow-up review, S1). The rule: when even a fall to no pass at all would stay
  inside a case's band, the case has no band. Its band is `max_drop`, it is named in
  `Comparison.strict`, and the table lists it. That is one judged trial in each report, but also a
  baseline of one pass, or of two passes from four trials up, whatever the trial count, the same in both reports (the band
  of a fall to none shrinks with the trials exactly as fast as the pass rate, so `k` passes are
  strict when `k <= 2.706 (1 - k / 2n)` at `n` trials each), and a report now with far fewer
  trials than the baseline (3 of 6 against 3 trials). Such a case gates as strictly as the evals
  layer file asked (any per-case drop beyond `max_drop` fails), and so flakes more: at
  `max_drop=0` a case whose true pass rate is 30% and never changed fails about 30% of runs at 4
  trials and 9% at 10, against about 2% and 5% for the band alone (the follow-up review, F1,
  probe strict_reach). More trials do not give a rarely passing case a band; the remedy is a
  `max_drop` that covers one trial (1/n), which more trials make smaller. Every smaller fall is inside the
  band whenever the fall to none is (checked for up to 30 trials in each report), so no case is
  blind both ways.
- **A changed case fails unless accepted.** Its input, settings or graders differ from the
  baseline's, so it is still not compared (it measures something else), but it fails the gate
  until `accept=` names it.
- **A removed case fails unless accepted.** A new case needs no acceptance.

`accept` is a collection of case ids; on the command line, `--accept FILE` reads one case id per
line, with blank lines and `#` comments skipped, so the acceptance and its reason are reviewed in
the same change as the case. An accepted id that is neither changed nor removed does nothing.

> E5: the gate fails on changed or removed cases unless listed in an accept file: default taken
> 2026-12-26, owner to confirm. (Its rule for a drop of one case is now N1's.)

### N1 (2026-12-26): the gate's false alarms are bounded over the whole suite

E5 tested each case on its own at about 5%, and compared the mean with a bare threshold. So the
chance that something fired grew with the suite: an agent that did not change and passes 80% of
the time failed 64% of comparisons at 40 cases x 5 trials, and 99.8% at 40 x 1 (the scorecard of
2026-12-26, N1). A gate that is red most days gets ignored.

A drop now fails the gate when it is larger than `max_drop` **and** luck does not explain it.
`stats.py` holds the arithmetic, `report.py` the rules:

- **Two exact tests share a 5% budget, half each.** One tests the mean, one the single cases.
  Both are conditional (Fisher's exact test, and the same test over many cases): given how many
  of a case's trials passed in both reports together, an unchanged agent is equally likely to
  have put them anywhere. So the bound needs no estimate of the agent's pass rate, and holds at
  3 trials, where a normal approximation does not. Trials are assumed independent.
- **The mean gets the whole 5% when no case could be named.** At three trials or fewer, no split
  of one case's trials is rarer than 1 in 20, so the tests of the cases can never fire and their
  half would be lost. Whether that is so depends only on what the tests are conditional on, so
  the 5% still bounds the two together.
- **The cases share their 2.5% by Holm's method, with Tarone's refinement.** A case whose worst
  possible split could never reach the bound cannot raise a false alarm, so it is not counted.
  With few trials most cases are like that, and plain Holm is nearly blind: of 40 cases at 5
  trials, one that falls from 95% to 0% is never named by plain Holm and is named in 97% of runs
  this way; at 10 trials, a fall from 95% to 20% goes from 54% to 94%. The bound is the same.
- **A case that falls from every trial passing to none always fails**, with two judged trials or
  more on each side. This rule is outside the 5%, because an unchanged case can do it too: at most
  1 time in 4^n at n trials. `Comparison.false_alarm_bound` is 5% plus that chance summed over the
  cases, and the table prints it.
- **One trial is not "every trial".** At one trial per case every flip from pass to fail looks
  like a collapse, and an 80% agent flips several of 40 cases on every run. So at one trial only
  the mean gates, the table says so, and `exact` (below) is the answer for a scripted agent. This
  narrows what E5 promised for one trial per case, whose rule alone failed almost every run.
- **A suite too small to test does not pass for that reason.** A gate that cannot measure does
  not pass, so two rules fail a drop beyond `max_drop` that no test could judge:
  - any drop of the mean, when luck could explain even the loss of every pass the baseline has:
    up to four passes in cases of one trial (three cases that pass, or ten of which three do),
    two of two, or two of three. "Could explain" is judged at the bound the test of the mean
    would have for that loss, so the rule covers only what the test could never fail;
  - a loss of more than half of the mean pass rate, when no drop of the mean could be caught 4
    times in 5. Without it six cases of one trial could lose five and pass.

  An unchanged agent can break both rules, so the table gives no bound in such a comparison.
- **The blind spot that is left.** In such a suite a loss of up to half of the pass rate can
  pass: six cases of one trial that lose three do (luck does that 1 time in 8). The table then
  says that luck alone explains the fall, and that no drop can be detected. Failing it would fail
  an unchanged agent more often still. A suite just large enough to test can pass a larger loss
  when luck is not quite ruled out: one case of 10 trials that goes from 9 passes to 4 does (luck
  does that in 2.9% of runs, and the bound is 2.5%), beside a line that says only a fall of about
  65 points is caught reliably. More trials are the answer, or `exact` for a scripted agent.
- **`exact=True` (`--exact`) is for an agent whose results do not vary**, such as one on a
  scripted model: every fall beyond `max_drop` is real, also at one trial.
- **The table says what an "OK" is worth.** Next to the verdict it prints the smallest drop of
  the mean the gate catches 4 times in 5 and the mildest fall of one case that fails on its own.
  The first is an estimate, checked by simulation. It is worked out case by case, since a case
  that never passes cannot fall: the drop is one shared by the cases that can. A drop beyond
  `max_drop` that passes is named, with how often luck does that. `Comparison.bands` and `strict`
  are gone, and `p_value`, `min_detectable_drop`, `min_detectable_case`, `false_alarm_bound`,
  `single_trial` and the intervals are new.

Measured with seeded simulations of the gate's own decision (3,000 comparisons per false-alarm
cell, 1,000 per power cell; `max_drop` 0.05; every case at the same true rate). The command
`python -m evals.power` prints this table, and a test measures its first row again:

| Cases x trials | Unchanged, 80% | Unchanged, 90% | Unchanged, 50% | Bound it prints | 80% to 70% caught | 80% to 60% caught | Drop caught 4 in 5 |
|---|---|---|---|---|---|---|---|
| 4 x 3 | 3.1% | 1.0% | 8.5% | 11.2% | 10% | 23% | 51 points |
| 6 x 1 | 3.5% | 0.3% | 32.5% | 5.0%, in 32% of runs | 13% | 24% | 52 points |
| 10 x 1 | 0.5% | 0.0% | 10.3% | 5.0%, in 92% of runs | 3% | 11% | 55 points |
| 40 x 5 | 2.3% | 4.0% | 5.6% | 8.9% | 60% | 99% | 13 points |
| 40 x 10 | 3.1% | 1.2% | 2.8% | 5.0% | 90% | 100% | 9 points |
| 40 x 1 | 2.3% | 1.6% | 2.7% | 5.0% | 17% | 51% | 29 points |
| 40 x 3 | 16.2% | 5.4% | 47.3% | 67.5% | 62% | 97% | 14 points |
| 40 x 2 | 64.9% | 29.4% | 92.7% | 100.0% | 92% | 99% | 5 points |

What the table says plainly: four cases of three trials see only a collapse, and one trial per
case sees only a very large drop. The all-to-none rule is loud at two or three trials with many
cases, so such a suite needs five trials: at 40 x 2 two unchanged runs in three are red, which is
why it "catches" 5 points. Six cases of one trial see little: a fall from 80% to 60% is caught 1
time in 4, and an unchanged agent at 50% is red in a third of runs, because its baseline often has
four passes or fewer, too few to lose. The bound is about the runs whose table prints one. The price
of the quiet is power: a 10-point drop at 40 x 5 was caught 87% of the time by the old mean rule
alone, and is caught 60% of the time now. More trials buy it back.

> N1: a 5% false-alarm budget over the whole comparison, half for the mean and half for the cases
> (Holm, with Tarone's refinement), or all of it for the mean where no case could be named; a case
> that falls from every trial passing to none always fails, from two trials up; at one trial per
> case only the mean gates unless `exact` is set; in a suite too small to test, a loss of more than
> half of the pass rate fails, and any drop when the baseline has too few passes to lose: default
> taken 2026-12-26, owner to confirm.

### E4 (2026-12-26): every pass rate has its interval

A pass rate of 100% from 3 trials says little, and the reports did not say so. Each case's pass
rate and the suite's now come with a 95% Wilson interval (3 of 3 is 44% to 100%), and so do the
suite's pass@k and pass^k. Wilson, not the exact (Clopper-Pearson) interval: it holds the true
rate about 95 times in 100 on average, where the exact one is wider than it needs to be. At its
worst it holds less, 83% at 3 trials for a true rate near 5% or 95%.

The suite's interval is for these cases, not for others like them. It treats the suite's trials as
one pool of the same size (fewer, when cases have unequal trials), which can only make it too wide
when cases differ. For pass@k and pass^k each case counts as one observation. The intervals are
worked out when a report is read, never stored, so the report file is unchanged (version 1).

### E2 (2026-12-26): CI gates a suite, and tests the gate

The `evals-gate` job runs `python -m evals.gate`: a scripted shop agent (`evals/shop.py`) against
the committed `evals/shop-baseline.json`, compared with `exact`. The same gate then runs four
versions of the agent that are worse on purpose: a line lost from the prompt, a tool that changed
from dollars to cents, a cheaper model, and (since EV-N1) a tool that returns far more than anybody
needs. Each must turn the gate red, for its own reason, and break exactly the
cases it should; if one does not, the job fails. The scripted model reads the prompt and the tools'
results, so those changes reach its behaviour. It still says nothing about a real model: a prompt
change that only a real model would notice needs a paid run (L-E5); a replay (E3) shows that the
prompt changed, not what the model makes of it.

### X1 (2026-12-26): an outage that spends a run's own budget is an outage

Section 4 says an eval never counts a provider outage as an agent failure. One path broke that
(the layer challenge, X1): an agent with its own `budget_usd` near its real cost; the provider
times out after sending, so each lost attempt is charged at its call's reservation (5 to 28 times
a real call); the run stays open (`provider_unavailable`, an error, as designed); and when the
provider is back, the resume stops at the budget before calling the model. That `budget` stop was
graded, stored as a failure and reused on every later run of the eval.

A run that stopped with `budget` while its replies alone cost less than its budget was stopped by
attempts that got no reply, not by the agent's spending. Replies that cost exactly the budget spent
it, as the agent's own check (`>=`, C-14) has it, so that run is graded. The replies' cost is their
own sum from the log, not the run's total less its reservations, which can land a rounding step
under it. Its trial is now `outage`, a fifth
outcome: like an error it is in no rate, never reused, and inconclusive (the trial starts over as
`restart-<n>`, counted against `RUN_ATTEMPTS`); unlike an error it is counted apart in the case and
the report (`outages`, defaulted to 0 so a version 1 report written before it still reads), so a
report says "the provider", not "your code". A report without outages leaves the counts out of its
JSON, so it is the same version 1 file as before and an older meshloop, whose reports refuse
unknown fields, still reads it as a baseline (the follow-up review, S2). A report with an outage
keeps them, and an older meshloop refuses it as not matching version 1; its gate would fail on
the outage anyway. The gate fails on outages as on errors: it measured
nothing. Open outages (`provider_unavailable`) stay errors as section 4 describes, since their run
is continued, not ended.

> X1: a provider outage that ends a case is its own outcome (outage), excluded from pass rates and
> reported separately: default taken 2026-12-26, owner to confirm.

### E3 (2026-12-27): recorded runs, replayed on every change

A scripted model (E2) reads what we taught it to read, and a paid run on every change costs too
much. Between them there was nothing: a changed prompt or tool schema showed up only as the hash in
a log, and a changed loop only where a test happened to look.

| Option | Cost |
|---|---|
| A. Record the provider's HTTP traffic and play it back | Covers the provider's translation too, but it is one format for each provider, a change of a header breaks it, and the tools still run |
| B. A cache of replies by the hash of the request | A changed prompt misses the cache, so exactly the change we ask about cannot be replayed |
| C. Run today's agent on the log, which already holds every answer from outside | The provider's own code is not covered |

**Taken: C.** Nothing new has to be recorded, so any run of any journal can be replayed, one from
last month too. The model's replies are served in order, whatever is asked, and what would be asked
is compared with what was. That gives two answers and keeps them apart: *the request changed* (which
part, which byte, which calls) and *the loop decides differently* (the first step).

A log does not hold the requests, only a hash of their fixed part. Every log would have to repeat
the prompt and the tools for that, so a golden case holds them instead (and the settings that show
in neither, such as prices and a tool's limits), worked out from the log and the agent at the moment
it is recorded, after a check that this agent does reproduce the log.

Some settings change what a run does without changing its log or, on their own, its requests.
Replaying them only by comparing logs passed three changes that a real run would have shown: side
effects that no longer take turns, a shorter `max_output_chars`, and prices under a budget. So the
first is compared as a setting, and the other two are applied to the recorded results and tokens. The
rest (a tool's `timeout_s`, `metadata`, `offload_over_chars` where nothing was long) are notes, since
this run would have been the same. `metadata` is kept as digests: it may name a customer.

A changed request fails the replay even though the loop does the same. A person then decides: run
the suite with the real model, or accept the wording (`--update`), which keeps the old replies and
is refused when the loop goes another way or the model is another one. What a replay cannot say is
how the model would have answered; the output says that each time.

> E3: a golden case fails on any changed byte of a request, and not only on a changed decision; a
> limit the run never reached is a note. Side effects that no longer take turns fail it too, when the
> run had two of them in one reply. Golden cases in this repository are made with the scripted
> model until there is a key to record real ones with (`python -m evals.golden record`): default
> taken 2026-12-27, owner to confirm.

### EV-N1 (2026-12-27): what a trial costs, next to the pass rates

An agent that went from 1,000 to 50,000 tokens a trial, and still passed every case, compared as
"OK", and nothing in the output said so. A comparison now always prints a mean trial's cost, tokens
and time in both reports, with the cases whose cost rose most. `max_cost_rise=0.2`
(`--max-cost-rise`) fails the gate when the cost rose by more than a fifth.

The number is the mean over the compared cases of each case's mean trial, without the judges, so
more trials or a new case do not make an agent dearer. It is a mean: a cheap case can grow a lot
inside an expensive suite, which is why the cases are named. Only the cost can fail the gate. Tokens
follow it, and time depends on the hour. There is no test of luck: a real model's cost varies from
run to run, so the limit must leave room for that. A cost that is unknown in either report fails a
limit, and so does any cost after a baseline that was free.

> EV-N1: the cost is always printed, and fails the gate only when the caller sets a limit: default
> taken 2026-12-27, owner to confirm.

### EV-N2 (2026-12-27): a new case that never passes

A new case was listed by name and needed no acceptance (E5), whatever it did. One that failed every
trial went into the next baseline, where it could not fall: a guard that guards nothing, and nobody
told. The same hole was open for a case that was edited: `accept=` said that the change was meant,
and the case then passed nothing without a word. A comparison now prints how each new and each
changed case did, and one that passed no trial fails the gate unless `accept_failing=`
(`--accept-failing FILE`) names it. That is a list of its own because "I meant to change it" and "it
is meant to fail" are two statements, and the second must be made on purpose. It covers the change
too, but only while the case passes nothing, so an old entry cannot let a weaker grader in. A case
that passed no trial in either report cannot fail the gate, so it is named in every comparison. A
new case that passes some of its trials passes the gate, and its count is shown.

> EV-N2: a new or changed case that passes no trial fails the gate unless it is accepted as failing,
> in a list apart from the accepted changes: default taken 2026-12-27, owner to confirm.

### E6 (2026-12-27): who ran, who judged, and is the judge right

A report held pass rates and not the model they were of. It now holds one entry for the agent and
for each judge: the model asked for, the names the replies came under, a digest of the settings, and
the time of the first and last reply. They are read from the logs, so a trial read back from a store
says when it ran, not when the report was made; results stored before this are filled in from their
logs. A comparison prints both sides. It warns when a judge was answered by another snapshot than in
the baseline, or runs on the model it judges. These are warnings, since a provider moves a name
without asking and a second judge is a decision; a changed judge *setting* still makes the case a
changed one (E5).

`calibrate` compares a judge with a person's labels on the same trials. It gives the agreement;
Cohen's kappa, since a judge that passes everything agrees with most labels when most trials pass;
and the false passes and false fails, each as a part of what the person failed or passed. The
intervals are Wilson's for the rates. For kappa it is the middle 95% of the kappas of tables drawn
from a Dirichlet posterior with Jeffreys' prior, seeded, because the usual standard error is zero
for a judge that agreed every time. Simulated judges with a known kappa check it. Fewer than 50
labels, or than 10 trials that the person passed or failed, are refused.

A label is of an answer, and not of "trial 0 of case refund": that name comes back in every run of
the suite with another answer under it, and labels put on the wrong answers gave a false-pass rate
that looked like any other. The sheet therefore has a `key` for each row, a digest of the case and
of the whole answer, and a label whose key is not the report's is refused. Another judge on the same
answers keeps the keys, so one afternoon of labelling can compare two rubrics. Labels without a key
(a sheet made by hand) are refused unless `accept_unkeyed=` says that they are of these answers. In a
report from before 2026-12-27 the key of an answer longer than 1,000 characters covers only those.

> E6: at least 50 labels and 10 of each verdict; no kappa is required of a judge before it may be
> used in a gate; the sheet for the labels leaves the judge's verdict out; labels without a key are
> refused unless somebody vouches for them: default taken 2026-12-27, owner to confirm. The labels
> themselves and the paid run are the owner's.

A report or a trial record written from now on names its models, so a meshloop from before this
refuses both (they refuse unknown fields). Old reports, baselines and stores are read as before.

### EV-X1 (2026-12-27): what the agents below spent

An agent used as a tool (`Agent.as_tool`) has a run and a log of its own. Its caller's log learns
what it cost when the call ends or waits. The harness read the caller's log alone, so a trial cut off
in between was nearly free on paper. Measured: five invocations with a budget of $0.30 each on one
store spent $1.50 and reported $0.0001, and after a SIGKILL the next eval did not know of $0.30.

| Option | Cost |
|---|---|
| A. Make the caller log each reply of the agents below | An event per reply in every caller's log, for every user of `as_tool`, and still nothing for a kill between the two writes |
| B. Keep a list of every started run in the trial's record | A second source of truth, written before each run, which a crash can leave behind |
| C. Work out the runs from the caller's log | Reads the journal once for each tool call of a trial |

**Taken: C.** The id of a run below is the idempotency key of the call that runs it, and that follows
from the caller's log: run id, call id and nonce. So `_family.py` asks the journal for the run of
every call, and of every call of those. Most have none, and that answer is cheap. Each run is counted
from its own log, less the runs it started, so once; a run whose log is in another journal counts at
what its caller last heard. A tool of the user's may give the run it starts an id of its own
(`arun(run_id=..., parent=ctx)`), and no other log need name that one. Only for those runs the trial's
record keeps the id (B, `named_runs`), written before the run starts: a crash in between leaves an id
without a log, which counts nothing. The suite's spend, the trial's cost, its tokens, a timeout's cost and the
judges' runs are all counted this way.

Three things follow. With a budget, an agent below needs a price and the eval's own journal, or the
eval refuses to start: a run in another journal cannot be stopped. Agents that run side by side in a
trial can each find the budget spent, so the overrun is one call for each agent running, not for each
trial; the two halts came as an exception group and crashed the whole eval, which is fixed. The
caller of an agent whose last reply spent the budget sends no call of its own after that. What decides
whether the budget is spent leaves out the reservations of calls in flight. Counting them, three agents
side by side that cost $0.011 in all ended at a budget of $0.045: the third found it "spent" by what
the first two could cost at most, and ending the trial cut those two off, so they stayed counted at
that for good and the trial could never finish. The bound does not change: when the money that is
settled reaches the limit, each running agent has at most one call in flight. A call is in flight
while its run is driven, so one that a tool's timeout cut off counts at its reservation at once. And a
trial with a world starts over when the log of an agent below shows that it acted on that world,
also when its caller's log says nothing.

The time limit follows the same runs. `timeout_s` and a report's latency take, for a call that runs an
agent, the longer of the call's own time and the time in that agent's log. The caller's log alone has
nothing of a call that was cut off, and after a crash only the last part of it, so a crash could turn a
timeout into a pass. An outage follows them too, but only as far as the caller was charged: a lost call
of an agent whose cost the caller never heard of is no part of what the caller spent.

> EV-X1: with `budget_usd`, an agent below that has no price or a journal of its own is a
> `ConfigError` before any model call: default taken 2026-12-27, owner to confirm.

### EV-X2 (2026-12-27): a changed agent below is a changed agent

`agent_key` covered the tool that runs an agent (its name, its description) and not the agent. A new
model or prompt below was read as the same agent: old passes were served from the store, and the
report named one model. The key now holds the key of each agent below, however deep. An agent without
any keeps the key it had. **A store of a suite whose agent runs others has to be a new one.** The
report has one entry for each agent (`agent`, `agent/helper`, `agent/chief/clerk`), and its tokens
are those of all of them, as its cost was meant to be. An agent that a tool makes by itself is named
with the fingerprint in its log, since nobody can ask for its settings.

A golden case keeps the keys too, and a replay says that the agent behind a tool changed. It is a
note and no failure: the caller's run would have been the same with the same answer, and the replay
gives the recorded one. The agent's own runs are listed, to be replayed by themselves.

> EV-X2: a changed agent below refuses the store, and is a note in a replay of its caller: default
> taken 2026-12-27, owner to confirm.

### EV-X3 (2026-12-27): a run that waited for an agent replays

A run that waits for an agent below (a person must approve something there) writes
`children_waiting`, and E3 refused such a log. Nothing in it is missing: it says which call waited,
why, and later what came back. So it is replayed from the caller's log alone, and the wait is
compared like any other step. The log of the agent below is not needed for that, and is a run to
replay by itself. The random replays now make such runs, cut off at every record.

### EV-N3 (2026-12-27): a fall that is not proof

One case of 40 that falls from 100% to 40% at 5 trials turns the gate red in about 3 runs of 10. A
test that sees more would be red for unchanged agents too (N1), so the gate stays as it is. The
report now names the case: *look again*, with the number of trials that would catch such a fall 4
times in 5 when that case is compared alone (an exact count, not a guess). Caught or named together
is 2 runs in 3. The price is a name now and then for nothing: over 40 unchanged cases there are 0.2
names in a run when they pass 90% of the time, and 0.7 when they pass 80%. The trials that settle it
must be new ones: those that made the case look bad were picked for that.

> EV-N3: a case is named when luck does as much to at most one unchanged case in 10. It never changes
> the verdict, and nothing is run again by itself, since that costs money: default taken 2026-12-27,
> owner to confirm.

### EV-X4 (2026-12-27): the committed baseline names its models

The baseline of the suite CI gates was from before E6, so its comparison could not say which model
it was of. It is made again, with the same suite and the same results, and a test keeps it from going
back.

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
- Token counts can be partial: a provider may send a reply without them. That reply is
  still graded; its tokens are not read as zero. `usage_known` and `judge_usage_known`
  (on each trial, case and report, and `Grade.usage_known` for a judge's verdict) are False,
  and the table marks such counts with a `+`: at least this many. A total that holds a
  partial count is partial too: a case's flags are False when one of its trials' is, and
  the report's when one case's is.
- A `DirectoryStore` syncs its trial records as the SDK's journal syncs its logs:
  `full_fsync=None`, the default, keeps `JsonlJournal`'s own default (`F_FULLFSYNC` on
  macOS, which empties the drive's cache), and `True` or `False` sets both. A file system
  that refuses `F_FULLFSYNC` gets a plain `fsync`.

## Limits (not handled yet)

- **A body change is not noticed.** A changed grader function or pydantic model under the
  same name, or a changed tool, hook or approve function (the agent key covers tool
  schemas, rules and limits, not code), is not detected. Neither is a change in what the
  key leaves out (`NOT_IN_KEY`, `PROVIDER_NOT_IN_KEY`): a server or a header that now serves
  another model under the same name or changes replies (a gateway's cache or routing
  header), the settings of a provider meshloop does not ship (`FakeLLM`, your own; a
  subclass of a shipped provider is read as that provider, its own settings unseen), or a
  world factory that now puts something else in a world. Rename it, or use a new store.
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
- **The budget can overrun** by one model call per agent running at once (with its lost
  attempts at its reservation), or with a world by the rest of each trial running at once,
  as above. A custom grader that calls a model by itself, not through
  `GradeContext.journal`, is not counted at all.
- **What a paid tool had spent and not yet said is in no number** when a crash, a timeout or the end of
  the budget cuts its call off: not in the report, and not in the budget. In a suite with a budget,
  give paid tools a `max_cost_usd`: a call that was cut off then counts for its most.
- **An agent started without `parent=` is not found**, unless the tool reports its cost with
  `child_run_id`: nothing in any log says whose run it is (EV-X1). A run of `Agent.as_tool` or of
  `arun(parent=ctx)` is always found, with a `run_id=` of its own too, if it began in an eval of
  2026-12-27 or later.
- **A tool that reports what its agent cost, without `child_run_id`, is counted twice**: as a fee of
  the tool and as the run (EV-X1). The two cannot be told apart, and the sum is too high rather than
  too low, so the budget ends early and never late. A WARNING names the tool.
- **The time of a call in flight when the process died is not known**, so `timeout_s` cannot count it.
- **A change of an agent that a tool makes by itself is not noticed** by the store: such an agent is
  the tool's code, and no key covers code. The report names its model and its fingerprint (EV-X2).
- **An outage below can still be graded.** When the breaker gives up on an agent below, or that
  agent's own budget is spent, its caller reads an error as the tool's result and goes on. The
  trial is then graded on what the caller made of it. Lost attempts below that spend the *caller's*
  budget are an outage, as above.
- **A timeout stored before 2026-12-27 keeps its cost**, without what an agent below had spent when
  it was cut off. When the agent runs others with `as_tool`, its key changed that day, so a new eval
  refuses that store. When a tool of your own runs them (`arun(parent=ctx)`), it is read, and that
  result keeps its cost, too low, in the report and in the budget.
- **The budget covers only the trials asked for now.** Runs still in the store for trials
  no longer asked for (fewer trials, a removed case, an old judge key) are not counted.
- **A call lost in a crash is counted at its reservation, if it has one.** The provider may
  have charged for it, and resume sends it again. With prices and `max_output_tokens`, its
  `model_requested` reserved the most it could cost, and the spend counts that, as the SDK
  does. Without them its cost is unknown: such a store is refused while a budget is set.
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
  all, and a trial whose provider stays down up to 15 times. A request the provider refuses
  every time, such as a context that grew too long, is an error, never a failure, and
  starts over like an outage; its note shows the status, so a person can tell the two
  apart.
- **Timeouts count what the log saw.** A run's used time is its model calls plus the
  slowest tool call of each turn, as the log recorded them. Time spent in hooks, and a
  call that was in flight when the process died, are not in the log and not counted. A
  finished run is read back and graded, never timed again under a shorter limit.
- **Stale temporary files stay.** A crash during a record write can leave a `.tmp` file
  next to the record. It is never read, and it is not cleaned up.
- **Planning is sequential.** The store is read one trial at a time before anything runs.
- **A replay does not run what the log stands in for.** Tools, hooks, `approve` and the provider's
  translation of a request are not run, so a change of their code is not seen, and neither is how a
  real model answers a changed request (E3).
- **A limit on the cost has no test of luck.** It is a plain comparison of two means (EV-N1).
- **A calibration treats every label as separate evidence.** Trials of one case are not, so label
  many cases rather than many trials; the output warns past two labels a case (E6).
- **Statistics are basic.** Rates are means over cases, and the standard error assumes
  independent cases. The gate's tests assume independent trials: trials that fail together (a
  provider having a bad hour) raise more false alarms than the bound says. There are no
  weights, and no interval for how the agent would do on other cases.
- **A check's name includes its module.** `final_state`, `output` and `@grader` functions are
  known by their full name, so a suite run as a script (`__main__.check`) and the same suite
  imported (`suite.check`) have different grading keys, and every such case reads as changed.
  Make the baseline and the report the same way.
- **Nobody approves for the eval.** A run that pauses for an approval (an agent with no
  `approve=`) is graded as it stands: it gave no answer, so answer graders fail it, and
  `stopped_with("needs_approval")` can pass it. Without a world, a run paused on an
  unknown outcome stays an error until a person decides.
- **Error text comes from user code.** An error message raised by user code is stored, cut
  to 500 characters. The SDK keeps API keys out of its own errors, but it cannot vouch for
  user code.
